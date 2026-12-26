"""
SurvITE 基线（Curth et al., 2021 的简化实现）：共享编码器 + 双治疗头 +
表示分布平衡惩罚（MMD, RBF 核），用 Cox 部分似然监督事实臂。

与 DH-CaS 的差异（本对比想隔离的变量）：
- DH-CaS：共享编码器 + 双头 + 可选均值平衡（L_bal）；
- SurvITE：额外以 MMD 显式对齐两治疗组的表示分布（更强的平衡正则）。

协变量为治疗无关多模态输入（concat：图像⊕ajcc⊕age），treatment 仅用于
选臂与平衡惩罚，故可做反事实，但本模块只报告 C-index（与其它格子一致）。
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

_MAIN = Path(__file__).resolve().parents[2] / "Main"
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from pipeline.step6_causal_model import (  # noqa: E402
    compute_c_index,
    cox_partial_likelihood,
)

from .trainer import SPLITS

DEFAULT_HIDDEN = (64, 32)
DEFAULT_DROPOUT = 0.4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_BALANCE_WEIGHT = 1.0
DEFAULT_MMD_SIGMAS = (0.5, 1.0, 2.0, 4.0)


def _rbf_mmd(h0: torch.Tensor, h1: torch.Tensor, sigmas=DEFAULT_MMD_SIGMAS) -> torch.Tensor:
    """多尺度 RBF-MMD（偏置估计）对齐两治疗组的表示分布。"""
    if h0.shape[0] == 0 or h1.shape[0] == 0:
        return torch.tensor(0.0, device=h0.device)

    def kernel(x: torch.Tensor, y: torch.Tensor, sigma: float) -> torch.Tensor:
        d2 = (x[:, None, :] - y[None, :, :]).pow(2).sum(-1)
        return (-d2 / (2.0 * sigma * sigma)).exp().mean()

    mmd = torch.tensor(0.0, device=h0.device)
    for s in sigmas:
        mmd = mmd + kernel(h0, h0, s) + kernel(h1, h1, s) - 2.0 * kernel(h0, h1, s)
    return mmd / len(sigmas)


class SurvITE(nn.Module):
    """共享编码器 + 双治疗头；forward 返回 (h, r0, r1)。"""

    def __init__(
        self,
        d_in: int,
        hidden: Tuple[int, ...] = DEFAULT_HIDDEN,
        dropout: float = DEFAULT_DROPOUT,
    ):
        super().__init__()
        layers: list[nn.Module] = []
        d_prev = d_in
        for d_h in hidden:
            layers += [
                nn.Linear(d_prev, d_h),
                nn.BatchNorm1d(d_h),
                nn.SELU(),
                nn.Dropout(dropout),
            ]
            d_prev = d_h
        self.encoder = nn.Sequential(*layers)
        self.head_0 = nn.Linear(d_prev, 1, bias=False)
        self.head_1 = nn.Linear(d_prev, 1, bias=False)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.encoder(x)
        r0 = self.head_0(h).squeeze(-1)
        r1 = self.head_1(h).squeeze(-1)
        return h, r0, r1

    def factual_risk(self, x: torch.Tensor, treatment: torch.Tensor) -> torch.Tensor:
        _, r0, r1 = self.forward(x)
        return torch.where(treatment == 1, r1, r0)


def _eval_factual_risk(model: SurvITE, X: torch.Tensor, treatment: np.ndarray) -> np.ndarray:
    model.eval()
    with torch.no_grad():
        _, r0, r1 = model(X)
        t = torch.from_numpy(np.asarray(treatment, dtype=np.int64)).to(X.device)
        risk = torch.where(t == 1, r1, r0)
    return risk.cpu().numpy().astype(float)


def train_survite(
    dataset,
    hidden: Tuple[int, ...] = DEFAULT_HIDDEN,
    dropout: float = DEFAULT_DROPOUT,
    balance_weight: float = DEFAULT_BALANCE_WEIGHT,
    epochs: int = 600,
    lr: float = 1e-3,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    lr_patience: int = 15,
    lr_factor: float = 0.5,
    seed: int = 42,
    device: Optional[torch.device] = None,
    verbose: bool = True,
) -> Tuple[nn.Module, Dict[str, Any]]:
    """训练 SurvITE，返回 (model, history)，history 与其它格子字段一致。"""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(seed)
    np.random.seed(seed)

    tensors = {
        name: torch.from_numpy(dataset.X[dataset.split[name]]).float().to(device)
        for name in SPLITS
    }
    tr = dataset.split["train"]
    t_train = torch.from_numpy(dataset.time[tr]).float().to(device)
    e_train = torch.from_numpy(dataset.event[tr].astype(np.float32)).to(device)
    a_train = np.asarray(dataset.youdao[tr], dtype=np.int64)
    a_train_t = torch.from_numpy(a_train).long().to(device)

    model = SurvITE(dataset.d_in, hidden=tuple(hidden), dropout=dropout).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_factor, patience=lr_patience, min_lr=1e-6
    )

    has_val = len(dataset.split["val"]) >= 2
    best_val_c = -1.0
    best_state = None
    best_epoch = 0
    losses = []
    val_hist = []

    for ep in range(epochs):
        model.train()
        optimizer.zero_grad()
        h, r0, r1 = model(tensors["train"])
        factual = torch.where(a_train_t == 1, r1, r0)
        loss = cox_partial_likelihood(factual, t_train, e_train)
        if balance_weight > 0:
            mask0 = a_train == 0
            mask1 = a_train == 1
            loss = loss + balance_weight * _rbf_mmd(h[mask0], h[mask1])
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        train_loss = float(loss.item())
        losses.append(train_loss)
        scheduler.step(train_loss)

        if has_val:
            val_risk = _eval_factual_risk(
                model, tensors["val"], dataset.youdao[dataset.split["val"]]
            )
            val_c = _cindex(
                val_risk,
                dataset.time[dataset.split["val"]],
                dataset.event[dataset.split["val"]],
            )
            val_hist.append({"epoch": ep + 1, "val_c_index": val_c})
            if val_c > best_val_c:
                best_val_c = val_c
                best_epoch = ep + 1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if verbose and (ep + 1) % max(1, epochs // 10) == 0:
            msg = f"  Epoch {ep + 1}/{epochs}, loss={train_loss:.4f}, lr={optimizer.param_groups[0]['lr']:.2e}"
            if has_val:
                msg += f", val_C-index={val_hist[-1]['val_c_index']:.4f}"
            print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)

    c_index = {}
    for name in SPLITS:
        risk = _eval_factual_risk(model, tensors[name], dataset.youdao[dataset.split[name]])
        c_index[name] = _cindex(risk, dataset.time[dataset.split[name]], dataset.event[dataset.split[name]])

    history = {
        "model": "survite",
        "losses": losses,
        "final_loss": losses[-1] if losses else None,
        "val_c_index_history": val_hist,
        "best_epoch": best_epoch if best_state is not None else None,
        "best_val_c_index": float(best_val_c) if best_state is not None else None,
        "c_index": c_index,
        "hyperparams": {
            "hidden": list(hidden),
            "dropout": dropout,
            "balance_weight": balance_weight,
            "epochs": epochs,
            "lr": lr,
            "weight_decay": weight_decay,
            "seed": seed,
        },
    }
    return model, history


def _cindex(risk: np.ndarray, time: np.ndarray, event: np.ndarray) -> float:
    if len(time) < 2:
        return float("nan")
    return float(compute_c_index(risk, time, event))


def train(
    dataset,
    hidden=DEFAULT_HIDDEN,
    dropout=DEFAULT_DROPOUT,
    balance_weight=DEFAULT_BALANCE_WEIGHT,
    epochs=600,
    lr=1e-3,
    weight_decay=DEFAULT_WEIGHT_DECAY,
    seed=42,
    verbose=True,
):
    """别名入口，便于统一调用。"""
    return train_survite(
        dataset, hidden=hidden, dropout=dropout, balance_weight=balance_weight,
        epochs=epochs, lr=lr, weight_decay=weight_decay, seed=seed, verbose=verbose,
    )
