"""
端到端训练：让生存目标直接监督 GNN、图像-临床融合与双头 Cox 模型。

背景：原 staged 流水线中，step3 的 GNN 为随机初始化后直接编码，step5 的融合
参数为固定随机矩阵，仅 step6 的双头 Cox 被训练。本模块将这三部分组装为一个
可训练整体，从 step2 的切片图数据端到端训练（Cox 部分似然 + 可选分布平衡惩罚）。

架构（与论文一致）：
  SliceGNNEncoder(切片图) → 切片均值池化 → g_p(64) →
  可学习图像-临床交叉门控融合 → z_joint(128) →
  DualHeadCausalSurvival(共享编码器 + 双头) → r0, r1

临床协变量为治疗无关向量 [ajcc_emb(可学习嵌入, 4) || age/100]（不含 youdao），
与论文 Eq.(10) 一致。
"""

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from .step2_feature_extractor import D_NODE_INIT
from .step3_gnn_encoder import D_SLICE, SliceGNNEncoder
from .step5_clinical_fusion import D_AJCC_EMB, load_clinical_csv
from .step6_causal_model import (
    D_JOINT,
    RMST_TAU_MONTHS,
    DualHeadCausalSurvival,
    _ite_relative_rmst,
    _percentile_ci_pvalue,
    bootstrap_ite_time_grid,
    breslow_baseline_hazard,
    compute_c_index,
    compute_integrated_brier_score,
    compute_rmst,
    cox_partial_likelihood,
    risk_to_survival,
)


POOLINGS = ("mean", "attention", "lstm")
FUSIONS = ("gated", "concat")
HEAD_MODES = ("dual", "single")


def _slice_sort_key(slice_id: Any) -> Any:
    """按切片编号排序（解析 z 编号），用于 LSTM 池化利用层间连续性。"""
    import re

    s = str(slice_id)
    m = re.search(r"z[_]?(\d+)", s)
    if m:
        return int(m.group(1))
    nums = re.findall(r"\d+", s)
    if nums:
        return int(nums[-1])
    return s


class SGPPLEndToEnd(nn.Module):
    """SP-HAA 前端 + 生存后端整体可训练模型。

    支持消融开关（回应审稿意见）：
      - pooling: "mean" / "attention" / "lstm"（意见 8）
      - fusion:  "gated" / "concat"（意见 9 / 消融表 w/ Concat）
      - head_mode: "dual" / "single"（消融表 Single-head：treatment 作为输入特征）
    """

    def __init__(
        self,
        d_node_init: int = D_NODE_INIT,
        d_hidden: int = 64,
        d_slice: int = D_SLICE,
        d_joint: int = D_JOINT,
        d_ajcc_emb: int = D_AJCC_EMB,
        n_ajcc_stages: int = 9,
        head_hidden: int = 32,
        pooling: str = "mean",
        fusion: str = "gated",
        head_mode: str = "dual",
    ):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling 须为 {POOLINGS} 之一，收到: {pooling}")
        if fusion not in FUSIONS:
            raise ValueError(f"fusion 须为 {FUSIONS} 之一，收到: {fusion}")
        if head_mode not in HEAD_MODES:
            raise ValueError(f"head_mode 须为 {HEAD_MODES} 之一，收到: {head_mode}")
        self.pooling = pooling
        self.fusion = fusion
        self.head_mode = head_mode
        self.treatment_in_input = head_mode == "single"
        self.d_slice = d_slice
        self.d_joint = d_joint
        self.gnn = SliceGNNEncoder(
            d_node_init=d_node_init, d_hidden=d_hidden, d_slice=d_slice
        )
        self.ajcc_emb = nn.Embedding(n_ajcc_stages, d_ajcc_emb)
        nn.init.normal_(self.ajcc_emb.weight, mean=0.0, std=0.1)

        # 切片池化层（消融对象，回应审稿意见 8）
        if pooling == "attention":
            self.attn_V = nn.Linear(d_slice, d_slice)
            self.attn_w = nn.Linear(d_slice, 1)
            nn.init.xavier_normal_(self.attn_V.weight, gain=1.0)
            nn.init.zeros_(self.attn_V.bias)
            nn.init.xavier_normal_(self.attn_w.weight, gain=1.0)
            nn.init.zeros_(self.attn_w.bias)
        elif pooling == "lstm":
            self.lstm = nn.LSTM(
                d_slice, d_slice // 2, bidirectional=True, batch_first=True
            )
            self.lstm_proj = nn.Linear(d_slice, d_slice)
            nn.init.xavier_normal_(self.lstm_proj.weight, gain=1.0)
            nn.init.zeros_(self.lstm_proj.bias)

        # 临床维度：单头（S-learner）模式下 treatment 进入输入
        d_cli = d_ajcc_emb + 1 + (1 if self.treatment_in_input else 0)
        self.W_img = nn.Linear(d_slice, d_joint)
        self.W_cli = nn.Linear(d_cli, d_joint)
        self.W_gate = nn.Linear(d_cli, d_joint)
        self.fusion_proj = nn.Linear(2 * d_joint, d_joint)  # concat 模式用
        self.ln = nn.LayerNorm(d_joint)
        for m in (self.W_img, self.W_cli, self.W_gate, self.fusion_proj):
            nn.init.xavier_normal_(m.weight, gain=1.0)
            nn.init.zeros_(m.bias)

        self.survival = DualHeadCausalSurvival(
            d_in=d_joint, d_hidden=d_hidden, head_hidden=head_hidden
        )

    def _pool_slices(self, embs_t: torch.Tensor) -> torch.Tensor:
        """embs_t: (K, d_slice) → g_p: (d_slice,)。"""
        if self.pooling == "mean":
            return embs_t.mean(dim=0)
        if self.pooling == "attention":
            h = torch.tanh(self.attn_V(embs_t))  # (K, d_slice)
            a = self.attn_w(h).squeeze(-1)  # (K,)
            a = torch.softmax(a, dim=0)
            return (embs_t * a.unsqueeze(-1)).sum(dim=0)
        # lstm：双向 LSTM 编码切片序列，再均值汇总 + 投影
        out, _ = self.lstm(embs_t.unsqueeze(0))  # (1, K, d_slice)
        return self.lstm_proj(out[0].mean(dim=0))

    def forward_patient(
        self,
        slice_tensors: List[Tuple[torch.Tensor, torch.Tensor]],
        ajcc: int,
        age: float,
        treatment: int = 0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        单患者前向。

        Args:
            slice_tensors: [(node_feat (N,20), edge_index (2,E)), ...]（已在目标设备上，
                           已按切片编号排序）
            ajcc: AJCC 分期（整数，作为可学习嵌入的索引）
            age: 原始年龄（岁）
            treatment: 治疗指示（head_mode="single" 时作为输入特征）

        Returns:
            (r0, r1, h): 两臂对数风险（0-D tensor）与共享编码器输出 h(d_hidden,)。
            head_mode="single" 时 r0 == r1（单头风险）。
        """
        if not slice_tensors:
            raise ValueError("患者无可用切片，无法前向")
        embs = [self.gnn(x, ei) for x, ei in slice_tensors]
        g_p = self._pool_slices(torch.stack(embs))  # (d_slice,)

        ajcc_idx = torch.tensor(ajcc, dtype=torch.long, device=g_p.device)
        age_norm = torch.tensor([age / 100.0], dtype=torch.float32, device=g_p.device)
        c_parts = [self.ajcc_emb(ajcc_idx), age_norm]
        if self.treatment_in_input:
            c_parts.append(
                torch.tensor([float(treatment)], dtype=torch.float32, device=g_p.device)
            )
        c = torch.cat(c_parts, dim=0)  # (d_cli,)

        u = self.W_img(g_p)
        v = self.W_cli(c)
        if self.fusion == "gated":
            gamma = torch.sigmoid(self.W_gate(c))
            z = self.ln(u * gamma + v + 0.5 * u * v)  # (d_joint,)
        else:  # concat + 线性投影
            z = self.ln(self.fusion_proj(torch.cat([u, v], dim=-1)))

        h = self.survival.encode(z.unsqueeze(0)).squeeze(0)  # (d_hidden,)
        if self.head_mode == "single":
            r = self.survival.head_0(h).squeeze(-1)  # 0-D
            return r, r, h
        r0 = self.survival.head_0(h).squeeze(-1)  # 0-D
        r1 = self.survival.head_1(h).squeeze(-1)  # 0-D
        return r0, r1, h


def _prepare_patient_graphs(
    graphs: Dict[str, Dict[str, Dict[str, Any]]],
    pid: str,
    device: torch.device,
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    """把某患者的切片图转为设备上的 [(node_feat, edge_index), ...] 列表（按切片编号排序）。"""
    slices = graphs[pid]
    out = []
    for sid in sorted(slices.keys(), key=_slice_sort_key):
        g = slices[sid]
        x = torch.from_numpy(g["node_feat_init_slice"]).float().to(device)
        ei = torch.from_numpy(g["edge_index"]).long().to(device)
        out.append((x, ei))
    return out


def _split_ids(common: List[str], seed: int = 42) -> Tuple[List[str], List[str], List[str]]:
    """复现 step5 的 70/15/15 患者级划分（sorted(common) + 固定种子置换）。"""
    common = sorted(common)
    np.random.seed(seed)
    perm = np.random.permutation(len(common))
    n = len(common)
    n_train = int(n * 0.7)
    n_val = int(n * 0.15)
    train_ids = [common[i] for i in perm[:n_train]]
    val_ids = [common[i] for i in perm[n_train : n_train + n_val]]
    test_ids = [common[i] for i in perm[n_train + n_val :]]
    return train_ids, val_ids, test_ids


def _risk_vectors(
    model: SGPPLEndToEnd,
    graphs: Dict[str, Dict[str, Dict[str, Any]]],
    ids: List[str],
    clinical: Dict[str, Dict[str, Any]],
    device: torch.device,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """无梯度计算一组患者的两臂风险，返回 (risk_factual, time, event)。"""
    model.eval()
    risks = []
    times = []
    events = []
    with torch.no_grad():
        for pid in ids:
            st = _prepare_patient_graphs(graphs, pid, device)
            r0, r1, _ = model.forward_patient(
                st, clinical[pid]["ajcc"], clinical[pid]["age"], clinical[pid]["youdao"]
            )
            rf = float(r1) if clinical[pid]["youdao"] == 1 else float(r0)
            risks.append(rf)
            times.append(clinical[pid]["deadtime"])
            events.append(clinical[pid]["event"])
    return (
        np.asarray(risks, dtype=np.float64),
        np.asarray(times, dtype=np.float64),
        np.asarray(events, dtype=np.int32),
    )


def _counterfactual_results(
    model: SGPPLEndToEnd,
    graphs: Dict[str, Dict[str, Dict[str, Any]]],
    ids: List[str],
    clinical: Dict[str, Dict[str, Any]],
    device: torch.device,
    train_times: np.ndarray,
    train_events: np.ndarray,
    train_risks: np.ndarray,
) -> List[Dict[str, Any]]:
    """对指定患者做反事实推理，返回与 step6 兼容的结果列表。"""
    times_grid, H0 = breslow_baseline_hazard(train_times, train_events, train_risks)
    model.eval()
    results = []
    with torch.no_grad():
        for pid in ids:
            st = _prepare_patient_graphs(graphs, pid, device)
            r0, r1, _ = model.forward_patient(
                st, clinical[pid]["ajcc"], clinical[pid]["age"], clinical[pid]["youdao"]
            )
            r0 = float(r0)
            r1 = float(r1)
            youdao = clinical[pid]["youdao"]
            fact_risk = r1 if youdao == 1 else r0
            cf_risk = r0 if youdao == 1 else r1
            S_fact = risk_to_survival(fact_risk, times_grid, H0)
            S_cf = risk_to_survival(cf_risk, times_grid, H0)
            rmst_fact = compute_rmst(times_grid, S_fact, RMST_TAU_MONTHS)
            rmst_cf = compute_rmst(times_grid, S_cf, RMST_TAU_MONTHS)
            ite = _ite_relative_rmst(rmst_cf, rmst_fact)
            results.append(
                {
                    "patient_id": pid,
                    "youdao": youdao,
                    "fact_risk": fact_risk,
                    "counterfact_risk": cf_risk,
                    "S_factual": S_fact,
                    "S_counterfactual": S_cf,
                    "delta_S": S_cf - S_fact,
                    "times": times_grid,
                    "rmst_factual": rmst_fact,
                    "rmst_counterfactual": rmst_cf,
                    "rmst_tau_months": RMST_TAU_MONTHS,
                    "ITE": ite,
                }
            )
    return results


def _fit_end_to_end(
    model: SGPPLEndToEnd,
    graphs: Dict[str, Dict[str, Dict[str, Any]]],
    clinical: Dict[str, Dict[str, Any]],
    train_ids: List[str],
    val_ids: List[str],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    balance_reg: float,
    lr_patience: int,
    lr_factor: float,
    verbose: bool = True,
) -> Tuple[int, float, float]:
    """训练端到端模型一轮（按验证集 C-index 选优），返回 (best_epoch, best_val_cidx, final_loss)。"""
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=lr_factor, patience=lr_patience, min_lr=1e-6
    )
    best_val_cidx = -1.0
    best_state = None
    best_epoch = 0
    final_loss = 0.0
    for epoch in range(epochs):
        model.train()
        risk_list: List[torch.Tensor] = []
        h_list: List[torch.Tensor] = []
        for pid in train_ids:
            st = _prepare_patient_graphs(graphs, pid, device)
            r0, r1, h = model.forward_patient(
                st, clinical[pid]["ajcc"], clinical[pid]["age"], clinical[pid]["youdao"]
            )
            rf = r1 if clinical[pid]["youdao"] == 1 else r0
            risk_list.append(rf)
            h_list.append(h)

        risk_t = torch.stack(risk_list)
        time_t = torch.tensor(
            [clinical[p]["deadtime"] for p in train_ids], dtype=torch.float32, device=device
        )
        event_t = torch.tensor(
            [clinical[p]["event"] for p in train_ids], dtype=torch.float32, device=device
        )
        loss = cox_partial_likelihood(risk_t, time_t, event_t)

        if balance_reg > 0:
            h_t = torch.stack(h_list)
            mask0 = torch.tensor(
                [clinical[p]["youdao"] == 0 for p in train_ids], device=device
            )
            h0 = h_t[mask0].mean(dim=0)
            h1 = h_t[~mask0].mean(dim=0)
            loss = loss + balance_reg * nn.functional.mse_loss(h0, h1)

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        scheduler.step(loss.item())
        final_loss = loss.item()

        val_cidx = None
        if val_ids:
            v_risk, v_time, v_event = _risk_vectors(model, graphs, val_ids, clinical, device)
            val_cidx = compute_c_index(v_risk, v_time, v_event)
            if val_cidx > best_val_cidx:
                best_val_cidx = val_cidx
                best_epoch = epoch + 1
                best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if verbose and ((epoch + 1) % max(1, epochs // 10) == 0 or epoch == 0):
            msg = f"Epoch {epoch+1}/{epochs}, loss={loss.item():.4f}, lr={optimizer.param_groups[0]['lr']:.2e}"
            if val_cidx is not None:
                msg += f", val_C-index={val_cidx:.4f}"
            print(msg)

    if best_state is not None:
        model.load_state_dict(best_state)
    return best_epoch, best_val_cidx, final_loss


def _bootstrap_ite_patient_level_e2e(
    graphs: Dict[str, Dict[str, Dict[str, Any]]],
    clinical: Dict[str, Dict[str, Any]],
    train_ids: List[str],
    eval_ids: List[str],
    device: torch.device,
    n_bootstrap: int = 200,
    seed: int = 42,
    bootstrap_epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    balance_reg: float = 0.0,
    lr_patience: int = 10,
    lr_factor: float = 0.5,
    head_hidden: int = 32,
    pooling: str = "mean",
    fusion: str = "gated",
    head_mode: str = "dual",
    warm_start_state: Optional[Dict[str, Any]] = None,
    verbose: bool = True,
) -> np.ndarray:
    """患者级 bootstrap（端到端模型）：重采样训练患者 → 重拟合 → 重算每例 ITE。返回 (n_eval, B)。

    热启动：每次 bootstrap 用主模型权重初始化（warm_start_state），仅做少量轮微调，
    故 bootstrap_epochs 可设较小（默认 30）；重拟合不做早停（避免评估集信息泄漏），
    固定 bootstrap_epochs 轮。
    """
    rng = np.random.default_rng(seed)
    n_train = len(train_ids)
    n_eval = len(eval_ids)
    ites = np.zeros((n_eval, n_bootstrap), dtype=np.float64)
    for b in range(n_bootstrap):
        idx = rng.integers(0, n_train, size=n_train)
        bs_train_ids = [train_ids[i] for i in idx]

        torch.manual_seed(seed + b)
        np.random.seed(seed + b)
        model = SGPPLEndToEnd(
            head_hidden=head_hidden, pooling=pooling, fusion=fusion, head_mode=head_mode
        ).to(device)
        if warm_start_state is not None:
            model.load_state_dict(warm_start_state)
        _fit_end_to_end(
            model, graphs, clinical, bs_train_ids, [], device,
            epochs=bootstrap_epochs, lr=lr, weight_decay=weight_decay,
            balance_reg=balance_reg, lr_patience=lr_patience, lr_factor=lr_factor,
            verbose=False,
        )

        b_risks, b_times, b_events = _risk_vectors(
            model, graphs, bs_train_ids, clinical, device
        )
        times_grid, H0 = breslow_baseline_hazard(b_times, b_events, b_risks)

        with torch.no_grad():
            for j, pid in enumerate(eval_ids):
                st = _prepare_patient_graphs(graphs, pid, device)
                r0, r1, _ = model.forward_patient(
                    st, clinical[pid]["ajcc"], clinical[pid]["age"], clinical[pid]["youdao"]
                )
                r0 = float(r0)
                r1 = float(r1)
                youdao = clinical[pid]["youdao"]
                fact = r1 if youdao == 1 else r0
                cf = r0 if youdao == 1 else r1
                S_f = risk_to_survival(fact, times_grid, H0)
                S_cf = risk_to_survival(cf, times_grid, H0)
                rmst_f = compute_rmst(times_grid, S_f, RMST_TAU_MONTHS)
                rmst_c = compute_rmst(times_grid, S_cf, RMST_TAU_MONTHS)
                ites[j, b] = _ite_relative_rmst(rmst_c, rmst_f)

        if verbose:
            print(f"  患者级 bootstrap {b + 1}/{n_bootstrap} 完成")
    return ites


def run_end_to_end_step6(
    step2_pkl: str,
    clinical_csv: str,
    output_dir: str,
    epochs: int = 600,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    balance_reg: float = 0.0,
    n_bootstrap: int = 200,
    seed: int = 42,
    inference_all: bool = False,
    lr_patience: int = 15,
    lr_factor: float = 0.5,
    head_hidden: int = 32,
    device: Optional[torch.device] = None,
    bootstrap_method: str = "patient_level",
    bootstrap_epochs: int = 100,
    pooling: str = "mean",
    fusion: str = "gated",
    head_mode: str = "dual",
    split_seed: Optional[int] = None,
) -> Dict[str, Any]:
    """
    端到端训练并反事实推理。输出与 step6 兼容的
    step6_model.pt / step6_counterfactual_results.pkl / step6_eval_metrics.json，
    另存完整模型 end_to_end_model.pt。

    bootstrap_method: "patient_level"（默认，重采样患者 + 重拟合模型）或
                      "time_grid"（快速近似）或 "none"。
    bootstrap_epochs: 患者级 bootstrap 中每次重拟合模型的训练轮数（热启动微调，默认 30）。
    pooling: 切片池化方式 "mean"/"attention"/"lstm"（消融对象，回应审稿意见 8）。
    fusion:  "gated"（默认，交叉门控）或 "concat"（消融表 w/ Concat）。
    head_mode: "dual"（默认，双头）或 "single"（消融表 Single-head：treatment 作输入）。
    split_seed: 数据划分种子；None 时用 seed（保持原行为）。多 seed 稳定性评估时
                固定 split_seed=42 以保证所有 seed 用同一批 train/val/test 患者，
                仅模型初始化随 seed 变化。
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    with open(step2_pkl, "rb") as f:
        graphs = pickle.load(f)
    clinical = load_clinical_csv(clinical_csv)

    common = sorted(set(clinical.keys()) & set(graphs.keys()))
    if not common:
        raise ValueError("step2 图数据与临床数据无交集患者")

    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    effective_split_seed = seed if split_seed is None else split_seed
    train_ids, val_ids, test_ids = _split_ids(common, seed=effective_split_seed)
    print(
        f"数据划分: 训练 {len(train_ids)} 例, 验证 {len(val_ids)} 例, "
        f"测试 {len(test_ids)} 例（共 {len(common)} 例）"
    )

    model = SGPPLEndToEnd(
        head_hidden=head_hidden, pooling=pooling, fusion=fusion, head_mode=head_mode
    ).to(device)
    best_epoch, best_val_cidx, final_loss = _fit_end_to_end(
        model, graphs, clinical, train_ids, val_ids, device,
        epochs=epochs, lr=lr, weight_decay=weight_decay,
        balance_reg=balance_reg, lr_patience=lr_patience, lr_factor=lr_factor,
        verbose=True,
    )
    if best_epoch > 0:
        print(f"已加载验证集 C-index 最优模型 (epoch={best_epoch}, val_C-index={best_val_cidx:.4f})")

    # 训练集风险 → Breslow 基线
    train_risks, train_times, train_events = _risk_vectors(
        model, graphs, train_ids, clinical, device
    )

    # 评估集：默认独立测试集（test），验证集仅用于训练中的早停选优。
    # 报告验证集指标会把“选优集”误当“评估集”，导致 C-index 乐观（过拟合验证集）。
    eval_data = test_ids if test_ids else val_ids
    eval_split = "test" if test_ids else "validation"
    inference_ids = common if inference_all else eval_data
    if inference_all:
        print(f"正在进行反事实推理（全部 {len(inference_ids)} 例）...")
    else:
        print(f"正在进行反事实推理（{eval_split}，共 {len(inference_ids)} 例）...")
    results = _counterfactual_results(
        model, graphs, inference_ids, clinical, device,
        train_times, train_events, train_risks,
    )
    if n_bootstrap > 0 and bootstrap_method != "none":
        if bootstrap_method == "patient_level":
            print(
                f"正在进行患者级 bootstrap (n={n_bootstrap}, 每次重拟合 {bootstrap_epochs} epochs) "
                f"估计 ITE 置信区间与 P 值..."
            )
            ites_boot = _bootstrap_ite_patient_level_e2e(
                graphs, clinical, train_ids, inference_ids, device,
                n_bootstrap=n_bootstrap, seed=seed, bootstrap_epochs=bootstrap_epochs,
                lr=lr, weight_decay=weight_decay, balance_reg=balance_reg,
                lr_patience=lr_patience, lr_factor=lr_factor, head_hidden=head_hidden,
                pooling=pooling, fusion=fusion, head_mode=head_mode,
                warm_start_state={k: v.cpu() for k, v in model.state_dict().items()},
            )
            for j, pid in enumerate(inference_ids):
                arr = ites_boot[j]
                ci_low, ci_high, p_val = _percentile_ci_pvalue(arr)
                for r in results:
                    if r["patient_id"] == pid:
                        r.update({
                            "ITE_bootstrap_mean": float(arr.mean()),
                            "ITE_bootstrap_std": float(arr.std(ddof=1)) if n_bootstrap > 1 else 0.0,
                            "ITE_ci_low": ci_low,
                            "ITE_ci_high": ci_high,
                            "ITE_pvalue": p_val,
                            "bootstrap_method": "patient_level",
                            "n_bootstrap": int(n_bootstrap),
                        })
                        break
            metrics_boot = {
                "bootstrap_method": bootstrap_method,
                "n_bootstrap": int(n_bootstrap),
                "bootstrap_epochs": int(bootstrap_epochs),
            }
        elif bootstrap_method == "time_grid":
            print(f"正在进行时间网格 bootstrap (n={n_bootstrap})（快速近似）...")
            results = bootstrap_ite_time_grid(results, n_bootstrap=n_bootstrap, seed=seed)
            metrics_boot = {"bootstrap_method": bootstrap_method, "n_bootstrap": int(n_bootstrap)}
        else:
            raise ValueError(
                f"bootstrap_method 须为 'patient_level'/'time_grid'/'none'，收到: {bootstrap_method}"
            )
    else:
        print("跳过 bootstrap，不写入 ITE 置信区间与 P 值")
        metrics_boot = {"bootstrap_method": "none", "n_bootstrap": 0}

    # 评估指标（基于 eval split）
    result_by_pid = {r["patient_id"]: r for r in results}
    eval_pids = [p for p in eval_data if p in result_by_pid]
    eval_results = [result_by_pid[p] for p in eval_pids]
    eval_rows = [
        {"patient_id": p, "deadtime": clinical[p]["deadtime"], "event": clinical[p]["event"]}
        for p in eval_pids
    ]
    risk_factual = np.array([r["fact_risk"] for r in eval_results])
    time_arr = np.array([clinical[p]["deadtime"] for p in eval_pids])
    event_arr = np.array([clinical[p]["event"] for p in eval_pids])
    c_index = compute_c_index(risk_factual, time_arr, event_arr)
    ibs_info = compute_integrated_brier_score(eval_results, eval_rows)
    metrics = {
        "c_index": float(c_index),
        "n_total": len(eval_rows),
        "n_inference": len(results),
        "eval_split": eval_split,
        "final_loss": float(final_loss),
        "n_train": len(train_ids),
        "best_epoch": best_epoch if best_epoch > 0 else None,
        "best_val_c_index": float(best_val_cidx) if best_epoch > 0 else None,
        "integrated_brier_score": ibs_info.get("integrated_brier_score"),
        "ibs_t_max_months": ibs_info.get("ibs_t_max_months"),
        "ibs_trapezoid_n_points": ibs_info.get("ibs_trapezoid_n_points"),
        "bootstrap": metrics_boot,
        "pooling": pooling,
        "fusion": fusion,
        "head_mode": head_mode,
    }

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": model.state_dict(),
            "config": {
                "head_hidden": head_hidden,
                "pooling": pooling,
                "fusion": fusion,
                "head_mode": head_mode,
            },
        },
        output_dir / "end_to_end_model.pt",
    )
    # step6 兼容文件：仅双头部分的权重，供 step7 / 现有归因脚本加载
    torch.save(
        {"state_dict": model.survival.state_dict(), "d_joint": D_JOINT},
        output_dir / "step6_model.pt",
    )
    with open(output_dir / "step6_counterfactual_results.pkl", "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(output_dir / "step6_eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 50)
    print("端到端训练评估报告")
    print("=" * 50)
    print(f"  C-index:        {metrics['c_index']:.4f}")
    ibs = metrics.get("integrated_brier_score")
    if ibs is not None:
        print(f"  IBS:            {ibs:.6f}")
    print(f"  训练集样本数:   {metrics['n_train']}")
    print(f"  评估集样本数:   {metrics['n_total']}（{eval_split}）")
    print(f"  最终 loss:      {metrics['final_loss']:.4f}")
    print("=" * 50)
    print(f"已保存到 {output_dir}")

    return {
        "model": model,
        "results": results,
        "metrics": metrics,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "test_ids": test_ids,
    }


def main():
    parser = argparse.ArgumentParser(description="端到端训练 SP-HAA + DH-CaS")
    parser.add_argument("--step2_output", default="./output/step2", help="第二步输出目录（含 step2_slice_graphs.pkl）")
    parser.add_argument("--clinical", required=True, help="临床 CSV 路径（含 dead 或 event 列）")
    parser.add_argument("--output", default="./output/step6", help="输出目录")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--balance_reg", type=float, default=0.0)
    parser.add_argument("--n_bootstrap", type=int, default=200)
    parser.add_argument(
        "--bootstrap_method",
        choices=["patient_level", "time_grid", "none"],
        default="patient_level",
        help="bootstrap 方式：patient_level=重采样患者+重拟合模型（默认）；"
        "time_grid=快速近似；none=跳过",
    )
    parser.add_argument(
        "--bootstrap_epochs",
        type=int,
        default=30,
        help="患者级 bootstrap 中每次重拟合模型的训练轮数（热启动微调，默认 30）",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_seed",
        type=int,
        default=None,
        help="数据划分种子；None 时随 --seed 变。多 seed 稳定性评估时固定为 42",
    )
    parser.add_argument("--inference_all", action="store_true")
    parser.add_argument("--head_hidden", type=int, default=32)
    parser.add_argument(
        "--pooling",
        choices=["mean", "attention", "lstm"],
        default="mean",
        help="切片池化方式（消融对象，回应审稿意见 8）",
    )
    parser.add_argument(
        "--fusion",
        choices=["gated", "concat"],
        default="gated",
        help="融合方式：gated=交叉门控（默认）；concat=拼接+线性投影（消融表 w/ Concat）",
    )
    parser.add_argument(
        "--head_mode",
        choices=["dual", "single"],
        default="dual",
        help="生存头：dual=双头（默认）；single=单头 S-learner（treatment 作输入）",
    )
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    step2_pkl = Path(args.step2_output) / "step2_slice_graphs.pkl"
    if not step2_pkl.exists():
        print(f"错误：未找到 {step2_pkl}，请先运行 step2")
        return

    device = torch.device(args.device) if args.device else None
    run_end_to_end_step6(
        step2_pkl=str(step2_pkl),
        clinical_csv=args.clinical,
        output_dir=args.output,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        balance_reg=args.balance_reg,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
        inference_all=args.inference_all,
        head_hidden=args.head_hidden,
        device=device,
        bootstrap_method=args.bootstrap_method,
        bootstrap_epochs=args.bootstrap_epochs,
        pooling=args.pooling,
        fusion=args.fusion,
        head_mode=args.head_mode,
        split_seed=args.split_seed,
    )
    print("端到端训练完成。")


if __name__ == "__main__":
    main()
