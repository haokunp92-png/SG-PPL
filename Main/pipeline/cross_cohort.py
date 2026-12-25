"""
跨队列泛化实验（C6，回应审稿意见 6）。

用端到端模型（SP-HAA + DH-CaS）在一个队列上训练，在另一个时间上独立的队列上
测试，验证早队列训练的模型能否泛化到晚队列（及反向）。输出 C-index 与 IBS。

用法（Main/ 目录下）：
  python run_cross_cohort.py \
      --train_step2 ./output/npc535/step2 --train_clinical ./NPC-535.csv \
      --test_step2  ./output/npc373/step2 --test_clinical  ./NPC-373.csv \
      --output ./output/cross_535_to_373

反向：交换 train 与 test 路径即可。
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch

from .end_to_end import (
    SGPPLEndToEnd,
    _counterfactual_results,
    _fit_end_to_end,
    _risk_vectors,
    _split_ids,
)
from .step5_clinical_fusion import load_clinical_csv
from .step6_causal_model import compute_c_index, compute_integrated_brier_score


def _load_cohort(step2_pkl: str, clinical_csv: str):
    with open(step2_pkl, "rb") as f:
        graphs = pickle.load(f)
    clinical = load_clinical_csv(clinical_csv)
    common = sorted(set(clinical.keys()) & set(graphs.keys()))
    if not common:
        raise ValueError(f"step2 与临床无交集患者: {step2_pkl} / {clinical_csv}")
    return graphs, clinical, common


def run_cross_cohort(
    train_step2_pkl: str,
    train_clinical_csv: str,
    test_step2_pkl: str,
    test_clinical_csv: str,
    output_dir: str,
    epochs: int = 600,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    balance_reg: float = 0.0,
    lr_patience: int = 15,
    lr_factor: float = 0.5,
    head_hidden: int = 32,
    pooling: str = "mean",
    fusion: str = "gated",
    head_mode: str = "dual",
    seed: int = 42,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_graphs, train_clinical, train_common = _load_cohort(
        train_step2_pkl, train_clinical_csv
    )
    test_graphs, test_clinical, test_common = _load_cohort(
        test_step2_pkl, test_clinical_csv
    )

    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    # 训练队列内部划分：train 训练、val 早停；其 test 部分不参与
    train_ids, val_ids, _ = _split_ids(train_common, seed=seed)
    print(
        f"训练队列: {len(train_common)} 例（内部 train {len(train_ids)} / val {len(val_ids)}）; "
        f"外部测试队列: {len(test_common)} 例"
    )

    model = SGPPLEndToEnd(
        head_hidden=head_hidden, pooling=pooling, fusion=fusion, head_mode=head_mode
    ).to(device)
    best_epoch, best_val_cidx, final_loss = _fit_end_to_end(
        model, train_graphs, train_clinical, train_ids, val_ids, device,
        epochs=epochs, lr=lr, weight_decay=weight_decay,
        balance_reg=balance_reg, lr_patience=lr_patience, lr_factor=lr_factor,
        verbose=True,
    )

    # Breslow 基线用训练队列拟合
    train_risks, train_times, train_events = _risk_vectors(
        model, train_graphs, train_ids, train_clinical, device
    )

    # 外部队列评估：C-index（事实臂风险排序）
    test_risks, test_times, test_events = _risk_vectors(
        model, test_graphs, test_common, test_clinical, device
    )
    ext_c_index = compute_c_index(test_risks, test_times, test_events)

    # 外部队列反事实结果（用于 IBS 与 ITE）
    results = _counterfactual_results(
        model, test_graphs, test_common, test_clinical, device,
        train_times, train_events, train_risks,
    )
    test_rows = [
        {
            "patient_id": pid,
            "deadtime": test_clinical[pid]["deadtime"],
            "event": test_clinical[pid]["event"],
        }
        for pid in test_common
    ]
    ibs_info = compute_integrated_brier_score(results, test_rows)

    report = {
        "direction": {
            "train_cohort": Path(train_clinical_csv).stem,
            "test_cohort": Path(test_clinical_csv).stem,
        },
        "n_train": len(train_ids),
        "n_val": len(val_ids),
        "n_external_test": len(test_common),
        "n_events_external": int(test_events.sum()),
        "c_index_external": float(ext_c_index),
        "ibs_external": ibs_info.get("integrated_brier_score"),
        "ibs_t_max_months": ibs_info.get("ibs_t_max_months"),
        "ibs_trapezoid_n_points": ibs_info.get("ibs_trapezoid_n_points"),
        "best_epoch": best_epoch if best_epoch > 0 else None,
        "best_val_c_index": float(best_val_cidx) if best_epoch > 0 else None,
        "final_loss": float(final_loss),
        "pooling": pooling,
        "fusion": fusion,
        "head_mode": head_mode,
        "seed": int(seed),
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "cross_cohort_metrics.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    torch.save(
        {"state_dict": model.state_dict(), "config": {"head_hidden": head_hidden}},
        out_dir / "cross_cohort_model.pt",
    )
    with open(out_dir / "cross_cohort_results.pkl", "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)

    print("\n" + "=" * 60)
    print("跨队列泛化评估")
    print("=" * 60)
    print(f"  训练队列: {report['direction']['train_cohort']} ({len(train_ids)} train / {len(val_ids)} val)")
    print(f"  测试队列: {report['direction']['test_cohort']} ({len(test_common)} 例, 事件 {report['n_events_external']})")
    print(f"  外部 C-index:   {ext_c_index:.4f}")
    if report["ibs_external"] is not None:
        print(f"  外部 IBS:       {report['ibs_external']:.6f}")
    print(f"  内部 val C-index: {report['best_val_c_index']:.4f} (epoch {report['best_epoch']})" if report["best_val_c_index"] is not None else "  内部 val C-index: n/a")
    print("=" * 60)
    print(f"报告已保存: {out_dir / 'cross_cohort_metrics.json'}")

    return report


def main():
    parser = argparse.ArgumentParser(description="跨队列泛化实验（意见 6）")
    parser.add_argument("--train_step2", required=True, help="训练队列 step2 输出目录")
    parser.add_argument("--train_clinical", required=True, help="训练队列临床 CSV")
    parser.add_argument("--test_step2", required=True, help="测试队列 step2 输出目录")
    parser.add_argument("--test_clinical", required=True, help="测试队列临床 CSV")
    parser.add_argument("--output", default="./output/cross_cohort", help="输出目录")
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--balance_reg", type=float, default=0.0)
    parser.add_argument("--head_hidden", type=int, default=32)
    parser.add_argument(
        "--pooling",
        choices=["mean", "attention", "lstm"],
        default="mean",
        help="切片池化方式（与端到端消融一致）",
    )
    parser.add_argument(
        "--fusion",
        choices=["gated", "concat"],
        default="gated",
        help="融合方式（与端到端消融一致）",
    )
    parser.add_argument(
        "--head_mode",
        choices=["dual", "single"],
        default="dual",
        help="生存头模式（与端到端消融一致）",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    train_pkl = Path(args.train_step2) / "step2_slice_graphs.pkl"
    test_pkl = Path(args.test_step2) / "step2_slice_graphs.pkl"
    for p in (train_pkl, test_pkl):
        if not p.exists():
            print(f"错误：未找到 {p}，请先对该队列运行 step2")
            return

    device = torch.device(args.device) if args.device else None
    run_cross_cohort(
        train_step2_pkl=str(train_pkl),
        train_clinical_csv=args.train_clinical,
        test_step2_pkl=str(test_pkl),
        test_clinical_csv=args.test_clinical,
        output_dir=args.output,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        balance_reg=args.balance_reg,
        head_hidden=args.head_hidden,
        pooling=args.pooling,
        fusion=args.fusion,
        head_mode=args.head_mode,
        seed=args.seed,
        device=device,
    )
    print("跨队列实验完成。")


if __name__ == "__main__":
    main()
