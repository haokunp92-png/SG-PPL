"""
只评估已保存的端到端模型（不重新训练）。

加载 end_to_end_model.pt，复现与训练一致的 train/val/test 划分，在**独立测试集**上
计算 C-index、IBS 与反事实结果，并可选跑患者级 bootstrap（热启动）。

用法（Main/ 目录下）::

    python run_evaluate_saved.py \
        --step2_output ./output/npc535/step2 --clinical ../Dataset/NPC-535/NPC-535.csv \
        --model_dir ./output/npc535/step6 --output ./output/npc535/step6 --inference_all

说明：--output 与 --model_dir 相同时会覆盖 step6_counterfactual_results.pkl /
step6_eval_metrics.json；建议评估时 --n_bootstrap 0 先快速验证测试集指标，
确认无误后再补 bootstrap。
"""

import argparse
import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from .end_to_end import (
    SGPPLEndToEnd,
    _bootstrap_ite_patient_level_e2e,
    _counterfactual_results,
    _percentile_ci_pvalue,
    _prepare_patient_graphs,
    _risk_vectors,
    _split_ids,
)
from .step5_clinical_fusion import load_clinical_csv
from .step6_causal_model import compute_c_index, compute_integrated_brier_score


def evaluate_saved_model(
    step2_pkl: str,
    clinical_csv: str,
    model_dir: str,
    output_dir: str,
    seed: int = 42,
    inference_all: bool = False,
    n_bootstrap: int = 0,
    bootstrap_epochs: int = 30,
    lr: float = 1e-3,
    weight_decay: float = 1e-5,
    balance_reg: float = 0.0,
    lr_patience: int = 10,
    lr_factor: float = 0.5,
    split_seed: Optional[int] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model_path = Path(model_dir) / "end_to_end_model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"未找到 {model_path}，请先训练端到端模型")

    ckpt = torch.load(model_path, map_location=device)
    cfg = ckpt.get("config") or {}
    head_hidden = int(cfg.get("head_hidden", 32))
    pooling = str(cfg.get("pooling", "mean"))
    fusion = str(cfg.get("fusion", "gated"))
    head_mode = str(cfg.get("head_mode", "dual"))
    model = SGPPLEndToEnd(
        head_hidden=head_hidden, pooling=pooling, fusion=fusion, head_mode=head_mode
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    print(
        f"已加载模型: {model_path} (pooling={pooling}, fusion={fusion}, head_mode={head_mode})"
    )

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
        f"划分复现: 训练 {len(train_ids)} 例, 验证 {len(val_ids)} 例, "
        f"测试 {len(test_ids)} 例（共 {len(common)} 例）"
    )

    # 训练集风险 → Breslow 基线
    train_risks, train_times, train_events = _risk_vectors(
        model, graphs, train_ids, clinical, device
    )

    # 评估集 = 独立测试集
    eval_data = test_ids if test_ids else val_ids
    eval_split = "test" if test_ids else "validation"
    inference_ids = common if inference_all else eval_data
    print(f"正在反事实推理（{eval_split}，共 {len(inference_ids)} 例）...")
    results = _counterfactual_results(
        model, graphs, inference_ids, clinical, device,
        train_times, train_events, train_risks,
    )

    if n_bootstrap > 0:
        print(
            f"正在进行患者级 bootstrap (n={n_bootstrap}, 每次热启动微调 {bootstrap_epochs} epochs)..."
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
            "bootstrap_method": "patient_level",
            "n_bootstrap": int(n_bootstrap),
            "bootstrap_epochs": int(bootstrap_epochs),
        }
    else:
        print("跳过 bootstrap（--n_bootstrap 0）")
        metrics_boot = {"bootstrap_method": "none", "n_bootstrap": 0}

    # 评估指标（基于独立测试集）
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
        "n_train": len(train_ids),
        "integrated_brier_score": ibs_info.get("integrated_brier_score"),
        "ibs_t_max_months": ibs_info.get("ibs_t_max_months"),
        "ibs_trapezoid_n_points": ibs_info.get("ibs_trapezoid_n_points"),
        "bootstrap": metrics_boot,
        "pooling": pooling,
        "fusion": fusion,
        "head_mode": head_mode,
        "evaluated_from": str(model_path),
        "note": "仅评估已保存权重，未重新训练",
    }

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "step6_counterfactual_results.pkl", "wb") as f:
        pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out_dir / "step6_eval_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("已保存模型的测试集评估")
    print("=" * 60)
    print(f"  C-index (test):  {c_index:.4f}")
    ibs = metrics.get("integrated_brier_score")
    if ibs is not None:
        print(f"  IBS (test):      {ibs:.6f}")
    print(f"  测试集样本数:    {len(eval_rows)}（{eval_split}）")
    print(f"  训练集样本数:    {len(train_ids)}")
    print("=" * 60)
    print(f"已保存到 {out_dir}")

    return metrics


def main():
    parser = argparse.ArgumentParser(description="只评估已保存的端到端模型（不重训）")
    parser.add_argument("--step2_output", required=True, help="step2 输出目录")
    parser.add_argument("--clinical", required=True, help="临床 CSV")
    parser.add_argument("--model_dir", required=True, help="含 end_to_end_model.pt 的目录")
    parser.add_argument("--output", required=True, help="输出目录（可同 --model_dir 覆盖）")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split_seed",
        type=int,
        default=None,
        help="数据划分种子；None 时随 --seed 变。须与训练时的 split_seed 一致",
    )
    parser.add_argument("--inference_all", action="store_true", help="对全部患者反事实推理")
    parser.add_argument("--n_bootstrap", type=int, default=0, help="患者级 bootstrap 次数（0=跳过）")
    parser.add_argument("--bootstrap_epochs", type=int, default=30, help="bootstrap 热启动微调轮数")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    step2_pkl = Path(args.step2_output) / "step2_slice_graphs.pkl"
    if not step2_pkl.exists():
        print(f"错误：未找到 {step2_pkl}")
        return

    device = torch.device(args.device) if args.device else None
    evaluate_saved_model(
        step2_pkl=str(step2_pkl),
        clinical_csv=args.clinical,
        model_dir=args.model_dir,
        output_dir=args.output,
        seed=args.seed,
        inference_all=args.inference_all,
        n_bootstrap=args.n_bootstrap,
        bootstrap_epochs=args.bootstrap_epochs,
        split_seed=args.split_seed,
        device=device,
    )
    print("评估完成。")


if __name__ == "__main__":
    main()
