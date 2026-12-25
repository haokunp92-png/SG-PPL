"""
从已保存的对比实验模型重新计算 test 风险分数，导出 .npy，
供 run_statistics.py 做 bootstrap CI / 配对检验。

输入：
  - DeepSurv / Cox / T-learner / SurvITE : {tag}_model.pt（state_dict + d_in）
  - CSF                                : {tag}_model.pkl（pickle 的 CausalSurvivalForest）
  - Ours (DH-CaS)                      : step6_counterfactual_results.pkl（含 fact_risk）

用法（Experience/ 目录下）::

    python -m comparative.export_risks \
        --step4_output ../../Main/output-NPC535/end_to_end_feats \
        --step5_output ../../Main/output-NPC535/step5 \
        --clinical ../../Dataset/NPC-535/NPC-535.csv \
        --model_dir ./output/comparative \
        --tags fcn_cox,fcn_deepsurv,fcn_tlearner,fcn_survite,fcn_csf \
        --ours_results ../../Main/output-NPC535/step6_full_seed46/step6_counterfactual_results.pkl \
        --output ./output/risks

输出（--output 下）:
  {tag}_test_risk.npy / ours_test_risk.npy / test_time.npy / test_event.npy
"""

from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

_MAIN = Path(__file__).resolve().parents[2] / "Main"
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from .data import build_dataset
from .deepsurv import DeepSurv, DEFAULT_DROPOUT, DEFAULT_HIDDEN
from .cox import CoxLinear
from .tlearner import TLearner
from .survite import SurvITE

from pipeline.step5_clinical_fusion import load_clinical_csv  # noqa: E402


def _tensor(X: np.ndarray, device: torch.device) -> torch.Tensor:
    return torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)


def _model_kind(model_dir: Path, tag: str) -> str:
    p = model_dir / f"{tag}_metrics.json"
    if p.exists():
        with open(p, encoding="utf-8") as f:
            m = json.load(f)
        kind = m.get("model")
        if kind:
            return str(kind)
    if "tlearner" in tag:
        return "tlearner"
    if "survite" in tag:
        return "survite"
    if "csf" in tag:
        return "causal_survival_forest"
    if "cox" in tag:
        return "cox"
    return "deepsurv"


def export_baseline_test_risk(
    dataset,
    model_dir: Path,
    tags: List[str],
    device: torch.device,
) -> Dict[str, np.ndarray]:
    out: Dict[str, np.ndarray] = {}
    test_idx = dataset.split["test"]
    for tag in tags:
        pt_path = model_dir / f"{tag}_model.pt"
        pkl_path = model_dir / f"{tag}_model.pkl"
        kind = _model_kind(model_dir, tag)

        if kind == "causal_survival_forest" and pkl_path.exists():
            with open(pkl_path, "rb") as f:
                csf = pickle.load(f)
            out[tag] = csf.predict_risk(
                np.asarray(dataset.X[test_idx], dtype=np.float64),
                np.asarray(dataset.youdao[test_idx], dtype=np.int64),
            )
            print(f"  {tag} (csf, pickle): OK")
            continue

        if not pt_path.exists():
            print(f"  [warn] 未找到 {pt_path}，跳过 {tag}")
            continue

        ckpt = torch.load(pt_path, map_location="cpu")
        state = ckpt["state_dict"]

        if kind == "cox":
            model = CoxLinear(d_in=int(ckpt["d_in"])).to(device)
            model.load_state_dict(state)
            model.eval()

            def risk_fn(X, y):
                with torch.no_grad():
                    return model(_tensor(X, device)).cpu().numpy().astype(np.float64)

        elif kind == "tlearner":
            base = "deepsurv"
            mp = model_dir / f"{tag}_metrics.json"
            if mp.exists():
                base = json.loads(mp.read_text(encoding="utf-8")).get("base_learner", "deepsurv")
            if base == "cox":
                m0, m1 = CoxLinear(dataset.d_in), CoxLinear(dataset.d_in)
            else:
                m0 = DeepSurv(dataset.d_in, hidden=DEFAULT_HIDDEN, dropout=DEFAULT_DROPOUT)
                m1 = DeepSurv(dataset.d_in, hidden=DEFAULT_HIDDEN, dropout=DEFAULT_DROPOUT)
            model = TLearner(m0, m1).to(device)
            model.load_state_dict(state)
            model.eval()

            def risk_fn(X, y):
                with torch.no_grad():
                    x = _tensor(X, device)
                    yy = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
                    return model.factual_risk(x, yy, centered=True).cpu().numpy().astype(np.float64)

        elif kind == "survite":
            model = SurvITE(dataset.d_in, hidden=DEFAULT_HIDDEN, dropout=DEFAULT_DROPOUT).to(device)
            model.load_state_dict(state)
            model.eval()

            def risk_fn(X, y):
                with torch.no_grad():
                    x = _tensor(X, device)
                    yy = torch.from_numpy(np.asarray(y, dtype=np.int64)).to(device)
                    return model.factual_risk(x, yy).cpu().numpy().astype(np.float64)

        else:  # deepsurv
            model = DeepSurv(dataset.d_in, hidden=DEFAULT_HIDDEN, dropout=DEFAULT_DROPOUT).to(device)
            model.load_state_dict(state)
            model.eval()

            def risk_fn(X, y):
                with torch.no_grad():
                    return model(_tensor(X, device)).cpu().numpy().astype(np.float64)

        out[tag] = risk_fn(dataset.X[test_idx], dataset.youdao[test_idx])
        print(f"  {tag} ({kind}): OK")
    return out


def export_ours_test_risk(dataset, results_pkl: Path) -> np.ndarray:
    """从 counterfactual_results.pkl 读 fact_risk，按 test 患者顺序对齐。"""
    with open(results_pkl, "rb") as f:
        results = pickle.load(f)
    fact_by_pid = {r["patient_id"]: float(r["fact_risk"]) for r in results}

    test_ids = [dataset.patient_ids[i] for i in dataset.split["test"]]
    missing = [p for p in test_ids if p not in fact_by_pid]
    if missing:
        print(f"  [warn] counterfactual results 缺少 {len(missing)} 例 test 患者，例如 {missing[:3]}")
    risk = np.asarray(
        [fact_by_pid.get(p, np.nan) for p in test_ids], dtype=np.float64
    )
    if np.isnan(risk).any():
        raise ValueError("counterfactual results 未覆盖全部 test 患者，请核对 eval 划分是否一致")
    return risk


def main() -> None:
    parser = argparse.ArgumentParser(description="导出各模型 test 风险分数（供统计检验）")
    parser.add_argument("--step4_output", required=True, help="端到端 g_p 特征目录")
    parser.add_argument("--step5_output", default=None, help="复用主流水线划分")
    parser.add_argument("--clinical", required=True, help="临床 CSV")
    parser.add_argument("--model_dir", required=True, help="baseline 模型与指标目录")
    parser.add_argument("--tags", default="cox,deepsurv,tlearner,survite,csf", help="逗号分隔的 baseline tag")
    parser.add_argument("--ours_results", required=True, help="ours 的 step6_counterfactual_results.pkl")
    parser.add_argument("--output", required=True, help="risk .npy 输出目录")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    dataset = build_dataset(
        step4_output=args.step4_output,
        clinical_csv=args.clinical,
        step5_output=args.step5_output,
        input_mode="concat",
        seed=42,
    )
    print(f"数据集: {dataset.describe()}")

    tags = [t.strip() for t in args.tags.split(",") if t.strip()]
    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("导出 baselines test 风险...")
    risks = export_baseline_test_risk(dataset, Path(args.model_dir), tags, device)

    print("导出 Ours (DH-CaS) test 风险...")
    risks["ours"] = export_ours_test_risk(dataset, Path(args.ours_results))

    for tag, r in risks.items():
        np.save(out_dir / f"{tag}_test_risk.npy", r)

    test_idx = dataset.split["test"]
    np.save(out_dir / "test_time.npy", dataset.time[test_idx].astype(np.float64))
    np.save(out_dir / "test_event.npy", dataset.event[test_idx].astype(np.int32))

    print("\n导出完成:")
    for tag, r in risks.items():
        print(f"  {tag}: test risk {r.shape}")
    print(f"  time/event: test {len(test_idx)} 例")
    print(f"已保存到 {out_dir}")


if __name__ == "__main__":
    main()
