"""
统计比较入口：对一组模型在测试集上的风险分数做 bootstrap C-index 区间、
两两配对检验，以及（若提供训练集风险）校准表与决策曲线分析。

纯 numpy，无 torch 依赖。输入为各模型已保存的 test 风险 .npy 文件。

用法（Exper/ 目录下）::

    python -m comparative.run_statistics \
        --risks ./out/modelA_test_risk.npy ./out/modelB_test_risk.npy \
        --names modelA,modelB \
        --time_npy ./out/test_time.npy --event_npy ./out/test_event.npy \
        --train_risk_npy ./out/modelA_train_risk.npy \
        --train_time_npy ./out/train_time.npy --train_event_npy ./out/train_event.npy \
        --output ./out/statistics.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import numpy as np

from .statistics import (
    bootstrap_c_index,
    decision_curve_analysis,
    paired_c_index_test,
    survival_calibration,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="统计比较与临床效用分析（意见 9）")
    parser.add_argument("--risks", nargs="+", required=True, help="各模型 test 风险 .npy（可多个）")
    parser.add_argument("--names", default=None, help="模型名，逗号分隔；默认按文件主名")
    parser.add_argument("--time_npy", required=True, help="测试集 time .npy")
    parser.add_argument("--event_npy", required=True, help="测试集 event .npy")
    parser.add_argument("--train_risk_npy", nargs="+", default=None, help="各模型训练集风险 .npy（供 DCA/校准）")
    parser.add_argument("--train_time_npy", default=None, help="训练集 time .npy")
    parser.add_argument("--train_event_npy", default=None, help="训练集 event .npy")
    parser.add_argument("--t_eval", type=float, default=60.0, help="DCA/校准的评估时间点（月）")
    parser.add_argument("--n_bootstrap", type=int, default=1000, help="bootstrap 次数")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", default="./statistics.json", help="输出 JSON 路径")
    args = parser.parse_args()

    risk_files = [Path(p) for p in args.risks]
    names = (args.names.split(",") if args.names else [p.stem for p in risk_files])
    if len(names) != len(risk_files):
        raise ValueError("--names 数量须与 --risks 一致")

    time = np.load(args.time_npy)
    event = np.load(args.event_npy)
    risks = [np.load(p) for p in risk_files]

    report: dict = {"t_eval": args.t_eval, "bootstrap_c_index": {}, "paired_tests": {}}

    for nm, r in zip(names, risks):
        report["bootstrap_c_index"][nm] = bootstrap_c_index(
            r, time, event, n_bootstrap=args.n_bootstrap, seed=args.seed
        )

    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            key = f"{names[i]}_vs_{names[j]}"
            report["paired_tests"][key] = paired_c_index_test(
                risks[i], risks[j], time, event,
                n_bootstrap=args.n_bootstrap, seed=args.seed,
            )

    if args.train_risk_npy and args.train_time_npy and args.train_event_npy:
        train_risks = [np.load(p) for p in args.train_risk_npy]
        train_time = np.load(args.train_time_npy)
        train_event = np.load(args.train_event_npy)
        if len(train_risks) != len(risks):
            raise ValueError("--train_risk_npy 数量须与 --risks 一致")
        report["calibration"] = {}
        report["decision_curve"] = {}
        for nm, r_tr, r_te in zip(names, train_risks, risks):
            report["calibration"][nm] = survival_calibration(
                r_tr, train_time, train_event, r_te, time, event, t_eval=args.t_eval
            )
            report["decision_curve"][nm] = decision_curve_analysis(
                r_tr, train_time, train_event, r_te, time, event, t_eval=args.t_eval
            )

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("统计比较结果")
    print("=" * 60)
    for nm, ci in report["bootstrap_c_index"].items():
        print(f"  {nm}: C-index={ci['c_index']:.4f} 95% CI=[{ci['ci_low']:.4f}, {ci['ci_high']:.4f}]")
    for key, pt in report["paired_tests"].items():
        print(f"  {key}: diff={pt['c_index_diff']:.4f} p={pt['p_value']:.4f}")
    print("=" * 60)
    print(f"已保存到 {out}")


if __name__ == "__main__":
    main()
