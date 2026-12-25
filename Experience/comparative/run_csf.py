"""
对比实验运行脚本：因果生存森林基线（简化版，T-learner RSF），报告 C-index。

输入为端到端导出的患者图像表示 g_p（与主结果 DH-CaS 同前端特征），
协变量为治疗无关多模态输入（[g_p, ajcc, age]）。

用法::

    python -m comparative.run_csf --step4_output ../../Main/output-NPC535/end_to_end_feats \
        --step5_output ../../Main/output-NPC535/step5 \
        --clinical ../../Dataset/NPC-535/NPC-535.csv --tag fcn_csf
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path
from typing import List

from .data import DEFAULT_SEED, INPUT_MODES, build_dataset
from .csf import (
    DEFAULT_MAX_DEPTH,
    DEFAULT_MIN_LEAF,
    DEFAULT_N_FEATURES,
    DEFAULT_N_TREES,
    train_csf,
)
from .report import build_summary, print_c_index, print_dataset_banner

_NOTE = "简化版因果生存森林（T-learner RSF，log-rank 分裂）；可做反事实；本格仅报告 C-index。"


def main() -> None:
    parser = argparse.ArgumentParser(description="对比实验：因果生存森林基线（报告 C-index）")
    parser.add_argument("--step4_output", required=True, help="患者级图像特征目录（端到端 g_p）")
    parser.add_argument("--step5_output", default=None, help="复用主流水线划分")
    parser.add_argument("--clinical", required=True, help="临床 CSV 路径（Dataset/NPC-*/NPC-*.csv）")
    parser.add_argument("--output", default="./output/comparative", help="结果输出目录")
    parser.add_argument("--tag", default=None, help="实验标识")
    parser.add_argument(
        "--input_mode",
        default="concat",
        choices=INPUT_MODES,
        help="concat=图像⊕ajcc⊕age；joint_causal=复用 step5 门控融合输出",
    )
    parser.add_argument("--n_trees", type=int, default=DEFAULT_N_TREES, help="每臂树的数量")
    parser.add_argument("--max_depth", type=int, default=DEFAULT_MAX_DEPTH, help="树最大深度")
    parser.add_argument("--min_leaf", type=int, default=DEFAULT_MIN_LEAF, help="叶节点最小样本数")
    parser.add_argument("--n_features", type=int, default=DEFAULT_N_FEATURES, help="每棵树采样的特征数")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    parser.add_argument("--quiet", action="store_true", help="减少日志")
    args = parser.parse_args()

    dataset = build_dataset(
        step4_output=args.step4_output,
        clinical_csv=args.clinical,
        step5_output=args.step5_output,
        input_mode=args.input_mode,
        seed=args.seed,
    )
    tag = args.tag or f"csf_{Path(args.step4_output).resolve().parent.name}"

    print_dataset_banner(tag, "CausalSurvivalForest", dataset)

    model, history = train_csf(
        dataset,
        n_trees=args.n_trees,
        max_depth=args.max_depth,
        min_leaf=args.min_leaf,
        n_features=args.n_features,
        seed=args.seed,
        verbose=not args.quiet,
    )
    summary = build_summary(
        tag=tag,
        model_name="causal_survival_forest",
        dataset=dataset,
        runs=[history],
        supports_counterfactual=True,
        note=_NOTE,
    )

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / f"{tag}_model.pkl", "wb") as f:
        pickle.dump(model, f, protocol=pickle.HIGHEST_PROTOCOL)
    metrics_path = out_dir / f"{tag}_metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print_c_index(summary)
    print(f"已保存到 {metrics_path}")


if __name__ == "__main__":
    main()
