"""
对比实验运行脚本：DeepSurv 基线，报告 C-index。

输入为端到端导出的患者图像表示 g_p（与主结果 DH-CaS 同前端特征），
生存模型换为 DeepSurv（MLP Cox），隔离"生存模型"这一个变量（回应审稿意见 9）。

用法::

    python -m comparative.run_deepsurv --step4_output ../../Main/output-NPC535/end_to_end_feats \
        --step5_output ../../Main/output-NPC535/step5 \
        --clinical ../../Dataset/NPC-535/NPC-535.csv --tag fcn_deepsurv
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

from .data import DEFAULT_SEED, INPUT_MODES, build_dataset
from .deepsurv import DEFAULT_DROPOUT, DEFAULT_HIDDEN, DEFAULT_WEIGHT_DECAY, train_deepsurv
from .report import build_summary, print_c_index, print_dataset_banner, save_results

_NOTE = "关联模型（MLP Cox），不含治疗变量，无法产出 ITE/PITE；仅报告 C-index。"


def _parse_hidden(text: str) -> tuple:
    dims = tuple(int(t) for t in str(text).replace(" ", "").split(",") if t)
    if not dims:
        raise argparse.ArgumentTypeError("hidden 至少需要一层，例如 64,32")
    if any(d <= 0 for d in dims):
        raise argparse.ArgumentTypeError("hidden 各层维度须为正整数")
    return dims


def main() -> None:
    parser = argparse.ArgumentParser(
        description="对比实验：DeepSurv 基线（多模态治疗无关输入，报告 C-index）"
    )
    parser.add_argument(
        "--step4_output",
        required=True,
        help="患者级图像特征目录（端到端 g_p）",
    )
    parser.add_argument(
        "--step5_output",
        default=None,
        help="可选；用于复用主流水线的 train/val/test 划分，保证与其它格子逐例可比",
    )
    parser.add_argument("--clinical", required=True, help="临床 CSV 路径（Dataset/NPC-*/NPC-*.csv）")
    parser.add_argument("--output", default="./output/comparative", help="结果输出目录")
    parser.add_argument(
        "--tag",
        default=None,
        help="实验标识，用于结果文件名（如 slic_deepsurv）；默认按前端目录推断",
    )
    parser.add_argument(
        "--input_mode",
        default="concat",
        choices=INPUT_MODES,
        help="concat=图像⊕ajcc⊕age（基线标准喂法）；joint_causal=复用 step5 门控融合输出",
    )
    parser.add_argument("--epochs", type=int, default=600, help="训练轮数")
    parser.add_argument("--lr", type=float, default=1e-3, help="学习率")
    parser.add_argument(
        "--hidden",
        type=_parse_hidden,
        default=DEFAULT_HIDDEN,
        help="隐藏层维度，逗号分隔（默认 64,32）",
    )
    parser.add_argument("--dropout", type=float, default=DEFAULT_DROPOUT, help="Dropout 比例")
    parser.add_argument(
        "--weight_decay",
        type=float,
        default=DEFAULT_WEIGHT_DECAY,
        help="AdamW 权重衰减（DeepSurv 的 ridge 正则）",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="随机种子")
    parser.add_argument(
        "--n_repeats",
        type=int,
        default=1,
        help="重复训练次数（种子递增，划分不变）；n=34 的评估集噪声大，>1 可报 mean±std",
    )
    parser.add_argument("--quiet", action="store_true", help="减少训练日志")
    args = parser.parse_args()

    dataset = build_dataset(
        step4_output=args.step4_output,
        clinical_csv=args.clinical,
        step5_output=args.step5_output,
        input_mode=args.input_mode,
        seed=args.seed,
    )
    tag = args.tag or f"deepsurv_{Path(args.step4_output).resolve().parent.name}"

    print_dataset_banner(tag, "DeepSurv", dataset)

    runs: List[dict] = []
    model = None
    for i in range(max(1, args.n_repeats)):
        seed = args.seed + i
        if args.n_repeats > 1:
            print(f"\n--- 第 {i + 1}/{args.n_repeats} 次 (seed={seed}) ---")
        model, history = train_deepsurv(
            dataset,
            hidden=tuple(args.hidden),
            dropout=args.dropout,
            epochs=args.epochs,
            lr=args.lr,
            weight_decay=args.weight_decay,
            seed=seed,
            verbose=not args.quiet,
        )
        runs.append(history)

    summary = build_summary(
        tag=tag,
        model_name="deepsurv",
        dataset=dataset,
        runs=runs,
        supports_counterfactual=False,
        note=_NOTE,
    )
    metrics_path = save_results(args.output, tag, model, dataset, summary)

    print_c_index(summary)
    print(f"已保存到 {metrics_path}")


if __name__ == "__main__":
    main()
