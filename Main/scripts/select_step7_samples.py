"""
选出 ITE 最高 / 最低 / 中间（|ITE| 最小）三个样例患者并做步骤七可视化。

独立脚本，直接指定结果 pkl 与输出目录，NPC-535 / NPC-373 均可复用。

选择逻辑：
  - ITE-preferred 样例：ITE 最大的正样本
  - ITE-opposed   样例：ITE 最小的负样本
  - ITE-neutral   样例：|ITE| 最接近 0 的样本（两条曲线几乎重叠）

用法（从 Main/ 目录或任意目录运行均可）:

    python scripts/select_step7_samples.py \
        --results /root/autodl-tmp/Main/output-NPC535/step6_end_to_end/step6_counterfactual_results.pkl \
        --output  /root/autodl-tmp/Main/output-NPC535/step7_samples
"""

import argparse
import json
import pickle
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

# 把 Main 目录加入 sys.path，以导入 pipeline 包
_MAIN = Path(__file__).resolve().parent.parent
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from pipeline.survival_visualization import (  # noqa: E402
    _ite_pvalue,
    _ite_value,
    run_step7_plot,
)


def load_results(pkl_path: Path) -> List[Dict[str, Any]]:
    with open(pkl_path, "rb") as f:
        return pickle.load(f)


def select_three_samples(results: List[Dict[str, Any]]) -> Tuple[Dict, Dict, Dict]:
    """按 ITE 选出 preferred / opposed / neutral 三个样例。

    返回 (preferred, opposed, neutral)。
    """
    if not results:
        raise ValueError("step6 结果为空")

    sorted_asc = sorted(results, key=_ite_value)
    opposed = sorted_asc[0]      # ITE 最小
    preferred = sorted_asc[-1]   # ITE 最大
    neutral = min(results, key=lambda r: abs(_ite_value(r)))  # |ITE| 最小
    return preferred, opposed, neutral


def main():
    parser = argparse.ArgumentParser(description="选出 ITE 最高/最低/中间三个样例并做步骤七可视化")
    parser.add_argument(
        "--results",
        required=True,
        help="step6_counterfactual_results.pkl 的路径（NPC-535 / NPC-373 各自指定）",
    )
    parser.add_argument("--output", required=True, help="可视化输出目录")
    args = parser.parse_args()

    results_path = Path(args.results)
    if not results_path.exists():
        raise FileNotFoundError(f"未找到结果文件: {results_path}")

    results = load_results(results_path)
    preferred, opposed, neutral = select_three_samples(results)

    meta = {
        "preferred": {
            "patient_id": str(preferred["patient_id"]),
            "ITE": round(_ite_value(preferred), 6),
            "ITE_pct": round(_ite_value(preferred) * 100.0, 2),
            "p_value": round(_ite_pvalue(preferred), 4),
        },
        "opposed": {
            "patient_id": str(opposed["patient_id"]),
            "ITE": round(_ite_value(opposed), 6),
            "ITE_pct": round(_ite_value(opposed) * 100.0, 2),
            "p_value": round(_ite_pvalue(opposed), 4),
        },
        "neutral": {
            "patient_id": str(neutral["patient_id"]),
            "ITE": round(_ite_value(neutral), 6),
            "ITE_pct": round(_ite_value(neutral) * 100.0, 2),
            "p_value": round(_ite_pvalue(neutral), 4),
        },
    }

    print("=" * 60)
    print("选出的三个样例患者")
    print("=" * 60)
    for label in ("preferred", "opposed", "neutral"):
        m = meta[label]
        print(f"  {label:10s}: {m['patient_id']}  ITE={m['ITE_pct']:+.2f}%  p={m['p_value']}")
    print("=" * 60)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "selected_samples.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    # 复用 step7 绘图：柱状图 + 瀑布图 + 三个样例的单患者曲线
    pids = [preferred["patient_id"], opposed["patient_id"], neutral["patient_id"]]
    run_step7_plot(
        step6_output=str(results_path.parent),
        output_dir=str(out_dir),
        patient_ids=pids,
    )
    print("样例选择与步骤七可视化完成。")


if __name__ == "__main__":
    main()
