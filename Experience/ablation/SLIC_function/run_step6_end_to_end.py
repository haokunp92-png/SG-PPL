"""
SLIC 消融的端到端步骤六 - 入口脚本（转发到 Main 的端到端训练）

与主结果同协议：GNN + 融合 + 双头一起在生存目标下端到端训练。
唯一区别是前端超像素为 SLIC（本目录 run_slic_pipeline.py 生成的 step2）。

用法（在 SLIC_function 目录下，先跑 run_slic_pipeline.py 生成 ./output/step2）:

    python run_step6_end_to_end.py \
        --step2_output ./output/step2 \
        --clinical ../../../Dataset/NPC-535/NPC-535.csv \
        --output ./output/step6_end_to_end \
        --fusion gated --head_mode dual --pooling mean

（NPC-373 相应替换 clinical 与输出路径。）
"""

import sys
from pathlib import Path

# Main 目录：D:/SGPPL-Revise/Main
_MAIN = Path(__file__).resolve().parents[3] / "Main"
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from pipeline.end_to_end import main  # noqa: E402

if __name__ == "__main__":
    main()
