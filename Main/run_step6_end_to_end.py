"""
第六步（端到端版）：SP-HAA + DH-CaS 端到端训练与反事实推理 - 入口脚本

用法:
  python run_step6_end_to_end.py --clinical ./NPC-535.csv
  python run_step6_end_to_end.py --clinical ./NPC-373.csv --epochs 200 --balance_reg 0.1
  python run_step6_end_to_end.py --clinical ./NPC-535.csv --inference_all
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.end_to_end import main

if __name__ == "__main__":
    main()
