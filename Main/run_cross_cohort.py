"""
跨队列泛化实验 - 入口脚本（回应审稿意见 6）

用法:
  python run_cross_cohort.py \
      --train_step2 ./output/npc535/step2 --train_clinical ./NPC-535.csv \
      --test_step2  ./output/npc373/step2 --test_clinical  ./NPC-373.csv \
      --output ./output/cross_535_to_373
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.cross_cohort import main

if __name__ == "__main__":
    main()
