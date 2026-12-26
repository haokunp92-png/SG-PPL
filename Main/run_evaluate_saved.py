"""
只评估已保存的端到端模型 - 入口脚本（不重新训练）

用法:
  python run_evaluate_saved.py \
      --step2_output ./output/npc535/step2 --clinical ../Dataset/NPC-535/NPC-535.csv \
      --model_dir ./output/npc535/step6 --output ./output/npc535/step6
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from pipeline.evaluate_saved_model import main

if __name__ == "__main__":
    main()
