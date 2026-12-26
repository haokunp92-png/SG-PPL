"""
因果诊断分析 - 入口脚本（回应审稿意见 1 与 7）

用法:
  python run_diagnostics.py --step5_output ./output/step5 --output ./output/diagnostics
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from analysis.causal_diagnostics import main

if __name__ == "__main__":
    main()
