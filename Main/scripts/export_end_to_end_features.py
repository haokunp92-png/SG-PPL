"""
从端到端模型导出患者级图像表示 g_p（64 维），供对比实验基线使用。

这样对比实验（Cox/DeepSurv/T-learner/SurvITE/CSF）与主结果（DH-CaS）使用
**完全相同的前端特征**（learnable FCN + 训练好的 GNN + 均值池化），只换生存模型，
隔离"生存模型"这一个变量（回应审稿意见 9）。

输出 step4_patient_img_feats.pkl（格式与 comparative 的 load_step4_img_feats 一致）。

用法（Main/ 目录下）::

    python scripts/export_end_to_end_features.py \
        --step2_output ./output-NPC535/step2 \
        --clinical /root/autodl-tmp/Dataset/NPC-535/NPC-535.csv \
        --model_dir ./output-NPC535/step6_end_to_end \
        --output ./output-NPC535/end_to_end_feats
"""

import argparse
import pickle
import sys
from pathlib import Path

import numpy as np
import torch

_MAIN = Path(__file__).resolve().parent.parent
if str(_MAIN) not in sys.path:
    sys.path.insert(0, str(_MAIN))

from pipeline.end_to_end import (  # noqa: E402
    SGPPLEndToEnd,
    _prepare_patient_graphs,
)
from pipeline.step5_clinical_fusion import load_clinical_csv  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="导出端到端患者图像表示 g_p")
    parser.add_argument("--step2_output", required=True, help="step2 输出目录")
    parser.add_argument("--clinical", required=True, help="临床 CSV")
    parser.add_argument("--model_dir", required=True, help="含 end_to_end_model.pt 的目录")
    parser.add_argument("--output", required=True, help="输出目录（保存 step4_patient_img_feats.pkl）")
    parser.add_argument("--device", default=None)
    args = parser.parse_args()

    device = (
        torch.device(args.device)
        if args.device
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )

    model_path = Path(args.model_dir) / "end_to_end_model.pt"
    if not model_path.exists():
        raise FileNotFoundError(f"未找到 {model_path}")

    ckpt = torch.load(model_path, map_location=device)
    cfg = ckpt.get("config") or {}
    model = SGPPLEndToEnd(
        head_hidden=int(cfg.get("head_hidden", 32)),
        pooling=str(cfg.get("pooling", "mean")),
        fusion=str(cfg.get("fusion", "gated")),
        head_mode=str(cfg.get("head_mode", "dual")),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=False)
    model.eval()
    print(
        f"已加载模型 (pooling={model.pooling}, fusion={model.fusion}, head_mode={model.head_mode})"
    )

    step2_pkl = Path(args.step2_output) / "step2_slice_graphs.pkl"
    with open(step2_pkl, "rb") as f:
        graphs = pickle.load(f)
    clinical = load_clinical_csv(args.clinical)
    common = sorted(set(clinical.keys()) & set(graphs.keys()))
    print(f"共 {len(common)} 例患者")

    feats = {}
    with torch.no_grad():
        for pid in common:
            st = _prepare_patient_graphs(graphs, pid, device)
            embs = [model.gnn(x, ei) for x, ei in st]
            g_p = model._pool_slices(torch.stack(embs))  # (d_slice=64,)
            feats[pid] = g_p.cpu().numpy().astype(np.float32)

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "step4_patient_img_feats.pkl"
    with open(out_path, "wb") as f:
        pickle.dump(feats, f, protocol=pickle.HIGHEST_PROTOCOL)

    d = next(iter(feats.values())).shape[0]
    print(f"已保存 {len(feats)} 例患者 g_p 特征（d={d}）到 {out_path}")


if __name__ == "__main__":
    main()
