# SG-PPL: Superpixel-Graph Prognostic Phenotype Learning for Explainable Individual Treatment Effect Estimation in Nasopharyngeal Carcinoma

**Manuscript ID:** TCE-2026-12-4921 (IEEE Transactions on Consumer Electronics, under revision)

**Code:** https://github.com/haokunp92-png/SG-PPL

---

## Overview

SG-PPL is a fully automated framework for explainable, individualized survival prediction and treatment effect estimation in nasopharyngeal carcinoma (NPC). From pretreatment MRI of the nasopharynx and neck plus a short clinical record, it learns which spatial patterns carry prognostic meaning, emits factual and counterfactual survival curves for each patient, and traces the prediction back to anatomical regions, without any radiologist-drawn tumor contour.

Conventional pipelines either need a manual gross tumor volume before radiomics, or treat an MRI slice as a pixel grid that cannot be inspected as anatomy. They typically stop at a scalar risk, with no per-patient survival curve and no region a clinician can locate on the examination. SG-PPL recasts the problem as prognostic phenotype learning: learn from the MRI what should be used to predict survival, and expose that information in units a clinician already reasons about.

The framework consists of three stages:

| Stage | Name | Role |
| --- | --- | --- |
| 1 | SP-HAA (Superpixel-to-Patient Hierarchical Embedding and Aggregation) | Cohort-level learnable superpixels -> radiomic graph -> GNN -> patient imaging vector -> gated fusion with AJCC stage and age (treatment held out) |
| 2 | DH-CaS (Dual-Head Causal Survival Modeling) | Dual treatment-conditional Cox heads on a shared encoder -> factual and counterfactual survival curves -> RMST-based Individual Treatment Effect (ITE) with patient-level bootstrap uncertainty |
| 3 | RS-RA (Risk Stratification and Region-Level Attribution) | Stratifies patients into ITE-preferred / ITE-opposed / ITE-neutral, and attributes the ITE to modality, slice, and superpixel levels with Integrated Gradients |

---

## Key Contributions

- An end-to-end graph representation learned directly from raw pretreatment MRI without manual tumor contouring.
- Per-patient factual and counterfactual survival curves and an RMST-based ITE, with patient-level bootstrap confidence intervals and p-values (model refitting, no information leakage).
- Region-, slice-, and modality-level explanation of the ITE, with the administered treatment excluded from the attribution inputs.
- Explicit causal-identification diagnostics: propensity-score overlap, standardized mean differences (SMD), E-value sensitivity, IPTW-weighted Cox, and Schoenfeld proportional-hazards tests.
- Temporal cross-cohort generalization (trained on one cohort, tested on the other without within-cohort splitting), with a SLIC front end as control.
- Extended baselines: Cox, DeepSurv, T-learner, SurvITE, and causal survival forest.

---

## Repository Layout

```
D:\tce返修\
├── SG-PPL/                       # 正式代码（返修版，GitHub 仓库对应内容）
│   ├── Main/                     # 主方法论代码
│   │   ├── fcn_superpixel/       # 可学习超像素 FCN（train / infer）
│   │   ├── pipeline/             # Step 1-7、端到端模型、跨队列、评估
│   │   ├── analysis/             # causal_diagnostics.py（重叠/SMD/E-value/IPTW/Schoenfeld）
│   │   ├── causalreasoning/      # RS-RA 归因（attribution.py、run_attribution.py）
│   │   ├── CXGNN/                # 共享 MLP 编码器
│   │   ├── scripts/              # export_end_to_end_features.py 等
│   │   ├── run_step{1-7}.py
│   │   ├── run_step6_end_to_end.py   # 端到端主结果
│   │   ├── run_cross_cohort.py       # 跨队列泛化
│   │   ├── run_diagnostics.py        # 因果诊断
│   │   └── run_evaluate_saved.py
│   ├── Experience/               # 消融与对比实验
│   │   ├── ablation/             # SLIC_function / concat / Single_head
│   │   └── comparative/          # Cox / DeepSurv / T-learner / SurvITE / CSF
│   ├── paper_snippets/           # 论文稿件、参考文献、审稿意见与回复
│   │   ├── Manuscript_marked.tex # 修改标注版正文（黄色高亮）
│   │   ├── reference             # BibTeX 文献库
│   │   ├── TCE_3 (1).pdf         # 最新编译版 PDF
│   │   └── SG-PPL_TCE_Response_*.docx  # 给审稿人的逐条回复
│   ├── README.md
│   └── requirements.txt
├── SGPPL-Revise/                 # 返修前的代码基线（保留对比/回溯用）
├── experience_result/            # 返修实验产出（主结果、消融、跨队列、诊断、对比）
├── Log/                          # 返修过程记录（方案、修改记录、重跑清单、旧回复）
└── 论文图/                       # 论文插图
```

---

## Installation

Python 3.8+. A CUDA GPU is recommended.

```bash
cd SG-PPL
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

CPU-only: skip the CUDA index URL and let `requirements.txt` pull the CPU build of `torch`.

---

## Data Layout

**Clinical table (`clinical.csv` / `NPC-535.csv` / `NPC-373.csv`)**

| Column | Role |
| --- | --- |
| `patient_id` | Matches the image folder name |
| `deadtime` | Follow-up time (months) |
| `dead` (or `event`) | 1 = death event, 0 = censored; the loader prefers `event` and falls back to `dead` |
| `youdao` | Binary treatment (induction chemotherapy), {0, 1} |
| `ajcc` | AJCC stage code (integer) |
| `age` | Age (years) |

**Raw slices** (FCN train / infer): `img/{patient_id}/{patient_id}_t1c_image_z_0020.png`

**After superpixel inference** (Step 1 input): `dataset/{patient_id}/map_csv/` (H x W CSV, 1-based superpixel IDs) and `dataset/{patient_id}/spixel_viz/`.

Imaging and tables are not bundled with the repository; point the command-line tools at your own paths.

---

## Usage

Run Steps 1-7 from `Main/`.

**Superpixels**

```bash
cd Main/fcn_superpixel
python train.py --image_dir /path/to/img --save_dir ./ckpt --recursive --use_slic
python infer.py --image_dir /path/to/img --output /path/to/dataset --pretrained ./ckpt/checkpoint_epoch100.pth --recursive --preserve_structure --suffix png
```

**Main pipeline**

```bash
cd Main
python run_step1.py --dataset ./dataset --output ./output/step1 --image_dir /path/to/img
python run_step2.py --step1_output ./output/step1 --output ./output/step2 --image_dir /path/to/img
python run_step3.py --step2_output ./output/step2 --output ./output/step3
python run_step4.py --step3_output ./output/step3 --output ./output/step4
python run_step5.py --clinical ./clinical.csv --step4_output ./output/step4 --output ./output/step5
python run_step6.py --step5_output ./output/step5 --output ./output/step6 --inference_all
python run_step7.py --step6_output ./output/step6 --output ./output/step7 --patients 10071200
```

**End-to-end training (recommended main results)**

```bash
cd Main
python run_step6_end_to_end.py --step2_output ./output/step2 --clinical ./NPC-535.csv --output ./output/step6 --inference_all
```

Configurable via `--pooling {mean,attention,lstm}`, `--fusion {gated,concat}`, `--head_mode {dual,single}`.

**Causal diagnostics**

```bash
python run_diagnostics.py --step5_output ./output/step5 --output ./output/diagnostics
```

**Cross-cohort generalization**

```bash
python run_cross_cohort.py --train_step2 ./output/npc535/step2 --train_clinical ./NPC-535.csv --test_step2 ./output/npc373/step2 --test_clinical ./NPC-373.csv --output ./output/cross_535_to_373
```

**Attribution**

```bash
python -m causalreasoning.run_attribution --patient 10071200 --step5_output ./output/step5 --step6_output ./output/step6 --step2_output ./output/step2 --step1_output ./output/step1 --dataset_root ./dataset
```

---

## Comparative Baselines

From `Experience/comparative`, all baselines consume the same treatment-free inputs (patient-level image embedding, AJCC stage, age):

```bash
python -m comparative.run_cox       --step4_output <feats> --step5_output <step5> --clinical <csv> --tag fcn_cox
python -m comparative.run_deepsurv  --step4_output <feats> --step5_output <step5> --clinical <csv> --tag fcn_deepsurv
python -m comparative.run_tlearner  --step4_output <feats> --step5_output <step5> --clinical <csv> --tag fcn_tlearner
python -m comparative.run_survite   --step4_output <feats> --step5_output <step5> --clinical <csv> --tag fcn_survite
python -m comparative.run_csf       --step4_output <feats> --step5_output <step5> --clinical <csv> --tag fcn_csf
```

---

## Citation

If you find this work useful, please cite:

```bibtex
@article{sgppl2026,
  title={SG-PPL: Superpixel-Graph Prognostic Phenotype Learning for Explainable Individual Treatment Effect Estimation in Nasopharyngeal Carcinoma},
  author={Peng, Haokun and Chen, Jie and Li, Xiaomin and Huang, Guoheng and others},
  journal={IEEE Transactions on Consumer Electronics},
  year={2026},
  note={Manuscript ID: TCE-2026-12-4921}
}
```

---

## Disclaimer

Research code only. This is not a medical device and not clinical advice. Do not use it as the sole basis for treatment decisions. The individual treatment effect is a predictive association for decision support, not a strict causal conclusion.