# SG-PPL: Causal Survival Analysis Pipeline for Nasopharyngeal Carcinoma Pathology Images

> A superpixel-graph based analysis pipeline for nasopharyngeal carcinoma (NPC) pathology slides:
> the **SP-HAA** imaging frontend + the **DH-CaS** dual-head causal survival model, used to estimate the
> **individual treatment effect (ITE)** of induction chemotherapy and perform counterfactual survival inference.

---

## 1. Overview

This project builds an end-to-end, interpretable causal survival analysis pipeline over NPC pathology slides and clinical follow-up data:

1. **Superpixel segmentation** — each slide is partitioned into superpixel regions using a medically adapted FCN superpixel network (SpixelFCN) or SLIC;
2. **Graph construction** — a per-slide graph is built with superpixels as nodes and spatial adjacency as edges;
3. **Node feature extraction** — radiomics features (first-order statistics, GLCM texture, shape, spatial coordinates) are extracted for each superpixel;
4. **GNN slide encoding** — a 3-layer GCN (pure PyTorch, no PyG dependency) encodes each slide into a fixed-dimensional vector;
5. **Patient-level aggregation** — slices of the same patient are pooled into a patient-level imaging representation `g_p`;
6. **Modality fusion** — the imaging representation is fused with treatment-agnostic clinical covariates (AJCC stage, age) via cross-gated fusion;
7. **Causal survival modeling (DH-CaS)** — a shared encoder with two Cox risk heads predicts the two potential outcomes ("treated" / "untreated"), and counterfactual inference yields ITE and PITE;
8. **Visualization & attribution** — factual vs. counterfactual survival curves, PITE group bar charts, ITE waterfall plots, and superpixel-level attribution heatmaps via Captum Integrated Gradients.

**Core method names**

- **SP-HAA**: the superpixel-graph frontend (superpixel segmentation → graph construction → radiomics features → GNN slide encoding → patient-level aggregation).
- **DH-CaS**: the Dual-Head Causal Survival model — shared encoder + dual heads trained with the Cox partial likelihood, supporting counterfactual inference.

> The datasets (pathology images and clinical tables of the NPC-535 / NPC-373 cohorts) are **not included** in this repository and must be prepared separately.

---

## 2. Repository Structure

```
.
├── requirements.txt                  # Root-level dependencies (recommended install)
├── Main/                             # Main pipeline and core modules
│   ├── run_step1.py ... run_step7.py # Seven-step pipeline entry scripts
│   ├── run_step6_end_to_end.py       # End-to-end training entry point
│   ├── run_evaluate_saved.py         # Evaluate a saved model without retraining
│   ├── run_cross_cohort.py           # Cross-cohort generalization experiment
│   ├── run_diagnostics.py            # Causal diagnostics analysis
│   ├── pipeline/                     # Core pipeline implementation
│   │   ├── graph_builder.py          #  Step 1: superpixel graph construction
│   │   ├── step2_feature_extractor.py#  Step 2: node radiomics features
│   │   ├── step3_gnn_encoder.py      #  Step 3: GNN slide encoding
│   │   ├── step4_patient_fusion.py   #  Step 4: patient-level feature aggregation
│   │   ├── step5_clinical_fusion.py  #  Step 5: clinical alignment and splitting
│   │   ├── step6_causal_model.py     #  Step 6: dual-head causal survival model
│   │   ├── step7_visualization.py    #  Step 7: survival analysis plots
│   │   ├── survival_visualization.py #  Survival curve / waterfall plot implementation
│   │   ├── end_to_end.py             #  End-to-end trainable model SGPPLEndToEnd
│   │   ├── cross_cohort.py           #  Cross-cohort training / evaluation
│   │   └── evaluate_saved_model.py   #  Saved-model evaluation
│   ├── fcn_superpixel/               # FCN superpixel segmentation (train / infer)
│   ├── CXGNN/                        # CXGNN shared encoder (minimal NNModel)
│   ├── causalreasoning/              # ITE attribution and superpixel heatmaps
│   ├── analysis/
│   │   └── causal_diagnostics.py     # Propensity overlap / SMD / E-value / PH test / IPTW
│   └── scripts/
│       ├── export_end_to_end_features.py # Export g_p features for baselines
│       └── select_step7_samples.py       # Step 7 sample selection
└── Experience/                       # Experiments (ablation and comparative baselines)
    ├── ablation/
    │   ├── SLIC_function/            # SLIC-vs-FCN ablation (includes a one-shot script)
    │   ├── concat/                   # Fusion ablation (concat vs. gated)
    │   └── Single_head/              # Single-head (S-learner) ablation
    └── comparative/                  # Survival baselines: DeepSurv / Cox / T-learner / SurvITE / CSF
```

---

## 3. Installation

- Python 3.8+ (a CUDA build of PyTorch must be installed first for GPU usage)

```bash
# GPU: install a CUDA build of PyTorch first, e.g. CUDA 12.1
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121

# Then install the remaining dependencies
pip install -r requirements.txt
```

The root-level [requirements.txt](./requirements.txt) aggregates all dependencies:

| Dependency | Purpose |
|------------|---------|
| `torch` / `torchvision` | Model training and inference |
| `numpy` / `scipy` | Numerical computation and statistics |
| `opencv-python` | Image processing, heatmap rendering |
| `scikit-image` | GLCM texture features, SLIC |
| `Pillow` | Image I/O |
| `matplotlib` | Step 7 survival curve plotting |
| `captum` | Integrated Gradients attribution |

> The submodules `Main/fcn_superpixel` and `Main/causalreasoning` also ship their own `requirements.txt` files that point at the root-level set; install them individually only if needed.

---

## 4. Data Preparation

### 4.1 Superpixel artifacts

Step 1 requires one superpixel ID map (CSV) per slide, organized per patient:

```
dataset/
├── {patient_id}/
│   ├── map_csv/{patient_id}_slice_{k}.csv            # H×W superpixel IDs (1-based, comma-separated)
│   └── spixel_viz/{patient_id}_slice_{k}_sPixel.png  # superpixel visualization
└── ...
```

- The CSV files are produced by [fcn_superpixel/infer.py](./Main/fcn_superpixel/infer.py) (FCN variant) or [Experience/ablation/SLIC_function](./Experience/ablation/SLIC_function) (SLIC variant).
- Raw pathology images (optional; used for pixel/texture features and heatmap backdrops) are organized per patient, with filenames containing the slice index (e.g. `..._z_0020.png`).

### 4.2 Clinical table `clinical.csv`

Steps 5 / 6 require a clinical follow-up table with the following columns:

| Column | Meaning |
|--------|---------|
| `patient_id` | Patient ID (matches the graph directories) |
| `deadtime` | Survival / follow-up time (months) |
| `event` or `dead` | Event indicator (1 = event occurred, 0 = censored) |
| `youdao` | Treatment variable (0/1, e.g. whether induction chemotherapy was received) |
| `ajcc` | AJCC stage |
| `age` | Age |

---

## 5. Quick Start

All commands below are run from the `Main/` directory.

### 5.1 Seven-step pipeline (staged)

```bash
cd Main

# Step 1 graph construction (requires superpixel map_csv; --image_dir optional for pixel features)
python run_step1.py --dataset ./dataset --output ./output/step1 --image_dir ./img

# Step 2 node feature extraction
python run_step2.py --step1_output ./output/step1 --output ./output/step2

# Step 3 GNN slide encoding
python run_step3.py --step2_output ./output/step2 --output ./output/step3

# Step 4 patient-level feature aggregation
python run_step4.py --step3_output ./output/step3 --output ./output/step4

# Step 5 clinical alignment + train/val/test split (70/15/15, patient-level, seed=42)
python run_step5.py --clinical ./clinical.csv --step4_output ./output/step4 --output ./output/step5

# Step 6 dual-head causal survival model + counterfactual inference + ITE + bootstrap
python run_step6.py --step5_output ./output/step5 --output ./output/step6 --inference_all

# Step 7 survival curves / PITE bar chart / ITE waterfall
python run_step7.py --step6_output ./output/step6 --output ./output/step7 --list
python run_step7.py --step6_output ./output/step6 --output ./output/step7 --patients 10071200,10093300
```

### 5.2 End-to-end training (recommended)

`run_step6_end_to_end.py` assembles the GNN, the fusion layer, and the dual-head Cox model into a single trainable module and trains it end-to-end with the Cox partial likelihood (replacing the randomly-initialized staged Steps 3–6). It only needs the Step 2 slice graphs and the clinical table:

```bash
cd Main
python run_step6_end_to_end.py --step2_output ./output/step2 --clinical ./NPC-535.csv --output ./output/step6 --inference_all
```

Key arguments:

| Argument | Default | Description |
|----------|---------|-------------|
| `--pooling` | `mean` | Slice pooling: `mean` / `attention` / `lstm` |
| `--fusion` | `gated` | Modality fusion: `gated` (cross-gated) / `concat` |
| `--head_mode` | `dual` | Survival head: `dual` (two heads) / `single` (S-learner) |
| `--epochs` | `600` | Number of training epochs |
| `--balance_reg` | `0.0` | Regularization weight for balancing encodings across treatment groups |
| `--n_bootstrap` | `200` | Number of bootstrap resamples |
| `--inference_all` | off | Run counterfactual inference on train+val+test (default: val only) |

After training, you can **evaluate the saved model without retraining**:

```bash
python run_evaluate_saved.py \
    --step2_output ./output/step2 --clinical ./NPC-535.csv \
    --model_dir ./output/step6 --output ./output/step6 --inference_all
```

---

## 6. The Seven Pipeline Steps

| Step | Script | Input → Output | Description |
|------|--------|----------------|-------------|
| 1 | `run_step1.py` | map_csv → `step1_slice_graphs.pkl` | Builds a slide graph: superpixels as nodes, 4-connectivity adjacency as edges |
| 2 | `run_step2.py` | slide graphs → `step2_slice_graphs.pkl` | Node radiomics features (20-d: 9 first-order + 4 texture + 5 shape + 2 spatial) |
| 3 | `run_step3.py` | slide graphs → `step3_slice_feats.pkl` | 3-layer GCN + global mean pool, encodes each slide to a 64-d feature |
| 4 | `run_step4.py` | slide features → `step4_patient_img_feats.pkl` | Mean pooling across slices into a patient-level `g_p` (64-d) |
| 5 | `run_step5.py` | image features + clinical.csv → `step5_aligned_data.pkl` | Clinical embedding alignment, fusion, train/val/test split |
| 6 | `run_step6.py` | aligned data → model + counterfactual results | DH-CaS dual-head Cox, ITE (relative RMST change), bootstrap CIs |
| 7 | `run_step7.py` | counterfactual results → figures | Factual vs. counterfactual curves, PITE bar chart, ITE waterfall |

**ITE definition**: `ITE = (RMST_counterfactual − RMST_factual) / RMST_factual`, where RMST is the restricted mean survival time over τ = 60 months; stored as a decimal (×100 gives percent).

---

## 7. Extended Modules

### 7.1 FCN superpixel segmentation `Main/fcn_superpixel/`

A medically adapted SpixelFCN (fixed 3-channel RGB input, grayscale auto-converted to RGB) with training and inference scripts. See [fcn_superpixel/README.md](./Main/fcn_superpixel/README.md).

```bash
# Inference (nested patient folders + preserve output structure)
python -m fcn_superpixel.infer --image_dir ./img --output ./dataset \
    --pretrained ./ckpt/checkpoint_epoch100.pth --recursive --preserve_structure --suffix png
```

### 7.2 Attribution & heatmaps `Main/causalreasoning/`

Attributes the ITE of the Step 6 dual-head model using Captum Integrated Gradients and generates superpixel-level heatmaps plus a JSON report. See [causalreasoning/README.md](./Main/causalreasoning/README.md).

```bash
python -m causalreasoning.run_attribution --patient 10071200 --dataset_root ./dataset
```

### 7.3 Causal diagnostics `Main/analysis/causal_diagnostics.py`

Runs five causal diagnostics on the Step 5 covariates: propensity-score overlap, standardized mean differences (SMD), E-value, Schoenfeld PH test, and IPTW Cox — all in pure numpy.

```bash
python run_diagnostics.py --step5_output ./output/step5 --output ./output/diagnostics
```

### 7.4 Cross-cohort generalization `Main/run_cross_cohort.py`

Trains the end-to-end model on one cohort and tests it on a temporally independent cohort (e.g. NPC-535 → NPC-373), reporting C-index and IBS.

```bash
python run_cross_cohort.py \
    --train_step2 ./output/npc535/step2 --train_clinical ./NPC-535.csv \
    --test_step2  ./output/npc373/step2 --test_clinical  ./NPC-373.csv \
    --output ./output/cross_535_to_373
```

---

## 8. Experiments (`Experience/`)

### 8.1 Ablation studies `Experience/ablation/`

| Subdirectory | Content |
|--------------|---------|
| `SLIC_function/` | Replaces FCN superpixels with SLIC while keeping Steps 1–6 identical to the main pipeline; includes the one-shot script `run_slic_pipeline.py`. See its [README](./Experience/ablation/SLIC_function/README.md) |
| `concat/` | Fusion ablation: replaces gated cross-attention with direct concatenation (`run_step5.py` + `step5_clinical_fusion.py`) |
| `Single_head/` | Survival-head ablation: single-head S-learner (treatment as an input feature, flipped at inference), see `step6_causal_model.py` |

### 8.2 Comparative baselines `Experience/comparative/`

Replaces the survival module of the main pipeline with standard baselines, reusing the end-to-end exported `g_p` features as the frontend, with C-index as the primary metric:

| Baseline | Entry point | Description |
|----------|-------------|-------------|
| DeepSurv | `run_deepsurv.py` | Deep Cox (neural network) |
| Cox | `run_cox.py` | Linear Cox + ridge, solved exactly with L-BFGS |
| T-learner | `run_tlearner.py` | One base learner per treatment arm |
| SurvITE | `run_survite.py` | Shared encoder + dual heads + MMD balancing |
| CSF | `run_csf.py` | Causal survival forest (T-learner RSF) |
| Statistical comparison | `run_statistics.py` | Bootstrap C-index CIs, paired tests, IPCW calibration, and decision curves |

First export the `g_p` features:

```bash
cd Main
python scripts/export_end_to_end_features.py \
    --step2_output ./output-NPC535/step2 \
    --clinical ../Dataset/NPC-535/NPC-535.csv \
    --model_dir ./output-NPC535/step6_end_to_end \
    --output ./output-NPC535/end_to_end_feats
```

Then run each baseline from `Experience/comparative/` (see its [README](./Experience/comparative/README.md)).

---

## 9. Outputs

| Step / module | Key outputs |
|---------------|-------------|
| Step 1 | `step1_slice_graphs.pkl`, `step1_meta.json` |
| Step 2 | `step2_slice_graphs.pkl`, `step2_meta.json` |
| Step 3 | `step3_slice_feats.pkl` |
| Step 4 | `step4_patient_img_feats.pkl` (+ causal variant `_causal.pkl`) |
| Step 5 | `step5_aligned_data.pkl` |
| Step 6 | `step6_model.pt`, `step6_counterfactual_results.pkl`, evaluation metrics JSON |
| Step 6 end-to-end | `end_to_end_model.pt`, counterfactual results and evaluation metrics |
| Step 7 | Survival curves / PITE bar chart / ITE waterfall PNGs |
| Attribution | JSON and heatmaps under `output/causalreasoning_output/{patient_id}/` |

---

## 10. Notes

- **Working directory**: main-pipeline entry points must be run from `Main/`; the experiment scripts under `Experience/` follow the directories specified in their own READMEs.
- **Step dependencies**: Steps 1→2→…→7 depend on each other; each step validates that its upstream artifacts exist and errors out otherwise.
- **Patient-level split**: train/val/test is a 70/15/15 split at the patient level (seed=42); patients never leak across splits.
- **Treatment-agnostic covariates**: fusion and causal modeling use `[ajcc_emb(4), age/100]`; the treatment variable `youdao` is excluded from covariates to keep counterfactuals and baselines comparable.
- **Windows console encoding**: set `$env:PYTHONIOENCODING='utf-8'` if Chinese output is garbled.
- **GPU**: models run on CUDA when available and fall back to CPU otherwise.

## 11. Acknowledgements

- Superpixel segmentation adapts ideas from [SpixelFCN](https://github.com/fuy34/superpixel_fcn) for medical imaging;
- The shared encoder follows the `NNModel` architecture of CXGNN (sPixel_CXGNN);
- The attribution module builds on Captum's Integrated Gradients.
