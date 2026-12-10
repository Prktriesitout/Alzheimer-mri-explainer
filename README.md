<div align="center">

# 🧠 Interactive Explainers & Distill-Style Notebooks for Alzheimer's MRI Classification

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Interactive%20UI-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Jupyter](https://img.shields.io/badge/Notebooks-5%20Step--Throughs-F37626?logo=jupyter&logoColor=white)](notebooks/)
[![Tests](https://img.shields.io/badge/Pytest-4%2F4%20Passing-10B981)](#testing)

**An interpretability-first deep learning workbench for 4-class Alzheimer's disease staging (`NonDemented`, `VeryMildDemented`, `MildDemented`, `ModerateDemented`) from 2D skull-stripped brain MRI slices.**

[Interactive UI Preview](#-interactive-ui-showcase) · [Grad-CAM Gallery](#-grad-cam--evaluation-gallery) · [Tensor Contracts](#-interactive-deep-dives) · [Notebooks](#-step-through-notebooks) · [Quickstart](#-quickstart)

</div>

> **Educational Scope Note:** This repository is an educational and research machine learning interpretability project built around 2D skull-stripped MRI slices from the upsampled 44,000-image 4-class dataset (with a stylized synthetic fallback when `data/raw/` is empty). It is **not** a medical diagnostic tool.

---

## ✨ Interactive UI Showcase

Launch `python explainer_app/app.py` and open **`http://127.0.0.1:8000`** to step slice-by-slice through preprocessing tensors, Stage 1–4 activation maps (using clickable pills or `←` / `→` keyboard arrows), 4-class softmax probabilities with adjacent-stage confusion context, and live Grad-CAM overlays:

![Interactive Distill-Style Explainer UI](docs/assets/explainer_ui_preview.png)

---

## 🔬 Grad-CAM & Evaluation Gallery

<p align="center">
  <img src="docs/assets/gradcam_showcase.png" alt="4-Class MRI Slices and Grad-CAM Attribution" width="100%" />
</p>

<p align="center">
  <img src="docs/assets/confusion_and_curves.png" alt="Training Curves and Test Confusion Matrix" width="100%" />
</p>

---

## 🧭 Interactive Deep Dives

Click any section below to expand detailed contracts, API endpoints, dataset audit metrics, and architecture diagrams.

<details>
<summary><strong>1. Interactive Browser UI Features & FastAPI Endpoints</strong></summary>

The FastAPI backend ([`explainer_app/app.py`](explainer_app/app.py)) serves the Distill-inspired frontend ([`style.css`](explainer_app/static/style.css), [`explainer.js`](explainer_app/static/explainer.js)) and modular Python view helpers (`explainer_app/components/`):

- **Sample Picker & Custom Upload:** Browse exported test slices across all 4 classes or upload a `.jpg`/`.png` directly in the browser (`FileReader` → base64 JSON payload).
- **Live Preprocessing & Perturbations:** Toggle `baseline_cnn` vs. `resnet18`, normalization (`zscore`, `minmax`, `imagenet`), input size (`128×128`, `224×224`), rotation (`-15°` to `+15°`), and brightness (`0.70×` to `1.30×`).
- **Stage Stepper (`←` / `→`):** Inspect exact input/output tensor shapes, dtype, min/max/mean/std, ReLU sparsity, and top-8 highest-energy feature map tiles at every block.
- **Adjacent-Stage Error Context:** Automatically highlights when a prediction falls on a neighboring severity stage (`|pred - true| == 1`, e.g., `VeryMildDemented` vs. `MildDemented`).
- **Side-by-Side Comparison:** Compare any two disease stages and their Grad-CAM heatmaps simultaneously.

| Method | Endpoint | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the interactive Distill-style HTML playground |
| `GET` | `/api/samples` | Lists available MRI samples across all 4 classes with preview thumbnails |
| `POST` | `/api/inspect` | Runs preprocessing + `TensorInspector` + softmax context + `GradCAM` on a sample or upload |
| `POST` | `/api/compare` | Compares two samples side by side with Grad-CAM overlays |

</details>

<details>
<summary><strong>2. Stage-by-Stage Tensor Contract (`BaselineAlzheimerCNN`)</strong></summary>

Every stage exposes an explicit tensor contract (`shape`, `dtype`, `min/max/mean/std`, `sparsity`) via [`TensorInspector`](src/models/tensor_inspector.py) and `forward_with_stages()` in [`baseline_cnn.py`](src/models/baseline_cnn.py):

| Step | Stage Name | Output Shape | What Happens to the Tensor |
| :--- | :--- | :--- | :--- |
| `0` | `raw_input` | `(128, 128, 3)` | Resized `uint8` RGB preview of the skull-stripped MRI slice |
| `1` | `normalized_tensor` | `(1, 3, 128, 128)` | `float32` channel-first batch tensor (`zscore` / `minmax` / `imagenet`) |
| `2` | `stage1_stem` | `(1, 32, 64, 64)` | `Conv(3→32) + BN + ReLU + MaxPool2d(2)` — edges & skull boundary |
| `3` | `stage2_early` | `(1, 64, 32, 32)` | `Conv(32→64) + BN + ReLU + MaxPool2d(2)` — cortical folds & ventricles |
| `4` | `stage3_mid` | `(1, 128, 16, 16)` | `Conv(64→128) + BN + ReLU + MaxPool2d(2)` — hemispheric structural motifs |
| `5` | `stage4_deep` | `(1, 256, 16, 16)` | `Conv(128→256) + BN + ReLU` — semantic feature maps (**Grad-CAM hook target**) |
| `6` | `pool` | `(1, 256, 1, 1)` | `AdaptiveAvgPool2d(1)` — global spatial summary descriptor per channel |
| `7` | `classifier` | `(1, 4)` | `Flatten → Dropout(0.3) → Linear(256→4)` — 4 severity logits → Softmax |

</details>

<details>
<summary><strong>3. Leak-Safe Dataset Audit & Baseline Benchmark (44,000-Image Dataset)</strong></summary>

Upsampled medical imaging datasets frequently contain exact or augmented near-duplicates that leak across naive random splits. [`audit.py`](src/data/audit.py) computes **SHA-256** exact digests and **64-bit dHash** perceptual hashes with bounded-diameter leader clustering (`group_id`), and [`splits.py`](src/data/splits.py) locks each duplicate cluster to a single split with zero-overlap assertions.

Snapshot from [`audit_report.json`](outputs/reports/audit_report.json), [`split_summary.json`](outputs/reports/split_summary.json), and [`eval_report.json`](outputs/reports/eval_report.json) (`max_samples_per_class: 400`, 3 CPU epochs):

- **On-Disk Dataset:** `44,000` `.jpg` MRI scans (`NonDemented`: `12,800`, `VeryMildDemented`: `11,200`, `MildDemented`: `10,000`, `ModerateDemented`: `10,000`).
- **Audited Sample (`1,600` scans):** `0` corrupt files, mixed color modes (`1,229 RGB`, `371 L`), mixed resolutions (`200×190`, `176×208`, `180×180`), `2` exact SHA-256 duplicates, and `214` dHash clusters (`119` duplicate clusters).
- **Verified Leak-Free Splits:** `870` train (`116` clusters) · `252` val (`61` clusters) · `478` test (`37` clusters) with **`0` overlap** on `rel_path`, `sha256`, and `group_id`.
- **Baseline 3-Epoch CPU Run:** Test Accuracy `0.339` (`162/478`), Macro F1 `0.261`, with `56.3%` of errors (`178/316`) occurring between adjacent dementia severity stages. Set `max_samples_per_class: null` and increase `epochs` in [`configs/config.yaml`](configs/config.yaml) for full-dataset training.

</details>

<details>
<summary><strong>4. Architecture & Dependency Diagrams (Mermaid)</strong></summary>

### End-to-End Pipeline Flow
```mermaid
flowchart LR
    A["4-Class MRI Dataset<br/>NonDemented / VeryMild / Mild / Moderate"] --> B["Audit & Duplicate Clustering<br/>SHA-256 + 64-bit dHash (src/data/audit.py)"]
    B --> C["Leak-Safe Stratified Group Split<br/>Cluster-locked Train / Val / Test (src/data/splits.py)"]
    C --> D["Step-Through Notebooks 01-03<br/>Tensor Contracts & Activation Inspection"]
    C --> E["Model Training & Evaluation<br/>Macro F1, Confusion Matrix, Stage Errors (src/eval/trainer.py)"]
    E --> F["Step-Through Notebooks 04-05<br/>Training Curves & Grad-CAM Analysis"]
    E --> G["Exports & Checkpoints<br/>outputs/checkpoints, reports, exports"]
    G --> H["Interactive Distill Explainer<br/>Browser Stage Stepper & Grad-CAM Playground"]
```

### Static Model Layer Hierarchy
```mermaid
flowchart TD
    I["Input MRI Slice<br/>(B x 3 x 128 x 128, normalized)"] --> S1["Stage 1: Initial Stem<br/>Conv(3->32) + BN + ReLU + MaxPool<br/>(B x 32 x 64 x 64)"]
    S1 --> S2["Stage 2: Early Feature Block<br/>Conv(32->64) + BN + ReLU + MaxPool<br/>(B x 64 x 32 x 32)"]
    S2 --> S3["Stage 3: Mid Structural Block<br/>Conv(64->128) + BN + ReLU + MaxPool<br/>(B x 128 x 16 x 16)"]
    S3 --> S4["Stage 4: Deep Semantic Block + Grad-CAM Hook<br/>Conv(128->256) + BN + ReLU<br/>(B x 256 x 16 x 16)"]
    S4 --> P["Global Average Pooling<br/>AdaptiveAvgPool2d(1)<br/>(B x 256 x 1 x 1)"]
    P --> H["Classification Head<br/>Flatten -> Dropout(0.3) -> Linear(256->4)<br/>4 Logits -> Softmax Probabilities"]
```

Standalone `.mmd` sources live in [`docs/diagrams/`](docs/diagrams/).

</details>

---

## 📓 Step-Through Notebooks

All 5 notebooks in [`notebooks/`](notebooks/) follow a single-concept-per-cell Distill/Colab pattern, printing explicit **Tensor Contracts** and rendering inline visual checkpoints:

| # | Notebook | Focus |
| :--- | :--- | :--- |
| `01` | [`01_data_audit_and_splits.ipynb`](notebooks/01_data_audit_and_splits.ipynb) | Image integrity, SHA-256 + dHash clustering, leak-safe split verification |
| `02` | [`02_preprocessing_and_tensors.ipynb`](notebooks/02_preprocessing_and_tensors.ipynb) | `minmax` vs. `zscore` vs. `imagenet` normalization, light augmentations, DataLoader contracts |
| `03` | [`03_module_by_module_forward.ipynb`](notebooks/03_module_by_module_forward.ipynb) | Hooked `TensorInspector`, stage-by-stage shapes/stats, feature map grids |
| `04` | [`04_training_and_regularization.ipynb`](notebooks/04_training_and_regularization.ipynb) | AdamW + weight decay + dropout training curves, ResNet-18 shape contract check |
| `05` | [`05_evaluation_and_gradcam.ipynb`](notebooks/05_evaluation_and_gradcam.ipynb) | Macro F1, confusion matrix, adjacent-stage errors, 4-class Grad-CAM overlays |

---

## 🚀 Quickstart

### 1. Clone & Install
```bash
git clone https://github.com/Prktriesitout/Alzheimer-mri-explainer.git
cd Alzheimer-mri-explainer
pip install -r requirements.txt
```

### 2. Add the Dataset (Optional — Demo Fallback Included)
Place the 4 class folders inside `data/raw/`:
```text
data/raw/
├── NonDemented/
├── VeryMildDemented/
├── MildDemented/
└── ModerateDemented/
```
*(If `data/raw/` is empty, `resolve_dataset_dir()` automatically generates stylized synthetic MRI slices in `outputs/demo_dataset/` so everything works out of the box.)*

### 3. Run Audit, Leak-Safe Split, Training & Explainer Export
```bash
python -m src.eval.trainer
```

### 4. Launch the Interactive Distill-Style Browser Explainer
```bash
python explainer_app/app.py
```
Open **`http://127.0.0.1:8000`** in your browser.

---

## 🧪 Testing

```bash
python -m pytest -v tests/test_pipeline.py
```

Covers dataset audit & duplicate clustering, zero-leakage split invariants, preprocessing tensor contracts, `BaselineAlzheimerCNN` + `TransferAlzheimerModel` (`resnet18`) forward hooks, `compute_classification_metrics`, `GradCAM`, and all FastAPI endpoints (`/`, `/api/samples`, `/api/inspect`, `/api/compare`).
