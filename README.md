# Attention-Enhanced DenseNet for Solar-Cell Defect Detection

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-ee4c2c.svg)](https://pytorch.org/)

> **Reproduction project:** This repository reproduces the DenseNet-169-based approach described in the associated solar-cell EL-image classification paper, using the available ELPV and PVEL-AD resources.

This is a reproducible PyTorch implementation and experimental reproduction for binary classification of electroluminescence (EL) images of photovoltaic solar cells. It compares a DenseNet-169 baseline with a DenseNet-169 model enhanced by spatial self-attention, and includes saved-split evaluation, Grad-CAM explainability, and image-corruption robustness tests.

## Project goals

- Detect defective versus defect-free solar cells from EL images.
- Compare a standard DenseNet-169 classifier against an attention-enhanced variant.
- Evaluate both models on the exact same test split.
- Measure sensitivity to noise, blur, brightness, and contrast changes.
- Visualize model evidence with Grad-CAM.

## Model overview

Both models use an ImageNet-pretrained DenseNet-169 backbone and a binary output head.

| Model | Architecture | Output |
| --- | --- | --- |
| `baseline` | DenseNet-169 | Binary defect probability |
| `attention` | DenseNet-169 + spatial self-attention | Binary defect probability |

For the attention model, scaled dot-product self-attention is applied to the final 1664-channel DenseNet feature map. At 224 x 224 input resolution, the feature map contains 49 spatial positions (7 x 7). Query, key, and value projections use 32 channels, and a residual skip projection preserves the backbone features. Global average pooling is followed by batch normalization and a 1024-unit classification head.

The attention insertion point is an implementation approximation: the available project specification does not provide an exact insertion point or executable attention module for the original study.

## Datasets

### ELPV

ELPV records contain an image path, defect probability, and module type. The local labels file is whitespace-separated and has no header.

- Defective: `0`
- Defect-free: `1`

Expected location:

```text
data/raw/ELPV/
  labels.csv
  images/
```

### PVEL-AD

The PVEL-AD loader uses locally annotated training/validation XML files. An image is considered defective when at least one known defect object is present. Images in `othertypes/good` are considered defect-free.

Expected location:

```text
data/raw/solar_cell_EL_image/solar_cell_EL_image/PVELAD/EL2021/
```

Only labeled and clearly supervised PVEL-AD images are included. Unlabeled test images and unclear `othertypes/material` entries are excluded.

### Combined dataset

The combined configuration joins ELPV and labeled PVEL-AD images, creates a deterministic 80/10/10 stratified split, and optionally undersamples the training split so class counts differ by no more than 450. Validation and test samples are not undersampled.

The combined dataset is not a complete reproduction of a published PVEL-AD benchmark because of the locally available annotations and excluded PVEL-AD subsets.

## Reproducibility and label limitations

- Splits use seed `42`.
- ELPV and PVEL-AD splits are stored in `data/splits/`.
- The generated test split is reused by evaluation, robustness, and Grad-CAM.
- ELPV CSV metadata does not expose a source-module identifier, so the split is image-level rather than module-aware.
- PVEL-AD image-level labels are derived from XML object presence, not from the 41,958 box count reported by some external summaries.
- Local PVEL-AD counts and XML parsing should be re-verified when the source data changes.

## Repository structure

```text
attention_dense_net/
├── configs/                 # Dataset, model, and training configurations
├── data/
│   ├── raw/                 # Original datasets
│   ├── processed/           # Prepared or intermediate data
│   └── splits/              # Reproducible train/validation/test splits
├── datasets/                # Dataset loaders, factories, splits, and transforms
├── models/                  # Baseline and attention-enhanced networks
├── training/                # Training loop, losses, and metrics
├── evaluation/              # Shared evaluation, robustness, and Grad-CAM
├── checkpoints/             # Saved model checkpoints
├── results/                 # Metrics, plots, histories, and predictions
├── tests/                   # Project, dataset, model, and evaluation tests
├── prepare_data.py          # Create splits and a sample image grid
├── train.py                 # Train one model
├── evaluate.py              # Compare best checkpoints
├── run_robustness.py        # Run corruption sweeps
└── explain.py               # Generate Grad-CAM visualizations
```

## Requirements

- Windows, Linux, or macOS
- Python 3.10 or newer
- PyTorch 2.2 or newer
- CUDA is optional and recommended for training
- At least the downloaded dataset files in `data/raw/`

The Python dependencies are defined in `requirements.txt`:

- PyTorch and torchvision
- NumPy and pandas
- Matplotlib and seaborn
- scikit-learn
- Pillow
- tqdm
- PyYAML
- pytest

## Installation

From Windows PowerShell:

```powershell
cd C:\Users\LENOVO\Documents\projects\attention_dense_net
py -3.10 -m venv .venv
& .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Linux or macOS:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If a local CUDA build is available, PyTorch can use it automatically. Mixed precision is enabled for configured CUDA runs.

## Quick start

### 1. Prepare the ELPV split

```powershell
python prepare_data.py --config configs/development.yaml
```

This creates `data/splits/elpv.json` and `results/elpv_samples.png`.

### 2. Train both models

```powershell
python train.py --config configs/development.yaml --model baseline --device cuda
python train.py --config configs/development.yaml --model attention --device cuda
```

For a CPU run, replace `--device cuda` with `--device cpu`. For a short smoke test:

```powershell
python train.py --config configs/development.yaml --model baseline --limit 16 --epochs 1 --device cpu
python train.py --config configs/development.yaml --model attention --limit 16 --epochs 1 --device cpu
```

Training writes:

```text
checkpoints/development/baseline/best.pt
checkpoints/development/baseline/last.pt
checkpoints/development/attention/best.pt
checkpoints/development/attention/last.pt
results/development/baseline/history.csv
results/development/attention/history.csv
```

### 3. Evaluate both checkpoints

```powershell
python evaluate.py --config configs/development.yaml --device cuda
```

The shared test split produces metrics and predictions for each model, plus model-comparison and ROC/training plots.

### 4. Test robustness

```powershell
python run_robustness.py --config configs/development.yaml --device cuda
```

The corruption sweep covers Gaussian noise, Gaussian blur, brightness, and contrast.

### 5. Generate Grad-CAM explanations

```powershell
python explain.py --config configs/development.yaml --device cuda
```

By default, Grad-CAM selects three correct and three incorrect test examples for each model.

## PVEL-AD smoke test

Prepare the PVEL-AD split and run a short attention-model check:

```powershell
python prepare_data.py --config configs/pvelad_smoke.yaml
python train.py --config configs/pvelad_smoke.yaml --model attention --limit 64 --device cuda
```

The smoke configuration uses a batch size of 4 and 2 epochs, with early stopping disabled.

## Combined ELPV + PVEL-AD run

```powershell
python prepare_data.py --config configs/combined.yaml
python train.py --config configs/combined.yaml --model attention --epochs 1 --device cuda
python train.py --config configs/combined.yaml --model attention --device cuda
```

The combined configuration uses a batch size of 8 with 4 gradient accumulation steps, giving an effective batch size of 32. The full run uses 10 warm-up epochs followed by 40 fine-tuning epochs, and saves outputs under `checkpoints/combined/` and `results/combined/`.

## Configuration

The YAML files in `configs/` control:

- Seed and output directories
- Dataset names and data roots
- Split fractions and class undersampling
- DenseNet and attention dimensions
- Batch size and gradient accumulation
- Warm-up and fine-tuning epochs
- Learning rate and scheduler settings
- Mixed precision and early stopping
- Robustness corruption severities

Examples:

| Configuration | Purpose |
| --- | --- |
| `configs/development.yaml` | Small ELPV development run |
| `configs/pvelad_smoke.yaml` | PVEL-AD loader and short training check |
| `configs/combined.yaml` | Combined ELPV and PVEL-AD experiment |
| `configs/config.yaml` | General or shared project settings |

## Command-line options

### Dataset preparation

```text
--config PATH
--dataset ELPV|PVELAD|COMBINED
--root PATH
--seed INTEGER
--output PATH
--sample-grid PATH
--validate-images
```

### Training

```text
--config PATH
--model baseline|attention
--resume PATH
--device DEVICE
--limit INTEGER
--epochs INTEGER
--num-workers INTEGER
```

### Evaluation, robustness, and explanations

```text
--config PATH
--models baseline attention
--checkpoint-dir PATH
--output-dir PATH
--split PATH
--device DEVICE
```

Grad-CAM additionally accepts `--examples-per-kind INTEGER`.

## Windows multiprocessing

The project defaults DataLoader workers to `0` on Windows to avoid multiprocessing permission and startup errors. You can explicitly override the setting:

```powershell
python train.py --config configs/development.yaml --model baseline --num-workers 2 --device cuda
```

## Generated outputs

Depending on the configuration and commands used, the project generates:

- `history.csv` and `history.json`: epoch-level training and validation metrics
- `best.pt` and `last.pt`: model checkpoints
- `model_comparison.csv` and `.json`: shared-test model comparison
- `metrics.json` and `classification_report.json`: per-model metrics
- `confusion_matrix.png`: test confusion matrix
- `predictions.csv`: image paths, labels, probabilities, and predictions
- `roc_curves.png`: receiver operating characteristic curves
- `training_curves.png`: loss and accuracy curves
- `*_robustness.png` and `robustness_results.csv/.json`: robustness sweeps
- `attention_gradcam.png` and `baseline_gradcam.png`: Grad-CAM examples

## Testing

Run the test suite:

```powershell
python -m pytest -q
```

Run one test file:

```powershell
python -m pytest tests/test_dataset.py -q
```

## Interpretation

Grad-CAM maps indicate regions that influenced a model's predicted class. They do not prove that a prediction is causally correct, that a model identified the physical defect mechanism, or that the model is fully explainable.

Reported metrics and plots should be interpreted together with the source dataset, split construction, class balance, and excluded PVEL-AD subsets.
