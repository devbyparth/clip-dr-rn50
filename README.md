# CLIP-DR (RN50) — Diabetic Retinopathy Grading

A minimal, production-ready implementation of CLIP-DR for diabetic retinopathy classification using ResNet50 backbone with three attention variants: Baseline, Channel Attention, and Spatial Attention.

**Key Features:**
- ✅ CLIP RN50 backbone (all 3 variants)
- ✅ Three model architectures (Baseline, Channel Attn, Spatial Attn)
- ✅ Composite loss (CE + KL + Ranking)
- ✅ YAML-based configuration
- ✅ Multi-dataset support (EyePAC, APTOS, DeepDRiD)
- ✅ Checkpoint management & early stopping

---

## Quick Start

### Installation

```bash
git clone https://github.com/yourusername/clip-dr-rn50.git
cd clip-dr-rn50
pip install -r requirements.txt
python src/smoke_test.py
```

### Dataset Organization

Create this directory structure:

```
your_project/
├── images/
│   ├── EyePAC/
│   │   ├── 0001.png
│   │   ├── 0002.png
│   │   └── ...
│   ├── APTOS/
│   │   └── ...
├── splits/
│   ├── EyePAC_train.txt
│   ├── EyePAC_val.txt
│   ├── EyePAC_test.txt
│   └── ...
└── configs/
    └── clipdr_rn50.yaml
```

**Split file format** (`EyePAC_train.txt`):
```
images/EyePAC/0001.png 0
images/EyePAC/0002.png 1
images/EyePAC/0003.png 2
```

Each line: `<image_path> <label>` where label ∈ {0,1,2,3,4}

**DR Grades:**
- 0: No DR
- 1: Mild NPDR
- 2: Moderate NPDR
- 3: Severe NPDR
- 4: PDR

### Configuration

Edit `configs/clipdr_rn50.yaml`:

```yaml
seed: 42

dataset:
  training: EyePAC
  testing: EyePAC
  datasets:
    EyePAC:
      images_dir: images/EyePAC
      train_split: splits/EyePAC_train.txt
      val_split: splits/EyePAC_val.txt
      test_split: splits/EyePAC_test.txt

training:
  num_epochs: 10        # Increase for full training
  batch_size: 64
  learning_rate: 1e-4
  image_size: 224
  embedding_dim: 256
  dropout_rate: 0.25
  early_stopping_patience: 7
  grad_clip: 1.0

loss:
  lambda_rank: 1.0
  lambda_kl: 1.0
  lambda_ce: 1.0

model:
  clip_backbone: RN50
  clip_embed_dim: 1024
  clip_conv_dim: 2048
  num_classes: 5

paths:
  checkpoints: checkpoints
  logs: logs
```

### Training

```bash
python src/train.py --config configs/clipdr_rn50.yaml
```

**Output:**
- Checkpoints: `checkpoints/<dataset>/<model>/best.pt`
- Logs: `logs/<dataset>/train_*.csv`

### Evaluation

```bash
python src/evaluate.py --config configs/clipdr_rn50.yaml
```

**Output:**
- Metrics: `logs/<dataset>/eval_results.csv`
- Confusion matrices: `results_<dataset>/confusion_matrices.png`

---

## Project Structure

```
clip-dr-rn50/
├── README.md
├── requirements.txt
├── LICENSE
├── .gitignore
├── configs/
│   └── clipdr_rn50.yaml
├── notebooks/
│   └── CLIP_3model_RN50.ipynb
└── src/
    ├── data/
    │   ├── dataset.py
    │   └── transforms.py
    ├── models/
    │   ├── clip_baseline.py
    │   ├── clip_channel_attn.py
    │   ├── clip_spatial_attn.py
    │   └── registry.py
    ├── losses/
    │   └── clipdr_loss.py
    ├── utils/
    │   ├── seed.py
    │   ├── logger.py
    │   └── checkpoint.py
    ├── train.py
    ├── evaluate.py
    └── smoke_test.py
```

---

## Model Variants

| Model | Backbone | Feature Source | Attention | Purpose |
|-------|----------|-----------------|-----------|---------|
| Baseline | CLIP RN50 | attnpool [1024] | None | Baseline |
| Channel Attn | CLIP RN50 | layer4 [2048,7,7] | SE Block | Learn important channels |
| Spatial Attn | CLIP RN50 | layer4 [2048,7,7] | Spatial Map | Learn important regions |

**Loss:** L_total = λ_CE·L_CE + λ_KL·L_KL + λ_rank·L_rank

---

## Requirements

- Python 3.8+
- PyTorch 1.9+
- CUDA 11.8 (recommended)

All dependencies in `requirements.txt`:
```
torch
torchvision
git+https://github.com/openai/CLIP.git
transformers==4.40.2
accelerate
tqdm
scikit-learn
seaborn
matplotlib
pillow
pyyaml
```

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| CUDA out of memory | Reduce `batch_size` in config (e.g., 32) |
| NumPy errors | `pip install "numpy<2"` |
| Images not found | Check split files use relative paths from project root |
| GPU not detected | `python -c "import torch; print(torch.cuda.is_available())"` |

---

## Creating Split Files

Python script to generate splits:

```python
import os
import random

dataset_name = "EyePAC"
images_dir = f"images/{dataset_name}"

all_samples = []
for img_file in sorted(os.listdir(images_dir)):
    if img_file.endswith((".png", ".jpg")):
        try:
            label = int(img_file.split("_")[1].split(".")[0])
            all_samples.append((f"{images_dir}/{img_file}", label))
        except:
            pass

random.shuffle(all_samples)
n = len(all_samples)
train_idx, val_idx = int(0.7*n), int(0.85*n)

splits = {
    f"splits/{dataset_name}_train.txt": all_samples[:train_idx],
    f"splits/{dataset_name}_val.txt": all_samples[train_idx:val_idx],
    f"splits/{dataset_name}_test.txt": all_samples[val_idx:]
}

for fname, samples in splits.items():
    with open(fname, "w") as f:
        for path, label in samples:
            f.write(f"{path} {label}\n")
    print(f"Created {fname} with {len(samples)} samples")
```

---

## Datasets

Supported datasets:
- **EyePAC** — https://www.kaggle.com/c/diabetic-retinopathy-detection
- **APTOS 2019** — https://www.kaggle.com/c/aptos2019-blindness-detection
- **DeepDRiD** — https://github.com/deepdrid/deepdrid

Add custom datasets to `configs/clipdr_rn50.yaml`:

```yaml
dataset:
  datasets:
    MyDataset:
      images_dir: images/MyDataset
      train_split: splits/MyDataset_train.txt
      val_split: splits/MyDataset_val.txt
      test_split: splits/MyDataset_test.txt
```

---

## Commands

```bash
# Verify installation
python src/smoke_test.py

# Train all models
python src/train.py --config configs/clipdr_rn50.yaml

# Evaluate models
python src/evaluate.py --config configs/clipdr_rn50.yaml

# View configuration
cat configs/clipdr_rn50.yaml
```

---

## Output

After training/evaluation:

```
checkpoints/EyePAC/
├── clip_baseline/
│   ├── best.pt
│   └── last.pt
├── clip_channel_attn/
│   └── ...
└── clip_spatial_attn/
    └── ...

logs/EyePAC/
├── train_clip_baseline.csv
├── train_clip_channel_attn.csv
├── train_clip_spatial_attn.csv
└── eval_results.csv

results_EyePAC/
└── confusion_matrices.png
```
---

## References

- CLIP: https://github.com/openai/CLIP
- PyTorch: https://pytorch.org
- Original CLIP-DR paper methodology

---
