# CLIP-DR (RN50) - Minimal Refactor

This repo contains a clean, minimal refactor of a CLIP-DR notebook using the RN50 backbone.
It trains three model variants:

1. Baseline (attnpool embedding)
2. Channel attention (SE over layer4 features)
3. Spatial attention (spatial map over layer4 features)

## Project Structure
- `src/train.py`: training loop for all three models
- `src/evaluate.py`: evaluation loop and confusion matrix plotting
- `src/data/*`: dataset and transforms
- `src/models/*`: model definitions
- `src/losses/*`: CLIP-DR losses
- `configs/clipdr_rn50.yaml`: configuration

## Requirements
Install dependencies:

```powershell
pip install -r requirements.txt
```

## Configure
Edit `configs/clipdr_rn50.yaml` to set dataset paths and hyperparameters.

## Train

```powershell
python src/train.py --config configs/clipdr_rn50.yaml
```

## Evaluate

```powershell
python src/evaluate.py --config configs/clipdr_rn50.yaml
```

## Notes
- Checkpoints saved to `checkpoints/`
- Logs saved to `logs/`
- Results saved to `results_<dataset>/`

