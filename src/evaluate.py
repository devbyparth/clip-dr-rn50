import yaml
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import accuracy_score, recall_score, precision_score, f1_score, confusion_matrix, roc_auc_score
from torch.utils.data import DataLoader

from data.dataset import DRDataset
from models.registry import MODEL_REGISTRY
from utils.logger import ensure_csv_header


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def test_all_models(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"

    testing_dataset = cfg["dataset"]["testing"]
    ds_cfg = cfg["dataset"]["datasets"][testing_dataset]

    training = cfg["training"]
    model_cfg = cfg["model"]
    paths = cfg["paths"]

    test_data = DRDataset(ds_cfg["val_split"], ds_cfg["images_dir"], training["image_size"], aug=False)
    test_loader = DataLoader(test_data, batch_size=training["batch_size"], shuffle=False)

    out_dir = Path(f"results_{testing_dataset}")
    out_dir.mkdir(exist_ok=True)
    logs_dir = Path(paths["logs"]) / testing_dataset
    logs_dir.mkdir(parents=True, exist_ok=True)
    eval_log = logs_dir / "eval_results.csv"
    ensure_csv_header(eval_log, ["model", "dataset", "accuracy", "recall", "precision", "f1_score", "roc_auc"])

    models_to_test = [
        ("CLIP_Baseline", "clip_baseline"),
        ("CLIP_ChannelAttn", "clip_channel_attn"),
        ("CLIP_SpatialAttn", "clip_spatial_attn"),
    ]

    results = {}
    for name, model_id in models_to_test:
        ckpt_path = Path(paths["checkpoints"]) / testing_dataset / model_id / "best.pt"
        if not ckpt_path.exists():
            print(f"  Skip {name}: no checkpoint at {ckpt_path}")
            continue

        ModelClass = MODEL_REGISTRY[model_id]
        if model_id == "clip_baseline":
            model = ModelClass(
                model_cfg["clip_backbone"],
                model_cfg["clip_embed_dim"],
                embedding_dim=training["embedding_dim"],
                dropout=0.0,
                num_classes=model_cfg["num_classes"],
            )
        else:
            model = ModelClass(
                model_cfg["clip_backbone"],
                model_cfg["clip_conv_dim"],
                embedding_dim=training["embedding_dim"],
                dropout=0.0,
                num_classes=model_cfg["num_classes"],
            )
        ckpt_obj = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt_obj.get("model_state", ckpt_obj))
        model.to(device).eval()

        all_preds, all_labels, all_probs = [], [], []
        with torch.no_grad():
            for imgs, labels in test_loader:
                logits = model(imgs.to(device))
                probs = torch.softmax(logits, dim=1)
                all_preds.extend(logits.argmax(1).cpu().numpy())
                all_labels.extend(labels.numpy())
                all_probs.extend(probs.cpu().numpy())

        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        all_probs = np.array(all_probs)

        acc = accuracy_score(all_labels, all_preds)
        rec = recall_score(all_labels, all_preds, average="weighted", zero_division=0)
        pre = precision_score(all_labels, all_preds, average="weighted", zero_division=0)
        f1 = f1_score(all_labels, all_preds, average="weighted", zero_division=0)
        try:
            auc = roc_auc_score(all_labels, all_probs, multi_class="ovr")
        except Exception:
            auc = 0.0

        cm = confusion_matrix(all_labels, all_preds, labels=list(range(model_cfg["num_classes"])))
        results[name] = {"acc": acc, "f1": f1, "auc": auc, "cm": cm}

        import csv
        with open(eval_log, "a", newline="") as f:
            csv.writer(f).writerow(
                [
                    name,
                    testing_dataset,
                    f"{acc:.6f}",
                    f"{rec:.6f}",
                    f"{pre:.6f}",
                    f"{f1:.6f}",
                    f"{auc:.6f}",
                ]
            )
        print(f"    {name} | Acc={acc:.4f} F1={f1:.4f} AUC={auc:.4f}")

    if results:
        n = len(results)
        fig, axes = plt.subplots(1, n, figsize=(6 * n, 5))
        if n == 1:
            axes = [axes]
        for ax, (nm, res) in zip(axes, results.items()):
            sns.heatmap(
                res["cm"],
                annot=True,
                fmt="d",
                cmap="Blues",
                xticklabels=model_cfg["class_names"],
                yticklabels=model_cfg["class_names"],
                ax=ax,
            )
            ax.set_title(f"{nm}\nAcc {res['acc']:.3f} | AUC {res['auc']:.3f}")
            ax.set_xlabel("Predicted")
            ax.set_ylabel("True")
            plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
        plt.tight_layout()
        save_path = out_dir / "confusion_matrices.png"
        plt.savefig(save_path, dpi=150)
        plt.close()
        print(f"\n  Confusion matrices saved -> {save_path}")


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    test_all_models(cfg)


if __name__ == "__main__":
    main()

