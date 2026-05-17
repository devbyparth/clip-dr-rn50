import os
import yaml
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torch.optim import Adam
from torch.optim.lr_scheduler import MultiStepLR
from tqdm import tqdm

from data.dataset import DRDataset
from losses.clipdr_loss import clipdr_total_loss
from models.registry import MODEL_REGISTRY
from utils.seed import set_seed
from utils.logger import ensure_csv_header, read_last_epoch
from utils.checkpoint import load_checkpoint, save_checkpoint


def load_config(path):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def train_all_models(cfg):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    set_seed(cfg["seed"])

    training_dataset = cfg["dataset"]["training"]
    ds_cfg = cfg["dataset"]["datasets"][training_dataset]

    training = cfg["training"]
    loss_cfg = cfg["loss"]
    model_cfg = cfg["model"]
    paths = cfg["paths"]

    Path(paths["checkpoints"]).mkdir(exist_ok=True)
    Path(paths["logs"]).mkdir(exist_ok=True)

    train_data = DRDataset(ds_cfg["train_split"], ds_cfg["images_dir"], training["image_size"], aug=True)
    val_data = DRDataset(ds_cfg["val_split"], ds_cfg["images_dir"], training["image_size"], aug=False)

    num_workers = 4 if device == "cuda" else 0
    train_loader = DataLoader(
        train_data,
        batch_size=training["batch_size"],
        shuffle=True,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )
    val_loader = DataLoader(
        val_data,
        batch_size=training["batch_size"],
        shuffle=False,
        num_workers=num_workers,
        pin_memory=(device == "cuda"),
    )

    logs_dir = os.path.join(paths["logs"], training_dataset)
    Path(logs_dir).mkdir(parents=True, exist_ok=True)

    models_to_train = [
        ("CLIP_Baseline", "clip_baseline"),
        ("CLIP_ChannelAttn", "clip_channel_attn"),
        ("CLIP_SpatialAttn", "clip_spatial_attn"),
    ]

    for name, model_id in models_to_train:
        ModelClass = MODEL_REGISTRY[model_id]
        print(f"\n{'-'*55}\n  Model : {name}\n{'-'*55}")

        if model_id == "clip_baseline":
            model = ModelClass(
                model_cfg["clip_backbone"],
                model_cfg["clip_embed_dim"],
                embedding_dim=training["embedding_dim"],
                dropout=training["dropout_rate"],
                num_classes=model_cfg["num_classes"],
            ).to(device)
        else:
            model = ModelClass(
                model_cfg["clip_backbone"],
                model_cfg["clip_conv_dim"],
                embedding_dim=training["embedding_dim"],
                dropout=training["dropout_rate"],
                num_classes=model_cfg["num_classes"],
            ).to(device)

        backbone_params = list(model.visual.parameters())
        head_params = [p for p in model.parameters() if not any(p is bp for bp in backbone_params)]
        optimizer = Adam([
            {"params": backbone_params, "lr": training["learning_rate"] * 0.1},
            {"params": head_params, "lr": training["learning_rate"]},
        ])

        decay_ep = max(1, int(training["num_epochs"] * 0.65))
        scheduler = MultiStepLR(optimizer, milestones=[decay_ep], gamma=0.1)

        ckpt_dir = Path(paths["checkpoints"]) / training_dataset / model_id
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        log_file = os.path.join(logs_dir, f"train_{model_id}.csv")
        ensure_csv_header(
            log_file,
            [
                "epoch",
                "train_loss",
                "train_ce",
                "train_kl",
                "train_rank",
                "train_acc",
                "val_loss",
                "val_acc",
                "lr",
            ],
        )

        best_val_loss = float("inf")
        patience_count = 0
        start_epoch = read_last_epoch(log_file)
        last_ckpt = ckpt_dir / "last.pt"

        ckpt = load_checkpoint(last_ckpt, device)
        if ckpt and "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
            optimizer.load_state_dict(ckpt["optimizer_state"])
            scheduler.load_state_dict(ckpt["scheduler_state"])
            best_val_loss = ckpt.get("best_val_loss", best_val_loss)
            patience_count = ckpt.get("patience_count", patience_count)
            print(f"  Resumed from epoch {start_epoch}")

        for local_ep in range(training["num_epochs"]):
            global_ep = start_epoch + local_ep + 1
            model.train()

            t_loss = t_ce = t_kl = t_rank = t_correct = 0
            for imgs, labels in tqdm(train_loader, desc=f"Ep {global_ep:>3}", leave=False):
                imgs, labels = imgs.to(device), labels.to(device)
                optimizer.zero_grad()
                logits = model(imgs)
                loss, comp = clipdr_total_loss(
                    logits,
                    labels,
                    num_classes=model_cfg["num_classes"],
                    lambda_ce=loss_cfg["lambda_ce"],
                    lambda_kl=loss_cfg["lambda_kl"],
                    lambda_rank=loss_cfg["lambda_rank"],
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), training["grad_clip"])
                optimizer.step()

                t_loss += loss.item()
                t_ce += comp["ce"]
                t_kl += comp["kl"]
                t_rank += comp["rank"]
                t_correct += (logits.argmax(1) == labels).sum().item()

            scheduler.step()
            n = len(train_loader)
            train_acc = t_correct / len(train_data)

            model.eval()
            v_loss = v_correct = 0
            with torch.no_grad():
                for imgs, labels in val_loader:
                    imgs, labels = imgs.to(device), labels.to(device)
                    logits = model(imgs)
                    v_loss += torch.nn.functional.cross_entropy(logits, labels).item()
                    v_correct += (logits.argmax(1) == labels).sum().item()

            val_loss = v_loss / len(val_loader)
            val_acc = v_correct / len(val_data)
            cur_lr = optimizer.param_groups[-1]["lr"]

            print(
                f"  Ep {global_ep:>3} | "
                f"Loss {t_loss/n:.4f} "
                f"[CE {t_ce/n:.3f} KL {t_kl/n:.3f} Rank {t_rank/n:.3f}] | "
                f"Acc {train_acc:.4f}/{val_acc:.4f} | LR {cur_lr:.2e}"
            )

            with open(log_file, "a", newline="") as f:
                import csv

                csv.writer(f).writerow(
                    [
                        global_ep,
                        f"{t_loss/n:.6f}",
                        f"{t_ce/n:.6f}",
                        f"{t_kl/n:.6f}",
                        f"{t_rank/n:.6f}",
                        f"{train_acc:.6f}",
                        f"{val_loss:.6f}",
                        f"{val_acc:.6f}",
                        f"{cur_lr:.2e}",
                    ]
                )

            state = {
                "epoch": global_ep,
                "model_state": model.state_dict(),
                "optimizer_state": optimizer.state_dict(),
                "scheduler_state": scheduler.state_dict(),
                "best_val_loss": best_val_loss,
                "patience_count": patience_count,
            }
            save_checkpoint(state, last_ckpt)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_count = 0
                save_checkpoint(
                    {"epoch": global_ep, "model_state": model.state_dict(), "best_val_loss": best_val_loss},
                    ckpt_dir / "best.pt",
                )
                print(f"  Best saved (val_loss={best_val_loss:.4f})")
            else:
                patience_count += 1
                if patience_count >= training["early_stopping_patience"]:
                    print(f"  Early stopping at epoch {global_ep}")
                    break


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    cfg = load_config(args.config)
    train_all_models(cfg)


if __name__ == "__main__":
    main()

