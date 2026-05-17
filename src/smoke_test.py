import torch
from models.clip_baseline import CLIPBaselineModel


def main():
    model = CLIPBaselineModel("RN50", 1024, embedding_dim=256, num_classes=5, dropout=0.0)
    x = torch.randn(2, 3, 224, 224)
    with torch.no_grad():
        y = model(x)
    print("Smoke test OK:", y.shape)


if __name__ == "__main__":
    main()

