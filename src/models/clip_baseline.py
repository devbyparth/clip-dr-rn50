import torch.nn as nn
import torch.nn.functional as F
import clip


class CLIPBaselineModel(nn.Module):
    def __init__(self, clip_backbone, clip_embed_dim, embedding_dim=256, num_classes=5, dropout=0.0):
        super().__init__()
        clip_model, _ = clip.load(clip_backbone, device="cpu")
        clip_model.float()
        self.visual = clip_model.visual
        self.projection = nn.Sequential(
            nn.Linear(clip_embed_dim, embedding_dim),
            nn.ReLU()
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, num_classes)

    def forward(self, images):
        x = self.visual(images)
        x = self.projection(x.float())
        x = F.normalize(x, p=2, dim=1)
        x = self.dropout(x)
        return self.fc(x)

