import torch.nn as nn
import torch.nn.functional as F
import clip


class CLIPSpatialAttnModel(nn.Module):
    def __init__(self, clip_backbone, clip_conv_dim, embedding_dim=256, num_classes=5, dropout=0.0):
        super().__init__()
        clip_model, _ = clip.load(clip_backbone, device="cpu")
        clip_model.float()
        self.visual = clip_model.visual
        self._feat = None
        self.visual.layer4.register_forward_hook(self._save_feat)

        self.spatial_attention = nn.Sequential(
            nn.Conv2d(clip_conv_dim, clip_conv_dim // 4, 1),
            nn.ReLU(),
            nn.Conv2d(clip_conv_dim // 4, 1, 1),
            nn.Sigmoid(),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.projection = nn.Sequential(nn.Linear(clip_conv_dim, embedding_dim), nn.ReLU())
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(embedding_dim, num_classes)

    def _save_feat(self, module, input, output):
        self._feat = output

    def forward(self, images):
        _ = self.visual(images)
        x = self._feat.float()
        sa = self.spatial_attention(x)
        x = x * sa
        x = self.pool(x).flatten(1)
        x = self.projection(x)
        x = F.normalize(x, p=2, dim=1)
        x = self.dropout(x)
        return self.fc(x)

