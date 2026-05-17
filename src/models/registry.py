from .clip_baseline import CLIPBaselineModel
from .clip_channel_attn import CLIPChannelAttnModel
from .clip_spatial_attn import CLIPSpatialAttnModel

MODEL_REGISTRY = {
    "clip_baseline": CLIPBaselineModel,
    "clip_channel_attn": CLIPChannelAttnModel,
    "clip_spatial_attn": CLIPSpatialAttnModel,
}

