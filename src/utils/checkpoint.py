import torch


def load_checkpoint(path, device):
    if not path.exists():
        return None
    return torch.load(path, map_location=device, weights_only=True)


def save_checkpoint(state, path):
    torch.save(state, path)

