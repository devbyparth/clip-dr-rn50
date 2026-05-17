from pathlib import Path
from PIL import Image
import torch
from torch.utils.data import Dataset
from .transforms import get_aug, get_val_aug


class DRDataset(Dataset):
    def __init__(self, split_file, root_dir, size=224, aug=False):
        self.root_dir = Path(root_dir).parent
        self.transform = get_aug(size) if aug else get_val_aug(size)
        self.samples = []
        with open(split_file) as f:
            for line in f:
                line = line.strip()
                if line:
                    parts = line.split()
                    self.samples.append((parts[0], int(parts[1]) if len(parts) > 1 else 0))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path_rel, label = self.samples[idx]
        img_path = self.root_dir / path_rel
        try:
            img = Image.open(img_path).convert("RGB")
            return self.transform(img), label
        except Exception as e:
            print(f"Warn: {img_path} -- {e}")
            size = self.transform.transforms[0].size
            return torch.zeros(3, size[0], size[1]), label

