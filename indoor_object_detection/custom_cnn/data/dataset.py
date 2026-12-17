import os
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

class IndoorObjectDataset(Dataset):
    def __init__(self, dataset_path, split="train", image_size=416):
        self.image_dir = os.path.join(dataset_path, "images", split)
        self.label_dir = os.path.join(dataset_path, "labels", split)
        self.image_size = image_size
        exts = (".jpg", ".jpeg", ".png")
        self.image_files = sorted(
            f for f in os.listdir(self.image_dir)
            if f.lower().endswith(exts) and os.path.isfile(
                os.path.join(self.label_dir, os.path.splitext(f)[0] + ".txt")
            )
        )
    def __len__(self):
        return len(self.image_files)
    def __getitem__(self, index):
        name = self.image_files[index]
        image = Image.open(os.path.join(self.image_dir, name)).convert("RGB")
        ow, oh = image.size
        scale = min(self.image_size / ow, self.image_size / oh)
        nw, nh = round(ow * scale), round(oh * scale)
        image = image.resize((nw, nh), Image.Resampling.BILINEAR)
        canvas = Image.new("RGB", (self.image_size, self.image_size), (114, 114, 114))
        px, py = (self.image_size - nw) // 2, (self.image_size - nh) // 2
        canvas.paste(image, (px, py))
        arr = np.asarray(canvas, dtype=np.float32) / 255.0
        image_tensor = torch.from_numpy(arr).permute(2, 0, 1)
        label_path = os.path.join(self.label_dir, os.path.splitext(name)[0] + ".txt")
        rows = []
        with open(label_path, encoding="utf-8") as f:
            for line in f:
                v = line.strip().split()
                if len(v) != 5: continue
                cls, cx, cy, bw, bh = map(float, v)
                rows.append([int(cls),
                    (cx * ow * scale + px) / self.image_size,
                    (cy * oh * scale + py) / self.image_size,
                    (bw * ow * scale) / self.image_size,
                    (bh * oh * scale) / self.image_size])
        return image_tensor, torch.tensor(rows, dtype=torch.float32).reshape(-1, 5)

def collate_fn(batch):
    images, rows = [], []
    for batch_idx, (image, targets) in enumerate(batch):
        images.append(image)
        if len(targets):
            bi = torch.full((len(targets), 1), batch_idx, dtype=torch.float32)
            rows.append(torch.cat((bi, targets), dim=1))
    targets = torch.cat(rows) if rows else torch.zeros((0, 6), dtype=torch.float32)
    return torch.stack(images), targets
