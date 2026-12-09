import argparse
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


class ImageNetLTDataset(Dataset):
    def __init__(self, root, list_file, img_size=64, training=True):
        self.root = Path(root)
        self.list_file = Path(list_file)
        self.img_size = int(img_size)
        self.samples = []
        self.targets = []
        with self.list_file.open("r", encoding="utf-8") as handle:
            for line_no, raw in enumerate(handle, 1):
                fields = raw.strip().rsplit(maxsplit=1)
                if not fields:
                    continue
                if len(fields) != 2:
                    raise ValueError(f"Malformed line {line_no} in {self.list_file}: {raw!r}")
                rel_path, label_text = fields
                label = int(label_text)
                if not 0 <= label < 1000:
                    raise ValueError(f"Label {label} outside [0,999] at line {line_no}")
                self.samples.append((self.root / rel_path, label))
                self.targets.append(label)
        if not self.samples:
            raise ValueError(f"No samples found in {self.list_file}")
        if training:
            self.transform = transforms.Compose([
                transforms.RandomResizedCrop(self.img_size),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])
        else:
            resize = int(round(self.img_size / 0.875))
            self.transform = transforms.Compose([
                transforms.Resize(resize),
                transforms.CenterCrop(self.img_size),
                transforms.ToTensor(),
                transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
            ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        with path.open("rb") as handle:
            image = Image.open(handle).convert("RGB")
        return self.transform(image), label

    def validate(self, random_checks=100, seed=123):
        counts = Counter(self.targets)
        labels = sorted(counts)
        if labels != list(range(1000)):
            missing = sorted(set(range(1000)) - set(labels))
            raise ValueError(f"Expected labels 0..999; missing={missing[:20]}")
        rng = random.Random(seed)
        check_ids = rng.sample(range(len(self.samples)), min(random_checks, len(self.samples)))
        missing_paths = [str(self.samples[i][0]) for i in check_ids if not self.samples[i][0].is_file()]
        if missing_paths:
            raise FileNotFoundError(f"Missing sampled ImageNet-LT paths: {missing_paths[:10]}")
        corrupt = []
        for i in check_ids:
            try:
                with self.samples[i][0].open("rb") as handle:
                    Image.open(handle).convert("RGB").load()
            except Exception as exc:
                corrupt.append({"path": str(self.samples[i][0]), "error": repr(exc)})
        if corrupt:
            raise RuntimeError(f"Corrupt sampled images: {corrupt[:10]}")
        return {
            "root": str(self.root),
            "list_file": str(self.list_file),
            "num_samples": len(self.samples),
            "num_classes": len(labels),
            "min_class_count": min(counts.values()),
            "max_class_count": max(counts.values()),
            "random_paths_checked": len(check_ids),
        }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    config = json.loads(Path(args.config).read_text())
    dataset = ImageNetLTDataset(
        config["data_root"], config["train_list"], config["img_size"], training=True
    )
    report = dataset.validate()
    loader = torch.utils.data.DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    images, labels = next(iter(loader))
    report.update({
        "batch_shape": list(images.shape),
        "batch_min": float(images.min()),
        "batch_max": float(images.max()),
        "batch_label_min": int(labels.min()),
        "batch_label_max": int(labels.max()),
    })
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
