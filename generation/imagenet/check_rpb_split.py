"""Verify chunk integrity and the actual training and validation views seen by RPB."""

import hashlib
import json
import sys
from pathlib import Path

import torch


def main():
    root = Path(sys.argv[1]).resolve()
    manifest_path = root / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    torch.set_num_threads(2)
    report = {}
    total = 0
    for entry in manifest["chunks"]:
        path = root / "chunks" / Path(entry["path"]).name
        with path.open("rb") as f:
            digest = hashlib.sha256()
            for block in iter(lambda: f.read(1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Chunk checksum or size mismatch: {path}")
        if entry["start"] != total or entry["end"] != total + entry["count"]:
            raise ValueError(f"Non-contiguous range in {path}")
        total = entry["end"]

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "darl_framework"))
    from utils.data_loader.ood_data_loader import ManifestTensorOODDataset

    seen = set()
    for split, expected_count in (("train", 45_000), ("val", 5_000)):
        dataset = ManifestTensorOODDataset(str(manifest_path), split)
        idx = dataset.indices.tolist()
        expected = json.loads((root / f"{split}_manifest.json").read_text())["indices"]
        if idx != expected or len(set(idx)) != expected_count or seen.intersection(idx):
            raise ValueError(f"Invalid {split} split")
        if dataset.images.dtype != torch.float32 or dataset.images.shape != (expected_count, 3, 64, 64):
            raise ValueError(f"Invalid {split} tensor shape or dtype")
        if not all(torch.isfinite(batch).all().item() for batch in dataset.images.split(256)):
            raise ValueError(f"Nonfinite values in {split} images")
        seen.update(idx)
        report[split] = len(dataset)
        del dataset
    if total != 50_000 or seen != set(range(total)):
        raise ValueError("Incomplete auxiliary pool")
    report["chunks_with_verified_sha256"] = len(manifest["chunks"])
    report["loader"] = "ManifestTensorOODDataset"
    report["manifest"] = str(manifest_path)
    (root / "rpb_split_verification.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
