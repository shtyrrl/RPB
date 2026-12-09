import argparse
import json
from pathlib import Path

import torch
from PIL import Image

from common import atomic_json_save


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    args = parser.parse_args()
    root = Path(args.output_root)
    manifest = json.loads((root / "manifest.json").read_text())
    all_indices, total, chunk_reports = [], 0, []
    errors = []
    for item in manifest["chunks"]:
        path = root / "chunks" / Path(item["path"]).name
        payload = torch.load(path, map_location="cpu")
        images, labels, indices, split = payload["img"], payload["label"], payload["index"], payload["split"]
        report = {
            "path": str(path), "shape": list(images.shape), "dtype": str(images.dtype),
            "count": len(images), "label_min": int(labels.min()), "label_max": int(labels.max()),
            "nan": int(torch.isnan(images).sum()), "inf": int(torch.isinf(images).sum()),
            "train": int((~split).sum()), "val": int(split.sum()), "bytes": path.stat().st_size,
        }
        chunk_reports.append(report)
        expected_count = int(item["count"])
        if images.shape != (expected_count, 3, 64, 64): errors.append(f"bad shape: {path}")
        if report["label_min"] < 0 or report["label_max"] > 999: errors.append(f"bad labels: {path}")
        if report["nan"] or report["inf"]: errors.append(f"nonfinite images: {path}")
        all_indices.extend(indices.tolist())
        total += len(images)
    train_manifest = json.loads((root / "train_manifest.json").read_text())
    val_manifest = json.loads((root / "val_manifest.json").read_text())
    if total != 50000: errors.append(f"total={total}, expected 50000")
    if sorted(all_indices) != list(range(50000)): errors.append("global indices do not cover 0..49999 uniquely")
    if train_manifest["count"] != 45000: errors.append("train count is not 45000")
    if val_manifest["count"] != 5000: errors.append("val count is not 5000")
    preview = root / "ddpm_aux_ood_preview_50.png"
    if not preview.is_file(): errors.append("preview missing")
    else:
        with Image.open(preview) as image:
            preview_size = list(image.size)
    report = {"ok": not errors, "errors": errors, "total": total, "train": train_manifest["count"], "val": val_manifest["count"], "preview": str(preview), "preview_size": preview_size if preview.is_file() else None, "chunks": chunk_reports}
    atomic_json_save(report, root / "verification_report.json")
    (root / "verification_report.txt").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    if errors:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
