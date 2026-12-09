import argparse
import json
from pathlib import Path

import torch
from torchvision.utils import save_image


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", required=True)
    parser.add_argument("--count", type=int, default=50)
    args = parser.parse_args()
    root = Path(args.output_root)
    manifest = json.loads((root / "manifest.json").read_text())
    chosen, seen = [], set()
    fallback = []
    for chunk in manifest["chunks"]:
        payload = torch.load(root / "chunks" / Path(chunk["path"]).name, map_location="cpu")
        for image, label, index in zip(payload["img"], payload["label"], payload["index"]):
            item = (image, int(label), int(index))
            if int(label) not in seen and len(chosen) < args.count:
                chosen.append(item)
                seen.add(int(label))
            else:
                fallback.append(item)
        if len(chosen) >= args.count:
            break
    if len(chosen) < args.count:
        chosen.extend(fallback[: args.count - len(chosen)])
    chosen = chosen[:args.count]
    if len(chosen) != args.count:
        raise RuntimeError(f"Only found {len(chosen)} preview samples")
    images = torch.stack([x[0] for x in chosen])
    images = (images * STD + MEAN).clamp(0, 1)
    preview_path = root / "ddpm_aux_ood_preview_50.png"
    save_image(images, preview_path, nrow=10)
    labels_path = root / "preview_labels.txt"
    labels_path.write_text("\n".join(f"slot={i:02d} index={x[2]} label={x[1]}" for i, x in enumerate(chosen)) + "\n")
    print(f"[preview] path={preview_path} count={len(chosen)} unique_labels={len(set(x[1] for x in chosen))}")


if __name__ == "__main__":
    main()
