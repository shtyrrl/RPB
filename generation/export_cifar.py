import argparse
import sys
import types
from pathlib import Path

import numpy as np
import torch
from tqdm import trange


def parse_args():
    parser = argparse.ArgumentParser(
        description="Export OC_LT DDPM-generated pseudo OOD tensors for DARL training."
    )
    parser.add_argument(
        "--oclt_root",
        type=Path,
        default=Path(__file__).resolve().parent / "oclt",
        help="Path to the OC_LT repository containing diffusion.py and model/model.py.",
    )
    parser.add_argument(
        "--ckpt_path",
        type=Path,
        required=True,
        help="Path to the OC_LT DDPM checkpoint.",
    )
    parser.add_argument(
        "--out_root",
        type=Path,
        required=True,
        help="Output directory for the generated tensor dataset.",
    )
    parser.add_argument("--num_images", type=int, default=50000, help="Number of tensors to sample.")
    parser.add_argument("--val_ratio", type=float, default=0.1, help="Validation split ratio.")
    parser.add_argument("--batch_size", type=int, default=128, help="Sampling batch size.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed.")
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device to use for sampling.",
    )
    parser.add_argument(
        "--sample_method",
        type=str,
        default="cfg",
        choices=["cfg", "cond", "uncond"],
        help="Sampling method used by GaussianDiffusionSampler.",
    )
    parser.add_argument("--omega", type=float, default=1.5, help="CFG guidance weight.")

    # DDPM architecture defaults for the provided CIFAR10-LT checkpoint.
    parser.add_argument("--img_size", type=int, default=32)
    parser.add_argument("--num_class", type=int, default=10)
    parser.add_argument("--beta_1", type=float, default=1e-4)
    parser.add_argument("--beta_T", type=float, default=0.02)
    parser.add_argument("--T", type=int, default=1000)
    parser.add_argument("--ch", type=int, default=128)
    parser.add_argument("--num_res_blocks", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--var_type", type=str, default="fixedlarge")
    return parser.parse_args()


def normalize_cifar_tensor(images):
    mean = torch.tensor(
        [0.5070751592371323, 0.48654887331495095, 0.4409178433670343],
        device=images.device,
    ).view(1, 3, 1, 1)
    std = torch.tensor(
        [0.2673342858792401, 0.2564384629170883, 0.27615047132568404],
        device=images.device,
    ).view(1, 3, 1, 1)
    images_01 = (images.clamp(-1, 1) + 1.0) / 2.0
    return (images_01 - mean) / std


def import_oclt_modules(oclt_root):
    oclt_root = oclt_root.resolve()
    if str(oclt_root) not in sys.path:
        sys.path.insert(0, str(oclt_root))
    if "ipdb" not in sys.modules:
        sys.modules["ipdb"] = types.SimpleNamespace(set_trace=lambda *args, **kwargs: None)
    from diffusion import GaussianDiffusionSampler
    from model.model import UNet

    return GaussianDiffusionSampler, UNet


def main():
    args = parse_args()
    GaussianDiffusionSampler, UNet = import_oclt_modules(args.oclt_root)

    ch_mult = [1, 2, 2, 2]
    attn = [1]

    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    device = torch.device(args.device)
    print(f"[export-tensor] device={device}")
    print(f"[export-tensor] oclt_root={args.oclt_root}")
    print(f"[export-tensor] ckpt={args.ckpt_path}")
    print(f"[export-tensor] out_root={args.out_root}")
    print(f"[export-tensor] num_images={args.num_images}")

    args.out_root.mkdir(parents=True, exist_ok=True)

    model = UNet(
        T=args.T,
        ch=args.ch,
        ch_mult=ch_mult,
        attn=attn,
        num_res_blocks=args.num_res_blocks,
        dropout=args.dropout,
        cond=True,
        augm=False,
        num_class=args.num_class,
    ).to(device)

    sampler = GaussianDiffusionSampler(
        model,
        args.beta_1,
        args.beta_T,
        args.T,
        args.num_class,
        args.img_size,
        args.var_type,
    ).to(device)

    ckpt = torch.load(args.ckpt_path, map_location="cpu")
    model.load_state_dict(ckpt["ema_model"])
    model.eval()

    image_batches = []
    label_batches = []

    with torch.no_grad():
        for start in trange(0, args.num_images, args.batch_size, desc="Sampling DDPM tensor aux OOD"):
            batch_size = min(args.batch_size, args.num_images - start)
            x_t = torch.randn((batch_size, 3, args.img_size, args.img_size), device=device)

            batch_images, batch_labels = sampler(
                x_t,
                omega=args.omega,
                method=args.sample_method,
            )

            batch_images = normalize_cifar_tensor(batch_images).cpu().float()
            if batch_labels is None:
                batch_labels = -1 * torch.ones(batch_size, dtype=torch.long)
            else:
                batch_labels = batch_labels.cpu().long()

            image_batches.append(batch_images)
            label_batches.append(batch_labels)

    images = torch.cat(image_batches, dim=0)
    labels = torch.cat(label_batches, dim=0)
    num_total = int(images.shape[0])
    num_val = int(round(num_total * args.val_ratio))
    perm = torch.from_numpy(rng.permutation(num_total)).long()
    val_ids = perm[:num_val]
    train_ids = perm[num_val:]

    meta = {
        "format": "ddpm_aux_ood_tensor",
        "image_layout": "NCHW",
        "image_dtype": str(images.dtype),
        "image_space": "cifar_normalized_float32",
        "mean": [0.5070751592371323, 0.48654887331495095, 0.4409178433670343],
        "std": [0.2673342858792401, 0.2564384629170883, 0.27615047132568404],
        "sample_method": args.sample_method,
        "omega": float(args.omega),
        "ckpt_step": int(ckpt["step"]),
        "seed": int(args.seed),
        "oclt_root": str(args.oclt_root),
        "ckpt_path": str(args.ckpt_path),
    }

    train_path = args.out_root / "ddpm_aux_ood_train.pt"
    val_path = args.out_root / "ddpm_aux_ood_val.pt"

    torch.save(
        {
            "img": images[train_ids].contiguous(),
            "label": labels[train_ids].contiguous(),
            "index": train_ids.contiguous(),
            "meta": meta,
        },
        train_path,
    )
    torch.save(
        {
            "img": images[val_ids].contiguous(),
            "label": labels[val_ids].contiguous(),
            "index": val_ids.contiguous(),
            "meta": meta,
        },
        val_path,
    )

    print("[export-tensor] done")
    print(f"[export-tensor] train_pt={train_path}")
    print(f"[export-tensor] val_pt={val_path}")
    print(f"[export-tensor] train_images={len(train_ids)}")
    print(f"[export-tensor] val_images={len(val_ids)}")
    print(f"[export-tensor] total_images={num_total}")


if __name__ == "__main__":
    main()
