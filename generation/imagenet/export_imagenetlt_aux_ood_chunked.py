import argparse
import gc
import json
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch

from common import atomic_json_save, atomic_torch_save, build_model, file_sha256, import_oclt, load_config, seed_everything


IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def normalize_imagenet(images):
    mean = images.new_tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
    std = images.new_tensor(IMAGENET_STD).view(1, 3, 1, 1)
    images_01 = (images.clamp(-1, 1) + 1.0) / 2.0
    return (images_01 - mean) / std


@torch.no_grad()
def sample_batch(sampler, batch_size, config, device):
    x_t = torch.randn(batch_size, 3, int(config["img_size"]), int(config["img_size"]), device=device)
    labels = torch.randint(0, int(config["num_class"]), (batch_size,), device=device)
    method = config["sample_method"]
    omega = float(config["omega"])
    for time_step in reversed(range(int(config["T"]))):
        t = torch.full((batch_size,), time_step, device=device, dtype=torch.long)
        mean, log_var = sampler.p_mean_variance(x_t=x_t, t=t, y=labels, omega=omega, method=method)
        noise = torch.randn_like(x_t) if time_step > 0 else 0
        x_t = mean + torch.exp(0.5 * log_var) * noise
    return x_t.clamp(-1, 1), labels


def validate_chunk(path, expected_count, start, end):
    try:
        payload = torch.load(path, map_location="cpu")
        images = payload["img"]
        labels = payload["label"]
        indices = payload["index"]
        valid = (
            tuple(images.shape) == (expected_count, 3, 64, 64)
            and labels.shape == (expected_count,)
            and indices.tolist() == list(range(start, end))
            and int(labels.min()) >= 0 and int(labels.max()) < 1000
            and bool(torch.isfinite(images).all())
        )
        return valid, payload
    except Exception:
        return False, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-images", type=int)
    parser.add_argument("--chunk-size", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument(
        "--start-index",
        type=int,
        default=0,
        help="Global sample index to resume from; existing chunks ending at this index are retained.",
    )
    args = parser.parse_args()

    config = load_config(args.config)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    checkpoint_config = checkpoint.get("config", {})
    expected_hash = config.get("train_list_sha256")
    if checkpoint_config.get("train_list_sha256") != expected_hash:
        raise ValueError("DDPM checkpoint and generation config specify different training splits")
    for key in ["num_class", "img_size", "T", "beta_1", "beta_T", "var_type", "ch", "ch_mult", "attn", "num_res_blocks", "dropout", "conditional"]:
        if key in checkpoint_config:
            config[key] = checkpoint_config[key]
    config["num_images"] = args.num_images or int(config["num_images"])
    config["chunk_size"] = args.chunk_size or int(config["chunk_size"])
    config["sample_batch_size"] = args.batch_size or int(config["sample_batch_size"])
    if int(config["img_size"]) != 64 or int(config["num_class"]) != 1000:
        raise ValueError("This exporter requires the requested ImageNet-LT 1000-class 64x64 checkpoint")

    output_root = Path(config["project_root"]) / "outputs" / f"DDPM_AUX_OOD_IMAGENETLT_TENSOR_{args.run_id}"
    chunks_dir = output_root / "chunks"
    chunks_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    UNet, _, Sampler = import_oclt(config)
    model = build_model(config, UNet).to(device)
    model.load_state_dict(checkpoint["ema_model"])
    model.eval()
    sampler = Sampler(model, float(config["beta_1"]), float(config["beta_T"]), int(config["T"]), int(config["num_class"]), int(config["img_size"]), config["var_type"]).to(device)

    total = int(config["num_images"])
    chunk_size = int(config["chunk_size"])
    batch_size = int(config["sample_batch_size"])
    start_index = int(args.start_index)
    if not 0 <= start_index <= total:
        raise ValueError(f"--start-index must be in [0, {total}], got {start_index}")
    split_rng = np.random.default_rng(int(config["seed"]))
    split_perm = split_rng.permutation(total)
    val_count = int(round(total * float(config["val_ratio"])))
    is_val = np.zeros(total, dtype=np.bool_)
    is_val[split_perm[:val_count]] = True
    manifest_chunks = []
    start_time = time.time()

    # Preserve valid chunks generated with an earlier (possibly larger) chunk size.
    # This allows, for example, retaining 3x10k chunks and resuming with 5k chunks.
    chunk_pattern = re.compile(r"ddpm_aux_ood_part_(\d{6})_(\d{6})\.pt")
    for existing_path in sorted(chunks_dir.glob("ddpm_aux_ood_part_*.pt")):
        match = chunk_pattern.fullmatch(existing_path.name)
        if match is None:
            continue
        existing_start = int(match.group(1)) - 1
        existing_end = int(match.group(2))
        if existing_end > start_index:
            continue
        existing_count = existing_end - existing_start
        valid, payload = validate_chunk(
            existing_path, existing_count, existing_start, existing_end
        )
        if not valid:
            raise RuntimeError(f"Existing prefix chunk failed validation: {existing_path}")
        manifest_chunks.append({
            "path": str(existing_path),
            "start": existing_start,
            "end": existing_end,
            "count": existing_count,
            "bytes": existing_path.stat().st_size,
            "sha256": file_sha256(existing_path),
        })
        print(f"[resume] retained prefix chunk: {existing_path}", flush=True)
        del payload

    covered = sum(item["count"] for item in manifest_chunks)
    if covered != start_index:
        raise RuntimeError(
            f"Existing prefix chunks cover {covered} samples, expected exactly {start_index}"
        )

    boundaries = config.get("chunk_boundaries")
    if boundaries is None:
        boundaries = list(range(start_index + chunk_size, total, chunk_size)) + [total]
    elif sorted(set(boundaries)) != boundaries or boundaries[-1] != total or boundaries[0] <= 0:
        raise ValueError("Invalid chunk boundaries for the requested total")
    stops = [start_index] + [end for end in boundaries if end > start_index]
    for chunk_id, (start, end) in enumerate(zip(stops, stops[1:]), start=len(manifest_chunks)):
        count = end - start
        path = chunks_dir / f"ddpm_aux_ood_part_{start+1:06d}_{end:06d}.pt"
        if path.is_file():
            valid, payload = validate_chunk(path, count, start, end)
            if valid:
                print(f"[resume] valid chunk skipped: {path}", flush=True)
                manifest_chunks.append({"path": str(path), "start": start, "end": end, "count": count, "bytes": path.stat().st_size, "sha256": file_sha256(path)})
                del payload
                continue
            path.rename(path.with_suffix(path.suffix + ".invalid"))

        seed_everything(int(config["seed"]) + chunk_id)
        image_parts, label_parts = [], []
        made = 0
        while made < count:
            current = min(batch_size, count - made)
            images, labels = sample_batch(sampler, current, config, device)
            image_parts.append(normalize_imagenet(images).cpu().float())
            label_parts.append(labels.cpu().long())
            made += current
            if made % max(batch_size, 100) == 0 or made == count:
                elapsed = time.time() - start_time
                done = start + made
                generated_this_run = done - start_index
                rate = generated_this_run / max(elapsed, 1e-9)
                print(f"[sample] chunk={chunk_id+1} local={made}/{count} total={done}/{total} images_per_s={rate:.4f} eta_h={(total-done)/max(rate,1e-9)/3600:.2f}", flush=True)

        images = torch.cat(image_parts, dim=0)
        labels = torch.cat(label_parts, dim=0)
        indices = torch.arange(start, end, dtype=torch.long)
        split = torch.from_numpy(is_val[start:end].copy())
        meta = {
            "format": "ddpm_aux_ood_tensor_chunked_v1", "dataset": "ImageNet-LT",
            "num_class": 1000, "image_layout": "NCHW", "image_dtype": str(images.dtype),
            "image_space": "imagenet_normalized_float32", "mean": IMAGENET_MEAN, "std": IMAGENET_STD,
            "img_size": 64, "sample_method": config["sample_method"], "omega": float(config["omega"]),
            "seed": int(config["seed"]) + chunk_id, "chunk_id": chunk_id, "chunk_start": start,
            "chunk_end": end, "total_images": total, "checkpoint_step": int(checkpoint["step"]),
            "checkpoint_path": str(Path(args.checkpoint).resolve()),
            "model": {key: config[key] for key in ["ch", "ch_mult", "attn", "num_res_blocks", "dropout", "conditional"]},
            "diffusion": {key: config[key] for key in ["T", "beta_1", "beta_T", "var_type"]},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        atomic_torch_save({"img": images, "label": labels, "index": indices, "split": split, "meta": meta}, path)
        valid, reloaded = validate_chunk(path, count, start, end)
        if not valid:
            raise RuntimeError(f"Saved chunk failed validation: {path}")
        info = {"path": str(path), "start": start, "end": end, "count": count, "bytes": path.stat().st_size, "sha256": file_sha256(path)}
        manifest_chunks.append(info)
        print(f"[chunk] path={path} shape={tuple(images.shape)} dtype={images.dtype} label_min={int(labels.min())} label_max={int(labels.max())} index={start}..{end-1} nan={int(torch.isnan(images).sum())} inf={int(torch.isinf(images).sum())} bytes={path.stat().st_size} cumulative={end}", flush=True)
        del images, labels, indices, split, image_parts, label_parts, reloaded
        gc.collect()
        torch.cuda.empty_cache()

    manifest = {
        "format": "ddpm_aux_ood_manifest_v1", "dataset": "ImageNet-LT", "total_images": total,
        "train_count": total - val_count, "val_count": val_count, "checkpoint": str(Path(args.checkpoint).resolve()),
        "config": config, "chunks": manifest_chunks,
    }
    atomic_json_save(manifest, output_root / "manifest.json")
    atomic_json_save({"split": "train", "count": total-val_count, "indices": np.flatnonzero(~is_val).tolist(), "manifest": str(output_root / "manifest.json")}, output_root / "train_manifest.json")
    atomic_json_save({"split": "val", "count": val_count, "indices": np.flatnonzero(is_val).tolist(), "manifest": str(output_root / "manifest.json")}, output_root / "val_manifest.json")
    (Path(config["project_root"]) / "outputs" / "latest_ddpm_aux_ood_imagenetlt.txt").write_text(str(output_root) + "\n")
    print(f"[complete] output_root={output_root} total={total} train={total-val_count} val={val_count}", flush=True)


if __name__ == "__main__":
    main()
