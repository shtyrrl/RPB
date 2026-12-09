import argparse
import copy
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from common import atomic_json_save, atomic_torch_save, build_model, import_oclt, load_config, seed_everything
from imagenetlt_dataset import ImageNetLTDataset


def ema_update(source, target, decay):
    with torch.no_grad():
        for src, dst in zip(source.parameters(), target.parameters()):
            dst.mul_(decay).add_(src, alpha=1.0 - decay)
        for src, dst in zip(source.buffers(), target.buffers()):
            dst.copy_(src)


def infinite_loader(loader):
    while True:
        for batch in loader:
            yield batch


def rng_state():
    return {
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        "numpy": np.random.get_state(),
    }


def restore_rng(state):
    if not state:
        return
    torch.set_rng_state(state["torch"])
    if torch.cuda.is_available() and state.get("cuda") is not None:
        torch.cuda.set_rng_state_all(state["cuda"])
    np.random.set_state(state["numpy"])


def find_latest(checkpoint_dir):
    pointer = checkpoint_dir / "latest_checkpoint.txt"
    if pointer.is_file():
        candidate = Path(pointer.read_text().strip())
        if candidate.is_file():
            return candidate
    candidates = sorted(checkpoint_dir.glob("ckpt_*.pt"))
    return candidates[-1] if candidates else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.total_steps is not None:
        config["total_steps"] = args.total_steps
    if args.batch_size is not None:
        config["batch_size"] = args.batch_size
    if args.num_workers is not None:
        config["num_workers"] = args.num_workers
    config["run_id"] = args.run_id
    seed_everything(int(config["seed"]))
    device = torch.device(args.device)

    project = Path(config["project_root"])
    checkpoint_dir = project / "checkpoints" / args.run_id
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    atomic_json_save(config, checkpoint_dir / "resolved_config.json")

    dataset = ImageNetLTDataset(config["data_root"], config["train_list"], config["img_size"], True)
    report = dataset.validate()
    print("[data] " + json.dumps(report, sort_keys=True), flush=True)
    generator = torch.Generator().manual_seed(int(config["seed"]))
    loader = DataLoader(
        dataset, batch_size=int(config["batch_size"]), shuffle=True,
        num_workers=int(config["num_workers"]), drop_last=True,
        pin_memory=True, persistent_workers=int(config["num_workers"]) > 0,
        generator=generator,
    )
    batches = infinite_loader(loader)

    UNet, Trainer, _ = import_oclt(config)
    model = build_model(config, UNet).to(device)
    ema_model = copy.deepcopy(model).to(device).eval()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["lr"]))
    warmup = int(config["warmup"])
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, lr_lambda=lambda step: min(step, warmup) / max(1, warmup)
    )

    counts = Counter(dataset.targets)
    class_counts = torch.tensor([counts[i] for i in range(int(config["num_class"]))], dtype=torch.float32)
    class_weight = (class_counts / class_counts.sum()).unsqueeze(0)
    label_weight = torch.pow(class_weight.T @ class_weight, float(config["tr_tau"]))
    trainer = Trainer(
        model, float(config["beta_1"]), float(config["beta_T"]), int(config["T"]),
        dataset, int(config["num_class"]), bool(config["cfg"]), class_weight,
        transfer_x0=bool(config["transfer_x0"]), transfer_mode=config["transfer_mode"],
        transfer_tr_tau=bool(config["transfer_tr_tau"]), label_weight_tr=label_weight,
    ).to(device)

    step = 0
    latest = None if args.fresh else find_latest(checkpoint_dir)
    if latest is not None:
        checkpoint = torch.load(latest, map_location="cpu")
        model.load_state_dict(checkpoint["net_model"])
        ema_model.load_state_dict(checkpoint["ema_model"])
        optimizer.load_state_dict(checkpoint["optim"])
        scheduler.load_state_dict(checkpoint["sched"])
        step = int(checkpoint["step"])
        restore_rng(checkpoint.get("rng_state"))
        print(f"[resume] path={latest} step={step}", flush=True)

    micro_batch = int(config["batch_size"])
    effective_batch = int(config["effective_batch_size"])
    accumulate = max(1, math.ceil(effective_batch / micro_batch))
    total_steps = int(config["total_steps"])
    save_step = int(config["save_step"])
    grad_clip = float(config["grad_clip"])
    start_time = time.time()
    model.train()

    while step < total_steps:
        optimizer.zero_grad()
        running_loss = 0.0
        for _ in range(accumulate):
            images, labels = next(batches)
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            loss_ddpm, _ = trainer(images, labels)
            loss = loss_ddpm.mean() / accumulate
            loss.backward()
            running_loss += float(loss.detach())
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        scheduler.step()
        ema_update(model, ema_model, float(config["ema_decay"]))
        step += 1

        if step <= 10 or step % 100 == 0:
            elapsed = time.time() - start_time
            rate = step / max(elapsed, 1e-9)
            remaining = (total_steps - step) / max(rate, 1e-9)
            allocated = torch.cuda.memory_allocated(device) / 2**30 if device.type == "cuda" else 0
            reserved = torch.cuda.memory_reserved(device) / 2**30 if device.type == "cuda" else 0
            print(
                f"[train] step={step}/{total_steps} loss={running_loss:.6f} "
                f"lr={scheduler.get_last_lr()[0]:.8g} steps_per_s={rate:.4f} "
                f"eta_h={remaining/3600:.2f} gpu_alloc_gb={allocated:.2f} gpu_reserved_gb={reserved:.2f}",
                flush=True,
            )

        if (save_step > 0 and step % save_step == 0) or step == total_steps:
            path = checkpoint_dir / f"ckpt_{step:06d}.pt"
            payload = {
                "net_model": model.state_dict(), "ema_model": ema_model.state_dict(),
                "optim": optimizer.state_dict(), "sched": scheduler.state_dict(), "step": step,
                "config": config, "rng_state": rng_state(), "class_counts": class_counts,
            }
            atomic_torch_save(payload, path)
            (checkpoint_dir / "latest_checkpoint.txt").write_text(str(path) + "\n")
            print(f"[checkpoint] path={path}", flush=True)

    print(f"[complete] step={step} checkpoint={find_latest(checkpoint_dir)}", flush=True)


if __name__ == "__main__":
    main()
