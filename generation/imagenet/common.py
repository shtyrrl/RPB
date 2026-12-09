import hashlib
import json
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch


def load_config(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def import_oclt(config):
    root = str(Path(config["oclt_root"]).resolve())
    if root not in sys.path:
        sys.path.insert(0, root)
    from diffusion import GaussianDiffusionSampler, GaussianDiffusionTrainer
    from model.model import UNet
    return UNet, GaussianDiffusionTrainer, GaussianDiffusionSampler


def build_model(config, UNet):
    return UNet(
        T=int(config["T"]), ch=int(config["ch"]), ch_mult=list(config["ch_mult"]),
        attn=list(config["attn"]), num_res_blocks=int(config["num_res_blocks"]),
        dropout=float(config["dropout"]), cond=bool(config["conditional"]),
        augm=False, num_class=int(config["num_class"]),
    )


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(str(tmp), str(path))


def atomic_json_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    os.replace(str(tmp), str(path))


def file_sha256(path, block_size=1024 * 1024):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            block = handle.read(block_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()
