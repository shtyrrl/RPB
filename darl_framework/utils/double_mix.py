# code modified from https://github.com/ynu-yangpeng/GLMC

import torch
import numpy as np


def mix(
    x_lt1,
    x_lt2,
    x_bal1,
    x_bal2,
    target_lt,
    target_bal,
    alpha,
    correct_cutmix_lambda=False,
):
    lam = np.random.beta(alpha, alpha)
    
    # ====mixup====
    # mixup (global)
    x_global = lam * x_lt1 + (1 - lam) * x_bal1
    # label for mixup
    target_g = lam * target_lt + (1 - lam) * target_bal

    # ====cutmix====
    # cutmix(local)
    bbx1, bby1, bbx2, bby2 = rand_bbox(x_lt2.size(), lam)
    x_local = x_lt2.clone()
    x_local[:, :, bbx1:bbx2, bby1:bby2] = x_bal2[:, :, bbx1:bbx2, bby1:bby2]
    # label for cutmix
    if correct_cutmix_lambda:
        patch_area = (bbx2 - bbx1) * (bby2 - bby1)
        image_area = x_lt2.size(2) * x_lt2.size(3)
        lam_cutmix = 1.0 - float(patch_area) / float(image_area)
    else:
        # Preserve the historical DARL behavior unless explicitly requested.
        lam_cutmix = lam
    target_l = lam_cutmix * target_lt + (1 - lam_cutmix) * target_bal

    # ====return====
    mixed={
        "x_mixup": x_global,
        "x_cutmix": x_local,
        "target_mixup": target_g,
        "target_cutmix": target_l,
        "lam": lam,
        "lam_mixup": lam,
        "lam_cutmix": lam_cutmix,
    }
    return mixed


def rand_bbox(size, lam):
    W = size[2]
    H = size[3]
    cut_rat = np.sqrt(1. - lam)
    cut_w = np.ceil(W * cut_rat).astype(int)
    cut_h = np.ceil(H * cut_rat).astype(int)

    # uniform
    cx = np.random.randint(W)
    cy = np.random.randint(H)

    bbx1 = np.clip(cx - cut_w // 2, 0, W)
    bby1 = np.clip(cy - cut_h // 2, 0, H)
    bbx2 = np.clip(cx + cut_w // 2, 0, W)
    bby2 = np.clip(cy + cut_h // 2, 0, H)

    return bbx1, bby1, bbx2, bby2
