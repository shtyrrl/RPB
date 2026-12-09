import numpy as np
import torch


MANY_SHOT = 0
MEDIUM_SHOT = 1
FEW_SHOT = 2
NUM_SHOT_GROUPS = 3


def build_class_group(cls_num_list, device=None):
    """Build the shared many/medium/few class mapping used by model and trainer."""
    counts = np.asarray(cls_num_list, dtype=np.int64)
    if counts.ndim != 1 or counts.size == 0:
        raise ValueError("cls_num_list must be a non-empty one-dimensional sequence")

    sorted_counts = np.sort(counts)[::-1]
    num_classes = int(counts.size)
    many_threshold = sorted_counts[num_classes // 3]
    medium_threshold = sorted_counts[2 * num_classes // 3]

    group = np.zeros_like(counts, dtype=np.int64)
    group[counts > many_threshold] = MANY_SHOT
    group[(counts <= many_threshold) & (counts >= medium_threshold)] = MEDIUM_SHOT
    group[counts < medium_threshold] = FEW_SHOT
    return torch.tensor(group, dtype=torch.long, device=device)


def class_group_masks(cls_num_list):
    group = build_class_group(cls_num_list).cpu().numpy()
    return group == MANY_SHOT, group == MEDIUM_SHOT, group == FEW_SHOT
