"""Pure helpers shared by the isolated V4 ablation trainer and its tests."""

from typing import Mapping, Sequence

import torch


VALID_TAIL_GRAD_GROUPS = {"all", "few", "medium_few"}


def build_tail_sample_weights(
    targets: torch.Tensor,
    class_group: torch.Tensor,
    mode: str,
    medium_weight: float = 0.25,
) -> torch.Tensor:
    """Return per-sample weights for the selected-expert auxiliary CE.

    Shot group ids follow ``utils.shot_groups``: 0=many, 1=medium, 2=few.
    """

    mode = str(mode).lower()
    if mode not in VALID_TAIL_GRAD_GROUPS:
        raise ValueError(
            f"tail_expert_grad_groups must be one of "
            f"{sorted(VALID_TAIL_GRAD_GROUPS)}, got {mode!r}"
        )
    medium_weight = float(medium_weight)
    if not 0.0 <= medium_weight <= 1.0:
        raise ValueError("tail_expert_medium_weight must be in [0, 1]")
    if targets.ndim != 1:
        targets = targets.view(-1)
    class_group = class_group.to(device=targets.device, dtype=torch.long)
    sample_group = class_group[targets.long()]
    weights = torch.zeros_like(sample_group, dtype=torch.float32)
    if mode == "all":
        weights.fill_(1.0)
    elif mode == "few":
        weights[sample_group == 2] = 1.0
    else:
        weights[sample_group == 1] = medium_weight
        weights[sample_group == 2] = 1.0
    return weights


def choose_tail_expert(few_shot_accuracies: Sequence[float]) -> int:
    """Choose the highest few-shot-accuracy expert with stable tie breaking."""

    if len(few_shot_accuracies) == 0:
        raise ValueError("few_shot_accuracies must be non-empty")
    values = [float(value) for value in few_shot_accuracies]
    if not all(torch.isfinite(torch.tensor(values)).tolist()):
        raise ValueError("few_shot_accuracies must all be finite")
    # ``max`` returns the first item on ties, hence the lowest expert index.
    return max(range(len(values)), key=values.__getitem__)


def choose_tail_expert_from_metrics(
    metrics: Mapping[str, float], num_experts: int
) -> int:
    values = [
        float(metrics[f"expert_e{expert_idx}_few_shot_acc"])
        for expert_idx in range(int(num_experts))
    ]
    return choose_tail_expert(values)


def linear_ramp(epoch: int, start_epoch: int, end_epoch: int, maximum: float) -> float:
    """Match the repository's epoch schedule: zero through ``start_epoch``."""

    epoch = int(epoch)
    start_epoch = int(start_epoch)
    end_epoch = int(end_epoch)
    maximum = float(maximum)
    if end_epoch < start_epoch:
        raise ValueError("ramp end epoch must be >= start epoch")
    if maximum < 0.0:
        raise ValueError("ramp maximum must be non-negative")
    if epoch <= start_epoch:
        return 0.0
    if epoch >= end_epoch:
        return maximum
    span = max(end_epoch - start_epoch, 1)
    return maximum * float(epoch - start_epoch) / float(span)

