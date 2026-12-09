"""Adaptive loss-mass selection for V4-C-PFR auxiliary OOD features."""

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F

from v4.prototype_repulsion_hard_ood_utils import (
    VALID_PROTOTYPE_TARGET_GROUPS,
    prototype_target_mask,
)


VALID_OOD_SELECTION_MODES = {"all", "fixed", "loss_mass"}
SELECTION_MODE_CODE = {"all": 0.0, "fixed": 1.0, "loss_mass": 2.0}


def _graph_zero(expert_features: Sequence[torch.Tensor]) -> torch.Tensor:
    if not expert_features:
        return torch.tensor(0.0)
    return sum(0.0 * feature.sum() for feature in expert_features)


def _empty_stats(selection_mode, fixed_ratio, loss_mass_target):
    return {
        "valid_class_count_many": 0.0,
        "valid_class_count_medium": 0.0,
        "ood_nearest_distance_mean": 0.0,
        "ood_nearest_distance_p10": 0.0,
        "ood_nearest_distance_p50": 0.0,
        "ood_violation_rate": 0.0,
        "ood_nearest_many_ratio": 0.0,
        "ood_nearest_medium_ratio": 0.0,
        "ood_hard_mining_enabled": float(selection_mode != "all"),
        "ood_hard_topk_ratio": float(fixed_ratio),
        "ood_hard_selected_ratio": 0.0,
        "ood_hard_selected_count": 0.0,
        "ood_selection_mode_code": SELECTION_MODE_CODE[selection_mode],
        "ood_selected_loss_mass": 0.0,
        "ood_loss_mass_target": float(loss_mass_target),
        "ood_constraint_min_hit_rate": 0.0,
        "ood_constraint_max_hit_rate": 0.0,
        "ood_constraint_conflict_rate": 0.0,
        "ood_zero_loss_rate": 0.0,
    }


def _validate_selection_config(
    selection_mode,
    fixed_ratio,
    loss_mass_target,
    min_ratio,
    max_ratio,
    min_count,
):
    if selection_mode not in VALID_OOD_SELECTION_MODES:
        raise ValueError(
            "selection_mode must be one of "
            f"{sorted(VALID_OOD_SELECTION_MODES)}"
        )
    if not 0.0 < fixed_ratio <= 1.0:
        raise ValueError("fixed_ratio must be in (0, 1]")
    if not 0.0 < loss_mass_target <= 1.0:
        raise ValueError("loss_mass_target must be in (0, 1]")
    if not 0.0 <= min_ratio <= max_ratio <= 1.0:
        raise ValueError("adaptive ratios must satisfy 0 <= min <= max <= 1")
    if min_count < 1:
        raise ValueError("min_count must be >= 1")


def prototype_repulsion_adaptive_loss(
    expert_ood_features: Sequence[torch.Tensor],
    prototypes: torch.Tensor,
    prototype_initialized: torch.Tensor,
    radii: torch.Tensor,
    radius_initialized: torch.Tensor,
    class_group: torch.Tensor,
    target_groups: str = "many_medium",
    margin: float = 0.15,
    selection_mode: str = "loss_mass",
    fixed_ratio: float = 0.25,
    loss_mass_target: float = 0.8,
    min_ratio: float = 0.1,
    max_ratio: float = 0.6,
    min_count: int = 16,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Apply all, fixed Top-K, or adaptive loss-mass PFR selection per expert."""

    margin = float(margin)
    selection_mode = str(selection_mode).lower()
    fixed_ratio = float(fixed_ratio)
    loss_mass_target = float(loss_mass_target)
    min_ratio = float(min_ratio)
    max_ratio = float(max_ratio)
    min_count = int(min_count)
    if margin < 0.0:
        raise ValueError("prototype distance margin must be non-negative")
    if target_groups not in VALID_PROTOTYPE_TARGET_GROUPS:
        raise ValueError(
            "target_groups must be one of "
            f"{sorted(VALID_PROTOTYPE_TARGET_GROUPS)}"
        )
    _validate_selection_config(
        selection_mode,
        fixed_ratio,
        loss_mass_target,
        min_ratio,
        max_ratio,
        min_count,
    )
    if len(expert_ood_features) != prototypes.shape[0]:
        raise ValueError("expert feature count does not match prototype state")

    class_group = class_group.to(device=prototypes.device, dtype=torch.long)
    group_mask = prototype_target_mask(class_group, target_groups)
    losses = []
    all_distances = []
    all_violations = []
    all_nearest_groups = []
    raw_loss_count = 0
    selected_loss_count = 0
    zero_loss_count = 0
    raw_loss_sum = 0.0
    selected_loss_sum = 0.0
    active_expert_count = 0
    min_hit_count = 0
    max_hit_count = 0
    constraint_conflict_count = 0

    detached_prototypes = prototypes.detach()
    detached_radii = radii.detach()
    for expert_idx, features in enumerate(expert_ood_features):
        valid = (
            group_mask
            & prototype_initialized[expert_idx]
            & radius_initialized[expert_idx]
        )
        valid_indices = valid.nonzero(as_tuple=False).view(-1)
        if valid_indices.numel() == 0:
            continue

        active_expert_count += 1
        features = F.normalize(features.float(), dim=1)
        proto = detached_prototypes[expert_idx, valid_indices]
        distance = 1.0 - torch.matmul(features, proto.t())
        nearest_distance, nearest_local = distance.min(dim=1)
        nearest_class = valid_indices[nearest_local]
        boundary = detached_radii[expert_idx, nearest_class] + margin
        per_sample_loss = F.relu(boundary - nearest_distance)
        if not torch.isfinite(per_sample_loss).all():
            raise FloatingPointError("non-finite per-sample prototype loss")

        sample_count = int(per_sample_loss.numel())
        raw_loss_count += sample_count
        zero_loss_count += int((per_sample_loss.detach() == 0).sum().item())
        raw_loss_sum += float(per_sample_loss.detach().sum().item())

        if selection_mode == "all" or sample_count == 0:
            selected_loss = per_sample_loss
        elif selection_mode == "fixed":
            selected_count = int(math.ceil(sample_count * fixed_ratio))
            selected_count = max(selected_count, min(min_count, sample_count))
            selected_count = min(selected_count, sample_count)
            selected_loss = torch.topk(
                per_sample_loss, k=selected_count, largest=True
            ).values
        else:
            sorted_loss = torch.sort(per_sample_loss, descending=True).values
            detached_sorted = sorted_loss.detach().float()
            total_loss = detached_sorted.sum()
            lower_count = max(
                min(min_count, sample_count),
                int(math.ceil(sample_count * min_ratio)),
            )
            requested_upper = min(
                sample_count, int(math.ceil(sample_count * max_ratio))
            )
            if lower_count > requested_upper:
                constraint_conflict_count += 1
            upper_count = max(lower_count, requested_upper)

            if float(total_loss.item()) > 0.0:
                target_loss = loss_mass_target * total_loss
                mass_count = int(
                    torch.searchsorted(
                        detached_sorted.cumsum(dim=0), target_loss
                    ).item()
                ) + 1
            else:
                mass_count = lower_count
            if mass_count < lower_count:
                min_hit_count += 1
            if mass_count > upper_count:
                max_hit_count += 1
            selected_count = max(lower_count, min(mass_count, upper_count))
            selected_loss = sorted_loss[:selected_count]

        selected_loss_count += int(selected_loss.numel())
        selected_loss_sum += float(selected_loss.detach().sum().item())
        losses.append(selected_loss)
        all_distances.append(nearest_distance.detach())
        all_violations.append(((boundary - nearest_distance).detach() > 0).float())
        all_nearest_groups.append(class_group[nearest_class].detach())

    if not losses:
        return _graph_zero(expert_ood_features), _empty_stats(
            selection_mode, fixed_ratio, loss_mass_target
        )

    flat_losses = torch.cat(losses)
    loss = flat_losses.mean()
    distances = torch.cat(all_distances).float()
    violations = torch.cat(all_violations).float()
    nearest_groups = torch.cat(all_nearest_groups)
    valid_classes = (
        group_mask
        & prototype_initialized.all(dim=0)
        & radius_initialized.all(dim=0)
    )
    divisor = float(max(active_expert_count, 1))
    stats = {
        "valid_class_count_many": float(
            (valid_classes & (class_group == 0)).sum().item()
        ),
        "valid_class_count_medium": float(
            (valid_classes & (class_group == 1)).sum().item()
        ),
        "ood_nearest_distance_mean": float(distances.mean().item()),
        "ood_nearest_distance_p10": float(torch.quantile(distances, 0.10).item()),
        "ood_nearest_distance_p50": float(torch.quantile(distances, 0.50).item()),
        "ood_violation_rate": float(violations.mean().item()),
        "ood_nearest_many_ratio": float(
            (nearest_groups == 0).float().mean().item()
        ),
        "ood_nearest_medium_ratio": float(
            (nearest_groups == 1).float().mean().item()
        ),
        "ood_hard_mining_enabled": float(selection_mode != "all"),
        "ood_hard_topk_ratio": float(fixed_ratio),
        "ood_hard_selected_ratio": float(selected_loss_count)
        / float(max(raw_loss_count, 1)),
        "ood_hard_selected_count": float(selected_loss_count),
        "ood_selection_mode_code": SELECTION_MODE_CODE[selection_mode],
        "ood_selected_loss_mass": selected_loss_sum / raw_loss_sum
        if raw_loss_sum > 0.0
        else 0.0,
        "ood_loss_mass_target": float(loss_mass_target),
        "ood_constraint_min_hit_rate": float(min_hit_count) / divisor,
        "ood_constraint_max_hit_rate": float(max_hit_count) / divisor,
        "ood_constraint_conflict_rate": float(constraint_conflict_count) / divisor,
        "ood_zero_loss_rate": float(zero_loss_count)
        / float(max(raw_loss_count, 1)),
    }
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite adaptive prototype repulsion loss")
    return loss, stats
