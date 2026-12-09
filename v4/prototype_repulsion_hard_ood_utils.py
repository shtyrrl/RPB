"""Feature-prototype helpers for V4-C-PFR hard OOD mining."""

import math
from typing import Dict, Sequence, Tuple

import torch
import torch.nn.functional as F


VALID_PROTOTYPE_TARGET_GROUPS = {"many_medium", "all"}


def split_and_normalize_expert_features(
    features: torch.Tensor,
    num_experts: int,
    eps: float = 1e-12,
) -> Tuple[torch.Tensor, ...]:
    """Convert concatenated post-GAP features [B,E*D] to E unit tensors."""

    if not torch.is_tensor(features):
        raise TypeError("features must be a tensor")
    if features.ndim > 2:
        features = features.flatten(start_dim=1)
    if features.ndim != 2:
        raise ValueError("features must have shape [B,E*D]")
    num_experts = int(num_experts)
    if num_experts <= 0:
        raise ValueError("num_experts must be positive")
    if features.shape[1] % num_experts != 0:
        raise ValueError(
            f"feature dimension {features.shape[1]} is not divisible by "
            f"num_experts={num_experts}"
        )
    chunks = torch.chunk(features.float(), num_experts, dim=1)
    return tuple(F.normalize(chunk, dim=1, eps=float(eps)) for chunk in chunks)


def prototype_target_mask(
    class_group: torch.Tensor, target_groups: str
) -> torch.Tensor:
    """Return the class mask for shot ids 0=many, 1=medium, 2=few."""

    target_groups = str(target_groups).lower()
    if target_groups not in VALID_PROTOTYPE_TARGET_GROUPS:
        raise ValueError(
            "prototype_target_groups must be one of "
            f"{sorted(VALID_PROTOTYPE_TARGET_GROUPS)}"
        )
    if target_groups == "all":
        return torch.ones_like(class_group, dtype=torch.bool)
    return (class_group == 0) | (class_group == 1)


def allocate_prototype_state(
    num_experts: int,
    num_classes: int,
    feature_dim: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Allocate per-expert prototypes, radii, and initialization masks."""

    shape = (int(num_experts), int(num_classes))
    prototypes = torch.zeros(*shape, int(feature_dim), device=device)
    prototype_initialized = torch.zeros(*shape, dtype=torch.bool, device=device)
    radii = torch.zeros(*shape, device=device)
    radius_initialized = torch.zeros(*shape, dtype=torch.bool, device=device)
    return prototypes, prototype_initialized, radii, radius_initialized


@torch.no_grad()
def update_prototype_statistics(
    expert_features: Sequence[torch.Tensor],
    targets: torch.Tensor,
    prototypes: torch.Tensor,
    prototype_initialized: torch.Tensor,
    radii: torch.Tensor,
    radius_initialized: torch.Tensor,
    momentum: float = 0.9,
    radius_quantile: float = 0.9,
) -> None:
    """Update detached EMA prototypes and class radii in place."""

    momentum = float(momentum)
    radius_quantile = float(radius_quantile)
    if not 0.0 <= momentum < 1.0:
        raise ValueError("momentum must be in [0,1)")
    if not 0.0 <= radius_quantile <= 1.0:
        raise ValueError("radius_quantile must be in [0,1]")
    if len(expert_features) != prototypes.shape[0]:
        raise ValueError("expert feature count does not match prototype state")
    if prototypes.shape[:2] != prototype_initialized.shape:
        raise ValueError("prototype initialization mask has invalid shape")
    if radii.shape != prototype_initialized.shape:
        raise ValueError("radius tensor has invalid shape")
    if radius_initialized.shape != prototype_initialized.shape:
        raise ValueError("radius initialization mask has invalid shape")

    targets = targets.detach().long().view(-1)
    if targets.numel() == 0:
        return
    if int(targets.min().item()) < 0 or int(targets.max().item()) >= prototypes.shape[1]:
        raise ValueError("targets contain a class outside prototype state")

    for expert_idx, features in enumerate(expert_features):
        features = F.normalize(features.detach().float(), dim=1)
        if features.shape[0] != targets.shape[0]:
            raise ValueError("feature and target batch sizes differ")
        if features.shape[1] != prototypes.shape[2]:
            raise ValueError("feature dimension does not match prototype state")
        for class_tensor in targets.unique():
            class_idx = int(class_tensor.item())
            class_features = features[targets == class_idx]
            class_mean = F.normalize(class_features.mean(dim=0), dim=0)
            if prototype_initialized[expert_idx, class_idx]:
                updated = (
                    momentum * prototypes[expert_idx, class_idx]
                    + (1.0 - momentum) * class_mean
                )
                prototypes[expert_idx, class_idx] = F.normalize(updated, dim=0)
            else:
                prototypes[expert_idx, class_idx] = class_mean
                prototype_initialized[expert_idx, class_idx] = True

            proto = prototypes[expert_idx, class_idx].unsqueeze(0)
            distances = 1.0 - (class_features * proto).sum(dim=1)
            batch_radius = torch.quantile(distances.float(), radius_quantile)
            if radius_initialized[expert_idx, class_idx]:
                radii[expert_idx, class_idx] = (
                    momentum * radii[expert_idx, class_idx]
                    + (1.0 - momentum) * batch_radius
                )
            else:
                radii[expert_idx, class_idx] = batch_radius
                radius_initialized[expert_idx, class_idx] = True

    if not torch.isfinite(prototypes).all() or not torch.isfinite(radii).all():
        raise FloatingPointError("non-finite prototype statistics")


def _graph_zero(expert_features: Sequence[torch.Tensor]) -> torch.Tensor:
    if len(expert_features) == 0:
        return torch.tensor(0.0)
    return sum((0.0 * feature.sum() for feature in expert_features))


def prototype_repulsion_loss(
    expert_ood_features: Sequence[torch.Tensor],
    prototypes: torch.Tensor,
    prototype_initialized: torch.Tensor,
    radii: torch.Tensor,
    radius_initialized: torch.Tensor,
    class_group: torch.Tensor,
    target_groups: str = "many_medium",
    margin: float = 0.1,
    hard_mining: bool = False,
    hard_topk_ratio: float = 0.25,
    hard_min_count: int = 16,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Push hard OOD features beyond the nearest ID class radius."""

    margin = float(margin)
    if margin < 0.0:
        raise ValueError("prototype distance margin must be non-negative")
    hard_mining = bool(hard_mining)
    hard_topk_ratio = float(hard_topk_ratio)
    hard_min_count = int(hard_min_count)
    if not 0.0 < hard_topk_ratio <= 1.0:
        raise ValueError("hard_topk_ratio must be in (0, 1]")
    if hard_min_count < 1:
        raise ValueError("hard_min_count must be >= 1")
    if len(expert_ood_features) != prototypes.shape[0]:
        raise ValueError("expert feature count does not match prototype state")

    class_group = class_group.to(device=prototypes.device, dtype=torch.long)
    group_mask = prototype_target_mask(class_group, target_groups)
    losses = []
    all_distances = []
    all_violations = []
    all_nearest_groups = []
    valid_class_counts = []
    raw_loss_count = 0
    selected_loss_count = 0

    detached_prototypes = prototypes.detach()
    detached_radii = radii.detach()
    for expert_idx, features in enumerate(expert_ood_features):
        valid = (
            group_mask
            & prototype_initialized[expert_idx]
            & radius_initialized[expert_idx]
        )
        valid_indices = valid.nonzero(as_tuple=False).view(-1)
        valid_class_counts.append(float(valid_indices.numel()))
        if valid_indices.numel() == 0:
            continue
        features = F.normalize(features.float(), dim=1)
        proto = detached_prototypes[expert_idx, valid_indices]
        distance = 1.0 - torch.matmul(features, proto.t())
        nearest_distance, nearest_local = distance.min(dim=1)
        nearest_class = valid_indices[nearest_local]
        boundary = detached_radii[expert_idx, nearest_class] + margin
        violation_amount = boundary - nearest_distance
        per_sample_loss = F.relu(violation_amount)
        raw_loss_count += int(per_sample_loss.numel())
        if hard_mining and per_sample_loss.numel() > 0:
            hard_count = int(math.ceil(per_sample_loss.numel() * hard_topk_ratio))
            hard_count = max(hard_count, min(hard_min_count, per_sample_loss.numel()))
            hard_count = min(hard_count, per_sample_loss.numel())
            selected_loss = torch.topk(
                per_sample_loss, k=hard_count, largest=True
            ).values
        else:
            selected_loss = per_sample_loss
        selected_loss_count += int(selected_loss.numel())
        losses.append(selected_loss)
        all_distances.append(nearest_distance.detach())
        all_violations.append((violation_amount.detach() > 0).float())
        all_nearest_groups.append(class_group[nearest_class].detach())

    if not losses:
        zero = _graph_zero(expert_ood_features)
        return zero, {
            "valid_class_count_many": 0.0,
            "valid_class_count_medium": 0.0,
            "ood_nearest_distance_mean": 0.0,
            "ood_nearest_distance_p10": 0.0,
            "ood_nearest_distance_p50": 0.0,
            "ood_violation_rate": 0.0,
            "ood_nearest_many_ratio": 0.0,
            "ood_nearest_medium_ratio": 0.0,
            "ood_hard_mining_enabled": float(hard_mining),
            "ood_hard_topk_ratio": float(hard_topk_ratio),
            "ood_hard_selected_ratio": 0.0,
            "ood_hard_selected_count": 0.0,
        }

    flat_losses = torch.cat(losses)
    loss = flat_losses.mean()
    distances = torch.cat(all_distances).float()
    violations = torch.cat(all_violations).float()
    nearest_groups = torch.cat(all_nearest_groups)
    valid_classes = group_mask & prototype_initialized.all(dim=0) & radius_initialized.all(dim=0)
    stats = {
        "valid_class_count_many": float((valid_classes & (class_group == 0)).sum().item()),
        "valid_class_count_medium": float((valid_classes & (class_group == 1)).sum().item()),
        "ood_nearest_distance_mean": float(distances.mean().item()),
        "ood_nearest_distance_p10": float(torch.quantile(distances, 0.10).item()),
        "ood_nearest_distance_p50": float(torch.quantile(distances, 0.50).item()),
        "ood_violation_rate": float(violations.mean().item()),
        "ood_nearest_many_ratio": float((nearest_groups == 0).float().mean().item()),
        "ood_nearest_medium_ratio": float((nearest_groups == 1).float().mean().item()),
        "ood_hard_mining_enabled": float(hard_mining),
        "ood_hard_topk_ratio": float(hard_topk_ratio),
        "ood_hard_selected_ratio": (
            float(selected_loss_count) / float(max(raw_loss_count, 1))
        ),
        "ood_hard_selected_count": float(selected_loss_count),
    }
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite prototype repulsion loss")
    return loss, stats


def prototype_anchor_loss(
    expert_id_features: Sequence[torch.Tensor],
    targets: torch.Tensor,
    prototypes: torch.Tensor,
    prototype_initialized: torch.Tensor,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Weakly anchor balanced ID features to detached own-class prototypes."""

    if len(expert_id_features) != prototypes.shape[0]:
        raise ValueError("expert feature count does not match prototype state")
    targets = targets.long().view(-1)
    losses = []
    distances_for_stats = []
    detached_prototypes = prototypes.detach()
    for expert_idx, features in enumerate(expert_id_features):
        valid = prototype_initialized[expert_idx, targets]
        if not bool(valid.any()):
            continue
        normalized = F.normalize(features.float(), dim=1)
        own_proto = detached_prototypes[expert_idx, targets]
        own_distance = 1.0 - (normalized * own_proto).sum(dim=1)
        losses.append(own_distance[valid])
        distances_for_stats.append(own_distance[valid].detach())

    if not losses:
        return _graph_zero(expert_id_features), {
            "id_own_distance_mean": 0.0,
            "id_own_distance_p90": 0.0,
        }
    distances = torch.cat(losses)
    stats_distances = torch.cat(distances_for_stats).float()
    loss = distances.mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite prototype anchor loss")
    return loss, {
        "id_own_distance_mean": float(stats_distances.mean().item()),
        "id_own_distance_p90": float(torch.quantile(stats_distances, 0.90).item()),
    }
