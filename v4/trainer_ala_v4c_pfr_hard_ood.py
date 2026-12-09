"""Isolated V4-C-PFR trainer with hard OOD feature mining."""

from os import makedirs

import torch
import torch.nn.functional as F
from torchvision.utils import make_grid

from model.trainer.trainer_ddpm_pseudo_ood_filter import _as_bool
from utils import MetricTracker, autocast

from v4.ablation_utils import linear_ramp
from v4.prototype_repulsion_hard_ood_utils import (
    VALID_PROTOTYPE_TARGET_GROUPS,
    allocate_prototype_state,
    prototype_anchor_loss,
    prototype_repulsion_loss,
    split_and_normalize_expert_features,
    update_prototype_statistics,
)
from v4.trainer_ala_v4_ablation import ALAV4TailGradientAblationTrainer


class ALAV4CPFRHardOODTrainer(ALAV4TailGradientAblationTrainer):
    """V4-C-PFR plus top-k hard auxiliary OOD feature repulsion."""

    PFR_STATE_VERSION = 2

    def __init__(
        self,
        *args,
        enable_prototype_repulsion=True,
        prototype_target_groups="many_medium",
        prototype_momentum=0.9,
        prototype_radius_quantile=0.9,
        prototype_distance_margin=0.1,
        prototype_loss_weight_max=0.01,
        prototype_anchor_ratio=0.1,
        prototype_loss_start_epoch=60,
        prototype_loss_ramp_end_epoch=100,
        prototype_hard_mining=True,
        prototype_hard_topk_ratio=0.25,
        prototype_hard_min_count=16,
        pfr_ood_keep_mode="all",
        pfr_use_tail_safe_weights=False,
        ood_loss_reduction="raw_batch_mean",
        **kwargs,
    ):
        # These fields must exist before the V4 superclass restores trainer_state.
        self.enable_prototype_repulsion = _as_bool(enable_prototype_repulsion)
        self.prototype_target_groups = str(prototype_target_groups).lower()
        self.feature_prototype_momentum = float(prototype_momentum)
        self.feature_radius_quantile = float(prototype_radius_quantile)
        self.prototype_distance_margin = float(prototype_distance_margin)
        self.prototype_loss_weight_max = float(prototype_loss_weight_max)
        self.prototype_anchor_ratio = float(prototype_anchor_ratio)
        self.prototype_loss_start_epoch = int(prototype_loss_start_epoch)
        self.prototype_loss_ramp_end_epoch = int(prototype_loss_ramp_end_epoch)
        self.prototype_hard_mining = _as_bool(prototype_hard_mining)
        self.prototype_hard_topk_ratio = float(prototype_hard_topk_ratio)
        self.prototype_hard_min_count = int(prototype_hard_min_count)
        self.pfr_ood_keep_mode = str(pfr_ood_keep_mode).lower()
        self.pfr_use_tail_safe_weights = _as_bool(pfr_use_tail_safe_weights)
        requested_ood_loss_reduction = str(ood_loss_reduction).lower()

        self.feature_class_prototypes = None
        self.feature_prototype_initialized = None
        self.feature_class_radii = None
        self.feature_radius_initialized = None
        self._last_pfr_stats = self._empty_pfr_stats()

        self._validate_pfr_config()
        super().__init__(*args, **kwargs)
        self.ood_loss_reduction = requested_ood_loss_reduction

        if self.tail_expert_grad_groups not in {"few", "medium_few"}:
            raise ValueError(
                "V4-C-PFR requires tail_expert_grad_groups='few' or 'medium_few'"
            )
        if abs(self.fusion_grad_ratio - 0.05) > 1e-12:
            raise ValueError("V4-C-PFR baseline requires fusion_grad_ratio=0.05")
        if self.fusion_grad_scope != "tail_head":
            raise ValueError("V4-C-PFR baseline requires fusion_grad_scope='tail_head'")

        original_keys = list(self.train_metrics._data.index)
        pfr_keys = [
            "loss_feat_ood",
            "loss_feat_anchor",
            "loss_pfr",
            "prototype_effective_weight",
            "pfr_ood_keep_mode_shot_target_ratio",
            "pfr_use_tail_safe_weights",
            "prototype_valid_class_count_many",
            "prototype_valid_class_count_medium",
            "prototype_ood_nearest_distance_mean",
            "prototype_ood_nearest_distance_p10",
            "prototype_ood_nearest_distance_p50",
            "prototype_ood_violation_rate",
            "prototype_ood_nearest_many_ratio",
            "prototype_ood_nearest_medium_ratio",
            "prototype_ood_hard_selected_ratio",
            "prototype_ood_hard_selected_count",
            "prototype_ood_hard_topk_ratio",
            "prototype_id_own_distance_mean",
            "prototype_id_own_distance_p90",
            "prototype_grad_norm",
        ]
        self.train_metrics = MetricTracker(
            *(original_keys + [key for key in pfr_keys if key not in original_keys]),
            writer=self.writer,
        )
        self.logger.info(
            "V4-C-PFR enabled=%s target=%s momentum=%.3f radius_q=%.3f "
            "margin=%.3f lambda_max=%.4f anchor_ratio=%.3f schedule=%d-%d "
            "hard=%s topk=%.3f min=%d",
            self.enable_prototype_repulsion,
            self.prototype_target_groups,
            self.feature_prototype_momentum,
            self.feature_radius_quantile,
            self.prototype_distance_margin,
            self.prototype_loss_weight_max,
            self.prototype_anchor_ratio,
            self.prototype_loss_start_epoch,
            self.prototype_loss_ramp_end_epoch,
            self.prototype_hard_mining,
            self.prototype_hard_topk_ratio,
            self.prototype_hard_min_count,
        )
        self.logger.info(
            "V4-C-PFR OOD keep_mode=%s tail_safe_weights=%s",
            self.pfr_ood_keep_mode,
            self.pfr_use_tail_safe_weights,
        )

    def _validate_pfr_config(self):
        if self.prototype_target_groups not in VALID_PROTOTYPE_TARGET_GROUPS:
            raise ValueError(
                "prototype_target_groups must be one of "
                f"{sorted(VALID_PROTOTYPE_TARGET_GROUPS)}"
            )
        if not 0.0 <= self.feature_prototype_momentum < 1.0:
            raise ValueError("prototype_momentum must be in [0,1)")
        if not 0.0 <= self.feature_radius_quantile <= 1.0:
            raise ValueError("prototype_radius_quantile must be in [0,1]")
        if self.prototype_distance_margin < 0.0:
            raise ValueError("prototype_distance_margin must be non-negative")
        if self.prototype_loss_weight_max < 0.0:
            raise ValueError("prototype_loss_weight_max must be non-negative")
        if self.prototype_anchor_ratio < 0.0:
            raise ValueError("prototype_anchor_ratio must be non-negative")
        if self.prototype_loss_ramp_end_epoch < self.prototype_loss_start_epoch:
            raise ValueError("prototype loss ramp end must be >= start epoch")
        if not 0.0 < self.prototype_hard_topk_ratio <= 1.0:
            raise ValueError("prototype_hard_topk_ratio must be in (0, 1]")
        if self.prototype_hard_min_count < 1:
            raise ValueError("prototype_hard_min_count must be >= 1")
        if self.pfr_ood_keep_mode not in {"all", "shot_target_ratio"}:
            raise ValueError("pfr_ood_keep_mode must be all or shot_target_ratio")

    def _pfr_build_keep_mask(self, scores_ood):
        if self.pfr_ood_keep_mode == "all":
            return self._build_unfiltered_v2_keep_mask(scores_ood)

        self._last_v2_stats = {}
        keep_mask = self._build_target_ratio_mask(scores_ood)
        tail_prob = self._tail_prob(scores_ood)
        self._last_v2_stats.update(
            {
                "tail_safe_tail_prob_mean": self._mean_item(tail_prob),
                "tail_safe_kept_tail_prob_mean": self._mean_item(tail_prob[keep_mask]),
                "tail_proto_reject_ratio": 0.0,
                "tail_proto_risk_mean": 0.0,
            }
        )
        return keep_mask, torch.zeros_like(scores_ood["msp"])

    @staticmethod
    def _empty_pfr_stats():
        return {
            "valid_class_count_many": 0.0,
            "valid_class_count_medium": 0.0,
            "ood_nearest_distance_mean": 0.0,
            "ood_nearest_distance_p10": 0.0,
            "ood_nearest_distance_p50": 0.0,
            "ood_violation_rate": 0.0,
            "ood_nearest_many_ratio": 0.0,
            "ood_nearest_medium_ratio": 0.0,
            "ood_hard_mining_enabled": 0.0,
            "ood_hard_topk_ratio": 0.0,
            "ood_hard_selected_ratio": 0.0,
            "ood_hard_selected_count": 0.0,
            "id_own_distance_mean": 0.0,
            "id_own_distance_p90": 0.0,
            "prototype_grad_norm": 0.0,
        }

    def _effective_prototype_weight(self, epoch):
        if not self.enable_prototype_repulsion:
            return 0.0
        return linear_ramp(
            epoch,
            self.prototype_loss_start_epoch,
            self.prototype_loss_ramp_end_epoch,
            self.prototype_loss_weight_max,
        )

    def _ensure_feature_prototype_state(self, expert_features):
        num_experts = len(expert_features)
        if num_experts == 0:
            raise ValueError("no expert features were provided")
        feature_dim = int(expert_features[0].shape[1])
        expected = (num_experts, self.train_num_classes, feature_dim)
        if self.feature_class_prototypes is None:
            (
                self.feature_class_prototypes,
                self.feature_prototype_initialized,
                self.feature_class_radii,
                self.feature_radius_initialized,
            ) = allocate_prototype_state(
                num_experts,
                self.train_num_classes,
                feature_dim,
                self.device,
            )
            return
        if tuple(self.feature_class_prototypes.shape) != expected:
            raise ValueError(
                "restored prototype shape mismatch: "
                f"got={tuple(self.feature_class_prototypes.shape)} expected={expected}"
            )
        expected_mask = expected[:2]
        if tuple(self.feature_prototype_initialized.shape) != expected_mask:
            raise ValueError("restored prototype initialization mask shape mismatch")
        if tuple(self.feature_class_radii.shape) != expected_mask:
            raise ValueError("restored prototype radius shape mismatch")
        if tuple(self.feature_radius_initialized.shape) != expected_mask:
            raise ValueError("restored radius initialization mask shape mismatch")
        self.feature_class_prototypes = self.feature_class_prototypes.to(self.device)
        self.feature_prototype_initialized = self.feature_prototype_initialized.to(
            self.device
        )
        self.feature_class_radii = self.feature_class_radii.to(self.device)
        self.feature_radius_initialized = self.feature_radius_initialized.to(self.device)

    def _split_output_features(self, output):
        features = self._extract_features(output)
        if features is None:
            raise TypeError("V4-C-PFR requires model output['feat']")
        return split_and_normalize_expert_features(
            features, self._fusion_module().num_experts
        )

    def _compute_pfr_losses(self, feat_bal, target_bal, feat_ood):
        self._ensure_feature_prototype_state(feat_ood)
        loss_feat_ood, repulsion_stats = prototype_repulsion_loss(
            feat_ood,
            self.feature_class_prototypes,
            self.feature_prototype_initialized,
            self.feature_class_radii,
            self.feature_radius_initialized,
            self._shot_class_group,
            target_groups=self.prototype_target_groups,
            margin=self.prototype_distance_margin,
            hard_mining=self.prototype_hard_mining,
            hard_topk_ratio=self.prototype_hard_topk_ratio,
            hard_min_count=self.prototype_hard_min_count,
        )
        loss_anchor, anchor_stats = prototype_anchor_loss(
            feat_bal,
            target_bal,
            self.feature_class_prototypes,
            self.feature_prototype_initialized,
        )
        self._last_pfr_stats = self._empty_pfr_stats()
        self._last_pfr_stats.update(repulsion_stats)
        self._last_pfr_stats.update(anchor_stats)
        return loss_feat_ood, loss_anchor

    def _update_feature_prototypes(self, feat_lt, target_lt, feat_bal, target_bal):
        self._ensure_feature_prototype_state(feat_lt)
        combined_features = tuple(
            torch.cat([lt.detach(), bal.detach()], dim=0)
            for lt, bal in zip(feat_lt, feat_bal)
        )
        combined_targets = torch.cat([target_lt.detach(), target_bal.detach()], dim=0)
        update_prototype_statistics(
            combined_features,
            combined_targets,
            self.feature_class_prototypes,
            self.feature_prototype_initialized,
            self.feature_class_radii,
            self.feature_radius_initialized,
            momentum=self.feature_prototype_momentum,
            radius_quantile=self.feature_radius_quantile,
        )

    @staticmethod
    def _pfr_grad_norm(loss, feature_tensors):
        if not loss.requires_grad or float(loss.detach().abs().item()) == 0.0:
            return 0.0
        grads = torch.autograd.grad(
            loss,
            tuple(feature_tensors),
            retain_graph=True,
            allow_unused=True,
        )
        squared = None
        for grad in grads:
            if grad is None:
                continue
            value = grad.detach().float().pow(2).sum()
            squared = value if squared is None else squared + value
        return 0.0 if squared is None else float(squared.sqrt().item())

    def _v4_trainer_state(self):
        state = super()._v4_trainer_state()
        state.update(
            {
                "pfr_state_version": self.PFR_STATE_VERSION,
                "enable_prototype_repulsion": self.enable_prototype_repulsion,
                "prototype_target_groups": self.prototype_target_groups,
                "feature_prototype_momentum": self.feature_prototype_momentum,
                "feature_radius_quantile": self.feature_radius_quantile,
                "prototype_distance_margin": self.prototype_distance_margin,
                "prototype_loss_weight_max": self.prototype_loss_weight_max,
                "prototype_anchor_ratio": self.prototype_anchor_ratio,
                "prototype_loss_start_epoch": self.prototype_loss_start_epoch,
                "prototype_loss_ramp_end_epoch": self.prototype_loss_ramp_end_epoch,
                "prototype_hard_mining": self.prototype_hard_mining,
                "prototype_hard_topk_ratio": self.prototype_hard_topk_ratio,
                "prototype_hard_min_count": self.prototype_hard_min_count,
                "pfr_ood_keep_mode": self.pfr_ood_keep_mode,
                "pfr_use_tail_safe_weights": self.pfr_use_tail_safe_weights,
                "feature_class_prototypes": self._cpu_or_none(
                    self.feature_class_prototypes
                ),
                "feature_prototype_initialized": self._cpu_or_none(
                    self.feature_prototype_initialized
                ),
                "feature_class_radii": self._cpu_or_none(self.feature_class_radii),
                "feature_radius_initialized": self._cpu_or_none(
                    self.feature_radius_initialized
                ),
            }
        )
        return state

    @staticmethod
    def _cpu_or_none(value):
        return None if value is None else value.detach().cpu()

    def _restore_v4_trainer_state(self, state):
        super()._restore_v4_trainer_state(state)
        if "pfr_state_version" not in state:
            if self.enable_prototype_repulsion:
                raise ValueError("PFR resume checkpoint has no prototype trainer state")
            return
        if int(state["pfr_state_version"]) != self.PFR_STATE_VERSION:
            raise ValueError("unsupported PFR trainer state version")
        saved_target = str(state["prototype_target_groups"]).lower()
        if saved_target != self.prototype_target_groups:
            raise ValueError(
                "resume prototype_target_groups mismatch: "
                f"checkpoint={saved_target} config={self.prototype_target_groups}"
            )
        scalar_checks = {
            "enable_prototype_repulsion": self.enable_prototype_repulsion,
            "feature_prototype_momentum": self.feature_prototype_momentum,
            "feature_radius_quantile": self.feature_radius_quantile,
            "prototype_distance_margin": self.prototype_distance_margin,
            "prototype_loss_weight_max": self.prototype_loss_weight_max,
            "prototype_anchor_ratio": self.prototype_anchor_ratio,
            "prototype_loss_start_epoch": self.prototype_loss_start_epoch,
            "prototype_loss_ramp_end_epoch": self.prototype_loss_ramp_end_epoch,
            "prototype_hard_mining": self.prototype_hard_mining,
            "prototype_hard_topk_ratio": self.prototype_hard_topk_ratio,
            "prototype_hard_min_count": self.prototype_hard_min_count,
            "pfr_ood_keep_mode": self.pfr_ood_keep_mode,
            "pfr_use_tail_safe_weights": self.pfr_use_tail_safe_weights,
        }
        for key, current in scalar_checks.items():
            if key not in state:
                raise ValueError(f"PFR resume checkpoint is missing {key}")
            saved = state[key]
            if isinstance(current, bool):
                matches = bool(saved) == current
            elif isinstance(current, int):
                matches = int(saved) == current
            elif isinstance(current, str):
                matches = str(saved).lower() == current.lower()
            else:
                matches = abs(float(saved) - float(current)) <= 1e-12
            if not matches:
                raise ValueError(
                    f"PFR resume config mismatch for {key}: "
                    f"checkpoint={saved} config={current}"
                )
        tensor_keys = (
            "feature_class_prototypes",
            "feature_prototype_initialized",
            "feature_class_radii",
            "feature_radius_initialized",
        )
        values = [state.get(key) for key in tensor_keys]
        if any(value is None for value in values) and not all(
            value is None for value in values
        ):
            raise ValueError("incomplete PFR prototype state in checkpoint")
        if all(value is not None for value in values):
            self.feature_class_prototypes = values[0].to(self.device)
            self.feature_prototype_initialized = values[1].to(self.device)
            self.feature_class_radii = values[2].to(self.device)
            self.feature_radius_initialized = values[3].to(self.device)

    def _forward_training_batches(self, data_lt, data_bal, data_ood):
        return self.model(data_lt), self.model(data_bal), self.model(data_ood)

    def _train_epoch(self, epoch):
        self.model.train()
        self.real_model._hook_before_iter()
        self.train_metrics.reset()
        if hasattr(self.criterion, "_hook_before_epoch"):
            self.criterion._hook_before_epoch(epoch)

        effective_ood_weight = self._effective_ood_loss_weight(epoch)
        effective_fusion_weight = self._effective_fusion_weight(epoch)
        effective_tail_ratio = self._effective_tail_expert_ratio(epoch)
        effective_prototype_weight = self._effective_prototype_weight(epoch)

        for batch_idx, ((data_lt, target_lt), (data_bal, target_bal)) in enumerate(
            zip(self.train_loader, self.train_loader_bal)
        ):
            ood_batch = next(self.ood_data_iter)
            data_lt = self._extract_primary_view(data_lt).to(self.device)
            target_lt = target_lt.to(self.device)
            data_bal = self._extract_primary_view(data_bal).to(self.device)
            target_bal = target_bal.to(self.device)
            data_ood = self._extract_ood_tensor(ood_batch)
            if data_ood.ndim == 3:
                data_ood = data_ood.unsqueeze(0)
            data_ood = data_ood.to(self.device)
            if data_ood.shape[-2:] != data_lt.shape[-2:]:
                data_ood = F.interpolate(
                    data_ood,
                    size=data_lt.shape[-2:],
                    mode="bilinear",
                    align_corners=False,
                )
            self.optimizer.zero_grad()

            with autocast():
                outputs_lt, outputs_bal, outputs_ood = self._forward_training_batches(
                    data_lt, data_bal, data_ood
                )
                loss_lt, calib_lt = self._unpack_criterion_result(
                    self.criterion(outputs_lt, target_lt)
                )
                loss_bal, _ = self._unpack_criterion_result(
                    self.criterion(outputs_bal, target_bal)
                )
                loss_id = loss_lt + loss_bal

                logits_lt_raw = self._extract_energy_logits(outputs_lt)
                logits_bal_raw = self._extract_energy_logits(outputs_bal)
                logits_id_for_energy = torch.cat(
                    [logits_lt_raw, logits_bal_raw], dim=0
                )
                logits_ood_raw = self._extract_energy_logits(outputs_ood)
                scores_ood = self._compute_ood_scores(logits_ood_raw)
                keep_mask, proto_risk = self._pfr_build_keep_mask(scores_ood)
                kept_count = int(keep_mask.sum().item())
                raw_count = int(keep_mask.numel())

                loss_ood_id_margin = 0.0 * loss_id
                loss_ood_ood_margin = 0.0 * loss_id
                loss_ood_rank = 0.0 * loss_id
                if effective_ood_weight <= 0:
                    loss_ood = 0.0 * loss_id
                    ood_weight_mean = 0.0
                    ood_weight_sum_over_raw = 0.0
                    ood_effective_pressure = 0.0
                else:
                    if self.pfr_use_tail_safe_weights:
                        weights = self._compute_v2_sample_weights(
                            scores_ood, keep_mask, proto_risk
                        ).to(dtype=scores_ood["energy"].dtype)
                    else:
                        weights = torch.ones(
                            kept_count,
                            device=logits_ood_raw.device,
                            dtype=scores_ood["energy"].dtype,
                        )
                    (
                        loss_ood,
                        loss_ood_id_margin,
                        loss_ood_ood_margin,
                        loss_ood_rank,
                    ) = self._compute_dual_energy_rank_loss(
                        logits_id=logits_id_for_energy,
                        scores_ood=scores_ood,
                        keep_mask=keep_mask,
                        weights=weights,
                    )
                    if weights.numel() > 0:
                        ood_weight_mean = float(weights.detach().mean().item())
                        ood_weight_sum_over_raw = float(
                            weights.detach().sum().item() / float(max(raw_count, 1))
                        )
                    else:
                        ood_weight_mean = 0.0
                        ood_weight_sum_over_raw = 0.0
                    ood_effective_pressure = ood_weight_sum_over_raw

                self._last_v2_stats.update(
                    {
                        "ood_weight_mean": ood_weight_mean,
                        "ood_weight_sum_over_raw": ood_weight_sum_over_raw,
                        "ood_effective_pressure": ood_effective_pressure,
                    }
                )

                feat_lt = self._split_output_features(outputs_lt)
                feat_bal = self._split_output_features(outputs_bal)
                feat_ood = self._split_output_features(outputs_ood)
                if self.enable_prototype_repulsion:
                    loss_feat_ood, loss_feat_anchor = self._compute_pfr_losses(
                        feat_bal, target_bal, feat_ood
                    )
                else:
                    loss_feat_ood = 0.0 * sum(f.sum() for f in feat_ood)
                    loss_feat_anchor = 0.0 * sum(f.sum() for f in feat_bal)
                    self._last_pfr_stats = self._empty_pfr_stats()
                loss_pfr = (
                    loss_feat_ood
                    + self.prototype_anchor_ratio * loss_feat_anchor
                )

                expert_logits_bal = self._extract_expert_logits_bec(outputs_bal)
                (
                    loss_fusion_all,
                    loss_fusion_reg,
                    fusion_objective,
                ) = self._compute_fusion_parameter_objective(
                    expert_logits_bal, target_bal, epoch
                )
                loss_tail_expert = self._compute_tail_expert_objective(
                    expert_logits_bal, target_bal
                )
                weighted_pfr = effective_prototype_weight * loss_pfr
                base_loss = (
                    self.id_loss_weight * loss_id
                    + effective_ood_weight * loss_ood
                    + weighted_pfr
                )
                loss = (
                    base_loss
                    + fusion_objective
                    + effective_tail_ratio * loss_tail_expert
                )

            pfr_grad_norm = self._pfr_grad_norm(
                weighted_pfr, tuple(feat_ood) + tuple(feat_bal)
            )
            self._last_pfr_stats["prototype_grad_norm"] = pfr_grad_norm
            self._backward_and_step_v4(
                base_loss,
                fusion_objective,
                loss_tail_expert,
                effective_tail_ratio,
            )

            # Statistics are detached and updated after the optimizer step.
            if self.enable_prototype_repulsion:
                self._update_feature_prototypes(
                    feat_lt, target_lt, feat_bal, target_bal
                )

            logits_lt_comp = self._extract_cls_logits(outputs_lt)
            raw_accuracy = self.metric_ftns[0](
                logits_lt_raw, target_lt, return_length=True
            )
            comp_accuracy = self.metric_ftns[0](
                logits_lt_comp, target_lt, return_length=True
            )
            kept_ratio = float(kept_count) / float(max(raw_count, 1))
            shot_ratios = self._shot_ratios(scores_ood)
            self.writer.set_step((epoch - 1) * self.len_epoch + batch_idx)
            updates = {
                "loss": round(loss.item(), 4),
                "loss_id": round(loss_id.item(), 4),
                "loss_ood": round(loss_ood.item(), 4),
                "loss_ood_id_margin": round(loss_ood_id_margin.item(), 4),
                "loss_ood_ood_margin": round(loss_ood_ood_margin.item(), 4),
                "loss_ood_rank": round(loss_ood_rank.item(), 4),
                "loss_fusion": round(loss_fusion_all.item(), 4),
                "loss_fusion_all": round(loss_fusion_all.item(), 4),
                "loss_tail_expert": round(loss_tail_expert.item(), 4),
                "loss_fusion_reg": round(loss_fusion_reg.item(), 6),
                "loss_feat_ood": round(loss_feat_ood.item(), 6),
                "loss_feat_anchor": round(loss_feat_anchor.item(), 6),
                "loss_pfr": round(loss_pfr.item(), 6),
                "prototype_effective_weight": effective_prototype_weight,
                "pfr_ood_keep_mode_shot_target_ratio": float(
                    self.pfr_ood_keep_mode == "shot_target_ratio"
                ),
                "pfr_use_tail_safe_weights": float(self.pfr_use_tail_safe_weights),
                "fusion_effective_weight": effective_fusion_weight,
                "fusion_grad_ratio": self.fusion_grad_ratio,
                "tail_expert_index_active": float(
                    -1
                    if self.selected_tail_expert_index is None
                    else self.selected_tail_expert_index
                ),
                "tail_expert_selection_locked": float(
                    self.tail_expert_selection_locked
                ),
                "tail_expert_effective_ratio": effective_tail_ratio,
                "tail_expert_configured_ratio": self.fusion_grad_ratio,
                "train_raw_accuracy": raw_accuracy,
                "train_comp_accuracy": comp_accuracy,
                "accuracy": comp_accuracy,
                "ood_effective_weight": effective_ood_weight,
                "ood_raw_count": raw_count,
                "ood_kept_count": kept_count,
                "ood_kept_ratio": kept_ratio,
                "ood_msp_mean": self._score_mean_item(scores_ood, "msp"),
                "ood_energy_mean": self._score_mean_item(scores_ood, "energy"),
                "ood_kept_msp_mean": self._score_mean_item(
                    scores_ood, "msp", keep_mask
                ),
                "ood_kept_energy_mean": self._score_mean_item(
                    scores_ood, "energy", keep_mask
                ),
                "prototype_valid_class_count_many": self._last_pfr_stats[
                    "valid_class_count_many"
                ],
                "prototype_valid_class_count_medium": self._last_pfr_stats[
                    "valid_class_count_medium"
                ],
                "prototype_ood_nearest_distance_mean": self._last_pfr_stats[
                    "ood_nearest_distance_mean"
                ],
                "prototype_ood_nearest_distance_p10": self._last_pfr_stats[
                    "ood_nearest_distance_p10"
                ],
                "prototype_ood_nearest_distance_p50": self._last_pfr_stats[
                    "ood_nearest_distance_p50"
                ],
                "prototype_ood_violation_rate": self._last_pfr_stats[
                    "ood_violation_rate"
                ],
                "prototype_ood_nearest_many_ratio": self._last_pfr_stats[
                    "ood_nearest_many_ratio"
                ],
                "prototype_ood_nearest_medium_ratio": self._last_pfr_stats[
                    "ood_nearest_medium_ratio"
                ],
                "prototype_ood_hard_selected_ratio": self._last_pfr_stats[
                    "ood_hard_selected_ratio"
                ],
                "prototype_ood_hard_selected_count": self._last_pfr_stats[
                    "ood_hard_selected_count"
                ],
                "prototype_ood_hard_topk_ratio": self._last_pfr_stats[
                    "ood_hard_topk_ratio"
                ],
                "prototype_id_own_distance_mean": self._last_pfr_stats[
                    "id_own_distance_mean"
                ],
                "prototype_id_own_distance_p90": self._last_pfr_stats[
                    "id_own_distance_p90"
                ],
                "prototype_grad_norm": pfr_grad_norm,
            }
            updates.update(self._last_tail_stats)
            updates.update(self._last_grad_stats)
            updates.update(shot_ratios)
            for key, value in updates.items():
                if key in self.train_metrics._data.index:
                    self.train_metrics.update(key, value)

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    "Train Epoch: %s %s Loss: %.6f ID: %.6f OOD: %.6f "
                    "PFR: %.6f pfr_scale: %.6f violation: %.4f "
                    "FusionAll: %.6f Tail: %.6f tail_scale: %.6f expert=%s",
                    epoch,
                    self._progress(batch_idx),
                    loss.item(),
                    loss_id.item(),
                    loss_ood.item(),
                    loss_pfr.item(),
                    effective_prototype_weight,
                    self._last_pfr_stats["ood_violation_rate"],
                    loss_fusion_all.item(),
                    loss_tail_expert.item(),
                    effective_tail_ratio,
                    self.selected_tail_expert_index,
                )
                makedirs(f"{self.config._save_dir}/calibs", exist_ok=True)
                for index in range(len(calib_lt)):
                    with open(
                        f"{self.config._save_dir}/calibs/calib_lt_{index + 1}.csv",
                        "a",
                    ) as handle:
                        for calibration in calib_lt[index]:
                            handle.write("{:0.4f},".format(calibration))
                        handle.write("\n")
                self.writer.add_image(
                    "input", make_grid(data_lt[:64], nrow=8, normalize=True)
                )
            if batch_idx + 1 >= self.len_epoch:
                break

        self._update_fusion_diagnostics()
        log = self.train_metrics.result()
        if self.do_validation:
            val_log = self._valid_epoch(epoch)
            log.update(
                **{"val_" + key: round(value, 4) for key, value in val_log.items()}
            )
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return log
