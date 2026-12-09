import numpy as np
import torch
import torch.nn.functional as F
from os import makedirs
from torchvision.utils import make_grid

from utils import MetricTracker, autocast, use_fp16
from .trainer_ddpm_pseudo_ood_filter import _as_bool
from .trainer_ddpm_pseudo_ood_filter_improved import DDPMPseudoOODFilterImprovedTrainer


class DDPMPseudoOODFilterTailSafeV2Trainer(DDPMPseudoOODFilterImprovedTrainer):
    """
    Tail-safe near-OOD V2 trainer.

    This is the code path for DDPM_TAIL_SAFE_NEAR_OOD_TRAINING_REVISED.md.
    It keeps the LT + balanced ID branches, but changes the DDPM OOD branch to:
    - per-shot target-ratio boundary sampling,
    - tail-prototype filtering,
    - raw-batch weighted OOD reduction,
    - dual ID/OOD energy + rank loss.
    """

    def __init__(
        self,
        *args,
        target_kept_ratio_many=0.35,
        target_kept_ratio_medium=0.30,
        target_kept_ratio_few=0.20,
        min_kept_ratio_many=0.10,
        min_kept_ratio_medium=0.08,
        min_kept_ratio_few=0.03,
        max_kept_ratio_many=0.50,
        max_kept_ratio_medium=0.40,
        max_kept_ratio_few=0.25,
        tail_safe_tail_prob_high=0.50,
        tail_safe_many_weight=1.00,
        tail_safe_medium_weight=0.70,
        tail_safe_few_weight=0.25,
        tail_safe_tail_prob_weight=0.50,
        use_tail_prototype_filter=True,
        prototype_filter_start_epoch=20,
        prototype_momentum=0.90,
        tail_radius_quantile=0.95,
        tail_radius_slack=0.02,
        tail_proto_band_width=0.08,
        tail_proto_weight=0.75,
        energy_margin_mode="ema_id_percentile",
        energy_id_percentile=90.0,
        energy_margin_ema=0.90,
        energy_gap_margin=1.0,
        rank_margin=1.0,
        rank_temperature=1.0,
        lambda_id_energy=0.25,
        lambda_ood_energy=1.0,
        lambda_rank=0.50,
        ood_loss_reduction="raw_batch_mean",
        disable_aux_ood_filter=False,
        use_aux_ood_filter=None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.target_kept_ratio = torch.tensor(
            [target_kept_ratio_many, target_kept_ratio_medium, target_kept_ratio_few],
            dtype=torch.float,
            device=self.device,
        )
        self.min_kept_ratio = torch.tensor(
            [min_kept_ratio_many, min_kept_ratio_medium, min_kept_ratio_few],
            dtype=torch.float,
            device=self.device,
        )
        self.max_kept_ratio = torch.tensor(
            [max_kept_ratio_many, max_kept_ratio_medium, max_kept_ratio_few],
            dtype=torch.float,
            device=self.device,
        )

        self.tail_safe_tail_prob_high = float(tail_safe_tail_prob_high)
        self.tail_safe_many_weight = float(tail_safe_many_weight)
        self.tail_safe_medium_weight = float(tail_safe_medium_weight)
        self.tail_safe_few_weight = float(tail_safe_few_weight)
        self.tail_safe_tail_prob_weight = float(tail_safe_tail_prob_weight)

        self.use_tail_prototype_filter = _as_bool(use_tail_prototype_filter)
        self.prototype_filter_start_epoch = int(prototype_filter_start_epoch)
        self.prototype_momentum = float(prototype_momentum)
        self.tail_radius_quantile = float(tail_radius_quantile)
        self.tail_radius_slack = float(tail_radius_slack)
        self.tail_proto_band_width = float(tail_proto_band_width)
        self.tail_proto_weight = float(tail_proto_weight)

        self.energy_margin_mode = str(energy_margin_mode).lower()
        self.energy_id_percentile = float(energy_id_percentile)
        self.energy_margin_ema = float(energy_margin_ema)
        self.energy_gap_margin = float(energy_gap_margin)
        self.rank_margin = float(rank_margin)
        self.rank_temperature = float(rank_temperature)
        self.lambda_id_energy = float(lambda_id_energy)
        self.lambda_ood_energy = float(lambda_ood_energy)
        self.lambda_rank = float(lambda_rank)
        self.ood_loss_reduction = str(ood_loss_reduction).lower()
        if use_aux_ood_filter is None:
            self.disable_aux_ood_filter = _as_bool(disable_aux_ood_filter)
        else:
            self.disable_aux_ood_filter = _as_bool(disable_aux_ood_filter) or (
                not _as_bool(use_aux_ood_filter)
            )

        self.tail_class_mask = self.class_group == 2
        self.class_prototypes = None
        self.prototype_initialized = None
        self.tail_radius = torch.zeros(self.train_num_classes, device=self.device)
        self.tail_radius_initialized = torch.zeros(
            self.train_num_classes, dtype=torch.bool, device=self.device
        )
        self.energy_id_margin_ema_value = None
        self._last_v2_stats = {}

        self.train_metrics = MetricTracker(
            "loss",
            "loss_id",
            "loss_ood",
            "loss_ood_id_margin",
            "loss_ood_ood_margin",
            "loss_ood_rank",
            "ood_effective_weight",
            "ood_raw_count",
            "ood_kept_count",
            "ood_kept_ratio",
            "ood_msp_mean",
            "ood_energy_mean",
            "ood_kept_msp_mean",
            "ood_kept_energy_mean",
            "ood_pred_many_ratio",
            "ood_pred_medium_ratio",
            "ood_pred_few_ratio",
            "shot_kept_ratio_many",
            "shot_kept_ratio_medium",
            "shot_kept_ratio_few",
            "tail_safe_tail_prob_mean",
            "tail_safe_kept_tail_prob_mean",
            "tail_proto_reject_ratio",
            "tail_proto_risk_mean",
            "ood_weight_mean",
            "ood_weight_sum_over_raw",
            "ood_effective_pressure",
            "energy_id_margin",
            "energy_ood_margin",
            "energy_gap",
            "rank_violation_rate",
            *[m.__name__ for m in self.metric_ftns],
            writer=self.writer,
        )

    def _extract_features(self, output):
        if not isinstance(output, dict) or "feat" not in output:
            return None
        feat = output["feat"]
        if isinstance(feat, (list, tuple)):
            if len(feat) == 0:
                return None
            feat = feat[-1]
        if not torch.is_tensor(feat):
            return None
        if feat.ndim > 2:
            feat = feat.flatten(start_dim=1)
        return feat

    def _ensure_prototypes(self, feature_dim):
        if self.class_prototypes is not None:
            return
        self.class_prototypes = torch.zeros(
            self.train_num_classes,
            feature_dim,
            dtype=torch.float,
            device=self.device,
        )
        self.prototype_initialized = torch.zeros(
            self.train_num_classes, dtype=torch.bool, device=self.device
        )

    def _update_id_prototypes(self, features, targets):
        if features is None:
            return
        with torch.no_grad():
            features = F.normalize(features.detach().float(), dim=1)
            targets = targets.detach()
            self._ensure_prototypes(features.shape[1])

            for class_idx in targets.unique():
                class_idx_int = int(class_idx.item())
                class_mask = targets == class_idx
                class_feat = features[class_mask]
                if class_feat.numel() == 0:
                    continue
                class_mean = F.normalize(class_feat.mean(dim=0, keepdim=True), dim=1).squeeze(0)
                if self.prototype_initialized[class_idx_int]:
                    updated = (
                        self.prototype_momentum * self.class_prototypes[class_idx_int]
                        + (1.0 - self.prototype_momentum) * class_mean
                    )
                    self.class_prototypes[class_idx_int] = F.normalize(
                        updated.unsqueeze(0), dim=1
                    ).squeeze(0)
                else:
                    self.class_prototypes[class_idx_int] = class_mean
                    self.prototype_initialized[class_idx_int] = True

                if self.class_group[class_idx_int].item() == 2:
                    proto = self.class_prototypes[class_idx_int].unsqueeze(0)
                    distances = 1.0 - (class_feat * proto).sum(dim=1)
                    q = min(max(self.tail_radius_quantile, 0.0), 1.0)
                    batch_radius = torch.quantile(distances.float(), q)
                    if self.tail_radius_initialized[class_idx_int]:
                        self.tail_radius[class_idx_int] = (
                            self.prototype_momentum * self.tail_radius[class_idx_int]
                            + (1.0 - self.prototype_momentum) * batch_radius
                        )
                    else:
                        self.tail_radius[class_idx_int] = batch_radius
                        self.tail_radius_initialized[class_idx_int] = True

    def _tail_prob(self, scores):
        prob = scores["prob"]
        if self.tail_class_mask.sum().item() == 0:
            return torch.zeros(prob.shape[0], device=prob.device, dtype=prob.dtype)
        return prob[:, self.tail_class_mask].sum(dim=1)

    def _pred_group(self, scores):
        pred = scores["prob"].argmax(dim=1)
        return self.class_group[pred]

    def _build_target_ratio_mask(self, scores):
        msp = scores["msp"]
        pred_group = self._pred_group(scores)
        keep = torch.zeros_like(msp, dtype=torch.bool)
        boundary_distance = torch.abs(msp - self.ood_weight_center)

        raw_counts = []
        kept_counts = []
        for group_idx in range(3):
            group_mask = pred_group == group_idx
            group_count = int(group_mask.sum().item())
            raw_counts.append(group_count)
            if group_count == 0:
                kept_counts.append(0)
                continue

            target_ratio = float(
                self.target_kept_ratio[group_idx]
                .clamp(self.min_kept_ratio[group_idx], self.max_kept_ratio[group_idx])
                .item()
            )
            kept_count = int(round(group_count * target_ratio))
            kept_count = max(1, min(group_count, kept_count))

            group_indices = group_mask.nonzero(as_tuple=False).view(-1)
            group_distance = boundary_distance[group_indices]
            selected = group_indices[torch.argsort(group_distance)[:kept_count]]
            keep[selected] = True
            kept_counts.append(kept_count)

        self._last_v2_stats.update(
            {
                "shot_raw_count_many": raw_counts[0],
                "shot_raw_count_medium": raw_counts[1],
                "shot_raw_count_few": raw_counts[2],
                "shot_kept_ratio_many": self._safe_ratio(kept_counts[0], raw_counts[0]),
                "shot_kept_ratio_medium": self._safe_ratio(kept_counts[1], raw_counts[1]),
                "shot_kept_ratio_few": self._safe_ratio(kept_counts[2], raw_counts[2]),
            }
        )
        return keep

    def _prototype_tail_risk(self, features_ood, epoch):
        if (
            features_ood is None
            or self.class_prototypes is None
            or not self.use_tail_prototype_filter
            or epoch < self.prototype_filter_start_epoch
            or self.tail_class_mask.sum().item() == 0
        ):
            count = 0 if features_ood is None else features_ood.shape[0]
            device = self.device if features_ood is None else features_ood.device
            return (
                torch.zeros(count, dtype=torch.bool, device=device),
                torch.zeros(count, dtype=torch.float, device=device),
            )

        with torch.no_grad():
            features = F.normalize(features_ood.detach().float(), dim=1)
            tail_indices = self.tail_class_mask.nonzero(as_tuple=False).view(-1)
            valid_tail = tail_indices[
                self.prototype_initialized[tail_indices]
                & self.tail_radius_initialized[tail_indices]
            ]
            if valid_tail.numel() == 0:
                return (
                    torch.zeros(features.shape[0], dtype=torch.bool, device=features.device),
                    torch.zeros(features.shape[0], dtype=torch.float, device=features.device),
                )

            tail_proto = self.class_prototypes[valid_tail]
            distance = 1.0 - torch.matmul(features, tail_proto.t())
            nearest_distance, nearest_idx = distance.min(dim=1)
            nearest_class = valid_tail[nearest_idx]
            radius = self.tail_radius[nearest_class] + self.tail_radius_slack
            reject = nearest_distance <= radius

            band_width = max(self.tail_proto_band_width, 1e-6)
            risk = ((radius + band_width - nearest_distance) / band_width).clamp(0.0, 1.0)
            return reject, risk

    def _build_v2_keep_mask(self, scores, features_ood, epoch):
        if self.disable_aux_ood_filter:
            return self._build_unfiltered_v2_keep_mask(scores)

        self._last_v2_stats = {}
        keep = self._build_target_ratio_mask(scores)

        tail_prob = self._tail_prob(scores)
        if self.tail_safe_tail_prob_high >= 0:
            keep = keep & (tail_prob <= self.tail_safe_tail_prob_high)

        proto_reject, proto_risk = self._prototype_tail_risk(features_ood, epoch)
        if proto_reject.numel() == keep.numel():
            keep = keep & (~proto_reject)

        self._last_v2_stats.update(
            {
                "tail_safe_tail_prob_mean": self._mean_item(tail_prob),
                "tail_safe_kept_tail_prob_mean": self._mean_item(tail_prob[keep]),
                "tail_proto_reject_ratio": self._mean_item(proto_reject.float())
                if proto_reject.numel() > 0
                else 0.0,
                "tail_proto_risk_mean": self._mean_item(proto_risk)
                if proto_risk.numel() > 0
                else 0.0,
            }
        )
        return keep, proto_risk

    def _build_unfiltered_v2_keep_mask(self, scores):
        self._last_v2_stats = {}
        msp = scores["msp"]
        keep = torch.ones_like(msp, dtype=torch.bool)
        proto_risk = torch.zeros_like(msp)

        pred_group = self._pred_group(scores)
        raw_counts = [int((pred_group == group_idx).sum().item()) for group_idx in range(3)]
        tail_prob = self._tail_prob(scores)

        self._last_v2_stats.update(
            {
                "shot_raw_count_many": raw_counts[0],
                "shot_raw_count_medium": raw_counts[1],
                "shot_raw_count_few": raw_counts[2],
                "shot_kept_ratio_many": 1.0 if raw_counts[0] > 0 else 0.0,
                "shot_kept_ratio_medium": 1.0 if raw_counts[1] > 0 else 0.0,
                "shot_kept_ratio_few": 1.0 if raw_counts[2] > 0 else 0.0,
                "tail_safe_tail_prob_mean": self._mean_item(tail_prob),
                "tail_safe_kept_tail_prob_mean": self._mean_item(tail_prob),
                "tail_proto_reject_ratio": 0.0,
                "tail_proto_risk_mean": 0.0,
            }
        )
        return keep, proto_risk

    def _compute_v2_sample_weights(self, scores, keep_mask, proto_risk):
        msp = scores["msp"][keep_mask]
        if msp.numel() == 0:
            return torch.empty(0, device=scores["msp"].device)

        if self.ood_weight_mode == "none":
            return torch.ones_like(msp)
        if self.ood_weight_mode != "gaussian_msp":
            raise ValueError(f"Unsupported ood_weight_mode: {self.ood_weight_mode}")

        sigma = max(self.ood_weight_sigma, 1e-6)
        weights = torch.exp(-((msp - self.ood_weight_center) ** 2) / (sigma ** 2))
        if self.ood_weight_min > 0:
            weights = torch.clamp(weights, min=self.ood_weight_min)

        pred_group = self._pred_group(scores)[keep_mask]
        group_weight = torch.full_like(weights, self.tail_safe_many_weight)
        group_weight = torch.where(
            pred_group == 1,
            torch.full_like(group_weight, self.tail_safe_medium_weight),
            group_weight,
        )
        group_weight = torch.where(
            pred_group == 2,
            torch.full_like(group_weight, self.tail_safe_few_weight),
            group_weight,
        )

        tail_prob = self._tail_prob(scores)[keep_mask]
        tail_penalty = 1.0 - self.tail_safe_tail_prob_weight * tail_prob.clamp(0.0, 1.0)
        weights = weights * group_weight * tail_penalty.clamp(min=0.0)

        if proto_risk.numel() == scores["msp"].numel():
            proto_weight = 1.0 - self.tail_proto_weight * proto_risk[keep_mask]
            weights = weights * proto_weight.clamp(min=0.0)

        return weights

    def _update_energy_margin(self, energy_id):
        with torch.no_grad():
            q = min(max(self.energy_id_percentile / 100.0, 0.0), 1.0)
            batch_margin = torch.quantile(energy_id.detach().float(), q)
            if self.energy_id_margin_ema_value is None:
                self.energy_id_margin_ema_value = batch_margin
            else:
                self.energy_id_margin_ema_value = (
                    self.energy_margin_ema * self.energy_id_margin_ema_value
                    + (1.0 - self.energy_margin_ema) * batch_margin
                )
            return self.energy_id_margin_ema_value.detach()

    def _compute_dual_energy_rank_loss(self, logits_id, scores_ood, keep_mask, weights):
        raw_count = max(int(keep_mask.numel()), 1)
        energy_id = self._compute_ood_scores(logits_id)["energy"]
        energy_ood = scores_ood["energy"][keep_mask]

        if self.energy_margin_mode == "ema_id_percentile":
            margin_id = self._update_energy_margin(energy_id)
        else:
            margin_id = torch.tensor(float(self.energy_id_margin), device=self.device)
        margin_ood = margin_id + self.energy_gap_margin

        loss_id_margin = F.relu(energy_id - margin_id).mean()
        per_sample_ood = F.relu(margin_ood - energy_ood)
        ood_denominator = self._ood_loss_denominator(weights, raw_count)
        loss_ood_margin = (weights * per_sample_ood).sum() / ood_denominator

        if energy_ood.numel() == 0:
            loss_rank = 0.0 * loss_id_margin
            rank_violation_rate = 0.0
            energy_gap = 0.0
        else:
            tau = max(self.rank_temperature, 1e-6)
            pair = energy_id.view(-1, 1) - energy_ood.view(1, -1) + self.rank_margin
            pair_loss = F.softplus(pair / tau)
            weighted_pair_loss = pair_loss * weights.view(1, -1)
            rank_denominator = max(float(energy_id.numel()), 1.0) * ood_denominator
            loss_rank = weighted_pair_loss.sum() / rank_denominator
            with torch.no_grad():
                violation = (energy_ood.view(1, -1) <= energy_id.view(-1, 1)).float()
                rank_violation_rate = float(violation.mean().item())
                energy_gap = float(
                    (energy_ood.mean() - energy_id.detach().mean()).detach().item()
                )

        loss = (
            self.lambda_id_energy * loss_id_margin
            + self.lambda_ood_energy * loss_ood_margin
            + self.lambda_rank * loss_rank
        )

        self._last_v2_stats.update(
            {
                "energy_id_margin": float(margin_id.detach().item()),
                "energy_ood_margin": float(margin_ood.detach().item()),
                "energy_gap": energy_gap,
                "rank_violation_rate": rank_violation_rate,
            }
        )
        return loss, loss_id_margin, loss_ood_margin, loss_rank

    def _ood_loss_denominator(self, weights, raw_count):
        if self.ood_loss_reduction in {"weighted_mean", "sum_weight"}:
            return weights.sum().detach().clamp_min(1e-6)
        return torch.tensor(float(max(raw_count, 1)), device=weights.device)

    def _shot_ratios(self, scores):
        ratios = super()._shot_ratios(scores)
        ratios.update(self._last_v2_stats)
        return ratios

    def _train_epoch(self, epoch):
        self.model.train()
        self.real_model._hook_before_iter()
        self.train_metrics.reset()

        if hasattr(self.criterion, "_hook_before_epoch"):
            self.criterion._hook_before_epoch(epoch)

        effective_ood_weight = self._effective_ood_loss_weight(epoch)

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

            self.optimizer.zero_grad()

            with autocast():
                outputs = {}
                outputs["lt"] = self.model(data_lt)
                outputs["bal"] = self.model(data_bal)
                outputs["ddpm_ood"] = self.model(data_ood)

                loss_id, calib_lt = self._unpack_criterion_result(
                    self.criterion(outputs["lt"], target_lt)
                )

                loss_bal, _ = self._unpack_criterion_result(
                    self.criterion(outputs["bal"], target_bal)
                )
                loss_id = loss_id + loss_bal

                logits_lt = self._extract_logits(outputs["lt"])
                logits_bal = self._extract_logits(outputs["bal"])
                logits_id_for_energy = torch.cat([logits_lt, logits_bal], dim=0)

                feat_lt = self._extract_features(outputs["lt"])
                feat_bal = self._extract_features(outputs["bal"])
                if feat_lt is not None:
                    self._update_id_prototypes(feat_lt, target_lt)
                if feat_bal is not None:
                    self._update_id_prototypes(feat_bal, target_bal)

                logits_ood = self._extract_logits(outputs["ddpm_ood"])
                feat_ood = self._extract_features(outputs["ddpm_ood"])
                scores_ood = self._compute_ood_scores(logits_ood)
                if self.ood_filter_detach_score:
                    filter_scores = {
                        k: (v.detach() if torch.is_tensor(v) else v)
                        for k, v in scores_ood.items()
                    }
                else:
                    filter_scores = scores_ood

                keep_mask, proto_risk = self._build_v2_keep_mask(
                    filter_scores, feat_ood, epoch
                )
                kept_count = int(keep_mask.sum().item())
                raw_count = int(keep_mask.numel())

                loss_ood_id_margin = 0.0 * loss_id
                loss_ood_ood_margin = 0.0 * loss_id
                loss_ood_rank = 0.0 * loss_id

                if kept_count < self.ood_min_kept or effective_ood_weight <= 0:
                    weights = None
                    loss_ood = 0.0 * loss_id
                    ood_weight_mean = 0.0
                    ood_weight_sum_over_raw = 0.0
                    ood_effective_pressure = 0.0
                else:
                    weights = self._compute_v2_sample_weights(
                        filter_scores, keep_mask, proto_risk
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
                    ood_weight_mean = self._mean_item(weights)
                    ood_weight_sum_over_raw = float(
                        weights.detach().sum().item()
                    ) / float(max(raw_count, 1))
                    ood_effective_pressure = ood_weight_sum_over_raw

                self._last_v2_stats.update(
                    {
                        "ood_weight_mean": ood_weight_mean,
                        "ood_weight_sum_over_raw": ood_weight_sum_over_raw,
                        "ood_effective_pressure": ood_effective_pressure,
                    }
                )

                loss = self.id_loss_weight * loss_id + effective_ood_weight * loss_ood

            if not use_fp16:
                loss.backward()
                self.optimizer.step()
            else:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

            kept_ratio = float(kept_count) / float(raw_count) if raw_count > 0 else 0.0
            shot_ratios = self._shot_ratios(scores_ood)

            self.writer.set_step((epoch - 1) * self.len_epoch + batch_idx)
            self.train_metrics.update("loss", round(loss.item(), 4))
            self.train_metrics.update("loss_id", round(loss_id.item(), 4))
            self.train_metrics.update("loss_ood", round(loss_ood.item(), 4))
            self.train_metrics.update(
                "loss_ood_id_margin", round(loss_ood_id_margin.item(), 4)
            )
            self.train_metrics.update(
                "loss_ood_ood_margin", round(loss_ood_ood_margin.item(), 4)
            )
            self.train_metrics.update("loss_ood_rank", round(loss_ood_rank.item(), 4))
            self.train_metrics.update("ood_effective_weight", effective_ood_weight)
            self.train_metrics.update("ood_raw_count", raw_count)
            self.train_metrics.update("ood_kept_count", kept_count)
            self.train_metrics.update("ood_kept_ratio", kept_ratio)
            self.train_metrics.update("ood_msp_mean", self._score_mean_item(scores_ood, "msp"))
            self.train_metrics.update(
                "ood_energy_mean", self._score_mean_item(scores_ood, "energy")
            )
            self.train_metrics.update(
                "ood_kept_msp_mean",
                self._score_mean_item(scores_ood, "msp", keep_mask),
            )
            self.train_metrics.update(
                "ood_kept_energy_mean",
                self._score_mean_item(scores_ood, "energy", keep_mask),
            )
            for key, value in shot_ratios.items():
                if key in self.train_metrics._data.index:
                    self.train_metrics.update(key, value)
            self.train_metrics.update(
                "accuracy",
                self.metric_ftns[0](
                    logits_lt,
                    target_lt,
                    return_length=True,
                ),
            )

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    "Train Epoch: {} {} Loss: {:.6f} ID: {:.6f} OOD: {:.6f} "
                    "OOD weight: {:.4f} kept: {}/{} ({:.3f}) pressure: {:.4f} "
                    "max LR: {:.4f} min LR: {:.4f}".format(
                        epoch,
                        self._progress(batch_idx),
                        loss.item(),
                        loss_id.item(),
                        loss_ood.item(),
                        effective_ood_weight,
                        kept_count,
                        raw_count,
                        kept_ratio,
                        ood_effective_pressure,
                        max([param_group["lr"] for param_group in self.optimizer.param_groups]),
                        min([param_group["lr"] for param_group in self.optimizer.param_groups]),
                    )
                )

                makedirs(f"{self.config._save_dir}/calibs", exist_ok=True)
                for i in range(len(calib_lt)):
                    with open(f"{self.config._save_dir}/calibs/calib_lt_{i+1}.csv", "a") as f:
                        for cal in calib_lt[i]:
                            f.write("{:0.4f},".format(cal))
                        f.write("\n")

                self.writer.add_image("input", make_grid(data_lt[:64], nrow=8, normalize=True))
                if self.save_ood_input:
                    self.writer.add_image(
                        "ood_input_raw",
                        make_grid(data_ood[:64], nrow=8, normalize=True),
                    )
                    if kept_count > 0:
                        self.writer.add_image(
                            "ood_input_kept",
                            make_grid(data_ood[keep_mask][:64], nrow=8, normalize=True),
                        )

            if batch_idx + 1 >= self.len_epoch:
                break

        log = self.train_metrics.result()

        if self.do_validation:
            val_log = self._valid_epoch(epoch)
            log.update(**{"val_" + k: round(v, 4) for k, v in val_log.items()})

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()

        return log

    @staticmethod
    def _mean_item(value):
        if value is None or value.numel() == 0:
            return 0.0
        return float(value.detach().mean().item())

    @staticmethod
    def _safe_ratio(numerator, denominator):
        denominator = max(float(denominator), 1.0)
        return float(numerator) / denominator
