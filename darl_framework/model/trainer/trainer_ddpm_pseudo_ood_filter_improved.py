import numpy as np
import torch
import torch.nn.functional as F
from os import makedirs
from torchvision.utils import make_grid

from utils import MetricTracker, autocast, use_fp16
from utils.shot_groups import build_class_group
from .trainer_ddpm_pseudo_ood_filter import DDPMPseudoOODFilteredTrainer, _as_bool


class DDPMPseudoOODFilterImprovedTrainer(DDPMPseudoOODFilteredTrainer):
    """
    Improved DDPM pseudo OOD trainer for the setting where the original
    mixup/cutmix branch must be replaced.

    Main additions over DDPMPseudoOODFilteredTrainer:
    - OOD loss warmup/ramp-up.
    - Percentile MSP filtering.
    - Optional shot-aware percentile filtering.
    - Dual ID/OOD energy margin.
    - Difficulty-aware OOD sample weights.
    - Optional expert-aware OOD regularization.
    """

    def __init__(
        self,
        *args,
        ood_warmup_start_epoch=20,
        ood_warmup_end_epoch=80,
        ood_loss_weight_min=0.0,
        ood_percentile_low=30.0,
        ood_percentile_high=80.0,
        energy_id_margin=0.0,
        energy_id_margin_weight=1.0,
        difficulty_easy_msp=0.2,
        difficulty_near_msp=0.7,
        difficulty_easy_weight=0.25,
        difficulty_boundary_weight=1.0,
        difficulty_near_weight=0.5,
        expert_ood_loss_weight=0.0,
        expert_ood_loss_type="energy_margin",
        **kwargs,
    ):
        super().__init__(*args, **kwargs)

        self.ood_warmup_start_epoch = int(ood_warmup_start_epoch)
        self.ood_warmup_end_epoch = int(ood_warmup_end_epoch)
        self.ood_loss_weight_min = float(ood_loss_weight_min)

        self.ood_percentile_low = self._normalize_percentile(ood_percentile_low)
        self.ood_percentile_high = self._normalize_percentile(ood_percentile_high)

        self.energy_id_margin = float(energy_id_margin)
        self.energy_id_margin_weight = float(energy_id_margin_weight)

        self.difficulty_easy_msp = float(difficulty_easy_msp)
        self.difficulty_near_msp = float(difficulty_near_msp)
        self.difficulty_easy_weight = float(difficulty_easy_weight)
        self.difficulty_boundary_weight = float(difficulty_boundary_weight)
        self.difficulty_near_weight = float(difficulty_near_weight)

        self.expert_ood_loss_weight = float(expert_ood_loss_weight)
        self.expert_ood_loss_type = str(expert_ood_loss_type).lower()

        self.class_group = self._build_class_group_tensor()

        self.train_metrics = MetricTracker(
            "loss",
            "loss_id",
            "loss_ood",
            "loss_ood_id_margin",
            "loss_ood_ood_margin",
            "loss_ood_expert",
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
            *[m.__name__ for m in self.metric_ftns],
            writer=self.writer,
        )

    @staticmethod
    def _normalize_percentile(value):
        value = float(value)
        if value <= 1.0:
            value *= 100.0
        return min(max(value, 0.0), 100.0)

    def _build_class_group_tensor(self):
        return build_class_group(self.train_cls_num_list, device=self.device)

    def _effective_ood_loss_weight(self, epoch):
        if epoch <= self.ood_warmup_start_epoch:
            return self.ood_loss_weight_min
        if epoch >= self.ood_warmup_end_epoch:
            return self.ood_loss_weight

        span = max(self.ood_warmup_end_epoch - self.ood_warmup_start_epoch, 1)
        progress = float(epoch - self.ood_warmup_start_epoch) / float(span)
        return self.ood_loss_weight_min + progress * (
            self.ood_loss_weight - self.ood_loss_weight_min
        )

    def _percentile_mask(self, values):
        if values.numel() == 0:
            return torch.zeros_like(values, dtype=torch.bool)

        q_low = self.ood_percentile_low / 100.0
        q_high = self.ood_percentile_high / 100.0
        if q_low > q_high:
            q_low, q_high = q_high, q_low

        values_for_quantile = values.detach().float()
        low = torch.quantile(values_for_quantile, q_low)
        high = torch.quantile(values_for_quantile, q_high)
        return (values >= low) & (values <= high)

    def _build_ood_keep_mask(self, scores):
        msp = scores["msp"]
        filter_type = self.ood_filter_type

        if filter_type == "percentile_msp_bandpass":
            return self._percentile_mask(msp)

        if filter_type == "shot_percentile_msp_bandpass":
            pred = scores["prob"].argmax(dim=1)
            pred_group = self.class_group[pred]
            keep = torch.zeros_like(msp, dtype=torch.bool)
            for group_idx in range(3):
                group_mask = pred_group == group_idx
                if group_mask.sum().item() == 0:
                    continue
                keep[group_mask] = self._percentile_mask(msp[group_mask])
            return keep

        return super()._build_ood_keep_mask(scores)

    def _compute_ood_sample_weights(self, scores, keep_mask):
        if self.ood_weight_mode != "difficulty_msp":
            return super()._compute_ood_sample_weights(scores, keep_mask)

        device = scores["msp"].device
        msp = scores["msp"][keep_mask]
        if msp.numel() == 0:
            return torch.empty(0, device=device)

        weights = torch.full_like(msp, self.difficulty_boundary_weight)
        weights = torch.where(
            msp < self.difficulty_easy_msp,
            torch.full_like(weights, self.difficulty_easy_weight),
            weights,
        )
        weights = torch.where(
            msp > self.difficulty_near_msp,
            torch.full_like(weights, self.difficulty_near_weight),
            weights,
        )

        if self.ood_weight_min > 0:
            weights = torch.clamp(weights, min=self.ood_weight_min)
        if self.ood_weight_normalize and weights.numel() > 0:
            weights = weights / (weights.mean().detach() + 1e-6)
        return weights

    def _compute_dual_energy_margin_loss(self, logits_id, scores_ood, keep_mask, weights):
        energy_id = self._compute_ood_scores(logits_id)["energy"]
        loss_id_margin = F.relu(energy_id - self.energy_id_margin).mean()

        energy_ood = scores_ood["energy"][keep_mask]
        per_sample_ood = F.relu(self.ood_margin - energy_ood)
        loss_ood_margin = (weights * per_sample_ood).sum() / (weights.sum() + 1e-6)

        loss = self.energy_id_margin_weight * loss_id_margin + loss_ood_margin
        return loss, loss_id_margin, loss_ood_margin

    @staticmethod
    def _extract_expert_logits(output):
        if not isinstance(output, dict) or "logits" not in output:
            return None
        logits = output["logits"]
        if logits.ndim != 3:
            return None
        # Expected output from expert ResNet is [B, E, C]. A3LA may also accept
        # [E, B, C], so support both layouts here.
        if logits.shape[0] <= 8 and logits.shape[1] > 8:
            logits = logits.transpose(0, 1)
        return logits

    def _compute_expert_ood_loss(
        self,
        output_id_lt,
        output_id_bal,
        output_ood,
        keep_mask,
        weights,
    ):
        if self.expert_ood_loss_weight <= 0:
            return None

        logits_ood = self._extract_expert_logits(output_ood)
        if logits_ood is None:
            return None

        losses = []
        logits_id_lt = self._extract_expert_logits(output_id_lt)
        logits_id_bal = self._extract_expert_logits(output_id_bal)

        for expert_idx in range(logits_ood.shape[1]):
            expert_ood_scores = self._compute_ood_scores(logits_ood[:, expert_idx, :])
            energy_ood = expert_ood_scores["energy"][keep_mask]
            per_sample = F.relu(self.ood_margin - energy_ood)
            expert_loss = (weights * per_sample).sum() / (weights.sum() + 1e-6)

            if self.expert_ood_loss_type == "dual_energy_margin" and (
                logits_id_lt is not None and logits_id_bal is not None
            ):
                logits_id = torch.cat(
                    [logits_id_lt[:, expert_idx, :], logits_id_bal[:, expert_idx, :]],
                    dim=0,
                )
                energy_id = self._compute_ood_scores(logits_id)["energy"]
                expert_loss = expert_loss + self.energy_id_margin_weight * F.relu(
                    energy_id - self.energy_id_margin
                ).mean()

            losses.append(expert_loss)

        if len(losses) == 0:
            return None
        return torch.stack(losses).mean()

    def _shot_ratios(self, scores):
        pred = scores["prob"].argmax(dim=1)
        pred_group = self.class_group[pred]
        count = max(float(pred_group.numel()), 1.0)
        return {
            "ood_pred_many_ratio": float((pred_group == 0).sum().item()) / count,
            "ood_pred_medium_ratio": float((pred_group == 1).sum().item()) / count,
            "ood_pred_few_ratio": float((pred_group == 2).sum().item()) / count,
        }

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

                logits_ood = self._extract_logits(outputs["ddpm_ood"])
                scores_ood = self._compute_ood_scores(logits_ood)
                if self.ood_filter_detach_score:
                    filter_scores = {
                        k: (v.detach() if torch.is_tensor(v) else v)
                        for k, v in scores_ood.items()
                    }
                else:
                    filter_scores = scores_ood

                keep_mask = self._build_ood_keep_mask(filter_scores)
                kept_count = int(keep_mask.sum().item())
                raw_count = int(keep_mask.numel())

                loss_ood_id_margin = 0.0 * loss_id
                loss_ood_ood_margin = 0.0 * loss_id
                loss_ood_expert = 0.0 * loss_id

                if kept_count < self.ood_min_kept or effective_ood_weight <= 0:
                    weights = None
                    loss_ood = 0.0 * loss_id
                else:
                    weights = self._compute_ood_sample_weights(filter_scores, keep_mask)
                    if self.ood_loss_type == "dual_energy_margin":
                        (
                            loss_ood,
                            loss_ood_id_margin,
                            loss_ood_ood_margin,
                        ) = self._compute_dual_energy_margin_loss(
                            logits_id=logits_id_for_energy,
                            scores_ood=scores_ood,
                            keep_mask=keep_mask,
                            weights=weights,
                        )
                    else:
                        loss_ood = self._compute_weighted_ood_loss(
                            logits=logits_ood,
                            scores=scores_ood,
                            keep_mask=keep_mask,
                            weights=weights,
                        )

                    maybe_expert_loss = self._compute_expert_ood_loss(
                        output_id_lt=outputs["lt"],
                        output_id_bal=outputs["bal"],
                        output_ood=outputs["ddpm_ood"],
                        keep_mask=keep_mask,
                        weights=weights,
                    )
                    if maybe_expert_loss is not None:
                        loss_ood_expert = maybe_expert_loss
                        loss_ood = loss_ood + self.expert_ood_loss_weight * loss_ood_expert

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
            self.train_metrics.update("loss_ood_expert", round(loss_ood_expert.item(), 4))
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
                    "OOD weight: {:.4f} kept: {}/{} ({:.3f}) max LR: {:.4f} min LR: {:.4f}".format(
                        epoch,
                        self._progress(batch_idx),
                        loss.item(),
                        loss_id.item(),
                        loss_ood.item(),
                        effective_ood_weight,
                        kept_count,
                        raw_count,
                        kept_ratio,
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
