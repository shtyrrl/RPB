"""Isolated V4-A/V4-B/V4-C/V4-D/V4-E trainer.

This module subclasses the existing ALA compensation trainer but does not
modify it.  The fusion-module objective and selected-expert objective are
separated so their gradients can have different sample scopes.
"""

from os import makedirs

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid

from model.trainer.trainer_ddpm_pseudo_ood_filter_tail_safe_v2_ala_comp import (
    DDPMPseudoOODFilterTailSafeV2ALACompTrainer,
)
from utils import MetricTracker, autocast, use_fp16
from utils.shot_groups import build_class_group, class_group_masks

from v4.ablation_utils import (
    VALID_TAIL_GRAD_GROUPS,
    build_tail_sample_weights,
    choose_tail_expert_from_metrics,
    linear_ramp,
)


class ALAV4TailGradientAblationTrainer(
    DDPMPseudoOODFilterTailSafeV2ALACompTrainer
):
    """V4 ablations with independent fusion and selected-expert gradients."""

    VALID_SELECTION_MODES = {"fixed", "auto"}

    def __init__(
        self,
        *args,
        tail_expert_selection="fixed",
        tail_expert_select_epoch=40,
        tail_expert_grad_groups="all",
        tail_expert_medium_weight=0.25,
        tail_expert_grad_start_epoch=40,
        tail_expert_grad_ramp_end_epoch=80,
        ablation_label="v4-a",
        **kwargs,
    ):
        # BaseTrainer may call the overridden resume method during super init.
        self._v4_pending_trainer_state = None
        self.tail_expert_selection = str(tail_expert_selection).lower()
        self.tail_expert_select_epoch = int(tail_expert_select_epoch)
        self.tail_expert_grad_groups = str(tail_expert_grad_groups).lower()
        self.tail_expert_medium_weight = float(tail_expert_medium_weight)
        self.tail_expert_grad_start_epoch = int(tail_expert_grad_start_epoch)
        self.tail_expert_grad_ramp_end_epoch = int(
            tail_expert_grad_ramp_end_epoch
        )
        self.ablation_label = str(ablation_label)

        if self.tail_expert_selection not in self.VALID_SELECTION_MODES:
            raise ValueError(
                "tail_expert_selection must be fixed or auto, got "
                f"{self.tail_expert_selection!r}"
            )
        if self.tail_expert_grad_groups not in VALID_TAIL_GRAD_GROUPS:
            raise ValueError(
                "tail_expert_grad_groups must be one of "
                f"{sorted(VALID_TAIL_GRAD_GROUPS)}"
            )
        if not 0.0 <= self.tail_expert_medium_weight <= 1.0:
            raise ValueError("tail_expert_medium_weight must be in [0, 1]")
        if self.tail_expert_grad_ramp_end_epoch < self.tail_expert_grad_start_epoch:
            raise ValueError("tail expert ramp end must be >= start")
        if (
            self.tail_expert_selection == "auto"
            and self.tail_expert_select_epoch > self.tail_expert_grad_start_epoch
        ):
            raise ValueError(
                "auto expert selection must occur no later than tail gradient start"
            )
        config = kwargs.get("config")
        if (
            self.tail_expert_selection == "auto"
            and config is not None
            and config["trainer"]["args"].get("skip_validation", False)
        ):
            raise ValueError(
                "tail_expert_selection=auto requires ID validation; "
                "skip_validation must be false"
            )

        super().__init__(*args, **kwargs)

        if self.tail_expert_selection == "auto" and not self.do_validation:
            raise ValueError(
                "tail_expert_selection=auto requires a non-empty ID validation loader"
            )

        self._shot_class_group = build_class_group(
            self.train_cls_num_list, device=self.device
        )
        if self.tail_expert_selection == "fixed":
            self.selected_tail_expert_index = int(self.tail_expert_index)
            self.tail_expert_selection_locked = True
        else:
            self.selected_tail_expert_index = None
            self.tail_expert_selection_locked = False

        if self._v4_pending_trainer_state is not None:
            self._restore_v4_trainer_state(self._v4_pending_trainer_state)
        elif (
            self.tail_expert_selection == "auto"
            and self.start_epoch > self.tail_expert_select_epoch + 1
        ):
            raise RuntimeError(
                "resumed auto-selection run has no saved v4 trainer_state; "
                "the selected expert cannot be reconstructed safely"
            )

        original_keys = list(self.train_metrics._data.index)
        extra_keys = [
            "loss_fusion_all",
            "loss_tail_expert",
            "tail_expert_index_active",
            "tail_expert_selection_locked",
            "tail_expert_effective_ratio",
            "tail_expert_configured_ratio",
            "tail_expert_sample_count",
            "tail_expert_sample_ratio",
            "tail_expert_many_count",
            "tail_expert_medium_count",
            "tail_expert_few_count",
            "tail_expert_grad_norm_base",
            "tail_expert_grad_norm_extra",
        ]
        self.train_metrics = MetricTracker(
            *(original_keys + [key for key in extra_keys if key not in original_keys]),
            writer=self.writer,
        )
        self._last_tail_stats = self._empty_tail_stats()
        self._last_grad_stats = {
            "tail_expert_grad_norm_base": 0.0,
            "tail_expert_grad_norm_extra": 0.0,
        }
        self.logger.info(
            "V4 ablation=%s selection=%s groups=%s medium_weight=%.3f "
            "select_epoch=%d tail_schedule=%d-%d",
            self.ablation_label,
            self.tail_expert_selection,
            self.tail_expert_grad_groups,
            self.tail_expert_medium_weight,
            self.tail_expert_select_epoch,
            self.tail_expert_grad_start_epoch,
            self.tail_expert_grad_ramp_end_epoch,
        )

    @staticmethod
    def _empty_tail_stats():
        return {
            "tail_expert_sample_count": 0.0,
            "tail_expert_sample_ratio": 0.0,
            "tail_expert_many_count": 0.0,
            "tail_expert_medium_count": 0.0,
            "tail_expert_few_count": 0.0,
        }

    def _v4_trainer_state(self):
        return {
            "ablation_label": self.ablation_label,
            "tail_expert_selection": self.tail_expert_selection,
            "tail_expert_select_epoch": self.tail_expert_select_epoch,
            "tail_expert_grad_groups": self.tail_expert_grad_groups,
            "tail_expert_medium_weight": self.tail_expert_medium_weight,
            "tail_expert_grad_start_epoch": self.tail_expert_grad_start_epoch,
            "tail_expert_grad_ramp_end_epoch": self.tail_expert_grad_ramp_end_epoch,
            "selected_tail_expert_index": self.selected_tail_expert_index,
            "tail_expert_selection_locked": self.tail_expert_selection_locked,
            "tail_expert_selection_metric": "few_shot_acc",
        }

    def _restore_v4_trainer_state(self, state):
        saved_mode = str(state.get("tail_expert_selection", "fixed")).lower()
        if saved_mode != self.tail_expert_selection:
            raise ValueError(
                "resume selection mode mismatch: "
                f"checkpoint={saved_mode}, config={self.tail_expert_selection}"
            )
        selected = state.get("selected_tail_expert_index")
        locked = bool(state.get("tail_expert_selection_locked", False))
        if selected is not None:
            selected = int(selected)
            if not 0 <= selected < self._fusion_module().num_experts:
                raise ValueError(f"invalid selected expert in checkpoint: {selected}")
            self.selected_tail_expert_index = selected
            self.tail_expert_index = selected
        self.tail_expert_selection_locked = locked
        self.logger.info(
            "Restored V4 trainer state: selected_expert=%s locked=%s",
            self.selected_tail_expert_index,
            self.tail_expert_selection_locked,
        )

    def _save_checkpoint(self, epoch, save_best=False, best_only=False):
        state = {
            "arch": type(self.model).__name__,
            "epoch": epoch,
            "state_dict": self.model.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "monitor_best": self.mnt_best,
            "config": self.config,
            "criterion": self.criterion.state_dict(),
            "trainer_state": self._v4_trainer_state(),
        }
        if not best_only:
            filename = str(self.checkpoint_dir / f"checkpoint-epoch{epoch}.pth")
            torch.save(state, filename)
            self.logger.info("Saving checkpoint: %s ...", filename)
            self.write_metrics(
                self.train_metrics.result(), self.valid_metrics.result(), epoch
            )
        if save_best:
            best_path = str(self.checkpoint_dir / "model_best.pth")
            torch.save(state, best_path)
            self.logger.info("Saving current best: %s ...", best_path)

    def _resume_checkpoint(self, resume_path, state_dict_only=False):
        super()._resume_checkpoint(resume_path, state_dict_only=state_dict_only)
        if not state_dict_only:
            checkpoint = torch.load(str(resume_path), weights_only=False)
            self._v4_pending_trainer_state = checkpoint.get("trainer_state")

    def _effective_tail_expert_ratio(self, epoch):
        if not self.tail_expert_selection_locked:
            return 0.0
        tail_loss_weight = linear_ramp(
            epoch,
            self.tail_expert_grad_start_epoch,
            self.tail_expert_grad_ramp_end_epoch,
            self.fusion_loss_weight,
        )
        return tail_loss_weight * self.fusion_grad_ratio

    def _build_tail_sample_weights(self, target):
        return build_tail_sample_weights(
            target,
            self._shot_class_group,
            self.tail_expert_grad_groups,
            self.tail_expert_medium_weight,
        )

    def _compute_fusion_parameter_objective(self, expert_logits, target, epoch):
        logits = self._fusion_module()(expert_logits.detach())
        loss_all = F.cross_entropy(logits, target)
        loss_reg = self._fusion_regularization()
        objective = self._effective_fusion_weight(epoch) * loss_all + loss_reg
        return loss_all, loss_reg, objective

    def _compute_tail_expert_objective(self, expert_logits, target):
        if not self.tail_expert_selection_locked:
            self._last_tail_stats = self._empty_tail_stats()
            return 0.0 * expert_logits.sum()

        self.tail_expert_index = int(self.selected_tail_expert_index)
        scoped_source = self._build_scoped_fusion_source(expert_logits)
        logits = self._fusion_module()(scoped_source)
        per_sample = F.cross_entropy(logits, target, reduction="none")
        weights = self._build_tail_sample_weights(target).to(per_sample.dtype)
        sample_groups = self._shot_class_group[target.long()]
        positive = weights > 0
        self._last_tail_stats = {
            "tail_expert_sample_count": float(positive.sum().item()),
            "tail_expert_sample_ratio": float(positive.float().mean().item()),
            "tail_expert_many_count": float((sample_groups == 0).sum().item()),
            "tail_expert_medium_count": float((sample_groups == 1).sum().item()),
            "tail_expert_few_count": float((sample_groups == 2).sum().item()),
        }
        weight_sum = weights.sum()
        if float(weight_sum.detach().item()) <= 0.0:
            return 0.0 * logits.sum()
        return (per_sample * weights).sum() / weight_sum

    @staticmethod
    def _grad_norm(grads):
        squared = None
        for grad in grads:
            if grad is None:
                continue
            value = grad.detach().float().pow(2).sum()
            squared = value if squared is None else squared + value
        return 0.0 if squared is None else float(squared.sqrt().item())

    def _backward_and_step_v4(
        self,
        base_loss,
        fusion_objective,
        tail_expert_objective,
        effective_tail_ratio,
    ):
        if use_fp16:
            raise RuntimeError("isolated V4 ablations require use_fp16=False")
        base_loss.backward(retain_graph=True)
        fusion_params = list(self._fusion_module().parameters())
        fusion_grads = torch.autograd.grad(
            fusion_objective,
            fusion_params,
            retain_graph=effective_tail_ratio > 0.0,
            allow_unused=True,
        )
        for param, grad in zip(fusion_params, fusion_grads):
            if grad is None:
                continue
            if param.grad is None:
                param.grad = grad
            else:
                param.grad.add_(grad)

        selected_params = []
        tail_grads = []
        base_grads = []
        if effective_tail_ratio > 0.0:
            selected_params = self._selected_expert_params()
            base_grads = [
                None if param.grad is None else param.grad.detach().clone()
                for param in selected_params
            ]
            tail_grads = torch.autograd.grad(
                tail_expert_objective,
                selected_params,
                retain_graph=False,
                allow_unused=True,
            )
            for param, grad in zip(selected_params, tail_grads):
                if grad is None:
                    continue
                if param.grad is None:
                    param.grad = effective_tail_ratio * grad
                else:
                    param.grad.add_(grad, alpha=effective_tail_ratio)
        self._last_grad_stats = {
            "tail_expert_grad_norm_base": self._grad_norm(base_grads),
            "tail_expert_grad_norm_extra": (
                effective_tail_ratio * self._grad_norm(tail_grads)
            ),
        }
        self.optimizer.step()

    def _train_epoch(self, epoch):
        self.model.train()
        self.real_model._hook_before_iter()
        self.train_metrics.reset()
        if hasattr(self.criterion, "_hook_before_epoch"):
            self.criterion._hook_before_epoch(epoch)

        effective_ood_weight = self._effective_ood_loss_weight(epoch)
        effective_fusion_weight = self._effective_fusion_weight(epoch)
        effective_tail_ratio = self._effective_tail_expert_ratio(epoch)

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
                outputs_lt = self.model(data_lt)
                outputs_bal = self.model(data_bal)
                outputs_ood = self.model(data_ood)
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
                keep_mask, _ = self._build_unfiltered_v2_keep_mask(scores_ood)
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
                    ood_weight_mean = 1.0
                    ood_weight_sum_over_raw = 1.0
                    ood_effective_pressure = 1.0

                self._last_v2_stats.update(
                    {
                        "ood_weight_mean": ood_weight_mean,
                        "ood_weight_sum_over_raw": ood_weight_sum_over_raw,
                        "ood_effective_pressure": ood_effective_pressure,
                    }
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
                base_loss = (
                    self.id_loss_weight * loss_id
                    + effective_ood_weight * loss_ood
                )
                loss = (
                    base_loss
                    + fusion_objective
                    + effective_tail_ratio * loss_tail_expert
                )

            self._backward_and_step_v4(
                base_loss,
                fusion_objective,
                loss_tail_expert,
                effective_tail_ratio,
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
                    "FusionAll: %.6f Tail: %.6f tail_scale: %.6f "
                    "expert=%s tail_samples=%d/%d",
                    epoch,
                    self._progress(batch_idx),
                    loss.item(),
                    loss_id.item(),
                    loss_ood.item(),
                    loss_fusion_all.item(),
                    loss_tail_expert.item(),
                    effective_tail_ratio,
                    self.selected_tail_expert_index,
                    int(self._last_tail_stats["tail_expert_sample_count"]),
                    int(target_bal.numel()),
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

    def _expert_validation_summary(self):
        num_experts = self._fusion_module().num_experts
        num_classes = self.train_num_classes
        confusion = torch.zeros(
            num_experts,
            num_classes,
            num_classes,
            device=self.device,
        )
        with torch.no_grad():
            for data, target in self.valid_data_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                expert_logits = self._extract_expert_logits_bec(output)
                for expert_idx in range(num_experts):
                    pred = expert_logits[:, expert_idx, :].argmax(dim=1)
                    flat = target.long() * num_classes + pred.long()
                    confusion[expert_idx] += torch.bincount(
                        flat, minlength=num_classes * num_classes
                    ).reshape(num_classes, num_classes)

        many_mask, medium_mask, few_mask = class_group_masks(
            self.train_cls_num_list
        )
        summary = {}
        for expert_idx in range(num_experts):
            matrix = confusion[expert_idx]
            class_total = matrix.sum(dim=1).clamp_min(1)
            class_acc = (matrix.diag() / class_total).cpu().numpy()
            overall = float(
                (matrix.diag().sum() / matrix.sum().clamp_min(1)).item()
            )
            summary.update(
                {
                    f"expert_e{expert_idx}_accuracy": overall,
                    f"expert_e{expert_idx}_many_shot_acc": float(
                        np.nanmean(class_acc[many_mask])
                    ),
                    f"expert_e{expert_idx}_medium_shot_acc": float(
                        np.nanmean(class_acc[medium_mask])
                    ),
                    f"expert_e{expert_idx}_few_shot_acc": float(
                        np.nanmean(class_acc[few_mask])
                    ),
                }
            )
        return summary

    def _maybe_select_tail_expert(self, epoch, expert_summary):
        if self.tail_expert_selection != "auto":
            return
        if self.tail_expert_selection_locked or epoch < self.tail_expert_select_epoch:
            return
        selected = choose_tail_expert_from_metrics(
            expert_summary, self._fusion_module().num_experts
        )
        self.selected_tail_expert_index = int(selected)
        self.tail_expert_index = int(selected)
        self.tail_expert_selection_locked = True
        value = expert_summary[f"expert_e{selected}_few_shot_acc"]
        self.logger.info(
            "Tail expert selected at epoch=%d: expert=%d "
            "metric=few_shot_acc value=%.6f",
            epoch,
            selected,
            value,
        )

    def _valid_epoch(self, epoch, get_class_acc=False):
        val_log = super()._valid_epoch(epoch, get_class_acc=get_class_acc)
        expert_summary = self._expert_validation_summary()
        self._maybe_select_tail_expert(epoch, expert_summary)
        val_log.update(expert_summary)
        val_log["selected_tail_expert_index"] = float(
            -1
            if self.selected_tail_expert_index is None
            else self.selected_tail_expert_index
        )
        val_log["tail_expert_selection_locked"] = float(
            self.tail_expert_selection_locked
        )
        return val_log
