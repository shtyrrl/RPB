import numpy as np
import torch
import torch.nn.functional as F
from os import makedirs
from torchvision.utils import make_grid

from utils import MetricTracker, autocast, use_fp16
from utils.shot_groups import class_group_masks
from .trainer_ddpm_pseudo_ood_filter_tail_safe_v2 import (
    DDPMPseudoOODFilterTailSafeV2Trainer,
)


class DDPMPseudoOODFilterTailSafeV2ALACompTrainer(
    DDPMPseudoOODFilterTailSafeV2Trainer
):
    """Tail-safe V2 with V1-V5 shot-aware ALA expert compensation.

    Auxiliary OOD is always unfiltered and unweighted in this trainer.
    Compensated logits are used for ID classification only; raw mean logits
    remain the sole input to OOD energy and ranking losses.
    """

    def __init__(
        self,
        *args,
        fusion_variant="v1",
        selected_compensation_variant="",
        fusion_loss_weight=0.1,
        fusion_start_epoch=40,
        fusion_ramp_end_epoch=80,
        fusion_anchor_weight=1e-3,
        fusion_bias_reg_weight=1e-4,
        fusion_temperature_reg_weight=1e-4,
        fusion_grad_scope="none",
        fusion_grad_ratio=0.0,
        fusion_lr_multiplier=0.1,
        tail_expert_index=1,
        **kwargs,
    ):
        # Enforce the experiment contract even when this trainer is called
        # without the dedicated entry point.
        kwargs["disable_aux_ood_filter"] = True
        kwargs["use_aux_ood_filter"] = False
        kwargs["ood_weight_mode"] = "none"
        kwargs["ood_weight_normalize"] = False
        kwargs["ood_loss_reduction"] = "raw_batch_mean"
        super().__init__(*args, **kwargs)

        self.disable_aux_ood_filter = True
        self.ood_weight_mode = "none"
        self.ood_weight_normalize = False
        self.ood_loss_reduction = "raw_batch_mean"

        self.fusion_variant = str(fusion_variant).lower()
        self.selected_compensation_variant = str(
            selected_compensation_variant
        ).lower()
        self.fusion_loss_weight = float(fusion_loss_weight)
        self.fusion_start_epoch = int(fusion_start_epoch)
        self.fusion_ramp_end_epoch = int(fusion_ramp_end_epoch)
        self.fusion_anchor_weight = float(fusion_anchor_weight)
        self.fusion_bias_reg_weight = float(fusion_bias_reg_weight)
        self.fusion_temperature_reg_weight = float(
            fusion_temperature_reg_weight
        )
        self.fusion_grad_scope = str(fusion_grad_scope).lower()
        self.fusion_grad_ratio = float(fusion_grad_ratio)
        self.fusion_lr_multiplier = float(fusion_lr_multiplier)
        self.tail_expert_index = int(tail_expert_index)

        if self.fusion_variant not in {"v1", "v2", "v3", "v4", "v5"}:
            raise ValueError(f"Unsupported fusion_variant: {self.fusion_variant}")
        if self.fusion_grad_scope not in {"none", "tail_head", "tail_layer3"}:
            raise ValueError(
                f"Unsupported fusion_grad_scope: {self.fusion_grad_scope}"
            )
        if self.fusion_variant in {"v1", "v2", "v3"} and (
            self.fusion_grad_scope != "none" or self.fusion_grad_ratio != 0.0
        ):
            raise ValueError("V1-V3 require fusion_grad_scope=none and ratio=0")
        if self.fusion_variant == "v4" and self.fusion_grad_scope != "tail_head":
            raise ValueError("V4 requires fusion_grad_scope=tail_head")
        if self.fusion_variant == "v5" and self.fusion_grad_scope != "tail_layer3":
            raise ValueError("V5 requires fusion_grad_scope=tail_layer3")
        if self.fusion_grad_scope != "none" and use_fp16:
            raise RuntimeError("V4/V5 scoped gradient merging requires use_fp16=False")

        fusion = self._fusion_module()
        if fusion is None:
            raise ValueError(
                "ALA compensation trainer requires arch.args.tail_fusion_enabled=true"
            )
        if not 0 <= self.tail_expert_index < fusion.num_experts:
            raise ValueError(
                f"tail_expert_index={self.tail_expert_index} is outside "
                f"[0, {fusion.num_experts})"
            )

        self.train_metrics = MetricTracker(
            "loss",
            "loss_id",
            "loss_ood",
            "loss_ood_id_margin",
            "loss_ood_ood_margin",
            "loss_ood_rank",
            "loss_fusion",
            "loss_fusion_reg",
            "fusion_effective_weight",
            "fusion_grad_ratio",
            "train_raw_accuracy",
            "train_comp_accuracy",
            *[
                f"fusion_weight_{group}_e{expert}"
                for group in ("many", "medium", "few")
                for expert in range(fusion.num_experts)
            ],
            *[
                f"fusion_temp_{group}_e{expert}"
                for group in ("many", "medium", "few")
                for expert in range(fusion.num_experts)
            ],
            "fusion_bias_many",
            "fusion_bias_medium",
            "fusion_bias_few",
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

        self.logger.info(
            "ALA compensation variant=%s selected=%s scope=%s rho=%.3f "
            "tail_expert=%d",
            self.fusion_variant,
            self.selected_compensation_variant or "n/a",
            self.fusion_grad_scope,
            self.fusion_grad_ratio,
            self.tail_expert_index,
        )
        self.logger.info(
            "Aux OOD contract: disable_filter=true weight_mode=none "
            "normalize=false reduction=raw_batch_mean"
        )

    def _fusion_module(self):
        backbone = getattr(self.real_model, "backbone", self.real_model)
        return getattr(backbone, "shot_fusion", None)

    @staticmethod
    def _extract_energy_logits(output):
        if isinstance(output, dict):
            return output.get("output_energy", output["output"])
        return output

    @staticmethod
    def _extract_cls_logits(output):
        if isinstance(output, dict):
            return output.get("output_comp", output["output"])
        return output

    @staticmethod
    def _extract_expert_logits_bec(output):
        if not isinstance(output, dict) or "logits" not in output:
            raise TypeError("ALA compensation requires dict output with expert logits")
        logits = output["logits"]
        if logits.ndim != 3:
            raise ValueError("expert logits must have shape [B,E,C]")
        return logits

    def _effective_fusion_weight(self, epoch):
        if epoch <= self.fusion_start_epoch:
            return 0.0
        if epoch >= self.fusion_ramp_end_epoch:
            return self.fusion_loss_weight
        span = max(self.fusion_ramp_end_epoch - self.fusion_start_epoch, 1)
        progress = float(epoch - self.fusion_start_epoch) / float(span)
        return progress * self.fusion_loss_weight

    def _build_scoped_fusion_source(self, expert_logits):
        if self.fusion_grad_scope == "none":
            return expert_logits.detach()

        source = []
        for expert_idx in range(expert_logits.shape[1]):
            logits_item = expert_logits[:, expert_idx, :]
            if expert_idx == self.tail_expert_index:
                scoped = logits_item.detach() + (
                    logits_item - logits_item.detach()
                )
            else:
                scoped = logits_item.detach()
            source.append(scoped)
        return torch.stack(source, dim=1)

    def _fusion_regularization(self):
        return self._fusion_module().regularization(
            anchor_weight=self.fusion_anchor_weight,
            bias_weight=self.fusion_bias_reg_weight,
            temperature_weight=self.fusion_temperature_reg_weight,
        )

    def _selected_expert_params(self):
        backbone = getattr(self.real_model, "backbone", self.real_model)
        if self.fusion_grad_scope == "none":
            return []
        params = list(
            backbone.linears[self.tail_expert_index].parameters()
        )
        if self.fusion_grad_scope == "tail_layer3":
            params.extend(backbone.layer3s.parameters())
        # Preserve order while avoiding duplicate Parameters.
        unique = []
        seen = set()
        for param in params:
            if id(param) not in seen:
                seen.add(id(param))
                unique.append(param)
        return unique

    def _backward_and_step(self, base_loss, fusion_objective):
        if self.fusion_grad_scope == "none":
            total = base_loss + fusion_objective
            if not use_fp16:
                total.backward()
                self.optimizer.step()
            else:
                self.scaler.scale(total).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()
            return

        base_loss.backward(retain_graph=True)
        fusion_params = list(self._fusion_module().parameters())
        expert_params = self._selected_expert_params()
        selected_params = fusion_params + expert_params
        extra_grads = torch.autograd.grad(
            fusion_objective,
            selected_params,
            retain_graph=False,
            allow_unused=True,
        )
        fusion_param_ids = {id(param) for param in fusion_params}
        for param, grad in zip(selected_params, extra_grads):
            if grad is None:
                continue
            scale = 1.0 if id(param) in fusion_param_ids else self.fusion_grad_ratio
            if param.grad is None:
                param.grad = scale * grad
            else:
                param.grad.add_(grad, alpha=scale)
        self.optimizer.step()

    def _update_fusion_diagnostics(self):
        diagnostics = self._fusion_module().diagnostics()
        weights = diagnostics["fusion_weight"].cpu()
        bias = diagnostics["fusion_bias"].cpu()
        temperature = diagnostics["fusion_temperature"].cpu()
        group_names = ["many", "medium", "few"]
        for group_idx, group_name in enumerate(group_names):
            for expert_idx in range(weights.shape[1]):
                self.train_metrics.update(
                    f"fusion_weight_{group_name}_e{expert_idx}",
                    float(weights[group_idx, expert_idx].item()),
                )
                self.train_metrics.update(
                    f"fusion_temp_{group_name}_e{expert_idx}",
                    float(temperature[group_idx, expert_idx].item()),
                )
            self.train_metrics.update(
                f"fusion_bias_{group_name}", float(bias[group_idx].item())
            )

    def _train_epoch(self, epoch):
        self.model.train()
        self.real_model._hook_before_iter()
        self.train_metrics.reset()

        if hasattr(self.criterion, "_hook_before_epoch"):
            self.criterion._hook_before_epoch(epoch)

        effective_ood_weight = self._effective_ood_loss_weight(epoch)
        effective_fusion_weight = self._effective_fusion_weight(epoch)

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

                # Explicitly bypass every online filter and use every OOD sample.
                keep_mask, proto_risk = self._build_unfiltered_v2_keep_mask(
                    scores_ood
                )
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
                fusion_source = self._build_scoped_fusion_source(expert_logits_bal)
                logits_bal_fusion = self._fusion_module()(fusion_source)
                loss_fusion = F.cross_entropy(logits_bal_fusion, target_bal)
                loss_fusion_reg = self._fusion_regularization()
                fusion_objective = (
                    effective_fusion_weight * loss_fusion + loss_fusion_reg
                )

                base_loss = (
                    self.id_loss_weight * loss_id
                    + effective_ood_weight * loss_ood
                )
                loss = base_loss + fusion_objective

            self._backward_and_step(base_loss, fusion_objective)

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
            self.train_metrics.update("loss_fusion", round(loss_fusion.item(), 4))
            self.train_metrics.update(
                "loss_fusion_reg", round(loss_fusion_reg.item(), 6)
            )
            self.train_metrics.update(
                "fusion_effective_weight", effective_fusion_weight
            )
            self.train_metrics.update("fusion_grad_ratio", self.fusion_grad_ratio)
            self.train_metrics.update("train_raw_accuracy", raw_accuracy)
            self.train_metrics.update("train_comp_accuracy", comp_accuracy)
            self.train_metrics.update("ood_effective_weight", effective_ood_weight)
            self.train_metrics.update("ood_raw_count", raw_count)
            self.train_metrics.update("ood_kept_count", kept_count)
            self.train_metrics.update("ood_kept_ratio", kept_ratio)
            self.train_metrics.update(
                "ood_msp_mean", self._score_mean_item(scores_ood, "msp")
            )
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
            self.train_metrics.update("accuracy", comp_accuracy)

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    "Train Epoch: %s %s Loss: %.6f ID: %.6f OOD: %.6f "
                    "Fusion: %.6f lambda_f: %.4f kept: %d/%d pressure: %.1f",
                    epoch,
                    self._progress(batch_idx),
                    loss.item(),
                    loss_id.item(),
                    loss_ood.item(),
                    loss_fusion.item(),
                    effective_fusion_weight,
                    kept_count,
                    raw_count,
                    ood_effective_pressure,
                )
                makedirs(f"{self.config._save_dir}/calibs", exist_ok=True)
                for i in range(len(calib_lt)):
                    with open(
                        f"{self.config._save_dir}/calibs/calib_lt_{i+1}.csv", "a"
                    ) as handle:
                        for calibration in calib_lt[i]:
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
            log.update(**{"val_" + key: round(value, 4) for key, value in val_log.items()})
        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return log

    def _valid_epoch(self, epoch, get_class_acc=False):
        self.model.eval()
        self.valid_metrics.reset()
        many_mask, medium_mask, few_mask = class_group_masks(
            self.train_cls_num_list
        )
        num_classes = self.train_num_classes
        comp_confusion = torch.zeros(num_classes, num_classes, device=self.device)
        raw_confusion = torch.zeros(num_classes, num_classes, device=self.device)

        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(self.valid_data_loader):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                criterion_result = self.criterion(output, target)
                val_loss = (
                    criterion_result[0]
                    if isinstance(criterion_result, tuple)
                    else criterion_result
                )
                logits_comp = self._extract_cls_logits(output)
                logits_raw = self._extract_energy_logits(output)

                self.writer.set_step(
                    (epoch - 1) * len(self.valid_data_loader) + batch_idx,
                    "valid",
                )
                self.valid_metrics.update("loss", val_loss.item())
                for metric in self.metric_ftns:
                    self.valid_metrics.update(
                        metric.__name__,
                        metric(
                            logits_comp,
                            target,
                            return_length=True,
                            num_classes=num_classes,
                        ),
                    )
                for truth, pred_comp, pred_raw in zip(
                    target.view(-1),
                    logits_comp.argmax(dim=1).view(-1),
                    logits_raw.argmax(dim=1).view(-1),
                ):
                    comp_confusion[truth.long(), pred_comp.long()] += 1
                    raw_confusion[truth.long(), pred_raw.long()] += 1

        def summarize(confusion):
            class_total = confusion.sum(dim=1).clamp_min(1)
            class_accuracy = (confusion.diag() / class_total).cpu().numpy()
            overall = float(
                (confusion.diag().sum() / confusion.sum().clamp_min(1)).item()
            )
            return {
                "accuracy": overall,
                "many_shot_acc": float(np.nanmean(class_accuracy[many_mask])),
                "medium_shot_acc": float(np.nanmean(class_accuracy[medium_mask])),
                "few_shot_acc": float(np.nanmean(class_accuracy[few_mask])),
            }

        comp_summary = summarize(comp_confusion)
        raw_summary = summarize(raw_confusion)
        val_log = self.valid_metrics.result()
        val_log.update(
            {
                "many_shot_acc": comp_summary["many_shot_acc"],
                "medium_shot_acc": comp_summary["medium_shot_acc"],
                "few_shot_acc": comp_summary["few_shot_acc"],
                "raw_accuracy": raw_summary["accuracy"],
                "raw_many_shot_acc": raw_summary["many_shot_acc"],
                "raw_medium_shot_acc": raw_summary["medium_shot_acc"],
                "raw_few_shot_acc": raw_summary["few_shot_acc"],
            }
        )
        return val_log
