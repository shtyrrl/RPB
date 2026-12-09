import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid
from os import makedirs

from utils import MetricTracker, autocast, use_fp16
from .trainer_ddpm_pseudo_ood import DDPMPseudoOODTrainer


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "y", "on"}
    return bool(value)


class DDPMPseudoOODFilteredTrainer(DDPMPseudoOODTrainer):
    """
    DDPM pseudo OOD trainer with online MSP filtering and sample weighting.

    This class intentionally lives beside DDPMPseudoOODTrainer instead of
    replacing it, so existing experiments can continue to use the old path.
    """

    def __init__(
        self,
        model,
        criterion,
        metric_ftns,
        optimizer,
        config,
        data_loader,
        ood_data_loader,
        valid_data_loader=None,
        lr_scheduler=None,
        len_epoch=None,
        loss_coefficient=None,
        alpha=10,
        ood_loss_weight=None,
        ood_loss_type="weighted_energy_margin",
        ood_temperature=1.0,
        ood_margin=5.0,
        save_ood_input=False,
        ood_filter_type="msp_bandpass",
        ood_msp_low=0.2,
        ood_msp_high=0.7,
        ood_min_kept=1,
        ood_filter_detach_score=True,
        ood_save_kept_ratio=True,
        ood_weight_mode="gaussian_msp",
        ood_weight_center=0.45,
        ood_weight_sigma=0.15,
        ood_weight_min=0.0,
        ood_weight_normalize=True,
        **kwargs,
    ):
        super().__init__(
            model=model,
            criterion=criterion,
            metric_ftns=metric_ftns,
            optimizer=optimizer,
            config=config,
            data_loader=data_loader,
            ood_data_loader=ood_data_loader,
            valid_data_loader=valid_data_loader,
            lr_scheduler=lr_scheduler,
            len_epoch=len_epoch,
            loss_coefficient=loss_coefficient,
            alpha=alpha,
            ood_loss_weight=ood_loss_weight,
            ood_loss_type=ood_loss_type,
            ood_temperature=ood_temperature,
            ood_margin=ood_margin,
            save_ood_input=save_ood_input,
            **kwargs,
        )

        self.ood_filter_type = str(ood_filter_type).lower()
        self.ood_msp_low = float(ood_msp_low)
        self.ood_msp_high = float(ood_msp_high)
        self.ood_min_kept = int(ood_min_kept)
        self.ood_filter_detach_score = _as_bool(ood_filter_detach_score)
        self.ood_save_kept_ratio = _as_bool(ood_save_kept_ratio)

        self.ood_weight_mode = str(ood_weight_mode).lower()
        self.ood_weight_center = float(ood_weight_center)
        self.ood_weight_sigma = float(ood_weight_sigma)
        self.ood_weight_min = float(ood_weight_min)
        self.ood_weight_normalize = _as_bool(ood_weight_normalize)

        self.train_metrics = MetricTracker(
            "loss",
            "loss_id",
            "loss_ood",
            "ood_raw_count",
            "ood_kept_count",
            "ood_kept_ratio",
            "ood_msp_mean",
            "ood_energy_mean",
            "ood_kept_msp_mean",
            "ood_kept_energy_mean",
            *[m.__name__ for m in self.metric_ftns],
            writer=self.writer,
        )

    def _compute_ood_scores(self, logits):
        temperature = max(self.ood_temperature, 1e-6)
        prob = F.softmax(logits / temperature, dim=1)
        msp = prob.max(dim=1).values
        energy = -temperature * torch.logsumexp(logits / temperature, dim=1)
        return {
            "prob": prob,
            "msp": msp,
            "energy": energy,
        }

    def _build_ood_keep_mask(self, scores):
        msp = scores["msp"]

        if self.ood_filter_type == "none":
            return torch.ones_like(msp, dtype=torch.bool)

        if self.ood_filter_type == "msp_bandpass":
            return (msp >= self.ood_msp_low) & (msp <= self.ood_msp_high)

        raise ValueError(f"Unsupported ood_filter_type: {self.ood_filter_type}")

    def _compute_ood_sample_weights(self, scores, keep_mask):
        device = scores["msp"].device
        msp = scores["msp"][keep_mask]

        if msp.numel() == 0:
            return torch.empty(0, device=device)

        if self.ood_weight_mode == "none":
            weights = torch.ones_like(msp)
        elif self.ood_weight_mode == "gaussian_msp":
            sigma = max(self.ood_weight_sigma, 1e-6)
            weights = torch.exp(-((msp - self.ood_weight_center) ** 2) / (sigma ** 2))
            if self.ood_weight_min > 0:
                weights = torch.clamp(weights, min=self.ood_weight_min)
        else:
            raise ValueError(f"Unsupported ood_weight_mode: {self.ood_weight_mode}")

        if self.ood_weight_normalize and weights.numel() > 0:
            weights = weights / (weights.mean().detach() + 1e-6)

        return weights

    def _compute_weighted_ood_loss(self, logits, scores, keep_mask, weights):
        temperature = max(self.ood_temperature, 1e-6)
        logits_kept = logits[keep_mask]

        if self.ood_loss_type == "uniform_kl":
            log_prob = F.log_softmax(logits_kept / temperature, dim=1)
            uniform = torch.full_like(log_prob, 1.0 / logits_kept.shape[1])
            per_sample = F.kl_div(log_prob, uniform, reduction="none").sum(dim=1)
            return per_sample.mean()

        if self.ood_loss_type == "weighted_uniform_kl":
            log_prob = F.log_softmax(logits_kept / temperature, dim=1)
            uniform = torch.full_like(log_prob, 1.0 / logits_kept.shape[1])
            per_sample = F.kl_div(log_prob, uniform, reduction="none").sum(dim=1)
            return (weights * per_sample).sum() / (weights.sum() + 1e-6)

        if self.ood_loss_type in {"energy_margin", "energy"}:
            energy = scores["energy"][keep_mask]
            return F.relu(self.ood_margin - energy).mean()

        if self.ood_loss_type in {"weighted_energy_margin", "weighted_energy"}:
            energy = scores["energy"][keep_mask]
            per_sample = F.relu(self.ood_margin - energy)
            return (weights * per_sample).sum() / (weights.sum() + 1e-6)

        raise ValueError(
            "Unsupported ood_loss_type '{}'. Supported: uniform_kl, "
            "energy_margin, weighted_uniform_kl, weighted_energy_margin.".format(
                self.ood_loss_type
            )
        )

    @staticmethod
    def _score_mean_item(scores, key, mask=None):
        value = scores[key] if mask is None else scores[key][mask]
        if value.numel() == 0:
            return 0.0
        return float(value.detach().mean().item())

    def _train_epoch(self, epoch):
        self.model.train()
        self.real_model._hook_before_iter()
        self.train_metrics.reset()

        if hasattr(self.criterion, "_hook_before_epoch"):
            self.criterion._hook_before_epoch(epoch)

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

                if kept_count < self.ood_min_kept:
                    weights = None
                    loss_ood = 0.0 * loss_id
                else:
                    weights = self._compute_ood_sample_weights(filter_scores, keep_mask)
                    loss_ood = self._compute_weighted_ood_loss(
                        logits=logits_ood,
                        scores=scores_ood,
                        keep_mask=keep_mask,
                        weights=weights,
                    )

                loss = self.id_loss_weight * loss_id + self.ood_loss_weight * loss_ood

            if not use_fp16:
                loss.backward()
                self.optimizer.step()
            else:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

            kept_ratio = float(kept_count) / float(raw_count) if raw_count > 0 else 0.0
            self.writer.set_step((epoch - 1) * self.len_epoch + batch_idx)
            self.train_metrics.update("loss", round(loss.item(), 4))
            self.train_metrics.update("loss_id", round(loss_id.item(), 4))
            self.train_metrics.update("loss_ood", round(loss_ood.item(), 4))
            self.train_metrics.update("ood_raw_count", raw_count)
            self.train_metrics.update("ood_kept_count", kept_count)
            self.train_metrics.update("ood_kept_ratio", kept_ratio)
            self.train_metrics.update("ood_msp_mean", self._score_mean_item(scores_ood, "msp"))
            self.train_metrics.update("ood_energy_mean", self._score_mean_item(scores_ood, "energy"))
            self.train_metrics.update(
                "ood_kept_msp_mean",
                self._score_mean_item(scores_ood, "msp", keep_mask),
            )
            self.train_metrics.update(
                "ood_kept_energy_mean",
                self._score_mean_item(scores_ood, "energy", keep_mask),
            )
            self.train_metrics.update(
                "accuracy",
                self.metric_ftns[0](
                    self._extract_logits(outputs["lt"]),
                    target_lt,
                    return_length=True,
                ),
            )

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    "Train Epoch: {} {} Loss: {:.6f} ID: {:.6f} OOD: {:.6f} "
                    "OOD kept: {}/{} ({:.3f}) max group LR: {:.4f} min group LR: {:.4f}".format(
                        epoch,
                        self._progress(batch_idx),
                        loss.item(),
                        loss_id.item(),
                        loss_ood.item(),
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
