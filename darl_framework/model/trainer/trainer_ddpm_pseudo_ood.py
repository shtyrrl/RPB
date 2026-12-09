import numpy as np
import torch
import torch.nn.functional as F
from torchvision.utils import make_grid
from os import makedirs

import utils.data_loader as module_dataloader
from base import BaseTrainer
from utils import inf_loop, MetricTracker, autocast, use_fp16


class DDPMPseudoOODTrainer(BaseTrainer):
    """
    Train DARL with external DDPM-generated pseudo OOD data.

    This trainer keeps the original LT + balanced ID branches and replaces the
    old online mixup/cutmix pseudo OOD branch with an external OOD loader.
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
        ood_loss_type="uniform_kl",
        ood_temperature=1.0,
        ood_margin=0.5,
        save_ood_input=False,
        **kwargs,
    ):
        super().__init__(model, criterion, metric_ftns, optimizer, config)
        self.config = config
        self.add_extra_info = config._config.get("add_extra_info", False)
        self.train_cls_num_list = list(data_loader.cls_num_list)
        self.train_num_classes = int(data_loader.num_classes)

        total_params = sum(p.numel() for p in model.parameters())
        self.logger.debug(f"Total parameters: {total_params}")

        self.train_loader = data_loader
        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None
        self.train_loader_bal = config.init_obj(
            "data_loader",
            module_dataloader,
            allow_override=True,
            shuffle=False,
            balanced=True,
        )

        if ood_data_loader is None:
            raise ValueError("DDPMPseudoOODTrainer requires an external ood_data_loader.")
        self.ood_data_loader = ood_data_loader
        self.ood_data_iter = inf_loop(self.ood_data_loader)

        if len_epoch is None:
            self.len_epoch = len(self.train_loader)
        else:
            self.train_loader = inf_loop(data_loader)
            self.train_loader_bal = inf_loop(self.train_loader_bal)
            self.len_epoch = len_epoch

        if use_fp16:
            self.logger.warn(
                "FP16 is enabled. This option should be used with caution unless you make sure it's working."
            )
            from torch.cuda.amp import GradScaler

            self.scaler = GradScaler()
        else:
            self.scaler = None

        self.lr_scheduler = lr_scheduler
        self.log_step = int(np.sqrt(data_loader.batch_size))

        if loss_coefficient is None:
            loss_coefficient = [1.0, 0.1]
        self.loss_coefficient = loss_coefficient
        self.id_loss_weight = float(loss_coefficient[0]) if len(loss_coefficient) > 0 else 1.0
        if ood_loss_weight is None:
            ood_loss_weight = float(loss_coefficient[1]) if len(loss_coefficient) > 1 else 0.1
        self.ood_loss_weight = float(ood_loss_weight)
        self.ood_loss_type = str(ood_loss_type).lower()
        self.ood_temperature = float(ood_temperature)
        self.ood_margin = float(ood_margin)
        self.save_ood_input = bool(save_ood_input)
        self.alpha = alpha  # Kept for config compatibility.

        self.train_metrics = MetricTracker(
            "loss",
            "loss_id",
            "loss_ood",
            *[m.__name__ for m in self.metric_ftns],
            writer=self.writer,
        )
        self.valid_metrics = MetricTracker(
            "loss",
            *[m.__name__ for m in self.metric_ftns],
            writer=self.writer,
        )

    @staticmethod
    def _extract_primary_view(data):
        if isinstance(data, (list, tuple)):
            if len(data) == 0:
                raise ValueError("Empty data container encountered.")
            return data[0]
        return data

    @staticmethod
    def _extract_ood_tensor(batch):
        if isinstance(batch, dict):
            if "img" in batch:
                return batch["img"]
            for value in batch.values():
                if torch.is_tensor(value):
                    return value
            raise TypeError("No tensor found in OOD batch dict.")

        if torch.is_tensor(batch):
            return batch

        if isinstance(batch, (list, tuple)) and len(batch) > 0:
            first = batch[0]
            if torch.is_tensor(first):
                return first
            if isinstance(first, dict) and "img" in first:
                return first["img"]

        raise TypeError(f"Unsupported OOD batch type: {type(batch)}")

    @staticmethod
    def _extract_logits(output):
        if isinstance(output, dict):
            return output["output"]
        return output

    def _compute_ood_loss(self, logits):
        temperature = max(self.ood_temperature, 1e-6)

        if self.ood_loss_type == "uniform_kl":
            log_prob = F.log_softmax(logits / temperature, dim=1)
            uniform = torch.full_like(log_prob, 1.0 / logits.shape[1])
            return F.kl_div(log_prob, uniform, reduction="batchmean")

        if self.ood_loss_type in {"energy_margin", "energy"}:
            energy = -temperature * torch.logsumexp(logits / temperature, dim=1)
            return F.relu(self.ood_margin - energy).mean()

        raise ValueError(
            "Unsupported ood_loss_type '{}'. Supported: uniform_kl, energy_margin.".format(
                self.ood_loss_type
            )
        )

    @staticmethod
    def _unpack_criterion_result(result):
        if isinstance(result, tuple):
            return result[0], result[1]
        return result, []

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
                loss_ood = self._compute_ood_loss(logits_ood)

                loss = self.id_loss_weight * loss_id + self.ood_loss_weight * loss_ood

            if not use_fp16:
                loss.backward()
                self.optimizer.step()
            else:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

            self.writer.set_step((epoch - 1) * self.len_epoch + batch_idx)
            self.train_metrics.update("loss", round(loss.item(), 4))
            self.train_metrics.update("loss_id", round(loss_id.item(), 4))
            self.train_metrics.update("loss_ood", round(loss_ood.item(), 4))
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
                    "Train Epoch: {} {} Loss: {:.6f} ID: {:.6f} OOD: {:.6f} max group LR: {:.4f} min group LR: {:.4f}".format(
                        epoch,
                        self._progress(batch_idx),
                        loss.item(),
                        loss_id.item(),
                        loss_ood.item(),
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
                        "ood_input",
                        make_grid(data_ood[:64], nrow=8, normalize=True),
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

    def _valid_epoch(self, epoch, get_class_acc=False):
        self.model.eval()
        self.valid_metrics.reset()
        get_class_acc = True

        if get_class_acc:
            train_cls_num_list = np.array(self.train_cls_num_list)
            train_cls_num_list_sort = np.sort(train_cls_num_list)[::-1]
            many_shot_thresh = train_cls_num_list_sort[self.train_num_classes // 3]
            medium_shot_thresh = train_cls_num_list_sort[2 * self.train_num_classes // 3]
            many_shot = train_cls_num_list > many_shot_thresh
            medium_shot = (train_cls_num_list <= many_shot_thresh) & (
                train_cls_num_list >= medium_shot_thresh
            )
            few_shot = train_cls_num_list < medium_shot_thresh

        confusion_matrix = torch.zeros(
            self.train_num_classes, self.train_num_classes
        ).cuda()

        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(self.valid_data_loader):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)

                loss = self.criterion(output, target)
                loss = loss[0] if isinstance(loss, tuple) else loss

                logits = self._extract_logits(output)

                self.writer.set_step((epoch - 1) * len(self.valid_data_loader) + batch_idx, "valid")
                self.valid_metrics.update("loss", loss.item())
                for met in self.metric_ftns:
                    self.valid_metrics.update(
                        met.__name__,
                        met(
                            logits,
                            target,
                            return_length=True,
                            num_classes=self.train_num_classes,
                        ),
                    )

                for t, p in zip(target.view(-1), logits.argmax(dim=1).view(-1)):
                    confusion_matrix[t.long(), p.long()] += 1

        for name, p in self.model.named_parameters():
            self.writer.add_histogram(name, p, bins="auto")

        val_log = self.valid_metrics.result()
        if get_class_acc:
            acc_per_class = confusion_matrix.diag() / confusion_matrix.sum(1)
            acc = acc_per_class.cpu().numpy()
            many_shot_acc = acc[many_shot].mean()
            medium_shot_acc = acc[medium_shot].mean()
            few_shot_acc = acc[few_shot].mean()
            val_log.update(
                {
                    "many_shot_acc": round(many_shot_acc, 4),
                    "medium_shot_acc": round(medium_shot_acc),
                    "few_shot_acc": round(few_shot_acc),
                }
            )
        return val_log

    def _progress(self, batch_idx):
        base = "[{}/{} ({:.0f}%)]"
        if hasattr(self.train_loader, "n_samples"):
            current = batch_idx * self.train_loader.batch_size
            total = self.train_loader.n_samples
        else:
            current = batch_idx
            total = self.len_epoch
        return base.format(current, total, 100.0 * current / total)
