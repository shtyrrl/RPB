# -*- coding: UTF-8 -*-
import argparse
import collections

import numpy as np
import torch

import model.loss as module_loss
import model.models as module_arch
import utils.data_loader as module_dataloader
import utils.metrics as module_metric
from base import BaseTrainer
from parse_config import ConfigParser
from utils import MetricTracker, autocast, use_fp16, write_json
from utils.lr_scheduler import WarmupMultiStepLR


def set_seed(seed, deterministic=True):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = False
    print(seed)


def str2bool(value):
    if isinstance(value, bool):
        return value
    value = value.strip().lower()
    if value in {"1", "true", "yes", "y", "on"}:
        return True
    if value in {"0", "false", "no", "n", "off"}:
        return False
    raise argparse.ArgumentTypeError("Boolean value expected.")


def learning_rate_scheduler(optimizer, config):
    if "type" in config._config["lr_scheduler"]:
        if config["lr_scheduler"]["type"] == "CustomLR":
            lr_scheduler_args = config["lr_scheduler"]["args"]
            gamma = lr_scheduler_args["gamma"] if "gamma" in lr_scheduler_args else 0.1
            print(
                "Scheduler step1, step2, warmup_epoch, gamma:",
                (
                    lr_scheduler_args["step1"],
                    lr_scheduler_args["step2"],
                    lr_scheduler_args["warmup_epoch"],
                    gamma,
                ),
            )

            def lr_lambda(epoch):
                if epoch >= lr_scheduler_args["step2"]:
                    lr = gamma * gamma
                elif epoch >= lr_scheduler_args["step1"]:
                    lr = gamma
                else:
                    lr = 1

                warmup_epoch = lr_scheduler_args["warmup_epoch"]
                if epoch < warmup_epoch:
                    lr = lr * float(1 + epoch) / warmup_epoch
                return lr

            lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        elif config["lr_scheduler"]["type"] == "warmup":
            print("warm up...")
            lr_scheduler_args = config["lr_scheduler"]["args"]
            lr_scheduler = WarmupMultiStepLR(
                optimizer,
                lr_scheduler_args["lr_step"],
                gamma=lr_scheduler_args["lr_factor"],
                warmup_epochs=lr_scheduler_args["warmup_epoch"],
            )
        elif config["lr_scheduler"]["type"] == "cosine":
            print("cosine...")
            lr_scheduler_args = config["lr_scheduler"]["args"]
            lr_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=lr_scheduler_args["decay_end"],
                eta_min=1e-4,
            )
        else:
            lr_scheduler = config.init_obj("lr_scheduler", torch.optim.lr_scheduler, optimizer)
    else:
        lr_scheduler = None
    return lr_scheduler


def _extract_primary_view(data):
    if isinstance(data, (list, tuple)):
        return data[0]
    return data


def _criterion_input(output, criterion):
    if not isinstance(output, dict):
        return output
    if criterion.__class__.__name__ in {"A3LALoss", "LGLALoss"}:
        return output
    return output["output"]


def _prediction_logits(output):
    if isinstance(output, dict):
        return output["output"]
    return output


def _unpack_loss(loss):
    if isinstance(loss, tuple):
        return loss[0]
    return loss


def _call_metric(metric, output, target, num_classes):
    try:
        return metric(output, target, return_length=True, num_classes=num_classes)
    except TypeError:
        return metric(output, target, return_length=True)


class V2IDOnlyScorerTrainer(BaseTrainer):
    """
    V2-compatible long-tailed ID-only scorer trainer.

    This trainer intentionally keeps only the long-tailed ID branch from the V2
    entry point. It does not construct a balanced loader, an OOD loader, or any
    OOD loss/filtering path.
    """

    def __init__(
        self,
        model,
        criterion,
        metric_ftns,
        optimizer,
        config,
        data_loader,
        valid_data_loader=None,
        lr_scheduler=None,
        len_epoch=None,
        loss_coefficient=None,
        alpha=0.5,
        **kwargs
    ):
        super().__init__(model, criterion, metric_ftns, optimizer, config)
        self.config = config
        self.add_extra_info = config._config.get("add_extra_info", False)
        self.train_loader = data_loader
        self.valid_data_loader = valid_data_loader
        self.do_validation = self.valid_data_loader is not None

        if len_epoch is None:
            self.len_epoch = len(self.train_loader)
        else:
            from utils import inf_loop

            self.train_loader = inf_loop(data_loader)
            self.len_epoch = len_epoch

        if use_fp16:
            self.logger.warning(
                "FP16 is enabled. Verify stability before using this option."
            )
            from torch.cuda.amp import GradScaler

            self.scaler = GradScaler()
        else:
            self.scaler = None

        self.lr_scheduler = lr_scheduler
        self.log_step = max(1, int(np.sqrt(data_loader.batch_size)))
        self.loss_coefficient = loss_coefficient if loss_coefficient is not None else [1.0, 0.1]
        self.alpha = alpha
        self.train_metrics = MetricTracker(
            "loss", *[m.__name__ for m in self.metric_ftns], writer=self.writer
        )
        self.valid_metrics = MetricTracker(
            "loss", *[m.__name__ for m in self.metric_ftns], writer=self.writer
        )

        total_params = sum(p.numel() for p in model.parameters())
        self.logger.debug(f"Total parameters: {total_params}")
        dataset_name = config.config.get("dataset", "unknown")
        self.logger.info(
            "V2 ID-only scorer trainer: %s long-tailed single branch only.",
            dataset_name,
        )

    def _train_epoch(self, epoch):
        self.model.train()
        if hasattr(self.real_model, "_hook_before_iter"):
            self.real_model._hook_before_iter()
        self.train_metrics.reset()

        if hasattr(self.criterion, "_hook_before_epoch"):
            self.criterion._hook_before_epoch(epoch)

        for batch_idx, (data, target) in enumerate(self.train_loader):
            data = _extract_primary_view(data).to(self.device)
            target = target.to(self.device)
            self.optimizer.zero_grad()

            with autocast():
                output = self.model(data)
                loss_input = _criterion_input(output, self.criterion)
                loss = _unpack_loss(self.criterion(loss_input, target))

            if not use_fp16:
                loss.backward()
                self.optimizer.step()
            else:
                self.scaler.scale(loss).backward()
                self.scaler.step(self.optimizer)
                self.scaler.update()

            logits = _prediction_logits(output)
            self.writer.set_step((epoch - 1) * self.len_epoch + batch_idx)
            self.train_metrics.update("loss", round(loss.item(), 4))
            if self.metric_ftns:
                self.train_metrics.update(
                    self.metric_ftns[0].__name__,
                    self.metric_ftns[0](logits, target, return_length=True),
                )

            if batch_idx % self.log_step == 0:
                self.logger.debug(
                    "Train Epoch: {} {} Loss: {:.6f} max group LR: {:.4f} min group LR: {:.4f}".format(
                        epoch,
                        self._progress(batch_idx),
                        loss.item(),
                        max(param_group["lr"] for param_group in self.optimizer.param_groups),
                        min(param_group["lr"] for param_group in self.optimizer.param_groups),
                    )
                )

            if batch_idx == self.len_epoch:
                break

        log = self.train_metrics.result()
        if self.do_validation:
            val_log = self._valid_epoch(epoch)
            log.update(**{"val_" + k: round(v, 4) for k, v in val_log.items()})

        if self.lr_scheduler is not None:
            self.lr_scheduler.step()
        return log

    def _valid_epoch(self, epoch, get_class_acc=True):
        self.model.eval()
        self.valid_metrics.reset()

        if get_class_acc:
            cls_num_list = np.array(self.train_loader.cls_num_list)
            sorted_counts = np.sort(cls_num_list)[::-1]
            many_thresh = sorted_counts[self.train_loader.num_classes // 3]
            medium_thresh = sorted_counts[2 * self.train_loader.num_classes // 3]
            many_shot = cls_num_list > many_thresh
            medium_shot = (cls_num_list <= many_thresh) & (cls_num_list >= medium_thresh)
            few_shot = cls_num_list < medium_thresh

        confusion_matrix = torch.zeros(
            self.train_loader.num_classes,
            self.train_loader.num_classes,
            device=self.device,
        )

        with torch.no_grad():
            for batch_idx, (data, target) in enumerate(self.valid_data_loader):
                data = data.to(self.device)
                target = target.to(self.device)

                output = self.model(data)
                loss_input = _criterion_input(output, self.criterion)
                loss = _unpack_loss(self.criterion(loss_input, target))
                logits = _prediction_logits(output)

                self.writer.set_step(
                    (epoch - 1) * len(self.valid_data_loader) + batch_idx,
                    "valid",
                )
                self.valid_metrics.update("loss", loss.item())
                for metric in self.metric_ftns:
                    self.valid_metrics.update(
                        metric.__name__,
                        _call_metric(
                            metric,
                            logits,
                            target,
                            num_classes=self.train_loader.num_classes,
                        ),
                    )

                for label, pred in zip(target.view(-1), logits.argmax(dim=1).view(-1)):
                    confusion_matrix[label.long(), pred.long()] += 1

        for name, param in self.model.named_parameters():
            self.writer.add_histogram(name, param, bins="auto")

        val_log = self.valid_metrics.result()
        if get_class_acc:
            acc_per_class = confusion_matrix.diag() / confusion_matrix.sum(1).clamp_min(1)
            acc = acc_per_class.detach().cpu().numpy()
            val_log.update(
                {
                    "many_shot_acc": round(float(acc[many_shot].mean()), 4),
                    "medium_shot_acc": round(float(acc[medium_shot].mean()), 4),
                    "few_shot_acc": round(float(acc[few_shot].mean()), 4),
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


def apply_id_only_scorer_runtime_defaults(config):
    config._config["trainer"]["type"] = "V2IDOnlyScorerTrainer"
    config._config.pop("ood_data_loader", None)

    allowed_trainer_args = {
        "epochs",
        "save_period",
        "verbosity",
        "monitor",
        "tensorboard",
        "early_stop",
        "loss_coefficient",
        "alpha",
    }
    trainer_args = config["trainer"]["args"]
    config._config["trainer"]["args"] = {
        key: value for key, value in trainer_args.items() if key in allowed_trainer_args
    }
    write_json(config.config, config.save_dir / "config.json")


def main(config):
    apply_id_only_scorer_runtime_defaults(config)

    data_loader = config.init_obj("data_loader", module_dataloader)
    valid_data_loader = data_loader.split_validation()
    model = config.init_obj("arch", module_arch)

    loss_class = getattr(module_loss, config["loss"]["type"])
    if hasattr(loss_class, "require_num_experts") and loss_class.require_num_experts:
        criterion = config.init_obj(
            "loss",
            module_loss,
            cls_num_list=data_loader.cls_num_list,
            num_experts=config["arch"]["args"]["num_experts"],
        )
    else:
        criterion = config.init_obj("loss", module_loss, cls_num_list=data_loader.cls_num_list)

    metrics = [getattr(module_metric, metric) for metric in config["metrics"]]
    optimizer = config.init_obj("optimizer", torch.optim, model.parameters())
    lr_scheduler = learning_rate_scheduler(optimizer, config)

    trainer = V2IDOnlyScorerTrainer(
        model=model,
        criterion=criterion,
        metric_ftns=metrics,
        optimizer=optimizer,
        config=config,
        data_loader=data_loader,
        valid_data_loader=valid_data_loader,
        lr_scheduler=lr_scheduler,
        **config["trainer"]["args"],
    )
    trainer.train()
    return trainer.get_metrics()


if __name__ == "__main__":
    args = argparse.ArgumentParser(
        description="V2-compatible ID-only frozen scorer training"
    )
    args.add_argument("-c", "--config", default=None, type=str, help="config file path")
    args.add_argument("-r", "--resume", default=None, type=str, help="checkpoint path")
    args.add_argument("-d", "--device", default=None, type=str, help="GPU indices")
    args.add_argument("-id", "--run_id", default=None, type=str, help="run id")

    CustomArgs = collections.namedtuple("CustomArgs", "flags type target")
    options = [
        CustomArgs(["--lr", "--learning_rate"], type=float, target="optimizer;args;lr"),
        CustomArgs(["--bs", "--batch_size"], type=int, target="data_loader;args;batch_size"),
        CustomArgs(["--num_workers"], type=int, target="data_loader;args;num_workers"),
        CustomArgs(["--n_gpu"], type=int, target="n_gpu"),
        CustomArgs(["--name"], type=str, target="name"),
        CustomArgs(["--epochs"], type=int, target="trainer;args;epochs"),
        CustomArgs(["--step1"], type=int, target="lr_scheduler;args;step1"),
        CustomArgs(["--step2"], type=int, target="lr_scheduler;args;step2"),
        CustomArgs(["--warmup"], type=int, target="lr_scheduler;args;warmup_epoch"),
        CustomArgs(["--gamma"], type=float, target="lr_scheduler;args;gamma"),
        CustomArgs(["--save_period"], type=int, target="trainer;args;save_period"),
        CustomArgs(["--alpha"], type=float, target="trainer;args;alpha"),
        CustomArgs(["--reduce_dimension"], type=int, target="arch;args;reduce_dimension"),
        CustomArgs(["--layer2_dimension"], type=int, target="arch;args;layer2_output_dim"),
        CustomArgs(["--layer3_dimension"], type=int, target="arch;args;layer3_output_dim"),
        CustomArgs(["--layer4_dimension"], type=int, target="arch;args;layer4_output_dim"),
        CustomArgs(["--num_experts"], type=int, target="arch;args;num_experts"),
        CustomArgs(["--seed"], type=int, target="seed"),
        CustomArgs(
            ["--resume_reset_monitor_best"],
            type=str2bool,
            target="resume_reset_monitor_best",
        ),
        CustomArgs(["--T"], type=float, target="loss;args;T"),
    ]
    config = ConfigParser.from_args(args, options)
    set_seed(int(config.config.get("seed", 123)))
    print("CUDA Available: ", torch.cuda.is_available())
    main(config)
