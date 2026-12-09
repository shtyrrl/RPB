# -*- coding: UTF-8 -*-
import argparse
import collections
import torch
import numpy as np

import utils.data_loader as module_dataloader
import model.loss as module_loss
import utils.metrics as module_metric
import model.models as module_arch
from model.trainer.trainer_ddpm_pseudo_ood_filter_tail_safe_v2 import (
    DDPMPseudoOODFilterTailSafeV2Trainer,
)
from parse_config import ConfigParser
from utils import write_json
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


def build_ood_loader(config):
    if "ood_data_loader" not in config.config:
        raise KeyError(
            "Missing 'ood_data_loader' in config. "
            "Please point it to the DDPM pseudo OOD dataset."
        )

    image_size = (224, 224) if config["dataset"] == "imagenet" else (32, 32)
    return config.init_obj(
        "ood_data_loader",
        module_dataloader,
        allow_override=True,
        split="train",
        image_size=image_size,
    )


def apply_tail_safe_v2_runtime_defaults(config):
    """
    Keep old config files usable while making this entry point run the
    tail-safe near-OOD V2 recipe by default.
    """
    trainer_args = config["trainer"]["args"]
    config._config["trainer"]["type"] = "DDPMPseudoOODFilterTailSafeV2Trainer"

    use_tail_safe_defaults = str2bool(trainer_args.get("use_tail_safe_defaults", True))
    if not use_tail_safe_defaults:
        write_json(config.config, config.save_dir / "config.json")
        return

    trainer_args["ood_loss_type"] = "dual_energy_rank"
    trainer_args["ood_filter_type"] = "shot_percentile_target_ratio"
    trainer_args.setdefault("disable_aux_ood_filter", False)
    trainer_args.setdefault("ood_weight_mode", "gaussian_msp")
    trainer_args["ood_weight_normalize"] = False
    trainer_args.setdefault("ood_warmup_start_epoch", 20)
    trainer_args.setdefault("ood_warmup_end_epoch", 60)
    trainer_args.setdefault("ood_loss_weight_min", 0.0)

    trainer_args.setdefault("ood_loss_reduction", "raw_batch_mean")
    trainer_args.setdefault("energy_margin_mode", "ema_id_percentile")
    trainer_args.setdefault("energy_id_percentile", 90.0)
    trainer_args.setdefault("energy_margin_ema", 0.90)
    trainer_args.setdefault("energy_gap_margin", 1.0)
    trainer_args.setdefault("rank_margin", 1.0)
    trainer_args.setdefault("rank_temperature", 1.0)
    trainer_args.setdefault("lambda_id_energy", 0.25)
    trainer_args.setdefault("lambda_ood_energy", 1.0)
    trainer_args.setdefault("lambda_rank", 0.50)

    trainer_args.setdefault("target_kept_ratio_many", 0.35)
    trainer_args.setdefault("target_kept_ratio_medium", 0.30)
    trainer_args.setdefault("target_kept_ratio_few", 0.20)
    trainer_args.setdefault("min_kept_ratio_many", 0.10)
    trainer_args.setdefault("min_kept_ratio_medium", 0.08)
    trainer_args.setdefault("min_kept_ratio_few", 0.03)
    trainer_args.setdefault("max_kept_ratio_many", 0.50)
    trainer_args.setdefault("max_kept_ratio_medium", 0.40)
    trainer_args.setdefault("max_kept_ratio_few", 0.25)

    trainer_args.setdefault("tail_safe_tail_prob_high", 0.5)
    trainer_args.setdefault("tail_safe_many_weight", 1.0)
    trainer_args.setdefault("tail_safe_medium_weight", 0.7)
    trainer_args.setdefault("tail_safe_few_weight", 0.25)
    trainer_args.setdefault("tail_safe_tail_prob_weight", 0.5)
    trainer_args.setdefault("use_tail_prototype_filter", True)
    trainer_args.setdefault("prototype_filter_start_epoch", trainer_args["ood_warmup_start_epoch"])
    trainer_args.setdefault("prototype_momentum", 0.90)
    trainer_args.setdefault("tail_radius_quantile", 0.95)
    trainer_args.setdefault("tail_radius_slack", 0.02)
    trainer_args.setdefault("tail_proto_band_width", 0.08)
    trainer_args.setdefault("tail_proto_weight", 0.75)

    write_json(config.config, config.save_dir / "config.json")


def main(config):
    apply_tail_safe_v2_runtime_defaults(config)

    data_loader = config.init_obj("data_loader", module_dataloader)
    valid_data_loader = data_loader.split_validation()
    ood_data_loader = build_ood_loader(config)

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
    metrics = [getattr(module_metric, met) for met in config["metrics"]]

    optimizer = config.init_obj("optimizer", torch.optim, model.parameters())
    lr_scheduler = learning_rate_scheduler(optimizer, config)

    trainer = DDPMPseudoOODFilterTailSafeV2Trainer(
        model=model,
        criterion=criterion,
        metric_ftns=metrics,
        optimizer=optimizer,
        config=config,
        data_loader=data_loader,
        ood_data_loader=ood_data_loader,
        valid_data_loader=valid_data_loader,
        lr_scheduler=lr_scheduler,
        **config["trainer"]["args"],
    )

    trainer.train()
    return trainer.get_metrics()


if __name__ == "__main__":
    args = argparse.ArgumentParser(
        description="DARL training with tail-safe near-OOD DDPM filtering V2"
    )
    args.add_argument("-c", "--config", default=None, type=str, help="config file path (default: None)")
    args.add_argument("-r", "--resume", default=None, type=str, help="path to latest checkpoint (default: None)")
    args.add_argument(
        "-d",
        "--device",
        default=None,
        type=str,
        help="indices of GPUs to enable (default: all)",
    )
    args.add_argument(
        "-id",
        "--run_id",
        default=None,
        type=str,
        help="run_id, use this to make experimental folder deterministic (default: None)",
    )

    CustomArgs = collections.namedtuple("CustomArgs", "flags type target")
    options = [
        CustomArgs(["--lr", "--learning_rate"], type=float, target="optimizer;args;lr"),
        CustomArgs(["--bs", "--batch_size"], type=int, target="data_loader;args;batch_size"),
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
        CustomArgs(["--use_tail_safe_defaults"], type=str2bool, target="trainer;args;use_tail_safe_defaults"),
        CustomArgs(["--ood_loss_weight"], type=float, target="trainer;args;ood_loss_weight"),
        CustomArgs(["--ood_loss_type"], type=str, target="trainer;args;ood_loss_type"),
        CustomArgs(["--ood_temperature"], type=float, target="trainer;args;ood_temperature"),
        CustomArgs(["--ood_margin"], type=float, target="trainer;args;ood_margin"),
        CustomArgs(["--ood_filter_type"], type=str, target="trainer;args;ood_filter_type"),
        CustomArgs(["--disable_aux_ood_filter"], type=str2bool, target="trainer;args;disable_aux_ood_filter"),
        CustomArgs(["--use_aux_ood_filter"], type=str2bool, target="trainer;args;use_aux_ood_filter"),
        CustomArgs(["--ood_msp_low"], type=float, target="trainer;args;ood_msp_low"),
        CustomArgs(["--ood_msp_high"], type=float, target="trainer;args;ood_msp_high"),
        CustomArgs(["--ood_min_kept"], type=int, target="trainer;args;ood_min_kept"),
        CustomArgs(
            ["--ood_filter_detach_score"],
            type=str2bool,
            target="trainer;args;ood_filter_detach_score",
        ),
        CustomArgs(["--ood_weight_mode"], type=str, target="trainer;args;ood_weight_mode"),
        CustomArgs(["--ood_weight_center"], type=float, target="trainer;args;ood_weight_center"),
        CustomArgs(["--ood_weight_sigma"], type=float, target="trainer;args;ood_weight_sigma"),
        CustomArgs(["--ood_weight_min"], type=float, target="trainer;args;ood_weight_min"),
        CustomArgs(
            ["--ood_weight_normalize"],
            type=str2bool,
            target="trainer;args;ood_weight_normalize",
        ),
        CustomArgs(["--ood_warmup_start_epoch"], type=int, target="trainer;args;ood_warmup_start_epoch"),
        CustomArgs(["--ood_warmup_end_epoch"], type=int, target="trainer;args;ood_warmup_end_epoch"),
        CustomArgs(["--ood_loss_weight_min"], type=float, target="trainer;args;ood_loss_weight_min"),
        CustomArgs(["--ood_percentile_low"], type=float, target="trainer;args;ood_percentile_low"),
        CustomArgs(["--ood_percentile_high"], type=float, target="trainer;args;ood_percentile_high"),
        CustomArgs(["--energy_id_margin"], type=float, target="trainer;args;energy_id_margin"),
        CustomArgs(["--energy_id_margin_weight"], type=float, target="trainer;args;energy_id_margin_weight"),
        CustomArgs(["--difficulty_easy_msp"], type=float, target="trainer;args;difficulty_easy_msp"),
        CustomArgs(["--difficulty_near_msp"], type=float, target="trainer;args;difficulty_near_msp"),
        CustomArgs(["--difficulty_easy_weight"], type=float, target="trainer;args;difficulty_easy_weight"),
        CustomArgs(
            ["--difficulty_boundary_weight"],
            type=float,
            target="trainer;args;difficulty_boundary_weight",
        ),
        CustomArgs(["--difficulty_near_weight"], type=float, target="trainer;args;difficulty_near_weight"),
        CustomArgs(["--expert_ood_loss_weight"], type=float, target="trainer;args;expert_ood_loss_weight"),
        CustomArgs(["--expert_ood_loss_type"], type=str, target="trainer;args;expert_ood_loss_type"),
        CustomArgs(["--tail_safe_msp_low"], type=float, target="trainer;args;tail_safe_msp_low"),
        CustomArgs(["--tail_safe_many_msp_high"], type=float, target="trainer;args;tail_safe_many_msp_high"),
        CustomArgs(["--tail_safe_medium_msp_high"], type=float, target="trainer;args;tail_safe_medium_msp_high"),
        CustomArgs(["--tail_safe_few_msp_high"], type=float, target="trainer;args;tail_safe_few_msp_high"),
        CustomArgs(["--tail_safe_tail_prob_high"], type=float, target="trainer;args;tail_safe_tail_prob_high"),
        CustomArgs(["--tail_safe_many_weight"], type=float, target="trainer;args;tail_safe_many_weight"),
        CustomArgs(["--tail_safe_medium_weight"], type=float, target="trainer;args;tail_safe_medium_weight"),
        CustomArgs(["--tail_safe_few_weight"], type=float, target="trainer;args;tail_safe_few_weight"),
        CustomArgs(["--tail_safe_tail_prob_weight"], type=float, target="trainer;args;tail_safe_tail_prob_weight"),
        CustomArgs(["--ood_loss_reduction"], type=str, target="trainer;args;ood_loss_reduction"),
        CustomArgs(["--energy_margin_mode"], type=str, target="trainer;args;energy_margin_mode"),
        CustomArgs(["--energy_id_percentile"], type=float, target="trainer;args;energy_id_percentile"),
        CustomArgs(["--energy_margin_ema"], type=float, target="trainer;args;energy_margin_ema"),
        CustomArgs(["--energy_gap_margin"], type=float, target="trainer;args;energy_gap_margin"),
        CustomArgs(["--rank_margin"], type=float, target="trainer;args;rank_margin"),
        CustomArgs(["--rank_temperature"], type=float, target="trainer;args;rank_temperature"),
        CustomArgs(["--lambda_id_energy"], type=float, target="trainer;args;lambda_id_energy"),
        CustomArgs(["--lambda_ood_energy"], type=float, target="trainer;args;lambda_ood_energy"),
        CustomArgs(["--lambda_rank"], type=float, target="trainer;args;lambda_rank"),
        CustomArgs(["--target_kept_ratio_many"], type=float, target="trainer;args;target_kept_ratio_many"),
        CustomArgs(["--target_kept_ratio_medium"], type=float, target="trainer;args;target_kept_ratio_medium"),
        CustomArgs(["--target_kept_ratio_few"], type=float, target="trainer;args;target_kept_ratio_few"),
        CustomArgs(["--min_kept_ratio_many"], type=float, target="trainer;args;min_kept_ratio_many"),
        CustomArgs(["--min_kept_ratio_medium"], type=float, target="trainer;args;min_kept_ratio_medium"),
        CustomArgs(["--min_kept_ratio_few"], type=float, target="trainer;args;min_kept_ratio_few"),
        CustomArgs(["--max_kept_ratio_many"], type=float, target="trainer;args;max_kept_ratio_many"),
        CustomArgs(["--max_kept_ratio_medium"], type=float, target="trainer;args;max_kept_ratio_medium"),
        CustomArgs(["--max_kept_ratio_few"], type=float, target="trainer;args;max_kept_ratio_few"),
        CustomArgs(["--use_tail_prototype_filter"], type=str2bool, target="trainer;args;use_tail_prototype_filter"),
        CustomArgs(["--prototype_filter_start_epoch"], type=int, target="trainer;args;prototype_filter_start_epoch"),
        CustomArgs(["--prototype_momentum"], type=float, target="trainer;args;prototype_momentum"),
        CustomArgs(["--tail_radius_quantile"], type=float, target="trainer;args;tail_radius_quantile"),
        CustomArgs(["--tail_radius_slack"], type=float, target="trainer;args;tail_radius_slack"),
        CustomArgs(["--tail_proto_band_width"], type=float, target="trainer;args;tail_proto_band_width"),
        CustomArgs(["--tail_proto_weight"], type=float, target="trainer;args;tail_proto_weight"),
        CustomArgs(["--ood_batch_size"], type=int, target="ood_data_loader;args;batch_size"),
        CustomArgs(["--ood_data"], type=str, target="ood_data_loader;args;ood_data"),
        CustomArgs(["--ood_data_dir"], type=str, target="ood_data_loader;args;data_dir"),
        CustomArgs(["--train_txt_dir"], type=str, target="ood_data_loader;args;train_dir"),
        CustomArgs(["--test_txt_dir"], type=str, target="ood_data_loader;args;val_dir"),
    ]
    config = ConfigParser.from_args(args, options)
    set_seed(int(config.config.get("seed", 123)))
    print("CUDA Available: ", torch.cuda.is_available())
    main(config)
