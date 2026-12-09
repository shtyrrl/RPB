# -*- coding: UTF-8 -*-
import argparse
import collections

import torch

import model.loss as module_loss
import model.models as module_arch
import utils.data_loader as module_dataloader
import utils.metrics as module_metric
from model.trainer.trainer_ddpm_pseudo_ood_filter_tail_safe_v2_ala_comp import (
    DDPMPseudoOODFilterTailSafeV2ALACompTrainer,
)
from parse_config import ConfigParser
from train_ddpm_pseudo_ood_filter_tail_safe_v2 import (
    apply_tail_safe_v2_runtime_defaults,
    build_ood_loader,
    learning_rate_scheduler,
    set_seed,
    str2bool,
)
from utils import write_json


def apply_ala_comp_runtime_defaults(config):
    apply_tail_safe_v2_runtime_defaults(config)
    trainer_args = config["trainer"]["args"]
    arch_args = config["arch"]["args"]

    config._config["trainer"]["type"] = (
        "DDPMPseudoOODFilterTailSafeV2ALACompTrainer"
    )
    trainer_args["disable_aux_ood_filter"] = True
    trainer_args["use_aux_ood_filter"] = False
    trainer_args["ood_weight_mode"] = "none"
    trainer_args["ood_weight_normalize"] = False
    trainer_args["ood_loss_reduction"] = "raw_batch_mean"

    variant = str(trainer_args.get("fusion_variant", "v1")).lower()
    if variant not in {"v1", "v2", "v3", "v4", "v5"}:
        raise ValueError(f"Unsupported fusion_variant: {variant}")
    trainer_args["fusion_variant"] = variant
    arch_args["tail_fusion_enabled"] = True

    if variant == "v1":
        arch_args["tail_fusion_use_bias"] = False
        arch_args["tail_fusion_use_temperature"] = False
        trainer_args["fusion_grad_scope"] = "none"
        trainer_args["fusion_grad_ratio"] = 0.0
    elif variant == "v2":
        arch_args["tail_fusion_use_bias"] = True
        arch_args["tail_fusion_use_temperature"] = False
        trainer_args["fusion_grad_scope"] = "none"
        trainer_args["fusion_grad_ratio"] = 0.0
    elif variant == "v3":
        arch_args["tail_fusion_use_bias"] = True
        arch_args["tail_fusion_use_temperature"] = True
        trainer_args["fusion_grad_scope"] = "none"
        trainer_args["fusion_grad_ratio"] = 0.0
    else:
        selected = str(
            trainer_args.get("selected_compensation_variant", "")
        ).lower()
        if selected not in {"v1", "v2", "v3"}:
            raise ValueError(
                f"{variant.upper()} requires selected_compensation_variant=v1|v2|v3"
            )
        arch_args["tail_fusion_use_bias"] = selected in {"v2", "v3"}
        arch_args["tail_fusion_use_temperature"] = selected == "v3"
        if variant == "v4":
            trainer_args["fusion_grad_scope"] = "tail_head"
            trainer_args["fusion_grad_ratio"] = 0.1
        else:
            trainer_args["fusion_grad_scope"] = "tail_layer3"
            trainer_args["fusion_grad_ratio"] = 0.3

    arch_args.setdefault("fusion_bias_max", 2.0)
    arch_args.setdefault("fusion_temperature_min", 0.7)
    arch_args.setdefault("fusion_temperature_max", 1.5)
    trainer_args.setdefault("fusion_loss_weight", 0.1)
    trainer_args.setdefault("fusion_start_epoch", 40)
    trainer_args.setdefault("fusion_ramp_end_epoch", 80)
    trainer_args.setdefault("fusion_anchor_weight", 1e-3)
    trainer_args.setdefault("fusion_bias_reg_weight", 1e-4)
    trainer_args.setdefault("fusion_temperature_reg_weight", 1e-4)
    trainer_args.setdefault("tail_expert_index", 1)
    trainer_args.setdefault("fusion_lr_multiplier", 0.1)
    write_json(config.config, config.save_dir / "config.json")


def build_optimizer(config, model):
    base_params = []
    fusion_params = []
    for name, parameter in model.named_parameters():
        if "shot_fusion" in name:
            fusion_params.append(parameter)
        else:
            base_params.append(parameter)
    if not fusion_params:
        raise RuntimeError("No shot_fusion parameters found in enabled ALA model")

    optimizer_lr = float(config["optimizer"]["args"]["lr"])
    lr_multiplier = float(
        config["trainer"]["args"].get("fusion_lr_multiplier", 0.1)
    )
    parameter_groups = [
        {"params": base_params},
        {
            "params": fusion_params,
            "lr": optimizer_lr * lr_multiplier,
            "weight_decay": 0.0,
            "name": "shot_fusion",
        },
    ]
    return config.init_obj("optimizer", torch.optim, parameter_groups)


def main(config):
    apply_ala_comp_runtime_defaults(config)
    data_loader = config.init_obj("data_loader", module_dataloader)
    valid_data_loader = (
        None
        if config["trainer"]["args"].get("skip_validation", False)
        else data_loader.split_validation()
    )
    ood_data_loader = build_ood_loader(config)

    # Persist class counts so checkpoints can reconstruct the fusion buffer
    # during standalone test.py/test_ood_energy.py evaluation.
    config._config["arch"]["args"]["cls_num_list"] = [
        int(value) for value in data_loader.cls_num_list
    ]
    write_json(config.config, config.save_dir / "config.json")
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
        criterion = config.init_obj(
            "loss", module_loss, cls_num_list=data_loader.cls_num_list
        )
    metrics = [getattr(module_metric, metric) for metric in config["metrics"]]
    optimizer = build_optimizer(config, model)
    lr_scheduler = learning_rate_scheduler(optimizer, config)

    trainer = DDPMPseudoOODFilterTailSafeV2ALACompTrainer(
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


def build_parser_and_options():
    parser = argparse.ArgumentParser(
        description="ALA V1-V5 tail expert compensation with unfiltered, unweighted OOD"
    )
    parser.add_argument("-c", "--config", default=None, type=str)
    parser.add_argument("-r", "--resume", default=None, type=str)
    parser.add_argument("-d", "--device", default=None, type=str)
    parser.add_argument("-id", "--run_id", default=None, type=str)

    CustomArgs = collections.namedtuple("CustomArgs", "flags type target")
    options = [
        CustomArgs(["--name"], str, "name"),
        CustomArgs(["--lr", "--learning_rate"], float, "optimizer;args;lr"),
        CustomArgs(["--bs", "--batch_size"], int, "data_loader;args;batch_size"),
        CustomArgs(["--epochs"], int, "trainer;args;epochs"),
        CustomArgs(["--len_epoch"], int, "trainer;args;len_epoch"),
        CustomArgs(["--save_period"], int, "trainer;args;save_period"),
        CustomArgs(["--num_workers"], int, "data_loader;args;num_workers"),
        CustomArgs(
            ["--skip_validation"], str2bool, "trainer;args;skip_validation"
        ),
        CustomArgs(["--seed"], int, "seed"),
        CustomArgs(["--T"], float, "loss;args;T"),
        CustomArgs(["--ood_loss_weight"], float, "trainer;args;ood_loss_weight"),
        CustomArgs(["--ood_weight_mode"], str, "trainer;args;ood_weight_mode"),
        CustomArgs(
            ["--ood_warmup_start_epoch"],
            int,
            "trainer;args;ood_warmup_start_epoch",
        ),
        CustomArgs(
            ["--ood_warmup_end_epoch"],
            int,
            "trainer;args;ood_warmup_end_epoch",
        ),
        CustomArgs(["--ood_batch_size"], int, "ood_data_loader;args;batch_size"),
        CustomArgs(["--ood_data"], str, "ood_data_loader;args;ood_data"),
        CustomArgs(["--ood_data_dir"], str, "ood_data_loader;args;data_dir"),
        CustomArgs(["--train_txt_dir"], str, "ood_data_loader;args;train_dir"),
        CustomArgs(["--test_txt_dir"], str, "ood_data_loader;args;val_dir"),
        CustomArgs(["--fusion_variant"], str, "trainer;args;fusion_variant"),
        CustomArgs(
            ["--selected_compensation_variant"],
            str,
            "trainer;args;selected_compensation_variant",
        ),
        CustomArgs(
            ["--fusion_loss_weight"], float, "trainer;args;fusion_loss_weight"
        ),
        CustomArgs(
            ["--fusion_start_epoch"], int, "trainer;args;fusion_start_epoch"
        ),
        CustomArgs(
            ["--fusion_ramp_end_epoch"], int, "trainer;args;fusion_ramp_end_epoch"
        ),
        CustomArgs(
            ["--fusion_anchor_weight"],
            float,
            "trainer;args;fusion_anchor_weight",
        ),
        CustomArgs(
            ["--fusion_bias_reg_weight"],
            float,
            "trainer;args;fusion_bias_reg_weight",
        ),
        CustomArgs(
            ["--fusion_temperature_reg_weight"],
            float,
            "trainer;args;fusion_temperature_reg_weight",
        ),
        CustomArgs(
            ["--tail_expert_index"], int, "trainer;args;tail_expert_index"
        ),
        CustomArgs(
            ["--fusion_lr_multiplier"],
            float,
            "trainer;args;fusion_lr_multiplier",
        ),
        CustomArgs(["--fusion_bias_max"], float, "arch;args;fusion_bias_max"),
        CustomArgs(
            ["--fusion_temperature_min"],
            float,
            "arch;args;fusion_temperature_min",
        ),
        CustomArgs(
            ["--fusion_temperature_max"],
            float,
            "arch;args;fusion_temperature_max",
        ),
        CustomArgs(
            ["--resume_reset_monitor_best"],
            str2bool,
            "resume_reset_monitor_best",
        ),
    ]
    return parser, options


if __name__ == "__main__":
    parser, options = build_parser_and_options()
    config = ConfigParser.from_args(parser, options)
    set_seed(int(config.config.get("seed", 123)))
    print("CUDA Available: ", torch.cuda.is_available())
    main(config)
