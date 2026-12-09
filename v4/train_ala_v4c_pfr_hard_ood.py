#!/usr/bin/env python3
"""Standalone entry point for V4-C-PFR hard OOD mining."""

import collections
import os
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = ROOT / "darl_framework"
# DDPM-main also contains a top-level regular ``model`` package.  Remove ROOT
# while importing the framework namespace so ``model.loss`` cannot resolve to
# the unrelated package when this file is imported with ``python -m``.
for _entry in list(sys.path):
    try:
        _resolved = Path(_entry or os.getcwd()).resolve()
    except (OSError, RuntimeError):
        continue
    if _resolved == ROOT:
        sys.path.remove(_entry)
if str(FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK_ROOT))
os.chdir(FRAMEWORK_ROOT)

import torch  # noqa: E402

import model.loss as module_loss  # noqa: E402
import model.models as module_arch  # noqa: E402
import utils.data_loader as module_dataloader  # noqa: E402
import utils.metrics as module_metric  # noqa: E402
from train_ddpm_pseudo_ood_filter_tail_safe_v2 import (  # noqa: E402
    build_ood_loader,
    learning_rate_scheduler,
    set_seed,
    str2bool,
)
from train_ddpm_pseudo_ood_filter_tail_safe_v2_ala_comp import (  # noqa: E402
    build_optimizer,
)
from utils import write_json  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from v4.train_ala_v4_ablation import (  # noqa: E402
    V4ConfigParser,
    apply_v4_ablation_runtime_defaults,
    build_v4_parser_and_options,
)
from v4.trainer_ala_v4c_pfr_hard_ood import (  # noqa: E402
    ALAV4CPFRHardOODTrainer,
)


def apply_v4c_pfr_hard_ood_runtime_defaults(config):
    """Freeze the V4-C-PFR baseline and add hard OOD mining settings."""

    requested_ablation_label = config["trainer"]["args"].get("ablation_label")
    requested_ood_loss_reduction = config["trainer"]["args"].get("ood_loss_reduction")
    apply_v4_ablation_runtime_defaults(config)
    trainer_args = config["trainer"]["args"]
    trainer_args["ood_loss_reduction"] = requested_ood_loss_reduction or "raw_batch_mean"

    # Exact V4-C baseline contract.
    trainer_args["tail_expert_selection"] = "auto"
    trainer_args["tail_expert_select_epoch"] = 40
    trainer_args["tail_expert_grad_groups"] = "few"
    trainer_args["tail_expert_grad_start_epoch"] = 40
    trainer_args["tail_expert_grad_ramp_end_epoch"] = 80
    trainer_args["fusion_grad_scope"] = "tail_head"
    trainer_args["fusion_grad_ratio"] = 0.05
    trainer_args["fusion_variant"] = "v4"
    trainer_args["selected_compensation_variant"] = "v1"
    trainer_args["ablation_label"] = (
        "v4-c-pfr-hard-ood"
        if requested_ablation_label is None
        else str(requested_ablation_label)
    )

    trainer_args.setdefault("enable_prototype_repulsion", True)
    trainer_args.setdefault("prototype_target_groups", "many_medium")
    trainer_args.setdefault("prototype_momentum", 0.9)
    trainer_args.setdefault("prototype_radius_quantile", 0.9)
    trainer_args.setdefault("prototype_distance_margin", 0.15)
    trainer_args.setdefault("prototype_loss_weight_max", 0.01)
    trainer_args.setdefault("prototype_anchor_ratio", 0.1)
    trainer_args.setdefault("prototype_loss_start_epoch", 40)
    trainer_args.setdefault("prototype_loss_ramp_end_epoch", 80)
    trainer_args.setdefault("prototype_hard_mining", True)
    trainer_args.setdefault("prototype_hard_topk_ratio", 0.25)
    trainer_args.setdefault("prototype_hard_min_count", 16)
    trainer_args.setdefault("pfr_ood_keep_mode", "all")
    trainer_args.setdefault("pfr_use_tail_safe_weights", False)

    config._config["trainer"]["type"] = "ALAV4CPFRHardOODTrainer"
    write_json(config.config, config.save_dir / "config.json")


def main(config):
    apply_v4c_pfr_hard_ood_runtime_defaults(config)
    data_loader = config.init_obj("data_loader", module_dataloader)
    valid_data_loader = (
        None
        if config["trainer"]["args"].get("skip_validation", False)
        else data_loader.split_validation()
    )
    ood_data_loader = build_ood_loader(config)
    config._config["arch"]["args"]["cls_num_list"] = [
        int(value) for value in data_loader.cls_num_list
    ]
    write_json(config.config, config.save_dir / "config.json")
    model = config.init_obj("arch", module_arch)

    loss_class = getattr(module_loss, config["loss"]["type"])
    loss_kwargs = {"cls_num_list": data_loader.cls_num_list}
    if hasattr(loss_class, "require_num_experts") and loss_class.require_num_experts:
        loss_kwargs["num_experts"] = config["arch"]["args"]["num_experts"]
    criterion = config.init_obj("loss", module_loss, **loss_kwargs)
    metrics = [
        getattr(module_metric, metric_name) for metric_name in config["metrics"]
    ]
    optimizer = build_optimizer(config, model)
    lr_scheduler = learning_rate_scheduler(optimizer, config)
    trainer = ALAV4CPFRHardOODTrainer(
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


def build_v4c_pfr_hard_ood_parser_and_options():
    parser, options = build_v4_parser_and_options()
    CustomArgs = collections.namedtuple("CustomArgs", "flags type target")
    options.extend(
        [
            CustomArgs(
                ["--enable_prototype_repulsion"],
                str2bool,
                "trainer;args;enable_prototype_repulsion",
            ),
            CustomArgs(
                ["--prototype_target_groups"],
                str,
                "trainer;args;prototype_target_groups",
            ),
            CustomArgs(
                ["--prototype_momentum"],
                float,
                "trainer;args;prototype_momentum",
            ),
            CustomArgs(
                ["--prototype_radius_quantile"],
                float,
                "trainer;args;prototype_radius_quantile",
            ),
            CustomArgs(
                ["--prototype_distance_margin"],
                float,
                "trainer;args;prototype_distance_margin",
            ),
            CustomArgs(
                ["--prototype_loss_weight_max"],
                float,
                "trainer;args;prototype_loss_weight_max",
            ),
            CustomArgs(
                ["--prototype_anchor_ratio"],
                float,
                "trainer;args;prototype_anchor_ratio",
            ),
            CustomArgs(
                ["--prototype_loss_start_epoch"],
                int,
                "trainer;args;prototype_loss_start_epoch",
            ),
            CustomArgs(
                ["--prototype_loss_ramp_end_epoch"],
                int,
                "trainer;args;prototype_loss_ramp_end_epoch",
            ),
            CustomArgs(
                ["--prototype_hard_mining"],
                str2bool,
                "trainer;args;prototype_hard_mining",
            ),
            CustomArgs(
                ["--prototype_hard_topk_ratio"],
                float,
                "trainer;args;prototype_hard_topk_ratio",
            ),
            CustomArgs(
                ["--prototype_hard_min_count"],
                int,
                "trainer;args;prototype_hard_min_count",
            ),
            CustomArgs(
                ["--pfr_ood_keep_mode"],
                str,
                "trainer;args;pfr_ood_keep_mode",
            ),
            CustomArgs(
                ["--pfr_use_tail_safe_weights"],
                str2bool,
                "trainer;args;pfr_use_tail_safe_weights",
            ),
            CustomArgs(
                ["--ood_loss_reduction"],
                str,
                "trainer;args;ood_loss_reduction",
            ),
            CustomArgs(
                ["--target_kept_ratio_few"],
                float,
                "trainer;args;target_kept_ratio_few",
            ),
            CustomArgs(
                ["--tail_safe_few_weight"],
                float,
                "trainer;args;tail_safe_few_weight",
            ),
            CustomArgs(
                ["--energy_gap_margin"],
                float,
                "trainer;args;energy_gap_margin",
            ),
            CustomArgs(
                ["--lambda_ood_energy"],
                float,
                "trainer;args;lambda_ood_energy",
            ),
            CustomArgs(
                ["--lambda_rank"],
                float,
                "trainer;args;lambda_rank",
            ),
        ]
    )
    return parser, options


if __name__ == "__main__":
    parser, options = build_v4c_pfr_hard_ood_parser_and_options()
    config = V4ConfigParser.from_args(parser, options)
    set_seed(int(config.config.get("seed", 123)))
    print("CUDA Available: ", torch.cuda.is_available())
    main(config)
