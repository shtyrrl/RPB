#!/usr/bin/env python3
"""Standalone entry point for the isolated ALA V4 ablations."""

import collections
import os
import sys
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
FRAMEWORK_ROOT = ROOT / "darl_framework"
# Import the framework before adding DDPM-main itself.  DDPM-main also has a
# top-level ``model`` package, while darl_framework/model is a namespace
# package; adding ROOT first would resolve the wrong package.
if str(FRAMEWORK_ROOT) not in sys.path:
    sys.path.insert(0, str(FRAMEWORK_ROOT))
os.chdir(FRAMEWORK_ROOT)

import torch  # noqa: E402

import model.loss as module_loss  # noqa: E402
import model.models as module_arch  # noqa: E402
import utils.data_loader as module_dataloader  # noqa: E402
import utils.metrics as module_metric  # noqa: E402
import parse_config as parse_config_module  # noqa: E402
from parse_config import ConfigParser  # noqa: E402
from train_ddpm_pseudo_ood_filter_tail_safe_v2 import (  # noqa: E402
    build_ood_loader,
    learning_rate_scheduler,
    set_seed,
    str2bool,
)
from train_ddpm_pseudo_ood_filter_tail_safe_v2_ala_comp import (  # noqa: E402
    apply_ala_comp_runtime_defaults,
    build_optimizer,
    build_parser_and_options,
)
from utils import write_json  # noqa: E402
from utils.logger import setup_logging  # noqa: E402

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from v4.trainer_ala_v4_ablation import (  # noqa: E402
    ALAV4TailGradientAblationTrainer,
)


class V4ConfigParser(ConfigParser):
    """ConfigParser variant whose complete output tree lives under v4/out."""

    def __init__(
        self,
        config,
        resume=None,
        modification=None,
        load_crt=None,
        run_id=None,
        train=True,
    ):
        self._config = parse_config_module._update_config(config, modification)
        self.resume = resume
        self.load_crt = load_crt
        if run_id is None:
            run_id = datetime.now().strftime(r"%m%d_%H%M%S")
        if train:
            run_id = "train_" + run_id
        if self.config["dataset"] == "imagenet":
            imbalance_ratio = 256
        elif self.config["dataset"] == "inature":
            imbalance_ratio = 1000
        else:
            imbalance_ratio = int(
                1 / self.config["data_loader"]["args"]["imb_factor"]
            )
        exp_name = Path(self.config["name"])
        dataset_name = Path(self.config["dataset"])
        self.whole_name = "{}_{}_{}".format(
            self.config["name"],
            self.config["dataset"],
            "ir" + str(imbalance_ratio),
        )
        out_root = Path(os.environ.get("V4_OUT_ROOT", ROOT / "v4" / "out"))
        if train:
            self._save_dir = (
                out_root
                / exp_name
                / dataset_name
                / ("ir" + str(imbalance_ratio))
                / run_id
            )
        else:
            self._save_dir = resume.parent / "test" / run_id
        self._log_dir = self._save_dir
        self.save_dir.mkdir(parents=True, exist_ok=True)
        write_json(self.config, self.save_dir / "config.json")
        setup_logging(self.log_dir)
        import logging

        self.log_levels = {
            0: logging.WARNING,
            1: logging.INFO,
            2: logging.DEBUG,
        }


def apply_v4_ablation_runtime_defaults(config):
    """Apply original infrastructure defaults without losing ablation CLI values."""

    trainer_args = config["trainer"]["args"]
    requested_ratio = trainer_args.get("fusion_grad_ratio")
    requested_scope = str(
        trainer_args.get("fusion_grad_scope", "tail_head")
    ).lower()
    if requested_scope not in {"tail_head", "tail_layer3"}:
        raise ValueError("fusion_grad_scope must be tail_head or tail_layer3")

    trainer_args.setdefault("selected_compensation_variant", "v1")
    # The original constructor validates tail_layer3 as V5.  This is only an
    # internal compatibility mapping; output names and labels remain V4-E.
    trainer_args["fusion_variant"] = (
        "v5" if requested_scope == "tail_layer3" else "v4"
    )
    apply_ala_comp_runtime_defaults(config)
    trainer_args = config["trainer"]["args"]
    trainer_args["fusion_grad_scope"] = requested_scope
    trainer_args["fusion_grad_ratio"] = (
        0.1 if requested_ratio is None else float(requested_ratio)
    )
    trainer_args.setdefault("tail_expert_selection", "fixed")
    trainer_args.setdefault("tail_expert_select_epoch", 40)
    trainer_args.setdefault("tail_expert_grad_groups", "all")
    trainer_args.setdefault("tail_expert_medium_weight", 0.25)
    trainer_args.setdefault("tail_expert_grad_start_epoch", 40)
    trainer_args.setdefault("tail_expert_grad_ramp_end_epoch", 80)
    trainer_args.setdefault("ablation_label", "v4-a")
    config._config["trainer"]["type"] = "ALAV4TailGradientAblationTrainer"
    write_json(config.config, config.save_dir / "config.json")


def main(config):
    apply_v4_ablation_runtime_defaults(config)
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
    trainer = ALAV4TailGradientAblationTrainer(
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


def build_v4_parser_and_options():
    parser, options = build_parser_and_options()
    CustomArgs = collections.namedtuple("CustomArgs", "flags type target")
    options.extend(
        [
            CustomArgs(
                ["--tail_expert_selection"],
                str,
                "trainer;args;tail_expert_selection",
            ),
            CustomArgs(
                ["--tail_expert_select_epoch"],
                int,
                "trainer;args;tail_expert_select_epoch",
            ),
            CustomArgs(
                ["--tail_expert_grad_groups"],
                str,
                "trainer;args;tail_expert_grad_groups",
            ),
            CustomArgs(
                ["--tail_expert_medium_weight"],
                float,
                "trainer;args;tail_expert_medium_weight",
            ),
            CustomArgs(
                ["--tail_expert_grad_start_epoch"],
                int,
                "trainer;args;tail_expert_grad_start_epoch",
            ),
            CustomArgs(
                ["--tail_expert_grad_ramp_end_epoch"],
                int,
                "trainer;args;tail_expert_grad_ramp_end_epoch",
            ),
            CustomArgs(
                ["--fusion_grad_ratio"],
                float,
                "trainer;args;fusion_grad_ratio",
            ),
            CustomArgs(
                ["--v4_scope"], str, "trainer;args;fusion_grad_scope"
            ),
            CustomArgs(
                ["--ablation_label"], str, "trainer;args;ablation_label"
            ),
        ]
    )
    return parser, options


if __name__ == "__main__":
    parser, options = build_v4_parser_and_options()
    config = V4ConfigParser.from_args(parser, options)
    set_seed(int(config.config.get("seed", 123)))
    print("CUDA Available: ", torch.cuda.is_available())
    main(config)
