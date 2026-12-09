#!/usr/bin/env python3
"""Standalone entry point for adaptive-ratio V4-C-PFR experiments."""

import collections

from train_ala_v4c_pfr_hard_ood import (  # noqa: E402
    V4ConfigParser,
    apply_v4c_pfr_hard_ood_runtime_defaults,
    build_ood_loader,
    build_optimizer,
    build_v4c_pfr_hard_ood_parser_and_options,
    learning_rate_scheduler,
    module_arch,
    module_dataloader,
    module_loss,
    module_metric,
    set_seed,
    torch,
    write_json,
)

from v4.trainer_ala_v4c_pfr_adaptive_ood import (  # noqa: E402
    ALAV4CPFRAdaptiveOODTrainer,
)


def apply_v4c_pfr_adaptive_ood_runtime_defaults(config):
    """Apply the fixed HardOOD contract plus independent adaptive settings."""

    requested_ablation_label = config["trainer"]["args"].get("ablation_label")
    apply_v4c_pfr_hard_ood_runtime_defaults(config)
    trainer_args = config["trainer"]["args"]

    trainer_args["ablation_label"] = (
        "v4-c-pfr-adaptive-ood"
        if requested_ablation_label is None
        else str(requested_ablation_label)
    )
    trainer_args.setdefault("prototype_ood_selection_mode", "loss_mass")
    trainer_args.setdefault("prototype_adaptive_loss_mass", 0.8)
    trainer_args.setdefault("prototype_adaptive_min_ratio", 0.1)
    trainer_args.setdefault("prototype_adaptive_max_ratio", 0.6)
    trainer_args["prototype_hard_mining"] = (
        str(trainer_args["prototype_ood_selection_mode"]).lower() != "all"
    )

    config._config["trainer"]["type"] = "ALAV4CPFRAdaptiveOODTrainer"
    write_json(config.config, config.save_dir / "config.json")


def main(config):
    apply_v4c_pfr_adaptive_ood_runtime_defaults(config)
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
    trainer = ALAV4CPFRAdaptiveOODTrainer(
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


def build_v4c_pfr_adaptive_ood_parser_and_options():
    parser, options = build_v4c_pfr_hard_ood_parser_and_options()
    CustomArgs = collections.namedtuple("CustomArgs", "flags type target")
    options.extend(
        [
            CustomArgs(
                ["--prototype_ood_selection_mode"],
                str,
                "trainer;args;prototype_ood_selection_mode",
            ),
            CustomArgs(
                ["--prototype_adaptive_loss_mass"],
                float,
                "trainer;args;prototype_adaptive_loss_mass",
            ),
            CustomArgs(
                ["--prototype_adaptive_min_ratio"],
                float,
                "trainer;args;prototype_adaptive_min_ratio",
            ),
            CustomArgs(
                ["--prototype_adaptive_max_ratio"],
                float,
                "trainer;args;prototype_adaptive_max_ratio",
            ),
        ]
    )
    return parser, options


if __name__ == "__main__":
    parser, options = build_v4c_pfr_adaptive_ood_parser_and_options()
    config = V4ConfigParser.from_args(parser, options)
    set_seed(int(config.config.get("seed", 123)))
    print("CUDA Available: ", torch.cuda.is_available())
    main(config)
