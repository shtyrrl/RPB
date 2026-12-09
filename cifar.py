"""Run one stage of the RPB paper experiments on CIFAR-LT."""
import argparse
import json

from workflow import DATA, DDPM_PY, FRAMEWORK, GEN, ROOT, SPLITS, WORK
from workflow import new_run, path_arg, preset, run, train_scorer, write_config


def evaluate(args, checkpoint, data_dir):
    import pandas as pd

    opposite = "CIFAR100" if args.dataset == "cifar10" else "CIFAR10"
    datasets = {
        "SVHN": ("SVHN", DATA / "OOD/SVHN", ""),
        "Texture": ("DTD", DATA / "OOD", ""),
        "TinyImageNet": ("TinyImageNet", DATA / "OOD/TinyImageNet", ""),
        "Places365": ("iNaturalist2018", DATA / "OOD/places365", SPLITS / "places365_val_list.txt"),
        "LSUNCrop": ("LSUNCrop", DATA / "OOD/LSUNCrop", ""),
        "LSUNResize": ("LSUNResize", DATA / "OOD/LSUNResize", ""),
        opposite: (opposite, DATA / opposite.replace("CIFAR", "CIFAR-"), ""),
    }
    cfg = json.loads((checkpoint.parent / "config.json").read_text())
    if cfg["dataset"] != args.dataset:
        raise ValueError(f"{checkpoint} belongs to {cfg['dataset']}")
    cfg["data_loader"]["args"]["data_dir"] = str(data_dir)
    dest = WORK / "test" / args.dataset / checkpoint.parent.name / checkpoint.stem
    cfg_file = write_config(dest / "evaluation_config.json", cfg)
    rows = {}
    for name, (loader, path, file_list) in datasets.items():
        run(ROOT / "v4/test_ood_energy_v4.py", "-r", checkpoint, "-c", cfg_file,
            "-id", name, "--ood_detector", "energy", "--energy_temperature", 1.0,
            "--ood_data", loader, "--ood_data_dir", path, "--train_txt_dir", file_list,
            "--test_txt_dir", file_list, env={"RPB_TEST_ROOT": str(dest)})
        rows[name] = pd.read_excel(dest / ("test_" + name) / "log.xlsx").iloc[-1]
    ood = ["AUROC", "AUPR-OUT", "AUPR-IN", "FPR95TPR"]
    table = pd.DataFrame(rows).T[ood].astype(float)
    table.loc["LSUN"] = (table.loc["LSUNCrop"] + table.loc["LSUNResize"]) / 2
    table.loc["mean_6"] = table.loc[["SVHN", "Texture", "TinyImageNet", "Places365", "LSUN", opposite]].mean()
    table.to_csv(dest / "ood.csv", index_label="dataset")
    id_keys = ["id_accuracy", "id_many_shot_acc", "id_medium_shot_acc", "id_few_shot_acc"]
    write_config(dest / "summary.json", {
        "checkpoint": str(checkpoint), "ID_pct": rows["SVHN"][id_keys].astype(float).to_dict(),
        "mean_6_pct": table.loc["mean_6"].to_dict(),
    })
    print(table.round(2), "\n", dest / "summary.json")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["ddpm", "generate", "scorer", "filter", "train", "test"])
    p.add_argument("dataset", choices=["cifar10", "cifar100"])
    p.add_argument("--ddpm-checkpoint", type=path_arg, help="EMA checkpoint for generate")
    p.add_argument("--scorer-checkpoint", type=path_arg, help="ID-only scorer for filter")
    p.add_argument("--raw-dir", type=path_arg, help="existing raw auxiliary pool for filter")
    p.add_argument("--aux-dir", type=path_arg, help="prepared auxiliary pool for train")
    p.add_argument("--checkpoint", type=path_arg, help="detector checkpoint for test")
    args = p.parse_args()
    c10 = args.dataset == "cifar10"
    if not c10 and args.stage in ("scorer", "filter"):
        p.error("The CIFAR-100-LT paper run uses the raw auxiliary pool. Continue with train.")
    ds = args.dataset
    n = 10 if c10 else 100
    data = DATA / f"CIFAR-{n}"
    ddpm = WORK / "ddpm" / ds
    step = 100000 if c10 else 500000
    raw = WORK / "aux" / ds / "raw"
    prepared = WORK / "aux" / ds / "filtered" if c10 else raw
    scorer = WORK / "scorers/cifar10/ir100/train_id_only/model_best.pth"
    train_dir = WORK / "models/RPB" / ds / "ir100/train_paper"

    if args.stage == "ddpm":
        new_run(ddpm)
        run(GEN / "oclt/main.py", "--train", "--cfg", "--conditional", "--transfer_x0",
            "--transfer_mode=t2h", "--data_type", ds + "lt", "--num_class", n,
            "--imb_factor", 0.01, "--total_steps", 200000 if c10 else 500001,
            "--save_step", 100000, "--data_root", data, "--logdir", ddpm, python=DDPM_PY)
    elif args.stage == "generate":
        ckpt = args.ddpm_checkpoint or ddpm / f"ckpt_{step}.pt"
        new_run(raw)
        run(GEN / "export_cifar.py", "--ckpt_path", ckpt, "--out_root", raw,
            "--num_class", n, "--num_images", 50000, "--val_ratio", 0.1,
            "--batch_size", 128, "--seed", 123, "--sample_method", "cfg", "--omega", 1.5,
            "--device", "cuda:0", python=DDPM_PY)
    elif args.stage in ("scorer", "filter"):
        cfg = preset("cifar10_scorer")
        cfg["data_loader"]["args"]["data_dir"] = str(data)
        if args.stage == "scorer":
            train_scorer(cfg, ds, "id_only")
        else:
            new_run(prepared)
            cfg_file = write_config(WORK / "configs/cifar10_filter.json", cfg)
            run(GEN / "filter_cifar.py", "--darl_config", cfg_file, "--darl_ckpt",
                args.scorer_checkpoint or scorer, "--input_root", args.raw_dir or raw,
                "--out_root", prepared, "--proto_radius_quantile", 0.95, "--tail_radius_slack", 0.02)
    elif args.stage == "train":
        aux = args.aux_dir or prepared
        cfg = preset(ds)
        cfg["data_loader"]["args"]["data_dir"] = str(data)
        cfg["ood_data_loader"]["args"].update(data_dir=str(aux),
            train_dir=str(aux / "ddpm_aux_ood_train.pt"), val_dir=str(aux / "ddpm_aux_ood_val.pt"))
        new_run(train_dir)
        path = write_config(WORK / "configs" / (ds + ".json"), cfg)
        run(ROOT / "v4/train_ala_v4c_pfr_adaptive_ood.py", "-c", path, "-id", "paper",
            env={"V4_OUT_ROOT": str(WORK / "models")})
    else:
        evaluate(args, args.checkpoint or train_dir / "model_best.pth", data)


if __name__ == "__main__":
    main()
