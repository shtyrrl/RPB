"""Generate an ImageNet-LT auxiliary pool, train RPB, or evaluate a frozen checkpoint."""
import argparse
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import random
import sys

from workflow import DATA, DDPM_PY, GEN, ROOT, SPLITS, WORK
from workflow import new_run, path_arg, preset, run, train_scorer, write_config

ID = DATA / "ImageNet_LT"
DEV = SPLITS / "validation_development.txt"
HOLDOUT = SPLITS / "validation_holdout.txt"
FULL = ID / "ImageNet_LT_train.txt"
SUBSET = SPLITS / "ImageNet_LT_train_10k_seed123.txt"
SHA_10K = "703bf6f4155a0911a26873b359bd2f1f3169434058cfcda453213ec59657846f"
OOD_SETS = {
    "DTD": ("DTD/images", 5640), "SVHN": ("SVHN", 26032), "Places365": ("places365", 36500),
    "LSUN-Crop": ("LSUNCrop", 10000), "LSUN-Resize": ("LSUNResize", 10000),
    "iNaturalist2018": ("iNaturalist2018", 24426), "ImageNet-O": ("ImageNet-O", 2000),
}


def checked_subset():
    if hashlib.sha256(SUBSET.read_bytes()).hexdigest() != SHA_10K:
        raise ValueError(f"Unexpected 10k training split: {SUBSET}")
    return SUBSET


def auxiliary(args):
    src = GEN / "imagenet"
    project = WORK / "ddpm" / ("imagenet_" + args.source)
    tag = "imagenetlt_" + args.source
    cfg = preset("imagenet_ddpm_" + args.source)
    cfg.update(project_root=str(project), oclt_root=str(GEN / "oclt"), data_root=str(ID),
               train_list=str(checked_subset() if args.source == "10k" else FULL))
    path = write_config(project / "config.json", cfg)
    if args.stage == "ddpm":
        run(src / "train_imagenetlt_ddpm.py", "--config", path, "--run-id", tag, python=DDPM_PY)
    else:
        ckpt = args.ddpm_checkpoint or project / "checkpoints" / tag / f"ckpt_{cfg['total_steps']:06d}.pt"
        out = project / "outputs" / ("DDPM_AUX_OOD_IMAGENETLT_TENSOR_" + tag)
        run(src / "export_imagenetlt_aux_ood_chunked.py", "--config", path, "--checkpoint", ckpt,
            "--run-id", tag, python=DDPM_PY)
        run(src / "build_preview.py", "--output-root", out, python=DDPM_PY)
        run(src / "verify_imagenetlt_aux_ood.py", "--output-root", out, python=DDPM_PY)
        run(src / "check_rpb_split.py", out)


def train(api, args, tag, epochs, train_dir):
    torch = api.torch
    if torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Select one BF16-capable GPU with CUDA_VISIBLE_DEVICES.")
    new_run(train_dir)
    manifest = args.aux_manifest or (WORK / "ddpm" / ("imagenet_" + args.source) /
        "outputs" / ("DDPM_AUX_OOD_IMAGENETLT_TENSOR_imagenetlt_" + args.source) / "manifest.json")
    if not manifest.is_file():
        raise FileNotFoundError(manifest)
    source_config = json.loads(manifest.read_text()).get("config", {})
    source_list = Path(source_config.get("train_list", "")).name
    if source_list in (FULL.name, SUBSET.name):
        expected = SUBSET.name if args.source == "10k" else FULL.name
        if source_list != expected:
            raise ValueError(f"--source {args.source} conflicts with the auxiliary manifest ({source_list})")
    is_subset = args.protocol == "10k"
    cfg = preset("imagenet_" + args.protocol)
    train_list = checked_subset() if is_subset else FULL
    counts = Counter(int(line.rsplit(maxsplit=1)[1]) for line in train_list.read_text().splitlines())
    if len(counts) != 1000 or sum(counts.values()) != (10000 if is_subset else 115846):
        raise ValueError(f"Unexpected class counts in {train_list}")
    cfg["arch"]["args"]["cls_num_list"] = [counts[c] for c in range(1000)]
    cfg["data_loader"]["args"].update(data_dir=str(ID), train_txt=str(train_list),
                                      val_txt=str(DEV), test_txt=str(HOLDOUT))
    cfg["ood_data_loader"]["args"].update(data_dir=str(manifest.parent), train_dir=str(manifest),
                                           val_dir=str(manifest))
    cfg["trainer"]["args"].update(epochs=epochs, save_period=100 if is_subset else epochs // 5)
    cfg["lr_scheduler"]["args"]["T_max"] = epochs
    if not is_subset:
        initial = args.initial_checkpoint or WORK / "scorers/imagenet/ir256/train_id_only/checkpoint-epoch180.pth"
        if not initial.is_file():
            raise FileNotFoundError(initial)
        cfg["initial_checkpoint"] = str(initial)
    api.set_seed(cfg["seed"])
    random.seed(cfg["seed"])
    os.environ["V4_OUT_ROOT"] = str(WORK / "models")
    config = api.V4ConfigParser(cfg, run_id=tag)
    # Preserve the order of model and loader construction in the two source runs.
    if not is_subset:
        loader = config.init_obj("data_loader", api.module_dataloader)
    model = config.init_obj("arch", api.module_arch)
    if is_subset:
        loader = config.init_obj("data_loader", api.module_dataloader)
    else:
        ckpt = torch.load(initial, map_location="cpu", weights_only=False)
        if ckpt["epoch"] != 180:
            raise ValueError("Full-data training expects the epoch-180 ID-only model")
        state = {k.removeprefix("module."): v for k, v in ckpt["state_dict"].items()}
        missing, extra = model.load_state_dict(state, strict=False)
        if extra or any(".shot_fusion." not in k for k in missing):
            raise ValueError(f"Backbone mismatch: {missing}, {extra}")
        del ckpt, state
    forward = model.forward

    def forward_bf16(images):
        if not model.training:
            return forward(images)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = forward(images)
        return {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in out.items()}

    model.forward = forward_bf16
    aux = api.build_ood_loader(config)
    assert len(aux.dataset) == len(aux.dataset.indices.unique()) == 45000
    assert cfg["arch"]["args"]["cls_num_list"] == loader.cls_num_list
    loss_cls = getattr(api.module_loss, cfg["loss"]["type"])
    loss_args = {"cls_num_list": loader.cls_num_list}
    if getattr(loss_cls, "require_num_experts", False):
        loss_args["num_experts"] = cfg["arch"]["args"]["num_experts"]
    optimizer = api.build_optimizer(config, model)
    trainer = api.ALAV4CPFRAdaptiveOODTrainer(
        model=model, criterion=config.init_obj("loss", api.module_loss, **loss_args),
        metric_ftns=[getattr(api.module_metric, n) for n in cfg["metrics"]],
        optimizer=optimizer, config=config, data_loader=loader, ood_data_loader=aux,
        valid_data_loader=loader.split_validation(), lr_scheduler=api.learning_rate_scheduler(optimizer, config),
        **cfg["trainer"]["args"],
    )
    assert trainer.train_loader_bal.dataset.targets == loader.dataset.targets
    trainer.train()


def evaluate(api, args, checkpoint):
    import numpy as np
    from sklearn.metrics import average_precision_score, roc_auc_score
    from torchvision.datasets import SVHN
    from utils.data_loader.ood_data_loader import RecursiveImageOODDataset
    from utils.shot_groups import class_group_masks

    torch = api.torch
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = json.loads((checkpoint.parent / "config.json").read_text())
    ckpt = torch.load(checkpoint, map_location="cpu", weights_only=False)
    model = api.module_arch.ResNet50(**cfg["arch"]["args"])
    model.load_state_dict(ckpt["state_dict"])
    epoch = ckpt["epoch"]
    del ckpt
    model.to(device).eval()
    id_args = dict(cfg["data_loader"]["args"], data_dir=str(ID), val_txt=str(HOLDOUT),
                   training=False, shuffle=False)
    ids = api.module_dataloader.ImageNetLTDataLoader(**id_args)
    energies, predictions, labels = [], [], []
    with torch.inference_mode():
        for images, targets in ids:
            out = model(images.to(device))
            energies.extend((-torch.logsumexp(out["output_energy"], 1)).cpu().tolist())
            predictions.extend(out["output_comp"].argmax(1).cpu().tolist())
            labels.extend(targets.tolist())
    assert len(labels) == 10000
    id_energy = np.asarray(energies)
    cutoff = np.sort(id_energy)[math.ceil(.95 * len(labels)) - 1]
    labels = np.asarray(labels)
    correct = np.asarray(predictions) == labels
    report = {"checkpoint": str(checkpoint), "epoch": epoch, "ID_count": len(labels),
              "ID_Top1": 100 * correct.mean(), "OOD_pct": {}}
    groups = class_group_masks(cfg["arch"]["args"]["cls_num_list"])
    for name, mask in zip(("Many", "Medium", "Few"), groups):
        report[name + "_Top1"] = 100 * correct[mask[labels]].mean()
    for name in args.ood:
        folder, count = OOD_SETS[name]
        if name == "SVHN":
            from torchvision import transforms
            tf = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(224),
                transforms.ToTensor(), transforms.Normalize([.485,.456,.406], [.229,.224,.225])])
            ds = SVHN(str(DATA / "OOD" / folder), split="test", transform=tf)
        else:
            ds = RecursiveImageOODDataset(str(DATA / "OOD" / folder))
        if len(ds) != count:
            raise ValueError(f"{name} has {len(ds)} images, expected {count}")
        loader = torch.utils.data.DataLoader(ds, batch_size=32, shuffle=False, num_workers=4)
        scores = []
        with torch.inference_mode():
            for batch in loader:
                images = batch[0] if isinstance(batch, (tuple, list)) else batch
                out = model(images.to(device))
                scores.extend((-torch.logsumexp(out["output_energy"], 1)).cpu().tolist())
        y = np.r_[np.zeros(len(id_energy)), np.ones(len(scores))]
        both = np.r_[id_energy, scores]
        report["OOD_pct"][name] = dict(count=count, AUROC=100*roc_auc_score(y, both),
            AUPR_OUT_AP=100*average_precision_score(y, both),
            FPR95_OOD_accepted_at_95pct_ID_acceptance=100*(np.asarray(scores) <= cutoff).mean())
    dest = WORK / "test/imagenet" / checkpoint.parent.name / checkpoint.stem
    path = write_config(dest / ("_".join(args.ood) + ".json"), report)
    print(json.dumps(report, indent=2), path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=["ddpm", "generate", "scorer", "train", "test"])
    p.add_argument("--source", choices=["full", "10k"], default="full", help="training split for the DDPM")
    p.add_argument("--protocol", choices=["10k", "full"], default="10k", help="ID split for the detector")
    p.add_argument("--epochs", type=int, help="10k: 400 (default); full: 10, 50, 100")
    p.add_argument("--ddpm-checkpoint", type=path_arg)
    p.add_argument("--initial-checkpoint", type=path_arg, help="epoch-180 scorer for full-data training")
    p.add_argument("--aux-manifest", type=path_arg)
    p.add_argument("--checkpoint", type=path_arg, help="detector checkpoint for test")
    p.add_argument("--ood", nargs="+", choices=OOD_SETS, default=["DTD"])
    args = p.parse_args()
    if args.stage in ("ddpm", "generate"):
        auxiliary(args)
    elif args.stage == "scorer":
        cfg = preset("imagenet_scorer")
        cfg["data_loader"]["args"].update(data_dir=str(ID), train_txt=str(FULL),
            val_txt=str(ID / "ImageNet_LT_val.txt"), test_txt=str(ID / "ImageNet_LT_test.txt"))
        train_scorer(cfg, "imagenet", "id_only")
    else:
        epochs = args.epochs or (400 if args.protocol == "10k" else 10)
        if epochs not in ((400,) if args.protocol == "10k" else (10,50,100)):
            p.error("Unsupported epoch budget for the selected detector protocol.")
        if args.initial_checkpoint and args.protocol == "10k":
            p.error("The 10k detector starts from scratch.")
        tag = f"{args.protocol}_{epochs}ep_aux_{args.source}"
        train_dir = WORK / "models/RPB/imagenet/ir256" / ("train_" + tag)
        sys.path.insert(0, str(ROOT / "v4"))
        import train_ala_v4c_pfr_adaptive_ood as api
        api.torch.set_num_threads(2)
        if args.stage == "train":
            train(api, args, tag, epochs, train_dir)
        else:
            evaluate(api, args, args.checkpoint or train_dir / f"checkpoint-epoch{epochs}.pth")


if __name__ == "__main__":
    main()
