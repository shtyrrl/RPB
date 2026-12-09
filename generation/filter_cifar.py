import argparse
import copy
import json
import sys
from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


CIFAR_MEAN = [0.5070751592371323, 0.48654887331495095, 0.4409178433670343]
CIFAR_STD = [0.2673342858792401, 0.2564384629170883, 0.27615047132568404]
PATH_KEYS = {"data_dir", "train_dir", "val_dir", "root", "file_path", "path"}
IMAGE_KEYS = ("img", "images", "data")
LABEL_KEYS = ("label", "labels", "y")
INDEX_KEYS = ("index", "indices")
RESERVED_KEYS = set(IMAGE_KEYS + LABEL_KEYS + INDEX_KEYS + ("meta",))


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Offline-filter an existing DDPMTensor auxiliary OOD dataset by "
            "dropping samples too close to tail-class prototypes in scorer feature space."
        )
    )
    parser.add_argument("--darl_root", type=Path, default=Path(__file__).resolve().parents[1] / "darl_framework")
    parser.add_argument("--darl_config", type=Path, required=True)
    parser.add_argument(
        "--darl_ckpt",
        type=Path,
        default=None,
        help=(
            "Scorer checkpoint file or directory. If omitted, --scorer_root is searched "
            "for a unique model_best.pth."
        ),
    )
    parser.add_argument("--scorer_root", type=Path, default=Path(__file__).resolve().parents[1] / "work" / "scorers")

    parser.add_argument("--input_root", type=Path, default=None)
    parser.add_argument("--out_root", type=Path, default=None)
    parser.add_argument("--input_pt", type=Path, default=None)
    parser.add_argument("--output_pt", type=Path, default=None)

    parser.add_argument("--proto_radius_quantile", type=float, default=0.95)
    parser.add_argument("--tail_radius_slack", type=float, default=0.02)
    parser.add_argument("--id_batch_size", type=int, default=256)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--device", type=str, default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--input_space",
        type=str,
        default="normalized",
        choices=["normalized", "zero_one", "minus_one_one"],
        help=(
            "Space of images stored in the input .pt. normalized means CIFAR-normalized "
            "NCHW tensors and is the default for DDPMTensor training."
        ),
    )
    parser.add_argument(
        "--keep_top_level_extras",
        action="store_true",
        help="Preserve top-level per-sample metadata tensors from the input payload.",
    )
    return parser.parse_args()


def validate_args(args):
    root_mode = args.input_root is not None or args.out_root is not None
    file_mode = args.input_pt is not None or args.output_pt is not None
    if root_mode and file_mode:
        raise ValueError("Use either --input_root/--out_root or --input_pt/--output_pt, not both.")
    if root_mode:
        if args.input_root is None or args.out_root is None:
            raise ValueError("--input_root and --out_root must be provided together.")
        if args.input_root.resolve() == args.out_root.resolve():
            raise ValueError("--out_root must be different from --input_root to avoid overwriting raw OOD data.")
    elif file_mode:
        if args.input_pt is None or args.output_pt is None:
            raise ValueError("--input_pt and --output_pt must be provided together.")
        if args.input_pt.resolve() == args.output_pt.resolve():
            raise ValueError("--output_pt must be different from --input_pt to avoid overwriting raw OOD data.")
    else:
        raise ValueError("Provide --input_root/--out_root or --input_pt/--output_pt.")
    if not 0.0 <= args.proto_radius_quantile <= 1.0:
        raise ValueError("--proto_radius_quantile must be in [0, 1].")


def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def read_json(path):
    with Path(path).open("rt") as handle:
        return json.load(handle, object_hook=OrderedDict)


def resolve_config_paths(config, darl_root):
    def resolve_value(key, value):
        if key not in PATH_KEYS or not isinstance(value, str):
            return value
        if value.startswith(("http://", "https://")):
            return value
        path = Path(value).expanduser()
        if path.is_absolute():
            return str(path)
        return str((darl_root / path).resolve())

    def visit(node):
        if isinstance(node, dict):
            return OrderedDict((key, visit(resolve_value(key, value))) for key, value in node.items())
        if isinstance(node, list):
            return [visit(item) for item in node]
        return node

    return visit(config)


def import_darl_modules(darl_root):
    darl_root = darl_root.resolve()
    if str(darl_root) not in sys.path:
        sys.path.insert(0, str(darl_root))
    import model.models as module_arch
    import utils.data_loader as module_dataloader
    from utils import load_state_dict, rename_parallel_state_dict

    return module_arch, module_dataloader, load_state_dict, rename_parallel_state_dict


def init_from_config(config, name, module, **overrides):
    module_name = config[name]["type"]
    module_args = dict(config[name].get("args", {}))
    module_args.update(overrides)
    return getattr(module, module_name)(**module_args)


def resolve_checkpoint_path(path):
    path = Path(path).expanduser()
    if path.is_file():
        return path
    if not path.is_dir():
        raise FileNotFoundError(f"Checkpoint path does not exist: {path}")

    direct = path / "model_best.pth"
    if direct.is_file():
        return direct

    matches = sorted(path.rglob("model_best.pth"))
    if len(matches) == 1:
        return matches[0]
    if not matches:
        raise FileNotFoundError(f"No model_best.pth found under checkpoint directory: {path}")
    preview = "\n".join(str(item) for item in matches[:20])
    raise RuntimeError(
        "Multiple model_best.pth files found. Pass --darl_ckpt explicitly.\n"
        f"Candidates:\n{preview}"
    )


def strip_module_prefix(state_dict):
    renamed = OrderedDict()
    for key, value in state_dict.items():
        if key.startswith("module."):
            key = key[len("module.") :]
        renamed[key] = value
    return renamed


def load_darl_model(config, module_arch, load_state_dict, rename_parallel_state_dict, ckpt_path, device):
    model = init_from_config(config, "arch", module_arch)
    checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state_dict = checkpoint.get("state_dict", checkpoint)
    state_dict = strip_module_prefix(state_dict)
    rename_parallel_state_dict(state_dict)
    load_state_dict(model, state_dict)
    model.to(device)
    model.eval()
    return model, checkpoint


def build_id_loader(config, module_dataloader, batch_size, num_workers):
    return init_from_config(
        config,
        "data_loader",
        module_dataloader,
        batch_size=batch_size,
        shuffle=False,
        balanced=False,
        double_out=False,
        num_workers=num_workers,
    )


def extract_primary_view(data):
    if isinstance(data, (list, tuple)):
        return data[0]
    return data


def extract_features(output):
    if not isinstance(output, dict) or "feat" not in output:
        return None
    feat = output["feat"]
    if isinstance(feat, (list, tuple)):
        if len(feat) == 0:
            return None
        feat = feat[-1]
    if not torch.is_tensor(feat):
        return None
    if feat.ndim > 2:
        feat = feat.flatten(start_dim=1)
    return feat


def build_class_groups(cls_num_list, device):
    cls_num = np.array(cls_num_list)
    sorted_counts = np.sort(cls_num)[::-1]
    many_thresh = sorted_counts[len(cls_num) // 3]
    medium_thresh = sorted_counts[2 * len(cls_num) // 3]

    group = np.zeros_like(cls_num, dtype=np.int64)
    group[cls_num > many_thresh] = 0
    group[(cls_num <= many_thresh) & (cls_num >= medium_thresh)] = 1
    group[cls_num < medium_thresh] = 2
    return torch.tensor(group, dtype=torch.long, device=device)


def collect_tail_geometry(model, loader, device, radius_quantile):
    num_classes = int(loader.num_classes)
    class_group = build_class_groups(loader.cls_num_list, device)
    feature_sum = None
    counts = torch.zeros(num_classes, dtype=torch.long, device=device)

    print("[tail-filter] ID pass 1/2: collecting class prototypes")
    with torch.no_grad():
        for data, target in tqdm(loader, desc="ID prototype pass"):
            data = extract_primary_view(data).to(device)
            target = target.to(device)
            output = model(data)
            feat = extract_features(output)
            if feat is None:
                raise RuntimeError("DARL scorer output does not contain 'feat'; set returns_feat=true.")
            feat = F.normalize(feat.detach().float(), dim=1)

            if feature_sum is None:
                feature_sum = torch.zeros(num_classes, feat.shape[1], dtype=torch.float, device=device)
            feature_sum.index_add_(0, target, feat)
            counts.index_add_(0, target, torch.ones_like(target, dtype=torch.long))

    if feature_sum is None:
        raise RuntimeError("No ID features were collected.")

    prototypes = feature_sum / counts.clamp_min(1).float().unsqueeze(1)
    prototypes = F.normalize(prototypes, dim=1)

    distances_by_class = {class_idx: [] for class_idx in range(num_classes)}
    print("[tail-filter] ID pass 2/2: collecting prototype radii")
    with torch.no_grad():
        for data, target in tqdm(loader, desc="ID radius pass"):
            data = extract_primary_view(data).to(device)
            target = target.to(device)
            output = model(data)
            feat = extract_features(output)
            if feat is None:
                raise RuntimeError("DARL scorer output does not contain 'feat'.")
            feat = F.normalize(feat.detach().float(), dim=1)

            for class_idx in target.unique():
                class_idx_int = int(class_idx.item())
                class_feat = feat[target == class_idx]
                if class_feat.numel() == 0:
                    continue
                proto = prototypes[class_idx_int].view(1, -1)
                distances = 1.0 - (class_feat * proto).sum(dim=1)
                distances_by_class[class_idx_int].append(distances.detach())

    q = min(max(float(radius_quantile), 0.0), 1.0)
    class_radius = torch.zeros(num_classes, dtype=torch.float, device=device)
    radius_initialized = torch.zeros(num_classes, dtype=torch.bool, device=device)
    for class_idx, chunks in distances_by_class.items():
        if not chunks:
            continue
        distances = torch.cat(chunks, dim=0)
        class_radius[class_idx] = torch.quantile(distances.float(), q)
        radius_initialized[class_idx] = True

    tail_classes = ((class_group == 2) & radius_initialized).nonzero(as_tuple=False).view(-1)
    if tail_classes.numel() == 0:
        raise RuntimeError("No initialized tail classes were found.")

    return {
        "class_group": class_group,
        "class_counts": counts,
        "prototypes": prototypes,
        "class_radius": class_radius,
        "radius_initialized": radius_initialized,
        "tail_classes": tail_classes,
        "tail_prototypes": prototypes[tail_classes],
    }


def prepare_images_for_model(images, input_space, device):
    images = images.float()
    if images.ndim != 4:
        raise ValueError(f"Expected 4D image tensor, got shape {tuple(images.shape)}.")
    if images.shape[1] != 3 and images.shape[-1] == 3:
        images = images.permute(0, 3, 1, 2).contiguous()
    if images.shape[1] != 3:
        raise ValueError(f"Expected NCHW RGB images, got shape {tuple(images.shape)}.")

    images = images.to(device)
    if input_space == "normalized":
        return images

    mean = torch.tensor(CIFAR_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR_STD, device=device).view(1, 3, 1, 1)
    if input_space == "zero_one":
        return (images.clamp(0, 1) - mean) / std
    if input_space == "minus_one_one":
        images_01 = (images.clamp(-1, 1) + 1.0) / 2.0
        return (images_01 - mean) / std
    raise ValueError(f"Unsupported input_space: {input_space}")


def first_present(payload, keys):
    for key in keys:
        if key in payload:
            return key, payload[key]
    return None, None


def unpack_tensor_payload(payload):
    meta = {}
    extra = {}
    if torch.is_tensor(payload):
        images = payload
        labels = torch.full((images.shape[0],), -1, dtype=torch.long)
        indices = torch.arange(images.shape[0], dtype=torch.long)
        return torch.as_tensor(images), labels, indices, meta, extra

    if not isinstance(payload, dict):
        raise TypeError(f"Unsupported Tensor OOD payload type: {type(payload)}")

    image_key, images = first_present(payload, IMAGE_KEYS)
    if images is None:
        raise KeyError("Tensor OOD payload must contain one of: img, images, data.")
    images = torch.as_tensor(images)

    _, labels = first_present(payload, LABEL_KEYS)
    if labels is None:
        labels = torch.full((images.shape[0],), -1, dtype=torch.long)
    else:
        labels = torch.as_tensor(labels).long()

    _, indices = first_present(payload, INDEX_KEYS)
    if indices is None:
        indices = torch.arange(images.shape[0], dtype=torch.long)
    else:
        indices = torch.as_tensor(indices).long()

    meta = copy.deepcopy(payload.get("meta", {}))
    for key, value in payload.items():
        if key in RESERVED_KEYS:
            continue
        extra[key] = value

    if images.ndim != 4:
        raise ValueError(f"Tensor OOD images must be 4D, got shape {tuple(images.shape)}.")
    if images.shape[1] != 3 and images.shape[-1] == 3:
        images = images.permute(0, 3, 1, 2).contiguous()
    if labels.shape[0] != images.shape[0]:
        raise ValueError("Label count must match image count.")
    if indices.shape[0] != images.shape[0]:
        raise ValueError("Index count must match image count.")
    return images.float().contiguous(), labels.contiguous(), indices.contiguous(), meta, extra


def maybe_slice_value(value, ids, total_count):
    if torch.is_tensor(value) and value.ndim > 0 and value.shape[0] == total_count:
        return value[ids].contiguous()
    if isinstance(value, np.ndarray) and value.ndim > 0 and value.shape[0] == total_count:
        return value[ids.cpu().numpy()]
    if isinstance(value, list) and len(value) == total_count:
        id_list = ids.cpu().tolist()
        return [value[i] for i in id_list]
    return copy.deepcopy(value)


def build_output_payload(
    images,
    labels,
    indices,
    meta,
    extra,
    kept_ids,
    total_count,
    nearest_tail_class,
    nearest_tail_distance,
    nearest_tail_radius,
    tail_distance_margin,
    inside_tail_radius,
    args,
    input_pt,
):
    out_meta = copy.deepcopy(meta)
    out_meta.update(
        {
            "filter_mode": "tail_feature_distance_only",
            "filter_input": str(input_pt),
            "proto_radius_quantile": float(args.proto_radius_quantile),
            "tail_radius_slack": float(args.tail_radius_slack),
            "raw_count": int(total_count),
            "kept_count": int(kept_ids.numel()),
            "rejected_count": int(total_count - kept_ids.numel()),
            "kept_ratio": float(kept_ids.numel()) / float(max(total_count, 1)),
            "input_space": args.input_space,
        }
    )

    payload = {
        "img": images[kept_ids].contiguous(),
        "label": labels[kept_ids].contiguous(),
        "index": indices[kept_ids].contiguous(),
        "meta": out_meta,
        "nearest_tail_class": nearest_tail_class[kept_ids].contiguous(),
        "nearest_tail_distance": nearest_tail_distance[kept_ids].contiguous(),
        "nearest_tail_radius": nearest_tail_radius[kept_ids].contiguous(),
        "tail_distance_margin": tail_distance_margin[kept_ids].contiguous(),
        "inside_tail_radius": inside_tail_radius[kept_ids].contiguous(),
        "kept_original_index": indices[kept_ids].contiguous(),
    }

    if args.keep_top_level_extras:
        for key, value in extra.items():
            payload[key] = maybe_slice_value(value, kept_ids, total_count)

    for key, value in list(out_meta.items()):
        out_meta[key] = maybe_slice_value(value, kept_ids, total_count)
    return payload


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp_path)
    tmp_path.replace(path)


def to_jsonable(value):
    if torch.is_tensor(value):
        if value.ndim == 0:
            return value.item()
        return value.detach().cpu().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer, np.floating)):
        return value.item()
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    return value


def atomic_json_dump(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.name + ".tmp")
    with tmp_path.open("wt") as handle:
        json.dump(to_jsonable(payload), handle, indent=2)
    tmp_path.replace(path)


def mean_or_nan(tensor):
    tensor = tensor.detach().float()
    valid = torch.isfinite(tensor)
    if valid.sum().item() == 0:
        return float("nan")
    return float(tensor[valid].mean().item())


def filter_one_pt(input_pt, output_pt, model, geometry, args, device):
    input_pt = Path(input_pt)
    output_pt = Path(output_pt)
    payload = torch.load(input_pt, map_location="cpu", weights_only=False)
    images, labels, indices, meta, extra = unpack_tensor_payload(payload)
    total_count = int(images.shape[0])
    print(f"[tail-filter] filtering {input_pt} samples={total_count}")
    print(
        "[tail-filter] image stats "
        f"min={float(images.min().item()):.4f} max={float(images.max().item()):.4f} "
        f"mean={float(images.mean().item()):.4f} std={float(images.std().item()):.4f}"
    )

    nearest_tail_class = torch.full((total_count,), -1, dtype=torch.long)
    nearest_tail_distance = torch.full((total_count,), float("inf"), dtype=torch.float)
    nearest_tail_radius = torch.full((total_count,), float("nan"), dtype=torch.float)
    tail_distance_margin = torch.full((total_count,), float("nan"), dtype=torch.float)
    inside_tail_radius = torch.zeros(total_count, dtype=torch.bool)

    tail_classes = geometry["tail_classes"].to(device)
    tail_prototypes = geometry["tail_prototypes"].to(device)
    class_radius = geometry["class_radius"].to(device)

    with torch.no_grad():
        for start in tqdm(range(0, total_count, args.batch_size), desc=f"Filter {input_pt.name}"):
            end = min(start + args.batch_size, total_count)
            batch = prepare_images_for_model(images[start:end], args.input_space, device)
            output = model(batch)
            feat = extract_features(output)
            if feat is None:
                raise RuntimeError("DARL scorer output does not contain 'feat'.")
            feat = F.normalize(feat.detach().float(), dim=1)

            distance = 1.0 - torch.matmul(feat, tail_prototypes.t())
            nearest_distance, nearest_idx = distance.min(dim=1)
            nearest_class = tail_classes[nearest_idx]
            radius = class_radius[nearest_class]
            threshold = radius + float(args.tail_radius_slack)
            reject = nearest_distance <= threshold
            margin = nearest_distance - threshold

            nearest_tail_class[start:end] = nearest_class.detach().cpu()
            nearest_tail_distance[start:end] = nearest_distance.detach().cpu()
            nearest_tail_radius[start:end] = radius.detach().cpu()
            tail_distance_margin[start:end] = margin.detach().cpu()
            inside_tail_radius[start:end] = reject.detach().cpu()

    keep_mask = ~inside_tail_radius
    kept_ids = keep_mask.nonzero(as_tuple=False).view(-1)
    output_payload = build_output_payload(
        images=images,
        labels=labels,
        indices=indices,
        meta=meta,
        extra=extra,
        kept_ids=kept_ids,
        total_count=total_count,
        nearest_tail_class=nearest_tail_class,
        nearest_tail_distance=nearest_tail_distance,
        nearest_tail_radius=nearest_tail_radius,
        tail_distance_margin=tail_distance_margin,
        inside_tail_radius=inside_tail_radius,
        args=args,
        input_pt=input_pt,
    )
    atomic_torch_save(output_payload, output_pt)

    rejected_ids = inside_tail_radius.nonzero(as_tuple=False).view(-1)
    summary = {
        "input_pt": str(input_pt),
        "output_pt": str(output_pt),
        "raw_count": total_count,
        "kept_count": int(kept_ids.numel()),
        "rejected_count": int(rejected_ids.numel()),
        "kept_ratio": float(kept_ids.numel()) / float(max(total_count, 1)),
        "proto_radius_quantile": float(args.proto_radius_quantile),
        "tail_radius_slack": float(args.tail_radius_slack),
        "nearest_tail_distance_mean_raw": mean_or_nan(nearest_tail_distance),
        "nearest_tail_distance_mean_kept": mean_or_nan(nearest_tail_distance[kept_ids])
        if kept_ids.numel() > 0
        else float("nan"),
        "nearest_tail_distance_mean_rejected": mean_or_nan(nearest_tail_distance[rejected_ids])
        if rejected_ids.numel() > 0
        else float("nan"),
        "tail_distance_margin_mean_raw": mean_or_nan(tail_distance_margin),
        "tail_distance_margin_mean_kept": mean_or_nan(tail_distance_margin[kept_ids])
        if kept_ids.numel() > 0
        else float("nan"),
        "tail_distance_margin_mean_rejected": mean_or_nan(tail_distance_margin[rejected_ids])
        if rejected_ids.numel() > 0
        else float("nan"),
    }
    print(
        "[tail-filter] saved "
        f"{output_pt} kept={summary['kept_count']}/{summary['raw_count']} "
        f"ratio={summary['kept_ratio']:.4f}"
    )
    return summary


def save_tail_geometry(geometry, args, ckpt_path, out_path):
    payload = {
        "filter_mode": "tail_feature_distance_only",
        "darl_config": str(args.darl_config),
        "darl_ckpt": str(ckpt_path),
        "proto_radius_quantile": float(args.proto_radius_quantile),
        "tail_radius_slack": float(args.tail_radius_slack),
        "class_group": geometry["class_group"].detach().cpu(),
        "class_counts": geometry["class_counts"].detach().cpu(),
        "prototypes": geometry["prototypes"].detach().cpu(),
        "class_radius": geometry["class_radius"].detach().cpu(),
        "radius_initialized": geometry["radius_initialized"].detach().cpu(),
        "tail_classes": geometry["tail_classes"].detach().cpu(),
        "tail_prototypes": geometry["tail_prototypes"].detach().cpu(),
    }
    atomic_torch_save(payload, out_path)


def main():
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    device = torch.device(args.device)

    darl_root = args.darl_root.resolve()
    config = resolve_config_paths(read_json(args.darl_config), darl_root)
    module_arch, module_dataloader, load_state_dict, rename_parallel_state_dict = import_darl_modules(
        darl_root
    )
    ckpt_source = args.darl_ckpt if args.darl_ckpt is not None else args.scorer_root
    ckpt_path = resolve_checkpoint_path(ckpt_source)
    print(f"[tail-filter] scorer_ckpt={ckpt_path}")

    model, _ = load_darl_model(
        config,
        module_arch,
        load_state_dict,
        rename_parallel_state_dict,
        ckpt_path,
        device,
    )
    id_loader = build_id_loader(
        config,
        module_dataloader,
        batch_size=args.id_batch_size,
        num_workers=args.num_workers,
    )
    geometry = collect_tail_geometry(
        model=model,
        loader=id_loader,
        device=device,
        radius_quantile=args.proto_radius_quantile,
    )

    if args.input_root is not None:
        args.out_root.mkdir(parents=True, exist_ok=True)
        geometry_path = args.out_root / "tail_geometry.pt"
        save_tail_geometry(geometry, args, ckpt_path, geometry_path)

        summaries = []
        for split_name in ("train", "val"):
            input_pt = args.input_root / f"ddpm_aux_ood_{split_name}.pt"
            output_pt = args.out_root / f"ddpm_aux_ood_{split_name}.pt"
            summaries.append(
                filter_one_pt(
                    input_pt=input_pt,
                    output_pt=output_pt,
                    model=model,
                    geometry=geometry,
                    args=args,
                    device=device,
                )
            )
        summary = {
            "filter_mode": "tail_feature_distance_only",
            "darl_root": str(darl_root),
            "darl_config": str(args.darl_config),
            "darl_ckpt": str(ckpt_path),
            "input_root": str(args.input_root),
            "out_root": str(args.out_root),
            "tail_geometry": str(geometry_path),
            "proto_radius_quantile": float(args.proto_radius_quantile),
            "tail_radius_slack": float(args.tail_radius_slack),
            "splits": summaries,
        }
        atomic_json_dump(summary, args.out_root / "filter_summary.json")
        print(f"[tail-filter] summary={args.out_root / 'filter_summary.json'}")
    else:
        args.output_pt.parent.mkdir(parents=True, exist_ok=True)
        geometry_path = args.output_pt.with_name(args.output_pt.stem + "_tail_geometry.pt")
        save_tail_geometry(geometry, args, ckpt_path, geometry_path)
        split_summary = filter_one_pt(
            input_pt=args.input_pt,
            output_pt=args.output_pt,
            model=model,
            geometry=geometry,
            args=args,
            device=device,
        )
        summary = {
            "filter_mode": "tail_feature_distance_only",
            "darl_root": str(darl_root),
            "darl_config": str(args.darl_config),
            "darl_ckpt": str(ckpt_path),
            "input_pt": str(args.input_pt),
            "output_pt": str(args.output_pt),
            "tail_geometry": str(geometry_path),
            "proto_radius_quantile": float(args.proto_radius_quantile),
            "tail_radius_slack": float(args.tail_radius_slack),
            "split": split_summary,
        }
        summary_path = args.output_pt.with_name(args.output_pt.stem + "_filter_summary.json")
        atomic_json_dump(summary, summary_path)
        print(f"[tail-filter] summary={summary_path}")


if __name__ == "__main__":
    main()
