import os
import glob
import json
import torch
from PIL import Image
import torchvision
from torchvision import transforms
from torch.utils.data import DataLoader, Dataset, Subset
import pytorch_ood.dataset.img as OODDataset


class iNaturalist(Dataset):
    def __init__(self, root: str, image_dirs: str, transform: transforms.Compose):
        """
        iNaturalist dataset loader

        Args:
            root (str): Data root for inaturalist
            image_dirs (str): txt file containing all the image dirs
            transform (transforms.Compose): Transforms
        """
        self.img_path = []
        self.labels = []
        self.transform = transform
        with open(image_dirs, 'r') as f:
            lines = f.readlines()
            for line in lines:
                path, _ = line.strip().split(' ')
                self.img_path.append(os.path.join(root, path))

    def __len__(self):
        return len(self.img_path)

    def __getitem__(self, index):
        path = self.img_path[index]

        with open(path, 'rb') as f:
            sample = Image.open(f).convert('RGB')
        
        if self.transform is not None:
            sample = self.transform(sample)
        
        ret = {
            "img": sample, 
            "label": 0
        }
        return ret

class ImageNet_ood(Dataset):

    def __init__(self, root, txt="data/LTOOD/data_txt/ImageNet_Extra/imagenet_ood_test_1k_wnid_list_picture.txt"):
        super(ImageNet_ood, self).__init__()

        self.data = []
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        self.transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            normalize,
        ])
        with open(txt) as f:
            for item in f:
                self.data.append(os.path.join(root, item[:-1]))               

        print("ImageNet Contain {} images".format(len(self.data)))

    def __getitem__(self, index):
        
        img = self.data[index]
        with open(img, 'rb') as f:
            img = Image.open(f).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)

        return img, 1000  # -1 is the class

    def __len__(self):
        return len(self.data)


class TensorOODDataset(Dataset):
    def __init__(self, tensor_path):
        if not os.path.isfile(tensor_path):
            raise FileNotFoundError(f"Tensor OOD file does not exist: {tensor_path}")

        payload = torch.load(tensor_path, map_location="cpu", weights_only=False)
        meta = {}
        indices = None
        if torch.is_tensor(payload):
            images = payload
            labels = torch.zeros(images.shape[0], dtype=torch.long)
        elif isinstance(payload, dict):
            images = (
                payload.get("img")
                if "img" in payload
                else payload.get("images", payload.get("data"))
            )
            labels = (
                payload.get("label")
                if "label" in payload
                else payload.get("labels", payload.get("y"))
            )
            indices = payload.get("index", payload.get("indices"))
            meta = payload.get("meta", {})
        else:
            raise TypeError(f"Unsupported tensor OOD payload type: {type(payload)}")

        if images is None:
            raise KeyError("Tensor OOD payload must contain 'img', 'images', or 'data'.")
        images = torch.as_tensor(images)
        if labels is None:
            labels = torch.zeros(images.shape[0], dtype=torch.long)
        else:
            labels = torch.as_tensor(labels)
        if images.ndim != 4:
            raise ValueError(f"Tensor OOD images must be 4D, got shape {tuple(images.shape)}.")
        if images.shape[1] != 3 and images.shape[-1] == 3:
            images = images.permute(0, 3, 1, 2).contiguous()
        if images.shape[1] != 3:
            raise ValueError(f"Tensor OOD images must be NCHW RGB, got shape {tuple(images.shape)}.")
        if labels.shape[0] != images.shape[0]:
            raise ValueError(
                "Tensor OOD label count must match image count: "
                f"{labels.shape[0]} labels vs {images.shape[0]} images."
            )
        if indices is None:
            indices = torch.arange(images.shape[0], dtype=torch.long)
        else:
            indices = torch.as_tensor(indices)
        if indices.shape[0] != images.shape[0]:
            raise ValueError(
                "Tensor OOD index count must match image count: "
                f"{indices.shape[0]} indices vs {images.shape[0]} images."
            )

        self.tensor_path = tensor_path
        self.images = images.float().contiguous()
        self.labels = labels.long().contiguous()
        self.indices = indices.long().contiguous()
        self.meta = meta

    def __len__(self):
        return int(self.images.shape[0])

    def __getitem__(self, index):
        return {
            "img": self.images[index],
            "label": self.labels[index],
            "index": self.indices[index],
        }


class ManifestTensorOODDataset(Dataset):
    """Load a filtered chunk manifest and preserve its train/val split.

    ImageNet-LT DDPM samples are intentionally kept at their native 64x64
    resolution on CPU.  The trainer resizes the assembled batch on GPU, which
    avoids storing roughly 4 GB of redundant 224x224 tensors.
    """

    def __init__(self, manifest_path, split="train"):
        manifest_path = os.path.abspath(os.path.expanduser(manifest_path))
        if os.path.isdir(manifest_path):
            manifest_path = os.path.join(manifest_path, "manifest.json")
        if not os.path.isfile(manifest_path):
            raise FileNotFoundError(f"Tensor OOD manifest does not exist: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as handle:
            manifest = json.load(handle)
        entries = manifest.get("chunks", [])
        if not entries:
            raise ValueError(f"Tensor OOD manifest has no chunks: {manifest_path}")
        want_val = str(split).lower() != "train"
        images, labels, indices = [], [], []
        for entry in entries:
            chunk_path = os.path.join(os.path.dirname(manifest_path), "chunks", os.path.basename(entry["path"]))
            if not os.path.isfile(chunk_path):
                chunk_path = os.path.expanduser(entry["path"])
            payload = torch.load(chunk_path, map_location="cpu", weights_only=False)
            chunk_images = torch.as_tensor(payload["img"])
            chunk_labels = torch.as_tensor(payload.get("label", torch.zeros(len(chunk_images))))
            chunk_indices = torch.as_tensor(payload.get("index", torch.arange(len(chunk_images))))
            chunk_split = torch.as_tensor(payload.get("split", torch.zeros(len(chunk_images)))).bool()
            mask = chunk_split if want_val else ~chunk_split
            images.append(chunk_images[mask])
            labels.append(chunk_labels[mask])
            indices.append(chunk_indices[mask])
        self.images = torch.cat(images).float().contiguous()
        self.labels = torch.cat(labels).long().contiguous()
        self.indices = torch.cat(indices).long().contiguous()
        self.manifest_path = manifest_path
        expected = manifest.get("val_count" if want_val else "train_count")
        if expected is not None and int(expected) != len(self.images):
            raise ValueError(
                f"Manifest split count mismatch: expected {expected}, loaded {len(self.images)}"
            )
        print(
            f"ImageNet manifest tensor OOD: split={split} images={len(self.images)} "
            f"shape={tuple(self.images.shape[1:])}"
        )

    def __len__(self):
        return int(self.images.shape[0])

    def __getitem__(self, index):
        return {
            "img": self.images[index],
            "label": self.labels[index],
            "index": self.indices[index],
        }


class RecursiveImageOODDataset(Dataset):
    """ImageNet-normalized evaluation images collected recursively."""

    EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.webp", "*.JPEG", "*.JPG")

    def __init__(self, root, image_size=(224, 224)):
        root = os.path.abspath(os.path.expanduser(root))
        paths = []
        for extension in self.EXTENSIONS:
            paths.extend(glob.glob(os.path.join(root, "**", extension), recursive=True))
        self.paths = sorted(set(paths))
        if not self.paths:
            raise FileNotFoundError(f"No evaluation images found recursively under: {root}")
        size = int(image_size[0])
        self.transform = transforms.Compose([
            transforms.Resize(256 if size == 224 else size),
            transforms.CenterCrop(size),
            transforms.ToTensor(),
            transforms.Lambda(lambda img: img if img.shape[0] == 3 else img.expand(3, -1, -1)),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        ])
        print(f"Recursive ImageNet OOD: root={root} images={len(self.paths)}")

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        with open(self.paths[index], "rb") as handle:
            image = Image.open(handle).convert("RGB")
        return self.transform(image)


class OoDDataLoader(DataLoader):
    def __init__(
            self, 
            ood_data,
            data_dir, 
            train_dir = "",
            val_dir = "",
            split = "train", 
            image_size = (32, 32), 
            batch_size = 128,
            num_workers = None
        ):

        # NOTE we should mimic the transformation used in the ID dataset
        # NOTE the mean and standard deviation must be the same as the ID dataset
        mean = [0.5070751592371323, 0.48654887331495095, 0.4409178433670343]
        std = [0.2673342858792401, 0.2564384629170883, 0.27615047132568404]
        transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.ToTensor(),
            transforms.Lambda(lambda img: img if img.shape[0] == 3 else img.expand(3, -1, -1)),
            transforms.Normalize(mean, std)
        ])

        # Params for the dataloader
        self.image_dirs = train_dir if split == "train" else val_dir
        self.shuffle = split == "train"

        # Load the dataset
        is_tensor_ood = ood_data in {
            "DDPMTensor", "TensorOOD", "TensorOoD", "Tensor", "ImageNetManifestTensor"
        }
        if is_tensor_ood:
            tensor_path = self.image_dirs
            if not tensor_path:
                filename = "ddpm_aux_ood_train.pt" if split == "train" else "ddpm_aux_ood_val.pt"
                tensor_path = os.path.join(data_dir, filename)
            if ood_data == "ImageNetManifestTensor":
                tensor_path = tensor_path or data_dir
                self.dataset = ManifestTensorOODDataset(tensor_path, split=split)
            else:
                self.dataset = TensorOODDataset(tensor_path)
        elif ood_data == "ImageNetFolder":
            self.dataset = RecursiveImageOODDataset(data_dir, image_size=image_size)
        elif ood_data == "iNaturalist2018":
            self.dataset = iNaturalist(data_dir, self.image_dirs, transform)
        elif ood_data == "Imagenet-Extra":
            # NOTE: ImageNet-Extra has its own transform
            self.dataset = ImageNet_ood(data_dir, txt=self.image_dirs)
        elif ood_data in ("CIFAR10", "CIFAR100"):
            self.dataset = getattr(torchvision.datasets, ood_data)(data_dir, train=False, transform=transform)
        elif ood_data == "places365":
            self.dataset = torchvision.datasets.Places365(data_dir, small=True, split="val", transform=transform)
        elif ood_data == "DTD":
            self.dataset = torchvision.datasets.DTD(data_dir, split="test", transform=transform)
        elif ood_data == "LSUN":
            self.dataset = torchvision.datasets.LSUN(data_dir, classes="test", transform=transform)
        elif ood_data == "SVHN":
            self.dataset = torchvision.datasets.SVHN(data_dir, split="test", transform=transform)
        elif ood_data == "TinyImageNet":
            self.dataset = OODDataset.TinyImageNet(
                root = data_dir,
                subset = "test",
                download = "True",
                transform=transform
            )
        elif ood_data == "LSUNCrop":
            self.dataset = OODDataset.LSUNCrop(
                root = data_dir,
                download = "True",
                transform=transform
            )
        elif ood_data == "LSUNResize":
            self.dataset = OODDataset.LSUNResize(
                root = data_dir,
                download = "True",
                transform=transform
            )

        self.val_dataset = None
        if num_workers is None:
            num_workers = 0 if is_tensor_ood else 32
        self.init_kwargs = {
            'batch_size': batch_size,
            'shuffle': self.shuffle,
            'num_workers': num_workers,
            'pin_memory': True
        }
        super().__init__(dataset=self.dataset, **self.init_kwargs)

    def split_validation(self):
        # return None
        # If you want to validate:
        return DataLoader(dataset=self.val_dataset, **self.init_kwargs)
