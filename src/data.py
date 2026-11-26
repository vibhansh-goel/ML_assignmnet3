from typing import Tuple
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
from torch.utils.data import DataLoader, Dataset, Subset
from torchvision import datasets, transforms

from .config import DATA_DIR, SEED, SPLIT_PATH, ensure_dirs

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)


class TensorTransformDataset(Dataset):
    """Wraps a dataset of (tensor, label) pairs and applies an optional transform."""

    def __init__(self, base_dataset: Dataset, transform=None):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int):
        x, y = self.base_dataset[idx]
        if self.transform is not None:
            x = self.transform(x)
        return x, y


def get_or_create_split(seed: int = SEED) -> Tuple[np.ndarray, np.ndarray]:
    ensure_dirs()
    if SPLIT_PATH.exists():
        data = np.load(SPLIT_PATH)
        return data["train_idx"], data["val_idx"]

    raw_train = datasets.CIFAR10(root=DATA_DIR, train=True, download=False)
    targets = np.array(raw_train.targets)
    splitter = StratifiedShuffleSplit(n_splits=1, test_size=5000, random_state=seed)
    train_idx, val_idx = next(splitter.split(np.zeros(len(targets)), targets))
    np.savez(SPLIT_PATH, train_idx=train_idx, val_idx=val_idx, seed=np.array([seed]))
    return train_idx, val_idx


def get_raw_datasets():
    ensure_dirs()
    train_full = datasets.CIFAR10(
        root=DATA_DIR, train=True, download=False, transform=transforms.ToTensor()
    )
    test_raw = datasets.CIFAR10(
        root=DATA_DIR, train=False, download=False, transform=transforms.ToTensor()
    )
    return train_full, test_raw


def make_loaders(
    batch_size: int = 256,
    augment_train: bool = False,
    normalize: bool = True,
    pixel_perm: np.ndarray | None = None,
    noisy_train_targets: np.ndarray | None = None,
    shuffle_train: bool = True,
    num_workers: int = 0,
):
    train_idx, val_idx = get_or_create_split(SEED)
    train_full, test_raw = get_raw_datasets()

    ops_train = []
    ops_eval = []

    if pixel_perm is not None:
        perm_tensor = torch.from_numpy(pixel_perm).long()

        def permute_fn(t: torch.Tensor) -> torch.Tensor:
            c, h, w = t.shape
            flat = t.view(c, h * w)[:, perm_tensor]
            return flat.view(c, h, w)

        ops_train.append(transforms.Lambda(permute_fn))
        ops_eval.append(transforms.Lambda(permute_fn))

    if augment_train:
        ops_train.extend([
            transforms.RandomCrop(32, padding=4),
            transforms.RandomHorizontalFlip(),
        ])

    if normalize:
        norm = transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD)
        ops_train.append(norm)
        ops_eval.append(norm)

    train_tf = transforms.Compose(ops_train) if ops_train else None
    eval_tf = transforms.Compose(ops_eval) if ops_eval else None

    train_sub = Subset(train_full, train_idx.tolist())
    val_sub = Subset(train_full, val_idx.tolist())

    if noisy_train_targets is not None:
        class NoisySubset(Dataset):
            def __init__(self, subset, labels, transform):
                self.subset = subset
                self.labels = labels
                self.transform = transform

            def __len__(self) -> int:
                return len(self.subset)

            def __getitem__(self, i: int):
                x, _ = self.subset[i]
                if self.transform is not None:
                    x = self.transform(x)
                return x, int(self.labels[i])

        train_ds = NoisySubset(train_sub, noisy_train_targets, train_tf)
    else:
        train_ds = TensorTransformDataset(train_sub, train_tf)

    val_ds = TensorTransformDataset(val_sub, eval_tf)
    test_ds = TensorTransformDataset(test_raw, eval_tf)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=shuffle_train, num_workers=num_workers
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )
    return train_loader, val_loader, test_loader