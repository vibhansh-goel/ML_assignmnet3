from pathlib import Path
import os
import random
import numpy as np
import torch

SEED = 260010
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
SPLIT_PATH = ARTIFACTS_DIR / f"cifar10_split_{SEED}.npz"
LOGS_DIR = ARTIFACTS_DIR / "logs"
FIGURES_DIR = ARTIFACTS_DIR / "figures"

CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck"
]


def ensure_dirs() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)


def get_device() -> torch.device:
    # Integrated GPUs generally lack CUDA support in PyTorch; CPU is deterministic and safe.
    return torch.device("cpu")


def seed_everything(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    torch.use_deterministic_algorithms(False)