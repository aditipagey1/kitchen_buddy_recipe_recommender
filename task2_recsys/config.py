"""Shared settings for Task 2 (seed, device, paths, hyperparameter container)."""

import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

SEED = 258
MODELS_DIR = Path(__file__).resolve().parents[1] / "models" / "task2"

HR_KS = (1, 5, 10, 20, 50)
N_PAIR_NEG = 20          # random unseen items per user for pairwise accuracy (warm protocol)


def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class TrainConfig:
    k: int = 32                 # embedding size
    reg: float = 1e-4           # L2 on the embeddings used in the batch
    reg_content: float = 1e-2   # separate L2 on the content path (BPRContent only)
    lr: float = 1e-3
    rating_weight: float = 1.0  # loss weight of a 5-star positive relative to a 4-star one (1.0 = off)
    batch_size: int = 4096
    neg: str = "uniform"        # "uniform" or "pop" (probability proportional to count ** 0.75)
    max_epochs: int = 50
    patience: int = 5           # epochs without validation NDCG@10 improvement
    val_users: int | None = 1000   # fast sampled validation while tuning (None = all users)
    seed: int = SEED
