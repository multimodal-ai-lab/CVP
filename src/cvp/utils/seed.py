"""Seeding utilities shared across the MVP codebase."""
import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    """Seed Python random, NumPy, and PyTorch (CPU + all CUDA devices)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
