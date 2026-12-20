"""Shared utility functions for the project."""

import os
import random

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Fix random seeds for Python, NumPy, and PyTorch for reproducibility."""
    # Make Python's hash order repeatable across runs
    os.environ["PYTHONHASHSEED"] = str(seed)

    # Python built-in random module
    random.seed(seed)

    # NumPy random number generator
    np.random.seed(seed)

    # PyTorch CPU random number generator
    torch.manual_seed(seed)

    # PyTorch GPU random number generators (only when a CUDA GPU is available)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    # Ask cuDNN to use deterministic algorithms (may be slightly slower,
    # but gives more repeatable results on GPU)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
