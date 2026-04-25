"""Utility functions for Neural ODE experiments.

This module contains helper functions used throughout the project,
including reproducibility helpers and device selection. Keeping these
utilities in a separate module avoids code duplication and clarifies
their purpose.
"""

from __future__ import annotations
import random
import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Set random seeds for Python, NumPy and PyTorch for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer_gpu: bool = True) -> torch.device:
    """Return a PyTorch device, preferring GPU if available and requested."""
    if prefer_gpu and torch.cuda.is_available():
        return torch.device('cuda')
    return torch.device('cpu')
