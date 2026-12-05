"""Config loading and seeding."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from transformers import set_seed


def load_config(path: str | Path) -> dict[str, Any]:
    """Read a YAML config into a plain dict."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def seed_everything(seed: int) -> None:
    """Fix python, numpy, torch and transformers seeds."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    set_seed(seed)
