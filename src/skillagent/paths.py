"""Where things live. Set SKILLAGENT_HOME when the package is installed outside the repo."""

import os
from pathlib import Path


def home() -> Path:
    return Path(os.environ.get("SKILLAGENT_HOME") or Path.cwd())


def data_dir() -> Path:
    return home() / "data"


def splits_dir() -> Path:
    return home() / "splits"
