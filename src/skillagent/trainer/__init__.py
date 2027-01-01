"""Turn a file of examples into a LoRA add-on.

Examples and recipe are both read from the config, so either can change alone. To add a
recipe, put a file in recipes/ with train(examples, base, out_dir, options) that saves the
add-on in out_dir and returns a dict of facts to record.
"""

import dataclasses
import datetime
import hashlib
import importlib
import json
import pkgutil
from dataclasses import dataclass
from pathlib import Path

import yaml

from skillagent.client import check_served_name
from skillagent.config import build
from skillagent.paths import home
from skillagent.runner import code_version
from skillagent.trainer import recipes
from skillagent.trainer.examples import load_examples


@dataclass(frozen=True)
class Base:
    name: str
    version: str  # the exact revision
    path: str  # what to load: a hub name or a local folder


@dataclass(frozen=True)
class TrainConfig:
    adapter_id: str
    skill_id: str
    served_name: str  # the name the server will give it, must contain "qwen3"
    examples: str  # a JSONL file, see examples.py
    base: Base
    recipe: str  # a file in recipes/
    recipe_options: dict

    def __post_init__(self):
        if any(c in self.adapter_id for c in "/\\ ") or not self.adapter_id.strip("."):
            raise ValueError("adapter_id must work as a folder name")


def load_train_config(path: str | Path) -> TrainConfig:
    raw = yaml.safe_load(Path(path).read_text())
    if "base" in raw:
        raw["base"] = build(Base, raw["base"], "base")
    return build(TrainConfig, raw, "train config")


def recipe_names() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(recipes.__path__))


def train(cfg: TrainConfig) -> Path:
    """Check everything, train, and save the add-on with a card saying how it was made."""
    if cfg.recipe not in recipe_names():
        raise ValueError(f"unknown recipe {cfg.recipe!r}, have {recipe_names()}")
    check_served_name(cfg.served_name, thinking=False)
    path = home() / cfg.examples
    examples = load_examples(path)
    version = code_version()
    out = home() / "adapters" / cfg.adapter_id
    if out.exists():
        raise ValueError(f"{out} already exists. Use a new adapter_id.")

    recipe = importlib.import_module(f"{recipes.__name__}.{cfg.recipe}")
    partial = out.with_name(out.name + ".partial")
    partial.mkdir(parents=True, exist_ok=True)
    facts = recipe.train(examples, cfg.base, partial, cfg.recipe_options)
    (partial / "card.json").write_text(json.dumps({
        **dataclasses.asdict(cfg),
        "time": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
        "code_version": version,
        "examples_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "example_count": len(examples),
        "facts": facts,
    }, indent=1))
    partial.replace(out)  # an add-on that exists under its real name is a finished one
    return out
