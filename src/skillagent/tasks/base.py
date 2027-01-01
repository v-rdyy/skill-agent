"""The task record, and loading a split from its saved list of ids."""

import importlib
import json
import pkgutil
import re
from dataclasses import dataclass, field

from skillagent.paths import splits_dir

TRAIN, DEV, FINAL = "train", "dev", "final"
SPLITS = (TRAIN, DEV, FINAL)
_NOT_ADAPTERS = {"base", "splits"}


@dataclass(frozen=True)
class Task:
    task_id: str
    task_set: str
    split: str | None  # None only while a task is still in the pool
    skill_id: str
    instance: dict = field(repr=False)  # the SR-Agents record, used for prompts and scoring
    # Two tasks that share any source key come from the same underlying text.
    sources: frozenset[str] = field(default=frozenset(), repr=False)


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def task_sets() -> list[str]:
    package = importlib.import_module("skillagent.tasks")
    return sorted(m.name for m in pkgutil.iter_modules(package.__path__)
                  if m.name not in _NOT_ADAPTERS)


def adapter(task_set: str):
    if task_set not in task_sets():
        raise ValueError(f"unknown task set {task_set!r}, have {task_sets()}")
    return importlib.import_module(f"skillagent.tasks.{task_set}")


def split_path(task_set: str, split: str):
    return splits_dir() / task_set / f"{split}.json"


def load_split(task_set: str, split: str) -> list[Task]:
    """Load the tasks named in the saved split file, in the order they are listed."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}, have {SPLITS}")
    module = adapter(task_set)
    source = module.final() if split == FINAL else module.pool()
    by_id = {t.task_id: t for t in source}
    ids = json.loads(split_path(task_set, split).read_text())["task_ids"]
    missing = [i for i in ids if i not in by_id]
    if missing:
        raise RuntimeError(f"{task_set}/{split}: {len(missing)} listed tasks are not in the data")
    if len(set(ids)) != len(ids):
        raise RuntimeError(f"{task_set}/{split}: a task is listed twice")
    return [Task(t.task_id, t.task_set, split, t.skill_id, t.instance, t.sources)
            for t in (by_id[i] for i in ids)]
