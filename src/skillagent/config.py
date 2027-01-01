"""Run settings, read from YAML. Every key is required, so nothing is decided silently."""

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import yaml

from skillagent.skills import Arm
from skillagent.tasks import SPLITS, Task, load_split


@dataclass(frozen=True)
class Model:
    name: str  # e.g. Qwen/Qwen3-4B
    version: str  # the exact revision that was loaded
    served_name: str  # what the server calls it
    api_base: str


@dataclass(frozen=True)
class Adapter:
    id: str
    served_name: str


@dataclass(frozen=True)
class Sampling:
    temperature: float
    max_tokens: int
    thinking: bool


@dataclass(frozen=True)
class RunConfig:
    run_id: str
    task_set: str
    split: str
    skills: str | list[str]  # "all" or a list of skill ids
    limit: int | None  # null runs every task. A number takes that many, spread over skills
    seeds: list[int]
    arms: list[Arm]
    model: Model
    adapters: dict[str, Adapter]  # skill id to trained add-on
    sampling: Sampling
    workers: int
    max_tries: int

    def __post_init__(self):
        if self.split not in SPLITS:
            raise ValueError(f"split must be one of {SPLITS}")
        names = [a.name for a in self.arms]
        if not names or len(set(names)) != len(names):
            raise ValueError("arms need unique names, and at least one")
        if not self.seeds or len(set(self.seeds)) != len(self.seeds):
            raise ValueError("seeds must be a list of different numbers")
        if self.workers < 1 or self.max_tries < 1:
            raise ValueError("workers and max_tries must be at least 1")
        if any(c in self.run_id for c in "/\\ ") or not self.run_id.strip("."):
            raise ValueError("run_id must work as a folder name")

    def tasks(self) -> list[Task]:
        tasks = load_split(self.task_set, self.split)
        if self.skills != "all":
            known = {t.skill_id for t in tasks}
            unknown = set(self.skills) - known
            if unknown:
                raise ValueError(f"no {self.split} tasks for skills {sorted(unknown)}")
            tasks = [t for t in tasks if t.skill_id in self.skills]
        return tasks if self.limit is None else spread(tasks, self.limit)


def spread(tasks: list[Task], limit: int) -> list[Task]:
    """The first task of every skill, then the second of every skill, and so on."""
    if limit < 1:
        raise ValueError("limit must be at least 1, or null for all tasks")
    seen: dict[str, int] = {}
    ranked = []
    for i, t in enumerate(tasks):
        turn = seen.get(t.skill_id, 0)
        seen[t.skill_id] = turn + 1
        ranked.append((turn, i, t))
    return [t for _, _, t in sorted(ranked, key=lambda r: r[:2])[:limit]]


def build(cls, data, where: str):
    """Make a settings object, refusing unknown and missing keys."""
    if not isinstance(data, dict):
        raise ValueError(f"{where}: expected settings, got {data!r}")
    names = {f.name for f in dataclasses.fields(cls)}
    if unknown := set(data) - names:
        raise ValueError(f"{where}: unknown keys {sorted(unknown)}")
    if missing := names - set(data):
        raise ValueError(f"{where}: missing keys {sorted(missing)}")
    return cls(**data)


def parse_run(raw: dict) -> RunConfig:
    raw = dict(raw)
    if "arms" in raw:
        raw["arms"] = [build(Arm, a, "arms") for a in raw["arms"]]
    if "model" in raw:
        raw["model"] = build(Model, raw["model"], "model")
    if "sampling" in raw:
        raw["sampling"] = build(Sampling, raw["sampling"], "sampling")
    if "adapters" in raw:
        raw["adapters"] = {k: build(Adapter, v, f"adapters.{k}")
                           for k, v in (raw["adapters"] or {}).items()}
    return build(RunConfig, raw, "run config")


def load_run(path: str | Path) -> RunConfig:
    return parse_run(yaml.safe_load(Path(path).read_text()))
