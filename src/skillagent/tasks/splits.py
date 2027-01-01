"""Divide a task set's training pool into train and dev, and save all splits as id lists.

Rules:
- A pool task that shares source text with a final test task is dropped.
- A pool task that repeats another word for word is dropped.
- dev is drawn per skill, in an order fixed by a hash of the task id.
- train drops anything that shares source text with a dev task.
"""

import hashlib
import json
from collections import Counter, defaultdict

from skillagent.tasks.base import DEV, FINAL, TRAIN, Task, adapter, normalize, split_path

# Dev size per skill. At most a quarter of a skill's tasks, because some MedCalc-Bench
# skills have very few training rows (the smallest has 16).
DEV_PER_SKILL = 10
DEV_MAX_SHARE = 0.25
SALT = "skillagent-split-v1"


def _rank(task: Task) -> str:
    return hashlib.sha256(f"{SALT}:{task.task_id}".encode()).hexdigest()


def divide(pool: list[Task], final: list[Task]) -> tuple[list[str], list[str], Counter]:
    """Return (train ids, dev ids, why tasks were dropped)."""
    dropped: Counter = Counter()
    final_sources = set().union(*(t.sources for t in final))
    final_texts = [normalize(t.instance["question"]) for t in final]

    clean: list[Task] = []
    seen: set[str] = set()
    inside: dict[str, bool] = {}
    for task in pool:
        for key in task.sources:
            if key.startswith("text:") and key not in inside:
                text = key.removeprefix("text:")
                inside[key] = any(text in q for q in final_texts)
        question = normalize(task.instance["question"])
        if task.sources & final_sources or any(inside.get(k) for k in task.sources):
            dropped["shares its source text with a final test task"] += 1
        elif question in seen:
            dropped["repeats another pool task"] += 1
        else:
            seen.add(question)
            clean.append(task)

    by_skill: dict[str, list[Task]] = defaultdict(list)
    for task in clean:
        by_skill[task.skill_id].append(task)
    dev: list[Task] = []
    for tasks in by_skill.values():
        size = min(DEV_PER_SKILL, int(len(tasks) * DEV_MAX_SHARE))
        dev += sorted(tasks, key=_rank)[:size]

    dev_ids = {t.task_id for t in dev}
    dev_sources = set().union(*(t.sources for t in dev))
    train = []
    for task in clean:
        if task.task_id in dev_ids:
            continue
        if task.sources & dev_sources:
            dropped["shares its source text with a dev task"] += 1
        else:
            train.append(task.task_id)
    return sorted(train), sorted(dev_ids), dropped


def write(task_set: str) -> dict:
    module = adapter(task_set)
    final, pool = module.final(), module.pool()
    train, dev, dropped = divide(pool, final)
    final_ids = [t.task_id for t in final]
    for split, ids in ((TRAIN, train), (DEV, dev), (FINAL, final_ids)):
        path = split_path(task_set, split)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"task_set": task_set, "split": split, "count": len(ids),
                                    "task_ids": ids}, indent=0) + "\n")
    return {TRAIN: len(train), DEV: len(dev), FINAL: len(final_ids), "dropped": dict(dropped)}
