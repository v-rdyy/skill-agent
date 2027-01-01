"""MedCalc-Bench. Final test from SR-Agents, pool from the authors' v1.2 training file."""

import csv
import functools
import json
import re

from skillagent.paths import data_dir
from skillagent.tasks.base import FINAL, Task, normalize

NAME = "medcalcbench"


def _rows(name: str) -> list[dict]:
    csv.field_size_limit(10**9)
    with open(data_dir() / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def question(row: dict) -> str:
    """Same wording SR-Agents uses. A test checks this on all 1,100 test rows."""
    return f"Patient Note:\n{row['Patient Note']}\n\nTask:\n{row['Question']}"


def sources(row: dict) -> frozenset[str]:
    keys = {"text:" + normalize(row["Patient Note"])}
    note_id = row["Note ID"]
    if re.search(r"\d", note_id) and not note_id.isdigit():
        keys.add("note:" + note_id)  # a named source, such as pmc-7671985-1
    elif note_id.isdigit() and row["Note Type"] == "Extracted":
        keys.add("note:extracted-" + note_id)
    # Otherwise it is a template or synthetic note. Those reuse small numbers, so the same
    # id does not mean the same note.
    return frozenset(keys)


def eval_data(row: dict) -> dict:
    return {
        "answer": row["Ground Truth Answer"],
        "calculator_id": int(row["Calculator ID"]),
        "output_type": row["Output Type"],
        "lower_limit": row["Lower Limit"],
        "upper_limit": row["Upper Limit"],
    }


def _final_instances() -> list[dict]:
    return json.loads((data_dir() / "medcalcbench.json").read_text())


def skill_of_calculator() -> dict[int, str]:
    out: dict[int, str] = {}
    for inst in _final_instances():
        (skill,) = inst["skill_annotations"]
        if out.setdefault(inst["eval_data"]["calculator_id"], skill) != skill:
            raise RuntimeError("a calculator maps to two skills")
    return out


@functools.cache
def final() -> list[Task]:
    rows = _rows("medcalc_test.csv")
    return [
        Task(inst["instance_id"], NAME, FINAL, inst["skill_annotations"][0], inst, sources(row))
        for inst, row in zip(_final_instances(), rows, strict=True)
    ]


@functools.cache
def pool() -> list[Task]:
    skills = skill_of_calculator()
    out = []
    for row in _rows("medcalc_train.csv"):
        task_id = f"medcalcbench_train_{int(row['Row Number']):05d}"
        skill = skills[int(row["Calculator ID"])]
        inst = {
            "instance_id": task_id,
            "dataset": NAME,
            "question": question(row),
            "skill_annotations": [skill],
            "eval_data": eval_data(row),
            # Worked solution from the dataset, for building training examples. The prompt
            # builder and the scorer never read it.
            "reference_solution": row["Ground Truth Explanation"],
        }
        out.append(Task(task_id, NAME, None, skill, inst, sources(row)))
    return out
