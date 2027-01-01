"""Training examples, and the checks that keep dev and final test tasks out of them.

One JSON object per line:

    {"task_id": "medcalcbench_train_00012", "messages": [..., {"role": "assistant", ...}]}

Use "task_id": null for an example that was not made from a task. Either way its text is
checked against every dev and final task of every task set.
"""

import json
from pathlib import Path

from sragents.prompts import build_prompt

from skillagent.tasks import load_split, task_sets
from skillagent.tasks.base import DEV, FINAL, TRAIN, normalize

ROLES = {"system", "user", "assistant"}


class LeakError(ValueError):
    """A dev or final test task reached the training examples."""


def load_examples(path: str | Path) -> list[dict]:
    lines = [x for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]
    examples = [json.loads(x) for x in lines]
    if not examples:
        raise ValueError(f"{path} has no examples")
    for n, e in enumerate(examples, 1):
        if set(e) != {"task_id", "messages"}:
            raise ValueError(f"example {n}: needs exactly task_id and messages")
        messages = e["messages"]
        if (len(messages) < 2 or messages[-1]["role"] != "assistant"
                or any(m["role"] not in ROLES or not m["content"].strip() for m in messages)):
            raise ValueError(f"example {n}: needs messages with text, ending with the assistant")
    check_no_leak(examples)
    return examples


def check_no_leak(examples: list[dict]) -> None:
    allowed = {t.task_id for s in task_sets() for t in load_split(s, TRAIN)}
    held_out = {}
    for name in task_sets():
        for split in (DEV, FINAL):
            for t in load_split(name, split):
                for key in t.sources:
                    if key.startswith("text:"):
                        held_out[key.removeprefix("text:")] = split
                held_out[normalize(t.instance["question"])] = split
    for n, e in enumerate(examples, 1):
        if e["task_id"] is not None and e["task_id"] not in allowed:
            raise LeakError(f"example {n}: {e['task_id']} is not a train task")
        text = normalize("\n".join(m["content"] for m in e["messages"]))
        for held, split in held_out.items():
            if held in text:
                # Say where, not what: final test text stays out of logs.
                raise LeakError(f"example {n} contains text from a {split} task")


def placeholder_examples(task_set: str, skill_id: str, count: int) -> list[dict]:
    """PLACEHOLDER examples for testing the pipe: the dataset's own worked solutions.

    Not a choice of what to train on. Do not report results from these.
    """
    tasks = [t for t in load_split(task_set, TRAIN) if t.skill_id == skill_id]
    if len(tasks) < count:
        raise ValueError(f"{skill_id} has {len(tasks)} train tasks, asked for {count}")
    out = []
    for t in tasks[:count]:
        solution = t.instance.get("reference_solution")
        if not solution:
            raise ValueError(f"{task_set} has no worked solutions to copy")
        system, user = build_prompt(t.instance)
        messages = [{"role": "system", "content": system}] if system else []
        answer = f"{solution}\n\nANSWER: {t.instance['eval_data']['answer']}"
        messages += [{"role": "user", "content": user}, {"role": "assistant", "content": answer}]
        out.append({"task_id": t.task_id, "messages": messages})
    return out
