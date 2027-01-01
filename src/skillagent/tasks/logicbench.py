"""LogicBench. Final test from SR-Agents, pool from the authors' LogicBench(Aug).

LogicBench(Aug) is yes/no only. The final test also has multiple choice (218 of 760), so a
score on the dev split is not an estimate of the final test score.
"""

import functools
import json

from skillagent.fetch import LOGICBENCH_AUG
from skillagent.paths import data_dir
from skillagent.tasks.base import FINAL, Task, normalize

NAME = "logicbench"

# Which training file teaches which skill. Spelling follows each source.
_RULES = {
    "modus_ponens": "logicbench_000",
    "modus_tollens": "logicbench_001",
    "disjunctive_syllogism": "logicbench_002",
    "hypothetical_syllogism": "logicbench_003",
    "constructive_dillema": "logicbench_004",
    "destructive_dillema": "logicbench_005",
    "bidirectional_dilemma": "logicbench_006",
    "commutation": "logicbench_007",
    "material_implication": "logicbench_008",
    # Named differently, but the tasks are the same kind: a named person has a property,
    # so does someone have it?
    "existential_instantiation": "logicbench_009",
    "universal_instantiation": "logicbench_010",
    "reasoning_about_exceptions_1": "logicbench_011",
    "reasoning_about_exceptions_2": "logicbench_012",
    "reasoning_about_exceptions_3": "logicbench_013",
    "reasoning_about_priority": "logicbench_014",
    "default_reasoning_default": "logicbench_015",
    "default_reasoning_irr": "logicbench_016",
    "default_reasoning_open": "logicbench_017",
    "default_reasoning_several": "logicbench_018",
}


@functools.cache
def final() -> list[Task]:
    instances = json.loads((data_dir() / "logicbench.json").read_text())
    return [
        Task(
            i["instance_id"], NAME, FINAL, i["skill_annotations"][0], i,
            frozenset({"text:" + normalize(i["question"].split("\n\n")[0])}),
        )
        for i in instances
    ]


@functools.cache
def pool() -> list[Task]:
    out = []
    for path in LOGICBENCH_AUG:
        family, rule = path.split("/")
        name = f"logicbench_aug/{family}__{rule}.json"
        skill = _RULES[rule]
        for s, sample in enumerate(json.loads((data_dir() / name).read_text())["data_samples"]):
            source = frozenset({"text:" + normalize(sample["context"])})
            for q, qa in enumerate(sample["qa_pairs"]):
                task_id = f"logicbench_aug_{family}_{rule}_{s:03d}_{q}"
                inst = {
                    "instance_id": task_id,
                    "dataset": NAME,
                    "question": f"{sample['context']}\n\n{qa['question']}",
                    "skill_annotations": [skill],
                    "eval_data": {"answer": qa["answer"], "task_type": "BQA"},
                }
                out.append(Task(task_id, NAME, None, skill, inst, source))
    return out
