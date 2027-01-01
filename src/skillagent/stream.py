"""Feed tasks in a written order, letting a policy pick the form before each one.

A stream is a JSONL file, one task per line, in the order they arrive:

    {"task_id": "medcalcbench_train_00012"}
    {"task_id": "medcalcbench_train_00340", "change": "new-cutoff",
     "instance": {"question": "...", "eval_data": {"answer": "3"}}, "skill": {"tools": [...]}}

"instance" and "skill" replace parts of the task or the skill from that line only, so a change
that lasts needs repeating on later lines. "change" names it for the results. Streams run on
the development split only.
"""

import dataclasses
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import yaml
from tqdm import tqdm

from skillagent.config import Adapter, Model, Sampling, build
from skillagent.fetch import SR_AGENTS
from skillagent.paths import home
from skillagent.policies import History, choose, load_policy
from skillagent.results import RunStore, results_dir
from skillagent.runner import Solver, connect, skills_sha256
from skillagent.skills import Arm, skills
from skillagent.tasks import Task, load_split
from skillagent.tasks.base import DEV

ITEM_KEYS = {"task_id", "change", "instance", "skill"}


@dataclass(frozen=True)
class StreamConfig:
    run_id: str
    task_set: str
    stream: str  # path of the JSONL file
    policy: str  # file name in skillagent/policies
    policy_options: dict
    seed: int
    arms: list[Arm]  # one per form the policy may return
    model: Model
    adapters: dict[str, Adapter]
    sampling: Sampling
    max_tries: int

    def __post_init__(self):
        forms = [a.form for a in self.arms]
        if len(set(forms)) != len(forms):
            raise ValueError("a stream takes one arm per form")


def load_stream_config(path: str | Path) -> StreamConfig:
    raw = yaml.safe_load(Path(path).read_text())
    for key, cls in (("model", Model), ("sampling", Sampling)):
        if key in raw:
            raw[key] = build(cls, raw[key], key)
    if "arms" in raw:
        raw["arms"] = [build(Arm, a, "arms") for a in raw["arms"]]
    if "adapters" in raw:
        raw["adapters"] = {k: build(Adapter, v, f"adapters.{k}")
                           for k, v in (raw["adapters"] or {}).items()}
    return build(StreamConfig, raw, "stream config")


def read_items(path: str | Path) -> list[dict]:
    items = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    for n, item in enumerate(items):
        if unknown := set(item) - ITEM_KEYS:
            raise ValueError(f"stream line {n + 1}: unknown keys {sorted(unknown)}")
        if ("instance" in item or "skill" in item) and not item.get("change"):
            raise ValueError(f"stream line {n + 1}: an altered task needs a name in \"change\"")
    if not items:
        raise ValueError("the stream is empty")
    return items


def resolve(task_set: str, items: list[dict]) -> list[tuple[Task, dict]]:
    """The task and skill for each step, with its changes applied."""
    dev = {t.task_id: t for t in load_split(task_set, DEV)}
    out = []
    for n, item in enumerate(items):
        if item["task_id"] not in dev:
            raise ValueError(f"stream line {n + 1}: {item['task_id']} is not a dev task")
        task = dev[item["task_id"]]
        new = item.get("instance", {})
        if fixed := {"instance_id", "dataset", "skill_annotations"} & set(new):
            raise ValueError(f"stream line {n + 1}: cannot change {sorted(fixed)}")
        instance = task.instance | new
        instance["eval_data"] = task.instance["eval_data"] | new.get("eval_data", {})
        skill = skills()[task.skill_id] | item.get("skill", {})
        if skill["skill_id"] != task.skill_id:
            raise ValueError(f"stream line {n + 1}: cannot change the skill id")
        out.append((dataclasses.replace(task, instance=instance), skill))
    return out


def run_stream(cfg: StreamConfig, client=None, *, backoff: float = 2.0) -> RunStore:
    client = client or connect(cfg.model.api_base)
    items = read_items(home() / cfg.stream)
    steps = resolve(cfg.task_set, items)
    arm_for = {a.form: a for a in cfg.arms}
    solver = Solver(client, run_id=cfg.run_id, model=cfg.model, adapters=cfg.adapters,
                    sampling=cfg.sampling, max_tries=cfg.max_tries, backoff=backoff)
    solver.check([(t, a) for t, _ in steps for a in cfg.arms])

    settings = dataclasses.asdict(cfg)
    settings.pop("max_tries")
    settings["model"].pop("api_base")
    content = json.dumps([[t.instance, s] for t, s in steps], sort_keys=True)
    store = RunStore(results_dir() / cfg.run_id)
    done = {a.step: a for a in store.open({
        "kind": "stream", "settings": settings | {"split": DEV}, "sr_agents": SR_AGENTS,
        "tasks_sha256": hashlib.sha256(content.encode()).hexdigest(), "items": items,
        "skills_sha256": skills_sha256(cfg.arms, [s for _, s in steps]),
        "expected": [(t.task_id, None, cfg.seed, n) for n, (t, _) in enumerate(steps)]})}

    policy, history = load_policy(cfg.policy, cfg.policy_options), History()
    for n, (task, skill) in enumerate(tqdm(steps)):
        form = choose(policy, task.skill_id, history)
        if form not in arm_for:
            raise ValueError(f"the policy chose {form!r}, which has no arm in the config")
        if n in done:
            attempt = done[n]
            if attempt.form != form:
                raise ValueError(f"step {n} was run with {attempt.form!r}, the policy now says "
                                 f"{form!r}. Use a new run_id.")
        else:
            attempt = solver.solve(task, arm_for[form], cfg.seed, store.save, step=n,
                                   skill=skill, change=items[n].get("change"))
            if attempt.error is not None:
                # Later choices depend on this one, so the stream cannot skip it.
                raise SystemExit(f"step {n} failed: {attempt.error}. Run again to resume.")
        history.add(attempt)
    return store
