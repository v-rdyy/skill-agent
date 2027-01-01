"""Run a list of attempts against a model server, saving each one as it finishes."""

import dataclasses
import datetime
import hashlib
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from sragents.infer.engines.direct import DirectEngine
from sragents.infer.engines.tool_loop import parse_tool_call
from tqdm import tqdm

from skillagent.client import RecordingClient, check_served_name
from skillagent.config import RunConfig, Sampling
from skillagent.fetch import SR_AGENTS
from skillagent.results import Attempt, RunStore, results_dir
from skillagent.scoring import score
from skillagent.skills import Arm, mentions_tool, present, skills
from skillagent.tasks import Task


def code_version() -> str:
    """The commit, marked if files changed. Set SKILLAGENT_CODE_VERSION where git is missing."""
    if v := os.environ.get("SKILLAGENT_CODE_VERSION"):
        return v
    repo = Path(__file__).resolve().parent
    try:
        commit = _git(repo, "rev-parse", "HEAD")
        dirty = _git(repo, "status", "--porcelain")
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError("cannot tell the code version, set SKILLAGENT_CODE_VERSION") from e
    return commit + ("-changed" if dirty else "")


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


# The client's own default is 10 minutes. A long answer on a busy T4 takes more, and failing
# only the long ones would skew the results.
REQUEST_TIMEOUT = 3600


def connect(api_base: str):
    from openai import OpenAI

    # Retries are ours, so that every failed try is saved.
    return OpenAI(base_url=api_base, api_key=os.environ.get("OPENAI_API_KEY", "EMPTY"),
                  max_retries=0, timeout=REQUEST_TIMEOUT)


class Solver:
    """Makes one attempt. Shared by plain runs and task streams."""

    def __init__(self, client, *, run_id, model, adapters, sampling: Sampling, max_tries: int,
                 backoff: float = 2.0):
        self.client, self.run_id, self.model = client, run_id, model
        self.adapters, self.sampling, self.max_tries = adapters, sampling, max_tries
        self.backoff = backoff
        self.version = code_version()
        self.engine = DirectEngine(**dataclasses.asdict(sampling))

    def check(self, pairs: list[tuple[Task, Arm]]) -> None:
        """Find settings mistakes before spending any GPU time."""
        names = {self.model.served_name}
        for arm, skill_id in {(a, t.skill_id) for t, a in pairs}:
            present(skills()[skill_id], arm)
            if arm.uses_weights:
                if skill_id not in self.adapters:
                    raise ValueError(f"arm {arm.name!r}: no adapter listed for {skill_id}")
                names.add(self.adapters[skill_id].served_name)
        for name in names:
            check_served_name(name, self.sampling.thinking)
        served = {m.id for m in self.client.models.list().data}
        if missing := names - served:
            raise ValueError(f"the server does not offer {sorted(missing)}, it has "
                             f"{sorted(served)}")

    def solve(self, task: Task, arm: Arm, seed: int, save, *, step: int | None = None,
              skill: dict | None = None, change: str | None = None) -> Attempt:
        """Try until it works or tries run out. Every try goes to save()."""
        for n in range(self.max_tries):
            if n:
                time.sleep(self.backoff * 2 ** (n - 1))
            attempt = self._once(task, arm, seed, step, skill or skills()[task.skill_id],
                                 change)
            save(attempt)
            if attempt.error is None:
                break
        return attempt

    def _once(self, task, arm, seed, step, skill, change) -> Attempt:
        adapter = self.adapters[task.skill_id] if arm.uses_weights else None
        given = present(skill, arm)
        row = Attempt(
            run_id=self.run_id,
            time=datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            task_id=task.task_id, task_set=task.task_set, split=task.split,
            skill_id=task.skill_id, arm=arm.name, form=arm.form, notes_from=arm.notes_from,
            notes_mention_tool=any(mentions_tool(s["content"], skill) for s in given),
            tool=arm.tool, model=self.model.name, model_version=self.model.version,
            adapter_id=adapter.id if adapter else None, seed=seed,
            temperature=self.sampling.temperature, max_tokens=self.sampling.max_tokens,
            thinking=self.sampling.thinking, code_version=self.version, step=step,
            change=change,
        )
        recorder = RecordingClient(self.client, seed=seed, thinking=self.sampling.thinking)
        start = time.monotonic()
        try:
            out = self.engine.run(task.instance, given, recorder,
                                  adapter.served_name if adapter else self.model.served_name)
            row.raw_answer, row.transcript = out.raw_output, out.transcript
            row.extracted_answer, row.correct = score(task, out.raw_output)
        except Exception as e:  # noqa: BLE001  any failure is saved as one, never as an answer
            row.error = f"{type(e).__name__}: {e}"
            row.extracted_answer = row.correct = None
        row.seconds = round(time.monotonic() - start, 3)
        row.calls, row.prompt = recorder.calls, recorder.first_messages
        row.prompt_tokens = sum(c["prompt_tokens"] for c in row.calls)
        row.output_tokens = sum(c["output_tokens"] for c in row.calls)
        tools = {t["name"]: t for s in given for t in s.get("tools", [])}
        unread = parse_tool_call(recorder.last_reply, tools) is not None
        row.tool_errors = sum(r.startswith("TOOL_RESULT: Error:") for r in recorder.tool_results)
        row.tool_call_ignored = not unread and "TOOL_CALL:" in recorder.last_reply
        # Either the token limit stopped it, or it was still calling tools when rounds ran out.
        row.cut_off = unread or any(c["finish_reason"] == "length" for c in row.calls)
        return row


def skills_sha256(arms: list[Arm], given: list[dict]) -> dict[str, str]:
    """A fingerprint per arm of the notes and tools the model gets, so that edited notes are
    not mistaken for the same setting."""
    return {a.name: hashlib.sha256(json.dumps([present(s, a) for s in given],
                                              sort_keys=True).encode()).hexdigest()
            for a in arms}


def manifest(cfg: RunConfig, tasks: list[Task], expected: list[tuple]) -> dict:
    """What makes two starts the same run. Workers, tries and the address may change."""
    settings = dataclasses.asdict(cfg)
    for name in ("workers", "max_tries"):
        settings.pop(name)
    settings["model"].pop("api_base")
    content = json.dumps([t.instance for t in tasks], sort_keys=True)
    used = [skills()[i] for i in sorted({t.skill_id for t in tasks})]
    return {"kind": "run", "settings": settings, "sr_agents": SR_AGENTS,
            "tasks_sha256": hashlib.sha256(content.encode()).hexdigest(),
            "skills_sha256": skills_sha256(cfg.arms, used), "expected": expected}


def run(cfg: RunConfig, client=None, *, backoff: float = 2.0) -> RunStore:
    client = client or connect(cfg.model.api_base)
    tasks = cfg.tasks()
    todo = [(t, a, s) for s in cfg.seeds for t in tasks for a in cfg.arms]
    solver = Solver(client, run_id=cfg.run_id, model=cfg.model, adapters=cfg.adapters,
                    sampling=cfg.sampling, max_tries=cfg.max_tries, backoff=backoff)
    solver.check([(t, a) for t in tasks for a in cfg.arms])

    store = RunStore(results_dir() / cfg.run_id)
    done = {a.key for a in store.open(
        manifest(cfg, tasks, [(t.task_id, a.name, s, None) for t, a, s in todo]))}
    left = [(t, a, s) for t, a, s in todo if (t.task_id, a.name, s, None) not in done]
    print(f"{cfg.run_id}: {len(done)} of {len(todo)} attempts already done, {len(left)} to go")

    failed = 0
    with ThreadPoolExecutor(cfg.workers) as pool:
        futures = [pool.submit(solver.solve, t, a, s, store.save) for t, a, s in left]
        for f in tqdm(as_completed(futures), total=len(futures), disable=not futures):
            failed += f.result().error is not None
    if failed:
        raise SystemExit(f"{failed} of {len(todo)} attempts failed after {cfg.max_tries} tries "
                         f"each. See {store.failures_path}. Run again to retry only those.")
    print(f"{cfg.run_id}: all {len(todo)} attempts saved in {store.dir}")
    return store
