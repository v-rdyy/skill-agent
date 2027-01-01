"""Saved attempts. One folder per run:

manifest.json   the settings, and which attempts the run must contain
attempts.jsonl  one finished, scored attempt per line
failures.jsonl  every failed try. Never scored, and retried on the next start
"""

import dataclasses
import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path

from skillagent.paths import home
from skillagent.tasks.base import FINAL


@dataclass
class Attempt:
    run_id: str
    time: str
    task_id: str
    task_set: str
    split: str
    skill_id: str
    arm: str
    form: str
    notes_from: str | None
    notes_mention_tool: bool
    tool: bool
    model: str
    model_version: str
    adapter_id: str | None
    seed: int
    temperature: float
    max_tokens: int
    thinking: bool
    code_version: str
    prompt_tokens: int | None = None  # summed over every call the attempt made
    output_tokens: int | None = None
    seconds: float | None = None
    raw_answer: str | None = None
    extracted_answer: str | None = None
    correct: bool | None = None
    error: str | None = None
    # How the answer came about. A cut-off answer still gets scored, and the table counts them.
    cut_off: bool = False
    calls: list[dict] = field(default_factory=list)
    tool_errors: int = 0  # the tool ran and raised, and the model was told so
    tool_call_ignored: bool = False  # the last reply has a tool call that nothing ran
    transcript: str | None = None  # the output with tool results in place
    prompt: list[dict] = field(default_factory=list)  # the first messages sent
    step: int | None = None  # position in a task stream
    change: str | None = None  # name of the change a stream made to this task

    @property
    def key(self) -> tuple:
        return (self.task_id, self.arm, self.seed, self.step)


class FinalSplitError(RuntimeError):
    """Something tried to look at individual final test attempts."""


def refuse_final(split: str, what: str) -> None:
    if split == FINAL:
        raise FinalSplitError(f"{what} must not use individual final test attempts")


def results_dir() -> Path:
    return home() / "results"


class RunStore:
    def __init__(self, run_dir: str | Path):
        self.dir = Path(run_dir)
        self.attempts_path = self.dir / "attempts.jsonl"
        self.failures_path = self.dir / "failures.jsonl"
        self._lock = threading.Lock()

    def open(self, manifest: dict) -> list[Attempt]:
        """Start or resume. Returns finished attempts. Refuses to mix two settings in a run."""
        manifest = json.loads(json.dumps(manifest))
        path = self.dir / "manifest.json"
        if path.exists():
            old = json.loads(path.read_text())
            if changed := sorted(k for k in old.keys() | manifest.keys()
                                 if old.get(k) != manifest.get(k)):
                raise ValueError(f"{self.dir} was started with different {changed}. "
                                 "Use a new run_id.")
        else:
            self.dir.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, indent=1))
            tmp.replace(path)
        for p in (self.attempts_path, self.failures_path):
            _drop_partial_line(p)
        return self.attempts()

    def manifest(self) -> dict:
        return json.loads((self.dir / "manifest.json").read_text())

    def attempts(self) -> list[Attempt]:
        return _read(self.attempts_path)

    def failures(self) -> list[Attempt]:
        return _read(self.failures_path)

    def save(self, attempt: Attempt) -> None:
        path = self.attempts_path if attempt.error is None else self.failures_path
        line = json.dumps(dataclasses.asdict(attempt), ensure_ascii=False) + "\n"
        with self._lock, open(path, "a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

    def complete(self) -> list[Attempt]:
        """Every attempt the run must contain, or an error. Scores may only come from here."""
        attempts = self.attempts()
        if bad := [a for a in attempts if a.error is not None or a.correct is None]:
            raise ValueError(f"{self.dir}: {len(bad)} saved attempts have an error or no score")
        # In a stream the policy picks the arm, so it is not known ahead.
        stream = self.manifest()["kind"] == "stream"
        have = [(a.task_id, None, a.seed, a.step) if stream else a.key for a in attempts]
        if len(set(have)) != len(have):
            raise ValueError(f"{self.dir}: {len(have) - len(set(have))} attempts are duplicated")
        want = {tuple(k) for k in self.manifest()["expected"]}
        missing, extra = want - set(have), set(have) - want
        if missing or extra:
            raise ValueError(
                f"{self.dir}: {len(missing)} of {len(want)} attempts are missing and {len(extra)} "
                f"are unexpected. {len(self.failures())} failed tries are in failures.jsonl. "
                "Run again to resume."
            )
        return attempts


def _read(path: Path) -> list[Attempt]:
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [Attempt(**json.loads(line)) for line in f if line.strip()]


def _drop_partial_line(path: Path) -> None:
    """A run killed mid-write leaves half a line at the end. Cut it, keep the rest."""
    if not path.exists():
        return
    data = path.read_bytes()
    if data and not data.endswith(b"\n"):
        with open(path, "rb+") as f:
            f.truncate(data.rfind(b"\n") + 1)
