"""Right or wrong, decided by the unchanged SR-Agents scorer."""

from sragents.evaluate import evaluate

from skillagent.results import Attempt
from skillagent.tasks import Task


def score(task: Task, raw_answer: str) -> tuple[str, bool]:
    out = evaluate(raw_answer, task.instance)
    return str(out["extracted_answer"]), bool(out["correct"])


def rescore(attempts: list[Attempt], tasks: dict[str, Task]) -> None:
    """Score again from the raw answers, and refuse if a saved score is out of date."""
    stale = sum(score(tasks[a.task_id], a.raw_answer) != (a.extracted_answer, a.correct)
                for a in attempts)
    if stale:
        raise ValueError(f"{stale} saved scores no longer match their raw answers")
