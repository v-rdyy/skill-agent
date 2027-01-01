"""Policies decide which form a skill uses now.

To add one, put a file in this folder with a class called Policy:

    class Policy:
        def __init__(self, **options): ...      # from the stream config
        def choose(self, skill_id, history): ...  # returns none, notes, weights or both

history is a tuple of saved attempts for that skill, oldest first. It only ever holds
development attempts. choose() must depend on nothing but its arguments and options, because
a resumed stream asks again and stops if the answers changed.
"""

import dataclasses
import importlib
import pkgutil
from typing import Protocol

from skillagent.results import Attempt
from skillagent.skills import FORMS
from skillagent.tasks.base import DEV


class Policy(Protocol):
    def choose(self, skill_id: str, history: tuple[Attempt, ...]) -> str: ...


class History:
    """Past attempts by skill. The only way a policy gets to see results."""

    def __init__(self):
        self._by_skill: dict[str, list[Attempt]] = {}

    def add(self, attempt: Attempt) -> None:
        if attempt.split != DEV:
            raise ValueError(f"a policy may only see dev attempts, got {attempt.split!r}")
        # The change label says when a task was altered. That is for analysis afterwards.
        seen = dataclasses.replace(attempt, change=None)
        self._by_skill.setdefault(attempt.skill_id, []).append(seen)

    def of(self, skill_id: str) -> tuple[Attempt, ...]:
        return tuple(dataclasses.replace(a) for a in self._by_skill.get(skill_id, []))


def policies() -> list[str]:
    return sorted(m.name for m in pkgutil.iter_modules(__path__))


def load_policy(name: str, options: dict) -> Policy:
    if name not in policies():
        raise ValueError(f"unknown policy {name!r}, have {policies()}")
    return importlib.import_module(f"{__name__}.{name}").Policy(**options)


def choose(policy: Policy, skill_id: str, history: History) -> str:
    form = policy.choose(skill_id, history.of(skill_id))
    if form not in FORMS:
        raise ValueError(f"the policy returned {form!r}, expected one of {FORMS}")
    return form
