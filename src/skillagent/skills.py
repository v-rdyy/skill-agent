"""Skills, and the four forms a skill can take in front of the model.

A form says where the skill lives: nowhere, in notes, in weights, or both. The calculator
tool is a separate switch, because the notes that ship with MedCalc-Bench include one.
"""

import functools
import json
import re
from dataclasses import dataclass
from pathlib import Path

from skillagent.fetch import SKILLS_FILE
from skillagent.paths import data_dir, home

NONE, NOTES, WEIGHTS, BOTH = "none", "notes", "weights", "both"
FORMS = (NONE, NOTES, WEIGHTS, BOTH)


@dataclass(frozen=True)
class Arm:
    """One setting to run: a form, which notes, and whether the tool runs."""

    name: str
    form: str
    notes_from: str | None  # a name in NOTES_SOURCES, or a folder of <skill_id>.md files
    tool: bool

    def __post_init__(self):
        if self.form not in FORMS:
            raise ValueError(f"arm {self.name!r}: form must be one of {FORMS}, got {self.form!r}")
        if not isinstance(self.tool, bool):
            raise ValueError(f"arm {self.name!r}: tool must be true or false")
        if self.uses_notes and not self.notes_from:
            raise ValueError(f"arm {self.name!r}: form {self.form!r} needs notes_from")
        if not self.uses_notes and self.notes_from:
            raise ValueError(f"arm {self.name!r}: form {self.form!r} does not use notes_from")

    @property
    def uses_notes(self) -> bool:
        return self.form in (NOTES, BOTH)

    @property
    def uses_weights(self) -> bool:
        return self.form in (WEIGHTS, BOTH)


@functools.cache
def skills() -> dict[str, dict]:
    path = data_dir() / SKILLS_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run `skillagent fetch`")
    return {s["skill_id"]: s for s in json.loads(path.read_text())}


def mentions_tool(text: str, skill: dict) -> bool:
    """True if the text tells the model about a tool it can call."""
    names = [t["name"] for t in skill.get("tools", [])]
    return "TOOL_CALL" in text or "TOOL_RESULT" in text or any(n in text for n in names)


def without_calculator(skill: dict) -> str:
    """PLACEHOLDER notes: the supplied notes with every mention of the calculator cut.

    For plumbing tests only. Do not report scores from these notes as findings.
    """
    text = skill["content"]
    text = re.sub(r"^### Calculation Tools?\n.*?(?=^#+ |\Z)", "", text, flags=re.S | re.M)
    text = re.sub(r"^TOOL_(CALL|RESULT):.*\n?", "", text, flags=re.M)
    text = re.sub(r"^.*\bthe tool returns\b.*\n?", "", text, flags=re.M)
    if mentions_tool(text, skill):
        raise RuntimeError(f"{skill['skill_id']}: notes still mention the calculator")
    return text


NOTES_SOURCES = {
    "supplied": lambda skill: skill["content"],
    "no_calculator_PLACEHOLDER": without_calculator,
}


def notes_text(skill: dict, notes_from: str) -> str:
    if notes_from in NOTES_SOURCES:
        return NOTES_SOURCES[notes_from](skill)
    path = Path(home() / notes_from) / f"{skill['skill_id']}.md"
    if not path.is_file():
        raise ValueError(f"no notes at {path}, and {notes_from!r} is not one of "
                         f"{sorted(NOTES_SOURCES)}")
    return path.read_text()


def present(skill: dict, arm: Arm) -> list[dict]:
    """The skill as SR-Agents expects it: notes become prompt text, tools become callable.

    With the tool on and no notes, nothing in the prompt announces the tool. It still runs if
    the model calls it.
    """
    if arm.tool and not skill.get("tools"):
        raise ValueError(f"arm {arm.name!r}: {skill['skill_id']} has no tool to switch on")
    if not arm.uses_notes and not arm.tool:
        return []
    content = notes_text(skill, arm.notes_from) if arm.uses_notes else ""
    if arm.uses_notes and not content.strip():
        raise ValueError(f"arm {arm.name!r}: notes for {skill['skill_id']} are empty")
    out = {"skill_id": skill["skill_id"], "name": skill["name"], "content": content}
    if arm.tool:
        out["tools"] = skill["tools"]
    return [out]
