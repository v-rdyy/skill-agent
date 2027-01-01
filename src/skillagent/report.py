"""Turn saved attempts into a table, and pick wrong answers to read."""

import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path
from statistics import mean

from skillagent.results import Attempt, RunStore, refuse_final
from skillagent.scoring import rescore
from skillagent.skills import NOTES_SOURCES
from skillagent.stats import accuracy, paired_difference
from skillagent.stream import resolve
from skillagent.tasks import load_split

# Shown next to the number when the rows being compared do not all agree on it.
SETTINGS = ("model", "model_version", "temperature", "max_tokens", "thinking")


def load(run_dirs: list[str | Path]) -> dict[str, list[Attempt]]:
    """Complete, freshly checked attempts by label. All runs must cover the same tasks."""
    rows: dict[str, list[Attempt]] = {}
    covered = set()
    for d in run_dirs:
        store = RunStore(d)
        manifest = store.manifest()
        settings = manifest["settings"]
        order = [arm["name"] for arm in settings["arms"]]
        attempts = sorted(store.complete(), key=lambda a: order.index(a.arm))
        if any(a.split != settings["split"] for a in attempts):
            raise ValueError(f"{d}: some attempts come from another split than the run says")
        content = {}
        if manifest["kind"] == "stream":
            # A stream is one row. Its tasks may be altered, so score each step as it was.
            steps = resolve(settings["task_set"], manifest["items"])
            for a in attempts:
                task, skill = steps[a.step]
                rescore([a], {a.task_id: task})
                content[a.step] = json.dumps([task.instance, skill], sort_keys=True)
        else:
            tasks = {t.task_id: t for t in load_split(settings["task_set"], settings["split"])}
            rescore(attempts, tasks)
        fresh: dict[str, list[Attempt]] = {}
        for a in attempts:
            name = f"policy {settings['policy']}" if manifest["kind"] == "stream" else a.arm
            label = name if len(run_dirs) == 1 else f"{a.run_id}/{name}"
            fresh.setdefault(label, []).append(a)
        if same := fresh.keys() & rows.keys():
            raise ValueError(f"two runs are both called {sorted(same)}. Their attempts must not "
                             "be pooled, so give one another run_id")
        rows |= fresh
        # Two streams can alter a task differently under one name, so compare the content too.
        for r in fresh.values():
            covered.add(frozenset((a.split, a.task_id, a.step, content.get(a.step)) for a in r))
    if len(covered) > 1:
        raise ValueError("these runs cover different tasks, so their scores cannot be compared")
    return rows


def _points(x: float) -> str:
    return f"{100 * x:.1f}"


def _by_task(attempts: list[Attempt]) -> dict[str, float]:
    got = defaultdict(list)
    for a in attempts:
        got[a.task_id if a.step is None else f"{a.task_id}@{a.step}"].append(float(a.correct))
    return {t: mean(v) for t, v in got.items()}


def _fingerprints(run_dirs: list[str | Path]) -> dict[tuple[str, str], str]:
    """What the model was given, by (run id, arm)."""
    manifests = [RunStore(d).manifest() for d in run_dirs]
    return {(m["settings"]["run_id"], arm): sha for m in manifests
            for arm, sha in m.get("skills_sha256", {}).items()}


def sources(attempts: list[Attempt], fingerprints: dict[tuple[str, str], str]) -> list[str]:
    """Which notes and which add-ons produced these attempts."""
    notes = {(a.notes_from, fingerprints.get((a.run_id, a.arm))) for a in attempts
             if a.notes_from}
    # A folder can be edited between runs without changing its name.
    out = [f"notes: {name}" + ("" if name in NOTES_SOURCES or not sha else f" ({sha[:8]})")
           for name, sha in sorted(notes, key=str)]
    add_ons = sorted({(a.skill_id, a.adapter_id) for a in attempts if a.adapter_id})
    if len(add_ons) == 1:
        out.append(f"add-on: {add_ons[0][1]}")
    elif add_ons:
        sha = hashlib.sha256(json.dumps(add_ons).encode()).hexdigest()
        out.append(f"add-ons for {len(add_ons)} skills, set {sha[:8]}")
    return out


def notes_on(attempts: list[Attempt], differing: set[str]) -> list[str]:
    a, out = attempts[0], []
    if changed := sum(x.change is not None for x in attempts):
        out.append(f"{changed} altered tasks")
    out += [f"{s}={getattr(a, s)}" for s in SETTINGS if s in differing]
    if any("PLACEHOLDER" in (x.notes_from or "") for x in attempts):
        out.append("PLACEHOLDER, not a finding")
    if any(x.notes_mention_tool and not x.tool for x in attempts):
        out.append("notes describe a tool that is off")
    for what, n in (("cut off", sum(x.cut_off for x in attempts)),
                    ("with a tool error", sum(x.tool_errors > 0 for x in attempts)),
                    ("with an ignored tool call", sum(x.tool_call_ignored for x in attempts))):
        if n:
            out.append(f"{n} {what}")
    return out


def table(run_dirs: list[str | Path], *, baseline: str | None = None,
          by_skill: bool = False) -> str:
    rows, fingerprints = load(run_dirs), _fingerprints(run_dirs)
    first = next(iter(rows.values()))[0]
    if by_skill:
        refuse_final(first.split, "a per-skill table")
    if baseline is not None and baseline not in rows:
        raise ValueError(f"no setting called {baseline!r}, have {sorted(rows)}")
    differing = {s for s in SETTINGS
                 if len({getattr(a, s) for r in rows.values() for a in r}) > 1}
    versions = {a.code_version for r in rows.values() for a in r}
    skill_of = {k: a.skill_id for r in rows.values() for a in r
                for k in (a.task_id, f"{a.task_id}@{a.step}")}

    head = ["Setting", "Form", "Tool", "Correct %", "± 95%", "Tasks", "Seeds"]
    if baseline is not None:
        head += [f"vs {baseline}", "± 95%"]
    head += ["Prompt tokens", "Output tokens", "Seconds", "Notes"]
    lines = [f"{first.task_set}, {first.split} split", "",
             "| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for label, attempts in rows.items():
        p, margin = accuracy([a.correct for a in attempts], [a.skill_id for a in attempts],
                             [a.task_id for a in attempts])
        tools = {"on" if a.tool else "off" for a in attempts}
        cells = [label, ", ".join(sorted({a.form for a in attempts})),
                 "/".join(sorted(tools)), _points(p),
                 _points(margin), str(len({a.task_id for a in attempts})),
                 str(len({a.seed for a in attempts}))]
        if baseline is not None:
            if label == baseline:
                cells += ["", ""]
            else:
                d, m = paired_difference(_by_task(rows[baseline]), _by_task(attempts), skill_of)
                cells += [f"{100 * d:+.1f}", "n/a" if m is None else _points(m)]
        cells += [f"{mean(a.prompt_tokens for a in attempts):.0f}",
                  f"{mean(a.output_tokens for a in attempts):.0f}",
                  f"{mean(a.seconds for a in attempts):.1f}",
                  "; ".join(sources(attempts, fingerprints) + notes_on(attempts, differing))]
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "Tokens and seconds are averages per attempt. Seconds depend on how many "
              "attempts ran at once.", f"Code version: {', '.join(sorted(versions))}"]

    if by_skill:
        lines += ["", "| Skill | Tasks | " + " | ".join(rows) + " |",
                  "|" + "---|" * (len(rows) + 2)]
        for skill in sorted(set(skill_of.values())):
            cells = []
            for attempts in rows.values():
                mine = [a for a in attempts if a.skill_id == skill]
                p, m = accuracy([a.correct for a in mine], [skill] * len(mine),
                                [a.task_id for a in mine])
                cells.append(f"{_points(p)} ± {_points(m)}")
            n = len({a.task_id for a in mine})
            lines.append(f"| {skill} | {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def _block(text: str) -> str:
    fence = "`" * 4
    while fence in text:
        fence += "`"
    return f"{fence}text\n{text}\n{fence}\n"


def wrong_answers(run_dir: str | Path, *, count: int = 20, seed: int = 0) -> str:
    """Wrong answers picked at random for each setting, with the full prompt and output."""
    manifest = RunStore(run_dir).manifest()
    if manifest["kind"] == "stream":
        steps = resolve(manifest["settings"]["task_set"], manifest["items"])
    refuse_final(manifest["settings"]["split"], "wrong-answer samples")
    out = []
    for label, attempts in load([run_dir]).items():
        wrong = sorted((a for a in attempts if not a.correct),
                       key=lambda a: (a.task_id, a.seed, a.step or 0))
        picked = random.Random(seed).sample(wrong, min(count, len(wrong)))
        tasks = {t.task_id: t for t in load_split(attempts[0].task_set, attempts[0].split)}
        out.append(f"# {label}\n\n{len(picked)} of {len(wrong)} wrong answers, out of "
                   f"{len(attempts)} attempts. Picked at random with seed {seed}.\n")
        for a in picked:
            task = tasks[a.task_id] if a.step is None else steps[a.step][0]
            truth = task.instance["eval_data"]
            flags = "; ".join(notes_on([a], set()))
            out.append(f"## {a.task_id}, {a.skill_id}, seed {a.seed}\n\n"
                       f"Extracted: `{a.extracted_answer}`. Truth: `{truth}`. {flags}\n")
            out += [f"**{m['role']}**\n\n{_block(m['content'])}" for m in a.prompt]
            out.append(f"**output**\n\n{_block(a.transcript or a.raw_answer)}")
    return "\n".join(out)
