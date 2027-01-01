import math
import random

import pytest

from skillagent.report import table, wrong_answers
from skillagent.results import FinalSplitError
from skillagent.runner import run
from skillagent.stats import accuracy, paired_difference, t_value, wilson_margin

NONE = {"name": "none", "form": "none", "notes_from": None, "tool": False}
NOTES = {"name": "notes", "form": "notes", "notes_from": "no_calculator_PLACEHOLDER",
         "tool": False}


def reply(request):
    """Right with notes, and right without them only on tasks 0 and 1."""
    text = request["messages"][-1]["content"]
    right = any(x in text for x in ("Relevant Skill", " 0?", " 1?"))
    return "ANSWER: 1" if right else "ANSWER: 9"


def test_t_value():
    for df, exact in ((1, 12.706), (4, 2.776), (18, 2.101), (54, 2.005)):
        assert t_value(df) == pytest.approx(exact, rel=0.01)


def test_margin_matches_the_plain_formula_when_tasks_are_unrelated():
    p, margin = accuracy([i % 2 == 0 for i in range(1000)], ["s"] * 1000,
                         [str(i) for i in range(1000)])
    assert p == 0.5
    assert margin == pytest.approx(1.96 * math.sqrt(0.25 / 1000), rel=0.01)


def test_margin_covers_the_truth_when_skills_differ():
    """Skills drawn with different accuracy: about 95% of intervals should hold the truth."""
    rng, hits = random.Random(0), 0
    for _ in range(400):
        correct, skills = [], []
        for s in range(19):
            rate = rng.choice([0.2, 0.8])
            correct += [rng.random() < rate for _ in range(40)]
            skills += [str(s)] * 40
        p, margin = accuracy(correct, skills, [str(i) for i in range(760)])
        hits += abs(p - 0.5) <= margin
    assert 0.91 < hits / 400 < 0.99


def test_all_correct_still_has_an_error_bar_and_seeds_do_not_shrink_it():
    once = accuracy([True] * 20, ["s"] * 20, [str(i) for i in range(20)])
    thrice = accuracy([True] * 60, ["s"] * 60, [str(i % 20) for i in range(60)])
    assert once == thrice == (1.0, wilson_margin(1.0, 20))
    assert once[1] > 0.05


def test_error_bar_covers_the_truth_near_the_edge():
    """Exact chance that the interval holds the truth, for 20 unrelated tasks."""
    for truth in (0.8, 0.9, 0.95):
        chance = sum(math.comb(20, k) * truth**k * (1 - truth) ** (20 - k) for k in range(21)
                     if abs(k / 20 - truth) <= wilson_margin(k / 20, 20))
        assert chance > 0.94


def test_paired_difference_needs_the_same_tasks():
    skills = {"a": "s", "b": "s", "c": "s"}
    d, m = paired_difference({"a": 0, "b": 0, "c": 1}, {"a": 1, "b": 0, "c": 1}, skills)
    assert d == pytest.approx(1 / 3) and m > 0
    with pytest.raises(ValueError, match="different tasks"):
        paired_difference({"a": 0}, {"b": 0}, skills)


def test_table_shows_counts_bars_and_warnings(home, serve, config):
    store = run(config(serve(reply), arms=[NONE, NOTES], seeds=[0, 1]))
    out = table([store.dir], baseline="none", by_skill=True)
    assert out.index("| none |") < out.index("| notes |")
    none, notes = (next(x for x in out.splitlines() if x.startswith(f"| {n} ")) for n in
                   ("none", "notes"))
    assert none.split(" | ")[3:7:3] == ["33.3", "2"] and none.split(" | ")[5] == "6"
    assert notes.split(" | ")[3] == "100.0" and "+66.7" in notes
    assert "PLACEHOLDER, not a finding" in notes and "PLACEHOLDER" not in none
    assert "| s0 | 3 | 33.3 ±" in out


def test_settings_that_differ_are_shown(home, serve, config):
    server = serve(reply)
    a = run(config(server))
    b = run(config(server, run_id="b",
                   sampling={"temperature": 0.0, "max_tokens": 64, "thinking": False}))
    out = table([a.dir, b.dir])
    assert "temperature=0.7" in out and "temperature=0.0" in out and "max_tokens=" not in out
    c = run(config(server, run_id="c", limit=4))
    with pytest.raises(ValueError, match="different tasks"):
        table([a.dir, c.dir])


def test_notes_and_add_ons_are_named_next_to_the_score(home, serve, config):
    server = serve(reply, models=["qwen3-4b", "qwen3-x", "qwen3-y"])
    (home / "mine").mkdir()
    dirs = []
    for run_id, notes, add_on in (("a", "one", "x"), ("b", "two", "y")):
        for s in ("s0", "s1"):
            (home / "mine" / f"{s}.md").write_text(notes)
        adapters = {s: {"id": f"{add_on}-{s}", "served_name": f"qwen3-{add_on}"}
                    for s in ("s0", "s1")}
        arm = {"name": "both", "form": "both", "notes_from": "mine", "tool": False}
        dirs.append(run(config(server, run_id=run_id, arms=[arm], adapters=adapters)).dir)
    a, b = (x.split(" | ")[-1] for x in table(dirs).splitlines() if "/both" in x)
    assert "notes: mine (" in a and "add-ons for 2 skills, set " in a and a != b
    assert a.split(";")[0] != b.split(";")[0] and a.split(";")[1] != b.split(";")[1]
    assert "notes: no_calculator_PLACEHOLDER;" in table(
        [run(config(server, run_id="c", arms=[NOTES])).dir])


def test_runs_with_one_name_are_not_pooled(home, serve, config):
    a = run(config(serve(reply))).dir
    twin = a.parent.parent / "elsewhere"
    a.rename(twin)
    b = run(config(serve(reply), sampling={"temperature": 0.0, "max_tokens": 64,
                                           "thinking": False})).dir
    with pytest.raises(ValueError, match="must not be pooled"):
        table([twin, b])


def test_wrong_answers_are_random_repeatable_and_complete(home, serve, config):
    store = run(config(serve(reply)))
    out = wrong_answers(store.dir, count=2, seed=1)
    assert out == wrong_answers(store.dir, count=2, seed=1)
    assert "2 of 4 wrong answers, out of 6 attempts" in out
    assert out.count("\n## dev") == 2 and out.count("ANSWER: 9") == 2
    assert out.count("Show your step-by-step calculation") == 2


# Individual final test answers stay out of anything meant for reading.

def test_final_gives_overall_scores_only(home, serve, config, capsys):
    store = run(config(serve(reply), split="final"))
    out = table([store.dir])
    assert "33.3" in out and "final0" not in out and "s0" not in out
    with pytest.raises(FinalSplitError):
        table([store.dir], by_skill=True)
    with pytest.raises(FinalSplitError):
        wrong_answers(store.dir)
    printed = capsys.readouterr()
    assert "final0" not in printed.out + printed.err


def test_final_attempts_relabeled_as_dev_are_refused(home, serve, config):
    store = run(config(serve(reply), split="final"))
    path = store.dir / "manifest.json"
    path.write_text(path.read_text().replace('"split": "final"', '"split": "dev"'))
    with pytest.raises(ValueError, match="another split"):
        wrong_answers(store.dir)
