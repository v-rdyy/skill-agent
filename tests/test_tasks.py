"""Splits stay separate, and pool tasks look exactly like final test tasks."""

import json
from collections import Counter

import pytest

from skillagent.tasks import load_split, task_sets
from skillagent.tasks import medcalcbench as medcalc
from skillagent.tasks.base import DEV, FINAL, TRAIN, Task, adapter, normalize, split_path
from skillagent.tasks.splits import divide

SETS = ["logicbench", "medcalcbench"]


def task(i, skill="s", sources=None, question=None):
    q = question or f"question {i}"
    inst = {"instance_id": i, "question": q}
    return Task(i, "x", None, skill, inst, frozenset(sources or {f"text:{i} unique"}))


def test_divide_drops_final_overlap_and_keeps_dev_out_of_train():
    final = [task("f", sources={"note:1"}, question="the FINAL  context. Then a question")]
    pool = [
        task("same-note", sources={"note:1"}),
        task("same-text", sources={"text:the final context."}),
        *(task(f"p{i}", sources={f"note:{100 + i // 2}"}) for i in range(40)),
        task("copy", question="question p0"),
    ]
    train, dev, dropped = divide(pool, final)
    assert not {"same-note", "same-text", "copy"} & set(train + dev)
    assert len(dev) == 10
    notes = {t.task_id: t.sources for t in pool}
    assert not {k for i in dev for k in notes[i]} & {k for i in train for k in notes[i]}
    assert len(train) + len(dev) + sum(dropped.values()) == len(pool)


def test_dev_takes_at_most_a_quarter_of_a_small_skill():
    train, dev, _ = divide([task(f"p{i}") for i in range(16)], [task("f")])
    assert (len(train), len(dev)) == (12, 4)


def test_task_sets_are_found_by_file():
    assert task_sets() == SETS


@pytest.mark.data
@pytest.mark.parametrize("name", SETS)
def test_saved_splits_are_disjoint_and_cover_every_skill(name):
    train, dev, final = (load_split(name, s) for s in (TRAIN, DEV, FINAL))
    ids = [{t.task_id for t in s} for s in (train, dev, final)]
    assert not ids[0] & ids[1] and not ids[0] & ids[2] and not ids[1] & ids[2]
    sources = [set().union(*(t.sources for t in s)) for s in (train, dev, final)]
    assert not sources[0] & sources[1] and not sources[0] & sources[2]
    assert not sources[1] & sources[2]
    skills = {t.skill_id for t in final}
    assert {t.skill_id for t in dev} == skills == {t.skill_id for t in train}


@pytest.mark.data
@pytest.mark.parametrize("name", SETS)
def test_saved_splits_match_the_code_that_makes_them(name):
    module = adapter(name)
    train, dev, _ = divide(module.pool(), module.final())
    assert json.loads(split_path(name, TRAIN).read_text())["task_ids"] == train
    assert json.loads(split_path(name, DEV).read_text())["task_ids"] == dev


@pytest.mark.data
def test_medcalc_copy_matches_v1_2_and_our_format_matches_sr_agents():
    """The SR-Agents test tasks are the v1.2 test rows, and we word training tasks the same."""
    tasks, rows = medcalc.final(), medcalc._rows("medcalc_test.csv")
    assert len(tasks) == len(rows) == 1100
    # Collect names only. A plain assert would print final test answers into public CI logs.
    wrong = []
    for t, row in zip(tasks, rows, strict=True):
        ours = {"question": medcalc.question(row), **medcalc.eval_data(row)}
        theirs = {"question": t.instance["question"], **t.instance["eval_data"]}
        wrong += [(t.task_id, k) for k in ours.keys() | theirs.keys()
                  if ours.get(k) != theirs.get(k)]
    assert not wrong


@pytest.mark.data
def test_logicbench_format_and_counts():
    final = load_split("logicbench", FINAL)
    assert Counter(t.instance["eval_data"]["task_type"] for t in final) == {"BQA": 542, "MCQA": 218}
    assert {t.instance["eval_data"]["answer"] for t in load_split("logicbench", DEV)} == {
        "yes", "no"}
    assert set(final[0].instance) == set(load_split("logicbench", DEV)[0].instance)


@pytest.mark.data
@pytest.mark.parametrize("name", SETS)
def test_no_task_text_is_committed(name):
    """Split files hold ids only. The repo is public and MedCalc-Bench has patient notes."""
    for split in (TRAIN, DEV, FINAL):
        saved = json.loads(split_path(name, split).read_text())
        assert set(saved) == {"task_set", "split", "count", "task_ids"}
        assert all(len(i) < 80 and " " not in i for i in saved["task_ids"])
        assert saved["count"] == len(saved["task_ids"])
    assert normalize(" A  b\n") == "a b"
