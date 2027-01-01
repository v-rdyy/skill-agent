import json

import pytest

from skillagent import policies
from skillagent.config import Adapter, Model, Sampling
from skillagent.report import table, wrong_answers
from skillagent.skills import Arm
from skillagent.stream import StreamConfig, load_stream_config, run_stream

ARMS = [Arm("none", "none", None, False), Arm("notes", "notes", "supplied", False),
        Arm("weights", "weights", None, False)]


@pytest.fixture
def stream(home, serve):
    def make(items, policy="always_none", reply="ANSWER: 1", server=None, run_id="st"):
        (home / "s.jsonl").write_text("".join(json.dumps(i) + "\n" for i in items))
        server = server or serve(reply, models=["qwen3-4b", "qwen3-4b-a"])
        return StreamConfig(
            run_id=run_id, task_set="medcalcbench", stream="s.jsonl", policy=policy,
            policy_options={}, seed=0, arms=ARMS,
            model=Model("Qwen/Qwen3-4B", "abc", "qwen3-4b", server.url),
            adapters={s: Adapter("a", "qwen3-4b-a") for s in ("s0", "s1")},
            sampling=Sampling(0.7, 64, False), max_tries=1), server
    return make


class Spy:
    """Records what it is shown."""

    def __init__(self, form="none"):
        self.form, self.seen = form, []

    def choose(self, skill_id, history):
        self.seen.append((skill_id, history))
        return self.form


@pytest.mark.parametrize("form", ["none", "notes", "weights"])
def test_example_policies(form, stream):
    cfg, _ = stream([{"task_id": "dev1"}, {"task_id": "dev0"}], policy=f"always_{form}")
    got = run_stream(cfg, backoff=0).complete()
    assert [(a.step, a.task_id, a.form) for a in got] == [(0, "dev1", form), (1, "dev0", form)]


def test_policy_sees_only_earlier_dev_attempts_of_that_skill(stream, monkeypatch):
    spy = Spy()
    monkeypatch.setattr("skillagent.stream.load_policy", lambda *a: spy)
    cfg, _ = stream([{"task_id": "dev0"}, {"task_id": "dev1"},
                     {"task_id": "dev2", "change": "c", "instance": {"eval_data": {}}},
                     {"task_id": "dev0"}])
    run_stream(cfg, backoff=0)
    assert [[a.task_id for a in h] for _, h in spy.seen] == [[], [], ["dev0"], ["dev0", "dev2"]]
    assert all(a.split == "dev" and a.change is None for _, h in spy.seen for a in h)


@pytest.mark.parametrize("split", ["final", "train", None])
def test_final_attempts_cannot_reach_a_policy(split, stream):
    cfg, _ = stream([{"task_id": "dev0"}])
    attempt = run_stream(cfg, backoff=0).attempts()[0]
    attempt.split = split
    with pytest.raises(ValueError, match="only see dev"):
        policies.History().add(attempt)


@pytest.mark.parametrize("task_id", ["final0", "train0"])
def test_streams_take_dev_tasks_only(task_id, stream):
    cfg, server = stream([{"task_id": task_id}])
    with pytest.raises(ValueError, match="not a dev task"):
        run_stream(cfg)
    assert not server.requests


def test_a_task_can_change_partway_and_is_scored_against_the_change(stream):
    change = {"question": "new wording?",
              "eval_data": {"answer": "5", "lower_limit": "5", "upper_limit": "5"}}
    cfg, server = stream([{"task_id": "dev0"},
                          {"task_id": "dev0", "change": "answer-moved", "instance": change,
                           "skill": {"content": "new notes"}}], policy="always_notes")
    store = run_stream(cfg, backoff=0)
    assert [(a.correct, a.change) for a in store.complete()] == [
        (True, None), (False, "answer-moved")]
    text = server.requests[1]["messages"][-1]["content"]
    assert "new wording?" in text and "new notes" in text
    out = table([store.dir])
    assert "| policy always_notes | notes | off | 50.0 |" in out and "1 altered tasks" in out
    assert "'answer': '5'" in wrong_answers(store.dir)


def test_stream_stops_on_failure_and_resumes_without_repeating(stream):
    broken = {"on": True}

    def reply(r):
        return {"status": 500} if broken["on"] and "dev 1?" in str(r) else "ANSWER: 1"

    cfg, server = stream([{"task_id": f"dev{i}"} for i in range(3)], reply=reply)
    with pytest.raises(SystemExit, match="step 1 failed"):
        run_stream(cfg, backoff=0)
    assert len(server.requests) == 2
    broken["on"] = False
    assert len(run_stream(cfg, backoff=0).complete()) == 3
    assert len(server.requests) == 4


def test_resume_refuses_a_policy_that_changed_its_mind(stream, monkeypatch):
    cfg, _ = stream([{"task_id": "dev0"}])
    run_stream(cfg, backoff=0)
    monkeypatch.setattr("skillagent.stream.load_policy", lambda *a: Spy("notes"))
    with pytest.raises(ValueError, match="now says"):
        run_stream(cfg, backoff=0)


def test_two_policies_on_one_stream_can_be_compared(stream):
    items = [{"task_id": "dev0"}, {"task_id": "dev1"}, {"task_id": "dev0"}]
    a, server = stream(items, reply=lambda r: "ANSWER: 1" if "Relevant" in str(r) else "ANSWER: 3")
    b, _ = stream(items, policy="always_notes", server=server, run_id="st2")
    dirs = [run_stream(c, backoff=0).dir for c in (a, b)]
    assert "+100.0" in table(dirs, baseline="st/policy always_none")


def test_streams_that_alter_a_task_differently_are_not_compared(stream):
    dirs, server = [], None
    for run_id, answer in (("st", "1"), ("st2", "5")):
        cfg, server = stream([{"task_id": "dev0", "change": "same-name", "instance": {
            "eval_data": {"answer": answer, "lower_limit": answer, "upper_limit": answer}}}],
            server=server, run_id=run_id)
        dirs.append(run_stream(cfg, backoff=0).dir)
    with pytest.raises(ValueError, match="different tasks"):
        table(dirs)


def test_altered_tasks_need_a_name_and_known_keys(stream):
    for item, message in (({"task_id": "dev0", "instance": {}}, "needs a name"),
                          ({"task_id": "dev0", "x": 1}, "unknown keys"),
                          ({"task_id": "dev0", "change": "c", "instance": {"dataset": "y"}},
                           "cannot change")):
        with pytest.raises(ValueError, match=message):
            run_stream(stream([item])[0])


def test_policies_are_found_by_file():
    assert policies.policies() == ["always_none", "always_notes", "always_weights"]


@pytest.mark.data
def test_example_configs_load():
    from pathlib import Path

    from skillagent.config import load_run
    from skillagent.stream import read_items, resolve

    root = Path(__file__).parent.parent
    assert len(load_run(root / "configs/example-run.yaml").tasks()) == 50
    cfg = load_stream_config(root / "configs/example-stream.yaml")
    assert len(resolve(cfg.task_set, read_items(root / cfg.stream))) == 5
