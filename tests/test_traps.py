"""One test or more for each known way a run can go wrong without an error."""

import json
import subprocess
import sys

import pytest

from skillagent.client import check_served_name
from skillagent.results import Attempt, RunStore
from skillagent.runner import run
from skillagent.scoring import rescore
from skillagent.skills import Arm, mentions_tool, notes_text, present, skills

NOTES_TOOL = {"name": "nt", "form": "notes", "notes_from": "supplied", "tool": True}
NOTES_ONLY = {"name": "n", "form": "notes", "notes_from": "no_calculator_PLACEHOLDER",
              "tool": False}
WEIGHTS = {"name": "w", "form": "weights", "notes_from": None, "tool": False}


def go(config, server, **changes):
    return run(config(server, **changes), backoff=0)


def user_text(request):
    return request["messages"][-1]["content"]


# 1. The medical notes include a working calculator.

def test_tool_is_a_separate_switch_from_the_notes(home, serve, config):
    call = "TOOL_CALL: double(x=0.5)"
    server = serve(lambda r: "ANSWER: 1.0" if "TOOL_RESULT: 1.0" == user_text(r) else call)
    on = go(config, server, arms=[NOTES_TOOL], skills=["s0"]).complete()
    assert all(a.correct and len(a.calls) == 2 and not a.tool_call_ignored for a in on)

    off = go(config, server, run_id="off", arms=[NOTES_ONLY], skills=["s0"]).complete()
    assert all(not a.correct and len(a.calls) == 1 and a.tool_call_ignored for a in off)


def test_notes_that_describe_a_switched_off_tool_are_marked(home, serve, config):
    arm = NOTES_TOOL | {"tool": False}
    assert all(a.notes_mention_tool and not a.tool
               for a in go(config, serve(), arms=[arm]).complete())
    assert not any(a.notes_mention_tool
                   for a in go(config, serve(), run_id="b", arms=[NOTES_ONLY]).complete())


@pytest.mark.data
def test_every_medical_skill_has_a_tool_and_placeholder_notes_hide_it():
    medical = [s for i, s in skills().items() if i.startswith("medcalcbench")]
    assert len(medical) == 55
    for s in medical:
        assert s["tools"] and mentions_tool(s["content"], s)
        assert not mentions_tool(notes_text(s, "no_calculator_PLACEHOLDER"), s)
    assert not any(s.get("tools") for i, s in skills().items() if i.startswith("logicbench"))


# 2. Thinking mode depends on the model's name.

@pytest.mark.parametrize("name", ["/kaggle/input/qwen3/transformers/4b/1", "medcalcbench_000"])
def test_names_that_lose_the_thinking_setting_are_refused(name, home, serve, config):
    with pytest.raises(ValueError, match="qwen3"):
        check_served_name(name, False)
    server = serve(models=["qwen3-4b", name])
    adapters = {s: {"id": "a", "served_name": name} for s in ("s0", "s1")}
    with pytest.raises(ValueError, match="qwen3"):
        go(config, server, arms=[WEIGHTS], adapters=adapters)
    assert not server.requests


@pytest.mark.parametrize("thinking", [False, True])
def test_every_request_carries_the_same_thinking_setting(thinking, home, serve, config):
    names = ["qwen3-4b", "qwen3-4b-s0", "qwen3-4b-s1"]
    server = serve(models=names)
    go(config, server,
       arms=[NOTES_TOOL, WEIGHTS],
       adapters={s: {"id": s, "served_name": f"qwen3-4b-{s}"} for s in ("s0", "s1")},
       sampling={"temperature": 0.7, "max_tokens": 64, "thinking": thinking})
    assert {r["model"] for r in server.requests} == set(names)
    assert {json.dumps(r["chat_template_kwargs"]) for r in server.requests} == {
        json.dumps({"enable_thinking": thinking})}
    assert {(r["temperature"], r["max_tokens"]) for r in server.requests} == {(0.7, 64)}


# 3. Failed calls count as wrong answers, and are skipped on resume.

@pytest.mark.parametrize("bad", [
    {"status": 500}, None, "", "  \n", {"content": "ANSWER: 1", "usage": None}])
def test_failures_are_never_answers_and_are_retried_on_resume(bad, home, serve, config):
    broken = {"on": True}

    def reply(request):
        return bad if broken["on"] and user_text(request).startswith("dev 3") else "ANSWER: 1"

    server = serve(reply)
    with pytest.raises(SystemExit, match="1 of 6 attempts failed"):
        go(config, server, max_tries=2)
    store = RunStore(home / "results" / "r")
    assert len(store.attempts()) == 5 and len(store.failures()) == 2
    assert all(f.error and f.correct is None and f.task_id == "dev3" for f in store.failures())
    with pytest.raises(ValueError, match="1 of 6 attempts are missing"):
        store.complete()

    broken["on"], before = False, len(server.requests)
    assert all(a.correct for a in go(config, server).complete())
    assert len(server.requests) == before + 1


def test_empty_reply_after_a_tool_result_is_a_failure(home, serve, config):
    """SR-Agents drops this reply and saves the text before it as the answer."""
    server = serve(lambda r: "" if "TOOL_RESULT" in user_text(r)[:11] else
                   "TOOL_CALL: double(x=1)")
    with pytest.raises(SystemExit):
        go(config, server, arms=[NOTES_TOOL], skills=["s0"])
    assert not RunStore(home / "results" / "r").attempts()


def test_a_saved_row_with_an_error_blocks_scoring(home, serve, config):
    store = go(config, serve())
    row = json.loads(store.attempts_path.read_text().splitlines()[0]) | {"error": "x"}
    store.attempts_path.write_text(json.dumps(row) + "\n")
    with pytest.raises(ValueError, match="have an error"):
        store.complete()


# 4. Partial runs look complete.

def test_partial_and_duplicated_runs_are_refused(home, serve, config):
    store = go(config, serve())
    lines = store.attempts_path.read_text().splitlines(keepends=True)
    store.attempts_path.write_text("".join(lines[:-1]))
    with pytest.raises(ValueError, match="1 of 6 attempts are missing"):
        store.complete()
    store.attempts_path.write_text("".join(lines + lines[:1]))
    with pytest.raises(ValueError, match="duplicated"):
        store.complete()


def test_resume_after_a_cut_off_write(home, serve, config):
    server = serve()
    store = go(config, server)
    text = store.attempts_path.read_text()
    store.attempts_path.write_text(text[:-40])
    assert len(go(config, server).complete()) == 6
    assert len(server.requests) == 7


# 5. Scoring does not refresh.

def test_stale_scores_are_refused(home, serve, config):
    cfg = config(serve())
    attempts = run(cfg, backoff=0).complete()
    tasks = {t.task_id: t for t in cfg.tasks()}
    rescore(attempts, tasks)
    attempts[0].raw_answer = "ANSWER: 99"
    with pytest.raises(ValueError, match="1 saved scores"):
        rescore(attempts, tasks)


def test_a_run_cannot_be_resumed_with_other_settings(home, serve, config):
    server = serve()
    go(config, server)
    with pytest.raises(ValueError, match="different .'settings'."):
        go(config, server, sampling={"temperature": 0.0, "max_tokens": 64, "thinking": False})


def test_a_run_cannot_be_resumed_with_edited_notes(home, serve, config):
    (home / "mine").mkdir()
    for s in ("s0", "s1"):
        (home / "mine" / f"{s}.md").write_text("first version")
    server = serve()
    arm = {"name": "m", "form": "notes", "notes_from": "mine", "tool": False}
    store = go(config, server, arms=[arm])
    lines = store.attempts_path.read_text().splitlines(keepends=True)
    store.attempts_path.write_text("".join(lines[:3]))
    (home / "mine" / "s1.md").write_text("second version")
    with pytest.raises(ValueError, match="different .'skills_sha256'."):
        go(config, server, arms=[arm])
    assert len(server.requests) == 6


# 6. No token counts and no seed.

def test_seed_is_sent_and_tokens_are_saved(home, serve, config):
    server = serve(lambda r: "TOOL_CALL: double(x=1)" if len(r["messages"]) == 2 else "ANSWER: 1")
    got = go(config, server, arms=[NOTES_TOOL], skills=["s0"], seeds=[3, 4]).complete()
    assert {r["seed"] for r in server.requests} == {3, 4} == {a.seed for a in got}
    assert all((a.prompt_tokens, a.output_tokens, len(a.calls)) == (200, 14, 2) for a in got)
    assert all(a.seconds > 0 and a.code_version and a.model_version and a.prompt for a in got)


# 7. One model name per run.

def test_one_run_uses_a_different_add_on_per_skill(home, serve, config):
    server = serve(models=["qwen3-4b", "qwen3-4b-a0", "qwen3-4b-a1"])
    adapters = {f"s{i}": {"id": f"a{i}", "served_name": f"qwen3-4b-a{i}"} for i in (0, 1)}
    got = go(config, server, arms=[WEIGHTS, NOTES_ONLY], adapters=adapters).complete()
    for a in got:
        assert a.adapter_id == (f"a{a.skill_id[1]}" if a.arm == "w" else None)
    sent = {(r["model"], user_text(r).split("?")[0][-1]) for r in server.requests
            if "Relevant Skill" not in user_text(r)}
    assert sent == {(f"qwen3-4b-a{i % 2}", str(i)) for i in range(6)}


def test_missing_add_ons_are_found_before_the_run(home, serve, config):
    with pytest.raises(ValueError, match="no adapter listed"):
        go(config, serve(), arms=[WEIGHTS])
    adapters = {f"s{i}": {"id": "a", "served_name": "qwen3-4b-a"} for i in (0, 1)}
    with pytest.raises(ValueError, match="does not offer"):
        go(config, serve(), arms=[WEIGHTS], adapters=adapters)


# 8. Heavy install.

def test_running_and_scoring_work_without_heavy_packages():
    code = (
        "import sys\n"
        "for m in ('torch', 'transformers', 'numpy', 'pandas', 'scipy', 'sympy'):\n"
        "    sys.modules[m] = None\n"
        "import skillagent.cli, skillagent.runner\n"
        "from skillagent.scoring import score\n"
        "from skillagent.tasks import Task\n"
        "inst = {'dataset': 'logicbench', 'question': 'q', 'eval_data': {'answer': 'yes',"
        " 'task_type': 'BQA'}}\n"
        "assert score(Task('t', 'logicbench', 'dev', 's', inst), 'The answer is yes') =="
        " ('yes', True)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# Found while checking the code: calculators that never work in SR-Agents.

def test_tool_errors_are_counted(home, serve, config):
    server = serve(lambda r: "TOOL_CALL: needs_import(x=1)" if len(r["messages"]) == 2
                   else "ANSWER: 1")
    got = go(config, server, arms=[NOTES_TOOL], skills=["s1"]).complete()
    assert all(a.tool_errors == 1 and a.correct for a in got)


@pytest.mark.data
def test_known_broken_calculators():
    """Six of 55 never run their own worked example. Left as is, so scores stay comparable
    with SR-Agents. If this list changes, the setup check must be read again."""
    from sragents.infer.engines.tool_loop import execute_tool, parse_tool_call

    broken = {}
    for i, s in skills().items():
        tools = {t["name"]: t for t in s.get("tools", [])}
        for line in s["content"].splitlines():
            if not line.startswith("TOOL_CALL:"):
                continue
            call = parse_tool_call(line, tools)
            if call is None:
                broken[i] = "never recognized"
                continue
            try:
                execute_tool(tools[call[1]], call[2])
            except ImportError:
                broken[i] = "blocked import"
    assert broken == {
        "medcalcbench_020": "blocked import", "medcalcbench_040": "blocked import",
        "medcalcbench_051": "never recognized", "medcalcbench_052": "blocked import",
        "medcalcbench_053": "blocked import", "medcalcbench_054": "blocked import"}


def test_cut_off_answers_are_marked(home, serve, config):
    server = serve({"content": "ANSWER: 1", "finish_reason": "length"})
    assert all(a.cut_off for a in go(config, server).complete())
    loops = serve("TOOL_CALL: double(x=1)")
    got = go(config, loops, run_id="b", arms=[NOTES_TOOL], skills=["s0"]).complete()
    assert all(a.cut_off and len(a.calls) == 5 and not a.tool_call_ignored for a in got)


def test_arms_refuse_half_settings(home):
    with pytest.raises(ValueError, match="needs notes_from"):
        Arm("a", "notes", None, False)
    with pytest.raises(ValueError, match="does not use"):
        Arm("a", "weights", "supplied", False)
    with pytest.raises(ValueError, match="no tool"):
        present({"skill_id": "x", "name": "x", "content": "c"}, Arm("a", "none", None, True))


def test_attempt_has_every_agreed_field():
    fields = set(Attempt.__dataclass_fields__)
    assert {"run_id", "time", "task_id", "split", "skill_id", "form", "tool", "model",
            "model_version", "adapter_id", "seed", "temperature", "thinking", "prompt_tokens",
            "output_tokens", "seconds", "raw_answer", "extracted_answer", "correct", "error",
            "code_version"} <= fields


def test_long_answers_are_not_timed_out():
    """Timeouts hit long answers first, and those are more often wrong."""
    from skillagent.runner import connect

    assert connect("http://localhost:1/v1").timeout >= 3600
