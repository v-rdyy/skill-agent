from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


@pytest.fixture(autouse=True)
def _home(monkeypatch):
    monkeypatch.setenv("SKILLAGENT_HOME", str(ROOT))


def pytest_collection_modifyitems(items):
    """Skip data tests when the files are missing, except in CI, where that is a failure."""
    import os

    if (ROOT / "data" / "skills.json").exists() or os.environ.get("CI"):
        return
    for item in items:
        if "data" in item.keywords:
            item.add_marker(pytest.mark.skip(reason="run `skillagent fetch` first"))


@pytest.fixture
def serve():
    from fake_server import FakeServer

    servers = []

    def start(*args, **kwargs):
        servers.append(FakeServer(*args, **kwargs))
        return servers[-1]

    yield start
    for s in servers:
        s.close()


@pytest.fixture
def home(tmp_path, monkeypatch):
    """A scratch home with two made-up skills and tasks, so no download is needed."""
    import json

    from skillagent import skills
    from skillagent.tasks import medcalcbench

    def tool(name, body):
        return {"name": name, "description": "", "parameters": {"x": "float"},
                "implementation": f"def {name}(x):\n    {body}"}

    def skill(i, t):
        call = f"TOOL_CALL: {t['name']}(x=1)\nTOOL_RESULT: 2"
        return {"skill_id": f"s{i}", "name": f"Skill {i}", "description": "", "tools": [t],
                "content": f"## Skill {i}\n\nDouble it.\n\n### Calculation Tool\n\n- "
                           f"`{t['name']}(x)`\n\n### Example\n\n{call}\n\nIt is 2."}

    (tmp_path / "data").mkdir()
    (tmp_path / "data" / "skills.json").write_text(json.dumps([
        skill(0, tool("double", "return x * 2")),
        skill(1, tool("needs_import", "import math; return x * 2")),
    ]))

    def tasks(prefix):
        return [medcalcbench.Task(
            f"{prefix}{i}", "medcalcbench", None, f"s{i % 2}",
            {"instance_id": f"{prefix}{i}", "dataset": "medcalcbench", "question": f"{prefix} {i}?",
             "skill_annotations": [f"s{i % 2}"],
             "eval_data": {"answer": "1", "calculator_id": 2, "output_type": "decimal",
                           "lower_limit": "0.95", "upper_limit": "1.05"}},
            frozenset({f"text:{prefix} {i}"})) for i in range(6)]

    monkeypatch.setattr(medcalcbench, "final", lambda: tasks("final"))
    monkeypatch.setattr(medcalcbench, "pool", lambda: tasks("dev") + tasks("train"))
    for split in ("train", "dev", "final"):
        path = tmp_path / "splits" / "medcalcbench" / f"{split}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"task_ids": [f"{split}{i}" for i in range(6)]}))
    monkeypatch.setenv("SKILLAGENT_HOME", str(tmp_path))
    monkeypatch.setenv("SKILLAGENT_CODE_VERSION", "test")
    skills.skills.cache_clear()
    yield tmp_path
    skills.skills.cache_clear()


@pytest.fixture
def config():
    """Settings for a small run. Pass changes as keywords."""
    from skillagent.config import parse_run

    def make(server, **changes):
        raw = {
            "run_id": "r", "task_set": "medcalcbench", "split": "dev", "skills": "all",
            "limit": None, "seeds": [0],
            "arms": [{"name": "none", "form": "none", "notes_from": None, "tool": False}],
            "model": {"name": "Qwen/Qwen3-4B", "version": "abc", "served_name": "qwen3-4b",
                      "api_base": server.url},
            "adapters": {},
            "sampling": {"temperature": 0.7, "max_tokens": 64, "thinking": False},
            "workers": 4, "max_tries": 1,
        }
        return parse_run(raw | changes)

    return make
