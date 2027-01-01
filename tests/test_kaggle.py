"""The Kaggle job file and launcher, without Kaggle."""

import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1] / "kaggle"


def load(path: Path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launch, job_module = load(ROOT / "launch.py"), load(ROOT / "job.py")


@pytest.fixture
def job():
    return launch.read_job(ROOT / "example-job.yaml", "abc123")


def test_sent_job_is_private_and_carries_its_settings(job, tmp_path):
    launch.build(job | {"resume_from": "earlier"}, tmp_path, "someone")
    meta = json.loads((tmp_path / "kernel-metadata.json").read_text())
    assert meta["is_private"] is True
    assert meta["kernel_sources"] == ["someone/skillagent-earlier"]
    sent = load(tmp_path / "main.py").JOB
    assert sent["commit"] == "abc123"
    assert "run_id: example-dev" in sent["steps"][0]["config"]


def test_one_job_cannot_mix_models(tmp_path):
    text = (ROOT.parent / "configs/example-run.yaml").read_text()
    (tmp_path / "a.yaml").write_text(text)
    (tmp_path / "b.yaml").write_text(text.replace("Qwen/Qwen3-4B", "Qwen/Qwen3-8B"))
    (tmp_path / "job.yaml").write_text(
        "{name: x, hours: 1, resume_from: null, packages: [], packages_before: 2026-05-01, "
        "server_args: [], steps: "
        "[{command: run, config: a.yaml}, {command: run, config: b.yaml}]}")
    with pytest.raises(ValueError, match="one model"):
        launch.read_job(tmp_path / "job.yaml", "abc123")


def test_server_offers_every_add_on(job, tmp_path):
    plain = job_module.server_command(Path("/v/bin/python"), job, tmp_path)
    assert "--enable-lora" not in plain
    (tmp_path / "a1").mkdir()
    (tmp_path / "a1/card.json").write_text(
        json.dumps({"served_name": "qwen3-4b-a1", "recipe_options": {"rank": 8}}))
    cmd = job_module.server_command(Path("/v/bin/python"), job, tmp_path)
    assert f"qwen3-4b-a1={tmp_path / 'a1'}" in cmd
    assert cmd[cmd.index("--max-lora-rank") + 1] == "8"


def test_resume_restores_results_and_add_ons(tmp_path):
    old, new = tmp_path / "in/some-kernel", tmp_path / "out"
    for name in ("results/r1/manifest.json", "results/r1/attempts.jsonl", "adapters/a1/card.json"):
        (old / name).parent.mkdir(parents=True, exist_ok=True)
        (old / name).write_text(name)
    assert job_module.restore(tmp_path / "in", new) == ["results/r1", "adapters/a1"]
    assert (new / "results/r1/attempts.jsonl").read_text() == "results/r1/attempts.jsonl"


def test_a_step_is_stopped_before_the_time_limit(job, monkeypatch):
    monkeypatch.setattr(job_module, "JOB", job | {"hours": (job_module.RESERVE + 2) / 3600})
    monkeypatch.setattr(job_module, "START", job_module.time.monotonic())
    with pytest.raises(job_module.OutOfTime):
        job_module.sh(["sleep", "60"])


def test_damaged_or_missing_files_are_refused(tmp_path):
    with pytest.raises(SystemExit, match="job.json"):
        launch.check_files(tmp_path)
    (tmp_path / "results").mkdir()
    (tmp_path / "results/a").write_text("full")
    (tmp_path / "job.json").write_text(json.dumps({"files": job_module.files(tmp_path)}))
    launch.check_files(tmp_path)
    (tmp_path / "results/a").write_text("cut")
    with pytest.raises(SystemExit, match="damaged"):
        launch.check_files(tmp_path)


def test_server_start_gives_up_at_the_time_limit(job, monkeypatch, tmp_path):
    monkeypatch.setattr(job_module, "JOB", job | {"hours": (job_module.RESERVE + 2) / 3600})
    monkeypatch.setattr(job_module, "START", job_module.time.monotonic())
    monkeypatch.setattr(job_module, "OUT", tmp_path)
    monkeypatch.setattr(job_module, "PORT", 1)  # nothing answers here
    monkeypatch.setattr(job_module, "server_command", lambda *a: ["sleep", "60"])
    with pytest.raises(job_module.OutOfTime):
        job_module.start_server(tmp_path, None)


def test_server_restarts_around_training(job, monkeypatch, tmp_path):
    events = []
    steps = [{"name": c, "command": c, "args": []} for c in ("run", "train", "run")]
    monkeypatch.setattr(job_module, "JOB", job | {"steps": steps})
    monkeypatch.setattr(job_module, "OUT", tmp_path / "out")
    monkeypatch.setattr(job_module, "WORK", tmp_path)
    (tmp_path / "repo").mkdir()
    (tmp_path / "out").mkdir()
    monkeypatch.setattr(job_module, "gpus", lambda: "fake")
    monkeypatch.setattr(job_module, "restore", lambda *a: [])
    monkeypatch.setattr(job_module, "install", lambda: tmp_path / "python")
    monkeypatch.setattr(job_module.subprocess, "run",
                        lambda *a, **k: job_module.subprocess.CompletedProcess(a, 0, "", ""))
    monkeypatch.setattr(job_module, "sh", lambda cmd, *a: events.append(cmd[1]))
    monkeypatch.setattr(job_module, "start_server", lambda *a: events.append("start") or "server")
    monkeypatch.setattr(job_module, "stop_server", lambda s: events.append("stop"))
    job_module.work({"steps": []})
    assert events == ["fetch", "start", "run", "stop", "train", "start", "run", "stop"]
