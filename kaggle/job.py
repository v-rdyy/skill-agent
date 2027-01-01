"""Runs on Kaggle. `launch.py` sends this file with JOB filled in, so it uses only the
standard library until its own environment is installed.

Everything worth keeping goes to OUT, which Kaggle saves. Results are written there as each
answer is scored, and a step that would pass the time limit is stopped early, because Kaggle
may drop the files of a session that it has to end itself.
"""

import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
import traceback
import urllib.request
from pathlib import Path

JOB = None  # filled in by launch.py

OUT = Path("/kaggle/working")
INPUT = Path("/kaggle/input")
WORK = Path("/tmp/skillagent")
PORT = 8000
START = time.monotonic()
RESERVE = 300  # seconds kept for stopping the server and saving


class OutOfTime(RuntimeError):
    pass


def time_left() -> float:
    """Seconds until work has to stop so that everything can still be saved."""
    left = JOB["hours"] * 3600 - RESERVE - (time.monotonic() - START)
    if left <= 0:
        raise OutOfTime("stopped at the time limit, resume to finish")
    return left


def sh(cmd: list[str], env: dict | None = None, cwd: Path | None = None) -> None:
    """Run a command, and stop it cleanly when the time limit is near."""
    print("$", " ".join(map(str, cmd)), flush=True)
    left = time_left()
    process = subprocess.Popen([str(c) for c in cmd], env=env, cwd=cwd)
    try:
        code = process.wait(timeout=left)
    except subprocess.TimeoutExpired:
        process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            process.kill()
        raise OutOfTime("stopped at the time limit, resume to finish") from None
    if code:
        raise RuntimeError(f"exit code {code}: {' '.join(map(str, cmd))}")


def restore(source: Path, out: Path) -> list[str]:
    """Copy results and add-ons of the job being resumed. Kaggle mounts them read-only."""
    copied = []
    for marker in ("results/*/manifest.json", "adapters/*/card.json"):
        for found in sorted(source.rglob(marker)):
            folder = found.parent
            target = out / folder.parent.name / folder.name
            if target.exists():
                raise RuntimeError(f"{target} would come from two places")
            target.mkdir(parents=True)
            for f in folder.iterdir():
                shutil.copyfile(f, target / f.name)
            copied.append(f"{folder.parent.name}/{folder.name}")
    return copied


def server_command(python: Path, job: dict, adapters: Path) -> list[str]:
    model = job["model"]
    cmd = [python.parent / "vllm", "serve", model["name"], "--revision", model["version"],
           "--served-model-name", model["served_name"], "--port", PORT,
           "--seed", 0, "--enable-prompt-tokens-details", "--disable-uvicorn-access-log",
           *job["server_args"]]
    cards = [json.loads(p.read_text()) | {"path": str(p.parent)}
             for p in sorted(adapters.glob("*/card.json"))]
    if cards:
        cmd += ["--enable-lora", "--max-lora-rank",
                max(c["recipe_options"]["rank"] for c in cards),
                "--lora-modules", *(f"{c['served_name']}={c['path']}" for c in cards)]
    return [str(c) for c in cmd]


def start_server(python: Path, env: dict) -> subprocess.Popen:
    cmd = server_command(python, JOB, OUT / "adapters")
    print("$", " ".join(cmd), flush=True)
    log_path = OUT / "server.log"
    with open(log_path, "w") as log:
        server = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    give_up = time.monotonic() + min(1200, time_left())
    while time.monotonic() < give_up and server.poll() is None:
        try:
            urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5)
            print(f"server ready after {time.monotonic() - START:.0f} s", flush=True)
            return server
        except OSError:
            time.sleep(3)
    print(log_path.read_text()[-8000:], flush=True)
    stop_server(server)
    time_left()
    raise RuntimeError("the model server did not start, see server.log")


def stop_server(server: subprocess.Popen) -> None:
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(timeout=60)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)


def install() -> Path:
    repo, python = WORK / "repo", WORK / "venv/bin/python"
    repo.mkdir(parents=True)
    sh(["git", "init", "-q", repo])
    sh(["git", "-C", repo, "fetch", "-q", "--depth", "1", JOB["repo"], JOB["commit"]])
    sh(["git", "-C", repo, "checkout", "-q", "FETCH_HEAD"])
    sh(["uv", "venv", "-q", "--python", "3.12", WORK / "venv"])
    pip = ["uv", "pip", "install", "-q", "--python", python,
           "--exclude-newer", JOB["packages_before"]]
    sh([*pip, *JOB["packages"], repo])
    sh([*pip, "--no-deps", "-r", repo / "requirements-upstream.txt"])
    return python


def gpus() -> str:
    try:
        return subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as e:
        raise RuntimeError("Kaggle gave this job no GPU. Check that the account's phone number "
                           "is verified and that GPU hours are left.") from e


def work(report: dict) -> None:
    report["gpus"] = gpus()
    print(report["gpus"], flush=True)
    report["restored"] = restore(INPUT, OUT)
    python = install()
    report["packages"] = subprocess.run(["uv", "pip", "freeze", "--python", str(python)],
                                        capture_output=True, text=True).stdout.splitlines()
    home = WORK / "repo"
    for name in ("results", "adapters"):
        (OUT / name).mkdir(exist_ok=True)
        (home / name).symlink_to(OUT / name)
    env = os.environ | {"SKILLAGENT_HOME": str(home), "SKILLAGENT_CODE_VERSION": JOB["commit"],
                        "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TQDM_MININTERVAL": "30"}
    skillagent = python.parent / "skillagent"
    sh([skillagent, "fetch"], env, home)

    server = None
    try:
        for n, step in enumerate(JOB["steps"]):
            begin = time.monotonic()
            entry = {"step": step["name"], "ok": False}
            report["steps"].append(entry)
            try:
                if step["command"] == "train" and server:
                    # Training needs the GPU, and a server only offers add-ons it started with.
                    stop_server(server)
                    server = None
                if step["command"] == "run" and server is None:
                    server = start_server(python, env)
                args = step["args"]
                if "config" in step:
                    path = WORK / f"step-{n}.yaml"
                    path.write_text(step["config"])
                    args = [path, *args]
                sh([skillagent, step["command"], *args], env, home)
                entry["ok"] = True
            except Exception as e:  # noqa: BLE001  recorded, and later steps still get a turn
                entry["error"] = f"{type(e).__name__}: {e}"
                print(entry["error"], flush=True)
            entry["seconds"] = round(time.monotonic() - begin)
    finally:
        if server:
            stop_server(server)


def files(out: Path) -> dict[str, str]:
    return {str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
            for top in ("results", "adapters") for p in sorted((out / top).rglob("*"))
            if p.is_file()}


def main() -> None:
    report = {"job": JOB, "ok": False, "steps": []}
    try:
        work(report)
        report["ok"] = all(s["ok"] for s in report["steps"])
    except Exception as e:  # noqa: BLE001  a failed job still has to save what it has
        traceback.print_exc()
        report["error"] = f"{type(e).__name__}: {e}"
    report["seconds"] = round(time.monotonic() - START)
    report["files"] = files(OUT)
    (OUT / "job.json").write_text(json.dumps(report, indent=1))
    print("job", "finished" if report["ok"] else "FAILED", json.dumps(report["steps"]), flush=True)


if __name__ == "__main__":
    sys.exit(main())
