"""Start a job on Kaggle, watch it, and bring its files back.

    uv run python kaggle/launch.py push my-job.yaml
    uv run python kaggle/launch.py status my-job
    uv run python kaggle/launch.py fetch my-job --to <private folder>

A job file looks like kaggle/example-job.yaml. Jobs are always private: saved attempts hold
patient notes and final test answers, so never put the fetched files in this repo.

Kaggle's tool signs in the usual way. Where a proxy adds the real token to each request, set
KAGGLE_USERNAME to the account and KAGGLE_KEY to any dummy value. KAGGLE_API_TOKEN does not
work there, because the tool sends that one in the body of a request as well.
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
REPO_URL = "https://github.com/v-rdyy/skill-agent"
KAGGLE = ["uvx", "kaggle@2.2.6"]
KEYS = {"name", "hours", "resume_from", "packages", "packages_before",
        "server_args", "steps"}
COMMANDS = {"run", "train", "placeholder-examples", "table"}


def owner() -> str:
    if name := os.environ.get("KAGGLE_USERNAME"):
        return name
    raise SystemExit("set KAGGLE_USERNAME to the Kaggle account")


def slug(name: str) -> str:
    return f"skillagent-{name}"


def kaggle(*args) -> str:
    done = subprocess.run([*KAGGLE, *map(str, args)], capture_output=True, text=True)
    if done.returncode:
        raise SystemExit(f"kaggle {args[0]} {args[1]} failed:\n{done.stdout}{done.stderr}")
    return done.stdout


def pushed_commit() -> str:
    """Kaggle downloads the code from GitHub, so it has to be there, and be what ran."""
    def git(*args):
        return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True,
                              text=True).stdout.strip()

    if git("status", "--porcelain"):
        raise SystemExit("commit your changes first, the job runs a commit")
    if not git("branch", "-r", "--contains", "HEAD"):
        raise SystemExit("push this commit first, Kaggle downloads it from GitHub")
    return git("rev-parse", "HEAD")


def read_job(path: Path, commit: str) -> dict:
    """The job file with its configs pasted in, checked before any GPU time is spent."""
    job = yaml.safe_load(path.read_text())
    if set(job) != KEYS:
        raise ValueError(f"{path}: needs exactly the keys {sorted(KEYS)}")
    models, steps = [], []
    for step in job["steps"]:
        if step["command"] not in COMMANDS:
            raise ValueError(f"unknown command {step['command']!r}, have {sorted(COMMANDS)}")
        step = {"args": [], **step}
        if "config" in step:
            text = (path.parent / step["config"]).read_text()
            if step["command"] == "run":
                from skillagent.config import parse_run

                models.append(parse_run(yaml.safe_load(text)).model)
            step["config"] = text
        steps.append({"name": step["command"], **step})
    if len(set(models)) > 1:
        raise ValueError("all runs in one job share one model server, so one model")
    model = models[0] if models else None
    return job | {
        "packages_before": str(job["packages_before"]),
        "steps": steps, "commit": commit, "repo": REPO_URL,
        "model": model and {"name": model.name, "version": model.version,
                            "served_name": model.served_name},
    }


def build(job: dict, folder: Path, user: str) -> None:
    source = (REPO / "kaggle/job.py").read_text()
    blank = "JOB = None  # filled in by launch.py"
    if source.count(blank) != 1:
        raise RuntimeError("kaggle/job.py has no place for the job")
    (folder / "main.py").write_text(
        source.replace(blank, f"JOB = json.loads({json.dumps(job)!r})"))
    (folder / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{slug(job['name'])}", "title": slug(job["name"]), "code_file": "main.py",
        "language": "python", "kernel_type": "script", "is_private": True, "enable_gpu": True,
        "enable_internet": True, "dataset_sources": [], "competition_sources": [],
        "model_sources": [],
        "kernel_sources": [f"{user}/{slug(job['resume_from'])}"] if job["resume_from"] else [],
    }, indent=1))


def push(args) -> None:
    job = read_job(args.job, pushed_commit())
    with tempfile.TemporaryDirectory() as tmp:
        build(job, Path(tmp), owner())
        print(kaggle("kernels", "push", "-p", tmp, "--accelerator", "NvidiaTeslaT4",
                     "-t", int(job["hours"] * 3600)))


def status(args) -> None:
    print(kaggle("kernels", "status", f"{owner()}/{slug(args.name)}"))


def check_files(folder: Path) -> dict:
    """The report the job wrote, after checking that every file it lists arrived intact."""
    path = folder / "job.json"
    if not path.exists():
        raise SystemExit("the job saved no job.json, so it was cut off or never started. Read "
                         "its log on Kaggle.")
    report = json.loads(path.read_text())
    for name, sha in report["files"].items():
        f = folder / name
        if not f.is_file() or hashlib.sha256(f.read_bytes()).hexdigest() != sha:
            raise SystemExit(f"{name} is missing or damaged, fetch again")
    return report


def fetch(args) -> None:
    target = args.to / args.name
    if target.resolve().is_relative_to(REPO):
        raise SystemExit("this repo is public, pick a private folder")
    with tempfile.TemporaryDirectory() as tmp:
        kaggle("kernels", "output", f"{owner()}/{slug(args.name)}", "-p", tmp, "--page-size", 200)
        report = check_files(Path(tmp))
        shutil.copytree(tmp, target, dirs_exist_ok=True, copy_function=shutil.copyfile)
    print(f"{len(report['files'])} files in {target}, job {'ok' if report['ok'] else 'FAILED'} "
          f"after {report['seconds']} s")
    for step in report["steps"]:
        print(" ", step)
    if "error" in report:
        print(report["error"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("push", help="start a job")
    p.add_argument("job", type=Path)
    p.set_defaults(func=push)
    p = sub.add_parser("status", help="is it running, finished or failed")
    p.add_argument("name")
    p.set_defaults(func=status)
    p = sub.add_parser("fetch", help="download and check its files")
    p.add_argument("name")
    p.add_argument("--to", type=Path, required=True)
    p.set_defaults(func=fetch)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
