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
