"""Shared pytest fixtures: keep tests independent of the invoking directory."""

from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def _run_from_repo_root(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests read ``heart.csv`` by relative path, so pin the working directory."""
    monkeypatch.chdir(REPO_ROOT)
