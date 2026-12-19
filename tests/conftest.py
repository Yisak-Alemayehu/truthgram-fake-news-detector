"""Shared test setup."""

import pytest


@pytest.fixture(autouse=True)
def _no_local_factchecks(monkeypatch, tmp_path):
    """Tests must not depend on a developer's data/raw/haqcheck_*.csv."""
    monkeypatch.setenv("FACTCHECK_PATH", str(tmp_path / "no-factchecks.csv"))
