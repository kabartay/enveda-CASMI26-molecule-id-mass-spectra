"""Shared fixtures. Tests marked ``data`` skip when the competition files are absent."""

from pathlib import Path

import pytest

DATA = Path("data/raw")


@pytest.fixture
def data_dir() -> Path:
    if not (DATA / "test.parquet").exists():
        pytest.skip("competition data not downloaded")
    return DATA
