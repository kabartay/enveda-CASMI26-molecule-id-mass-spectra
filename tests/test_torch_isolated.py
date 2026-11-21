"""Runs the torch tests in a child process, away from LightGBM's OpenMP runtime (see test_fingerprint_torch)."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.skipif(importlib.util.find_spec("torch") is None, reason="torch not installed")
def test_torch_tests_pass_in_their_own_process() -> None:
    target = Path(__file__).parent / "adapters" / "test_fingerprint_torch.py"
    env = os.environ | {"CASMI_TORCH_TESTS": "1"}
    run = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", str(target)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-2000:]
