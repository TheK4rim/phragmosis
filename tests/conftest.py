"""Shared pytest fixtures for the phragmosis Python test-suite."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def find_engine() -> Path | None:
    env = os.environ.get("PHRAGMOSIS_ENGINE")
    candidates = [Path(env)] if env else []
    candidates += [ROOT / "build" / "phragmosis", ROOT / "build" / "phragmosis.exe", ROOT / "build" / "Release" / "phragmosis.exe"]
    for c in candidates:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    found = shutil.which("phragmosis")
    return Path(found) if found else None


@pytest.fixture(scope="session")
def engine_path() -> Path:
    p = find_engine()
    if p is None:
        pytest.skip("phragmosis engine binary not built (set PHRAGMOSIS_ENGINE)")
    return p
