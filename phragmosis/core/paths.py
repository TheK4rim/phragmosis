"""File-system locations used by phragmosis."""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

APP_NAME = "phragmosis"
REPO_ROOT = Path(__file__).resolve().parents[2]


def data_home() -> Path:
    """Per-user data directory (override with PHRAGMOSIS_HOME)."""
    env = os.environ.get("PHRAGMOSIS_HOME")
    if env:
        base = Path(env)
    elif sys.platform.startswith("win"):
        base = Path(os.environ.get("APPDATA", Path.home() / "AppData" / "Roaming")) / APP_NAME
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support" / APP_NAME
    else:
        base = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share")) / APP_NAME
    base.mkdir(parents=True, exist_ok=True)
    return base


def subdir(name: str) -> Path:
    p = data_home() / name
    p.mkdir(parents=True, exist_ok=True)
    return p


def db_path() -> Path:
    return data_home() / "phragmosis.db"


def logs_dir() -> Path:
    return subdir("logs")


def backups_dir() -> Path:
    return subdir("backups")


def networks_store() -> Path:
    return subdir("networks")


def runs_dir() -> Path:
    return subdir("runs")


def training_data_dir() -> Path:
    return subdir("training-data")


def pgn_dir() -> Path:
    return subdir("pgn")


def engine_candidates() -> list[Path]:
    exe = "phragmosis.exe" if sys.platform.startswith("win") else "phragmosis"
    out = []
    env = os.environ.get("PHRAGMOSIS_ENGINE")
    if env:
        out.append(Path(env))
    out += [
        REPO_ROOT / "build" / exe,
        REPO_ROOT / "build" / "Release" / exe,
        REPO_ROOT / "build-release" / exe,
        Path(sys.executable).parent / exe,
    ]
    found = shutil.which(exe)
    if found:
        out.append(Path(found))
    return out


def find_engine(configured: str | None = None) -> Path | None:
    candidates = ([Path(configured)] if configured else []) + engine_candidates()
    for c in candidates:
        if c and c.is_file() and os.access(c, os.X_OK):
            return c.resolve()
    return None


def assets_dir() -> Path:
    """Logo, icons and the piece set (shipped inside the package)."""
    return Path(__file__).resolve().parents[1] / "assets"


def shipped_networks_dir() -> Path | None:
    """The networks/ folder of a source checkout (networks published with the repository), if there is one."""
    d = Path(__file__).resolve().parents[2] / "networks"
    return d if d.is_dir() else None
