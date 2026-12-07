"""Restoring a database backup safely.

A backup chosen in the GUI is checked, copied next to the database and swapped
in at the next start, before any connection to the database is opened. The
replaced database (with its WAL files) is kept as a copy.
"""
from __future__ import annotations

import datetime as _dt
import logging
import shutil
import sqlite3
from pathlib import Path
from typing import Optional

from . import paths

log = logging.getLogger(__name__)

PENDING_NAME = "restore-pending.db"
REQUIRED_TABLES = {"settings", "games", "analyses", "networks", "training_runs"}


def check_backup(path: Path) -> None:
    """Raises ValueError unless ``path`` is an intact phragmosis database."""
    from .db import SCHEMA_VERSION

    try:
        c = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True)
        try:
            ok = c.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
            version = c.execute("PRAGMA user_version").fetchone()[0]
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
        finally:
            c.close()
    except sqlite3.DatabaseError as e:
        raise ValueError(f"not a readable database: {e}") from e
    if not ok:
        raise ValueError("the backup fails SQLite's integrity check")
    if version > SCHEMA_VERSION:
        raise ValueError("the backup was written by a newer phragmosis")
    missing = REQUIRED_TABLES - tables
    if missing:
        raise ValueError("not a phragmosis database (missing tables: " + ", ".join(sorted(missing)) + ")")


def schedule_restore(backup: Path, home: Optional[Path] = None) -> Path:
    check_backup(backup)
    target = (Path(home) if home else paths.data_home()) / PENDING_NAME
    shutil.copy2(backup, target)
    log.info("restore of %s scheduled for the next start", backup)
    return target


def apply_pending_restore(db_path: Optional[Path] = None) -> Optional[Path]:
    """Swaps a scheduled backup in. Returns where the replaced database was kept, if a restore happened."""
    db_path = Path(db_path) if db_path else paths.db_path()
    pending = db_path.parent / PENDING_NAME
    if not pending.exists():
        return None
    try:
        check_backup(pending)
    except ValueError as e:
        log.error("scheduled restore discarded: %s", e)
        pending.unlink(missing_ok=True)
        return None
    stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    kept = db_path.with_name(f"{db_path.name}.before-restore-{stamp}")
    if db_path.exists():
        shutil.move(str(db_path), str(kept))
    for suffix in ("-wal", "-shm"):  # the old WAL belongs to the old database and must not be replayed
        side = db_path.with_name(db_path.name + suffix)
        if side.exists():
            shutil.move(str(side), str(kept.with_name(kept.name + suffix)))
    shutil.move(str(pending), str(db_path))
    log.warning("database restored from a backup; previous database kept as %s", kept)
    return kept
