"""SQLite storage with schema migrations, integrity checks and backups."""
from __future__ import annotations

import datetime as _dt
import json
import logging
import sqlite3
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from . import paths

log = logging.getLogger(__name__)

SCHEMA_VERSION = 1

MIGRATIONS: dict[int, str] = {
    1: """
    CREATE TABLE settings (key TEXT PRIMARY KEY, value TEXT NOT NULL);

    CREATE TABLE games (
        id INTEGER PRIMARY KEY,
        source TEXT NOT NULL,              -- 'chesscom', 'local', 'tournament', 'pgn'
        external_id TEXT UNIQUE,           -- e.g. the Chess.com game URL
        username TEXT,                     -- account the game was imported for
        white TEXT, black TEXT, white_elo INTEGER, black_elo INTEGER,
        result TEXT, date TEXT, end_time INTEGER, time_control TEXT, time_class TEXT, rules TEXT,
        eco TEXT, opening TEXT, url TEXT,
        pgn TEXT NOT NULL,
        chesscom_accuracy_white REAL,      -- official Chess.com accuracies, only when the API provides them
        chesscom_accuracy_black REAL,
        imported_at TEXT NOT NULL
    );
    CREATE INDEX games_user ON games(username, end_time);

    CREATE TABLE analyses (
        id INTEGER PRIMARY KEY,
        game_id INTEGER NOT NULL REFERENCES games(id) ON DELETE CASCADE,
        created_at TEXT NOT NULL,
        engine TEXT NOT NULL, network TEXT, limits TEXT NOT NULL, settings_json TEXT NOT NULL,
        white_accuracy REAL, black_accuracy REAL,
        summary_json TEXT
    );
    CREATE TABLE analysis_moves (
        analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
        ply INTEGER NOT NULL,
        san TEXT NOT NULL, uci TEXT NOT NULL, fen_before TEXT NOT NULL,
        eval_before TEXT, eval_after TEXT,           -- JSON: {"cp": int} or {"mate": int}, mover's view
        best_uci TEXT, best_san TEXT, pv TEXT,
        win_before REAL, win_after REAL,
        classification TEXT NOT NULL,
        explanation_json TEXT,
        PRIMARY KEY (analysis_id, ply)
    );

    CREATE TABLE networks (
        id INTEGER PRIMARY KEY,
        name TEXT NOT NULL,
        path TEXT,                          -- NULL for the handcrafted evaluation
        sha256 TEXT UNIQUE,
        hidden INTEGER,
        created_at TEXT NOT NULL,
        parent_id INTEGER REFERENCES networks(id),
        status TEXT NOT NULL,               -- champion, candidate, approved, rejected, inconclusive, archived
        run_id INTEGER REFERENCES training_runs(id),
        train_positions INTEGER, val_loss REAL,
        notes TEXT
    );
    CREATE TABLE network_events (
        id INTEGER PRIMARY KEY,
        network_id INTEGER NOT NULL REFERENCES networks(id),
        ts TEXT NOT NULL, event TEXT NOT NULL, details_json TEXT
    );

    CREATE TABLE training_runs (
        id INTEGER PRIMARY KEY,
        started_at TEXT NOT NULL, finished_at TEXT,
        status TEXT NOT NULL,               -- running, finished, stopped, failed, interrupted
        profile TEXT NOT NULL, config_json TEXT NOT NULL, run_dir TEXT NOT NULL,
        stage TEXT, result_json TEXT
    );

    CREATE TABLE validations (
        id INTEGER PRIMARY KEY,
        candidate_id INTEGER NOT NULL REFERENCES networks(id),
        baseline_id INTEGER NOT NULL REFERENCES networks(id),
        started_at TEXT NOT NULL, finished_at TEXT,
        status TEXT NOT NULL,               -- running, H1, H0, inconclusive, stopped, failed
        time_control TEXT NOT NULL, elo0 REAL, elo1 REAL, alpha REAL, beta REAL,
        wins INTEGER DEFAULT 0, draws INTEGER DEFAULT 0, losses INTEGER DEFAULT 0, pairs_json TEXT,
        llr REAL, elo REAL, elo_low REAL, elo_high REAL, pgn_path TEXT
    );

    CREATE TABLE tournaments (
        id INTEGER PRIMARY KEY, name TEXT NOT NULL, created_at TEXT NOT NULL, status TEXT NOT NULL,
        config_json TEXT NOT NULL, results_json TEXT, pgn_path TEXT
    );

    CREATE TABLE benchmarks (
        id INTEGER PRIMARY KEY, ts TEXT NOT NULL, kind TEXT NOT NULL, engine TEXT NOT NULL, network TEXT,
        threads INTEGER, hash_mb INTEGER, depth INTEGER, nodes INTEGER, nps INTEGER, time_ms INTEGER,
        details_json TEXT
    );

    CREATE TABLE http_cache (
        url TEXT PRIMARY KEY, etag TEXT, last_modified TEXT, fetched_at TEXT NOT NULL,
        status INTEGER NOT NULL, body BLOB
    );
    """,
}


def utcnow() -> str:
    return _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Database:
    """Thread-safe wrapper: one connection per thread, WAL journal."""

    def __init__(self, path: Path | None = None):
        self.path = Path(path) if path else paths.db_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._local = threading.local()
        self.migrate()

    def conn(self) -> sqlite3.Connection:
        c = getattr(self._local, "conn", None)
        if c is None:
            c = sqlite3.connect(self.path, timeout=30)
            c.row_factory = sqlite3.Row
            c.execute("PRAGMA foreign_keys = ON")
            c.execute("PRAGMA journal_mode = WAL")
            c.execute("PRAGMA synchronous = NORMAL")
            self._local.conn = c
        return c

    @contextmanager
    def tx(self) -> Iterator[sqlite3.Connection]:
        c = self.conn()
        try:
            c.execute("BEGIN IMMEDIATE")
            yield c
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise

    def migrate(self) -> None:
        c = self.conn()
        version = c.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise RuntimeError(f"database {self.path} was created by a newer phragmosis (schema {version})")
        for v in range(version + 1, SCHEMA_VERSION + 1):
            log.info("migrating database to schema %d", v)
            with self.tx() as t:
                for stmt in _split_sql(MIGRATIONS[v]):
                    t.execute(stmt)
                t.execute(f"PRAGMA user_version = {v}")

    # ------------------------------------------------------------ helpers
    def execute(self, sql: str, params: tuple | dict = ()) -> sqlite3.Cursor:
        with self.tx() as c:
            return c.execute(sql, params)

    def query(self, sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
        return self.conn().execute(sql, params).fetchall()

    def query_one(self, sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
        return self.conn().execute(sql, params).fetchone()

    def get_setting(self, key: str, default: Any = None) -> Any:
        row = self.query_one("SELECT value FROM settings WHERE key = ?", (key,))
        return json.loads(row["value"]) if row else default

    def set_setting(self, key: str, value: Any) -> None:
        self.execute(
            "INSERT INTO settings(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, json.dumps(value)),
        )

    # ------------------------------------------------------------ safety
    def integrity_ok(self) -> bool:
        row = self.conn().execute("PRAGMA integrity_check").fetchone()
        return bool(row) and row[0] == "ok"

    def backup(self, directory: Path | None = None, keep: int = 10) -> Path:
        directory = Path(directory) if directory else paths.backups_dir()
        directory.mkdir(parents=True, exist_ok=True)
        stamp = _dt.datetime.now().strftime("%Y%m%d-%H%M%S")
        target = directory / f"phragmosis-{stamp}.db"
        dst = sqlite3.connect(target)
        with dst:
            self.conn().backup(dst)
        dst.close()
        backups = sorted(directory.glob("phragmosis-*.db"))
        for old in backups[:-keep] if keep > 0 else []:
            old.unlink(missing_ok=True)
        log.info("database backup written to %s", target)
        return target

    def last_backup_age_hours(self, directory: Path | None = None) -> float | None:
        directory = Path(directory) if directory else paths.backups_dir()
        backups = sorted(directory.glob("phragmosis-*.db"))
        if not backups:
            return None
        return (_dt.datetime.now().timestamp() - backups[-1].stat().st_mtime) / 3600.0

    def close(self) -> None:
        c = getattr(self._local, "conn", None)
        if c is not None:
            c.close()
            self._local.conn = None


def _split_sql(script: str) -> list[str]:
    stmts, cur = [], []
    for line in script.splitlines():
        cur.append(line)
        if line.rstrip().endswith(";"):
            stmt = "\n".join(cur).strip()
            if stmt.strip(";").strip():
                stmts.append(stmt)
            cur = []
    rest = "\n".join(cur).strip()
    if rest:
        stmts.append(rest)
    return stmts
