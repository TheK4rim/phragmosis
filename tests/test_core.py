"""Crash recovery, backups and benchmark parsing."""
from __future__ import annotations

import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PHRAGMOSIS_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def test_backup_restore_roundtrip(home):
    from phragmosis.core.backup import apply_pending_restore, schedule_restore
    from phragmosis.core.db import Database

    db = Database()
    db.set_setting("marker", "before")
    backup = db.backup()
    db.set_setting("marker", "after")
    db.close()
    schedule_restore(backup)
    kept = apply_pending_restore()
    assert kept is not None and kept.exists()
    db = Database()
    assert db.get_setting("marker") == "before"
    db.close()
    assert apply_pending_restore() is None  # nothing pending any more


def test_restore_rejects_foreign_or_damaged_files(home, tmp_path):
    from phragmosis.core.backup import schedule_restore

    other = tmp_path / "other.db"
    c = sqlite3.connect(other)
    c.execute("CREATE TABLE x (a)")
    c.commit()
    c.close()
    with pytest.raises(ValueError, match="not a phragmosis database"):
        schedule_restore(other)
    junk = tmp_path / "junk.db"
    junk.write_bytes(b"this is not sqlite" * 100)
    with pytest.raises(ValueError):
        schedule_restore(junk)


def test_session_marker_detects_crash(home):
    from phragmosis.core import paths
    from phragmosis.core.logging_setup import SessionMarker

    with SessionMarker() as m:
        assert not m.previous_crashed and m.other_instance is None
    assert not (paths.data_home() / "session.lock").exists()
    (paths.data_home() / "session.lock").write_text("999999")  # a process that is gone
    with SessionMarker() as m:
        assert m.previous_crashed


def test_session_marker_respects_a_running_instance(home):
    from phragmosis.core import paths
    from phragmosis.core.logging_setup import SessionMarker

    # a live process whose command line mentions phragmosis
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "phragmosis"])
    try:
        lock = paths.data_home() / "session.lock"
        lock.write_text(str(proc.pid))
        with SessionMarker() as m:
            assert m.other_instance == proc.pid
        assert lock.read_text() == str(proc.pid)  # left untouched
    finally:
        proc.kill()
        proc.wait()


def test_interrupted_runs_are_marked(home):
    from phragmosis.core import paths
    from phragmosis.core.db import Database, utcnow
    from phragmosis.training.orchestrator import recover_interrupted_runs

    db = Database()
    run_dir = paths.runs_dir() / "run-0001"
    run_dir.mkdir(parents=True)
    (run_dir / "session.json").write_text(json.dumps({"pid": 999999}))
    db.execute("INSERT INTO training_runs(started_at, status, profile, config_json, run_dir) VALUES (?, 'running', "
               "'balanced', '{}', ?)", (utcnow(), str(run_dir)))
    proc = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)", "phragmosis"])
    try:
        live = paths.runs_dir() / "run-0002"
        live.mkdir()
        (live / "session.json").write_text(json.dumps({"pid": proc.pid}))
        db.execute("INSERT INTO training_runs(started_at, status, profile, config_json, run_dir) VALUES (?, 'running', "
                   "'balanced', '{}', ?)", (utcnow(), str(live)))
        assert recover_interrupted_runs(db) == [1]
        rows = {r["id"]: r["status"] for r in db.query("SELECT id, status FROM training_runs")}
        assert rows == {1: "interrupted", 2: "running"}  # the live owner's run is left alone
    finally:
        proc.kill()
        proc.wait()
    db.close()


def test_parse_bench_output():
    from phragmosis.tournament.benchmark import BenchError, parse_bench_output, thread_counts

    text = ("Position 1/2: e2e4 (cp 20, 100 nodes)\nPosition 2/2: d2d4 (cp 10, 50 nodes)\n\n"
            "===========================\nTotal time (ms) : 12\nNodes searched  : 150\nNodes/second    : 12500\n")
    assert parse_bench_output(text) == {"time_ms": 12, "nodes": 150, "nps": 12500, "positions": 2}
    with pytest.raises(BenchError):
        parse_bench_output("garbage")
    assert thread_counts(8) == [1, 2, 4, 8] and thread_counts(12) == [1, 2, 4, 8, 12]


def test_engine_bench_signature_is_deterministic(engine_path):
    from phragmosis.tournament.benchmark import run_engine_bench

    a = run_engine_bench(engine_path, depth=6, threads=1, hash_mb=16, eval_file="<hce>")
    b = run_engine_bench(engine_path, depth=6, threads=1, hash_mb=16, eval_file="<hce>")
    assert a.nodes == b.nodes > 0 and a.positions == 41


def test_cli_version():
    out = subprocess.run([sys.executable, "-m", "phragmosis", "--version"], capture_output=True, text=True,
                         cwd=Path(__file__).resolve().parents[1], env=dict(os.environ), timeout=60)
    assert out.returncode == 0 and out.stdout.startswith("phragmosis ")


def test_engine_command_line_search_runs_to_its_limit(engine_path):
    """'phragmosis go depth 8' must search to depth 8, not stop at once when the program quits."""
    out = subprocess.run([str(engine_path), "go", "depth", "8"], capture_output=True, text=True, timeout=120).stdout
    assert any(line.startswith("info depth 8 ") for line in out.splitlines())
    assert out.strip().splitlines()[-1].startswith("bestmove ")
