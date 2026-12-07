"""End-to-end training pipeline: self-play -> train -> quantise -> register -> SPRT.

These tests run the real engine and trainer on a deliberately tiny budget; they
check the mechanics (stages, controls, registry rules), not playing strength.
"""
import json
import time

import psutil
import pytest

from phragmosis.core.db import Database
from phragmosis.training.orchestrator import SessionConfig, TrainingSession
from phragmosis.training.profiles import SafetyLimits
from phragmosis.training.registry import ModelRegistry


@pytest.fixture
def home(tmp_path, monkeypatch):
    monkeypatch.setenv("PHRAGMOSIS_HOME", str(tmp_path / "home"))
    return tmp_path / "home"


def wait_for(cond, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.1)
    return False


def test_full_session_registers_candidate_but_never_promotes(home, engine_path):
    db = Database()
    events = []
    cfg = SessionConfig(profile="performance", games=24, nodes=400, hidden=32, epochs=2, batch=1024,
                        min_positions=500, tc_base=1.0, tc_increment=0.02, max_validation_games=4, seed=7)
    s = TrainingSession(db, engine_path, cfg, on_event=events.append)
    s.start()
    s.join(timeout=600)
    assert s.state == "finished", [e.data for e in events if e.kind == "error"]

    stages = [e.data["stage"] for e in events if e.kind == "stage"]
    assert stages == ["selfplay", "train", "quantize", "register", "validate"]
    metrics = [e.data for e in events if e.kind == "metrics"]
    assert [m["epoch"] for m in metrics] == [1, 2]
    assert all(m["train_loss"] > 0 and m["val_loss"] > 0 for m in metrics)
    assert any(e.kind == "resources" for e in events)

    reg = ModelRegistry(db)
    cand = reg.get(s.result["candidate_id"])
    assert cand["status"] in ("approved", "rejected", "inconclusive")
    assert reg.champion()["path"] is None  # the handcrafted evaluation is still the champion
    v = db.query_one("SELECT * FROM validations WHERE candidate_id = ?", (cand["id"],))
    assert v["wins"] + v["draws"] + v["losses"] == 4
    run = db.query_one("SELECT * FROM training_runs WHERE id = ?", (s.run_id,))
    assert run["status"] == "finished" and json.loads(run["result_json"])["candidate_id"] == cand["id"]
    assert (s.run_dir / "validation.pgn").read_text().count("[Result ") == 4


def test_invalid_config_is_rejected_before_anything_runs(home, engine_path):
    from phragmosis.training.orchestrator import SessionError

    s = TrainingSession(Database(), engine_path, SessionConfig(hidden=48))
    with pytest.raises(SessionError):
        s.start()
    assert s.state == "idle" and s.run_id is None


def test_pause_resume_and_graceful_stop(home, engine_path):
    db = Database()
    cfg = SessionConfig(profile="balanced", games=100000, nodes=3000, validate=False)
    s = TrainingSession(db, engine_path, cfg)
    s.start()
    assert wait_for(lambda: s._proc is not None and s.stage == "selfplay")
    proc = psutil.Process(s._proc.pid)
    time.sleep(1.0)
    s.pause()
    assert s.state == "paused"
    assert wait_for(lambda: proc.status() == psutil.STATUS_STOPPED, 5)
    s.resume()
    assert s.state == "running"
    assert wait_for(lambda: proc.status() != psutil.STATUS_STOPPED, 5)
    s.stop()
    s.join(timeout=60)
    assert s.state == "stopped"
    assert db.query_one("SELECT status FROM training_runs WHERE id = ?", (s.run_id,))["status"] == "stopped"
    data = home / "training-data" / f"selfplay-run{s.run_id:04d}.bin"
    assert data.exists() and data.stat().st_size % 32 == 0  # only complete records
    assert len(ModelRegistry(db).list()) == 1  # no candidate was produced


def test_resource_guard_pauses_and_stops(home, engine_path):
    db = Database()
    events = []
    # A memory floor no machine can satisfy: the guard must pause at once and stop after critical_seconds.
    limits = SafetyLimits(min_available_memory_mb=10**9, critical_seconds=3)
    cfg = SessionConfig(profile="balanced", games=100000, nodes=3000, validate=False)
    s = TrainingSession(db, engine_path, cfg, on_event=events.append, limits=limits)
    s.start()
    s.join(timeout=60)
    assert s.state == "stopped"
    msgs = [e.data["message"] for e in events if e.kind == "safety"]
    assert any("low free memory" in m for m in msgs)
    assert any("persisted" in m for m in msgs)


def test_emergency_stop_kills_children(home, engine_path):
    db = Database()
    cfg = SessionConfig(profile="balanced", games=100000, nodes=3000, validate=False)
    s = TrainingSession(db, engine_path, cfg)
    s.start()
    assert wait_for(lambda: s._proc is not None and s.stage == "selfplay")
    pid = s._proc.pid
    s.emergency_stop()
    s.join(timeout=30)
    assert s.state == "stopped" and s.result.get("emergency")
    assert not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE
