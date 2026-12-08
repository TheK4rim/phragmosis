"""End-to-end training pipeline: self-play -> train -> quantise -> register -> SPRT.

These tests run the real engine and trainer on a deliberately tiny budget; they
check the mechanics (stages, controls, registry rules), not playing strength.
"""
import json
import time

import psutil
import pytest

from phragmosis.core.db import Database
from phragmosis.training.orchestrator import SessionConfig, SessionError, TrainingSession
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


def test_data_beyond_the_memory_budget_trains_on_the_newest_positions(home, tmp_path, engine_path, monkeypatch):
    import os
    import subprocess

    from phragmosis.training import data, orchestrator

    old, new = tmp_path / "old.bin", tmp_path / "new.bin"
    for path, seed in ((old, 3), (new, 4)):
        subprocess.run([str(engine_path), "datagen", "games=30", "nodes=300", "threads=2", f"seed={seed}", "eval=hce",
                        f"out={path}"], check=True, capture_output=True, timeout=300)
    os.utime(old, (1_000_000, 1_000_000))  # make the ages unambiguous
    assert data.newest_first([tmp_path]) == [new, old]
    have = data.count_records([old, new])
    limit = min(1500, have - 100)
    assert limit >= 500
    monkeypatch.setattr(orchestrator, "positions_for_budget", lambda mb: limit)

    calls = []
    real_run = TrainingSession._run_process

    def spy(self, args, log_name, on_line):
        calls.append(list(map(str, args)))
        return real_run(self, args, log_name, on_line)

    monkeypatch.setattr(TrainingSession, "_run_process", spy)
    events = []
    cfg = SessionConfig(profile="balanced", games=0, hidden=32, epochs=1, batch=512, min_positions=500,
                        use_all_data=False, extra_data=[str(old), str(new)], validate=False, seed=5)
    s = TrainingSession(Database(), engine_path, cfg, on_event=events.append)
    assert "newest" in orchestrator.data_budget_note(cfg, s.plan)
    s.start()
    s.join(timeout=600)
    assert s.state == "finished", [e.data for e in events if e.kind == "error"]
    assert any("training uses the newest" in e.data.get("message", "") for e in events if e.kind == "progress")
    (train_args,) = [a for a in calls if "train" in a[1:2] or "phragmosis.training.torch_trainer" in a]
    assert f"maxpos={limit}" in train_args or str(limit) in train_args
    data_arg = next(a for a in train_args if a.startswith("data="))
    assert data_arg == f"data={new},{old}"  # newest first, so the limit keeps the newest positions
    assert f"positions={limit} " in (s.run_dir / "train.log").read_text()


def test_relative_extra_data_paths_reach_the_trainer_resolved(home, tmp_path, engine_path, monkeypatch):
    """The trainer runs in the run folder: a relative data path must be resolved where it was given."""
    import subprocess

    work = tmp_path / "work"
    (work / "gen").mkdir(parents=True)
    subprocess.run([str(engine_path), "datagen", "games=12", "nodes=300", "threads=2", "seed=9", "eval=hce",
                    f"out={work / 'gen' / 'a.bin'}"], check=True, capture_output=True, timeout=300)
    monkeypatch.chdir(work)
    cfg = SessionConfig(profile="balanced", games=0, hidden=32, epochs=1, batch=256, min_positions=100,
                        use_all_data=False, extra_data=["gen"], validate=False, seed=5)
    assert cfg.extra_data == [str(work / "gen")]
    with pytest.raises(SessionError, match="not found"):
        SessionConfig(extra_data=["no-such-folder"]).validate_values()
    calls = []
    real_run = TrainingSession._run_process

    def spy(self, args, log_name, on_line):
        calls.append(list(map(str, args)))
        return real_run(self, args, log_name, on_line)

    monkeypatch.setattr(TrainingSession, "_run_process", spy)
    events = []
    s = TrainingSession(Database(), engine_path, cfg, on_event=events.append)
    s.start()
    s.join(timeout=600)
    assert s.state == "finished", [e.data for e in events if e.kind == "error"]
    train_args = next(a for a in calls if "train" in a[1:2])
    assert f"data={work / 'gen'}" in train_args


def test_positions_for_budget_matches_the_trainers():
    from phragmosis.training.data import positions_for_budget

    assert positions_for_budget(64) == 0
    assert positions_for_budget(100) == 1 << 20  # 36 MB at 36 bytes per position
    # the trainers refuse when (positions * 36 bytes >> 20) + 64 MB exceeds the budget
    n = positions_for_budget(1000)
    assert ((n * 36) >> 20) + 64 <= 1000
    assert (((n + (1 << 20)) * 36) >> 20) + 64 > 1000
