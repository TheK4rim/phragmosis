"""Training sessions: self-play -> training -> quantisation -> validation.

A session runs in a background thread and reports structured events through a
callback. It is only ever created by an explicit, confirmed user action (the
TRAIN dialog in the GUI, or the command line with --yes); nothing in
phragmosis starts one implicitly.

Stages
  1. selfplay   the engine's "datagen" plays games with the current champion
  2. train      C++ trainer (CPU) or PyTorch trainer (GPU/CPU) on all data
  3. quantize   float network -> engine network, then a load/legality check
  4. register   the result becomes a *candidate* in the model registry
  5. validate   SPRT match candidate vs. champion; the candidate becomes
                "approved", "rejected" or "inconclusive" - never champion.

Controls: pause/resume (child processes are suspended; during validation no
new games are started), stop (graceful: completed work is kept, training
leaves a resumable checkpoint) and emergency stop (kills all child processes
immediately). A resource guard pauses work on overheating or low memory and
stops the session if the condition persists.
"""
from __future__ import annotations

import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import psutil

from ..core import paths
from ..core.db import Database, utcnow
from ..tournament.match import Adjudication, EngineSpec, MatchRunner, TimeControl, load_openings
from ..tournament.stats import SPRT, MatchStats
from .data import count_records, fit_wdl_scale, newest_first, positions_for_budget
from .hardware import HardwareInfo, Monitor, detect
from .profiles import ResourcePlan, SafetyLimits, plan
from .registry import ModelRegistry

log = logging.getLogger(__name__)

STAGES = ["selfplay", "train", "quantize", "register", "validate"]
MIN_TRAIN_POSITIONS = 20000


@dataclass
class SessionConfig:
    profile: str = "balanced"
    games: int = 2000  # self-play games in this session (0: train on existing data only)
    nodes: int = 5000  # soft node limit per self-play move
    hidden: int = 128
    epochs: int = 12
    batch: int = 16384
    lr: float = 0.001
    wdl_lambda: float = 0.5
    # centipawns per logit of win probability for the training targets; 0: fitted on the training data,
    # so that the new network's centipawns mean what those of the evaluation that played the games meant
    wdl_scale: float = 0.0
    use_all_data: bool = True  # train on every dataset collected so far
    fine_tune: bool = True  # start from the champion's weights when compatible
    validate: bool = True
    tc_base: float = 8.0
    tc_increment: float = 0.08
    elo0: float = 0.0
    elo1: float = 10.0
    alpha: float = 0.05
    beta: float = 0.05
    max_validation_games: int = 2000
    seed: int = 0  # 0: derived from the run id
    extra_data: list = field(default_factory=list)  # additional record files or directories
    min_positions: int = MIN_TRAIN_POSITIONS

    def __post_init__(self) -> None:
        # the trainers run in the run folder, so relative paths are resolved where the session is configured
        self.extra_data = [str(Path(p).expanduser().resolve()) for p in self.extra_data]

    def to_json(self) -> str:
        return json.dumps(asdict(self))

    def validate_values(self) -> None:
        from .profiles import PROFILES

        if self.profile not in PROFILES:
            raise SessionError(f"unknown profile '{self.profile}'")
        if self.hidden % 32 or not 32 <= self.hidden <= 1024:
            raise SessionError("the hidden layer size must be a multiple of 32 between 32 and 1024")
        if self.games < 0 or self.nodes < 100 or self.epochs < 1 or self.batch < 1:
            raise SessionError("games >= 0, nodes >= 100, epochs >= 1 and batch >= 1 are required")
        if not 0.0 <= self.wdl_lambda <= 1.0 or self.lr <= 0:
            raise SessionError("lambda must be within [0, 1] and the learning rate positive")
        if self.wdl_scale and not 50 <= self.wdl_scale <= 2000:
            raise SessionError("the score scale must be 0 (fit it on the data) or between 50 and 2000 centipawns")
        if self.validate and (self.elo1 <= self.elo0 or self.max_validation_games < 2 or self.tc_base <= 0):
            raise SessionError("invalid validation settings")
        missing = [p for p in self.extra_data if not Path(p).exists()]
        if missing:
            raise SessionError("training data not found: " + ", ".join(missing))


@dataclass
class Event:
    kind: str  # stage, progress, metrics, resources, safety, log, finished, error
    data: dict = field(default_factory=dict)
    ts: float = field(default_factory=time.time)


class SessionError(RuntimeError):
    pass


def data_budget_note(cfg: "SessionConfig", resource_plan: ResourcePlan) -> Optional[str]:
    """A note for the confirmation when the existing training data exceeds the memory budget."""
    sources = ([paths.training_data_dir()] if cfg.use_all_data else []) + [Path(p) for p in cfg.extra_data]
    have = count_records([p for p in sources if p.exists()])
    limit = positions_for_budget(resource_plan.memory_budget_mb)
    if have <= limit:
        return None
    return (f"The training data ({have:,} positions so far) exceeds what the memory budget of "
            f"{resource_plan.memory_budget_mb} MB holds; training will use the newest {limit:,} positions.")


class TrainingSession:
    def __init__(
        self,
        db: Database,
        engine_path: Path,
        config: SessionConfig,
        *,
        hardware: Optional[HardwareInfo] = None,
        on_event: Optional[Callable[[Event], None]] = None,
        limits: SafetyLimits = SafetyLimits(),
    ):
        self.db = db
        self.engine = Path(engine_path)
        self.cfg = config
        self.hw = hardware or detect()
        self.plan: ResourcePlan = plan(self.hw, config.profile)
        self.on_event = on_event
        self.limits = limits
        self.registry = ModelRegistry(db)
        self.state = "idle"  # idle, running, paused, finished, stopped, failed
        self.stage: Optional[str] = None
        self.run_id: Optional[int] = None
        self.run_dir: Optional[Path] = None
        self.result: dict = {}
        self._thread: Optional[threading.Thread] = None
        self._proc: Optional[subprocess.Popen] = None
        self._runner: Optional[MatchRunner] = None
        self._stop = threading.Event()
        self._emergency = threading.Event()
        self._user_paused = False
        self._safety_paused = False
        self._max_positions = 0  # set when the data exceeds the memory budget
        self._wdl_scale = 400.0
        self._lock = threading.RLock()
        self._monitor = Monitor()
        self._guard_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------ events
    def _emit(self, kind: str, **data) -> None:
        if kind in ("stage", "safety", "error", "finished", "log"):
            log.info("training %s: %s", kind, data)
        if self.run_dir and kind != "resources":
            try:
                with open(self.run_dir / "events.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps({"ts": time.time(), "kind": kind, **data}, default=str) + "\n")
            except OSError:
                pass
        if self.on_event:
            try:
                self.on_event(Event(kind, data))
            except Exception:  # a broken UI callback must not break training
                log.exception("event callback failed")

    # ------------------------------------------------------------ control
    def start(self) -> None:
        with self._lock:
            if self.state not in ("idle",):
                raise SessionError("a session can only be started once")
            if not self.engine.is_file():
                raise SessionError(f"engine not found: {self.engine}")
            self.cfg.validate_values()
            self.state = "running"
        self._thread = threading.Thread(target=self._run, name="training-session", daemon=True)
        self._thread.start()
        self._guard_thread = threading.Thread(target=self._guard, name="resource-guard", daemon=True)
        self._guard_thread.start()

    def join(self, timeout: Optional[float] = None) -> None:
        if self._thread:
            self._thread.join(timeout)

    def pause(self) -> None:
        with self._lock:
            if self.state != "running":
                return
            self._user_paused = True
            self._apply_pause()
            self.state = "paused"
        self._emit("progress", message="paused by the user")

    def resume(self) -> None:
        with self._lock:
            if self.state != "paused":
                return
            self._user_paused = False
            if not self._safety_paused:
                self._apply_resume()
            self.state = "running"
        self._emit("progress", message="resumed")

    def stop(self) -> None:
        """Graceful stop: completed games and a resumable training checkpoint are kept."""
        self._stop.set()
        with self._lock:
            self._user_paused = False
            self._apply_resume()
            if self.run_dir:
                (self.run_dir / "STOP").touch()
            if self._proc and self._proc.poll() is None and os.name != "nt":
                try:
                    self._proc.send_signal(signal.SIGTERM)
                except OSError:
                    pass
            if self._runner:
                self._runner.stop()
        with self._lock:
            if self.state in ("running", "paused"):
                self.state = "stopping"
        self._emit("progress", message="stopping (finishing the current step)")

    def emergency_stop(self) -> None:
        """Immediately kills every child process."""
        self._emergency.set()
        self._stop.set()
        with self._lock:
            if self._runner:
                self._runner.kill()
            if self._proc:
                _kill_tree(self._proc.pid)
        self._emit("safety", message="emergency stop: all training processes were killed")

    def _apply_pause(self) -> None:
        if self._proc and self._proc.poll() is None:
            _suspend_tree(self._proc.pid, True)
        if self._runner:
            self._runner.pause()

    def _apply_resume(self) -> None:
        if self._proc and self._proc.poll() is None:
            _suspend_tree(self._proc.pid, False)
        if self._runner:
            self._runner.resume()

    # ------------------------------------------------------------ guard
    def _guard(self) -> None:
        critical_since: Optional[float] = None
        while self.state in ("running", "paused", "stopping"):
            pid = self._proc.pid if self._proc and self._proc.poll() is None else os.getpid()
            s = self._monitor.sample(pid)
            self._emit("resources", **asdict(s))
            hot = s.cpu_temp_c is not None and s.cpu_temp_c >= self.limits.cpu_temp_pause_c
            hot_gpu = s.gpu_temp_c is not None and s.gpu_temp_c >= self.limits.gpu_temp_pause_c
            low_mem = s.memory_available_mb < self.limits.min_available_memory_mb or (
                100.0 - s.memory_used_percent
            ) < self.limits.min_available_memory_percent
            cool = (s.cpu_temp_c is None or s.cpu_temp_c <= self.limits.cpu_temp_resume_c) and (
                s.gpu_temp_c is None or s.gpu_temp_c <= self.limits.gpu_temp_resume_c
            )
            with self._lock:
                if (hot or hot_gpu or low_mem) and not self._safety_paused:
                    self._safety_paused = True
                    self._apply_pause()
                    critical_since = time.time()
                    reason = "high CPU temperature" if hot else "high GPU temperature" if hot_gpu else "low free memory"
                    self._emit("safety", message=f"paused: {reason}", cpu_temp_c=s.cpu_temp_c, gpu_temp_c=s.gpu_temp_c,
                               memory_available_mb=s.memory_available_mb)
                elif self._safety_paused and cool and not low_mem:
                    self._safety_paused = False
                    critical_since = None
                    if not self._user_paused:
                        self._apply_resume()
                    self._emit("safety", message="resumed: temperature and memory back to normal")
                elif self._safety_paused and critical_since and time.time() - critical_since > self.limits.critical_seconds:
                    self._emit("safety", message="stopping: the safety condition persisted")
                    critical_since = None
                    threading.Thread(target=self.stop, daemon=True).start()
            time.sleep(2.0)

    # ------------------------------------------------------------ helpers
    def _set_stage(self, stage: str) -> None:
        self.stage = stage
        if self.run_id:
            self.db.execute("UPDATE training_runs SET stage = ? WHERE id = ?", (stage, self.run_id))
        self._emit("stage", stage=stage, index=STAGES.index(stage) + 1, total=len(STAGES))

    def _run_process(self, args: list[str], log_name: str, on_line: Callable[[str], None]) -> int:
        if self._stop.is_set():
            return -1
        assert self.run_dir is not None
        log_path = self.run_dir / log_name
        flags = 0
        if os.name == "nt":
            flags = subprocess.CREATE_NEW_PROCESS_GROUP  # type: ignore[attr-defined]
        with open(log_path, "a", encoding="utf-8") as logf:
            logf.write(f"$ {' '.join(args)}\n")
            with self._lock:
                self._proc = subprocess.Popen(
                    args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                    creationflags=flags, cwd=str(self.run_dir),
                )
                if self._user_paused or self._safety_paused:
                    _suspend_tree(self._proc.pid, True)
            assert self._proc.stdout is not None
            for line in self._proc.stdout:
                logf.write(line)
                logf.flush()
                try:
                    on_line(line.rstrip("\n"))
                except Exception:
                    log.exception("could not parse tool output: %s", line)
            rc = self._proc.wait()
        with self._lock:
            self._proc = None
        return rc

    # ------------------------------------------------------------ pipeline
    def _run(self) -> None:
        champion = self.registry.champion()
        cfg = self.cfg
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO training_runs(started_at, status, profile, config_json, run_dir) VALUES (?, 'running', ?, ?, '')",
                (utcnow(), cfg.profile, cfg.to_json()),
            )
            self.run_id = int(cur.lastrowid)
        self.run_dir = paths.runs_dir() / f"run-{self.run_id:04d}"
        self.run_dir.mkdir(parents=True, exist_ok=True)
        (self.run_dir / "STOP").unlink(missing_ok=True)
        self.db.execute("UPDATE training_runs SET run_dir = ? WHERE id = ?", (str(self.run_dir), self.run_id))
        seed = cfg.seed or (1000 + self.run_id)
        (self.run_dir / "session.json").write_text(
            json.dumps({"config": asdict(cfg), "plan": self.plan.describe(), "hardware": self.hw.to_dict(),
                        "champion": {"id": champion["id"], "name": champion["name"]}, "seed": seed,
                        "pid": os.getpid()}, indent=2),
            encoding="utf-8",
        )
        self._emit("log", message="session started", run_id=self.run_id, plan=self.plan.describe())
        status, error = "finished", None
        try:
            data_file = paths.training_data_dir() / f"selfplay-run{self.run_id:04d}.bin"
            if cfg.games > 0:
                self._stage_selfplay(champion, data_file, seed)
            if self._stop.is_set():
                raise _Stopped()
            sources = [paths.training_data_dir()] if cfg.use_all_data else [data_file]
            sources = [p for p in sources if p.exists()] + [Path(p) for p in cfg.extra_data]
            positions = count_records(sources)
            if positions < cfg.min_positions:
                raise SessionError(
                    f"only {positions} training positions are available; at least {cfg.min_positions} are needed. "
                    "Run more self-play games."
                )
            limit = positions_for_budget(self.plan.memory_budget_mb)
            if positions > limit:
                # never load more than the profile allows: train on the newest data that fits
                sources = newest_first(sources)
                self._emit("progress", stage="train",
                           message=f"The memory budget of {self.plan.memory_budget_mb} MB holds {limit:,} of the "
                                   f"{positions:,} available positions; training uses the newest {limit:,}.")
                self.result["positions_available"] = positions
                positions = self._max_positions = limit
            self._wdl_scale = cfg.wdl_scale or self._fit_wdl_scale(sources)
            best_pfw, val_loss = self._stage_train(champion, sources, positions, seed)
            if self._stop.is_set():
                raise _Stopped()
            pnn = self._stage_quantize(best_pfw)
            cand_id = self._stage_register(pnn, best_pfw, champion, positions, val_loss)
            if cfg.validate and not self._stop.is_set():
                self._stage_validate(cand_id, champion)
            if self._stop.is_set():
                raise _Stopped()
        except _Stopped:
            status = "stopped"
        except Exception as exc:
            status, error = "failed", f"{exc}"
            log.exception("training session failed")
            self._emit("error", message=error)
        if self._emergency.is_set():
            status = "stopped"
            self.result["emergency"] = True
        self.state = status
        self.db.execute(
            "UPDATE training_runs SET status = ?, finished_at = ?, result_json = ? WHERE id = ?",
            (status, utcnow(), json.dumps({**self.result, "error": error}, default=str), self.run_id),
        )
        self._emit("finished", status=status, error=error, result=self.result)

    def _stage_selfplay(self, champion, out: Path, seed: int) -> None:
        self._set_stage("selfplay")
        eval_arg = champion["path"] if champion["path"] else "hce"
        args = [
            str(self.engine), "datagen", f"games={self.cfg.games}", f"threads={self.plan.datagen_threads}",
            f"nodes={self.cfg.nodes}", f"eval={eval_arg}", f"seed={seed}", f"out={out}",
            f"stopfile={self.run_dir / 'STOP'}",
        ]

        def on_line(line: str) -> None:
            if line.startswith("datagen progress") or line.startswith("datagen done") or line.startswith("datagen stopped"):
                kv = _kv(line)
                self._emit("progress", stage="selfplay", games=int(kv.get("games", 0)), games_total=self.cfg.games,
                           positions=int(kv.get("positions", 0)), positions_per_s=int(kv.get("positions_per_s", 0)),
                           white_wins=int(kv.get("white_wins", 0)), draws=int(kv.get("draws", 0)),
                           black_wins=int(kv.get("black_wins", 0)))
                self.result["selfplay"] = kv
            elif line.startswith("datagen error"):
                self._emit("error", message=line)

        rc = self._run_process(args, "selfplay.log", on_line)
        if rc != 0 and not self._stop.is_set():
            raise SessionError(f"self-play failed (exit code {rc}); see {self.run_dir / 'selfplay.log'}")

    def _fit_wdl_scale(self, sources: list[Path]) -> float:
        """Fits the score scale on the training data (see SessionConfig.wdl_scale)."""
        try:
            scale, used = fit_wdl_scale(sources)
        except (ValueError, OSError) as e:
            self._emit("progress", stage="train", message=f"The score scale could not be fitted ({e}); using 400 cp.")
            return 400.0
        clamped = min(max(scale, 100.0), 800.0)
        self.result["wdl_scale_fit"] = {"scale": round(scale, 1), "positions": used}
        self._emit("progress", stage="train",
                   message=f"Score scale fitted on {used:,} training positions: {scale:.1f} cp per logit"
                           + (f" (limited to {clamped:.0f})" if clamped != scale else "") + ".")
        return clamped

    def _stage_train(self, champion, sources: list[Path], positions: int, seed: int) -> tuple[Path, Optional[float]]:
        self._set_stage("train")
        out = self.run_dir / "train"
        init = None
        if self.cfg.fine_tune and champion["path"] and champion["hidden"] == self.cfg.hidden:
            init = self.registry.float_network(champion["id"])
        name = f"phragmosis-run{self.run_id:04d}"
        if self.plan.trainer_backend == "torch":
            args = [sys.executable, "-m", "phragmosis.training.torch_trainer", "--data", *map(str, sources),
                    "--out", str(out), "--hidden", str(self.cfg.hidden), "--epochs", str(self.cfg.epochs),
                    "--batch", str(self.plan.gpu_batch if self.plan.torch_device != "cpu" else self.cfg.batch),
                    "--lr", str(self.cfg.lr), "--lambda", str(self.cfg.wdl_lambda), "--seed", str(seed),
                    "--wdl-scale", f"{self._wdl_scale:.1f}",
                    "--device", self.plan.torch_device, "--threads", str(self.plan.trainer_threads),
                    "--maxmem", str(self.plan.memory_budget_mb), "--stopfile", str(self.run_dir / "STOP")]
            if init:
                args += ["--init", str(init)]
            if self._max_positions:
                args += ["--maxpos", str(self._max_positions)]
        else:
            # the C++ trainer gains nothing from more threads than ~50k positions each
            threads = max(1, min(self.plan.trainer_threads, positions // 50000 or 1))
            args = [str(self.engine), "train", "data=" + ",".join(map(str, sources)), f"out={out}",
                    f"hidden={self.cfg.hidden}", f"epochs={self.cfg.epochs}", f"batch={self.cfg.batch}",
                    f"lr={self.cfg.lr}", f"lambda={self.cfg.wdl_lambda}", f"wdl_scale={self._wdl_scale:.1f}",
                    f"threads={threads}", f"seed={seed}",
                    f"maxmem={self.plan.memory_budget_mb}", f"name={name}", f"stopfile={self.run_dir / 'STOP'}"]
            if init:
                args.append(f"init={init}")
            if self._max_positions:
                args.append(f"maxpos={self._max_positions}")
        best_val: list[Optional[float]] = [None]

        def on_line(line: str) -> None:
            if line.startswith("train epoch="):
                kv = _kv(line)
                metrics = {k: _num(kv.get(k)) for k in ("train_loss", "val_loss", "positions_per_s")}
                epoch = int(kv["epoch"].split()[0]) if "epoch" in kv else 0
                self._emit("metrics", epoch=epoch, epochs=self.cfg.epochs, **metrics)
                v = metrics.get("val_loss")
                if v is not None and (best_val[0] is None or v < best_val[0]):
                    best_val[0] = v
            elif line.startswith("train start"):
                self._emit("progress", stage="train", message=line)
                self.result["train_start"] = _kv(line)
            elif line.startswith("train error"):
                self._emit("error", message=line)

        rc = self._run_process(args, "train.log", on_line)
        if self._stop.is_set():
            raise _Stopped()
        if rc != 0:
            raise SessionError(f"training failed (exit code {rc}); see {self.run_dir / 'train.log'}")
        best = out / "best.pfw"
        if not best.exists():
            raise SessionError("the trainer did not produce a network")
        self.result["best_val_loss"] = best_val[0]
        return best, best_val[0]

    def _stage_quantize(self, pfw: Path) -> Path:
        self._set_stage("quantize")
        pnn = self.run_dir / "candidate.pnn"
        name = f"phragmosis-run{self.run_id:04d}"
        out = subprocess.run([str(self.engine), "quantize", str(pfw), str(pnn), name], capture_output=True, text=True,
                             timeout=300)
        if out.returncode != 0 or not pnn.exists():
            raise SessionError(f"quantisation failed: {out.stdout.strip()} {out.stderr.strip()}")
        # The candidate must load and play legal moves before it may be validated
        import chess
        import chess.engine

        with chess.engine.SimpleEngine.popen_uci([str(self.engine)], timeout=30) as eng:
            eng.configure({"EvalFile": str(pnn), "Threads": 1, "Hash": 16})
            board = chess.Board()
            for _ in range(8):
                if board.is_game_over():  # a weak test network can walk into a quick mate: that is legal play
                    break
                r = eng.play(board, chess.engine.Limit(depth=6))
                if r.move is None or r.move not in board.legal_moves:
                    raise SessionError("the candidate network produced an illegal or empty move")
                board.push(r.move)
        bench = subprocess.run([str(self.engine), "bench", "8"], capture_output=True, text=True, timeout=600,
                               env={**os.environ, "PHRAGMOSIS_EVALFILE": str(pnn)})
        nps = None
        for line in bench.stdout.splitlines():
            if line.startswith("Nodes/second"):
                nps = int(line.split(":")[1])
        self.result["candidate_bench_nps"] = nps
        self._emit("progress", stage="quantize", message=f"candidate loads and plays legal moves; bench {nps} nps")
        return pnn

    def _stage_register(self, pnn: Path, pfw: Path, champion, positions: int, val_loss: Optional[float]) -> int:
        self._set_stage("register")
        cid = self.registry.register(
            pnn, f"phragmosis-run{self.run_id:04d}", pfw=pfw, parent_id=champion["id"], run_id=self.run_id,
            train_positions=positions, val_loss=val_loss,
            notes=f"trained on {positions} positions, profile {self.cfg.profile}",
        )
        self.result["candidate_id"] = cid
        self._emit("progress", stage="register", message=f"registered candidate #{cid}")
        return cid

    def _stage_validate(self, cand_id: int, champion) -> None:
        self._set_stage("validate")
        cand = self.registry.get(cand_id)
        tc = TimeControl(base=self.cfg.tc_base, increment=self.cfg.tc_increment)
        sprt = SPRT(self.cfg.elo0, self.cfg.elo1, self.cfg.alpha, self.cfg.beta)
        pgn = self.run_dir / "validation.pgn"
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO validations(candidate_id, baseline_id, started_at, status, time_control, elo0, elo1, alpha, "
                "beta, pgn_path) VALUES (?, ?, ?, 'running', ?, ?, ?, ?, ?, ?)",
                (cand_id, champion["id"], utcnow(), tc.describe(), sprt.elo0, sprt.elo1, sprt.alpha, sprt.beta, str(pgn)),
            )
            vid = int(cur.lastrowid)
        common = {"Hash": 16, "Threads": 1}
        cand_spec = EngineSpec(cand["name"], [str(self.engine)], {**common, "EvalFile": cand["path"]})
        champ_spec = EngineSpec(champion["name"], [str(self.engine)],
                                {**common, "EvalFile": champion["path"] or "<hce>"})

        def on_update(st: MatchStats, _rec) -> None:
            e, lo, hi = st.elo()
            llr = sprt.llr(st)
            self.db.execute(
                "UPDATE validations SET wins=?, draws=?, losses=?, pairs_json=?, llr=?, elo=?, elo_low=?, elo_high=? WHERE id=?",
                (st.wins, st.draws, st.losses, json.dumps(st.pairs), llr, e, lo, hi, vid),
            )
            self._emit("progress", stage="validate", games=st.games, games_total=self.cfg.max_validation_games,
                       wins=st.wins, draws=st.draws, losses=st.losses, elo=e, elo_low=lo, elo_high=hi, llr=llr,
                       llr_lower=sprt.lower, llr_upper=sprt.upper)

        runner = MatchRunner(
            cand_spec, champ_spec, tc, load_openings(), pairs=max(1, self.cfg.max_validation_games // 2),
            concurrency=max(1, self.plan.datagen_threads), sprt=sprt, pgn_path=pgn, adjudication=Adjudication(),
            on_update=on_update, event=f"phragmosis validation run {self.run_id}",
        )
        with self._lock:
            self._runner = runner
            if self._user_paused or self._safety_paused:
                runner.pause()
        st = runner.run()
        with self._lock:
            self._runner = None
        if runner.error:
            self.db.execute("UPDATE validations SET status='failed', finished_at=? WHERE id=?", (utcnow(), vid))
            raise SessionError(f"validation match failed: {runner.error}")
        e, lo, hi = st.elo()
        outcome = runner.sprt_status if runner.sprt_status != "continue" else "inconclusive"
        if self._stop.is_set() and runner.sprt_status == "continue":
            outcome = "stopped"
        self.db.execute(
            "UPDATE validations SET status=?, finished_at=?, wins=?, draws=?, losses=?, pairs_json=?, llr=?, elo=?, "
            "elo_low=?, elo_high=? WHERE id=?",
            (outcome, utcnow(), st.wins, st.draws, st.losses, json.dumps(st.pairs), sprt.llr(st), e, lo, hi, vid),
        )
        details = {"validation_id": vid, "games": st.games, "elo": e, "elo_low": lo, "elo_high": hi,
                   "llr": sprt.llr(st), "time_control": tc.describe(), "baseline": champion["id"]}
        if outcome != "stopped":
            self.registry.record_validation_outcome(cand_id, outcome, details)
        self.result["validation"] = {"outcome": outcome, **details}
        self._emit("progress", stage="validate", message=f"validation {outcome}: {st.summary()}")


class _Stopped(Exception):
    pass


def _num(text: Optional[str]) -> Optional[float]:
    """Parses a number printed by the tools; "n/a" (not available) becomes None."""
    try:
        return float(text) if text is not None else None
    except ValueError:
        return None


def _kv(line: str) -> dict[str, str]:
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


def _suspend_tree(pid: int, suspend: bool) -> None:
    try:
        root = psutil.Process(pid)
        procs = [root] + root.children(recursive=True)
    except psutil.Error:
        return
    for p in procs:
        try:
            p.suspend() if suspend else p.resume()
        except psutil.Error:
            pass


def _kill_tree(pid: int) -> None:
    try:
        root = psutil.Process(pid)
        procs = root.children(recursive=True) + [root]
    except psutil.Error:
        return
    for p in procs:
        try:
            p.kill()
        except psutil.Error:
            pass


def _owner_alive(pid: Optional[int]) -> bool:
    """True if ``pid`` is a running phragmosis process other than this one."""
    if not pid or pid == os.getpid():
        return False
    try:
        import psutil

        proc = psutil.Process(pid)
        return any("phragmosis" in part for part in proc.cmdline())
    except Exception:
        return False


def recover_interrupted_runs(db: Database) -> list[int]:
    """Marks sessions left 'running' by a process that no longer exists as 'interrupted'.

    Called at application start. A session owned by another live phragmosis
    process (for example the command-line trainer) is left alone.
    """
    out = []
    for r in db.query("SELECT id, run_dir FROM training_runs WHERE status = 'running'"):
        pid = None
        try:
            pid = json.loads((Path(r["run_dir"]) / "session.json").read_text(encoding="utf-8")).get("pid")
        except Exception:
            pass
        if _owner_alive(pid):
            continue
        now = utcnow()
        with db.tx() as c:
            c.execute("UPDATE training_runs SET status = 'interrupted', finished_at = ? WHERE id = ?", (now, r["id"]))
            c.execute("UPDATE validations SET status = 'interrupted', finished_at = ? WHERE status = 'running' AND "
                      "candidate_id IN (SELECT id FROM networks WHERE run_id = ?)", (now, r["id"]))
        log.warning("training run %d was interrupted (its process is gone)", r["id"])
        out.append(int(r["id"]))
    return out

