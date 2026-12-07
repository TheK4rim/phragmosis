"""Background work for the GUI: engine processes, live analysis, engine moves and generic tasks.

All widgets are updated from the GUI thread through Qt signals; workers never
touch widgets directly.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path
from typing import Callable, Optional

import chess
import chess.engine
from PySide6.QtCore import QThread, Signal

from ..analysis.scoring import Eval

log = logging.getLogger(__name__)


class EngineHandle:
    """One UCI engine process. Commands are serialised with a lock."""

    def __init__(self, path: Path, options: Optional[dict] = None):
        self.path = Path(path)
        self.options = dict(options or {})
        self.engine: Optional[chess.engine.SimpleEngine] = None
        self.lock = threading.Lock()
        self.name = ""

    def start(self) -> None:
        self.engine = chess.engine.SimpleEngine.popen_uci([str(self.path)], timeout=30)
        self.name = self.engine.id.get("name", self.path.name)
        self.configure(self.options)

    def configure(self, options: dict) -> None:
        self.options.update(options)
        if self.engine is None:
            return
        valid = {k: v for k, v in options.items() if k in self.engine.options}
        if valid:
            with self.lock:
                self.engine.configure(valid)

    def alive(self) -> bool:
        return self.engine is not None and not self.engine.protocol.returncode.done()

    def quit(self) -> None:
        eng, self.engine = self.engine, None
        if eng is not None:
            try:
                eng.quit()
            except Exception:
                try:
                    eng.close()
                except Exception:
                    pass


def info_to_line(info: dict, board: chess.Board) -> Optional[dict]:
    pv = info.get("pv") or []
    score = info.get("score")
    if not pv or score is None:
        return None
    return {
        "multipv": int(info.get("multipv") or 1),
        "depth": int(info.get("depth") or 0),
        "seldepth": int(info.get("seldepth") or 0),
        "eval": Eval.from_pov(score, board.turn),
        "pv": list(pv),
        "nodes": int(info.get("nodes") or 0),
        "nps": int(info.get("nps") or 0),
        "time": float(info.get("time") or 0.0),
        "tbhits": int(info.get("tbhits") or 0),
    }


class AnalysisWorker(QThread):
    """Live (infinite or limited) analysis of one position; emits throttled MultiPV snapshots."""

    lines = Signal(object, object)  # (fen, list[dict] sorted by multipv)
    failed = Signal(str)

    def __init__(self, handle: EngineHandle, board: chess.Board, multipv: int = 3,
                 limit: Optional[chess.engine.Limit] = None, interval: float = 0.15):
        super().__init__()
        self.handle = handle
        self.board = board.copy()
        self.multipv = max(1, min(multipv, self.board.legal_moves.count() or 1))
        self.limit = limit
        self.interval = interval
        self._analysis = None
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        an = self._analysis
        if an is not None:
            try:
                an.stop()
            except Exception:
                pass

    def run(self) -> None:
        if self.board.is_game_over() or self.handle.engine is None:
            return
        fen = self.board.fen()
        latest: dict[int, dict] = {}
        last_emit = 0.0
        try:
            with self.handle.lock:
                if self._stop.is_set():
                    return
                with self.handle.engine.analysis(self.board, self.limit, multipv=self.multipv) as an:
                    self._analysis = an
                    if self._stop.is_set():
                        an.stop()
                    for info in an:
                        line = info_to_line(info, self.board)
                        if line is None:
                            continue
                        latest[line["multipv"]] = line
                        now = time.monotonic()
                        if now - last_emit >= self.interval:
                            last_emit = now
                            self.lines.emit(fen, [latest[k] for k in sorted(latest)])
                    self._analysis = None
            if latest:
                self.lines.emit(fen, [latest[k] for k in sorted(latest)])
        except chess.engine.EngineTerminatedError as e:
            self.failed.emit(f"the engine stopped unexpectedly: {e}")
        except Exception as e:  # pragma: no cover - defensive
            log.exception("analysis failed")
            self.failed.emit(str(e))


class MoveWorker(QThread):
    """Asks the engine for a move (Play). The search can be interrupted with stop()."""

    moved = Signal(object, object)  # (chess.Move or None, info dict)
    failed = Signal(str)

    def __init__(self, handle: EngineHandle, board: chess.Board, limit: chess.engine.Limit):
        super().__init__()
        self.handle = handle
        self.board = board.copy()
        self.limit = limit
        self._analysis = None
        self._stop = threading.Event()

    def stop(self) -> None:
        self._stop.set()
        an = self._analysis
        if an is not None:
            try:
                an.stop()
            except Exception:
                pass

    def run(self) -> None:
        try:
            with self.handle.lock:
                if self._stop.is_set():
                    self.moved.emit(None, {"stopped": True})
                    return
                with self.handle.engine.analysis(self.board, self.limit) as an:
                    self._analysis = an
                    if self._stop.is_set():
                        an.stop()
                    best = an.wait()
                    raw = dict(an.info)
                    self._analysis = None
            info = {"stopped": self._stop.is_set(), "depth": raw.get("depth")}
            if raw.get("score") is not None:
                info["eval"] = Eval.from_pov(raw["score"], self.board.turn)
            self.moved.emit(best.move if best else None, info)
        except Exception as e:
            log.exception("engine move failed")
            self.failed.emit(str(e))


class TaskWorker(QThread):
    """Runs ``fn(report, stop_event)`` in a thread; ``report(payload)`` emits progress."""

    progress = Signal(object)
    done = Signal(object)
    failed = Signal(str)

    def __init__(self, fn: Callable, parent=None):
        super().__init__(parent)
        self.fn = fn
        self.stop_event = threading.Event()

    def cancel(self) -> None:
        self.stop_event.set()

    def run(self) -> None:
        try:
            result = self.fn(self.progress.emit, self.stop_event)
            self.done.emit(result)
        except Exception as e:
            log.exception("background task failed")
            self.failed.emit(f"{type(e).__name__}: {e}")
