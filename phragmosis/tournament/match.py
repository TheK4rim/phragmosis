"""Engine-vs-engine matches with paired openings, clocks, PGN output and SPRT.

python-chess is used as the referee (rules, clocks, PGN) and as the UCI
transport; the engines make every move decision themselves.
"""
from __future__ import annotations

import datetime as _dt
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import chess
import chess.engine
import chess.pgn

from .stats import SPRT, MatchStats

log = logging.getLogger(__name__)


@dataclass
class EngineSpec:
    name: str
    command: list[str]
    options: dict = field(default_factory=dict)


@dataclass
class TimeControl:
    """Clock (base + increment, seconds) or a fixed per-move limit."""

    base: float = 10.0
    increment: float = 0.1
    nodes: Optional[int] = None
    depth: Optional[int] = None
    movetime: Optional[float] = None

    def describe(self) -> str:
        if self.nodes:
            return f"nodes={self.nodes}"
        if self.depth:
            return f"depth={self.depth}"
        if self.movetime:
            return f"movetime={self.movetime}s"
        return f"{self.base:g}+{self.increment:g}"

    def pgn_tag(self) -> str:
        if self.nodes or self.depth or self.movetime:
            return "-"
        return f"{self.base:g}+{self.increment:g}"


@dataclass
class Adjudication:
    resign_score: int = 1000  # cp, both engines agree for resign_moves moves
    resign_moves: int = 4
    draw_score: int = 8
    draw_moves: int = 8
    draw_min_ply: int = 80
    max_plies: int = 500


@dataclass
class GameRecord:
    white: str
    black: str
    result: str  # "1-0", "0-1", "1/2-1/2"
    termination: str
    plies: int
    opening_index: int


class MatchRunner:
    """Plays games between two engines.

    Openings are played in pairs (each engine has white once), which is what
    the pentanomial statistics and SPRT in :mod:`.stats` assume.
    """

    def __init__(
        self,
        first: EngineSpec,
        second: EngineSpec,
        tc: TimeControl,
        openings: Sequence[str],
        *,
        pairs: int = 100,
        concurrency: int = 1,
        sprt: Optional[SPRT] = None,
        pgn_path: Optional[Path] = None,
        adjudication: Optional[Adjudication] = None,
        on_update: Optional[Callable[[MatchStats, Optional[GameRecord]], None]] = None,
        event: str = "phragmosis match",
    ):
        if not openings:
            raise ValueError("at least one opening position is required")
        self.first, self.second, self.tc = first, second, tc
        self.openings = list(openings)
        self.pairs = pairs
        self.concurrency = max(1, concurrency)
        self.sprt = sprt
        self.pgn_path = Path(pgn_path) if pgn_path else None
        self.adj = adjudication or Adjudication()
        self.on_update = on_update
        self.event = event
        self.stats = MatchStats()
        self.games: list[GameRecord] = []
        self.sprt_status = "continue"
        self.error: Optional[str] = None
        self._lock = threading.Lock()
        self._next_pair = 0
        self._stop = threading.Event()
        self._paused = threading.Event()
        self._paused.set()  # set = running
        self._engines: list[chess.engine.SimpleEngine] = []

    # ------------------------------------------------------------ control
    def stop(self) -> None:
        self._stop.set()
        self._paused.set()

    def pause(self) -> None:
        self._paused.clear()

    def resume(self) -> None:
        self._paused.set()

    def kill(self) -> None:
        """Emergency stop: kills the engine processes of this match immediately."""
        self.stop()
        with self._lock:
            engines = list(self._engines)
        for e in engines:
            try:
                pid = e.transport.get_pid()
                if pid:
                    import psutil

                    psutil.Process(pid).kill()
            except Exception:
                pass

    @property
    def stopped(self) -> bool:
        return self._stop.is_set()

    # ------------------------------------------------------------ running
    def run(self) -> MatchStats:
        threads = [threading.Thread(target=self._worker, name=f"match-{i}", daemon=True) for i in range(self.concurrency)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        return self.stats

    def _take_pair(self) -> Optional[int]:
        with self._lock:
            if self._stop.is_set() or self._next_pair >= self.pairs:
                return None
            i = self._next_pair
            self._next_pair += 1
            return i

    def _open(self, spec: EngineSpec) -> chess.engine.SimpleEngine:
        eng = chess.engine.SimpleEngine.popen_uci(spec.command, timeout=30)
        with self._lock:
            self._engines.append(eng)
        opts = {k: v for k, v in spec.options.items() if k in eng.options}
        if opts:
            eng.configure(opts)
        return eng

    def _worker(self) -> None:
        engines: list[chess.engine.SimpleEngine] = []
        try:
            a, b = self._open(self.first), self._open(self.second)
            engines = [a, b]
            while True:
                self._paused.wait()
                idx = self._take_pair()
                if idx is None:
                    break
                fen = self.openings[idx % len(self.openings)]
                r1 = self._play(a, self.first.name, b, self.second.name, fen, idx)
                if r1 is None:
                    break
                r2 = self._play(b, self.second.name, a, self.first.name, fen, idx)
                if r2 is None:
                    break
                s1 = {"1-0": 1.0, "0-1": 0.0}.get(r1.result, 0.5)
                s2 = {"1-0": 0.0, "0-1": 1.0}.get(r2.result, 0.5)
                with self._lock:
                    self.stats.add_pair(s1, s2)
                    self.games += [r1, r2]
                    if self.sprt is not None:
                        self.sprt_status = self.sprt.status(self.stats)
                        if self.sprt_status != "continue":
                            self._stop.set()
                if self.on_update:
                    self.on_update(self.stats, r2)
        except Exception as exc:  # engine crash, missing binary ...
            log.exception("match worker failed")
            with self._lock:
                self.error = f"{type(exc).__name__}: {exc}"
            self._stop.set()
        finally:
            for e in engines:
                try:
                    e.quit()
                except Exception:
                    try:
                        e.close()
                    except Exception:
                        pass

    def _limit(self, board: chess.Board, clocks: dict[bool, float]) -> chess.engine.Limit:
        tc = self.tc
        if tc.nodes:
            return chess.engine.Limit(nodes=tc.nodes)
        if tc.depth:
            return chess.engine.Limit(depth=tc.depth)
        if tc.movetime:
            return chess.engine.Limit(time=tc.movetime)
        return chess.engine.Limit(
            white_clock=max(0.001, clocks[chess.WHITE]),
            black_clock=max(0.001, clocks[chess.BLACK]),
            white_inc=tc.increment,
            black_inc=tc.increment,
        )

    def _play(self, white, white_name, black, black_name, fen, idx) -> Optional[GameRecord]:
        board = chess.Board(fen)
        start = board.copy()
        clocks = {chess.WHITE: self.tc.base, chess.BLACK: self.tc.base}
        game_key = object()  # new object per game -> python-chess sends ucinewgame
        resign_run = {chess.WHITE: 0, chess.BLACK: 0}
        draw_run = 0
        result, termination = None, "normal"
        plies = 0
        last_scores: dict[bool, Optional[int]] = {chess.WHITE: None, chess.BLACK: None}

        while True:
            if self._stop.is_set():
                return None  # stopped (by the user or a finished SPRT): unfinished games do not count
            outcome = board.outcome(claim_draw=True)
            if outcome is not None:
                result = outcome.result()
                termination = outcome.termination.name.lower()
                break
            if plies >= self.adj.max_plies:
                result, termination = "1/2-1/2", "adjudication: move limit"
                break
            side = board.turn
            eng = white if side == chess.WHITE else black
            t0 = time.perf_counter()
            try:
                res = eng.play(board, self._limit(board, clocks), game=game_key, info=chess.engine.INFO_SCORE)
            except chess.engine.EngineTerminatedError:
                result = "0-1" if side == chess.WHITE else "1-0"
                termination = "engine crashed"
                break
            elapsed = time.perf_counter() - t0
            if not (self.tc.nodes or self.tc.depth or self.tc.movetime):
                clocks[side] -= elapsed
                if clocks[side] < -0.05:  # small tolerance for process scheduling
                    result = "0-1" if side == chess.WHITE else "1-0"
                    termination = "time forfeit"
                    break
                clocks[side] += self.tc.increment
            if res.move is None or res.move not in board.legal_moves:
                result = "0-1" if side == chess.WHITE else "1-0"
                termination = "illegal move"
                break
            score = res.info.get("score") if res.info else None
            cp = None
            if score is not None:
                pov = score.pov(side)
                cp = pov.score(mate_score=100000)
            last_scores[side] = cp
            board.push(res.move)
            plies += 1

            # Adjudication needs both engines to agree
            if cp is not None:
                resign_run[side] = resign_run[side] + 1 if cp <= -self.adj.resign_score else 0
                other = last_scores[not side]
                if resign_run[side] >= self.adj.resign_moves and other is not None and other >= self.adj.resign_score:
                    result = "0-1" if side == chess.WHITE else "1-0"
                    termination = "adjudication: resign"
                    break
                if board.ply() >= self.adj.draw_min_ply and abs(cp) <= self.adj.draw_score and (
                    other is not None and abs(other) <= self.adj.draw_score
                ):
                    draw_run += 1
                else:
                    draw_run = 0
                if draw_run >= 2 * self.adj.draw_moves:
                    result, termination = "1/2-1/2", "adjudication: draw"
                    break

        rec = GameRecord(white_name, black_name, result, termination, plies, idx)
        self._write_pgn(start, board, rec)
        return rec

    def _write_pgn(self, start: chess.Board, board: chess.Board, rec: GameRecord) -> None:
        if not self.pgn_path:
            return
        game = chess.pgn.Game.from_board(board)
        game.headers["Event"] = self.event
        game.headers["Site"] = "phragmosis"
        game.headers["Date"] = _dt.date.today().strftime("%Y.%m.%d")
        game.headers["Round"] = str(rec.opening_index + 1)
        game.headers["White"] = rec.white
        game.headers["Black"] = rec.black
        game.headers["Result"] = rec.result
        game.headers["TimeControl"] = self.tc.pgn_tag()
        game.headers["Termination"] = rec.termination
        if start.fen() != chess.STARTING_FEN:
            game.headers["FEN"] = start.fen()
            game.headers["SetUp"] = "1"
        with self._lock:
            self.pgn_path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.pgn_path, "a", encoding="utf-8") as f:
                print(game, file=f, end="\n\n")


DEFAULT_OPENINGS = Path(__file__).resolve().parent / "data" / "openings.epd"


def load_openings(path: Path = DEFAULT_OPENINGS) -> list[str]:
    """Reads FEN/EPD lines; '#' starts a comment line, ';' a trailing comment."""
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        line = line.split(";")[0].strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) >= 4:
            fen = " ".join(parts[:4]) + (" " + " ".join(parts[4:6]) if len(parts) >= 6 and parts[4].isdigit() else " 0 1")
            out.append(fen)
    return out
