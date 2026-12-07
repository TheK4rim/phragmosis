"""Full-game analysis with the phragmosis engine.

Every position of the game is searched once (MultiPV, so the engine's
alternatives are known); each move is then classified from the search of the
position before it and the position after it. The engine makes every
evaluation; python-chess is only used for the rules and the UCI transport.
"""
from __future__ import annotations

import json
import logging
import threading
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Optional

import chess
import chess.engine
import chess.pgn

from ..core.db import Database, utcnow
from ..openings.book import OpeningBook, default_book
from .classify import CLASSES, Line, MoveReport, PositionAnalysis, classify
from .scoring import ClassificationSettings, Eval

log = logging.getLogger(__name__)


@dataclass
class AnalysisLimits:
    depth: Optional[int] = 14
    movetime: Optional[float] = None  # seconds per position
    nodes: Optional[int] = None
    multipv: int = 2
    threads: int = 1
    hash_mb: int = 128

    def limit(self) -> chess.engine.Limit:
        return chess.engine.Limit(depth=self.depth, time=self.movetime, nodes=self.nodes)

    def describe(self) -> str:
        parts = []
        if self.depth:
            parts.append(f"depth {self.depth}")
        if self.movetime:
            parts.append(f"{self.movetime:g} s/position")
        if self.nodes:
            parts.append(f"{self.nodes} nodes")
        return ", ".join(parts) + f", MultiPV {self.multipv}, {self.threads} thread(s)"


@dataclass
class GameReport:
    headers: dict
    start_fen: str
    moves: list[MoveReport]
    accuracy: dict  # Phragmosis accuracy per side (None if no counted moves)
    acpl: dict  # average centipawn loss per side (clamped at 1000)
    counts: dict  # per side: classification -> number
    opening: Optional[dict]
    engine: str
    network: str
    limits: str
    settings: dict
    complete: bool = True

    def summary(self) -> dict:
        return {"accuracy": self.accuracy, "acpl": self.acpl, "counts": self.counts, "opening": self.opening,
                "complete": self.complete, "headers": self.headers, "start_fen": self.start_fen}


def terminal_of(board: chess.Board) -> Optional[str]:
    if board.is_checkmate():
        return "checkmate"
    if board.is_stalemate():
        return "stalemate"
    if board.is_insufficient_material():
        return "insufficient_material"
    if board.is_seventyfive_moves() or board.is_fivefold_repetition():
        return "draw"
    return None


def summarize(moves: list[MoveReport]) -> tuple[dict, dict, dict]:
    acc, acpl, counts = {}, {}, {}
    for color in ("white", "black"):
        mine = [m for m in moves if m.color == color]
        scored = [m.accuracy for m in mine if m.accuracy is not None]
        acc[color] = round(sum(scored) / len(scored), 1) if scored else None
        losses = [max(0, m.eval_best.clamped_cp() - m.eval_played.clamped_cp())
                  for m in mine if m.accuracy is not None and m.eval_best and m.eval_played]
        acpl[color] = round(sum(losses) / len(losses)) if losses else None
        counts[color] = {c: sum(1 for m in mine if m.classification == c) for c in CLASSES}
    return acc, acpl, counts


class GameAnalyzer:
    def __init__(
        self,
        engine_path: Optional[Path] = None,
        *,
        engine: Optional[chess.engine.SimpleEngine] = None,
        eval_file: str = "<auto>",
        network_name: str = "",
        limits: AnalysisLimits = AnalysisLimits(),
        settings: Optional[ClassificationSettings] = None,
        book: Optional[OpeningBook] = None,
        syzygy_path: str = "",
    ):
        if engine is None and engine_path is None:
            raise ValueError("an engine path or an open engine is required")
        self.engine_path = engine_path
        self.engine = engine
        self._owns_engine = engine is None
        self.eval_file = eval_file
        self.network_name = network_name
        self.limits = limits
        self.settings = settings or ClassificationSettings()
        self.settings.validate()
        self.book = book if book is not None else default_book()
        self.syzygy_path = syzygy_path

    def __enter__(self):
        self.open()
        return self

    def __exit__(self, *exc):
        self.close()

    def open(self) -> None:
        if self.engine is None:
            self.engine = chess.engine.SimpleEngine.popen_uci([str(self.engine_path)], timeout=30)
        opts = {"Threads": self.limits.threads, "Hash": self.limits.hash_mb}
        if self._owns_engine:
            opts["EvalFile"] = self.eval_file
        if self.syzygy_path:
            opts["SyzygyPath"] = self.syzygy_path
        self.engine.configure({k: v for k, v in opts.items() if k in self.engine.options})

    def close(self) -> None:
        if self.engine is not None and self._owns_engine:
            try:
                self.engine.quit()
            except Exception:
                pass
            self.engine = None

    @property
    def engine_name(self) -> str:
        return (self.engine.id.get("name") if self.engine else None) or "phragmosis"

    def analyse_position(self, board: chess.Board) -> PositionAnalysis:
        pa = PositionAnalysis(fen=board.fen(), terminal=terminal_of(board))
        if pa.terminal:
            return pa
        multipv = max(1, min(self.limits.multipv, board.legal_moves.count()))
        infos = self.engine.analyse(board, self.limits.limit(), multipv=multipv)
        if isinstance(infos, dict):
            infos = [infos]
        for info in infos:
            pv = info.get("pv") or []
            score = info.get("score")
            if not pv or score is None:
                continue
            pa.lines.append(Line(move=pv[0], eval=Eval.from_pov(score, board.turn), pv=list(pv),
                                 depth=int(info.get("depth") or 0)))
        pa.depth = max((l.depth for l in pa.lines), default=0)
        return pa

    def analyse_game(
        self,
        game: chess.pgn.Game,
        *,
        progress: Optional[Callable[[int, int, Optional[MoveReport]], None]] = None,
        stop: Optional[threading.Event] = None,
    ) -> GameReport:
        if self.engine is None:
            self.open()
        board = game.board()
        start = board.copy()
        moves = list(game.mainline_moves())
        standard_start = start.fen() == chess.STARTING_FEN
        opening, flags = self.book.classify_game(moves, start) if standard_start else (None, [False] * len(moves))
        total = len(moves) + 1
        prev = self.analyse_position(board)
        if progress:
            progress(1, total, None)
        reports: list[MoveReport] = []
        complete = True
        for ply, move in enumerate(moves):
            if stop is not None and stop.is_set():
                complete = False
                break
            after = board.copy(stack=False)
            after.push(move)
            pa_after = self.analyse_position(after)
            rep = classify(board, move, prev, pa_after, ply=ply, in_book=flags[ply], settings=self.settings)
            reports.append(rep)
            if progress:
                progress(ply + 2, total, rep)
            board.push(move)
            prev = pa_after
        acc, acpl, counts = summarize(reports)
        return GameReport(
            headers=dict(game.headers), start_fen=start.fen(), moves=reports, accuracy=acc, acpl=acpl, counts=counts,
            opening={"eco": opening.eco, "name": opening.name} if opening else None, engine=self.engine_name,
            network=self.network_name, limits=self.limits.describe(), settings=self.settings.to_dict(),
            complete=complete,
        )


# ---------------------------------------------------------------- persistence
def save_report(db: Database, game_id: int, rep: GameReport) -> int:
    with db.tx() as c:
        cur = c.execute(
            "INSERT INTO analyses(game_id, created_at, engine, network, limits, settings_json, white_accuracy, "
            "black_accuracy, summary_json) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (game_id, utcnow(), rep.engine, rep.network, rep.limits, json.dumps(rep.settings),
             rep.accuracy.get("white"), rep.accuracy.get("black"), json.dumps(rep.summary())),
        )
        aid = int(cur.lastrowid)
        for m in rep.moves:
            c.execute(
                "INSERT INTO analysis_moves(analysis_id, ply, san, uci, fen_before, eval_before, eval_after, best_uci, "
                "best_san, pv, win_before, win_after, classification, explanation_json) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (aid, m.ply, m.san, m.uci, m.fen_before,
                 json.dumps(m.eval_best.to_json()) if m.eval_best else None,
                 json.dumps(m.eval_played.to_json()) if m.eval_played else None,
                 m.best_uci, m.best_san, json.dumps({"best": m.best_line_san, "reply": m.reply_line_san}),
                 m.win_before, m.win_after, m.classification,
                 json.dumps({"explanations": m.explanations, "loss": m.loss, "accuracy": m.accuracy,
                             "depth": m.depth, "color": m.color})),
            )
    return aid


def load_report(db: Database, analysis_id: int) -> GameReport:
    a = db.query_one("SELECT * FROM analyses WHERE id = ?", (analysis_id,))
    if a is None:
        raise KeyError(analysis_id)
    summary = json.loads(a["summary_json"] or "{}")
    moves = []
    for r in db.query("SELECT * FROM analysis_moves WHERE analysis_id = ? ORDER BY ply", (analysis_id,)):
        pv = json.loads(r["pv"] or "{}")
        ex = json.loads(r["explanation_json"] or "{}")
        moves.append(MoveReport(
            ply=r["ply"], san=r["san"], uci=r["uci"], color=ex.get("color", "white" if r["ply"] % 2 == 0 else "black"),
            fen_before=r["fen_before"], eval_best=Eval.from_json(json.loads(r["eval_before"]) if r["eval_before"] else None),
            eval_played=Eval.from_json(json.loads(r["eval_after"]) if r["eval_after"] else None),
            best_uci=r["best_uci"], best_san=r["best_san"], best_line_san=pv.get("best", []),
            reply_line_san=pv.get("reply", []), win_before=r["win_before"], win_after=r["win_after"],
            loss=ex.get("loss"), accuracy=ex.get("accuracy"), classification=r["classification"],
            explanations=ex.get("explanations", []), depth=ex.get("depth", 0),
        ))
    return GameReport(
        headers=summary.get("headers", {}), start_fen=summary.get("start_fen", chess.STARTING_FEN), moves=moves,
        accuracy=summary.get("accuracy", {}), acpl=summary.get("acpl", {}), counts=summary.get("counts", {}),
        opening=summary.get("opening"), engine=a["engine"], network=a["network"] or "", limits=a["limits"],
        settings=json.loads(a["settings_json"] or "{}"), complete=summary.get("complete", True),
    )
