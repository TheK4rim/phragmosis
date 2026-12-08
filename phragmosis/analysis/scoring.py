"""Evaluation values, expected score, accuracy and material helpers.

All "Phragmosis" metrics are defined here and are phragmosis' own; they are
not Chess.com's metrics and are never presented as such.

Expected score: the probability-like share of the point the side to move can
expect, from the engine evaluation, via a logistic curve
    E(cp) = 1 / (1 + exp(-cp / scale)).
The default scale (175 cp) was fitted by maximum likelihood on phragmosis
gen-0 self-play (scores from the search, labels from the game results):
scripts/fit_win_scale.py gives 174.3 cp on the first 1,396,935 positions
and 171.9 cp on all 2,694,143 (175 cp is within 0.0001 of the best
cross-entropy); see docs/ANALYSIS.md. It is a setting, not a constant of
nature: other engines, networks or player populations convert advantages
differently.

Move accuracy: 100 * exp(-loss / decay), where loss is the drop in expected
score in percentage points against the engine's best move. Game accuracy is
the mean move accuracy of one side, excluding book and forced moves.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Optional

import chess
import chess.engine

PIECE_POINTS = {chess.PAWN: 1, chess.KNIGHT: 3, chess.BISHOP: 3, chess.ROOK: 5, chess.QUEEN: 9, chess.KING: 0}
PIECE_NAMES = {chess.PAWN: "pawn", chess.KNIGHT: "knight", chess.BISHOP: "bishop", chess.ROOK: "rook",
               chess.QUEEN: "queen", chess.KING: "king"}


@dataclass(frozen=True)
class Eval:
    """An evaluation from the point of view of a given side.

    Either ``cp`` (centipawns) or ``mate`` (distance in moves, >= 0) is set;
    ``wins`` says whether that side is the one delivering the mate. A side
    that is already checkmated has ``mate=0, wins=False``.
    """

    cp: Optional[int] = None
    mate: Optional[int] = None
    wins: bool = False

    @staticmethod
    def from_score(score: chess.engine.Score) -> "Eval":
        if score.is_mate():
            m = score.mate()
            return Eval(mate=abs(m), wins=score > chess.engine.Cp(0))
        return Eval(cp=int(score.score()))

    @staticmethod
    def from_pov(pov: chess.engine.PovScore, color: chess.Color) -> "Eval":
        return Eval.from_score(pov.pov(color))

    def negate(self) -> "Eval":
        if self.mate is not None:
            return Eval(mate=self.mate, wins=not self.wins)
        return Eval(cp=-(self.cp or 0))

    @property
    def is_mate(self) -> bool:
        return self.mate is not None

    @property
    def is_tablebase(self) -> bool:
        """A tablebase win/loss: the engine reports those as +-(20000 - plies) centipawns."""
        return self.cp is not None and 19000 <= abs(self.cp) <= 20000

    def text(self) -> str:
        if self.mate is not None:
            return f"#{self.mate}" if self.wins else f"#-{self.mate}"
        if self.is_tablebase:
            return "TB win" if self.cp > 0 else "TB loss"
        return f"{(self.cp or 0) / 100:+.2f}"

    def to_json(self) -> dict:
        return {"mate": self.mate, "wins": self.wins} if self.mate is not None else {"cp": self.cp}

    @staticmethod
    def from_json(d: Optional[dict]) -> Optional["Eval"]:
        if not d:
            return None
        if d.get("mate") is not None:
            return Eval(mate=int(d["mate"]), wins=bool(d.get("wins")))
        return Eval(cp=int(d.get("cp") or 0))

    def clamped_cp(self, limit: int = 1000) -> int:
        """Centipawns clamped to +-limit; mates count as the limit."""
        if self.mate is not None:
            return limit if self.wins else -limit
        return max(-limit, min(limit, self.cp or 0))


def expected_score(ev: Eval, scale: float = 175.0) -> float:
    """Expected share of the point (0..1) for the side the evaluation belongs to."""
    if ev.mate is not None:
        return 1.0 if ev.wins else 0.0
    return 1.0 / (1.0 + math.exp(-(ev.cp or 0) / scale))


def move_accuracy(loss_pp: float, decay: float = 15.0) -> float:
    return 100.0 * math.exp(-max(0.0, loss_pp) / decay)


def material_balance(board: chess.Board, color: chess.Color) -> int:
    """Material of ``color`` minus the opponent's, in pawn units (P1 N3 B3 R5 Q9)."""
    total = 0
    for pt, v in PIECE_POINTS.items():
        total += v * (len(board.pieces(pt, color)) - len(board.pieces(pt, not color)))
    return total


@dataclass
class ClassificationSettings:
    """User-configurable thresholds (Engine Settings -> Analysis)."""

    win_scale: float = 175.0  # logistic scale in centipawns for the expected score
    accuracy_decay: float = 15.0  # move accuracy = 100 * exp(-loss / decay)
    # Maximum loss of expected score (percentage points) for each class
    best_max_loss: float = 0.5
    excellent_max_loss: float = 2.0
    good_max_loss: float = 5.0
    inaccuracy_max_loss: float = 10.0
    mistake_max_loss: float = 20.0  # anything above is a blunder
    use_book: bool = True
    # Brilliant: the engine's top move that gives up material according to the engine's own line
    brilliant_enabled: bool = True
    brilliant_min_sacrifice: int = 2  # pawn units still missing at the end of the verified line
    brilliant_min_depth: int = 12  # analysis depth required to trust the line
    brilliant_max_win_before: float = 92.0  # not when the position was already completely winning
    brilliant_min_win_after: float = 45.0  # the position after the sacrifice must not be bad
    line_horizon: int = 8  # plies of engine lines used for verified material statements

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ClassificationSettings":
        d = d or {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in names})

    def validate(self) -> None:
        if not (0 <= self.best_max_loss <= self.excellent_max_loss <= self.good_max_loss
                <= self.inaccuracy_max_loss <= self.mistake_max_loss <= 100):
            raise ValueError("loss thresholds must be increasing: best <= excellent <= good <= inaccuracy <= mistake")
        if self.win_scale <= 0 or self.accuracy_decay <= 0:
            raise ValueError("scale and decay must be positive")
