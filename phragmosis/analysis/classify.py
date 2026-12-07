"""Move classification and verified explanations.

Every statement produced here is one of three kinds, and the GUI shows the
kind next to the text:

* ``engine``    - an engine line or evaluation, quoted as computed.
* ``proven``    - a concrete fact checked move by move on the board along an
                  engine line: a line that ends in checkmate, or material won
                  or lost when the line is played out. Nothing is claimed that
                  the line does not show.
* ``heuristic`` - a general positional guideline that may explain the
                  evaluation (pawn structure, king safety, development). These
                  are not proofs and are labelled as heuristics.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import chess

from .scoring import PIECE_NAMES, PIECE_POINTS, ClassificationSettings, Eval, expected_score, material_balance, move_accuracy

CLASSES = ["Brilliant", "Best", "Excellent", "Good", "Book", "Inaccuracy", "Mistake", "Blunder", "Forced"]
ERROR_CLASSES = ("Inaccuracy", "Mistake", "Blunder")


@dataclass
class Line:
    move: chess.Move
    eval: Eval  # from the point of view of the side to move in the analysed position
    pv: list[chess.Move]
    depth: int = 0


@dataclass
class PositionAnalysis:
    fen: str
    lines: list[Line] = field(default_factory=list)  # best first
    depth: int = 0
    terminal: Optional[str] = None  # checkmate, stalemate, insufficient_material, ... (no engine search)

    @property
    def best(self) -> Optional[Line]:
        return self.lines[0] if self.lines else None


@dataclass
class MoveReport:
    ply: int  # 0-based half-move index
    san: str
    uci: str
    color: str  # "white" / "black"
    fen_before: str
    eval_best: Optional[Eval]  # best continuation, mover's view
    eval_played: Optional[Eval]  # after the played move, mover's view
    best_uci: Optional[str]
    best_san: Optional[str]
    best_line_san: list[str]
    reply_line_san: list[str]  # engine's expected continuation after the played move
    win_before: Optional[float]  # expected score in % (mover)
    win_after: Optional[float]
    loss: Optional[float]  # percentage points
    accuracy: Optional[float]
    classification: str
    explanations: list[dict] = field(default_factory=list)
    depth: int = 0


def _san_line(board: chess.Board, moves: list[chess.Move], limit: int = 10) -> list[str]:
    b = board.copy(stack=False)
    out = []
    for m in moves[:limit]:
        if m not in b.legal_moves:
            break
        out.append(b.san(m))
        b.push(m)
    return out


def _play_line(board: chess.Board, moves: list[chess.Move], limit: int) -> tuple[list[chess.Board], list[chess.Move]]:
    """Plays a line while it is legal; returns the boards after each ply and the moves played."""
    b = board.copy(stack=False)
    boards, played = [], []
    for m in moves[:limit]:
        if m not in b.legal_moves:
            break
        b.push(m)
        boards.append(b.copy(stack=False))
        played.append(m)
    return boards, played


def _numbered(board: chess.Board, sans: list[str]) -> str:
    """'12. Nf3 Nc6 13. d4' style text for a SAN line starting at ``board``."""
    out = []
    num = board.fullmove_number
    white = board.turn == chess.WHITE
    for i, s in enumerate(sans):
        if white:
            out.append(f"{num}. {s}")
        else:
            out.append(f"{num}... {s}" if i == 0 else s)
            num += 1
        white = not white
    return " ".join(out)


def eval_of_played_move(before: PositionAnalysis, after: PositionAnalysis, move: chess.Move) -> Optional[Eval]:
    """Evaluation of the played move from the mover's point of view."""
    for line in before.lines:  # the same search ranked this move: the most consistent value
        if line.move == move:
            return line.eval
    if after.terminal == "checkmate":
        return Eval(mate=0, wins=True)
    if after.terminal:
        return Eval(cp=0)
    if after.best is None:
        return None
    return after.best.eval.negate()


def sacrifice_check(board: chess.Board, line: list[chess.Move], s: ClassificationSettings) -> Optional[dict]:
    """Verifies on the board that ``line`` (starting with the mover's move) gives up material.

    Returns details when the mover is still at least ``brilliant_min_sacrifice``
    pawn units down compared with before the move at the end of the line, or
    when the line ends in checkmate by the mover after being down that much.
    """
    mover = board.turn
    before = material_balance(board, mover)
    boards, played = _play_line(board, line, s.line_horizon)
    if len(played) < 2:  # the sacrifice must be visible after the opponent's reply
        return None
    balances = [material_balance(b, mover) for b in boards]
    final = boards[-1]
    # Conservative: the deficit must hold in both of the last two positions, so a line that
    # happens to stop between a capture and its recapture never counts as a sacrifice.
    deficit_end = before - max(balances[-2:])
    max_deficit = max(before - x for x in balances[1:])
    mates = final.is_checkmate() and final.turn != mover
    if deficit_end >= s.brilliant_min_sacrifice or (mates and max_deficit >= s.brilliant_min_sacrifice):
        return {"material_before": before, "material_after_line": balances[-1],
                "deficit": deficit_end if deficit_end >= s.brilliant_min_sacrifice else max_deficit,
                "line_plies": len(played), "ends_in_mate": mates}
    return None


def classify(
    board: chess.Board,
    move: chess.Move,
    before: PositionAnalysis,
    after: PositionAnalysis,
    *,
    ply: int,
    in_book: bool,
    settings: ClassificationSettings,
) -> MoveReport:
    s = settings
    mover = board.turn
    san = board.san(move)
    best = before.best
    ev_best = best.eval if best else None
    ev_played = eval_of_played_move(before, after, move)
    win_before = win_after = loss = acc = None
    if ev_best is not None and ev_played is not None:
        win_before = 100.0 * expected_score(ev_best, s.win_scale)
        win_after = 100.0 * expected_score(ev_played, s.win_scale)
        loss = max(0.0, win_before - win_after)
        acc = move_accuracy(loss, s.accuracy_decay)

    after_board = board.copy(stack=False)
    after_board.push(move)
    reply_moves = after.best.pv if after.best else []
    report = MoveReport(
        ply=ply, san=san, uci=move.uci(), color="white" if mover == chess.WHITE else "black", fen_before=board.fen(),
        eval_best=ev_best, eval_played=ev_played, best_uci=best.move.uci() if best else None,
        best_san=board.san(best.move) if best and best.move in board.legal_moves else None,
        best_line_san=_san_line(board, best.pv) if best else [],
        reply_line_san=_san_line(after_board, reply_moves),
        win_before=win_before, win_after=win_after, loss=loss, accuracy=acc, classification="Good",
        depth=before.depth,
    )

    legal = board.legal_moves.count()
    is_top = best is not None and best.move == move
    if legal == 1:
        report.classification = "Forced"
        report.accuracy = None
        report.explanations.append({"kind": "proven", "text": "This was the only legal move."})
        return report
    if in_book and s.use_book:
        report.classification = "Book"
        report.accuracy = None
        report.explanations.append({"kind": "proven", "text": "The position after this move is in the opening database."})
        return report
    if loss is None:
        report.classification = "Good"
        return report

    # Brilliant: the engine's top move that gives up material on the engine's own line
    if (s.brilliant_enabled and is_top and before.depth >= s.brilliant_min_depth
            and win_after is not None and win_after >= s.brilliant_min_win_after):
        sac = sacrifice_check(board, best.pv, s)
        # Not when the position was already completely winning - unless the sacrifice is what forces mate
        if sac and (win_before <= s.brilliant_max_win_before or sac["ends_in_mate"]):
            report.classification = "Brilliant"
            line = _san_line(board, best.pv, s.line_horizon)
            report.explanations.append({
                "kind": "proven",
                "text": (f"Gives up material: along the engine line {_numbered(board, line)} the mover is "
                         f"{sac['deficit']} pawn unit(s) down"
                         + (" and the line ends in checkmate." if sac["ends_in_mate"] else
                            f", yet the engine evaluates the result at {ev_played.text()} (depth {before.depth}).")),
                "line": [m.uci() for m in best.pv[: s.line_horizon]],
            })
            return report

    if is_top or loss <= s.best_max_loss:
        report.classification = "Best"
    elif loss <= s.excellent_max_loss:
        report.classification = "Excellent"
    elif loss <= s.good_max_loss:
        report.classification = "Good"
    elif loss <= s.inaccuracy_max_loss:
        report.classification = "Inaccuracy"
    elif loss <= s.mistake_max_loss:
        report.classification = "Mistake"
    else:
        report.classification = "Blunder"

    report.explanations += explain(board, move, before, after, report, s)
    return report


def explain(board: chess.Board, move: chess.Move, before: PositionAnalysis, after: PositionAnalysis,
            rep: MoveReport, s: ClassificationSettings) -> list[dict]:
    out: list[dict] = []
    mover = board.turn
    best = before.best
    after_board = board.copy(stack=False)
    after_board.push(move)

    if rep.classification == "Best":
        if best is not None and best.move == move:
            out.append({"kind": "engine", "text": f"The engine's first choice (depth {before.depth})."})
        else:
            out.append({"kind": "engine", "text": "As good as the engine's first choice "
                                                  f"({rep.best_san}) within {s.best_max_loss:g} percentage points."})
        if best is not None and best.move == move and best.eval.is_mate and best.eval.wins:
            boards, _ = _play_line(board, best.pv, 200)
            if boards and boards[-1].is_checkmate():
                out.append({"kind": "proven", "text": f"Forces mate in {best.eval.mate}: "
                                                      f"{_numbered(board, _san_line(board, best.pv, 40))}"})
        return out
    if rep.classification not in ERROR_CLASSES + ("Excellent", "Good"):
        return out

    # Engine lines (always shown for non-best moves)
    if best is not None and rep.best_san:
        out.append({"kind": "engine",
                    "text": f"Best was {rep.best_san} ({best.eval.text()}): {_numbered(board, rep.best_line_san[:8])}",
                    "line": [m.uci() for m in best.pv[:8]]})
    if after.best is not None and rep.reply_line_san:
        out.append({"kind": "engine",
                    "text": f"After {rep.san} the engine expects {_numbered(after_board, rep.reply_line_san[:8])} "
                            f"({rep.eval_played.text() if rep.eval_played else '?'})",
                    "line": [m.uci() for m in after.best.pv[:8]]})
    if rep.classification not in ERROR_CLASSES:
        return out

    # Proven: mates (verified by playing the line to checkmate)
    if rep.eval_played is not None and rep.eval_played.is_mate and not rep.eval_played.wins and after.best is not None:
        boards, _ = _play_line(after_board, after.best.pv, 200)
        if boards and boards[-1].is_checkmate():
            out.append({"kind": "proven",
                        "text": f"Allows a forced mate in {rep.eval_played.mate}: "
                                f"{_numbered(after_board, _san_line(after_board, after.best.pv, 40))}"})
    if (best is not None and best.eval.is_mate and best.eval.wins
            and not (rep.eval_played and rep.eval_played.is_mate and rep.eval_played.wins)):
        boards, _ = _play_line(board, best.pv, 200)
        if boards and boards[-1].is_checkmate():
            out.append({"kind": "proven", "text": f"Misses a forced mate in {best.eval.mate}: "
                                                  f"{_numbered(board, _san_line(board, best.pv, 40))}"})

    # Proven: material, by playing both engine lines out on the board
    if best is not None and after.best is not None:
        h = s.line_horizon
        start = material_balance(board, mover)
        b_boards, _ = _play_line(board, best.pv, h)
        p_boards, p_moves = _play_line(after_board, after.best.pv, h - 1)
        if len(b_boards) >= 2 and len(p_boards) >= 2:
            # Conservative comparison over the last two positions of each line (exchanges in progress)
            mat_best = min(material_balance(b, mover) for b in b_boards[-2:])
            mat_played = max(material_balance(b, mover) for b in p_boards[-2:])
            diff = mat_best - mat_played
            if diff >= 1 and mat_played < start:
                first = p_moves[0] if p_moves else None
                detail = ""
                if first is not None and after_board.is_capture(first):
                    victim_sq = first.to_square
                    victim = after_board.piece_at(victim_sq)
                    if victim is not None:
                        what = "the piece that just moved" if victim_sq == move.to_square else f"the {PIECE_NAMES[victim.piece_type]} on {chess.square_name(victim_sq)}"
                        detail = (f" The reply {after_board.san(first)} captures {what}"
                                  + (f" ({PIECE_NAMES[victim.piece_type]})" if victim_sq == move.to_square else "") + ".")
                out.append({
                    "kind": "proven",
                    "text": (f"Loses material: at the end of the engine line {_numbered(after_board, rep.reply_line_san[: h - 1])} "
                             f"the material balance is {mat_played:+d} for {rep.color}, against {mat_best:+d} after "
                             f"{rep.best_san}.{detail}"),
                    "line": [m.uci() for m in after.best.pv[: h - 1]],
                })

    out += heuristics(board, move, rep)
    return out


def _pawn_files(board: chess.Board, color: chess.Color) -> list[int]:
    return [chess.square_file(sq) for sq in board.pieces(chess.PAWN, color)]


def heuristics(board: chess.Board, move: chess.Move, rep: MoveReport) -> list[dict]:
    """General guidelines that may explain an evaluation drop. Never presented as proof."""
    out = []
    mover = board.turn
    piece = board.piece_at(move.from_square)
    after = board.copy(stack=False)
    after.push(move)
    if piece is None:
        return out
    queens_on = bool(board.pieces(chess.QUEEN, chess.WHITE) or board.pieces(chess.QUEEN, chess.BLACK))
    # King safety
    if piece.piece_type == chess.KING and not board.is_castling(move) and queens_on and board.has_castling_rights(mover):
        out.append({"kind": "heuristic", "text": "Heuristic: moving the king gives up castling and can leave it exposed "
                                                 "while queens are on the board."})
    # Pawn structure
    before_files, after_files = _pawn_files(board, mover), _pawn_files(after, mover)
    for f in set(after_files):
        if after_files.count(f) > 1 and before_files.count(f) < after_files.count(f):
            out.append({"kind": "heuristic", "text": f"Heuristic: creates doubled pawns on the {chess.FILE_NAMES[f]}-file."})
            break
    newly_isolated = [f for f in set(after_files)
                      if (f - 1 not in after_files and f + 1 not in after_files)
                      and not (f in before_files and f - 1 not in before_files and f + 1 not in before_files)]
    if newly_isolated:
        out.append({"kind": "heuristic",
                    "text": f"Heuristic: leaves an isolated pawn on the {chess.FILE_NAMES[newly_isolated[0]]}-file."})
    # Development and piece placement
    if board.fullmove_number <= 10 and piece.piece_type == chess.QUEEN:
        undeveloped = sum(1 for sq in board.pieces(chess.KNIGHT, mover) | board.pieces(chess.BISHOP, mover)
                          if chess.square_rank(sq) == (0 if mover == chess.WHITE else 7))
        if undeveloped >= 2:
            out.append({"kind": "heuristic", "text": "Heuristic: an early queen move while minor pieces are undeveloped "
                                                     "can cost time when the queen is attacked."})
    if piece.piece_type == chess.KNIGHT and chess.square_file(move.to_square) in (0, 7):
        out.append({"kind": "heuristic", "text": "Heuristic: a knight on the edge controls fewer squares."})
    return out
