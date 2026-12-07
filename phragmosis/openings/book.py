"""Opening identification backed by the Lichess chess-openings data set (CC0).

A position is "book" when it occurs in a named line of the data set. Opening
names are reported exactly as they appear in the data; nothing is invented.
"""
from __future__ import annotations

import csv
import io
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable

import chess
import chess.pgn

DATA_DIR = Path(__file__).resolve().parent / "data"


@dataclass(frozen=True)
class OpeningInfo:
    eco: str
    name: str
    pgn: str
    plies: int


def position_key(board: chess.Board) -> str:
    """Placement, side to move, castling and en passant (no move counters)."""
    return board.epd()


class OpeningBook:
    def __init__(self, files: Iterable[Path] | None = None):
        self.by_position: dict[str, OpeningInfo] = {}  # named (final) positions
        self.book_positions: set[str] = set()  # every position on a named line
        self.lines: list[OpeningInfo] = []
        files = list(files) if files is not None else sorted(DATA_DIR.glob("*.tsv"))
        for f in files:
            with open(f, newline="", encoding="utf-8") as fh:
                for row in csv.DictReader(fh, delimiter="\t"):
                    self._add(row["eco"], row["name"], row["pgn"])

    def _add(self, eco: str, name: str, pgn: str) -> None:
        game = chess.pgn.read_game(io.StringIO(pgn))
        if game is None or game.errors:
            return
        board = game.board()
        moves = list(game.mainline_moves())
        for m in moves:
            board.push(m)
            self.book_positions.add(position_key(board))
        info = OpeningInfo(eco, name, pgn, len(moves))
        self.lines.append(info)
        key = position_key(board)
        # Several lines can reach the same position (transpositions); keep the
        # most specific (longest) name for it.
        old = self.by_position.get(key)
        if old is None or info.plies > old.plies:
            self.by_position[key] = info

    def __len__(self) -> int:
        return len(self.lines)

    def lookup(self, board: chess.Board) -> OpeningInfo | None:
        return self.by_position.get(position_key(board))

    def classify_game(self, moves: Iterable[chess.Move], start: chess.Board | None = None):
        """Returns (deepest opening reached or None, list of per-ply 'in book' flags).

        A move is "in book" if the position after it lies on a named line of
        the data set and every earlier move of the game was in book as well.
        The opening reported is the deepest named position reached.
        """
        board = start.copy() if start is not None else chess.Board()
        flags: list[bool] = []
        current: OpeningInfo | None = None
        in_book = True
        for m in moves:
            board.push(m)
            key = position_key(board)
            in_book = in_book and key in self.book_positions
            flags.append(in_book)
            if in_book and key in self.by_position:
                current = self.by_position[key]
        return current, flags

    def is_book(self, board: chess.Board) -> bool:
        return position_key(board) in self.book_positions


@lru_cache(maxsize=1)
def default_book() -> OpeningBook:
    return OpeningBook()
