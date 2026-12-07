"""Imports a player's public Chess.com games into the local database."""
from __future__ import annotations

import io
import logging
import threading
from dataclasses import dataclass, field
from typing import Callable, Optional

import chess.pgn

from ..core.db import Database, utcnow
from ..openings.book import default_book
from .client import ChessComClient, ChessComError, normalize_username

log = logging.getLogger(__name__)


@dataclass
class ImportResult:
    username: str
    months: int = 0
    new: int = 0
    updated: int = 0
    skipped_variants: int = 0
    errors: list[str] = field(default_factory=list)
    stopped: bool = False


def opening_of(pgn: str) -> tuple[Optional[str], Optional[str]]:
    """ECO code and name from the project's CC0 opening database (never invented)."""
    game = chess.pgn.read_game(io.StringIO(pgn))
    if game is None or game.board().fen() != chess.STARTING_FEN:
        return None, None
    info, _ = default_book().classify_game(game.mainline_moves())
    return (info.eco, info.name) if info else (None, None)


def parse_game(g: dict, username: str) -> Optional[dict]:
    """Maps one game object of the API to a row of the games table (None for variants)."""
    rules = g.get("rules", "chess")
    pgn = g.get("pgn")
    if rules != "chess" or not pgn:
        return None
    headers = chess.pgn.read_headers(io.StringIO(pgn))
    if headers is None:
        return None
    white, black = g.get("white") or {}, g.get("black") or {}
    acc = g.get("accuracies") or {}
    eco, name = opening_of(pgn)
    return {
        "source": "chesscom",
        "external_id": g.get("url") or g.get("uuid"),
        "username": username,
        "white": white.get("username") or headers.get("White"),
        "black": black.get("username") or headers.get("Black"),
        "white_elo": white.get("rating"),
        "black_elo": black.get("rating"),
        "result": headers.get("Result"),
        "date": headers.get("UTCDate") or headers.get("Date"),
        "end_time": g.get("end_time"),
        "time_control": g.get("time_control"),
        "time_class": g.get("time_class"),
        "rules": rules,
        "eco": eco,
        "opening": name,
        "url": g.get("url"),
        "pgn": pgn,
        # Official Chess.com accuracies exist only for games reviewed on Chess.com; stored as given
        "chesscom_accuracy_white": acc.get("white"),
        "chesscom_accuracy_black": acc.get("black"),
        "imported_at": utcnow(),
    }


def store_game(db: Database, row: dict) -> str:
    """Inserts a game; returns 'new', 'updated' (official accuracies appeared) or 'same'."""
    existing = db.query_one("SELECT id, chesscom_accuracy_white, chesscom_accuracy_black FROM games WHERE external_id = ?",
                            (row["external_id"],))
    if existing is None:
        cols = ", ".join(row)
        db.execute(f"INSERT INTO games({cols}) VALUES ({', '.join('?' * len(row))})", tuple(row.values()))
        return "new"
    if (row["chesscom_accuracy_white"] is not None and existing["chesscom_accuracy_white"] is None) or (
            row["chesscom_accuracy_black"] is not None and existing["chesscom_accuracy_black"] is None):
        db.execute("UPDATE games SET chesscom_accuracy_white = ?, chesscom_accuracy_black = ? WHERE id = ?",
                   (row["chesscom_accuracy_white"], row["chesscom_accuracy_black"], existing["id"]))
        return "updated"
    return "same"


def import_games(
    client: ChessComClient,
    db: Database,
    username: str,
    *,
    months: Optional[int] = 3,
    progress: Optional[Callable[[int, int, ImportResult], None]] = None,
    stop: Optional[threading.Event] = None,
) -> ImportResult:
    """Imports the latest ``months`` monthly archives (all when None)."""
    user = normalize_username(username)
    res = ImportResult(user)
    archives = client.archives(user)
    if months is not None:
        archives = archives[-months:]
    for i, url in enumerate(reversed(archives)):  # newest first
        if stop is not None and stop.is_set():
            res.stopped = True
            break
        try:
            games = client.month_games(url)
        except ChessComError as e:
            res.errors.append(f"{url}: {e}")
            continue
        res.months += 1
        for g in games:
            row = parse_game(g, user)
            if row is None:
                res.skipped_variants += 1
                continue
            outcome = store_game(db, row)
            if outcome == "new":
                res.new += 1
            elif outcome == "updated":
                res.updated += 1
        if progress:
            progress(i + 1, len(archives), res)
    return res
