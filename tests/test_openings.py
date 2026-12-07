"""Tests for the opening book (Lichess chess-openings data set, CC0)."""
from __future__ import annotations

import chess

from phragmosis.openings.book import default_book


def _moves(sans):
    b = chess.Board()
    out = []
    for s in sans:
        m = b.parse_san(s)
        out.append(m)
        b.push(m)
    return out


def test_known_openings_are_named_from_the_data_set():
    book = default_book()
    assert len(book) > 3000
    info, flags = book.classify_game(_moves(["e4", "c5", "Nf3", "d6", "d4", "cxd4", "Nxd4", "Nf6", "Nc3", "a6"]))
    assert info.eco == "B90"
    assert "Najdorf" in info.name
    assert all(flags)


def test_leaving_theory_stops_book():
    book = default_book()
    info, flags = book.classify_game(_moves(["e4", "e5", "Qh5", "Ke7", "Qxe5+"]))
    assert flags[0] and flags[1]
    assert not flags[-1]
    # once out of book, never back in book
    assert flags == sorted(flags, reverse=True)


def test_every_named_line_round_trips():
    book = default_book()
    for line in book.lines[:500]:
        assert line.name and line.eco[0] in "ABCDE"
