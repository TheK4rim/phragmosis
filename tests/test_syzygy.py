"""Syzygy tablebase support in the engine (needs a few small tables).

Set PHRAGMOSIS_SYZYGY_TEST to a folder with at least KQvK, KRvK, KPvK, KBvK,
KNvK, KBNvK, KRvKP and KQvKR (.rtbw and .rtbz). CI downloads them from the
python-chess repository (data/syzygy/regular)."""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import chess
import chess.engine
import chess.syzygy
import pytest

TB = os.environ.get("PHRAGMOSIS_SYZYGY_TEST", "")
NEEDED = ["KQvK", "KRvK", "KPvK", "KBvK", "KNvK", "KBNvK", "KRvKP", "KQvKR"]
pytestmark = pytest.mark.skipif(
    not TB or not all(Path(TB, f"{t}.{e}").exists() for t in NEEDED for e in ("rtbw", "rtbz")),
    reason="set PHRAGMOSIS_SYZYGY_TEST to a folder with the small Syzygy test tables")


@pytest.fixture(scope="module")
def engine(engine_path):
    eng = chess.engine.SimpleEngine.popen_uci([str(engine_path)])
    eng.configure({"SyzygyPath": TB, "Hash": 32, "Threads": 1})
    yield eng
    eng.quit()


@pytest.fixture(scope="module")
def tables():
    with chess.syzygy.open_tablebase(TB) as tb:
        yield tb


def test_uci_reports_loaded_tables(engine_path):
    out = subprocess.run([str(engine_path)], input=f"setoption name SyzygyPath value {TB}\nquit\n", capture_output=True,
                         text=True, timeout=30).stdout
    line = next(l for l in out.splitlines() if "Syzygy:" in l)
    wdl = int(line.split("Syzygy: ")[1].split()[0])
    assert wdl >= len(NEEDED) and line.endswith("up to 4 pieces")


@pytest.mark.parametrize("fen", [
    "8/8/8/4k3/8/8/8/3QK3 w - - 0 1",          # KQvK win
    "8/8/8/4k3/8/8/8/3QK3 w - - 60 80",        # with a high 50-move counter
    "8/8/8/8/8/4k3/4P3/4K3 w - - 0 1",         # KPvK draw
    "8/8/8/8/1k6/8/1p6/1K4R1 w - - 0 1",       # KRvKP
    "8/8/8/3k4/8/8/2r5/K3Q3 w - - 0 1",        # KQvKR
    "8/8/8/4k3/8/8/8/2B1KN2 w - - 0 1",        # KBNvK
    "8/8/8/8/8/2k5/2p5/2K1R3 b - - 0 1",       # KRvKP, the pawn side to move
])
def test_root_move_keeps_the_tablebase_result(engine, tables, fen):
    board = chess.Board(fen)
    before = tables.probe_wdl(board)
    info = engine.analyse(board, chess.engine.Limit(depth=10))
    move = info["pv"][0]
    board.push(move)
    after = 2 if board.is_checkmate() else -tables.probe_wdl(board)
    if before > 0:
        assert after > 0, "a winning position must stay winning"
    else:
        assert after == before


def test_tablebase_win_is_reported(engine):
    info = engine.analyse(chess.Board("8/8/8/4k3/8/8/8/3QK3 w - - 0 1"), chess.engine.Limit(depth=8))
    score = info["score"].white()
    assert score.is_mate() or score.score() >= 19000


def test_in_search_probes_are_counted(engine):
    # five pieces: not in the test tables, but captures lead into them
    info = engine.analyse(chess.Board("8/8/8/3k4/8/8/P1r5/K3Q3 w - - 0 1"), chess.engine.Limit(depth=12))
    assert info.get("tbhits", 0) > 0


def test_converts_kbn_v_k(engine):
    board = chess.Board("8/8/8/4k3/8/8/8/2B1KN2 w - - 0 1")
    while not board.is_game_over() and not board.is_repetition(3) and board.halfmove_clock < 100:
        board.push(engine.play(board, chess.engine.Limit(time=0.05), game="kbnk").move)
    assert board.is_checkmate() and board.turn == chess.BLACK
