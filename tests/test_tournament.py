"""Tests for match statistics, SPRT and the match runner."""
from __future__ import annotations

import random

import pytest

from phragmosis.tournament.match import EngineSpec, MatchRunner, TimeControl, load_openings
from phragmosis.tournament.stats import SPRT, MatchStats, elo_to_score, score_to_elo


def test_elo_score_round_trip():
    for elo in (-400, -50, 0, 13.7, 200):
        assert score_to_elo(elo_to_score(elo)) == pytest.approx(elo, abs=1e-6)


def test_elo_interval_contains_estimate():
    st = MatchStats()
    for _ in range(30):
        st.add_pair(1.0, 0.5)
    for _ in range(20):
        st.add_pair(0.5, 0.0)
    e, lo, hi = st.elo()
    assert lo < e < hi
    assert st.games == 100


def _simulate(true_elo: float, seed: int, draw_rate: float = 0.4) -> str:
    rng = random.Random(seed)
    s = elo_to_score(true_elo)
    pw = s - draw_rate / 2
    st, sprt = MatchStats(), SPRT(0, 10)
    while st.games < 100000:
        res = []
        for _ in range(2):
            u = rng.random()
            res.append(1.0 if u < pw else 0.5 if u < pw + draw_rate else 0.0)
        st.add_pair(*res)
        status = sprt.status(st)
        if status != "continue":
            return status
    return "continue"


def test_sprt_error_rates_on_simulated_matches():
    strong = [_simulate(25, i) for i in range(30)]
    weak = [_simulate(-15, 100 + i) for i in range(30)]
    assert strong.count("H1") >= 28
    assert weak.count("H0") >= 28


def test_sprt_bounds():
    s = SPRT(0, 10, 0.05, 0.05)
    assert s.lower == pytest.approx(-2.944, abs=1e-3)
    assert s.upper == pytest.approx(2.944, abs=1e-3)


def test_opening_suite_is_balanced_and_legal():
    chess = pytest.importorskip("chess")
    ops = load_openings()
    assert len(ops) > 500
    for fen in ops[:200]:
        b = chess.Board(fen)
        assert b.is_valid()
        assert not b.is_game_over()


def test_match_runner_plays_paired_games(engine_path, tmp_path):
    ops = load_openings()[:2]
    eng = [str(engine_path)]
    pgn = tmp_path / "m.pgn"
    runner = MatchRunner(
        EngineSpec("A", eng, {"Hash": 8}), EngineSpec("B", eng, {"Hash": 8}), TimeControl(nodes=1500), ops,
        pairs=2, concurrency=1, pgn_path=pgn,
    )
    st = runner.run()
    assert runner.error is None
    assert st.games == 4 and sum(st.pairs) == 2
    text = pgn.read_text()
    assert text.count("[Event ") == 4
    # identical deterministic engines: each pair is a colour-mirrored repeat
    assert st.wins == st.losses
