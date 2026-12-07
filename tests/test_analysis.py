"""Game analysis: classification, accuracy and verified explanations (real engine searches)."""
import io

import chess
import chess.pgn
import pytest

from phragmosis.analysis.game import AnalysisLimits, GameAnalyzer, load_report, save_report
from phragmosis.analysis.scoring import ClassificationSettings, Eval, expected_score, material_balance, move_accuracy
from phragmosis.core.db import Database


def game_from(fen=None, moves=(), pgn=None):
    if pgn:
        return chess.pgn.read_game(io.StringIO(pgn))
    g = chess.pgn.Game()
    g.setup(chess.Board(fen))
    node, b = g, g.board()
    for san in moves:
        mv = b.parse_san(san)
        node = node.add_variation(mv)
        b.push(mv)
    return g


@pytest.fixture(scope="module")
def analyzer(request):
    from tests.conftest import find_engine

    path = find_engine()
    if path is None:
        pytest.skip("engine not built")
    an = GameAnalyzer(path, eval_file="<hce>", limits=AnalysisLimits(depth=13, multipv=2))
    an.open()
    request.addfinalizer(an.close)
    return an


def test_eval_and_expected_score():
    assert expected_score(Eval(cp=0)) == 0.5
    assert expected_score(Eval(cp=175)) == pytest.approx(1 / (1 + 2.718281828 ** -1), rel=1e-6)
    assert expected_score(Eval(mate=3, wins=True)) == 1.0 and expected_score(Eval(mate=0, wins=False)) == 0.0
    assert Eval(cp=35).negate() == Eval(cp=-35) and Eval(mate=2, wins=True).negate() == Eval(mate=2, wins=False)
    assert Eval(mate=2, wins=False).text() == "#-2" and Eval(cp=-150).text() == "-1.50"
    assert Eval.from_json(Eval(mate=4, wins=True).to_json()) == Eval(mate=4, wins=True)
    assert move_accuracy(0) == 100.0 and 50 < move_accuracy(10) < 52
    assert material_balance(chess.Board(), chess.WHITE) == 0


def test_settings_validation():
    with pytest.raises(ValueError):
        ClassificationSettings(good_max_loss=1.0, excellent_max_loss=2.0).validate()
    s = ClassificationSettings.from_dict({"mistake_max_loss": 25.0, "unknown": 1})
    assert s.mistake_max_loss == 25.0


def test_brilliant_requires_verified_sacrifice(analyzer):
    # Queen sacrifice that forces mate (Philidor pattern): the engine's own line must show it
    rep = analyzer.analyse_game(game_from("r6k/1p4pp/7N/3Q4/8/8/1r3PPP/6K1 w - - 0 1", ["Qg8+", "Rxg8", "Nf7#"]))
    q, r, n = rep.moves
    assert q.classification == "Brilliant"
    assert q.explanations[0]["kind"] == "proven" and "checkmate" in q.explanations[0]["text"]
    assert r.classification == "Forced"
    assert n.classification == "Best" and any("mate in 1" in e["text"] for e in n.explanations)


def test_hanging_piece_is_explained_by_the_engine_line(analyzer):
    rep = analyzer.analyse_game(game_from("r5k1/5ppp/8/3p4/8/8/3N1PPP/4R1K1 w - - 0 1", ["Ne4", "dxe4"]))
    ne4, dxe4 = rep.moves
    assert ne4.classification in ("Mistake", "Blunder")
    proven = [e["text"] for e in ne4.explanations if e["kind"] == "proven"]
    assert any("Loses material" in t and "dxe4" in t and "knight" in t for t in proven)
    assert dxe4.classification == "Best"  # a plain capture is not a sacrifice
    assert rep.accuracy["white"] < 30 and rep.accuracy["black"] == 100.0


def test_mate_blunder_and_book(analyzer):
    pgn = "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"
    rep = analyzer.analyse_game(game_from(pgn=pgn))
    by_san = {m.san: m for m in rep.moves}
    assert by_san["e4"].classification == "Book" and by_san["e5"].classification == "Book"
    nf6 = by_san["Nf6"]
    assert nf6.classification == "Blunder"
    assert any(e["kind"] == "proven" and "mate in 1" in e["text"] and "Qxf7#" in e["text"] for e in nf6.explanations)
    assert rep.counts["black"]["Blunder"] == 1


def test_report_roundtrip(analyzer, tmp_path, monkeypatch):
    monkeypatch.setenv("PHRAGMOSIS_HOME", str(tmp_path))
    db = Database(tmp_path / "a.db")
    pgn = "1. e4 e5 2. Qh5 Nc6 3. Bc4 Nf6 4. Qxf7# 1-0"
    db.execute("INSERT INTO games(source, pgn, imported_at) VALUES ('pgn', ?, 'now')", (pgn,))
    rep = analyzer.analyse_game(game_from(pgn=pgn))
    aid = save_report(db, 1, rep)
    back = load_report(db, aid)
    assert [m.classification for m in back.moves] == [m.classification for m in rep.moves]
    assert back.accuracy == rep.accuracy and back.moves[5].explanations == rep.moves[5].explanations
    assert back.moves[5].eval_played == rep.moves[5].eval_played
