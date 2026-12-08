"""GUI tests (pytest-qt, offscreen). The most important guarantee tested here:
training starts only through the confirmed TRAIN workflow — never on start-up,
on navigation, or when the confirmation dialog is cancelled or closed."""
from __future__ import annotations

import os
import time
from pathlib import Path

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")
pytest.importorskip("pytestqt")

import chess  # noqa: E402
from PySide6.QtCore import QPointF, Qt, QTimer  # noqa: E402
from PySide6.QtWidgets import QApplication, QDialog, QMessageBox  # noqa: E402


@pytest.fixture
def boxes(monkeypatch):
    """Replaces modal message boxes; records them and answers 'No' to questions."""
    calls = []

    def make(kind, ret):
        def f(*args, **_kw):
            calls.append((kind, args[1] if len(args) > 1 else "", args[2] if len(args) > 2 else ""))
            return ret
        return f

    monkeypatch.setattr(QMessageBox, "information", make("information", QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "warning", make("warning", QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "critical", make("critical", QMessageBox.Ok))
    monkeypatch.setattr(QMessageBox, "question", make("question", QMessageBox.No))
    return calls


@pytest.fixture
def ctx(tmp_path, monkeypatch, qapp, engine_path):
    monkeypatch.setenv("PHRAGMOSIS_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("PHRAGMOSIS_ENGINE", str(engine_path))
    from phragmosis.core.db import Database
    from phragmosis.gui.context import AppContext

    db = Database()
    c = AppContext(db)
    yield c
    c.shutdown()
    db.close()


def run_count(ctx) -> int:
    return ctx.db.query_one("SELECT COUNT(*) AS n FROM training_runs")["n"]


def wait_until(qtbot, cond, timeout=60.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        qtbot.wait(50)
    return cond()


# ------------------------------------------------------------------ training never starts by itself
def test_no_training_on_startup_or_navigation(ctx, qtbot, boxes):
    from phragmosis.gui.main_window import MainWindow

    win = MainWindow(ctx)
    qtbot.addWidget(win)
    win.show()
    for key in win.keys:
        win.go(key)
        qtbot.wait(30)
    assert run_count(ctx) == 0
    assert ctx.training_session is None
    assert win.pages["training"].session is None
    assert not (Path(os.environ["PHRAGMOSIS_HOME"]) / "runs").exists() or not any(
        (Path(os.environ["PHRAGMOSIS_HOME"]) / "runs").iterdir())
    win.close()


def _training_page(ctx, qtbot):
    from phragmosis.gui.pages.training import TrainingPage
    from phragmosis.training.hardware import detect

    page = TrainingPage(ctx)
    qtbot.addWidget(page)
    page._hw_detected(detect())  # what the page does after its background detection
    page.games.setValue(2)
    return page


@pytest.mark.parametrize("how", ["cancel", "close", "enter", "start-disabled"])
def test_train_dialog_without_confirmation_starts_nothing(ctx, qtbot, boxes, monkeypatch, how):
    from phragmosis.gui.pages import training as tp

    page = _training_page(ctx, qtbot)
    started = []
    monkeypatch.setattr(tp.TrainingPage, "_start_session", lambda self, cfg, engine: started.append(cfg))
    seen = {}

    def interact():
        dlg = QApplication.activeModalWidget()
        assert isinstance(dlg, tp.TrainConfirmDialog)
        seen["start_enabled"] = dlg.start.isEnabled()
        seen["cancel_default"] = dlg.cancel.isDefault()
        if how == "cancel":
            dlg.cancel.click()
        elif how == "close":
            dlg.close()
        elif how == "enter":
            from PySide6.QtTest import QTest

            QTest.keyClick(dlg, Qt.Key_Return)
        else:  # clicking the disabled Start button does nothing; then the dialog is closed
            dlg.start.click()
            seen["still_open"] = dlg.isVisible()
            dlg.reject()

    QTimer.singleShot(200, interact)
    page.train_btn.click()
    assert seen["start_enabled"] is False
    assert seen["cancel_default"] is True
    if how == "start-disabled":
        assert seen["still_open"] is True
    assert started == []
    assert page.session is None and ctx.training_session is None
    assert run_count(ctx) == 0


def test_train_dialog_confirmed_starts_exactly_once(ctx, qtbot, boxes, monkeypatch):
    from phragmosis.gui.pages import training as tp

    page = _training_page(ctx, qtbot)
    started = []
    monkeypatch.setattr(tp.TrainingPage, "_start_session", lambda self, cfg, engine: started.append((cfg, engine)))

    def interact():
        dlg = QApplication.activeModalWidget()
        dlg.check.setChecked(True)
        assert dlg.start.isEnabled()
        dlg.start.click()

    QTimer.singleShot(200, interact)
    page.train_btn.click()
    assert len(started) == 1
    cfg, engine = started[0]
    assert cfg.games == 2 and Path(engine).name.startswith("phragmosis")


def test_confirm_dialog_rejects_accept_without_tick(qapp):
    from phragmosis.gui.pages.training import TrainConfirmDialog

    dlg = TrainConfirmDialog(["summary"], ["warning"])
    dlg.buttons.accepted.emit()  # even a forced accept signal does nothing without the tick
    assert dlg.result() != QDialog.Accepted
    dlg.check.setChecked(True)
    dlg.buttons.accepted.emit()
    assert dlg.result() == QDialog.Accepted


def test_training_controls_disabled_without_session(ctx, qtbot):
    page = _training_page(ctx, qtbot)
    page._set_controls()
    assert page.train_btn.isEnabled()
    for b in (page.pause_btn, page.resume_btn, page.stop_btn, page.kill_btn):
        assert not b.isEnabled()


# ------------------------------------------------------------------ board and pages
def test_board_click_move_and_illegal_move(qtbot):
    from phragmosis.gui.board import BoardWidget

    w = BoardWidget()
    qtbot.addWidget(w)
    w.resize(480, 480)
    w.show()
    board = chess.Board()
    w.set_board(board)
    w.set_interactive({chess.WHITE})
    moves = []
    w.moveMade.connect(moves.append)

    def click(sq):
        c = w.square_rect(sq).center()
        qtbot.mouseClick(w, Qt.LeftButton, pos=QPointF(c).toPoint())

    click(chess.E2)
    click(chess.E5)  # illegal: nothing emitted
    assert moves == []
    click(chess.E2)
    click(chess.E4)
    assert moves == [chess.Move.from_uci("e2e4")]


def test_analysis_page_loads_pgn_and_navigates(ctx, qtbot, boxes):
    from phragmosis.gui.pages.analysis import AnalysisPage

    page = AnalysisPage(ctx)
    qtbot.addWidget(page)
    page.load_from_db({"pgn": "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 *"})
    assert len(page.moves) == 6
    page.go_first()
    assert page.current_board().fen() == chess.STARTING_FEN
    page.go_next()
    page.go_next()
    assert page.current_board().fen().startswith("rnbqkbnr/pppp1ppp/8/4p3/4P3/")
    state = page.autosave_state()
    page.set_fen("8/8/8/4k3/8/8/8/3QK3 w - - 0 1")
    page.restore_state(state)
    assert len(page.moves) == 6 and page.ply == 2


def test_settings_reject_inconsistent_thresholds(ctx, qtbot, boxes):
    from phragmosis.gui.pages.settings import SettingsPage

    page = SettingsPage(ctx)
    qtbot.addWidget(page)
    page.class_widgets["good_max_loss"].setValue(1.0)  # below excellent (2.0)
    page.save()
    assert any(k == "warning" for k, *_ in boxes)
    assert ctx.settings.classification == {}  # nothing was stored
    page.load()
    page.class_widgets["mistake_max_loss"].setValue(25.0)
    page.save()
    assert ctx.settings.classification["mistake_max_loss"] == 25.0
    from phragmosis.core.settings import AppSettings

    assert AppSettings.load(ctx.db).classification["mistake_max_loss"] == 25.0


def test_settings_network_file_choice(ctx, qtbot, boxes, monkeypatch, tmp_path):
    """'Network file…' checks the chosen file; cancel or a wrong file change nothing; Save stores the path."""
    import struct

    from PySide6.QtWidgets import QFileDialog

    from phragmosis.gui.pages.settings import BROWSE_NETWORK, SettingsPage

    page = SettingsPage(ctx)
    qtbot.addWidget(page)
    browse = page.network.findData(BROWSE_NETWORK)
    assert browse == page.network.count() - 1
    before = page.network.currentData()

    def choose(result):
        monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (result, ""))
        page.network.setCurrentIndex(page.network.findData(BROWSE_NETWORK))
        page.network.activated.emit(page.network.findData(BROWSE_NETWORK))

    choose("")  # cancelled
    assert page.network.currentData() == before and not boxes
    bad = tmp_path / "bad.pnn"
    bad.write_bytes(b"not a network" * 10)
    choose(str(bad))
    assert page.network.currentData() == before
    assert [k for k, *_ in boxes] == ["warning"]
    good = tmp_path / "net.pnn"
    good.write_bytes(b"PHRN" + struct.pack("<6I", 1, 768, 128, 255, 64, 400) + b"test".ljust(64, b"\0"))
    choose(str(good))
    assert page.network.currentData() == str(good.resolve())
    assert "128 hidden" in page.network.currentText()
    assert ctx.settings.network == "champion"  # nothing is stored before Save
    page.save()
    assert ctx.settings.network == str(good.resolve())
    assert ctx.eval_file_option() == str(good.resolve())
    again = SettingsPage(ctx)  # the chosen file stays selected when the page is built again
    qtbot.addWidget(again)
    assert again.network.currentData() == str(good.resolve())
    assert again.network.itemData(again.network.count() - 1) == BROWSE_NETWORK


def test_play_page_idle_clock_shows_time_control(ctx, qtbot):
    from phragmosis.gui.pages.play import TIME_CONTROLS, PlayPage

    page = PlayPage(ctx)
    qtbot.addWidget(page)
    idx = next(i for i, tc in enumerate(TIME_CONTROLS) if tc[1] == 300)
    page.tc.setCurrentIndex(idx)
    assert page.bottom_clock.text().startswith("5:00")


def test_play_page_engine_replies(ctx, qtbot, boxes):
    from phragmosis.gui.pages.play import TIME_CONTROLS, PlayPage

    page = PlayPage(ctx)
    qtbot.addWidget(page)
    page.color.setCurrentText("White")
    page.tc.setCurrentIndex(next(i for i, tc in enumerate(TIME_CONTROLS) if tc[0] == "Fixed nodes"))
    page.nodes.setValue(2000)
    page.new_game()
    page.on_user_move(chess.Move.from_uci("e2e4"))
    assert wait_until(qtbot, lambda: len(page.board.move_stack) == 2, 30)
    reply = page.board.move_stack[1]
    assert reply in chess.Board("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1").legal_moves
    page.shutdown()


def test_endgames_page_probes_tables(ctx, qtbot, boxes):
    tb = os.environ.get("PHRAGMOSIS_SYZYGY_TEST")
    if not tb or not Path(tb, "KQvK.rtbw").exists():
        pytest.skip("set PHRAGMOSIS_SYZYGY_TEST to a folder with KQvK tables")
    from phragmosis.gui.pages.endgames import EndgamesPage

    ctx.settings.syzygy_path = tb
    page = EndgamesPage(ctx)
    qtbot.addWidget(page)
    page.set_fen("8/8/8/4k3/8/8/8/3QK3 w - - 0 1")
    assert page.result.text().startswith("White to move: Win")
    assert page.moves.rowCount() > 10
    assert page.moves.item(page.moves.rowCount() - 1, 1).text() in ("Draw", "Loss", "Win")


def test_tournament_runs_and_is_recorded(ctx, qtbot, boxes, engine_path):
    from phragmosis.gui.pages.tournaments import TournamentsPage

    ctx.settings.external_engines = [{"name": "phragmosis copy", "path": str(engine_path)}]
    page = TournamentsPage(ctx)
    qtbot.addWidget(page)
    for i in range(page.engines.count()):
        page.engines.item(i).setCheckState(Qt.Checked)
    page.tc_kind.setCurrentIndex(1)  # nodes per move
    page.tc_value.setValue(1500)
    page.pairs.setValue(1)
    page.conc.setValue(1)
    page.start()
    assert wait_until(qtbot, lambda: not page.busy() and page.start_btn.isEnabled(), 180)
    row = ctx.db.query_one("SELECT * FROM tournaments ORDER BY id DESC LIMIT 1")
    assert row["status"] == "finished"
    import json

    res = json.loads(row["results_json"])
    (only,) = res.values()
    assert only["wins"] + only["draws"] + only["losses"] == 2
    assert Path(row["pgn_path"]).read_text().count("[Event ") == 2


def test_benchmark_bench_is_recorded(ctx, qtbot, boxes):
    from phragmosis.gui.pages.benchmarks import BenchmarksPage

    page = BenchmarksPage(ctx)
    qtbot.addWidget(page)
    page.depth.setValue(5)
    page.run_bench()
    assert wait_until(qtbot, lambda: not page.busy(), 120)
    row = ctx.db.query_one("SELECT * FROM benchmarks ORDER BY id DESC LIMIT 1")
    assert row["kind"] == "bench" and row["depth"] == 5 and row["nodes"] > 0 and row["nps"] > 0
    assert page.table.rowCount() == 1
