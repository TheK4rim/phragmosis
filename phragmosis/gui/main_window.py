"""Main window: navigation, pages, status bar, autosave and a careful shutdown."""
from __future__ import annotations

import logging

import chess
from PySide6.QtCore import QSize, Qt, QTimer
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (QApplication, QHBoxLayout, QLabel, QListWidget, QListWidgetItem, QMainWindow,
                               QMessageBox, QProgressDialog, QStackedWidget, QWidget)

from .. import __version__
from . import resources
from .context import AppContext
from .pages.about import AboutPage
from .pages.analysis import AnalysisPage
from .pages.benchmarks import BenchmarksPage
from .pages.chesscom import ChessComPage
from .pages.dashboard import DashboardPage
from .pages.endgames import EndgamesPage
from .pages.openings import OpeningsPage
from .pages.play import AUTOSAVE_KEY as PLAY_AUTOSAVE_KEY
from .pages.play import PlayPage
from .pages.settings import SettingsPage
from .pages.tournaments import TournamentsPage
from .pages.training import TrainingPage

log = logging.getLogger(__name__)

ANALYSIS_AUTOSAVE_KEY = "autosave_analysis"

PAGES = [  # (key, label, class)
    ("dashboard", "Dashboard", DashboardPage),
    ("play", "Play", PlayPage),
    ("analysis", "Analysis", AnalysisPage),
    ("chesscom", "Chess.com", ChessComPage),
    ("training", "Training", TrainingPage),
    ("tournaments", "Tournaments", TournamentsPage),
    ("openings", "Openings", OpeningsPage),
    ("endgames", "Endgames", EndgamesPage),
    ("benchmarks", "Benchmarks", BenchmarksPage),
    ("settings", "Engine Settings", SettingsPage),
    ("about", "About", AboutPage),
]


class MainWindow(QMainWindow):
    def __init__(self, ctx: AppContext):
        super().__init__()
        self.ctx = ctx
        self.setWindowTitle(f"phragmosis {__version__}")
        self.setWindowIcon(resources.app_icon())
        self.resize(1360, 860)
        self.setMinimumSize(QSize(980, 640))
        central = QWidget()
        lay = QHBoxLayout(central)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setSpacing(0)
        self.nav = QListWidget()
        self.nav.setObjectName("nav")
        self.nav.setFixedWidth(178)
        self.nav.setIconSize(QSize(18, 18))
        self.stack = QStackedWidget()
        self.pages: dict[str, QWidget] = {}
        self.keys: list[str] = []
        for key, label, cls in PAGES:
            page = cls(ctx)
            page.setObjectName(f"page-{key}")
            self.pages[key] = page
            self.keys.append(key)
            self.stack.addWidget(page)
            QListWidgetItem(label, self.nav)
        self.nav.currentRowChanged.connect(self.stack.setCurrentIndex)
        lay.addWidget(self.nav)
        page_frame = QWidget()
        pf = QHBoxLayout(page_frame)
        pf.setContentsMargins(12, 10, 12, 6)
        pf.addWidget(self.stack)
        lay.addWidget(page_frame, 1)
        self.setCentralWidget(central)

        self.eval_label = QLabel()
        self.eval_label.setObjectName("muted")
        self.statusBar().addPermanentWidget(self.eval_label)
        self._update_eval_label()
        ctx.settingsChanged.connect(self._update_eval_label)
        ctx.networksChanged.connect(self._update_eval_label)
        ctx.status.connect(lambda msg: self.statusBar().showMessage(msg, 8000))
        ctx.navigate.connect(self.go)
        ctx.openInAnalysis.connect(self.pages["analysis"].load_from_db)
        ctx.playFrom.connect(self.pages["play"].play_from)
        for i in range(min(9, len(self.keys))):
            QShortcut(QKeySequence(f"Ctrl+{i + 1}"), self, activated=lambda i=i: self.nav.setCurrentRow(i))

        self.autosave_timer = QTimer(self)
        self.autosave_timer.setInterval(30_000)
        self.autosave_timer.timeout.connect(self.autosave)
        self.autosave_timer.start()
        self._closing = False
        self.nav.setCurrentRow(0)

    # ------------------------------------------------------------ navigation
    def go(self, key: str) -> None:
        if key in self.keys:
            self.nav.setCurrentRow(self.keys.index(key))

    def current_key(self) -> str:
        return self.keys[self.stack.currentIndex()]

    def _update_eval_label(self) -> None:
        path = self.ctx.engine_path()
        self.eval_label.setText(f"Evaluation: {self.ctx.network_label()}" if path else "Engine not found")

    # ------------------------------------------------------------ crash recovery
    def autosave(self) -> None:
        try:
            a = self.pages["analysis"]
            if a.moves or a.start.fen() != chess.STARTING_FEN:
                self.ctx.db.set_setting(ANALYSIS_AUTOSAVE_KEY, a.autosave_state())
        except Exception:
            log.exception("autosave failed")

    def offer_restore(self) -> None:
        """After an unclean shutdown: offer to restore the game in progress and the analysis board."""
        play = self.ctx.db.get_setting(PLAY_AUTOSAVE_KEY)
        ana = self.ctx.db.get_setting(ANALYSIS_AUTOSAVE_KEY)
        items = (["the game you were playing"] if play else []) + (["the analysis board"] if ana else [])
        if not items:
            return
        r = QMessageBox.question(self, "Restore", "phragmosis did not shut down cleanly last time. Restore "
                                 + " and ".join(items) + "?", QMessageBox.Yes | QMessageBox.No, QMessageBox.Yes)
        if r == QMessageBox.Yes:
            if play:
                self.pages["play"].restore(play)
            if ana:
                self.pages["analysis"].restore_state(ana)
            self.go("play" if play else "analysis")
        self.clear_autosave()

    def clear_autosave(self) -> None:
        self.ctx.db.set_setting(PLAY_AUTOSAVE_KEY, None)
        self.ctx.db.set_setting(ANALYSIS_AUTOSAVE_KEY, None)

    # ------------------------------------------------------------ shutdown
    def closeEvent(self, e) -> None:
        if self._closing:
            e.accept()
            return
        training = self.pages["training"]
        if training.busy():
            r = QMessageBox.warning(
                self, "Training is running",
                "A training session is running. Quitting stops it: the current stage is interrupted and "
                "nothing unfinished is registered. Stop training and quit?",
                QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if r != QMessageBox.Yes:
                e.ignore()
                return
        busy = [label for key, label, _ in PAGES if key not in ("training", "play")
                and hasattr(self.pages[key], "busy") and self.pages[key].busy()]
        if busy:
            r = QMessageBox.question(self, "Quit", "Still working: " + ", ".join(busy) + ". Stop and quit?",
                                     QMessageBox.Yes | QMessageBox.Cancel, QMessageBox.Cancel)
            if r != QMessageBox.Yes:
                e.ignore()
                return
        self._closing = True
        self.autosave_timer.stop()
        if training.busy():
            dlg = QProgressDialog("Stopping the training session…", None, 0, 0, self)
            dlg.setWindowModality(Qt.WindowModal)
            dlg.setMinimumDuration(0)
            dlg.show()
            QApplication.processEvents()
            training.shutdown(timeout=60.0)
            dlg.close()
        for key, page in self.pages.items():
            if key != "training" and hasattr(page, "shutdown"):
                try:
                    page.shutdown()
                except Exception:
                    log.exception("shutdown of page %s failed", key)
        self.clear_autosave()
        self.ctx.shutdown()
        log.info("main window closed")
        e.accept()
