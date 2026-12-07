"""Chess.com: import public games and analyse them with phragmosis."""
from __future__ import annotations

import io
import logging

import chess.pgn
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QMessageBox,
                               QProgressBar, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...analysis.game import AnalysisLimits, GameAnalyzer, save_report
from ...chesscom.client import ChessComClient, ChessComError, normalize_username
from ...chesscom.importer import import_games
from ..workers import TaskWorker

log = logging.getLogger(__name__)


class ChessComPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.task: TaskWorker | None = None
        root = QVBoxLayout(self)
        note = QLabel("Imports finished games that Chess.com publishes through its public Published-Data API. "
                      "No Chess.com login or password is needed, and phragmosis never asks for one. "
                      "<b>Official Chess.com accuracies</b> are shown only when the API provides them; "
                      "<b>Phragmosis accuracy</b> is this program's own metric and is always labelled as such.")
        note.setWordWrap(True)
        note.setTextFormat(Qt.RichText)
        root.addWidget(note)
        bar = QHBoxLayout()
        bar.addWidget(QLabel("Username"))
        self.user = QLineEdit(ctx.settings.chesscom_username)
        self.user.setPlaceholderText("Chess.com username")
        self.user.returnPressed.connect(self.do_import)
        bar.addWidget(self.user)
        bar.addWidget(QLabel("Months"))
        self.months = QSpinBox()
        self.months.setRange(1, 240)
        self.months.setValue(max(1, ctx.settings.chesscom_months))
        bar.addWidget(self.months)
        self.import_btn = QPushButton("Import games")
        self.import_btn.setObjectName("primary")
        self.import_btn.clicked.connect(self.do_import)
        bar.addWidget(self.import_btn)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(lambda: self.task and self.task.cancel())
        self.cancel_btn.setVisible(False)
        bar.addWidget(self.cancel_btn)
        root.addLayout(bar)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        root.addWidget(self.progress)
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(["Date", "White", "Black", "Result", "Type", "Opening (CC0 database)",
                                              "Chess.com acc. W (official)", "Chess.com acc. B (official)",
                                              "Phragmosis acc. W", "Phragmosis acc. B"])
        self.table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        self.table.doubleClicked.connect(lambda _: self.open_selected())
        root.addWidget(self.table, 1)
        bb = QHBoxLayout()
        open_btn = QPushButton("Open in Analysis")
        open_btn.clicked.connect(self.open_selected)
        self.analyze_btn = QPushButton("Analyze selected games")
        self.analyze_btn.clicked.connect(self.analyze_selected)
        bb.addWidget(open_btn)
        bb.addWidget(self.analyze_btn)
        bb.addStretch(1)
        root.addLayout(bb)
        self.ids: list[int] = []
        self.refresh()

    def refresh(self) -> None:
        name = self.user.text().strip().lower()
        rows = self.ctx.db.query(
            "SELECT g.*, (SELECT white_accuracy FROM analyses a WHERE a.game_id = g.id ORDER BY a.id DESC LIMIT 1) AS pw, "
            "(SELECT black_accuracy FROM analyses a WHERE a.game_id = g.id ORDER BY a.id DESC LIMIT 1) AS pb "
            "FROM games g WHERE g.source = 'chesscom' AND (? = '' OR g.username = ?) ORDER BY g.end_time DESC LIMIT 2000",
            (name, name))
        self.ids = [r["id"] for r in rows]
        self.table.setRowCount(len(rows))

        def f(v):
            return "–" if v is None else f"{v:.1f}"

        for i, r in enumerate(rows):
            cells = [r["date"] or "", r["white"] or "", r["black"] or "", r["result"] or "", r["time_class"] or "",
                     f"{r['eco'] or ''} {r['opening'] or ''}".strip() or "–", f(r["chesscom_accuracy_white"]),
                     f(r["chesscom_accuracy_black"]), f(r["pw"]), f(r["pb"])]
            for j, c in enumerate(cells):
                self.table.setItem(i, j, QTableWidgetItem(c))
        self.status.setText(f"{len(rows)} imported game(s)" + (f" for {name}" if name else "") + ".")

    def _busy(self, busy: bool) -> None:
        self.import_btn.setEnabled(not busy)
        self.analyze_btn.setEnabled(not busy)
        self.cancel_btn.setVisible(busy)
        self.progress.setVisible(busy)

    def do_import(self) -> None:
        try:
            user = normalize_username(self.user.text())
        except ChessComError as e:
            QMessageBox.warning(self, "Chess.com", str(e))
            return
        self.ctx.settings.chesscom_username = user
        self.ctx.settings.chesscom_months = self.months.value()
        self.ctx.settings.save(self.ctx.db)
        months = self.months.value()
        db = self.ctx.db

        def job(report, stop):
            client = ChessComClient(db)
            return import_games(client, db, user, months=months, stop=stop,
                                progress=lambda done, total, res: report((done, total, res.new)))

        self.task = TaskWorker(job, self)
        self.task.progress.connect(lambda p: (self.progress.setRange(0, p[1]), self.progress.setValue(p[0]),
                                              self.status.setText(f"Month {p[0]}/{p[1]} · {p[2]} new game(s)")))
        self.task.done.connect(self._import_done)
        self.task.failed.connect(self._failed)
        self.progress.setRange(0, 0)
        self._busy(True)
        self.status.setText("Contacting the Chess.com API…")
        self.task.start()

    def _import_done(self, res) -> None:
        self._busy(False)
        self.refresh()
        msg = (f"Imported {res.new} new game(s) from {res.months} month(s)"
               + (f", {res.updated} updated with official accuracies" if res.updated else "")
               + (f", {res.skipped_variants} variant game(s) skipped" if res.skipped_variants else "") + ".")
        if res.errors:
            msg += " Errors: " + "; ".join(res.errors[:3])
        if res.stopped:
            msg += " (cancelled)"
        self.status.setText(msg)

    def _failed(self, msg: str) -> None:
        self._busy(False)
        self.refresh()
        self.status.setText(f"Failed: {msg}")
        QMessageBox.warning(self, "Chess.com", msg)

    def _selected_ids(self) -> list[int]:
        return [self.ids[r.row()] for r in self.table.selectionModel().selectedRows()]

    def open_selected(self) -> None:
        ids = self._selected_ids()
        if not ids:
            return
        self.ctx.openInAnalysis.emit({"game_id": ids[0]})
        self.ctx.navigate.emit("analysis")

    def analyze_selected(self) -> None:
        ids = self._selected_ids()
        if not ids:
            QMessageBox.information(self, "Analyze", "Select one or more games first.")
            return
        path = self.ctx.engine_path()
        if path is None:
            QMessageBox.warning(self, "Analyze", "The engine was not found. Set its path in Engine Settings.")
            return
        s = self.ctx.settings
        limits = AnalysisLimits(depth=None if s.game_analysis_movetime > 0 else s.game_analysis_depth,
                                movetime=s.game_analysis_movetime or None, multipv=s.game_analysis_multipv,
                                threads=s.threads, hash_mb=s.hash_mb)
        db, eval_file, label = self.ctx.db, self.ctx.eval_file_option(), self.ctx.network_label()
        settings = self.ctx.classification_settings()
        pgns = {gid: db.query_one("SELECT pgn FROM games WHERE id = ?", (gid,))["pgn"] for gid in ids}

        def job(report, stop):
            done = 0
            with GameAnalyzer(path, eval_file=eval_file, network_name=label, limits=limits, settings=settings,
                              syzygy_path=s.syzygy_path) as an:
                for i, gid in enumerate(ids):
                    if stop.is_set():
                        break
                    game = chess.pgn.read_game(io.StringIO(pgns[gid]))
                    if game is None:
                        continue
                    rep = an.analyse_game(game, stop=stop,
                                          progress=lambda d, t, _r, i=i: report((i, len(ids), d, t)))
                    if rep.complete:
                        save_report(db, gid, rep)
                        done += 1
            return done

        self.task = TaskWorker(job, self)
        self.task.progress.connect(lambda p: (self.progress.setRange(0, p[3]), self.progress.setValue(p[2]),
                                              self.status.setText(f"Analysing game {p[0] + 1}/{p[1]}: position {p[2]}/{p[3]}")))
        self.task.done.connect(lambda n: (self._busy(False), self.refresh(), self.status.setText(f"Analysed {n} game(s).")))
        self.task.failed.connect(self._failed)
        self._busy(True)
        self.task.start()

    def busy(self) -> bool:
        return self.task is not None and self.task.isRunning()

    def shutdown(self) -> None:
        if self.task is not None and self.task.isRunning():
            self.task.cancel()
            self.task.wait(15000)
