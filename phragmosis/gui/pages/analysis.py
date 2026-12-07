"""Analysis: live engine analysis, full-game reports with classifications and verified explanations."""
from __future__ import annotations

import html
import io
import logging
from typing import Optional

import chess
import chess.pgn
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QColor, QGuiApplication, QKeySequence, QShortcut
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QDialog, QDialogButtonBox, QFileDialog, QHBoxLayout,
                               QHeaderView, QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton, QSpinBox,
                               QSplitter, QTableWidget, QTableWidgetItem, QTabWidget, QTextBrowser, QVBoxLayout, QWidget)

from ...analysis.classify import CLASSES, MoveReport
from ...analysis.game import AnalysisLimits, GameAnalyzer, GameReport, load_report, save_report
from ...analysis.scoring import Eval
from ...core.db import utcnow
from .. import theme
from ..board import BoardWidget
from ..widgets import EvalBar
from ..workers import AnalysisWorker, TaskWorker

log = logging.getLogger(__name__)


def white_pov(ev: Optional[Eval], color_to_move: bool) -> Optional[Eval]:
    if ev is None:
        return None
    return ev if color_to_move == chess.WHITE else ev.negate()


def san_line(board: chess.Board, moves: list[chess.Move], limit: int = 14) -> str:
    b = board.copy(stack=False)
    out = []
    for i, m in enumerate(moves[:limit]):
        if m not in b.legal_moves:
            break
        if b.turn == chess.WHITE:
            out.append(f"{b.fullmove_number}.")
        elif i == 0:
            out.append(f"{b.fullmove_number}...")
        out.append(b.san(m))
        b.push(m)
    return " ".join(out)


class PasteDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Load PGN or FEN")
        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("Paste a PGN game or a FEN position:"))
        self.text = QPlainTextEdit()
        self.text.setMinimumSize(520, 260)
        lay.addWidget(self.text)
        bb = QDialogButtonBox(QDialogButtonBox.Ok | QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        lay.addWidget(bb)


class AnalysisPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.start = chess.Board()
        self.moves: list[chess.Move] = []
        self.ply = 0
        self.var_base: Optional[int] = None
        self.var_moves: list[chess.Move] = []
        self.headers: dict = {}
        self.game_id: Optional[int] = None
        self.report: Optional[GameReport] = None
        self.official: dict = {}
        self.worker: Optional[AnalysisWorker] = None
        self.task: Optional[TaskWorker] = None
        self.lines: list[dict] = []
        self._build()
        self._restart_timer = QTimer(self)
        self._restart_timer.setSingleShot(True)
        self._restart_timer.setInterval(120)
        self._restart_timer.timeout.connect(self._start_live)
        self.refresh()

    # ------------------------------------------------------------ ui
    def _build(self) -> None:
        root = QVBoxLayout(self)
        bar = QHBoxLayout()
        for text, slot in (("Open PGN…", self.open_pgn), ("Paste PGN/FEN…", self.paste), ("New board", self.new_board),
                           ("Copy FEN", self.copy_fen), ("Copy PGN", self.copy_pgn)):
            b = QPushButton(text)
            b.clicked.connect(slot)
            bar.addWidget(b)
        bar.addStretch(1)
        self.analyze_btn = QPushButton("Analyze full game")
        self.analyze_btn.setObjectName("primary")
        self.analyze_btn.clicked.connect(self.analyze_game)
        self.cancel_btn = QPushButton("Cancel")
        self.cancel_btn.clicked.connect(self.cancel_analysis)
        self.cancel_btn.setVisible(False)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.progress.setMaximumWidth(220)
        bar.addWidget(self.progress)
        bar.addWidget(self.cancel_btn)
        bar.addWidget(self.analyze_btn)
        root.addLayout(bar)

        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        brow = QHBoxLayout()
        self.evalbar = EvalBar()
        self.board = BoardWidget()
        self.board.moveMade.connect(self.on_user_move)
        brow.addWidget(self.evalbar)
        brow.addWidget(self.board, 1)
        ll.addLayout(brow, 1)
        nav = QHBoxLayout()
        for text, slot, key in (("⏮", self.go_first, "Home"), ("◀", self.go_prev, "Left"), ("▶", self.go_next, "Right"),
                                ("⏭", self.go_last, "End")):
            b = QPushButton(text)
            b.setFixedWidth(44)
            b.clicked.connect(slot)
            nav.addWidget(b)
            QShortcut(QKeySequence(key), self, activated=slot)
        flip = QPushButton("Flip")
        flip.clicked.connect(lambda: (self.board.set_flipped(not self.board.flipped), self._sync_evalbar_flip()))
        nav.addWidget(flip)
        self.exit_var = QPushButton("Back to game")
        self.exit_var.clicked.connect(self.exit_variation)
        self.exit_var.setVisible(False)
        nav.addWidget(self.exit_var)
        nav.addStretch(1)
        self.engine_toggle = QCheckBox("Engine")
        self.engine_toggle.setChecked(False)
        self.engine_toggle.toggled.connect(self._engine_toggled)
        nav.addWidget(self.engine_toggle)
        nav.addWidget(QLabel("Lines"))
        self.multipv = QSpinBox()
        self.multipv.setRange(1, 5)
        self.multipv.setValue(max(1, min(5, self.ctx.settings.analysis_multipv)))
        self.multipv.valueChanged.connect(lambda _: self._schedule_live())
        nav.addWidget(self.multipv)
        ll.addLayout(nav)
        self.position_label = QLabel()
        self.position_label.setObjectName("muted")
        ll.addWidget(self.position_label)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        # engine lines
        eng = QWidget()
        el = QVBoxLayout(eng)
        self.engine_status = QLabel("Engine off. Tick “Engine” to analyse the current position.")
        self.engine_status.setObjectName("muted")
        self.engine_status.setWordWrap(True)
        el.addWidget(self.engine_status)
        self.lines_table = QTableWidget(0, 3)
        self.lines_table.setHorizontalHeaderLabels(["Eval", "Depth", "Line"])
        self.lines_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.lines_table.verticalHeader().setVisible(False)
        self.lines_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.lines_table.setWordWrap(True)
        el.addWidget(self.lines_table)
        self.tabs.addTab(eng, "Engine")
        # moves + explanation
        mv = QWidget()
        ml = QVBoxLayout(mv)
        self.summary = QLabel()
        self.summary.setWordWrap(True)
        self.summary.setTextFormat(Qt.RichText)
        ml.addWidget(self.summary)
        self.move_table = QTableWidget(0, 2)
        self.move_table.setHorizontalHeaderLabels(["White", "Black"])
        self.move_table.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.move_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.move_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.move_table.cellClicked.connect(self._move_clicked)
        ml.addWidget(self.move_table, 2)
        self.explain = QTextBrowser()
        self.explain.setOpenExternalLinks(False)
        ml.addWidget(self.explain, 1)
        self.tabs.addTab(mv, "Moves")
        self.report_view = QTextBrowser()
        self.tabs.addTab(self.report_view, "Report")
        self.tabs.setCurrentIndex(1)
        rl.addWidget(self.tabs)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        root.addWidget(split, 1)

    # ------------------------------------------------------------ position model
    def current_line(self) -> list[chess.Move]:
        if self.var_base is not None:
            return self.moves[: self.var_base] + self.var_moves
        return self.moves[: self.ply]

    def current_board(self) -> chess.Board:
        b = self.start.copy()
        for m in self.current_line():
            b.push(m)
        return b

    def load_game(self, game: chess.pgn.Game, *, game_id: Optional[int] = None, report: Optional[GameReport] = None,
                  official: Optional[dict] = None) -> None:
        self.stop_live()
        self.start = game.board()
        self.moves = list(game.mainline_moves())
        self.headers = dict(game.headers)
        self.game_id = game_id
        self.report = report
        self.official = official or {}
        self.var_base, self.var_moves = None, []
        self.ply = len(self.moves) if report is None else 0
        self.refresh()
        self._render_report()

    def load_from_db(self, req: dict) -> None:
        gid = req.get("game_id")
        row = self.ctx.db.query_one("SELECT * FROM games WHERE id = ?", (gid,)) if gid else None
        pgn = req.get("pgn") or (row["pgn"] if row else None)
        if not pgn:
            return
        game = chess.pgn.read_game(io.StringIO(pgn))
        if game is None:
            QMessageBox.warning(self, "Analysis", "The game could not be read.")
            return
        report = None
        aid = req.get("analysis_id")
        if aid is None and gid:
            a = self.ctx.db.query_one("SELECT id FROM analyses WHERE game_id = ? ORDER BY id DESC LIMIT 1", (gid,))
            aid = a["id"] if a else None
        if aid:
            try:
                report = load_report(self.ctx.db, aid)
            except KeyError:
                report = None
        official = {}
        if row is not None and row["source"] == "chesscom":
            official = {"white": row["chesscom_accuracy_white"], "black": row["chesscom_accuracy_black"]}
        self.load_game(game, game_id=gid, report=report, official=official)

    def set_fen(self, fen: str) -> None:
        board = chess.Board(fen)
        game = chess.pgn.Game()
        game.setup(board)
        self.load_game(game)

    # ------------------------------------------------------------ actions
    def open_pgn(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Open PGN", "", "PGN files (*.pgn);;All files (*)")
        if not path:
            return
        with open(path, encoding="utf-8", errors="replace") as f:
            game = chess.pgn.read_game(f)
        if game is None:
            QMessageBox.warning(self, "Open PGN", "No game found in this file.")
            return
        self.load_game(game)

    def paste(self) -> None:
        dlg = PasteDialog(self)
        if dlg.exec() != QDialog.Accepted:
            return
        text = dlg.text.toPlainText().strip()
        if not text:
            return
        try:
            board = chess.Board(text)
            self.set_fen(board.fen())
            return
        except ValueError:
            pass
        game = chess.pgn.read_game(io.StringIO(text))
        if game is None or (not list(game.mainline_moves()) and not game.headers.get("FEN")):
            QMessageBox.warning(self, "Load", "This is neither a valid FEN nor a PGN game.")
            return
        if game.errors:
            QMessageBox.warning(self, "Load", "The PGN contains errors: " + "; ".join(map(str, game.errors[:3])))
        self.load_game(game)

    def new_board(self) -> None:
        self.load_game(chess.pgn.Game())

    def copy_fen(self) -> None:
        QGuiApplication.clipboard().setText(self.current_board().fen())
        self.ctx.status.emit("FEN copied")

    def game_pgn(self) -> str:
        g = chess.pgn.Game()
        for k, v in self.headers.items():
            g.headers[k] = v
        if self.start.fen() != chess.STARTING_FEN:
            g.setup(self.start)
        node = g
        for m in self.moves:
            node = node.add_variation(m)
        return str(g)

    def copy_pgn(self) -> None:
        QGuiApplication.clipboard().setText(self.game_pgn())
        self.ctx.status.emit("PGN copied")

    def on_user_move(self, move: chess.Move) -> None:
        if self.var_base is None and self.ply < len(self.moves) and self.moves[self.ply] == move:
            self.ply += 1
        elif self.var_base is None and self.ply == len(self.moves) and self.report is None:
            self.moves.append(move)  # extend the game when it has not been analysed
            self.ply += 1
        else:
            if self.var_base is None:
                self.var_base = self.ply
                self.var_moves = []
            self.var_moves.append(move)
        self.refresh()

    def exit_variation(self) -> None:
        if self.var_base is not None:
            self.ply = self.var_base
            self.var_base, self.var_moves = None, []
            self.refresh()

    def go_first(self) -> None:
        self.exit_variation()
        self.ply = 0
        self.refresh()

    def go_prev(self) -> None:
        if self.var_base is not None:
            if self.var_moves:
                self.var_moves.pop()
            if not self.var_moves:
                self.exit_variation()
                return
        elif self.ply > 0:
            self.ply -= 1
        self.refresh()

    def go_next(self) -> None:
        if self.var_base is None and self.ply < len(self.moves):
            self.ply += 1
            self.refresh()

    def go_last(self) -> None:
        self.exit_variation()
        self.ply = len(self.moves)
        self.refresh()

    def _move_clicked(self, row: int, col: int) -> None:
        idx = row * 2 + col - self._first_ply_offset()
        if 0 <= idx < len(self.moves):
            self.var_base, self.var_moves = None, []
            self.ply = idx + 1
            self.refresh()

    def _first_ply_offset(self) -> int:
        return 1 if self.start.turn == chess.BLACK else 0

    # ------------------------------------------------------------ rendering
    def report_for_ply(self, idx: int) -> Optional[MoveReport]:
        if self.report is None or idx < 0 or idx >= len(self.report.moves):
            return None
        m = self.report.moves[idx]
        return m if m.ply == idx else next((x for x in self.report.moves if x.ply == idx), None)

    def refresh(self) -> None:
        board = self.current_board()
        line = self.current_line()
        self.board.show_coordinates = self.ctx.settings.show_coordinates
        self.board.show_hints = self.ctx.settings.show_legal_moves
        self.board.set_board(board, line[-1] if line else None)
        self.exit_var.setVisible(self.var_base is not None)
        # badge for the last mainline move
        badge = None
        rep = None
        if self.var_base is None and self.ply > 0:
            rep = self.report_for_ply(self.ply - 1)
            if rep is not None:
                badge = (self.moves[self.ply - 1].to_square, theme.CLASS_SYMBOLS[rep.classification],
                         theme.CLASS_COLORS[rep.classification])
        self.board.set_badge(badge)
        self.board.set_arrows([])
        if rep is not None and rep.eval_played is not None and not self.engine_toggle.isChecked():
            mover_white = rep.color == "white"
            self.evalbar.set_eval(rep.eval_played if mover_white else rep.eval_played.negate())
        elif not self.engine_toggle.isChecked():
            self.evalbar.set_eval(None)
        self._render_moves()
        self._render_explanation(rep)
        state = "variation" if self.var_base is not None else f"move {self.ply}/{len(self.moves)}"
        over = ""
        if board.is_checkmate():
            over = " · checkmate"
        elif board.is_stalemate():
            over = " · stalemate"
        elif board.is_insufficient_material():
            over = " · insufficient material"
        self.position_label.setText(f"{state} · {'White' if board.turn else 'Black'} to move{over}")
        self._schedule_live()

    def _render_moves(self) -> None:
        offset = self._first_ply_offset()
        n = len(self.moves) + offset
        rows = (n + 1) // 2
        self.move_table.setRowCount(rows)
        self.move_table.setVerticalHeaderLabels([str(self.start.fullmove_number + r) for r in range(rows)])
        b = self.start.copy()
        for i, m in enumerate(self.moves):
            cell = i + offset
            r, c = divmod(cell, 2)
            san = b.san(m)
            b.push(m)
            rep = self.report_for_ply(i)
            text = san
            item = QTableWidgetItem()
            if rep is not None:
                text = f"{san}  {theme.CLASS_SYMBOLS[rep.classification]}"
                item.setForeground(QColor(theme.CLASS_COLORS[rep.classification]))
                item.setToolTip(rep.classification)
            item.setText(text)
            if i == self.ply - 1 and self.var_base is None:
                f = item.font()
                f.setBold(True)
                item.setFont(f)
            self.move_table.setItem(r, c, item)
        if offset:
            self.move_table.setItem(0, 0, QTableWidgetItem("…"))
        if self.ply > 0:
            r, c = divmod(self.ply - 1 + offset, 2)
            self.move_table.setCurrentCell(r, c)
            self.move_table.scrollToItem(self.move_table.item(r, c))
        self._render_summary()

    def _render_summary(self) -> None:
        if self.report is None:
            self.summary.setText("<span style='color:gray'>Not analysed yet. “Analyze full game” classifies every move "
                                 "with the engine.</span>" if self.moves else "")
            return
        r = self.report

        def acc(v):
            return "–" if v is None else f"{v:.1f}"

        parts = [f"<b>Phragmosis accuracy</b> (this program's metric): White {acc(r.accuracy.get('white'))} · "
                 f"Black {acc(r.accuracy.get('black'))}"]
        if self.official and (self.official.get("white") is not None or self.official.get("black") is not None):
            parts.append(f"<b>Chess.com accuracy</b> (official, from Chess.com): White {acc(self.official.get('white'))}"
                         f" · Black {acc(self.official.get('black'))}")
        if r.opening:
            parts.append(f"Opening: {html.escape(r.opening['eco'])} {html.escape(r.opening['name'])}")
        if not r.complete:
            parts.append("<i>Analysis was stopped before the end of the game.</i>")
        self.summary.setText("<br>".join(parts))

    def _render_explanation(self, rep: Optional[MoveReport]) -> None:
        if rep is None:
            self.explain.setHtml("" if self.report is None else "<i>Select a move to see its classification.</i>")
            return
        color = theme.CLASS_COLORS[rep.classification]
        h = [f"<h3 style='color:{color}'>{html.escape(rep.san)} — {rep.classification}</h3>"]
        if rep.eval_best is not None and rep.eval_played is not None:
            h.append(f"<p>Best: {rep.eval_best.text()} · played: {rep.eval_played.text()} (mover's view)")
            if rep.loss is not None:
                h.append(f" · expected-score loss {rep.loss:.1f} points")
            h.append(f" · depth {rep.depth}</p>")
        for e in rep.explanations:
            label = theme.KIND_LABELS.get(e.get("kind"), e.get("kind"))
            h.append(f"<p><b>{html.escape(label)}:</b> {html.escape(e.get('text', ''))}</p>")
        self.explain.setHtml("".join(h))

    def _render_report(self) -> None:
        r = self.report
        if r is None:
            self.report_view.setHtml("<p>No report. Use “Analyze full game”.</p>")
            return
        hd = r.headers
        h = [f"<h2>{html.escape(hd.get('White', '?'))} – {html.escape(hd.get('Black', '?'))} "
             f"({html.escape(hd.get('Result', '*'))})</h2>",
             f"<p style='color:gray'>{html.escape(r.engine)} · {html.escape(r.network or '')} · {html.escape(r.limits)}</p>",
             "<table cellpadding='4'><tr><th></th><th>White</th><th>Black</th></tr>"]
        def acc(v):
            return "–" if v is None else f"{v:.1f}"
        h.append(f"<tr><td><b>Phragmosis accuracy</b></td><td>{acc(r.accuracy.get('white'))}</td>"
                 f"<td>{acc(r.accuracy.get('black'))}</td></tr>")
        h.append(f"<tr><td>Average centipawn loss</td><td>{r.acpl.get('white', '–')}</td><td>{r.acpl.get('black', '–')}</td></tr>")
        if self.official and (self.official.get("white") is not None or self.official.get("black") is not None):
            h.append(f"<tr><td><b>Chess.com accuracy (official)</b></td><td>{acc(self.official.get('white'))}</td>"
                     f"<td>{acc(self.official.get('black'))}</td></tr>")
        for c in CLASSES:
            w, b = r.counts.get("white", {}).get(c, 0), r.counts.get("black", {}).get(c, 0)
            h.append(f"<tr><td style='color:{theme.CLASS_COLORS[c]}'>{theme.CLASS_SYMBOLS[c]} {c}</td><td>{w}</td><td>{b}</td></tr>")
        h.append("</table>")
        h.append("<p style='color:gray'>Phragmosis accuracy and classifications are computed by this program "
                 "(see docs/ANALYSIS.md); they are not Chess.com's metrics. Official Chess.com accuracies are shown "
                 "only when the Chess.com API provides them for the game.</p>")
        self.report_view.setHtml("".join(h))

    # ------------------------------------------------------------ live engine
    def _sync_evalbar_flip(self) -> None:
        self.evalbar.flipped = self.board.flipped
        self.evalbar.update()

    def _engine_toggled(self, on: bool) -> None:
        if on:
            self._schedule_live()
        else:
            self.stop_live()
            self.engine_status.setText("Engine off.")
            self.refresh()

    def _schedule_live(self) -> None:
        if self.engine_toggle.isChecked() and self.isVisible():
            self.stop_live()
            self._restart_timer.start()

    def stop_live(self) -> None:
        w, self.worker = self.worker, None
        if w is not None:
            w.stop()
            w.wait(3000)

    def _start_live(self) -> None:
        if not self.engine_toggle.isChecked():
            return
        board = self.current_board()
        if board.is_game_over():
            self.engine_status.setText("Game over in this position.")
            self.lines_table.setRowCount(0)
            return
        try:
            handle = self.ctx.engine("analysis")
        except Exception as e:
            self.engine_status.setText(str(e))
            self.engine_toggle.setChecked(False)
            return
        self.lines = []
        self.worker = AnalysisWorker(handle, board, self.multipv.value())
        self.worker.lines.connect(self._on_lines)
        self.worker.failed.connect(lambda msg: self.engine_status.setText(f"Engine error: {msg}"))
        self.worker.start()
        self.engine_status.setText(f"Analysing with {handle.name} · {self.ctx.network_label()}")

    def _on_lines(self, fen: str, lines: list) -> None:
        board = self.current_board()
        if fen != board.fen():
            return
        self.lines = lines
        self.lines_table.setRowCount(len(lines))
        for i, ln in enumerate(lines):
            self.lines_table.setItem(i, 0, QTableWidgetItem(white_pov(ln["eval"], board.turn).text()))
            self.lines_table.setItem(i, 1, QTableWidgetItem(f"{ln['depth']}/{ln['seldepth']}"))
            self.lines_table.setItem(i, 2, QTableWidgetItem(san_line(board, ln["pv"])))
        self.lines_table.resizeRowsToContents()
        if lines:
            top = lines[0]
            self.evalbar.set_eval(white_pov(top["eval"], board.turn))
            arrows = [(top["pv"][0].from_square, top["pv"][0].to_square, theme.BOARD["arrow"])]
            if len(lines) > 1 and lines[1]["pv"]:
                arrows.append((lines[1]["pv"][0].from_square, lines[1]["pv"][0].to_square, theme.BOARD["arrow2"]))
            self.board.set_arrows(arrows)
            tb = f" · tbhits {top['tbhits']}" if top["tbhits"] else ""
            self.engine_status.setText(f"depth {top['depth']} · {top['nodes']:,} nodes · {top['nps']:,} nps{tb} · "
                                       f"{self.ctx.network_label()}")

    def hideEvent(self, e) -> None:
        self.stop_live()
        super().hideEvent(e)

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self._sync_evalbar_flip()
        self.evalbar.scale = self.ctx.classification_settings().win_scale
        self._schedule_live()

    # ------------------------------------------------------------ full game analysis
    def _ensure_game_row(self) -> int:
        if self.game_id is not None:
            return self.game_id
        pgn = self.game_pgn()
        cur = self.ctx.db.execute(
            "INSERT INTO games(source, white, black, result, date, pgn, imported_at) VALUES ('pgn', ?, ?, ?, ?, ?, ?)",
            (self.headers.get("White"), self.headers.get("Black"), self.headers.get("Result"), self.headers.get("Date"),
             pgn, utcnow()))
        self.game_id = int(cur.lastrowid)
        return self.game_id

    def analyze_game(self) -> None:
        if not self.moves:
            QMessageBox.information(self, "Analyze", "There are no moves to analyse.")
            return
        path = self.ctx.engine_path()
        if path is None:
            QMessageBox.warning(self, "Analyze", "The engine was not found. Set its path in Engine Settings.")
            return
        self.stop_live()
        self.engine_toggle.setChecked(False)
        s = self.ctx.settings
        limits = AnalysisLimits(depth=None if s.game_analysis_movetime > 0 else s.game_analysis_depth,
                                movetime=s.game_analysis_movetime or None, multipv=s.game_analysis_multipv,
                                threads=s.threads, hash_mb=s.hash_mb)
        game = chess.pgn.read_game(io.StringIO(self.game_pgn()))
        eval_file, label, settings = self.ctx.eval_file_option(), self.ctx.network_label(), self.ctx.classification_settings()
        syzygy = s.syzygy_path

        def job(report, stop):
            with GameAnalyzer(path, eval_file=eval_file, network_name=label, limits=limits, settings=settings,
                              syzygy_path=syzygy) as an:
                return an.analyse_game(game, progress=lambda done, total, rep: report((done, total)), stop=stop)

        self.task = TaskWorker(job, self)
        self.task.progress.connect(lambda p: (self.progress.setMaximum(p[1]), self.progress.setValue(p[0])))
        self.task.done.connect(self._analysis_done)
        self.task.failed.connect(self._analysis_failed)
        self.progress.setVisible(True)
        self.progress.setValue(0)
        self.cancel_btn.setVisible(True)
        self.analyze_btn.setEnabled(False)
        self.task.start()

    def cancel_analysis(self) -> None:
        if self.task is not None:
            self.task.cancel()

    def _analysis_finished_ui(self) -> None:
        self.progress.setVisible(False)
        self.cancel_btn.setVisible(False)
        self.analyze_btn.setEnabled(True)

    def _analysis_done(self, rep: GameReport) -> None:
        self._analysis_finished_ui()
        self.report = rep
        try:
            gid = self._ensure_game_row()
            save_report(self.ctx.db, gid, rep)
        except Exception as e:
            log.exception("could not save the analysis")
            QMessageBox.warning(self, "Analyze", f"The analysis could not be saved: {e}")
        self.var_base, self.var_moves = None, []
        self.ply = 0
        self.refresh()
        self._render_report()
        self.tabs.setCurrentIndex(1)
        self.ctx.status.emit("Game analysis complete" if rep.complete else "Game analysis stopped")

    def _analysis_failed(self, msg: str) -> None:
        self._analysis_finished_ui()
        QMessageBox.warning(self, "Analyze", f"The analysis failed: {msg}")

    def busy(self) -> bool:
        return self.task is not None and self.task.isRunning()

    def shutdown(self) -> None:
        self.stop_live()
        if self.task is not None and self.task.isRunning():
            self.task.cancel()
            self.task.wait(15000)

    def autosave_state(self) -> dict:
        return {"pgn": self.game_pgn(), "ply": self.ply, "game_id": self.game_id}

    def restore_state(self, state: dict) -> None:
        game = chess.pgn.read_game(io.StringIO(state.get("pgn", "")))
        if game is not None:
            self.load_from_db({"pgn": state["pgn"], "game_id": state.get("game_id")})
            self.ply = min(int(state.get("ply", 0)), len(self.moves))
            self.refresh()
