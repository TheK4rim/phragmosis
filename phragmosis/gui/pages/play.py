"""Play against phragmosis."""
from __future__ import annotations

import datetime as dt
import io
import logging
import random
import time
from typing import Optional

import chess
import chess.engine
import chess.pgn
from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (QComboBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox,
                               QPlainTextEdit, QPushButton, QSpinBox, QVBoxLayout, QWidget)

from ... import __version__
from ...core.db import utcnow
from ..board import BoardWidget
from ..workers import MoveWorker

log = logging.getLogger(__name__)

TIME_CONTROLS = [("1 + 0", 60, 0), ("3 + 2", 180, 2), ("5 + 3", 300, 3), ("10 + 5", 600, 5), ("15 + 10", 900, 10),
                 ("30 + 0", 1800, 0), ("Fixed depth", None, None), ("Fixed nodes", None, None)]
AUTOSAVE_KEY = "autosave_play"


def fmt_clock(sec: float) -> str:
    sec = max(0.0, sec)
    if sec < 20:
        return f"{int(sec // 60)}:{sec % 60:04.1f}"
    return f"{int(sec // 60)}:{int(sec % 60):02d}"


class PlayPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.start = chess.Board()
        self.board = chess.Board()
        self.user_color = chess.WHITE
        self.active = False
        self.result: Optional[str] = None
        self.termination = ""
        self.clocks = {chess.WHITE: 0.0, chess.BLACK: 0.0}
        self.base, self.inc = 300, 3
        self.mode = "clock"
        self._turn_started = time.monotonic()
        self.worker: Optional[MoveWorker] = None
        self._build()
        self.timer = QTimer(self)
        self.timer.setInterval(100)
        self.timer.timeout.connect(self._tick)
        self._update_ui()

    def _build(self) -> None:
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        self.top_clock = QLabel()
        self.top_clock.setObjectName("big")
        self.bottom_clock = QLabel()
        self.bottom_clock.setObjectName("big")
        self.boardw = BoardWidget()
        self.boardw.moveMade.connect(self.on_user_move)
        left.addWidget(self.top_clock, 0, Qt.AlignRight)
        left.addWidget(self.boardw, 1)
        left.addWidget(self.bottom_clock, 0, Qt.AlignRight)
        root.addLayout(left, 3)

        side = QVBoxLayout()
        g = QGroupBox("New game")
        form = QFormLayout(g)
        self.color = QComboBox()
        self.color.addItems(["White", "Black", "Random"])
        self.tc = QComboBox()
        for name, _, _ in TIME_CONTROLS:
            self.tc.addItem(name)
        self.tc.setCurrentIndex(2)
        self.tc.currentIndexChanged.connect(self._tc_changed)
        self.depth = QSpinBox()
        self.depth.setRange(1, 40)
        self.depth.setValue(10)
        self.nodes = QSpinBox()
        self.nodes.setRange(100, 10_000_000)
        self.nodes.setSingleStep(1000)
        self.nodes.setValue(20000)
        self.skill = QSpinBox()
        self.skill.setRange(0, 20)
        self.skill.setValue(20)
        self.skill.setToolTip("20 = full strength. Lower levels choose among the engine's best moves with a random error.")
        form.addRow("You play", self.color)
        form.addRow("Time control", self.tc)
        form.addRow("Depth", self.depth)
        form.addRow("Nodes per move", self.nodes)
        form.addRow("Skill level", self.skill)
        start = QPushButton("Start new game")
        start.setObjectName("primary")
        start.clicked.connect(self.new_game)
        form.addRow(start)
        side.addWidget(g)

        g2 = QGroupBox("Game")
        gl = QVBoxLayout(g2)
        self.status = QLabel()
        self.status.setWordWrap(True)
        gl.addWidget(self.status)
        self.movelist = QPlainTextEdit()
        self.movelist.setReadOnly(True)
        gl.addWidget(self.movelist)
        row = QHBoxLayout()
        self.takeback_btn = QPushButton("Take back")
        self.takeback_btn.clicked.connect(self.takeback)
        self.resign_btn = QPushButton("Resign")
        self.resign_btn.clicked.connect(self.resign)
        flip = QPushButton("Flip")
        flip.clicked.connect(lambda: self.boardw.set_flipped(not self.boardw.flipped) or self._update_ui())
        row.addWidget(self.takeback_btn)
        row.addWidget(self.resign_btn)
        row.addWidget(flip)
        gl.addLayout(row)
        row2 = QHBoxLayout()
        analyse = QPushButton("Analyze this game")
        analyse.clicked.connect(self.send_to_analysis)
        save = QPushButton("Save PGN…")
        save.clicked.connect(self.save_pgn)
        row2.addWidget(analyse)
        row2.addWidget(save)
        gl.addLayout(row2)
        side.addWidget(g2, 1)
        root.addLayout(side, 2)
        self._tc_changed(self.tc.currentIndex())

    def _tc_changed(self, idx: int) -> None:
        name = TIME_CONTROLS[idx][0]
        self.depth.setEnabled(name == "Fixed depth")
        self.nodes.setEnabled(name == "Fixed nodes")
        if not self.active:  # show the chosen time control on the idle clocks
            _, base, inc = TIME_CONTROLS[idx]
            self.mode = "clock" if base is not None else ("depth" if name == "Fixed depth" else "nodes")
            self.base, self.inc = (base or 0), (inc or 0)
            self.clocks = {chess.WHITE: float(self.base), chess.BLACK: float(self.base)}
            self._update_clocks()

    # ------------------------------------------------------------ game flow
    def new_game(self, fen: Optional[str] = None) -> None:
        if self.active and self.board.move_stack:
            if QMessageBox.question(self, "New game", "Abandon the current game?") != QMessageBox.Yes:
                return
        self._stop_engine()
        try:
            handle = self.ctx.engine("play")
            handle.configure({"Skill Level": self.skill.value()})
        except Exception as e:
            QMessageBox.warning(self, "Play", str(e))
            return
        choice = self.color.currentText()
        self.start = chess.Board(fen) if isinstance(fen, str) and fen else chess.Board()
        if isinstance(fen, str) and fen:
            self.user_color = self.start.turn
        else:
            self.user_color = random.choice([chess.WHITE, chess.BLACK]) if choice == "Random" else (choice == "White")
        self.board = self.start.copy()
        name, base, inc = TIME_CONTROLS[self.tc.currentIndex()]
        self.mode = "clock" if base is not None else ("depth" if name == "Fixed depth" else "nodes")
        self.base, self.inc = (base or 0), (inc or 0)
        self.clocks = {chess.WHITE: float(self.base), chess.BLACK: float(self.base)}
        self.result, self.termination = None, ""
        self.active = True
        self.boardw.set_flipped(self.user_color == chess.BLACK)
        self._turn_started = time.monotonic()
        if self.mode == "clock":
            self.timer.start()
        self._after_move()

    def play_from(self, fen: str) -> None:
        self.new_game(fen)

    def on_user_move(self, move: chess.Move) -> None:
        if not self.active or self.board.turn != self.user_color or self.worker is not None:
            return
        self._charge_clock()
        self.board.push(move)
        self._after_move()

    def _charge_clock(self) -> None:
        if self.mode != "clock":
            return
        side = self.board.turn
        self.clocks[side] -= time.monotonic() - self._turn_started
        self.clocks[side] += self.inc
        self._turn_started = time.monotonic()

    def _after_move(self) -> None:
        self._turn_started = time.monotonic()
        self._autosave()
        if self._check_end():
            return
        if self.board.turn != self.user_color:
            self._engine_move()
        self._update_ui()

    def _engine_move(self) -> None:
        try:
            handle = self.ctx.engine("play")
        except Exception as e:
            QMessageBox.warning(self, "Play", str(e))
            return
        if self.mode == "clock":
            limit = chess.engine.Limit(white_clock=max(0.05, self.clocks[chess.WHITE]),
                                       black_clock=max(0.05, self.clocks[chess.BLACK]),
                                       white_inc=self.inc, black_inc=self.inc)
        elif self.mode == "depth":
            limit = chess.engine.Limit(depth=self.depth.value())
        else:
            limit = chess.engine.Limit(nodes=self.nodes.value())
        self.worker = MoveWorker(handle, self.board, limit)
        self.worker.moved.connect(self._engine_moved)
        self.worker.failed.connect(self._engine_failed)
        self.worker.start()

    def _engine_moved(self, move, info) -> None:
        w, self.worker = self.worker, None
        if w is not None:
            w.wait(1000)
        if not self.active or info.get("stopped"):
            self._update_ui()
            return
        if move is None or move not in self.board.legal_moves:
            self._engine_failed("the engine returned no legal move")
            return
        self._charge_clock()
        if self.mode == "clock" and self.clocks[self.board.turn] < -self.ctx.settings.move_overhead_ms / 1000.0 - 0.05:
            self._flag(self.board.turn)
            return
        self.board.push(move)
        self._after_move()

    def _engine_failed(self, msg: str) -> None:
        self.worker = None
        self.active = False
        self.timer.stop()
        QMessageBox.warning(self, "Play", f"The engine failed: {msg}. The game was stopped.")
        self._update_ui()

    def _tick(self) -> None:
        if not self.active or self.mode != "clock":
            return
        side = self.board.turn
        remaining = self.clocks[side] - (time.monotonic() - self._turn_started)
        if remaining <= 0 and side == self.user_color:
            self._flag(side)
            return
        self._update_clocks()

    def _flag(self, side: bool) -> None:
        other = not side
        if not self.board.has_insufficient_material(other):
            self._finish("0-1" if side == chess.WHITE else "1-0", f"{'White' if side else 'Black'} lost on time")
        else:
            self._finish("1/2-1/2", "time out, but the opponent cannot mate")

    def _check_end(self) -> bool:
        b = self.board
        if b.is_checkmate():
            self._finish("0-1" if b.turn == chess.WHITE else "1-0", "checkmate")
        elif b.is_stalemate():
            self._finish("1/2-1/2", "stalemate")
        elif b.is_insufficient_material():
            self._finish("1/2-1/2", "insufficient material")
        elif b.can_claim_threefold_repetition():
            self._finish("1/2-1/2", "threefold repetition")
        elif b.can_claim_fifty_moves():
            self._finish("1/2-1/2", "fifty-move rule")
        else:
            return False
        return True

    def resign(self) -> None:
        if not self.active:
            return
        if QMessageBox.question(self, "Resign", "Resign this game?") != QMessageBox.Yes:
            return
        self._finish("0-1" if self.user_color == chess.WHITE else "1-0", "resignation")

    def takeback(self) -> None:
        if not self.active or self.worker is not None or not self.board.move_stack:
            return
        n = 2 if self.board.turn == self.user_color else 1
        for _ in range(min(n, len(self.board.move_stack))):
            self.board.pop()
        if self.board.turn != self.user_color:
            self._engine_move()
        self._turn_started = time.monotonic()
        self._autosave()
        self._update_ui()

    def _finish(self, result: str, why: str) -> None:
        self.active = False
        self.timer.stop()
        self._stop_engine()
        self.result, self.termination = result, why
        self._update_ui()
        try:
            self.ctx.db.execute(
                "INSERT INTO games(source, white, black, result, date, time_control, pgn, imported_at) "
                "VALUES ('local', ?, ?, ?, ?, ?, ?, ?)",
                (self._name(chess.WHITE), self._name(chess.BLACK), result, dt.date.today().strftime("%Y.%m.%d"),
                 self._tc_text(), self.pgn(), utcnow()))
        except Exception:
            log.exception("could not save the game")
        self.ctx.db.set_setting(AUTOSAVE_KEY, None)
        QMessageBox.information(self, "Game over", f"{result} — {why}")

    def _stop_engine(self) -> None:
        w, self.worker = self.worker, None
        if w is not None:
            try:
                w.moved.disconnect()
            except (RuntimeError, TypeError):
                pass
            w.stop()
            w.wait(10000)

    # ------------------------------------------------------------ helpers
    def _name(self, color: bool) -> str:
        return "You" if color == self.user_color else f"phragmosis {__version__} ({self.ctx.network_label()})"

    def _tc_text(self) -> str:
        if self.mode == "clock":
            return f"{self.base}+{self.inc}"
        return f"depth {self.depth.value()}" if self.mode == "depth" else f"{self.nodes.value()} nodes"

    def pgn(self) -> str:
        g = chess.pgn.Game()
        g.headers["Event"] = "phragmosis game"
        g.headers["Date"] = dt.date.today().strftime("%Y.%m.%d")
        g.headers["White"] = self._name(chess.WHITE)
        g.headers["Black"] = self._name(chess.BLACK)
        g.headers["Result"] = self.result or "*"
        g.headers["TimeControl"] = self._tc_text()
        if self.termination:
            g.headers["Termination"] = self.termination
        if self.start.fen() != chess.STARTING_FEN:
            g.setup(self.start)
        node = g
        for m in self.board.move_stack:
            node = node.add_variation(m)
        return str(g)

    def save_pgn(self) -> None:
        path, _ = QFileDialog.getSaveFileName(self, "Save PGN", "phragmosis-game.pgn", "PGN files (*.pgn)")
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(self.pgn() + "\n")

    def send_to_analysis(self) -> None:
        if not self.board.move_stack:
            return
        self.ctx.openInAnalysis.emit({"pgn": self.pgn()})
        self.ctx.navigate.emit("analysis")

    def _autosave(self) -> None:
        if self.active:
            self.ctx.db.set_setting(AUTOSAVE_KEY, {"pgn": self.pgn(), "user_white": self.user_color == chess.WHITE,
                                                    "clocks": [self.clocks[chess.WHITE], self.clocks[chess.BLACK]],
                                                    "base": self.base, "inc": self.inc, "mode": self.mode})

    def restore(self, state: dict) -> None:
        game = chess.pgn.read_game(io.StringIO(state.get("pgn", "")))
        if game is None:
            return
        self.start = game.board()
        self.board = self.start.copy()
        for m in game.mainline_moves():
            self.board.push(m)
        self.user_color = chess.WHITE if state.get("user_white", True) else chess.BLACK
        self.mode = state.get("mode", "clock")
        self.base, self.inc = state.get("base", 300), state.get("inc", 3)
        c = state.get("clocks") or [self.base, self.base]
        self.clocks = {chess.WHITE: float(c[0]), chess.BLACK: float(c[1])}
        self.result, self.termination = None, ""
        self.active = True
        self.boardw.set_flipped(self.user_color == chess.BLACK)
        if self.mode == "clock":
            self.timer.start()
        self._after_move()

    def _update_clocks(self) -> None:
        def shown(side):
            v = self.clocks[side]
            if self.active and self.mode == "clock" and self.board.turn == side:
                v -= time.monotonic() - self._turn_started
            return fmt_clock(v)

        if self.mode != "clock":
            self.top_clock.setText("")
            self.bottom_clock.setText("")
            return
        bottom = chess.BLACK if self.boardw.flipped else chess.WHITE
        self.bottom_clock.setText(shown(bottom))
        self.top_clock.setText(shown(not bottom))

    def _update_ui(self) -> None:
        self.boardw.show_coordinates = self.ctx.settings.show_coordinates
        self.boardw.show_hints = self.ctx.settings.show_legal_moves
        self.boardw.set_board(self.board)
        thinking = self.worker is not None
        self.boardw.set_interactive({self.user_color} if self.active and not thinking else set())
        if self.result:
            self.status.setText(f"Game over: {self.result} ({self.termination})")
        elif self.active:
            self.status.setText("phragmosis is thinking…" if thinking else "Your move.")
        else:
            self.status.setText("Choose the settings and start a new game.")
        self.takeback_btn.setEnabled(self.active and not thinking and bool(self.board.move_stack))
        self.resign_btn.setEnabled(self.active)
        b = self.start.copy()
        parts = []
        for m in self.board.move_stack:
            if b.turn == chess.WHITE:
                parts.append(f"{b.fullmove_number}.")
            parts.append(b.san(m))
            b.push(m)
        self.movelist.setPlainText(" ".join(parts))
        self._update_clocks()

    def busy(self) -> bool:
        return self.active

    def shutdown(self) -> None:
        self.timer.stop()
        self._stop_engine()
