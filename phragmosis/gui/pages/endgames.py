"""Endgames: Syzygy tablebase probing (WDL and DTZ) for a position and all its moves."""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import chess
import chess.syzygy
from PySide6.QtWidgets import (QAbstractItemView, QFileDialog, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
                               QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ..board import BoardWidget

WDL_TEXT = {2: "Win", 1: "Win, but drawn by the 50-move rule", 0: "Draw", -1: "Loss, but saved by the 50-move rule",
            -2: "Loss"}
EXAMPLES = [  # (button, description, FEN)
    ("KQ–K", "King and queen against king", "8/8/8/4k3/8/8/8/3QK3 w - - 0 1"),
    ("KR–K", "King and rook against king", "8/8/8/3k4/8/8/8/R3K3 w - - 0 1"),
    ("KP–K", "King and pawn against king", "8/8/8/4k3/8/8/4P3/4K3 w - - 0 1"),
    ("KBN–K", "King, bishop and knight against king", "8/8/8/4k3/8/8/8/2B1KN2 w - - 0 1"),
    ("KRP–KR (7th)", "Rook and pawn against rook, pawn on the seventh rank", "1K1k4/1P6/8/8/8/8/r7/2R5 w - - 0 1"),
    ("KRP–KR (king in front)", "Rook and pawn against rook, defending king in front of the pawn",
     "4k3/8/8/4PK2/8/r7/8/1R6 b - - 0 1"),
]


def table_stats(directory: str) -> tuple[int, int]:
    """(number of WDL tables, largest piece count) in a directory."""
    if not directory or not Path(directory).is_dir():
        return 0, 0
    files = list(Path(directory).glob("*.rtbw"))
    largest = max((len(f.stem.replace("v", "")) for f in files), default=0)
    return len(files), largest


class EndgamesPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.tb: Optional[chess.syzygy.Tablebase] = None
        self.tb_path = ""
        self.boardpos = chess.Board(EXAMPLES[0][2])
        root = QVBoxLayout(self)
        row = QHBoxLayout()
        row.addWidget(QLabel("Syzygy folder"))
        self.path = QLineEdit(ctx.settings.syzygy_path)
        self.path.setPlaceholderText("Folder with .rtbw / .rtbz files")
        row.addWidget(self.path, 1)
        browse = QPushButton("Browse…")
        browse.clicked.connect(self.browse)
        save = QPushButton("Use this folder")
        save.clicked.connect(self.save_path)
        row.addWidget(browse)
        row.addWidget(save)
        root.addLayout(row)
        self.status = QLabel()
        self.status.setWordWrap(True)
        root.addWidget(self.status)
        help_ = QLabel("Syzygy tables are not bundled because of their size (3–5 pieces: about 1 GB). Download them from a "
                       "Syzygy mirror and choose the folder. This page probes them with python-chess; the engine uses "
                       "the same folder (SyzygyPath) to rank its root moves and to probe during its search.")
        help_.setWordWrap(True)
        help_.setObjectName("muted")
        root.addWidget(help_)

        split = QSplitter()
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        ex = QHBoxLayout()
        for name, desc, fen in EXAMPLES:
            b = QPushButton(name)
            b.setToolTip(desc)
            b.clicked.connect(lambda _=False, f=fen: self.set_fen(f))
            ex.addWidget(b)
        ll.addLayout(ex)
        fen_row = QHBoxLayout()
        self.fen = QLineEdit()
        set_btn = QPushButton("Set FEN")
        set_btn.clicked.connect(lambda: self.set_fen(self.fen.text()))
        fen_row.addWidget(self.fen, 1)
        fen_row.addWidget(set_btn)
        ll.addLayout(fen_row)
        self.board = BoardWidget()
        self.board.moveMade.connect(self.on_move)
        ll.addWidget(self.board, 1)
        nav = QHBoxLayout()
        flip = QPushButton("Flip")
        flip.clicked.connect(lambda: self.board.set_flipped(not self.board.flipped))
        analyse = QPushButton("Analyze with engine")
        analyse.clicked.connect(lambda: (ctx.openInAnalysis.emit({"pgn": self._pgn()}), ctx.navigate.emit("analysis")))
        play = QPushButton("Practice vs engine")
        play.clicked.connect(lambda: (ctx.playFrom.emit(self.boardpos.fen()), ctx.navigate.emit("play")))
        for b in (flip, analyse, play):
            nav.addWidget(b)
        ll.addLayout(nav)
        split.addWidget(left)
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.result = QLabel()
        self.result.setObjectName("title")
        self.result.setWordWrap(True)
        rl.addWidget(self.result)
        self.moves = QTableWidget(0, 3)
        self.moves.setHorizontalHeaderLabels(["Move", "Result for the mover", "DTZ after"])
        self.moves.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.moves.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.moves.verticalHeader().setVisible(False)
        rl.addWidget(self.moves, 1)
        split.addWidget(right)
        split.setStretchFactor(0, 3)
        split.setStretchFactor(1, 2)
        split.setSizes([640, 480])
        root.addWidget(split, 1)
        self._open_tables(ctx.settings.syzygy_path)
        self.set_fen(EXAMPLES[0][2])

    def _pgn(self) -> str:
        import chess.pgn

        g = chess.pgn.Game()
        g.setup(self.boardpos)
        return str(g)

    def browse(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Syzygy folder", self.path.text())
        if d:
            self.path.setText(d)

    def save_path(self) -> None:
        p = self.path.text().strip()
        if p and not Path(p).is_dir():
            QMessageBox.warning(self, "Syzygy", "This folder does not exist.")
            return
        self.ctx.settings.syzygy_path = p
        self.ctx.save_settings()
        self._open_tables(p)
        self.update_probe()

    def _open_tables(self, directory: str) -> None:
        if self.tb is not None:
            self.tb.close()
            self.tb = None
        n, largest = table_stats(directory)
        if n == 0:
            self.status.setText("No Syzygy tables configured." if not directory else f"No .rtbw files found in {directory}.")
            return
        try:
            self.tb = chess.syzygy.open_tablebase(directory)
            self.tb_path = directory
            self.status.setText(f"{n} WDL tables found (up to {largest} pieces) in {directory}.")
        except Exception as e:
            self.status.setText(f"Could not open the tables: {e}")

    def set_fen(self, fen: str) -> None:
        try:
            b = chess.Board(fen.strip())
        except ValueError:
            QMessageBox.warning(self, "FEN", "This FEN is not valid.")
            return
        if not b.is_valid():
            QMessageBox.warning(self, "FEN", "This position is not legal.")
            return
        self.boardpos = b
        self.update_probe()

    def on_move(self, move: chess.Move) -> None:
        self.boardpos.push(move)
        self.update_probe()

    def update_probe(self) -> None:
        b = self.boardpos
        self.fen.setText(b.fen())
        self.board.set_board(b)
        self.moves.setRowCount(0)
        if b.is_game_over():
            self.result.setText(f"Game over: {b.result()}")
            return
        if self.tb is None:
            self.result.setText("No tablebases: choose a Syzygy folder above.")
            return
        if b.castling_rights:
            self.result.setText("Positions with castling rights are not in the tablebases.")
            return
        try:
            wdl = self.tb.probe_wdl(b)
            dtz = self.tb.probe_dtz(b)
        except (KeyError, chess.syzygy.MissingTableError):
            self.result.setText(f"This material ({len(b.piece_map())} pieces) is not covered by the tables in the folder.")
            return
        side = "White" if b.turn == chess.WHITE else "Black"
        self.result.setText(f"{side} to move: {WDL_TEXT[wdl]} (DTZ {dtz})")
        rows = []
        for m in b.legal_moves:
            b2 = b.copy(stack=False)
            san = b.san(m)
            b2.push(m)
            if b2.is_checkmate():
                rows.append((san, 2, 0, "checkmate"))
                continue
            try:
                w2 = -self.tb.probe_wdl(b2)
                d2 = self.tb.probe_dtz(b2)
            except (KeyError, chess.syzygy.MissingTableError):
                rows.append((san, None, None, "not in the tables"))
                continue
            rows.append((san, w2, d2, ""))

        def key(r):
            w, d = r[1], r[2]
            if w is None:
                return (9, 0)
            # winning moves: fastest conversion first; losing moves: longest resistance first
            return (-w, abs(d) if w > 0 else -abs(d) if w < 0 else 0)

        rows.sort(key=key)
        self.moves.setRowCount(len(rows))
        for i, (san, w, d, note) in enumerate(rows):
            self.moves.setItem(i, 0, QTableWidgetItem(san))
            self.moves.setItem(i, 1, QTableWidgetItem(note or WDL_TEXT[w]))
            self.moves.setItem(i, 2, QTableWidgetItem("" if d is None else str(d)))
