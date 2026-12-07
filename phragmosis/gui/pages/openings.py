"""Openings: browse the CC0 opening database and explore book moves from any position."""
from __future__ import annotations

import io

import chess
import chess.pgn
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QHBoxLayout, QHeaderView, QLabel, QLineEdit, QPushButton, QSplitter,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...openings.book import default_book
from ..board import BoardWidget


class OpeningsPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.book = None
        self.line_moves: list[chess.Move] = []
        root = QVBoxLayout(self)
        src = QLabel("Opening names come from a public-domain (CC0) opening database bundled with phragmosis "
                     "(see phragmosis/openings/data/SOURCE.md). Positions outside it are never given invented names.")
        src.setWordWrap(True)
        src.setObjectName("muted")
        root.addWidget(src)
        split = QSplitter(Qt.Horizontal)
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText("Search by name or ECO code, e.g. “Sicilian Najdorf” or “B90”")
        self.search.textChanged.connect(self.filter)
        ll.addWidget(self.search)
        self.table = QTableWidget(0, 3)
        self.table.setHorizontalHeaderLabels(["ECO", "Name", "Moves"])
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Interactive)
        self.table.setColumnWidth(2, 220)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table.verticalHeader().setVisible(False)
        self.table.cellClicked.connect(self.select_row)
        ll.addWidget(self.table)
        self.count = QLabel()
        self.count.setObjectName("muted")
        ll.addWidget(self.count)
        split.addWidget(left)

        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.name = QLabel("Starting position")
        self.name.setObjectName("title")
        self.name.setWordWrap(True)
        rl.addWidget(self.name)
        self.board = BoardWidget()
        self.board.moveMade.connect(self.on_move)
        rl.addWidget(self.board, 3)
        self.moves_label = QLabel()
        self.moves_label.setWordWrap(True)
        rl.addWidget(self.moves_label)
        nav = QHBoxLayout()
        back = QPushButton("◀ Back")
        back.clicked.connect(self.back)
        reset = QPushButton("Start position")
        reset.clicked.connect(lambda: self.set_line([]))
        analyse = QPushButton("Analyze position")
        analyse.clicked.connect(self.analyse)
        play = QPushButton("Play from here")
        play.clicked.connect(lambda: (self.ctx.playFrom.emit(self.current().fen()), self.ctx.navigate.emit("play")))
        for b in (back, reset, analyse, play):
            nav.addWidget(b)
        rl.addLayout(nav)
        rl.addWidget(QLabel("Book continuations from this position:"))
        self.cont = QTableWidget(0, 3)
        self.cont.setHorizontalHeaderLabels(["Move", "ECO", "Name after the move"])
        self.cont.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.cont.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.cont.verticalHeader().setVisible(False)
        self.cont.cellClicked.connect(self.play_continuation)
        rl.addWidget(self.cont, 2)
        split.addWidget(right)
        split.setStretchFactor(0, 5)
        split.setStretchFactor(1, 4)
        split.setSizes([620, 520])
        root.addWidget(split, 1)
        self._rows = []

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self.book is None:
            self.book = default_book()
            self.filter("")
            self.set_line([])

    def filter(self, text: str = "") -> None:
        if self.book is None:
            return
        t = text.strip().lower()
        rows = [l for l in self.book.lines if not t or t in l.name.lower() or l.eco.lower().startswith(t)]
        self._rows = rows[:3000]
        self.table.setRowCount(len(self._rows))
        for i, l in enumerate(self._rows):
            for j, c in enumerate((l.eco, l.name, l.pgn)):
                self.table.setItem(i, j, QTableWidgetItem(c))
        self.count.setText(f"{len(rows)} of {len(self.book)} lines" + (" (first 3000 shown)" if len(rows) > 3000 else ""))

    def select_row(self, row: int, _col: int) -> None:
        line = self._rows[row]
        game = chess.pgn.read_game(io.StringIO(line.pgn))
        if game is not None:
            self.set_line(list(game.mainline_moves()))

    def current(self) -> chess.Board:
        b = chess.Board()
        for m in self.line_moves:
            b.push(m)
        return b

    def set_line(self, moves: list[chess.Move]) -> None:
        self.line_moves = list(moves)
        board = self.current()
        self.board.set_board(board)
        info, flags = self.book.classify_game(self.line_moves) if self.book else (None, [])
        in_book = all(flags) if flags else True
        if info is not None:
            self.name.setText(f"{info.eco} · {info.name}" + ("" if in_book else " (then out of book)"))
        else:
            self.name.setText("Starting position" if not moves else "No named opening in the database")
        b = chess.Board()
        parts = []
        for m in self.line_moves:
            if b.turn == chess.WHITE:
                parts.append(f"{b.fullmove_number}.")
            parts.append(b.san(m))
            b.push(m)
        self.moves_label.setText(" ".join(parts))
        conts = []
        if self.book is not None and in_book:
            for m in board.legal_moves:
                b2 = board.copy(stack=False)
                b2.push(m)
                if self.book.is_book(b2):
                    named = self.book.lookup(b2)
                    conts.append((board.san(m), m, named))
        conts.sort(key=lambda c: c[0])
        self._conts = conts
        self.cont.setRowCount(len(conts))
        for i, (san, _m, named) in enumerate(conts):
            self.cont.setItem(i, 0, QTableWidgetItem(san))
            self.cont.setItem(i, 1, QTableWidgetItem(named.eco if named else ""))
            self.cont.setItem(i, 2, QTableWidgetItem(named.name if named else "(continues a named line)"))

    def on_move(self, move: chess.Move) -> None:
        self.set_line(self.line_moves + [move])

    def play_continuation(self, row: int, _col: int) -> None:
        self.set_line(self.line_moves + [self._conts[row][1]])

    def back(self) -> None:
        if self.line_moves:
            self.set_line(self.line_moves[:-1])

    def analyse(self) -> None:
        g = chess.pgn.Game()
        node = g
        for m in self.line_moves:
            node = node.add_variation(m)
        self.ctx.openInAnalysis.emit({"pgn": str(g)})
        self.ctx.navigate.emit("analysis")
