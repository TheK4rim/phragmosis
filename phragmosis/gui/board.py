"""Chess board widget: drawing, click/drag moves, promotion choice, arrows and badges.

The rules come from python-chess; this widget never chooses moves.
"""
from __future__ import annotations

import math
from typing import Optional

import chess
from PySide6.QtCore import QPoint, QPointF, QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QMouseEvent, QPainter, QPainterPath, QPen, QPolygonF
from PySide6.QtWidgets import QMenu, QSizePolicy, QWidget

from . import resources, theme


class BoardWidget(QWidget):
    moveMade = Signal(object)  # chess.Move, already checked to be legal

    def __init__(self, parent=None):
        super().__init__(parent)
        self.board = chess.Board()
        self.flipped = False
        self.interactive: set[bool] = {chess.WHITE, chess.BLACK}
        self.last_move: Optional[chess.Move] = None
        self.arrows: list[tuple[int, int, str]] = []  # (from, to, colour)
        self.badge: Optional[tuple[int, str, str]] = None  # (square, text, colour)
        self.show_coordinates = True
        self.show_hints = True
        self._selected: Optional[int] = None
        self._drag_from: Optional[int] = None
        self._drag_pos: Optional[QPointF] = None
        self._press_pos: Optional[QPointF] = None
        self.setMouseTracking(True)
        self.setMinimumSize(240, 240)
        sp = QSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        sp.setHeightForWidth(True)
        self.setSizePolicy(sp)

    # ------------------------------------------------------------ state
    def set_board(self, board: chess.Board, last_move: Optional[chess.Move] = None) -> None:
        self.board = board.copy()
        self.last_move = last_move if last_move is not None else (board.peek() if board.move_stack else None)
        self._selected = None
        self._drag_from = None
        self.update()

    def set_arrows(self, arrows: list[tuple[int, int, str]]) -> None:
        self.arrows = arrows
        self.update()

    def set_badge(self, badge: Optional[tuple[int, str, str]]) -> None:
        self.badge = badge
        self.update()

    def set_flipped(self, flipped: bool) -> None:
        self.flipped = flipped
        self.update()

    def set_interactive(self, colors: set) -> None:
        self.interactive = set(colors)
        self._selected = None
        self.update()

    # ------------------------------------------------------------ geometry
    def hasHeightForWidth(self) -> bool:
        return True

    def heightForWidth(self, w: int) -> int:
        return w

    def sizeHint(self) -> QSize:
        return QSize(560, 560)

    def _geom(self) -> tuple[float, float, float]:
        margin = 16 if self.show_coordinates else 0
        side = min(self.width(), self.height()) - 2 * margin
        sq = max(8.0, side / 8.0)
        ox = (self.width() - 8 * sq) / 2
        oy = (self.height() - 8 * sq) / 2
        return ox, oy, sq

    def square_rect(self, square: int) -> QRectF:
        ox, oy, sq = self._geom()
        f, r = chess.square_file(square), chess.square_rank(square)
        col = 7 - f if self.flipped else f
        row = r if self.flipped else 7 - r
        return QRectF(ox + col * sq, oy + row * sq, sq, sq)

    def square_at(self, pos: QPointF) -> Optional[int]:
        ox, oy, sq = self._geom()
        col = math.floor((pos.x() - ox) / sq)
        row = math.floor((pos.y() - oy) / sq)
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        f = 7 - col if self.flipped else col
        r = row if self.flipped else 7 - row
        return chess.square(f, r)

    # ------------------------------------------------------------ painting
    def paintEvent(self, _ev) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        ox, oy, sq = self._geom()
        light, dark = QColor(theme.BOARD["light"]), QColor(theme.BOARD["dark"])
        for s in chess.SQUARES:
            rect = self.square_rect(s)
            is_light = (chess.square_file(s) + chess.square_rank(s)) % 2 == 1
            p.fillRect(rect, light if is_light else dark)
        def tint(square: int, color: str, alpha: int) -> None:
            c = QColor(color)
            c.setAlpha(alpha)
            p.fillRect(self.square_rect(square), c)

        if self.last_move is not None:
            tint(self.last_move.from_square, theme.BOARD["last"], 110)
            tint(self.last_move.to_square, theme.BOARD["last"], 150)
        if self._selected is not None:
            tint(self._selected, theme.BOARD["select"], 170)
        if self.board.is_check():
            k = self.board.king(self.board.turn)
            if k is not None:
                rect = self.square_rect(k)
                c = QColor(theme.BOARD["check"])
                c.setAlpha(170)
                p.setPen(Qt.NoPen)
                p.setBrush(c)
                p.drawEllipse(rect.adjusted(sq * 0.06, sq * 0.06, -sq * 0.06, -sq * 0.06))

        # coordinates
        if self.show_coordinates:
            f = QFont(self.font())
            f.setPointSizeF(max(6.0, sq * 0.14))
            p.setFont(f)
            p.setPen(self.palette().color(self.foregroundRole()))
            for i in range(8):
                file_ = 7 - i if self.flipped else i
                rank = i if self.flipped else 7 - i
                p.drawText(QRectF(ox + i * sq, oy + 8 * sq, sq, 16), Qt.AlignCenter, chess.FILE_NAMES[file_])
                p.drawText(QRectF(ox - 16, oy + i * sq, 16, sq), Qt.AlignCenter, chess.RANK_NAMES[rank])

        # pieces
        ratio = self.devicePixelRatioF()
        ps = resources.pieces()
        for s, piece in self.board.piece_map().items():
            if s == self._drag_from and self._drag_pos is not None:
                continue
            rect = self.square_rect(s)
            p.drawPixmap(rect.toRect(), ps.pixmap(piece, int(sq), ratio))

        # legal move hints
        origin = self._drag_from if self._drag_from is not None else self._selected
        if origin is not None and self.show_hints:
            c = QColor(theme.BOARD["hint"])
            c.setAlpha(70)
            p.setPen(Qt.NoPen)
            p.setBrush(c)
            for m in self.board.legal_moves:
                if m.from_square != origin:
                    continue
                rect = self.square_rect(m.to_square)
                if self.board.piece_at(m.to_square) or self.board.is_en_passant(m):
                    path = QPainterPath()
                    path.addRect(rect)
                    inner = QPainterPath()
                    inner.addEllipse(rect.center(), sq * 0.47, sq * 0.47)
                    p.drawPath(path.subtracted(inner))
                else:
                    p.drawEllipse(rect.center(), sq * 0.15, sq * 0.15)

        for a, b, color in self.arrows:
            self._arrow(p, a, b, color, sq)

        if self.badge is not None:
            s, text, color = self.badge
            rect = self.square_rect(s)
            r = sq * 0.19
            center = QPointF(rect.right() - r * 0.9, rect.top() + r * 0.9)
            p.setPen(QPen(QColor("#FFFFFF"), max(1.0, sq * 0.02)))
            p.setBrush(QColor(color))
            p.drawEllipse(center, r, r)
            f = QFont(self.font())
            f.setBold(True)
            f.setPointSizeF(max(5.0, r * 0.75))
            p.setFont(f)
            p.drawText(QRectF(center.x() - r, center.y() - r, 2 * r, 2 * r), Qt.AlignCenter, text)

        if self._drag_from is not None and self._drag_pos is not None:
            piece = self.board.piece_at(self._drag_from)
            if piece:
                pm = ps.pixmap(piece, int(sq), ratio)
                p.drawPixmap(QPointF(self._drag_pos.x() - sq / 2, self._drag_pos.y() - sq / 2), pm)
        p.end()

    def _arrow(self, p: QPainter, a: int, b: int, color: str, sq: float) -> None:
        ra, rb = self.square_rect(a), self.square_rect(b)
        start, end = ra.center(), rb.center()
        dx, dy = end.x() - start.x(), end.y() - start.y()
        length = math.hypot(dx, dy)
        if length < 1:
            return
        ux, uy = dx / length, dy / length
        head = sq * 0.38
        width = sq * 0.14
        tip = QPointF(end.x() - ux * sq * 0.18, end.y() - uy * sq * 0.18)
        base = QPointF(tip.x() - ux * head, tip.y() - uy * head)
        c = QColor(color)
        c.setAlpha(190)
        p.setPen(QPen(c, width, Qt.SolidLine, Qt.FlatCap))
        p.drawLine(QPointF(start.x() + ux * sq * 0.2, start.y() + uy * sq * 0.2), base)
        p.setPen(Qt.NoPen)
        p.setBrush(c)
        nx, ny = -uy, ux
        p.drawPolygon(QPolygonF([tip, QPointF(base.x() + nx * head * 0.55, base.y() + ny * head * 0.55),
                                 QPointF(base.x() - nx * head * 0.55, base.y() - ny * head * 0.55)]))

    # ------------------------------------------------------------ input
    def _can_move_from(self, s: Optional[int]) -> bool:
        if s is None:
            return False
        piece = self.board.piece_at(s)
        return piece is not None and piece.color == self.board.turn and self.board.turn in self.interactive

    def mousePressEvent(self, ev: QMouseEvent) -> None:
        if ev.button() == Qt.RightButton:
            self._selected = None
            self.update()
            return
        if ev.button() != Qt.LeftButton:
            return
        s = self.square_at(ev.position())
        if self._selected is not None and s is not None and s != self._selected:
            if self._try_move(self._selected, s, ev.globalPosition().toPoint()):
                return
        if self._can_move_from(s):
            self._selected = s
            self._drag_from = s
            self._press_pos = ev.position()
            self._drag_pos = None
        else:
            self._selected = None
        self.update()

    def mouseMoveEvent(self, ev: QMouseEvent) -> None:
        if self._drag_from is not None and self._press_pos is not None:
            if self._drag_pos is not None or (ev.position() - self._press_pos).manhattanLength() > 4:
                self._drag_pos = ev.position()
                self.update()

    def mouseReleaseEvent(self, ev: QMouseEvent) -> None:
        if ev.button() != Qt.LeftButton or self._drag_from is None:
            return
        origin = self._drag_from
        dragged = self._drag_pos is not None
        self._drag_from = None
        self._drag_pos = None
        if dragged:
            s = self.square_at(ev.position())
            if s is not None and s != origin and self._try_move(origin, s, ev.globalPosition().toPoint()):
                return
        self.update()

    def _try_move(self, a: int, b: int, global_pos: QPoint) -> bool:
        candidates = [m for m in self.board.legal_moves if m.from_square == a and m.to_square == b]
        if not candidates:
            return False
        move = candidates[0]
        if len(candidates) > 1:  # promotion
            move = self._ask_promotion(candidates, global_pos)
            if move is None:
                self._selected = None
                self.update()
                return True
        self._selected = None
        self.moveMade.emit(move)
        return True

    def _ask_promotion(self, candidates: list[chess.Move], global_pos: QPoint) -> Optional[chess.Move]:
        menu = QMenu(self)
        ps = resources.pieces()
        actions = {}
        for pt in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT):
            m = next((c for c in candidates if c.promotion == pt), None)
            if m is None:
                continue
            act = menu.addAction(QIcon(ps.pixmap(chess.Piece(pt, self.board.turn), 48)), chess.piece_name(pt).capitalize())
            actions[act] = m
        chosen = menu.exec(global_pos)
        return actions.get(chosen)
