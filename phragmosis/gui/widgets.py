"""Small reusable widgets: evaluation bar, line chart, labelled values."""
from __future__ import annotations

from typing import Optional, Sequence

from PySide6.QtCore import QPointF, QRectF, QSize, Qt
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QFormLayout, QFrame, QLabel, QSizePolicy, QWidget

from ..analysis.scoring import Eval, expected_score


class EvalBar(QWidget):
    """Vertical bar showing the expected score of White (from the engine evaluation)."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.eval: Optional[Eval] = None  # White's point of view
        self.flipped = False
        self.scale = 175.0
        self.setFixedWidth(26)
        self.setSizePolicy(QSizePolicy.Fixed, QSizePolicy.Expanding)

    def set_eval(self, ev: Optional[Eval]) -> None:
        self.eval = ev
        self.setToolTip("" if ev is None else f"White's view: {ev.text()}")
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        r = self.rect().adjusted(2, 2, -2, -2)
        p.fillRect(r, QColor("#2A2A2A"))
        if self.eval is not None:
            w = expected_score(self.eval, self.scale)
            h = r.height() * w
            white_rect = QRectF(r.left(), r.bottom() - h, r.width(), h) if not self.flipped else QRectF(r.left(), r.top(), r.width(), h)
            p.fillRect(white_rect, QColor("#EDEBE4"))
            f = QFont(self.font())
            f.setPointSizeF(7.0)
            p.setFont(f)
            txt = self.eval.text().replace("+", "")
            white_ahead = w >= 0.5
            p.setPen(QColor("#1A1A1A") if white_ahead else QColor("#EDEBE4"))
            at_bottom = white_ahead != self.flipped
            tr = QRectF(r.left(), r.bottom() - 16, r.width(), 14) if at_bottom else QRectF(r.left(), r.top() + 2, r.width(), 14)
            p.drawText(tr, Qt.AlignCenter, txt)
        p.setPen(QPen(QColor("#555555")))
        p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
        p.end()


class LineChart(QWidget):
    """A minimal line chart for a few series of (x, y) points."""

    def __init__(self, title: str = "", parent=None):
        super().__init__(parent)
        self.title = title
        self.series: list[tuple[str, str, list[tuple[float, float]]]] = []  # (name, colour, points)
        self.y_label = ""
        self.x_label = ""
        self.setMinimumHeight(170)

    def sizeHint(self) -> QSize:
        return QSize(420, 220)

    def set_series(self, series: list[tuple[str, str, list[tuple[float, float]]]]) -> None:
        self.series = series
        self.update()

    def paintEvent(self, _e) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.Antialiasing)
        fg = self.palette().color(self.foregroundRole())
        muted = QColor(fg)
        muted.setAlpha(120)
        rect = QRectF(self.rect()).adjusted(46, 22, -12, -26)
        p.setPen(fg)
        p.drawText(QRectF(0, 2, self.width(), 18), Qt.AlignCenter, self.title)
        pts = [pt for _, _, s in self.series for pt in s]
        if not pts:
            p.setPen(muted)
            p.drawText(rect, Qt.AlignCenter, "no data yet")
            p.end()
            return
        xs, ys = [x for x, _ in pts], [y for _, y in pts]
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        if x1 == x0:
            x0, x1 = x0 - 1, x1 + 1
        if y1 == y0:
            y0, y1 = y0 - abs(y0) * 0.05 - 1e-6, y1 + abs(y1) * 0.05 + 1e-6
        pad = (y1 - y0) * 0.08
        y0, y1 = y0 - pad, y1 + pad

        def map_pt(x, y):
            return QPointF(rect.left() + (x - x0) / (x1 - x0) * rect.width(), rect.bottom() - (y - y0) / (y1 - y0) * rect.height())

        p.setPen(QPen(muted, 1))
        p.drawRect(rect)
        f = QFont(self.font())
        f.setPointSizeF(7.5)
        p.setFont(f)
        for i in range(5):
            y = y0 + (y1 - y0) * i / 4
            pt = map_pt(x0, y)
            p.drawText(QRectF(0, pt.y() - 7, 44, 14), Qt.AlignRight | Qt.AlignVCenter, f"{y:.4g}")
        for x in sorted(set(xs))[:: max(1, len(set(xs)) // 8)]:
            pt = map_pt(x, y0)
            p.drawText(QRectF(pt.x() - 20, rect.bottom() + 3, 40, 14), Qt.AlignCenter, f"{x:g}")
        lx = rect.left() + 6
        for name, color, s in self.series:
            if not s:
                continue
            p.setPen(QPen(QColor(color), 2))
            path = QPainterPath(map_pt(*s[0]))
            for pt in s[1:]:
                path.lineTo(map_pt(*pt))
            p.drawPath(path)
            for pt in s:
                p.drawEllipse(map_pt(*pt), 2.2, 2.2)
            p.drawText(QPointF(lx, rect.top() + 12), name)
            lx += p.fontMetrics().horizontalAdvance(name) + 16
        p.end()


class InfoForm(QFrame):
    """A two-column form of labelled values that can be updated by key."""

    def __init__(self, rows: Sequence[tuple[str, str]], parent=None):
        super().__init__(parent)
        lay = QFormLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.setLabelAlignment(Qt.AlignLeft)
        self.values: dict[str, QLabel] = {}
        for key, label in rows:
            v = QLabel("–")
            v.setTextInteractionFlags(Qt.TextSelectableByMouse)
            v.setWordWrap(True)
            lab = QLabel(label)
            lab.setProperty("muted", True)
            lay.addRow(lab, v)
            self.values[key] = v

    def set(self, key: str, value) -> None:
        self.values[key].setText("n/a" if value is None else str(value))


def fmt_bytes_mb(mb: Optional[float]) -> str:
    if mb is None:
        return "n/a"
    return f"{mb / 1024:.1f} GB" if mb >= 1024 else f"{mb:.0f} MB"
