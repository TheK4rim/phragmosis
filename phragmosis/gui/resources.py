"""Brand assets and the piece renderer."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import chess
from PySide6.QtCore import QByteArray, QRectF, QSize, Qt
from PySide6.QtGui import QIcon, QImage, QPainter, QPixmap
from PySide6.QtSvg import QSvgRenderer

from ..core import paths

BRAND = paths.assets_dir() / "brand"
PIECES = paths.assets_dir() / "pieces" / "phragmosis"


@lru_cache(maxsize=None)
def app_icon() -> QIcon:
    icon = QIcon()
    for size in (16, 24, 32, 48, 64, 128, 256, 512):
        p = BRAND / "png" / f"app-icon-{size}.png"
        if p.exists():
            icon.addFile(str(p), QSize(size, size))
    return icon


def svg_pixmap(path: Path, width: int, height: int | None = None, device_ratio: float = 1.0) -> QPixmap:
    r = QSvgRenderer(str(path))
    vb = r.viewBoxF()
    if height is None:
        height = round(width * vb.height() / max(1.0, vb.width()))
    img = QImage(int(width * device_ratio), int(height * device_ratio), QImage.Format_ARGB32_Premultiplied)
    img.fill(Qt.transparent)
    p = QPainter(img)
    p.setRenderHint(QPainter.Antialiasing)
    r.render(p, QRectF(0, 0, img.width(), img.height()))
    p.end()
    pm = QPixmap.fromImage(img)
    pm.setDevicePixelRatio(device_ratio)
    return pm


class PieceSet:
    """Renders the SVG pieces once per size."""

    def __init__(self, directory: Path = PIECES):
        self.renderers: dict[str, QSvgRenderer] = {}
        for color in "wb":
            for kind in "KQRBNP":
                key = color + kind
                self.renderers[key] = QSvgRenderer(QByteArray((directory / f"{key}.svg").read_bytes()))
        self._cache: dict[tuple[str, int], QPixmap] = {}

    @staticmethod
    def key(piece: chess.Piece) -> str:
        return ("w" if piece.color == chess.WHITE else "b") + piece.symbol().upper()

    def pixmap(self, piece: chess.Piece, size: int, ratio: float = 1.0) -> QPixmap:
        k = (self.key(piece), int(size * ratio))
        pm = self._cache.get(k)
        if pm is None:
            n = max(1, int(size * ratio))
            img = QImage(n, n, QImage.Format_ARGB32_Premultiplied)
            img.fill(Qt.transparent)
            p = QPainter(img)
            p.setRenderHint(QPainter.Antialiasing)
            self.renderers[k[0]].render(p, QRectF(0, 0, n, n))
            p.end()
            pm = QPixmap.fromImage(img)
            pm.setDevicePixelRatio(ratio)
            if len(self._cache) > 400:
                self._cache.clear()
            self._cache[k] = pm
        return pm


_pieces: PieceSet | None = None


def pieces() -> PieceSet:
    global _pieces
    if _pieces is None:
        _pieces = PieceSet()
    return _pieces
