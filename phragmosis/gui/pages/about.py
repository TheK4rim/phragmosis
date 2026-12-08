"""About: version, licences of every component, and the runtime environment."""
from __future__ import annotations

import platform
import subprocess

from PySide6 import __version__ as pyside_version
from PySide6.QtCore import qVersion
from PySide6.QtWidgets import QHBoxLayout, QLabel, QTextBrowser, QVBoxLayout, QWidget

from ... import __version__
from ...core import paths
from .. import resources

COMPONENTS = [
    ("phragmosis engine, GUI, training tools, logo and piece set", "GPL-3.0-or-later", "this project (original work)"),
    ("python-chess", "GPL-3.0-or-later", "rules referee, PGN, UCI transport and Syzygy probing in the GUI — "
                                         "never used to choose phragmosis's moves"),
    ("Qt / PySide6", "LGPL-3.0", "user interface"),
    ("PyTorch (optional)", "BSD-3-Clause", "GPU/CPU network training"),
    ("psutil", "BSD-3-Clause", "resource monitoring and process control"),
    ("Fathom (Syzygy probing in the engine)", "MIT", "tablebase probing inside the engine's search; "
                                                     "see engine/third_party/fathom"),
    ("Opening names: lichess-org/chess-openings", "CC0-1.0 (public domain)", "ECO codes and names; see "
                                                                             "phragmosis/openings/data/SOURCE.md"),
    ("NumPy", "BSD-3-Clause", "training data handling"),
]


class AboutPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        root = QVBoxLayout(self)
        head = QHBoxLayout()
        logo = QLabel()
        lock = resources.BRAND / ("lockup-dark.svg" if ctx.settings.theme == "dark" else "lockup-light.svg")
        if lock.exists():
            logo.setPixmap(resources.svg_pixmap(lock, 300, None, self.devicePixelRatioF()))
        head.addWidget(logo)
        head.addStretch(1)
        root.addLayout(head)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(True)
        root.addWidget(self.text, 1)
        self._filled = False

    def showEvent(self, e) -> None:
        super().showEvent(e)
        if not self._filled:
            self._filled = True
            self.text.setHtml(self.html())

    def engine_info(self) -> str:
        p = self.ctx.engine_path()
        if p is None:
            return "engine binary not found"
        try:
            out = subprocess.run([str(p), "sysinfo"], capture_output=True, text=True, timeout=10).stdout
            return out.replace("info string ", "").strip()
        except Exception as e:
            return f"engine did not respond: {e}"

    def html(self) -> str:
        try:
            import torch

            torch_text = f"{torch.__version__} (CUDA/ROCm available: {torch.cuda.is_available()})"
        except Exception:
            torch_text = "not installed (training uses the built-in C++ trainer)"
        rows = "".join(f"<tr><td>{n}</td><td>{l}</td><td>{u}</td></tr>" for n, l, u in COMPONENTS)
        esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
        return f"""
<h2>phragmosis {__version__}</h2>
<p>An original chess engine with a handcrafted evaluation and an efficiently updatable neural network
(NNUE) trained by its own self-play, plus tools for analysis, training, matches and benchmarks.</p>
<p><i>Phragmosis</i> is the behaviour of animals that seal the entrance of their burrow with their own body —
the logo shows that plug, topped with a rook's merlons.</p>
<p>phragmosis is free software under the GNU General Public License, version 3 or later. It comes with
no warranty. It is not affiliated with, endorsed by or connected to Chess.com; games are imported only
through Chess.com's public Published-Data API.</p>
<p>The search adapts published techniques, and some of their parameters, from the Stockfish project
(GPL-3.0-or-later) and the computer-chess literature; the handcrafted evaluation uses the terms of Stockfish's
former classical evaluation with its own weights. The network and its training data are phragmosis' own.
See docs/ENGINE.md.</p>
<h3>Components and licences</h3>
<table cellspacing="0" cellpadding="4" border="1">
<tr><th align="left">Component</th><th align="left">Licence</th><th align="left">Use</th></tr>{rows}</table>
<h3>This installation</h3>
<table cellpadding="3">
<tr><td>Engine</td><td>{esc(self.engine_info())}</td></tr>
<tr><td>Python</td><td>{platform.python_version()} on {esc(platform.platform())}</td></tr>
<tr><td>Qt / PySide6</td><td>{qVersion()} / {pyside_version}</td></tr>
<tr><td>PyTorch</td><td>{esc(torch_text)}</td></tr>
<tr><td>Data folder</td><td>{esc(str(paths.data_home()))}</td></tr>
<tr><td>Log file</td><td>{esc(str(paths.logs_dir() / 'phragmosis.log'))}</td></tr>
</table>
"""
