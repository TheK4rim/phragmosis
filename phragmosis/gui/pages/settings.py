"""Engine Settings: engine, evaluation, analysis, move classification, appearance and data."""
from __future__ import annotations

import logging
import subprocess
from dataclasses import fields
from pathlib import Path

from PySide6.QtCore import QUrl
from PySide6.QtGui import QDesktopServices
from PySide6.QtWidgets import (QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout,
                               QLabel, QLineEdit, QMessageBox, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget)

from ...analysis.scoring import ClassificationSettings
from ...core import paths
from ...core.backup import schedule_restore
from ...training.registry import read_pnn_header
from .. import theme

log = logging.getLogger(__name__)

BROWSE_NETWORK = "<browse>"  # item data of the "Network file…" entry

CLASS_LABELS = {
    "win_scale": ("Expected-score scale (cp)", "Logistic scale that turns an evaluation into an expected score. "
                                               "175 was fitted on phragmosis self-play games (docs/ANALYSIS.md)."),
    "accuracy_decay": ("Accuracy decay", "Move accuracy = 100 · exp(−loss / decay), loss in percentage points."),
    "best_max_loss": ("Best: max loss (pp)", "Largest loss of expected score still counted as Best."),
    "excellent_max_loss": ("Excellent: max loss (pp)", ""),
    "good_max_loss": ("Good: max loss (pp)", ""),
    "inaccuracy_max_loss": ("Inaccuracy: max loss (pp)", ""),
    "mistake_max_loss": ("Mistake: max loss (pp)", "Anything larger is a Blunder."),
    "use_book": ("Mark opening-database moves as Book", ""),
    "brilliant_enabled": ("Award Brilliant", "Only for the engine's top move that gives up material in the engine's "
                                             "own verified line."),
    "brilliant_min_sacrifice": ("Brilliant: min. material given up (pawns)", ""),
    "brilliant_min_depth": ("Brilliant: min. analysis depth", ""),
    "brilliant_max_win_before": ("Brilliant: max. expected score before (%)", "Not awarded when the position was "
                                                                              "already completely winning."),
    "brilliant_min_win_after": ("Brilliant: min. expected score after (%)", ""),
    "line_horizon": ("Plies of engine line used for explanations", ""),
}


class SettingsPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        body = QWidget()
        root = QVBoxLayout(body)
        scroll.setWidget(body)
        outer.addWidget(scroll, 1)
        s = ctx.settings

        g = QGroupBox("Engine")
        f = QFormLayout(g)
        row = QHBoxLayout()
        self.engine_path = QLineEdit(s.engine_path)
        self.engine_path.setPlaceholderText("auto-detect (build/phragmosis, PATH, PHRAGMOSIS_ENGINE)")
        browse = QPushButton("Browse…")
        browse.clicked.connect(self._browse_engine)
        test = QPushButton("Test")
        test.clicked.connect(self._test_engine)
        row.addWidget(self.engine_path, 1)
        row.addWidget(browse)
        row.addWidget(test)
        f.addRow("Engine binary", row)
        self.engine_state = QLabel()
        self.engine_state.setWordWrap(True)
        f.addRow("", self.engine_state)
        self.threads = QSpinBox()
        self.threads.setRange(1, 1024)
        self.threads.setValue(s.threads)
        self.hash = QSpinBox()
        self.hash.setRange(1, 65536)
        self.hash.setSuffix(" MB")
        self.hash.setValue(s.hash_mb)
        self.overhead = QSpinBox()
        self.overhead.setRange(0, 5000)
        self.overhead.setSuffix(" ms")
        self.overhead.setValue(s.move_overhead_ms)
        f.addRow("Threads", self.threads)
        f.addRow("Hash", self.hash)
        f.addRow("Move overhead", self.overhead)
        self.network = QComboBox()
        self.network.activated.connect(self._network_chosen)
        self._network_index = 0
        f.addRow("Evaluation", self.network)
        self.use_nnue = QCheckBox("Use the neural network when one is loaded")
        self.use_nnue.setChecked(s.use_nnue)
        f.addRow("", self.use_nnue)
        note = QLabel("The engine evaluates with either the neural network or the handcrafted evaluation, never a sum "
                      "of both. Promoting a network to champion is done on the Training page.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        f.addRow("", note)
        row = QHBoxLayout()
        self.syzygy = QLineEdit(s.syzygy_path)
        self.syzygy.setPlaceholderText("Folder with Syzygy .rtbw/.rtbz files (optional)")
        sb = QPushButton("Browse…")
        sb.clicked.connect(lambda: self._browse_dir(self.syzygy))
        row.addWidget(self.syzygy, 1)
        row.addWidget(sb)
        f.addRow("Syzygy tablebases", row)
        root.addWidget(g)

        g = QGroupBox("Analysis")
        f = QFormLayout(g)
        self.live_multipv = QSpinBox()
        self.live_multipv.setRange(1, 10)
        self.live_multipv.setValue(s.analysis_multipv)
        self.ga_depth = QSpinBox()
        self.ga_depth.setRange(4, 40)
        self.ga_depth.setValue(s.game_analysis_depth)
        self.ga_time = QDoubleSpinBox()
        self.ga_time.setRange(0, 120)
        self.ga_time.setDecimals(2)
        self.ga_time.setSuffix(" s (0 = use depth)")
        self.ga_time.setValue(s.game_analysis_movetime)
        self.ga_multipv = QSpinBox()
        self.ga_multipv.setRange(1, 5)
        self.ga_multipv.setValue(s.game_analysis_multipv)
        f.addRow("Live analysis lines", self.live_multipv)
        f.addRow("Game analysis depth", self.ga_depth)
        f.addRow("Game analysis time per position", self.ga_time)
        f.addRow("Game analysis lines", self.ga_multipv)
        root.addWidget(g)

        g = QGroupBox("Move classification (Phragmosis metrics — not Chess.com's)")
        f = QFormLayout(g)
        self.class_widgets = {}
        cs = ClassificationSettings.from_dict(s.classification)
        for fd in fields(ClassificationSettings):
            label, tip = CLASS_LABELS.get(fd.name, (fd.name, ""))
            val = getattr(cs, fd.name)
            if isinstance(val, bool):
                w = QCheckBox()
                w.setChecked(val)
            elif isinstance(val, int):
                w = QSpinBox()
                w.setRange(0, 100)
                w.setValue(val)
            else:
                w = QDoubleSpinBox()
                w.setRange(0, 10000)
                w.setDecimals(2)
                w.setValue(val)
            w.setToolTip(tip)
            self.class_widgets[fd.name] = w
            f.addRow(label, w)
        reset = QPushButton("Restore default thresholds")
        reset.clicked.connect(self._reset_classification)
        f.addRow("", reset)
        root.addWidget(g)

        g = QGroupBox("Appearance")
        f = QFormLayout(g)
        self.theme = QComboBox()
        self.theme.addItems(["dark", "light"])
        self.theme.setCurrentText(s.theme)
        self.coords = QCheckBox("Show board coordinates")
        self.coords.setChecked(s.show_coordinates)
        self.hints = QCheckBox("Show legal-move hints")
        self.hints.setChecked(s.show_legal_moves)
        f.addRow("Theme", self.theme)
        f.addRow("", self.coords)
        f.addRow("", self.hints)
        root.addWidget(g)

        g = QGroupBox("Data")
        f = QFormLayout(g)
        home = QLabel(str(paths.data_home()))
        home.setWordWrap(True)
        f.addRow("Data folder", home)
        row = QHBoxLayout()
        for text, fn in (("Open data folder", lambda: self._open(paths.data_home())),
                         ("Open logs", lambda: self._open(paths.logs_dir())),
                         ("Back up database now", self._backup),
                         ("Restore a backup…", self._restore)):
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        f.addRow(row)
        root.addWidget(g)
        root.addStretch(1)

        bar = QHBoxLayout()
        bar.addStretch(1)
        revert = QPushButton("Revert")
        revert.clicked.connect(self.load)
        save = QPushButton("Save settings")
        save.setObjectName("primary")
        save.clicked.connect(self.save)
        bar.addWidget(revert)
        bar.addWidget(save)
        outer.addLayout(bar)
        ctx.networksChanged.connect(self._fill_networks)
        self._fill_networks()
        self._update_engine_state()

    # ------------------------------------------------------------ helpers
    def _fill_networks(self) -> None:
        cur = self.ctx.settings.network
        reg = self.ctx.registry
        champ = reg.champion()
        self.network.clear()
        self.network.addItem(f"Champion ({champ['name']})", "champion")
        self.network.addItem("Handcrafted evaluation", "hce")
        for r in reg.list():
            if r["path"] and r["status"] != "archived":
                self.network.addItem(f"{r['name']} — {r['status']} (#{r['id']})", r["path"])
        if cur not in ("", "champion", "hce") and self.network.findData(cur) < 0:
            self.network.addItem(f"{Path(cur).name} — file", cur)  # a network file chosen earlier
        self.network.addItem("Network file…", BROWSE_NETWORK)
        idx = self.network.findData(cur)
        self.network.setCurrentIndex(max(0, idx))
        self._network_index = self.network.currentIndex()

    def _network_chosen(self, index: int) -> None:
        """A network file outside the registry: checked, then listed and selected (saved with Save)."""
        if self.network.itemData(index) != BROWSE_NETWORK:
            self._network_index = index
            return
        path, _ = QFileDialog.getOpenFileName(self, "Network file", str(paths.shipped_networks_dir() or Path.home()),
                                              "phragmosis networks (*.pnn)")
        if not path:
            self.network.setCurrentIndex(self._network_index)
            return
        try:
            header = read_pnn_header(Path(path))
        except (OSError, ValueError) as e:
            QMessageBox.warning(self, "Settings", f"This file cannot be used as a network: {e}")
            self.network.setCurrentIndex(self._network_index)
            return
        path = str(Path(path).resolve())
        idx = self.network.findData(path)
        if idx < 0:
            idx = self.network.findData(BROWSE_NETWORK)
            self.network.insertItem(idx, f"{Path(path).name} — file ({header['hidden']} hidden)", path)
        self.network.setCurrentIndex(idx)
        self._network_index = idx

    def _update_engine_state(self) -> None:
        p = paths.find_engine(self.engine_path.text().strip() or None)
        self.engine_state.setText(f"Using {p}" if p else "No engine binary found. Build it with CMake (see README) or "
                                                          "choose the file.")

    def _browse_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "phragmosis engine binary")
        if path:
            self.engine_path.setText(path)
            self._update_engine_state()

    def _browse_dir(self, edit: QLineEdit) -> None:
        d = QFileDialog.getExistingDirectory(self, "Choose folder", edit.text())
        if d:
            edit.setText(d)

    def _test_engine(self) -> None:
        p = paths.find_engine(self.engine_path.text().strip() or None)
        if p is None:
            QMessageBox.warning(self, "Engine", "No engine binary found.")
            return
        try:
            out = subprocess.run([str(p), "sysinfo"], capture_output=True, text=True, timeout=15).stdout.strip()
            QMessageBox.information(self, "Engine", out.replace("info string ", "").replace(" | ", "\n"))
        except Exception as e:
            QMessageBox.warning(self, "Engine", f"The engine did not respond: {e}")

    def _reset_classification(self) -> None:
        d = ClassificationSettings()
        for name, w in self.class_widgets.items():
            v = getattr(d, name)
            w.setChecked(v) if isinstance(w, QCheckBox) else w.setValue(v)

    def _open(self, p: Path) -> None:
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(p)))

    def _backup(self) -> None:
        try:
            target = self.ctx.db.backup()
            QMessageBox.information(self, "Backup", f"Database backed up to\n{target}")
        except Exception as e:
            QMessageBox.warning(self, "Backup", f"Backup failed: {e}")

    def _restore(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "Restore database backup", str(paths.backups_dir()),
                                              "Database backups (*.db)")
        if not path:
            return
        r = QMessageBox.question(self, "Restore backup",
                                 f"Replace the current database with\n{path}\nthe next time phragmosis starts?\n\n"
                                 "The current database is kept next to it as a copy.",
                                 QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if r != QMessageBox.Yes:
            return
        try:
            schedule_restore(Path(path))
            QMessageBox.information(self, "Restore backup", "The backup will be restored when phragmosis restarts.")
        except Exception as e:
            QMessageBox.warning(self, "Restore backup", str(e))

    # ------------------------------------------------------------ load / save
    def load(self) -> None:
        s = self.ctx.settings
        self.engine_path.setText(s.engine_path)
        self.threads.setValue(s.threads)
        self.hash.setValue(s.hash_mb)
        self.overhead.setValue(s.move_overhead_ms)
        self.use_nnue.setChecked(s.use_nnue)
        self.syzygy.setText(s.syzygy_path)
        self.live_multipv.setValue(s.analysis_multipv)
        self.ga_depth.setValue(s.game_analysis_depth)
        self.ga_time.setValue(s.game_analysis_movetime)
        self.ga_multipv.setValue(s.game_analysis_multipv)
        cs = ClassificationSettings.from_dict(s.classification)
        for name, w in self.class_widgets.items():
            v = getattr(cs, name)
            w.setChecked(v) if isinstance(w, QCheckBox) else w.setValue(v)
        self.theme.setCurrentText(s.theme)
        self.coords.setChecked(s.show_coordinates)
        self.hints.setChecked(s.show_legal_moves)
        self._fill_networks()
        self._update_engine_state()

    def collect_classification(self) -> ClassificationSettings:
        vals = {}
        for name, w in self.class_widgets.items():
            vals[name] = w.isChecked() if isinstance(w, QCheckBox) else w.value()
        return ClassificationSettings.from_dict(vals)

    def save(self) -> None:
        cs = self.collect_classification()
        try:
            cs.validate()
        except ValueError as e:
            QMessageBox.warning(self, "Settings", f"Classification thresholds: {e}")
            return
        engine = self.engine_path.text().strip()
        if engine and paths.find_engine(engine) is None:
            QMessageBox.warning(self, "Settings", "The engine path does not point to an executable file.")
            return
        syz = self.syzygy.text().strip()
        if syz and not Path(syz).is_dir():
            QMessageBox.warning(self, "Settings", "The Syzygy folder does not exist.")
            return
        s = self.ctx.settings
        s.engine_path = engine
        s.threads, s.hash_mb, s.move_overhead_ms = self.threads.value(), self.hash.value(), self.overhead.value()
        net = self.network.currentData()
        if net != BROWSE_NETWORK:
            s.network = net or "champion"
        s.use_nnue = self.use_nnue.isChecked()
        s.syzygy_path = syz
        s.analysis_multipv = self.live_multipv.value()
        s.game_analysis_depth = self.ga_depth.value()
        s.game_analysis_movetime = self.ga_time.value()
        s.game_analysis_multipv = self.ga_multipv.value()
        s.classification = cs.to_dict()
        theme_changed = s.theme != self.theme.currentText()
        s.theme = self.theme.currentText()
        s.show_coordinates = self.coords.isChecked()
        s.show_legal_moves = self.hints.isChecked()
        self.ctx.save_settings()
        if theme_changed:
            from PySide6.QtWidgets import QApplication

            theme.apply(QApplication.instance(), s.theme)
        self.ctx.status.emit("Settings saved.")
        self._update_engine_state()
