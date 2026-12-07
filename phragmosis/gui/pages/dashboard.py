"""Dashboard: an overview built only from real data (engine, networks, runs, analyses, database)."""
from __future__ import annotations

import subprocess

from PySide6.QtWidgets import QGridLayout, QGroupBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from ...core import paths
from ...training.hardware import detect
from .. import resources
from ..widgets import InfoForm, fmt_bytes_mb
from ..workers import TaskWorker


class DashboardPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self._hw_task = None
        self._engine_info = None
        root = QVBoxLayout(self)
        head = QHBoxLayout()
        logo = QLabel()
        lock = resources.BRAND / ("lockup-dark.svg" if ctx.settings.theme == "dark" else "lockup-light.svg")
        if lock.exists():
            logo.setPixmap(resources.svg_pixmap(lock, 360, None, self.devicePixelRatioF()))
        head.addWidget(logo)
        head.addStretch(1)
        root.addLayout(head)

        grid = QGridLayout()
        g = QGroupBox("Engine")
        self.engine_form = InfoForm([("id", "Engine"), ("path", "Binary"), ("eval", "Evaluation in use"),
                                     ("champion", "Champion network"), ("build", "Build")])
        QVBoxLayout(g).addWidget(self.engine_form)
        grid.addWidget(g, 0, 0)
        g = QGroupBox("Computer")
        self.hw_form = InfoForm([("cpu", "CPU"), ("cores", "Cores"), ("ram", "Memory"), ("gpu", "GPU / training device")])
        QVBoxLayout(g).addWidget(self.hw_form)
        grid.addWidget(g, 0, 1)
        g = QGroupBox("Training")
        self.train_form = InfoForm([("networks", "Networks"), ("last", "Last session"), ("validation", "Last validation"),
                                    ("data", "Self-play data")])
        QVBoxLayout(g).addWidget(self.train_form)
        grid.addWidget(g, 1, 0)
        g = QGroupBox("Games and analysis")
        self.games_form = InfoForm([("games", "Games in the database"), ("analyses", "Analysed games"),
                                    ("recent", "Most recent analysis")])
        QVBoxLayout(g).addWidget(self.games_form)
        grid.addWidget(g, 1, 1)
        g = QGroupBox("Data")
        self.data_form = InfoForm([("home", "Data folder"), ("db", "Database"), ("backup", "Last backup"),
                                   ("integrity", "Integrity check")])
        QVBoxLayout(g).addWidget(self.data_form)
        grid.addWidget(g, 2, 0, 1, 2)
        root.addLayout(grid)

        actions = QHBoxLayout()
        for text, key in (("Play", "play"), ("Analysis", "analysis"), ("Chess.com", "chesscom"), ("Training", "training"),
                          ("Tournaments", "tournaments"), ("Benchmarks", "benchmarks")):
            b = QPushButton(text)
            b.clicked.connect(lambda _=False, k=key: ctx.navigate.emit(k))
            actions.addWidget(b)
        actions.addStretch(1)
        root.addLayout(actions)
        root.addStretch(1)
        ctx.networksChanged.connect(self.refresh)
        ctx.settingsChanged.connect(self.refresh)
        self.integrity = None

    def showEvent(self, e) -> None:
        super().showEvent(e)
        self.refresh()
        if self._hw_task is None:
            self._hw_task = TaskWorker(lambda report, stop: detect(), self)
            self._hw_task.done.connect(self._hw_done)
            self._hw_task.start()

    def _hw_done(self, hw) -> None:
        self.hw_form.set("cpu", hw.cpu_model)
        self.hw_form.set("cores", f"{hw.physical_cores or '?'} physical / {hw.logical_cores} logical")
        self.hw_form.set("ram", f"{fmt_bytes_mb(hw.memory_total_mb)} ({fmt_bytes_mb(hw.memory_available_mb)} available)")
        gpu = ", ".join(g.name for g in hw.gpus) or "none detected"
        self.hw_form.set("gpu", f"{gpu} · training on {'GPU (' + hw.torch_backend + ')' if hw.torch_device != 'cpu' else 'CPU'}")

    def _engine_identity(self) -> tuple[str, str]:
        if self._engine_info is None:
            path = self.ctx.engine_path()
            if path is None:
                return "not found", ""
            try:
                out = subprocess.run([str(path), "sysinfo"], capture_output=True, text=True, timeout=10).stdout
                parts = out.strip().replace("info string ", "").split(" | ")
                self._engine_info = (parts[0] if parts else "phragmosis", " · ".join(parts[1:3]) if len(parts) > 2 else "")
            except Exception as e:
                self._engine_info = (f"error: {e}", "")
        return self._engine_info

    def refresh(self) -> None:
        ctx = self.ctx
        path = ctx.engine_path()
        name, build = self._engine_identity()
        self.engine_form.set("id", name)
        self.engine_form.set("path", str(path) if path else "not found — set it in Engine Settings")
        self.engine_form.set("eval", ctx.network_label())
        champ = ctx.registry.champion()
        self.engine_form.set("champion", f"{champ['name']} (#{champ['id']})")
        self.engine_form.set("build", build or "–")
        counts = {}
        for r in ctx.registry.list():
            counts[r["status"]] = counts.get(r["status"], 0) + 1
        self.train_form.set("networks", ", ".join(f"{v} {k}" for k, v in sorted(counts.items())))
        run = ctx.db.query_one("SELECT * FROM training_runs ORDER BY id DESC LIMIT 1")
        if run:
            self.train_form.set("last", f"run {run['id']}: {run['status']} ({run['started_at']})")
        else:
            self.train_form.set("last", "none yet")
        v = ctx.db.query_one("SELECT * FROM validations ORDER BY id DESC LIMIT 1")
        if v and v["elo"] is not None:
            n = (v["wins"] or 0) + (v["draws"] or 0) + (v["losses"] or 0)
            self.train_form.set("validation", f"{v['status']}: {v['elo']:+.1f} Elo [{v['elo_low']:+.1f}, "
                                              f"{v['elo_high']:+.1f}] over {n} games ({v['time_control']})")
        else:
            self.train_form.set("validation", "none yet")
        from ...training.data import count_records, data_files

        d = paths.training_data_dir()
        self.train_form.set("data", f"{count_records([d]):,} positions in {len(data_files([d]))} file(s)")
        g = ctx.db.query_one("SELECT COUNT(*) AS n FROM games")["n"]
        by = ctx.db.query("SELECT source, COUNT(*) AS n FROM games GROUP BY source")
        self.games_form.set("games", f"{g} (" + ", ".join(f"{r['source']}: {r['n']}" for r in by) + ")" if g else "0")
        a = ctx.db.query_one("SELECT COUNT(DISTINCT game_id) AS n FROM analyses")["n"]
        self.games_form.set("analyses", str(a))
        last = ctx.db.query_one("SELECT a.*, g.white, g.black FROM analyses a JOIN games g ON g.id = a.game_id "
                                "ORDER BY a.id DESC LIMIT 1")
        if last:
            def f(x):
                return "–" if x is None else f"{x:.1f}"
            self.games_form.set("recent", f"{last['white'] or '?'} – {last['black'] or '?'}: Phragmosis accuracy "
                                          f"{f(last['white_accuracy'])} / {f(last['black_accuracy'])}")
        else:
            self.games_form.set("recent", "none yet")
        self.data_form.set("home", str(paths.data_home()))
        dbp = paths.db_path()
        self.data_form.set("db", f"{dbp} ({dbp.stat().st_size / 1e6:.1f} MB)" if dbp.exists() else str(dbp))
        age = ctx.db.last_backup_age_hours()
        self.data_form.set("backup", "never" if age is None else f"{age:.1f} hours ago")
        self.data_form.set("integrity", {None: "not checked in this session", True: "ok", False: "FAILED — see the log"}
                           [self.integrity])
