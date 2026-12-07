"""Benchmarks: the engine's fixed-depth bench, thread scaling and a fixed-time UCI speed test.

All numbers are measured here and stored in the database with their settings.
"""
from __future__ import annotations

import json
import os
import subprocess
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
                               QHeaderView, QLabel, QListWidget, QListWidgetItem, QMessageBox, QPushButton, QSpinBox,
                               QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...core.db import utcnow
from ...tournament.benchmark import SPEED_POSITIONS, run_engine_bench, save_benchmark, thread_counts, uci_speed_test
from ..widgets import LineChart
from ..workers import TaskWorker

SERIES_COLORS = ["#7FA7D9", "#E0A458", "#8CC084", "#D9827F", "#B79CD9", "#C9C9C9"]


class BenchmarksPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.task: Optional[TaskWorker] = None
        self.logical = os.cpu_count() or 1
        root = QHBoxLayout(self)
        left = QVBoxLayout()

        g = QGroupBox("Engine bench (fixed depth, 41 positions)")
        f = QFormLayout(g)
        self.depth = QSpinBox()
        self.depth.setRange(1, 30)
        self.depth.setValue(13)
        self.threads = QSpinBox()
        self.threads.setRange(1, max(1, self.logical))
        self.threads.setValue(1)
        self.hash = QSpinBox()
        self.hash.setRange(1, 65536)
        self.hash.setValue(16)
        self.hash.setSuffix(" MB")
        self.evalsel = QComboBox()
        f.addRow("Depth", self.depth)
        f.addRow("Threads", self.threads)
        f.addRow("Hash", self.hash)
        f.addRow("Evaluation", self.evalsel)
        b = QHBoxLayout()
        self.bench_btn = QPushButton("Run bench")
        self.bench_btn.setObjectName("primary")
        self.bench_btn.clicked.connect(self.run_bench)
        self.scale_btn = QPushButton("Thread scaling")
        self.scale_btn.setToolTip("Runs the bench with 1, 2, 4, … threads up to the number of logical cores.")
        self.scale_btn.clicked.connect(self.run_scaling)
        b.addWidget(self.bench_btn)
        b.addWidget(self.scale_btn)
        f.addRow(b)
        note = QLabel("With one thread the node count is deterministic: it is the search's functional signature and "
                      "changes only when the search changes. Nodes per second depend on this computer and its load.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        f.addRow(note)
        left.addWidget(g)

        g = QGroupBox("Fixed-time speed test (UCI engines)")
        f = QFormLayout(g)
        self.movetime = QDoubleSpinBox()
        self.movetime.setRange(0.05, 60)
        self.movetime.setValue(1.0)
        self.movetime.setSuffix(" s / position")
        self.speed_threads = QSpinBox()
        self.speed_threads.setRange(1, max(1, self.logical))
        self.speed_threads.setValue(1)
        self.participants = QListWidget()
        self.participants.setMaximumHeight(110)
        f.addRow("Time", self.movetime)
        f.addRow("Threads", self.speed_threads)
        f.addRow("Engines", self.participants)
        self.speed_btn = QPushButton("Run speed test")
        self.speed_btn.clicked.connect(self.run_speed)
        f.addRow(self.speed_btn)
        note = QLabel(f"Searches {len(SPEED_POSITIONS)} positions and reports the depth and nodes each engine says it "
                      "searched. Engines count nodes differently: this compares throughput, not strength — strength is "
                      "measured with matches on the Tournaments page. External engines are only measured here; they "
                      "never choose moves for phragmosis.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        f.addRow(note)
        left.addWidget(g)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setEnabled(False)
        self.stop_btn.clicked.connect(lambda: self.task and self.task.cancel())
        left.addWidget(self.stop_btn)
        self.status = QLabel()
        self.status.setWordWrap(True)
        left.addWidget(self.status)
        left.addStretch(1)
        root.addLayout(left, 2)

        right = QVBoxLayout()
        charts = QHBoxLayout()
        self.history_chart = LineChart("Bench speed history (M nodes/s)")
        self.scaling_chart = LineChart("Thread scaling (M nodes/s by threads)")
        charts.addWidget(self.history_chart)
        charts.addWidget(self.scaling_chart)
        right.addLayout(charts)
        self.table = QTableWidget(0, 10)
        self.table.setHorizontalHeaderLabels(["Time (UTC)", "Kind", "Engine", "Evaluation", "Threads", "Hash",
                                              "Depth", "Nodes", "Nodes/s", "Time (ms)"])
        self.table.horizontalHeader().setSectionResizeMode(2, QHeaderView.Stretch)
        self.table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.table.verticalHeader().setVisible(False)
        right.addWidget(self.table, 1)
        root.addLayout(right, 3)
        ctx.networksChanged.connect(self.refresh_choices)
        ctx.settingsChanged.connect(self.refresh_choices)
        self.refresh_choices()
        self.refresh()
        self._engine_id = None

    # ------------------------------------------------------------ helpers
    def refresh_choices(self) -> None:
        reg = self.ctx.registry
        champ = reg.champion()
        self.evalsel.clear()
        self.evalsel.addItem(f"Champion: {champ['name']}", reg.eval_file_option())
        if champ["path"]:
            self.evalsel.addItem("Handcrafted evaluation", "<hce>")
        for r in reg.list():
            if r["path"] and r["id"] != champ["id"] and r["status"] != "archived":
                self.evalsel.addItem(f"{r['name']} ({r['status']})", r["path"])
        self.participants.clear()
        it = QListWidgetItem("phragmosis (current evaluation setting)")
        it.setData(Qt.UserRole, None)
        it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
        it.setCheckState(Qt.Checked)
        self.participants.addItem(it)
        for e in self.ctx.settings.external_engines:
            it = QListWidgetItem(e["name"])
            it.setData(Qt.UserRole, e["path"])
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Unchecked)
            self.participants.addItem(it)

    def engine_id(self) -> str:
        if self._engine_id is None:
            path = self.ctx.engine_path()
            try:
                out = subprocess.run([str(path), "sysinfo"], capture_output=True, text=True, timeout=10).stdout
                parts = out.replace("info string ", "").strip().split(" | ")
                self._engine_id = " · ".join(parts[:2])
            except Exception:
                self._engine_id = "phragmosis"
        return self._engine_id

    def _eval_label(self) -> str:
        return self.evalsel.currentText().replace("Champion: ", "")

    def _busy(self, busy: bool) -> None:
        for b in (self.bench_btn, self.scale_btn, self.speed_btn):
            b.setEnabled(not busy)
        self.stop_btn.setEnabled(busy)

    def _start(self, job, done, text) -> None:
        if self.ctx.training_session is not None and getattr(self.ctx.training_session, "state", "") in (
                "running", "paused", "stopping"):
            r = QMessageBox.question(self, "Benchmark", "A training session is running. Benchmarks measured now will be "
                                     "slowed down by it and are not representative. Run anyway?",
                                     QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
            if r != QMessageBox.Yes:
                return
        self.task = TaskWorker(job, self)
        self.task.progress.connect(lambda msg: self.status.setText(str(msg)))
        self.task.done.connect(lambda res: (self._busy(False), done(res), self.refresh()))
        self.task.failed.connect(lambda msg: (self._busy(False), self.status.setText(f"Failed: {msg}"), self.refresh()))
        self._busy(True)
        self.status.setText(text)
        self.task.start()

    # ------------------------------------------------------------ actions
    def run_bench(self) -> None:
        path = self.ctx.engine_path()
        if path is None:
            QMessageBox.warning(self, "Benchmark", "The engine was not found.")
            return
        depth, threads, hash_mb = self.depth.value(), self.threads.value(), self.hash.value()
        ev, label, eid, db = self.evalsel.currentData(), self._eval_label(), self.engine_id(), self.ctx.db

        def job(report, stop):
            r = run_engine_bench(path, depth, threads, hash_mb, ev, stop=stop)
            save_benchmark(db, "bench", eid, label, threads=threads, hash_mb=hash_mb, depth=depth, nodes=r.nodes,
                           nps=r.nps, time_ms=r.time_ms, details={"positions": r.positions, "eval_file": ev})
            return r

        self._start(job, lambda r: self.status.setText(
            f"bench depth {r.depth}, {r.threads} thread(s): {r.nodes:,} nodes in {r.time_ms} ms = {r.nps:,} nodes/s"),
            f"Running bench depth {depth} with {threads} thread(s)…")

    def run_scaling(self) -> None:
        path = self.ctx.engine_path()
        if path is None:
            QMessageBox.warning(self, "Benchmark", "The engine was not found.")
            return
        depth, hash_mb = self.depth.value(), self.hash.value()
        ev, label, eid, db = self.evalsel.currentData(), self._eval_label(), self.engine_id(), self.ctx.db
        counts = thread_counts(self.logical)
        series = f"scaling-{utcnow()}"

        def job(report, stop):
            out = []
            for t in counts:
                if stop.is_set():
                    break
                report(f"Thread scaling: {t} thread(s)…")
                r = run_engine_bench(path, depth, t, hash_mb, ev, stop=stop)
                out.append(r)
                save_benchmark(db, "scaling", eid, label, threads=t, hash_mb=hash_mb, depth=depth, nodes=r.nodes,
                               nps=r.nps, time_ms=r.time_ms, details={"series": series, "eval_file": ev})
            return out

        def done(res):
            if not res:
                return
            base = res[0].nps or 1
            self.status.setText("Thread scaling: " + ", ".join(f"{r.threads}T {r.nps / 1e6:.2f}M ({r.nps / base:.2f}×)"
                                                               for r in res))

        self._start(job, done, "Thread scaling…")

    def run_speed(self) -> None:
        path = self.ctx.engine_path()
        chosen = []
        for i in range(self.participants.count()):
            it = self.participants.item(i)
            if it.checkState() != Qt.Checked:
                continue
            ext = it.data(Qt.UserRole)
            if ext is None:
                if path is None:
                    QMessageBox.warning(self, "Benchmark", "The engine was not found.")
                    return
                chosen.append(("phragmosis", [str(path)], {"EvalFile": self.ctx.eval_file_option()}, self.ctx.network_label()))
            else:
                chosen.append((it.text(), [ext], {}, None))
        if not chosen:
            QMessageBox.information(self, "Benchmark", "Tick at least one engine.")
            return
        movetime, threads, db = self.movetime.value(), self.speed_threads.value(), self.ctx.db
        eid = self.engine_id()

        def job(report, stop):
            out = []
            for name, cmd, opts, net in chosen:
                if stop.is_set():
                    break
                opts = dict(opts, Threads=threads, Hash=64)
                r = uci_speed_test(name, cmd, opts, movetime=movetime, stop=stop,
                                   progress=lambda d, t, n=name: report(f"{n}: position {d}/{t}"))
                out.append(r)
                save_benchmark(db, "speed", eid if name == "phragmosis" else name, net, threads=threads, hash_mb=64,
                               depth=round(r.mean_depth), nodes=r.nodes, nps=r.nps, time_ms=int(r.seconds * 1000),
                               details={"movetime": movetime, "positions": r.positions, "mean_depth": r.mean_depth,
                                        "per_position": r.per_position})
            return out

        self._start(job, lambda res: self.status.setText("; ".join(
            f"{r.name}: {r.nps:,} nodes/s, mean depth {r.mean_depth:.1f}" for r in res)), "Speed test…")

    # ------------------------------------------------------------ history
    def refresh(self) -> None:
        rows = self.ctx.db.query("SELECT * FROM benchmarks ORDER BY id DESC LIMIT 500")
        self.table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            cells = [r["ts"], r["kind"], r["engine"], r["network"] or "", r["threads"], r["hash_mb"],
                     r["depth"], f"{r['nodes']:,}" if r["nodes"] is not None else "", f"{r['nps']:,}" if r["nps"] else "",
                     r["time_ms"]]
            for j, c in enumerate(cells):
                self.table.setItem(i, j, QTableWidgetItem("" if c is None else str(c)))
        # history: bench runs per thread count, oldest first
        hist: dict[int, list[tuple[float, float]]] = {}
        benches = [r for r in reversed(rows) if r["kind"] == "bench"]
        for idx, r in enumerate(benches, 1):
            hist.setdefault(r["threads"], []).append((idx, r["nps"] / 1e6))
        self.history_chart.set_series([(f"{t} thread(s)", SERIES_COLORS[k % len(SERIES_COLORS)], pts)
                                       for k, (t, pts) in enumerate(sorted(hist.items()))])
        # latest scaling series
        scal = [r for r in rows if r["kind"] == "scaling"]
        if scal:
            latest = json.loads(scal[0]["details_json"] or "{}").get("series")
            pts = sorted((r["threads"], r["nps"] / 1e6) for r in scal
                         if json.loads(r["details_json"] or "{}").get("series") == latest)
            self.scaling_chart.set_series([("measured", SERIES_COLORS[0], pts)])
        else:
            self.scaling_chart.set_series([])

    def busy(self) -> bool:
        return self.task is not None and self.task.isRunning()

    def shutdown(self) -> None:
        if self.busy():
            self.task.cancel()
            self.task.wait(15000)
