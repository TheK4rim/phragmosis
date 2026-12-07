"""Tournaments: engine matches and round-robins with Elo confidence intervals, LOS and SPRT."""
from __future__ import annotations

import dataclasses
import itertools
import json
import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (QAbstractItemView, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
                               QGroupBox, QHBoxLayout, QHeaderView, QInputDialog, QLabel, QListWidget, QListWidgetItem,
                               QMessageBox, QPlainTextEdit, QPushButton, QSpinBox, QTableWidget, QTableWidgetItem,
                               QVBoxLayout, QWidget)

from ...core import paths
from ...core.db import utcnow
from ...tournament.match import Adjudication, EngineSpec, MatchRunner, TimeControl, load_openings
from ...tournament.stats import SPRT, MatchStats
from ..workers import TaskWorker

log = logging.getLogger(__name__)


class TournamentsPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.task: Optional[TaskWorker] = None
        self.runners: list[MatchRunner] = []
        root = QHBoxLayout(self)
        left = QVBoxLayout()
        g = QGroupBox("Participants")
        gl = QVBoxLayout(g)
        self.engines = QListWidget()
        gl.addWidget(self.engines)
        eb = QHBoxLayout()
        add = QPushButton("Add UCI engine…")
        add.clicked.connect(self.add_engine)
        rem = QPushButton("Remove engine")
        rem.clicked.connect(self.remove_engine)
        eb.addWidget(add)
        eb.addWidget(rem)
        gl.addLayout(eb)
        note = QLabel("External engines only play here and in benchmarks; phragmosis always makes its own decisions.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        gl.addWidget(note)
        left.addWidget(g, 1)

        g = QGroupBox("Settings")
        f = QFormLayout(g)
        self.tc_kind = QComboBox()
        self.tc_kind.addItems(["Clock (base + increment)", "Nodes per move", "Depth", "Time per move"])
        self.tc_base = QDoubleSpinBox()
        self.tc_base.setRange(0.5, 3600)
        self.tc_base.setValue(10.0)
        self.tc_inc = QDoubleSpinBox()
        self.tc_inc.setRange(0, 60)
        self.tc_inc.setDecimals(2)
        self.tc_inc.setValue(0.1)
        self.tc_value = QDoubleSpinBox()
        self.tc_value.setRange(0.01, 1e9)
        self.tc_value.setDecimals(2)
        self.tc_value.setValue(20000)
        self.tc_kind.currentIndexChanged.connect(self._tc_kind_changed)
        self.pairs = QSpinBox()
        self.pairs.setRange(1, 100000)
        self.pairs.setValue(50)
        self.pairs.setToolTip("Each pair = the same opening played twice with colours reversed.")
        self.conc = QSpinBox()
        self.conc.setRange(1, 64)
        self.conc.setValue(max(1, (self._cores() or 2) // 2))
        self.sprt = QCheckBox("SPRT (two participants only)")
        self.elo0 = QDoubleSpinBox()
        self.elo0.setRange(-500, 500)
        self.elo0.setValue(0)
        self.elo1 = QDoubleSpinBox()
        self.elo1.setRange(-500, 500)
        self.elo1.setValue(10)
        f.addRow("Time control", self.tc_kind)
        tc = QHBoxLayout()
        tc.addWidget(self.tc_base)
        tc.addWidget(QLabel("s +"))
        tc.addWidget(self.tc_inc)
        tc.addWidget(QLabel("s"))
        f.addRow("Clock", tc)
        f.addRow("Nodes / depth / seconds", self.tc_value)
        f.addRow("Game pairs per pairing", self.pairs)
        f.addRow("Concurrent games", self.conc)
        f.addRow(self.sprt)
        h = QHBoxLayout()
        h.addWidget(QLabel("H0 Elo"))
        h.addWidget(self.elo0)
        h.addWidget(QLabel("H1 Elo"))
        h.addWidget(self.elo1)
        f.addRow(h)
        left.addWidget(g)
        rb = QHBoxLayout()
        self.start_btn = QPushButton("Start")
        self.start_btn.setObjectName("primary")
        self.start_btn.clicked.connect(self.start)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self.stop)
        self.stop_btn.setEnabled(False)
        rb.addWidget(self.start_btn)
        rb.addWidget(self.stop_btn)
        left.addLayout(rb)
        root.addLayout(left, 2)

        right = QVBoxLayout()
        self.status = QLabel("Choose at least two participants.")
        self.status.setWordWrap(True)
        right.addWidget(self.status)
        right.addWidget(QLabel("Standings"))
        self.standings = QTableWidget(0, 4)
        self.standings.setHorizontalHeaderLabels(["Engine", "Points", "Games", "Score"])
        self.standings.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.standings.setEditTriggers(QAbstractItemView.NoEditTriggers)
        right.addWidget(self.standings, 1)
        right.addWidget(QLabel("Pairings (from the first engine's point of view)"))
        self.pair_table = QTableWidget(0, 7)
        self.pair_table.setHorizontalHeaderLabels(["Pairing", "W-D-L", "Score", "Elo [95% CI]", "LOS", "LLR", "Status"])
        self.pair_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.pair_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        right.addWidget(self.pair_table, 1)
        self.history = QPlainTextEdit()
        self.history.setReadOnly(True)
        self.history.setMaximumHeight(120)
        right.addWidget(QLabel("Previous tournaments"))
        right.addWidget(self.history)
        root.addLayout(right, 3)
        self._tc_kind_changed(0)
        ctx.networksChanged.connect(self.refresh_engines)
        ctx.settingsChanged.connect(self.refresh_engines)
        self.refresh_engines()
        self.refresh_history()

    @staticmethod
    def _cores() -> int:
        import os

        return os.cpu_count() or 2

    def _tc_kind_changed(self, idx: int) -> None:
        self.tc_base.setEnabled(idx == 0)
        self.tc_inc.setEnabled(idx == 0)
        self.tc_value.setEnabled(idx != 0)
        self.tc_value.setValue({1: 20000, 2: 8, 3: 0.2}.get(idx, self.tc_value.value()))

    # ------------------------------------------------------------ participants
    def _specs(self) -> list[tuple[str, dict]]:
        out = []
        reg = self.ctx.registry
        champ = reg.champion()
        out.append((f"phragmosis · {champ['name']} (champion)", {"kind": "phragmosis", "eval": reg.eval_file_option()}))
        if champ["path"]:
            out.append(("phragmosis · handcrafted evaluation", {"kind": "phragmosis", "eval": "<hce>"}))
        for r in reg.list():
            if r["path"] and r["id"] != champ["id"] and r["status"] != "archived":
                out.append((f"phragmosis · {r['name']} ({r['status']})", {"kind": "phragmosis", "eval": r["path"]}))
        for e in self.ctx.settings.external_engines:
            out.append((e["name"], {"kind": "external", "path": e["path"]}))
        return out

    def refresh_engines(self) -> None:
        checked = {self.engines.item(i).text() for i in range(self.engines.count())
                   if self.engines.item(i).checkState() == Qt.Checked}
        self.engines.clear()
        for name, spec in self._specs():
            it = QListWidgetItem(name)
            it.setData(Qt.UserRole, spec)
            it.setFlags(it.flags() | Qt.ItemIsUserCheckable)
            it.setCheckState(Qt.Checked if name in checked else Qt.Unchecked)
            self.engines.addItem(it)

    def add_engine(self) -> None:
        path, _ = QFileDialog.getOpenFileName(self, "UCI engine executable")
        if not path:
            return
        name, ok = QInputDialog.getText(self, "Engine name", "Name:", text=Path(path).stem)
        if not ok or not name.strip():
            return
        try:  # make sure it speaks UCI before storing it
            import chess.engine

            eng = chess.engine.SimpleEngine.popen_uci([path], timeout=15)
            eng.quit()
        except Exception as e:
            QMessageBox.warning(self, "Engine", f"This program does not respond as a UCI engine: {e}")
            return
        self.ctx.settings.external_engines.append({"name": name.strip(), "path": path})
        self.ctx.settings.save(self.ctx.db)
        self.refresh_engines()

    def remove_engine(self) -> None:
        it = self.engines.currentItem()
        if it is None or it.data(Qt.UserRole).get("kind") != "external":
            QMessageBox.information(self, "Engine", "Select an external engine to remove.")
            return
        self.ctx.settings.external_engines = [e for e in self.ctx.settings.external_engines if e["name"] != it.text()]
        self.ctx.settings.save(self.ctx.db)
        self.refresh_engines()

    # ------------------------------------------------------------ running
    def _tc(self) -> TimeControl:
        k = self.tc_kind.currentIndex()
        if k == 0:
            return TimeControl(base=self.tc_base.value(), increment=self.tc_inc.value())
        if k == 1:
            return TimeControl(nodes=int(self.tc_value.value()))
        if k == 2:
            return TimeControl(depth=int(self.tc_value.value()))
        return TimeControl(movetime=self.tc_value.value())

    def start(self) -> None:
        chosen = [(self.engines.item(i).text(), self.engines.item(i).data(Qt.UserRole)) for i in range(self.engines.count())
                  if self.engines.item(i).checkState() == Qt.Checked]
        if len(chosen) < 2:
            QMessageBox.information(self, "Tournament", "Tick at least two participants.")
            return
        engine = self.ctx.engine_path()
        if engine is None and any(s["kind"] == "phragmosis" for _, s in chosen):
            QMessageBox.warning(self, "Tournament", "The phragmosis engine was not found.")
            return
        use_sprt = self.sprt.isChecked() and len(chosen) == 2
        if self.sprt.isChecked() and len(chosen) != 2:
            QMessageBox.information(self, "Tournament", "SPRT applies to matches between two engines; it is ignored.")
        if use_sprt and self.elo1.value() <= self.elo0.value():
            QMessageBox.warning(self, "Tournament", "H1 Elo must be larger than H0 Elo.")
            return

        def snapshot(st: MatchStats) -> MatchStats:  # the runner keeps mutating its own object
            return dataclasses.replace(st, pairs=list(st.pairs))

        def spec(name, s):
            if s["kind"] == "phragmosis":
                return EngineSpec(name, [str(engine)], {"EvalFile": s["eval"], "Threads": 1, "Hash": 16})
            return EngineSpec(name, [s["path"]], {"Threads": 1, "Hash": 16})

        specs = [spec(n, s) for n, s in chosen]
        tc = self._tc()
        pairs, conc = self.pairs.value(), self.conc.value()
        sprt_params = (self.elo0.value(), self.elo1.value()) if use_sprt else None
        name = " vs ".join(s.name for s in specs) if len(specs) == 2 else f"Round robin ({len(specs)} engines)"
        stamp = utcnow().replace(":", "").replace("-", "")
        pgn = paths.pgn_dir() / f"tournament-{stamp}.pgn"
        cfg = {"participants": [s.name for s in specs], "time_control": tc.describe(), "pairs": pairs,
               "concurrency": conc, "sprt": sprt_params}
        cur = self.ctx.db.execute("INSERT INTO tournaments(name, created_at, status, config_json, pgn_path) "
                                  "VALUES (?, ?, 'running', ?, ?)", (name, utcnow(), json.dumps(cfg), str(pgn)))
        tid = int(cur.lastrowid)
        openings = load_openings()
        self.runners = []
        pairings = list(itertools.combinations(range(len(specs)), 2))
        self.results = {p: None for p in pairings}
        self.specs = specs
        self._render(pairings)

        def job(report, stop):
            for (i, j) in pairings:
                if stop.is_set():
                    break
                sprt = SPRT(*sprt_params) if sprt_params else None
                runner = MatchRunner(specs[i], specs[j], tc, openings, pairs=pairs, concurrency=conc, sprt=sprt,
                                     pgn_path=pgn, adjudication=Adjudication(), event=name,
                                     on_update=lambda st, _rec, p=(i, j), s=sprt: report((p, snapshot(st), s, "running")))
                self.runners.append(runner)
                st = runner.run()
                if runner.error:
                    report(((i, j), snapshot(st), sprt, f"error: {runner.error}"))
                    raise RuntimeError(runner.error)
                if sprt is not None and runner.sprt_status != "continue":
                    status = {"H1": "SPRT: H1 accepted", "H0": "SPRT: H0 accepted"}[runner.sprt_status]
                elif st.games < 2 * pairs:
                    status = "stopped"
                else:
                    status = "done" if sprt is None else "done (SPRT undecided)"
                report(((i, j), snapshot(st), sprt, status))
            return tid

        self.task = TaskWorker(job, self)
        self.task.progress.connect(lambda p: self._progress(pairings, *p))
        self.task.done.connect(lambda t: self._finished(t, pairings, "finished"))
        self.task.failed.connect(lambda msg: (self._finished(tid, pairings, "failed"),
                                              QMessageBox.warning(self, "Tournament", msg)))
        self.start_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status.setText(f"Running: {name}, {tc.describe()}, {pairs} pair(s) per pairing. PGN: {pgn}")
        self.task.start()

    def stop(self) -> None:
        if self.task is not None:
            self.task.cancel()
        for r in self.runners:
            r.stop()

    def _progress(self, pairings, pair, st: MatchStats, sprt, status) -> None:
        self.results[pair] = (st, sprt, status)
        self._render(pairings)

    def _render(self, pairings) -> None:
        names = [s.name for s in self.specs]
        pts = {n: 0.0 for n in names}
        games = {n: 0 for n in names}
        self.pair_table.setRowCount(len(pairings))
        for row, (i, j) in enumerate(pairings):
            res = self.results.get((i, j))
            cells = [f"{names[i]} – {names[j]}", "–", "–", "–", "–", "–", "waiting"]
            if res is not None:
                st, sprt, status = res
                e, lo, hi = st.elo()
                cells = [cells[0], f"{st.wins}-{st.draws}-{st.losses}", f"{st.score():.3f}" if st.games else "–",
                         f"{e:+.1f} [{lo:+.1f}, {hi:+.1f}]" if st.games else "–",
                         f"{st.los() * 100:.1f}%" if st.games else "–",
                         f"{sprt.llr(st):.2f} ({sprt.lower:.2f}, {sprt.upper:.2f})" if sprt else "–", status]
                pts[names[i]] += st.wins + 0.5 * st.draws
                pts[names[j]] += st.losses + 0.5 * st.draws
                games[names[i]] += st.games
                games[names[j]] += st.games
            for c, text in enumerate(cells):
                self.pair_table.setItem(row, c, QTableWidgetItem(text))
        order = sorted(names, key=lambda n: (-pts[n], games[n]))
        self.standings.setRowCount(len(order))
        for r, n in enumerate(order):
            for c, text in enumerate([n, f"{pts[n]:g}", str(games[n]),
                                      f"{100 * pts[n] / games[n]:.1f}%" if games[n] else "–"]):
                self.standings.setItem(r, c, QTableWidgetItem(text))

    def _finished(self, tid: int, pairings, status: str) -> None:
        results = {}
        for (i, j), res in self.results.items():
            if res is None:
                continue
            st, sprt, s = res
            e, lo, hi = st.elo()
            results[f"{self.specs[i].name} – {self.specs[j].name}"] = {
                "wins": st.wins, "draws": st.draws, "losses": st.losses, "elo": e, "elo_low": lo, "elo_high": hi,
                "los": st.los(), "llr": sprt.llr(st) if sprt else None, "status": s, "pairs": st.pairs}
        if self.task is not None and self.task.stop_event.is_set() and status == "finished":
            status = "stopped"
        self.ctx.db.execute("UPDATE tournaments SET status = ?, results_json = ? WHERE id = ?",
                            (status, json.dumps(results), tid))
        self.start_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status.setText(f"Tournament {status}.")
        self.refresh_history()

    def refresh_history(self) -> None:
        lines = []
        for t in self.ctx.db.query("SELECT * FROM tournaments ORDER BY id DESC LIMIT 30"):
            cfg = json.loads(t["config_json"] or "{}")
            res = json.loads(t["results_json"] or "{}")
            summary = "; ".join(f"{k}: {v['wins']}-{v['draws']}-{v['losses']} ({v['elo']:+.0f} Elo)" for k, v in res.items())
            lines.append(f"#{t['id']} {t['created_at']} {t['status']} · {cfg.get('time_control', '')} · {summary or t['name']}")
        self.history.setPlainText("\n".join(lines) or "none yet")

    def busy(self) -> bool:
        return self.task is not None and self.task.isRunning()

    def shutdown(self) -> None:
        if self.busy():
            self.stop()
            self.task.wait(30000)
