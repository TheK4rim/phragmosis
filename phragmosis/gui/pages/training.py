"""Training: hardware, profiles, the confirmed TRAIN workflow, live progress, networks and promotion.

Nothing on this page starts training except the TRAIN button followed by an
explicit confirmation in the dialog. Opening the page, changing settings or
any other button never starts a session.
"""
from __future__ import annotations

import json
import logging
from typing import Optional

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtWidgets import (QAbstractItemView, QButtonGroup, QCheckBox, QComboBox, QDialog, QDialogButtonBox,
                               QDoubleSpinBox, QFormLayout, QGridLayout, QGroupBox, QHBoxLayout, QHeaderView,
                               QInputDialog, QLabel, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
                               QRadioButton, QScrollArea, QSpinBox, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget)

from ...core import paths
from ...training.data import count_records, data_files
from ...training.hardware import HardwareInfo, detect
from ...training.orchestrator import STAGES, Event, SessionConfig, SessionError, TrainingSession, data_budget_note
from ...training.profiles import PROFILES, SafetyLimits, plan
from ...training.registry import RegistryError
from ..widgets import InfoForm, LineChart, fmt_bytes_mb
from ..workers import TaskWorker

log = logging.getLogger(__name__)

STAGE_TITLES = {"selfplay": "Self-play", "train": "Training", "quantize": "Quantise + check", "register": "Register",
                "validate": "Validation (SPRT)"}


class EventBridge(QObject):
    """Moves training events from background threads to the GUI thread."""

    event = Signal(object)


class TrainConfirmDialog(QDialog):
    """The only way to start training. Cancel is the default; Start needs an explicit tick."""

    def __init__(self, summary: list[str], warnings: list[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Start training?")
        self.setModal(True)
        lay = QVBoxLayout(self)
        head = QLabel("<b>A training session is about to start.</b> Please review it:")
        lay.addWidget(head)
        body = QLabel("<br>".join(summary))
        body.setWordWrap(True)
        body.setTextFormat(Qt.RichText)
        lay.addWidget(body)
        for w in warnings:
            lab = QLabel("⚠ " + w)
            lab.setWordWrap(True)
            lay.addWidget(lab)
        self.check = QCheckBox("I want to start this training session now.")
        lay.addWidget(self.check)
        self.buttons = QDialogButtonBox()
        self.cancel = self.buttons.addButton("Cancel", QDialogButtonBox.RejectRole)
        self.start = self.buttons.addButton("Start training", QDialogButtonBox.AcceptRole)
        self.start.setEnabled(False)
        self.cancel.setDefault(True)
        self.cancel.setFocus()
        self.check.toggled.connect(self.start.setEnabled)
        self.buttons.accepted.connect(self._accept_if_checked)
        self.buttons.rejected.connect(self.reject)
        lay.addWidget(self.buttons)
        self.setMinimumWidth(560)

    def _accept_if_checked(self) -> None:
        if self.check.isChecked():
            self.accept()


class TrainingPage(QWidget):
    def __init__(self, ctx, parent=None):
        super().__init__(parent)
        self.ctx = ctx
        self.hw: Optional[HardwareInfo] = None
        self.session: Optional[TrainingSession] = None
        self.bridge = EventBridge()
        self.bridge.event.connect(self._on_event)
        self.metrics: list[dict] = []
        self._hw_task: Optional[TaskWorker] = None
        self._build()
        ctx.networksChanged.connect(self.refresh_tables)
        self.refresh_tables()

    # ------------------------------------------------------------ ui
    def _build(self) -> None:
        outer = QVBoxLayout(self)
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        outer.addWidget(scroll)
        inner = QWidget()
        scroll.setWidget(inner)
        grid = QGridLayout(inner)

        # Hardware
        g = QGroupBox("Hardware (detected)")
        gl = QVBoxLayout(g)
        self.hw_form = InfoForm([("cpu", "CPU"), ("cores", "Cores"), ("ram", "Memory"), ("gpu", "GPU"),
                                 ("torch", "PyTorch"), ("device", "Training device")])
        gl.addWidget(self.hw_form)
        grid.addWidget(g, 0, 0)

        # Profile
        g = QGroupBox("Resource profile")
        pl = QVBoxLayout(g)
        self.profile_group = QButtonGroup(self)
        for i, (key, prof) in enumerate(PROFILES.items()):
            rb = QRadioButton(prof.title)
            rb.setProperty("key", key)
            rb.setToolTip(prof.description)
            self.profile_group.addButton(rb, i)
            pl.addWidget(rb)
            if key == "balanced":
                rb.setChecked(True)
        self.profile_group.buttonToggled.connect(lambda *_: self._update_plan())
        self.plan_label = QLabel()
        self.plan_label.setWordWrap(True)
        self.plan_label.setObjectName("muted")
        pl.addWidget(self.plan_label)
        grid.addWidget(g, 0, 1)

        # Settings
        g = QGroupBox("Session settings")
        f = QFormLayout(g)
        self.games = QSpinBox()
        self.games.setRange(0, 1_000_000)
        self.games.setSingleStep(500)
        self.games.setValue(2000)
        self.games.setToolTip("Self-play games in this session (0: train only on the data collected so far).")
        self.nodes = QSpinBox()
        self.nodes.setRange(500, 200_000)
        self.nodes.setSingleStep(1000)
        self.nodes.setValue(5000)
        self.hidden = QComboBox()
        for h in (64, 128, 256, 512):
            self.hidden.addItem(str(h), h)
        self.hidden.setCurrentIndex(1)
        self.epochs = QSpinBox()
        self.epochs.setRange(1, 200)
        self.epochs.setValue(12)
        self.all_data = QCheckBox("Train on all collected self-play data")
        self.all_data.setChecked(True)
        self.fine_tune = QCheckBox("Start from the champion's weights when compatible")
        self.fine_tune.setChecked(True)
        self.validate = QCheckBox("Validate against the champion (SPRT)")
        self.validate.setChecked(True)
        self.tc_base = QDoubleSpinBox()
        self.tc_base.setRange(0.5, 600)
        self.tc_base.setValue(8.0)
        self.tc_inc = QDoubleSpinBox()
        self.tc_inc.setRange(0.0, 10)
        self.tc_inc.setDecimals(2)
        self.tc_inc.setValue(0.08)
        self.max_games = QSpinBox()
        self.max_games.setRange(2, 100_000)
        self.max_games.setSingleStep(100)
        self.max_games.setValue(2000)
        f.addRow("Self-play games", self.games)
        f.addRow("Nodes per move", self.nodes)
        f.addRow("Hidden neurons", self.hidden)
        f.addRow("Epochs", self.epochs)
        f.addRow(self.all_data)
        f.addRow(self.fine_tune)
        f.addRow(self.validate)
        tc = QHBoxLayout()
        tc.addWidget(self.tc_base)
        tc.addWidget(QLabel("s +"))
        tc.addWidget(self.tc_inc)
        tc.addWidget(QLabel("s"))
        f.addRow("Validation time control", tc)
        f.addRow("Max. validation games", self.max_games)
        self.data_label = QLabel()
        self.data_label.setObjectName("muted")
        self.data_label.setWordWrap(True)
        f.addRow(self.data_label)
        self.train_btn = QPushButton("TRAIN")
        self.train_btn.setObjectName("primary")
        self.train_btn.setMinimumHeight(36)
        self.train_btn.clicked.connect(self.on_train_clicked)
        f.addRow(self.train_btn)
        grid.addWidget(g, 1, 0)

        # Live session
        g = QGroupBox("Current session")
        sl = QVBoxLayout(g)
        chips = QHBoxLayout()
        self.stage_labels = {}
        for st in STAGES:
            lab = QLabel(STAGE_TITLES[st])
            lab.setAlignment(Qt.AlignCenter)
            lab.setStyleSheet("padding:3px 6px; border:1px solid #555; border-radius:3px; color:#888;")
            chips.addWidget(lab)
            self.stage_labels[st] = lab
        sl.addLayout(chips)
        self.state_label = QLabel("No training session is running.")
        self.state_label.setWordWrap(True)
        sl.addWidget(self.state_label)
        self.progress = QProgressBar()
        self.progress.setRange(0, 1)
        self.progress.setValue(0)
        sl.addWidget(self.progress)
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        sl.addWidget(self.detail)
        ctl = QHBoxLayout()
        self.pause_btn = QPushButton("Pause")
        self.pause_btn.clicked.connect(lambda: self.session and self.session.pause())
        self.resume_btn = QPushButton("Resume")
        self.resume_btn.clicked.connect(lambda: self.session and self.session.resume())
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.setToolTip("Graceful stop: finished games and a resumable training checkpoint are kept.")
        self.stop_btn.clicked.connect(self.on_stop)
        self.kill_btn = QPushButton("Emergency stop")
        self.kill_btn.setObjectName("danger")
        self.kill_btn.clicked.connect(self.on_emergency)
        for b in (self.pause_btn, self.resume_btn, self.stop_btn, self.kill_btn):
            ctl.addWidget(b)
        sl.addLayout(ctl)
        self.chart = LineChart("Loss per epoch (lower is better)")
        sl.addWidget(self.chart)
        grid.addWidget(g, 1, 1)

        g = QGroupBox("Resources (measured)")
        rl = QVBoxLayout(g)
        self.res_form = InfoForm([("cpu", "System CPU"), ("pcpu", "Training processes CPU"), ("mem", "Memory used"),
                                  ("avail", "Memory available"), ("rss", "Training processes memory"),
                                  ("temp", "CPU temperature"), ("gpu", "GPU load / memory / temperature")])
        rl.addWidget(self.res_form)
        lim = SafetyLimits()
        note = QLabel(f"Safety: work pauses above {lim.cpu_temp_pause_c:.0f} °C CPU or {lim.gpu_temp_pause_c:.0f} °C GPU "
                      f"or below {lim.min_available_memory_mb} MB / {lim.min_available_memory_percent:g}% free memory, "
                      f"and stops if that lasts {lim.critical_seconds:.0f} s. Values the system does not report are "
                      f"shown as n/a.")
        note.setWordWrap(True)
        note.setObjectName("muted")
        rl.addWidget(note)
        grid.addWidget(g, 2, 0)

        g = QGroupBox("Session log")
        ll = QVBoxLayout(g)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(2000)
        ll.addWidget(self.log)
        grid.addWidget(g, 2, 1)

        g = QGroupBox("Networks")
        nl = QVBoxLayout(g)
        self.net_table = QTableWidget(0, 7)
        self.net_table.setHorizontalHeaderLabels(["#", "Name", "Status", "Hidden", "Val. loss", "Validation", "Created"])
        self.net_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.net_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.Stretch)
        self.net_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.net_table.setSelectionMode(QAbstractItemView.SingleSelection)
        self.net_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.net_table.verticalHeader().setVisible(False)
        self.net_table.setMinimumHeight(180)
        nl.addWidget(self.net_table)
        nb = QHBoxLayout()
        promote = QPushButton("Promote to champion…")
        promote.clicked.connect(self.on_promote)
        override = QPushButton("Promote without passing validation…")
        override.clicked.connect(lambda: self.on_promote(override=True))
        rollback = QPushButton("Roll back champion…")
        rollback.clicked.connect(self.on_rollback)
        verify = QPushButton("Verify files")
        verify.clicked.connect(self.on_verify)
        for b in (promote, override, rollback, verify):
            nb.addWidget(b)
        nb.addStretch(1)
        nl.addLayout(nb)
        grid.addWidget(g, 3, 0, 1, 2)

        g = QGroupBox("Training runs")
        tl = QVBoxLayout(g)
        self.run_table = QTableWidget(0, 7)
        self.run_table.setHorizontalHeaderLabels(["Run", "Started", "Status", "Stage", "Profile", "Candidate", "Validation"])
        self.run_table.horizontalHeader().setSectionResizeMode(6, QHeaderView.Stretch)
        self.run_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.run_table.verticalHeader().setVisible(False)
        self.run_table.setMinimumHeight(140)
        tl.addWidget(self.run_table)
        grid.addWidget(g, 4, 0, 1, 2)
        self._set_controls()

    # ------------------------------------------------------------ data
    def showEvent(self, e) -> None:
        super().showEvent(e)
        if self.hw is None and self._hw_task is None:
            self._hw_task = TaskWorker(lambda report, stop: detect(), self)
            self._hw_task.done.connect(self._hw_detected)
            self._hw_task.failed.connect(lambda msg: self.hw_form.set("cpu", f"detection failed: {msg}"))
            self._hw_task.start()
            self.hw_form.set("cpu", "detecting…")
        self._update_data_label()
        self.refresh_tables()

    def _hw_detected(self, hw: HardwareInfo) -> None:
        self.hw = hw
        self.hw_form.set("cpu", hw.cpu_model)
        self.hw_form.set("cores", f"{hw.physical_cores or '?'} physical / {hw.logical_cores} logical")
        self.hw_form.set("ram", f"{fmt_bytes_mb(hw.memory_total_mb)} total, {fmt_bytes_mb(hw.memory_available_mb)} available")
        gpus = ", ".join(f"{g.name} ({g.vendor.upper()}, {g.backend}{', usable' if g.usable_by_torch else ''})" for g in hw.gpus)
        self.hw_form.set("gpu", gpus or "none detected")
        self.hw_form.set("torch", hw.torch_version or "not installed (CPU training with the built-in trainer)")
        self.hw_form.set("device", "GPU via PyTorch (" + hw.torch_backend.upper() + ")" if hw.torch_device != "cpu"
                         else "CPU (built-in C++ trainer)")
        self._update_plan()

    def _profile_key(self) -> str:
        b = self.profile_group.checkedButton()
        return b.property("key") if b else "balanced"

    def _update_plan(self) -> None:
        key = self._profile_key()
        text = PROFILES[key].description
        if self.hw is not None:
            text += "<br>" + "<br>".join(plan(self.hw, key).describe())
        self.plan_label.setText(text)

    def _update_data_label(self) -> None:
        d = paths.training_data_dir()
        files = data_files([d])
        n = count_records([d]) if files else 0
        self.data_label.setText(f"Collected self-play data: {n:,} positions in {len(files)} file(s) ({d}).")

    def refresh_tables(self) -> None:
        reg = self.ctx.registry
        rows = reg.list()
        vals = {}
        for v in self.ctx.db.query("SELECT * FROM validations ORDER BY id"):
            vals[v["candidate_id"]] = v
        self.net_table.setRowCount(len(rows))
        for i, r in enumerate(rows):
            v = vals.get(r["id"])
            vtext = ""
            if v is not None:
                games = (v["wins"] or 0) + (v["draws"] or 0) + (v["losses"] or 0)
                if v["elo"] is not None:
                    vtext = (f"{v['status']}: {v['elo']:+.1f} Elo [{v['elo_low']:+.1f}, {v['elo_high']:+.1f}], "
                             f"{games} games, LLR {v['llr']:.2f}" if v["llr"] is not None else f"{v['status']}")
                else:
                    vtext = v["status"]
            cells = [str(r["id"]), r["name"], r["status"], str(r["hidden"] or "–"),
                     f"{r['val_loss']:.5f}" if r["val_loss"] is not None else "–", vtext, r["created_at"]]
            for j, c in enumerate(cells):
                self.net_table.setItem(i, j, QTableWidgetItem(c))
        runs = self.ctx.db.query("SELECT * FROM training_runs ORDER BY id DESC LIMIT 100")
        self.run_table.setRowCount(len(runs))
        for i, r in enumerate(runs):
            res = json.loads(r["result_json"] or "{}")
            v = res.get("validation") or {}
            cells = [str(r["id"]), r["started_at"], r["status"], r["stage"] or "–", r["profile"],
                     str(res.get("candidate_id", "–")),
                     f"{v.get('outcome')}: {v.get('elo', 0):+.1f} Elo, {v.get('games')} games" if v else (res.get("error") or "–")]
            for j, c in enumerate(cells):
                self.run_table.setItem(i, j, QTableWidgetItem(c))

    # ------------------------------------------------------------ TRAIN workflow
    def _config(self) -> SessionConfig:
        return SessionConfig(
            profile=self._profile_key(), games=self.games.value(), nodes=self.nodes.value(),
            hidden=int(self.hidden.currentData()), epochs=self.epochs.value(), use_all_data=self.all_data.isChecked(),
            fine_tune=self.fine_tune.isChecked(), validate=self.validate.isChecked(), tc_base=self.tc_base.value(),
            tc_increment=self.tc_inc.value(), max_validation_games=self.max_games.value(),
        )

    def on_train_clicked(self) -> None:
        """Opens the confirmation dialog. Training starts only if the user confirms there."""
        if self.session is not None and self.session.state in ("running", "paused", "stopping"):
            QMessageBox.information(self, "Training", "A training session is already running.")
            return
        engine = self.ctx.engine_path()
        if engine is None:
            QMessageBox.warning(self, "Training", "The phragmosis engine was not found; set its path in Engine Settings.")
            return
        if self.hw is None:
            QMessageBox.information(self, "Training", "Hardware detection is still running; please try again in a moment.")
            return
        cfg = self._config()
        try:
            cfg.validate_values()
        except SessionError as e:
            QMessageBox.warning(self, "Training", str(e))
            return
        p = plan(self.hw, cfg.profile)
        champ = self.ctx.registry.champion()
        summary = [f"<b>Profile:</b> {p.profile.title} — {p.datagen_threads} of {self.hw.logical_cores} logical cores, "
                   f"up to {p.memory_budget_mb} MB for training data",
                   f"<b>Trainer:</b> {p.describe()[2].split(': ', 1)[1]}",
                   f"<b>Self-play:</b> {cfg.games} games at {cfg.nodes} nodes per move "
                   f"(with {'the champion network' if champ['path'] else 'the handcrafted evaluation'})",
                   f"<b>Network:</b> {cfg.hidden} hidden neurons, {cfg.epochs} epochs"
                   + (", fine-tuned from the champion when compatible" if cfg.fine_tune else ", from scratch"),
                   "<b>Validation:</b> " + (f"SPRT [{cfg.elo0:g}, {cfg.elo1:g}] Elo, α=β={cfg.alpha}, "
                                            f"{cfg.tc_base:g}+{cfg.tc_increment:g} s, at most {cfg.max_validation_games} games"
                                            if cfg.validate else "skipped"),
                   f"<b>Current champion:</b> {champ['name']}",
                   "The trained network is registered as a <i>candidate</i>. It never replaces the champion "
                   "automatically; you decide after validation.",
                   "You can pause, stop or emergency-stop the session at any time."]
        warnings = []
        if self.hw.torch_device == "cpu":
            warnings.append("No usable GPU: training runs on the CPU with the built-in trainer.")
        warnings.append("CPU temperature cannot be read on this computer: only the memory protection is active."
                        if self._cpu_temp_unavailable() else
                        "Training pauses automatically on overheating or low memory.")
        if cfg.profile == "maximum":
            warnings.append("Maximum Training uses nearly all cores; the computer may respond slowly while it runs.")
        note = data_budget_note(cfg, p)
        if note:
            warnings.append(note)
        dlg = TrainConfirmDialog(summary, warnings, self)
        if dlg.exec() != QDialog.Accepted or not dlg.check.isChecked():
            self.ctx.status.emit("Training not started.")
            return
        self._start_session(cfg, engine)

    @staticmethod
    def _cpu_temp_unavailable() -> bool:
        from ...training.hardware import cpu_temperature

        return cpu_temperature() is None

    def _start_session(self, cfg: SessionConfig, engine) -> None:
        self.metrics = []
        self.chart.set_series([])
        self.log.clear()
        self.session = TrainingSession(self.ctx.db, engine, cfg, hardware=self.hw, on_event=self.bridge.event.emit)
        try:
            self.session.start()
        except SessionError as e:
            QMessageBox.warning(self, "Training", str(e))
            self.session = None
            return
        self.ctx.training_session = self.session
        self._log("Session started.")
        self._set_controls()

    def on_stop(self) -> None:
        if self.session is not None:
            self.session.stop()
            self._set_controls()

    def on_emergency(self) -> None:
        if self.session is None:
            return
        if QMessageBox.question(self, "Emergency stop", "Kill all training processes immediately? The current "
                                "step's unsaved work is lost.", QMessageBox.Yes | QMessageBox.No,
                                QMessageBox.No) == QMessageBox.Yes:
            self.session.emergency_stop()

    # ------------------------------------------------------------ events
    def _log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def _on_event(self, ev: Event) -> None:
        d = ev.data
        if ev.kind == "stage":
            for st, lab in self.stage_labels.items():
                idx, cur = STAGES.index(st), STAGES.index(d["stage"])
                style = ("background:#5B6B66; color:white;" if st == d["stage"] else
                         "color:#9FB3AC;" if idx < cur else "color:#888;")
                lab.setStyleSheet("padding:3px 6px; border:1px solid #555; border-radius:3px;" + style)
            self.progress.setRange(0, 0)  # busy until the first progress numbers arrive
            self._log(f"Stage {d['index']}/{d['total']}: {STAGE_TITLES[d['stage']]}")
        elif ev.kind == "progress":
            st = d.get("stage")
            if st == "selfplay" and "games" in d:
                self.progress.setRange(0, max(1, d["games_total"]))
                self.progress.setValue(min(d["games"], d["games_total"]))
                self.detail.setText(f"Games {d['games']:,}/{d['games_total']:,} · positions {d['positions']:,} "
                                    f"({d['positions_per_s']:,}/s) · white wins {d['white_wins']}, draws {d['draws']}, "
                                    f"black wins {d['black_wins']}")
            elif st == "validate" and "llr" in d:
                self.progress.setRange(0, max(1, d["games_total"]))
                self.progress.setValue(min(d["games"], d["games_total"]))
                self.detail.setText(f"Games {d['games']} · +{d['wins']} ={d['draws']} -{d['losses']} · "
                                    f"Elo {d['elo']:+.1f} [{d['elo_low']:+.1f}, {d['elo_high']:+.1f}] · "
                                    f"LLR {d['llr']:.2f} (accept at {d['llr_upper']:.2f}, reject at {d['llr_lower']:.2f})")
            if "message" in d:
                self._log(d["message"])
        elif ev.kind == "metrics":
            self.metrics.append(d)
            self.progress.setRange(0, max(1, d["epochs"]))
            self.progress.setValue(d["epoch"])
            tl = [(m["epoch"], m["train_loss"]) for m in self.metrics if m.get("train_loss") is not None]
            vl = [(m["epoch"], m["val_loss"]) for m in self.metrics if m.get("val_loss") is not None]
            self.chart.set_series([("train", "#C9A227", tl), ("validation", "#2F9E8F", vl)])
            v = "n/a" if d.get("val_loss") is None else f"{d['val_loss']:.6f}"
            self.detail.setText(f"Epoch {d['epoch']}/{d['epochs']} · train loss {d.get('train_loss') or 0:.6f} · "
                                f"validation loss {v} · {d.get('positions_per_s') or 0:,.0f} positions/s")
            self._log(f"epoch {d['epoch']}: train {d.get('train_loss')}, validation {v}")
        elif ev.kind == "resources":
            self.res_form.set("cpu", f"{d['cpu_percent']:.0f}%")
            self.res_form.set("pcpu", None if d.get("process_cpu_percent") is None else f"{d['process_cpu_percent']:.0f}%")
            self.res_form.set("mem", f"{d['memory_used_percent']:.0f}%")
            self.res_form.set("avail", fmt_bytes_mb(d["memory_available_mb"]))
            self.res_form.set("rss", None if d.get("process_rss_mb") is None else fmt_bytes_mb(d["process_rss_mb"]))
            self.res_form.set("temp", None if d.get("cpu_temp_c") is None else f"{d['cpu_temp_c']:.0f} °C")
            if d.get("gpu_util_percent") is None and d.get("gpu_temp_c") is None:
                self.res_form.set("gpu", None)
            else:
                self.res_form.set("gpu", f"{d.get('gpu_util_percent', 'n/a')}% / "
                                         f"{fmt_bytes_mb(d.get('gpu_mem_used_mb'))} / {d.get('gpu_temp_c', 'n/a')} °C")
        elif ev.kind in ("safety", "error"):
            self._log(f"{ev.kind.upper()}: {d.get('message')}")
        elif ev.kind == "finished":
            self.progress.setRange(0, 1)
            self.progress.setValue(1 if d["status"] == "finished" else 0)
            msg = {"finished": "Session finished.", "stopped": "Session stopped.", "failed": "Session failed."}[d["status"]]
            v = (d.get("result") or {}).get("validation")
            if v:
                msg += f" Validation: {v['outcome']} ({v['games']} games, {v['elo']:+.1f} Elo)."
            if d.get("error"):
                msg += f" {d['error']}"
            self._log(msg)
            self.ctx.training_session = None
            self.refresh_tables()
            self._update_data_label()
            self.ctx.networksChanged.emit()
        self._set_controls()

    def _set_controls(self) -> None:
        s = self.session
        state = s.state if s is not None else "idle"
        running = state in ("running", "paused", "stopping")
        self.train_btn.setEnabled(not running)
        self.pause_btn.setEnabled(state == "running")
        self.resume_btn.setEnabled(state == "paused")
        self.stop_btn.setEnabled(state in ("running", "paused"))
        self.kill_btn.setEnabled(running)
        texts = {"idle": "No training session is running.", "running": "Running.", "paused": "Paused.",
                 "stopping": "Stopping…", "finished": "Finished.", "stopped": "Stopped.", "failed": "Failed."}
        stage = f" Stage: {STAGE_TITLES.get(s.stage, '')}." if s is not None and s.stage and running else ""
        self.state_label.setText(texts.get(state, state) + stage)

    # ------------------------------------------------------------ registry actions
    def _selected_network(self) -> Optional[int]:
        rows = self.net_table.selectionModel().selectedRows()
        if not rows:
            QMessageBox.information(self, "Networks", "Select a network in the table first.")
            return None
        return int(self.net_table.item(rows[0].row(), 0).text())

    def on_promote(self, override: bool = False) -> None:
        nid = self._selected_network()
        if nid is None:
            return
        reg = self.ctx.registry
        row = reg.get(nid)
        champ = reg.champion()
        if row["id"] == champ["id"]:
            QMessageBox.information(self, "Promote", "This network is already the champion.")
            return
        if not override and row["status"] != "approved":
            QMessageBox.information(self, "Promote", f"“{row['name']}” has status “{row['status']}”. Only networks that "
                                    "passed validation against the champion (status “approved”) can be promoted.")
            return
        if override:
            text, ok = QInputDialog.getText(
                self, "Promote without validation",
                f"“{row['name']}” has not passed validation against the champion ({row['status']}).\n"
                "This can make the engine weaker. Type PROMOTE to confirm:")
            if not ok or text.strip() != "PROMOTE":
                return
        elif QMessageBox.question(self, "Promote", f"Make “{row['name']}” the champion, replacing “{champ['name']}”?\n"
                                  "You can roll back later.", QMessageBox.Yes | QMessageBox.No,
                                  QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            reg.promote(nid, user_confirmed=True, override_validation=override)
        except RegistryError as e:
            QMessageBox.warning(self, "Promote", str(e))
            return
        self.ctx.restart_engines()
        self.ctx.networksChanged.emit()

    def on_rollback(self) -> None:
        reg = self.ctx.registry
        champ = reg.champion()
        if QMessageBox.question(self, "Roll back", f"Replace the champion “{champ['name']}” with the network it replaced?",
                                QMessageBox.Yes | QMessageBox.No, QMessageBox.No) != QMessageBox.Yes:
            return
        try:
            prev = reg.rollback(user_confirmed=True)
        except RegistryError as e:
            QMessageBox.warning(self, "Roll back", str(e))
            return
        self.ctx.restart_engines()
        self.ctx.networksChanged.emit()
        self.ctx.status.emit(f"Champion is now {reg.get(prev)['name']}")

    def on_verify(self) -> None:
        reg = self.ctx.registry
        bad = [r["name"] for r in reg.list() if r["path"] and not reg.verify(r["id"])]
        if bad:
            QMessageBox.warning(self, "Verify", "Missing or modified network files: " + ", ".join(bad))
        else:
            QMessageBox.information(self, "Verify", "All network files are present and match their checksums.")

    # ------------------------------------------------------------ lifecycle
    def busy(self) -> bool:
        return self.session is not None and self.session.state in ("running", "paused", "stopping")

    def shutdown(self, timeout: float = 60.0) -> None:
        s = self.session
        if s is None or s.state not in ("running", "paused", "stopping"):
            return
        s.stop()
        s.join(timeout)
        if s.state in ("running", "paused", "stopping"):
            s.emergency_stop()
            s.join(10)
