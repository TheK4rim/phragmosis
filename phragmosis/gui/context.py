"""Shared application state for all pages: database, settings, registry and engine processes."""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional

from PySide6.QtCore import QObject, Signal

from ..analysis.scoring import ClassificationSettings
from ..core import paths
from ..core.db import Database
from ..core.settings import AppSettings
from ..training.registry import ModelRegistry
from .workers import EngineHandle

log = logging.getLogger(__name__)


class AppContext(QObject):
    settingsChanged = Signal()
    networksChanged = Signal()
    navigate = Signal(str)  # page key
    openInAnalysis = Signal(object)  # {"pgn": str, "game_id": int|None, "analysis_id": int|None}
    playFrom = Signal(str)  # FEN
    status = Signal(str)

    def __init__(self, db: Database):
        super().__init__()
        self.db = db
        self.settings = AppSettings.load(db)
        self.registry = ModelRegistry(db)
        self._handles: dict[str, EngineHandle] = {}
        self.training_session = None  # set by the training page while a session exists

    # ------------------------------------------------------------ engine
    def engine_path(self) -> Optional[Path]:
        return paths.find_engine(self.settings.engine_path or None)

    def eval_file_option(self) -> str:
        net = self.settings.network
        if net == "hce":
            return "<hce>"
        if net == "champion" or not net:
            return self.registry.eval_file_option()
        return net

    def network_label(self) -> str:
        net = self.settings.network
        if net == "hce":
            return "Handcrafted evaluation"
        if net == "champion" or not net:
            champ = self.registry.champion()
            return f"{champ['name']} (champion)"
        return Path(net).name

    def engine_options(self) -> dict:
        s = self.settings
        return {"Threads": s.threads, "Hash": s.hash_mb, "Move Overhead": s.move_overhead_ms,
                "EvalFile": self.eval_file_option(), "UseNNUE": s.use_nnue,
                "SyzygyPath": s.syzygy_path or "<empty>"}

    def engine(self, purpose: str = "analysis") -> EngineHandle:
        """Returns a running engine for ``purpose`` (analysis, play, ...), starting it if needed."""
        h = self._handles.get(purpose)
        if h is not None and h.alive():
            return h
        path = self.engine_path()
        if path is None:
            raise RuntimeError("The phragmosis engine was not found. Build it (see README) or set its path in "
                               "Engine Settings.")
        if h is not None:
            h.quit()
        h = EngineHandle(path, self.engine_options())
        h.start()
        self._handles[purpose] = h
        return h

    def restart_engines(self) -> None:
        for h in self._handles.values():
            h.quit()
        self._handles.clear()

    def classification_settings(self) -> ClassificationSettings:
        cs = ClassificationSettings.from_dict(self.settings.classification)
        try:
            cs.validate()
        except ValueError:
            log.warning("invalid classification settings; using defaults")
            cs = ClassificationSettings()
        return cs

    def save_settings(self) -> None:
        self.settings.save(self.db)
        self.restart_engines()
        self.settingsChanged.emit()

    def shutdown(self) -> None:
        self.restart_engines()
