"""Application settings, stored as JSON in the database's settings table."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields

from .db import Database

KEY = "app_settings"


@dataclass
class AppSettings:
    engine_path: str = ""  # empty: auto-detect
    threads: int = 1
    hash_mb: int = 128
    move_overhead_ms: int = 30
    network: str = "champion"  # "champion", "hce" or a network file path
    use_nnue: bool = True
    syzygy_path: str = ""
    analysis_multipv: int = 3  # live analysis
    game_analysis_depth: int = 14
    game_analysis_movetime: float = 0.0  # seconds per position; 0 = use depth
    game_analysis_multipv: int = 2
    theme: str = "dark"
    chesscom_username: str = ""
    chesscom_months: int = 3
    classification: dict = field(default_factory=dict)  # ClassificationSettings overrides
    external_engines: list = field(default_factory=list)  # [{"name": ..., "path": ...}]
    show_coordinates: bool = True
    show_legal_moves: bool = True

    @classmethod
    def load(cls, db: Database) -> "AppSettings":
        data = db.get_setting(KEY, {})
        if not isinstance(data, dict):
            data = {}
        names = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    def save(self, db: Database) -> None:
        db.set_setting(KEY, asdict(self))
