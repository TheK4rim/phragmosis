"""Model registry: champion, candidates, validation results, promotion and rollback.

Rules enforced here:
* Networks are stored content-addressed (SHA-256) and never modified.
* A trained network enters as a "candidate". Validation against the current
  champion moves it to "approved" (SPRT accepted H1), "rejected" (H0) or
  "inconclusive". Nothing in this module or the training pipeline ever makes
  a candidate the champion automatically.
* Promotion is an explicit user action and requires an approved candidate
  unless the caller explicitly overrides (the GUI asks for confirmation).
* Rollback restores the previous champion; the full event history is kept.
"""
from __future__ import annotations

import hashlib
import json
import shutil
import sqlite3
import struct
from pathlib import Path
from typing import Optional

from ..core import paths
from ..core.db import Database, utcnow

HCE_NAME = "Handcrafted evaluation"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_pnn_header(path: Path) -> dict:
    """Validates the header of a quantised network and returns its fields."""
    with open(path, "rb") as f:
        head = f.read(4 + 24 + 64)
    if len(head) < 92 or head[:4] != b"PHRN":
        raise ValueError(f"{path} is not a phragmosis network")
    version, inputs, hidden, qa, qb, scale = struct.unpack("<6I", head[4:28])
    name = head[28:92].split(b"\0", 1)[0].decode("utf-8", "replace")
    return {"version": version, "inputs": inputs, "hidden": hidden, "qa": qa, "qb": qb, "scale": scale, "name": name}


class RegistryError(RuntimeError):
    pass


class ModelRegistry:
    def __init__(self, db: Database, store: Optional[Path] = None):
        self.db = db
        self.store = Path(store) if store else paths.networks_store()
        self.store.mkdir(parents=True, exist_ok=True)
        self._ensure_hce()

    # ------------------------------------------------------------ queries
    def _ensure_hce(self) -> None:
        if self.db.query_one("SELECT id FROM networks WHERE path IS NULL") is None:
            status = "archived" if self.db.query_one("SELECT id FROM networks WHERE status='champion'") else "champion"
            with self.db.tx() as c:
                cur = c.execute(
                    "INSERT INTO networks(name, path, created_at, status, notes) VALUES (?, NULL, ?, ?, ?)",
                    (HCE_NAME, utcnow(), status, "built-in handcrafted evaluation (no network)"),
                )
                c.execute(
                    "INSERT INTO network_events(network_id, ts, event, details_json) VALUES (?, ?, 'registered', '{}')",
                    (cur.lastrowid, utcnow()),
                )

    def get(self, network_id: int) -> sqlite3.Row:
        row = self.db.query_one("SELECT * FROM networks WHERE id = ?", (network_id,))
        if row is None:
            raise RegistryError(f"unknown network id {network_id}")
        return row

    def champion(self) -> sqlite3.Row:
        row = self.db.query_one("SELECT * FROM networks WHERE status = 'champion'")
        if row is None:  # cannot normally happen; fall back to the handcrafted evaluation
            hce = self.db.query_one("SELECT * FROM networks WHERE path IS NULL")
            self._set_status(hce["id"], "champion", "repair", {})
            return self.get(hce["id"])
        return row

    def list(self) -> list[sqlite3.Row]:
        return self.db.query("SELECT * FROM networks ORDER BY id DESC")

    def events(self, network_id: Optional[int] = None) -> list[sqlite3.Row]:
        if network_id is None:
            return self.db.query("SELECT * FROM network_events ORDER BY id DESC")
        return self.db.query("SELECT * FROM network_events WHERE network_id = ? ORDER BY id DESC", (network_id,))

    def float_network(self, network_id: int) -> Optional[Path]:
        """The float (.pfw) weights stored next to a network, used for fine-tuning."""
        row = self.get(network_id)
        if not row["path"]:
            return None
        pfw = Path(row["path"]).with_suffix(".pfw")
        return pfw if pfw.exists() else None

    def verify(self, network_id: int) -> bool:
        row = self.get(network_id)
        if row["path"] is None:
            return True
        p = Path(row["path"])
        return p.exists() and sha256_file(p) == row["sha256"]

    # ------------------------------------------------------------ changes
    def _event(self, c: sqlite3.Connection, network_id: int, event: str, details: dict) -> None:
        c.execute(
            "INSERT INTO network_events(network_id, ts, event, details_json) VALUES (?, ?, ?, ?)",
            (network_id, utcnow(), event, json.dumps(details)),
        )

    def _set_status(self, network_id: int, status: str, event: str, details: dict) -> None:
        with self.db.tx() as c:
            c.execute("UPDATE networks SET status = ? WHERE id = ?", (status, network_id))
            self._event(c, network_id, event, details)

    def register(
        self,
        pnn: Path,
        name: str,
        *,
        pfw: Optional[Path] = None,
        parent_id: Optional[int] = None,
        run_id: Optional[int] = None,
        train_positions: Optional[int] = None,
        val_loss: Optional[float] = None,
        notes: str = "",
    ) -> int:
        header = read_pnn_header(pnn)
        digest = sha256_file(pnn)
        existing = self.db.query_one("SELECT id FROM networks WHERE sha256 = ?", (digest,))
        if existing:
            return int(existing["id"])
        target = self.store / f"{digest[:20]}.pnn"
        if not target.exists():
            shutil.copy2(pnn, target)
        if pfw is not None and Path(pfw).exists():
            shutil.copy2(pfw, target.with_suffix(".pfw"))
        with self.db.tx() as c:
            cur = c.execute(
                "INSERT INTO networks(name, path, sha256, hidden, created_at, parent_id, status, run_id, "
                "train_positions, val_loss, notes) VALUES (?, ?, ?, ?, ?, ?, 'candidate', ?, ?, ?, ?)",
                (name, str(target), digest, header["hidden"], utcnow(), parent_id, run_id, train_positions, val_loss, notes),
            )
            nid = int(cur.lastrowid)
            self._event(c, nid, "registered", {"source": str(pnn), "hidden": header["hidden"], "run_id": run_id})
        return nid

    def record_validation_outcome(self, network_id: int, outcome: str, details: dict) -> None:
        """outcome: 'H1' (approved), 'H0' (rejected), 'inconclusive'."""
        status = {"H1": "approved", "H0": "rejected"}.get(outcome, "inconclusive")
        row = self.get(network_id)
        if row["status"] == "champion":
            raise RegistryError("the champion is not re-validated through this call")
        self._set_status(network_id, status, "validated", {"outcome": outcome, **details})

    def promote(self, network_id: int, *, user_confirmed: bool, override_validation: bool = False) -> None:
        """Makes a network the champion. Must be called from an explicit user action."""
        if not user_confirmed:
            raise RegistryError("promotion requires explicit user confirmation")
        row = self.get(network_id)
        if row["status"] == "champion":
            return
        if row["status"] != "approved" and not override_validation:
            raise RegistryError(
                f"network {network_id} has status '{row['status']}': only candidates that passed validation "
                "against the champion can be promoted (or confirm an explicit override)"
            )
        if row["path"] is not None and not self.verify(network_id):
            raise RegistryError("the network file is missing or does not match its checksum")
        old = self.champion()
        with self.db.tx() as c:
            c.execute("UPDATE networks SET status = 'archived' WHERE id = ?", (old["id"],))
            self._event(c, old["id"], "demoted", {"replaced_by": network_id})
            c.execute("UPDATE networks SET status = 'champion' WHERE id = ?", (network_id,))
            self._event(c, network_id, "promoted", {"previous_champion": old["id"], "override": override_validation})

    def rollback(self, *, user_confirmed: bool) -> int:
        """Restores the champion that the current champion replaced. Returns its id."""
        if not user_confirmed:
            raise RegistryError("rollback requires explicit user confirmation")
        cur = self.champion()
        ev = self.db.query_one(
            "SELECT details_json FROM network_events WHERE network_id = ? AND event = 'promoted' ORDER BY id DESC LIMIT 1",
            (cur["id"],),
        )
        if ev is None:
            raise RegistryError("there is no previous champion to roll back to")
        prev = json.loads(ev["details_json"]).get("previous_champion")
        if prev is None or (self.get(prev)["path"] is not None and not self.verify(prev)):
            raise RegistryError("the previous champion is no longer available")
        with self.db.tx() as c:
            c.execute("UPDATE networks SET status = 'archived' WHERE id = ?", (cur["id"],))
            self._event(c, cur["id"], "rolled_back", {"restored": prev})
            c.execute("UPDATE networks SET status = 'champion' WHERE id = ?", (prev,))
            self._event(c, prev, "restored", {"rolled_back_from": cur["id"]})
        return int(prev)

    def eval_file_option(self, network_id: Optional[int] = None) -> str:
        """The value for the engine's EvalFile option."""
        row = self.get(network_id) if network_id is not None else self.champion()
        return row["path"] if row["path"] else "<hce>"
