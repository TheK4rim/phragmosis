"""Speed benchmarks: the engine's fixed-depth ``bench`` and a fixed-time UCI search test.

Every number here is measured on the machine it runs on; nothing is estimated.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional, Sequence

import chess
import chess.engine

from ..core.db import Database, utcnow

# Middlegame and endgame positions from the engine's bench set (engine/src/bench.cpp).
SPEED_POSITIONS = [
    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "rq3rk1/ppp2ppp/1bnpb3/3N2B1/3NP3/7P/PPPQ1PP1/2KR3R w - - 7 14",
    "r3r1k1/2p2ppp/p1p1bn2/8/1q2P3/2NPQN2/PPP3PP/R4RK1 b - - 2 15",
    "3r1rk1/p5pp/bpp1pp2/8/q1PP1P2/b3P3/P2NQRPP/1R2B1K1 b - - 6 22",
    "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/3N4 b - - 0 1",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
]

_RE = {
    "time_ms": re.compile(r"Total time \(ms\)\s*:\s*(\d+)"),
    "nodes": re.compile(r"Nodes searched\s*:\s*(\d+)"),
    "nps": re.compile(r"Nodes/second\s*:\s*(\d+)"),
}


class BenchError(RuntimeError):
    pass


@dataclass
class BenchResult:
    depth: int
    threads: int
    hash_mb: int
    eval_file: str
    nodes: int
    nps: int
    time_ms: int
    positions: int
    output: str = ""


def parse_bench_output(text: str) -> dict:
    out = {}
    for k, rx in _RE.items():
        m = rx.search(text)
        if m is None:
            raise BenchError(f"bench output has no '{k}' line")
        out[k] = int(m.group(1))
    out["positions"] = len(re.findall(r"^Position \d+/\d+", text, re.M))
    return out


def run_engine_bench(engine: Path | str, depth: int = 13, threads: int = 1, hash_mb: int = 16,
                     eval_file: str = "<hce>", stop: Optional[threading.Event] = None,
                     timeout: float = 3600.0) -> BenchResult:
    """Runs ``phragmosis bench depth threads hash`` with the given evaluation and parses the totals."""
    env = dict(os.environ)
    env["PHRAGMOSIS_EVALFILE"] = eval_file or "<hce>"
    proc = subprocess.Popen([str(engine), "bench", str(depth), str(threads), str(hash_mb)], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, env=env)
    t0 = time.monotonic()
    while True:
        try:
            text, _ = proc.communicate(timeout=0.1)
            break
        except subprocess.TimeoutExpired:
            reason = "stopped" if stop is not None and stop.is_set() else (
                "bench timed out" if time.monotonic() - t0 > timeout else None)
            if reason:
                proc.kill()
                proc.communicate()
                raise BenchError(reason)
    if proc.returncode != 0:
        raise BenchError(f"bench exited with code {proc.returncode}: {text[-400:]}")
    if "failed to load network" in text:
        raise BenchError(text.strip().splitlines()[0])
    vals = parse_bench_output(text)
    return BenchResult(depth, threads, hash_mb, eval_file, vals["nodes"], vals["nps"], vals["time_ms"],
                       vals["positions"], text)


@dataclass
class SpeedResult:
    name: str
    movetime: float
    positions: int
    nodes: int
    seconds: float
    nps: int
    mean_depth: float
    per_position: list[dict] = field(default_factory=list)


def uci_speed_test(name: str, command: Sequence[str], options: Optional[dict] = None, *, movetime: float = 1.0,
                   positions: Sequence[str] = SPEED_POSITIONS, stop: Optional[threading.Event] = None,
                   progress: Optional[Callable[[int, int], None]] = None) -> SpeedResult:
    """Searches each position for ``movetime`` seconds and reports what the engine itself says it searched.

    Node counts are as reported by each engine; engines count nodes differently, so
    nodes per second compare throughput, not strength.
    """
    eng = chess.engine.SimpleEngine.popen_uci(list(command), timeout=30)
    try:
        opts = {k: v for k, v in (options or {}).items() if k in eng.options}
        if opts:
            eng.configure(opts)
        rows, total_nodes, total_time = [], 0, 0.0
        for i, fen in enumerate(positions):
            if stop is not None and stop.is_set():
                break
            board = chess.Board(fen)
            t0 = time.perf_counter()
            info = eng.analyse(board, chess.engine.Limit(time=movetime), game=object())
            wall = time.perf_counter() - t0
            nodes = int(info.get("nodes") or 0)
            depth = int(info.get("depth") or 0)
            reported = info.get("time")
            secs = float(reported) if reported else wall
            rows.append({"fen": fen, "depth": depth, "seldepth": info.get("seldepth"), "nodes": nodes,
                         "seconds": round(secs, 3)})
            total_nodes += nodes
            total_time += secs
            if progress:
                progress(i + 1, len(positions))
    finally:
        try:
            eng.quit()
        except Exception:
            eng.close()
    n = len(rows)
    return SpeedResult(name, movetime, n, total_nodes, total_time, int(total_nodes / total_time) if total_time else 0,
                       sum(r["depth"] for r in rows) / n if n else 0.0, rows)


def save_benchmark(db: Database, kind: str, engine: str, network: Optional[str], *, threads: Optional[int] = None,
                   hash_mb: Optional[int] = None, depth: Optional[int] = None, nodes: Optional[int] = None,
                   nps: Optional[int] = None, time_ms: Optional[int] = None, details: Optional[dict] = None) -> int:
    cur = db.execute(
        "INSERT INTO benchmarks(ts, kind, engine, network, threads, hash_mb, depth, nodes, nps, time_ms, details_json) "
        "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (utcnow(), kind, engine, network, threads, hash_mb, depth, nodes, nps, time_ms,
         json.dumps(details) if details is not None else None))
    return int(cur.lastrowid)


def thread_counts(logical: int) -> list[int]:
    """1, 2, 4, ... up to the number of logical cores (always including it)."""
    out, t = [], 1
    while t < logical:
        out.append(t)
        t *= 2
    out.append(max(1, logical))
    return out
