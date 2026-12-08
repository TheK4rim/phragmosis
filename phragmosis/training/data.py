"""Reader for phragmosis training records (see engine/src/dataformat.h).

One position is a 32-byte little-endian record:
occupancy (u64), 16 bytes of 4-bit piece codes, score (i16, centipawns,
white's view), result (u8: 0 black win, 1 draw, 2 white win), side to move
(u8: 0 white, 1 black) and game id (u32).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np

RECORD_DTYPE = np.dtype(
    [
        ("occ", "<u8"),
        ("pieces", "u1", (16,)),
        ("score", "<i2"),
        ("result", "u1"),
        ("stm", "u1"),
        ("game", "<u4"),
    ]
)
assert RECORD_DTYPE.itemsize == 32

# piece code = colour * 6 + type, types: pawn knight bishop rook queen king
PIECE_SYMBOLS = "PNBRQKpnbrqk"


def data_files(paths: Iterable[os.PathLike | str]) -> list[Path]:
    files: list[Path] = []
    for p in map(Path, paths):
        if p.is_dir():
            files.extend(sorted(p.glob("*.bin")))
        elif p.is_file():
            files.append(p)
    return files


def open_records(path: os.PathLike | str) -> np.ndarray:
    """Memory-maps a record file; a trailing partial record is ignored."""
    size = Path(path).stat().st_size
    n = size // RECORD_DTYPE.itemsize
    if n == 0:
        return np.zeros(0, dtype=RECORD_DTYPE)
    return np.memmap(path, dtype=RECORD_DTYPE, mode="r", shape=(n,))


def count_records(paths: Iterable[os.PathLike | str]) -> int:
    return sum(f.stat().st_size // RECORD_DTYPE.itemsize for f in data_files(paths))


def positions_for_budget(budget_mb: int) -> int:
    """How many positions the trainers may load within a memory budget.

    Mirrors the trainers' own check: a 32-byte record plus a 4-byte index per
    position, and 64 MB for everything else."""
    return max(0, (int(budget_mb) - 64) * (1 << 20) // (RECORD_DTYPE.itemsize + 4))


def fit_wdl_scale(paths: Iterable[os.PathLike | str], max_cp: int = 2000,
                  max_positions: int = 4_000_000) -> tuple[float, int]:
    """The scale s at which sigmoid(score / s) best predicts the game results.

    Minimises the cross-entropy between sigmoid(score / s) and the result (1,
    0.5 or 0 from White's view) over the records' positions with
    |score| <= max_cp; at most max_positions positions, evenly spread over
    the files, are used. Returns (scale, positions used)."""
    files = data_files(paths)
    total = sum(f.stat().st_size // RECORD_DTYPE.itemsize for f in files)
    step = max(1, -(-total // max(1, max_positions)))  # ceil(total / max_positions)
    cps, ys = [], []
    for f in files:
        r = open_records(f)[::step]
        ok = (r["result"] <= 2) & (r["stm"] <= 1) & (np.abs(r["score"].astype(np.int32)) <= max_cp)
        cps.append(r["score"][ok].astype(np.float64))
        ys.append(r["result"][ok].astype(np.float64) / 2.0)
    cp = np.concatenate(cps) if cps else np.zeros(0)
    y = np.concatenate(ys) if ys else np.zeros(0)
    if len(cp) == 0:
        raise ValueError("no usable positions to fit the scale")

    def loss(scale: float) -> float:
        p = np.clip(1.0 / (1.0 + np.exp(-cp / scale)), 1e-9, 1 - 1e-9)
        return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

    a, b = 50.0, 1000.0  # golden-section search; the loss is unimodal in the scale
    g = (5 ** 0.5 - 1) / 2
    c, d = b - g * (b - a), a + g * (b - a)
    fc, fd = loss(c), loss(d)
    while b - a > 0.05:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - g * (b - a)
            fc = loss(c)
        else:
            a, c, fc = c, d, fd
            d = a + g * (b - a)
            fd = loss(d)
    return (a + b) / 2, len(cp)


def newest_first(paths: Iterable[os.PathLike | str]) -> list[Path]:
    """Record files ordered newest first, so that a position limit keeps the most recent data."""
    return sorted(data_files(paths), key=lambda f: (f.stat().st_mtime, f.name), reverse=True)


def decode_pieces(rec: np.void) -> list[tuple[int, int]]:
    """Returns (square, piece_code) pairs of a record."""
    occ = int(rec["occ"])
    nib = rec["pieces"]
    out = []
    i = 0
    while occ:
        sq = (occ & -occ).bit_length() - 1
        occ &= occ - 1
        byte = int(nib[i // 2])
        code = (byte >> 4) if i % 2 else (byte & 0xF)
        out.append((sq, code))
        i += 1
    return out


def record_to_fen(rec: np.void) -> str:
    """Board placement and side to move (castling/en passant are not stored)."""
    board = [[""] * 8 for _ in range(8)]
    for sq, code in decode_pieces(rec):
        board[sq // 8][sq % 8] = PIECE_SYMBOLS[code]
    rows = []
    for rank in range(7, -1, -1):
        row, empty = "", 0
        for file in range(8):
            c = board[rank][file]
            if c:
                if empty:
                    row += str(empty)
                    empty = 0
                row += c
            else:
                empty += 1
        if empty:
            row += str(empty)
        rows.append(row)
    return "/".join(rows) + (" w" if int(rec["stm"]) == 0 else " b") + " - - 0 1"


def features(rec: np.void) -> tuple[list[int], list[int]]:
    """NNUE feature indices (side to move, opponent), identical to nnue.h."""
    stm = int(rec["stm"])
    us, them = [], []
    for sq, code in decode_pieces(rec):
        colour, ptype = divmod(code, 6)
        for persp, dst in ((stm, us), (1 - stm, them)):
            side = 0 if colour == persp else 1
            s = sq if persp == 0 else sq ^ 56
            dst.append(side * 384 + ptype * 64 + s)
    return us, them


def iter_records(paths: Iterable[os.PathLike | str]) -> Iterator[np.void]:
    for f in data_files(paths):
        yield from open_records(f)
