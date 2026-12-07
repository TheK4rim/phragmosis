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
