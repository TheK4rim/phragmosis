"""Fit the expected-score scale used by the game analysis (docs/ANALYSIS.md).

    python scripts/fit_win_scale.py data/gen0 [more files or folders]

The analysis turns an engine evaluation into an expected score with
E(cp) = 1 / (1 + exp(-cp / scale)). This script finds the scale that best
predicts the game results of self-play records (engine/src/dataformat.h):
it minimises the cross-entropy between E(score) and the result (1, 0.5 or 0
from White's view), i.e. the scale with the highest likelihood. Positions
whose score is beyond --max-cp are left out (they carry almost no
information about the scale). Adjudicated games count with their
adjudicated result.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from phragmosis.training.data import count_records, data_files, fit_wdl_scale, open_records  # noqa: E402


def loss(scale: float, cp: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(1.0 / (1.0 + np.exp(-cp / scale)), 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data", nargs="+", help="record files or folders")
    ap.add_argument("--max-cp", type=int, default=2000, help="leave out positions scored beyond this (default 2000)")
    args = ap.parse_args(argv)

    files = data_files(args.data)
    if not files:
        print("no record files found")
        return 1
    total = count_records(files)
    scale, used = fit_wdl_scale(files, max_cp=args.max_cp, max_positions=total)
    cps, ys = [], []
    for f in files:
        r = open_records(f)
        ok = (r["result"] <= 2) & (r["stm"] <= 1) & (np.abs(r["score"].astype(np.int32)) <= args.max_cp)
        cps.append(r["score"][ok].astype(np.float64))
        ys.append(r["result"][ok].astype(np.float64) / 2.0)
    cp, y = np.concatenate(cps), np.concatenate(ys)
    print(f"files: {len(files)}  records: {total:,}")
    print(f"positions used (|score| <= {args.max_cp}): {used:,}")
    print(f"white score in these positions: {y.mean():.4f}")
    print(f"fitted scale: {scale:.1f} cp  (cross-entropy {loss(scale, cp, y):.5f}; "
          f"at 175: {loss(175.0, cp, y):.5f}; at 400: {loss(400.0, cp, y):.5f})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
