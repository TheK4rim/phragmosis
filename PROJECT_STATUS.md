# Project status

State of 8 December 2026. Every number below was measured on the machine
described here, with the commands given; nothing is estimated or copied from
elsewhere. Where something has not been verified, this file says so.

**Measurement machine**: Linux container, Intel Xeon @ 2.30 GHz, 4 logical
cores, 16 GB RAM, **no GPU**. Engine built with GCC in Release mode with
`-march=native` (`PHRAGMOSIS_NATIVE=ON`).

## Overview

| Part | State | How it was verified |
| --- | --- | --- |
| Rules, move generation, FEN | done | perft: 28 reference cases on 21 positions, and a long suite of 6 deeper cases (593,631,134 nodes, 2.5 s); FEN round trips, check, pin, castling, en passant, repetition, 50-move and insufficient-material tests |
| SAN / PGN | done | unit tests; SAN of every move of 80 random games and PGN read-back compared with python-chess |
| Search (PVS, aspiration, LMR, NMP, …), TT, time management, Lazy SMP | done | engine tests, bench signature, sanitizers, matches |
| Handcrafted evaluation | done | engine tests (colour symmetry, the traced terms add up to the evaluation), bench |
| NNUE inference, quantisation | done | tests: incremental updates equal a full refresh, quantised tracks float, colour symmetry, damaged files rejected, handcrafted and network evaluation never mixed; a trained network that plays (below) |
| Self-play data, C++ and PyTorch trainers | done | real run below; the two trainers agree on loss and first update (tests) |
| Session orchestration, registry, SPRT validation, rollback | done | real run below; promotion is never automatic (tests) |
| Syzygy tablebases (Fathom) | done | tests with 16 downloaded 3–4-piece tables |
| Desktop application (11 pages) | done | offscreen GUI tests; TRAIN starts only after the confirmation dialog |
| Game analysis, classifications, explanations | done | tests; live run on an imported game (below) |
| Chess.com import (Published-Data API) | done | tests with recorded responses; live import below |
| Openings (CC0 data), tournaments, benchmarks | done | tests |
| Windows and macOS (engine) | done | GitHub Actions: the engine builds and its tests pass on Windows (MSVC) and macOS (the bench signature is checked on Linux only); the desktop application itself was only run on Linux |
| GPU training (CUDA / ROCm) | written, not run | no GPU here; the PyTorch trainer was run on the CPU only |

## Engine

* **Bench signature**: `phragmosis bench 13 1 16` searches **2,653,797**
  nodes (handcrafted evaluation, one thread). CI checks this number.
* **Speed** (`bench 13 1 16`, three runs each on the otherwise idle
  machine): handcrafted evaluation 1.96–2.16 million nodes/s; the run-2
  network 2.31–2.46 million nodes/s (its node count is 2,372,521).
* **Tests**: 42 engine test cases pass (`ctest`; the long perft suite is a
  separate, slower case that also passes); AddressSanitizer +
  UndefinedBehaviorSanitizer: clean; ThreadSanitizer: clean with
  `engine/tests/tsan.supp`, which suppresses only the intended races of the
  lockless transposition table (entries are checked by key when read).
* **Python tests**: 84 tests pass (`pytest tests`, offscreen, with the
  engine and the Syzygy test tables); `pyflakes` is clean.
* **Continuous integration** (first run on GitHub, 8 December 2026): all 8 jobs
  pass: engine build and tests on Linux (GCC, Clang, with the bench signature),
  macOS and Windows (MSVC), the long perft suite, ASan + UBSan, TSan, and the Python, GUI and
  integration tests. The engine also cross-compiles with MinGW-w64 (`-Werror`).

## Training: generation 0

### Data

Two self-play runs with the handcrafted evaluation at 5,000 nodes per move
(`phragmosis datagen … nodes=5000 eval=hce threads=3`, seeds 1001 and 1002).
Both runs were stopped before their time limit (the second when the machine
was restarted); only complete records are used.

| | games | positions |
| --- | --- | --- |
| seed 1001 | 17,796 | 1,400,129 |
| seed 1002 | 16,630 | 1,300,185 |
| **total** | **34,426** | **2,700,314** |

Results per position: White won 34.5 %, draw 31.1 %, Black won 34.3 %. All
2,700,314 records passed a validity check (piece counts, result and
side-to-move codes, score range).

**Score scale**: `scripts/fit_win_scale.py data/gen0` → **171.9 cp** per
logit on 2,694,143 positions (|score| ≤ 2000), cross-entropy 0.45905
(0.50522 at the conventional 400 cp). Training uses this fitted scale.

### Choice of settings

Validation loss of the C++ trainer on the same 5 % held-out games (137,495
positions), seed 1, λ = 0.5, learning rate 0.001 with cosine decay. The
selection rule was fixed before the runs: lowest best validation loss; a
256-neuron network must beat the best 128-neuron one by more than 0.5 %,
since it is slower to evaluate.

| hidden | batch | epochs | best val loss | at epoch | final val loss | final train loss | seconds |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 128 | 16384 | 30 | 0.031650 | 9 | 0.032386 | 0.022398 | 63 |
| 128 | 16384 | 10 | 0.031495 | 10 | 0.031495 | 0.027330 | 19 |
| **128** | **16384** | **15** | **0.031341** | **12** | 0.031363 | 0.025429 | 29 |
| 128 | 4096 | 10 | 0.031682 | 6 | 0.031706 | 0.023499 | 25 |
| 256 | 16384 | 10 | 0.031227 | 8 | 0.031245 | 0.025638 | 34 |
| 256 | 16384 | 15 | 0.031351 | 10 | 0.031471 | 0.023868 | 52 |

The 256-neuron network was 0.36 % better, below the margin, so the session
used 128 neurons, batch 16384 and 15 epochs. With 2.7 million positions the
network overfits after about 10 epochs (the 30-epoch run): more data, not a
larger network, is the next step.

### Session (run 2)

```bash
PHRAGMOSIS_HOME=data/home python -m phragmosis.training run --yes --profile performance \
  --games 0 --extra-data data/gen0 --hidden 128 --epochs 15 --batch 16384 \
  --tc-base 4 --tc-inc 0.04 --max-validation-games 2000 --seed 1 --engine build/phragmosis
```

* Run 1 failed at once: the relative `--extra-data` path was not found by
  the trainer, which runs in the run folder. Fixed (paths are resolved where
  they are given) and covered by a test; run 2 is the same command.
* Training: 2,562,819 training and 137,495 validation positions; best
  validation loss **0.031339** at epoch 12 (always predicting 0.5: 0.113018);
  about 2 seconds per epoch on 3 threads.
* The quantised candidate (197,480 bytes) loaded, played legal moves and was
  registered as candidate #2.

### Validation against the champion

SPRT on the pentanomial model (H0: +0 Elo, H1: +10 Elo, α = β = 0.05):
candidate #2 (the network) against champion #1 (the handcrafted
evaluation), the same engine binary, one thread and 16 MB hash each, 4 s +
0.04 s per move, openings from `phragmosis/tournament/data/openings.epd`
played with both colours, three games at a time.

| games | network won | draws | network lost | Elo (95 % CI) | LLR | outcome |
| --- | --- | --- | --- | --- | --- | --- |
| 344 | 174 | 72 | 98 | **+78.0** (+46.5 to +110.9) | 2.95 | **H1 accepted** |

* Game pairs by the network's points (0, ½, 1, 1½, 2): 13, 19, 59, 41, 40.
* 22 minutes. The PGN (`validation.pgn` in the run folder) holds 345 games:
  the first game of a pair that was cut short when the test stopped is
  recorded but not counted. Endings: 270 resignation adjudications (both
  engines at ≥ 10 pawns for 4 moves), 11 draw adjudications, 57 threefold
  repetitions, 3 checkmates, 2 insufficient material, 1 stalemate, 1
  fifty-move rule.
* The registry lists the network as **approved**; the champion is still the
  handcrafted evaluation, because promotion is the user's decision
  (*Training* page or `python -m phragmosis.training promote 2`).
* The network is in the repository as
  [`networks/gen0-run2.pnn`](networks/README.md). It is not loaded
  automatically; it can be chosen in *Engine Settings* (*Network file…*) or
  with the engine's `EvalFile` option.

This shows that the network beats phragmosis' handcrafted evaluation at this
fast time control on this machine. Longer time controls, other hardware and
other opponents have not been tested.

## Chess.com import and analysis (live)

With `api.chess.com` allowed in this environment, the importer fetched the
last three monthly archives of the public example account used in Chess.com's
API documentation:

* 39 standard games imported with 4 requests (archive list and three
  months) in 4.4 s, at most one request per second; 2 variant games skipped.
* A second import made 2 requests: the finished months came from the cache
  without a request; the archive list and the current month were requested
  with `If-None-Match` / `If-Modified-Since`.
* 35 of the 39 games carry Chess.com's own accuracy figures; they are stored
  and shown separately from phragmosis' accuracy.
* One 43-ply game was analysed at depth 12 (MultiPV 2) in about 2 seconds:
  phragmosis accuracy 82.8 / 67.4 (Chess.com's own: 87.33 / 72.26; the two
  are different measures). Each mistake and blunder came with the engine's
  better line and its expected reply; one blunder also got a *proven*
  material explanation, checked at the end of the engine line.

## Not done or not verified

* No playing strength against other engines or a rating is claimed: none
  has been measured.
* GPU training (no GPU was available) and the desktop application on
  Windows and macOS (CI runs the engine there, the GUI tests run on Linux).
* Only generation 0 exists; the network was trained on 2.7 million
  positions scored by the handcrafted evaluation at 5,000 nodes.

## Reproducing

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j
./build/phragmosis bench 13 1 16           # 2653797 nodes
python -m pip install -e ".[dev]"
python scripts/fetch_syzygy_test_tables.py tests/syzygy
PHRAGMOSIS_ENGINE=build/phragmosis PHRAGMOSIS_SYZYGY_TEST=tests/syzygy QT_QPA_PLATFORM=offscreen pytest tests
./build/phragmosis datagen games=1000000 threads=3 nodes=5000 eval=hce seed=1001 maxtime=5400 out=data/gen0/hce_n5000_s1001.bin
```

then the session command above. Self-play is multi-threaded, so the games
(and everything after them) differ from run to run; the procedure, not the
exact numbers, is reproducible.
