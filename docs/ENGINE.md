# The phragmosis engine

`engine/` holds a UCI chess engine written in C++20 (about 7,200 lines plus
Fathom for Syzygy probing). It has no dependencies beyond the standard library
and threads.

## Board and rules (`types.h`, `bitboard.*`, `position.*`, `movegen.*`)

* **Bitboards**: one 64-bit board per piece type and colour, a1 = bit 0.
  Sliding attacks use magic bitboards, with the magics searched at startup
  from a fixed seed (deterministic).
* **Moves**: 16 bits (to 0-5, from 6-11, promotion piece 12-13, type 14-15:
  normal, promotion, en passant, castling).
* **Zobrist hashing**: incremental keys for the position, the pawn structure
  and the material configuration.
* **Make/unmake** keep a `StateInfo` stack (captured piece, castling rights,
  en-passant square, rule-50 counter, checkers, pinned pieces, repetition
  distance).
* **Legal move generation** generates pseudo-legal moves by type (captures,
  quiets, evasions) and filters them with pin and check information. Perft
  agrees with the published node counts of the standard test positions
  (`engine/tests/test_movegen.cpp`): the quick suite goes to depth 5 from the
  initial position, the long suite (run in CI) to depth 6 and depth 5 of the
  well-known "Kiwipete" and promotion-heavy positions.
* **Draw rules**: fifty-move rule (checkmate on the hundredth half-move takes
  precedence), threefold repetition (inside the search a single repetition of
  a position after the root counts as a draw), and insufficient material
  (recognised by the evaluation, which scores such positions as exact draws).
* **FEN** in and out. The en-passant square is recorded only when an
  en-passant capture is possible, so equal positions get equal keys.
* **SAN and PGN** (`notation.*`): SAN output with minimal disambiguation and
  check/mate suffixes; a tolerant SAN parser (`0-0`, promotions without `=`,
  over-specified origins, annotation suffixes); a PGN reader for tag pairs
  with escapes, move numbers, `{}` and `;` comments, nested variations, NAGs,
  `%` escape lines, FEN start positions and results, which stops a game's main
  line at the first illegal move with a precise error; and an export-format
  PGN writer. Checked against python-chess on random games
  (`tests/test_notation.py`).

## Search (`search.*`, `movepick.*`, `history.h`, `tt.*`)

Iterative deepening with aspiration windows around the previous score, a
principal-variation search (PVS) with a fail-soft alpha-beta and a
quiescence search, per root move statistics, MultiPV and searchmoves.

Pruning and reductions:

* transposition-table cutoffs (non-PV nodes),
* mate-distance pruning,
* razoring, reverse futility pruning, null-move pruning with verification at
  high depth, ProbCut, internal iterative reductions,
* late-move pruning (move-count based), futility pruning of quiet moves, SEE
  pruning of captures and quiets, continuation-history pruning,
* late-move reductions adjusted by history, PV/cut-node status, TT
  information and the number of fail-highs of the child.

Extensions: singular extension (with double extension and multi-cut), and a
check extension at higher depth.

Move ordering is staged: TT move, good captures (MVV plus capture history,
filtered by SEE), killer moves and countermove, quiet moves by butterfly
history and continuation history (the moves 1, 2 and 4 plies back; updates
also reach 3 and 6 plies back), bad captures.
Check evasions and the quiescence search have their own stages.

A pawn-structure **correction history** learns how far the static evaluation
is off for a pawn structure and corrects it.

**Transposition table**: 10-byte entries, three per 32-byte cluster; key,
move, value, static evaluation, depth, bound, PV flag and an age
(generation) used for replacement. It is shared by all threads without locks;
entries are verified against the position key and moves from the table are
checked for pseudo-legality before use, so a torn entry costs at most a
wasted probe. (ThreadSanitizer reports these races; they are suppressed in
`engine/tests/tsan.supp`, and every other race fails CI.)

**Lazy SMP**: all threads search the same root position and share the table.
The move played is chosen by a vote weighted by each thread's score and
completed depth.

**Time management**: an optimum and a maximum time per move are derived from
the clock, the increment, moves-to-go and the game phase. After each
iteration the time used is scaled by how much the score fell, how stable the
best move has been and how often it changed across all threads. `Move
Overhead` reserves time for communication.

**Skill Level** (0-20) weakens play by choosing among the best MultiPV moves
with a level-dependent random error. Level 20 is full strength.

**Pondering** is supported (`go ponder`, `ponderhit`).

## Evaluation

### Handcrafted evaluation (`eval.*`)

A tapered (midgame/endgame) evaluation with phase interpolation. Terms:

* material and piece-square tables;
* pawn structure: doubled, isolated, backward and weak unopposed pawns,
  connected pawns and phalanxes;
* minor pieces: outposts and reachable outposts, minor piece behind a pawn,
  distance to the own king, bishop pair, bishop pawns on the bishop's colour,
  bishops on long diagonals;
* rooks on open and semi-open files and on the seventh rank;
* mobility;
* king safety: weighted attackers on the king zone, weak squares around the
  king, safe checks by each piece type, pawn shelter and pawn storm;
* threats: pieces attacked by minors, rooks and the king, hanging pieces,
  attacks by safe pawns and by pawn pushes;
* passed pawns: rank, distance of both kings to the stopping square, whether
  the path to promotion is free and defended, unstoppable passers in pawn
  endings (rule of the square);
* space;
* mop-up: in won endgames without pawns, drives the losing king to the edge
  and the winning king towards it.

An endgame scale factor reduces drawish material: no pawns and too small a
material edge, KNN v K, opposite-coloured bishops.

`eval` (text) and `eval json` print every term for both sides; the
application uses this breakdown for its positional explanations.

### NNUE (`nnue.*`, `accumulator.h`)

```
768 inputs  (2 colours relative to the side x 6 piece types x 64 squares)
  -> H hidden neurons per perspective (shared weights, H a multiple of 32)
  -> SCReLU (clamp to [0, 1], then square)
  -> concatenated [side to move, other side] -> 1 output
```

Quantisation: feature transformer x 255, output weights x 64. Accumulators
are updated incrementally from the nearest computed ancestor position (pieces
added, removed or moved) and recomputed from scratch when there is none
within 64 plies.

**No double counting.** When a network is loaded and enabled, the search uses
the network output only. The handcrafted terms are not added to it and are
not blended with it. The handcrafted evaluation runs only when no network is
loaded (or `UseNNUE` is false), to bootstrap training data, and for the
human-readable term breakdown.

Network files (`.pnn`, quantised; `.pfw` is the float format the trainers
write) start with a magic number, the format version, the input and hidden
sizes, the quantisation constants and a name; truncated or corrupted files
are rejected when loaded. `EvalFile` selects a network: `<auto>` looks for
`networks/default.pnn` next to the executable or in its parent folders (and
honours the `PHRAGMOSIS_EVALFILE` environment variable), `<hce>` forces the
handcrafted evaluation. The application passes the champion network from its
model registry.

## Syzygy tablebases (`syzygy.*`, `third_party/fathom`)

With `SyzygyPath` set (folders separated by `:`, or `;` on Windows), the
engine:

* **ranks the root moves** with the DTZ tables (WDL tables when DTZ files are
  missing) and searches only the moves that keep the best tablebase result,
  so a won position is never thrown away by a search error;
* **probes WDL inside the search** right after captures and pawn moves (when
  the 50-move counter was reset and no castling rights remain), up to
  `SyzygyProbeLimit` pieces and from `SyzygyProbeDepth` plies of remaining
  depth;
* honours the fifty-move rule (`Syzygy50MoveRule`): a win that the rule turns
  into a draw ("cursed win") is scored as a draw;
* reports tablebase results as `cp ±(20000 − plies)` and counts `tbhits`.

Fathom (MIT, Jon Dart and contributors, based on Ronald de Man's probing
code) is vendored unmodified in `engine/third_party/fathom` and compiled as
C++.

## UCI

Options: `Threads`, `Hash` (MB), `Clear Hash`, `MultiPV`, `Skill Level`,
`Move Overhead`, `Ponder`, `EvalFile`, `UseNNUE`, `SyzygyPath`,
`SyzygyProbeLimit`, `SyzygyProbeDepth`, `Syzygy50MoveRule`.

Extra commands (also as command-line arguments, e.g.
`phragmosis bench 13 1 16`):

| Command | Purpose |
| --- | --- |
| `bench [depth threads hash]` | fixed-depth search of 41 positions; prints total nodes and speed |
| `perft <depth>` | move-generation node count, divided by root move |
| `d` | show the board, FEN and key |
| `eval [json]` | handcrafted evaluation breakdown (and the network output if loaded) |
| `legal [san]` | list the legal moves, in UCI or SAN notation |
| `san <moves>` | SAN of UCI moves played from the current position |
| `pgn <file>` | read a PGN file and report its games, plies and errors |
| `pgn <n> <file>` | set the position to the end of game *n* of a PGN file |
| `sysinfo` | compiler, CPU features, threads, evaluation in use |
| `wait` | block until the running search has finished (for scripts) |
| `datagen key=value ...` | self-play training data ([TRAINING.md](TRAINING.md)) |
| `train key=value ...` | CPU network trainer ([TRAINING.md](TRAINING.md)) |
| `quantize in.pfw out.pnn [name]` | float network to engine network |

## Bench signature

`phragmosis bench 13 1 16` (depth 13, one thread, 16 MB hash, handcrafted
evaluation) is deterministic. The total node count is the search's
*signature*: any change that alters the search or the evaluation changes it.
CI checks it on Linux with GCC and Clang; the current value is in
[PROJECT_STATUS.md](../PROJECT_STATUS.md). A commit that changes the
signature on purpose updates `BENCH_SIGNATURE` in `.github/workflows/ci.yml`.

## Testing

* `phragmosis_tests` (ctest `engine_unit_tests`, 42 cases plus the long perft suite): perft, FEN round
  trips, incremental state versus recomputation, castling, en passant,
  promotions, pins, checkmate and stalemate, repetition and fifty-move rule,
  insufficient material, SEE, `gives_check`, `pseudo_legal`; SAN output,
  parsing and round trips, PGN reading (comments, variations, several games,
  errors) and writing; colour symmetry
  of both evaluations; NNUE incremental updates versus a full refresh,
  quantised versus float network, rejected corrupt files, no mixing of the
  two evaluations; search: mate distances checked by brute force, stalemate
  avoidance, draw rules with game history, determinism, multi-threading,
  MultiPV, searchmoves, node, time and clock limits, skill levels.
* `engine_uci_smoke`: drives the binary through a UCI session.
* `engine_perft_long` (label `long`): deeper perft suite.
* Sanitizers: `-DPHRAGMOSIS_SANITIZE=ON` (ASan + UBSan) and
  `-DPHRAGMOSIS_TSAN=ON`, both run in CI.
* Python integration tests (`tests/`) drive the binary through python-chess:
  matches, Syzygy behaviour (the root move always keeps the tablebase
  result; KBN v K is converted to mate), analysis and the GUI.

## Credits

The search follows the design of modern alpha-beta engines as documented on
the [Chess Programming Wiki](https://www.chessprogramming.org) and, above
all, as implemented in [Stockfish](https://github.com/official-stockfish/Stockfish)
(GPL-3.0-or-later, by the Stockfish developers). Adapted from Stockfish:

* the overall structure of the search, the move picker stages and the
  history tables, with some of their parameters;
* the transposition-table entry and cluster layout and replacement scheme;
* the time-management formulas;
* the Syzygy integration scheme (root ranking, in-search probing conditions,
  score encoding).

The handcrafted evaluation's set of terms follows Stockfish's former
classical evaluation (removed from Stockfish in 2023); its piece-square
tables and weights are phragmosis' own values.

This code was written for phragmosis and is distributed under the same
licence. The network architecture choices, the network weights, the training
data and the training pipeline are phragmosis' own.
