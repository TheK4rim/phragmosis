# Training the phragmosis network

phragmosis learns its neural evaluation (NNUE, see [ENGINE.md](ENGINE.md#nnue-nnueh-accumulatorh))
from its own games. Every number the pipeline shows is measured: losses are
computed on held-out data, Elo comes from real matches, and resource figures
come from the operating system. Measured results so far are in
[PROJECT_STATUS.md](../PROJECT_STATUS.md).

## Overview

```
self-play (datagen)  ->  training (C++ or PyTorch)  ->  quantisation  ->  candidate
      ^                                                                       |
      |                                                         SPRT match vs champion
      |                                                                       |
  champion  <------ explicit promotion by the user (approved candidates) ----+
```

A training **session** runs these stages in order:

1. **selfplay**: the engine plays games against itself with the current
   champion evaluation and writes training records.
2. **train**: a network is trained on the new records plus any earlier data.
3. **quantize**: the float network becomes an engine network (`.pnn`) that
   the engine must load and play legal moves with.
4. **register**: the network enters the model registry as a *candidate*.
5. **validate**: an SPRT match of candidate against champion decides between
   *approved*, *rejected* and *inconclusive*.

The champion never changes inside a session. Promotion is a separate,
explicit and confirmed user action (*Training* page or
`python -m phragmosis.training promote <id>`), and
`python -m phragmosis.training rollback` restores the previous champion.

## Starting a session

**Application**: *Training* page -> choose a profile and the amounts -> **TRAIN**.
A dialog lists the plan (stages, games, network size, hardware, memory budget,
warnings). *Start* stays disabled until *"I want to start this training
session now."* is ticked; *Cancel* is the default button, and Enter,
Escape or closing the window start nothing. Nothing else in the application
starts training: not start-up, not opening the page, not analysis or play.
The GUI tests (`tests/test_gui.py`) check each of these paths.

**Command line**:

```bash
python -m phragmosis.training hardware                    # what was detected, and the profiles
python -m phragmosis.training run --profile balanced --games 2000
python -m phragmosis.training run --games 0 --extra-data data/gen0   # train on existing records only
python -m phragmosis.training networks                    # the registry
python -m phragmosis.training runs                        # sessions and their results
python -m phragmosis.training promote 7                   # asks for confirmation
python -m phragmosis.training rollback                    # asks for confirmation
```

`run` prints the plan and asks you to type `TRAIN` (or pass `--yes`).
Main options: `--profile`, `--games`, `--nodes` (per move in self-play),
`--hidden`, `--epochs`, `--batch`, `--lr`, `--lambda`, `--wdl-scale` (0, the default,
fits it on the data; see below), `--only-new-data`,
`--extra-data`, `--from-scratch`, `--no-validate`, `--tc-base`/`--tc-inc`
(validation time control, seconds), `--max-validation-games`, `--seed`.

**Controls while running**: pause/resume (child processes are suspended),
stop (graceful: finished games and epochs are kept and the trainer leaves a
resumable checkpoint) and emergency stop (kills all child processes at once).

## Profiles and safety

| Profile | CPU threads | Memory for training data | GPU batch |
| --- | --- | --- | --- |
| Balanced | about 50% of the logical cores | 25% of the available memory | 16384 |
| Performance | about 75% | 45% | 32768 |
| Maximum Training | about 95% | 65% | 65536 |

Load is only raised where it shortens training: self-play scales with every
core, while the trainer is not given threads its data cannot keep busy. No
memory is allocated just to show high usage.

The **resource guard** samples the machine every 2 seconds, in every profile:

* CPU at 90 °C or above, GPU at 87 °C or above, or less than 1 GB / 7.5 % of
  memory available: the session **pauses** (child processes are suspended);
* it **resumes** once temperatures are back under 80 °C (CPU) / 77 °C (GPU)
  and memory has recovered;
* if the condition lasts longer than 2 minutes, the session **stops**
  gracefully.

Temperatures that the platform does not expose (common in virtual machines)
are shown as "n/a". They are never estimated. Hardware protections such as
thermal throttling are never disabled.

Both trainers refuse to load more training data than the profile's memory
budget allows (32 bytes per position plus a 4-byte index, plus 64 MB). When
more data has been collected than fits, a session trains on the newest
positions that fit, and the confirmation says so before anything starts.

## GPUs

With PyTorch installed and a GPU available, training runs on the GPU: CUDA on
NVIDIA, ROCm on AMD (PyTorch's ROCm build), MPS on Apple Silicon. Otherwise it
falls back to the multi-threaded C++ trainer on the CPU. Both trainers
implement the same model, loss and file formats, and the hardware page shows
which one will be used. GPUs are detected with `nvidia-smi` / `rocm-smi` and
PyTorch.

## Self-play data (`phragmosis datagen`)

```bash
phragmosis datagen games=10000 threads=4 nodes=5000 out=data/run1.bin
```

| Key | Default | Meaning |
| --- | --- | --- |
| `games` | 1000 | games to play |
| `threads` | 1 | parallel games (one search each) |
| `nodes` | 5000 | soft node limit per move |
| `hash` | 16 | MB of hash per thread |
| `random_plies` | 8 | uniformly random moves before the engine takes over |
| `opening_limit` | 300 | reject random openings evaluated beyond this (cp) |
| `max_plies` | 400 | games longer than this are adjudicated as draws |
| `win_score` | 1200 | decisive adjudication: \|score\| ≥ this for 6 consecutive plies |
| `draw_score` | 8 | draw adjudication: \|score\| ≤ this for 12 plies after ply 80 |
| `eval` | current | `hce`, a network file, or `current` (the engine's own choice, see `EvalFile`) |
| `seed` | 1 | random seed (games are reproducible per seed and thread) |
| `positions`, `maxtime`, `stopfile` | | stop after a number of positions, seconds, or when a file appears |
| `out`, `append` | | output file; append instead of overwrite |

Only quiet positions are recorded: not in check, best move not a capture or
promotion, no mate score. Each is labelled with the game result after the
game ends; unfinished games are never written, so stopping (SIGINT, SIGTERM
or the stop file) never leaves unlabelled records.

### Record format

32 bytes per position, little-endian (`engine/src/dataformat.h`,
`phragmosis/training/data.py`):

| Field | Type | Content |
| --- | --- | --- |
| occupancy | u64 | occupied squares, a1 = bit 0 |
| pieces | 16 × u8 | 4-bit piece codes (colour × 6 + type) for each occupied square in increasing order, low nibble first |
| score | i16 | search score, centipawns, White's view |
| result | u8 | 0 Black won, 1 draw, 2 White won |
| stm | u8 | side to move, 0 White, 1 Black |
| game | u32 | game id, used to split training and validation data by game |

## The model and its training

```
input  768 features per perspective
       -> H hidden (one weight matrix shared by both perspectives)
       -> SCReLU(x) = clamp(x, 0, 1)^2
       -> [side to move | other side] (2H) -> 1 output, in units of 400 cp
target lambda * result + (1 - lambda) * sigmoid(score / s)
loss   mean squared error between sigmoid(output * 400 / s) and target
```

`result` is 1, 0.5 or 0 and `score` the search score, both from the side to
move's view. `s` (`wdl_scale`) is the number of centipawns at which a score
predicts the game result: `sigmoid(score / s)` is the expected result. The
network's output is still read as centipawns (output × 400), so with the `s`
that fits the data the network keeps the centipawn scale of the evaluation
that scored the positions, and the score target and the result target agree.
A session fits `s` on its training data before training
(`phragmosis.training.data.fit_wdl_scale`: the scale that minimises the
cross-entropy between `sigmoid(score / s)` and the results, over at most 4
million positions with |score| ≤ 2000) and records it in the run's result;
`--wdl-scale` fixes it instead. `scripts/fit_win_scale.py` runs the same fit
on any record files.

* Adam, cosine learning-rate schedule from `lr` down to `lr * lr_final`.
* A validation set (5 % by default) is split off **by game**, never by
  position, so positions from one game cannot appear on both sides.
* Every epoch reports the measured training and validation loss, writes a
  float network (`.pfw`) and a checkpoint from which training resumes
  exactly; the epoch with the lowest validation loss is kept as `best.pfw`.
* Quantisation: feature transformer × 255, output layer × 64.

C++ trainer (CPU):

```bash
phragmosis train data=data/ out=runs/r1 hidden=128 epochs=10 threads=4
```

Keys: `data` (files or folders, repeatable), `out`, `hidden` (128),
`epochs` (10), `batch` (16384), `lr` (0.001), `lr_final` (0.02), `lambda`
(0.5), `wdl_scale` (400), `val` (0.05), `threads`, `keep` (3 per-epoch networks), `seed`,
`maxpos`, `maxmem` (MB), `init` (fine-tune from a `.pfw`), `resume`,
`stopfile`, `name`.

PyTorch trainer (GPU or CPU), same model and files:

```bash
python -m phragmosis.training.torch_trainer --data data/ --out runs/r1 --hidden 256 --device auto
```

Both trainers default to `wdl_scale` 400 when run by hand; a session passes
the fitted value. `tests/test_training.py` checks that the two trainers
compute the same loss and the same first update at two scales.

Then `phragmosis quantize runs/r1/best.pfw runs/r1/net.pnn my-net`.

## Validation

A candidate plays the champion in a match with paired openings: each
opening (from `phragmosis/tournament/data/openings.epd`) is played twice,
with colours swapped. The default time control is 8 s + 0.08 s per move.

The decision uses a **sequential probability ratio test** on the
**pentanomial** model (results counted per game pair): H0 = the candidate is
0 Elo stronger, H1 = 10 Elo stronger, α = β = 0.05. The match stops as soon
as the log-likelihood ratio crosses log(β / (1 − α)) ≈ −2.94 (rejected) or
log((1 − β) / α) ≈ 2.94 (approved), or after `--max-validation-games`
(inconclusive). Elo is reported with a 95 % confidence interval and the
likelihood of superiority (LOS). PGNs of all validation games are saved in
the run folder. An Elo difference is only ever called an improvement when
the SPRT accepted it.

## Files

```
<data folder>/networks/<sha256 prefix>.pnn       registered networks (and their .pfw), never modified
<data folder>/training-data/selfplay-runNNNN.bin  self-play records of each session
<data folder>/runs/run-NNNN/                      one folder per session:
    session.json                                  configuration, resource plan, hardware, champion
    events.jsonl                                  every event of the session (stages, metrics, safety)
    selfplay.log, train.log                       output of the engine processes
    train/                                        float networks per epoch, best.pfw, checkpoint
    candidate.pnn, validation.pgn                 the quantised candidate and its validation games
<data folder>/phragmosis.db                       registry, runs, validations (SQLite)
```

Self-play data and run folders are not committed to git (`data/README.md`).
