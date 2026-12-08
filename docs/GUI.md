# The desktop application

`python -m phragmosis` (or `phragmosis-gui`) starts the application. It is
written with PySide6 (Qt 6) and talks to the engine over UCI; long-running
work (searches, analysis, imports, matches, training) runs in background
threads or processes and never blocks the window.

Command-line options: `--home <folder>` (data folder), `--engine <path>`,
`--page <name>` (open a page), `--version`, and `--smoke-test` (open every page
once and exit; used by CI). `Ctrl+1` to `Ctrl+9` switch between the first nine
pages.

## Pages

| Page | What it does |
| --- | --- |
| **Dashboard** | the engine in use and its evaluation (handcrafted or a network), the computer (cores, memory, GPU), the training state and champion, the games in the database and the most recent analysis, the data folder |
| **Play** | play the engine at a chosen time control or fixed nodes, with skill levels; take back, resign, flip; save the game as PGN or send it to analysis |
| **Analysis** | load a PGN or FEN (or a game from the database), navigate it, analyse the full game: evaluation graph, accuracy, move classes and verified explanations ([ANALYSIS.md](ANALYSIS.md)); explore variations and return to the game |
| **Chess.com** | import a player's public games through the Published-Data API, list them with Chess.com's own data (labelled as such), open or analyse selected games |
| **Training** | detected hardware, resource profile, session settings, the **TRAIN** button with its confirmation, live progress (stages, losses, match statistics), measured resources, the session log, the model registry (promote, roll back, verify) and past runs ([TRAINING.md](TRAINING.md)) |
| **Tournaments** | round robins between the champion, the handcrafted evaluation, registered networks and other UCI engines, with paired openings, clocks or node limits; standings with Elo, confidence interval, LOS and LLR; PGN of every game |
| **Openings** | search the opening data set by name or ECO code, or follow it move by move; every position shows its name and ECO code; analyse a position or play from it |
| **Endgames** | set the Syzygy folder, enter a position and see its tablebase result and the result of every legal move (win, draw, loss, with DTZ); analyse it or practise it against the engine |
| **Benchmarks** | the engine's bench (node count and speed), thread scaling, and a fixed-time speed test of any UCI engines; results are stored and charted |
| **Engine Settings** | engine path and test, threads, hash, move overhead, evaluation (the champion, the handcrafted evaluation, a registered network, or any network file via *Network file…*, which checks the file's header), NNUE switch, Syzygy path; analysis limits and every classification threshold, validated; appearance; data folder, logs, backups and restore |
| **About** | version, licence, the components and their licences, credits, and the runtime environment |

External engines (for tournaments and speed tests) are only ever opponents
or benchmarks: phragmosis always makes its own move decisions.

## Data, crash recovery and backups

Everything lives in the per-user data folder (see the README): a SQLite
database in WAL mode (settings, games, analyses, networks, training runs,
validations, tournaments, benchmarks, API cache), logs (`logs/phragmosis.log`,
rotated at 5 MB, 5 files kept), backups, the network store and training runs.

* **Single instance**: a second copy of the application refuses to start
  while the first is running.
* **Crash detection**: a session marker shows whether the last session ended
  cleanly. After a crash, the application offers to restore the game in
  progress and the analysis board (autosaved every 30 seconds), and marks
  training runs whose process is gone as *interrupted*.
* **Integrity check** at start-up; if the database is damaged, the newest
  backup is offered.
* **Backups**: a backup copy of the database is made daily (the 10 newest are
  kept) and on demand. *Restore a backup…* validates the file (SQLite
  integrity, schema, required tables), applies it at the next start, and keeps
  the replaced database next to it.
* **Quitting** while training runs asks first, then stops the session
  gracefully (finished work is kept); other running work (analysis, imports,
  matches) also asks before it is stopped.

## Tests

`tests/test_gui.py` runs the application offscreen (pytest-qt): it opens every
page, checks that training starts only through a confirmed TRAIN dialog
(cancel, close, Enter and the disabled Start button all start nothing; a
confirmed dialog starts exactly one session), plays and analyses moves,
validates settings, and runs a small tournament and a bench.
