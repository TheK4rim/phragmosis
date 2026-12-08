# Game analysis and Chess.com import

The *Analysis* and *Chess.com* pages review games with the phragmosis engine.
Every evaluation, best move and line comes from phragmosis' own search.
python-chess is used only for the rules, SAN/PGN and the UCI transport.

All numbers described here are **phragmosis metrics**. They are not
Chess.com's metrics, which use their own engine and formulas, and the
application never presents them as such. When Chess.com publishes its own
accuracy for a game (only for games reviewed on Chess.com), it is stored and
shown separately, labelled *Chess.com*.

## How a game is analysed (`phragmosis/analysis/game.py`)

1. Each position of the game is searched once. The default is depth 14 with
   MultiPV 2, so the engine's alternatives are known; the depth, time or node
   limit, MultiPV and threads are settings.
2. Each move is judged from the search of the position before it (the best
   move and its evaluation) and the search of the position after it (the
   evaluation of the move actually played).
3. Results are stored in the local database together with the engine,
   network, limits and settings used, and can be reopened without analysing
   again.

## Expected score and accuracy (`phragmosis/analysis/scoring.py`)

**Expected score** turns an evaluation (centipawns, from the mover's view)
into the share of the point the mover can expect:

    E(cp) = 1 / (1 + exp(-cp / scale))

The default scale, **175 cp**, is fitted on the engine's own data:
`scripts/fit_win_scale.py` finds the scale that best predicts the results of
phragmosis' gen-0 self-play games, minimising the cross-entropy between
E(score) and the result. On the first 1,396,935 positions it gave
**174.3 cp** (cross-entropy 0.46201, against 0.50671 at 400 cp); on all
2,694,143 positions of gen 0 (34,426 games, two runs) it gives
**171.9 cp** (cross-entropy 0.45905, against 0.45908 at 175 cp and 0.50522
at 400 cp). The scale is a setting:
other engines, networks or player populations convert advantages differently.
Mate scores count as an expected score of 1 or 0.

**Loss** of a move = expected score of the best move − expected score of the
move played, in percentage points (never below 0).

**Move accuracy** = 100 × exp(−loss / 15). **Game accuracy** is the mean move
accuracy of one side, without book and forced moves.

## Move classes (`phragmosis/analysis/classify.py`)

Checked in this order:

| Class | Rule (defaults, all adjustable under *Engine Settings -> Analysis*) |
| --- | --- |
| Forced | the only legal move |
| Book | the position after the move lies on a named line of the opening database, and so did every earlier move |
| Brilliant | see below |
| Best | the engine's first choice, or a loss of at most 0.5 points |
| Excellent | loss ≤ 2 |
| Good | loss ≤ 5 |
| Inaccuracy | loss ≤ 10 |
| Mistake | loss ≤ 20 |
| Blunder | loss > 20 |

**Brilliant** is deliberately hard to get. All of these must hold:

* the move is the engine's first choice, from a search of at least depth 12;
* playing the engine's own line on the board (up to 8 plies) shows a real
  sacrifice: after the opponent's reply the mover is at least 2 pawn units
  down, and still down in both of the last two positions of the line (a line
  that happens to stop between a capture and its recapture does not count), or
  the line ends in checkmate after the mover was that much down;
* the expected score after the move is at least 45 %;
* the position was not already completely winning before the move (expected
  score above 92 %), unless the sacrifice is what forces mate.

Nothing is called brilliant on the strength of an evaluation alone.

## Explanations

Every explanation carries one of three labels, shown next to it:

* **engine**: an engine evaluation or line, quoted as computed, with its
  depth ("The engine's first choice (depth 14)").
* **proven**: a fact checked move by move on the board along an engine line,
  such as a forced mate that was missed or allowed, material that is won or
  lost when the engine's line is played out, or the only legal move. Nothing
  is claimed that the line does not show.
* **heuristic**: a general positional guideline checked on the board, which
  may explain the evaluation: doubled or isolated pawns created by the move,
  a king move that gives up castling while queens are on the board, an early
  queen move while minor pieces are undeveloped. They are labelled as
  heuristics because they are guidelines, not proofs.

No tactic is ever named unless the line shows it.

## Openings (`phragmosis/openings/`)

Opening names and ECO codes come from the
[lichess-org/chess-openings](https://github.com/lichess-org/chess-openings)
data set (CC0, see `phragmosis/openings/data/SOURCE.md`). A game is labelled
with the deepest named position it reaches; names are shown exactly as in the
data set, and nothing is said about a line's theoretical standing. The
*Openings* page browses the data set; *Analyze position* hands a position to
the engine.

## Chess.com import (`phragmosis/chesscom/`)

Games are read only through Chess.com's public
[Published-Data API](https://www.chess.com/news/view/published-data-api)
(`https://api.chess.com/pub/...`): a player's profile, monthly game archives
and the finished games in them. No login, no password, nothing that is not
public.

API etiquette:

* one request at a time, at least 1 second apart (the API serves serial
  requests and answers parallel bursts with HTTP 429);
* on HTTP 429 the client waits (`Retry-After` when given, otherwise
  exponential back-off) and retries a few times;
* responses are cached with their `ETag` / `Last-Modified` headers and
  refreshed with conditional requests, so unchanged archives (completed months
  never change) are not downloaded again;
* a generic User-Agent identifies the application; it contains no personal
  data.

Imported games keep their Chess.com metadata (players, ratings, time control,
result, link). Chess.com's own accuracies, when present, are stored as given in
separate columns and shown as *Chess.com accuracy*, never mixed with
phragmosis' numbers.
