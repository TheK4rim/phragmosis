// phragmosis — Syzygy tablebase probing (wrapper around the vendored Fathom code)
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>
#include <vector>

#include "types.h"

namespace phr {
class Position;
}

namespace phr::tb {

// Win/draw/loss from the side to move's view. Cursed wins and blessed losses
// are wins/losses that the 50-move rule turns into draws.
enum WDLScore : int { WDL_LOSS = -2, WDL_BLESSED_LOSS = -1, WDL_DRAW = 0, WDL_CURSED_WIN = 1, WDL_WIN = 2 };

// Loads the tables found in `path` (directories separated by ':' or, on
// Windows, ';'). An empty path or "<empty>" unloads them. Not thread safe:
// call only while no search is running. Returns the largest piece count
// available (0 if none were found).
int init(const std::string& path);

// Largest number of pieces (kings included) covered by the loaded tables.
int max_pieces();

// Number of WDL and DTZ files found by the last init().
int wdl_files();
int dtz_files();

// WDL probe for use inside the search. Only positions with no castling
// rights and a zeroed 50-move counter can be probed. Thread safe.
bool probe_wdl(const Position& pos, WDLScore& result);

struct RootRank {
    Move move = MOVE_NONE;
    int rank = 0;      // higher is better; equal ranks are equally good
    Value score = 0;   // engine score to report for the move
};

enum class RootProbe { Failed, DTZ, WDL };

// Ranks every legal root move with the DTZ tables (falling back to WDL
// tables when DTZ files are missing). `out` gets one entry per legal move.
// Not thread safe: call once per search, before the workers start.
RootProbe rank_root_moves(const Position& pos, bool useRule50, std::vector<RootRank>& out);

}  // namespace phr::tb
