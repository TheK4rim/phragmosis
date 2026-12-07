// phragmosis — staged move ordering
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include "history.h"
#include "movegen.h"
#include "position.h"

namespace phr {

// Returns moves one at a time in an order designed to cause early cutoffs:
// TT move, good captures, killers, counter move, quiets by history, bad captures.
class MovePicker {
   public:
    // Main search
    MovePicker(const Position& p, Move ttm, int d, const ButterflyHistory* mh, const CaptureHistory* ch,
               const PieceToHistory** cont, Move counter, const Move* killers);
    // Quiescence search
    MovePicker(const Position& p, Move ttm, int d, const ButterflyHistory* mh, const CaptureHistory* ch,
               const PieceToHistory** cont);
    // ProbCut: captures with SEE above threshold
    MovePicker(const Position& p, Move ttm, Value th, const CaptureHistory* ch);

    Move next_move(bool skipQuiets = false);

   private:
    template <GenType>
    void score();
    ExtMove* begin() { return cur; }
    ExtMove* end() { return endMoves; }
    bool select_good_capture();

    const Position& pos;
    const ButterflyHistory* mainHistory = nullptr;
    const CaptureHistory* captureHistory = nullptr;
    const PieceToHistory** continuationHistory = nullptr;
    Move ttMove;
    ExtMove refutations[3];
    ExtMove *cur, *endMoves, *endBadCaptures;
    int stage;
    int depth = 0;
    Value threshold = 0;
    ExtMove moves[MAX_MOVES];
};

}  // namespace phr
