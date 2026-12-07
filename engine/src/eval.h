// phragmosis — evaluation
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <string>

#include "types.h"

namespace phr {

class Position;

namespace Eval {

enum Term {
    MATERIAL, PAWNS, KNIGHTS, BISHOPS, ROOKS, QUEENS, MOBILITY, KING_SAFETY, THREATS, PASSED, SPACE, MOPUP, TERM_NB
};

const char* term_name(Term t);

struct Trace {
    Score scores[TERM_NB][COLOR_NB] = {};
    int phase = 0;      // 0 (endgame) .. 24 (opening)
    int scale = 64;     // endgame scale factor (64 = no scaling)
    Value mg = 0, eg = 0;
    Value whiteRelative = 0;  // tapered, scaled, without tempo
};

struct PawnEntry {
    Key key;
    Score scores[COLOR_NB];
    Bitboard passed[COLOR_NB];
    Bitboard attacks[COLOR_NB];
    Bitboard attackSpan[COLOR_NB];
    int blocked;
};

struct PawnTable {
    static constexpr int Size = 16384;
    PawnEntry entries[Size];
    PawnEntry* probe(Key key) { return &entries[key & (Size - 1)]; }
    void clear();
};

void init();

// Handcrafted evaluation, from the side to move's point of view.
Value evaluate_hce(const Position& pos, PawnTable& pawns, Trace* trace = nullptr);

// Human-readable breakdown and machine-readable JSON (white's point of view).
std::string trace_text(const Position& pos);
std::string trace_json(const Position& pos);

}  // namespace Eval

// Main evaluation entry point used by the search: NNUE when a network is
// loaded and enabled, otherwise the handcrafted evaluation. Side-to-move
// relative, damped towards zero as the fifty-move counter grows.
Value evaluate(const Position& pos, Eval::PawnTable& pawns);

}  // namespace phr
