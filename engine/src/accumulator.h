// phragmosis — NNUE accumulator storage shared with the position state
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>

#include "types.h"

namespace phr::nnue {

// Upper bound for the hidden layer width supported by this build. The actual
// width is read from the network file (must be a multiple of 32).
constexpr int MaxHidden = 1024;

// Pieces changed by the last move (at most 3: e.g. capture-promotion moves the
// pawn away, removes the captured piece and adds the promoted piece).
struct DirtyPiece {
    int count = 0;
    Piece piece[3];
    Square from[3];  // SQ_NONE when the piece is added
    Square to[3];    // SQ_NONE when the piece is removed
};

struct alignas(64) Accumulator {
    int16_t values[COLOR_NB][MaxHidden];
    bool computed[COLOR_NB];
};

}  // namespace phr::nnue
