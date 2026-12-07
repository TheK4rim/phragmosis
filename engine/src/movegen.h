// phragmosis — move generation
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <algorithm>

#include "types.h"

namespace phr {

class Position;

enum GenType { CAPTURES, QUIETS, EVASIONS, NON_EVASIONS, LEGAL };

struct ExtMove {
    Move move;
    int value;
    operator Move() const { return move; }
    void operator=(Move m) { move = m; }
};

inline bool operator<(const ExtMove& a, const ExtMove& b) { return a.value < b.value; }

// CAPTURES: captures and queen promotions
// QUIETS: non-captures, castling and under-promotions
// EVASIONS: all pseudo-legal moves when in check
// NON_EVASIONS: all pseudo-legal moves when not in check
// LEGAL: all legal moves
template <GenType>
ExtMove* generate(const Position& pos, ExtMove* moveList);

template <GenType T>
struct MoveList {
    explicit MoveList(const Position& pos) : last(generate<T>(pos, moveList)) {}
    const ExtMove* begin() const { return moveList; }
    const ExtMove* end() const { return last; }
    size_t size() const { return size_t(last - moveList); }
    bool contains(Move m) const {
        return std::any_of(begin(), end(), [m](const ExtMove& em) { return em.move == m; });
    }

   private:
    ExtMove moveList[MAX_MOVES];
    ExtMove* last;
};

}  // namespace phr
