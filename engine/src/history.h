// phragmosis — move ordering statistics
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "types.h"

namespace phr {

// A history value updated with a "gravity" formula that keeps it in [-D, D]
template <int D>
struct StatsEntry {
    int16_t value = 0;
    operator int() const { return value; }
    void operator<<(int bonus) {
        const int clamped = bonus < -D ? -D : bonus > D ? D : bonus;
        value = int16_t(value + clamped - value * std::abs(clamped) / D);
    }
};

constexpr int from_to(Move m) { return m & 0xFFF; }

// [color][from * 64 + to]
struct ButterflyHistory {
    StatsEntry<7183> table[COLOR_NB][64 * 64];
    void clear() { std::memset(static_cast<void*>(table), 0, sizeof(table)); }
};

// [piece][to][captured piece type]
struct CaptureHistory {
    StatsEntry<10692> table[PIECE_NB][SQUARE_NB][PIECE_TYPE_NB + 1];
    void clear() { std::memset(static_cast<void*>(table), 0, sizeof(table)); }
};

// [piece][to] — one slot of the continuation history
struct PieceToHistory {
    StatsEntry<29952> table[PIECE_NB][SQUARE_NB];
    void fill(int16_t v) {
        for (auto& row : table)
            for (auto& e : row) e.value = v;
    }
};

// [previous piece][previous to] -> PieceToHistory
struct ContinuationHistory {
    PieceToHistory table[PIECE_NB][SQUARE_NB];
    void clear() {
        for (auto& row : table)
            for (auto& h : row) h.fill(-71);
    }
};

// Refutation move for [previous piece][previous to]
struct CounterMoveHistory {
    Move table[PIECE_NB][SQUARE_NB];
    void clear() { std::memset(table, 0, sizeof(table)); }
};

// Static evaluation correction learned from search results, indexed by the
// pawn structure.
constexpr int CorrectionHistorySize = 16384;
constexpr int CorrectionHistoryLimit = 1024;
struct CorrectionHistory {
    StatsEntry<CorrectionHistoryLimit> table[COLOR_NB][CorrectionHistorySize];
    void clear() { std::memset(static_cast<void*>(table), 0, sizeof(table)); }
};

}  // namespace phr
