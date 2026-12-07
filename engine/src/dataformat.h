// phragmosis — training data format shared by the data generator, the C++
// trainer and the Python tools (see docs/TRAINING.md).
// SPDX-License-Identifier: GPL-3.0-or-later
//
// One position is one 32-byte little-endian record:
//   u64  occupancy   bitboard of occupied squares (a1 = bit 0)
//   u8   pieces[16]  4-bit piece codes (colour * 6 + type) for every set bit
//                    of occupancy, in increasing square order, low nibble first
//   i16  score       search score in centipawns from WHITE's point of view
//   u8   result      game result from WHITE's point of view: 0 loss, 1 draw, 2 win
//   u8   stm         side to move: 0 white, 1 black
//   u32  game        game identifier (used for leakage-free validation splits)
#pragma once

#include <cstdint>
#include <cstring>

#include "position.h"

namespace phr::data {

struct Record {
    uint64_t occupancy;
    uint8_t pieces[16];
    int16_t score;
    uint8_t result;
    uint8_t stm;
    uint32_t game;
};
static_assert(sizeof(Record) == 32, "training records must be 32 bytes");

constexpr int16_t MaxScore = 10000;

inline Record pack(const Position& pos, int whiteScore, uint32_t gameId) {
    Record r;
    std::memset(&r, 0, sizeof(r));
    r.occupancy = pos.pieces();
    int i = 0;
    for (Bitboard b = r.occupancy; b; ++i) {
        const Square s = pop_lsb(b);
        const uint8_t code = uint8_t(pos.piece_on(s));
        r.pieces[i / 2] |= uint8_t(i % 2 ? code << 4 : code);
    }
    r.score = int16_t(whiteScore < -MaxScore ? -MaxScore : whiteScore > MaxScore ? MaxScore : whiteScore);
    r.result = 1;
    r.stm = uint8_t(pos.side_to_move());
    r.game = gameId;
    return r;
}

// Calls f(piece, square) for every piece of a record.
template <typename F>
inline void for_each_piece(const Record& r, F&& f) {
    int i = 0;
    for (Bitboard b = r.occupancy; b; ++i) {
        const Square s = pop_lsb(b);
        const int code = i % 2 ? r.pieces[i / 2] >> 4 : r.pieces[i / 2] & 0xF;
        f(Piece(code), s);
    }
}

inline bool valid(const Record& r) {
    if (popcount(r.occupancy) > 32 || r.result > 2 || r.stm > 1) return false;
    bool ok = true;
    int kings[2] = {0, 0};
    for_each_piece(r, [&](Piece pc, Square) {
        if (int(pc) >= 12) ok = false;
        else if (type_of(pc) == KING) ++kings[color_of(pc)];
    });
    return ok && kings[0] == 1 && kings[1] == 1;
}

}  // namespace phr::data
