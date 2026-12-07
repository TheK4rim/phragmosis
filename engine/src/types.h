// phragmosis — core type definitions
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <string>

namespace phr {

using Bitboard = uint64_t;
using Key = uint64_t;
using Move = uint16_t;
using Value = int;

constexpr int MAX_PLY = 240;
constexpr int MAX_MOVES = 256;

// ---------------------------------------------------------------- colors
enum Color : int { WHITE = 0, BLACK = 1, COLOR_NB = 2 };
constexpr Color operator~(Color c) { return Color(c ^ 1); }

// ---------------------------------------------------------------- pieces
enum PieceType : int { PAWN, KNIGHT, BISHOP, ROOK, QUEEN, KING, PIECE_TYPE_NB, NO_PIECE_TYPE = PIECE_TYPE_NB };

// Piece index = color * 6 + type. This ordering is also the NNUE feature
// ordering and the on-disk training data ordering, so never change it.
enum Piece : int {
    W_PAWN, W_KNIGHT, W_BISHOP, W_ROOK, W_QUEEN, W_KING,
    B_PAWN, B_KNIGHT, B_BISHOP, B_ROOK, B_QUEEN, B_KING,
    NO_PIECE, PIECE_NB
};

constexpr Piece make_piece(Color c, PieceType pt) { return Piece(int(c) * 6 + int(pt)); }
constexpr Color color_of(Piece p) { return Color(p >= B_PAWN); }
constexpr PieceType type_of(Piece p) { return p == NO_PIECE ? NO_PIECE_TYPE : PieceType(int(p) % 6); }

// ---------------------------------------------------------------- squares
// clang-format off
enum Square : int {
    SQ_A1, SQ_B1, SQ_C1, SQ_D1, SQ_E1, SQ_F1, SQ_G1, SQ_H1,
    SQ_A2, SQ_B2, SQ_C2, SQ_D2, SQ_E2, SQ_F2, SQ_G2, SQ_H2,
    SQ_A3, SQ_B3, SQ_C3, SQ_D3, SQ_E3, SQ_F3, SQ_G3, SQ_H3,
    SQ_A4, SQ_B4, SQ_C4, SQ_D4, SQ_E4, SQ_F4, SQ_G4, SQ_H4,
    SQ_A5, SQ_B5, SQ_C5, SQ_D5, SQ_E5, SQ_F5, SQ_G5, SQ_H5,
    SQ_A6, SQ_B6, SQ_C6, SQ_D6, SQ_E6, SQ_F6, SQ_G6, SQ_H6,
    SQ_A7, SQ_B7, SQ_C7, SQ_D7, SQ_E7, SQ_F7, SQ_G7, SQ_H7,
    SQ_A8, SQ_B8, SQ_C8, SQ_D8, SQ_E8, SQ_F8, SQ_G8, SQ_H8,
    SQ_NONE, SQUARE_NB = 64
};
// clang-format on

enum File : int { FILE_A, FILE_B, FILE_C, FILE_D, FILE_E, FILE_F, FILE_G, FILE_H };
enum Rank : int { RANK_1, RANK_2, RANK_3, RANK_4, RANK_5, RANK_6, RANK_7, RANK_8 };

enum Direction : int {
    NORTH = 8, EAST = 1, SOUTH = -8, WEST = -1,
    NORTH_EAST = 9, NORTH_WEST = 7, SOUTH_EAST = -7, SOUTH_WEST = -9
};

constexpr Square make_square(int f, int r) { return Square(r * 8 + f); }
constexpr File file_of(Square s) { return File(s & 7); }
constexpr Rank rank_of(Square s) { return Rank(s >> 3); }
constexpr bool is_ok(Square s) { return s >= SQ_A1 && s <= SQ_H8; }
constexpr Square flip_rank(Square s) { return Square(s ^ 56); }
constexpr Square relative_square(Color c, Square s) { return Square(s ^ (c * 56)); }
constexpr Rank relative_rank(Color c, Rank r) { return Rank(r ^ (c * 7)); }
constexpr Rank relative_rank(Color c, Square s) { return relative_rank(c, rank_of(s)); }
constexpr Direction pawn_push(Color c) { return c == WHITE ? NORTH : SOUTH; }
constexpr Square operator+(Square s, Direction d) { return Square(int(s) + int(d)); }
constexpr Square operator-(Square s, Direction d) { return Square(int(s) - int(d)); }
inline Square& operator++(Square& s) { return s = Square(int(s) + 1); }

// ---------------------------------------------------------------- castling
enum CastlingRights : int {
    NO_CASTLING = 0,
    WHITE_OO = 1, WHITE_OOO = 2, BLACK_OO = 4, BLACK_OOO = 8,
    WHITE_CASTLING = WHITE_OO | WHITE_OOO,
    BLACK_CASTLING = BLACK_OO | BLACK_OOO,
    ANY_CASTLING = 15,
    CASTLING_RIGHT_NB = 16
};

// ---------------------------------------------------------------- moves
// bits 0-5: to, 6-11: from, 12-13: promotion piece (N,B,R,Q), 14-15: type
enum MoveType : int { NORMAL = 0, PROMOTION = 1 << 14, EN_PASSANT = 2 << 14, CASTLING = 3 << 14 };

constexpr Move MOVE_NONE = 0;
constexpr Move MOVE_NULL = 65;

constexpr Square to_sq(Move m) { return Square(m & 0x3F); }
constexpr Square from_sq(Move m) { return Square((m >> 6) & 0x3F); }
constexpr int move_type(Move m) { return m & (3 << 14); }
constexpr PieceType promotion_type(Move m) { return PieceType(((m >> 12) & 3) + KNIGHT); }
constexpr Move make_move(Square from, Square to) { return Move((from << 6) | to); }
constexpr Move make_special(int type, Square from, Square to, PieceType promo = KNIGHT) {
    return Move(type | ((int(promo) - KNIGHT) << 12) | (from << 6) | to);
}
constexpr bool is_ok(Move m) { return from_sq(m) != to_sq(m); }

// ---------------------------------------------------------------- values
constexpr Value VALUE_ZERO = 0;
constexpr Value VALUE_DRAW = 0;
constexpr Value VALUE_MATE = 32000;
constexpr Value VALUE_INFINITE = 32001;
constexpr Value VALUE_NONE = 32002;
constexpr Value VALUE_MATE_IN_MAX_PLY = VALUE_MATE - MAX_PLY;
constexpr Value VALUE_MATED_IN_MAX_PLY = -VALUE_MATE_IN_MAX_PLY;
constexpr Value VALUE_TB_WIN = VALUE_MATE_IN_MAX_PLY - 1;
constexpr Value VALUE_TB_WIN_IN_MAX_PLY = VALUE_TB_WIN - MAX_PLY;
constexpr Value VALUE_TB_LOSS_IN_MAX_PLY = -VALUE_TB_WIN_IN_MAX_PLY;
constexpr Value VALUE_KNOWN_WIN = 10000;

constexpr Value mate_in(int ply) { return VALUE_MATE - ply; }
constexpr Value mated_in(int ply) { return -VALUE_MATE + ply; }
constexpr bool is_mate_score(Value v) { return v >= VALUE_MATE_IN_MAX_PLY || v <= VALUE_MATED_IN_MAX_PLY; }
constexpr bool is_decisive(Value v) { return v >= VALUE_TB_WIN_IN_MAX_PLY || v <= VALUE_TB_LOSS_IN_MAX_PLY; }

// Middlegame / endgame piece values (centipawns), used by SEE, move ordering
// and as the base of the handcrafted evaluation.
constexpr Value PawnValueMg = 85, PawnValueEg = 110;
constexpr Value KnightValueMg = 335, KnightValueEg = 305;
constexpr Value BishopValueMg = 365, BishopValueEg = 330;
constexpr Value RookValueMg = 490, RookValueEg = 550;
constexpr Value QueenValueMg = 1010, QueenValueEg = 1000;

// SEE values (one scale for both phases)
constexpr Value SeeValue[PIECE_TYPE_NB + 1] = {100, 320, 330, 500, 950, 0, 0};

// ---------------------------------------------------------------- tapered score
// Packs a middlegame and endgame value into one int (eg in the upper 16 bits).
enum Score : int { SCORE_ZERO };

constexpr Score S(int mg, int eg) { return Score(int(unsigned(eg) << 16) + mg); }

inline Value eg_value(Score s) {
    union { uint16_t u; int16_t v; } eg = {uint16_t(unsigned(s + 0x8000) >> 16)};
    return Value(eg.v);
}
inline Value mg_value(Score s) {
    union { uint16_t u; int16_t v; } mg = {uint16_t(unsigned(s))};
    return Value(mg.v);
}

constexpr Score operator+(Score a, Score b) { return Score(int(a) + int(b)); }
constexpr Score operator-(Score a, Score b) { return Score(int(a) - int(b)); }
constexpr Score operator-(Score a) { return Score(-int(a)); }
inline Score& operator+=(Score& a, Score b) { return a = a + b; }
inline Score& operator-=(Score& a, Score b) { return a = a - b; }
inline Score operator*(Score s, int i) { return S(mg_value(s) * i, eg_value(s) * i); }

// ---------------------------------------------------------------- bounds
enum Bound : uint8_t { BOUND_NONE = 0, BOUND_UPPER = 1, BOUND_LOWER = 2, BOUND_EXACT = 3 };

// ---------------------------------------------------------------- helpers
constexpr char PieceChars[] = "PNBRQKpnbrqk";

inline std::string square_to_string(Square s) {
    return std::string{char('a' + file_of(s)), char('1' + rank_of(s))};
}

}  // namespace phr
