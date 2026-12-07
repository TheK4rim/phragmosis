// phragmosis — move generation
// SPDX-License-Identifier: GPL-3.0-or-later
#include "movegen.h"

#include "position.h"

namespace phr {

namespace {

template <GenType Type, Direction D>
ExtMove* make_promotions(ExtMove* moveList, Square to) {
    const Square from = to - D;
    if constexpr (Type == CAPTURES || Type == EVASIONS || Type == NON_EVASIONS)
        *moveList++ = make_special(PROMOTION, from, to, QUEEN);
    if constexpr (Type == QUIETS || Type == EVASIONS || Type == NON_EVASIONS) {
        *moveList++ = make_special(PROMOTION, from, to, ROOK);
        *moveList++ = make_special(PROMOTION, from, to, BISHOP);
        *moveList++ = make_special(PROMOTION, from, to, KNIGHT);
    }
    return moveList;
}

template <Color Us, GenType Type>
ExtMove* generate_pawn_moves(const Position& pos, ExtMove* moveList, Bitboard target) {
    constexpr Color Them = ~Us;
    constexpr Bitboard TRank7BB = Us == WHITE ? Rank7BB : Rank2BB;
    constexpr Bitboard TRank3BB = Us == WHITE ? Rank3BB : Rank6BB;
    constexpr Direction Up = Us == WHITE ? NORTH : SOUTH;
    constexpr Direction UpRight = Us == WHITE ? NORTH_EAST : SOUTH_WEST;
    constexpr Direction UpLeft = Us == WHITE ? NORTH_WEST : SOUTH_EAST;

    const Bitboard emptySquares = ~pos.pieces();
    const Bitboard enemies = Type == EVASIONS ? pos.checkers() : pos.pieces(Them);
    const Bitboard pawnsOn7 = pos.pieces(Us, PAWN) & TRank7BB;
    const Bitboard pawnsNotOn7 = pos.pieces(Us, PAWN) & ~TRank7BB;

    // Single and double pushes (no promotions)
    if constexpr (Type != CAPTURES) {
        Bitboard b1 = shift<Up>(pawnsNotOn7) & emptySquares;
        Bitboard b2 = shift<Up>(b1 & TRank3BB) & emptySquares;
        if constexpr (Type == EVASIONS) {
            b1 &= target;
            b2 &= target;
        }
        while (b1) {
            const Square to = pop_lsb(b1);
            *moveList++ = make_move(to - Up, to);
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *moveList++ = make_move(to - Up - Up, to);
        }
    }

    // Promotions (with and without capture)
    if (pawnsOn7) {
        Bitboard b1 = shift<UpRight>(pawnsOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsOn7) & enemies;
        Bitboard b3 = shift<Up>(pawnsOn7) & emptySquares;
        if constexpr (Type == EVASIONS) b3 &= target;
        while (b1) moveList = make_promotions<Type, UpRight>(moveList, pop_lsb(b1));
        while (b2) moveList = make_promotions<Type, UpLeft>(moveList, pop_lsb(b2));
        while (b3) moveList = make_promotions<Type, Up>(moveList, pop_lsb(b3));
    }

    // Standard and en passant captures
    if constexpr (Type == CAPTURES || Type == EVASIONS || Type == NON_EVASIONS) {
        Bitboard b1 = shift<UpRight>(pawnsNotOn7) & enemies;
        Bitboard b2 = shift<UpLeft>(pawnsNotOn7) & enemies;
        while (b1) {
            const Square to = pop_lsb(b1);
            *moveList++ = make_move(to - UpRight, to);
        }
        while (b2) {
            const Square to = pop_lsb(b2);
            *moveList++ = make_move(to - UpLeft, to);
        }
        if (pos.ep_square() != SQ_NONE) {
            // When in check, en passant only helps if it captures the checking pawn
            if (Type == EVASIONS && !(pos.checkers() & square_bb(pos.ep_square() - Up))) return moveList;
            Bitboard b = pawnsNotOn7 & pawn_attacks(Them, pos.ep_square());
            while (b) *moveList++ = make_special(EN_PASSANT, pop_lsb(b), pos.ep_square());
        }
    }
    return moveList;
}

template <Color Us, PieceType Pt>
ExtMove* generate_moves(const Position& pos, ExtMove* moveList, Bitboard target) {
    Bitboard bb = pos.pieces(Us, Pt);
    while (bb) {
        const Square from = pop_lsb(bb);
        Bitboard b = attacks_bb(Pt, from, pos.pieces()) & target;
        while (b) *moveList++ = make_move(from, pop_lsb(b));
    }
    return moveList;
}

template <Color Us, GenType Type>
ExtMove* generate_all(const Position& pos, ExtMove* moveList) {
    const Square ksq = pos.king_square(Us);
    Bitboard target = 0;

    // Skip non-king moves when in double check
    if (Type != EVASIONS || !more_than_one(pos.checkers())) {
        target = Type == EVASIONS       ? between_bb(ksq, lsb(pos.checkers()))
                 : Type == NON_EVASIONS ? ~pos.pieces(Us)
                 : Type == CAPTURES     ? pos.pieces(~Us)
                                        : ~pos.pieces();  // QUIETS

        moveList = generate_pawn_moves<Us, Type>(pos, moveList, target);
        moveList = generate_moves<Us, KNIGHT>(pos, moveList, target);
        moveList = generate_moves<Us, BISHOP>(pos, moveList, target);
        moveList = generate_moves<Us, ROOK>(pos, moveList, target);
        moveList = generate_moves<Us, QUEEN>(pos, moveList, target);
    }

    Bitboard b = king_attacks(ksq) & (Type == EVASIONS ? ~pos.pieces(Us) : target);
    while (b) *moveList++ = make_move(ksq, pop_lsb(b));

    if constexpr (Type == QUIETS || Type == NON_EVASIONS) {
        constexpr int OO = Us == WHITE ? WHITE_OO : BLACK_OO;
        constexpr int OOO = Us == WHITE ? WHITE_OOO : BLACK_OOO;
        if (pos.can_castle(OO) && !pos.castling_impeded(OO))
            *moveList++ = make_special(CASTLING, ksq, relative_square(Us, SQ_G1));
        if (pos.can_castle(OOO) && !pos.castling_impeded(OOO))
            *moveList++ = make_special(CASTLING, ksq, relative_square(Us, SQ_C1));
    }
    return moveList;
}

}  // namespace

template <GenType Type>
ExtMove* generate(const Position& pos, ExtMove* moveList) {
    static_assert(Type != LEGAL, "Unsupported type in generate()");
    assert((Type == EVASIONS) == bool(pos.checkers()));
    return pos.side_to_move() == WHITE ? generate_all<WHITE, Type>(pos, moveList)
                                       : generate_all<BLACK, Type>(pos, moveList);
}

template ExtMove* generate<CAPTURES>(const Position&, ExtMove*);
template ExtMove* generate<QUIETS>(const Position&, ExtMove*);
template ExtMove* generate<EVASIONS>(const Position&, ExtMove*);
template ExtMove* generate<NON_EVASIONS>(const Position&, ExtMove*);

template <>
ExtMove* generate<LEGAL>(const Position& pos, ExtMove* moveList) {
    const Color us = pos.side_to_move();
    const Bitboard pinned = pos.blockers_for_king(us) & pos.pieces(us);
    const Square ksq = pos.king_square(us);
    ExtMove* cur = moveList;

    moveList = pos.checkers() ? generate<EVASIONS>(pos, moveList) : generate<NON_EVASIONS>(pos, moveList);
    while (cur != moveList) {
        if (((pinned & square_bb(from_sq(*cur))) || from_sq(*cur) == ksq || move_type(*cur) == EN_PASSANT) &&
            !pos.legal(*cur))
            *cur = (--moveList)->move;
        else
            ++cur;
    }
    return moveList;
}

}  // namespace phr
