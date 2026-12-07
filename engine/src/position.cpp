// phragmosis — board representation
// SPDX-License-Identifier: GPL-3.0-or-later
#include "position.h"

#include <algorithm>
#include <cctype>
#include <cstddef>
#include <cstring>
#include <iomanip>
#include <sstream>

#include "misc.h"
#include "movegen.h"

namespace phr {

namespace Zobrist {
Key psq[PIECE_NB][SQUARE_NB];
Key enpassant[8];
Key castling[CASTLING_RIGHT_NB];
Key side;
}  // namespace Zobrist

namespace {
constexpr Value PieceValueMg[PIECE_TYPE_NB + 1] = {PawnValueMg, KnightValueMg, BishopValueMg, RookValueMg, QueenValueMg, 0, 0};
}

void Position::init() {
    PRNG rng(1070372ULL ^ 0x50484152414741ULL);  // fixed seed: keys are stable across runs
    for (int pc = 0; pc < PIECE_NB; ++pc)
        for (int s = 0; s < 64; ++s) Zobrist::psq[pc][s] = pc == NO_PIECE ? 0 : rng.rand<Key>();
    for (int f = 0; f < 8; ++f) Zobrist::enpassant[f] = rng.rand<Key>();
    Key base[4];
    for (auto& b : base) b = rng.rand<Key>();
    for (int cr = 0; cr < CASTLING_RIGHT_NB; ++cr) {
        Zobrist::castling[cr] = 0;
        for (int bit = 0; bit < 4; ++bit)
            if (cr & (1 << bit)) Zobrist::castling[cr] ^= base[bit];
    }
    Zobrist::side = rng.rand<Key>();
}

// ------------------------------------------------------------------ FEN

Position& Position::set(const std::string& fenStr, StateInfo* si) {
    for (auto& p : board) p = NO_PIECE;
    for (auto& b : byTypeBB) b = 0;
    for (auto& b : byColorBB) b = 0;
    for (auto& c : pieceCount) c = 0;
    for (auto& m : castlingRightsMask) m = 0;
    for (auto& r : castlingRookSquare) r = SQ_NONE;
    for (auto& p : castlingPath) p = 0;
    gamePly = 0;
    sideToMove = WHITE;
    std::memset(static_cast<void*>(si), 0, offsetof(StateInfo, accumulator));
    si->accumulator.computed[WHITE] = si->accumulator.computed[BLACK] = false;
    st = si;

    std::istringstream ss(fenStr);
    std::string placement, side, castling, ep;
    int rule50 = 0, fullmove = 1;
    ss >> placement >> side >> castling >> ep;
    if (!(ss >> rule50)) rule50 = 0;
    if (!(ss >> fullmove)) fullmove = 1;

    int f = 0, r = 7;
    for (char c : placement) {
        if (c == '/') {
            --r;
            f = 0;
        } else if (c >= '1' && c <= '8') {
            f += c - '0';
        } else {
            const char* p = std::strchr(PieceChars, c);
            if (p && f < 8 && r >= 0) {
                put_piece(Piece(p - PieceChars), make_square(f, r));
                ++f;
            }
        }
    }

    sideToMove = side == "b" ? BLACK : WHITE;

    for (char c : castling) {
        if (c == '-') break;
        const Color c_col = std::isupper(static_cast<unsigned char>(c)) ? WHITE : BLACK;
        const char t = char(std::toupper(static_cast<unsigned char>(c)));
        const Square kf = relative_square(c_col, SQ_E1);
        if (piece_on(kf) != make_piece(c_col, KING)) continue;
        Square rsq;
        if (t == 'K') rsq = relative_square(c_col, SQ_H1);
        else if (t == 'Q') rsq = relative_square(c_col, SQ_A1);
        else continue;  // Chess960 castling notation is not supported
        if (piece_on(rsq) == make_piece(c_col, ROOK)) set_castling_right(c_col, rsq);
    }

    st->epSquare = SQ_NONE;
    if (ep.size() == 2 && ep[0] >= 'a' && ep[0] <= 'h' && (ep[1] == '3' || ep[1] == '6')) {
        const Square epSq = make_square(ep[0] - 'a', ep[1] - '1');
        const Color us = sideToMove, them = ~us;
        // Only record the square if an en passant capture is pseudo-possible
        if ((pawn_attacks(them, epSq) & pieces(us, PAWN)) && (pieces(them, PAWN) & square_bb(epSq - pawn_push(us))) &&
            empty(epSq) && empty(epSq + pawn_push(us)))
            st->epSquare = epSq;
    }

    st->rule50 = std::max(0, rule50);
    gamePly = std::max(2 * (fullmove - 1), 0) + (sideToMove == BLACK);
    set_state();
    return *this;
}

void Position::set_castling_right(Color c, Square rfrom) {
    const Square kfrom = king_square(c);
    const int cr = (c == WHITE ? WHITE_CASTLING : BLACK_CASTLING) & (rfrom > kfrom ? (WHITE_OO | BLACK_OO) : (WHITE_OOO | BLACK_OOO));
    st->castlingRights |= cr;
    castlingRightsMask[kfrom] |= cr;
    castlingRightsMask[rfrom] |= cr;
    castlingRookSquare[cr] = rfrom;
    const Square kto = relative_square(c, rfrom > kfrom ? SQ_G1 : SQ_C1);
    const Square rto = relative_square(c, rfrom > kfrom ? SQ_F1 : SQ_D1);
    castlingPath[cr] = (between_bb(rfrom, rto) | between_bb(kfrom, kto)) & ~(square_bb(kfrom) | square_bb(rfrom));
}

void Position::set_check_info() {
    st->blockersForKing[WHITE] = slider_blockers(pieces(BLACK), king_square(WHITE), st->pinners[BLACK]);
    st->blockersForKing[BLACK] = slider_blockers(pieces(WHITE), king_square(BLACK), st->pinners[WHITE]);
    const Square ksq = king_square(~sideToMove);
    st->checkSquares[PAWN] = pawn_attacks(~sideToMove, ksq);
    st->checkSquares[KNIGHT] = knight_attacks(ksq);
    st->checkSquares[BISHOP] = bishop_attacks(ksq, pieces());
    st->checkSquares[ROOK] = rook_attacks(ksq, pieces());
    st->checkSquares[QUEEN] = st->checkSquares[BISHOP] | st->checkSquares[ROOK];
    st->checkSquares[KING] = 0;
}

void Position::set_state() {
    st->key = st->pawnKey = st->materialKey = 0;
    st->nonPawnMaterial[WHITE] = st->nonPawnMaterial[BLACK] = 0;
    st->checkersBB = attackers_to(king_square(sideToMove)) & pieces(~sideToMove);
    st->capturedPiece = NO_PIECE;
    st->repetition = 0;
    st->pliesFromNull = 0;
    st->previous = nullptr;
    st->dirty.count = 0;
    set_check_info();

    for (Bitboard b = pieces(); b;) {
        const Square s = pop_lsb(b);
        const Piece pc = piece_on(s);
        st->key ^= Zobrist::psq[pc][s];
        if (type_of(pc) == PAWN) st->pawnKey ^= Zobrist::psq[pc][s];
        else if (type_of(pc) != KING) st->nonPawnMaterial[color_of(pc)] += PieceValueMg[type_of(pc)];
    }
    if (st->epSquare != SQ_NONE) st->key ^= Zobrist::enpassant[file_of(st->epSquare)];
    if (sideToMove == BLACK) st->key ^= Zobrist::side;
    st->key ^= Zobrist::castling[st->castlingRights];
    for (int pc = 0; pc < NO_PIECE; ++pc)
        for (int cnt = 0; cnt < pieceCount[pc]; ++cnt) st->materialKey ^= Zobrist::psq[pc][cnt];
}

Key Position::compute_key() const {
    Key k = 0;
    for (Bitboard b = pieces(); b;) {
        const Square s = pop_lsb(b);
        k ^= Zobrist::psq[piece_on(s)][s];
    }
    if (st->epSquare != SQ_NONE) k ^= Zobrist::enpassant[file_of(st->epSquare)];
    if (sideToMove == BLACK) k ^= Zobrist::side;
    k ^= Zobrist::castling[st->castlingRights];
    return k;
}

std::string Position::fen() const {
    std::ostringstream ss;
    for (int r = 7; r >= 0; --r) {
        int emptyCnt = 0;
        for (int f = 0; f <= 7; ++f) {
            const Piece pc = piece_on(make_square(f, r));
            if (pc == NO_PIECE) {
                ++emptyCnt;
            } else {
                if (emptyCnt) ss << emptyCnt;
                emptyCnt = 0;
                ss << PieceChars[pc];
            }
        }
        if (emptyCnt) ss << emptyCnt;
        if (r > 0) ss << '/';
    }
    ss << (sideToMove == WHITE ? " w " : " b ");
    if (can_castle(WHITE_OO)) ss << 'K';
    if (can_castle(WHITE_OOO)) ss << 'Q';
    if (can_castle(BLACK_OO)) ss << 'k';
    if (can_castle(BLACK_OOO)) ss << 'q';
    if (!can_castle(ANY_CASTLING)) ss << '-';
    ss << ' ' << (ep_square() == SQ_NONE ? "-" : square_to_string(ep_square())) << ' ' << st->rule50 << ' '
       << 1 + (gamePly - (sideToMove == BLACK)) / 2;
    return ss.str();
}

std::string Position::pretty() const {
    std::ostringstream ss;
    ss << "\n +---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        for (int f = 0; f <= 7; ++f) {
            const Piece pc = piece_on(make_square(f, r));
            ss << " | " << (pc == NO_PIECE ? ' ' : PieceChars[pc]);
        }
        ss << " | " << (r + 1) << "\n +---+---+---+---+---+---+---+---+\n";
    }
    ss << "   a   b   c   d   e   f   g   h\n\nFen: " << fen() << "\nKey: " << std::hex << std::uppercase
       << std::setfill('0') << std::setw(16) << st->key << std::dec << "\nCheckers:";
    for (Bitboard b = checkers(); b;) ss << ' ' << square_to_string(pop_lsb(b));
    ss << '\n';
    return ss.str();
}

// ------------------------------------------------------------------ attacks / legality

Bitboard Position::slider_blockers(Bitboard sliders, Square s, Bitboard& pinnersOut) const {
    Bitboard blockers = 0;
    pinnersOut = 0;
    Bitboard snipers = ((PseudoAttacks[ROOK][s] & pieces(QUEEN, ROOK)) | (PseudoAttacks[BISHOP][s] & pieces(QUEEN, BISHOP))) & sliders;
    const Bitboard occupancy = pieces() ^ snipers;
    while (snipers) {
        const Square sniperSq = pop_lsb(snipers);
        const Bitboard b = between_bb(s, sniperSq) & ~square_bb(sniperSq) & occupancy;
        if (b && !more_than_one(b)) {
            blockers |= b;
            if (b & pieces(color_of(piece_on(s)))) pinnersOut |= square_bb(sniperSq);
        }
    }
    return blockers;
}

bool Position::legal(Move m) const {
    const Color us = sideToMove;
    const Square from = from_sq(m), to = to_sq(m);
    const Square ksq = king_square(us);

    if (move_type(m) == EN_PASSANT) {
        const Square capsq = to - pawn_push(us);
        const Bitboard occupied = (pieces() ^ square_bb(from) ^ square_bb(capsq)) | square_bb(to);
        return !(rook_attacks(ksq, occupied) & pieces(~us, QUEEN, ROOK)) &&
               !(bishop_attacks(ksq, occupied) & pieces(~us, QUEEN, BISHOP));
    }

    if (move_type(m) == CASTLING) {
        if (in_check()) return false;
        const Direction step = to > from ? WEST : EAST;
        for (Square s = to; s != from; s = s + step)
            if (attackers_to(s) & pieces(~us)) return false;
        return true;
    }

    if (type_of(piece_on(from)) == KING) return !(attackers_to(to, pieces() ^ square_bb(from)) & pieces(~us));

    return !(blockers_for_king(us) & square_bb(from)) || aligned(from, to, ksq);
}

bool Position::pseudo_legal(Move m) const {
    const Color us = sideToMove;
    const Square from = from_sq(m), to = to_sq(m);
    const Piece pc = moved_piece(m);

    if (m == MOVE_NONE || m == MOVE_NULL) return false;

    if (move_type(m) != NORMAL) return MoveList<LEGAL>(*this).contains(m);

    if (promotion_type(m) != KNIGHT) return false;  // promotion bits must be clear
    if (pc == NO_PIECE || color_of(pc) != us) return false;
    if (pieces(us) & square_bb(to)) return false;

    if (type_of(pc) == PAWN) {
        if ((Rank8BB | Rank1BB) & square_bb(to)) return false;
        const bool isCapture = pawn_attacks(us, from) & pieces(~us) & square_bb(to);
        const bool isPush = (from + pawn_push(us) == to) && empty(to);
        const bool isDouble = (from + pawn_push(us) + pawn_push(us) == to) && relative_rank(us, from) == RANK_2 &&
                              empty(to) && empty(to - pawn_push(us));
        if (!isCapture && !isPush && !isDouble) return false;
    } else if (!(attacks_bb(type_of(pc), from, pieces()) & square_bb(to))) {
        return false;
    }

    if (checkers()) {
        if (type_of(pc) != KING) {
            if (more_than_one(checkers())) return false;
            if (!(between_bb(king_square(us), lsb(checkers())) & square_bb(to))) return false;
        } else if (attackers_to(to, pieces() ^ square_bb(from)) & pieces(~us)) {
            return false;
        }
    }
    return true;
}

bool Position::gives_check(Move m) const {
    const Color us = sideToMove;
    const Square from = from_sq(m), to = to_sq(m);
    const Square ksq = king_square(~us);

    if (check_squares(type_of(piece_on(from))) & square_bb(to)) return true;

    if ((blockers_for_king(~us) & square_bb(from)) && !aligned(from, to, ksq)) return true;

    switch (move_type(m)) {
        case NORMAL: return false;
        case PROMOTION: return attacks_bb(promotion_type(m), to, pieces() ^ square_bb(from)) & square_bb(ksq);
        case EN_PASSANT: {
            const Square capsq = make_square(file_of(to), rank_of(from));
            const Bitboard b = (pieces() ^ square_bb(from) ^ square_bb(capsq)) | square_bb(to);
            return (rook_attacks(ksq, b) & pieces(us, QUEEN, ROOK)) | (bishop_attacks(ksq, b) & pieces(us, QUEEN, BISHOP));
        }
        default: {  // CASTLING
            const bool kingSide = to > from;
            const Square rfrom = relative_square(us, kingSide ? SQ_H1 : SQ_A1);
            const Square rto = relative_square(us, kingSide ? SQ_F1 : SQ_D1);
            const Bitboard occ = (pieces() ^ square_bb(from) ^ square_bb(rfrom)) | square_bb(to) | square_bb(rto);
            return rook_attacks(rto, occ) & square_bb(ksq);
        }
    }
}

// ------------------------------------------------------------------ make / unmake

namespace {
inline void add_dirty(nnue::DirtyPiece& dp, Piece pc, Square from, Square to) {
    dp.piece[dp.count] = pc;
    dp.from[dp.count] = from;
    dp.to[dp.count] = to;
    ++dp.count;
}
}  // namespace

void Position::do_move(Move m, StateInfo& newSt) {
    Key k = st->key ^ Zobrist::side;

    std::memcpy(static_cast<void*>(&newSt), st, offsetof(StateInfo, key));
    newSt.previous = st;
    st = &newSt;
    st->dirty.count = 0;
    st->accumulator.computed[WHITE] = st->accumulator.computed[BLACK] = false;

    ++gamePly;
    ++st->rule50;
    ++st->pliesFromNull;

    const Color us = sideToMove, them = ~us;
    const Square from = from_sq(m);
    Square to = to_sq(m);
    const Piece pc = piece_on(from);
    Piece captured = move_type(m) == EN_PASSANT ? make_piece(them, PAWN) : piece_on(to);

    if (move_type(m) == CASTLING) {
        Square rfrom, rto;
        do_castling<true>(us, from, to, rfrom, rto);
        const Piece rook = make_piece(us, ROOK);
        k ^= Zobrist::psq[rook][rfrom] ^ Zobrist::psq[rook][rto];
        captured = NO_PIECE;
    }

    if (captured != NO_PIECE) {
        Square capsq = to;
        if (type_of(captured) == PAWN) {
            if (move_type(m) == EN_PASSANT) capsq = to - pawn_push(us);
            st->pawnKey ^= Zobrist::psq[captured][capsq];
        } else {
            st->nonPawnMaterial[them] -= PieceValueMg[type_of(captured)];
        }
        add_dirty(st->dirty, captured, capsq, SQ_NONE);
        remove_piece(capsq);
        k ^= Zobrist::psq[captured][capsq];
        st->materialKey ^= Zobrist::psq[captured][pieceCount[captured]];
        st->rule50 = 0;
    }

    k ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];

    if (st->epSquare != SQ_NONE) {
        k ^= Zobrist::enpassant[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }

    if (st->castlingRights && (castlingRightsMask[from] | castlingRightsMask[to])) {
        k ^= Zobrist::castling[st->castlingRights];
        st->castlingRights &= ~(castlingRightsMask[from] | castlingRightsMask[to]);
        k ^= Zobrist::castling[st->castlingRights];
    }

    if (move_type(m) != CASTLING) {
        add_dirty(st->dirty, pc, from, to);
        move_piece(from, to);
    }

    if (type_of(pc) == PAWN) {
        if ((int(to) ^ int(from)) == 16 && (pawn_attacks(us, to - pawn_push(us)) & pieces(them, PAWN))) {
            st->epSquare = to - pawn_push(us);
            k ^= Zobrist::enpassant[file_of(st->epSquare)];
        } else if (move_type(m) == PROMOTION) {
            const Piece promotion = make_piece(us, promotion_type(m));
            remove_piece(to);
            put_piece(promotion, to);
            // the pawn disappears on `to`, the promoted piece appears there
            st->dirty.to[st->dirty.count - 1] = SQ_NONE;
            add_dirty(st->dirty, promotion, SQ_NONE, to);
            k ^= Zobrist::psq[pc][to] ^ Zobrist::psq[promotion][to];
            st->pawnKey ^= Zobrist::psq[pc][to];
            st->materialKey ^= Zobrist::psq[promotion][pieceCount[promotion] - 1] ^ Zobrist::psq[pc][pieceCount[pc]];
            st->nonPawnMaterial[us] += PieceValueMg[promotion_type(m)];
        }
        st->pawnKey ^= Zobrist::psq[pc][from] ^ Zobrist::psq[pc][to];
        st->rule50 = 0;
    }

    st->capturedPiece = captured;
    st->key = k;
    st->checkersBB = attackers_to(king_square(them)) & pieces(us);
    sideToMove = them;
    set_check_info();

    // Repetition: distance to the previous occurrence (negative = 3-fold)
    st->repetition = 0;
    const int end = std::min(st->rule50, st->pliesFromNull);
    if (end >= 4) {
        StateInfo* stp = st->previous->previous;
        for (int i = 4; i <= end; i += 2) {
            stp = stp->previous->previous;
            if (stp->key == st->key) {
                st->repetition = stp->repetition ? -i : i;
                break;
            }
        }
    }
}

void Position::undo_move(Move m) {
    sideToMove = ~sideToMove;
    const Color us = sideToMove;
    const Square from = from_sq(m);
    Square to = to_sq(m);

    if (move_type(m) == PROMOTION) {
        remove_piece(to);
        put_piece(make_piece(us, PAWN), to);
    }

    if (move_type(m) == CASTLING) {
        Square rfrom, rto;
        do_castling<false>(us, from, to, rfrom, rto);
    } else {
        move_piece(to, from);
        if (st->capturedPiece != NO_PIECE) {
            Square capsq = to;
            if (move_type(m) == EN_PASSANT) capsq = to - pawn_push(us);
            put_piece(st->capturedPiece, capsq);
        }
    }

    st = st->previous;
    --gamePly;
}

template <bool Do>
void Position::do_castling(Color us, Square from, Square& to, Square& rfrom, Square& rto) {
    const bool kingSide = to > from;
    rfrom = relative_square(us, kingSide ? SQ_H1 : SQ_A1);
    rto = relative_square(us, kingSide ? SQ_F1 : SQ_D1);
    const Square kto = relative_square(us, kingSide ? SQ_G1 : SQ_C1);
    const Piece king = make_piece(us, KING), rook = make_piece(us, ROOK);

    if constexpr (Do) {
        add_dirty(st->dirty, king, from, kto);
        add_dirty(st->dirty, rook, rfrom, rto);
    }
    remove_piece(Do ? from : kto);
    remove_piece(Do ? rfrom : rto);
    put_piece(king, Do ? kto : from);
    put_piece(rook, Do ? rto : rfrom);
    to = kto;
}

void Position::do_null_move(StateInfo& newSt) {
    std::memcpy(static_cast<void*>(&newSt), st, offsetof(StateInfo, accumulator));
    newSt.previous = st;
    st = &newSt;
    st->dirty.count = 0;
    st->accumulator.computed[WHITE] = st->accumulator.computed[BLACK] = false;

    if (st->epSquare != SQ_NONE) {
        st->key ^= Zobrist::enpassant[file_of(st->epSquare)];
        st->epSquare = SQ_NONE;
    }
    st->key ^= Zobrist::side;
    ++st->rule50;
    st->pliesFromNull = 0;
    st->capturedPiece = NO_PIECE;
    sideToMove = ~sideToMove;
    st->checkersBB = 0;
    set_check_info();
    st->repetition = 0;
}

void Position::undo_null_move() {
    st = st->previous;
    sideToMove = ~sideToMove;
}

Key Position::key_after(Move m) const {
    const Square from = from_sq(m), to = to_sq(m);
    const Piece pc = piece_on(from), captured = piece_on(to);
    Key k = st->key ^ Zobrist::side;
    if (captured != NO_PIECE) k ^= Zobrist::psq[captured][to];
    return k ^ Zobrist::psq[pc][to] ^ Zobrist::psq[pc][from];
}

// ------------------------------------------------------------------ SEE

bool Position::see_ge(Move m, Value threshold) const {
    if (move_type(m) != NORMAL) return VALUE_ZERO >= threshold;

    const Square from = from_sq(m), to = to_sq(m);
    int swap = SeeValue[type_of(piece_on(to))] - threshold;
    if (swap < 0) return false;
    swap = SeeValue[type_of(piece_on(from))] - swap;
    if (swap <= 0) return true;

    Bitboard occupied = pieces() ^ square_bb(from) ^ square_bb(to);
    Color stm = sideToMove;
    Bitboard attackers = attackers_to(to, occupied);
    Bitboard stmAttackers, bb;
    int res = 1;

    while (true) {
        stm = ~stm;
        attackers &= occupied;
        if (!(stmAttackers = attackers & pieces(stm))) break;
        // pinned pieces cannot take part while their pinner is still on the board
        if (pinners(~stm) & occupied) {
            stmAttackers &= ~blockers_for_king(stm);
            if (!stmAttackers) break;
        }
        res ^= 1;
        if ((bb = stmAttackers & pieces(PAWN))) {
            if ((swap = SeeValue[PAWN] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= bishop_attacks(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(KNIGHT))) {
            if ((swap = SeeValue[KNIGHT] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
        } else if ((bb = stmAttackers & pieces(BISHOP))) {
            if ((swap = SeeValue[BISHOP] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= bishop_attacks(to, occupied) & pieces(BISHOP, QUEEN);
        } else if ((bb = stmAttackers & pieces(ROOK))) {
            if ((swap = SeeValue[ROOK] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= rook_attacks(to, occupied) & pieces(ROOK, QUEEN);
        } else if ((bb = stmAttackers & pieces(QUEEN))) {
            if ((swap = SeeValue[QUEEN] - swap) < res) break;
            occupied ^= square_bb(lsb(bb));
            attackers |= (bishop_attacks(to, occupied) & pieces(BISHOP, QUEEN)) | (rook_attacks(to, occupied) & pieces(ROOK, QUEEN));
        } else {
            // King: it may only capture if the opponent has no attackers left
            return (attackers & ~pieces(stm)) ? res ^ 1 : res;
        }
    }
    return bool(res);
}

// ------------------------------------------------------------------ draws

bool Position::is_repetition_draw(int ply) const {
    return st->repetition && st->repetition < ply;
}

bool Position::is_draw(int ply) const {
    if (st->rule50 > 99 && (!checkers() || MoveList<LEGAL>(*this).size())) return true;
    return is_repetition_draw(ply);
}

bool Position::has_repeated() const {
    StateInfo* stc = st;
    int end = std::min(st->rule50, st->pliesFromNull);
    while (end-- >= 4) {
        if (stc->repetition) return true;
        stc = stc->previous;
    }
    return false;
}

bool Position::insufficient_material() const {
    if (pieces(PAWN) || pieces(ROOK) || pieces(QUEEN)) return false;
    const int minors = popcount(pieces(KNIGHT) | pieces(BISHOP));
    if (minors <= 1) return true;
    // only bishops, all on squares of the same color
    if (!pieces(KNIGHT)) {
        const Bitboard bishops = pieces(BISHOP);
        return !(bishops & DarkSquares) || !(bishops & ~DarkSquares);
    }
    return false;
}

bool Position::opposite_bishops() const {
    if (count(WHITE, BISHOP) != 1 || count(BLACK, BISHOP) != 1) return false;
    const Square a = lsb(pieces(WHITE, BISHOP)), b = lsb(pieces(BLACK, BISHOP));
    return bool(square_bb(a) & DarkSquares) != bool(square_bb(b) & DarkSquares);
}

// ------------------------------------------------------------------ move strings

std::string Position::move_to_uci(Move m) {
    if (m == MOVE_NONE || m == MOVE_NULL) return "0000";
    std::string s = square_to_string(from_sq(m)) + square_to_string(to_sq(m));
    if (move_type(m) == PROMOTION) s += "pnbrqk"[promotion_type(m)];
    return s;
}

Move Position::parse_uci_move(const std::string& str) const {
    std::string s = str;
    if (s.size() == 5) s[4] = char(std::tolower(static_cast<unsigned char>(s[4])));
    for (const auto& m : MoveList<LEGAL>(*this))
        if (move_to_uci(m) == s) return m;
    return MOVE_NONE;
}

// ------------------------------------------------------------------ validation

bool Position::pos_is_ok(std::string* failure) const {
    auto fail = [&](const char* why) {
        if (failure) *failure = why;
        return false;
    };
    if (count(WHITE, KING) != 1 || count(BLACK, KING) != 1) return fail("king count");
    if (attackers_to(king_square(~sideToMove)) & pieces(sideToMove)) return fail("side not to move in check");
    if (pieces(WHITE) & pieces(BLACK)) return fail("color overlap");
    Bitboard all = 0;
    for (int pt = PAWN; pt <= KING; ++pt) all |= pieces(PieceType(pt));
    if (all != pieces()) return fail("type union");
    for (int s = 0; s < 64; ++s) {
        const Piece pc = board[s];
        if (pc == NO_PIECE) {
            if (pieces() & square_bb(Square(s))) return fail("board/bitboard mismatch (empty)");
        } else if (!(pieces(color_of(pc), type_of(pc)) & square_bb(Square(s)))) {
            return fail("board/bitboard mismatch");
        }
    }
    for (int pc = 0; pc < NO_PIECE; ++pc)
        if (pieceCount[pc] != popcount(pieces(color_of(Piece(pc)), type_of(Piece(pc))))) return fail("piece count");
    if (compute_key() != st->key) return fail("zobrist key");
    return true;
}

}  // namespace phr
