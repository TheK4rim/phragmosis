// phragmosis — board representation
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "accumulator.h"
#include "bitboard.h"
#include "types.h"

namespace phr {

namespace Zobrist {
extern Key psq[PIECE_NB][SQUARE_NB];
extern Key enpassant[8];
extern Key castling[CASTLING_RIGHT_NB];
extern Key side;
}  // namespace Zobrist

// Per-ply state. Fields above `key` are copied when a move is made, the rest
// is recomputed.
struct StateInfo {
    Key pawnKey;
    Key materialKey;
    Value nonPawnMaterial[COLOR_NB];
    int castlingRights;
    int rule50;
    int pliesFromNull;
    Square epSquare;

    // --- not copied ---
    Key key;
    Bitboard checkersBB;
    Bitboard blockersForKing[COLOR_NB];
    Bitboard pinners[COLOR_NB];
    Bitboard checkSquares[PIECE_TYPE_NB];
    Piece capturedPiece;
    int repetition;
    StateInfo* previous;
    nnue::DirtyPiece dirty;
    nnue::Accumulator accumulator;
};

class Position {
   public:
    static void init();

    Position() = default;
    Position(const Position&) = default;
    Position& operator=(const Position&) = default;

    // FEN
    Position& set(const std::string& fen, StateInfo* si);
    std::string fen() const;
    std::string pretty() const;

    // Board queries
    Bitboard pieces() const { return byTypeBB[PIECE_TYPE_NB]; }
    Bitboard pieces(PieceType pt) const { return byTypeBB[pt]; }
    Bitboard pieces(PieceType a, PieceType b) const { return byTypeBB[a] | byTypeBB[b]; }
    Bitboard pieces(Color c) const { return byColorBB[c]; }
    Bitboard pieces(Color c, PieceType pt) const { return byColorBB[c] & byTypeBB[pt]; }
    Bitboard pieces(Color c, PieceType a, PieceType b) const { return byColorBB[c] & (byTypeBB[a] | byTypeBB[b]); }
    Piece piece_on(Square s) const { return board[s]; }
    bool empty(Square s) const { return board[s] == NO_PIECE; }
    Piece moved_piece(Move m) const { return board[from_sq(m)]; }
    int count(Color c, PieceType pt) const { return pieceCount[make_piece(c, pt)]; }
    int count(PieceType pt) const { return pieceCount[make_piece(WHITE, pt)] + pieceCount[make_piece(BLACK, pt)]; }
    int count_all() const { return popcount(pieces()); }
    Square king_square(Color c) const { return lsb(pieces(c, KING)); }
    Square ep_square() const { return st->epSquare; }

    // Castling
    int castling_rights() const { return st->castlingRights; }
    bool can_castle(int cr) const { return st->castlingRights & cr; }
    bool castling_impeded(int cr) const { return pieces() & castlingPath[cr]; }
    Square castling_rook_square(int cr) const { return castlingRookSquare[cr]; }

    // Checking
    Bitboard checkers() const { return st->checkersBB; }
    bool in_check() const { return st->checkersBB; }
    Bitboard blockers_for_king(Color c) const { return st->blockersForKing[c]; }
    Bitboard pinners(Color c) const { return st->pinners[c]; }
    Bitboard check_squares(PieceType pt) const { return st->checkSquares[pt]; }

    // Attacks
    Bitboard attackers_to(Square s) const { return attackers_to(s, pieces()); }
    Bitboard attackers_to(Square s, Bitboard occupied) const;
    bool attacked_by(Color c, Square s) const { return attackers_to(s) & pieces(c); }
    Bitboard slider_blockers(Bitboard sliders, Square s, Bitboard& pinners) const;

    // Move properties
    bool legal(Move m) const;
    bool pseudo_legal(Move m) const;
    bool capture(Move m) const;
    bool capture_or_promotion(Move m) const;
    bool gives_check(Move m) const;
    Piece captured_piece() const { return st->capturedPiece; }

    // Making moves
    void do_move(Move m, StateInfo& newSt);
    void undo_move(Move m);
    void do_null_move(StateInfo& newSt);
    void undo_null_move();

    // Static exchange evaluation: is SEE(m) >= threshold?
    bool see_ge(Move m, Value threshold = 0) const;

    // Hashing / state
    Key key() const { return st->key; }
    Key pawn_key() const { return st->pawnKey; }
    Key material_key() const { return st->materialKey; }
    Key key_after(Move m) const;
    Color side_to_move() const { return sideToMove; }
    int game_ply() const { return gamePly; }
    int rule50_count() const { return st->rule50; }
    Value non_pawn_material(Color c) const { return st->nonPawnMaterial[c]; }
    Value non_pawn_material() const { return st->nonPawnMaterial[WHITE] + st->nonPawnMaterial[BLACK]; }
    StateInfo* state() const { return st; }
    void set_state_pointer(StateInfo* s) { st = s; }

    // Draws
    bool is_draw(int ply) const;
    bool is_repetition_draw(int ply) const;
    bool has_repeated() const;
    bool insufficient_material() const;
    bool opposite_bishops() const;

    // Moves to/from strings
    Move parse_uci_move(const std::string& str) const;
    static std::string move_to_uci(Move m);

    // Debug
    bool pos_is_ok(std::string* failure = nullptr) const;
    Key compute_key() const;

   private:
    void set_castling_right(Color c, Square rfrom);
    void set_state();
    void set_check_info();
    void put_piece(Piece pc, Square s);
    void remove_piece(Square s);
    void move_piece(Square from, Square to);
    template <bool Do>
    void do_castling(Color us, Square from, Square& to, Square& rfrom, Square& rto);

    Piece board[SQUARE_NB];
    Bitboard byTypeBB[PIECE_TYPE_NB + 1];  // last entry: all pieces
    Bitboard byColorBB[COLOR_NB];
    int pieceCount[PIECE_NB];
    int castlingRightsMask[SQUARE_NB];
    Square castlingRookSquare[CASTLING_RIGHT_NB];
    Bitboard castlingPath[CASTLING_RIGHT_NB];
    StateInfo* st = nullptr;
    int gamePly = 0;
    Color sideToMove = WHITE;
};

inline Bitboard Position::attackers_to(Square s, Bitboard occupied) const {
    return (pawn_attacks(BLACK, s) & pieces(WHITE, PAWN)) | (pawn_attacks(WHITE, s) & pieces(BLACK, PAWN)) |
           (knight_attacks(s) & pieces(KNIGHT)) | (rook_attacks(s, occupied) & pieces(ROOK, QUEEN)) |
           (bishop_attacks(s, occupied) & pieces(BISHOP, QUEEN)) | (king_attacks(s) & pieces(KING));
}

inline bool Position::capture(Move m) const {
    return (!empty(to_sq(m)) && move_type(m) != CASTLING) || move_type(m) == EN_PASSANT;
}

inline bool Position::capture_or_promotion(Move m) const {
    return capture(m) || move_type(m) == PROMOTION;
}

inline void Position::put_piece(Piece pc, Square s) {
    board[s] = pc;
    byTypeBB[PIECE_TYPE_NB] |= square_bb(s);
    byTypeBB[type_of(pc)] |= square_bb(s);
    byColorBB[color_of(pc)] |= square_bb(s);
    pieceCount[pc]++;
}

inline void Position::remove_piece(Square s) {
    const Piece pc = board[s];
    byTypeBB[PIECE_TYPE_NB] ^= square_bb(s);
    byTypeBB[type_of(pc)] ^= square_bb(s);
    byColorBB[color_of(pc)] ^= square_bb(s);
    board[s] = NO_PIECE;
    pieceCount[pc]--;
}

inline void Position::move_piece(Square from, Square to) {
    const Piece pc = board[from];
    const Bitboard fromTo = square_bb(from) | square_bb(to);
    byTypeBB[PIECE_TYPE_NB] ^= fromTo;
    byTypeBB[type_of(pc)] ^= fromTo;
    byColorBB[color_of(pc)] ^= fromTo;
    board[from] = NO_PIECE;
    board[to] = pc;
}

// Game history helper: owns the StateInfo chain for a game.
struct GameStates {
    std::vector<std::unique_ptr<StateInfo>> states;
    StateInfo* push() {
        states.push_back(std::make_unique<StateInfo>());
        return states.back().get();
    }
    void clear() { states.clear(); }
};

constexpr const char* StartFEN = "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1";

}  // namespace phr
