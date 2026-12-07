// phragmosis — handcrafted evaluation
// SPDX-License-Identifier: GPL-3.0-or-later
//
// A classical tapered evaluation. It is used on its own when no neural network
// is loaded, to bootstrap the first self-play training data, and to provide
// human-readable evaluation terms for explanations. When the NNUE is active
// the search uses the network output only (no blending), so handcrafted terms
// are never double counted.
#include "eval.h"

#include <algorithm>
#include <cstring>
#include <iomanip>
#include <sstream>

#include "bitboard.h"
#include "nnue.h"
#include "position.h"

namespace phr {

namespace Eval {

namespace {

// clang-format off
// Piece-square tables in visual order (rank 8 first) from white's point of view.
constexpr int PawnMg[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
     40,  45,  50,  55,  55,  50,  45,  40,
     12,  18,  25,  32,  32,  25,  18,  12,
      2,   6,  12,  22,  22,  12,   6,   2,
     -4,   0,   8,  18,  18,   6,   0,  -4,
     -6,  -2,   2,   6,   6,  -2,  -2,  -6,
     -8,  -2,  -6, -14, -14,   4,   6,  -6,
      0,   0,   0,   0,   0,   0,   0,   0 };
constexpr int PawnEg[64] = {
      0,   0,   0,   0,   0,   0,   0,   0,
     45,  45,  40,  35,  35,  40,  45,  45,
     25,  25,  20,  16,  16,  20,  25,  25,
     10,  10,   6,   2,   2,   6,  10,  10,
      2,   2,   0,  -2,  -2,   0,   2,   2,
     -2,  -2,  -2,   0,   0,  -2,  -2,  -2,
     -2,  -2,   0,   0,   0,   0,  -2,  -2,
      0,   0,   0,   0,   0,   0,   0,   0 };
constexpr int KnightMg[64] = {
    -60, -30, -20, -15, -15, -20, -30, -60,
    -30, -15,   0,   5,   5,   0, -15, -30,
    -15,   5,  15,  20,  20,  15,   5, -15,
    -10,  10,  20,  28,  28,  20,  10, -10,
    -10,   5,  18,  25,  25,  18,   5, -10,
    -20,   0,  12,  15,  15,  12,   0, -20,
    -30, -15,   0,   5,   5,   0, -15, -30,
    -55, -25, -20, -15, -15, -20, -25, -55 };
constexpr int KnightEg[64] = {
    -40, -25, -15, -10, -10, -15, -25, -40,
    -25, -10,   0,   5,   5,   0, -10, -25,
    -15,   0,  10,  15,  15,  10,   0, -15,
    -10,   5,  15,  20,  20,  15,   5, -10,
    -10,   5,  15,  20,  20,  15,   5, -10,
    -15,   0,  10,  12,  12,  10,   0, -15,
    -25, -10,   0,   5,   5,   0, -10, -25,
    -40, -25, -15, -10, -10, -15, -25, -40 };
constexpr int BishopMg[64] = {
    -20, -10, -10, -10, -10, -10, -10, -20,
    -10,   0,   0,   0,   0,   0,   0, -10,
    -10,   0,   5,  10,  10,   5,   0, -10,
     -5,   5,   8,  12,  12,   8,   5,  -5,
     -5,   8,  10,  12,  12,  10,   8,  -5,
     -5,  10,  10,  10,  10,  10,  10,  -5,
     -5,  12,   5,   5,   5,   5,  12,  -5,
    -20, -10, -12, -10, -10, -12, -10, -20 };
constexpr int BishopEg[64] = {
    -15, -10,  -8,  -5,  -5,  -8, -10, -15,
    -10,  -4,   0,   2,   2,   0,  -4, -10,
     -8,   0,   5,   7,   7,   5,   0,  -8,
     -5,   2,   7,  10,  10,   7,   2,  -5,
     -5,   2,   7,  10,  10,   7,   2,  -5,
     -8,   0,   5,   7,   7,   5,   0,  -8,
    -10,  -4,   0,   2,   2,   0,  -4, -10,
    -15, -10,  -8,  -5,  -5,  -8, -10, -15 };
constexpr int RookMg[64] = {
      5,   8,  10,  12,  12,  10,   8,   5,
     15,  20,  20,  22,  22,  20,  20,  15,
     -5,   0,   2,   4,   4,   2,   0,  -5,
     -8,  -4,   0,   2,   2,   0,  -4,  -8,
    -10,  -6,  -2,   0,   0,  -2,  -6, -10,
    -12,  -6,  -2,   0,   0,  -2,  -6, -12,
    -14,  -8,  -2,   0,   0,  -2,  -8, -14,
     -6,  -4,   2,   8,   8,   4,  -4,  -6 };
constexpr int RookEg[64] = {
      8,   8,   8,   8,   8,   8,   8,   8,
     12,  12,  12,  12,  12,  12,  12,  12,
      4,   4,   4,   4,   4,   4,   4,   4,
      2,   2,   2,   2,   2,   2,   2,   2,
      0,   0,   0,   0,   0,   0,   0,   0,
     -2,  -2,  -2,  -2,  -2,  -2,  -2,  -2,
     -4,  -4,  -4,  -4,  -4,  -4,  -4,  -4,
     -6,  -4,  -2,   0,   0,  -2,  -4,  -6 };
constexpr int QueenMg[64] = {
    -20, -10, -10,  -5,  -5, -10, -10, -20,
    -10,  -5,   0,   0,   0,   0,  -5, -10,
    -10,   0,   5,   5,   5,   5,   0, -10,
     -5,   0,   5,   5,   5,   5,   0,  -5,
     -5,   0,   5,   5,   5,   5,   0,  -5,
    -10,   2,   5,   5,   5,   5,   0, -10,
    -10,   0,   4,   2,   2,   0,   0, -10,
    -20, -10, -10,   0,  -5, -10, -10, -20 };
constexpr int QueenEg[64] = {
    -25, -15, -10,  -5,  -5, -10, -15, -25,
    -15,  -5,   0,   5,   5,   0,  -5, -15,
    -10,   0,  10,  12,  12,  10,   0, -10,
     -5,   5,  12,  18,  18,  12,   5,  -5,
     -5,   5,  12,  18,  18,  12,   5,  -5,
    -10,   0,  10,  12,  12,  10,   0, -10,
    -15,  -5,   0,   5,   5,   0,  -5, -15,
    -25, -15, -10,  -5,  -5, -10, -15, -25 };
constexpr int KingMg[64] = {
    -60, -60, -60, -60, -60, -60, -60, -60,
    -50, -50, -50, -50, -50, -50, -50, -50,
    -40, -40, -45, -50, -50, -45, -40, -40,
    -35, -40, -45, -50, -50, -45, -40, -35,
    -25, -30, -35, -45, -45, -35, -30, -25,
    -10, -15, -20, -25, -25, -20, -15, -10,
     10,  10,  -5, -15, -15,  -5,  10,  10,
     20,  32,  12, -10,   0, -10,  32,  20 };
constexpr int KingEg[64] = {
    -50, -30, -20, -15, -15, -20, -30, -50,
    -25, -10,   0,   5,   5,   0, -10, -25,
    -15,   5,  15,  20,  20,  15,   5, -15,
    -10,  10,  22,  30,  30,  22,  10, -10,
    -10,  10,  22,  30,  30,  22,  10, -10,
    -15,   5,  15,  20,  20,  15,   5, -15,
    -25, -10,   0,   5,   5,   0, -10, -25,
    -50, -30, -20, -15, -15, -20, -30, -50 };

constexpr int MobilityMg[4][28] = {
    {-40, -25, -10, -2, 5, 12, 18, 22, 25},
    {-35, -20, -8, 0, 8, 15, 20, 25, 28, 31, 34, 36, 38, 40},
    {-30, -18, -8, -3, 0, 4, 8, 12, 16, 19, 22, 24, 26, 28, 30},
    {-20, -14, -9, -5, -2, 1, 4, 7, 9, 11, 13, 15, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 28, 29, 29, 30}};
constexpr int MobilityEg[4][28] = {
    {-50, -30, -15, -5, 5, 12, 18, 22, 24},
    {-45, -28, -12, -2, 8, 16, 22, 28, 32, 36, 39, 42, 44, 46},
    {-50, -25, -8, 5, 15, 24, 32, 40, 46, 52, 57, 61, 64, 66, 68},
    {-35, -25, -16, -9, -3, 3, 8, 13, 18, 22, 26, 30, 33, 36, 39, 42, 44, 46, 48, 50, 51, 52, 53, 54, 54, 55, 55, 56}};
// clang-format on

constexpr int PieceValueMgT[PIECE_TYPE_NB] = {PawnValueMg, KnightValueMg, BishopValueMg, RookValueMg, QueenValueMg, 0};
constexpr int PieceValueEgT[PIECE_TYPE_NB] = {PawnValueEg, KnightValueEg, BishopValueEg, RookValueEg, QueenValueEg, 0};
constexpr int PhaseWeight[PIECE_TYPE_NB] = {0, 1, 1, 2, 4, 0};

// Pawn structure
constexpr Score Doubled = S(10, 40);
constexpr Score Isolated = S(7, 14);
constexpr Score Backward = S(7, 18);
constexpr Score WeakUnopposed = S(9, 18);
constexpr int ConnectedBonus[8] = {0, 4, 6, 9, 16, 40, 70, 0};

// Pieces
constexpr Score BishopPair = S(30, 55);
constexpr Score BishopPawns = S(2, 5);
constexpr Score LongDiagonalBishop = S(30, 0);
constexpr Score OutpostBonus[2] = {S(35, 20), S(20, 10)};  // knight, bishop
constexpr Score ReachableOutpost = S(20, 5);
constexpr Score MinorBehindPawn = S(12, 2);
constexpr Score RookOnFile[2] = {S(14, 6), S(30, 12)};  // semi-open, open
constexpr Score RookOnSeventh = S(10, 25);
constexpr Score KingProtector = S(5, 5);

// Threats
constexpr Score ThreatByMinor[PIECE_TYPE_NB] = {S(4, 20), S(35, 25), S(40, 30), S(55, 80), S(50, 100), S(0, 0)};
constexpr Score ThreatByRook[PIECE_TYPE_NB] = {S(2, 25), S(25, 40), S(25, 40), S(0, 20), S(45, 25), S(0, 0)};
constexpr Score ThreatByKing = S(15, 50);
constexpr Score Hanging = S(45, 25);
constexpr Score ThreatBySafePawn = S(110, 60);
constexpr Score ThreatByPawnPush = S(30, 25);

// Passed pawns, by relative rank
constexpr Score PassedRank[8] = {S(0, 0), S(5, 18), S(10, 21), S(11, 27), S(40, 48), S(110, 115), S(180, 175), S(0, 0)};

// King safety
constexpr int KingAttackWeights[PIECE_TYPE_NB] = {0, 70, 45, 40, 15, 0};
constexpr int ShelterStrength[8] = {-35, 0, 40, 28, 12, 0, -5, 0};
constexpr int UnblockedStorm[8] = {0, 0, 50, 45, 25, 10, 0, 0};
constexpr int BlockedStorm[8] = {0, 0, 0, 30, 10, 0, 0, 0};

constexpr Bitboard CenterFiles = FileCBB | FileDBB | FileEBB | FileFBB;
constexpr Bitboard QueenSide = FileABB | FileBBB | FileCBB | FileDBB;
constexpr Bitboard KingSide = FileEBB | FileFBB | FileGBB | FileHBB;

Score PSQ[PIECE_NB][SQUARE_NB];

template <Color C>
constexpr Bitboard pawn_double_attacks(Bitboard b) {
    return C == WHITE ? shift<NORTH_WEST>(b) & shift<NORTH_EAST>(b) : shift<SOUTH_WEST>(b) & shift<SOUTH_EAST>(b);
}

// ------------------------------------------------------------------ pawns

template <Color Us>
Score evaluate_pawns(const Position& pos, PawnEntry* e) {
    constexpr Color Them = ~Us;
    constexpr Direction Up = Us == WHITE ? NORTH : SOUTH;
    const Bitboard ourPawns = pos.pieces(Us, PAWN);
    const Bitboard theirPawns = pos.pieces(Them, PAWN);
    Score score = SCORE_ZERO;

    e->passed[Us] = 0;
    e->attacks[Us] = pawn_attacks_bb<Us>(ourPawns);
    e->attackSpan[Us] = 0;
    e->blocked += popcount(shift<Up>(ourPawns) & (theirPawns | pawn_double_attacks<Them>(theirPawns)));

    for (Bitboard b = ourPawns; b;) {
        const Square s = pop_lsb(b);
        const Rank r = relative_rank(Us, s);
        e->attackSpan[Us] |= pawn_attack_span(Us, s);

        const Bitboard opposed = theirPawns & forward_file_bb(Us, s);
        const Bitboard stoppers = theirPawns & passed_pawn_span(Us, s);
        const Bitboard lever = theirPawns & pawn_attacks(Us, s);
        const Bitboard doubled = ourPawns & square_bb(s - Up);
        const Bitboard neighbours = ourPawns & adjacent_files_bb(s);
        const Bitboard phalanx = neighbours & rank_bb(s);
        const Bitboard support = neighbours & rank_bb(s - Up);
        const bool backward = !(neighbours & forward_ranks_bb(Them, s + Up)) && (theirPawns & pawn_attacks(Us, s + Up)) && !lever;

        if (!stoppers && !(ourPawns & forward_file_bb(Us, s))) e->passed[Us] |= square_bb(s);

        if (support | phalanx) {
            const int v = ConnectedBonus[r] * (2 + bool(phalanx) - bool(opposed)) + 15 * popcount(support);
            score += S(v, v * (int(r) - 2) / 4);
        } else if (!neighbours) {
            score -= Isolated + (opposed ? SCORE_ZERO : WeakUnopposed);
        } else if (backward) {
            score -= Backward + (opposed ? SCORE_ZERO : WeakUnopposed);
        }
        if (!support && doubled) score -= Doubled;
    }
    return score;
}

PawnEntry* probe_pawns(const Position& pos, PawnTable& table) {
    const Key key = pos.pawn_key();
    PawnEntry* e = table.probe(key);
    if (e->key == key && key != 0) return e;
    e->key = key;
    e->blocked = 0;
    e->scores[WHITE] = evaluate_pawns<WHITE>(pos, e);
    e->scores[BLACK] = evaluate_pawns<BLACK>(pos, e);
    if (key == 0) e->key = 1;  // pawnless: force recomputation next time (cheap)
    return e;
}

// ------------------------------------------------------------------ evaluation

template <bool DoTrace>
class Evaluation {
   public:
    Evaluation(const Position& p, PawnTable& pt, Trace* t) : pos(p), pawnTable(pt), trace(t) {}
    Value value();

   private:
    template <Color Us> void initialize();
    template <Color Us, PieceType Pt> Score pieces();
    template <Color Us> Score king() const;
    template <Color Us> Score shelter(Square ksq) const;
    template <Color Us> Score threats() const;
    template <Color Us> Score passed() const;
    template <Color Us> Score space() const;
    Score mopup() const;
    int scale_factor(Value eg) const;

    void add(Term t, Color c, Score s) {
        if constexpr (DoTrace) trace->scores[t][c] += s;
    }
    void add(Term t, Score w, Score b) {
        add(t, WHITE, w);
        add(t, BLACK, b);
    }

    const Position& pos;
    PawnTable& pawnTable;
    Trace* trace;
    PawnEntry* pe = nullptr;
    Bitboard mobilityArea[COLOR_NB] = {};
    Score mobility[COLOR_NB] = {SCORE_ZERO, SCORE_ZERO};
    Bitboard attackedBy[COLOR_NB][PIECE_TYPE_NB + 1] = {};  // last: all pieces
    Bitboard attackedBy2[COLOR_NB] = {};
    Bitboard kingRing[COLOR_NB] = {};
    int kingAttackersCount[COLOR_NB] = {};
    int kingAttackersWeight[COLOR_NB] = {};
    int kingAttacksCount[COLOR_NB] = {};
};

constexpr int ALL = PIECE_TYPE_NB;

template <bool DoTrace>
template <Color Us>
void Evaluation<DoTrace>::initialize() {
    constexpr Color Them = ~Us;
    constexpr Direction Down = Us == WHITE ? SOUTH : NORTH;
    constexpr Bitboard LowRanks = Us == WHITE ? Rank2BB | Rank3BB : Rank7BB | Rank6BB;
    const Square ksq = pos.king_square(Us);

    const Bitboard blockedOrLow = pos.pieces(Us, PAWN) & (shift<Down>(pos.pieces()) | LowRanks);
    mobilityArea[Us] = ~(blockedOrLow | pos.pieces(Us, KING, QUEEN) | pos.blockers_for_king(Us) | pe->attacks[Them]);

    attackedBy[Us][KING] = king_attacks(ksq);
    attackedBy[Us][PAWN] = pe->attacks[Us];
    attackedBy[Us][ALL] = attackedBy[Us][KING] | attackedBy[Us][PAWN];
    attackedBy2[Us] = pawn_double_attacks<Us>(pos.pieces(Us, PAWN)) | (attackedBy[Us][KING] & attackedBy[Us][PAWN]);

    const Square s = make_square(std::clamp(int(file_of(ksq)), int(FILE_B), int(FILE_G)),
                                 std::clamp(int(rank_of(ksq)), int(RANK_2), int(RANK_7)));
    kingRing[Us] = king_attacks(s) | square_bb(s);
    kingRing[Us] &= ~pawn_double_attacks<Us>(pos.pieces(Us, PAWN));
    kingAttackersCount[Them] = popcount(kingRing[Us] & pe->attacks[Them]);
    kingAttacksCount[Them] = kingAttackersWeight[Them] = 0;
}

template <bool DoTrace>
template <Color Us, PieceType Pt>
Score Evaluation<DoTrace>::pieces() {
    constexpr Color Them = ~Us;
    constexpr Direction Down = Us == WHITE ? SOUTH : NORTH;
    constexpr Bitboard OutpostRanks = Us == WHITE ? Rank4BB | Rank5BB | Rank6BB : Rank5BB | Rank4BB | Rank3BB;
    Score score = SCORE_ZERO;

    for (Bitboard bb = pos.pieces(Us, Pt); bb;) {
        const Square s = pop_lsb(bb);
        Bitboard b = Pt == BISHOP ? bishop_attacks(s, pos.pieces() ^ pos.pieces(QUEEN))
                     : Pt == ROOK ? rook_attacks(s, pos.pieces() ^ pos.pieces(QUEEN) ^ pos.pieces(Us, ROOK))
                                  : attacks_bb(Pt, s, pos.pieces());

        if (pos.blockers_for_king(Us) & square_bb(s)) b &= line_bb(pos.king_square(Us), s);

        attackedBy2[Us] |= attackedBy[Us][ALL] & b;
        attackedBy[Us][Pt] |= b;
        attackedBy[Us][ALL] |= b;

        if (b & kingRing[Them]) {
            kingAttackersCount[Us]++;
            kingAttackersWeight[Us] += KingAttackWeights[Pt];
            kingAttacksCount[Us] += popcount(b & attackedBy[Them][KING]);
        }

        const int mob = popcount(b & mobilityArea[Us]);
        mobility[Us] += S(MobilityMg[Pt - 1][mob], MobilityEg[Pt - 1][mob]);

        if constexpr (Pt == KNIGHT || Pt == BISHOP) {
            const Bitboard outposts = OutpostRanks & attackedBy[Us][PAWN] & ~pe->attackSpan[Them];
            if (outposts & square_bb(s)) score += OutpostBonus[Pt == BISHOP];
            else if (Pt == KNIGHT && (outposts & b & ~pos.pieces(Us))) score += ReachableOutpost;

            if (shift<Down>(pos.pieces(PAWN)) & square_bb(s)) score += MinorBehindPawn;
            score -= KingProtector * distance(pos.king_square(Us), s);

            if constexpr (Pt == BISHOP) {
                const Bitboard sameColor = (DarkSquares & square_bb(s)) ? DarkSquares : ~DarkSquares;
                const Bitboard blocked = pos.pieces(Us, PAWN) & shift<Down>(pos.pieces());
                score -= BishopPawns * popcount(pos.pieces(Us, PAWN) & sameColor) * (1 + popcount(blocked & CenterFiles));
                if (more_than_one(bishop_attacks(s, pos.pieces(PAWN)) & CenterBB)) score += LongDiagonalBishop;
            }
        }

        if constexpr (Pt == ROOK) {
            if (!(pos.pieces(Us, PAWN) & file_bb(s))) score += RookOnFile[!(pos.pieces(Them, PAWN) & file_bb(s))];
            if (relative_rank(Us, s) == RANK_7 &&
                (relative_rank(Us, pos.king_square(Them)) == RANK_8 || (pos.pieces(Them, PAWN) & rank_bb(s))))
                score += RookOnSeventh;
        }
    }
    return score;
}

template <bool DoTrace>
template <Color Us>
Score Evaluation<DoTrace>::shelter(Square ksq) const {
    constexpr Color Them = ~Us;
    const Bitboard b = pos.pieces(PAWN) & ~forward_ranks_bb(Them, ksq);
    const Bitboard ourPawns = b & pos.pieces(Us);
    const Bitboard theirPawns = b & pos.pieces(Them);
    int bonus = 5;

    const int center = std::clamp(int(file_of(ksq)), int(FILE_B), int(FILE_G));
    for (int f = center - 1; f <= center + 1; ++f) {
        Bitboard fb = ourPawns & file_bb(File(f));
        const int ourRank = fb ? int(relative_rank(Us, Us == WHITE ? lsb(fb) : msb(fb))) : 0;
        fb = theirPawns & file_bb(File(f));
        const int theirRank = fb ? int(relative_rank(Us, Us == WHITE ? lsb(fb) : msb(fb))) : 0;

        bonus += ShelterStrength[ourRank] * (f == int(file_of(ksq)) ? 3 : 2) / 2;
        if (ourRank && ourRank == theirRank - 1) bonus -= BlockedStorm[theirRank];
        else bonus -= UnblockedStorm[theirRank];
    }
    return S(bonus, 0);
}

template <bool DoTrace>
template <Color Us>
Score Evaluation<DoTrace>::king() const {
    constexpr Color Them = ~Us;
    const Square ksq = pos.king_square(Us);

    // Pawn shelter, considering the castled squares when castling is still possible
    Score sh = shelter<Us>(ksq);
    if (pos.can_castle(Us == WHITE ? WHITE_OO : BLACK_OO)) {
        const Score s2 = shelter<Us>(relative_square(Us, SQ_G1));
        if (mg_value(s2) > mg_value(sh)) sh = s2;
    }
    if (pos.can_castle(Us == WHITE ? WHITE_OOO : BLACK_OOO)) {
        const Score s2 = shelter<Us>(relative_square(Us, SQ_C1));
        if (mg_value(s2) > mg_value(sh)) sh = s2;
    }
    Score score = sh;

    // Attacked squares defended at most once by our queen or king
    const Bitboard weak = attackedBy[Them][ALL] & ~attackedBy2[Us] &
                          (~attackedBy[Us][ALL] | attackedBy[Us][KING] | attackedBy[Us][QUEEN]);
    const Bitboard safe = ~pos.pieces(Them) & (~attackedBy[Us][ALL] | (weak & attackedBy2[Them]));

    const Bitboard b1 = rook_attacks(ksq, pos.pieces() ^ pos.pieces(Us, QUEEN));
    const Bitboard b2 = bishop_attacks(ksq, pos.pieces() ^ pos.pieces(Us, QUEEN));
    const Bitboard rookChecks = b1 & attackedBy[Them][ROOK] & safe;
    const Bitboard queenChecks = (b1 | b2) & attackedBy[Them][QUEEN] & safe & ~attackedBy[Us][QUEEN] & ~rookChecks;
    const Bitboard bishopChecks = b2 & attackedBy[Them][BISHOP] & safe & ~queenChecks;
    const Bitboard knightChecks = knight_attacks(ksq) & attackedBy[Them][KNIGHT] & safe;

    int kingDanger = kingAttackersCount[Them] * kingAttackersWeight[Them] + 60 * kingAttacksCount[Them] +
                     150 * popcount(kingRing[Us] & weak) + (queenChecks ? 650 : 0) + (rookChecks ? 800 : 0) +
                     (bishopChecks ? 500 : 0) + (knightChecks ? 600 : 0) - 700 * !pos.count(Them, QUEEN) -
                     3 * mg_value(sh) / 4 + 30;

    if (kingDanger > 100) score -= S(kingDanger * kingDanger / 6000, kingDanger / 20);

    // Pawnless flank: our king is on a side without any pawns
    const Bitboard flank = file_of(ksq) <= FILE_D ? QueenSide : KingSide;
    if (!(pos.pieces(PAWN) & flank)) score -= S(15, 80);
    return score;
}

template <bool DoTrace>
template <Color Us>
Score Evaluation<DoTrace>::threats() const {
    constexpr Color Them = ~Us;
    constexpr Direction Up = Us == WHITE ? NORTH : SOUTH;
    constexpr Bitboard TRank3BB = Us == WHITE ? Rank3BB : Rank6BB;
    Score score = SCORE_ZERO;

    const Bitboard nonPawnEnemies = pos.pieces(Them) & ~pos.pieces(PAWN);
    const Bitboard stronglyProtected = attackedBy[Them][PAWN] | (attackedBy2[Them] & ~attackedBy2[Us]);
    const Bitboard defended = nonPawnEnemies & stronglyProtected;
    const Bitboard weak = pos.pieces(Them) & ~stronglyProtected & attackedBy[Us][ALL];

    if (defended | weak) {
        Bitboard b = (defended | weak) & (attackedBy[Us][KNIGHT] | attackedBy[Us][BISHOP]);
        while (b) score += ThreatByMinor[type_of(pos.piece_on(pop_lsb(b)))];
        b = weak & attackedBy[Us][ROOK];
        while (b) score += ThreatByRook[type_of(pos.piece_on(pop_lsb(b)))];
        if (weak & attackedBy[Us][KING]) score += ThreatByKing;
        b = ~attackedBy[Them][ALL] | (nonPawnEnemies & attackedBy2[Us]);
        score += Hanging * popcount(weak & b);
    }

    Bitboard b = pos.pieces(Us, PAWN) & (~attackedBy[Them][ALL] | attackedBy[Us][ALL]);
    b = pawn_attacks_bb<Us>(b) & nonPawnEnemies;
    score += ThreatBySafePawn * popcount(b);

    b = shift<Up>(pos.pieces(Us, PAWN)) & ~pos.pieces();
    b |= shift<Up>(b & TRank3BB) & ~pos.pieces();
    b &= ~attackedBy[Them][PAWN] & (attackedBy[Us][ALL] | ~attackedBy[Them][ALL]);
    b = pawn_attacks_bb<Us>(b) & nonPawnEnemies;
    score += ThreatByPawnPush * popcount(b);
    return score;
}

template <bool DoTrace>
template <Color Us>
Score Evaluation<DoTrace>::passed() const {
    constexpr Color Them = ~Us;
    constexpr Direction Up = Us == WHITE ? NORTH : SOUTH;
    Score score = SCORE_ZERO;
    const bool pawnEnding = !pos.non_pawn_material(Them);

    for (Bitboard b = pe->passed[Us]; b;) {
        const Square s = pop_lsb(b);
        const int r = int(relative_rank(Us, s));
        Score bonus = PassedRank[r];

        if (r > RANK_3) {
            const int w = 5 * r - 13;
            const Square blockSq = s + Up;
            bonus += S(0, (std::min(distance(pos.king_square(Them), blockSq), 5) * 19 / 4 -
                           std::min(distance(pos.king_square(Us), blockSq), 5) * 2) * w);
            if (r != RANK_7) bonus -= S(0, std::min(distance(pos.king_square(Us), blockSq + Up), 5) * w);

            if (pos.empty(blockSq)) {
                const Bitboard squaresToQueen = forward_file_bb(Us, s);
                const Bitboard unsafe = squaresToQueen & (attackedBy[Them][ALL] | pos.pieces(Them));
                int k = !unsafe ? 32 : !(unsafe & square_bb(blockSq)) ? 16 : 0;
                if (attackedBy[Us][ALL] & square_bb(blockSq)) k += 5;
                bonus += S(k * w, k * w);
            }
        }

        // Unstoppable passer in a pure pawn ending (rule of the square)
        if (pawnEnding) {
            const Square queenSq = make_square(file_of(s), Us == WHITE ? RANK_8 : RANK_1);
            const int pawnDist = std::min(5, 7 - r) + (r == RANK_2 ? -1 : 0);
            const int kingDist = distance(pos.king_square(Them), queenSq) - (pos.side_to_move() == Them);
            if (kingDist > pawnDist && !(forward_file_bb(Us, s) & pos.pieces())) bonus += S(0, 400 + 40 * r);
        }
        score += bonus;
    }
    return score;
}

template <bool DoTrace>
template <Color Us>
Score Evaluation<DoTrace>::space() const {
    constexpr Color Them = ~Us;
    constexpr Direction Down = Us == WHITE ? SOUTH : NORTH;
    constexpr Bitboard SpaceMask =
        Us == WHITE ? CenterFiles & (Rank2BB | Rank3BB | Rank4BB) : CenterFiles & (Rank7BB | Rank6BB | Rank5BB);

    if (pos.non_pawn_material() < 2 * (QueenValueMg + RookValueMg + 2 * BishopValueMg) * 3 / 4) return SCORE_ZERO;

    const Bitboard safe = SpaceMask & ~pos.pieces(Us, PAWN) & ~attackedBy[Them][PAWN];
    Bitboard behind = pos.pieces(Us, PAWN);
    behind |= shift<Down>(behind);
    behind |= shift<Down>(shift<Down>(behind));

    const int bonus = popcount(safe) + popcount(behind & safe & ~attackedBy[Them][ALL]);
    const int weight = popcount(pos.pieces(Us)) - 3 + std::min(pe->blocked, 9);
    return S(bonus * weight * weight / 18, 0);
}

// Drive a bare king to the edge (or the right corner with B+N) and bring the
// attacking king closer. Only active when one side has a bare king.
template <bool DoTrace>
Score Evaluation<DoTrace>::mopup() const {
    for (Color strong : {WHITE, BLACK}) {
        const Color weakSide = ~strong;
        if (pos.pieces(weakSide) != pos.pieces(weakSide, KING)) continue;
        const bool mating = pos.count(strong, QUEEN) || pos.count(strong, ROOK) || pos.count(strong, PAWN) ||
                            (pos.count(strong, BISHOP) && pos.count(strong, KNIGHT)) || pos.count(strong, BISHOP) >= 2;
        if (!mating) continue;
        const Square wk = pos.king_square(weakSide), sk = pos.king_square(strong);
        int edge = std::max(3 - int(file_of(wk)), int(file_of(wk)) - 4) + std::max(3 - int(rank_of(wk)), int(rank_of(wk)) - 4);
        if (pos.count(strong, BISHOP) == 1 && pos.count(strong, KNIGHT) == 1 && !pos.count(strong, QUEEN) && !pos.count(strong, ROOK)) {
            const bool dark = pos.pieces(strong, BISHOP) & DarkSquares;
            const int d1 = std::min(distance(wk, dark ? SQ_A1 : SQ_H1), distance(wk, dark ? SQ_H8 : SQ_A8));
            edge = 2 * (7 - d1);
        }
        const int v = 25 * edge + 12 * (7 - distance(sk, wk)) + 300;
        return strong == WHITE ? S(0, v) : S(0, -v);
    }
    return SCORE_ZERO;
}

template <bool DoTrace>
int Evaluation<DoTrace>::scale_factor(Value eg) const {
    const Color strong = eg > 0 ? WHITE : BLACK;
    const Color weakSide = ~strong;
    const Value npmStrong = pos.non_pawn_material(strong), npmWeak = pos.non_pawn_material(weakSide);

    if (!pos.count(strong, PAWN)) {
        if (npmStrong - npmWeak <= BishopValueMg) return npmStrong < RookValueMg ? 0 : (npmWeak <= BishopValueMg ? 16 : 20);
        if (pos.pieces(strong) == (pos.pieces(strong, KNIGHT) | pos.pieces(strong, KING)) && pos.count(strong, KNIGHT) == 2 && !npmWeak)
            return 0;  // KNN vs K
    }
    if (pos.opposite_bishops() && npmStrong == BishopValueMg && npmWeak == BishopValueMg)
        return std::min(64, 22 + 4 * popcount(pe->passed[strong]));
    return std::min(64, 36 + 7 * pos.count(strong, PAWN));
}

template <bool DoTrace>
Value Evaluation<DoTrace>::value() {
    pe = probe_pawns(pos, pawnTable);

    // Material and piece-square tables
    Score psq = SCORE_ZERO;
    Score psqSide[COLOR_NB] = {SCORE_ZERO, SCORE_ZERO};
    int phase = 0;
    for (Bitboard b = pos.pieces(); b;) {
        const Square s = pop_lsb(b);
        const Piece pc = pos.piece_on(s);
        psq += PSQ[pc][s];
        phase += PhaseWeight[type_of(pc)];
        if constexpr (DoTrace) psqSide[color_of(pc)] += color_of(pc) == WHITE ? PSQ[pc][s] : -PSQ[pc][s];
    }
    phase = std::min(phase, 24);
    add(MATERIAL, psqSide[WHITE], psqSide[BLACK]);

    Score score = psq;
    if (pos.count(WHITE, BISHOP) >= 2) score += BishopPair;
    if (pos.count(BLACK, BISHOP) >= 2) score -= BishopPair;
    add(MATERIAL, pos.count(WHITE, BISHOP) >= 2 ? BishopPair : SCORE_ZERO, pos.count(BLACK, BISHOP) >= 2 ? BishopPair : SCORE_ZERO);

    score += pe->scores[WHITE] - pe->scores[BLACK];
    add(PAWNS, pe->scores[WHITE], pe->scores[BLACK]);

    initialize<WHITE>();
    initialize<BLACK>();

    Score w, bl;
    w = pieces<WHITE, KNIGHT>(); bl = pieces<BLACK, KNIGHT>(); score += w - bl; add(KNIGHTS, w, bl);
    w = pieces<WHITE, BISHOP>(); bl = pieces<BLACK, BISHOP>(); score += w - bl; add(BISHOPS, w, bl);
    w = pieces<WHITE, ROOK>();   bl = pieces<BLACK, ROOK>();   score += w - bl; add(ROOKS, w, bl);
    w = pieces<WHITE, QUEEN>();  bl = pieces<BLACK, QUEEN>();  score += w - bl; add(QUEENS, w, bl);

    score += mobility[WHITE] - mobility[BLACK];
    add(MOBILITY, mobility[WHITE], mobility[BLACK]);

    w = king<WHITE>(); bl = king<BLACK>(); score += w - bl; add(KING_SAFETY, w, bl);
    w = threats<WHITE>(); bl = threats<BLACK>(); score += w - bl; add(THREATS, w, bl);
    w = passed<WHITE>(); bl = passed<BLACK>(); score += w - bl; add(PASSED, w, bl);
    w = space<WHITE>(); bl = space<BLACK>(); score += w - bl; add(SPACE, w, bl);

    const Score m = mopup();
    score += m;
    if (eg_value(m) > 0) add(MOPUP, WHITE, m);
    else if (eg_value(m) < 0) add(MOPUP, BLACK, -m);

    const Value mg = mg_value(score), eg = eg_value(score);
    const int sf = scale_factor(eg);
    Value v = (mg * phase + eg * sf / 64 * (24 - phase)) / 24;

    if constexpr (DoTrace) {
        trace->phase = phase;
        trace->scale = sf;
        trace->mg = mg;
        trace->eg = eg;
        trace->whiteRelative = v;
    }

    v = pos.side_to_move() == WHITE ? v : -v;
    return v + 15;  // tempo
}

}  // namespace

const char* term_name(Term t) {
    static const char* names[TERM_NB] = {"material", "pawns", "knights", "bishops", "rooks", "queens",
                                         "mobility", "king_safety", "threats", "passed_pawns", "space", "mopup"};
    return names[t];
}

void PawnTable::clear() { std::memset(static_cast<void*>(entries), 0, sizeof(entries)); }

void init() {
    const int* mgTables[PIECE_TYPE_NB] = {PawnMg, KnightMg, BishopMg, RookMg, QueenMg, KingMg};
    const int* egTables[PIECE_TYPE_NB] = {PawnEg, KnightEg, BishopEg, RookEg, QueenEg, KingEg};
    for (int pt = PAWN; pt <= KING; ++pt) {
        for (int s = 0; s < 64; ++s) {
            // tables are in visual order (a8 first) for white
            const int visual = (7 - rank_of(Square(s))) * 8 + file_of(Square(s));
            const Score sc = S(PieceValueMgT[pt] + mgTables[pt][visual], PieceValueEgT[pt] + egTables[pt][visual]);
            PSQ[make_piece(WHITE, PieceType(pt))][s] = sc;
            PSQ[make_piece(BLACK, PieceType(pt))][flip_rank(Square(s))] = -sc;
        }
    }
}

Value evaluate_hce(const Position& pos, PawnTable& pawns, Trace* trace) {
    if (trace) return Evaluation<true>(pos, pawns, trace).value();
    return Evaluation<false>(pos, pawns, nullptr).value();
}

namespace {
std::unique_ptr<PawnTable> trace_pawn_table() { return std::make_unique<PawnTable>(); }
}  // namespace

std::string trace_text(const Position& pos) {
    auto pt = trace_pawn_table();
    pt->clear();
    Trace t;
    evaluate_hce(pos, *pt, &t);
    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    ss << "      Term    |    White    |    Black    |    Total   \n"
       << "              |   MG    EG  |   MG    EG  |   MG    EG \n"
       << " -------------+-------------+-------------+------------\n";
    for (int i = 0; i < TERM_NB; ++i) {
        const Score w = t.scores[i][WHITE], b = t.scores[i][BLACK];
        ss << std::setw(13) << term_name(Term(i)) << " | " << std::setw(5) << mg_value(w) / 100.0 << " " << std::setw(5)
           << eg_value(w) / 100.0 << " | " << std::setw(5) << mg_value(b) / 100.0 << " " << std::setw(5) << eg_value(b) / 100.0
           << " | " << std::setw(5) << mg_value(w - b) / 100.0 << " " << std::setw(5) << eg_value(w - b) / 100.0 << "\n";
    }
    ss << "\nPhase " << t.phase << "/24, endgame scale " << t.scale << "/64\n"
       << "Handcrafted evaluation: " << t.whiteRelative / 100.0 << " (white side)\n";
    if (nnue::is_active()) {
        const Value nn = nnue::evaluate_fresh(pos);
        ss << "NNUE evaluation:        " << (pos.side_to_move() == WHITE ? nn : -nn) / 100.0 << " (white side)\n";
    }
    return ss.str();
}

std::string trace_json(const Position& pos) {
    auto pt = trace_pawn_table();
    pt->clear();
    Trace t;
    evaluate_hce(pos, *pt, &t);
    std::ostringstream ss;
    ss << "{\"fen\":\"" << pos.fen() << "\",\"phase\":" << t.phase << ",\"scale\":" << t.scale << ",\"terms\":{";
    for (int i = 0; i < TERM_NB; ++i) {
        const Score w = t.scores[i][WHITE], b = t.scores[i][BLACK];
        ss << (i ? "," : "") << "\"" << term_name(Term(i)) << "\":{\"white\":[" << mg_value(w) << "," << eg_value(w)
           << "],\"black\":[" << mg_value(b) << "," << eg_value(b) << "]}";
    }
    ss << "},\"hce\":" << t.whiteRelative;
    if (nnue::is_active()) {
        const Value nn = nnue::evaluate_fresh(pos);
        ss << ",\"nnue\":" << (pos.side_to_move() == WHITE ? nn : -nn) << ",\"network\":\"" << nnue::network_name() << "\"";
    }
    ss << "}";
    return ss.str();
}

}  // namespace Eval

Value evaluate(const Position& pos, Eval::PawnTable& pawns) {
    // Dead positions are draws regardless of the evaluator
    if (pos.count_all() <= 4 && pos.insufficient_material()) return VALUE_DRAW;

    Value v = nnue::is_active() ? nnue::evaluate(pos) : Eval::evaluate_hce(pos, pawns);

    // Damp towards a draw as the fifty-move counter grows
    v = v * (200 - pos.rule50_count()) / 200;
    return std::clamp(v, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}

}  // namespace phr
