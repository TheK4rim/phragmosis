// phragmosis — bitboard attack tables (fancy magic bitboards)
// SPDX-License-Identifier: GPL-3.0-or-later
#include "bitboard.h"

#include <sstream>

#include "misc.h"

namespace phr {

Bitboard PawnAttacks[COLOR_NB][SQUARE_NB];
Bitboard PseudoAttacks[PIECE_TYPE_NB][SQUARE_NB];
Bitboard BetweenBB[SQUARE_NB][SQUARE_NB];
Bitboard LineBB[SQUARE_NB][SQUARE_NB];
int SquareDistance[SQUARE_NB][SQUARE_NB];
Magic RookMagics[SQUARE_NB];
Magic BishopMagics[SQUARE_NB];

namespace {

Bitboard RookTable[0x19000];
Bitboard BishopTable[0x1480];

Bitboard sliding_attack(PieceType pt, Square sq, Bitboard occupied) {
    static constexpr int RookDirs[4][2] = {{0, 1}, {0, -1}, {1, 0}, {-1, 0}};
    static constexpr int BishopDirs[4][2] = {{1, 1}, {1, -1}, {-1, 1}, {-1, -1}};
    const auto& dirs = pt == ROOK ? RookDirs : BishopDirs;
    Bitboard attacks = 0;
    for (const auto& d : dirs) {
        int f = file_of(sq), r = rank_of(sq);
        while (true) {
            f += d[0];
            r += d[1];
            if (f < 0 || f > 7 || r < 0 || r > 7) break;
            const Bitboard b = square_bb(make_square(f, r));
            attacks |= b;
            if (occupied & b) break;
        }
    }
    return attacks;
}

Bitboard step_target(Square s, int df, int dr) {
    const int f = file_of(s) + df, r = rank_of(s) + dr;
    return (f >= 0 && f <= 7 && r >= 0 && r <= 7) ? square_bb(make_square(f, r)) : 0;
}

// Finds magic multipliers by trial and error. Deterministic (fixed seeds), so
// table layout is identical on every run.
void init_magics(PieceType pt, Bitboard table[], Magic magics[]) {
    static Bitboard occupancy[4096], reference[4096];
    static int epoch[4096];
    int cnt = 0, size = 0;
    for (int i = 0; i < 4096; ++i) epoch[i] = 0;

    for (int si = 0; si < 64; ++si) {
        const Square s = Square(si);
        const Bitboard edges = ((Rank1BB | Rank8BB) & ~rank_bb(s)) | ((FileABB | FileHBB) & ~file_bb(s));
        Magic& m = magics[s];
        m.mask = sliding_attack(pt, s, 0) & ~edges;
        m.shift = unsigned(64 - popcount(m.mask));
        m.attacks = s == SQ_A1 ? table : magics[s - 1].attacks + size;

        size = 0;
        Bitboard b = 0;
        do {  // Carry-Rippler enumeration of all subsets of the mask
            occupancy[size] = b;
            reference[size] = sliding_attack(pt, s, b);
            ++size;
            b = (b - m.mask) & m.mask;
        } while (b);

        PRNG rng(0xC0FFEE123ULL + 7919ULL * uint64_t(rank_of(s) + 1) + (pt == ROOK ? 0x5A5A : 0));
        for (int i = 0; i < size;) {
            for (m.magic = 0; popcount((m.mask * m.magic) >> 56) < 6;) m.magic = rng.sparse_rand<Bitboard>();
            for (++cnt, i = 0; i < size; ++i) {
                const unsigned idx = m.index(occupancy[i]);
                if (epoch[idx] < cnt) {
                    epoch[idx] = cnt;
                    m.attacks[idx] = reference[i];
                } else if (m.attacks[idx] != reference[i]) {
                    break;  // destructive collision, try another magic
                }
            }
        }
    }
}

}  // namespace

void init_bitboards() {
    for (int a = 0; a < 64; ++a)
        for (int b = 0; b < 64; ++b)
            SquareDistance[a][b] = std::max(file_distance(Square(a), Square(b)), rank_distance(Square(a), Square(b)));

    for (int si = 0; si < 64; ++si) {
        const Square s = Square(si);
        PawnAttacks[WHITE][s] = pawn_attacks_bb<WHITE>(square_bb(s));
        PawnAttacks[BLACK][s] = pawn_attacks_bb<BLACK>(square_bb(s));

        Bitboard k = 0, n = 0;
        for (int df = -1; df <= 1; ++df)
            for (int dr = -1; dr <= 1; ++dr)
                if (df || dr) k |= step_target(s, df, dr);
        static constexpr int KnightSteps[8][2] = {{1, 2}, {2, 1}, {2, -1}, {1, -2}, {-1, -2}, {-2, -1}, {-2, 1}, {-1, 2}};
        for (const auto& st : KnightSteps) n |= step_target(s, st[0], st[1]);
        PseudoAttacks[KING][s] = k;
        PseudoAttacks[KNIGHT][s] = n;
        PseudoAttacks[PAWN][s] = 0;
    }

    init_magics(ROOK, RookTable, RookMagics);
    init_magics(BISHOP, BishopTable, BishopMagics);

    for (int s1i = 0; s1i < 64; ++s1i) {
        const Square s1 = Square(s1i);
        PseudoAttacks[BISHOP][s1] = bishop_attacks(s1, 0);
        PseudoAttacks[ROOK][s1] = rook_attacks(s1, 0);
        PseudoAttacks[QUEEN][s1] = PseudoAttacks[BISHOP][s1] | PseudoAttacks[ROOK][s1];
    }

    for (int s1i = 0; s1i < 64; ++s1i) {
        const Square s1 = Square(s1i);
        for (int s2i = 0; s2i < 64; ++s2i) {
            const Square s2 = Square(s2i);
            LineBB[s1][s2] = 0;
            BetweenBB[s1][s2] = square_bb(s2);
            for (PieceType pt : {BISHOP, ROOK}) {
                if (PseudoAttacks[pt][s1] & square_bb(s2)) {
                    LineBB[s1][s2] = (attacks_bb(pt, s1, 0) & attacks_bb(pt, s2, 0)) | square_bb(s1) | square_bb(s2);
                    BetweenBB[s1][s2] = (attacks_bb(pt, s1, square_bb(s2)) & attacks_bb(pt, s2, square_bb(s1))) | square_bb(s2);
                }
            }
        }
    }
}

std::string bitboard_to_string(Bitboard b) {
    std::ostringstream ss;
    ss << "+---+---+---+---+---+---+---+---+\n";
    for (int r = 7; r >= 0; --r) {
        for (int f = 0; f <= 7; ++f) ss << (b & square_bb(make_square(f, r)) ? "| X " : "|   ");
        ss << "| " << (r + 1) << "\n+---+---+---+---+---+---+---+---+\n";
    }
    ss << "  a   b   c   d   e   f   g   h\n";
    return ss.str();
}

}  // namespace phr
