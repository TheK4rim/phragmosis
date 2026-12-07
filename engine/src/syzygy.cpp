// phragmosis — Syzygy tablebase probing (wrapper around the vendored Fathom code)
// SPDX-License-Identifier: GPL-3.0-or-later
#include "syzygy.h"

#include <filesystem>
#include <memory>
#include <system_error>

#include "movegen.h"
#include "position.h"

// Fathom's header is plain C99 that also compiles as C++.
#include "../third_party/fathom/tbprobe.h"

namespace phr::tb {

namespace {

int Largest = 0;
int WdlCount = 0, DtzCount = 0;

struct Bitboards {
    uint64_t white, black, kings, queens, rooks, bishops, knights, pawns;
    unsigned rule50, castling, ep;
    bool whiteToMove;
};

Bitboards bitboards_of(const Position& pos) {
    Bitboards b;
    b.white = pos.pieces(WHITE);
    b.black = pos.pieces(BLACK);
    b.kings = pos.pieces(KING);
    b.queens = pos.pieces(QUEEN);
    b.rooks = pos.pieces(ROOK);
    b.bishops = pos.pieces(BISHOP);
    b.knights = pos.pieces(KNIGHT);
    b.pawns = pos.pieces(PAWN);
    b.rule50 = unsigned(pos.rule50_count());
    b.castling = unsigned(pos.castling_rights());
    b.ep = pos.ep_square() == SQ_NONE ? 0u : unsigned(pos.ep_square());
    b.whiteToMove = pos.side_to_move() == WHITE;
    return b;
}

PieceType promotion_of(unsigned tbPromotes) {
    switch (tbPromotes) {
        case TB_PROMOTES_QUEEN: return QUEEN;
        case TB_PROMOTES_ROOK: return ROOK;
        case TB_PROMOTES_BISHOP: return BISHOP;
        case TB_PROMOTES_KNIGHT: return KNIGHT;
        default: return NO_PIECE_TYPE;
    }
}

// Fathom scores wins as TB_VALUE_MATE - TB_MAX_MATE_PLY - 1; small values are
// cursed wins / blessed losses in centipawns.
Value engine_score(int32_t tbScore) {
    constexpr int32_t TbWin = TB_VALUE_MATE - TB_MAX_MATE_PLY - 1;
    if (tbScore >= TbWin) return VALUE_TB_WIN;
    if (tbScore <= -TbWin) return -VALUE_TB_WIN;
    return Value(tbScore);
}

}  // namespace

int init(const std::string& path) {
    const std::string p = path == "<empty>" ? std::string() : path;
    if (!tb_init(p.c_str())) {
        Largest = WdlCount = DtzCount = 0;
        return 0;
    }
    Largest = int(TB_LARGEST);
    WdlCount = DtzCount = 0;
#ifdef _WIN32
    constexpr char Sep = ';';
#else
    constexpr char Sep = ':';
#endif
    size_t start = 0;
    while (start <= p.size()) {
        const size_t end = std::min(p.find(Sep, start), p.size());
        const std::string dir = p.substr(start, end - start);
        std::error_code ec;
        if (!dir.empty())
            for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
                const auto ext = entry.path().extension().string();
                WdlCount += ext == ".rtbw";
                DtzCount += ext == ".rtbz";
            }
        start = end + 1;
    }
    return Largest;
}

int max_pieces() { return Largest; }
int wdl_files() { return WdlCount; }
int dtz_files() { return DtzCount; }

bool probe_wdl(const Position& pos, WDLScore& result) {
    if (Largest == 0 || pos.count_all() > Largest) return false;
    const Bitboards b = bitboards_of(pos);
    const unsigned r = tb_probe_wdl(b.white, b.black, b.kings, b.queens, b.rooks, b.bishops, b.knights, b.pawns,
                                    b.rule50, b.castling, b.ep, b.whiteToMove);
    if (r == TB_RESULT_FAILED) return false;
    result = WDLScore(int(r) - 2);  // TB_LOSS (0) .. TB_WIN (4)
    return true;
}

RootProbe rank_root_moves(const Position& pos, bool useRule50, std::vector<RootRank>& out) {
    out.clear();
    if (Largest == 0 || pos.count_all() > Largest || pos.castling_rights()) return RootProbe::Failed;
    const Bitboards b = bitboards_of(pos);
    auto rm = std::make_unique<TbRootMoves>();  // about 100 KB: keep it off the stack
    RootProbe kind = RootProbe::DTZ;
    if (!tb_probe_root_dtz(b.white, b.black, b.kings, b.queens, b.rooks, b.bishops, b.knights, b.pawns, b.rule50,
                           b.castling, b.ep, b.whiteToMove, pos.has_repeated(), useRule50, rm.get())) {
        kind = RootProbe::WDL;
        if (!tb_probe_root_wdl(b.white, b.black, b.kings, b.queens, b.rooks, b.bishops, b.knights, b.pawns, b.rule50,
                               b.castling, b.ep, b.whiteToMove, useRule50, rm.get()))
            return RootProbe::Failed;
    }
    // Match Fathom's moves with our own legal moves (which carry the move flags).
    const MoveList<LEGAL> legal(pos);
    for (unsigned i = 0; i < rm->size; ++i) {
        const TbRootMove& t = rm->moves[i];
        const Square from = Square(TB_MOVE_FROM(t.move)), to = Square(TB_MOVE_TO(t.move));
        const PieceType promo = promotion_of(TB_MOVE_PROMOTES(t.move));
        for (const auto& m : legal) {
            if (from_sq(m.move) != from || to_sq(m.move) != to) continue;
            if ((move_type(m.move) == PROMOTION) != (promo != NO_PIECE_TYPE)) continue;
            if (promo != NO_PIECE_TYPE && promotion_type(m.move) != promo) continue;
            out.push_back({m.move, t.tbRank, engine_score(t.tbScore)});
            break;
        }
    }
    if (out.size() != legal.size()) {  // should not happen; never trust a partial ranking
        out.clear();
        return RootProbe::Failed;
    }
    return kind;
}

}  // namespace phr::tb
