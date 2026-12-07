// phragmosis — move generation, perft and position tests
// SPDX-License-Identifier: GPL-3.0-or-later
#include <vector>

#include "engine.h"
#include "movegen.h"
#include "position.h"
#include "test_framework.h"

using namespace phr;

namespace {

struct PerftCase {
    const char* fen;
    int depth;
    uint64_t nodes;
};

// Reference values from the Chess Programming Wiki perft results page and the
// well-known "tricky positions" collection by Martin Sedlak.
const std::vector<PerftCase> QuickCases = {
    {StartFEN, 1, 20},
    {StartFEN, 2, 400},
    {StartFEN, 3, 8902},
    {StartFEN, 4, 197281},
    {StartFEN, 5, 4865609},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 1, 48},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 2, 2039},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 3, 97862},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 4, 4085603},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 5, 674624},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 4, 422333},
    {"r2q1rk1/pP1p2pp/Q4n2/bbp1p3/Np6/1B3NBn/pPPP1PPP/R3K2R b KQ - 0 1", 4, 422333},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 4, 2103487},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 4, 3894594},
    // tricky special cases
    {"3k4/3p4/8/K1P4r/8/8/8/8 b - - 0 1", 6, 1134888},
    {"8/8/4k3/8/2p5/8/B2P2K1/8 w - - 0 1", 6, 1015133},
    {"8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1", 6, 1440467},
    {"5k2/8/8/8/8/8/8/4K2R w K - 0 1", 6, 661072},
    {"3k4/8/8/8/8/8/8/R3K3 w Q - 0 1", 6, 803711},
    {"r3k2r/1b4bq/8/8/8/8/7B/R3K2R w KQkq - 0 1", 4, 1274206},
    {"r3k2r/8/3Q4/8/8/5q2/8/R3K2R b KQkq - 0 1", 4, 1720476},
    {"2K2r2/4P3/8/8/8/8/8/3k4 w - - 0 1", 6, 3821001},
    {"8/8/1P2K3/8/2n5/1q6/8/5k2 b - - 0 1", 5, 1004658},
    {"4k3/1P6/8/8/8/8/K7/8 w - - 0 1", 6, 217342},
    {"8/P1k5/K7/8/8/8/8/8 w - - 0 1", 6, 92683},
    {"K1k5/8/P7/8/8/8/8/8 w - - 0 1", 6, 2217},
    {"8/k1P5/8/1K6/8/8/8/8 w - - 0 1", 7, 567584},
    {"8/8/2k5/5q2/5n2/8/5K2/8 b - - 0 1", 4, 23527},
};

const std::vector<PerftCase> LongCases = {
    {StartFEN, 6, 119060324},
    {"r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", 5, 193690690},
    {"8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1", 6, 11030083},
    {"r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1", 5, 15833292},
    {"rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8", 5, 89941194},
    {"r4rk1/1pp1qppp/p1np1n2/2b1p1B1/2B1P1b1/P1NP1N2/1PP1QPPP/R4RK1 w - - 0 10", 5, 164075551},
};

// Perft that also verifies incremental state against a full recomputation
uint64_t checked_perft(Position& pos, int depth) {
    if (depth == 0) return 1;
    uint64_t nodes = 0;
    StateInfo st;
    for (const auto& m : MoveList<LEGAL>(pos)) {
        const Key before = pos.key();
        pos.do_move(m, st);
        std::string why;
        if (!pos.pos_is_ok(&why)) throw phrtest::Failure{"pos_is_ok failed after " + Position::move_to_uci(m) + ": " + why};
        nodes += checked_perft(pos, depth - 1);
        pos.undo_move(m);
        if (pos.key() != before) throw phrtest::Failure{"key not restored after undo"};
    }
    return nodes;
}

}  // namespace

TEST_CASE("perft quick suite") {
    for (const auto& c : QuickCases) {
        Position pos;
        StateInfo st;
        pos.set(c.fen, &st);
        CHECK_EQ(perft(pos, c.depth), c.nodes);
    }
}

LONG_TEST_CASE("perft long suite") {
    for (const auto& c : LongCases) {
        Position pos;
        StateInfo st;
        pos.set(c.fen, &st);
        CHECK_EQ(perft(pos, c.depth), c.nodes);
    }
}

TEST_CASE("incremental state equals recomputation") {
    const char* fens[] = {
        StartFEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
    };
    for (const char* fen : fens) {
        Position pos;
        StateInfo st;
        pos.set(fen, &st);
        CHECK(pos.pos_is_ok());
        checked_perft(pos, 3);
    }
}

TEST_CASE("fen round trip") {
    const char* fens[] = {
        StartFEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
        "4k3/8/8/8/8/8/8/4K3 w - - 37 80",
    };
    for (const char* fen : fens) {
        Position pos;
        StateInfo st;
        pos.set(fen, &st);
        CHECK_EQ(pos.fen(), std::string(fen));
    }
}

TEST_CASE("en passant square only recorded when capturable") {
    Position pos;
    StateInfo st;
    pos.set("rnbqkbnr/pppp1ppp/8/8/4p3/8/PPPPPPPP/RNBQKBNR w KQkq e3 0 1", &st);  // no black pawn can take
    CHECK_EQ(pos.ep_square(), SQ_NONE);
    StateInfo st2;
    pos.set(StartFEN, &st);
    pos.do_move(pos.parse_uci_move("e2e4"), st2);
    CHECK_EQ(pos.ep_square(), SQ_NONE);  // no black pawn on d4/f4
}

TEST_CASE("castling rights and legality") {
    Position pos;
    StateInfo st;
    // King may not castle through an attacked square (f1 attacked by the bishop on c4)
    pos.set("4k3/8/8/8/2b5/8/8/4K2R w K - 0 1", &st);
    CHECK(pos.parse_uci_move("e1g1") == MOVE_NONE);
    // But may castle when the path is safe
    pos.set("4k3/8/8/8/8/8/8/4K2R w K - 0 1", &st);
    CHECK(pos.parse_uci_move("e1g1") != MOVE_NONE);
    // Not while in check
    pos.set("4k3/8/8/8/8/8/4r3/4K2R w K - 0 1", &st);
    CHECK(pos.parse_uci_move("e1g1") == MOVE_NONE);
    // Rook moving removes the right
    pos.set("r3k2r/8/8/8/8/8/8/R3K2R w KQkq - 0 1", &st);
    StateInfo st2;
    pos.do_move(pos.parse_uci_move("h1h2"), st2);
    CHECK(!pos.can_castle(WHITE_OO));
    CHECK(pos.can_castle(WHITE_OOO));
    CHECK(pos.can_castle(BLACK_OO | BLACK_OOO));
}

TEST_CASE("promotion moves generated") {
    Position pos;
    StateInfo st;
    pos.set("8/P6k/8/8/8/8/8/K7 w - - 0 1", &st);
    int promos = 0;
    for (const auto& m : MoveList<LEGAL>(pos))
        if (move_type(m) == PROMOTION) ++promos;
    CHECK_EQ(promos, 4);
    StateInfo st2;
    const Move m = pos.parse_uci_move("a7a8n");
    CHECK(m != MOVE_NONE);
    pos.do_move(m, st2);
    CHECK_EQ(pos.piece_on(SQ_A8), W_KNIGHT);
    CHECK(pos.pos_is_ok());
}

TEST_CASE("pinned piece cannot leave the pin line") {
    Position pos;
    StateInfo st;
    pos.set("4k3/4r3/8/8/8/8/4B3/4K3 w - - 0 1", &st);
    for (const auto& m : MoveList<LEGAL>(pos)) CHECK(from_sq(m) != SQ_E2);
}

TEST_CASE("checkmate and stalemate detection") {
    Position pos;
    StateInfo st;
    pos.set("rnb1kbnr/pppp1ppp/8/4p3/6Pq/5P2/PPPPP2P/RNBQKBNR w KQkq - 1 3", &st);  // fool's mate
    CHECK(pos.in_check());
    CHECK_EQ(MoveList<LEGAL>(pos).size(), size_t(0));
    pos.set("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", &st);  // stalemate
    CHECK(!pos.in_check());
    CHECK_EQ(MoveList<LEGAL>(pos).size(), size_t(0));
}

TEST_CASE("repetition and fifty move rule") {
    Position pos;
    GameStates states;
    pos.set(StartFEN, states.push());
    const char* moves[] = {"g1f3", "g8f6", "f3g1", "f6g8", "g1f3", "g8f6", "f3g1", "f6g8"};
    for (const char* mv : moves) pos.do_move(pos.parse_uci_move(mv), *states.push());
    CHECK(pos.state()->repetition != 0);
    CHECK(pos.is_draw(1));  // threefold: position occurred three times

    StateInfo st;
    pos.set("4k3/8/8/8/8/8/8/R3K3 w - - 99 80", &st);
    StateInfo st2;
    pos.do_move(pos.parse_uci_move("a1a2"), st2);
    CHECK(pos.is_draw(0));
}

TEST_CASE("insufficient material") {
    Position pos;
    StateInfo st;
    pos.set("4k3/8/8/8/8/8/8/4KN2 w - - 0 1", &st);
    CHECK(pos.insufficient_material());
    pos.set("4kb2/8/8/8/8/8/8/2B1K3 w - - 0 1", &st);  // same coloured bishops (c1, f8 both dark)
    CHECK(pos.insufficient_material());
    pos.set("4k1b1/8/8/8/8/8/8/2B1K3 w - - 0 1", &st);  // opposite coloured bishops
    CHECK(!pos.insufficient_material());
    pos.set("4k3/8/8/8/8/8/8/3NKN2 w - - 0 1", &st);
    CHECK(!pos.insufficient_material());
    pos.set("4k3/8/8/8/8/8/4P3/4K3 w - - 0 1", &st);
    CHECK(!pos.insufficient_material());
}

TEST_CASE("static exchange evaluation") {
    Position pos;
    StateInfo st;
    // Rook takes a pawn defended by a pawn: loses the exchange
    pos.set("4k3/8/3p4/4p3/8/8/8/4R1K1 w - - 0 1", &st);
    CHECK(!pos.see_ge(pos.parse_uci_move("e1e5"), 0));
    // Pawn takes an undefended knight
    pos.set("4k3/8/8/3n4/4P3/8/8/6K1 w - - 0 1", &st);
    CHECK(pos.see_ge(pos.parse_uci_move("e4d5"), 300));
    // Knight takes a pawn defended once, attacked twice: equal trade sequence
    pos.set("1k1r4/1pp4p/p7/4p3/8/P5P1/1PP4P/2K1R3 w - - 0 1", &st);
    CHECK(pos.see_ge(pos.parse_uci_move("e1e5"), 0));
}

TEST_CASE("gives_check agrees with do_move") {
    const char* fens[] = {
        StartFEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/8/1k6/2b5/2pP4/8/5K2/8 b - d3 0 1",
        "5k2/8/8/8/8/8/8/4K2R w K - 0 1",
        "3k4/8/8/8/8/8/8/R3K3 w Q - 0 1",
        "4k3/1P6/8/8/8/8/K7/8 w - - 0 1",
    };
    for (const char* fen : fens) {
        Position pos;
        StateInfo st;
        pos.set(fen, &st);
        for (const auto& m : MoveList<LEGAL>(pos)) {
            const bool predicted = pos.gives_check(m);
            StateInfo st2;
            pos.do_move(m, st2);
            const bool actual = pos.in_check();
            pos.undo_move(m);
            CHECK_EQ(predicted, actual);
        }
    }
}

TEST_CASE("pseudo_legal accepts exactly the legal moves") {
    Position pos;
    StateInfo st;
    pos.set("r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1", &st);
    MoveList<LEGAL> legal(pos);
    int accepted = 0;
    for (int from = 0; from < 64; ++from)
        for (int to = 0; to < 64; ++to) {
            const Move m = make_move(Square(from), Square(to));
            if (pos.pseudo_legal(m) && pos.legal(m)) {
                ++accepted;
                CHECK(legal.contains(m));
            }
        }
    int normalLegal = 0;
    for (const auto& m : legal)
        if (move_type(m) == NORMAL) ++normalLegal;
    CHECK_EQ(accepted, normalLegal);
}
