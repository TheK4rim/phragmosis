// phragmosis — SAN and PGN tests
// SPDX-License-Identifier: GPL-3.0-or-later
#include <deque>
#include <sstream>
#include <string>
#include <vector>

#include "engine.h"
#include "movegen.h"
#include "notation.h"
#include "position.h"
#include "test_framework.h"

using namespace phr;
using namespace phr::notation;

namespace {

std::string san_of(const std::string& fen, const std::string& uci) {
    Position pos;
    StateInfo st;
    pos.set(fen, &st);
    const Move m = pos.parse_uci_move(uci);
    return m == MOVE_NONE ? "<illegal>" : to_san(pos, m);
}

std::string uci_of(const std::string& fen, const std::string& san) {
    Position pos;
    StateInfo st;
    pos.set(fen, &st);
    return Position::move_to_uci(parse_san(pos, san));
}

std::vector<PgnGame> read_all(const std::string& text) {
    std::istringstream in(text);
    PgnReader reader(in);
    std::vector<PgnGame> games;
    PgnGame g;
    while (reader.next(g)) games.push_back(g);
    return games;
}

std::string final_fen(const PgnGame& g) {
    Position pos;
    std::deque<StateInfo> states(1);
    pos.set(g.startFen, &states.back());
    for (const Move m : g.moves) {
        states.emplace_back();
        pos.do_move(m, states.back());
    }
    return pos.fen();
}

}  // namespace

TEST_CASE("san: pieces, pawns, captures, castling, promotions, checks") {
    CHECK_EQ(san_of(StartFEN, "e2e4"), std::string("e4"));
    CHECK_EQ(san_of(StartFEN, "g1f3"), std::string("Nf3"));
    const char* kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    CHECK_EQ(san_of(kiwipete, "e1g1"), std::string("O-O"));
    CHECK_EQ(san_of(kiwipete, "e1c1"), std::string("O-O-O"));
    CHECK_EQ(san_of(kiwipete, "d5e6"), std::string("dxe6"));
    CHECK_EQ(san_of(kiwipete, "e5f7"), std::string("Nxf7"));
    CHECK_EQ(san_of(kiwipete, "f3f6"), std::string("Qxf6"));
    // en passant
    CHECK_EQ(san_of("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "e5f6"), std::string("exf6"));
    // promotions, with capture, check and mate
    CHECK_EQ(san_of("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a7a8q"), std::string("a8=Q"));
    CHECK_EQ(san_of("1n5k/P7/8/8/8/8/8/K7 w - - 0 1", "a7b8n"), std::string("axb8=N"));
    CHECK_EQ(san_of("7k/P7/8/8/8/8/8/K7 w - - 0 1", "a7a8q"), std::string("a8=Q+"));
    CHECK_EQ(san_of("6k1/5ppp/8/8/8/8/8/K2R4 w - - 0 1", "d1d8"), std::string("Rd8#"));
    CHECK_EQ(san_of("6k1/5ppp/8/8/8/8/8/K2R4 w - - 0 1", "d1d7"), std::string("Rd7"));
}

TEST_CASE("san: disambiguation by file, rank and square") {
    // knights on b1 and f1 can both reach d2: file
    CHECK_EQ(san_of("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "b1d2"), std::string("Nbd2"));
    // rooks on a1 and a5 can both reach a3: rank
    CHECK_EQ(san_of("4k3/8/8/R7/8/8/8/R3K3 w - - 0 1", "a1a3"), std::string("R1a3"));
    // queens on a1, a3 and c1 can all reach b2: the square of origin
    CHECK_EQ(san_of("4k3/8/8/8/8/Q7/8/Q1Q1K3 w - - 0 1", "a1b2"), std::string("Qa1b2"));
    CHECK_EQ(san_of("4k3/8/8/8/8/Q7/8/Q1Q1K3 w - - 0 1", "c1b2"), std::string("Qcb2"));
    // a pinned knight does not count: no disambiguation needed
    CHECK_EQ(san_of("4k3/4r3/8/8/8/8/4N3/2N1K3 w - - 0 1", "c1d3"), std::string("Nd3"));
}

TEST_CASE("san: parsing accepts the usual variants and rejects the rest") {
    CHECK_EQ(uci_of(StartFEN, "e4"), std::string("e2e4"));
    CHECK_EQ(uci_of(StartFEN, "Nf3"), std::string("g1f3"));
    CHECK_EQ(uci_of(StartFEN, "Ngf3"), std::string("g1f3"));
    CHECK_EQ(uci_of(StartFEN, "Ng1f3"), std::string("g1f3"));
    CHECK_EQ(uci_of(StartFEN, "Ng1-f3"), std::string("g1f3"));
    CHECK_EQ(uci_of(StartFEN, "Nf3!?"), std::string("g1f3"));
    CHECK_EQ(uci_of(StartFEN, "e5"), std::string("0000"));
    CHECK_EQ(uci_of(StartFEN, "Nd2"), std::string("0000"));
    CHECK_EQ(uci_of(StartFEN, "O-O"), std::string("0000"));
    CHECK_EQ(uci_of(StartFEN, "xyz"), std::string("0000"));
    CHECK_EQ(uci_of(StartFEN, ""), std::string("0000"));
    const char* kiwipete = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1";
    CHECK_EQ(uci_of(kiwipete, "O-O"), std::string("e1g1"));
    CHECK_EQ(uci_of(kiwipete, "0-0-0"), std::string("e1c1"));
    CHECK_EQ(uci_of(kiwipete, "dxe6"), std::string("d5e6"));
    CHECK_EQ(uci_of(kiwipete, "Qxf6+"), std::string("f3f6"));
    // ambiguous without disambiguation
    CHECK_EQ(uci_of("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "Nd2"), std::string("0000"));
    CHECK_EQ(uci_of("4k3/8/8/8/8/8/8/1N2KN2 w - - 0 1", "Nfd2"), std::string("f1d2"));
    // promotions: with or without '=', never implied
    CHECK_EQ(uci_of("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a8=Q"), std::string("a7a8q"));
    CHECK_EQ(uci_of("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a8N"), std::string("a7a8n"));
    CHECK_EQ(uci_of("8/P6k/8/8/8/8/8/K7 w - - 0 1", "a8"), std::string("0000"));
    CHECK_EQ(uci_of("rnbqkbnr/ppp1p1pp/8/3pPp2/8/8/PPPP1PPP/RNBQKBNR w KQkq f6 0 3", "exf6 e.p."), std::string("e5f6"));
}

TEST_CASE("san: every legal move round-trips in many positions") {
    const char* fens[] = {
        StartFEN,
        "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
        "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
        "rnbq1k1r/pp1Pbppp/2p5/8/2B5/8/PPP1NnPP/RNBQK2R w KQ - 1 8",
        "4k3/8/8/8/8/Q7/8/Q1Q1K3 w - - 0 1",
    };
    for (const char* fen : fens) {
        Position pos;
        StateInfo st;
        pos.set(fen, &st);
        for (const auto& em : MoveList<LEGAL>(pos)) {
            const Move m = em;
            CHECK_EQ(Position::move_to_uci(parse_san(pos, to_san(pos, m))), Position::move_to_uci(m));
        }
    }
}

TEST_CASE("pgn: tags, comments, variations, NAGs, escapes and several games") {
    const std::string text =
        "% an escape line\n"
        "[Event \"Test \\\"quoted\\\" event\"]\n"
        "[Site \"?\"]\n"
        "[White \"A\"]\n[Black \"B\"]\n[Result \"1-0\"]\n"
        "\n"
        "1. e4 {a comment (with parentheses)} e5 2. Nf3 $1 (2. f4 exf4 (2... d5) 3. Nf3) Nc6\n"
        "3.Bb5 a6 ; rest of the line is a comment 4. Nonsense\n"
        "4. Ba4 Nf6 5. O-O!? Be7 1-0\n"
        "\n"
        "[Event \"Second\"]\n"
        "[SetUp \"1\"]\n"
        "[FEN \"4k3/8/8/8/8/8/4P3/4K3 w - - 0 1\"]\n"
        "\n"
        "1. e4 Kd7 2. e5 *\n"
        "\n"
        "1. d4 d5\n"
        "[Event \"Fourth, without a result token before it\"]\n"
        "\n"
        "1. c4 e5 1/2-1/2\n";
    const auto games = read_all(text);
    CHECK_EQ(games.size(), size_t(4));
    CHECK_EQ(games[0].tag("Event"), std::string("Test \"quoted\" event"));
    CHECK_EQ(games[0].result, std::string("1-0"));
    CHECK(games[0].error.empty());
    CHECK_EQ(games[0].moves.size(), size_t(10));
    CHECK_EQ(final_fen(games[0]), std::string("r1bqk2r/1pppbppp/p1n2n2/4p3/B3P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 4 6"));
    CHECK_EQ(games[1].moves.size(), size_t(3));
    CHECK_EQ(games[1].result, std::string("*"));
    CHECK_EQ(final_fen(games[1]), std::string("8/3k4/8/4P3/8/8/8/4K3 b - - 0 2"));
    CHECK_EQ(games[2].moves.size(), size_t(2));
    CHECK(games[2].tags.empty());
    CHECK_EQ(games[3].tag("Event"), std::string("Fourth, without a result token before it"));
    CHECK_EQ(games[3].result, std::string("1/2-1/2"));
}

TEST_CASE("pgn: an illegal move ends the main line with an error") {
    const auto games = read_all("[Event \"x\"]\n\n1. e4 e5 2. Ke3 Nc6 1-0\n\n[Event \"y\"]\n\n1. d4 *\n");
    CHECK_EQ(games.size(), size_t(2));
    CHECK_EQ(games[0].moves.size(), size_t(2));
    CHECK(!games[0].error.empty());
    CHECK_EQ(games[0].result, std::string("1-0"));
    CHECK(games[1].error.empty());
    CHECK_EQ(games[1].moves.size(), size_t(1));
}

TEST_CASE("pgn: writing and reading back gives the same game") {
    PgnGame g;
    g.set_tag("Event", "Round trip");
    g.set_tag("White", "phragmosis");
    g.set_tag("Black", "phragmosis \"copy\"");
    g.set_tag("TimeControl", "60+1");
    Position pos;
    std::deque<StateInfo> states(1);
    pos.set(StartFEN, &states.back());
    for (const char* uci : {"e2e4", "c7c5", "g1f3", "d7d6", "d2d4", "c5d4", "f3d4", "g8f6", "b1c3", "a7a6", "c1e3",
                            "e7e5", "d4b3", "c8e6", "f2f3", "f8e7", "d1d2", "e8g8", "e1c1"}) {
        const Move m = pos.parse_uci_move(uci);
        CHECK(m != MOVE_NONE);
        g.moves.push_back(m);
        states.emplace_back();
        pos.do_move(m, states.back());
    }
    g.result = "*";
    const std::string text = write_pgn(g);
    CHECK(text.find("[Event \"Round trip\"]") == 0);
    CHECK(text.find("[Black \"phragmosis \\\"copy\\\"\"]") != std::string::npos);
    CHECK(text.find("[TimeControl \"60+1\"]") != std::string::npos);
    CHECK(text.find("10. O-O-O *") != std::string::npos);
    const auto back = read_all(text);
    CHECK_EQ(back.size(), size_t(1));
    CHECK(back[0].moves == g.moves);
    CHECK_EQ(back[0].tag("Black"), g.tag("Black"));

    PgnGame b;
    b.startFen = "4k3/8/8/8/8/8/4P3/4K3 b - - 0 7";
    Position p2;
    StateInfo s2;
    p2.set(b.startFen, &s2);
    b.moves.push_back(p2.parse_uci_move("e8d7"));
    b.result = "1/2-1/2";
    const std::string t2 = write_pgn(b);
    CHECK(t2.find("[FEN \"4k3/8/8/8/8/8/4P3/4K3 b - - 0 7\"]") != std::string::npos);
    CHECK(t2.find("7... Kd7 1/2-1/2") != std::string::npos);
    const auto back2 = read_all(t2);
    CHECK_EQ(back2.size(), size_t(1));
    CHECK(back2[0].moves == b.moves);
}
