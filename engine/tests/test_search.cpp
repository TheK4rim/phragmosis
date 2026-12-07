// phragmosis — search tests
// SPDX-License-Identifier: GPL-3.0-or-later
//
// The mate tests compare the search against an independent brute-force mate
// solver built only on the move generator, so a wrong mate distance in the
// search cannot hide behind an equally wrong expectation in the test.
#include <algorithm>
#include <map>
#include <vector>

#include "engine.h"
#include "movegen.h"
#include "position.h"
#include "search.h"
#include "test_framework.h"

using namespace phr;

namespace {

// True if the side to move can force mate within `moves` of its own moves.
bool can_mate_in(Position& pos, int moves);

bool all_replies_lose(Position& pos, int moves) {
    const MoveList<LEGAL> replies(pos);
    if (replies.size() == 0) return pos.checkers() != 0;  // checkmate yes, stalemate no
    if (moves == 0) return false;
    for (const auto& r : replies) {
        StateInfo st;
        pos.do_move(r.move, st);
        const bool mated = can_mate_in(pos, moves);
        pos.undo_move(r.move);
        if (!mated) return false;
    }
    return true;
}

bool can_mate_in(Position& pos, int moves) {
    if (moves <= 0) return false;
    for (const auto& m : MoveList<LEGAL>(pos)) {
        StateInfo st;
        pos.do_move(m.move, st);
        const bool ok = all_replies_lose(pos, moves - 1);
        pos.undo_move(m.move);
        if (ok) return true;
    }
    return false;
}

int shortest_mate(const std::string& fen, int maxMoves) {
    StateInfo st;
    Position pos;
    pos.set(fen, &st);
    for (int n = 1; n <= maxMoves; ++n)
        if (can_mate_in(pos, n)) return n;
    return 0;
}

SearchResult search_fen(const std::string& fen, int depth, size_t threads = 1, const std::vector<std::string>& moves = {}) {
    Engine e;
    e.set_hash(16);
    e.set_threads(threads);
    std::string err;
    if (!e.set_position(fen, moves, &err)) throw std::runtime_error("bad test position: " + err);
    SearchLimits l;
    l.depth = depth;
    return e.search_sync(l);
}

int mate_moves(Value v) {  // positive: we mate in N moves, negative: we are mated
    if (v >= VALUE_MATE_IN_MAX_PLY) return (VALUE_MATE - v + 1) / 2;
    if (v <= VALUE_MATED_IN_MAX_PLY) return -(VALUE_MATE + v) / 2;
    return 0;
}

bool is_legal_in(const std::string& fen, Move m) {
    StateInfo st;
    Position pos;
    pos.set(fen, &st);
    return MoveList<LEGAL>(pos).contains(m);
}

struct MateCase {
    const char* fen;
    int maxMoves;  // depth of the brute-force verification
};

const std::vector<MateCase> MateCases = {
    {"6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1", 1},              // back rank
    {"kbK5/pp6/1P6/8/8/8/8/R7 w - - 0 1", 2},                  // rook sacrifice into zugzwang, pawn mates
    {"r1bqkb1r/pppp1ppp/2n2n2/4p2Q/2B1P3/8/PPPP1PPP/RNB1K1NR w KQkq - 4 4", 1},  // scholar's pattern
    {"6k1/pp4p1/2p5/2bp4/8/P5Pb/1P3rrP/2BRRN1K b - - 0 1", 2}, // doubled rooks on the second rank
    {"r2qkb1r/pp2nppp/3p4/2pNN1B1/2BnP3/3P4/PPP2PPP/R2bK2R w KQkq - 1 1", 2},  // Legal-style mate
    {"r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", 3},              // rook lift, bishop diagonal
    {"6k1/5ppp/8/8/8/8/1q3PPP/3R2K1 b - - 0 1", 2},            // black to move, material but no forced mate
    {"7k/5Q2/6K1/8/8/8/8/8 w - - 0 1", 1},                     // queen and king
    {"8/8/8/8/8/5k2/8/4K2R w K - 0 1", 3},                     // K+R vs K (no short mate expected)
};

}  // namespace

TEST_CASE("search: mate distances agree with brute force") {
    for (const auto& c : MateCases) {
        const int expected = shortest_mate(c.fen, c.maxMoves);
        const SearchResult r = search_fen(c.fen, 2 * c.maxMoves + 6);
        CHECK(r.bestMove != MOVE_NONE);
        CHECK(is_legal_in(c.fen, r.bestMove));
        if (expected > 0) {
            CHECK_EQ(mate_moves(r.score), expected);
            // the move played must itself keep the forced mate
            StateInfo st;
            Position pos;
            pos.set(c.fen, &st);
            StateInfo st2;
            pos.do_move(r.bestMove, st2);
            CHECK(all_replies_lose(pos, expected - 1));
        } else {
            // no mate within the brute-force horizon: the search must not claim one that short
            const int m = mate_moves(r.score);
            CHECK(m <= 0 || m > c.maxMoves);
        }
    }
}

TEST_CASE("search: no legal moves at the root") {
    // checkmate (bishop on d4 covers h8, pawn h7 is protected by the king)
    SearchResult r = search_fen("7k/7P/6K1/8/3B4/8/8/8 b - - 0 1", 5);
    CHECK(r.bestMove == MOVE_NONE);
    CHECK(r.score == mated_in(0));
    // stalemate
    r = search_fen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1", 5);
    CHECK(r.bestMove == MOVE_NONE);
    CHECK(r.score == VALUE_DRAW);
}

TEST_CASE("search: avoids stalemating a lone king") {
    // Qg6 vs Kh8: many queen moves stalemate; the engine must keep winning.
    const std::string fen = "7k/8/6Q1/8/8/8/8/K7 w - - 0 1";
    const SearchResult r = search_fen(fen, 10);
    CHECK(r.bestMove != MOVE_NONE);
    CHECK(r.score > 500);
    StateInfo st, st2;
    Position pos;
    pos.set(fen, &st);
    pos.do_move(r.bestMove, st2);
    CHECK(MoveList<LEGAL>(pos).size() > 0);
}

TEST_CASE("search: fifty-move rule is respected") {
    // A rook up, but the next quiet move completes 100 plies without capture
    // or pawn move: every line is a draw unless it mates at once.
    const SearchResult r = search_fen("8/8/8/4k3/8/8/8/R3K3 w Q - 99 120", 8);
    CHECK(r.bestMove != MOVE_NONE);
    CHECK(std::abs(r.score) <= 2);
}

TEST_CASE("search: threefold repetition with the game history is a draw") {
    // White is a queen down. The kings have shuffled twice; Kh1 now repeats the
    // position after 1...Kb8 for the third time, so it draws while every other
    // move loses. Without the history the search would see a lost position.
    const std::string fen = "k7/8/8/4q3/8/P7/8/7K b - - 0 1";
    const std::vector<std::string> moves = {"a8b8", "h1g1", "b8a8", "g1h1", "a8b8", "h1g1", "b8a8"};
    const SearchResult r = search_fen(fen, 10, 1, moves);
    CHECK(Position::move_to_uci(r.bestMove) == "g1h1");
    CHECK(std::abs(r.score) <= 2);
    // the same position without the history is simply lost
    const SearchResult lost = search_fen("k7/8/8/4q3/8/P7/8/6K1 w - - 0 1", 10);
    CHECK(lost.score < -500);
}

TEST_CASE("search: depth-limited single-thread search is deterministic") {
    const std::string fen = "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10";
    const SearchResult a = search_fen(fen, 9);
    const SearchResult b = search_fen(fen, 9);
    CHECK_EQ(a.nodes, b.nodes);
    CHECK(a.bestMove == b.bestMove);
    CHECK_EQ(a.score, b.score);
}

TEST_CASE("search: multi-threaded search returns a legal move and finds mates") {
    const SearchResult r = search_fen("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", 12, 4);
    CHECK(is_legal_in("r5rk/5p1p/5R2/4B3/8/8/7P/7K w - - 0 1", r.bestMove));
    CHECK_EQ(mate_moves(r.score), 3);
    const SearchResult s = search_fen(StartFEN, 10, 3);
    CHECK(is_legal_in(StartFEN, s.bestMove));
    CHECK(std::abs(s.score) < 150);
}

TEST_CASE("search: MultiPV reports distinct ordered lines") {
    Engine e;
    e.set_hash(16);
    e.multiPV = 3;
    std::map<int, SearchInfo> last;  // multipv index -> last info at the final depth
    int finalDepth = 0;
    e.onInfo = [&](const SearchInfo& i) {
        if (i.depth >= finalDepth) {
            if (i.depth > finalDepth) last.clear();
            finalDepth = i.depth;
            last[i.multiPV] = i;
        }
    };
    e.set_position(StartFEN, {});
    SearchLimits l;
    l.depth = 8;
    e.search_sync(l);
    CHECK_EQ(last.size(), size_t(3));
    CHECK(last[1].pv[0] != last[2].pv[0]);
    CHECK(last[2].pv[0] != last[3].pv[0]);
    CHECK(last[1].pv[0] != last[3].pv[0]);
    CHECK(last[1].score >= last[2].score);
    CHECK(last[2].score >= last[3].score);
}

TEST_CASE("search: searchmoves restricts the root") {
    Engine e;
    e.set_hash(16);
    e.set_position(StartFEN, {});
    SearchLimits l;
    l.depth = 7;
    l.searchmoves = {e.position().parse_uci_move("a2a3"), e.position().parse_uci_move("h2h4")};
    const SearchResult r = e.search_sync(l);
    CHECK(r.bestMove == l.searchmoves[0] || r.bestMove == l.searchmoves[1]);
}

TEST_CASE("search: node limit is honoured") {
    Engine e;
    e.set_hash(16);
    e.set_position(StartFEN, {});
    SearchLimits l;
    l.nodes = 20000;
    const SearchResult r = e.search_sync(l);
    CHECK(r.bestMove != MOVE_NONE);
    CHECK(r.nodes <= 20000 + 2048);
}

TEST_CASE("search: movetime is honoured") {
    Engine e;
    e.set_hash(16);
    e.set_position("r1bq1rk1/ppp1nppp/4n3/3p3Q/3P4/1BP1B3/PP1N2PP/R4RK1 w - - 1 16", {});
    SearchLimits l;
    l.movetime = 300;
    const TimePoint t0 = now();
    const SearchResult r = e.search_sync(l);
    const TimePoint elapsed = now() - t0;
    CHECK(r.bestMove != MOVE_NONE);
    CHECK(elapsed < 300 + 200);
}

TEST_CASE("search: clock time management stays inside the clock") {
    Engine e;
    e.set_hash(16);
    e.set_position(StartFEN, {"e2e4", "c7c5"});
    SearchLimits l;
    l.time[WHITE] = 1000;  // one second left, no increment
    l.time[BLACK] = 1000;
    const TimePoint t0 = now();
    const SearchResult r = e.search_sync(l);
    const TimePoint elapsed = now() - t0;
    CHECK(r.bestMove != MOVE_NONE);
    CHECK(elapsed < 250);
}

TEST_CASE("search: weakened skill levels still play legal moves") {
    for (int skill : {0, 5, 10, 19}) {
        Engine e;
        e.set_hash(16);
        e.skillLevel = skill;
        e.set_position(StartFEN, {"d2d4", "g8f6"});
        SearchLimits l;
        l.depth = 6;
        const SearchResult r = e.search_sync(l);
        CHECK(MoveList<LEGAL>(e.position()).contains(r.bestMove));
    }
}
