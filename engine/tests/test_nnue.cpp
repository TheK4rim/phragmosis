// phragmosis — evaluation tests: NNUE file format, incremental updates,
// quantisation accuracy and colour symmetry of both evaluations.
// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <vector>

#include "engine.h"
#include "eval.h"
#include "misc.h"
#include "movegen.h"
#include "nnue.h"
#include "position.h"
#include "test_framework.h"

using namespace phr;
namespace fs = std::filesystem;

namespace {

const std::vector<std::string> EvalFens = {
    StartFEN,
    "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 10",
    "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 11",
    "4rrk1/pp1n3p/3q2pQ/2p1pb2/2PP4/2P3N1/P2B2PP/4RRK1 b - - 7 19",
    "rq3rk1/ppp2ppp/1bnpb3/3N2B1/3NP3/7P/PPPQ1PP1/2KR3R w - - 7 14",
    "r1bq1r1k/1pp1n1pp/1p1p4/4p2Q/4Pp2/1BNP4/PPP2PPP/3R1RK1 w - - 2 14",
    "r1bbk1nr/pp3p1p/2n5/1N4p1/2Np1B2/8/PPP2PPP/2KR1B1R w kq - 0 13",
    "2rqkb1r/ppp2p2/2npb1p1/1N1Nn2p/2P1PP2/8/PP2B1PP/R1BQK2R b KQ - 0 11",
    "6k1/6p1/6Pp/ppp5/3pn2P/1P3K2/1PP2P2/3N4 b - - 0 1",
    "3b4/5kp1/1p1p1p1p/pP1PpP1P/P1P1P3/3KN3/8/8 w - - 0 1",
    "8/pp2r1k1/2p1p3/3pP2p/1P1P1P1P/P5KR/8/8 w - - 0 1",
    "5k2/7R/4P2p/5K2/p1r2P1p/8/8/8 b - - 0 1",
    "8/3k4/8/8/8/4B3/4KB2/2B5 w - - 0 1",
    "8/8/8/8/5kp1/P7/8/1K1N4 w - - 0 1",
    "rnbqkb1r/pp1p1ppp/4pn2/2p5/2PP4/2N5/PP2PPPP/R1BQKBNR w KQkq c6 0 4",
    "r3k2r/Pppp1ppp/1b3nbN/nP6/BBP1P3/q4N2/Pp1P2PP/R2Q1RK1 w kq - 0 1",
};

// Mirrors the board vertically and swaps the colours of all pieces.
std::string flip_fen(const std::string& fen) {
    std::istringstream is(fen);
    std::string board, stm, castling, ep, half = "0", full = "1";
    is >> board >> stm >> castling >> ep >> half >> full;
    std::vector<std::string> ranks;
    std::string cur;
    for (char c : board) {
        if (c == '/') {
            ranks.push_back(cur);
            cur.clear();
        } else
            cur += char(std::isupper(static_cast<unsigned char>(c)) ? std::tolower(c) : std::toupper(c));
    }
    ranks.push_back(cur);
    std::reverse(ranks.begin(), ranks.end());
    std::string out;
    for (size_t i = 0; i < ranks.size(); ++i) out += (i ? "/" : "") + ranks[i];
    std::string cr;
    if (castling == "-") cr = "-";
    else
        for (char c : std::string("KQkq")) {
            const char flipped = char(std::isupper(static_cast<unsigned char>(c)) ? std::tolower(c) : std::toupper(c));
            if (castling.find(flipped) != std::string::npos) cr += c;
        }
    if (ep != "-") ep[1] = ep[1] == '3' ? '6' : '3';
    return out + " " + (stm == "w" ? "b" : "w") + " " + cr + " " + ep + " " + half + " " + full;
}

struct TempDir {
    fs::path path;
    TempDir() {
        PRNG rng(uint64_t(now()) ^ 0xA5A5ULL);
        path = fs::temp_directory_path() / ("phragmosis_test_" + std::to_string(rng.rand64() % 1000000000ULL));
        fs::create_directories(path);
    }
    ~TempDir() {
        std::error_code ec;
        fs::remove_all(path, ec);
    }
};

// Loads a random (deterministic) network for the duration of a test.
struct RandomNetwork {
    TempDir dir;
    nnue::FloatNetwork fn;
    std::string pnn;
    explicit RandomNetwork(int hidden, uint64_t seed) {
        PRNG rng(seed);
        fn.init(hidden);
        auto u = [&](double lo, double hi) { return float(lo + (hi - lo) * rng.uniform()); };
        for (auto& w : fn.ftWeights) w = u(-0.1, 0.1);
        for (auto& b : fn.ftBias) b = u(0.0, 0.2);
        for (auto& w : fn.outWeights) w = u(-0.5, 0.5);
        fn.outBias = u(-0.05, 0.05);
        const std::string pfw = (dir.path / "net.pfw").string();
        pnn = (dir.path / "net.pnn").string();
        std::string err;
        if (!fn.save(pfw, err)) throw std::runtime_error(err);
        if (!nnue::quantize_file(pfw, pnn, "unit-test-random", err)) throw std::runtime_error(err);
        if (!nnue::load(pnn, err)) throw std::runtime_error(err);
        nnue::set_enabled(true);
    }
    ~RandomNetwork() { nnue::unload(); }
};

float float_eval(const nnue::FloatNetwork& fn, const Position& pos) {
    std::vector<int> us, them;
    const Color stm = pos.side_to_move();
    for (Bitboard b = pos.pieces(); b;) {
        const Square s = pop_lsb(b);
        us.push_back(nnue::feature_index(stm, pos.piece_on(s), s));
        them.push_back(nnue::feature_index(~stm, pos.piece_on(s), s));
    }
    return nnue::forward_float(fn, us.data(), them.data(), int(us.size()));
}

}  // namespace

TEST_CASE("eval: flip_fen helper round-trips") {
    for (const auto& f : EvalFens) {
        StateInfo st1, st2;
        Position a, b;
        a.set(f, &st1);
        b.set(flip_fen(flip_fen(f)), &st2);
        CHECK_EQ(a.fen(), b.fen());
    }
}

TEST_CASE("eval: handcrafted evaluation is colour symmetric") {
    auto pawns = std::make_unique<Eval::PawnTable>();
    for (const auto& f : EvalFens) {
        StateInfo st1, st2;
        Position a, b;
        a.set(f, &st1);
        b.set(flip_fen(f), &st2);
        pawns->clear();
        const Value va = Eval::evaluate_hce(a, *pawns);
        pawns->clear();
        const Value vb = Eval::evaluate_hce(b, *pawns);
        if (va != vb) std::cout << "       asymmetric: " << f << " " << va << " vs " << vb << std::endl;
        CHECK_EQ(va, vb);
    }
}

TEST_CASE("eval: trace terms add up to the evaluation") {
    auto pawns = std::make_unique<Eval::PawnTable>();
    for (const auto& f : EvalFens) {
        StateInfo st;
        Position pos;
        pos.set(f, &st);
        Eval::Trace t;
        const Value v = Eval::evaluate_hce(pos, *pawns, &t);
        CHECK(t.phase >= 0 && t.phase <= 24);
        CHECK(std::abs(v) < VALUE_KNOWN_WIN + 1000);
        // trace is white-relative without tempo; evaluation is side-to-move relative with tempo
        const Value stmTrace = pos.side_to_move() == WHITE ? t.whiteRelative : -t.whiteRelative;
        CHECK(std::abs(v - stmTrace) <= 40);
    }
}

TEST_CASE("nnue: incremental accumulators match a full refresh") {
    RandomNetwork rn(64, 12345);
    CHECK(nnue::is_active());
    PRNG rng(777);
    for (const std::string& startFen : {std::string(StartFEN), EvalFens[1], EvalFens.back()}) {
        std::vector<std::unique_ptr<StateInfo>> states;
        states.push_back(std::make_unique<StateInfo>());
        Position pos;
        pos.set(startFen, states.back().get());
        std::vector<Move> played;  // MOVE_NULL for null moves
        for (int step = 0; step < 400; ++step) {
            if (rng.below(10) < 4) CHECK_EQ(nnue::evaluate(pos), nnue::evaluate_fresh(pos));
            const uint64_t r = rng.below(100);
            if (r < 12 && !played.empty()) {  // undo a few plies
                int n = int(1 + rng.below(3));
                while (n-- && !played.empty()) {
                    if (played.back() == MOVE_NULL) pos.undo_null_move();
                    else pos.undo_move(played.back());
                    played.pop_back();
                    states.pop_back();
                }
                continue;
            }
            if (r < 17 && !pos.checkers() && !played.empty() && played.back() != MOVE_NULL) {
                states.push_back(std::make_unique<StateInfo>());
                pos.do_null_move(*states.back());
                played.push_back(MOVE_NULL);
                continue;
            }
            const MoveList<LEGAL> moves(pos);
            if (moves.size() == 0 || pos.rule50_count() > 90) break;
            const Move m = moves.begin()[rng.below(moves.size())].move;
            states.push_back(std::make_unique<StateInfo>());
            pos.do_move(m, *states.back());
            played.push_back(m);
        }
        CHECK_EQ(nnue::evaluate(pos), nnue::evaluate_fresh(pos));
    }
}

TEST_CASE("nnue: long walks fall back to a refresh correctly") {
    RandomNetwork rn(32, 99);
    PRNG rng(4242);
    std::vector<std::unique_ptr<StateInfo>> states;
    states.push_back(std::make_unique<StateInfo>());
    Position pos;
    pos.set(StartFEN, states.back().get());
    CHECK_EQ(nnue::evaluate(pos), nnue::evaluate_fresh(pos));  // anchor the root
    for (int step = 0; step < 150; ++step) {  // > MaxWalk plies without evaluating
        const MoveList<LEGAL> moves(pos);
        if (moves.size() == 0) break;
        states.push_back(std::make_unique<StateInfo>());
        pos.do_move(moves.begin()[rng.below(moves.size())].move, *states.back());
    }
    CHECK_EQ(nnue::evaluate(pos), nnue::evaluate_fresh(pos));
}

TEST_CASE("nnue: quantised network tracks the float network") {
    RandomNetwork rn(128, 2024);
    for (const auto& f : EvalFens) {
        StateInfo st;
        Position pos;
        pos.set(f, &st);
        const double fl = double(float_eval(rn.fn, pos)) * nnue::Scale;
        const double q = double(nnue::evaluate_fresh(pos));
        if (std::abs(fl - q) > 20) std::cout << "       " << f << " float " << fl << " quantised " << q << std::endl;
        CHECK(std::abs(fl - q) <= 20);
    }
}

TEST_CASE("nnue: evaluation is colour symmetric") {
    RandomNetwork rn(64, 31337);
    for (const auto& f : EvalFens) {
        StateInfo st1, st2;
        Position a, b;
        a.set(f, &st1);
        b.set(flip_fen(f), &st2);
        CHECK_EQ(nnue::evaluate_fresh(a), nnue::evaluate_fresh(b));
    }
}

TEST_CASE("nnue: corrupted and truncated files are rejected") {
    RandomNetwork rn(32, 5);
    std::vector<char> bytes;
    {
        std::ifstream in(rn.pnn, std::ios::binary);
        bytes.assign(std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>());
    }
    CHECK(bytes.size() > 1000);
    const std::string bad = (rn.dir.path / "bad.pnn").string();
    std::string err;

    std::vector<char> corrupted = bytes;
    corrupted[corrupted.size() / 2] ^= 0x10;
    std::ofstream(bad, std::ios::binary | std::ios::trunc).write(corrupted.data(), std::streamsize(corrupted.size()));
    CHECK(!nnue::load(bad, err));
    CHECK(err.find("checksum") != std::string::npos);

    std::ofstream(bad, std::ios::binary | std::ios::trunc).write(bytes.data(), std::streamsize(bytes.size() - 100));
    CHECK(!nnue::load(bad, err));

    std::vector<char> wrongMagic = bytes;
    wrongMagic[0] = 'X';
    std::ofstream(bad, std::ios::binary | std::ios::trunc).write(wrongMagic.data(), std::streamsize(wrongMagic.size()));
    CHECK(!nnue::load(bad, err));

    CHECK(!nnue::load((rn.dir.path / "missing.pnn").string(), err));
    // a failed load must not have replaced the good network
    CHECK(nnue::load(rn.pnn, err));
}

TEST_CASE("nnue: evaluation dispatch never mixes HCE and NNUE") {
    StateInfo st;
    Position pos;
    pos.set(EvalFens[1], &st);
    auto pawns = std::make_unique<Eval::PawnTable>();
    const Value hce = evaluate(pos, *pawns);
    {
        RandomNetwork rn(32, 8);
        StateInfo st2;
        Position p2;
        p2.set(EvalFens[1], &st2);
        // With a network active the main entry point is the pure network output
        // (only the shared fifty-move damping and clamping apply; rule50 is 0 here).
        CHECK_EQ(evaluate(p2, *pawns), nnue::evaluate(p2));
        nnue::set_enabled(false);
        CHECK_EQ(evaluate(p2, *pawns), hce);
        nnue::set_enabled(true);
    }
    CHECK(!nnue::is_loaded());
    CHECK_EQ(evaluate(pos, *pawns), hce);
}
