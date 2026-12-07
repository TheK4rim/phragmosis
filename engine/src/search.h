// phragmosis — search
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <atomic>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "eval.h"
#include "history.h"
#include "misc.h"
#include "movegen.h"
#include "position.h"
#include "tt.h"

namespace phr {

struct SearchLimits {
    int64_t time[COLOR_NB] = {0, 0};
    int64_t inc[COLOR_NB] = {0, 0};
    int movestogo = 0;
    int depth = 0;
    int mate = 0;
    int64_t movetime = 0;
    uint64_t nodes = 0;      // hard node limit (UCI "go nodes")
    uint64_t softNodes = 0;  // stop after the iteration exceeding this (self-play)
    bool infinite = false;
    bool ponder = false;
    std::vector<Move> searchmoves;
    bool use_time_management() const { return time[WHITE] || time[BLACK]; }
};

struct RootMove {
    explicit RootMove(Move m) : pv(1, m) {}
    bool operator==(Move m) const { return pv[0] == m; }
    // Sort in descending order
    bool operator<(const RootMove& m) const {
        return m.score != score ? m.score < score : m.previousScore < previousScore;
    }
    Value score = -VALUE_INFINITE;
    Value previousScore = -VALUE_INFINITE;
    Value averageScore = -VALUE_INFINITE;
    Value uciScore = -VALUE_INFINITE;
    bool scoreLowerbound = false;
    bool scoreUpperbound = false;
    int selDepth = 0;
    uint64_t effort = 0;
    int tbRank = 0;        // Syzygy rank at the root (higher is better; 0 when unknown)
    Value tbScore = 0;     // score reported for the move when the root is in the tablebases
    std::vector<Move> pv;
};
using RootMoves = std::vector<RootMove>;

struct Stack {
    Move* pv;
    PieceToHistory* continuationHistory;
    int ply;
    Move currentMove;
    Move excludedMove;
    Move killers[2];
    Value staticEval;
    int statScore;
    int moveCount;
    bool inCheck;
    bool ttPv;
    bool ttHit;
    int doubleExtensions;
    int cutoffCnt;
};

struct SearchInfo {
    int depth = 0;
    int selDepth = 0;
    int multiPV = 1;
    Value score = 0;
    bool lowerbound = false;
    bool upperbound = false;
    uint64_t nodes = 0;
    uint64_t nps = 0;
    int hashfull = 0;
    uint64_t tbHits = 0;
    TimePoint time = 0;
    std::vector<Move> pv;
};

struct SearchResult {
    Move bestMove = MOVE_NONE;
    Move ponderMove = MOVE_NONE;
    Value score = VALUE_NONE;  // side-to-move relative
    int depth = 0;
    uint64_t nodes = 0;
    std::vector<Move> pv;
};

class TimeManager {
   public:
    void init(const SearchLimits& limits, Color us, int ply, int moveOverhead);
    TimePoint optimum() const { return optimumTime; }
    TimePoint maximum() const { return maximumTime; }
    TimePoint elapsed() const { return now() - startTime; }
    TimePoint startTime = 0;

   private:
    TimePoint optimumTime = 0;
    TimePoint maximumTime = 0;
};

class Engine;

enum NodeType { NonPV, PV, Root };

class Worker {
   public:
    Worker(Engine& e, size_t index);
    void clear();
    void start_searching();
    uint64_t nodes_searched() const { return nodes.load(std::memory_order_relaxed); }

   private:
    friend class Engine;
    void iterative_deepening();
    template <NodeType nodeType>
    Value search(Position& pos, Stack* ss, Value alpha, Value beta, int depth, bool cutNode);
    template <NodeType nodeType>
    Value qsearch(Position& pos, Stack* ss, Value alpha, Value beta, int depth = 0);
    Value raw_eval(const Position& pos);
    Value corrected_eval(const Position& pos, Value raw) const;
    void update_all_stats(const Position& pos, Stack* ss, Move bestMove, Value bestValue, Value beta, Square prevSq,
                          Move* quietsSearched, int quietCount, Move* capturesSearched, int captureCount, int depth);
    void update_quiet_stats(const Position& pos, Stack* ss, Move move, int bonus);
    void update_continuation_histories(Stack* ss, Piece pc, Square to, int bonus);
    void check_time();
    void report(int depth);
    bool is_main() const { return idx == 0; }

    Engine& engine;
    size_t idx;
    Position rootPos;
    StateInfo rootState;
    RootMoves rootMoves;
    int rootDepth = 0, completedDepth = 0, selDepth = 0, nmpMinPly = 0, lastReportDepth = 0;
    size_t pvIdx = 0, pvLast = 0;
    std::atomic<uint64_t> nodes{0};
    std::atomic<uint64_t> tbHits{0};
    std::atomic<uint64_t> bestMoveChanges{0};
    int callsCnt = 0;
    int rootDelta = 1;

    // main-thread time management state
    double previousTimeReduction = 1.0;
    Value bestPreviousScore = VALUE_INFINITE;
    Value bestPreviousAverageScore = VALUE_INFINITE;
    Value iterValue[4] = {};
    bool stopOnPonderhit = false;
    double totBestMoveChanges = 0;
    Move lastBestMove = MOVE_NONE;
    int lastBestMoveDepth = 0;
    Move skillMove = MOVE_NONE;

    std::unique_ptr<StateInfo[]> stateStack;
    std::unique_ptr<ButterflyHistory> mainHistory;
    std::unique_ptr<CaptureHistory> captureHistory;
    std::unique_ptr<ContinuationHistory> continuationHistory[2][2];
    std::unique_ptr<CounterMoveHistory> counterMoves;
    std::unique_ptr<CorrectionHistory> correctionHistory;
    std::unique_ptr<Eval::PawnTable> pawnTable;
};

// Owns the transposition table, the worker threads, the current game and the
// search options. One instance per engine "personality": the UCI front end
// uses one, every self-play worker creates its own.
class Engine {
   public:
    Engine();
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    void set_threads(size_t n);
    size_t thread_count() const { return workers.size(); }
    void set_hash(size_t mb);
    size_t hash_mb() const { return tt.size_mb(); }
    void clear();  // clears hash and histories (new game)

    bool set_position(const std::string& fen, const std::vector<std::string>& moves, std::string* error = nullptr);
    const Position& position() const { return pos; }

    void go(const SearchLimits& limits);  // asynchronous
    SearchResult search_sync(const SearchLimits& limits);  // blocking
    void stop();
    void ponderhit();
    void wait_for_search_finished();
    bool is_searching() const { return searching.load(); }
    uint64_t nodes_searched() const;
    uint64_t tb_hits() const;

    // Options
    int multiPV = 1;
    int syzygyProbeLimit = 7;     // largest piece count probed (also limited by the loaded tables)
    int syzygyProbeDepth = 1;     // minimum remaining depth for in-search probes
    bool syzygy50MoveRule = true; // treat cursed wins / blessed losses as draws
    int skillLevel = 20;  // 0..20, 20 = full strength
    int moveOverhead = 30;

    // Output callbacks (may be empty)
    std::function<void(const SearchInfo&)> onInfo;
    std::function<void(Move, Move)> onBestMove;

   private:
    friend class Worker;
    void start_thinking(const SearchLimits& limits);
    Worker* best_worker();

    Position pos;
    GameStates states;
    std::vector<std::unique_ptr<Worker>> workers;
    std::unique_ptr<NativeThread> driver;
    std::atomic<bool> searching{false};

    std::atomic<bool> stopFlag{false};
    std::atomic<bool> ponderFlag{false};
    SearchLimits limits;
    TimeManager tm;
    TranspositionTable tt;
    SearchResult lastResult;

    // Tablebase state for the current search (set in start_thinking)
    int tbCardinality = 0;
    int tbProbeDepth = 1;
    bool tbUseRule50 = true;
    bool tbRootInTB = false;
    PRNG skillRng{0x5EED5EEDULL};
};

std::string format_score(Value v);  // "cp 23" / "mate 3"

}  // namespace phr
