// phragmosis — search
// SPDX-License-Identifier: GPL-3.0-or-later
#include "search.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <map>

#include "movepick.h"
#include "nnue.h"
#include "syzygy.h"

namespace phr {

namespace {

int Reductions[MAX_MOVES];  // reduction base, scaled by 1024

int reduction(bool improving, int depth, int moveCount, int delta, int rootDelta) {
    const int scale = Reductions[std::min(depth, MAX_MOVES - 1)] * Reductions[std::min(moveCount, MAX_MOVES - 1)];
    return (scale + 1300 - delta * 800 / std::max(rootDelta, 1)) / 1024 + (!improving && scale > 900);
}

constexpr int futility_move_count(bool improving, int depth) { return improving ? 3 + depth * depth : (3 + depth * depth) / 2; }

Value futility_margin(int depth, bool noTtCutNode, bool improving) {
    return Value((110 - 35 * noTtCutNode) * (depth - improving));
}

int stat_bonus(int d) { return std::min(300 * d - 250, 1500); }
int stat_malus(int d) { return std::min(350 * d - 200, 1300); }

// Add a small random component to draw evaluations to avoid 3-fold blindness
Value value_draw(uint64_t nodes) { return VALUE_DRAW - 1 + Value(nodes & 0x2); }

Value value_to_tt(Value v, int ply) {
    return v >= VALUE_TB_WIN_IN_MAX_PLY ? v + ply : v <= VALUE_TB_LOSS_IN_MAX_PLY ? v - ply : v;
}

Value value_from_tt(Value v, int ply, int r50c) {
    if (v == VALUE_NONE) return VALUE_NONE;
    if (v >= VALUE_TB_WIN_IN_MAX_PLY) {
        // A mate that the 50-move rule might prevent is downgraded to the largest
        // non-decisive value (it must not stay in the mate/tablebase band).
        if (v >= VALUE_MATE_IN_MAX_PLY && VALUE_MATE - v > 99 - r50c) return VALUE_TB_WIN_IN_MAX_PLY - 1;
        return v - ply;
    }
    if (v <= VALUE_TB_LOSS_IN_MAX_PLY) {
        if (v <= VALUE_MATED_IN_MAX_PLY && VALUE_MATE + v > 99 - r50c) return VALUE_TB_LOSS_IN_MAX_PLY + 1;
        return v + ply;
    }
    return v;
}

void update_pv(Move* pv, Move move, const Move* childPv) {
    for (*pv++ = move; childPv && *childPv != MOVE_NONE;) *pv++ = *childPv++;
    *pv = MOVE_NONE;
}

// Skill: weaken play by choosing among the best MultiPV moves with a
// level-dependent random error.
Move skill_pick(const RootMoves& rms, size_t multiPV, int level, PRNG& rng) {
    const Value topScore = rms[0].score;
    const int delta = std::min(int(topScore - rms[multiPV - 1].score), int(PawnValueMg));
    const int weakness = 120 - 2 * level;
    int maxScore = -VALUE_INFINITE;
    Move best = rms[0].pv[0];
    for (size_t i = 0; i < multiPV; ++i) {
        const int push = (weakness * int(topScore - rms[i].score) + delta * int(rng.below(uint64_t(weakness)))) / 128;
        if (rms[i].score + push >= maxScore) {
            maxScore = rms[i].score + push;
            best = rms[i].pv[0];
        }
    }
    return best;
}

}  // namespace

void init_search_tables() {
    Reductions[0] = 0;
    for (int i = 1; i < MAX_MOVES; ++i) Reductions[i] = int(21.0 * std::log(double(i)));
    Eval::init();
}

std::string format_score(Value v) {
    if (std::abs(v) >= VALUE_MATE_IN_MAX_PLY)
        return "mate " + std::to_string(v > 0 ? (VALUE_MATE - v + 1) / 2 : (-VALUE_MATE - v) / 2);
    if (std::abs(v) >= VALUE_TB_WIN_IN_MAX_PLY) {  // tablebase win/loss, |v| = VALUE_TB_WIN - plies
        constexpr int TbCp = 20000;
        const int plies = VALUE_TB_WIN - std::abs(v);
        return "cp " + std::to_string(v > 0 ? TbCp - plies : -TbCp + plies);
    }
    return "cp " + std::to_string(v);
}

// ------------------------------------------------------------------ time management

void TimeManager::init(const SearchLimits& limits, Color us, int ply, int moveOverhead) {
    if (!limits.use_time_management()) return;
    const TimePoint time = limits.time[us], inc = limits.inc[us];
    const int mtg = limits.movestogo ? std::min(limits.movestogo, 50) : 50;
    // Reserve the communication overhead for the remaining moves, but never more
    // than half of the clock (otherwise short time controls collapse to depth 1).
    const TimePoint reserve = std::min<TimePoint>(TimePoint(moveOverhead) * (2 + mtg), time / 2);
    const TimePoint timeLeft = std::max<TimePoint>(1, time + inc * (mtg - 1) - reserve);

    double optScale, maxScale;
    if (!limits.movestogo) {
        optScale = std::min(0.0120 + std::pow(ply + 3.0, 0.45) * 0.0039, 0.20 * double(time) / double(timeLeft));
        maxScale = std::min(7.0, 4.0 + ply / 12.0);
    } else {
        optScale = std::min((0.88 + ply / 116.4) / mtg, 0.88 * double(time) / double(timeLeft));
        maxScale = std::min(6.3, 1.5 + 0.11 * mtg);
    }
    optimumTime = std::max<TimePoint>(1, TimePoint(optScale * double(timeLeft)));
    maximumTime = std::max<TimePoint>(1, TimePoint(std::min(0.8 * double(time) - moveOverhead, maxScale * double(optimumTime))) - 10);
}

// ------------------------------------------------------------------ worker

Worker::Worker(Engine& e, size_t index) : engine(e), idx(index) {
    stateStack = std::make_unique<StateInfo[]>(MAX_PLY + 16);
    mainHistory = std::make_unique<ButterflyHistory>();
    captureHistory = std::make_unique<CaptureHistory>();
    for (auto& a : continuationHistory)
        for (auto& b : a) b = std::make_unique<ContinuationHistory>();
    counterMoves = std::make_unique<CounterMoveHistory>();
    correctionHistory = std::make_unique<CorrectionHistory>();
    pawnTable = std::make_unique<Eval::PawnTable>();
    clear();
}

void Worker::clear() {
    mainHistory->clear();
    captureHistory->clear();
    for (auto& a : continuationHistory)
        for (auto& b : a) b->clear();
    counterMoves->clear();
    correctionHistory->clear();
    pawnTable->clear();
}

Value Worker::raw_eval(const Position& pos) { return evaluate(pos, *pawnTable); }

Value Worker::corrected_eval(const Position& pos, Value raw) const {
    const int c = correctionHistory->table[pos.side_to_move()][pos.pawn_key() & (CorrectionHistorySize - 1)];
    return std::clamp(raw + c / 8, VALUE_TB_LOSS_IN_MAX_PLY + 1, VALUE_TB_WIN_IN_MAX_PLY - 1);
}

void Worker::check_time() {
    if (--callsCnt > 0) return;
    callsCnt = engine.limits.nodes ? std::min(512, int(engine.limits.nodes / 1024) + 1) : 512;

    if (engine.ponderFlag) return;
    const TimePoint elapsed = engine.tm.elapsed();
    const SearchLimits& l = engine.limits;
    if ((l.use_time_management() && completedDepth >= 1 && (elapsed > engine.tm.maximum() || stopOnPonderhit)) ||
        (l.movetime && completedDepth >= 1 && elapsed >= l.movetime) || (l.nodes && engine.nodes_searched() >= l.nodes))
        engine.stopFlag = true;
}

void Worker::report(int depth) {
    if (!engine.onInfo) return;
    lastReportDepth = depth;
    const TimePoint elapsed = std::max<TimePoint>(1, engine.tm.elapsed());
    const uint64_t n = engine.nodes_searched();
    const size_t multiPV = std::min(size_t(engine.multiPV), rootMoves.size());
    for (size_t i = 0; i < multiPV; ++i) {
        const bool updated = rootMoves[i].score != -VALUE_INFINITE;
        if (depth == 1 && !updated && i > 0) continue;
        const int d = updated ? depth : std::max(1, depth - 1);
        Value v = updated ? rootMoves[i].uciScore : rootMoves[i].previousScore;
        if (v == -VALUE_INFINITE) v = VALUE_ZERO;
        const bool tbScore = engine.tbRootInTB && std::abs(v) <= VALUE_TB_WIN;  // a found mate is shown as such
        if (tbScore) v = rootMoves[i].tbScore;
        SearchInfo info;
        info.depth = d;
        info.selDepth = rootMoves[i].selDepth;
        info.multiPV = int(i + 1);
        info.score = v;
        if (i == pvIdx && updated && !tbScore) {
            info.lowerbound = rootMoves[i].scoreLowerbound;
            info.upperbound = rootMoves[i].scoreUpperbound;
        }
        info.nodes = n;
        info.tbHits = engine.tb_hits();
        info.nps = n * 1000 / uint64_t(elapsed);
        info.hashfull = engine.tt.hashfull();
        info.time = elapsed;
        info.pv = rootMoves[i].pv;
        engine.onInfo(info);
    }
}

void Worker::start_searching() {
    if (!is_main()) {
        iterative_deepening();
        return;
    }

    Engine& e = engine;
    if (rootMoves.empty()) {
        rootMoves.emplace_back(MOVE_NONE);
        if (e.onInfo) {
            SearchInfo info;
            info.score = rootPos.checkers() ? -VALUE_MATE : VALUE_DRAW;
            e.onInfo(info);
        }
    } else {
        std::vector<std::unique_ptr<NativeThread>> helpers;
        for (size_t i = 1; i < e.workers.size(); ++i)
            helpers.push_back(std::make_unique<NativeThread>([&e, i]() { e.workers[i]->start_searching(); }));
        iterative_deepening();
        // In infinite or ponder mode the best move must not be sent before "stop"/"ponderhit"
        while (!e.stopFlag && (e.ponderFlag || e.limits.infinite)) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        e.stopFlag = true;
        for (auto& t : helpers) t->join();
    }

    Worker* best = this;
    if (e.multiPV == 1 && !e.limits.depth && e.skillLevel >= 20 && rootMoves[0].pv[0] != MOVE_NONE) best = e.best_worker();

    bestPreviousScore = best->rootMoves[0].score;
    bestPreviousAverageScore = best->rootMoves[0].averageScore;
    // The GUI must see the PV of the move actually played: repeat it when a
    // helper thread was selected or the last printed line was incomplete.
    if (e.onInfo && best->completedDepth > 0 && (best != this || best->lastReportDepth != best->completedDepth))
        best->report(best->completedDepth);

    SearchResult res;
    if (rootMoves.size() == 1 && rootMoves[0].pv[0] == MOVE_NONE) {
        // No legal move: checkmate or stalemate
        res.score = rootPos.checkers() ? mated_in(0) : VALUE_DRAW;
        res.nodes = e.nodes_searched();
        e.lastResult = res;
        if (e.onBestMove) e.onBestMove(MOVE_NONE, MOVE_NONE);
        return;
    }
    res.bestMove = best->rootMoves[0].pv[0];
    res.pv = best->rootMoves[0].pv;
    res.score = best->rootMoves[0].score == -VALUE_INFINITE ? best->rootMoves[0].previousScore : best->rootMoves[0].score;
    if (e.tbRootInTB && std::abs(res.score) <= VALUE_TB_WIN) res.score = best->rootMoves[0].tbScore;
    res.depth = best->completedDepth;
    res.nodes = e.nodes_searched();
    if (e.skillLevel < 20 && rootMoves.size() > 1 && rootMoves[0].pv[0] != MOVE_NONE) {
        res.bestMove = skillMove ? skillMove : skill_pick(rootMoves, std::min<size_t>(4, rootMoves.size()), e.skillLevel, e.skillRng);
        res.pv.assign(1, res.bestMove);
    }
    if (res.pv.size() > 1) {
        res.ponderMove = res.pv[1];
    } else if (res.bestMove != MOVE_NONE) {
        // Try to extract a ponder move from the TT
        StateInfo st;
        rootPos.do_move(res.bestMove, st);
        bool found;
        const TTEntry* tte = e.tt.probe(rootPos.key(), found);
        if (found && tte->move() && MoveList<LEGAL>(rootPos).contains(tte->move())) res.ponderMove = tte->move();
        rootPos.undo_move(res.bestMove);
    }
    e.lastResult = res;
    if (e.onBestMove) e.onBestMove(res.bestMove, res.ponderMove);
}

void Worker::iterative_deepening() {
    Stack stack[MAX_PLY + 10];
    Stack* ss = stack + 7;
    Move pv[MAX_PLY + 1];

    std::memset(static_cast<void*>(stack), 0, sizeof(stack));
    for (int i = 7; i > 0; --i) {
        (ss - i)->continuationHistory = &continuationHistory[0][0]->table[NO_PIECE][0];
        (ss - i)->staticEval = VALUE_NONE;
    }
    for (int i = 0; i <= MAX_PLY + 2; ++i) (ss + i)->ply = i;
    ss->pv = pv;
    pv[0] = MOVE_NONE;

    Value bestValue = -VALUE_INFINITE;
    Value alpha, beta, delta;
    size_t multiPV = std::min(size_t(engine.multiPV), rootMoves.size());
    const bool skillOn = engine.skillLevel < 20;
    if (skillOn) multiPV = std::max<size_t>(multiPV, std::min<size_t>(4, rootMoves.size()));

    if (is_main()) {
        if (bestPreviousScore == VALUE_INFINITE)
            for (auto& v : iterValue) v = VALUE_ZERO;
        else
            for (auto& v : iterValue) v = bestPreviousScore;
        totBestMoveChanges = 0;
        lastBestMove = MOVE_NONE;
        lastBestMoveDepth = 0;
        skillMove = MOVE_NONE;
    }
    int iterIdx = 0;
    double timeReduction = 1.0;

    while (++rootDepth < MAX_PLY && !engine.stopFlag && !(engine.limits.depth && is_main() && rootDepth > engine.limits.depth)) {
        if (skillOn && is_main() && rootDepth > engine.skillLevel + 1) break;  // weaker levels search shallower

        if (is_main()) totBestMoveChanges /= 2;
        for (auto& rm : rootMoves) rm.previousScore = rm.score;
        size_t pvFirst = 0;
        pvLast = 0;

        for (pvIdx = 0; pvIdx < multiPV && !engine.stopFlag; ++pvIdx) {
            // Moves are searched in groups of equal tablebase rank (one group when the root is not in the tables),
            // so a move that spoils a tablebase win is never preferred to one that keeps it.
            if (pvIdx == pvLast) {
                pvFirst = pvLast;
                for (pvLast++; pvLast < rootMoves.size(); pvLast++)
                    if (rootMoves[pvLast].tbRank != rootMoves[pvFirst].tbRank) break;
            }
            selDepth = 0;
            const Value avg = rootMoves[pvIdx].averageScore;
            if (avg == -VALUE_INFINITE || rootDepth < 4) {
                delta = VALUE_INFINITE;
                alpha = -VALUE_INFINITE;
                beta = VALUE_INFINITE;
            } else {
                delta = Value(10 + avg * avg / 15000);
                alpha = std::max(avg - delta, -VALUE_INFINITE);
                beta = std::min(avg + delta, VALUE_INFINITE);
            }

            int failedHighCnt = 0;
            while (true) {
                const int adjustedDepth = std::max(1, rootDepth - failedHighCnt);
                bestValue = search<Root>(rootPos, ss, alpha, beta, adjustedDepth, false);
                std::stable_sort(rootMoves.begin() + long(pvIdx), rootMoves.begin() + long(pvLast));
                if (engine.stopFlag) break;

                if (is_main() && multiPV == 1 && (bestValue <= alpha || bestValue >= beta) && engine.tm.elapsed() > 3000)
                    report(rootDepth);

                if (bestValue <= alpha) {
                    beta = (alpha + beta) / 2;
                    alpha = std::max(bestValue - delta, -VALUE_INFINITE);
                    failedHighCnt = 0;
                    if (is_main()) stopOnPonderhit = false;
                } else if (bestValue >= beta) {
                    beta = std::min(bestValue + delta, VALUE_INFINITE);
                    ++failedHighCnt;
                } else {
                    break;
                }
                delta += delta / 3;
                if (delta > 2000) delta = VALUE_INFINITE;
            }

            std::stable_sort(rootMoves.begin() + long(pvFirst), rootMoves.begin() + long(pvIdx + 1));
            if (is_main() && !engine.stopFlag && (pvIdx + 1 == multiPV || engine.tm.elapsed() > 3000)) report(rootDepth);
        }

        if (!engine.stopFlag) completedDepth = rootDepth;

        if (rootMoves[0].pv[0] != lastBestMove) {
            lastBestMove = rootMoves[0].pv[0];
            lastBestMoveDepth = rootDepth;
        }

        if (engine.limits.mate && bestValue >= VALUE_MATE_IN_MAX_PLY && VALUE_MATE - bestValue <= 2 * engine.limits.mate)
            engine.stopFlag = true;

        // A proven mate does not get better with more depth. Without an explicit
        // depth limit (and outside infinite/ponder analysis) stop well past the
        // mate distance instead of iterating up to MAX_PLY.
        if (is_main() && !engine.limits.depth && !engine.limits.infinite && !engine.ponderFlag && engine.multiPV == 1 &&
            std::abs(bestValue) >= VALUE_MATE_IN_MAX_PLY && rootDepth > 2 * (VALUE_MATE - std::abs(bestValue)) + 8)
            engine.stopFlag = true;

        if (!is_main()) continue;

        if (skillOn && rootDepth == engine.skillLevel + 1 && !engine.stopFlag)
            skillMove = skill_pick(rootMoves, multiPV, engine.skillLevel, engine.skillRng);

        // Soft node limit used for self-play data generation
        if (engine.limits.softNodes && engine.nodes_searched() >= engine.limits.softNodes) engine.stopFlag = true;

        // Decide whether there is time for another iteration
        if (engine.limits.use_time_management() && !engine.stopFlag && !stopOnPonderhit) {
            const double fallingEval =
                std::clamp((66 + 14 * (bestPreviousAverageScore - bestValue) + 6 * (iterValue[iterIdx] - bestValue)) / 616.6, 0.51, 1.51);
            timeReduction = lastBestMoveDepth + 8 < completedDepth ? 1.56 : 0.69;
            const double reductionFactor = (1.4 + previousTimeReduction) / (2.03 * timeReduction);
            double changes = 0;
            for (auto& w : engine.workers) {
                changes += double(w->bestMoveChanges.load());
                w->bestMoveChanges = 0;
            }
            totBestMoveChanges += changes;
            const double instability = 1 + 1.79 * totBestMoveChanges / double(engine.workers.size());
            double totalTime = double(engine.tm.optimum()) * fallingEval * reductionFactor * instability;
            if (rootMoves.size() == 1) totalTime = std::min(500.0, totalTime);

            if (double(engine.tm.elapsed()) > totalTime) {
                if (engine.ponderFlag) stopOnPonderhit = true;
                else engine.stopFlag = true;
            }
        }
        if (engine.limits.movetime && engine.tm.elapsed() >= engine.limits.movetime * 6 / 10 && rootDepth > 8) {
            // next iteration would very likely not finish: save the time
            if (!engine.ponderFlag) engine.stopFlag = true;
        }
        iterValue[iterIdx] = bestValue;
        iterIdx = (iterIdx + 1) & 3;
    }

    if (is_main()) previousTimeReduction = timeReduction;
}

// ------------------------------------------------------------------ main search

template <NodeType nodeType>
Value Worker::search(Position& pos, Stack* ss, Value alpha, Value beta, int depth, bool cutNode) {
    constexpr bool PvNode = nodeType != NonPV;
    constexpr bool rootNode = nodeType == Root;

    if (depth <= 0) return qsearch<PvNode ? PV : NonPV>(pos, ss, alpha, beta);

    Move pv[MAX_PLY + 1];
    Move quietsSearched[32], capturesSearched[32];
    int quietCount = 0, captureCount = 0;

    StateInfo& st = stateStack[ss->ply];
    ss->inCheck = pos.checkers();
    const bool priorCapture = pos.captured_piece() != NO_PIECE;
    const Color us = pos.side_to_move();
    ss->moveCount = 0;
    Value bestValue = -VALUE_INFINITE;
    Value maxValue = VALUE_INFINITE;
    Move bestMove = MOVE_NONE;
    int moveCount = 0;

    if (is_main()) check_time();

    if (PvNode && selDepth < ss->ply + 1) selDepth = ss->ply + 1;

    if (rootNode) rootDelta = std::max(1, beta - alpha);
    if (!rootNode) {
        if (engine.stopFlag.load(std::memory_order_relaxed) || pos.is_draw(ss->ply) || ss->ply >= MAX_PLY)
            return (ss->ply >= MAX_PLY && !ss->inCheck) ? raw_eval(pos) : value_draw(nodes_searched());

        // Mate distance pruning
        alpha = std::max(mated_in(ss->ply), alpha);
        beta = std::min(mate_in(ss->ply + 1), beta);
        if (alpha >= beta) return alpha;
    }

    (ss + 1)->excludedMove = MOVE_NONE;
    (ss + 2)->killers[0] = (ss + 2)->killers[1] = MOVE_NONE;
    (ss + 2)->cutoffCnt = 0;
    ss->doubleExtensions = (ss - 1)->doubleExtensions;
    const Square prevSq = is_ok((ss - 1)->currentMove) ? to_sq((ss - 1)->currentMove) : SQ_NONE;
    ss->statScore = 0;

    // Transposition table lookup
    const Move excludedMove = ss->excludedMove;
    const Key posKey = pos.key();
    TTEntry* tte = engine.tt.probe(posKey, ss->ttHit);
    const Value ttValue = ss->ttHit ? value_from_tt(tte->value(), ss->ply, pos.rule50_count()) : VALUE_NONE;
    const Move ttMove = rootNode ? rootMoves[pvIdx].pv[0] : ss->ttHit ? tte->move() : MOVE_NONE;
    const bool ttCapture = ttMove && pos.capture_or_promotion(ttMove);
    if (!excludedMove) ss->ttPv = PvNode || (ss->ttHit && tte->is_pv());

    // TT cutoff at non-PV nodes
    if (!PvNode && !excludedMove && ss->ttHit && tte->depth() > depth - (ttValue <= beta) && ttValue != VALUE_NONE &&
        (tte->bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER))) {
        if (ttMove && ttValue >= beta) {
            if (!ttCapture) update_quiet_stats(pos, ss, ttMove, stat_bonus(depth));
            // Extra penalty for an early quiet move of the previous ply
            if (prevSq != SQ_NONE && (ss - 1)->moveCount <= 2 && !priorCapture)
                update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, -stat_malus(depth + 1));
        }
        if (pos.rule50_count() < 90) return ttValue;
    }

    // Syzygy WDL probe (only right after a capture or pawn move, without castling rights)
    if (!rootNode && !excludedMove && engine.tbCardinality) {
        const int pieces = pos.count_all();
        if (pieces <= engine.tbCardinality && (pieces < engine.tbCardinality || depth >= engine.tbProbeDepth) &&
            pos.rule50_count() == 0 && !pos.castling_rights()) {
            tb::WDLScore wdl;
            const bool ok = tb::probe_wdl(pos, wdl);
            if (is_main()) callsCnt = 0;  // a probe may hit the disk: check the clock at the next node
            if (ok) {
                tbHits.fetch_add(1, std::memory_order_relaxed);
                const int drawScore = engine.tbUseRule50 ? 1 : 0;
                const Value tbValue = VALUE_TB_WIN - ss->ply;
                const Value value = wdl < -drawScore ? -tbValue : wdl > drawScore ? tbValue : VALUE_DRAW + 2 * wdl * drawScore;
                const Bound b = wdl < -drawScore ? BOUND_UPPER : wdl > drawScore ? BOUND_LOWER : BOUND_EXACT;
                if (b == BOUND_EXACT || (b == BOUND_LOWER ? value >= beta : value <= alpha)) {
                    tte->save(posKey, value_to_tt(value, ss->ply), ss->ttPv, b, std::min(MAX_PLY - 1, depth + 6),
                              MOVE_NONE, VALUE_NONE, engine.tt.generation());
                    return value;
                }
                if (PvNode) {
                    if (b == BOUND_LOWER) {
                        bestValue = value;
                        alpha = std::max(alpha, bestValue);
                    } else {
                        maxValue = value;
                    }
                }
            }
        }
    }

    // Static evaluation
    Value eval, rawEval = VALUE_NONE;
    bool improving;
    if (ss->inCheck) {
        ss->staticEval = eval = VALUE_NONE;
        improving = false;
        goto moves_loop;
    } else if (excludedMove) {
        eval = ss->staticEval;  // reuse the evaluation of the singular search parent
    } else if (ss->ttHit) {
        rawEval = tte->eval();
        if (rawEval == VALUE_NONE) rawEval = raw_eval(pos);
        ss->staticEval = eval = corrected_eval(pos, rawEval);
        if (ttValue != VALUE_NONE && (tte->bound() & (ttValue > eval ? BOUND_LOWER : BOUND_UPPER))) eval = ttValue;
    } else {
        rawEval = raw_eval(pos);
        ss->staticEval = eval = corrected_eval(pos, rawEval);
        tte->save(posKey, VALUE_NONE, ss->ttPv, BOUND_NONE, DEPTH_UNSEARCHED, MOVE_NONE, rawEval, engine.tt.generation());
    }

    // Use the static evaluation difference to improve quiet move ordering
    if (is_ok((ss - 1)->currentMove) && !(ss - 1)->inCheck && !priorCapture && (ss - 1)->staticEval != VALUE_NONE) {
        const int bonus = std::clamp(-10 * int((ss - 1)->staticEval + ss->staticEval), -1600, 1500);
        mainHistory->table[~us][from_to((ss - 1)->currentMove)] << bonus;
    }

    improving = (ss - 2)->staticEval != VALUE_NONE   ? ss->staticEval > (ss - 2)->staticEval
                : (ss - 4)->staticEval != VALUE_NONE ? ss->staticEval > (ss - 4)->staticEval
                                                     : true;

    // Razoring
    if (eval < alpha - 450 - 280 * depth * depth) {
        const Value v = qsearch<NonPV>(pos, ss, alpha - 1, alpha);
        if (v < alpha) return v;
    }

    // Reverse futility pruning
    if (!ss->ttPv && depth < 9 && eval - futility_margin(depth, cutNode && !ss->ttHit, improving) >= beta && eval >= beta &&
        eval < VALUE_KNOWN_WIN)
        return eval;

    // Null move pruning
    if (!PvNode && (ss - 1)->currentMove != MOVE_NULL && (ss - 1)->statScore < 17000 && eval >= beta &&
        eval >= ss->staticEval && ss->staticEval >= beta - 20 * depth + 280 && !excludedMove && pos.non_pawn_material(us) &&
        ss->ply >= nmpMinPly && beta > VALUE_TB_LOSS_IN_MAX_PLY) {
        const int R = std::min(int(eval - beta) / 150, 6) + depth / 3 + 4;
        ss->currentMove = MOVE_NULL;
        ss->continuationHistory = &continuationHistory[0][0]->table[NO_PIECE][0];
        pos.do_null_move(st);
        Value nullValue = -search<NonPV>(pos, ss + 1, -beta, -beta + 1, depth - R, !cutNode);
        pos.undo_null_move();

        if (nullValue >= beta && nullValue < VALUE_TB_WIN_IN_MAX_PLY) {
            if (nmpMinPly || depth < 14) return nullValue;
            // Verification search at high depth (zugzwang protection)
            nmpMinPly = ss->ply + 3 * (depth - R) / 4;
            const Value v = search<NonPV>(pos, ss, beta - 1, beta, depth - R, false);
            nmpMinPly = 0;
            if (v >= beta) return nullValue;
        }
    }

    // Internal iterative reductions
    if (PvNode && !ttMove) depth -= 2;
    if (depth <= 0) return qsearch<PV>(pos, ss, alpha, beta);
    if (cutNode && depth >= 8 && !ttMove) depth -= 2;

    // ProbCut: a good capture whose reduced search beats beta by a margin
    {
        const Value probCutBeta = beta + 175 - 60 * improving;
        if (!PvNode && depth > 3 && std::abs(beta) < VALUE_TB_WIN_IN_MAX_PLY &&
            !(ss->ttHit && tte->depth() >= depth - 3 && ttValue != VALUE_NONE && ttValue < probCutBeta)) {
            MovePicker mp(pos, ttMove, probCutBeta - ss->staticEval, captureHistory.get());
            Move move;
            while ((move = mp.next_move()) != MOVE_NONE) {
                if (move == excludedMove || !pos.legal(move)) continue;
                engine.tt.prefetch(pos.key_after(move));
                ss->currentMove = move;
                ss->continuationHistory = &continuationHistory[ss->inCheck][true]->table[pos.moved_piece(move)][to_sq(move)];
                nodes.fetch_add(1, std::memory_order_relaxed);
                pos.do_move(move, st);
                Value value = -qsearch<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1);
                if (value >= probCutBeta) value = -search<NonPV>(pos, ss + 1, -probCutBeta, -probCutBeta + 1, depth - 4, !cutNode);
                pos.undo_move(move);
                if (value >= probCutBeta) {
                    tte->save(posKey, value_to_tt(value, ss->ply), ss->ttPv, BOUND_LOWER, depth - 3, move,
                              rawEval == VALUE_NONE ? ss->staticEval : rawEval, engine.tt.generation());
                    return value - (probCutBeta - beta);
                }
            }
        }
    }

moves_loop:
    const PieceToHistory* contHist[] = {(ss - 1)->continuationHistory, (ss - 2)->continuationHistory,
                                        (ss - 3)->continuationHistory, (ss - 4)->continuationHistory};
    const Move countermove = prevSq != SQ_NONE ? counterMoves->table[pos.piece_on(prevSq)][prevSq] : MOVE_NONE;
    MovePicker mp(pos, ttMove, depth, mainHistory.get(), captureHistory.get(), contHist, countermove, ss->killers);

    Value value = bestValue;
    bool moveCountPruning = false;
    Move move;

    while ((move = mp.next_move(moveCountPruning)) != MOVE_NONE) {
        if (move == excludedMove) continue;
        if (rootNode && std::find(rootMoves.begin() + long(pvIdx), rootMoves.begin() + long(pvLast), move) ==
                            rootMoves.begin() + long(pvLast))
            continue;
        if (!rootNode && !pos.legal(move)) continue;

        ss->moveCount = ++moveCount;
        if (PvNode) (ss + 1)->pv = nullptr;

        int extension = 0;
        const bool capture = pos.capture_or_promotion(move);
        const Piece movedPiece = pos.moved_piece(move);
        const bool givesCheck = pos.gives_check(move);
        int newDepth = depth - 1;
        const int delta = beta - alpha;
        int r = reduction(improving, depth, moveCount, delta, rootDelta);

        // Pruning at shallow depth
        if (!rootNode && pos.non_pawn_material(us) && bestValue > VALUE_TB_LOSS_IN_MAX_PLY) {
            moveCountPruning = moveCount >= futility_move_count(improving, depth);
            int lmrDepth = newDepth - r;

            if (capture || givesCheck) {
                if (!givesCheck && lmrDepth < 7 && !ss->inCheck) {
                    const PieceType captured = type_of(pos.piece_on(to_sq(move)));
                    const Value futilityValue = ss->staticEval + 230 + 200 * lmrDepth + SeeValue[captured] +
                                                captureHistory->table[movedPiece][to_sq(move)][captured] / 7;
                    if (futilityValue <= alpha) continue;
                }
                if (!pos.see_ge(move, Value(-190 * depth))) continue;
            } else {
                int history = contHist[0]->table[movedPiece][to_sq(move)] + contHist[1]->table[movedPiece][to_sq(move)] +
                              contHist[3]->table[movedPiece][to_sq(move)];
                if (lmrDepth < 6 && history < -3500 * depth) continue;
                history += 2 * mainHistory->table[us][from_to(move)];
                lmrDepth += history / 7000;
                lmrDepth = std::max(lmrDepth, -2);

                if (!ss->inCheck && lmrDepth < 12 &&
                    ss->staticEval + (bestValue < ss->staticEval - 60 ? 120 : 60) + 115 * lmrDepth <= alpha)
                    continue;

                lmrDepth = std::max(lmrDepth, 0);
                if (!pos.see_ge(move, Value(-28 * lmrDepth * lmrDepth))) continue;
            }
        }

        // Extensions
        if (ss->ply < rootDepth * 2) {
            if (!rootNode && move == ttMove && !excludedMove && depth >= 8 && std::abs(ttValue) < VALUE_TB_WIN_IN_MAX_PLY &&
                (tte->bound() & BOUND_LOWER) && tte->depth() >= depth - 3) {
                // Singular extension: is the TT move much better than every alternative?
                const Value singularBeta = ttValue - (64 + 50 * (ss->ttPv && !PvNode)) * depth / 64;
                const int singularDepth = newDepth / 2;
                ss->excludedMove = move;
                value = search<NonPV>(pos, ss, singularBeta - 1, singularBeta, singularDepth, cutNode);
                ss->excludedMove = MOVE_NONE;

                if (value < singularBeta) {
                    extension = 1;
                    if (!PvNode && value < singularBeta - 20 && ss->doubleExtensions <= 10) {
                        extension = 2;
                        depth += depth < 15;
                    }
                } else if (singularBeta >= beta) {
                    return singularBeta;  // multi-cut: several moves beat beta
                } else if (ttValue >= beta) {
                    extension = -2;
                } else if (cutNode) {
                    extension = -1;
                }
            } else if (givesCheck && depth > 7 && pos.see_ge(move, 0)) {
                extension = 1;  // check extension
            }
        }

        newDepth += extension;
        ss->doubleExtensions = (ss - 1)->doubleExtensions + (extension == 2);

        engine.tt.prefetch(pos.key_after(move));
        ss->currentMove = move;
        ss->continuationHistory = &continuationHistory[ss->inCheck][capture]->table[movedPiece][to_sq(move)];
        const uint64_t nodesBefore = nodes_searched();
        nodes.fetch_add(1, std::memory_order_relaxed);
        pos.do_move(move, st);

        // Late move reduction adjustments
        if (ss->ttPv) r -= 1 + (ttValue > alpha) + (ss->ttHit && tte->depth() >= depth);
        if (PvNode) r--;
        if (cutNode) r += 2;
        if (ttCapture) r++;
        if ((ss + 1)->cutoffCnt > 3) r++;
        if (move == ttMove) r = std::max(0, r - 1);

        ss->statScore = 2 * mainHistory->table[us][from_to(move)] + contHist[0]->table[movedPiece][to_sq(move)] +
                        contHist[1]->table[movedPiece][to_sq(move)] + contHist[3]->table[movedPiece][to_sq(move)] - 4000;
        r -= ss->statScore / 14000;

        if (depth >= 2 && moveCount > 1 + rootNode && (!ss->ttPv || !capture || (cutNode && (ss - 1)->moveCount > 1))) {
            const int d = std::clamp(newDepth - r, 1, newDepth + 1);
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, d, true);

            if (value > alpha && d < newDepth) {
                const bool doDeeper = value > bestValue + 50 + 2 * newDepth;
                const bool doShallower = value < bestValue + newDepth;
                newDepth += doDeeper - doShallower;
                if (newDepth > d) value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth, !cutNode);
                const int bonus = value <= alpha ? -stat_malus(newDepth) : value >= beta ? stat_bonus(newDepth) : 0;
                if (bonus) update_continuation_histories(ss, movedPiece, to_sq(move), bonus);
            }
        } else if (!PvNode || moveCount > 1) {
            if (!ttMove && cutNode) r += 2;
            value = -search<NonPV>(pos, ss + 1, -(alpha + 1), -alpha, newDepth - (r > 3), !cutNode);
        }

        if (PvNode && (moveCount == 1 || value > alpha)) {
            (ss + 1)->pv = pv;
            (ss + 1)->pv[0] = MOVE_NONE;
            value = -search<PV>(pos, ss + 1, -beta, -alpha, newDepth, false);
        }

        pos.undo_move(move);

        if (engine.stopFlag.load(std::memory_order_relaxed)) return VALUE_ZERO;

        if (rootNode) {
            RootMove& rm = *std::find(rootMoves.begin(), rootMoves.end(), move);
            rm.averageScore = rm.averageScore != -VALUE_INFINITE ? (2 * value + rm.averageScore) / 3 : value;
            rm.effort += nodes_searched() - nodesBefore;

            if (moveCount == 1 || value > alpha) {
                rm.score = rm.uciScore = value;
                rm.selDepth = selDepth;
                rm.scoreLowerbound = rm.scoreUpperbound = false;
                if (value >= beta) {
                    rm.scoreLowerbound = true;
                    rm.uciScore = beta;
                } else if (value <= alpha) {
                    rm.scoreUpperbound = true;
                    rm.uciScore = alpha;
                }
                rm.pv.resize(1);
                for (Move* m = (ss + 1)->pv; m && *m != MOVE_NONE; ++m) rm.pv.push_back(*m);
                if (moveCount > 1 && !pvIdx) bestMoveChanges.fetch_add(1, std::memory_order_relaxed);
            } else {
                rm.score = -VALUE_INFINITE;
            }
        }

        if (value > bestValue) {
            bestValue = value;
            if (value > alpha) {
                bestMove = move;
                if (PvNode && !rootNode) update_pv(ss->pv, move, (ss + 1)->pv);
                if (value >= beta) {
                    ss->cutoffCnt += 1 + !ttMove;
                    break;
                }
                if (depth > 2 && depth < 12 && beta < VALUE_TB_WIN_IN_MAX_PLY && value > VALUE_TB_LOSS_IN_MAX_PLY) depth -= 1;
                alpha = value;
            }
        }

        if (move != bestMove) {
            if (capture && captureCount < 32) capturesSearched[captureCount++] = move;
            else if (!capture && quietCount < 32) quietsSearched[quietCount++] = move;
        }
    }

    if (!moveCount) {
        bestValue = excludedMove ? alpha : ss->inCheck ? mated_in(ss->ply) : VALUE_DRAW;
    } else if (bestMove) {
        update_all_stats(pos, ss, bestMove, bestValue, beta, prevSq, quietsSearched, quietCount, capturesSearched,
                         captureCount, depth);
    } else if (!priorCapture && prevSq != SQ_NONE) {
        // Bonus for the previous move that caused this fail low
        const int bonus = (depth > 5) + (PvNode || cutNode) + ((ss - 1)->statScore < -15000) + ((ss - 1)->moveCount > 11);
        update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, stat_bonus(depth) * bonus);
    }

    if (PvNode) bestValue = std::min(bestValue, maxValue);
    if (bestValue <= alpha) ss->ttPv = ss->ttPv || ((ss - 1)->ttPv && depth > 3);

    if (!excludedMove && !(rootNode && pvIdx)) {
        const Bound b = bestValue >= beta ? BOUND_LOWER : PvNode && bestMove ? BOUND_EXACT : BOUND_UPPER;
        tte->save(posKey, value_to_tt(bestValue, ss->ply), ss->ttPv, b, depth, bestMove,
                  rawEval == VALUE_NONE ? (ss->ttHit ? tte->eval() : VALUE_NONE) : rawEval, engine.tt.generation());

        // Learn a correction for the static evaluation of this pawn structure
        if (!ss->inCheck && (!bestMove || !pos.capture_or_promotion(bestMove)) && ss->staticEval != VALUE_NONE &&
            !(b == BOUND_LOWER && bestValue <= ss->staticEval) && !(b == BOUND_UPPER && bestValue >= ss->staticEval) &&
            std::abs(bestValue) < VALUE_TB_WIN_IN_MAX_PLY) {
            const int bonus = std::clamp(int(bestValue - ss->staticEval) * depth / 8, -CorrectionHistoryLimit / 4,
                                         CorrectionHistoryLimit / 4);
            correctionHistory->table[us][pos.pawn_key() & (CorrectionHistorySize - 1)] << bonus;
        }
    }
    return bestValue;
}

// ------------------------------------------------------------------ quiescence search

template <NodeType nodeType>
Value Worker::qsearch(Position& pos, Stack* ss, Value alpha, Value beta, int depth) {
    constexpr bool PvNode = nodeType == PV;
    Move pv[MAX_PLY + 1];
    StateInfo& st = stateStack[ss->ply];

    if (PvNode) {
        (ss + 1)->pv = pv;
        ss->pv[0] = MOVE_NONE;
    }

    Move bestMove = MOVE_NONE;
    ss->inCheck = pos.checkers();
    int moveCount = 0;
    const Color us = pos.side_to_move();

    if (PvNode && selDepth < ss->ply + 1) selDepth = ss->ply + 1;

    if (pos.is_draw(ss->ply) || ss->ply >= MAX_PLY)
        return (ss->ply >= MAX_PLY && !ss->inCheck) ? raw_eval(pos) : VALUE_DRAW;

    const int ttDepth = ss->inCheck || depth >= DEPTH_QS ? DEPTH_QS : DEPTH_QS - 1;
    const Key posKey = pos.key();
    bool ttHit;
    TTEntry* tte = engine.tt.probe(posKey, ttHit);
    const Value ttValue = ttHit ? value_from_tt(tte->value(), ss->ply, pos.rule50_count()) : VALUE_NONE;
    const Move ttMove = ttHit ? tte->move() : MOVE_NONE;
    const bool pvHit = ttHit && tte->is_pv();

    if (!PvNode && ttHit && tte->depth() >= ttDepth && ttValue != VALUE_NONE &&
        (tte->bound() & (ttValue >= beta ? BOUND_LOWER : BOUND_UPPER)))
        return ttValue;

    Value bestValue, futilityBase, rawEval = VALUE_NONE;
    if (ss->inCheck) {
        bestValue = futilityBase = -VALUE_INFINITE;
        ss->staticEval = VALUE_NONE;
    } else {
        if (ttHit) {
            rawEval = tte->eval();
            if (rawEval == VALUE_NONE) rawEval = raw_eval(pos);
            ss->staticEval = bestValue = corrected_eval(pos, rawEval);
            if (ttValue != VALUE_NONE && (tte->bound() & (ttValue > bestValue ? BOUND_LOWER : BOUND_UPPER))) bestValue = ttValue;
        } else {
            rawEval = (ss - 1)->currentMove != MOVE_NULL || (ss - 1)->staticEval == VALUE_NONE ? raw_eval(pos)
                                                                                              : -(ss - 1)->staticEval;
            ss->staticEval = bestValue = corrected_eval(pos, rawEval);
        }

        // Stand pat
        if (bestValue >= beta) {
            if (!ttHit)
                tte->save(posKey, value_to_tt(bestValue, ss->ply), false, BOUND_LOWER, DEPTH_NONE, MOVE_NONE, rawEval,
                          engine.tt.generation());
            return bestValue;
        }
        if (bestValue > alpha) alpha = bestValue;
        futilityBase = ss->staticEval + 200;
    }

    const PieceToHistory* contHist[] = {(ss - 1)->continuationHistory, (ss - 2)->continuationHistory,
                                        (ss - 3)->continuationHistory, (ss - 4)->continuationHistory};
    const Square prevSq = is_ok((ss - 1)->currentMove) ? to_sq((ss - 1)->currentMove) : SQ_NONE;
    MovePicker mp(pos, ttMove, depth, mainHistory.get(), captureHistory.get(), contHist);

    Move move;
    while ((move = mp.next_move()) != MOVE_NONE) {
        if (!pos.legal(move)) continue;
        const bool givesCheck = pos.gives_check(move);
        const bool capture = pos.capture_or_promotion(move);
        ++moveCount;

        if (bestValue > VALUE_TB_LOSS_IN_MAX_PLY && pos.non_pawn_material(us)) {
            if (!givesCheck && to_sq(move) != prevSq && futilityBase > VALUE_TB_LOSS_IN_MAX_PLY && move_type(move) != PROMOTION) {
                if (moveCount > 2) continue;
                const Value futilityValue = futilityBase + SeeValue[type_of(pos.piece_on(to_sq(move)))];
                if (futilityValue <= alpha) {
                    bestValue = std::max(bestValue, futilityValue);
                    continue;
                }
                if (futilityBase <= alpha && !pos.see_ge(move, 1)) {
                    bestValue = std::max(bestValue, futilityBase);
                    continue;
                }
            }
            // Quiet checks with a bad continuation history are not worth a node
            if (!capture && !ss->inCheck && contHist[0]->table[pos.moved_piece(move)][to_sq(move)] < 0 &&
                contHist[1]->table[pos.moved_piece(move)][to_sq(move)] < 0)
                continue;
            // Do not search quiet evasions once a non-losing move was found
            if (ss->inCheck && !capture && bestValue > VALUE_TB_LOSS_IN_MAX_PLY && moveCount > 2) continue;
            if (!pos.see_ge(move, Value(-90))) continue;
        }

        engine.tt.prefetch(pos.key_after(move));
        ss->currentMove = move;
        ss->continuationHistory = &continuationHistory[ss->inCheck][capture]->table[pos.moved_piece(move)][to_sq(move)];
        nodes.fetch_add(1, std::memory_order_relaxed);
        pos.do_move(move, st);
        const Value value = -qsearch<nodeType>(pos, ss + 1, -beta, -alpha, depth - 1);
        pos.undo_move(move);

        if (value > bestValue) {
            bestValue = value;
            if (value > alpha) {
                bestMove = move;
                if (PvNode) update_pv(ss->pv, move, (ss + 1)->pv);
                if (value < beta) alpha = value;
                else break;
            }
        }
    }

    if (ss->inCheck && bestValue == -VALUE_INFINITE) return mated_in(ss->ply);

    if (std::abs(bestValue) < VALUE_TB_WIN_IN_MAX_PLY && bestValue >= beta) bestValue = (3 * bestValue + beta) / 4;

    tte->save(posKey, value_to_tt(bestValue, ss->ply), pvHit, bestValue >= beta ? BOUND_LOWER : BOUND_UPPER, ttDepth,
              bestMove, rawEval, engine.tt.generation());
    return bestValue;
}

// ------------------------------------------------------------------ statistics

void Worker::update_continuation_histories(Stack* ss, Piece pc, Square to, int bonus) {
    for (int i : {1, 2, 3, 4, 6}) {
        if (ss->inCheck && i > 2) break;
        if (is_ok((ss - i)->currentMove)) (ss - i)->continuationHistory->table[pc][to] << bonus / (1 + 3 * (i == 3));
    }
}

void Worker::update_quiet_stats(const Position& pos, Stack* ss, Move move, int bonus) {
    if (ss->killers[0] != move) {
        ss->killers[1] = ss->killers[0];
        ss->killers[0] = move;
    }
    const Color us = pos.side_to_move();
    mainHistory->table[us][from_to(move)] << bonus;
    update_continuation_histories(ss, pos.moved_piece(move), to_sq(move), bonus);
    if (is_ok((ss - 1)->currentMove)) {
        const Square prevSq = to_sq((ss - 1)->currentMove);
        counterMoves->table[pos.piece_on(prevSq)][prevSq] = move;
    }
}

void Worker::update_all_stats(const Position& pos, Stack* ss, Move bestMove, Value bestValue, Value beta, Square prevSq,
                              Move* quietsSearched, int quietCount, Move* capturesSearched, int captureCount, int depth) {
    const Piece movedPiece = pos.moved_piece(bestMove);
    const int quietBonus = stat_bonus(depth + 1);
    const int bestBonus = bestValue > beta + 150 ? quietBonus : stat_bonus(depth);
    const int malus = stat_malus(depth);

    if (!pos.capture_or_promotion(bestMove)) {
        update_quiet_stats(pos, ss, bestMove, bestBonus);
        for (int i = 0; i < quietCount; ++i) {
            mainHistory->table[pos.side_to_move()][from_to(quietsSearched[i])] << -malus;
            update_continuation_histories(ss, pos.moved_piece(quietsSearched[i]), to_sq(quietsSearched[i]), -malus);
        }
    } else {
        const PieceType captured = type_of(pos.piece_on(to_sq(bestMove)));
        captureHistory->table[movedPiece][to_sq(bestMove)][captured == NO_PIECE_TYPE ? PAWN : captured] << quietBonus;
    }

    // Extra penalty for a quiet early move that was refuted in the previous ply
    if (prevSq != SQ_NONE && ((ss - 1)->moveCount == 1 + (ss - 1)->ttHit) && pos.captured_piece() == NO_PIECE)
        update_continuation_histories(ss - 1, pos.piece_on(prevSq), prevSq, -malus);

    for (int i = 0; i < captureCount; ++i) {
        const Move m = capturesSearched[i];
        const PieceType captured = type_of(pos.piece_on(to_sq(m)));
        captureHistory->table[pos.moved_piece(m)][to_sq(m)][captured == NO_PIECE_TYPE ? PAWN : captured] << -malus;
    }
}

// ------------------------------------------------------------------ engine

Engine::Engine() {
    tt.resize(16);
    set_threads(1);
    set_position(StartFEN, {});
}

Engine::~Engine() {
    stop();
    wait_for_search_finished();
}

void Engine::set_threads(size_t n) {
    wait_for_search_finished();
    n = std::clamp<size_t>(n, 1, 1024);
    workers.clear();
    for (size_t i = 0; i < n; ++i) workers.push_back(std::make_unique<Worker>(*this, i));
}

void Engine::set_hash(size_t mb) {
    wait_for_search_finished();
    tt.resize(mb, int(workers.size()));
}

void Engine::clear() {
    wait_for_search_finished();
    tt.clear(int(workers.size()));
    for (auto& w : workers) {
        w->clear();
        w->bestPreviousScore = VALUE_INFINITE;
        w->bestPreviousAverageScore = VALUE_INFINITE;
        w->previousTimeReduction = 1.0;
    }
}

bool Engine::set_position(const std::string& fen, const std::vector<std::string>& moves, std::string* error) {
    wait_for_search_finished();
    states.clear();
    pos.set(fen, states.push());
    std::string why;
    if (!pos.pos_is_ok(&why)) {
        if (error) *error = "invalid position: " + why;
        states.clear();
        pos.set(StartFEN, states.push());
        return false;
    }
    for (const auto& ms : moves) {
        const Move m = pos.parse_uci_move(ms);
        if (m == MOVE_NONE) {
            if (error) *error = "illegal move " + ms;
            return false;
        }
        pos.do_move(m, *states.push());
    }
    return true;
}

uint64_t Engine::nodes_searched() const {
    uint64_t n = 0;
    for (const auto& w : workers) n += w->nodes_searched();
    return n;
}

uint64_t Engine::tb_hits() const {
    uint64_t n = 0;
    for (const auto& w : workers) n += w->tbHits.load(std::memory_order_relaxed);
    return n;
}

void Engine::start_thinking(const SearchLimits& l) {
    wait_for_search_finished();
    limits = l;
    stopFlag = false;
    ponderFlag = l.ponder;
    tm.startTime = now();
    tm.init(limits, pos.side_to_move(), pos.game_ply(), moveOverhead);
    tt.new_search();

    RootMoves rootMoves;
    for (const auto& m : MoveList<LEGAL>(pos))
        if (limits.searchmoves.empty() || std::count(limits.searchmoves.begin(), limits.searchmoves.end(), m.move))
            rootMoves.emplace_back(m.move);

    // Syzygy: rank the root moves; probe inside the search only when that ranking is not enough
    tbRootInTB = false;
    tbUseRule50 = syzygy50MoveRule;
    tbProbeDepth = syzygyProbeDepth;
    tbCardinality = syzygyProbeLimit;
    if (tbCardinality > tb::max_pieces()) {  // all available tables are small: probe them at any depth
        tbCardinality = tb::max_pieces();
        tbProbeDepth = 0;
    }
    if (tbCardinality > 0 && pos.count_all() <= tbCardinality && !pos.castling_rights() && !rootMoves.empty()) {
        std::vector<tb::RootRank> ranks;
        const tb::RootProbe kind = tb::rank_root_moves(pos, tbUseRule50, ranks);
        if (kind != tb::RootProbe::Failed) {
            for (auto& rm : rootMoves)
                for (const auto& r : ranks)
                    if (r.move == rm.pv[0]) {
                        rm.tbRank = r.rank;
                        rm.tbScore = r.score;
                    }
            std::stable_sort(rootMoves.begin(), rootMoves.end(),
                             [](const RootMove& a, const RootMove& b) { return a.tbRank > b.tbRank; });
            tbRootInTB = true;
            // With DTZ the ranking already keeps the result; WDL-only rankings need probes to make progress
            if (kind == tb::RootProbe::DTZ || rootMoves[0].tbScore <= VALUE_DRAW) tbCardinality = 0;
        }
    }

    for (auto& w : workers) {
        w->rootPos = pos;
        w->rootState = *pos.state();
        w->rootPos.set_state_pointer(&w->rootState);
        if (nnue::is_active()) nnue::refresh_current(w->rootPos);
        w->rootMoves = rootMoves;
        w->nodes = 0;
        w->tbHits = 0;
        w->bestMoveChanges = 0;
        w->rootDepth = w->completedDepth = w->lastReportDepth = 0;
        w->nmpMinPly = 0;
        w->callsCnt = 0;
        w->stopOnPonderhit = false;
    }
}

void Engine::go(const SearchLimits& l) {
    start_thinking(l);
    searching = true;
    driver = std::make_unique<NativeThread>([this]() {
        workers[0]->start_searching();
        searching = false;
    });
}

SearchResult Engine::search_sync(const SearchLimits& l) {
    start_thinking(l);
    searching = true;
    workers[0]->start_searching();
    searching = false;
    return lastResult;
}

void Engine::stop() { stopFlag = true; }

void Engine::ponderhit() {
    // The search continues normally; time management takes over.
    if (workers[0]->stopOnPonderhit) stopFlag = true;
    ponderFlag = false;
}

void Engine::wait_for_search_finished() {
    if (driver) {
        driver->join();
        driver.reset();
    }
}

Worker* Engine::best_worker() {
    Worker* best = workers[0].get();
    std::map<Move, int64_t> votes;
    Value minScore = VALUE_INFINITE;
    for (auto& w : workers)
        if (w->completedDepth > 0 && w->rootMoves[0].score != -VALUE_INFINITE) minScore = std::min(minScore, w->rootMoves[0].score);
    for (auto& w : workers)
        if (w->completedDepth > 0 && w->rootMoves[0].score != -VALUE_INFINITE)
            votes[w->rootMoves[0].pv[0]] += int64_t(w->rootMoves[0].score - minScore + 14) * w->completedDepth;

    for (auto& wp : workers) {
        Worker* w = wp.get();
        if (w->completedDepth <= 0 || w->rootMoves[0].score == -VALUE_INFINITE) continue;
        const Value bestScore = best->rootMoves[0].score, score = w->rootMoves[0].score;
        if (std::abs(bestScore) >= VALUE_TB_WIN_IN_MAX_PLY) {
            if (score > bestScore) best = w;
        } else if (score >= VALUE_TB_WIN_IN_MAX_PLY ||
                   (votes[w->rootMoves[0].pv[0]] > votes[best->rootMoves[0].pv[0]]) ||
                   (votes[w->rootMoves[0].pv[0]] == votes[best->rootMoves[0].pv[0]] && w->completedDepth > best->completedDepth)) {
            best = w;
        }
    }
    return best;
}

}  // namespace phr
