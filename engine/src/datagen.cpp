// phragmosis — self-play training data generation
// SPDX-License-Identifier: GPL-3.0-or-later
//
//   phragmosis datagen games=10000 threads=4 nodes=5000 out=data/run1.bin
//
// Every worker thread plays complete games against itself with its own search
// instance. Games start from the initial position followed by a few uniformly
// random moves (openings that are already lopsided are rejected). Each move is
// searched with a soft node limit; quiet positions (not in check, best move not
// a capture or promotion, no mate score) are recorded with the search score and
// later labelled with the final game result. Games are adjudicated only on
// clear evidence: a long run of decisive scores, or a long run of near-zero
// scores late in the game. Only completed games are written, so stopping the
// process (SIGINT/SIGTERM) never leaves unlabelled positions behind.
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "dataformat.h"
#include "misc.h"
#include "movegen.h"
#include "nnue.h"
#include "search.h"
#include "uci.h"

namespace phr {

namespace {

std::atomic<bool> gStop{false};

extern "C" void datagen_signal_handler(int) { gStop = true; }

struct Config {
    uint64_t games = 1000;
    int threads = 1;
    uint64_t nodes = 5000;
    int hash = 16;
    int randomPlies = 8;
    int maxPlies = 400;
    uint64_t seed = 1;
    uint64_t maxPositions = 0;
    double maxSeconds = 0;
    std::string out = "datagen.bin";
    std::string stopFile;  // graceful stop when this file appears (portable alternative to signals)
    bool append = false;
    int winScore = 1200;    // decisive adjudication threshold (cp)
    int winPlies = 6;       // ... for this many consecutive plies
    int drawScore = 8;      // draw adjudication threshold (cp)
    int drawPlies = 12;     // ... for this many consecutive plies
    int drawMinPly = 80;    // ... starting at this game ply
    int openingLimit = 300; // reject random openings evaluated beyond this (cp)
};

struct Shared {
    std::mutex fileMutex;
    std::FILE* file = nullptr;
    std::atomic<uint64_t> gamesStarted{0};
    std::atomic<uint64_t> gamesDone{0};
    std::atomic<uint64_t> positions{0};
    std::atomic<uint64_t> whiteWins{0}, draws{0}, blackWins{0};
    std::atomic<uint64_t> adjudicated{0};
    std::atomic<uint64_t> rejectedOpenings{0};
    std::atomic<bool> writeError{false};
};

// 0 = black wins, 1 = draw, 2 = white wins, -1 = game continues
int game_result(const Position& pos) {
    if (MoveList<LEGAL>(pos).size() == 0) return pos.checkers() ? (pos.side_to_move() == WHITE ? 0 : 2) : 1;
    if (pos.rule50_count() >= 100 || pos.is_repetition_draw(0) || pos.insufficient_material()) return 1;
    return -1;
}

void flush(Shared& sh, std::vector<data::Record>& buf) {
    if (buf.empty()) return;
    std::lock_guard<std::mutex> lk(sh.fileMutex);
    if (std::fwrite(buf.data(), sizeof(data::Record), buf.size(), sh.file) != buf.size()) sh.writeError = true;
    std::fflush(sh.file);
    buf.clear();
}

void worker(const Config& cfg, Shared& sh, int index) {
    Engine engine;
    engine.set_hash(size_t(cfg.hash));
    PRNG rng(cfg.seed * 0x9E3779B97F4A7C15ULL + uint64_t(index) * 0xD1B54A32D192ED03ULL + 1);
    const uint32_t gameIdBase = uint32_t(rng.rand64());
    std::vector<data::Record> out;
    std::vector<data::Record> game;
    std::vector<std::string> moves;

    auto limit_reached = [&]() {
        return gStop || sh.writeError || (cfg.maxPositions && sh.positions >= cfg.maxPositions);
    };

    while (!limit_reached()) {
        const uint64_t gameNo = sh.gamesStarted.fetch_add(1);
        if (gameNo >= cfg.games) break;
        const uint32_t gameId = gameIdBase + uint32_t(gameNo);
        engine.clear();
        moves.clear();
        game.clear();

        // Random opening: randomPlies or randomPlies+1 uniformly random moves
        bool openingOk = true;
        const int plies = cfg.randomPlies + int(rng.below(2));
        engine.set_position(StartFEN, {});
        for (int i = 0; i < plies; ++i) {
            const MoveList<LEGAL> legal(engine.position());
            if (legal.size() == 0) {
                openingOk = false;
                break;
            }
            moves.push_back(Position::move_to_uci(legal.begin()[rng.below(legal.size())].move));
            engine.set_position(StartFEN, moves);
        }
        if (openingOk && game_result(engine.position()) != -1) openingOk = false;
        if (openingOk) {
            SearchLimits check;
            check.softNodes = cfg.nodes * 2;
            check.nodes = cfg.nodes * 16;
            const SearchResult r = engine.search_sync(check);
            if (r.bestMove == MOVE_NONE || std::abs(r.score) > cfg.openingLimit) openingOk = false;
        }
        if (!openingOk) {
            sh.rejectedOpenings.fetch_add(1);
            sh.gamesStarted.fetch_sub(1);  // does not count as a game
            continue;
        }

        int result = -1;
        int winRun = 0, winSign = 0, drawRun = 0;
        bool aborted = false;
        for (int ply = plies; ply < cfg.maxPlies; ++ply) {
            if (gStop) {
                aborted = true;
                break;
            }
            const Position& pos = engine.position();
            result = game_result(pos);
            if (result != -1) break;

            SearchLimits limits;
            limits.softNodes = cfg.nodes;
            limits.nodes = cfg.nodes * 16;  // hard cap against iteration blow-ups
            const SearchResult r = engine.search_sync(limits);
            if (r.bestMove == MOVE_NONE) {
                aborted = true;
                break;
            }
            const Color stm = engine.position().side_to_move();
            const int whiteScore = stm == WHITE ? r.score : -r.score;

            // Record quiet positions with a non-mate score
            const Position& p = engine.position();
            if (!p.checkers() && !p.capture_or_promotion(r.bestMove) && std::abs(r.score) < VALUE_KNOWN_WIN)
                game.push_back(data::pack(p, whiteScore, gameId));

            // Adjudication
            if (std::abs(whiteScore) >= cfg.winScore) {
                const int sign = whiteScore > 0 ? 1 : -1;
                winRun = sign == winSign ? winRun + 1 : 1;
                winSign = sign;
            } else {
                winRun = 0;
                winSign = 0;
            }
            drawRun = (ply >= cfg.drawMinPly && std::abs(whiteScore) <= cfg.drawScore) ? drawRun + 1 : 0;
            if (winRun >= cfg.winPlies) {
                result = winSign > 0 ? 2 : 0;
                sh.adjudicated.fetch_add(1);
                break;
            }
            if (drawRun >= cfg.drawPlies) {
                result = 1;
                sh.adjudicated.fetch_add(1);
                break;
            }

            moves.push_back(Position::move_to_uci(r.bestMove));
            engine.set_position(StartFEN, moves);
        }
        if (aborted) break;
        if (result == -1) result = 1;  // reached the ply limit

        for (auto& rec : game) rec.result = uint8_t(result);
        out.insert(out.end(), game.begin(), game.end());
        sh.positions.fetch_add(game.size());
        (result == 2 ? sh.whiteWins : result == 0 ? sh.blackWins : sh.draws).fetch_add(1);
        sh.gamesDone.fetch_add(1);
        if (out.size() >= 4096) flush(sh, out);
    }
    flush(sh, out);
}

bool parse_config(const std::vector<std::string>& args, Config& c, std::string& eval, std::string& err) {
    const auto kv = parse_kv_args(args, 0);
    try {
        for (const auto& [k, v] : kv) {
            if (k == "games") c.games = std::stoull(v);
            else if (k == "threads") c.threads = std::max(1, std::stoi(v));
            else if (k == "nodes") c.nodes = std::max<uint64_t>(100, std::stoull(v));
            else if (k == "hash") c.hash = std::max(1, std::stoi(v));
            else if (k == "random_plies") c.randomPlies = std::max(0, std::stoi(v));
            else if (k == "max_plies") c.maxPlies = std::max(20, std::stoi(v));
            else if (k == "seed") c.seed = std::stoull(v);
            else if (k == "positions") c.maxPositions = std::stoull(v);
            else if (k == "maxtime") c.maxSeconds = std::stod(v);
            else if (k == "out") c.out = v;
            else if (k == "stopfile") c.stopFile = v;
            else if (k == "append") c.append = v == "1" || v == "true";
            else if (k == "eval") eval = v;
            else if (k == "win_score") c.winScore = std::stoi(v);
            else if (k == "draw_score") c.drawScore = std::stoi(v);
            else if (k == "opening_limit") c.openingLimit = std::stoi(v);
            else {
                err = "unknown datagen option '" + k + "'";
                return false;
            }
        }
    } catch (const std::exception&) {
        err = "invalid datagen option value";
        return false;
    }
    return true;
}

}  // namespace

int run_datagen(const std::vector<std::string>& args) {
    Config cfg;
    std::string eval = "current", err;
    if (!parse_config(args, cfg, eval, err)) {
        sync_println("datagen error: ", err);
        return 1;
    }
    if (eval == "hce") nnue::unload();
    else if (eval != "current") {
        if (!nnue::load(eval, err)) {
            sync_println("datagen error: cannot load network: ", err);
            return 1;
        }
        nnue::set_enabled(true);
    }

    Shared sh;
    sh.file = std::fopen(cfg.out.c_str(), cfg.append ? "ab" : "wb");
    if (!sh.file) {
        sync_println("datagen error: cannot open output file ", cfg.out);
        return 1;
    }

    gStop = false;
    auto oldInt = std::signal(SIGINT, datagen_signal_handler);
    auto oldTerm = std::signal(SIGTERM, datagen_signal_handler);

    sync_println("datagen start games=", cfg.games, " threads=", cfg.threads, " nodes=", cfg.nodes, " eval=",
                 nnue::is_active() ? nnue::network_name() : std::string("hce"), " out=", cfg.out, " seed=", cfg.seed);

    const TimePoint start = now();
    {
        std::vector<std::unique_ptr<NativeThread>> threads;
        for (int i = 0; i < cfg.threads; ++i)
            threads.push_back(std::make_unique<NativeThread>([&cfg, &sh, i]() { worker(cfg, sh, i); }));

        // Progress reporting and time limit, from the calling thread
        std::atomic<bool> done{false};
        TimePoint lastReport = start;
        auto report = [&](const char* tag) {
            const double secs = double(std::max<TimePoint>(1, now() - start)) / 1000.0;
            sync_println("datagen ", tag, " games=", sh.gamesDone.load(), " positions=", sh.positions.load(),
                         " elapsed=", int(secs), " positions_per_s=", int(double(sh.positions.load()) / secs),
                         " white_wins=", sh.whiteWins.load(), " draws=", sh.draws.load(), " black_wins=", sh.blackWins.load(),
                         " adjudicated=", sh.adjudicated.load(), " rejected_openings=", sh.rejectedOpenings.load());
        };
        std::thread monitor([&]() {
            while (!done) {
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                if (cfg.maxSeconds > 0 && double(now() - start) / 1000.0 >= cfg.maxSeconds) gStop = true;
                if (!cfg.stopFile.empty() && std::filesystem::exists(cfg.stopFile)) gStop = true;
                if (now() - lastReport >= 5000) {
                    lastReport = now();
                    report("progress");
                }
            }
        });
        for (auto& t : threads) t->join();
        done = true;
        monitor.join();
        report(sh.writeError ? "failed" : gStop ? "stopped" : "done");
    }

    std::signal(SIGINT, oldInt);
    std::signal(SIGTERM, oldTerm);
    std::fclose(sh.file);
    if (sh.writeError) {
        sync_println("datagen error: write failed (disk full?)");
        return 1;
    }
    return 0;
}

}  // namespace phr
