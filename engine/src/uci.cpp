// phragmosis — UCI protocol front end
// SPDX-License-Identifier: GPL-3.0-or-later
#include "uci.h"
#include "syzygy.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <sstream>

#include "engine.h"
#include "eval.h"
#include "misc.h"
#include "nnue.h"
#include "search.h"

namespace phr {

namespace fs = std::filesystem;

std::map<std::string, std::string> parse_kv_args(const std::vector<std::string>& args, size_t start) {
    std::map<std::string, std::string> kv;
    for (size_t i = start; i < args.size(); ++i) {
        const auto pos = args[i].find('=');
        if (pos == std::string::npos) kv[args[i]] = "1";
        else kv[args[i].substr(0, pos)] = args[i].substr(pos + 1);
    }
    return kv;
}

namespace {

std::string pv_to_string(const std::vector<Move>& pv) {
    std::string s;
    for (Move m : pv) {
        if (m == MOVE_NONE) break;
        if (!s.empty()) s += ' ';
        s += Position::move_to_uci(m);
    }
    return s;
}

void print_info(const SearchInfo& info) {
    std::ostringstream ss;
    ss << "info depth " << info.depth << " seldepth " << info.selDepth << " multipv " << info.multiPV << " score "
       << format_score(info.score);
    if (info.lowerbound) ss << " lowerbound";
    if (info.upperbound) ss << " upperbound";
    ss << " nodes " << info.nodes << " nps " << info.nps << " hashfull " << info.hashfull << " tbhits " << info.tbHits << " time " << info.time;
    if (!info.pv.empty() && info.pv[0] != MOVE_NONE) ss << " pv " << pv_to_string(info.pv);
    sync_println(ss.str());
}

void print_bestmove(Move best, Move ponder) {
    std::string s = "bestmove " + (best == MOVE_NONE ? std::string("(none)") : Position::move_to_uci(best));
    if (ponder != MOVE_NONE) s += " ponder " + Position::move_to_uci(ponder);
    sync_println(s);
}

std::vector<std::string> tokens_of(std::istringstream& is) {
    std::vector<std::string> v;
    std::string t;
    while (is >> t) v.push_back(t);
    return v;
}

}  // namespace

UCI::UCI(int, char** argv) {
    engine = new Engine();
    engine->set_hash(64);
    engine->onInfo = print_info;
    engine->onBestMove = print_bestmove;
    try {
        std::error_code ec;
        fs::path p = fs::canonical(fs::path(argv[0]), ec);
        if (ec) p = fs::absolute(fs::path(argv[0]), ec);
        exeDir = p.parent_path().string();
    } catch (...) {
        exeDir = ".";
    }
    load_eval_file("<auto>", true);
}

UCI::~UCI() {
    engine->stop();
    engine->wait_for_search_finished();
    delete engine;
}

std::string UCI::auto_eval_file() const {
    if (const char* env = std::getenv("PHRAGMOSIS_EVALFILE"); env && *env) return env;
    const std::vector<fs::path> candidates = {
        fs::path(exeDir) / "networks" / "default.pnn",
        fs::path(exeDir) / ".." / "networks" / "default.pnn",
        fs::path(exeDir) / ".." / ".." / "networks" / "default.pnn",
        fs::path("networks") / "default.pnn",
    };
    for (const auto& c : candidates) {
        std::error_code ec;
        if (fs::exists(c, ec) && fs::is_regular_file(c, ec)) return fs::weakly_canonical(c, ec).string();
    }
    return "";
}

void UCI::load_eval_file(const std::string& value, bool quiet) {
    evalFile = value.empty() ? "<auto>" : value;
    std::string path = evalFile;
    if (evalFile == "<auto>") path = auto_eval_file();
    if (path == "<none>" || path == "<hce>" || path.empty()) {
        nnue::unload();
        if (!quiet) sync_println("info string NNUE not loaded: using the handcrafted evaluation");
        return;
    }
    std::string err;
    if (nnue::load(path, err)) {
        nnue::set_enabled(useNNUE);
        if (!quiet)
            sync_println("info string NNUE evaluation using ", path, " (", nnue::network_name(), ", ",
                         nnue::hidden_size(), " hidden)", useNNUE ? "" : " [disabled by UseNNUE=false]");
    } else {
        nnue::unload();
        sync_println("info string failed to load network ", path, ": ", err, " - using the handcrafted evaluation");
    }
}

void UCI::cmd_uci() {
    std::ostringstream ss;
    ss << "id name " << PHRAGMOSIS_NAME << " " << PHRAGMOSIS_VERSION << "\n"
       << "id author the phragmosis developers\n"
       << "option name Threads type spin default 1 min 1 max 1024\n"
       << "option name Hash type spin default 64 min 1 max 65536\n"
       << "option name Clear Hash type button\n"
       << "option name MultiPV type spin default 1 min 1 max 256\n"
       << "option name Skill Level type spin default 20 min 0 max 20\n"
       << "option name Move Overhead type spin default 30 min 0 max 5000\n"
       << "option name Ponder type check default false\n"
       << "option name EvalFile type string default <auto>\n"
       << "option name UseNNUE type check default true\n"
       << "option name SyzygyPath type string default <empty>\n"
       << "option name SyzygyProbeLimit type spin default 7 min 0 max 7\n"
       << "option name SyzygyProbeDepth type spin default 1 min 1 max 100\n"
       << "option name Syzygy50MoveRule type check default true\n"
       << "uciok";
    sync_println(ss.str());
}

void UCI::cmd_setoption(std::istringstream& is) {
    std::string token, name, value;
    is >> token;  // "name"
    while (is >> token && token != "value") name += (name.empty() ? "" : " ") + token;
    while (is >> token) value += (value.empty() ? "" : " ") + token;
    std::string lname = name;
    std::transform(lname.begin(), lname.end(), lname.begin(), [](unsigned char c) { return char(std::tolower(c)); });

    auto as_int = [&](int lo, int hi, int def) {
        try {
            return std::clamp(std::stoi(value), lo, hi);
        } catch (...) {
            return def;
        }
    };

    if (lname == "threads") engine->set_threads(size_t(as_int(1, 1024, 1)));
    else if (lname == "hash") engine->set_hash(size_t(as_int(1, 65536, 64)));
    else if (lname == "clear hash") engine->clear();
    else if (lname == "multipv") engine->multiPV = as_int(1, 256, 1);
    else if (lname == "skill level") engine->skillLevel = as_int(0, 20, 20);
    else if (lname == "move overhead") engine->moveOverhead = as_int(0, 5000, 30);
    else if (lname == "ponder") ponder = value == "true";
    else if (lname == "evalfile") load_eval_file(value);
    else if (lname == "usennue") {
        useNNUE = value == "true";
        nnue::set_enabled(useNNUE);
        sync_println("info string ", nnue::is_active() ? "NNUE evaluation enabled" : "handcrafted evaluation enabled");
    } else if (lname == "syzygypath") {
        if (engine->is_searching()) {
            sync_println("info string SyzygyPath cannot be changed during a search");
            return;
        }
        syzygyPath = value == "<empty>" ? "" : value;
        const int largest = tb::init(syzygyPath);
        if (syzygyPath.empty())
            sync_println("info string Syzygy tablebases unloaded");
        else
            sync_println("info string Syzygy: ", tb::wdl_files(), " WDL and ", tb::dtz_files(),
                         " DTZ files found, up to ", largest, " pieces");
    } else if (lname == "syzygyprobelimit") engine->syzygyProbeLimit = as_int(0, 7, 7);
    else if (lname == "syzygyprobedepth") engine->syzygyProbeDepth = as_int(1, 100, 1);
    else if (lname == "syzygy50moverule") engine->syzygy50MoveRule = value != "false";
    else
        sync_println("info string unknown option: ", name);
}

void UCI::cmd_position(std::istringstream& is) {
    std::string token, fen;
    is >> token;
    if (token == "startpos") {
        fen = StartFEN;
        is >> token;  // possibly "moves"
    } else if (token == "fen") {
        while (is >> token && token != "moves") fen += token + " ";
    } else {
        return;
    }
    std::vector<std::string> moves;
    while (is >> token) moves.push_back(token);
    std::string err;
    if (!engine->set_position(fen, moves, &err)) sync_println("info string error: ", err);
}

void UCI::cmd_go(std::istringstream& is) {
    SearchLimits limits;
    std::string token;
    while (is >> token) {
        if (token == "searchmoves") {
            while (is >> token) {
                const Move m = engine->position().parse_uci_move(token);
                if (m != MOVE_NONE) limits.searchmoves.push_back(m);
            }
        } else if (token == "wtime") is >> limits.time[WHITE];
        else if (token == "btime") is >> limits.time[BLACK];
        else if (token == "winc") is >> limits.inc[WHITE];
        else if (token == "binc") is >> limits.inc[BLACK];
        else if (token == "movestogo") is >> limits.movestogo;
        else if (token == "depth") is >> limits.depth;
        else if (token == "nodes") is >> limits.nodes;
        else if (token == "movetime") is >> limits.movetime;
        else if (token == "mate") is >> limits.mate;
        else if (token == "infinite") limits.infinite = true;
        else if (token == "ponder") limits.ponder = true;
    }
    engine->go(limits);
}

void UCI::cmd_bench(std::istringstream& is) {
    int depth = 13, threads = 1, hash = 16;
    std::string t;
    if (is >> t) depth = std::max(1, std::atoi(t.c_str()));
    if (is >> t) threads = std::max(1, std::atoi(t.c_str()));
    if (is >> t) hash = std::max(1, std::atoi(t.c_str()));
    Engine benchEngine;
    run_bench(benchEngine, depth, threads, hash, std::cout);
}

bool UCI::execute(const std::string& line) {
    std::istringstream is(line);
    std::string cmd;
    if (!(is >> cmd)) return true;

    if (cmd == "quit") {
        engine->stop();
        return false;
    } else if (cmd == "stop") engine->stop();
    else if (cmd == "ponderhit") engine->ponderhit();
    else if (cmd == "uci") cmd_uci();
    else if (cmd == "isready") {
        sync_println("readyok");  // must answer immediately, even while searching
    } else if (cmd == "setoption") cmd_setoption(is);
    else if (cmd == "ucinewgame") engine->clear();
    else if (cmd == "position") cmd_position(is);
    else if (cmd == "go") cmd_go(is);
    else if (cmd == "wait") engine->wait_for_search_finished();  // scripting aid: block until bestmove
    else if (cmd == "d") sync_println(engine->position().pretty());
    else if (cmd == "eval") {
        std::string mode;
        is >> mode;
        sync_println(mode == "json" ? "evaljson " + Eval::trace_json(engine->position()) : Eval::trace_text(engine->position()));
    } else if (cmd == "perft") {
        int depth = 1;
        is >> depth;
        Position pos = engine->position();
        StateInfo st = *pos.state();
        pos.set_state_pointer(&st);
        const TimePoint t0 = now();
        const uint64_t n = perft_divide(pos, std::max(1, depth));
        const TimePoint ms = std::max<TimePoint>(1, now() - t0);
        sync_println("time ", ms, " ms, nps ", n * 1000 / uint64_t(ms));
    } else if (cmd == "bench") cmd_bench(is);
    else if (cmd == "legal") {
        std::string s;
        for (const auto& m : MoveList<LEGAL>(engine->position())) s += Position::move_to_uci(m) + " ";
        sync_println(s);
    } else if (cmd == "sysinfo") {
        sync_println("info string ", PHRAGMOSIS_NAME, " ", PHRAGMOSIS_VERSION, " | ", compiler_info(), " | cpu: ", cpu_features(),
                     " | threads available: ", std::thread::hardware_concurrency(), " | eval: ",
                     nnue::is_active() ? "NNUE " + nnue::network_name() : std::string("handcrafted"));
    } else if (cmd == "datagen" || cmd == "train" || cmd == "quantize") {
        std::vector<std::string> args = tokens_of(is);
        if (cmd == "datagen") exitCode = run_datagen(args);
        else if (cmd == "train") exitCode = run_train(args);
        else exitCode = run_quantize(args);
    } else if (cmd == "help") {
        sync_println(
            "phragmosis speaks UCI. Extra commands:\n"
            "  wait                   block until the running search has finished (scripts)\n"
            "  d                      show the board\n"
            "  eval [json]            evaluation breakdown\n"
            "  perft <depth>          count leaf nodes (divide)\n"
            "  bench [depth threads hash]\n"
            "  legal                  list legal moves\n"
            "  sysinfo                build and CPU information\n"
            "  datagen key=value ...  self-play training data generation (see docs/TRAINING.md)\n"
            "  train key=value ...    CPU network trainer\n"
            "  quantize <in.pfw> <out.pnn> [name]");
    } else
        sync_println("info string unknown command: ", cmd);
    return true;
}

void UCI::loop() {
    std::string line;
    while (std::getline(std::cin, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (!execute(line)) break;
    }
    engine->stop();
}

}  // namespace phr
