// phragmosis — UCI protocol front end
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <map>
#include <string>
#include <vector>

namespace phr {

class Engine;

// Parses "key=value" style arguments used by the tool commands.
std::map<std::string, std::string> parse_kv_args(const std::vector<std::string>& args, size_t start = 0);

class UCI {
   public:
    UCI(int argc, char** argv);
    ~UCI();
    void loop();                                // read commands from stdin until "quit"
    bool execute(const std::string& line);      // returns false on "quit"
    void wait_for_search();                     // until a running "go" reaches its limit
    int exit_code() const { return exitCode; }  // result of the last tool command (datagen, train, ...)

   private:
    void cmd_uci();
    void cmd_setoption(std::istringstream& is);
    void cmd_position(std::istringstream& is);
    void cmd_go(std::istringstream& is);
    void cmd_san(std::istringstream& is);
    void cmd_pgn(std::istringstream& is);
    void cmd_bench(std::istringstream& is);
    void load_eval_file(const std::string& value, bool quiet = false);
    std::string auto_eval_file() const;

    Engine* engine;
    std::string exeDir;
    std::string evalFile = "<auto>";
    std::string syzygyPath;
    bool useNNUE = true;
    bool ponder = false;
    int exitCode = 0;
};

// Tools (implemented in datagen.cpp / trainer.cpp / bench.cpp)
int run_bench(Engine& engine, int depth, int threads, int hashMb, std::ostream& out);
int run_datagen(const std::vector<std::string>& args);
int run_train(const std::vector<std::string>& args);
int run_quantize(const std::vector<std::string>& args);

}  // namespace phr
