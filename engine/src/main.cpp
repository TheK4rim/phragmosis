// phragmosis — entry point
// SPDX-License-Identifier: GPL-3.0-or-later
#include <iostream>
#include <string>

#include "engine.h"
#include "misc.h"
#include "uci.h"

int main(int argc, char** argv) {
    std::ios::sync_with_stdio(false);
    phr::init_engine_tables();

    phr::UCI uci(argc, argv);

    // Arguments on the command line are executed as one command, e.g.
    //   phragmosis bench 13
    //   phragmosis datagen games=1000 threads=4 out=data.bin
    if (argc > 1) {
        std::string cmd;
        for (int i = 1; i < argc; ++i) cmd += std::string(argv[i]) + " ";
        uci.execute(cmd);
        uci.execute("quit");
        return uci.exit_code();
    }

    phr::sync_println(PHRAGMOSIS_NAME, " ", PHRAGMOSIS_VERSION, " — an original chess engine. Type 'help' for commands.");
    uci.loop();
    return 0;
}
