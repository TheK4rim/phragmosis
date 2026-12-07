#include <iostream>
#include <string>
#include "engine.h"
#include "position.h"
#include "misc.h"
int main(int argc, char** argv) {
    phr::init_engine_tables();
    if (argc >= 3 && std::string(argv[1]) == "perft") {
        phr::Position pos; phr::StateInfo st;
        pos.set(argc >= 4 ? argv[3] : phr::StartFEN, &st);
        auto t0 = phr::now();
        uint64_t n = phr::perft_divide(pos, std::stoi(argv[2]));
        auto ms = phr::now() - t0;
        std::cout << "time " << ms << " ms, " << (ms ? n / ms * 1000 : 0) << " nps" << std::endl;
    }
    return 0;
}
