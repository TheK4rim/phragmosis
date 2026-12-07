// phragmosis — perft and engine initialisation
// SPDX-License-Identifier: GPL-3.0-or-later
#include <iostream>

#include "engine.h"
#include "movegen.h"
#include "position.h"

namespace phr {

void init_search_tables();  // search.cpp

void init_engine_tables() {
    static bool done = false;
    if (done) return;
    done = true;
    init_bitboards();
    Position::init();
    init_search_tables();
}

uint64_t perft(Position& pos, int depth) {
    if (depth <= 0) return 1;
    MoveList<LEGAL> moves(pos);
    if (depth == 1) return moves.size();
    uint64_t nodes = 0;
    StateInfo st;
    for (const auto& m : moves) {
        pos.do_move(m, st);
        nodes += perft(pos, depth - 1);
        pos.undo_move(m);
    }
    return nodes;
}

uint64_t perft_divide(Position& pos, int depth) {
    uint64_t total = 0;
    StateInfo st;
    for (const auto& m : MoveList<LEGAL>(pos)) {
        pos.do_move(m, st);
        const uint64_t n = perft(pos, depth - 1);
        pos.undo_move(m);
        total += n;
        std::cout << Position::move_to_uci(m) << ": " << n << "\n";
    }
    std::cout << "\nNodes searched: " << total << std::endl;
    return total;
}

}  // namespace phr
