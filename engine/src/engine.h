// phragmosis — engine-wide initialisation and utilities
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <cstdint>
#include <string>

namespace phr {

class Position;

// Initialise all static tables (attacks, Zobrist keys, search tables). Must be
// called once before any other engine function.
void init_engine_tables();

// Number of leaf nodes of the legal move tree to the given depth.
uint64_t perft(Position& pos, int depth);

// Perft with per-move breakdown printed to stdout ("divide").
uint64_t perft_divide(Position& pos, int depth);

}  // namespace phr
