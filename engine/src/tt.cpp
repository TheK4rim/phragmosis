// phragmosis — transposition table
// SPDX-License-Identifier: GPL-3.0-or-later
#include "tt.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <thread>
#include <vector>

#include "misc.h"

namespace phr {

uint8_t TTEntry::relative_age(uint8_t generation) const {
    return uint8_t((GENERATION_CYCLE + generation - genBound8) & GENERATION_MASK);
}

void TTEntry::save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation) {
    // Preserve any existing move for the same position
    if (m || uint16_t(k) != key16) move16 = uint16_t(m);

    // Overwrite less valuable entries (cheap checks first)
    if (b == BOUND_EXACT || uint16_t(k) != key16 || d - DEPTH_OFFSET + 2 * pv > depth8 - 4 || relative_age(generation)) {
        key16 = uint16_t(k);
        depth8 = uint8_t(d - DEPTH_OFFSET);
        genBound8 = uint8_t(generation | uint8_t(pv) << 2 | b);
        value16 = int16_t(v);
        eval16 = int16_t(ev);
    }
}

TranspositionTable::~TranspositionTable() {
    if (table) aligned_large_free(table);
}

void TranspositionTable::resize(size_t mbSize, int threads) {
    if (table) aligned_large_free(table);
    table = nullptr;
    clusterCount = std::max<size_t>(1, mbSize) * 1024 * 1024 / sizeof(Cluster);
    table = static_cast<Cluster*>(aligned_large_alloc(clusterCount * sizeof(Cluster)));
    if (!table) {
        std::cerr << "Failed to allocate " << mbSize << "MB for transposition table." << std::endl;
        std::exit(EXIT_FAILURE);
    }
    clear(threads);
}

void TranspositionTable::clear(int threads) {
    threads = std::max(1, threads);
    std::vector<std::thread> workers;
    const size_t stride = clusterCount / size_t(threads);
    for (int idx = 0; idx < threads; ++idx) {
        workers.emplace_back([this, idx, stride, threads]() {
            const size_t start = stride * size_t(idx);
            const size_t len = idx != threads - 1 ? stride : clusterCount - start;
            std::memset(static_cast<void*>(&table[start]), 0, len * sizeof(Cluster));
        });
    }
    for (auto& t : workers) t.join();
    generation8 = 0;
}

TTEntry* TranspositionTable::probe(Key key, bool& found) const {
    TTEntry* const tte = first_entry(key);
    const uint16_t key16 = uint16_t(key);

    for (int i = 0; i < ClusterSize; ++i) {
        if (tte[i].key16 == key16 || !tte[i].depth8) {
            // refresh the generation, keep pv flag and bound
            tte[i].genBound8 = uint8_t(generation8 | (tte[i].genBound8 & (GENERATION_DELTA - 1)));
            found = bool(tte[i].depth8);
            return &tte[i];
        }
    }

    // Replace the entry with the lowest (depth - 8 * age)
    TTEntry* replace = tte;
    for (int i = 1; i < ClusterSize; ++i)
        if (replace->depth8 - replace->relative_age(generation8) * 2 > tte[i].depth8 - tte[i].relative_age(generation8) * 2)
            replace = &tte[i];
    found = false;
    return replace;
}

int TranspositionTable::hashfull() const {
    int cnt = 0;
    const size_t samples = std::min<size_t>(1000, clusterCount);
    for (size_t i = 0; i < samples; ++i)
        for (int j = 0; j < ClusterSize; ++j)
            cnt += table[i].entry[j].depth8 && (table[i].entry[j].genBound8 & GENERATION_MASK) == generation8;
    return int(cnt * 1000 / (samples * ClusterSize));
}

}  // namespace phr
