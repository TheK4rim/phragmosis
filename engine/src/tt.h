// phragmosis — transposition table
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#if defined(_MSC_VER)
#include <intrin.h>
#endif

#include <cstddef>
#include <cstdint>

#include "types.h"

namespace phr {

constexpr int DEPTH_QS = 0;
constexpr int DEPTH_UNSEARCHED = -2;
constexpr int DEPTH_NONE = -6;
constexpr int DEPTH_OFFSET = -7;  // stored depth8 = depth - DEPTH_OFFSET

// 10-byte entry, three per 32-byte cluster.
struct TTEntry {
    Move move() const { return Move(move16); }
    Value value() const { return Value(value16); }
    Value eval() const { return Value(eval16); }
    int depth() const { return int(depth8) + DEPTH_OFFSET; }
    bool is_pv() const { return genBound8 & 0x4; }
    Bound bound() const { return Bound(genBound8 & 0x3); }
    void save(Key k, Value v, bool pv, Bound b, int d, Move m, Value ev, uint8_t generation8);
    uint8_t relative_age(uint8_t generation8) const;

   private:
    friend class TranspositionTable;
    uint16_t key16;
    uint16_t move16;
    int16_t value16;
    int16_t eval16;
    uint8_t depth8;
    uint8_t genBound8;
};

constexpr unsigned GENERATION_BITS = 3;
constexpr int GENERATION_DELTA = 1 << GENERATION_BITS;
constexpr int GENERATION_CYCLE = 255 + GENERATION_DELTA;
constexpr int GENERATION_MASK = (0xFF << GENERATION_BITS) & 0xFF;

class TranspositionTable {
    static constexpr int ClusterSize = 3;
    struct Cluster {
        TTEntry entry[ClusterSize];
        char padding[2];
    };
    static_assert(sizeof(Cluster) == 32, "Unexpected Cluster size");

   public:
    TranspositionTable() = default;
    TranspositionTable(const TranspositionTable&) = delete;
    TranspositionTable& operator=(const TranspositionTable&) = delete;
    ~TranspositionTable();

    void new_search() { generation8 += GENERATION_DELTA; }
    uint8_t generation() const { return generation8; }
    TTEntry* probe(Key key, bool& found) const;
    int hashfull() const;
    void resize(size_t mbSize, int threads = 1);
    void clear(int threads = 1);
    size_t size_mb() const { return clusterCount * sizeof(Cluster) / (1024 * 1024); }

    TTEntry* first_entry(Key key) const {
#if defined(__SIZEOF_INT128__)
        __extension__ using u128 = unsigned __int128;
        return &table[size_t(u128(key) * u128(clusterCount) >> 64)].entry[0];
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
        return &table[size_t(__umulh(key, uint64_t(clusterCount)))].entry[0];  // same mapping as above
#else
        return &table[size_t(key % clusterCount)].entry[0];
#endif
    }
    void prefetch(Key key) const {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(first_entry(key));
#else
        (void)key;
#endif
    }

   private:
    size_t clusterCount = 0;
    Cluster* table = nullptr;
    uint8_t generation8 = 0;
};

}  // namespace phr
