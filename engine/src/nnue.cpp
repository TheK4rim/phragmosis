// phragmosis — efficiently updatable neural network evaluation
// SPDX-License-Identifier: GPL-3.0-or-later
#include "nnue.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>

#include "position.h"

namespace phr::nnue {

namespace {

Network net;
bool loaded = false;
bool enabled = true;

constexpr char QuantMagic[4] = {'P', 'H', 'R', 'N'};
constexpr char FloatMagic[4] = {'P', 'H', 'R', 'F'};
constexpr uint32_t FormatVersion = 1;
constexpr int MaxWalk = 64;

uint64_t fnv1a(const char* data, size_t len, uint64_t h = 1469598103934665603ULL) {
    for (size_t i = 0; i < len; ++i) {
        h ^= uint8_t(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

inline const int16_t* row(Color perspective, Piece pc, Square sq) {
    return net.ftWeights.data() + size_t(feature_index(perspective, pc, sq)) * size_t(net.hidden);
}

void refresh(const Position& pos, int16_t* out, Color p) {
    const int H = net.hidden;
    std::memcpy(out, net.ftBias.data(), size_t(H) * sizeof(int16_t));
    for (Bitboard b = pos.pieces(); b;) {
        const Square s = pop_lsb(b);
        const int16_t* w = row(p, pos.piece_on(s), s);
        for (int i = 0; i < H; ++i) out[i] = int16_t(out[i] + w[i]);
    }
}

void apply_delta(const int16_t* in, int16_t* out, const DirtyPiece& dp, Color p) {
    const int H = net.hidden;
    const int16_t* adds[3];
    const int16_t* subs[3];
    int na = 0, ns = 0;
    for (int k = 0; k < dp.count; ++k) {
        if (dp.from[k] != SQ_NONE) subs[ns++] = row(p, dp.piece[k], dp.from[k]);
        if (dp.to[k] != SQ_NONE) adds[na++] = row(p, dp.piece[k], dp.to[k]);
    }
    if (na == 1 && ns == 1) {
        const int16_t *a = adds[0], *s = subs[0];
        for (int i = 0; i < H; ++i) out[i] = int16_t(in[i] + a[i] - s[i]);
    } else if (na == 1 && ns == 2) {
        const int16_t *a = adds[0], *s1 = subs[0], *s2 = subs[1];
        for (int i = 0; i < H; ++i) out[i] = int16_t(in[i] + a[i] - s1[i] - s2[i]);
    } else if (na == 2 && ns == 2) {
        const int16_t *a1 = adds[0], *a2 = adds[1], *s1 = subs[0], *s2 = subs[1];
        for (int i = 0; i < H; ++i) out[i] = int16_t(in[i] + a1[i] + a2[i] - s1[i] - s2[i]);
    } else {
        std::memcpy(out, in, size_t(H) * sizeof(int16_t));
        for (int k = 0; k < na; ++k)
            for (int i = 0; i < H; ++i) out[i] = int16_t(out[i] + adds[k][i]);
        for (int k = 0; k < ns; ++k)
            for (int i = 0; i < H; ++i) out[i] = int16_t(out[i] - subs[k][i]);
    }
}

void ensure_computed(const Position& pos, Color p) {
    StateInfo* st = pos.state();
    if (st->accumulator.computed[p]) return;

    StateInfo* path[MaxWalk];
    int n = 0;
    StateInfo* cur = st;
    while (cur && !cur->accumulator.computed[p] && n < MaxWalk) {
        path[n++] = cur;
        cur = cur->previous;
    }
    if (cur && cur->accumulator.computed[p]) {
        for (int i = n - 1; i >= 0; --i) {
            apply_delta(path[i]->previous->accumulator.values[p], path[i]->accumulator.values[p], path[i]->dirty, p);
            path[i]->accumulator.computed[p] = true;
        }
    } else {
        refresh(pos, st->accumulator.values[p], p);
        st->accumulator.computed[p] = true;
    }
}

// SCReLU output layer. Sums are accumulated in 32-bit chunks and widened to 64
// bit so that no realistic weight configuration can overflow.
Value output(const int16_t* us, const int16_t* them) {
    const int H = net.hidden;
    const int16_t* w = net.outWeights.data();
    int64_t sum = 0;
    for (int base = 0; base < H; base += 32) {
        int32_t chunk = 0;
        for (int i = base; i < base + 32; ++i) {
            const int32_t c = std::clamp<int32_t>(us[i], 0, QA);
            chunk += c * c * int32_t(w[i]);
        }
        for (int i = base; i < base + 32; ++i) {
            const int32_t c = std::clamp<int32_t>(them[i], 0, QA);
            chunk += c * c * int32_t(w[H + i]);
        }
        sum += chunk;
    }
    sum = sum / QA + net.outBias;
    return Value(sum * Scale / (QA * QB));
}

template <typename T>
bool read_array(std::ifstream& in, std::vector<T>& v, size_t n, uint64_t& hash) {
    v.resize(n);
    in.read(reinterpret_cast<char*>(v.data()), std::streamsize(n * sizeof(T)));
    if (!in) return false;
    hash = fnv1a(reinterpret_cast<const char*>(v.data()), n * sizeof(T), hash);
    return true;
}

}  // namespace

bool load(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path;
        return false;
    }
    char magic[4];
    uint32_t header[6];  // version, inputs, hidden, qa, qb, scale
    char name[64];
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    in.read(name, sizeof(name));
    if (!in || std::memcmp(magic, QuantMagic, 4) != 0) {
        error = "not a phragmosis network file (bad magic)";
        return false;
    }
    if (header[0] != FormatVersion || header[1] != uint32_t(Inputs) || header[3] != uint32_t(QA) ||
        header[4] != uint32_t(QB) || header[5] != uint32_t(Scale)) {
        error = "unsupported network format/version";
        return false;
    }
    const int hidden = int(header[2]);
    if (hidden <= 0 || hidden > MaxHidden || hidden % 32 != 0) {
        error = "unsupported hidden size " + std::to_string(hidden);
        return false;
    }
    uint64_t hash = fnv1a(magic, 4);
    hash = fnv1a(reinterpret_cast<const char*>(header), sizeof(header), hash);
    hash = fnv1a(name, sizeof(name), hash);

    Network n;
    n.hidden = hidden;
    int32_t outBias = 0;
    if (!read_array(in, n.ftWeights, size_t(Inputs) * size_t(hidden), hash) || !read_array(in, n.ftBias, size_t(hidden), hash) ||
        !read_array(in, n.outWeights, size_t(2 * hidden), hash)) {
        error = "truncated network file";
        return false;
    }
    in.read(reinterpret_cast<char*>(&outBias), sizeof(outBias));
    hash = fnv1a(reinterpret_cast<const char*>(&outBias), sizeof(outBias), hash);
    uint64_t checksum = 0;
    in.read(reinterpret_cast<char*>(&checksum), sizeof(checksum));
    if (!in) {
        error = "truncated network file";
        return false;
    }
    if (checksum != hash) {
        error = "network checksum mismatch (corrupted file)";
        return false;
    }
    n.outBias = outBias;
    n.name = std::string(name, strnlen(name, sizeof(name)));
    n.path = path;
    net = std::move(n);
    loaded = true;
    return true;
}

void unload() {
    net = Network{};
    loaded = false;
}

void set_enabled(bool e) { enabled = e; }
bool is_loaded() { return loaded; }
bool is_active() { return loaded && enabled; }
std::string network_name() { return loaded ? net.name : std::string("none"); }
std::string network_path() { return loaded ? net.path : std::string(); }
int hidden_size() { return net.hidden; }

Value evaluate(const Position& pos) {
    ensure_computed(pos, WHITE);
    ensure_computed(pos, BLACK);
    const Accumulator& acc = pos.state()->accumulator;
    const Color stm = pos.side_to_move();
    return output(acc.values[stm], acc.values[~stm]);
}

Value evaluate_fresh(const Position& pos) {
    alignas(64) static thread_local int16_t buf[COLOR_NB][MaxHidden];
    refresh(pos, buf[WHITE], WHITE);
    refresh(pos, buf[BLACK], BLACK);
    const Color stm = pos.side_to_move();
    return output(buf[stm], buf[~stm]);
}

void refresh_current(const Position& pos) {
    if (!loaded) return;
    StateInfo* st = pos.state();
    for (Color c : {WHITE, BLACK}) {
        refresh(pos, st->accumulator.values[c], c);
        st->accumulator.computed[c] = true;
    }
}

// ------------------------------------------------------------------ float networks

void FloatNetwork::init(int h) {
    hidden = h;
    ftWeights.assign(size_t(Inputs) * size_t(h), 0.0f);
    ftBias.assign(size_t(h), 0.0f);
    outWeights.assign(size_t(2 * h), 0.0f);
    outBias = 0.0f;
}

bool FloatNetwork::save(const std::string& path, std::string& error) const {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "cannot write " + tmp;
            return false;
        }
        const uint32_t header[3] = {FormatVersion, uint32_t(Inputs), uint32_t(hidden)};
        out.write(FloatMagic, 4);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(ftWeights.data()), std::streamsize(ftWeights.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(ftBias.data()), std::streamsize(ftBias.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(outWeights.data()), std::streamsize(outWeights.size() * sizeof(float)));
        out.write(reinterpret_cast<const char*>(&outBias), sizeof(outBias));
        if (!out) {
            error = "write failed for " + tmp;
            return false;
        }
    }
    std::remove(path.c_str());
    if (std::rename(tmp.c_str(), path.c_str()) != 0) {
        error = "cannot rename " + tmp;
        return false;
    }
    return true;
}

bool FloatNetwork::load(const std::string& path, std::string& error) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        error = "cannot open " + path;
        return false;
    }
    char magic[4];
    uint32_t header[3];
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || std::memcmp(magic, FloatMagic, 4) != 0 || header[0] != FormatVersion || header[1] != uint32_t(Inputs)) {
        error = "not a phragmosis float network (.pfw)";
        return false;
    }
    const int h = int(header[2]);
    if (h <= 0 || h > MaxHidden || h % 32 != 0) {
        error = "unsupported hidden size";
        return false;
    }
    init(h);
    in.read(reinterpret_cast<char*>(ftWeights.data()), std::streamsize(ftWeights.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(ftBias.data()), std::streamsize(ftBias.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(outWeights.data()), std::streamsize(outWeights.size() * sizeof(float)));
    in.read(reinterpret_cast<char*>(&outBias), sizeof(outBias));
    if (!in) {
        error = "truncated float network";
        return false;
    }
    return true;
}

float forward_float(const FloatNetwork& fn, const int* usFeatures, const int* themFeatures, int n) {
    const int H = fn.hidden;
    std::vector<float> accUs(fn.ftBias), accThem(fn.ftBias);
    for (int k = 0; k < n; ++k) {
        const float* wu = fn.ftWeights.data() + size_t(usFeatures[k]) * size_t(H);
        const float* wt = fn.ftWeights.data() + size_t(themFeatures[k]) * size_t(H);
        for (int i = 0; i < H; ++i) {
            accUs[size_t(i)] += wu[i];
            accThem[size_t(i)] += wt[i];
        }
    }
    float out = fn.outBias;
    for (int i = 0; i < H; ++i) {
        const float cu = std::clamp(accUs[size_t(i)], 0.0f, 1.0f);
        const float ct = std::clamp(accThem[size_t(i)], 0.0f, 1.0f);
        out += cu * cu * fn.outWeights[size_t(i)] + ct * ct * fn.outWeights[size_t(H + i)];
    }
    return out;
}

bool quantize_file(const std::string& inPath, const std::string& outPath, const std::string& netName, std::string& error) {
    FloatNetwork fn;
    if (!fn.load(inPath, error)) return false;
    const int H = fn.hidden;

    auto q16 = [](float v, float scale, int lo, int hi) {
        return int16_t(std::clamp<long>(std::lround(double(v) * double(scale)), lo, hi));
    };
    std::vector<int16_t> ftW(fn.ftWeights.size()), ftB(fn.ftBias.size()), outW(fn.outWeights.size());
    for (size_t i = 0; i < ftW.size(); ++i) ftW[i] = q16(fn.ftWeights[i], float(QA), -32767, 32767);
    for (size_t i = 0; i < ftB.size(); ++i) ftB[i] = q16(fn.ftBias[i], float(QA), -32767, 32767);
    for (size_t i = 0; i < outW.size(); ++i) outW[i] = q16(fn.outWeights[i], float(QB), -127, 127);
    const int32_t outB = int32_t(std::lround(double(fn.outBias) * QA * QB));

    char name[64] = {};
    std::strncpy(name, netName.c_str(), sizeof(name) - 1);
    const uint32_t header[6] = {FormatVersion, uint32_t(Inputs), uint32_t(H), uint32_t(QA), uint32_t(QB), uint32_t(Scale)};

    uint64_t hash = fnv1a(QuantMagic, 4);
    hash = fnv1a(reinterpret_cast<const char*>(header), sizeof(header), hash);
    hash = fnv1a(name, sizeof(name), hash);
    hash = fnv1a(reinterpret_cast<const char*>(ftW.data()), ftW.size() * 2, hash);
    hash = fnv1a(reinterpret_cast<const char*>(ftB.data()), ftB.size() * 2, hash);
    hash = fnv1a(reinterpret_cast<const char*>(outW.data()), outW.size() * 2, hash);
    hash = fnv1a(reinterpret_cast<const char*>(&outB), sizeof(outB), hash);

    const std::string tmp = outPath + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            error = "cannot write " + tmp;
            return false;
        }
        out.write(QuantMagic, 4);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(name, sizeof(name));
        out.write(reinterpret_cast<const char*>(ftW.data()), std::streamsize(ftW.size() * 2));
        out.write(reinterpret_cast<const char*>(ftB.data()), std::streamsize(ftB.size() * 2));
        out.write(reinterpret_cast<const char*>(outW.data()), std::streamsize(outW.size() * 2));
        out.write(reinterpret_cast<const char*>(&outB), sizeof(outB));
        out.write(reinterpret_cast<const char*>(&hash), sizeof(hash));
        if (!out) {
            error = "write failed";
            return false;
        }
    }
    std::remove(outPath.c_str());
    if (std::rename(tmp.c_str(), outPath.c_str()) != 0) {
        error = "cannot rename output";
        return false;
    }
    return true;
}

}  // namespace phr::nnue
