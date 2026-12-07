// phragmosis — efficiently updatable neural network evaluation
// SPDX-License-Identifier: GPL-3.0-or-later
//
// Architecture: (768 -> H) x 2 perspectives -> SCReLU -> 1
//   * 768 inputs: 2 colours (relative to the perspective) x 6 piece types x 64 squares
//   * H hidden neurons per perspective (multiple of 32, read from the file)
//   * output = sum(screlu(acc_us) * w_us) + sum(screlu(acc_them) * w_them) + b
// Quantisation: feature transformer x QA (255), output weights x QB (64).
#pragma once

#include <string>
#include <vector>

#include "accumulator.h"
#include "types.h"

namespace phr {
class Position;
}

namespace phr::nnue {

constexpr int Inputs = 768;
constexpr int QA = 255;
constexpr int QB = 64;
constexpr int Scale = 400;  // network output 1.0 == 400 centipawns

struct Network {
    int hidden = 0;
    std::vector<int16_t> ftWeights;   // [Inputs][hidden]
    std::vector<int16_t> ftBias;      // [hidden]
    std::vector<int16_t> outWeights;  // [2 * hidden]
    int32_t outBias = 0;
    std::string name;
    std::string path;
};

// Feature index of a piece on a square, seen from a perspective
inline int feature_index(Color perspective, Piece pc, Square sq) {
    const int side = color_of(pc) == perspective ? 0 : 1;
    const int s = perspective == WHITE ? int(sq) : int(flip_rank(sq));
    return side * 384 + int(type_of(pc)) * 64 + s;
}

bool load(const std::string& path, std::string& error);
void unload();
void set_enabled(bool enabled);
bool is_loaded();
bool is_active();  // loaded and enabled
std::string network_name();
std::string network_path();
int hidden_size();

// Evaluation using (and updating) the accumulators stored in the position's
// state chain. Side-to-move relative, centipawns.
Value evaluate(const Position& pos);

// Evaluation computed from scratch without touching the state chain.
Value evaluate_fresh(const Position& pos);

// Make sure the accumulators of the current state are computed (used to
// anchor incremental updates at the search root).
void refresh_current(const Position& pos);

// Converts a float network (.pfw, written by the trainers) into the quantised
// engine format (.pnn). Returns false and sets error on failure.
bool quantize_file(const std::string& in, const std::string& out, const std::string& name, std::string& error);

// Float network container used by the trainer and the quantiser.
struct FloatNetwork {
    int hidden = 0;
    std::vector<float> ftWeights;   // [Inputs][hidden]
    std::vector<float> ftBias;      // [hidden]
    std::vector<float> outWeights;  // [2 * hidden]
    float outBias = 0.0f;
    void init(int h);
    bool save(const std::string& path, std::string& error) const;
    bool load(const std::string& path, std::string& error);
};

// Float forward pass (reference implementation shared with the trainer).
float forward_float(const FloatNetwork& net, const int* usFeatures, const int* themFeatures, int n);

}  // namespace phr::nnue
