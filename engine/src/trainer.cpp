// phragmosis — multi-threaded CPU trainer for the NNUE evaluation
// SPDX-License-Identifier: GPL-3.0-or-later
//
//   phragmosis train data=data/ out=runs/r1 hidden=128 epochs=20 threads=4
//
// Trains the float network (768 -> H x 2 -> 1, SCReLU) on records written by
// "datagen", minimising the squared error between sigmoid(output) and
//   lambda * game_result + (1 - lambda) * sigmoid(search_score / wdl_scale)
// where the prediction is sigmoid(output_cp / wdl_scale), output_cp being the
// network output in centipawns. wdl_scale (default 400) should be the scale at
// which sigmoid(score / wdl_scale) predicts game results; the training session
// fits it on the data, so that the network's centipawns mean what the
// evaluation that produced the data meant by them.
// with Adam. A validation set is split off by game (never by position, so
// that positions of one game cannot leak into both sets). Every epoch the
// trainer reports the measured training and validation loss, writes a float
// network (.pfw) and an optimiser checkpoint for exact resumption, and at the
// end writes the quantised engine network (.pnn). SIGINT/SIGTERM stop after
// the current batch and leave a resumable checkpoint behind.
//
// The PyTorch trainer (phragmosis/training/torch_trainer.py) implements
// the same model, loss and file formats for GPUs.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <numbers>
#include <numeric>
#include <sstream>
#include <thread>
#include <vector>

#include "dataformat.h"
#include "misc.h"
#include "nnue.h"
#include "uci.h"

namespace phr {

namespace {

namespace fs = std::filesystem;

std::atomic<bool> gTrainStop{false};
extern "C" void train_signal_handler(int) { gTrainStop = true; }

constexpr char CkptMagic[4] = {'P', 'H', 'R', 'C'};
constexpr uint32_t CkptVersion = 1;

struct TrainConfig {
    std::vector<std::string> data;
    std::string outDir = "train_out";
    std::string resume;
    std::string init;  // start from this float network (fine-tuning)
    std::string stopFile;  // graceful stop when this file appears
    std::string name = "phragmosis";
    int hidden = 128;
    int epochs = 10;
    int batch = 16384;
    double lr = 0.001;
    double lrFinal = 0.02;  // final LR as a fraction of lr (cosine schedule)
    double lambda = 0.5;
    double valFraction = 0.05;
    int threads = 1;
    int keep = 3;  // per-epoch float networks to keep (plus the best one)
    uint64_t seed = 1;
    uint64_t maxPositions = 0;
    size_t maxMemoryMb = 0;  // 0: no explicit limit (the orchestrator sets one)
    double wdlScale = nnue::Scale;  // centipawns per logit unit of win probability
};

uint64_t mix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

struct Params {
    nnue::FloatNetwork net;
    size_t count() const { return net.ftWeights.size() + net.ftBias.size() + net.outWeights.size() + 1; }
};

// Flat views over the parameters in a fixed order: ftW, ftB, outW, outB
struct Flat {
    std::vector<float*> ptrs;
    std::vector<size_t> sizes;
};

Flat flat_view(nnue::FloatNetwork& n) {
    Flat f;
    f.ptrs = {n.ftWeights.data(), n.ftBias.data(), n.outWeights.data(), &n.outBias};
    f.sizes = {n.ftWeights.size(), n.ftBias.size(), n.outWeights.size(), 1};
    return f;
}

struct Gradient {
    int hidden = 0;
    std::vector<float> ftW, ftB, outW;
    double outB = 0;
    std::vector<uint8_t> touched;  // feature rows with a non-zero gradient
    double loss = 0;
    size_t count = 0;
    std::vector<float> accUs, accThem, dUs, dThem;
    explicit Gradient(int h)
        : hidden(h), ftW(size_t(nnue::Inputs) * size_t(h), 0.0f), ftB(size_t(h), 0.0f), outW(size_t(2 * h), 0.0f),
          touched(nnue::Inputs, 0), accUs(size_t(h)), accThem(size_t(h)), dUs(size_t(h)), dThem(size_t(h)) {}
    void zero() {
        for (int f = 0; f < nnue::Inputs; ++f)
            if (touched[size_t(f)]) {
                std::fill_n(ftW.begin() + long(size_t(f) * size_t(hidden)), hidden, 0.0f);
                touched[size_t(f)] = 0;
            }
        std::fill(ftB.begin(), ftB.end(), 0.0f);
        std::fill(outW.begin(), outW.end(), 0.0f);
        outB = 0;
        loss = 0;
        count = 0;
    }
};

// Forward pass (and backward pass when g.train) for one record. Returns the loss.
template <bool Train>
double process(const nnue::FloatNetwork& net, const data::Record& r, double lambda, double wdlScale, Gradient& g) {
    const int H = net.hidden;
    int fu[32], ft[32], n = 0;
    const Color stm = Color(r.stm);
    data::for_each_piece(r, [&](Piece pc, Square s) {
        if (n < 32) {
            fu[n] = nnue::feature_index(stm, pc, s);
            ft[n] = nnue::feature_index(~stm, pc, s);
            ++n;
        }
    });
    float* au = g.accUs.data();
    float* at = g.accThem.data();
    std::copy(net.ftBias.begin(), net.ftBias.end(), au);
    std::copy(net.ftBias.begin(), net.ftBias.end(), at);
    for (int k = 0; k < n; ++k) {
        const float* wu = net.ftWeights.data() + size_t(fu[k]) * size_t(H);
        const float* wt = net.ftWeights.data() + size_t(ft[k]) * size_t(H);
        for (int i = 0; i < H; ++i) {
            au[i] += wu[i];
            at[i] += wt[i];
        }
    }
    const float* ow = net.outWeights.data();
    float out = net.outBias;
    for (int i = 0; i < H; ++i) {
        const float cu = std::clamp(au[i], 0.0f, 1.0f);
        const float ct = std::clamp(at[i], 0.0f, 1.0f);
        out += cu * cu * ow[i] + ct * ct * ow[H + i];
    }
    // The output is in units of nnue::Scale centipawns; toLogit turns it into a logit
    const double toLogit = double(nnue::Scale) / wdlScale;
    const float p = sigmoid(float(double(out) * toLogit));
    const double scoreStm = stm == WHITE ? double(r.score) : -double(r.score);
    const double resultStm = stm == WHITE ? double(r.result) / 2.0 : 1.0 - double(r.result) / 2.0;
    const double target = lambda * resultStm + (1.0 - lambda) * (1.0 / (1.0 + std::exp(-scoreStm / wdlScale)));
    const double err = double(p) - target;
    const double loss = err * err;
    if constexpr (Train) {
        const float gOut = float(2.0 * err * double(p) * (1.0 - double(p)) * toLogit);
        g.outB += gOut;
        float* gow = g.outW.data();
        float* du = g.dUs.data();
        float* dt = g.dThem.data();
        for (int i = 0; i < H; ++i) {
            const float cu = std::clamp(au[i], 0.0f, 1.0f);
            const float ct = std::clamp(at[i], 0.0f, 1.0f);
            gow[i] += gOut * cu * cu;
            gow[H + i] += gOut * ct * ct;
            du[i] = (au[i] > 0.0f && au[i] < 1.0f) ? gOut * ow[i] * 2.0f * au[i] : 0.0f;
            dt[i] = (at[i] > 0.0f && at[i] < 1.0f) ? gOut * ow[H + i] * 2.0f * at[i] : 0.0f;
        }
        float* gb = g.ftB.data();
        for (int i = 0; i < H; ++i) gb[i] += du[i] + dt[i];
        for (int k = 0; k < n; ++k) {
            float* gu = g.ftW.data() + size_t(fu[k]) * size_t(H);
            float* gt = g.ftW.data() + size_t(ft[k]) * size_t(H);
            for (int i = 0; i < H; ++i) gu[i] += du[i];
            for (int i = 0; i < H; ++i) gt[i] += dt[i];
            g.touched[size_t(fu[k])] = g.touched[size_t(ft[k])] = 1;
        }
    }
    g.loss += loss;
    ++g.count;
    return loss;
}

struct Adam {
    std::vector<float> m, v;
    uint64_t step = 0;
    void init(size_t n) {
        m.assign(n, 0.0f);
        v.assign(n, 0.0f);
        step = 0;
    }
};

bool save_checkpoint(const std::string& path, const nnue::FloatNetwork& net, const Adam& adam, uint32_t epoch,
                     std::string& err) {
    const std::string tmp = path + ".tmp";
    {
        std::ofstream out(tmp, std::ios::binary | std::ios::trunc);
        if (!out) {
            err = "cannot write " + tmp;
            return false;
        }
        const uint32_t header[3] = {CkptVersion, uint32_t(net.hidden), epoch};
        out.write(CkptMagic, 4);
        out.write(reinterpret_cast<const char*>(header), sizeof(header));
        out.write(reinterpret_cast<const char*>(&adam.step), sizeof(adam.step));
        auto put = [&](const std::vector<float>& v) {
            out.write(reinterpret_cast<const char*>(v.data()), std::streamsize(v.size() * sizeof(float)));
        };
        put(net.ftWeights);
        put(net.ftBias);
        put(net.outWeights);
        out.write(reinterpret_cast<const char*>(&net.outBias), sizeof(float));
        put(adam.m);
        put(adam.v);
        if (!out) {
            err = "write failed for " + tmp;
            return false;
        }
    }
    std::error_code ec;
    fs::rename(tmp, path, ec);
    if (ec) {
        err = "cannot rename checkpoint: " + ec.message();
        return false;
    }
    return true;
}

bool load_checkpoint(const std::string& path, nnue::FloatNetwork& net, Adam& adam, uint32_t& epoch, std::string& err) {
    std::ifstream in(path, std::ios::binary);
    char magic[4];
    uint32_t header[3];
    in.read(magic, 4);
    in.read(reinterpret_cast<char*>(header), sizeof(header));
    if (!in || std::memcmp(magic, CkptMagic, 4) != 0 || header[0] != CkptVersion) {
        err = "not a phragmosis training checkpoint: " + path;
        return false;
    }
    net.init(int(header[1]));
    epoch = header[2];
    in.read(reinterpret_cast<char*>(&adam.step), sizeof(adam.step));
    auto get = [&](std::vector<float>& v) { in.read(reinterpret_cast<char*>(v.data()), std::streamsize(v.size() * sizeof(float))); };
    get(net.ftWeights);
    get(net.ftBias);
    get(net.outWeights);
    in.read(reinterpret_cast<char*>(&net.outBias), sizeof(float));
    const size_t n = net.ftWeights.size() + net.ftBias.size() + net.outWeights.size() + 1;
    adam.m.assign(n, 0.0f);
    adam.v.assign(n, 0.0f);
    get(adam.m);
    get(adam.v);
    if (!in) {
        err = "truncated checkpoint " + path;
        return false;
    }
    return true;
}

bool load_data(const TrainConfig& cfg, std::vector<data::Record>& recs, std::string& err) {
    std::vector<fs::path> files;
    for (const auto& d : cfg.data) {
        std::error_code ec;
        if (fs::is_directory(d, ec)) {
            for (const auto& e : fs::directory_iterator(d, ec))
                if (e.is_regular_file() && e.path().extension() == ".bin") files.push_back(e.path());
        } else if (fs::is_regular_file(d, ec)) {
            files.push_back(d);
        } else {
            err = "data path not found: " + d;
            return false;
        }
    }
    std::sort(files.begin(), files.end());
    if (files.empty()) {
        err = "no training data files (*.bin)";
        return false;
    }
    uint64_t total = 0;
    for (const auto& f : files) total += fs::file_size(f) / sizeof(data::Record);
    if (cfg.maxPositions) total = std::min<uint64_t>(total, cfg.maxPositions);
    const size_t needMb = size_t((total * (sizeof(data::Record) + sizeof(uint32_t)) >> 20) + 64);
    if (cfg.maxMemoryMb && needMb > cfg.maxMemoryMb) {
        std::ostringstream ss;
        ss << "training data needs about " << needMb << " MB but the memory budget is " << cfg.maxMemoryMb
           << " MB; use maxpos= to train on a subset";
        err = ss.str();
        return false;
    }
    recs.reserve(size_t(total));
    uint64_t invalid = 0;
    for (const auto& f : files) {
        std::ifstream in(f, std::ios::binary);
        std::vector<data::Record> chunk(65536);
        while (in && recs.size() < total) {
            in.read(reinterpret_cast<char*>(chunk.data()), std::streamsize(chunk.size() * sizeof(data::Record)));
            const size_t got = size_t(in.gcount()) / sizeof(data::Record);  // a trailing partial record is ignored
            for (size_t i = 0; i < got && recs.size() < total; ++i) {
                if (data::valid(chunk[i])) recs.push_back(chunk[i]);
                else ++invalid;
            }
        }
    }
    sync_println("train data files=", files.size(), " positions=", recs.size(), " invalid_skipped=", invalid);
    return !recs.empty() || (err = "no valid positions", false);
}

double evaluate_set(const nnue::FloatNetwork& net, const std::vector<data::Record>& recs, const std::vector<uint32_t>& idx,
                    const TrainConfig& cfg, std::vector<Gradient>& grads) {
    const size_t T = grads.size();
    std::vector<std::thread> pool;
    for (size_t t = 0; t < T; ++t) {
        pool.emplace_back([&, t]() {
            Gradient& g = grads[t];
            g.loss = 0;
            g.count = 0;
            for (size_t i = t; i < idx.size(); i += T) process<false>(net, recs[idx[i]], cfg.lambda, cfg.wdlScale, g);
        });
    }
    for (auto& th : pool) th.join();
    double loss = 0;
    size_t count = 0;
    for (auto& g : grads) {
        loss += g.loss;
        count += g.count;
        g.loss = 0;
        g.count = 0;
    }
    return count ? loss / double(count) : 0.0;
}

bool parse_train_config(const std::vector<std::string>& args, TrainConfig& c, std::string& err) {
    const auto kv = parse_kv_args(args, 0);
    try {
        for (const auto& [k, v] : kv) {
            if (k == "data") {
                std::stringstream ss(v);
                std::string item;
                while (std::getline(ss, item, ',')) if (!item.empty()) c.data.push_back(item);
            } else if (k == "out") c.outDir = v;
            else if (k == "resume") c.resume = v;
            else if (k == "init") c.init = v;
            else if (k == "stopfile") c.stopFile = v;
            else if (k == "name") c.name = v;
            else if (k == "hidden") c.hidden = std::stoi(v);
            else if (k == "epochs") c.epochs = std::max(1, std::stoi(v));
            else if (k == "batch") c.batch = std::max(64, std::stoi(v));
            else if (k == "lr") c.lr = std::stod(v);
            else if (k == "lr_final") c.lrFinal = std::stod(v);
            else if (k == "lambda") c.lambda = std::clamp(std::stod(v), 0.0, 1.0);
            else if (k == "wdl_scale") c.wdlScale = std::clamp(std::stod(v), 50.0, 2000.0);
            else if (k == "val") c.valFraction = std::clamp(std::stod(v), 0.0, 0.5);
            else if (k == "threads") c.threads = std::max(1, std::stoi(v));
            else if (k == "keep") c.keep = std::max(1, std::stoi(v));
            else if (k == "seed") c.seed = std::stoull(v);
            else if (k == "maxpos") c.maxPositions = std::stoull(v);
            else if (k == "maxmem") c.maxMemoryMb = size_t(std::stoull(v));
            else {
                err = "unknown train option '" + k + "'";
                return false;
            }
        }
    } catch (const std::exception&) {
        err = "invalid train option value";
        return false;
    }
    if (c.data.empty()) {
        err = "data= is required";
        return false;
    }
    if (c.hidden <= 0 || c.hidden > nnue::MaxHidden || c.hidden % 32) {
        err = "hidden must be a multiple of 32 between 32 and " + std::to_string(nnue::MaxHidden);
        return false;
    }
    return true;
}

}  // namespace

int run_train(const std::vector<std::string>& args) {
    TrainConfig cfg;
    std::string err;
    if (!parse_train_config(args, cfg, err)) {
        sync_println("train error: ", err);
        return 1;
    }
    std::error_code ec;
    fs::create_directories(cfg.outDir, ec);
    if (ec) {
        sync_println("train error: cannot create ", cfg.outDir, ": ", ec.message());
        return 1;
    }

    std::vector<data::Record> recs;
    if (!load_data(cfg, recs, err)) {
        sync_println("train error: ", err);
        return 1;
    }

    // Split by game
    std::vector<uint32_t> trainIdx, valIdx;
    const uint64_t valCut = uint64_t(cfg.valFraction * 10000.0);
    for (size_t i = 0; i < recs.size(); ++i)
        (mix64(recs[i].game ^ (cfg.seed << 32)) % 10000 < valCut ? valIdx : trainIdx).push_back(uint32_t(i));
    if (valIdx.empty() && cfg.valFraction > 0 && !trainIdx.empty()) {
        // Small data sets: hold out at least one whole game (the one with the smallest hash)
        uint64_t bestH = ~0ULL;
        uint32_t heldGame = 0;
        for (uint32_t i : trainIdx) {
            const uint64_t h = mix64(recs[i].game ^ (cfg.seed << 32)) % 10000;
            if (h < bestH) {
                bestH = h;
                heldGame = recs[i].game;
            }
        }
        std::vector<uint32_t> keep, held;
        for (uint32_t i : trainIdx) (recs[i].game == heldGame ? held : keep).push_back(i);
        if (!keep.empty()) {
            trainIdx.swap(keep);
            valIdx.swap(held);
        }
    }
    if (trainIdx.empty()) {
        sync_println("train error: no training positions after the validation split");
        return 1;
    }
    if (valIdx.empty())
        sync_println("train note: no held-out games (the data holds a single game or val=0); "
                     "validation loss is not available and the best epoch is chosen by training loss");
    // Validation losses are printed as n/a when there is no validation set
    const auto valText = [&](double v) {
        if (valIdx.empty()) return std::string("n/a");
        std::ostringstream o;
        o << v;
        return o.str();
    };

    // Model and optimiser
    nnue::FloatNetwork net;
    Adam adam;
    uint32_t startEpoch = 0;
    if (!cfg.resume.empty()) {
        if (!load_checkpoint(cfg.resume, net, adam, startEpoch, err)) {
            sync_println("train error: ", err);
            return 1;
        }
        if (net.hidden != cfg.hidden) {
            sync_println("train note: hidden size taken from the checkpoint (", net.hidden, ")");
            cfg.hidden = net.hidden;
        }
        sync_println("train resume checkpoint=", cfg.resume, " completed_epochs=", startEpoch, " step=", adam.step);
    } else if (!cfg.init.empty()) {
        if (!net.load(cfg.init, err)) {
            sync_println("train error: ", err);
            return 1;
        }
        cfg.hidden = net.hidden;
        adam.init(net.ftWeights.size() + net.ftBias.size() + net.outWeights.size() + 1);
        sync_println("train init network=", cfg.init, " hidden=", net.hidden);
    } else {
        net.init(cfg.hidden);
        PRNG rng(cfg.seed ^ 0xC0FFEEULL);
        const float a = 1.0f / std::sqrt(float(nnue::Inputs));
        const float b = 1.0f / std::sqrt(float(2 * cfg.hidden));
        for (auto& w : net.ftWeights) w = float(rng.uniform() * 2.0 - 1.0) * a;
        for (auto& w : net.outWeights) w = float(rng.uniform() * 2.0 - 1.0) * b;
        adam.init(net.ftWeights.size() + net.ftBias.size() + net.outWeights.size() + 1);
    }

    const size_t T = size_t(cfg.threads);
    std::vector<Gradient> grads;
    for (size_t t = 0; t < T; ++t) grads.emplace_back(cfg.hidden);

    const double baseline = [&]() {  // loss of always predicting 0.5, for reference
        double s = 0;
        for (uint32_t i : valIdx) {
            const auto& r = recs[i];
            const double sc = r.stm == WHITE ? r.score : -r.score;
            const double res = r.stm == WHITE ? r.result / 2.0 : 1.0 - r.result / 2.0;
            const double t = cfg.lambda * res + (1 - cfg.lambda) / (1 + std::exp(-sc / cfg.wdlScale));
            s += (0.5 - t) * (0.5 - t);
        }
        return valIdx.empty() ? 0.0 : s / double(valIdx.size());
    }();

    sync_println("train start hidden=", cfg.hidden, " epochs=", cfg.epochs, " batch=", cfg.batch, " lr=", cfg.lr,
                 " lambda=", cfg.lambda, " wdl_scale=", cfg.wdlScale, " threads=", cfg.threads,
                 " train_positions=", trainIdx.size(),
                 " val_positions=", valIdx.size(), " baseline_val_loss=", valText(baseline));

    gTrainStop = false;
    auto oldInt = std::signal(SIGINT, train_signal_handler);
    auto oldTerm = std::signal(SIGTERM, train_signal_handler);

    const uint64_t batchesPerEpoch = (trainIdx.size() + size_t(cfg.batch) - 1) / size_t(cfg.batch);
    const uint64_t totalSteps = batchesPerEpoch * uint64_t(cfg.epochs);
    const std::string metricsPath = (fs::path(cfg.outDir) / "metrics.jsonl").string();
    std::ofstream metrics(metricsPath, std::ios::app);
    const std::string ckptPath = (fs::path(cfg.outDir) / "checkpoint.ckpt").string();

    Flat flat = flat_view(net);
    bool interrupted = false;
    double lastVal = 0, bestVal = 1e30;
    uint32_t bestEpoch = 0;
    const std::string bestPfw = (fs::path(cfg.outDir) / "best.pfw").string();
    for (uint32_t epoch = startEpoch; epoch < uint32_t(cfg.epochs) && !interrupted; ++epoch) {
        PRNG shuffleRng(cfg.seed * 1315423911ULL + epoch);
        for (size_t i = trainIdx.size() - 1; i > 0; --i) std::swap(trainIdx[i], trainIdx[shuffleRng.below(i + 1)]);

        const TimePoint t0 = now();
        double epochLoss = 0;
        size_t epochCount = 0;
        for (size_t start = 0; start < trainIdx.size(); start += size_t(cfg.batch)) {
            if (gTrainStop || (!cfg.stopFile.empty() && fs::exists(cfg.stopFile))) {
                interrupted = true;
                break;
            }
            const size_t end = std::min(trainIdx.size(), start + size_t(cfg.batch));
            std::vector<std::thread> pool;
            for (size_t t = 0; t < T; ++t)
                pool.emplace_back([&, t]() {
                    for (size_t i = start + t; i < end; i += T) process<true>(net, recs[trainIdx[i]], cfg.lambda, cfg.wdlScale, grads[t]);
                });
            for (auto& th : pool) th.join();

            // Reduce into grads[0]
            Gradient& g0 = grads[0];
            for (size_t t = 1; t < T; ++t) {
                Gradient& g = grads[t];
                for (int f = 0; f < nnue::Inputs; ++f) {
                    if (!g.touched[size_t(f)]) continue;
                    float* dst = g0.ftW.data() + size_t(f) * size_t(cfg.hidden);
                    const float* src = g.ftW.data() + size_t(f) * size_t(cfg.hidden);
                    for (int i = 0; i < cfg.hidden; ++i) dst[i] += src[i];
                    g0.touched[size_t(f)] = 1;
                }
                for (size_t i = 0; i < g0.ftB.size(); ++i) g0.ftB[i] += g.ftB[i];
                for (size_t i = 0; i < g0.outW.size(); ++i) g0.outW[i] += g.outW[i];
                g0.outB += g.outB;
                g0.loss += g.loss;
                g0.count += g.count;
                g.zero();
            }
            epochLoss += g0.loss;
            epochCount += g0.count;

            // Adam with cosine learning-rate decay
            ++adam.step;
            const double progress = std::min(1.0, double(adam.step) / double(std::max<uint64_t>(1, totalSteps)));
            const double lr = cfg.lr * (cfg.lrFinal + (1.0 - cfg.lrFinal) * 0.5 * (1.0 + std::cos(std::numbers::pi * progress)));
            const double b1 = 0.9, b2 = 0.999, eps = 1e-8;
            const double c1 = 1.0 - std::pow(b1, double(adam.step)), c2 = 1.0 - std::pow(b2, double(adam.step));
            const float invN = 1.0f / float(std::max<size_t>(1, g0.count));
            const float* gradPtrs[4] = {g0.ftW.data(), g0.ftB.data(), g0.outW.data(), nullptr};
            const float outBGrad = float(g0.outB);
            size_t off = 0;
            for (size_t part = 0; part < 4; ++part) {
                float* p = flat.ptrs[part];
                const size_t n = flat.sizes[part];
                const float limit = part == 2 ? 127.0f / float(nnue::QB) : 127.0f;
                for (size_t i = 0; i < n; ++i) {
                    const float gr = (part == 3 ? outBGrad : gradPtrs[part][i]) * invN;
                    float& m = adam.m[off + i];
                    float& v = adam.v[off + i];
                    m = float(b1 * m + (1 - b1) * gr);
                    v = float(b2 * v + (1 - b2) * gr * gr);
                    const double upd = lr * (double(m) / c1) / (std::sqrt(double(v) / c2) + eps);
                    p[i] = std::clamp(float(p[i] - upd), -limit, limit);
                }
                off += n;
            }
            g0.zero();
        }

        const double secs = std::max(1e-3, double(now() - t0) / 1000.0);
        const double trainLoss = epochCount ? epochLoss / double(epochCount) : 0.0;
        const double valLoss = valIdx.empty() ? 0.0 : evaluate_set(net, recs, valIdx, cfg, grads);
        lastVal = valLoss;
        const uint32_t done = interrupted ? epoch : epoch + 1;

        const auto epochFile = [&](uint32_t e) { return (fs::path(cfg.outDir) / ("epoch_" + std::to_string(e) + ".pfw")).string(); };
        if (!interrupted) {
            if (!net.save(epochFile(epoch + 1), err)) sync_println("train warning: ", err);
            if (epoch + 1 > uint32_t(cfg.keep)) fs::remove(epochFile(epoch + 1 - uint32_t(cfg.keep)), ec);
            // The best epoch is judged on held-out games only
            const double judged = valIdx.empty() ? trainLoss : valLoss;
            if (judged < bestVal) {
                bestVal = judged;
                bestEpoch = epoch + 1;
                if (!net.save(bestPfw, err)) sync_println("train warning: ", err);
            }
        }
        if (!save_checkpoint(ckptPath, net, adam, done, err)) sync_println("train warning: ", err);

        std::ostringstream line;
        line << "{\"epoch\":" << epoch + 1 << ",\"complete\":" << (interrupted ? "false" : "true")
             << ",\"train_loss\":" << trainLoss << ",\"val_loss\":" << (valIdx.empty() ? "null" : valText(valLoss))
             << ",\"baseline_val_loss\":" << (valIdx.empty() ? "null" : valText(baseline))
             << ",\"positions\":" << epochCount << ",\"seconds\":" << secs
             << ",\"positions_per_s\":" << int64_t(double(epochCount) / secs) << ",\"step\":" << adam.step << "}";
        metrics << line.str() << std::endl;
        sync_println("train epoch=", epoch + 1, interrupted ? " interrupted" : "", " train_loss=", trainLoss,
                     " val_loss=", valText(valLoss), " positions=", epochCount, " seconds=", secs,
                     " positions_per_s=", int64_t(double(epochCount) / secs));
    }

    std::signal(SIGINT, oldInt);
    std::signal(SIGTERM, oldTerm);

    if (interrupted) {
        sync_println("train stopped: resumable checkpoint at ", ckptPath);
        return 3;
    }
    const std::string finalPfw = (fs::path(cfg.outDir) / "final.pfw").string();
    const std::string finalPnn = (fs::path(cfg.outDir) / "final.pnn").string();
    const std::string bestPnn = (fs::path(cfg.outDir) / "best.pnn").string();
    if (!net.save(finalPfw, err) || !nnue::quantize_file(finalPfw, finalPnn, cfg.name + "-final", err) ||
        (fs::exists(bestPfw) && !nnue::quantize_file(bestPfw, bestPnn, cfg.name, err))) {
        sync_println("train error: ", err);
        return 1;
    }
    sync_println("train done final_val_loss=", valText(lastVal), " best_val_loss=", valText(bestVal), " best_epoch=", bestEpoch,
                 " network=", fs::exists(bestPnn) ? bestPnn : finalPnn);
    return 0;
}

int run_quantize(const std::vector<std::string>& args) {
    if (args.size() < 2) {
        sync_println("usage: quantize <in.pfw> <out.pnn> [name]");
        return 1;
    }
    std::string err;
    const std::string name = args.size() > 2 ? args[2] : fs::path(args[1]).stem().string();
    if (!nnue::quantize_file(args[0], args[1], name, err)) {
        sync_println("quantize error: ", err);
        return 1;
    }
    sync_println("quantize ok ", args[1]);
    return 0;
}

}  // namespace phr
