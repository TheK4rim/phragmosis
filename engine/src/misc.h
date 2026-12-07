// phragmosis — miscellaneous utilities
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <chrono>
#include <cstdint>
#include <functional>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>

#if !defined(_WIN32)
#include <pthread.h>
#endif

namespace phr {

#define PHRAGMOSIS_NAME "phragmosis"
#ifndef PHRAGMOSIS_VERSION
#define PHRAGMOSIS_VERSION "0.1.0"
#endif

using TimePoint = int64_t;  // milliseconds

inline TimePoint now() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

// xorshift64* pseudo random number generator (Vigna, 2014)
class PRNG {
    uint64_t s;

   public:
    explicit PRNG(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ULL) {}
    uint64_t rand64() {
        s ^= s >> 12;
        s ^= s << 25;
        s ^= s >> 27;
        return s * 2685821657736338717ULL;
    }
    template <typename T>
    T rand() { return T(rand64()); }
    // Random number with roughly 1/8 of the bits set: good magic candidates.
    template <typename T>
    T sparse_rand() { return T(rand64() & rand64() & rand64()); }
    // Uniform integer in [0, n)
    uint64_t below(uint64_t n) { return n ? rand64() % n : 0; }
    double uniform() { return double(rand64() >> 11) * (1.0 / 9007199254740992.0); }
};

// Serialised stdout so that helper threads never interleave UCI lines.
std::mutex& io_mutex();

template <typename... Args>
void sync_println(Args&&... args) {
    std::lock_guard<std::mutex> lock(io_mutex());
    (std::cout << ... << args) << std::endl;
}

// CPU feature reporting (what the binary was compiled for / what the CPU has)
std::string compiler_info();
std::string cpu_features();

// Thread with a large stack (search recursion is deep; some platforms default
// to small secondary-thread stacks). Non-copyable, non-movable while running.
class NativeThread {
   public:
    explicit NativeThread(std::function<void()> f) : fn(std::make_unique<std::function<void()>>(std::move(f))) {
#if !defined(_WIN32)
        pthread_attr_t attr;
        pthread_attr_init(&attr);
        pthread_attr_setstacksize(&attr, 16 * 1024 * 1024);
        started = pthread_create(&handle, &attr, &NativeThread::entry, fn.get()) == 0;
        pthread_attr_destroy(&attr);
        if (!started) (*fn)();  // fall back to running synchronously
#else
        thread = std::thread(*fn);
#endif
    }
    NativeThread(const NativeThread&) = delete;
    NativeThread& operator=(const NativeThread&) = delete;
    ~NativeThread() { join(); }
    void join() {
#if !defined(_WIN32)
        if (started) pthread_join(handle, nullptr);
        started = false;
#else
        if (thread.joinable()) thread.join();
#endif
    }

   private:
    std::unique_ptr<std::function<void()>> fn;
#if !defined(_WIN32)
    static void* entry(void* p) {
        (*static_cast<std::function<void()>*>(p))();
        return nullptr;
    }
    pthread_t handle{};
    bool started = false;
#else
    std::thread thread;
#endif
};

// Huge-page friendly aligned allocation
void* aligned_large_alloc(size_t size);
void aligned_large_free(void* mem);

}  // namespace phr
