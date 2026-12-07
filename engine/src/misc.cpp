// phragmosis — miscellaneous utilities
// SPDX-License-Identifier: GPL-3.0-or-later
#include "misc.h"

#include <cstdlib>
#include <sstream>

#if defined(_WIN32)
#include <malloc.h>
#else
#include <sys/mman.h>
#endif

namespace phr {

std::mutex& io_mutex() {
    static std::mutex m;
    return m;
}

std::string compiler_info() {
    std::ostringstream ss;
#if defined(__clang__)
    ss << "clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#elif defined(__GNUC__)
    ss << "gcc " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#elif defined(_MSC_VER)
    ss << "msvc " << _MSC_VER;
#else
    ss << "unknown compiler";
#endif
    ss << " | compiled for:";
#if defined(__AVX512F__)
    ss << " avx512f";
#endif
#if defined(__AVX512BW__)
    ss << " avx512bw";
#endif
#if defined(__AVX2__)
    ss << " avx2";
#endif
#if defined(__BMI2__)
    ss << " bmi2";
#endif
#if defined(__POPCNT__)
    ss << " popcnt";
#endif
#if defined(__SSE4_1__)
    ss << " sse4.1";
#endif
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
    ss << " neon";
#endif
    return ss.str();
}

std::string cpu_features() {
    std::ostringstream ss;
#if (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    __builtin_cpu_init();
    if (__builtin_cpu_supports("sse4.2")) ss << "sse4.2 ";
    if (__builtin_cpu_supports("popcnt")) ss << "popcnt ";
    if (__builtin_cpu_supports("avx2")) ss << "avx2 ";
    if (__builtin_cpu_supports("bmi2")) ss << "bmi2 ";
    if (__builtin_cpu_supports("avx512f")) ss << "avx512f ";
    if (__builtin_cpu_supports("avx512bw")) ss << "avx512bw ";
    if (__builtin_cpu_supports("avx512vnni")) ss << "avx512vnni ";
#elif defined(__aarch64__)
    ss << "aarch64 neon ";
#else
    ss << "unknown ";
#endif
    std::string s = ss.str();
    if (!s.empty() && s.back() == ' ') s.pop_back();
    return s;
}

void* aligned_large_alloc(size_t size) {
#if defined(_WIN32)
    return _aligned_malloc(size, 4096);
#else
    constexpr size_t alignment = 2 * 1024 * 1024;  // allow transparent huge pages
    size_t rounded = ((size + alignment - 1) / alignment) * alignment;
    void* mem = std::aligned_alloc(alignment, rounded);
#if defined(MADV_HUGEPAGE)
    if (mem) madvise(mem, rounded, MADV_HUGEPAGE);
#endif
    return mem;
#endif
}

void aligned_large_free(void* mem) {
#if defined(_WIN32)
    _aligned_free(mem);
#else
    std::free(mem);
#endif
}

}  // namespace phr
