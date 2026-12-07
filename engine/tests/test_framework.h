// phragmosis — minimal dependency-free unit test framework
// SPDX-License-Identifier: GPL-3.0-or-later
#pragma once

#include <functional>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace phrtest {

struct TestCase {
    std::string name;
    bool longRunning;
    std::function<void()> fn;
};

inline std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}

struct Failure {
    std::string message;
};

inline int& check_count() {
    static int n = 0;
    return n;
}

struct Registrar {
    Registrar(const char* name, bool longRunning, std::function<void()> fn) {
        registry().push_back({name, longRunning, std::move(fn)});
    }
};

}  // namespace phrtest

#define PHR_CONCAT2(a, b) a##b
#define PHR_CONCAT(a, b) PHR_CONCAT2(a, b)

#define TEST_CASE_IMPL(name, longRunning)                                                       \
    static void PHR_CONCAT(phr_test_fn_, __LINE__)();                                          \
    static phrtest::Registrar PHR_CONCAT(phr_test_reg_, __LINE__)(name, longRunning,           \
                                                                  PHR_CONCAT(phr_test_fn_, __LINE__)); \
    static void PHR_CONCAT(phr_test_fn_, __LINE__)()

#define TEST_CASE(name) TEST_CASE_IMPL(name, false)
#define LONG_TEST_CASE(name) TEST_CASE_IMPL(name, true)

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        ++phrtest::check_count();                                                          \
        if (!(cond)) {                                                                     \
            std::ostringstream phr_os;                                                     \
            phr_os << __FILE__ << ":" << __LINE__ << ": CHECK(" #cond ") failed";          \
            throw phrtest::Failure{phr_os.str()};                                          \
        }                                                                                  \
    } while (0)

#define CHECK_EQ(a, b)                                                                     \
    do {                                                                                   \
        ++phrtest::check_count();                                                          \
        const auto phr_a = (a);                                                            \
        const auto phr_b = (b);                                                            \
        if (!(phr_a == phr_b)) {                                                           \
            std::ostringstream phr_os;                                                     \
            phr_os << __FILE__ << ":" << __LINE__ << ": CHECK_EQ(" #a ", " #b ") failed: " \
                   << phr_a << " != " << phr_b;                                            \
            throw phrtest::Failure{phr_os.str()};                                          \
        }                                                                                  \
    } while (0)
