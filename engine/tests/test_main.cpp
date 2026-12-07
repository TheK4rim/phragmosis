// phragmosis — unit test runner
// SPDX-License-Identifier: GPL-3.0-or-later
#include <chrono>
#include <cstring>

#include "engine.h"
#include "test_framework.h"

int main(int argc, char** argv) {
    phr::init_engine_tables();

    bool runLong = false;
    std::string filter;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--long") == 0) runLong = true;
        else filter = argv[i];
    }

    int passed = 0, failed = 0, skipped = 0;
    for (const auto& tc : phrtest::registry()) {
        if (!filter.empty() && tc.name.find(filter) == std::string::npos) continue;
        if (tc.longRunning != runLong) {
            ++skipped;
            continue;
        }
        const auto t0 = std::chrono::steady_clock::now();
        try {
            tc.fn();
            const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0).count();
            std::cout << "[PASS] " << tc.name << " (" << ms << " ms)" << std::endl;
            ++passed;
        } catch (const phrtest::Failure& f) {
            std::cout << "[FAIL] " << tc.name << "\n       " << f.message << std::endl;
            ++failed;
        } catch (const std::exception& e) {
            std::cout << "[FAIL] " << tc.name << "\n       exception: " << e.what() << std::endl;
            ++failed;
        }
    }
    std::cout << "\n" << passed << " passed, " << failed << " failed, " << skipped << " skipped, "
              << phrtest::check_count() << " checks" << std::endl;
    return failed ? 1 : 0;
}
