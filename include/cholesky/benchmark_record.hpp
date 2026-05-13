#pragma once

#include <cstddef>
#include <string>

#include "cholesky/strategy_diagnostics.hpp"

namespace cholesky {


struct BenchmarkRecord {
    std::string backend;
    std::string variant;
    std::string layout;
    std::string triangle;
    std::size_t n = 0;
    int repeat_index = 0;
    bool success = false;
    double total_ms = 0.0;
    double compute_ms = 0.0;
    double kernel_ms = 0.0;
    double h2d_ms = 0.0;
    double d2h_ms = 0.0;
    double validation_ms = 0.0;
    double max_abs_error = 0.0;
    StrategyDiagnostics strategy;
    std::string strategy_summary;
    std::string error;
};

}  
