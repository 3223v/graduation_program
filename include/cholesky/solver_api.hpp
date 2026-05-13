#pragma once

#include <cstddef>
#include <string>

#include "cholesky/matrix.hpp"
#include "cholesky/perf_metrics.hpp"
#include "cholesky/strategy_diagnostics.hpp"
#include "cholesky/validation.hpp"

namespace cholesky {


struct CholeskyRequest {
    SolverBackend backend = SolverBackend::SerialNaive;
    StorageLayout layout = StorageLayout::RowMajor;
    TriangleMode triangle = TriangleMode::Lower;
    CustomVariant custom_variant = CustomVariant::ColumnParallel;
    std::size_t n = 0;
    int warmup_runs = 0;
    int benchmark_repeats = 1;
    int block_size = 0;
    bool verify_result = true;
    bool record_metrics = true;
};


template <typename T>
struct CholeskyResult {
    bool success = false;
    Matrix<T> factor;
    InputValidationReport input_validation;
    FactorValidationReport factor_validation;
    CholeskyMetrics metrics;
    std::string backend_name;
    std::string variant_name;
    StrategyDiagnostics strategy;
    std::string strategy_summary;
    std::string error;
};


template <typename T>
using DecompositionReport = CholeskyResult<T>;


template <typename T>
class ICholeskySolver {
public:
    virtual ~ICholeskySolver() = default;

    virtual CholeskyResult<T> decompose(const Matrix<T>& input,
                                        const CholeskyRequest& request,
                                        const Matrix<T>* expected_factor = nullptr) const = 0;
};

}  
