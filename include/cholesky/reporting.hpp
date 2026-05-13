#pragma once

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <sstream>
#include <string>
#include <type_traits>

#include "cholesky/app_config.hpp"
#include "cholesky/io.hpp"
#include "cholesky/solver_api.hpp"

namespace cholesky {


template <typename T>
int effective_precision(const AppConfig& config) {
    return std::is_integral_v<T> ? 0 : config.print_precision;
}


inline void print_input_validation_report(const InputValidationReport& report, const AppConfig& config) {
    std::cout << "Input validation: " << (report.success ? "PASS" : "FAIL") << '\n';
    if (!config.print_validation_details) {
        return;
    }
    std::cout << "  summary: " << report.summary << '\n';
    std::cout << "  symmetry_max_abs: " << static_cast<double>(report.symmetry_max_abs) << '\n';
    std::cout << "  min_diagonal: " << static_cast<double>(report.min_diagonal) << '\n';
    std::cout << "  min_reference_pivot: " << static_cast<double>(report.min_reference_pivot) << '\n';
    std::cout << "  validation_ms: " << report.elapsed_ms << '\n';
}


inline void print_factor_validation_report(const FactorValidationReport& report, const AppConfig& config) {
    std::cout << "Factor validation: " << (report.success ? "PASS" : "FAIL") << '\n';
    if (!config.print_validation_details) {
        return;
    }
    std::cout << "  summary: " << report.summary << '\n';
    std::cout << "  off_triangle_leakage: " << static_cast<double>(report.off_triangle_leakage) << '\n';
    std::cout << "  min_diagonal: " << static_cast<double>(report.min_diagonal) << '\n';
    std::cout << "  reconstruction_max_abs: " << static_cast<double>(report.reconstruction_max_abs) << '\n';
    std::cout << "  reconstruction_rel_fro: " << static_cast<double>(report.reconstruction_rel_fro) << '\n';
    if (report.expected_factor_max_abs.has_value()) {
        std::cout << "  expected_factor_max_abs: "
                  << static_cast<double>(report.expected_factor_max_abs.value()) << '\n';
    }
    std::cout << "  validation_ms: " << report.elapsed_ms << '\n';
}


inline void print_strategy_summary(const StrategyDiagnostics& strategy,
                                   const std::string& strategy_summary) {
    if (strategy.available) {
        std::cout << "Strategy summary:" << '\n';
        std::cout << "  requested_block_size="
                  << (strategy.auto_block_size ? "auto" : std::to_string(strategy.requested_block_size)) << '\n';
        std::cout << "  effective_block_size=" << strategy.effective_block_size << '\n';
        std::cout << "  auto_block_size=" << (strategy.auto_block_size ? "true" : "false") << '\n';
        if (!strategy.panel_policy.empty()) {
            std::cout << "  panel_policy=" << strategy.panel_policy << '\n';
        }
        if (!strategy.rank_update_policy.empty()) {
            std::cout << "  rank_update_policy=" << strategy.rank_update_policy << '\n';
        }
        std::cout << "  local_factor_calls=" << strategy.local_factor_calls << '\n';
        std::cout << "  panel_device_calls=" << strategy.panel_device_calls << '\n';
        std::cout << "  panel_host_calls=" << strategy.panel_host_calls << '\n';
        std::cout << "  rank_device_calls=" << strategy.rank_device_calls << '\n';
        std::cout << "  rank_kernel_calls=" << strategy.rank_kernel_calls << '\n';
        std::cout << "  panel_cache_hits=" << strategy.panel_cache_hits << '\n';
        std::cout << "  recursive_leaf_device_reuse_calls=" << strategy.recursive_leaf_device_reuse_calls << '\n';
        std::cout << "  recursive_leaf_inplace_calls=" << strategy.recursive_leaf_inplace_calls << '\n';
        std::cout << "  recursive_device_subproblem_calls=" << strategy.recursive_device_subproblem_calls << '\n';
        std::cout << "  recursive_host_offload_calls=" << strategy.recursive_host_offload_calls << '\n';
        std::cout << "  recursive_max_device_span=" << strategy.recursive_max_device_span << '\n';
        return;
    }

    if (strategy_summary.empty()) {
        return;
    }
    std::cout << "Strategy summary:" << '\n';
    std::istringstream in(strategy_summary);
    std::string line;
    while (std::getline(in, line)) {
        std::cout << "  " << line << '\n';
    }
}


template <typename T>
void print_named_matrix(const std::string& title, const Matrix<T>& matrix, const AppConfig& config) {
    std::cout << title << '\n';
    print_matrix(std::cout, matrix, effective_precision<T>(config));
}


template <typename T>
void maybe_save_matrix(const Matrix<T>& matrix, const std::string& path, const AppConfig& config) {
    if (!config.save_outputs) {
        return;
    }
    save_matrix_text(matrix, path, effective_precision<T>(config));
}


template <typename T>
void print_decomposition_summary(const std::string& title,
                                 const DecompositionReport<T>& report,
                                 const AppConfig& config) {
    std::cout << title << '\n';
    if (!report.backend_name.empty()) {
        std::cout << "Backend: " << report.backend_name << '\n';
    }
    if (!report.variant_name.empty()) {
        std::cout << "Variant: " << report.variant_name << '\n';
    }
    std::cout << "Success: " << (report.success ? "true" : "false") << '\n';
    if (!report.error.empty()) {
        std::cout << "Error: " << report.error << '\n';
    }
    print_strategy_summary(report.strategy, report.strategy_summary);
    std::cout << "Factorization time (ms): " << report.metrics.compute_ms << '\n';
    if (report.metrics.host_to_device_ms > 0.0) {
        std::cout << "Host-to-device time (ms): " << report.metrics.host_to_device_ms << '\n';
    }
    if (report.metrics.kernel_ms > 0.0) {
        std::cout << "CUDA kernel time (ms): " << report.metrics.kernel_ms << '\n';
    }
    if (report.metrics.device_to_host_ms > 0.0) {
        std::cout << "Device-to-host time (ms): " << report.metrics.device_to_host_ms << '\n';
    }
    if (report.metrics.estimated_gflops > 0.0) {
        std::cout << "Estimated GFLOPS: " << report.metrics.estimated_gflops << '\n';
    }
    std::cout << "End-to-end time (ms): " << report.metrics.total_ms << '\n';
    print_input_validation_report(report.input_validation, config);
    print_factor_validation_report(report.factor_validation, config);
}


template <typename T>
long double max_factor_difference(const Matrix<T>& lhs, const Matrix<T>& rhs) {
    long double max_abs = 0.0L;
    for (std::size_t i = 0; i < lhs.size(); ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            long double diff = static_cast<long double>(lhs(i, j)) - static_cast<long double>(rhs(i, j));
            max_abs = std::max(max_abs, std::fabs(diff));
        }
    }
    return max_abs;
}

}  
