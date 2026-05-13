#pragma once

#include <chrono>
#include <cmath>
#include <optional>
#include <string>
#include <utility>

#include "cholesky/matrix.hpp"

namespace cholesky {

struct InputValidationReport {
    bool success = false;
    std::string summary;
    long double symmetry_max_abs = 0.0L;
    long double min_diagonal = 0.0L;
    long double min_reference_pivot = 0.0L;
    double elapsed_ms = 0.0;
};

struct FactorValidationReport {
    bool success = false;
    std::string summary;
    long double off_triangle_leakage = 0.0L;
    long double min_diagonal = 0.0L;
    long double reconstruction_max_abs = 0.0L;
    long double reconstruction_rel_fro = 0.0L;
    std::optional<long double> expected_factor_max_abs;
    double elapsed_ms = 0.0;
};

struct ReferenceFactorization {
    bool success = false;
    std::string error;
    Matrix<long double> factor;
    long double min_pivot = 0.0L;
};

template <typename T>
ReferenceFactorization reference_cholesky(const Matrix<T>& input, long double tolerance) {
    ReferenceFactorization result;
    Matrix<long double> lower(input.size(), 0.0L, input.layout());

    for (std::size_t i = 0; i < input.size(); ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            long double sum = static_cast<long double>(input(i, j));
            for (std::size_t k = 0; k < j; ++k) {
                sum -= lower(i, k) * lower(j, k);
            }

            if (i == j) {
                if (!(sum > tolerance)) {
                    result.error =
                        "Reference Cholesky pre-check failed: matrix is not strictly positive definite.";
                    return result;
                }
                lower(i, j) = std::sqrt(sum);
                if (i == 0 || lower(i, j) < result.min_pivot) {
                    result.min_pivot = lower(i, j);
                }
            } else {
                long double pivot = lower(j, j);
                if (std::fabs(pivot) <= tolerance) {
                    result.error = "Reference Cholesky pre-check failed due to near-zero pivot.";
                    return result;
                }
                lower(i, j) = sum / pivot;
            }
        }
    }

    result.success = true;
    result.factor = std::move(lower);
    return result;
}

template <typename T>
InputValidationReport validate_input_matrix(const Matrix<T>& input, long double tolerance) {
    auto start = std::chrono::steady_clock::now();
    InputValidationReport report;

    if (input.empty()) {
        report.summary = "Input matrix is empty.";
        return report;
    }

    report.min_diagonal = static_cast<long double>(input(0, 0));
    for (std::size_t i = 0; i < input.size(); ++i) {
        report.min_diagonal = std::min(report.min_diagonal, static_cast<long double>(input(i, i)));
        for (std::size_t j = 0; j < input.size(); ++j) {
            long double current = static_cast<long double>(input(i, j));
            if (!std::isfinite(static_cast<double>(current))) {
                report.summary = "Input matrix contains non-finite values.";
                report.elapsed_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - start)
                                        .count();
                return report;
            }
        }
        for (std::size_t j = i + 1; j < input.size(); ++j) {
            long double diff = std::fabs(static_cast<long double>(input(i, j)) -
                                         static_cast<long double>(input(j, i)));
            report.symmetry_max_abs = std::max(report.symmetry_max_abs, diff);
        }
    }

    if (report.symmetry_max_abs > tolerance * 10.0L) {
        report.summary = "Input matrix symmetry check failed.";
        report.elapsed_ms = std::chrono::duration<double, std::milli>(
                                std::chrono::steady_clock::now() - start)
                                .count();
        return report;
    }

    auto reference = reference_cholesky(input, tolerance);
    report.success = reference.success;
    report.min_reference_pivot = reference.min_pivot;
    report.summary =
        reference.success ? "Input matrix passed symmetry and SPD validation." : reference.error;
    report.elapsed_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count();
    return report;
}

template <typename MatrixValue, typename FactorValue, typename ExpectedValue = FactorValue>
FactorValidationReport validate_factorization(const Matrix<MatrixValue>& original,
                                              const Matrix<FactorValue>& factor,
                                              long double tolerance,
                                              const Matrix<ExpectedValue>* expected_factor = nullptr,
                                              TriangleMode triangle = TriangleMode::Lower) {
    auto start = std::chrono::steady_clock::now();
    FactorValidationReport report;

    if (original.size() != factor.size()) {
        report.summary = "Original matrix and factor have inconsistent sizes.";
        return report;
    }

    Matrix<long double> factor_ld(factor.size(), 0.0L, factor.layout());
    for (std::size_t i = 0; i < factor.size(); ++i) {
        for (std::size_t j = 0; j < factor.size(); ++j) {
            factor_ld(i, j) = static_cast<long double>(factor(i, j));
            bool outside_triangle =
                triangle == TriangleMode::Lower ? (j > i) : (j < i);
            if (outside_triangle) {
                report.off_triangle_leakage =
                    std::max(report.off_triangle_leakage, std::fabs(factor_ld(i, j)));
            }
        }
        long double diagonal = factor_ld(i, i);
        if (i == 0 || diagonal < report.min_diagonal) {
            report.min_diagonal = diagonal;
        }
    }

    Matrix<long double> reconstructed =
        triangle == TriangleMode::Lower ? reconstruct_from_lower(factor_ld)
                                        : reconstruct_from_upper(factor_ld);
    long double numerator = 0.0L;
    long double denominator = 0.0L;
    for (std::size_t i = 0; i < original.size(); ++i) {
        for (std::size_t j = 0; j < original.size(); ++j) {
            long double original_value = static_cast<long double>(original(i, j));
            long double diff = reconstructed(i, j) - original_value;
            report.reconstruction_max_abs =
                std::max(report.reconstruction_max_abs, std::fabs(diff));
            numerator += diff * diff;
            denominator += original_value * original_value;
        }
    }
    report.reconstruction_rel_fro =
        denominator == 0.0L ? 0.0L : std::sqrt(numerator / denominator);

    if (expected_factor != nullptr) {
        long double factor_max_abs = 0.0L;
        for (std::size_t i = 0; i < factor.size(); ++i) {
            std::size_t begin = triangle == TriangleMode::Lower ? 0 : i;
            std::size_t end = triangle == TriangleMode::Lower ? i + 1 : factor.size();
            for (std::size_t j = begin; j < end; ++j) {
                long double diff = static_cast<long double>(factor(i, j)) -
                                   static_cast<long double>((*expected_factor)(i, j));
                factor_max_abs = std::max(factor_max_abs, std::fabs(diff));
            }
        }
        report.expected_factor_max_abs = factor_max_abs;
    }

    report.success = report.off_triangle_leakage <= tolerance * 10.0L &&
                     report.min_diagonal > 0.0L &&
                     report.reconstruction_max_abs <= tolerance * 200.0L;
    report.summary = report.success ? "Factor passed triangular and reconstruction checks."
                                    : "Factor validation failed.";
    report.elapsed_ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - start)
                            .count();
    return report;
}

}  
