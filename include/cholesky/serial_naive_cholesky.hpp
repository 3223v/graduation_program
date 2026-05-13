#pragma once

#include <chrono>
#include <string>

#include "cholesky/app_config.hpp"
#include "cholesky/solver_api.hpp"
#include "cholesky/solver_names.hpp"

namespace cholesky {


template <typename T>
class SerialNaiveCholeskySolver : public ICholeskySolver<T> {
public:
    explicit SerialNaiveCholeskySolver(const AppConfig& config)
        : config_(config) {}

    
    DecompositionReport<T> decompose(const Matrix<T>& input,
                                     const CholeskyRequest& request,
                                     const Matrix<T>* expected_factor = nullptr) const override {
        using Compute = ComputeTypeT<T>;

        auto total_start = std::chrono::steady_clock::now();
        long double tolerance = config_.validation_tolerance > 0.0L
                                    ? config_.validation_tolerance
                                    : default_validation_tolerance<T>();
        DecompositionReport<T> report;
        report.backend_name = solver_backend_name(SolverBackend::SerialNaive);
        report.input_validation = validate_input_matrix(input, tolerance);
        report.metrics.validation_ms = report.input_validation.elapsed_ms;
        if (!report.input_validation.success) {
            report.error = report.input_validation.summary;
            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - total_start)
                                          .count();
            return report;
        }

        
        Matrix<Compute> work = cast_matrix<Compute>(input);
        Matrix<Compute> factor(input.size(), static_cast<Compute>(0), input.layout());

        auto factor_start = std::chrono::steady_clock::now();
        if (request.triangle == TriangleMode::Lower) {
            
            for (std::size_t i = 0; i < input.size(); ++i) {
                for (std::size_t j = 0; j <= i; ++j) {
                    Compute sum = work(i, j);
                    for (std::size_t k = 0; k < j; ++k) {
                        sum -= factor(i, k) * factor(j, k);
                    }

                    if (i == j) {
                        if (!(sum > static_cast<Compute>(tolerance))) {
                            report.error = "Serial Cholesky failed: non-positive pivot encountered.";
                            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                                          std::chrono::steady_clock::now() - total_start)
                                                          .count();
                            return report;
                        }
                        factor(i, j) =
                            static_cast<Compute>(std::sqrt(static_cast<long double>(sum)));
                    } else {
                        Compute pivot = factor(j, j);
                        if (std::fabs(static_cast<long double>(pivot)) <= tolerance) {
                            report.error = "Serial Cholesky failed: near-zero pivot encountered.";
                            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                                          std::chrono::steady_clock::now() - total_start)
                                                          .count();
                            return report;
                        }
                        factor(i, j) = sum / pivot;
                    }
                }
            }
        } else {
            
            for (std::size_t j = 0; j < input.size(); ++j) {
                Compute diagonal = work(j, j);
                for (std::size_t k = 0; k < j; ++k) {
                    diagonal -= factor(k, j) * factor(k, j);
                }
                if (!(diagonal > static_cast<Compute>(tolerance))) {
                    report.error = "Serial Cholesky failed: non-positive pivot encountered.";
                    report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                                  std::chrono::steady_clock::now() - total_start)
                                                  .count();
                    return report;
                }
                factor(j, j) =
                    static_cast<Compute>(std::sqrt(static_cast<long double>(diagonal)));

                for (std::size_t i = j + 1; i < input.size(); ++i) {
                    Compute sum = work(j, i);
                    for (std::size_t k = 0; k < j; ++k) {
                        sum -= factor(k, j) * factor(k, i);
                    }
                    Compute pivot = factor(j, j);
                    if (std::fabs(static_cast<long double>(pivot)) <= tolerance) {
                        report.error = "Serial Cholesky failed: near-zero pivot encountered.";
                        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                                      std::chrono::steady_clock::now() - total_start)
                                                      .count();
                        return report;
                    }
                    factor(j, i) = sum / pivot;
                }
            }
        }
        report.metrics.compute_ms = std::chrono::duration<double, std::milli>(
                                        std::chrono::steady_clock::now() - factor_start)
                                        .count();

        report.factor = cast_matrix<T>(factor);
        if (request.triangle == TriangleMode::Lower) {
            zero_upper_triangle(report.factor);
        } else {
            zero_lower_triangle(report.factor);
        }

        report.factor_validation = validate_factorization(
            input, report.factor, tolerance, expected_factor, request.triangle);
        report.metrics.validation_ms =
            report.input_validation.elapsed_ms + report.factor_validation.elapsed_ms;
        report.success = report.factor_validation.success;
        if (!report.success) {
            report.error = report.factor_validation.summary;
        }

        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - total_start)
                                      .count();
        return report;
    }

    DecompositionReport<T> decompose(const Matrix<T>& input,
                                     const Matrix<T>* expected_factor = nullptr) const {
        CholeskyRequest request;
        request.backend = SolverBackend::SerialNaive;
        request.layout = input.layout();
        request.triangle = TriangleMode::Lower;
        return decompose(input, request, expected_factor);
    }

private:
    const AppConfig& config_;
};

extern template class SerialNaiveCholeskySolver<int>;
extern template class SerialNaiveCholeskySolver<float>;
extern template class SerialNaiveCholeskySolver<double>;
extern template class SerialNaiveCholeskySolver<long double>;

}  
