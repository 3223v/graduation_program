#pragma once

#include <chrono>
#include <type_traits>

#include "cholesky/app_config.hpp"
#include "cholesky/cuda_cholesky.hpp"
#include "cholesky/solver_api.hpp"
#include "cholesky/solver_names.hpp"

namespace cholesky {


template <typename T>
class ParallelCustomCholeskySolver : public ICholeskySolver<T> {
public:
    explicit ParallelCustomCholeskySolver(const AppConfig& config)
        : config_(config) {}

    
    DecompositionReport<T> decompose(const Matrix<T>& input,
                                     const CholeskyRequest& request,
                                     const Matrix<T>* expected_factor = nullptr) const override {
        using DeviceType = std::conditional_t<std::is_same_v<T, float>, float, double>;

        auto total_start = std::chrono::steady_clock::now();
        long double tolerance = config_.validation_tolerance > 0.0L
                                    ? config_.validation_tolerance
                                    : default_validation_tolerance<T>();
        DecompositionReport<T> report;
        report.backend_name = solver_backend_name(SolverBackend::ParallelCustom);
        report.variant_name = custom_variant_name(request.custom_variant);
        report.input_validation = validate_input_matrix(input, tolerance);
        report.metrics.validation_ms = report.input_validation.elapsed_ms;
        if (!report.input_validation.success) {
            report.error = report.input_validation.summary;
            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - total_start)
                                          .count();
            return report;
        }

        if (request.triangle != TriangleMode::Lower) {
            report.error = "parallel_custom currently supports triangle=lower only.";
            report.factor_validation.summary = "Factorization was not executed.";
            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - total_start)
                                          .count();
            return report;
        }

        
        std::vector<DeviceType> device_matrix(input.size() * input.size(), DeviceType{});
        for (std::size_t i = 0; i < input.size(); ++i) {
            for (std::size_t j = 0; j < input.size(); ++j) {
                device_matrix[i * input.size() + j] = static_cast<DeviceType>(input(i, j));
            }
        }

        cuda_impl::CudaFactorizationStats stats;
        
        switch (request.custom_variant) {
            case CustomVariant::ColumnParallel:
                stats = parallel_custom_impl::factorize_column_parallel(
                    device_matrix, input.size(), request.block_size);
                break;
            case CustomVariant::Blocked:
                stats = parallel_custom_impl::factorize_blocked(
                    device_matrix, input.size(), request.block_size);
                break;
            case CustomVariant::RankUpdate:
                stats = parallel_custom_impl::factorize_rank_update(
                    device_matrix, input.size(), request.block_size);
                break;
            case CustomVariant::Recursive:
                stats = parallel_custom_impl::factorize_recursive(
                    device_matrix, input.size(), request.block_size);
                break;
        }

        report.metrics.compute_ms = stats.total_ms;
        report.metrics.kernel_ms = stats.kernel_ms;
        report.strategy = stats.strategy;
        report.strategy_summary = stats.strategy_summary;
        if (!stats.success) {
            report.error = stats.error;
            report.factor_validation.summary = "Factorization was not executed.";
            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - total_start)
                                          .count();
            return report;
        }

        report.factor = Matrix<T>(input.size(), T{}, input.layout());
        for (std::size_t i = 0; i < input.size(); ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                report.factor(i, j) = numeric_cast<T>(device_matrix[i * input.size() + j]);
            }
        }
        zero_upper_triangle(report.factor);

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
        request.backend = SolverBackend::ParallelCustom;
        request.layout = input.layout();
        request.triangle = TriangleMode::Lower;
        request.custom_variant = CustomVariant::ColumnParallel;
        request.block_size = 0;
        return decompose(input, request, expected_factor);
    }

private:
    const AppConfig& config_;
};

extern template class ParallelCustomCholeskySolver<int>;
extern template class ParallelCustomCholeskySolver<float>;
extern template class ParallelCustomCholeskySolver<double>;
extern template class ParallelCustomCholeskySolver<long double>;

}  
