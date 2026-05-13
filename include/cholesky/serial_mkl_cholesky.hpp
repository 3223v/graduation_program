#pragma once

#include <chrono>
#include <type_traits>

#include "cholesky/app_config.hpp"
#include "cholesky/mkl_helpers.hpp"
#include "cholesky/solver_api.hpp"
#include "cholesky/solver_names.hpp"

namespace cholesky {


template <typename T>
class SerialMklCholeskySolver : public ICholeskySolver<T> {
public:
    explicit SerialMklCholeskySolver(const AppConfig& config)
        : config_(config) {}

    
    DecompositionReport<T> decompose(const Matrix<T>& input,
                                     const CholeskyRequest& request,
                                     const Matrix<T>* expected_factor = nullptr) const override {
        auto total_start = std::chrono::steady_clock::now();
        long double tolerance = config_.validation_tolerance > 0.0L
                                    ? config_.validation_tolerance
                                    : default_validation_tolerance<T>();
        DecompositionReport<T> report;
        report.backend_name = solver_backend_name(SolverBackend::SerialMkl);
        report.input_validation = validate_input_matrix(input, tolerance);
        report.metrics.validation_ms = report.input_validation.elapsed_ms;
        if (!report.input_validation.success) {
            report.error = report.input_validation.summary;
            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - total_start)
                                          .count();
            return report;
        }

        if constexpr (!std::is_same_v<T, double>) {
            report.error = "serial_mkl currently supports numeric_type=double only.";
            report.factor_validation.summary = "Factorization was not executed.";
            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - total_start)
                                          .count();
            return report;
        } else {
#if CHOLESKY_ENABLE_MKL
            
            Matrix<double> factor = cast_matrix<double>(input);
            configure_mkl_for_serial_backend();

            auto factor_start = std::chrono::steady_clock::now();
            
            int info = LAPACKE_dpotrf(
                lapack_matrix_layout(factor.layout()),
                lapack_uplo(request.triangle),
                static_cast<int>(factor.size()),
                factor.raw_data(),
                static_cast<int>(factor.size()));
            report.metrics.compute_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - factor_start)
                                            .count();

            if (info != 0) {
                report.error = info < 0
                                   ? "MKL dpotrf failed due to invalid argument index " + std::to_string(-info) + "."
                                   : "MKL dpotrf failed: matrix is not positive definite at leading minor " +
                                         std::to_string(info) + ".";
                report.factor_validation.summary = "Factorization was not executed.";
                report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - total_start)
                                              .count();
                return report;
            }

            
            report.factor = factor;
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
#else
            report.error =
                "serial_mkl backend is unavailable because this build was compiled without MKL support.";
            report.factor_validation.summary = "Factorization was not executed.";
            report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                          std::chrono::steady_clock::now() - total_start)
                                          .count();
            return report;
#endif
        }
    }

private:
    const AppConfig& config_;
};

extern template class SerialMklCholeskySolver<int>;
extern template class SerialMklCholeskySolver<float>;
extern template class SerialMklCholeskySolver<double>;
extern template class SerialMklCholeskySolver<long double>;

}  
