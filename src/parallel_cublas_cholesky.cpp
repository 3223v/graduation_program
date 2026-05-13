#include "cholesky/parallel_cublas_cholesky.hpp"

#include <chrono>
#include <cmath>
#include <type_traits>
#include <vector>

#include "cholesky/blocking_policy.hpp"
#include "cholesky/cuda_common.hpp"
#include "cholesky/solver_names.hpp"

namespace cholesky {

namespace {

template <typename T>
T& host_col_major(std::vector<T>& block, int lda, int row, int col) {
    return block[static_cast<std::size_t>(col) * lda + row];
}

template <typename T>
int host_potrf_lower(std::vector<T>& block, int n, long double tolerance) {
    for (int j = 0; j < n; ++j) {
        long double diagonal = static_cast<long double>(host_col_major(block, n, j, j));
        for (int k = 0; k < j; ++k) {
            long double value = static_cast<long double>(host_col_major(block, n, j, k));
            diagonal -= value * value;
        }
        if (!(diagonal > tolerance)) {
            return j + 1;
        }
        host_col_major(block, n, j, j) = static_cast<T>(std::sqrt(diagonal));

        for (int i = j + 1; i < n; ++i) {
            long double sum = static_cast<long double>(host_col_major(block, n, i, j));
            for (int k = 0; k < j; ++k) {
                sum -= static_cast<long double>(host_col_major(block, n, i, k)) *
                       static_cast<long double>(host_col_major(block, n, j, k));
            }
            long double pivot = static_cast<long double>(host_col_major(block, n, j, j));
            if (std::fabs(pivot) <= tolerance) {
                return j + 1;
            }
            host_col_major(block, n, i, j) = static_cast<T>(sum / pivot);
        }
    }
    return 0;
}

template <typename T>
cublasStatus_t call_cublas_trsm(cublasHandle_t handle,
                                int m,
                                int n,
                                const T* alpha,
                                const T* A,
                                int lda,
                                T* B,
                                int ldb);

template <>
cublasStatus_t call_cublas_trsm<float>(cublasHandle_t handle,
                                       int m,
                                       int n,
                                       const float* alpha,
                                       const float* A,
                                       int lda,
                                       float* B,
                                       int ldb) {
    return cublasStrsm(handle,
                       CUBLAS_SIDE_RIGHT,
                       CUBLAS_FILL_MODE_LOWER,
                       CUBLAS_OP_T,
                       CUBLAS_DIAG_NON_UNIT,
                       m,
                       n,
                       alpha,
                       A,
                       lda,
                       B,
                       ldb);
}

template <>
cublasStatus_t call_cublas_trsm<double>(cublasHandle_t handle,
                                        int m,
                                        int n,
                                        const double* alpha,
                                        const double* A,
                                        int lda,
                                        double* B,
                                        int ldb) {
    return cublasDtrsm(handle,
                       CUBLAS_SIDE_RIGHT,
                       CUBLAS_FILL_MODE_LOWER,
                       CUBLAS_OP_T,
                       CUBLAS_DIAG_NON_UNIT,
                       m,
                       n,
                       alpha,
                       A,
                       lda,
                       B,
                       ldb);
}

template <typename T>
cublasStatus_t call_cublas_syrk(cublasHandle_t handle,
                                int n,
                                int k,
                                const T* alpha,
                                const T* A,
                                int lda,
                                const T* beta,
                                T* C,
                                int ldc);

template <>
cublasStatus_t call_cublas_syrk<float>(cublasHandle_t handle,
                                       int n,
                                       int k,
                                       const float* alpha,
                                       const float* A,
                                       int lda,
                                       const float* beta,
                                       float* C,
                                       int ldc) {
    return cublasSsyrk(handle,
                       CUBLAS_FILL_MODE_LOWER,
                       CUBLAS_OP_N,
                       n,
                       k,
                       alpha,
                       A,
                       lda,
                       beta,
                       C,
                       ldc);
}

template <>
cublasStatus_t call_cublas_syrk<double>(cublasHandle_t handle,
                                        int n,
                                        int k,
                                        const double* alpha,
                                        const double* A,
                                        int lda,
                                        const double* beta,
                                        double* C,
                                        int ldc) {
    return cublasDsyrk(handle,
                       CUBLAS_FILL_MODE_LOWER,
                       CUBLAS_OP_N,
                       n,
                       k,
                       alpha,
                       A,
                       lda,
                       beta,
                       C,
                       ldc);
}

template <typename T>
void accumulate_event_ms(cudaEvent_t start,
                         cudaEvent_t stop,
                         double& total_ms) {
    float elapsed = 0.0F;
    throw_if_cuda_error(cudaEventElapsedTime(&elapsed, start, stop), "cudaEventElapsedTime");
    total_ms += static_cast<double>(elapsed);
}

}  


template <typename T>
ParallelCublasCholeskySolver<T>::ParallelCublasCholeskySolver(const AppConfig& config)
    : config_(config) {}


template <typename T>
DecompositionReport<T> ParallelCublasCholeskySolver<T>::decompose(
    const Matrix<T>& input,
    const CholeskyRequest& request,
    const Matrix<T>* expected_factor) const {
    auto total_start = std::chrono::steady_clock::now();
    long double tolerance = config_.validation_tolerance > 0.0L
                                ? config_.validation_tolerance
                                : default_validation_tolerance<T>();
    DecompositionReport<T> report;
    report.backend_name = solver_backend_name(SolverBackend::ParallelCublas);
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
        report.error = "parallel_cublas currently supports triangle=lower only.";
        report.factor_validation.summary = "Factorization was not executed.";
        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - total_start)
                                      .count();
        return report;
    }

    if constexpr (!std::is_same_v<T, float> && !std::is_same_v<T, double>) {
        report.error = "parallel_cublas currently supports numeric_type=float or double only.";
        report.factor_validation.summary = "Factorization was not executed.";
        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - total_start)
                                      .count();
        return report;
    } else {
#if CHOLESKY_ENABLE_CUBLAS
        using DeviceType = T;

        Matrix<DeviceType> host_factor = cast_matrix<DeviceType>(input);
        auto preprocess_start = std::chrono::steady_clock::now();
        if (host_factor.layout() != StorageLayout::ColumnMajor) {
            host_factor = host_factor.clone_as(StorageLayout::ColumnMajor);
        }
        report.metrics.preprocess_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - preprocess_start)
                                           .count();

        cublasHandle_t handle = nullptr;
        DeviceType* device_matrix = nullptr;
        cudaEvent_t kernel_start = nullptr;
        cudaEvent_t kernel_stop = nullptr;

        auto cleanup = [&]() {
            if (kernel_start != nullptr) {
                cudaEventDestroy(kernel_start);
            }
            if (kernel_stop != nullptr) {
                cudaEventDestroy(kernel_stop);
            }
            if (device_matrix != nullptr) {
                cudaFree(device_matrix);
            }
            if (handle != nullptr) {
                cublasDestroy(handle);
            }
        };

        try {
            throw_if_cublas_error(cublasCreate(&handle), "cublasCreate");
            throw_if_cuda_error(cudaMalloc(reinterpret_cast<void**>(&device_matrix),
                                           host_factor.data().size() * sizeof(DeviceType)),
                                "cudaMalloc(device_matrix)");
            throw_if_cuda_error(cudaEventCreate(&kernel_start), "cudaEventCreate(start)");
            throw_if_cuda_error(cudaEventCreate(&kernel_stop), "cudaEventCreate(stop)");

            auto h2d_start = std::chrono::steady_clock::now();
            throw_if_cuda_error(
                cudaMemcpy(device_matrix,
                           host_factor.raw_data(),
                           host_factor.data().size() * sizeof(DeviceType),
                           cudaMemcpyHostToDevice),
                "cudaMemcpy(H2D)");
            throw_if_cuda_error(cudaDeviceSynchronize(), "cudaDeviceSynchronize(H2D)");
            report.metrics.host_to_device_ms = std::chrono::duration<double, std::milli>(
                                                   std::chrono::steady_clock::now() - h2d_start)
                                                   .count();

            int n = static_cast<int>(host_factor.size());
            int block_size = effective_block_size(request.block_size, host_factor.size());
            auto compute_start = std::chrono::steady_clock::now();
            double kernel_ms_sum = 0.0;

            for (int k = 0; k < n; k += block_size) {
                int bk = std::min(block_size, n - k);
                std::vector<DeviceType> diagonal_block(static_cast<std::size_t>(bk) * bk);

                throw_if_cuda_error(
                    cudaMemcpy2D(diagonal_block.data(),
                                 static_cast<std::size_t>(bk) * sizeof(DeviceType),
                                 device_matrix + k + static_cast<std::size_t>(k) * n,
                                 static_cast<std::size_t>(n) * sizeof(DeviceType),
                                 static_cast<std::size_t>(bk) * sizeof(DeviceType),
                                 bk,
                                 cudaMemcpyDeviceToHost),
                    "cudaMemcpy2D(diagonal D2H)");

                int info = host_potrf_lower(diagonal_block, bk, tolerance);
                if (info != 0) {
                    report.error =
                        "parallel_cublas host block factorization failed at block-local pivot " +
                        std::to_string(info) + ".";
                    report.factor_validation.summary = "Factorization was not executed.";
                    report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                                  std::chrono::steady_clock::now() - total_start)
                                                  .count();
                    cleanup();
                    return report;
                }

                throw_if_cuda_error(
                    cudaMemcpy2D(device_matrix + k + static_cast<std::size_t>(k) * n,
                                 static_cast<std::size_t>(n) * sizeof(DeviceType),
                                 diagonal_block.data(),
                                 static_cast<std::size_t>(bk) * sizeof(DeviceType),
                                 static_cast<std::size_t>(bk) * sizeof(DeviceType),
                                 bk,
                                 cudaMemcpyHostToDevice),
                    "cudaMemcpy2D(diagonal H2D)");

                int remaining = n - (k + bk);
                if (remaining <= 0) {
                    continue;
                }

                DeviceType* block_ptr = device_matrix + k + static_cast<std::size_t>(k) * n;
                DeviceType* panel_ptr = device_matrix + (k + bk) + static_cast<std::size_t>(k) * n;
                DeviceType* trailing_ptr =
                    device_matrix + (k + bk) + static_cast<std::size_t>(k + bk) * n;

                const DeviceType alpha_trsm = static_cast<DeviceType>(1);
                throw_if_cuda_error(cudaEventRecord(kernel_start), "cudaEventRecord(trsm_start)");
                throw_if_cublas_error(
                    call_cublas_trsm<DeviceType>(handle,
                                                 remaining,
                                                 bk,
                                                 &alpha_trsm,
                                                 block_ptr,
                                                 n,
                                                 panel_ptr,
                                                 n),
                    "cublasTrsm");
                throw_if_cuda_error(cudaEventRecord(kernel_stop), "cudaEventRecord(trsm_stop)");
                throw_if_cuda_error(cudaEventSynchronize(kernel_stop), "cudaEventSynchronize(trsm_stop)");
                accumulate_event_ms<DeviceType>(kernel_start, kernel_stop, kernel_ms_sum);

                const DeviceType alpha_syrk = static_cast<DeviceType>(-1);
                const DeviceType beta_syrk = static_cast<DeviceType>(1);
                throw_if_cuda_error(cudaEventRecord(kernel_start), "cudaEventRecord(syrk_start)");
                throw_if_cublas_error(
                    call_cublas_syrk<DeviceType>(handle,
                                                 remaining,
                                                 bk,
                                                 &alpha_syrk,
                                                 panel_ptr,
                                                 n,
                                                 &beta_syrk,
                                                 trailing_ptr,
                                                 n),
                    "cublasSyrk");
                throw_if_cuda_error(cudaEventRecord(kernel_stop), "cudaEventRecord(syrk_stop)");
                throw_if_cuda_error(cudaEventSynchronize(kernel_stop), "cudaEventSynchronize(syrk_stop)");
                accumulate_event_ms<DeviceType>(kernel_start, kernel_stop, kernel_ms_sum);
            }

            throw_if_cuda_error(cudaDeviceSynchronize(), "cudaDeviceSynchronize(compute)");
            report.metrics.compute_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - compute_start)
                                            .count();
            report.metrics.kernel_ms = kernel_ms_sum;

            auto d2h_start = std::chrono::steady_clock::now();
            throw_if_cuda_error(
                cudaMemcpy(host_factor.raw_data(),
                           device_matrix,
                           host_factor.data().size() * sizeof(DeviceType),
                           cudaMemcpyDeviceToHost),
                "cudaMemcpy(D2H)");
            throw_if_cuda_error(cudaDeviceSynchronize(), "cudaDeviceSynchronize(D2H)");
            report.metrics.device_to_host_ms = std::chrono::duration<double, std::milli>(
                                                   std::chrono::steady_clock::now() - d2h_start)
                                                   .count();
        } catch (...) {
            cleanup();
            throw;
        }

        cleanup();

        auto typed_factor = cast_matrix<T>(host_factor);
        report.factor = typed_factor.clone_as(input.layout());
        zero_upper_triangle(report.factor);
        report.factor_validation =
            validate_factorization(input, report.factor, tolerance, expected_factor, request.triangle);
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
            "parallel_cublas backend is unavailable because this build was compiled without cuBLAS support.";
        report.factor_validation.summary = "Factorization was not executed.";
        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - total_start)
                                      .count();
        return report;
#endif
    }
}

template class ParallelCublasCholeskySolver<int>;
template class ParallelCublasCholeskySolver<float>;
template class ParallelCublasCholeskySolver<double>;
template class ParallelCublasCholeskySolver<long double>;

}  
