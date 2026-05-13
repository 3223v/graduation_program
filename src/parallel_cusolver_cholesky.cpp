#include "cholesky/parallel_cusolver_cholesky.hpp"

#include <chrono>
#include <type_traits>

#include "cholesky/cuda_common.hpp"
#include "cholesky/solver_names.hpp"

namespace cholesky {


template <typename T>
ParallelCusolverCholeskySolver<T>::ParallelCusolverCholeskySolver(const AppConfig& config)
    : config_(config) {}


template <typename T>
DecompositionReport<T> ParallelCusolverCholeskySolver<T>::decompose(
    const Matrix<T>& input,
    const CholeskyRequest& request,
    const Matrix<T>* expected_factor) const {
    auto total_start = std::chrono::steady_clock::now();
    long double tolerance = config_.validation_tolerance > 0.0L
                                ? config_.validation_tolerance
                                : default_validation_tolerance<T>();
    DecompositionReport<T> report;
    report.backend_name = solver_backend_name(SolverBackend::ParallelCusolver);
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
        report.error = "parallel_cusolver currently supports triangle=lower only.";
        report.factor_validation.summary = "Factorization was not executed.";
        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - total_start)
                                      .count();
        return report;
    }

    if constexpr (!std::is_same_v<T, float> && !std::is_same_v<T, double>) {
        report.error = "parallel_cusolver currently supports numeric_type=float or double only.";
        report.factor_validation.summary = "Factorization was not executed.";
        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - total_start)
                                      .count();
        return report;
    } else {
#if CHOLESKY_ENABLE_CUSOLVER
        using DeviceType = T;

        Matrix<DeviceType> host_factor = cast_matrix<DeviceType>(input);
        auto preprocess_start = std::chrono::steady_clock::now();
        if (host_factor.layout() != StorageLayout::ColumnMajor) {
            host_factor = host_factor.clone_as(StorageLayout::ColumnMajor);
        }
        report.metrics.preprocess_ms = std::chrono::duration<double, std::milli>(
                                           std::chrono::steady_clock::now() - preprocess_start)
                                           .count();

        cusolverDnHandle_t handle = nullptr;
        DeviceType* device_matrix = nullptr;
        DeviceType* workspace = nullptr;
        int* device_info = nullptr;
        int lwork = 0;
        cudaEvent_t compute_start = nullptr;
        cudaEvent_t compute_stop = nullptr;

        auto cleanup = [&]() {
            if (compute_start != nullptr) {
                cudaEventDestroy(compute_start);
            }
            if (compute_stop != nullptr) {
                cudaEventDestroy(compute_stop);
            }
            if (workspace != nullptr) {
                cudaFree(workspace);
            }
            if (device_info != nullptr) {
                cudaFree(device_info);
            }
            if (device_matrix != nullptr) {
                cudaFree(device_matrix);
            }
            if (handle != nullptr) {
                cusolverDnDestroy(handle);
            }
        };

        try {
            throw_if_cusolver_error(cusolverDnCreate(&handle), "cusolverDnCreate");
            throw_if_cuda_error(cudaMalloc(reinterpret_cast<void**>(&device_matrix),
                                           host_factor.data().size() * sizeof(DeviceType)),
                                "cudaMalloc(device_matrix)");
            throw_if_cuda_error(cudaMalloc(reinterpret_cast<void**>(&device_info), sizeof(int)),
                                "cudaMalloc(device_info)");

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

            if constexpr (std::is_same_v<DeviceType, float>) {
                throw_if_cusolver_error(
                    cusolverDnSpotrf_bufferSize(handle,
                                                CUBLAS_FILL_MODE_LOWER,
                                                static_cast<int>(host_factor.size()),
                                                device_matrix,
                                                static_cast<int>(host_factor.size()),
                                                &lwork),
                    "cusolverDnSpotrf_bufferSize");
            } else {
                throw_if_cusolver_error(
                    cusolverDnDpotrf_bufferSize(handle,
                                                CUBLAS_FILL_MODE_LOWER,
                                                static_cast<int>(host_factor.size()),
                                                device_matrix,
                                                static_cast<int>(host_factor.size()),
                                                &lwork),
                    "cusolverDnDpotrf_bufferSize");
            }

            throw_if_cuda_error(cudaMalloc(reinterpret_cast<void**>(&workspace), lwork * sizeof(DeviceType)),
                                "cudaMalloc(workspace)");
            throw_if_cuda_error(cudaEventCreate(&compute_start), "cudaEventCreate(start)");
            throw_if_cuda_error(cudaEventCreate(&compute_stop), "cudaEventCreate(stop)");

            throw_if_cuda_error(cudaEventRecord(compute_start), "cudaEventRecord(start)");
            if constexpr (std::is_same_v<DeviceType, float>) {
                throw_if_cusolver_error(
                    cusolverDnSpotrf(handle,
                                     CUBLAS_FILL_MODE_LOWER,
                                     static_cast<int>(host_factor.size()),
                                     device_matrix,
                                     static_cast<int>(host_factor.size()),
                                     workspace,
                                     lwork,
                                     device_info),
                    "cusolverDnSpotrf");
            } else {
                throw_if_cusolver_error(
                    cusolverDnDpotrf(handle,
                                     CUBLAS_FILL_MODE_LOWER,
                                     static_cast<int>(host_factor.size()),
                                     device_matrix,
                                     static_cast<int>(host_factor.size()),
                                     workspace,
                                     lwork,
                                     device_info),
                    "cusolverDnDpotrf");
            }
            throw_if_cuda_error(cudaEventRecord(compute_stop), "cudaEventRecord(stop)");
            throw_if_cuda_error(cudaEventSynchronize(compute_stop), "cudaEventSynchronize(stop)");

            float compute_ms = 0.0F;
            throw_if_cuda_error(cudaEventElapsedTime(&compute_ms, compute_start, compute_stop),
                                "cudaEventElapsedTime");
            report.metrics.compute_ms = static_cast<double>(compute_ms);
            report.metrics.kernel_ms = report.metrics.compute_ms;

            int info = 0;
            throw_if_cuda_error(cudaMemcpy(&info, device_info, sizeof(int), cudaMemcpyDeviceToHost),
                                "cudaMemcpy(device_info)");
            if (info != 0) {
                report.error = info < 0
                                   ? "cuSOLVER potrf failed due to invalid argument index " +
                                         std::to_string(-info) + "."
                                   : "cuSOLVER potrf failed: matrix is not positive definite at leading minor " +
                                         std::to_string(info) + ".";
                report.factor_validation.summary = "Factorization was not executed.";
                report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - total_start)
                                              .count();
                cleanup();
                return report;
            }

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
            "parallel_cusolver backend is unavailable because this build was compiled without cuSOLVER support.";
        report.factor_validation.summary = "Factorization was not executed.";
        report.metrics.total_ms = std::chrono::duration<double, std::milli>(
                                      std::chrono::steady_clock::now() - total_start)
                                      .count();
        return report;
#endif
    }
}

template class ParallelCusolverCholeskySolver<int>;
template class ParallelCusolverCholeskySolver<float>;
template class ParallelCusolverCholeskySolver<double>;
template class ParallelCusolverCholeskySolver<long double>;

}  
