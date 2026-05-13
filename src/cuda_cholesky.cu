#include "cholesky/cuda_cholesky.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <functional>
#include <sstream>
#include <vector>

#include <cuda_runtime.h>

#include "cholesky/blocking_policy.hpp"
#include "cholesky/cuda_common.hpp"
#include "cholesky/types.hpp"

namespace cholesky::cuda_impl {

namespace {


template <typename T>
__global__ void diagonal_kernel(T* matrix, int size, int k, int* status) {
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        T pivot = matrix[k * size + k];
        if (!(pivot > static_cast<T>(0)) || !isfinite(static_cast<double>(pivot))) {
            *status = -1;
            return;
        }
        matrix[k * size + k] = static_cast<T>(sqrt(static_cast<double>(pivot)));
    }
}


template <typename T>
__global__ void scale_column_kernel(T* matrix, int size, int k) {
    int row = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    if (row < size) {
        matrix[row * size + k] /= matrix[k * size + k];
    }
}


template <typename T>
__global__ void update_trailing_kernel(T* matrix, int size, int k) {
    int col = k + 1 + blockIdx.x * blockDim.x + threadIdx.x;
    int row = k + 1 + blockIdx.y * blockDim.y + threadIdx.y;
    if (row < size && col < size && col <= row) {
        matrix[row * size + col] -= matrix[row * size + k] * matrix[col * size + k];
    }
}

enum class PanelSolveHint {
    Standard,
    Recursive,
};

#if CHOLESKY_ENABLE_CUBLAS
inline bool should_use_device_panel_solve(int panel_width,
                                          int trailing_size,
                                          PanelSolveHint hint,
                                          int matrix_size,
                                          int strategy_block_size) {
    if (panel_width <= 0 || trailing_size <= 0) {
        return false;
    }

    int work = panel_width * trailing_size;
    int min_dim = std::min(panel_width, trailing_size);
    int max_dim = std::max(panel_width, trailing_size);
    bool fairly_balanced = min_dim * 3 >= max_dim * 2;

    if (hint == PanelSolveHint::Recursive) {
        int min_panel = std::max(16, strategy_block_size / 2);
        int min_trailing = matrix_size >= 512 ? std::max(48, strategy_block_size) : std::max(24, strategy_block_size);
        int threshold = matrix_size >= 512 ? 1536 : matrix_size >= 256 ? 1024 : 768;
        return panel_width >= min_panel &&
               trailing_size >= min_trailing &&
               (work >= threshold || (fairly_balanced && work >= threshold / 2));
    }

    int min_panel = std::max(16, strategy_block_size / 2);
    int min_trailing = matrix_size >= 512 ? std::max(64, strategy_block_size * 2)
                                          : std::max(32, strategy_block_size * 2);
    int threshold = matrix_size >= 512 ? 3072 : matrix_size >= 256 ? 2048 : 1536;
    return panel_width >= min_panel &&
           trailing_size >= min_trailing &&
           work >= threshold;
}

inline bool should_use_device_rank_update(int panel_width,
                                          int trailing_size,
                                          PanelSolveHint hint,
                                          int matrix_size,
                                          int strategy_block_size) {
    if (panel_width <= 0 || trailing_size <= 0) {
        return false;
    }

    int work = panel_width * trailing_size;
    int min_dim = std::min(panel_width, trailing_size);
    int max_dim = std::max(panel_width, trailing_size);
    bool fairly_balanced = min_dim * 3 >= max_dim * 2;

    if (hint == PanelSolveHint::Recursive) {
        int min_panel = std::max(16, strategy_block_size / 2);
        int min_trailing = matrix_size >= 512 ? std::max(48, strategy_block_size)
                                              : std::max(24, strategy_block_size);
        int threshold = matrix_size >= 512 ? 2048 : matrix_size >= 256 ? 1536 : 1024;
        return panel_width >= min_panel &&
               trailing_size >= min_trailing &&
               (work >= threshold || (fairly_balanced && work >= threshold / 2));
    }

    int min_panel = std::max(16, strategy_block_size / 2);
    int min_trailing = matrix_size >= 512 ? std::max(64, strategy_block_size * 2)
                                          : std::max(32, strategy_block_size * 2);
    int threshold = matrix_size >= 512 ? 3072 : matrix_size >= 256 ? 2048 : 1536;
    return panel_width >= min_panel &&
           trailing_size >= min_trailing &&
           work >= threshold;
}

inline bool should_offload_recursive_subproblem(int span, int matrix_size, int cutoff) {
    if (matrix_size < 256) {
        return false;
    }
    return span >= std::max(256, cutoff * 4);
}

template <typename T>
cublasStatus_t call_cublas_panel_trsm(cublasHandle_t handle,
                                      int panel_width,
                                      int trailing_size,
                                      const T* alpha,
                                      const T* block,
                                      int ldb_block,
                                      T* panel,
                                      int ldb_panel);

template <>
cublasStatus_t call_cublas_panel_trsm<float>(cublasHandle_t handle,
                                             int panel_width,
                                             int trailing_size,
                                             const float* alpha,
                                             const float* block,
                                             int ldb_block,
                                             float* panel,
                                             int ldb_panel) {
    return cublasStrsm(handle,
                       CUBLAS_SIDE_LEFT,
                       CUBLAS_FILL_MODE_UPPER,
                       CUBLAS_OP_T,
                       CUBLAS_DIAG_NON_UNIT,
                       panel_width,
                       trailing_size,
                       alpha,
                       block,
                       ldb_block,
                       panel,
                       ldb_panel);
}

template <>
cublasStatus_t call_cublas_panel_trsm<double>(cublasHandle_t handle,
                                              int panel_width,
                                              int trailing_size,
                                              const double* alpha,
                                              const double* block,
                                              int ldb_block,
                                              double* panel,
                                              int ldb_panel) {
    return cublasDtrsm(handle,
                       CUBLAS_SIDE_LEFT,
                       CUBLAS_FILL_MODE_UPPER,
                       CUBLAS_OP_T,
                       CUBLAS_DIAG_NON_UNIT,
                       panel_width,
                       trailing_size,
                       alpha,
                       block,
                       ldb_block,
                       panel,
                       ldb_panel);
}

template <typename T>
cublasStatus_t call_cublas_rank_update_syrk(cublasHandle_t handle,
                                            int trailing_size,
                                            int panel_width,
                                            const T* alpha,
                                            const T* panel,
                                            int lda_panel,
                                            const T* beta,
                                            T* trailing,
                                            int lda_trailing);

template <>
cublasStatus_t call_cublas_rank_update_syrk<float>(cublasHandle_t handle,
                                                   int trailing_size,
                                                   int panel_width,
                                                   const float* alpha,
                                                   const float* panel,
                                                   int lda_panel,
                                                   const float* beta,
                                                   float* trailing,
                                                   int lda_trailing) {
    return cublasSsyrk(handle,
                       CUBLAS_FILL_MODE_UPPER,
                       CUBLAS_OP_T,
                       trailing_size,
                       panel_width,
                       alpha,
                       panel,
                       lda_panel,
                       beta,
                       trailing,
                       lda_trailing);
}

template <>
cublasStatus_t call_cublas_rank_update_syrk<double>(cublasHandle_t handle,
                                                    int trailing_size,
                                                    int panel_width,
                                                    const double* alpha,
                                                    const double* panel,
                                                    int lda_panel,
                                                    const double* beta,
                                                    double* trailing,
                                                    int lda_trailing) {
    return cublasDsyrk(handle,
                       CUBLAS_FILL_MODE_UPPER,
                       CUBLAS_OP_T,
                       trailing_size,
                       panel_width,
                       alpha,
                       panel,
                       lda_panel,
                       beta,
                       trailing,
                       lda_trailing);
}
#endif

template <typename T>
bool cuda_ok(cudaError_t code, CudaFactorizationStats& stats, const char* context) {
    if (code == cudaSuccess) {
        return true;
    }
    stats.error = std::string(context) + ": " + cudaGetErrorString(code);
    return false;
}


template <typename T>
CudaFactorizationStats factorize_impl(std::vector<T>& matrix, std::size_t size) {
    CudaFactorizationStats stats;
    auto wall_start = std::chrono::steady_clock::now();

    T* device_matrix = nullptr;
    int* device_status = nullptr;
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
        if (device_status != nullptr) {
            cudaFree(device_status);
        }
    };

    
    std::size_t bytes = matrix.size() * sizeof(T);
    if (!cuda_ok<T>(cudaMalloc(reinterpret_cast<void**>(&device_matrix), bytes), stats,
                    "cudaMalloc(matrix)")) {
        cleanup();
        return stats;
    }
    if (!cuda_ok<T>(cudaMalloc(reinterpret_cast<void**>(&device_status), sizeof(int)), stats,
                    "cudaMalloc(status)")) {
        cleanup();
        return stats;
    }
    if (!cuda_ok<T>(cudaMemcpy(device_matrix, matrix.data(), bytes, cudaMemcpyHostToDevice), stats,
                    "cudaMemcpy(H2D)")) {
        cleanup();
        return stats;
    }
    if (!cuda_ok<T>(cudaMemset(device_status, 0, sizeof(int)), stats, "cudaMemset(status)")) {
        cleanup();
        return stats;
    }
    if (!cuda_ok<T>(cudaEventCreate(&kernel_start), stats, "cudaEventCreate(start)")) {
        cleanup();
        return stats;
    }
    if (!cuda_ok<T>(cudaEventCreate(&kernel_stop), stats, "cudaEventCreate(stop)")) {
        cleanup();
        return stats;
    }

    if (!cuda_ok<T>(cudaEventRecord(kernel_start), stats, "cudaEventRecord(start)")) {
        cleanup();
        return stats;
    }

    
    int n = static_cast<int>(size);
    constexpr int block_size = 16;
    for (int k = 0; k < n; ++k) {
        
        diagonal_kernel<<<1, 1>>>(device_matrix, n, k, device_status);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "diagonal_kernel")) {
            cleanup();
            return stats;
        }

        int host_status = 0;
        if (!cuda_ok<T>(cudaMemcpy(&host_status, device_status, sizeof(int), cudaMemcpyDeviceToHost), stats,
                        "cudaMemcpy(status)")) {
            cleanup();
            return stats;
        }
        if (host_status != 0) {
            stats.error = "CUDA Cholesky failed: non-positive pivot encountered on device.";
            cleanup();
            return stats;
        }

        int remaining = n - k - 1;
        if (remaining <= 0) {
            continue;
        }

        
        int blocks_1d = (remaining + 255) / 256;
        scale_column_kernel<<<blocks_1d, 256>>>(device_matrix, n, k);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "scale_column_kernel")) {
            cleanup();
            return stats;
        }

        dim3 block(block_size, block_size);
        dim3 grid((remaining + block.x - 1) / block.x, (remaining + block.y - 1) / block.y);
        update_trailing_kernel<<<grid, block>>>(device_matrix, n, k);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "update_trailing_kernel")) {
            cleanup();
            return stats;
        }
    }

    if (!cuda_ok<T>(cudaEventRecord(kernel_stop), stats, "cudaEventRecord(stop)")) {
        cleanup();
        return stats;
    }
    if (!cuda_ok<T>(cudaEventSynchronize(kernel_stop), stats, "cudaEventSynchronize(stop)")) {
        cleanup();
        return stats;
    }
    if (!cuda_ok<T>(cudaMemcpy(matrix.data(), device_matrix, bytes, cudaMemcpyDeviceToHost), stats,
                    "cudaMemcpy(D2H)")) {
        cleanup();
        return stats;
    }

    float kernel_ms = 0.0F;
    if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms, kernel_start, kernel_stop), stats, "cudaEventElapsedTime")) {
        cleanup();
        return stats;
    }

    stats.success = true;
    stats.kernel_ms = static_cast<double>(kernel_ms);
    stats.total_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_start)
                         .count();
    cleanup();
    return stats;
}

template <typename T>
struct RankUpdateWorkspace {
    std::vector<T> host_local;
    std::vector<T> host_column;
    T* device_local = nullptr;
    T* device_panel = nullptr;
    int* device_status = nullptr;
    cudaEvent_t kernel_start = nullptr;
    cudaEvent_t kernel_stop = nullptr;
    int local_size = 0;
    bool cached_panel_valid = false;
    int cached_pivot_begin = 0;
    int cached_pivot_end = 0;
    int cached_trailing_begin = 0;
    int cached_subproblem_end = 0;
    int local_factor_calls = 0;
    int panel_device_calls = 0;
    int panel_host_calls = 0;
    int rank_device_calls = 0;
    int rank_kernel_calls = 0;
    int panel_cache_hits = 0;
    int recursive_leaf_device_reuse_calls = 0;
    int recursive_leaf_inplace_calls = 0;
    int recursive_device_subproblem_calls = 0;
    int recursive_host_offload_calls = 0;
    int recursive_max_device_span = 0;
#if CHOLESKY_ENABLE_CUBLAS
    cublasHandle_t cublas_handle = nullptr;
#endif
};


template <typename T>
bool init_rank_update_workspace(RankUpdateWorkspace<T>& workspace,
                                int max_trailing_size,
                                CudaFactorizationStats& stats) {
    workspace.local_size = std::max(2, max_trailing_size + 1);
    std::size_t matrix_elements = static_cast<std::size_t>(workspace.local_size) * workspace.local_size;
    workspace.host_local.resize(matrix_elements);
    workspace.host_column.resize(workspace.local_size);
    if (!cuda_ok<T>(cudaMalloc(reinterpret_cast<void**>(&workspace.device_local), matrix_elements * sizeof(T)),
                    stats,
                    "cudaMalloc(local_rank_update)")) {
        return false;
    }
    if (!cuda_ok<T>(cudaMalloc(reinterpret_cast<void**>(&workspace.device_panel), matrix_elements * sizeof(T)),
                    stats,
                    "cudaMalloc(local_panel_workspace)")) {
        destroy_rank_update_workspace(workspace);
        return false;
    }
    if (!cuda_ok<T>(cudaMalloc(reinterpret_cast<void**>(&workspace.device_status), sizeof(int)),
                    stats,
                    "cudaMalloc(local_factor_status)")) {
        destroy_rank_update_workspace(workspace);
        return false;
    }
    if (!cuda_ok<T>(cudaEventCreate(&workspace.kernel_start), stats, "cudaEventCreate(rank_update_start)")) {
        destroy_rank_update_workspace(workspace);
        return false;
    }
    if (!cuda_ok<T>(cudaEventCreate(&workspace.kernel_stop), stats, "cudaEventCreate(rank_update_stop)")) {
        destroy_rank_update_workspace(workspace);
        return false;
    }
#if CHOLESKY_ENABLE_CUBLAS
    if (cublasCreate(&workspace.cublas_handle) != CUBLAS_STATUS_SUCCESS) {
        stats.error = "cublasCreate(panel_solve_handle) failed.";
        destroy_rank_update_workspace(workspace);
        return false;
    }
#endif
    return true;
}


template <typename T>
void destroy_rank_update_workspace(RankUpdateWorkspace<T>& workspace) {
    if (workspace.kernel_start != nullptr) {
        cudaEventDestroy(workspace.kernel_start);
    }
    if (workspace.kernel_stop != nullptr) {
        cudaEventDestroy(workspace.kernel_stop);
    }
    if (workspace.device_local != nullptr) {
        cudaFree(workspace.device_local);
    }
    if (workspace.device_panel != nullptr) {
        cudaFree(workspace.device_panel);
    }
    if (workspace.device_status != nullptr) {
        cudaFree(workspace.device_status);
    }
#if CHOLESKY_ENABLE_CUBLAS
    if (workspace.cublas_handle != nullptr) {
        cublasDestroy(workspace.cublas_handle);
    }
#endif
    workspace.kernel_start = nullptr;
    workspace.kernel_stop = nullptr;
    workspace.device_local = nullptr;
    workspace.device_panel = nullptr;
    workspace.device_status = nullptr;
    workspace.local_size = 0;
    workspace.cached_panel_valid = false;
    workspace.cached_pivot_begin = 0;
    workspace.cached_pivot_end = 0;
    workspace.cached_trailing_begin = 0;
    workspace.cached_subproblem_end = 0;
    workspace.local_factor_calls = 0;
    workspace.panel_device_calls = 0;
    workspace.panel_host_calls = 0;
    workspace.rank_device_calls = 0;
    workspace.rank_kernel_calls = 0;
    workspace.panel_cache_hits = 0;
    workspace.recursive_leaf_device_reuse_calls = 0;
    workspace.recursive_leaf_inplace_calls = 0;
    workspace.recursive_device_subproblem_calls = 0;
    workspace.recursive_host_offload_calls = 0;
    workspace.recursive_max_device_span = 0;
#if CHOLESKY_ENABLE_CUBLAS
    workspace.cublas_handle = nullptr;
#endif
}

inline std::string describe_panel_policy(PanelSolveHint hint, int matrix_size, int strategy_block_size) {
    std::ostringstream oss;
    oss << (hint == PanelSolveHint::Recursive ? "recursive_adaptive" : "standard_adaptive")
        << ", matrix_size=" << matrix_size
        << ", strategy_block_size=" << strategy_block_size;
    return oss.str();
}

inline std::string describe_rank_policy(PanelSolveHint hint, int matrix_size, int strategy_block_size) {
    std::ostringstream oss;
    oss << (hint == PanelSolveHint::Recursive ? "recursive_adaptive" : "standard_adaptive")
        << ", matrix_size=" << matrix_size
        << ", strategy_block_size=" << strategy_block_size;
    return oss.str();
}

template <typename T>
StrategyDiagnostics build_strategy_diagnostics(const char* variant_name,
                                               std::size_t matrix_size,
                                               int requested_block_size,
                                               int effective_block_size,
                                               PanelSolveHint hint,
                                               const RankUpdateWorkspace<T>& workspace) {
    StrategyDiagnostics strategy;
    strategy.available = true;
    strategy.requested_block_size = requested_block_size > 0 ? requested_block_size : effective_block_size;
    strategy.effective_block_size = effective_block_size;
    strategy.auto_block_size = requested_block_size <= 0;
    strategy.panel_policy = describe_panel_policy(hint, static_cast<int>(matrix_size), effective_block_size);
    strategy.rank_update_policy = describe_rank_policy(hint, static_cast<int>(matrix_size), effective_block_size);
    strategy.local_factor_calls = workspace.local_factor_calls;
    strategy.panel_device_calls = workspace.panel_device_calls;
    strategy.panel_host_calls = workspace.panel_host_calls;
    strategy.rank_device_calls = workspace.rank_device_calls;
    strategy.rank_kernel_calls = workspace.rank_kernel_calls;
    strategy.panel_cache_hits = workspace.panel_cache_hits;
    strategy.recursive_leaf_device_reuse_calls = workspace.recursive_leaf_device_reuse_calls;
    strategy.recursive_leaf_inplace_calls = workspace.recursive_leaf_inplace_calls;
    strategy.recursive_device_subproblem_calls = workspace.recursive_device_subproblem_calls;
    strategy.recursive_host_offload_calls = workspace.recursive_host_offload_calls;
    strategy.recursive_max_device_span = workspace.recursive_max_device_span;
    (void)variant_name;
    return strategy;
}

template <typename T>
std::string build_strategy_summary(const char* variant_name,
                                   std::size_t matrix_size,
                                   int requested_block_size,
                                   int effective_block_size,
                                   PanelSolveHint hint,
                                    const RankUpdateWorkspace<T>& workspace) {
    auto strategy = build_strategy_diagnostics(
        variant_name, matrix_size, requested_block_size, effective_block_size, hint, workspace);
    std::ostringstream oss;
    oss << "variant=" << variant_name;
    oss << "\nrequested_block_size=" << (strategy.auto_block_size ? "auto" : std::to_string(strategy.requested_block_size));
    oss << "\neffective_block_size=" << strategy.effective_block_size;
    oss << "\nauto_block_size=" << (strategy.auto_block_size ? "true" : "false");
    oss << "\npanel_policy=" << strategy.panel_policy;
    oss << "\nrank_update_policy=" << strategy.rank_update_policy;
    oss << "\nlocal_factor_calls=" << strategy.local_factor_calls;
    oss << "\npanel_device_calls=" << strategy.panel_device_calls;
    oss << "\npanel_host_calls=" << strategy.panel_host_calls;
    oss << "\nrank_device_calls=" << strategy.rank_device_calls;
    oss << "\nrank_kernel_calls=" << strategy.rank_kernel_calls;
    oss << "\npanel_cache_hits=" << strategy.panel_cache_hits;
    oss << "\nrecursive_leaf_device_reuse_calls=" << strategy.recursive_leaf_device_reuse_calls;
    oss << "\nrecursive_leaf_inplace_calls=" << strategy.recursive_leaf_inplace_calls;
    oss << "\nrecursive_device_subproblem_calls=" << strategy.recursive_device_subproblem_calls;
    oss << "\nrecursive_host_offload_calls=" << strategy.recursive_host_offload_calls;
    oss << "\nrecursive_max_device_span=" << strategy.recursive_max_device_span;
    return oss.str();
}

template <typename T>
bool device_factorize_local_block_with_workspace(std::vector<T>& host_matrix,
                                                 int lda,
                                                 int start,
                                                 int span,
                                                 CudaFactorizationStats& stats,
                                                 double& kernel_ms_sum,
                                                 std::string& error,
                                                 RankUpdateWorkspace<T>& workspace) {
    if (span <= 0) {
        return true;
    }
    if (workspace.local_size < span || workspace.device_local == nullptr || workspace.device_status == nullptr ||
        workspace.kernel_start == nullptr || workspace.kernel_stop == nullptr) {
        stats.error = "Local factorization workspace is smaller than requested block size.";
        return false;
    }

    
    ++workspace.local_factor_calls;

    const T* host_block = host_matrix.data() + static_cast<std::size_t>(start) * lda + start;
    if (!cuda_ok<T>(cudaMemcpy2D(workspace.device_local,
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 host_block,
                                 static_cast<std::size_t>(lda) * sizeof(T),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span),
                                 cudaMemcpyHostToDevice),
                    stats,
                    "cudaMemcpy2D(local_factor H2D)")) {
        return false;
    }
    if (!cuda_ok<T>(cudaMemset(workspace.device_status, 0, sizeof(int)), stats, "cudaMemset(local_factor_status)")) {
        return false;
    }
    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_start), stats, "cudaEventRecord(local_factor_start)")) {
        return false;
    }

    constexpr int block_size = 16;
    for (int k = 0; k < span; ++k) {
        diagonal_kernel<<<1, 1>>>(workspace.device_local, span, k, workspace.device_status);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "diagonal_kernel(local_factor)")) {
            return false;
        }

        int host_status = 0;
        if (!cuda_ok<T>(cudaMemcpy(&host_status,
                                   workspace.device_status,
                                   sizeof(int),
                                   cudaMemcpyDeviceToHost),
                        stats,
                        "cudaMemcpy(local_factor_status D2H)")) {
            return false;
        }
        if (host_status != 0) {
            error = "GPU local block factorization failed: non-positive pivot encountered on device.";
            stats.error = error;
            return false;
        }

        int remaining = span - k - 1;
        if (remaining <= 0) {
            continue;
        }

        int blocks_1d = (remaining + 255) / 256;
        scale_column_kernel<<<blocks_1d, 256>>>(workspace.device_local, span, k);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "scale_column_kernel(local_factor)")) {
            return false;
        }

        dim3 block(block_size, block_size);
        dim3 grid((remaining + block.x - 1) / block.x, (remaining + block.y - 1) / block.y);
        update_trailing_kernel<<<grid, block>>>(workspace.device_local, span, k);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "update_trailing_kernel(local_factor)")) {
            return false;
        }
    }

    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_stop), stats, "cudaEventRecord(local_factor_stop)") ||
        !cuda_ok<T>(cudaEventSynchronize(workspace.kernel_stop), stats,
                    "cudaEventSynchronize(local_factor_stop)")) {
        return false;
    }
    float kernel_ms = 0.0F;
    if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms,
                                         workspace.kernel_start,
                                         workspace.kernel_stop),
                    stats,
                    "cudaEventElapsedTime(local_factor)")) {
        return false;
    }
    kernel_ms_sum += static_cast<double>(kernel_ms);

    if (!cuda_ok<T>(cudaMemcpy2D(workspace.host_local.data(),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 workspace.device_local,
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span),
                                 cudaMemcpyDeviceToHost),
                    stats,
                    "cudaMemcpy2D(local_factor D2H)")) {
        return false;
    }
    for (int row = 0; row < span; ++row) {
        for (int col = 0; col < span; ++col) {
            host_matrix[static_cast<std::size_t>(start + row) * lda + (start + col)] =
                (col <= row) ? workspace.host_local[static_cast<std::size_t>(row) * span + col]
                             : static_cast<T>(0);
        }
    }
    return true;
}

template <typename T>
bool device_factorize_leaf_from_device_trailing(std::vector<T>& host_matrix,
                                                int lda,
                                                int start,
                                                int span,
                                                int source_pitch,
                                                T* device_source,
                                                CudaFactorizationStats& stats,
                                                double& kernel_ms_sum,
                                                std::string& error,
                                                RankUpdateWorkspace<T>& workspace) {
    if (span <= 0) {
        return true;
    }
    if (workspace.local_size < span || workspace.device_local == nullptr || workspace.device_status == nullptr ||
        workspace.kernel_start == nullptr || workspace.kernel_stop == nullptr) {
        stats.error = "Recursive leaf device reuse workspace is smaller than requested block size.";
        return false;
    }

    T* destination_buffer = workspace.device_local;
    std::size_t workspace_elements = static_cast<std::size_t>(workspace.local_size) * workspace.local_size;
    T* workspace_end = workspace.device_local + workspace_elements;
    if (device_source >= workspace.device_local && device_source < workspace_end) {
        destination_buffer = workspace.device_panel;
    }

    if (!cuda_ok<T>(cudaMemcpy2D(destination_buffer,
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 device_source,
                                 static_cast<std::size_t>(source_pitch) * sizeof(T),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span),
                                 cudaMemcpyDeviceToDevice),
                    stats,
                    "cudaMemcpy2D(recursive_leaf D2D)")) {
        return false;
    }
    if (!cuda_ok<T>(cudaMemset(workspace.device_status, 0, sizeof(int)), stats,
                    "cudaMemset(recursive_leaf_status)")) {
        return false;
    }
    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_start), stats, "cudaEventRecord(recursive_leaf_start)")) {
        return false;
    }

    constexpr int block_size = 16;
    for (int k = 0; k < span; ++k) {
        diagonal_kernel<<<1, 1>>>(destination_buffer, span, k, workspace.device_status);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "diagonal_kernel(recursive_leaf)")) {
            return false;
        }

        int host_status = 0;
        if (!cuda_ok<T>(cudaMemcpy(&host_status,
                                   workspace.device_status,
                                   sizeof(int),
                                   cudaMemcpyDeviceToHost),
                        stats,
                        "cudaMemcpy(recursive_leaf_status D2H)")) {
            return false;
        }
        if (host_status != 0) {
            error = "Recursive custom Cholesky failed: non-positive pivot encountered in reused device leaf.";
            stats.error = error;
            return false;
        }

        int remaining = span - k - 1;
        if (remaining <= 0) {
            continue;
        }

        int blocks_1d = (remaining + 255) / 256;
        scale_column_kernel<<<blocks_1d, 256>>>(destination_buffer, span, k);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "scale_column_kernel(recursive_leaf)")) {
            return false;
        }

        dim3 block(block_size, block_size);
        dim3 grid((remaining + block.x - 1) / block.x, (remaining + block.y - 1) / block.y);
        update_trailing_kernel<<<grid, block>>>(destination_buffer, span, k);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "update_trailing_kernel(recursive_leaf)")) {
            return false;
        }
    }

    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_stop), stats, "cudaEventRecord(recursive_leaf_stop)") ||
        !cuda_ok<T>(cudaEventSynchronize(workspace.kernel_stop), stats,
                    "cudaEventSynchronize(recursive_leaf_stop)")) {
        return false;
    }
    float kernel_ms = 0.0F;
    if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms,
                                         workspace.kernel_start,
                                         workspace.kernel_stop),
                    stats,
                    "cudaEventElapsedTime(recursive_leaf)")) {
        return false;
    }
    kernel_ms_sum += static_cast<double>(kernel_ms);

    if (!cuda_ok<T>(cudaMemcpy2D(workspace.host_local.data(),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 destination_buffer,
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span),
                                 cudaMemcpyDeviceToHost),
                    stats,
                    "cudaMemcpy2D(recursive_leaf D2H)")) {
        return false;
    }
    if (destination_buffer != device_source) {
        if (!cuda_ok<T>(cudaMemcpy2D(device_source,
                                     static_cast<std::size_t>(source_pitch) * sizeof(T),
                                     destination_buffer,
                                     static_cast<std::size_t>(span) * sizeof(T),
                                     static_cast<std::size_t>(span) * sizeof(T),
                                     static_cast<std::size_t>(span),
                                     cudaMemcpyDeviceToDevice),
                        stats,
                        "cudaMemcpy2D(recursive_leaf writeback D2D)")) {
            return false;
        }
    }
    ++workspace.recursive_leaf_device_reuse_calls;
    for (int row = 0; row < span; ++row) {
        for (int col = 0; col < span; ++col) {
            host_matrix[static_cast<std::size_t>(start + row) * lda + (start + col)] =
                (col <= row) ? workspace.host_local[static_cast<std::size_t>(row) * span + col]
                             : static_cast<T>(0);
        }
    }
    return true;
}

#if CHOLESKY_ENABLE_CUBLAS
template <typename T>
bool device_panel_solve_inplace(T* device_matrix,
                                int pitch,
                                int panel_width,
                                int trailing_size,
                                CudaFactorizationStats& stats,
                                double& kernel_ms_sum,
                                RankUpdateWorkspace<T>& workspace) {
    if (panel_width <= 0 || trailing_size <= 0) {
        return true;
    }

    
    const T alpha = static_cast<T>(1);
    T* block_ptr = device_matrix;
    T* panel_ptr = device_matrix + static_cast<std::size_t>(panel_width) * pitch;
    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_start), stats, "cudaEventRecord(recursive_panel_start)")) {
        return false;
    }
    if (call_cublas_panel_trsm<T>(workspace.cublas_handle,
                                  panel_width,
                                  trailing_size,
                                  &alpha,
                                  block_ptr,
                                  pitch,
                                  panel_ptr,
                                  pitch) != CUBLAS_STATUS_SUCCESS) {
        stats.error = "cublasTrsm(recursive_panel) failed.";
        return false;
    }
    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_stop), stats, "cudaEventRecord(recursive_panel_stop)") ||
        !cuda_ok<T>(cudaEventSynchronize(workspace.kernel_stop), stats,
                    "cudaEventSynchronize(recursive_panel_stop)")) {
        return false;
    }
    float kernel_ms = 0.0F;
    if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms,
                                         workspace.kernel_start,
                                         workspace.kernel_stop),
                    stats,
                    "cudaEventElapsedTime(recursive_panel)")) {
        return false;
    }
    kernel_ms_sum += static_cast<double>(kernel_ms);
    ++workspace.panel_device_calls;
    return true;
}

template <typename T>
bool device_rank_update_inplace(T* device_matrix,
                                int pitch,
                                int panel_width,
                                int trailing_size,
                                CudaFactorizationStats& stats,
                                double& kernel_ms_sum,
                                RankUpdateWorkspace<T>& workspace) {
    if (panel_width <= 0 || trailing_size <= 0) {
        return true;
    }

    
    const T alpha = static_cast<T>(-1);
    const T beta = static_cast<T>(1);
    T* panel_ptr = device_matrix + static_cast<std::size_t>(panel_width) * pitch;
    T* trailing_ptr = device_matrix + static_cast<std::size_t>(panel_width) * pitch + panel_width;
    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_start), stats, "cudaEventRecord(recursive_rank_start)")) {
        return false;
    }
    if (call_cublas_rank_update_syrk<T>(workspace.cublas_handle,
                                        trailing_size,
                                        panel_width,
                                        &alpha,
                                        panel_ptr,
                                        pitch,
                                        &beta,
                                        trailing_ptr,
                                        pitch) != CUBLAS_STATUS_SUCCESS) {
        stats.error = "cublasSyrk(recursive_rank_update) failed.";
        return false;
    }
    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_stop), stats, "cudaEventRecord(recursive_rank_stop)") ||
        !cuda_ok<T>(cudaEventSynchronize(workspace.kernel_stop), stats,
                    "cudaEventSynchronize(recursive_rank_stop)")) {
        return false;
    }
    float kernel_ms = 0.0F;
    if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms,
                                         workspace.kernel_start,
                                         workspace.kernel_stop),
                    stats,
                    "cudaEventElapsedTime(recursive_rank_update)")) {
        return false;
    }
    kernel_ms_sum += static_cast<double>(kernel_ms);
    ++workspace.rank_device_calls;
    return true;
}
#endif

template <typename T>
bool copy_device_subproblem_to_host(std::vector<T>& host_matrix,
                                    int host_lda,
                                    int start,
                                    int span,
                                    int source_pitch,
                                    T* device_source,
                                    CudaFactorizationStats& stats,
                                    RankUpdateWorkspace<T>& workspace) {
    if (!cuda_ok<T>(cudaMemcpy2D(workspace.host_local.data(),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 device_source,
                                 static_cast<std::size_t>(source_pitch) * sizeof(T),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span),
                                 cudaMemcpyDeviceToHost),
                    stats,
                    "cudaMemcpy2D(recursive_subproblem D2H)")) {
        return false;
    }
    for (int row = 0; row < span; ++row) {
        for (int col = 0; col < span; ++col) {
            host_matrix[static_cast<std::size_t>(start + row) * host_lda + (start + col)] =
                (col <= row) ? workspace.host_local[static_cast<std::size_t>(row) * span + col]
                             : static_cast<T>(0);
        }
    }
    return true;
}

template <typename T>
bool recurse_device_subproblem(std::vector<T>& host_matrix,
                               int host_lda,
                               int start,
                               int span,
                               int cutoff,
                               T* device_source,
                               int source_pitch,
                               CudaFactorizationStats& stats,
                               double& kernel_ms_sum,
                               std::string& error,
                               RankUpdateWorkspace<T>& workspace,
                               bool write_back_on_exit = true) {
    if (span <= 0) {
        return true;
    }
    
    ++workspace.recursive_device_subproblem_calls;
    workspace.recursive_max_device_span = std::max(workspace.recursive_max_device_span, span);
    if (span <= cutoff) {
        if (!device_factorize_leaf_from_device_trailing(host_matrix,
                                                        host_lda,
                                                        start,
                                                        span,
                                                        source_pitch,
                                                        device_source,
                                                        stats,
                                                        kernel_ms_sum,
                                                        error,
                                                        workspace)) {
            return false;
        }
        return true;
    }

#if !CHOLESKY_ENABLE_CUBLAS
    (void)host_matrix;
    (void)host_lda;
    (void)start;
    (void)span;
    (void)cutoff;
    (void)device_source;
    (void)source_pitch;
    (void)stats;
    (void)kernel_ms_sum;
    (void)error;
    (void)workspace;
    return false;
#else
    int left_span = span / 2;
    int right_span = span - left_span;

    if (!recurse_device_subproblem(host_matrix,
                                   host_lda,
                                   start,
                                   left_span,
                                   cutoff,
                                   device_source,
                                   source_pitch,
                                   stats,
                                   kernel_ms_sum,
                                   error,
                                   workspace,
                                   false)) {
        return false;
    }

    if (!device_panel_solve_inplace(
            device_source, source_pitch, left_span, right_span, stats, kernel_ms_sum, workspace)) {
        return false;
    }
    if (!device_rank_update_inplace(
            device_source, source_pitch, left_span, right_span, stats, kernel_ms_sum, workspace)) {
        return false;
    }

    T* right_source = device_source + static_cast<std::size_t>(left_span) * source_pitch + left_span;
    if (!recurse_device_subproblem(host_matrix,
                                   host_lda,
                                   start + left_span,
                                   right_span,
                                   cutoff,
                                   right_source,
                                   source_pitch,
                                   stats,
                                   kernel_ms_sum,
                                   error,
                                   workspace,
                                   false)) {
        return false;
    }

    if (write_back_on_exit) {
        return copy_device_subproblem_to_host(
            host_matrix, host_lda, start, span, source_pitch, device_source, stats, workspace);
    }
    return true;
#endif
}

template <typename T>
bool offload_recursive_subproblem_from_host(std::vector<T>& host_matrix,
                                            int host_lda,
                                            int start,
                                            int span,
                                            int cutoff,
                                            CudaFactorizationStats& stats,
                                            double& kernel_ms_sum,
                                            std::string& error,
                                            RankUpdateWorkspace<T>& workspace) {
    ++workspace.recursive_host_offload_calls;
    const T* host_subproblem = host_matrix.data() + static_cast<std::size_t>(start) * host_lda + start;
    if (!cuda_ok<T>(cudaMemcpy2D(workspace.device_panel,
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 host_subproblem,
                                 static_cast<std::size_t>(host_lda) * sizeof(T),
                                 static_cast<std::size_t>(span) * sizeof(T),
                                 static_cast<std::size_t>(span),
                                 cudaMemcpyHostToDevice),
                    stats,
                    "cudaMemcpy2D(recursive_subproblem H2D)")) {
        return false;
    }
    workspace.cached_panel_valid = false;
    return recurse_device_subproblem(host_matrix,
                                     host_lda,
                                     start,
                                     span,
                                     cutoff,
                                     workspace.device_panel,
                                     span,
                                     stats,
                                     kernel_ms_sum,
                                     error,
                                     workspace);
}

template <typename T>
bool apply_panel_solve_on_device(std::vector<T>& host_matrix,
                                 int lda,
                                 int pivot_begin,
                                 int pivot_end,
                                 int trailing_begin,
                                  int subproblem_end,
                                  long double tolerance,
                                  CudaFactorizationStats& stats,
                                  double& kernel_ms_sum,
                                  RankUpdateWorkspace<T>& workspace,
                                 PanelSolveHint hint = PanelSolveHint::Standard,
                                 int matrix_size = 0,
                                 int strategy_block_size = 0) {
    int panel_width = pivot_end - pivot_begin;
    int trailing_size = subproblem_end - trailing_begin;
    if (panel_width <= 0 || trailing_size <= 0) {
        return true;
    }

    workspace.cached_panel_valid = false;

    if (workspace.local_size < panel_width || workspace.device_local == nullptr ||
        workspace.device_panel == nullptr || workspace.kernel_start == nullptr ||
        workspace.kernel_stop == nullptr) {
        stats.error = "Panel solve workspace is smaller than requested problem size.";
        return false;
    }

    for (int diagonal = pivot_begin; diagonal < pivot_end; ++diagonal) {
        long double value = static_cast<long double>(host_matrix[static_cast<std::size_t>(diagonal) * lda + diagonal]);
        if (std::fabs(value) <= tolerance) {
            stats.error = "Panel solve failed: near-zero pivot encountered.";
            return false;
        }
    }

#if CHOLESKY_ENABLE_CUBLAS
    int effective_matrix_size = matrix_size > 0 ? matrix_size : subproblem_end;
    int effective_strategy_block_size = strategy_block_size > 0 ? strategy_block_size : panel_width;
    if (should_use_device_panel_solve(panel_width, trailing_size, hint, effective_matrix_size,
                                      effective_strategy_block_size)) {
        const T* host_block = host_matrix.data() + static_cast<std::size_t>(pivot_begin) * lda + pivot_begin;
        if (!cuda_ok<T>(cudaMemcpy2D(workspace.device_local,
                                     static_cast<std::size_t>(panel_width) * sizeof(T),
                                     host_block,
                                     static_cast<std::size_t>(lda) * sizeof(T),
                                     static_cast<std::size_t>(panel_width) * sizeof(T),
                                     static_cast<std::size_t>(panel_width),
                                     cudaMemcpyHostToDevice),
                        stats,
                        "cudaMemcpy2D(panel_block H2D)")) {
            return false;
        }

        const T* host_panel = host_matrix.data() + static_cast<std::size_t>(trailing_begin) * lda + pivot_begin;
        if (!cuda_ok<T>(cudaMemcpy2D(workspace.device_panel,
                                     static_cast<std::size_t>(panel_width) * sizeof(T),
                                     host_panel,
                                     static_cast<std::size_t>(lda) * sizeof(T),
                                     static_cast<std::size_t>(panel_width) * sizeof(T),
                                     static_cast<std::size_t>(trailing_size),
                                     cudaMemcpyHostToDevice),
                        stats,
                        "cudaMemcpy2D(panel_rhs H2D)")) {
            return false;
        }

        const T alpha = static_cast<T>(1);
        if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_start), stats, "cudaEventRecord(panel_solve_start)")) {
            return false;
        }
        if (call_cublas_panel_trsm<T>(workspace.cublas_handle,
                                      panel_width,
                                      trailing_size,
                                      &alpha,
                                      workspace.device_local,
                                      panel_width,
                                      workspace.device_panel,
                                      panel_width) != CUBLAS_STATUS_SUCCESS) {
            stats.error = "cublasTrsm(panel_solve) failed.";
            return false;
        }
        if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_stop), stats, "cudaEventRecord(panel_solve_stop)") ||
            !cuda_ok<T>(cudaEventSynchronize(workspace.kernel_stop), stats,
                        "cudaEventSynchronize(panel_solve_stop)")) {
            return false;
        }
        float kernel_ms = 0.0F;
        if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms,
                                             workspace.kernel_start,
                                             workspace.kernel_stop),
                        stats,
                        "cudaEventElapsedTime(panel_solve)")) {
            return false;
        }
        kernel_ms_sum += static_cast<double>(kernel_ms);

        T* host_panel_out = host_matrix.data() + static_cast<std::size_t>(trailing_begin) * lda + pivot_begin;
        if (!cuda_ok<T>(cudaMemcpy2D(host_panel_out,
                                     static_cast<std::size_t>(lda) * sizeof(T),
                                     workspace.device_panel,
                                     static_cast<std::size_t>(panel_width) * sizeof(T),
                                     static_cast<std::size_t>(panel_width) * sizeof(T),
                                     static_cast<std::size_t>(trailing_size),
                                     cudaMemcpyDeviceToHost),
                        stats,
                        "cudaMemcpy2D(panel_rhs D2H)")) {
            return false;
        }
        ++workspace.panel_device_calls;
        workspace.cached_panel_valid = true;
        workspace.cached_pivot_begin = pivot_begin;
        workspace.cached_pivot_end = pivot_end;
        workspace.cached_trailing_begin = trailing_begin;
        workspace.cached_subproblem_end = subproblem_end;
        return true;
    }
#endif
    for (int column = pivot_begin; column < pivot_end; ++column) {
        const T* pivot_row = host_matrix.data() + static_cast<std::size_t>(column) * lda;
        long double diagonal = static_cast<long double>(pivot_row[column]);
        if (std::fabs(diagonal) <= tolerance) {
            stats.error = "Panel solve failed: near-zero pivot encountered.";
            return false;
        }

        for (int row = trailing_begin; row < subproblem_end; ++row) {
            T* row_ptr = host_matrix.data() + static_cast<std::size_t>(row) * lda;
            long double sum = static_cast<long double>(row_ptr[column]);
            for (int pivot = pivot_begin; pivot < column; ++pivot) {
                sum -= static_cast<long double>(row_ptr[pivot]) *
                       static_cast<long double>(pivot_row[pivot]);
            }
            row_ptr[column] = static_cast<T>(sum / diagonal);
        }
    }
    ++workspace.panel_host_calls;
    return true;
}

template <typename T>
bool apply_rank_updates_with_panel_kernel(std::vector<T>& host_matrix,
                                          int lda,
                                          int pivot_begin,
                                          int pivot_end,
                                          int trailing_begin,
                                          int subproblem_end,
                                          CudaFactorizationStats& stats,
                                          double& kernel_ms_sum,
                                          RankUpdateWorkspace<T>& workspace,
                                          PanelSolveHint hint = PanelSolveHint::Standard,
                                          int matrix_size = 0,
                                          int strategy_block_size = 0,
                                          bool write_back_result = true) {
    int trailing_size = subproblem_end - trailing_begin;
    int panel_width = pivot_end - pivot_begin;
    if (trailing_size <= 0 || panel_width <= 0) {
        return true;
    }

    int local_size = trailing_size + 1;
    if (workspace.local_size < local_size || workspace.device_local == nullptr ||
        workspace.kernel_start == nullptr || workspace.kernel_stop == nullptr) {
        stats.error = "Rank update workspace is smaller than requested local problem size.";
        return false;
    }

    const T* trailing_block = host_matrix.data() + static_cast<std::size_t>(trailing_begin) * lda + trailing_begin;
    if (!cuda_ok<T>(cudaMemcpy2D(workspace.device_local + local_size + 1,
                                 static_cast<std::size_t>(local_size) * sizeof(T),
                                 trailing_block,
                                 static_cast<std::size_t>(lda) * sizeof(T),
                                 static_cast<std::size_t>(trailing_size) * sizeof(T),
                                 static_cast<std::size_t>(trailing_size),
                                 cudaMemcpyHostToDevice),
                    stats,
                    "cudaMemcpy2D(local_rank_update H2D)")) {
        return false;
    }

#if CHOLESKY_ENABLE_CUBLAS
    int effective_matrix_size = matrix_size > 0 ? matrix_size : subproblem_end;
    int effective_strategy_block_size = strategy_block_size > 0 ? strategy_block_size : panel_width;
    if (should_use_device_rank_update(panel_width, trailing_size, hint, effective_matrix_size,
                                      effective_strategy_block_size)) {
        bool cache_hit = workspace.cached_panel_valid &&
                         workspace.cached_pivot_begin == pivot_begin &&
                         workspace.cached_pivot_end == pivot_end &&
                         workspace.cached_trailing_begin == trailing_begin &&
                         workspace.cached_subproblem_end == subproblem_end;
        if (cache_hit) {
            ++workspace.panel_cache_hits;
        }

        if (!cache_hit) {
            const T* host_panel =
                host_matrix.data() + static_cast<std::size_t>(trailing_begin) * lda + pivot_begin;
            if (!cuda_ok<T>(cudaMemcpy2D(workspace.device_panel,
                                         static_cast<std::size_t>(panel_width) * sizeof(T),
                                         host_panel,
                                         static_cast<std::size_t>(lda) * sizeof(T),
                                         static_cast<std::size_t>(panel_width) * sizeof(T),
                                         static_cast<std::size_t>(trailing_size),
                                         cudaMemcpyHostToDevice),
                            stats,
                            "cudaMemcpy2D(rank_update_panel H2D)")) {
                return false;
            }
        }

        const T alpha = static_cast<T>(-1);
        const T beta = static_cast<T>(1);
        if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_start), stats, "cudaEventRecord(rank_update_syrk_start)")) {
            return false;
        }
        if (call_cublas_rank_update_syrk<T>(workspace.cublas_handle,
                                            trailing_size,
                                            panel_width,
                                            &alpha,
                                            workspace.device_panel,
                                            panel_width,
                                            &beta,
                                            workspace.device_local + local_size + 1,
                                            local_size) != CUBLAS_STATUS_SUCCESS) {
            stats.error = "cublasSyrk(rank_update) failed.";
            return false;
        }
        if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_stop), stats, "cudaEventRecord(rank_update_syrk_stop)") ||
            !cuda_ok<T>(cudaEventSynchronize(workspace.kernel_stop), stats,
                        "cudaEventSynchronize(rank_update_syrk_stop)")) {
            return false;
        }
        float kernel_ms = 0.0F;
        if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms,
                                             workspace.kernel_start,
                                             workspace.kernel_stop),
                        stats,
                        "cudaEventElapsedTime(rank_update_syrk)")) {
            return false;
        }
        kernel_ms_sum += static_cast<double>(kernel_ms);

        workspace.cached_panel_valid = false;

        ++workspace.rank_device_calls;
        if (write_back_result) {
            if (!cuda_ok<T>(cudaMemcpy2D(workspace.host_local.data(),
                                         static_cast<std::size_t>(trailing_size) * sizeof(T),
                                         workspace.device_local + local_size + 1,
                                         static_cast<std::size_t>(local_size) * sizeof(T),
                                         static_cast<std::size_t>(trailing_size) * sizeof(T),
                                         static_cast<std::size_t>(trailing_size),
                                         cudaMemcpyDeviceToHost),
                            stats,
                            "cudaMemcpy2D(rank_update_syrk D2H)")) {
                return false;
            }
            for (int row = 0; row < trailing_size; ++row) {
                for (int col = 0; col <= row; ++col) {
                    host_matrix[static_cast<std::size_t>(trailing_begin + row) * lda + (trailing_begin + col)] =
                        workspace.host_local[static_cast<std::size_t>(row) * trailing_size + col];
                }
            }
        }
        return true;
    }
#endif

    dim3 block(16, 16);
    dim3 grid((trailing_size + block.x - 1) / block.x, (trailing_size + block.y - 1) / block.y);

    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_start), stats, "cudaEventRecord(rank_update_start)")) {
        return false;
    }
    for (int pivot = 0; pivot < panel_width; ++pivot) {
        workspace.host_column[0] = static_cast<T>(1);
        for (int row = 0; row < trailing_size; ++row) {
            workspace.host_column[row + 1] =
                host_matrix[static_cast<std::size_t>(trailing_begin + row) * lda + (pivot_begin + pivot)];
        }
        if (!cuda_ok<T>(cudaMemcpy2D(workspace.device_local,
                                     static_cast<std::size_t>(local_size) * sizeof(T),
                                     workspace.host_column.data(),
                                     sizeof(T),
                                     sizeof(T),
                                     static_cast<std::size_t>(local_size),
                                     cudaMemcpyHostToDevice),
                        stats,
                        "cudaMemcpy2D(local_rank_column H2D)")) {
            return false;
        }

        update_trailing_kernel<<<grid, block>>>(workspace.device_local, local_size, 0);
        if (!cuda_ok<T>(cudaGetLastError(), stats, "update_trailing_kernel")) {
            return false;
        }
    }
    ++workspace.rank_kernel_calls;
    if (!cuda_ok<T>(cudaEventRecord(workspace.kernel_stop), stats, "cudaEventRecord(rank_update_stop)") ||
        !cuda_ok<T>(cudaEventSynchronize(workspace.kernel_stop), stats,
                    "cudaEventSynchronize(rank_update_stop)")) {
        return false;
    }
    float kernel_ms = 0.0F;
    if (!cuda_ok<T>(cudaEventElapsedTime(&kernel_ms,
                                         workspace.kernel_start,
                                         workspace.kernel_stop),
                    stats,
                    "cudaEventElapsedTime(rank_update)")) {
        return false;
    }
    kernel_ms_sum += static_cast<double>(kernel_ms);

    if (write_back_result) {
        if (!cuda_ok<T>(cudaMemcpy2D(workspace.host_local.data(),
                                     static_cast<std::size_t>(trailing_size) * sizeof(T),
                                     workspace.device_local + local_size + 1,
                                     static_cast<std::size_t>(local_size) * sizeof(T),
                                     static_cast<std::size_t>(trailing_size) * sizeof(T),
                                     static_cast<std::size_t>(trailing_size),
                                     cudaMemcpyDeviceToHost),
                        stats,
                        "cudaMemcpy2D(local_rank_update D2H)")) {
            return false;
        }
        for (int row = 0; row < trailing_size; ++row) {
            for (int col = 0; col <= row; ++col) {
                host_matrix[static_cast<std::size_t>(trailing_begin + row) * lda + (trailing_begin + col)] =
                    workspace.host_local[static_cast<std::size_t>(row) * trailing_size + col];
            }
        }
    }
    return true;
}

template <typename T>
CudaFactorizationStats factorize_blocked_impl(std::vector<T>& matrix,
                                              std::size_t size,
                                              int requested_block_size) {
    CudaFactorizationStats stats;
    auto wall_start = std::chrono::steady_clock::now();

    
    int n = static_cast<int>(size);
    int block_size = effective_custom_block_size(CustomVariant::Blocked, requested_block_size, size);
    long double tolerance = default_validation_tolerance<T>();
    std::vector<T> host_matrix = matrix;
    RankUpdateWorkspace<T> workspace;
    std::string error;
    if (!init_rank_update_workspace(workspace, n - 1, stats)) {
        stats.total_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - wall_start)
                             .count();
        return stats;
    }
    for (int block_start = 0; block_start < n; block_start += block_size) {
        
        int current_block_size = std::min(block_size, n - block_start);
        if (!device_factorize_local_block_with_workspace(
                host_matrix, n, block_start, current_block_size, stats, stats.kernel_ms, error, workspace)) {
            stats.total_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - wall_start)
                                 .count();
            destroy_rank_update_workspace(workspace);
            return stats;
        }

        int trailing_start = block_start + current_block_size;
        if (trailing_start < n) {
            if (!apply_panel_solve_on_device(host_matrix,
                                             n,
                                             block_start,
                                             trailing_start,
                                             trailing_start,
                                             n,
                                             tolerance,
                                             stats,
                                             stats.kernel_ms,
                                             workspace,
                                             PanelSolveHint::Standard,
                                             n,
                                             block_size)) {
                stats.total_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - wall_start)
                                     .count();
                destroy_rank_update_workspace(workspace);
                return stats;
            }
            if (!apply_rank_updates_with_panel_kernel(host_matrix,
                                                      n,
                                                      block_start,
                                                      trailing_start,
                                                      trailing_start,
                                                      n,
                                                      stats,
                                                      stats.kernel_ms,
                                                      workspace,
                                                      PanelSolveHint::Standard,
                                                      n,
                                                      block_size)) {
                stats.total_ms = std::chrono::duration<double, std::milli>(
                                     std::chrono::steady_clock::now() - wall_start)
                                     .count();
                destroy_rank_update_workspace(workspace);
                return stats;
            }
        }
    }

    matrix = std::move(host_matrix);
    stats.success = true;
    stats.strategy =
        build_strategy_diagnostics("blocked", size, requested_block_size, block_size, PanelSolveHint::Standard, workspace);
    stats.strategy_summary =
        build_strategy_summary("blocked", size, requested_block_size, block_size, PanelSolveHint::Standard, workspace);
    stats.total_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_start)
                         .count();
    destroy_rank_update_workspace(workspace);
    return stats;
}

template <typename T>
CudaFactorizationStats factorize_rank_update_impl(std::vector<T>& matrix,
                                                  std::size_t size,
                                                  int requested_block_size) {
    CudaFactorizationStats stats;
    auto wall_start = std::chrono::steady_clock::now();

    
    int n = static_cast<int>(size);
    int block_size = effective_custom_block_size(CustomVariant::RankUpdate, requested_block_size, size);
    long double tolerance = default_validation_tolerance<T>();
    std::vector<T> host_matrix = matrix;
    RankUpdateWorkspace<T> workspace;
    std::string error;
    if (!init_rank_update_workspace(workspace, n - 1, stats)) {
        stats.total_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - wall_start)
                             .count();
        return stats;
    }
    for (int block_start = 0; block_start < n; block_start += block_size) {
        int current_block_size = std::min(block_size, n - block_start);
        if (!device_factorize_local_block_with_workspace(
                host_matrix, n, block_start, current_block_size, stats, stats.kernel_ms, error, workspace)) {
            stats.total_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - wall_start)
                                 .count();
            destroy_rank_update_workspace(workspace);
            return stats;
        }

        int trailing_start = block_start + current_block_size;
        if (trailing_start >= n) {
            continue;
        }

        if (!apply_panel_solve_on_device(host_matrix,
                                         n,
                                         block_start,
                                         trailing_start,
                                         trailing_start,
                                         n,
                                         tolerance,
                                         stats,
                                         stats.kernel_ms,
                                         workspace,
                                         PanelSolveHint::Standard,
                                         n,
                                         block_size)) {
            stats.total_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - wall_start)
                                 .count();
            destroy_rank_update_workspace(workspace);
            return stats;
        }
        if (!apply_rank_updates_with_panel_kernel(host_matrix,
                                                  n,
                                                  block_start,
                                                  trailing_start,
                                                  trailing_start,
                                                  n,
                                                  stats,
                                                  stats.kernel_ms,
                                                  workspace,
                                                  PanelSolveHint::Standard,
                                                  n,
                                                  block_size)) {
            stats.total_ms = std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - wall_start)
                                 .count();
            destroy_rank_update_workspace(workspace);
            return stats;
        }
    }

    matrix = std::move(host_matrix);
    stats.success = true;
    stats.strategy = build_strategy_diagnostics(
        "rank_update", size, requested_block_size, block_size, PanelSolveHint::Standard, workspace);
    stats.strategy_summary = build_strategy_summary(
        "rank_update", size, requested_block_size, block_size, PanelSolveHint::Standard, workspace);
    stats.total_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_start)
                         .count();
    destroy_rank_update_workspace(workspace);
    return stats;
}

template <typename T>
CudaFactorizationStats factorize_recursive_impl(std::vector<T>& matrix,
                                                std::size_t size,
                                                int requested_block_size) {
    CudaFactorizationStats stats;
    auto wall_start = std::chrono::steady_clock::now();

    
    int n = static_cast<int>(size);
    int cutoff = effective_custom_block_size(CustomVariant::Recursive, requested_block_size, size);
    long double tolerance = default_validation_tolerance<T>();
    std::vector<T> host_matrix = matrix;
    RankUpdateWorkspace<T> workspace;
    if (!init_rank_update_workspace(workspace, n - 1, stats)) {
        stats.total_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - wall_start)
                             .count();
        return stats;
    }
    std::string error;

    std::function<bool(int, int)> recurse = [&](int start, int span) -> bool {
        if (span <= cutoff) {
            
            return device_factorize_local_block_with_workspace(
                host_matrix, n, start, span, stats, stats.kernel_ms, error, workspace);
        }

        if (should_offload_recursive_subproblem(span, n, cutoff)) {
            
            return offload_recursive_subproblem_from_host(
                host_matrix, n, start, span, cutoff, stats, stats.kernel_ms, error, workspace);
        }

        
        int left_span = span / 2;
        int right_span = span - left_span;
        int split = start + left_span;
        int end = start + span;

        if (!recurse(start, left_span)) {
            return false;
        }
        if (!apply_panel_solve_on_device(host_matrix,
                                         n,
                                         start,
                                         split,
                                         split,
                                         end,
                                         tolerance,
                                         stats,
                                         stats.kernel_ms,
                                         workspace,
                                         PanelSolveHint::Recursive,
                                         n,
                                         cutoff)) {
            return false;
        }
        if (!apply_rank_updates_with_panel_kernel(host_matrix,
                                                  n,
                                                  start,
                                                  split,
                                                  split,
                                                  end,
                                                  stats,
                                                  stats.kernel_ms,
                                                  workspace,
                                                  PanelSolveHint::Recursive,
                                                  n,
                                                  cutoff,
                                                  false)) {
            return false;
        }

        return recurse_device_subproblem(host_matrix,
                                         n,
                                         split,
                                         right_span,
                                         cutoff,
                                         workspace.device_local + (right_span + 1) + 1,
                                         right_span + 1,
                                         stats,
                                         stats.kernel_ms,
                                         error,
                                         workspace);
    };

    if (!recurse(0, n)) {
        if (stats.error.empty()) {
            stats.error = error.empty() ? "Recursive custom Cholesky failed." : error;
        }
        stats.total_ms = std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - wall_start)
                             .count();
        destroy_rank_update_workspace(workspace);
        return stats;
    }

    matrix = std::move(host_matrix);
    stats.success = true;
    stats.strategy = build_strategy_diagnostics(
        "recursive", size, requested_block_size, cutoff, PanelSolveHint::Recursive, workspace);
    stats.strategy_summary = build_strategy_summary(
        "recursive", size, requested_block_size, cutoff, PanelSolveHint::Recursive, workspace);
    stats.total_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - wall_start)
                         .count();
    destroy_rank_update_workspace(workspace);
    return stats;
}

template CudaFactorizationStats factorize_blocked_impl<float>(std::vector<float>&, std::size_t, int);
template CudaFactorizationStats factorize_blocked_impl<double>(std::vector<double>&, std::size_t, int);
template CudaFactorizationStats factorize_rank_update_impl<float>(std::vector<float>&, std::size_t, int);
template CudaFactorizationStats factorize_rank_update_impl<double>(std::vector<double>&, std::size_t, int);
template CudaFactorizationStats factorize_recursive_impl<float>(std::vector<float>&, std::size_t, int);
template CudaFactorizationStats factorize_recursive_impl<double>(std::vector<double>&, std::size_t, int);

}  

CudaFactorizationStats factorize_in_place(std::vector<float>& matrix, std::size_t size) {
    return factorize_impl(matrix, size);
}

CudaFactorizationStats factorize_in_place(std::vector<double>& matrix, std::size_t size) {
    return factorize_impl(matrix, size);
}

CudaFactorizationStats factorize_blocked_in_place(std::vector<float>& matrix,
                                                  std::size_t size,
                                                  int block_size) {
    return factorize_blocked_impl(matrix, size, block_size);
}

CudaFactorizationStats factorize_blocked_in_place(std::vector<double>& matrix,
                                                  std::size_t size,
                                                  int block_size) {
    return factorize_blocked_impl(matrix, size, block_size);
}

CudaFactorizationStats factorize_rank_update_in_place(std::vector<float>& matrix,
                                                      std::size_t size,
                                                      int block_size) {
    return factorize_rank_update_impl(matrix, size, block_size);
}

CudaFactorizationStats factorize_rank_update_in_place(std::vector<double>& matrix,
                                                      std::size_t size,
                                                      int block_size) {
    return factorize_rank_update_impl(matrix, size, block_size);
}

CudaFactorizationStats factorize_recursive_in_place(std::vector<float>& matrix,
                                                    std::size_t size,
                                                    int block_size) {
    return factorize_recursive_impl(matrix, size, block_size);
}

CudaFactorizationStats factorize_recursive_in_place(std::vector<double>& matrix,
                                                    std::size_t size,
                                                    int block_size) {
    return factorize_recursive_impl(matrix, size, block_size);
}

}  
