#pragma once

#include <stdexcept>
#include <string>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#if CHOLESKY_ENABLE_CUSOLVER
#include <cusolverDn.h>
#endif

namespace cholesky {


inline void throw_if_cuda_error(cudaError_t code, const char* context) {
    if (code == cudaSuccess) {
        return;
    }
    throw std::runtime_error(std::string(context) + ": " + cudaGetErrorString(code));
}


inline void throw_if_cublas_error(cublasStatus_t status, const char* context) {
    if (status == CUBLAS_STATUS_SUCCESS) {
        return;
    }
    throw std::runtime_error(std::string(context) + ": cuBLAS status " + std::to_string(status));
}

#if CHOLESKY_ENABLE_CUSOLVER


inline void throw_if_cusolver_error(cusolverStatus_t status, const char* context) {
    if (status == CUSOLVER_STATUS_SUCCESS) {
        return;
    }
    throw std::runtime_error(std::string(context) + ": cuSOLVER status " + std::to_string(status));
}

#endif

}  
