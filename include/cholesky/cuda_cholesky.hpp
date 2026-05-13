#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "cholesky/strategy_diagnostics.hpp"

namespace cholesky::cuda_impl {


struct CudaFactorizationStats {
    bool success = false;
    double total_ms = 0.0;
    double kernel_ms = 0.0;
    cholesky::StrategyDiagnostics strategy;
    std::string strategy_summary;
    std::string error;
};


CudaFactorizationStats factorize_in_place(std::vector<float>& matrix, std::size_t size);

CudaFactorizationStats factorize_in_place(std::vector<double>& matrix, std::size_t size);

CudaFactorizationStats factorize_blocked_in_place(std::vector<float>& matrix,
                                                  std::size_t size,
                                                  int block_size);

CudaFactorizationStats factorize_blocked_in_place(std::vector<double>& matrix,
                                                  std::size_t size,
                                                  int block_size);

CudaFactorizationStats factorize_rank_update_in_place(std::vector<float>& matrix,
                                                      std::size_t size,
                                                      int block_size);

CudaFactorizationStats factorize_rank_update_in_place(std::vector<double>& matrix,
                                                      std::size_t size,
                                                      int block_size);

CudaFactorizationStats factorize_recursive_in_place(std::vector<float>& matrix,
                                                    std::size_t size,
                                                    int block_size);

CudaFactorizationStats factorize_recursive_in_place(std::vector<double>& matrix,
                                                    std::size_t size,
                                                    int block_size);

}  

namespace cholesky::parallel_custom_impl {


cuda_impl::CudaFactorizationStats factorize_column_parallel(std::vector<float>& matrix,
                                                            std::size_t size,
                                                            int block_size);

cuda_impl::CudaFactorizationStats factorize_column_parallel(std::vector<double>& matrix,
                                                            std::size_t size,
                                                            int block_size);


cuda_impl::CudaFactorizationStats factorize_blocked(std::vector<float>& matrix,
                                                    std::size_t size,
                                                    int block_size);

cuda_impl::CudaFactorizationStats factorize_blocked(std::vector<double>& matrix,
                                                    std::size_t size,
                                                    int block_size);


cuda_impl::CudaFactorizationStats factorize_rank_update(std::vector<float>& matrix,
                                                        std::size_t size,
                                                        int block_size);

cuda_impl::CudaFactorizationStats factorize_rank_update(std::vector<double>& matrix,
                                                        std::size_t size,
                                                        int block_size);


cuda_impl::CudaFactorizationStats factorize_recursive(std::vector<float>& matrix,
                                                      std::size_t size,
                                                      int block_size);

cuda_impl::CudaFactorizationStats factorize_recursive(std::vector<double>& matrix,
                                                      std::size_t size,
                                                      int block_size);

}  
