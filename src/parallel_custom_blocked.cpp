#include "cholesky/cuda_cholesky.hpp"

namespace cholesky::parallel_custom_impl {


cuda_impl::CudaFactorizationStats factorize_blocked(std::vector<float>& matrix,
                                                    std::size_t size,
                                                    int block_size) {
    return cuda_impl::factorize_blocked_in_place(matrix, size, block_size);
}

cuda_impl::CudaFactorizationStats factorize_blocked(std::vector<double>& matrix,
                                                    std::size_t size,
                                                    int block_size) {
    return cuda_impl::factorize_blocked_in_place(matrix, size, block_size);
}

}  
