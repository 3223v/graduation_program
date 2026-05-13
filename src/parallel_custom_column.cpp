#include "cholesky/cuda_cholesky.hpp"

namespace cholesky::parallel_custom_impl {


cuda_impl::CudaFactorizationStats factorize_column_parallel(std::vector<float>& matrix,
                                                            std::size_t size,
                                                            int) {
    return cuda_impl::factorize_in_place(matrix, size);
}

cuda_impl::CudaFactorizationStats factorize_column_parallel(std::vector<double>& matrix,
                                                            std::size_t size,
                                                            int) {
    return cuda_impl::factorize_in_place(matrix, size);
}

}  
