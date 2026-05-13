#pragma once

#include <stdexcept>

#include "cholesky/types.hpp"

#if CHOLESKY_ENABLE_MKL
#include <mkl_lapacke.h>
#include <mkl_service.h>
#endif

namespace cholesky {

#if CHOLESKY_ENABLE_MKL


inline void configure_mkl_for_serial_backend() {
    mkl_set_threading_layer(MKL_THREADING_SEQUENTIAL);
    mkl_set_num_threads(1);
    mkl_set_num_threads_local(1);
}


inline int lapack_matrix_layout(StorageLayout layout) {
    switch (layout) {
        case StorageLayout::RowMajor:
            return LAPACK_ROW_MAJOR;
        case StorageLayout::ColumnMajor:
            return LAPACK_COL_MAJOR;
    }
    throw std::runtime_error("Unsupported storage layout for MKL backend.");
}


inline char lapack_uplo(TriangleMode triangle) {
    switch (triangle) {
        case TriangleMode::Lower:
            return 'L';
        case TriangleMode::Upper:
            return 'U';
    }
    throw std::runtime_error("Unsupported triangle mode for MKL backend.");
}

#endif

}  
