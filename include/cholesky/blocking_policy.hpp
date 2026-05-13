#pragma once

#include <algorithm>
#include <cstddef>

#include "cholesky/types.hpp"

namespace cholesky {


inline int effective_block_size(int requested_block_size, std::size_t matrix_size) {
    int fallback = matrix_size >= 512 ? 128 : 64;
    int chosen = requested_block_size > 0 ? requested_block_size : fallback;
    return std::max(1, std::min(chosen, static_cast<int>(matrix_size)));
}


inline int effective_custom_block_size(CustomVariant variant,
                                       int requested_block_size,
                                       std::size_t matrix_size) {
    if (requested_block_size > 0) {
        return std::max(1, std::min(requested_block_size, static_cast<int>(matrix_size)));
    }

    int fallback = 32;
    switch (variant) {
        case CustomVariant::ColumnParallel:
            fallback = matrix_size >= 512 ? 128 : 64;
            break;
        case CustomVariant::Blocked:
        case CustomVariant::RankUpdate:
            if (matrix_size >= 512) {
                fallback = 32;
            } else if (matrix_size >= 256) {
                fallback = 24;
            } else if (matrix_size >= 128) {
                fallback = 16;
            } else {
                fallback = 8;
            }
            break;
        case CustomVariant::Recursive:
            if (matrix_size >= 512) {
                fallback = 48;
            } else if (matrix_size >= 256) {
                fallback = 32;
            } else if (matrix_size >= 128) {
                fallback = 16;
            } else {
                fallback = 8;
            }
            break;
    }

    return std::max(1, std::min(fallback, static_cast<int>(matrix_size)));
}

}  
