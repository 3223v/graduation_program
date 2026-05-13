#pragma once

#include "cholesky/parallel_custom_cholesky.hpp"

namespace cholesky {


template <typename T>
using ParallelCholeskyDecomposer = ParallelCustomCholeskySolver<T>;

}  
