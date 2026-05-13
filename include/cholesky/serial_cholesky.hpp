#pragma once

#include "cholesky/serial_naive_cholesky.hpp"

namespace cholesky {


template <typename T>
using SerialCholeskyDecomposer = SerialNaiveCholeskySolver<T>;

}  
