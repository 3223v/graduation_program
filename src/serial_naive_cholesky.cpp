#include "cholesky/serial_naive_cholesky.hpp"

namespace cholesky {


template class SerialNaiveCholeskySolver<int>;
template class SerialNaiveCholeskySolver<float>;
template class SerialNaiveCholeskySolver<double>;
template class SerialNaiveCholeskySolver<long double>;

}  
