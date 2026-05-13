#include "cholesky/serial_mkl_cholesky.hpp"

namespace cholesky {


template class SerialMklCholeskySolver<int>;
template class SerialMklCholeskySolver<float>;
template class SerialMklCholeskySolver<double>;
template class SerialMklCholeskySolver<long double>;

}  
