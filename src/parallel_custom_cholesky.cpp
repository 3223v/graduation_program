#include "cholesky/parallel_custom_cholesky.hpp"


namespace cholesky {

template class ParallelCustomCholeskySolver<int>;
template class ParallelCustomCholeskySolver<float>;
template class ParallelCustomCholeskySolver<double>;
template class ParallelCustomCholeskySolver<long double>;

}  
