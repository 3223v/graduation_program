#pragma once

#include "cholesky/app_config.hpp"
#include "cholesky/solver_api.hpp"

namespace cholesky {


template <typename T>
class ParallelCusolverCholeskySolver : public ICholeskySolver<T> {
public:
    explicit ParallelCusolverCholeskySolver(const AppConfig& config);

    DecompositionReport<T> decompose(const Matrix<T>& input,
                                     const CholeskyRequest& request,
                                     const Matrix<T>* expected_factor = nullptr) const override;

private:
    const AppConfig& config_;
};

extern template class ParallelCusolverCholeskySolver<int>;
extern template class ParallelCusolverCholeskySolver<float>;
extern template class ParallelCusolverCholeskySolver<double>;
extern template class ParallelCusolverCholeskySolver<long double>;

}  
