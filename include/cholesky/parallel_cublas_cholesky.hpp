#pragma once

#include "cholesky/app_config.hpp"
#include "cholesky/solver_api.hpp"

namespace cholesky {


template <typename T>
class ParallelCublasCholeskySolver : public ICholeskySolver<T> {
public:
    explicit ParallelCublasCholeskySolver(const AppConfig& config);

    DecompositionReport<T> decompose(const Matrix<T>& input,
                                     const CholeskyRequest& request,
                                     const Matrix<T>* expected_factor = nullptr) const override;

private:
    const AppConfig& config_;
};

extern template class ParallelCublasCholeskySolver<int>;
extern template class ParallelCublasCholeskySolver<float>;
extern template class ParallelCublasCholeskySolver<double>;
extern template class ParallelCublasCholeskySolver<long double>;

}  
