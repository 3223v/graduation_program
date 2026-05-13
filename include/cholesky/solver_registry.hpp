#pragma once

#include <memory>

#include "cholesky/app_config.hpp"
#include "cholesky/solver_api.hpp"

namespace cholesky {

bool solver_backend_is_parallel(SolverBackend backend);
bool solver_backend_supports_triangle(SolverBackend backend, TriangleMode triangle);
bool solver_backend_supports_variant(SolverBackend backend, CustomVariant variant);

template <typename T>
std::unique_ptr<ICholeskySolver<T>> create_solver(SolverBackend backend,
                                                  const AppConfig& config);

extern template std::unique_ptr<ICholeskySolver<int>> create_solver<int>(
    SolverBackend backend, const AppConfig& config);
extern template std::unique_ptr<ICholeskySolver<float>> create_solver<float>(
    SolverBackend backend, const AppConfig& config);
extern template std::unique_ptr<ICholeskySolver<double>> create_solver<double>(
    SolverBackend backend, const AppConfig& config);
extern template std::unique_ptr<ICholeskySolver<long double>> create_solver<long double>(
    SolverBackend backend, const AppConfig& config);

}  
