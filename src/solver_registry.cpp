#include "cholesky/solver_registry.hpp"

#include <memory>
#include <stdexcept>

#include "cholesky/parallel_cublas_cholesky.hpp"
#include "cholesky/parallel_cusolver_cholesky.hpp"
#include "cholesky/parallel_custom_cholesky.hpp"
#include "cholesky/serial_mkl_cholesky.hpp"
#include "cholesky/serial_naive_cholesky.hpp"

namespace cholesky {

bool solver_backend_is_parallel(SolverBackend backend) {
    switch (backend) {
        case SolverBackend::SerialNaive:
        case SolverBackend::SerialMkl:
            return false;
        case SolverBackend::ParallelCusolver:
        case SolverBackend::ParallelCublas:
        case SolverBackend::ParallelCustom:
            return true;
    }
    return false;
}

bool solver_backend_supports_triangle(SolverBackend backend, TriangleMode triangle) {
    if (triangle == TriangleMode::Lower) {
        return true;
    }

    switch (backend) {
        case SolverBackend::SerialNaive:
        case SolverBackend::SerialMkl:
            return true;
        case SolverBackend::ParallelCusolver:
        case SolverBackend::ParallelCublas:
        case SolverBackend::ParallelCustom:
            return false;
    }
    return false;
}

bool solver_backend_supports_variant(SolverBackend backend, CustomVariant variant) {
    if (backend != SolverBackend::ParallelCustom) {
        return false;
    }
    switch (variant) {
        case CustomVariant::ColumnParallel:
        case CustomVariant::Blocked:
        case CustomVariant::RankUpdate:
        case CustomVariant::Recursive:
            return true;
    }
    return false;
}

template <typename T>
std::unique_ptr<ICholeskySolver<T>> create_solver(SolverBackend backend,
                                                  const AppConfig& config) {
    switch (backend) {
        case SolverBackend::SerialNaive:
            return std::make_unique<SerialNaiveCholeskySolver<T>>(config);
        case SolverBackend::SerialMkl:
            return std::make_unique<SerialMklCholeskySolver<T>>(config);
        case SolverBackend::ParallelCusolver:
            return std::make_unique<ParallelCusolverCholeskySolver<T>>(config);
        case SolverBackend::ParallelCublas:
            return std::make_unique<ParallelCublasCholeskySolver<T>>(config);
        case SolverBackend::ParallelCustom:
            return std::make_unique<ParallelCustomCholeskySolver<T>>(config);
    }
    throw std::runtime_error("Unsupported solver backend.");
}

template std::unique_ptr<ICholeskySolver<int>> create_solver<int>(
    SolverBackend backend, const AppConfig& config);
template std::unique_ptr<ICholeskySolver<float>> create_solver<float>(
    SolverBackend backend, const AppConfig& config);
template std::unique_ptr<ICholeskySolver<double>> create_solver<double>(
    SolverBackend backend, const AppConfig& config);
template std::unique_ptr<ICholeskySolver<long double>> create_solver<long double>(
    SolverBackend backend, const AppConfig& config);

}  
