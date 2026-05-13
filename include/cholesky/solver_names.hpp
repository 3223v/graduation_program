#pragma once

#include <algorithm>
#include <cctype>
#include <stdexcept>
#include <string>

#include "cholesky/types.hpp"

namespace cholesky {

namespace detail {


inline std::string normalize_cli_token(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char ch) { return static_cast<char>(std::tolower(ch)); });
    std::replace(value.begin(), value.end(), '-', '_');
    return value;
}

}  


inline std::string storage_layout_name(StorageLayout layout) {
    switch (layout) {
        case StorageLayout::RowMajor:
            return "row_major";
        case StorageLayout::ColumnMajor:
            return "col_major";
    }
    return "unknown";
}


inline std::string triangle_mode_name(TriangleMode mode) {
    switch (mode) {
        case TriangleMode::Lower:
            return "lower";
        case TriangleMode::Upper:
            return "upper";
    }
    return "unknown";
}


inline std::string solver_backend_name(SolverBackend backend) {
    switch (backend) {
        case SolverBackend::SerialNaive:
            return "serial_naive";
        case SolverBackend::SerialMkl:
            return "serial_mkl";
        case SolverBackend::ParallelCusolver:
            return "parallel_cusolver";
        case SolverBackend::ParallelCublas:
            return "parallel_cublas";
        case SolverBackend::ParallelCustom:
            return "parallel_custom";
    }
    return "unknown";
}


inline std::string custom_variant_name(CustomVariant variant) {
    switch (variant) {
        case CustomVariant::ColumnParallel:
            return "column_parallel";
        case CustomVariant::Blocked:
            return "blocked";
        case CustomVariant::RankUpdate:
            return "rank_update";
        case CustomVariant::Recursive:
            return "recursive";
    }
    return "unknown";
}


inline StorageLayout parse_storage_layout(const std::string& token) {
    std::string value = detail::normalize_cli_token(token);
    if (value == "row_major" || value == "row") {
        return StorageLayout::RowMajor;
    }
    if (value == "col_major" || value == "column_major" || value == "col" || value == "column") {
        return StorageLayout::ColumnMajor;
    }
    throw std::runtime_error("Unsupported --layout value: " + token);
}


inline TriangleMode parse_triangle_mode(const std::string& token) {
    std::string value = detail::normalize_cli_token(token);
    if (value == "lower" || value == "l") {
        return TriangleMode::Lower;
    }
    if (value == "upper" || value == "u") {
        return TriangleMode::Upper;
    }
    throw std::runtime_error("Unsupported --triangle value: " + token);
}


inline SolverBackend parse_solver_backend(const std::string& token) {
    std::string value = detail::normalize_cli_token(token);
    if (value == "serial_naive" || value == "naive") {
        return SolverBackend::SerialNaive;
    }
    if (value == "serial_mkl" || value == "mkl") {
        return SolverBackend::SerialMkl;
    }
    if (value == "parallel_cusolver" || value == "cusolver") {
        return SolverBackend::ParallelCusolver;
    }
    if (value == "parallel_cublas" || value == "cublas") {
        return SolverBackend::ParallelCublas;
    }
    if (value == "parallel_custom" || value == "custom") {
        return SolverBackend::ParallelCustom;
    }
    throw std::runtime_error("Unsupported --backend value: " + token);
}


inline CustomVariant parse_custom_variant(const std::string& token) {
    std::string value = detail::normalize_cli_token(token);
    if (value == "column_parallel" || value == "column" || value == "col") {
        return CustomVariant::ColumnParallel;
    }
    if (value == "blocked" || value == "block") {
        return CustomVariant::Blocked;
    }
    if (value == "rank_update" || value == "rank") {
        return CustomVariant::RankUpdate;
    }
    if (value == "recursive" || value == "recurse") {
        return CustomVariant::Recursive;
    }
    throw std::runtime_error("Unsupported --variant value: " + token);
}

}  
