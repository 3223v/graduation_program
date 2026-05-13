#pragma once

#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

#include "cholesky/matrix.hpp"

namespace cholesky {


template <typename T>
void save_matrix_text(const Matrix<T>& matrix, const std::string& path, int precision) {
    std::filesystem::path file_path(path);
    if (file_path.has_parent_path()) {
        std::filesystem::create_directories(file_path.parent_path());
    }

    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Unable to open file for writing: " + path);
    }

    out << matrix.size() << '\n';
    out.setf(std::ios::fixed);
    out.precision(precision);
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        for (std::size_t j = 0; j < matrix.size(); ++j) {
            out << matrix(i, j);
            if (j + 1 < matrix.size()) {
                out << ' ';
            }
        }
        out << '\n';
    }
}


template <typename T>
Matrix<T> load_matrix_text(const std::string& path,
                           StorageLayout layout = StorageLayout::RowMajor) {
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Unable to open matrix file: " + path);
    }

    std::size_t size = 0;
    in >> size;
    if (!in || size == 0) {
        throw std::runtime_error("Invalid matrix file header: " + path);
    }

    Matrix<T> matrix(size, layout);
    for (std::size_t i = 0; i < size; ++i) {
        for (std::size_t j = 0; j < size; ++j) {
            long double value = 0.0L;
            in >> value;
            if (!in) {
                throw std::runtime_error("Invalid matrix body: " + path);
            }
            matrix(i, j) = numeric_cast<T>(value);
        }
    }
    return matrix;
}

}  
