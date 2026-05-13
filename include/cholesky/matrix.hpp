#pragma once

#include <algorithm>
#include <cstddef>
#include <iomanip>
#include <ostream>
#include <vector>

#include "cholesky/types.hpp"

namespace cholesky {


template <typename T>
class Matrix {
public:
    Matrix() = default;

    explicit Matrix(std::size_t size, StorageLayout layout = StorageLayout::RowMajor)
        : size_(size), layout_(layout), data_(size * size, T{}) {}

    
    Matrix(std::size_t size, T initial_value, StorageLayout layout = StorageLayout::RowMajor)
        : size_(size), layout_(layout), data_(size * size, initial_value) {}

    std::size_t size() const { return size_; }

    bool empty() const { return size_ == 0; }

    StorageLayout layout() const { return layout_; }

    bool is_row_major() const { return layout_ == StorageLayout::RowMajor; }

    bool is_column_major() const { return layout_ == StorageLayout::ColumnMajor; }

    T& operator()(std::size_t row, std::size_t col) {
        return data_.at(flat_index(row, col));
    }

    const T& operator()(std::size_t row, std::size_t col) const {
        return data_.at(flat_index(row, col));
    }

    std::vector<T>& data() { return data_; }

    const std::vector<T>& data() const { return data_; }

    T* raw_data() { return data_.data(); }

    const T* raw_data() const { return data_.data(); }

    Matrix<T> clone_as(StorageLayout target_layout) const {
        if (target_layout == layout_) {
            return *this;
        }
        
        Matrix<T> copy(size_, target_layout);
        for (std::size_t i = 0; i < size_; ++i) {
            for (std::size_t j = 0; j < size_; ++j) {
                copy(i, j) = (*this)(i, j);
            }
        }
            
        return copy;
    }

private:
    std::size_t flat_index(std::size_t row, std::size_t col) const {
        if (layout_ == StorageLayout::RowMajor) {
            return row * size_ + col;
        }
        return col * size_ + row;
    }

    std::size_t size_ = 0;
    StorageLayout layout_ = StorageLayout::RowMajor;
    std::vector<T> data_;
};

template <typename To, typename From>
Matrix<To> cast_matrix(const Matrix<From>& input) {
    Matrix<To> output(input.size(), input.layout());
    for (std::size_t i = 0; i < input.size(); ++i) {
        for (std::size_t j = 0; j < input.size(); ++j) {
            output(i, j) = numeric_cast<To>(input(i, j));
        }
    }
    return output;
}


template <typename T>
void zero_upper_triangle(Matrix<T>& matrix) {
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        for (std::size_t j = i + 1; j < matrix.size(); ++j) {
            matrix(i, j) = T{};
        }
    }
}


template <typename T>
void zero_lower_triangle(Matrix<T>& matrix) {
    for (std::size_t i = 1; i < matrix.size(); ++i) {
        for (std::size_t j = 0; j < i; ++j) {
            matrix(i, j) = T{};
        }
    }
}


template <typename T>
Matrix<T> reconstruct_from_lower(const Matrix<T>& lower) {
    Matrix<T> reconstructed(lower.size(), T{}, lower.layout());
    for (std::size_t i = 0; i < lower.size(); ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            T sum{};
            for (std::size_t k = 0; k <= std::min(i, j); ++k) {
                sum += lower(i, k) * lower(j, k);
            }
            reconstructed(i, j) = sum;
            reconstructed(j, i) = sum;
        }
    }
    return reconstructed;
}


template <typename T>
Matrix<T> reconstruct_from_upper(const Matrix<T>& upper) {
    Matrix<T> reconstructed(upper.size(), T{}, upper.layout());
    for (std::size_t i = 0; i < upper.size(); ++i) {
        for (std::size_t j = i; j < upper.size(); ++j) {
            T sum{};
            for (std::size_t k = 0; k <= std::min(i, j); ++k) {
                sum += upper(k, i) * upper(k, j);
            }
            reconstructed(i, j) = sum;
            reconstructed(j, i) = sum;
        }
    }
    return reconstructed;
}


template <typename T>
Matrix<T> transpose_matrix(const Matrix<T>& input) {
    Matrix<T> transposed(input.size(), input.layout());
    for (std::size_t i = 0; i < input.size(); ++i) {
        for (std::size_t j = 0; j < input.size(); ++j) {
            transposed(j, i) = input(i, j);
        }
    }
    return transposed;
}


template <typename T>
std::ostream& print_matrix(std::ostream& os, const Matrix<T>& matrix, int precision) {
    std::ios::fmtflags old_flags = os.flags();
    std::streamsize old_precision = os.precision();
    os.setf(std::ios::fixed);
    os << std::setprecision(precision);
    for (std::size_t i = 0; i < matrix.size(); ++i) {
        for (std::size_t j = 0; j < matrix.size(); ++j) {
            os << std::setw(12) << matrix(i, j);
            if (j + 1 < matrix.size()) {
                os << ' ';
            }
        }
        os << '\n';
    }
    os.flags(old_flags);
    os.precision(old_precision);
    return os;
}

}  
