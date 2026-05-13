#pragma once

#include <random>

#include "cholesky/app_config.hpp"
#include "cholesky/matrix.hpp"

namespace cholesky {


template <typename T>
struct GeneratedSPDMatrix {
    Matrix<T> matrix;
    Matrix<T> expected_factor;
};


template <typename T>
class RandomSPDGenerator {
public:
    explicit RandomSPDGenerator(const AppConfig& config)
        : config_(config) {}

    
    GeneratedSPDMatrix<T> generate(std::size_t size) const {
        using Compute = ComputeTypeT<T>;

        std::mt19937_64 engine(config_.random_seed);
        Matrix<Compute> lower(size, static_cast<Compute>(0));
        Matrix<Compute> matrix(size, static_cast<Compute>(0));

        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                lower(i, j) = generate_entry<Compute>(engine, i == j);
            }
        }

        for (std::size_t i = 0; i < size; ++i) {
            for (std::size_t j = 0; j <= i; ++j) {
                Compute sum = static_cast<Compute>(0);
                for (std::size_t k = 0; k <= std::min(i, j); ++k) {
                    sum += lower(i, k) * lower(j, k);
                }
                matrix(i, j) = sum;
                matrix(j, i) = sum;
            }
        }

        return {cast_matrix<T>(matrix), cast_matrix<T>(lower)};
    }

private:
    
    template <typename Compute>
    Compute generate_entry(std::mt19937_64& engine, bool diagonal) const {
        if constexpr (std::is_integral_v<T>) {
            std::uniform_int_distribution<int> distribution(
                diagonal ? config_.int_diag_min : config_.int_offdiag_min,
                diagonal ? config_.int_diag_max : config_.int_offdiag_max);
            Compute base = static_cast<Compute>(distribution(engine));
            return diagonal ? base + static_cast<Compute>(config_.diagonal_shift) : base;
        } else {
            std::uniform_real_distribution<double> distribution(
                diagonal ? static_cast<double>(config_.float_diag_min)
                         : static_cast<double>(config_.float_offdiag_min),
                diagonal ? static_cast<double>(config_.float_diag_max)
                         : static_cast<double>(config_.float_offdiag_max));
            Compute base = static_cast<Compute>(distribution(engine));
            return diagonal ? base + static_cast<Compute>(config_.diagonal_shift) : base;
        }
    }

    const AppConfig& config_;
};

}  
