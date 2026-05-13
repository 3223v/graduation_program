#pragma once

#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace cholesky {

enum class StorageLayout {
    RowMajor,
    ColumnMajor
};

enum class TriangleMode {
    Lower,
    Upper
};

enum class SolverBackend {
    SerialNaive,
    SerialMkl,
    ParallelCusolver,
    ParallelCublas,
    ParallelCustom
};

enum class CustomVariant {
    ColumnParallel,
    Blocked,
    RankUpdate,
    Recursive
};

enum class NumericKind {
    Int,
    Float,
    Double,
    LongDouble
};

inline std::string numeric_kind_name(NumericKind kind) {
    switch (kind) {
        case NumericKind::Int:
            return "int";
        case NumericKind::Float:
            return "float";
        case NumericKind::Double:
            return "double";
        case NumericKind::LongDouble:
            return "long double";
    }
    return "unknown";
}

template <typename T>
struct ComputeType {
    using type = std::conditional_t<std::is_integral_v<T>, long double, T>;
};

template <typename T>
using ComputeTypeT = typename ComputeType<T>::type;

template <typename T>
constexpr bool is_supported_numeric_v =
    std::is_same_v<T, int> || std::is_same_v<T, float> || std::is_same_v<T, double> ||
    std::is_same_v<T, long double>;

template <typename To, typename From>
To numeric_cast(From value) {
    if constexpr (std::is_integral_v<To>) {
        long double rounded = std::llround(static_cast<long double>(value));
        long double min_value = static_cast<long double>(std::numeric_limits<To>::min());
        long double max_value = static_cast<long double>(std::numeric_limits<To>::max());
        if (rounded < min_value || rounded > max_value) {
            throw std::overflow_error("numeric_cast overflow for integral target type");
        }
        return static_cast<To>(rounded);
    } else {
        return static_cast<To>(value);
    }
}

template <typename T>
long double default_validation_tolerance() {
    if constexpr (std::is_same_v<T, float>) {
        return 1e-4L;
    } else if constexpr (std::is_same_v<T, double>) {
        return 1e-10L;
    } else if constexpr (std::is_same_v<T, long double>) {
        return 1e-12L;
    } else {
        return 1e-9L;
    }
}

inline std::string format_long_double(long double value, int precision = 6) {
    std::ostringstream oss;
    oss.setf(std::ios::fixed);
    oss.precision(precision);
    oss << static_cast<double>(value);
    return oss.str();
}

}  
