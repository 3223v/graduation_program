#include "cholesky/app_config.hpp"

#include <algorithm>
#include <cctype>
#include <fstream>
#include <stdexcept>
#include <string>

namespace cholesky {

namespace {


std::string trim(std::string value) {
    auto not_space = [](unsigned char ch) { return !std::isspace(ch); };
    value.erase(value.begin(), std::find_if(value.begin(), value.end(), not_space));
    value.erase(std::find_if(value.rbegin(), value.rend(), not_space).base(), value.end());
    return value;
}


bool parse_bool(const std::string& value) {
    if (value == "true" || value == "1" || value == "yes") {
        return true;
    }
    if (value == "false" || value == "0" || value == "no") {
        return false;
    }
    throw std::runtime_error("Invalid boolean value: " + value);
}


NumericKind parse_numeric_kind(const std::string& value) {
    if (value == "int") {
        return NumericKind::Int;
    }
    if (value == "float") {
        return NumericKind::Float;
    }
    if (value == "double") {
        return NumericKind::Double;
    }
    if (value == "long_double" || value == "long double") {
        return NumericKind::LongDouble;
    }
    throw std::runtime_error("Unsupported numeric_type: " + value);
}

}  


AppConfig load_app_config(const std::string& path) {
    AppConfig config;
    std::ifstream in(path);
    if (!in) {
        throw std::runtime_error("Unable to open config file: " + path);
    }

    std::string line;
    std::size_t line_number = 0;
    while (std::getline(in, line)) {
        ++line_number;
        std::string trimmed = trim(line);
        if (trimmed.empty() || trimmed[0] == '#') {
            continue;
        }

        auto separator = trimmed.find('=');
        if (separator == std::string::npos) {
            throw std::runtime_error("Invalid config line " + std::to_string(line_number));
        }

        std::string key = trim(trimmed.substr(0, separator));
        std::string value = trim(trimmed.substr(separator + 1));

        if (key == "numeric_type") {
            config.numeric_kind = parse_numeric_kind(value);
        } else if (key == "random_seed") {
            config.random_seed = static_cast<unsigned int>(std::stoul(value));
        } else if (key == "print_matrix") {
            config.print_matrix = parse_bool(value);
        } else if (key == "print_factor") {
            config.print_factor = parse_bool(value);
        } else if (key == "print_expected_factor") {
            config.print_expected_factor = parse_bool(value);
        } else if (key == "print_validation_details") {
            config.print_validation_details = parse_bool(value);
        } else if (key == "save_outputs") {
            config.save_outputs = parse_bool(value);
        } else if (key == "output_dir") {
            config.output_dir = value;
        } else if (key == "validation_tolerance") {
            config.validation_tolerance = std::stold(value);
        } else if (key == "print_precision") {
            config.print_precision = std::stoi(value);
        } else if (key == "benchmark_repeats") {
            config.benchmark_repeats = std::stoi(value);
        } else if (key == "diagonal_shift") {
            config.diagonal_shift = std::stold(value);
        } else if (key == "int_offdiag_min") {
            config.int_offdiag_min = std::stoi(value);
        } else if (key == "int_offdiag_max") {
            config.int_offdiag_max = std::stoi(value);
        } else if (key == "int_diag_min") {
            config.int_diag_min = std::stoi(value);
        } else if (key == "int_diag_max") {
            config.int_diag_max = std::stoi(value);
        } else if (key == "float_offdiag_min") {
            config.float_offdiag_min = std::stold(value);
        } else if (key == "float_offdiag_max") {
            config.float_offdiag_max = std::stold(value);
        } else if (key == "float_diag_min") {
            config.float_diag_min = std::stold(value);
        } else if (key == "float_diag_max") {
            config.float_diag_max = std::stold(value);
        } else {
            throw std::runtime_error("Unknown config key: " + key);
        }
    }

    return config;
}

}  
