#include "cholesky/cli.hpp"

#include <cctype>
#include <sstream>
#include <stdexcept>

#include "cholesky/solver_names.hpp"

namespace cholesky {

namespace {


bool is_unsigned_number(const std::string& value) {
    if (value.empty()) {
        return false;
    }
    for (char ch : value) {
        if (!std::isdigit(static_cast<unsigned char>(ch))) {
            return false;
        }
    }
    return true;
}


int parse_non_negative_int(const std::string& option_name, const std::string& value) {
    int parsed = std::stoi(value);
    if (parsed < 0) {
        throw std::runtime_error(option_name + " requires a non-negative value");
    }
    return parsed;
}


int parse_positive_int(const std::string& option_name, const std::string& value) {
    int parsed = std::stoi(value);
    if (parsed <= 0) {
        throw std::runtime_error(option_name + " requires a positive value");
    }
    return parsed;
}

}  


CommandLineOptions parse_command_line(int argc, char** argv, ProgramMode) {
    CommandLineOptions options;

    for (int index = 1; index < argc; ++index) {
        std::string argument = argv[index];
        if (argument == "--help" || argument == "-h") {
            options.help = true;
            return options;
        }
        if (argument == "--config") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--config requires a value");
            }
            options.config_path = argv[++index];
            continue;
        }
        if (argument == "--backend") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--backend requires a value");
            }
            options.backend = parse_solver_backend(argv[++index]);
            continue;
        }
        if (argument == "--layout") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--layout requires a value");
            }
            options.layout = parse_storage_layout(argv[++index]);
            continue;
        }
        if (argument == "--triangle") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--triangle requires a value");
            }
            options.triangle = parse_triangle_mode(argv[++index]);
            continue;
        }
        if (argument == "--variant") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--variant requires a value");
            }
            options.custom_variant = parse_custom_variant(argv[++index]);
            continue;
        }
        if (argument == "--warmup") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--warmup requires a value");
            }
            options.warmup_runs = parse_non_negative_int("--warmup", argv[++index]);
            continue;
        }
        if (argument == "--repeats") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--repeats requires a value");
            }
            options.repeats = parse_positive_int("--repeats", argv[++index]);
            continue;
        }
        if (argument == "--block-size") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--block-size requires a value");
            }
            options.block_size = parse_positive_int("--block-size", argv[++index]);
            continue;
        }
        if (argument == "--n") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--n requires a value");
            }
            options.n = static_cast<std::size_t>(std::stoull(argv[++index]));
            continue;
        }
        if (argument == "--input") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--input requires a value");
            }
            options.input_path = argv[++index];
            continue;
        }
        if (argument == "--output") {
            if (index + 1 >= argc) {
                throw std::runtime_error("--output requires a value");
            }
            options.output_path = argv[++index];
            continue;
        }

        if (!options.n.has_value() && is_unsigned_number(argument)) {
            options.n = static_cast<std::size_t>(std::stoull(argument));
        } else if (!options.input_path.has_value()) {
            options.input_path = argument;
        } else {
            throw std::runtime_error("Unexpected argument: " + argument);
        }
    }

    return options;
}


std::string usage_for(ProgramMode mode) {
    std::ostringstream oss;
    switch (mode) {
        case ProgramMode::Generator:
            oss << "Usage: spd_generator <n> [--config config.txt] [--output matrix.txt]"
                << " [--layout row_major|col_major]";
            break;
        case ProgramMode::Serial:
            oss << "Usage: cholesky_serial (--input matrix.txt | <n>) [--config config.txt]"
                << " [--backend serial_naive|serial_mkl] [--layout row_major|col_major]"
                << " [--triangle lower|upper] [--warmup N] [--repeats N]";
            break;
        case ProgramMode::Parallel:
            oss << "Usage: cholesky_parallel (--input matrix.txt | <n>) [--config config.txt]"
                << " [--backend parallel_cusolver|parallel_cublas|parallel_custom] [--layout row_major|col_major]"
                << " [--triangle lower|upper]"
                << " [--variant column_parallel|blocked|rank_update|recursive]"
                << " [--warmup N] [--repeats N] [--block-size N]";
            break;
        case ProgramMode::Benchmark:
            oss << "Usage: cholesky_benchmark <n> [--config config.txt]"
                << " [--backend serial_naive|serial_mkl|parallel_cusolver|parallel_cublas|parallel_custom]"
                << " [--layout row_major|col_major] [--triangle lower|upper]"
                << " [--variant column_parallel|blocked|rank_update|recursive]"
                << " [--warmup N] [--repeats N] [--block-size N]"
                << " [--output benchmark_records.csv]";
            break;
    }
    return oss.str();
}

}  
