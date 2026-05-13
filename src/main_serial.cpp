#include <exception>
#include <iostream>
#include <optional>

#include "cholesky/cli.hpp"
#include "cholesky/io.hpp"
#include "cholesky/reporting.hpp"
#include "cholesky/solver_names.hpp"
#include "cholesky/solver_registry.hpp"
#include "cholesky/spd_generator.hpp"

namespace {


cholesky::StorageLayout requested_layout(const cholesky::CommandLineOptions& options) {
    return options.layout.value_or(cholesky::StorageLayout::RowMajor);
}

cholesky::TriangleMode requested_triangle(const cholesky::CommandLineOptions& options) {
    return options.triangle.value_or(cholesky::TriangleMode::Lower);
}

cholesky::SolverBackend requested_backend(const cholesky::CommandLineOptions& options) {
    return options.backend.value_or(cholesky::SolverBackend::SerialNaive);
}


void validate_serial_options(const cholesky::CommandLineOptions& options) {
    if (options.backend.has_value() &&
        options.backend.value() != cholesky::SolverBackend::SerialNaive &&
        options.backend.value() != cholesky::SolverBackend::SerialMkl) {
        throw std::runtime_error(
            "Current serial executable only supports --backend serial_naive or serial_mkl.");
    }
    if (options.custom_variant.has_value()) {
        throw std::runtime_error("--variant is only valid for parallel_custom.");
    }
    if (options.block_size.has_value()) {
        throw std::runtime_error("Current serial executable does not support --block-size.");
    }
}


template <typename T>
std::pair<cholesky::Matrix<T>, std::optional<cholesky::Matrix<T>>> prepare_matrix(
    const cholesky::CommandLineOptions& options,
    const cholesky::AppConfig& config) {
    auto layout = requested_layout(options);
    if (options.input_path.has_value()) {
        return {cholesky::load_matrix_text<T>(options.input_path.value(), layout), std::nullopt};
    }
    if (options.n.has_value()) {
        cholesky::RandomSPDGenerator<T> generator(config);
        auto generated = generator.generate(options.n.value());
        return {generated.matrix.clone_as(layout), generated.expected_factor.clone_as(layout)};
    }
    throw std::runtime_error("Serial decomposer requires --input <file> or matrix size n.");
}


template <typename T>
std::optional<cholesky::Matrix<T>> orient_expected_factor(
    const std::optional<cholesky::Matrix<T>>& expected_factor,
    cholesky::TriangleMode triangle) {
    if (!expected_factor.has_value()) {
        return std::nullopt;
    }
    if (triangle == cholesky::TriangleMode::Lower) {
        return expected_factor;
    }
    return cholesky::transpose_matrix(expected_factor.value());
}


template <typename T>
int run_serial(const cholesky::CommandLineOptions& options, const cholesky::AppConfig& config) {
    auto [matrix, expected_factor] = prepare_matrix<T>(options, config);
    int warmup_runs = options.warmup_runs.value_or(0);
    int repeats = options.repeats.value_or(1);
    auto triangle = requested_triangle(options);
    auto backend = requested_backend(options);
    auto oriented_expected_factor = orient_expected_factor(expected_factor, triangle);
    cholesky::CholeskyRequest request;
    request.backend = backend;
    request.layout = matrix.layout();
    request.triangle = triangle;
    request.n = matrix.size();
    request.warmup_runs = warmup_runs;
    request.benchmark_repeats = repeats;

    std::cout << "Serial Cholesky input n=" << matrix.size()
              << ", numeric_type=" << cholesky::numeric_kind_name(config.numeric_kind)
              << ", backend=" << cholesky::solver_backend_name(backend)
              << ", layout=" << cholesky::storage_layout_name(matrix.layout())
              << ", triangle=" << cholesky::triangle_mode_name(triangle) << '\n';
    if (config.print_matrix) {
        cholesky::print_named_matrix("Input matrix A:", matrix, config);
    }

    auto solver = cholesky::create_solver<T>(backend, config);
    for (int warmup = 0; warmup < warmup_runs; ++warmup) {
        auto warmup_report = solver->decompose(
            matrix, request, oriented_expected_factor ? &oriented_expected_factor.value() : nullptr);
        if (!warmup_report.success) {
            throw std::runtime_error("Serial warm-up failed: " + warmup_report.error);
        }
    }
    cholesky::DecompositionReport<T> report;
    double compute_sum = 0.0;
    double total_sum = 0.0;
    double kernel_sum = 0.0;
    double validation_sum = 0.0;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        auto current_report = solver->decompose(
            matrix, request, oriented_expected_factor ? &oriented_expected_factor.value() : nullptr);
        if (!current_report.success) {
            report = current_report;
            break;
        }
        report = current_report;
        compute_sum += current_report.metrics.compute_ms;
        total_sum += current_report.metrics.total_ms;
        kernel_sum += current_report.metrics.kernel_ms;
        validation_sum += current_report.metrics.validation_ms;
    }
    report.backend_name = cholesky::solver_backend_name(backend);
    if (report.success) {
        report.metrics.compute_ms = compute_sum / repeats;
        report.metrics.total_ms = total_sum / repeats;
        report.metrics.kernel_ms = kernel_sum / repeats;
        report.metrics.validation_ms = validation_sum / repeats;
    }
    cholesky::print_decomposition_summary("Serial Cholesky summary:", report, config);
    if (report.success && config.print_factor) {
        std::string factor_title = triangle == cholesky::TriangleMode::Lower
                                       ? "Serial lower factor L:"
                                       : "Serial upper factor U:";
        cholesky::print_named_matrix(factor_title, report.factor, config);
    }

    if (config.save_outputs) {
        cholesky::maybe_save_matrix(matrix, config.output_dir + "/serial_input_matrix.txt", config);
        if (report.success) {
            std::string default_factor_path = triangle == cholesky::TriangleMode::Lower
                                                  ? config.output_dir + "/serial_factor_lower.txt"
                                                  : config.output_dir + "/serial_factor_upper.txt";
            std::string factor_path = options.output_path.value_or(default_factor_path);
            cholesky::maybe_save_matrix(report.factor, factor_path, config);
            std::cout << "Saved serial factor to: " << factor_path << '\n';
        }
    }
    return report.success ? 0 : 1;
}

}  


int main(int argc, char** argv) {
    try {
        auto options = cholesky::parse_command_line(argc, argv, cholesky::ProgramMode::Serial);
        if (options.help) {
            std::cout << cholesky::usage_for(cholesky::ProgramMode::Serial) << '\n';
            return 0;
        }
        validate_serial_options(options);

        cholesky::AppConfig config = cholesky::load_app_config(options.config_path);
        switch (config.numeric_kind) {
            case cholesky::NumericKind::Int:
                return run_serial<int>(options, config);
            case cholesky::NumericKind::Float:
                return run_serial<float>(options, config);
            case cholesky::NumericKind::Double:
                return run_serial<double>(options, config);
            case cholesky::NumericKind::LongDouble:
                return run_serial<long double>(options, config);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Serial decomposer failed: " << ex.what() << '\n';
        return 1;
    }
    return 1;
}
