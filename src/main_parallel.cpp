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

cholesky::SolverBackend requested_backend(const cholesky::CommandLineOptions& options) {
    return options.backend.value_or(cholesky::SolverBackend::ParallelCustom);
}

cholesky::CustomVariant requested_variant(const cholesky::CommandLineOptions& options) {
    return options.custom_variant.value_or(cholesky::CustomVariant::ColumnParallel);
}


void validate_parallel_options(const cholesky::CommandLineOptions& options) {
    auto backend = requested_backend(options);
    if (!cholesky::solver_backend_is_parallel(backend)) {
        throw std::runtime_error("Parallel executable only supports parallel backends.");
    }
    if (!cholesky::solver_backend_supports_triangle(backend, cholesky::TriangleMode::Lower) ||
        (options.triangle.has_value() &&
         !cholesky::solver_backend_supports_triangle(backend, options.triangle.value()))) {
        throw std::runtime_error("Selected parallel backend does not support the requested triangle mode.");
    }
    if (options.custom_variant.has_value() &&
        backend != cholesky::SolverBackend::ParallelCustom) {
        throw std::runtime_error("--variant is only valid for parallel_custom.");
    }
    if (backend == cholesky::SolverBackend::ParallelCustom &&
        !cholesky::solver_backend_supports_variant(backend, requested_variant(options))) {
        throw std::runtime_error("The requested --variant is not registered for parallel_custom.");
    }
    if (options.block_size.has_value() &&
        backend != cholesky::SolverBackend::ParallelCublas &&
        backend != cholesky::SolverBackend::ParallelCustom) {
        throw std::runtime_error("--block-size is only valid for parallel_cublas or parallel_custom.");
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
    throw std::runtime_error("Parallel decomposer requires --input <file> or matrix size n.");
}


template <typename T>
int run_parallel(const cholesky::CommandLineOptions& options, const cholesky::AppConfig& config) {
    auto [matrix, expected_factor] = prepare_matrix<T>(options, config);
    int warmup_runs = options.warmup_runs.value_or(0);
    int repeats = options.repeats.value_or(1);
    auto backend = requested_backend(options);
    auto variant = requested_variant(options);
    cholesky::CholeskyRequest request;
    request.backend = backend;
    request.layout = matrix.layout();
    request.triangle = cholesky::TriangleMode::Lower;
    request.custom_variant = variant;
    request.n = matrix.size();
    request.warmup_runs = warmup_runs;
    request.benchmark_repeats = repeats;
    request.block_size = options.block_size.value_or(0);

    std::cout << "Parallel CUDA Cholesky input n=" << matrix.size()
              << ", numeric_type=" << cholesky::numeric_kind_name(config.numeric_kind)
              << ", backend=" << cholesky::solver_backend_name(backend)
              << ", layout=" << cholesky::storage_layout_name(matrix.layout())
              << ", triangle=lower"
              << " (device compute uses float/double)" << '\n';
    if (config.print_matrix) {
        cholesky::print_named_matrix("Input matrix A:", matrix, config);
    }

    auto solver = cholesky::create_solver<T>(backend, config);
    for (int warmup = 0; warmup < warmup_runs; ++warmup) {
        auto warmup_report =
            solver->decompose(matrix, request, expected_factor ? &expected_factor.value() : nullptr);
        if (!warmup_report.success) {
            throw std::runtime_error("Parallel warm-up failed: " + warmup_report.error);
        }
    }
    cholesky::DecompositionReport<T> report;
    double compute_sum = 0.0;
    double total_sum = 0.0;
    double kernel_sum = 0.0;
    double validation_sum = 0.0;
    for (int repeat = 0; repeat < repeats; ++repeat) {
        auto current_report =
            solver->decompose(matrix, request, expected_factor ? &expected_factor.value() : nullptr);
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
    if (backend == cholesky::SolverBackend::ParallelCustom) {
        report.variant_name = cholesky::custom_variant_name(variant);
    }
    if (report.success) {
        report.metrics.compute_ms = compute_sum / repeats;
        report.metrics.total_ms = total_sum / repeats;
        report.metrics.kernel_ms = kernel_sum / repeats;
        report.metrics.validation_ms = validation_sum / repeats;
    }
    cholesky::print_decomposition_summary("Parallel CUDA Cholesky summary:", report, config);
    if (report.success && config.print_factor) {
        cholesky::print_named_matrix("Parallel lower factor L:", report.factor, config);
    }

    if (config.save_outputs) {
        cholesky::maybe_save_matrix(matrix, config.output_dir + "/parallel_input_matrix.txt", config);
        if (report.success) {
            std::string factor_path = options.output_path.value_or(config.output_dir + "/parallel_factor.txt");
            cholesky::maybe_save_matrix(report.factor, factor_path, config);
            std::cout << "Saved parallel factor to: " << factor_path << '\n';
        }
    }
    return report.success ? 0 : 1;
}

}  


int main(int argc, char** argv) {
    try {
        auto options = cholesky::parse_command_line(argc, argv, cholesky::ProgramMode::Parallel);
        if (options.help) {
            std::cout << cholesky::usage_for(cholesky::ProgramMode::Parallel) << '\n';
            return 0;
        }
        validate_parallel_options(options);

        cholesky::AppConfig config = cholesky::load_app_config(options.config_path);
        switch (config.numeric_kind) {
            case cholesky::NumericKind::Int:
                return run_parallel<int>(options, config);
            case cholesky::NumericKind::Float:
                return run_parallel<float>(options, config);
            case cholesky::NumericKind::Double:
                return run_parallel<double>(options, config);
            case cholesky::NumericKind::LongDouble:
                return run_parallel<long double>(options, config);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Parallel decomposer failed: " << ex.what() << '\n';
        return 1;
    }
    return 1;
}
