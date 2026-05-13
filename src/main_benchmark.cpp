#include <exception>
#include <iostream>
#include <optional>
#include <string>
#include <vector>

#include "cholesky/benchmark_record.hpp"
#include "cholesky/cli.hpp"
#include "cholesky/csv_writer.hpp"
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


cholesky::CustomVariant requested_variant(const cholesky::CommandLineOptions& options) {
    return options.custom_variant.value_or(cholesky::CustomVariant::ColumnParallel);
}


std::vector<cholesky::SolverBackend> benchmark_backends(const cholesky::CommandLineOptions& options) {
    if (!options.backend.has_value()) {
        return {cholesky::SolverBackend::SerialNaive, cholesky::SolverBackend::ParallelCustom};
    }
    if (options.backend.value() == cholesky::SolverBackend::SerialNaive) {
        return {cholesky::SolverBackend::SerialNaive};
    }
    return {cholesky::SolverBackend::SerialNaive, options.backend.value()};
}


void validate_benchmark_options(const cholesky::CommandLineOptions& options) {
    auto triangle = requested_triangle(options);
    auto selected_backend = options.backend.value_or(cholesky::SolverBackend::ParallelCustom);

    if (options.block_size.has_value()) {
        bool valid = false;
        for (auto backend : benchmark_backends(options)) {
            if (backend == cholesky::SolverBackend::ParallelCublas ||
                backend == cholesky::SolverBackend::ParallelCustom) {
                valid = true;
            }
        }
        if (!valid) {
            throw std::runtime_error("--block-size is only valid for parallel_cublas or parallel_custom.");
        }
    }

    if (options.custom_variant.has_value() &&
        selected_backend != cholesky::SolverBackend::ParallelCustom) {
        throw std::runtime_error("--variant is only valid when the selected benchmark backend is parallel_custom.");
    }

    if (selected_backend == cholesky::SolverBackend::ParallelCustom &&
        !cholesky::solver_backend_supports_variant(cholesky::SolverBackend::ParallelCustom,
                                                   requested_variant(options))) {
        throw std::runtime_error("The requested --variant is not registered for parallel_custom.");
    }

    for (auto backend : benchmark_backends(options)) {
        if (!cholesky::solver_backend_supports_triangle(backend, triangle)) {
            throw std::runtime_error(
                "Selected benchmark backend set does not support the requested triangle mode.");
        }
    }
}


template <typename T>
std::optional<cholesky::Matrix<T>> orient_expected_factor(
    const cholesky::Matrix<T>& expected_factor,
    cholesky::TriangleMode triangle) {
    if (triangle == cholesky::TriangleMode::Lower) {
        return expected_factor;
    }
    return cholesky::transpose_matrix(expected_factor);
}


template <typename T>
struct BackendSummary {
    cholesky::SolverBackend backend = cholesky::SolverBackend::SerialNaive;
    cholesky::DecompositionReport<T> report;
};

template <typename T>
cholesky::BenchmarkRecord make_record(const cholesky::CholeskyRequest& request,
                                      const cholesky::DecompositionReport<T>& report,
                                      int repeat_index) {
    cholesky::BenchmarkRecord record;
    record.backend = report.backend_name.empty() ? cholesky::solver_backend_name(request.backend)
                                                 : report.backend_name;
    record.variant = report.variant_name;
    record.layout = cholesky::storage_layout_name(request.layout);
    record.triangle = cholesky::triangle_mode_name(request.triangle);
    record.n = request.n;
    record.repeat_index = repeat_index;
    record.success = report.success;
    record.total_ms = report.metrics.total_ms;
    record.compute_ms = report.metrics.compute_ms;
    record.kernel_ms = report.metrics.kernel_ms;
    record.h2d_ms = report.metrics.host_to_device_ms;
    record.d2h_ms = report.metrics.device_to_host_ms;
    record.validation_ms = report.metrics.validation_ms;
    record.max_abs_error = static_cast<double>(
        report.factor_validation.expected_factor_max_abs.value_or(
            report.factor_validation.reconstruction_max_abs));
    record.strategy = report.strategy;
    record.strategy_summary = report.strategy_summary;
    record.error = report.error;
    return record;
}


template <typename T>
int run_benchmark(const cholesky::CommandLineOptions& options, const cholesky::AppConfig& config) {
    if (!options.n.has_value()) {
        throw std::runtime_error("Benchmark requires matrix size n.");
    }

    auto layout = requested_layout(options);
    auto triangle = requested_triangle(options);
    auto variant = requested_variant(options);
    int warmup_runs = options.warmup_runs.value_or(0);
    int repeats = options.repeats.value_or(std::max(config.benchmark_repeats, 1));

    cholesky::RandomSPDGenerator<T> generator(config);
    auto generated = generator.generate(options.n.value());
    auto matrix = generated.matrix.clone_as(layout);
    auto expected_factor = generated.expected_factor.clone_as(layout);
    auto oriented_expected_factor = orient_expected_factor(expected_factor, triangle);
    const auto backends = benchmark_backends(options);

    std::cout << "Benchmark n=" << options.n.value()
              << ", numeric_type=" << cholesky::numeric_kind_name(config.numeric_kind)
              << ", layout=" << cholesky::storage_layout_name(layout)
              << ", triangle=" << cholesky::triangle_mode_name(triangle) << '\n';
    if (config.print_matrix) {
        cholesky::print_named_matrix("Generated matrix A:", matrix, config);
    }
    if (config.print_expected_factor) {
        std::string title = triangle == cholesky::TriangleMode::Lower
                                ? "Ground-truth lower factor L:"
                                : "Ground-truth upper factor U:";
        cholesky::print_named_matrix(title, oriented_expected_factor.value(), config);
    }

    std::vector<cholesky::BenchmarkRecord> records;
    std::vector<BackendSummary<T>> summaries;
    summaries.reserve(backends.size());

    for (auto backend : backends) {
        auto solver = cholesky::create_solver<T>(backend, config);
        cholesky::CholeskyRequest request;
        request.backend = backend;
        request.layout = layout;
        request.triangle = triangle;
        request.custom_variant = variant;
        request.n = matrix.size();
        request.warmup_runs = warmup_runs;
        request.benchmark_repeats = repeats;
        request.block_size = options.block_size.value_or(0);

        for (int warmup = 0; warmup < warmup_runs; ++warmup) {
            auto warmup_report = solver->decompose(
                matrix, request, oriented_expected_factor ? &oriented_expected_factor.value() : nullptr);
            if (!warmup_report.success) {
                cholesky::print_decomposition_summary("Benchmark warm-up failed:", warmup_report, config);
                return 1;
            }
        }

        BackendSummary<T> summary;
        summary.backend = backend;
        double compute_sum = 0.0;
        double total_sum = 0.0;
        double kernel_sum = 0.0;
        double h2d_sum = 0.0;
        double d2h_sum = 0.0;
        double validation_sum = 0.0;

        for (int repeat = 0; repeat < repeats; ++repeat) {
            auto report = solver->decompose(
                matrix, request, oriented_expected_factor ? &oriented_expected_factor.value() : nullptr);
            records.push_back(make_record(request, report, repeat));
            if (!report.success) {
                cholesky::print_decomposition_summary("Benchmark run failed:", report, config);
                return 1;
            }

            summary.report = report;
            compute_sum += report.metrics.compute_ms;
            total_sum += report.metrics.total_ms;
            kernel_sum += report.metrics.kernel_ms;
            h2d_sum += report.metrics.host_to_device_ms;
            d2h_sum += report.metrics.device_to_host_ms;
            validation_sum += report.metrics.validation_ms;
        }

        summary.report.metrics.compute_ms = compute_sum / repeats;
        summary.report.metrics.total_ms = total_sum / repeats;
        summary.report.metrics.kernel_ms = kernel_sum / repeats;
        summary.report.metrics.host_to_device_ms = h2d_sum / repeats;
        summary.report.metrics.device_to_host_ms = d2h_sum / repeats;
        summary.report.metrics.validation_ms = validation_sum / repeats;
        summaries.push_back(summary);
    }

    const BackendSummary<T>* serial_baseline = nullptr;
    for (const auto& summary : summaries) {
        if (summary.backend == cholesky::SolverBackend::SerialNaive) {
            serial_baseline = &summary;
            break;
        }
    }

    for (const auto& summary : summaries) {
        std::string title = summary.report.backend_name + " summary:";
        cholesky::print_decomposition_summary(title, summary.report, config);
        if (config.print_factor) {
            std::string factor_title = triangle == cholesky::TriangleMode::Lower
                                           ? summary.report.backend_name + " factor L:"
                                           : summary.report.backend_name + " factor U:";
            cholesky::print_named_matrix(factor_title, summary.report.factor, config);
        }
    }

    std::cout << "Benchmark metrics:" << '\n';
    std::cout << "  warmup_runs: " << warmup_runs << '\n';
    std::cout << "  repeats: " << repeats << '\n';
    for (const auto& summary : summaries) {
        std::cout << "  " << summary.report.backend_name
                  << "_factorization_ms_avg: " << summary.report.metrics.compute_ms << '\n';
        std::cout << "  " << summary.report.backend_name
                  << "_end_to_end_ms_avg: " << summary.report.metrics.total_ms << '\n';
        if (summary.report.metrics.kernel_ms > 0.0) {
            std::cout << "  " << summary.report.backend_name
                      << "_kernel_ms_avg: " << summary.report.metrics.kernel_ms << '\n';
        }
    }

    if (serial_baseline != nullptr) {
        for (const auto& summary : summaries) {
            if (summary.backend == cholesky::SolverBackend::SerialNaive) {
                continue;
            }
            double speedup = summary.report.metrics.compute_ms > 0.0
                                 ? serial_baseline->report.metrics.compute_ms /
                                       summary.report.metrics.compute_ms
                                 : 0.0;
            long double factor_diff = cholesky::max_factor_difference(
                serial_baseline->report.factor, summary.report.factor);
            std::cout << "  speedup_vs_serial_naive(" << summary.report.backend_name
                      << "): " << speedup << '\n';
            std::cout << "  max_abs_diff(serial_naive," << summary.report.backend_name
                      << "): " << static_cast<double>(factor_diff) << '\n';
        }
    }

    if (config.save_outputs) {
        cholesky::maybe_save_matrix(matrix, config.output_dir + "/benchmark_matrix.txt", config);
        cholesky::maybe_save_matrix(
            oriented_expected_factor.value(), config.output_dir + "/benchmark_expected_factor.txt", config);
        for (const auto& summary : summaries) {
            std::string factor_path =
                config.output_dir + "/benchmark_" + summary.report.backend_name + "_factor.txt";
            cholesky::maybe_save_matrix(summary.report.factor, factor_path, config);
        }
    }

    if (options.output_path.has_value() || config.save_outputs) {
        std::string csv_path =
            options.output_path.value_or(config.output_dir + "/benchmark_records.csv");
        cholesky::write_benchmark_records_csv(csv_path, records);
        std::cout << "Saved benchmark records CSV to: " << csv_path << '\n';
    }

    return 0;
}

}  


int main(int argc, char** argv) {
    try {
        auto options = cholesky::parse_command_line(argc, argv, cholesky::ProgramMode::Benchmark);
        if (options.help) {
            std::cout << cholesky::usage_for(cholesky::ProgramMode::Benchmark) << '\n';
            return 0;
        }
        validate_benchmark_options(options);

        cholesky::AppConfig config = cholesky::load_app_config(options.config_path);
        switch (config.numeric_kind) {
            case cholesky::NumericKind::Int:
                return run_benchmark<int>(options, config);
            case cholesky::NumericKind::Float:
                return run_benchmark<float>(options, config);
            case cholesky::NumericKind::Double:
                return run_benchmark<double>(options, config);
            case cholesky::NumericKind::LongDouble:
                return run_benchmark<long double>(options, config);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Benchmark failed: " << ex.what() << '\n';
        return 1;
    }
    return 1;
}
