#include <exception>
#include <iostream>

#include "cholesky/cli.hpp"
#include "cholesky/reporting.hpp"
#include "cholesky/solver_names.hpp"
#include "cholesky/spd_generator.hpp"

namespace {


cholesky::StorageLayout requested_layout(const cholesky::CommandLineOptions& options) {
    return options.layout.value_or(cholesky::StorageLayout::RowMajor);
}


void validate_generator_options(const cholesky::CommandLineOptions& options) {
    if (options.backend.has_value()) {
        throw std::runtime_error("Generator does not support --backend.");
    }
    if (options.triangle.has_value()) {
        throw std::runtime_error("Generator does not support --triangle.");
    }
    if (options.custom_variant.has_value()) {
        throw std::runtime_error("Generator does not support --variant.");
    }
    if (options.warmup_runs.has_value()) {
        throw std::runtime_error("Generator does not support --warmup.");
    }
    if (options.repeats.has_value()) {
        throw std::runtime_error("Generator does not support --repeats.");
    }
    if (options.block_size.has_value()) {
        throw std::runtime_error("Generator does not support --block-size.");
    }
}


template <typename T>
int run_generator(const cholesky::CommandLineOptions& options, const cholesky::AppConfig& config) {
    if (!options.n.has_value()) {
        throw std::runtime_error("Generator requires matrix size n.");
    }

    cholesky::RandomSPDGenerator<T> generator(config);
    auto generated = generator.generate(options.n.value());
    auto layout = requested_layout(options);
    auto matrix = generated.matrix.clone_as(layout);
    auto expected_factor = generated.expected_factor.clone_as(layout);

    std::cout << "Generated SPD matrix with n=" << options.n.value()
              << ", numeric_type=" << cholesky::numeric_kind_name(config.numeric_kind)
              << ", layout=" << cholesky::storage_layout_name(layout) << '\n';
    if (config.print_matrix) {
        cholesky::print_named_matrix("Generated matrix A:", matrix, config);
    }
    if (config.print_expected_factor) {
        cholesky::print_named_matrix("Expected lower factor L:", expected_factor, config);
    }

    std::string output_path =
        options.output_path.value_or(config.output_dir + "/generated_matrix.txt");
    cholesky::maybe_save_matrix(matrix, output_path, config);
    cholesky::maybe_save_matrix(expected_factor, config.output_dir + "/expected_factor.txt", config);
    if (config.save_outputs) {
        std::cout << "Saved generated matrix to: " << output_path << '\n';
    }
    return 0;
}

}  


int main(int argc, char** argv) {
    try {
        auto options = cholesky::parse_command_line(argc, argv, cholesky::ProgramMode::Generator);
        if (options.help) {
            std::cout << cholesky::usage_for(cholesky::ProgramMode::Generator) << '\n';
            return 0;
        }
        validate_generator_options(options);

        cholesky::AppConfig config = cholesky::load_app_config(options.config_path);
        switch (config.numeric_kind) {
            case cholesky::NumericKind::Int:
                return run_generator<int>(options, config);
            case cholesky::NumericKind::Float:
                return run_generator<float>(options, config);
            case cholesky::NumericKind::Double:
                return run_generator<double>(options, config);
            case cholesky::NumericKind::LongDouble:
                return run_generator<long double>(options, config);
        }
    } catch (const std::exception& ex) {
        std::cerr << "Generator failed: " << ex.what() << '\n';
        return 1;
    }
    return 1;
}
