#pragma once

#include <optional>
#include <string>

#include "cholesky/types.hpp"

namespace cholesky {


enum class ProgramMode {
    Generator,
    Serial,
    Parallel,
    Benchmark
};


struct CommandLineOptions {
    std::optional<std::size_t> n;
    std::optional<std::string> input_path;
    std::optional<std::string> output_path;
    std::string config_path = "config.txt";
    std::optional<SolverBackend> backend;
    std::optional<StorageLayout> layout;
    std::optional<TriangleMode> triangle;
    std::optional<CustomVariant> custom_variant;
    std::optional<int> warmup_runs;
    std::optional<int> repeats;
    std::optional<int> block_size;
    bool help = false;
};


CommandLineOptions parse_command_line(int argc, char** argv, ProgramMode mode);

std::string usage_for(ProgramMode mode);

}  
