#pragma once

#include <string>
#include <vector>

#include "cholesky/benchmark_record.hpp"

namespace cholesky {

void write_benchmark_records_csv(const std::string& path,
                                 const std::vector<BenchmarkRecord>& records);

}  
