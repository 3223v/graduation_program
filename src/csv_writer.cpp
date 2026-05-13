#include "cholesky/csv_writer.hpp"

#include <filesystem>
#include <fstream>
#include <stdexcept>

namespace cholesky {

namespace {


std::string escape_csv(std::string value) {
    bool needs_quotes = value.find_first_of(",\"\n\r") != std::string::npos;
    if (!needs_quotes) {
        return value;
    }

    std::string escaped;
    escaped.reserve(value.size() + 2);
    escaped.push_back('"');
    for (char ch : value) {
        if (ch == '"') {
            escaped.push_back('"');
        }
        escaped.push_back(ch);
    }
    escaped.push_back('"');
    return escaped;
}

}  


void write_benchmark_records_csv(const std::string& path,
                                 const std::vector<BenchmarkRecord>& records) {
    std::filesystem::path file_path(path);
    if (file_path.has_parent_path()) {
        std::filesystem::create_directories(file_path.parent_path());
    }

    std::ofstream out(path);
    if (!out) {
        throw std::runtime_error("Unable to open CSV file for writing: " + path);
    }

    out << "backend,variant,layout,triangle,n,repeat_index,success,total_ms,compute_ms,kernel_ms,"
           "h2d_ms,d2h_ms,validation_ms,max_abs_error,"
           "requested_block_size,effective_block_size,auto_block_size,panel_policy,rank_update_policy,"
           "local_factor_calls,panel_device_calls,panel_host_calls,rank_device_calls,rank_kernel_calls,panel_cache_hits,recursive_leaf_device_reuse_calls,recursive_leaf_inplace_calls,"
           "recursive_device_subproblem_calls,recursive_host_offload_calls,recursive_max_device_span,"
           "strategy_summary,error\n";
    for (const auto& record : records) {
        out << escape_csv(record.backend) << ','
            << escape_csv(record.variant) << ','
            << escape_csv(record.layout) << ','
            << escape_csv(record.triangle) << ','
            << record.n << ','
            << record.repeat_index << ','
            << (record.success ? "true" : "false") << ','
            << record.total_ms << ','
            << record.compute_ms << ','
            << record.kernel_ms << ','
            << record.h2d_ms << ','
            << record.d2h_ms << ','
            << record.validation_ms << ','
            << record.max_abs_error << ','
            << record.strategy.requested_block_size << ','
            << record.strategy.effective_block_size << ','
            << (record.strategy.auto_block_size ? "true" : "false") << ','
            << escape_csv(record.strategy.panel_policy) << ','
            << escape_csv(record.strategy.rank_update_policy) << ','
            << record.strategy.local_factor_calls << ','
            << record.strategy.panel_device_calls << ','
            << record.strategy.panel_host_calls << ','
            << record.strategy.rank_device_calls << ','
            << record.strategy.rank_kernel_calls << ','
            << record.strategy.panel_cache_hits << ','
            << record.strategy.recursive_leaf_device_reuse_calls << ','
            << record.strategy.recursive_leaf_inplace_calls << ','
            << record.strategy.recursive_device_subproblem_calls << ','
            << record.strategy.recursive_host_offload_calls << ','
            << record.strategy.recursive_max_device_span << ','
            << escape_csv(record.strategy_summary) << ','
            << escape_csv(record.error) << '\n';
    }
}

}  
