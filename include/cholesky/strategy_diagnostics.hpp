#pragma once

#include <string>

namespace cholesky {


struct StrategyDiagnostics {
    bool available = false;
    int requested_block_size = 0;
    int effective_block_size = 0;
    bool auto_block_size = false;
    std::string panel_policy;
    std::string rank_update_policy;
    int local_factor_calls = 0;
    int panel_device_calls = 0;
    int panel_host_calls = 0;
    int rank_device_calls = 0;
    int rank_kernel_calls = 0;
    int panel_cache_hits = 0;
    int recursive_leaf_device_reuse_calls = 0;
    int recursive_leaf_inplace_calls = 0;
    int recursive_device_subproblem_calls = 0;
    int recursive_host_offload_calls = 0;
    int recursive_max_device_span = 0;
};

}  
