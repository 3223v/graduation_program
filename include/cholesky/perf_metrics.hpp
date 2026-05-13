#pragma once

namespace cholesky {


struct CholeskyMetrics {
    double preprocess_ms = 0.0;
    double host_to_device_ms = 0.0;
    double compute_ms = 0.0;
    double kernel_ms = 0.0;
    double device_to_host_ms = 0.0;
    double validation_ms = 0.0;
    double total_ms = 0.0;
    double estimated_gflops = 0.0;
};

}  
