#pragma once

#include <string>

#include "cholesky/types.hpp"

namespace cholesky {



struct AppConfig {
    
    NumericKind numeric_kind = NumericKind::Double;
    
    unsigned int random_seed = 42;
    
    bool print_matrix = true;
    bool print_factor = true;
    bool print_expected_factor = true;
    
    bool print_validation_details = true;
    
    bool save_outputs = true;
    
    std::string output_dir = "output";
    
    long double validation_tolerance = 0.0L;
    
    int print_precision = 6;
    
    int benchmark_repeats = 1;
    
    long double diagonal_shift = 2.0L;

    int int_offdiag_min = -2;
    int int_offdiag_max = 2;
    int int_diag_min = 2;
    int int_diag_max = 5;

    long double float_offdiag_min = -1.0L;
    long double float_offdiag_max = 1.0L;
    long double float_diag_min = 1.5L;
    long double float_diag_max = 3.5L;
};


AppConfig load_app_config(const std::string& path);

}  
