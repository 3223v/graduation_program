cmake_minimum_required(VERSION 3.24)

project(CholeskyCUDA LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_RUNTIME_LIBRARY Shared)

option(ENABLE_MKL "Enable Intel MKL backend" OFF)
option(ENABLE_CUSOLVER "Enable cuSOLVER backend" ON)
option(ENABLE_CUBLAS "Enable cuBLAS backend" ON)

if(MSVC)
    add_compile_options($<$<COMPILE_LANGUAGE:CXX>:/utf-8>)
endif()

set(CMAKE_CUDA_ARCHITECTURES 86 CACHE STRING "CUDA architectures" FORCE)
set(MKL_RUNTIME_DLLS "")

function(cholesky_collect_mkl_roots output_var base_path)
    set(collected_roots "${${output_var}}")
    if(base_path AND EXISTS "${base_path}")
        list(APPEND collected_roots "${base_path}")
        if(EXISTS "${base_path}/latest")
            list(APPEND collected_roots "${base_path}/latest")
        endif()
        if(EXISTS "${base_path}/mkl/latest")
            list(APPEND collected_roots "${base_path}/mkl/latest")
        endif()
        file(GLOB versioned_roots LIST_DIRECTORIES true "${base_path}/mkl/[0-9]*")
        foreach(root IN LISTS versioned_roots)
            if(IS_DIRECTORY "${root}")
                list(APPEND collected_roots "${root}")
            endif()
        endforeach()
    endif()
    list(REMOVE_DUPLICATES collected_roots)
    set(${output_var} "${collected_roots}" PARENT_SCOPE)
endfunction()

function(cholesky_collect_mkl_runtime_dlls output_var)
    set(runtime_dlls "${${output_var}}")
    foreach(root IN LISTS ARGN)
        if(NOT EXISTS "${root}/bin")
            continue()
        endif()
        file(GLOB discovered_dlls
            "${root}/bin/mkl_rt*.dll"
            "${root}/bin/mkl_core*.dll"
            "${root}/bin/mkl_def*.dll"
            "${root}/bin/mkl_sequential*.dll")
        list(APPEND runtime_dlls ${discovered_dlls})
    endforeach()
    list(REMOVE_DUPLICATES runtime_dlls)
    set(${output_var} "${runtime_dlls}" PARENT_SCOPE)
endfunction()

function(cholesky_copy_runtime_files target_name)
    if(WIN32 AND MKL_RUNTIME_DLLS)
        add_custom_command(TARGET ${target_name} POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    ${MKL_RUNTIME_DLLS}
                    $<TARGET_FILE_DIR:${target_name}>
            COMMAND_EXPAND_LISTS)
    endif()
endfunction()

add_library(cholesky_core STATIC
    src/app_config.cpp
    src/cli.cpp
    src/csv_writer.cpp
    src/parallel_cublas_cholesky.cpp
    src/parallel_cusolver_cholesky.cpp
    src/parallel_custom_blocked.cpp
    src/parallel_custom_cholesky.cpp
    src/parallel_custom_column.cpp
    src/parallel_custom_rank_update.cpp
    src/parallel_custom_recursive.cpp
    src/serial_naive_cholesky.cpp
    src/serial_mkl_cholesky.cpp
    src/solver_registry.cpp
    src/cuda_cholesky.cu
)

target_include_directories(cholesky_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(cholesky_core PUBLIC NOMINMAX)
set_target_properties(cholesky_core PROPERTIES CUDA_SEPARABLE_COMPILATION ON)

if(ENABLE_MKL)
    set(MKL_ROOT "" CACHE PATH "Intel oneAPI MKL root directory")
    set(ONEAPI_ROOT "" CACHE PATH "Intel oneAPI installation root directory")
    if(NOT MKL_ROOT AND DEFINED ENV{MKLROOT})
        set(MKL_ROOT "$ENV{MKLROOT}")
    endif()
    if(NOT ONEAPI_ROOT AND DEFINED ENV{ONEAPI_ROOT})
        set(ONEAPI_ROOT "$ENV{ONEAPI_ROOT}")
    endif()

    set(MKL_SEARCH_ROOTS "")
    cholesky_collect_mkl_roots(MKL_SEARCH_ROOTS "${MKL_ROOT}")
    cholesky_collect_mkl_roots(MKL_SEARCH_ROOTS "${ONEAPI_ROOT}")

    find_path(MKL_INCLUDE_DIR
        NAMES mkl_lapacke.h
        HINTS ${MKL_SEARCH_ROOTS}
        PATH_SUFFIXES include
    )

    find_library(MKL_RT_LIBRARY
        NAMES mkl_rt
        HINTS ${MKL_SEARCH_ROOTS}
        PATH_SUFFIXES lib lib/intel64 lib/intel64_win
    )

    if(NOT MKL_INCLUDE_DIR OR NOT MKL_RT_LIBRARY)
        message(FATAL_ERROR
            "ENABLE_MKL=ON but MKL was not found. Set MKL_ROOT to the MKL root (for example <oneAPI>/mkl/latest) "
            "or to the oneAPI root, or set ONEAPI_ROOT/MKLROOT.")
    endif()

    cholesky_collect_mkl_runtime_dlls(MKL_RUNTIME_DLLS ${MKL_SEARCH_ROOTS})
    if(WIN32 AND NOT MKL_RUNTIME_DLLS)
        message(WARNING
            "MKL was found for linking, but the runtime DLLs were not discovered under the detected roots. "
            "Running the executables may still require PATH or oneAPI setvars.")
    endif()

    message(STATUS "MKL include directory: ${MKL_INCLUDE_DIR}")
    message(STATUS "MKL runtime library: ${MKL_RT_LIBRARY}")
    target_include_directories(cholesky_core PUBLIC ${MKL_INCLUDE_DIR})
    target_link_libraries(cholesky_core PUBLIC ${MKL_RT_LIBRARY})
    target_compile_definitions(cholesky_core PUBLIC CHOLESKY_ENABLE_MKL=1)
else()
    target_compile_definitions(cholesky_core PUBLIC CHOLESKY_ENABLE_MKL=0)
endif()

if(ENABLE_CUSOLVER)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(cholesky_core PUBLIC CUDA::cusolver)
    target_compile_definitions(cholesky_core PUBLIC CHOLESKY_ENABLE_CUSOLVER=1)
else()
    target_compile_definitions(cholesky_core PUBLIC CHOLESKY_ENABLE_CUSOLVER=0)
endif()

if(ENABLE_CUBLAS)
    find_package(CUDAToolkit REQUIRED)
    target_link_libraries(cholesky_core PUBLIC CUDA::cublas)
    target_compile_definitions(cholesky_core PUBLIC CHOLESKY_ENABLE_CUBLAS=1)
else()
    target_compile_definitions(cholesky_core PUBLIC CHOLESKY_ENABLE_CUBLAS=0)
endif()

add_executable(spd_generator src/main_generator.cpp)
target_link_libraries(spd_generator PRIVATE cholesky_core)
cholesky_copy_runtime_files(spd_generator)

add_executable(cholesky_serial src/main_serial.cpp src/cuda_entry.cu)
target_link_libraries(cholesky_serial PRIVATE cholesky_core)
set_target_properties(cholesky_serial PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
cholesky_copy_runtime_files(cholesky_serial)

add_executable(cholesky_parallel src/main_parallel.cpp src/cuda_entry.cu)
target_link_libraries(cholesky_parallel PRIVATE cholesky_core)
set_target_properties(cholesky_parallel PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
cholesky_copy_runtime_files(cholesky_parallel)

add_executable(cholesky_benchmark src/main_benchmark.cpp src/cuda_entry.cu)
target_link_libraries(cholesky_benchmark PRIVATE cholesky_core)
set_target_properties(cholesky_benchmark PROPERTIES CUDA_SEPARABLE_COMPILATION ON CUDA_RESOLVE_DEVICE_SYMBOLS ON)
cholesky_copy_runtime_files(cholesky_benchmark)
