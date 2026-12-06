cmake_minimum_required(VERSION 3.24)

if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 90)
endif()

project(cuda_h2d_ring LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

find_package(CUDAToolkit REQUIRED)

set(WARNINGS
    $<$<COMPILE_LANGUAGE:CXX>:-Wall -Wextra>
    $<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=-Wall,-Wextra>)

add_library(ringmem_cuda src/memory.cpp)
target_include_directories(ringmem_cuda PUBLIC include)
target_compile_definitions(ringmem_cuda PUBLIC RB_CUDA)
target_link_libraries(ringmem_cuda PUBLIC CUDA::cudart)
target_compile_options(ringmem_cuda PRIVATE ${WARNINGS})

add_library(ringmem_host src/memory.cpp)
target_include_directories(ringmem_host PUBLIC include)
target_compile_options(ringmem_host PRIVATE ${WARNINGS})

add_executable(bench_ring src/main.cu)
target_link_libraries(bench_ring PRIVATE ringmem_cuda)
target_compile_options(bench_ring PRIVATE ${WARNINGS})

add_executable(spsc_cpu src/spsc.cpp)
target_link_libraries(spsc_cpu PRIVATE ringmem_host)
target_compile_options(spsc_cpu PRIVATE ${WARNINGS} -march=native)