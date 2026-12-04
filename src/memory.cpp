#include "memory.hpp"
#include "layout.hpp"
#include <cstring>
#include <new>
#include <stdexcept>
#include <string>
#include <utility>
// lets the san tests work
#ifdef RB_CUDA
#include <cuda_runtime.h>
static void check(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}
#endif

namespace rb {

    RingMemory::RingMemory(std::size_t bytes) : bytes_(bytes) {
        #ifdef RB_CUDA
        check(cudaHostAlloc(&host_, bytes_, cudaHostAllocMapped), "cudaHostAlloc");
        check(cudaHostGetDevicePointer(&device_, host_, 0), "cudaHostGetDevicePointer");
        #else
        host_ = ::operator new(bytes, std::align_val_t{kLine});
        device_ = host_;
        #endif
        std::memset(host_, 0, bytes);
    }

    RingMemory::~RingMemory() {
        if (host_ == nullptr) return;
        #ifdef RB_CUDA
        cudaFreeHost(host_);
        #else
        ::operator delete(host_, std::align_val_t{kLine});
        #endif
    }

    RingMemory::RingMemory(RingMemory&& other) noexcept
        : host_(std::exchange(other.host_, nullptr)),
        device_(std::exchange(other.device_, nullptr)),
        bytes_(std::exchange(other.bytes_, 0)) {}

}