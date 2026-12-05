#pragma once
#include <cstdint>
#include <cuda/atomic>

/*  this is just the cpu side casting the normal shared uints into atomics
    gpu side wraps the shared plain uints in systems atomics so the gpus
    acquire pairs with the cpu's release across pcie
    load_acquire -> ld.acquire.sys, store_release -> st.release.sys in the parallel thr exec */
namespace rb::device {

    static_assert(cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>::is_always_lock_free);
    static_assert(alignof(std::uint64_t) >= cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>::required_alignment);

    __device__ __forceinline__ std::uint64_t load_acquire(std::uint64_t& x) {
        return cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(x).load(cuda::memory_order_acquire);
    }

    __device__ __forceinline__  std::uint64_t load_relaxed(std::uint64_t& x) {
        return cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(x).load(cuda::memory_order_relaxed);
    }

    __device__ __forceinline__ void store_release(std::uint64_t& x, std::uint64_t v) {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(x).store(v, cuda::memory_order_release);
    }

    __device__ __forceinline__ void store_relaxed(std::uint64_t& x, std::uint64_t v) {
        cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>(x).store(v, cuda::memory_order_relaxed);
    }

/*  cuda::thread_scope_system makes sure memory changes made by the gpu are visible to the cpu and
    vice versa, instead of staying trapped inside the gpu's local cache.    */

}