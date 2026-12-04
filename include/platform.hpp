/*
    in a normal cpu-only spsc, you can just put std::atomic<uint64_t> directly inside the shared
    struct and both threads use the same c++ atomic functions, but because the gpu cant use
    std::atomic, we have to keep the shared header as plain uint64_ts so both devices agree on
    the memory layout, and then each device wraps those plain ints with its own local atomic
    functions (rb::host using std::atomic_ref on the cpu, and rb::device using cuda::atomic_ref
    on the gpu).

    and if we use a non atomic value, tsan will catch it
*/

#pragma once
#include <atomic>
#include <cstdint>
// this is just the cpu side casting the normal shared uints into atomics
namespace rb::host {

    static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free);
    static_assert(alignof(std::uint64_t) >= std::atomic_ref<std::uint64_t>::required_alignment);

    inline std::uint64_t load_acquire(std::uint64_t& x) {
        return std::atomic_ref<std::uint64_t>(x).load(std::memory_order_acquire);
    }

    inline std::uint64_t load_relaxed(std::uint64_t& x) {
        return std::atomic_ref<std::uint64_t>(x).load(std::memory_order_relaxed);
    }

    inline void store_release(std::uint64_t& x, std::uint64_t v) {
        std::atomic_ref<std::uint64_t>(x).store(v, std::memory_order_release);
    }

    inline void store_relaxed(std::uint64_t& x, std::uint64_t v) {
        std::atomic_ref<std::uint64_t>(x).store(v, std::memory_order_relaxed);
    }

}