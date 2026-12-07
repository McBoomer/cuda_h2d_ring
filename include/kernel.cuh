/*
persistent gpu kernel: launched once, it runs an infinite polling loop where each of the
32 lanes reads items, checks their position and keeps a running hash, until the cpu
sends shutdown

now the real kernel writing
warp lanes are threads in the gpu and a warp is 32 threads.
all 32 lanes read items, but only lane 0 touches the control block (tail, shutdown,
head, heartbeat, error, checksum) so every counter has exactly one writer

the cpu keeps writing in the shared host memory, the warp will loop and check
the ring buffer, reading 32 items at a time and telling the cpu what slots are free

the cpu launches the kernel one time with consume<64><<<1, 32>>>, 1 block, 32 threads, one warp
it needs the control block items like heartbeat shutdown error etc
it needs start of the ring so slots and the mask to facilitate wrapping around

each of the 32 lanes has 3 private registers: head, sum and idle
head = current device location in the ring (every lane keeps the same value)
sum = this lane's running hash of the items it read
idle = how many times in a row the poll was empty (only lane 0 uses it)

how the loop works
lane 0 checks for new items with load acquire tail, then __shfl_sync copies
that value to the other 31 lanes so the whole warp agrees, one pcie read instead of 32
if the ring is empty lane 0 reads shutdown and shares it the same way
shutdown is 0 -> lane 0 bumps the heartbeat every 1024 empty polls so the cpu knows
the gpu isnt hung, every lane sleeps 100 ns then loops
shutdown is 1 -> read tail again, if items arrived just before the shutdown flag then loop
and drain them. if its empty, exit loop

tail - head gives us the number of waiting items and the warp takes n = min(waiting items, 32)

each lane reads one item
lane i (only if i < n) reads slot (head + i) & mask, copying it 16 bytes at a time
with ulonglong2 loads, wider loads mean fewer trips over pcie
check if seq is head + i "is the item i expected in this position"
add item_hash(item) to this lane's sum

vote on errors
__ballot_sync packs all 32 good/bad results into one 32 bit number, bit i = lane i was bad
if its not 0, __ffs finds the first bad lane and lane 0 writes head + that position into
error (1 based so 0 still means no error), then the warp exits

give the slots back
__syncwarp makes every lane finish reading before moving on, a release only covers the
lane that does it, so without this lane 0 could free slots another lane is still reading
lane 0 does store release head + n, telling the cpu those slots can be overwritten
every lane adds n to its local head and the loop starts again

after the loop, the checksum
each lane has its own sum, __shfl_xor_sync with offsets 16 8 4 2 1 adds them together
in 5 steps until every lane holds the warp total
lane 0 does store release checksum
the cpu hashed every item it pushed with the same item_hash, so if both totals match
every byte made it across pcie intact

why its built this way
one launch -> no kernel launch cost per batch, which is the whole point of the project
one writer per counter -> no atomic read modify write ever has to cross pcie, pcie
can't do them on this memory anyway
acquire on tail, release on head -> same pairing as the cpu spsc but system scope so
it holds across pcie, the item reads can be plain loads because the acquire on tail
already makes everything the cpu wrote before its release visible
*/

#pragma once
#include "layout.hpp"
#include "device.cuh"

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace rb {

    inline constexpr unsigned kFullMask = 0xffffffffu; // all 32 bits = 1
    inline constexpr std::uint64_t kHashMul = 0x9E3779B97F4A7C15ull; // fib for hashing
    //cpp modulo is slow because integer division is one of the slowest arithmetic operations
    // so you use other things like a bitwise and or a fibonacci constant to multiply the
    // element by to find its place


    // host device compiles one function for both cpu and gpu so both calculate matching checksums
    template<std::size_t Bytes>
    __host__ __device__ __forceinline__ std::uint64_t item_hash(Item<Bytes> const& it) {
        // jumble a oneway streaming hash across payload words so the host can verify data integrity on exit
        auto const* bytes = reinterpret_cast<unsigned char const*>(&it);
        std::uint64_t h = kHashMul;
        for (std::size_t i = 0; i < Bytes / 8; ++i) {
            std::uint64_t w;
            std::memcpy(&w, bytes + 8 * i, 8);
            h = (h ^ w) * kHashMul;
            h ^= h >> 29;
        }
        return h;
    }

    template <std::size_t Bytes>
    __global__ void __launch_bounds__(32) consume(ControlBlock* cb, Item<Bytes> const* slots, std::uint64_t mask) {
        unsigned const lane = threadIdx.x;
        std::uint64_t head = device::load_relaxed(cb->c.head);
        std::uint64_t sum = 0;
        std::uint64_t idle = 0;

        for (;;) {
            std::uint64_t tail = 0;
            if (lane == 0) tail = device::load_acquire(cb->p.tail);
            tail = __shfl_sync(kFullMask, tail, 0);

            if (tail == head) {
                std::uint64_t stop = 0;
                if (lane == 0) stop = device::load_acquire(cb->p.shutdown);
                stop = __shfl_sync(kFullMask, stop, 0);

                if (stop) {
                    if (lane == 0) tail = device::load_acquire(cb->p.tail);
                    tail = __shfl_sync(kFullMask, tail, 0);
                    if (tail == head) break;
                    continue;
                }
                // send heartbeat if empty poll then sleep until next check
                if (lane == 0 && (++idle & 1023) == 0) device::store_relaxed(cb->c.heartbeat, idle >> 10);
                __nanosleep(100);
                continue;
            }

            std::uint64_t const avail = tail - head;
            unsigned const n = avail < 32 ? unsigned(avail) : 32u;
            // bad keeps seq in order
            bool bad = false;
            if (lane < n) {
                Item<Bytes> local;
                auto const* src = reinterpret_cast<ulonglong2 const*>(&slots[(head + lane) & mask]);
                auto* dst = reinterpret_cast<ulonglong2*>(&local);
                for (std::size_t k = 0; k < Bytes / 16; ++k) dst[k] = src[k];

                bad = local.seq != head + lane;
                sum += item_hash(local);
            }

            unsigned const badMask = __ballot_sync(kFullMask, bad);
            if (badMask) {
                if (lane == 0) device::store_release(cb->c.error, head + __ffs(badMask));
                break;
            }
        
            __syncwarp();
            if (lane == 0) device::store_release(cb->c.head, head + n);
            head += n;
        }

        for (int offset = 16; offset > 0; offset >>= 1)
            sum += __shfl_xor_sync(kFullMask, sum, offset);
        if (lane == 0) device::store_release(cb->c.checksum, sum);
    }

    template <std::size_t Bytes>
    __device__ __forceinline__ void verify_items(Item<Bytes> const* items, std::uint64_t count, std::uint64_t firstSeq,
                                                 unsigned long long* firstBad, unsigned long long* sum) {
        std::uint64_t const i = std::uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
        std::uint64_t h = 0;
        if (i < count) {
            Item<Bytes> const local = items[i];
            if (local.seq != firstSeq + i) atomicMin(firstBad, static_cast<unsigned long long>(firstSeq + i + 1));
            h = item_hash(local);
        }
        for (int offset = 16; offset > 0; offset >>= 1)
            h += __shfl_xor_sync(kFullMask, h, offset);
        if ((threadIdx.x & 31) == 0) atomicAdd(sum, static_cast<unsigned long long>(h));
    }

    template <std::size_t Bytes>
    __global__ void __launch_bounds__(256) verify_batch(Item<Bytes> const* items, std::uint64_t count, std::uint64_t firstSeq,
                                                         unsigned long long* firstBad, unsigned long long* sum) {
        verify_items(items, count, firstSeq, firstBad, sum);
    }

    template <std::size_t Bytes>
    __global__ void __launch_bounds__(256) verify_batch_hdr(std::uint64_t const* header, Item<Bytes> const* items,
                                                             unsigned long long* firstBad, unsigned long long* sum) {
        verify_items(items, header[1], header[0], firstBad, sum);
    }

}
