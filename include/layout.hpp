/*

we need a shared block the cpu and gpu can both access, it has to be
locked on the ram in the cpu so the os is blocked from moving it
so the gpu can access it.

this header file describes the layout of the shared block
inline is so i can use these across files without a linkage issue

its just a way for the user to use these shared objects across deviece
the actual operation that pins the pointer, cursors and constants 
comes from the cuda lib

*/

#pragma once // once inclusion per compilation
#include <cstddef>
#include <cstdint>
#include <type_traits>
/* using traits  like a guard rail for the buffer, things like strings 
and vector types are dangerous to send because they are saved on the heap, with type traits we can
stop a program before the rb passes a pointer to the gpu otherwise when it gets on the gpu its pointing to
junk which gives ub*/

namespace rb {

    inline constexpr std::size_t kLine = 128;
    // cpu writes
    struct alignas(kLine) ProducerSide {
        std::uint64_t tail;
        std::uint64_t shutdown;
    };
    // gpu writes
    struct alignas(kLine) ConsumerSide {
        std::uint64_t head;
        std::uint64_t heartbeat; // gpu writes a periodic increment when its idle so cpus knows its not hungup
        std::uint64_t error;
        std::uint64_t checksum; // at shutdown, gpu sends over the sum /// gpu sum of item hashes at shutdosn cpu compares with its own

    };

    struct ControlBlock { // p and c side by side
        ProducerSide p;
        ConsumerSide c;
    };

    static_assert(sizeof(ControlBlock) == 256);
    static_assert(offsetof(ControlBlock, c) == 128);
    static_assert(std::is_trivially_copyable_v<ControlBlock>); // no heap-alloc containers likc vec or str

    template <std::size_t Bytes>
    struct alignas(16) Item {
        static_assert(Bytes >= 16 && Bytes % 16 == 0, "item size: n * 16");
        std::uint64_t seq; // monotonic increment by 1 per item
        std::uint8_t data[Bytes - sizeof(std::uint64_t)];
    };

    static_assert(sizeof(Item<64>) == 64);
    inline constexpr std::size_t kSlotsOffset = sizeof(ControlBlock); // 256 no overlap between controlblock and slot start

    constexpr bool valid_capacity(std::uint64_t c) {
    	    return c >= 32 && (c & (c - 1)) == 0; // capacity must be greater than= 32 because a gpu parallel 
    	    					  // execution threads are 32 so it allows for 1 slot per thread
    }

}

