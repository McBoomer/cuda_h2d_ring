#pragma once
#include "layout.hpp"
#include "memory.hpp"
#include "platform.hpp"

#include <memory>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <new>
#include <algorithm>
#include <bit>
#include <type_traits>

// swapped fifo class from the cpu based spsc into here, now device can use the same logic too
namespace spsc {

    template <typename T> concept ZeroCopyable = std::is_trivially_copyable_v<T> &&
        std::is_trivially_default_constructible_v<T> &&
        std::is_trivially_destructible_v<T>;

    template <ZeroCopyable T> class alignas(rb::kLine) Fifo {

        static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free,
            "need lock-free size_t atomics for this to make sense");

        static_assert(alignof(T) <= rb::kSlotsOffset,
            "slot alignment must fit after the control block");

        rb::RingMemory mem_;
        rb::ControlBlock *const cb_;
        T *const ring_;
        std::uint64_t const mask_;

        alignas(rb::kLine) std::uint64_t cachedPopCursor_{0};
        alignas(rb::kLine) std::uint64_t cachedPushCursor_{0};

        T *slot(std::uint64_t cursor) const noexcept {
            return ring_ + (cursor & mask_);
        }

        std::uint64_t free_slots(std::uint64_t pushCursor,
                                std::uint64_t wanted) noexcept {
            if (capa() - (pushCursor - cachedPopCursor_) < wanted)
                cachedPopCursor_ = rb::host::load_acquire(cb_->c.head);
            return capa() - (pushCursor - cachedPopCursor_);
        }

        std::uint64_t ready_slots(std::uint64_t popCursor, std::uint64_t wanted) noexcept {
            if (cachedPushCursor_ - popCursor < wanted)
                cachedPushCursor_ = rb::host::load_acquire(cb_->p.tail);
            return cachedPushCursor_ - popCursor;
        }

    public:
        explicit Fifo(std::size_t capa)
            : mem_{rb::kSlotsOffset + std::bit_ceil(capa) * sizeof(T)},
            cb_{static_cast<rb::ControlBlock*>(mem_.host())},
            ring_{reinterpret_cast<T *>(static_cast<std::byte *>(mem_.host()) +
                                        rb::kSlotsOffset)},
            mask_{std::bit_ceil(capa) - 1} {
        }

        Fifo(Fifo const &) = delete;

        void *device_ptr() const noexcept {
            return mem_.device();
        }

        rb::ControlBlock* control() const noexcept { return cb_; }
        
        std::uint64_t capa() const noexcept {
            return mask_ + 1;
        }

        std::uint64_t size() const noexcept {
            auto const pop = rb::host::load_acquire(cb_->c.head);
            auto const push = rb::host::load_acquire(cb_->p.tail);
            return std::min(push - pop, capa());
        }
        bool empty() const noexcept {
            return size() == 0;
        }
        bool full() const noexcept {
            return size() == capa();
        }

        template <typename... Args>
        [[nodiscard]] bool try_emplace(Args &&...args) noexcept(
            std::is_nothrow_constructible_v<T, Args...>) {
            auto const pushCursor = rb::host::load_relaxed(cb_->p.tail);
            if (free_slots(pushCursor, 1) == 0)
                return false;
            std::construct_at(slot(pushCursor), std::forward<Args>(args)...);
            rb::host::store_release(cb_->p.tail, pushCursor + 1);
            return true;
        }

        [[nodiscard]] bool try_push(T const &value) {
            return try_emplace(value);
        }

        [[nodiscard]] std::size_t try_push_n(T const *src, std::size_t n) {
            auto const pushCursor = rb::host::load_relaxed(cb_->p.tail);
            n = std::min<std::uint64_t>(n, free_slots(pushCursor, n));
            if (n == 0)
                return 0;
            auto const first =
                std::min<std::uint64_t>(n, capa() - (pushCursor & mask_));
            std::copy_n(src, first, slot(pushCursor));
            std::copy_n(src + first, n - first, ring_);
            rb::host::store_release(cb_->p.tail, pushCursor + n);
            return n;
        }

        [[nodiscard]] bool try_pop(T &out) noexcept {
            auto const popCursor = rb::host::load_relaxed(cb_->c.head);
            if (ready_slots(popCursor, 1) == 0)
                return false;
            out = *slot(popCursor);
            rb::host::store_release(cb_->c.head, popCursor + 1);
            return true;
        }

        [[nodiscard]] std::size_t try_pop_n(T *dst, std::size_t n) {
            auto const popCursor = rb::host::load_relaxed(cb_->c.head);
            n = std::min<std::uint64_t>(n, ready_slots(popCursor, n));
            if (n == 0)
                return 0;
            auto const first =
                std::min<std::uint64_t>(n, capa() - (popCursor & mask_));
            std::copy_n(slot(popCursor), first, dst);
            std::copy_n(ring_, n - first, dst + first);
            rb::host::store_release(cb_->c.head, popCursor + n);
            return n;
        }

        template <bool IsPush> class Handle {
            Fifo *fifo_ = nullptr;
            std::uint64_t cursor_ = 0;

        public:
            Handle() = default;
            explicit Handle(Fifo *fifo, std::uint64_t cursor) noexcept
                : fifo_{fifo}, cursor_{cursor} {
            }
            Handle(Handle &&other) noexcept
                : fifo_{std::exchange(other.fifo_, nullptr)},
                cursor_{other.cursor_} {
            }

            ~Handle() {
                if (fifo_)
                    rb::host::store_release(IsPush ? fifo_->cb_->p.tail
                                                : fifo_->cb_->c.head,
                                            cursor_ + 1);
            }

            explicit operator bool() const noexcept {
                return fifo_ != nullptr;
            }
            void release() noexcept {
                fifo_ = nullptr;
            }
            T *get() const noexcept {
                return fifo_->slot(cursor_);
            }
            T &operator*() const noexcept {
                return *get();
            }
            T *operator->() const noexcept {
                return get();
            }

        };

        using Pusher = Handle<true>;
        using Popper = Handle<false>;

        [[nodiscard]] Pusher push() noexcept {
            auto const pushCursor = rb::host::load_relaxed(cb_->p.tail);
            return free_slots(pushCursor, 1) ? Pusher{this, pushCursor} : Pusher{};
        }
        [[nodiscard]] Popper pop() noexcept {
            auto const popCursor = rb::host::load_relaxed(cb_->c.head);
            return ready_slots(popCursor, 1) ? Popper{this, popCursor} : Popper{};
        }
    };
}