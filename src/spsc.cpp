#include "layout.hpp"
#include "memory.hpp"
#include "platform.hpp"

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__x86_64__) || defined(__i386__)
#include <cpuid.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#elif defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace spsc {

	template <typename T> concept ZeroCopyable = std::is_trivially_copyable_v<T>
		&& std::is_trivially_default_constructible_v<T>
		&& std::is_trivially_destructible_v<T>;

	template <ZeroCopyable T>
		class alignas(rb::kLine) Fifo {

			static_assert(std::atomic_ref<std::uint64_t>::is_always_lock_free,
					"need lock-free size_t atomics for this to make sense");

			static_assert(alignof(T) <= rb::kSlotsOffset, "slot alignment must fit after the control block");

			rb::RingMemory mem_;
			rb::ControlBlock* const cb_;
			T* const ring_;
			std::uint64_t const mask_;

			alignas(rb::kLine) std::uint64_t cachedPopCursor_{0};
			alignas(rb::kLine) std::uint64_t cachedPushCursor_{0};

			T* slot(std::uint64_t cursor) const noexcept { return ring_ + (cursor & mask_); }


			
			std::uint64_t free_slots(std::uint64_t pushCursor, std::uint64_t wanted) noexcept {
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
				cb_{new (mem_.host()) rb::ControlBlock{}},
				ring_{reinterpret_cast<T*>(static_cast<std::byte*>(mem_.host()) + rb::kSlotsOffset)},
				mask_{std::bit_ceil(capa) - 1} {}

			Fifo(Fifo const&) = delete;

			void* device_ptr() const noexcept { return mem_.device(); }


			std::uint64_t capa() const noexcept { return mask_ + 1; }

			std::uint64_t size() const noexcept {
				auto const pop = rb::host::load_acquire(cb_->c.head);
				auto const push = rb::host::load_acquire(cb_->p.tail);
				return std::min(push - pop, capa());
			}
			bool empty() const noexcept { return size() == 0; }
			bool full() const noexcept { return size() == capa(); }


			template <typename... Args>
				[[nodiscard]] bool try_emplace(Args&&... args) noexcept(std::is_nothrow_constructible_v<T, Args...>) {
					auto const pushCursor = rb::host::load_relaxed(cb_->p.tail);
					if (free_slots(pushCursor, 1) == 0) return false;
					std::construct_at(slot(pushCursor), std::forward<Args>(args)...);
					rb::host::store_release(cb_->p.tail, pushCursor + 1);
					return true;
				}

			[[nodiscard]] bool try_push(T const& value) { return try_emplace(value); }

			[[nodiscard]] std::size_t try_push_n(T const* src, std::size_t n) {
				auto const pushCursor = rb::host::load_relaxed(cb_->p.tail);
				n = std::min<std::uint64_t>(n, free_slots(pushCursor, n));
				if (n == 0) return 0;
				auto const first = std::min<std::uint64_t>(n, capa() - (pushCursor & mask_));
				std::copy_n(src, first, slot(pushCursor));
				std::copy_n(src + first, n - first, ring_);
				rb::host::store_release(cb_->p.tail, pushCursor + n);
				return n;
			}

			[[nodiscard]] bool try_pop(T& out) noexcept {
				auto const popCursor = rb::host::load_relaxed(cb_->c.head);
				if (ready_slots(popCursor, 1) == 0) return false;
				out = *slot(popCursor);
				rb::host::store_release(cb_->c.head, popCursor + 1);
				return true;
			}

			[[nodiscard]] std::size_t try_pop_n(T* dst, std::size_t n) {
				auto const popCursor = rb::host::load_relaxed(cb_->c.head);
				n = std::min<std::uint64_t>(n, ready_slots(popCursor, n));
				if (n == 0) return 0;
				auto const first = std::min<std::uint64_t>(n, capa() - (popCursor & mask_));
				std::copy_n(slot(popCursor), first, dst);
				std::copy_n(ring_, n - first, dst + first);
				rb::host::store_release(cb_->c.head, popCursor + n);
				return n;
			}


			
			template <bool IsPush>
				class Handle {
					Fifo* fifo_ = nullptr;
					std::uint64_t cursor_ = 0;

				public:
					Handle() = default;
					explicit Handle(Fifo* fifo, std::uint64_t cursor) noexcept : fifo_{fifo}, cursor_{cursor} {}
					Handle(Handle&& other) noexcept : fifo_{std::exchange(other.fifo_, nullptr)}, cursor_{other.cursor_} {}

					~Handle() {
						if (fifo_) rb::host::store_release(IsPush ? fifo_->cb_->p.tail : fifo_->cb_->c.head, cursor_ + 1);
					}

						explicit operator bool() const noexcept { return fifo_ != nullptr; }
						void release() noexcept { fifo_ = nullptr; }
						T* get() const noexcept { return fifo_->slot(cursor_); }
						T& operator*() const noexcept { return *get(); }
						T* operator->() const noexcept { return get(); }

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

			inline void cpu_relax() noexcept {
				#if defined (__x86_64__) || defined(_M_X64)
				_mm_pause();
				#elif defined(__aarch64__)
				asm volatile("yield");
				#endif
			}

			inline void pin_to_cpu(int cpu) {
				#if defined(__linux__)
					cpu_set_t set;
					CPU_ZERO(&set);
					CPU_SET(cpu, &set);
					if (pthread_setaffinity_np(pthread_self(), sizeof(set), &set) != 0)
						std::fprintf(stderr, "warning, could not pin to the cpu %d\n", cpu);
				#elif defined(_WIN32)
					if (SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR(1) << cpu) == 0)
						std::fprintf(stderr, "warning, could not pin to the cpu %d\n", cpu);
				#else
				(void)cpu;
				#endif
			}

			inline void require(bool ok, char const* what) {
				if (!ok) {
					std::fprintf(stderr, "FAILURE: %s\n", what);
					std::abort();
				}
			}
			// custom trivial msg obj , strings / vectors / pointers etc not allowed
			struct Msg {
				char text[40];
				std::int64_t seq;
			};

			Msg make_msg(int i) {
				Msg m{};
				std::memset(m.text, 'a' + i, sizeof m.text);
				m.seq = i;
				return m;
			}
			
			void self_test() {
				{
				spsc::Fifo<Msg> q(3);
				require(q.capa() == 4 && q.empty() && q.size() == 0, "fresh queue should be empty");
				Msg out{};
				for (int lap = 0; lap < 5; ++lap) {
					for (int i = 0; i < 4; ++i) require(q.try_push(make_msg(i)), "push failed");
					require(q.full() && !q.try_push(make_msg(9)), "push should fail when full");
					for (int i = 0; i < 4; ++i) {
						Msg const want = make_msg(i);
						require(q.try_pop(out) && std::memcmp(&out, &want, sizeof out) == 0, "popped out of order");
					}
					require(q.empty() && !q.try_pop(out), "pop should fail when empty");
				}
				}

			{
			spsc::Fifo<int> z(32);
			{ auto p = z.push(); require(bool(p), "pusher"); *p = 42; }
			{ auto p = z.pop(); require(p && *p == 42, "popper"); }
			{ auto p = z.pop(); require(!p, "popper on empty"); }
			{ auto p = z.push(); *p = 7; p.release(); }
			require(z.empty(), "release() should drop the write");

			int in[30], out[30] = {};
			for (int k = 0; k < 30; ++k) in[k] = k + 1;
			for (int lap = 0; lap < 3; lap++) {
				require(z.try_push_n(in, 30) == 30 && z.try_push_n(in, 30) == 2, "bulk push, partial when almost full");
				require(z.try_pop_n(out, 30) == 30 && std::equal(in, in + 30, out), "bulk pop in order");
				require(z.try_pop_n(out, 30) == 2 && out[0] == 1 && out[1] == 2, "bulk pop drains rest");
			}
			}

		}

			using Value = std::int64_t;
			using Clock = std::chrono::steady_clock;

			template <typename Produce, typename Consume>
				double ops_per_sec(int consumerCpu, int producerCpu, Value items, Produce produce, Consume consume) {
					std::thread consumer([&] { pin_to_cpu(consumerCpu); consume(); });
					pin_to_cpu(producerCpu);
					auto const start = Clock::now();
					produce();
					consumer.join();
					std::chrono::duration<double> const seconds = Clock::now() - start;
					return double(items) / seconds.count();

				}

				inline constexpr char const* kBuildFlags = "-std=c++20 -O3 -march=native -DNDEBUG";
				inline constexpr char const* kNotes = "laptop plugged in, best performance power mode";

				std::string cpu_name() {
				#if defined(_MSC_VER) || defined(__x86_64__) || defined(__i386__)
					char brand[49] = {};
					for (unsigned i = 0; i < 3; ++i) {
						unsigned regs[4] = {};
						#if defined(_MSC_VER)
						__cpuid(reinterpret_cast<int*>(regs), int(0x80000002u + i));
						#else
						__get_cpuid(0x80000002u + i, &regs[0], &regs[1], &regs[2], &regs[3]);
						#endif
						std::memcpy(brand + 16 * i, regs, 16);
					}
					std::string s = brand;
					s.erase(0, s.find_first_not_of(' '));
					return s;
					#else
					return "unknown";
					#endif
				}

				std::string compiler_name() {
				#if defined(__clang__)
					return std::string("clang ") + __clang_version__;
				#elif defined(__GNUC__)
					return std::string("g++ ") + __VERSION__;
				#elif defined(_MSC_VER)
					return "MSVC " + std::to_string(_MSC_VER);
				#else
					return "unknown";
				#endif
				}

				char const* os_name() {
				#if defined(_WIN32)
					return "Windows";
				#elif defined(__linux__)
					return "Linux";
				#else
					return "unknown";
				#endif
				}

			int main(int argc, char** argv) {
				int const consumerCpu = argc > 1 ? std::atoi(argv[1]) : 0;
				int const producerCpu = argc > 2 ? std::atoi(argv[2]) : 1;
				Value const n = argc > 3 ? std::atoll(argv[3]) : 100'000'000;
				self_test();
				std::puts("SELF TEST: PASS");

				spsc::Fifo<Value> q(1 << 17);
				constexpr std::size_t kBatch = 256;
				auto const check = [](Value got, Value want) { require(got == want, "value out of order"); };

				auto single = [&] {
					return ops_per_sec(consumerCpu, producerCpu, n,
							[&] { for (Value i = 0; i < n; ++i) while (!q.try_push(i)) cpu_relax(); },
							[&] { Value v; for (Value i = 0; i < n; ++i) { while (!q.try_pop(v)) cpu_relax(); check(v, i); }});
				};

				auto proxy = [&] {
					return ops_per_sec(consumerCpu, producerCpu, n,
							[&] { for (Value i = 0; i < n; ++i) for (;;) { if (auto p = q.push()) { *p = i; break; } cpu_relax(); }},
							[&] { for (Value i = 0; i < n; ++i) for (;;) { if (auto p = q.pop()) {check(*p, i); break; } cpu_relax(); }});
				};

				auto bulk = [&] {
					return ops_per_sec(consumerCpu, producerCpu, n, [&] {
						Value buf[kBatch];
						for (Value next = 0; next < n; next += Value(kBatch)) {
							auto const want = std::size_t(std::min<Value>(kBatch, n - next));
							for (std::size_t k = 0; k < want; ++k) buf[k] = next + Value(k);
							for (std::size_t done = 0; done < want;) {
								std::size_t const pushed = q.try_push_n(buf + done, want - done);
								if (pushed == 0) cpu_relax();
								done += pushed;
							}
						}
					},
					[&] {
						Value buf[kBatch];
						for (Value expected = 0; expected < n;) {
						std::size_t const got = q.try_pop_n(buf, kBatch);
						if (got == 0) cpu_relax();
						for (std::size_t k = 0; k < got; ++k) check(buf[k], expected++);
						}
					});
				};

			    char const* const names[3] = {"single", "proxy", "bulk"};
			    constexpr int kRuns = 10;
				std::vector<double> results[3];

				std::ofstream csv("results/results.csv"); // run from the project root
				if (!csv) {
					std::fprintf(stderr, "error: can't open results/results.csv\n");
					return 1;
				}
				csv << "run,mode,ops_per_sec\n";

					std::time_t const now = std::time(nullptr);
					char stamp[32];
					std::strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", std::localtime(&now));

					char setup[1024];
					std::snprintf(setup, sizeof setup,
						"# date: %s\n"
						"# cpu: %s (%u logical cpus)\n"
						"# os: %s\n"
						"# compiler: %s\n"
						"# flags: %s\n"
						"# pinned: consumer=cpu%d producer=cpu%d\n"
						"# capacity: %zu slots, items/run: %lld, batch: %zu, runs: %d\n"
						"# notes: %s\n",
						stamp, cpu_name().c_str(), std::thread::hardware_concurrency(), os_name(), compiler_name().c_str(),
						kBuildFlags, consumerCpu, producerCpu, static_cast<std::size_t>(q.capa()), static_cast<long long>(n), kBatch, kRuns, kNotes);
					std::fputs(setup, stdout);
					csv << setup;

				std::printf("%-6s %12s %12s %12s   (millions of items/s)\n", "run", "single", "proxy", "bulk");
				for (int run = 1; run <= kRuns; ++run) {
					double const r[3] = {single(), proxy(), bulk()};
					std::printf("%-6d %12.1f %12.1f %12.1f\n", run, r[0] / 1e6, r[1] / 1e6, r[2] / 1e6);
					for (int m = 0; m < 3; ++m) {
					results[m].push_back(r[m]);
					csv << run << ',' << names[m] << ',' << std::llround(r[m]) << '\n';
					}
				}

				double median[3], best[3];
				for (int m = 0; m < 3; ++m) {
					std::sort(results[m].begin(), results[m].end());
					median[m] = (results[m][kRuns / 2 - 1] + results[m][kRuns / 2]) / 2;
					best[m] = results[m].back();
				}

				std::printf("%-6s %12.1f %12.1f %12.1f\n", "median", median[0] / 1e6, median[1] / 1e6, median[2] / 1e6);
				std::printf("%-6s %12.1f %12.1f %12.1f\n", "best", best[0] / 1e6, best[1] / 1e6, best[2] / 1e6);
				std::puts("saved results.csv");
				
				return 0;

				}

}

int main(int argc, char** argv) { return spsc::main(argc, argv); }