#include "fifo.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fstream>
#include <string>
#include <thread>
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
				[&] { for (Value i = 0; i < n; ++i) for (;;) { if (auto p = q.pop()) { check(*p, i); break; } cpu_relax(); }});
		};

		auto bulk = [&] {
			return ops_per_sec(consumerCpu, producerCpu, n,
				[&] {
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

int main(int argc, char** argv) {
	return spsc::main(argc, argv);
}
//