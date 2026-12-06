/*

this file is what is pushing and writing to the device as
well as launching the kernel on the device and reading gpu
health markers like heartbeat to make sure its responisve
and tracking checksum etc to make sure no mismatchees happen

once all items have been pushed and consumed, main sets shutdown
to 1. control block data sent using the rb store release

kItemBytes is the size of each item in each slot
clock for profiling

*/


#include "fifo.hpp"
#include "kernel.cuh"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iterator>
#include <vector>

#if defined(__x86_64__)
#include <immintrin.h>
#endif

namespace {

    constexpr std::size_t kItemBytes = 64;
    using Item = rb::Item<kItemBytes>;
    using Clock = std::chrono::steady_clock;
    
    void check(cudaError_t e, char const *what) {
        if (e != cudaSuccess) {
            std::fprintf(stderr, "cuda error: %s: %s\n", what, cudaGetErrorString(e));
            std::exit(1);
        }
    }

    inline void cpu_relax() noexcept {
        #if defined(__x86_64__)
            _mm_pause();
        #endif
    }

    // item generator
    Item make_item(std::uint64_t seq) {
        Item it;
        it.seq = seq; // monotonic item counter
        for (std::size_t k = 0; k < sizeof it.data; ++k) {
            it.data[k] = static_cast<std::uint8_t>(seq * 31 + k);
        }
        return it;

    }

    struct Result {
        double seconds;
        std::uint64_t error;
        std::uint64_t head;
        std::uint64_t gpuSum; // the sum fingerprints used
        std::uint64_t cpuSum; // to make sure they match
        bool pass;

    };

    [[noreturn]] void fail(rb::ControlBlock *cb, char const *why, std::uint64_t value) {
        rb::host::store_release(cb->p.shutdown, 1);
        std::fprintf(stderr, "fail: %s (%llu)\n", why, static_cast<unsigned long long>(value));
        std::exit(1);
    }

    Result run_once(std::uint64_t n, std::size_t batch, std::uint64_t capacity) {
        spsc::Fifo<Item> q(capacity);
        rb::ControlBlock* const cb = q.control();

        auto* const dev = static_cast<std::byte*>(q.device_ptr());
        auto* const devCb = reinterpret_cast<rb::ControlBlock*>(dev);
        auto const* const devSlots = reinterpret_cast<Item const*>(dev + rb::kSlotsOffset);

        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream created");
        rb::consume<kItemBytes><<<1, 32, 0, stream>>>(devCb, devSlots, q.capa() - 1);
        check(cudaGetLastError(), "kernel launch");

        auto const waitStart = Clock::now();
        while (rb::host::load_acquire(cb->c.heartbeat) == 0) {
            if (Clock::now() - waitStart > std::chrono::seconds(5))
                fail(cb, "kernel never started", 0);
            cpu_relax();

        }

        std::uint64_t spins = 0;
        std::uint64_t lastHead = 0;
        std::uint64_t lastBeat = 0;
        auto lastProgress = Clock::now();

        /*  host sided liveness / error monitor; runs in the prod spin loops so a
            hung gpu kernel fails instead of coruppting th ebenchmark 
            
            watchdog throttles checks to 1 in 65,536 spins,
            checks error (acquire) to abort on bad GPU data, and tracks head (acquire)
            plus heartbeat relaxed against lasthead/lastbeat to update lastprogress.
            If head and heartbeat do not advance for >2s, the host calls fail to
            set shutdown (release), print  error, and exit.*/
        auto watchdog = [&] {
            if (++spins & 0xFFFF) return;
            if (auto const e = rb::host::load_acquire(cb->c.error)) fail(cb, "gpu found a bad item at position", e);
            auto const head = rb::host::load_acquire(cb->c.head);
            auto const beat = rb::host::load_relaxed(cb->c.heartbeat);
            auto const now = Clock::now();
            if (head != lastHead || beat != lastBeat) {
                lastHead = head;
                lastBeat = beat;
                lastProgress = now;
            } else if (now - lastProgress > std::chrono::seconds(2)) {
                fail(cb, "gpu stalled at head", head);
            }

        };


        std::vector<Item> buf(batch);
        std::uint64_t cpuSum = 0;

        auto const start = Clock::now();
        for (std::uint64_t next = 0; next < n; next += batch) {
            auto const want = static_cast<std::size_t>(std::min<std::uint64_t>(batch, n - next));
            for (std::size_t k = 0; k < want; ++k) {
                buf[k] = make_item(next + k);
                cpuSum += rb::item_hash(buf[k]);
            }
            for (std::size_t done = 0; done < want;) {
                std::size_t const pushed = q.try_push_n(buf.data() + done, want - done);
                if (pushed) {
                    done += pushed;
                    continue;
                }
                watchdog();
                cpu_relax();
            }
        }
        while (rb::host::load_acquire(cb->c.head) != n) {
            watchdog();
            cpu_relax();
        }
        auto const stop = Clock::now();

        rb::host::store_release(cb->p.shutdown, 1);
        check(cudaStreamSynchronize(stream), "kernel exit");
        check(cudaStreamDestroy(stream), "stream destroy");

        Result r{};
        r.seconds = std::chrono::duration<double>(stop - start).count();
        r.error = rb::host::load_acquire(cb->c.error);
        r.head = rb::host::load_acquire(cb->c.head);
        r.gpuSum = rb::host::load_acquire(cb->c.checksum);
        r.cpuSum = cpuSum;
        r.pass = r.error == 0 && r.head == n && r.gpuSum == r.cpuSum;
        return r;
    }

}

int main(int argc, char** argv) {
    std::uint64_t const n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20'000'000;
    std::uint64_t const capacity = std::uint64_t{1} << 16;
    std::size_t const batches[] = {1, 8, 32, 128, 512, 2048};

    check(cudaSetDeviceFlags(cudaDeviceMapHost | cudaDeviceScheduleSpin), "set device flags");

    int device = 0;
    check(cudaGetDevice(&device), "get device");
    int canMap = 0;
    check(cudaDeviceGetAttribute(&canMap, cudaDevAttrCanMapHostMemory, device), "map attr");
    if (!canMap) {
        std::fprintf(stderr, "this gpu can't map host memory\n");
        return 1;
    }

    cudaDeviceProp prop{};
    check(cudaGetDeviceProperties(&prop, device), "device props");
    int driver = 0, runtime = 0;
    check(cudaDriverGetVersion(&driver), "driver version");
    check(cudaRuntimeGetVersion(&runtime), "runtime version");

    Result const smoke = run_once(100'000, 32, capacity);
    if (!smoke.pass) {
        std::fprintf(stderr, "smoke test FAIL: error=%llu head=%llu gpu=%llx cpu=%llx\n",
                     static_cast<unsigned long long>(smoke.error), static_cast<unsigned long long>(smoke.head),
                     static_cast<unsigned long long>(smoke.gpuSum), static_cast<unsigned long long>(smoke.cpuSum));
        return 1;
    }
    std::puts("SMOKE TEST: PASS");

    std::ofstream csv("results/ring_h100.csv");
    if (!csv) {
        std::fprintf(stderr, "error: can't open results/ring_h100.csv (run from the repo root)\n");
        return 1;
    }

    std::time_t const now = std::time(nullptr);
    char stamp[32];
    std::strftime(stamp, sizeof stamp, "%Y-%m-%d %H:%M:%S", std::localtime(&now));

    char header[512];
    std::snprintf(header, sizeof header,
                  "# date: %s\n"
                  "# gpu: %s (sm_%d%d)\n"
                  "# driver: %d, runtime: %d\n"
                  "# item: %zu bytes, items/run: %llu, capacity: %llu slots\n",
                  stamp, prop.name, prop.major, prop.minor, driver, runtime, kItemBytes,
                  static_cast<unsigned long long>(n), static_cast<unsigned long long>(capacity));
    std::fputs(header, stdout);
    csv << header << "batch,items,seconds,mitems_per_sec,gb_per_sec,pass\n";

    std::printf("%8s %12s %12s %8s\n", "batch", "Mitems/s", "GB/s", "check");
    bool allPass = true;
    for (std::size_t const b : batches) {
        Result const r = run_once(n, b, capacity);
        double const mitems = double(n) / r.seconds / 1e6;
        double const gbps = double(n) * kItemBytes / r.seconds / 1e9;
        allPass = allPass && r.pass;
        std::printf("%8zu %12.2f %12.3f %8s\n", b, mitems, gbps, r.pass ? "PASS" : "FAIL");
        csv << b << ',' << n << ',' << r.seconds << ',' << mitems << ',' << gbps << ',' << (r.pass ? "PASS" : "FAIL") << '\n';
    }

    std::puts(allPass ? "ALL RUNS: PASS" : "SOME RUNS FAILED");
    return allPass ? 0 : 1;
}
/*

file scope
kitembytes: 64-byte item size
item: item struct type
clock: steady clock for timing

check / make_item / result / fail
e: cuda error code
what: error label
seq: item sequence number
it: constructed item
k: byte index in item data
seconds: run duration
error: first bad item position on gpu
head: final consumer index
gpusum: gpu hash checksum
cpusum: cpu hash checksum
pass: true if run succeeded
cb: control block pointer
why: failure message
value: failure detail number

run_once
n: total items to send
batch: max items per batch
capacity: ring slot count
q: host-to-device fifo queue
dev: raw device pointer to mapped buffer
devcb: device control block pointer
devslots: device ring slots pointer
stream: non-blocking cuda stream
waitstart: startup timeout clock
spins: spin loop counter
lasthead: previous consumer head
lastbeat: previous gpu heartbeat
lastprogress: last time head or beat moved
beat: current gpu heartbeat
now: current timestamp
buf: host batch staging vector
start: benchmark start time
stop: benchmark stop time
next: outer loop item counter
want: items to send in current batch
done: items pushed so far in current batch
pushed: items pushed in one try_push_n call
r: run result struct

main
argc: cli arg count
argv: cli arg strings
batches: batch sizes to test
device: active gpu id
canmap: true if gpu supports mapped host memory
prop: gpu hardware properties
driver: cuda driver version
runtime: cuda runtime version
smoke: warmup test result
csv: output csv file stream
stamp: formatted timestamp string
header: metadata header text
allpass: true if all batch runs passed
b: current batch size
mitems: million items per second
gbps: gigabytes per second

*/