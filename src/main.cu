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

#include <chrono>
#include <climits>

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

    /*  launches a kernel once per every batch insde the loop
        before launching the persistnet kernel and using the ring buffer
        tihs code generates a baseline throughput  of the operatoin and records
        everything the ring buffer collects.
    */
    Result run_copy_launch(std::uint64_t n, std::size_t batch) {
        constexpr int kSlots = 4;
        constexpr unsigned kThreads = 256;

        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

        Item* host[kSlots];
        Item* dev[kSlots];
        cudaEvent_t done[kSlots];
        for (int s = 0; s < kSlots; ++s) {
            check(cudaMallocHost(&host[s], batch * sizeof(Item)), "pinned staging");
            check(cudaMalloc(&dev[s], batch * sizeof(Item)), "device batch");
            check(cudaEventCreateWithFlags(&done[s], cudaEventDisableTiming), "event create");
        }

        unsigned long long* dBad = nullptr;
        unsigned long long* dSum = nullptr;
        check(cudaMalloc(&dBad, sizeof *dBad), "bad alloc");
        check(cudaMalloc(&dSum, sizeof *dSum), "sum alloc");
        check(cudaMemset(dBad, 0xFF, sizeof *dBad), "bad init");
        check(cudaMemset(dSum, 0, sizeof *dSum), "sum init");
        check(cudaDeviceSynchronize(), "setup");

        std::uint64_t cpuSum = 0;
        std::uint64_t b = 0;

        auto const start = Clock::now();
        for (std::uint64_t next = 0; next < n; next += batch, ++b) {
            int const s = static_cast<int>(b % kSlots);
            auto const want = std::min<std::uint64_t>(batch, n - next);
            check(cudaEventSynchronize(done[s]), "slot free");
            for (std::uint64_t k = 0; k < want; ++k) {
                host[s][k] = make_item(next + k);
                cpuSum += rb::item_hash(host[s][k]);
            }
            check(cudaMemcpyAsync(dev[s], host[s], want * sizeof(Item), cudaMemcpyHostToDevice, stream), "copy");
            auto const blocks = static_cast<unsigned>((want + kThreads - 1) / kThreads);
            rb::verify_batch<kItemBytes><<<blocks, kThreads, 0, stream>>>(dev[s], want, next, dBad, dSum);
            check(cudaEventRecord(done[s], stream), "event record");
        }
        check(cudaStreamSynchronize(stream), "drain");
        auto const stop = Clock::now();
        check(cudaGetLastError(), "verify kernel");

        unsigned long long bad = 0;
        unsigned long long sum = 0;
        check(cudaMemcpy(&bad, dBad, sizeof bad, cudaMemcpyDeviceToHost), "bad readback");
        check(cudaMemcpy(&sum, dSum, sizeof sum, cudaMemcpyDeviceToHost), "sum readback");

        for (int s = 0; s < kSlots; ++s) {
            check(cudaFreeHost(host[s]), "free staging");
            check(cudaFree(dev[s]), "free device batch");
            check(cudaEventDestroy(done[s]), "event destroy");
        }
        check(cudaFree(dBad), "free bad");
        check(cudaFree(dSum), "free sum");
        check(cudaStreamDestroy(stream), "stream destroy");

        Result r{};
        r.seconds = std::chrono::duration<double>(stop - start).count();
        r.error = bad == ULLONG_MAX ? 0 : bad;
        r.head = n;
        r.gpuSum = sum;
        r.cpuSum = cpuSum;
        r.pass = r.error == 0 && r.gpuSum == r.cpuSum;
        return r;
    }

    // adding per batch testing to go with copy launch
    Result run_graph(std::uint64_t n, std::size_t batch) {
        constexpr int kSlots = 4;
        constexpr unsigned kThreads = 256;
        constexpr std::size_t kHeader = 16;
        std::size_t const bytes = kHeader + batch * sizeof(Item);
        auto const blocks = static_cast<unsigned>((batch + kThreads - 1) / kThreads);

        cudaStream_t stream;
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking), "stream create");

        unsigned long long* dBad = nullptr;
        unsigned long long* dSum = nullptr;
        check(cudaMalloc(&dBad, sizeof *dBad), "bad alloc");
        check(cudaMalloc(&dSum, sizeof *dSum), "sum alloc");
        check(cudaMemset(dBad, 0xFF, sizeof *dBad), "bad init");
        check(cudaMemset(dSum, 0, sizeof *dSum), "sum init");

        std::byte* host[kSlots];
        std::byte* dev[kSlots];
        cudaEvent_t done[kSlots];
        cudaGraphExec_t exec[kSlots];
        for (int s = 0; s < kSlots; ++s) {
            check(cudaMallocHost(&host[s], bytes), "pinned staging");
            check(cudaMalloc(&dev[s], bytes), "device batch");
            check(cudaEventCreateWithFlags(&done[s], cudaEventDisableTiming), "event create");

            cudaGraph_t graph;
            check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "capture begin");
            check(cudaMemcpyAsync(dev[s], host[s], bytes, cudaMemcpyHostToDevice, stream), "capture copy");
            rb::verify_batch_hdr<kItemBytes><<<blocks, kThreads, 0, stream>>>(
                reinterpret_cast<std::uint64_t const*>(dev[s]), reinterpret_cast<Item const*>(dev[s] + kHeader), dBad, dSum);
            check(cudaStreamEndCapture(stream, &graph), "capture end");
            check(cudaGraphInstantiate(&exec[s], graph, 0), "graph instantiate");
            check(cudaGraphDestroy(graph), "graph destroy");
        }
        check(cudaDeviceSynchronize(), "setup");

        std::uint64_t cpuSum = 0;
        std::uint64_t b = 0;

        auto const start = Clock::now();
        for (std::uint64_t next = 0; next < n; next += batch, ++b) {
            int const s = static_cast<int>(b % kSlots);
            auto const want = std::min<std::uint64_t>(batch, n - next);
            check(cudaEventSynchronize(done[s]), "slot free");
            auto* const header = reinterpret_cast<std::uint64_t*>(host[s]);
            auto* const items = reinterpret_cast<Item*>(host[s] + kHeader);
            header[0] = next;
            header[1] = want;
            for (std::uint64_t k = 0; k < want; ++k) {
                items[k] = make_item(next + k);
                cpuSum += rb::item_hash(items[k]);
            }
            check(cudaGraphLaunch(exec[s], stream), "graph launch");
            check(cudaEventRecord(done[s], stream), "event record");
        }
        check(cudaStreamSynchronize(stream), "drain");
        auto const stop = Clock::now();
        check(cudaGetLastError(), "graph kernel");

        unsigned long long bad = 0;
        unsigned long long sum = 0;
        check(cudaMemcpy(&bad, dBad, sizeof bad, cudaMemcpyDeviceToHost), "bad readback");
        check(cudaMemcpy(&sum, dSum, sizeof sum, cudaMemcpyDeviceToHost), "sum readback");

        for (int s = 0; s < kSlots; ++s) {
            check(cudaGraphExecDestroy(exec[s]), "graph exec destroy");
            check(cudaFreeHost(host[s]), "free staging");
            check(cudaFree(dev[s]), "free device batch");
            check(cudaEventDestroy(done[s]), "event destroy");
        }
        check(cudaFree(dBad), "free bad");
        check(cudaFree(dSum), "free sum");
        check(cudaStreamDestroy(stream), "stream destroy");

        Result r{};
        r.seconds = std::chrono::duration<double>(stop - start).count();
        r.error = bad == ULLONG_MAX ? 0 : bad;
        r.head = n;
        r.gpuSum = sum;
        r.cpuSum = cpuSum;
        r.pass = r.error == 0 && r.gpuSum == r.cpuSum;
        return r;
    }

    void require_pass(Result const& r, char const* what) {
        if (r.pass) return;
        std::fprintf(stderr, "%s FAIL: error=%llu head=%llu gpu=%llx cpu=%llx\n", what,
                     static_cast<unsigned long long>(r.error), static_cast<unsigned long long>(r.head),
                     static_cast<unsigned long long>(r.gpuSum), static_cast<unsigned long long>(r.cpuSum));
        std::exit(1);
    }

    void write_row(std::ofstream& csv, char const* mode, std::size_t batch, int run, std::uint64_t items, Result const& r) {
        double const mitems = double(items) / r.seconds / 1e6;
        double const gbps = double(items) * kItemBytes / r.seconds / 1e9;
        csv << mode << ',' << batch << ',' << run << ',' << items << ',' << r.seconds << ',' << mitems << ',' << gbps << ','
            << (r.pass ? "PASS" : "FAIL") << '\n';
    }

    
    double median(std::vector<double> v) {
        std::sort(v.begin(), v.end());
        std::size_t const m = v.size() / 2;
        return v.size() % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
    }

}

int main(int argc, char** argv) {
    std::uint64_t const n = argc > 1 ? std::strtoull(argv[1], nullptr, 10) : 20'000'000;
    std::uint64_t const capacity = std::uint64_t{1} << 16;
    std::size_t const batches[] = {1, 8, 32, 128, 512, 2048};
    std::size_t const onlyBatch = argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 0;
    int const kRuns = argc > 3 ? std::atoi(argv[3]) : 5;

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

    require_pass(run_once(100'000, 32, capacity), "ring smoke test");
    require_pass(run_copy_launch(100'000, 32), "copy+launch smoke test");
    require_pass(run_graph(100'000, 32), "cuda graph smoke test");
    std::puts("SMOKE TESTS: PASS");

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
                  "# item: %zu bytes, max items/run: %llu, ring capacity: %llu slots\n"
                  "# copy_launch: 4 pinned staging slots, cudaMemcpyAsync + verify kernel per batch\n"
                  "# cuda_graph: 4 pinned staging slots, one captured copy + verify graph per slot, replayed per batch\n"
                  "# runs: %d per config, table shows median and (max - min) / median spread\n",
                  stamp, prop.name, prop.major, prop.minor, driver, runtime, kItemBytes,
                  static_cast<unsigned long long>(n), static_cast<unsigned long long>(capacity), kRuns);
    std::fputs(header, stdout);
    csv << header << "mode,batch,run,items,seconds,mitems_per_sec,gb_per_sec,pass\n";

    std::printf("%8s %10s %20s %20s %20s %10s %11s %6s\n", "batch", "items", "ring Mit/s (spread)",
                "copy Mit/s (spread)", "graph Mit/s (spread)", "ring/copy", "ring/graph", "check");
    bool allPass = true;
        for (std::size_t const b : batches) {
            if (onlyBatch && b != onlyBatch) continue;
            std::uint64_t const items = std::min(std::max<std::uint64_t>(std::uint64_t(b) * 50'000, 1'000'000), n);
            std::vector<double> ringRates;
            std::vector<double> copyRates;
            std::vector<double> graphRates;
            bool ok = true;
            for (int run = 1; run <= kRuns; ++run) {
                Result const ring = run_once(items, b, capacity);
                Result const copy = run_copy_launch(items, b);
                Result const graph = run_graph(items, b);
                ringRates.push_back(double(items) / ring.seconds / 1e6);
                copyRates.push_back(double(items) / copy.seconds / 1e6);
                graphRates.push_back(double(items) / graph.seconds / 1e6);
                ok = ok && ring.pass && copy.pass && graph.pass;
                write_row(csv, "ring", b, run, items, ring);
                write_row(csv, "copy_launch", b, run, items, copy);
                write_row(csv, "cuda_graph", b, run, items, graph);
            }
            allPass = allPass && ok;
            auto const spread = [](std::vector<double> const& v, double med) {
                auto const [lo, hi] = std::minmax_element(v.begin(), v.end());
                return (*hi - *lo) / med * 100;
            };
            double const ringMed = median(ringRates);
            double const copyMed = median(copyRates);
            double const graphMed = median(graphRates);
            std::printf("%8zu %10llu %12.2f (%4.1f%%) %12.2f (%4.1f%%) %12.2f (%4.1f%%) %9.2fx %10.2fx %6s\n", b,
                        static_cast<unsigned long long>(items), ringMed, spread(ringRates, ringMed), copyMed,
                        spread(copyRates, copyMed), graphMed, spread(graphRates, graphMed), ringMed / copyMed,
                        ringMed / graphMed, ok ? "PASS" : "FAIL");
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