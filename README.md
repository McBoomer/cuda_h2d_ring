# cuda_h2d_ring

a lock-free queue for sending work from the cpu to the gpu over pcie. instead of copying each batch over and launching a kernel for it, i launch one kernel that never exits and have it read a ring buffer straight out of pinned host memory.

<iframe src="https://www.linkedin.com/embed/feed/update/urn:li:share:7535929574602432513?collapsed=1" height="559" width="504" frameborder="0" allowfullscreen="" title="Embedded post"></iframe>

on an h100 (pcie gen5) that ends up **50× faster than `cudaMemcpyAsync` + a kernel launch** and **41× faster than cuda graphs** for tiny batches. every one of the 90 benchmark runs passed the checksum check.

full write-up is on [muadhkhan.dev](https://www.muadhkhan.dev/)

<p align="center"><img src="readme-assets/architecture.svg" alt="the cpu writes into a ring in pinned host memory and one gpu warp reads it across pcie" width="100%"></p>

## results

million items per second, median of 5 runs, 64-byte items.

| batch | ring | copy + launch | cuda graph | ring vs copy | ring vs graph |
|---:|---:|---:|---:|---:|---:|
| 1 | **9.45** | 0.19 | 0.23 | **50.5×** | **41.3×** |
| 8 | **9.18** | 1.45 | 1.75 | **6.4×** | **5.3×** |
| 32 | **9.41** | 3.42 | 2.01 | **2.8×** | **4.7×** |
| 128 | 9.46 | 12.20 | 9.05 | 0.78× | 1.05× |
| 512 | 9.46 | 24.31 | 31.63 | 0.39× | 0.30× |
| 2048 | 9.19 | 37.99 | 39.39 | 0.24× | 0.23× |

<p align="center"><img src="readme-assets/throughput_vs_batch.svg" alt="the ring stays flat around 9.4m items/s while both baselines climb past it after about 128 items" width="100%"></p>

the ring doesn't get faster with bigger batches, and that's expected. it's limited by latency: every poll-and-read round trip across pcie costs about 3.4 µs, so it sits at ~9.4m items/s no matter what. the baselines pay a fixed launch cost every batch, so they get crushed on small batches and pull ahead on big ones. the crossover is around 128 items per batch, so past that you should just use bulk copies.

### where the baseline time actually goes (batch 8)

<p align="center"><img src="readme-assets/batch8_breakdown.svg" alt="at batch 8 the gpu sits idle for 49% of each copy + launch batch and 34% of each cuda graph batch" width="100%"></p>

i traced it with nsight systems. the copy (1.19 µs) and the verify kernel (1.64–1.82 µs) are both quick. the rest of each batch is just the gpu waiting on launch overhead. the baselines made **28,125 kernel launches**. the ring made **2**.

<details>
<summary>raw h100 output</summary>

![h100 benchmark output](readme-assets/h100_run.png)
</details>

## how it works

- **the ring lives in cpu ram.** it's allocated with `cudaHostAlloc` + `cudaHostAllocMapped`, so it's pinned and the gpu can see it. pinned means the os can't move it, so the gpu always reads the same physical address over pcie for the whole run.
- **one warp that never exits.** `consume<<<1, 32>>>` gets launched once. lane 0 checks `tail`, shares it with the other lanes using `__shfl_sync`, and then all 32 lanes grab up to 32 slots at once. if any item has the wrong sequence number, `__ballot_sync` catches it.
- **every counter has one writer.** the cpu only writes `tail` and `shutdown`. the gpu only writes `head`, `heartbeat`, `error` and `checksum`. that way nothing ever needs an atomic read-modify-write across pcie (the h100's host link doesn't support those natively anyway). each side's counters get their own 128-byte line so they don't fight over cache lines.
- **acquire/release at system scope.** both sides use `atomic_ref` (`std::` on the cpu, `cuda::` with `thread_scope_system` on the gpu). i checked the generated ptx to make sure it actually emits `ld.acquire.sys` on `tail` and `st.release.sys` on `head` ([docs/ptx_ordering.md](docs/ptx_ordering.md)).

## how i measured it

- two baselines: **copy + launch** (`cudaMemcpyAsync` + a verify kernel, 4 pinned staging slots) and **cuda graph** (one captured copy + verify graph per slot, replayed every batch).
- batch sizes 1 to 2048, 5 runs each, median reported. the timer stops when the gpu's `head` hits n.
- every run gets checked: each item's sequence number, plus an end-to-end hash compared against the cpu's. there's also a watchdog that fails the run if the gpu stalls for 2 seconds.
- hardware: h100 80gb hbm3 sxm, pcie gen5 x16, xeon 8468 (8 cores, kvm vm), driver 580.196.07, cuda 13.0.

## run it yourself

```bash
git clone https://github.com/McBoomer/cuda_h2d_ring && cd cuda_h2d_ring
./scripts/run_h100.sh            # builds, smoke tests, full sweep, nsys trace if it's installed
python3 scripts/plot_results.py  # makes the charts from results-h100/
```

## limitations

- one producer, one consumer, one gpu.
- pcie round-trip latency caps throughput (~0.6 gb/s), so big batches should still use bulk copies.
- nsight compute can't profile a kernel that never exits, so gpu-side analysis comes from nsight systems and the ptx.
- next up: porting it to amd mi300x with hip (64-lane wavefronts, coherent vs non-coherent host memory).

## layout

```
include/   fifo.hpp · memory.hpp · device.cuh · kernel.cuh
src/       main.cu (benchmark + baselines) · spsc.cpp (cpu-only test)
scripts/   run_h100.sh · plot_results.py
docs/      ptx_ordering.md
```
