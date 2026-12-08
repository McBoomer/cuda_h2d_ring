# cuda_h2d_ring

a lock-free queue for getting work from the cpu to the gpu over pcie. normally, you'd copy each batch over and launch a kernel to process it. here, i take a different approach: launch one kernel that stays running and reads directly from a ring buffer in pinned host memory.

on an h100 (pcie gen5), this ends up **50× faster than `cudaMemcpyAsync` + a kernel launch** and **41× faster than cuda graphs** for tiny batches. all 90 benchmark runs passed the checksum check.

full write-up: [muadhkhan.dev](https://www.muadhkhan.dev/)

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

one thing worth pointing out is that the ring doesn't get faster as the batch size increases. that's expected. it's limited by latency, with each poll-and-read round trip over pcie taking about 3.4 µs. this keeps throughput around 9.4m items/s regardless of batch size.

the other two approaches have more overhead per batch, especially with small batches. as the batches get larger, that overhead matters less and they eventually pull ahead. the crossover is around 128 items, so for larger batches, regular bulk copies are still the better option.

### where the baseline time actually goes (batch 8)

<p align="center"><img src="readme-assets/batch8_breakdown.svg" alt="at batch 8 the gpu sits idle for 49% of each copy + launch batch and 34% of each cuda graph batch" width="100%"></p>

i used nsight systems to break down where the time was going. the actual copy (1.19 µs) and verify kernel (1.64–1.82 µs) are both pretty quick. most of the remaining time is spent waiting on kernel launch overhead.

the baselines ended up making **28,125 kernel launches**, while the ring only needed **2**.

<details>
<summary>raw h100 output</summary>

![h100 benchmark output](readme-assets/h100_run.png)
</details>

## how it works

- **the ring lives in cpu ram.** it's allocated using `cudaHostAlloc` + `cudaHostAllocMapped`, which pins the memory and makes it accessible to the gpu. since the os can't move pinned memory, the gpu can keep reading from the same physical addresses over pcie throughout the run.
- **one warp that never exits.** `consume<<<1, 32>>>` is launched once and stays running. lane 0 checks `tail` and shares it with the other lanes using `__shfl_sync`. all 32 lanes can then read up to 32 slots at a time. `__ballot_sync` catches any items with an incorrect sequence number.
- **every counter has one writer.** the cpu only writes `tail` and `shutdown`. the gpu only writes `head`, `heartbeat`, `error` and `checksum`. this avoids needing atomic read-modify-write operations across pcie, which the h100's host link doesn't natively support anyway. each side's counters also get their own 128-byte cache line to avoid fighting over the same line.
- **acquire/release at system scope.** both sides use `atomic_ref` (`std::` on the cpu, `cuda::` with `thread_scope_system` on the gpu). i also checked the generated ptx to confirm that `tail` uses `ld.acquire.sys` and `head` uses `st.release.sys` ([docs/ptx_ordering.md](docs/ptx_ordering.md)).

## how i measured it

- two baselines: **copy + launch** (`cudaMemcpyAsync` + a verify kernel, using 4 pinned staging slots) and **cuda graph** (one captured copy + verify graph per slot, replayed every batch).
- batch sizes from 1 to 2048, with 5 runs each. results use the median. the timer stops when the gpu's `head` reaches n.
- every run is checked for correctness. each item's sequence number is verified, and an end-to-end hash is compared against the cpu's result. a watchdog also fails the run if the gpu stalls for 2 seconds.
- hardware: h100 80gb hbm3 sxm, pcie gen5 x16, xeon 8468 (8 cores, kvm vm), driver 580.196.07, cuda 13.0.

## run it yourself

```bash
git clone https://github.com/McBoomer/cuda_h2d_ring && cd cuda_h2d_ring
./scripts/run_h100.sh            # builds, smoke tests, full sweep, nsys trace if it's installed
python3 scripts/plot_results.py  # makes the charts from results-h100/
```

## limitations

- one producer, one consumer and one gpu.
- pcie round-trip latency caps throughput at around 0.6 gb/s, so bulk copies are still preferable for larger batches.
- nsight compute can't profile a kernel that never exits, so gpu-side analysis comes from nsight systems and the generated ptx.
- next up: porting it to amd mi300x with hip, looking at 64-lane wavefronts and coherent vs non-coherent host memory.

## layout

```
include/   fifo.hpp · memory.hpp · device.cuh · kernel.cuh
src/       main.cu (benchmark + baselines) · spsc.cpp (cpu-only test)
scripts/   run_h100.sh · plot_results.py
docs/      ptx_ordering.md
```
