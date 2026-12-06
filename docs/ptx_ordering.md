# PTX check: system-scope ordering in the consumer kernel

The ring is only correct if the GPU's loads and stores of the shared counters are ordered at
**system scope**, so they pair with the CPU's release/acquire across PCIe. `device.cuh` asks for
that with `cuda::atomic_ref<std::uint64_t, cuda::thread_scope_system>`. This checks that the
compiled kernel actually contains those instructions.

## How it was generated

```bash
nvcc -std=c++20 -arch=sm_90 -DRB_CUDA -Iinclude -ptx src/main.cu -o main.ptx
grep -n "acquire.sys\|release.sys\|relaxed.sys" main.ptx
```

CUDA 13.3, host compiler GCC 15.2, target `sm_90` (H100).

## Output

```
33:     ld.relaxed.sys.b64 %rd121,[%rd27];
46:     st.release.sys.b64 [%rd27],%rd121;
55:     ld.acquire.sys.b64 %rd123,[%rd24];
79:     ld.acquire.sys.b64 %rd125,[%rd4];
101:    ld.acquire.sys.b64 %rd126,[%rd24];
196:    st.relaxed.sys.b64 [%rd6],%rd118;
216:    st.release.sys.b64 [%rd89],%rd90;
276:    st.release.sys.b64 [%rd113],%rd22;
```

## What each instruction is

| PTX line | Instruction | Field | Source in `kernel.cuh` |
|---|---|---|---|
| 33 | `ld.relaxed.sys` | `head` | initial `load_relaxed(cb->c.head)` |
| 46 | `st.release.sys` | `head` | `store_release(cb->c.head, head + n)` publishing freed slots |
| 55 | `ld.acquire.sys` | `tail` | main poll: `load_acquire(cb->p.tail)` |
| 79 | `ld.acquire.sys` | `shutdown` | empty ring: `load_acquire(cb->p.shutdown)` |
| 101 | `ld.acquire.sys` | `tail` | re-read of `tail` after seeing shutdown |
| 196 | `st.relaxed.sys` | `heartbeat` | idle heartbeat |
| 216 | `st.release.sys` | `error` | first bad item found |
| 276 | `st.release.sys` | `checksum` | final warp checksum |

Field offsets in `ControlBlock`: `tail` 0, `shutdown` 8, `head` 128, `heartbeat` 136,
`error` 144, `checksum` 152.

## Notes

**Every cross-PCIe access is system scope.** Every load and store of a shared counter carries `.sys`.
With `.gpu` or `.cta` scope the GPU's acquire would not be guaranteed to see the CPU's release,
and the kernel could read a new `tail` before the item data it guards.

**The acquire/release pairs line up with the CPU side.**
- CPU `store_release(tail)` → GPU `ld.acquire.sys` of `tail` (lines 55, 101). The item reads that follow
  can be plain loads.
- GPU `st.release.sys` of `head` (line 46) → CPU `load_acquire(head)` in `Fifo::free_slots`. The CPU
  only reuses slots after the GPU has finished reading them.
- CPU `store_release(shutdown)` → GPU `ld.acquire.sys` of `shutdown` (line 79), so the re-read of
  `tail` (line 101) sees the final value and nothing is left in the ring.

**The compiler rotated the loop.** In the source the `head` publish is at the bottom of the loop. In
the PTX it appears at line 46, before the polling loads. Lines 33 and 46 use the same address
register (`%rd27`), which identifies the store as the `head` publish. The compiler moved it to the
top of the next iteration. It is still a release store that comes after the batch's reads, so the
ordering is unchanged.

**Relaxed where it is safe.** The initial `head` read only reads a value this kernel itself writes, and
`heartbeat` only signals liveness and guards no data. Both stay at system scope because the CPU
reads them.

**CPU side.** On x86, `std::atomic_ref` acquire loads and release stores compile to plain `mov`
instructions with no fences, because x86's memory model (TSO) already gives that ordering. The
ordering cost of this design is almost entirely on the GPU side.

## Limits of this check

PTX is NVIDIA's virtual instruction set. The hardware runs SASS, which `ptxas` generates from it.
The next step is checking the SASS (`cuobjdump -sass`) to see how these become real memory
instructions and fences on `sm_90`.