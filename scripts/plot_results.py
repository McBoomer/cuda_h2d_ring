import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
CSV = ROOT / "results-h100" / "bench_h100.csv"
OUT = ROOT / "docs"

MODES = [("ring", "ring (persistent kernel)", "#2b6cb0"),
         ("copy_launch", "copy + launch per batch", "#c05621"),
         ("cuda_graph", "CUDA Graph per batch", "#6b46c1")]

# nsys --cuda-graph-trace=node, batch 8, H100 (results-h100/profile_b8.txt)
H2D_COPY_US = 1.185
KERNEL_US = {"copy_launch": 1.644, "cuda_graph": 1.823}


def load():
    rates = defaultdict(list)
    with open(CSV) as f:
        rows = csv.DictReader(line for line in f if not line.startswith("#"))
        for r in rows:
            assert r["pass"] == "PASS", r
            rates[(r["mode"], int(r["batch"]))].append(float(r["mitems_per_sec"]))
    return rates


def throughput_chart(rates):
    batches = sorted({b for _, b in rates})
    fig, ax = plt.subplots(figsize=(8, 5))
    for mode, label, color in MODES:
        med = [statistics.median(rates[(mode, b)]) for b in batches]
        lo = [m - min(rates[(mode, b)]) for m, b in zip(med, batches)]
        hi = [max(rates[(mode, b)]) - m for m, b in zip(med, batches)]
        ax.errorbar(batches, med, yerr=[lo, hi], marker="o", capsize=3, label=label, color=color)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batches)
    ax.set_xticklabels([str(b) for b in batches])
    ax.set_xlabel("items per batch (64-byte items)")
    ax.set_ylabel("throughput (million items/s, median of 5 runs)")
    ax.set_title("CPU → GPU throughput on H100 (PCIe Gen5 x16)")
    ax.axvspan(96, 160, color="grey", alpha=0.15, label="crossover (~100-128 items)")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "throughput_vs_batch.png", dpi=160)


def breakdown_chart(rates):
    per_batch = {m: 8 / statistics.median(rates[(m, 8)]) for m, _, _ in MODES}
    fig, ax = plt.subplots(figsize=(8, 3.6))
    names = ["copy_launch", "cuda_graph", "ring"]
    labels = ["copy + launch", "CUDA Graph", "ring"]
    for i, m in enumerate(names):
        if m == "ring":
            ax.barh(i, per_batch[m], color="#2b6cb0", label="ring: total per 8 items")
            continue
        copy = H2D_COPY_US
        kern = KERNEL_US[m]
        other = per_batch[m] - copy - kern
        ax.barh(i, copy, color="#90cdf4", label="H2D copy (GPU)" if i == 0 else None)
        ax.barh(i, kern, left=copy, color="#4299e1", label="verify kernel (GPU)" if i == 0 else None)
        ax.barh(i, other, left=copy + kern, color="#e2e8f0", hatch="//", edgecolor="#718096",
                label="CPU launch + sync (GPU idle)" if i == 0 else None)
    for i, m in enumerate(names):
        ax.text(per_batch[m] + 0.08, i, f"{per_batch[m]:.2f} µs", va="center")
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(labels)
    ax.set_xlabel("time per batch of 8 items (µs)")
    ax.set_title("Where the time goes at batch size 8")
    ax.set_xlim(0, max(per_batch.values()) * 1.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "batch8_breakdown.png", dpi=160)


def summary_table(rates):
    batches = sorted({b for _, b in rates})
    print("| batch | ring Mit/s | copy + launch Mit/s | CUDA Graph Mit/s | ring vs copy | ring vs graph |")
    print("|---:|---:|---:|---:|---:|---:|")
    for b in batches:
        r, c, g = (statistics.median(rates[(m, b)]) for m, _, _ in MODES)
        print(f"| {b} | {r:.2f} | {c:.2f} | {g:.2f} | {r / c:.2f}x | {r / g:.2f}x |")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    data = load()
    throughput_chart(data)
    breakdown_chart(data)
    summary_table(data)
    print(f"wrote {OUT / 'throughput_vs_batch.png'} and {OUT / 'batch8_breakdown.png'}")