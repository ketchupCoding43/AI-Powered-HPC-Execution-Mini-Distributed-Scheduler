from __future__ import annotations

import base64
import io
import logging

from .models import BenchmarkResult, Device, ExecutionResult

logger = logging.getLogger(__name__)


def build_benchmark(cpu: ExecutionResult | None, gpu: ExecutionResult | None) -> BenchmarkResult:
    cpu_fair = cpu.fair_s if cpu else None
    gpu_fair = gpu.fair_s if gpu and gpu.ok else None
    cpu_e2e = cpu.end_to_end_s if cpu else None
    gpu_e2e = gpu.end_to_end_s if gpu and gpu.ok else None

    fair = _speedup(cpu_fair, gpu_fair)
    e2e = _speedup(cpu_e2e, gpu_e2e)

    insight = _insight(cpu=cpu, gpu=gpu, fair=fair, e2e=e2e)
    return BenchmarkResult(
        speedup_fair=fair["speedup"],
        speedup_end_to_end=e2e["speedup"],
        winner_fair=fair["winner"],
        winner_end_to_end=e2e["winner"],
        insight=insight,
    )

def build_graph_base64(*, cpu_s: float | None, gpu_s: float | None, title: str) -> str | None:
    if cpu_s is None:
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return None

    labels = ["CPU", "GPU"]
    values = [float(cpu_s), float(gpu_s) if gpu_s is not None else 0.0]

    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.bar(labels, values, color=["#3b82f6", "#22c55e"])
    ax.set_ylabel("Time (s)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.35)
    if gpu_s is None:
        ax.text(1, values[1], "GPU not run", ha="center", va="bottom", fontsize=9)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _speedup(cpu: float | None, gpu: float | None) -> dict:
    if cpu is None or gpu is None or gpu <= 0:
        return {"speedup": None, "winner": "CPU"}
    s = cpu / gpu
    return {"speedup": round(float(s), 3), "winner": "GPU" if s > 1.0 else "CPU"}


def _insight(*, cpu: ExecutionResult | None, gpu: ExecutionResult | None, fair: dict, e2e: dict) -> str:
    if gpu is None:
        return "GPU comparison was not run."
    if not gpu.ok:
        return "GPU run failed or is unavailable; using CPU results only."
    if fair["speedup"] is None:
        return "Insufficient timing data to compute fair speedup."

    if fair["winner"] == "GPU" and (e2e["winner"] == "CPU"):
        return "GPU compute is faster, but end-to-end is slower (startup/overhead dominates)."
    if fair["winner"] == "CPU" and (e2e["winner"] == "CPU"):
        return "CPU is faster here; job may be too small for GPU overhead to pay off."
    if fair["winner"] == "GPU" and (e2e["winner"] == "GPU"):
        return "GPU is faster for this workload (both fair and end-to-end)."
    return "Mixed results; consider larger workloads or reducing overhead for GPU runs."
