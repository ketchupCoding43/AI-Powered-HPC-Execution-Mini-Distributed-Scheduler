from __future__ import annotations

import base64
import io
import logging

logger = logging.getLogger(__name__)


def summarize_performance(execution: dict) -> dict:
    logger.info("Benchmark summarize start.")
    cpu_end_to_end = _safe_time(execution.get("cpu"), key="time_s")
    gpu_end_to_end = _safe_time(execution.get("gpu"), key="time_s") if execution.get("gpu_enabled") else None

    cpu_fair = _safe_time(execution.get("cpu"), key="fair_time_s")
    gpu_fair = _safe_time(execution.get("gpu"), key="fair_time_s") if execution.get("gpu_enabled") else None

    fair = _speedup_and_winner(cpu_fair, gpu_fair)
    e2e = _speedup_and_winner(cpu_end_to_end, gpu_end_to_end)

    out = {
        "cpu_end_to_end_s": cpu_end_to_end,
        "gpu_end_to_end_s": gpu_end_to_end,
        "cpu_fair_s": cpu_fair,
        "gpu_fair_s": gpu_fair,
        "speedup_fair": fair["speedup"],
        "winner_fair": fair["winner"],
        "speedup_end_to_end": e2e["speedup"],
        "winner_end_to_end": e2e["winner"],
    }
    logger.info("Benchmark summary: %s", out)
    return out


def build_graph_base64(perf: dict, *, kind: str) -> str | None:
    if kind == "fair":
        cpu = perf.get("cpu_fair_s")
        gpu = perf.get("gpu_fair_s")
        title = "Fair benchmark (child-measured work time)"
    else:
        cpu = perf.get("cpu_end_to_end_s")
        gpu = perf.get("gpu_end_to_end_s")
        title = "End-to-end latency (includes process startup)"

    if cpu is None:
        logger.warning("Graph skipped: CPU time unavailable.")
        return None

    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        logger.warning("Graph skipped: matplotlib unavailable.")
        return None

    labels = ["CPU", "GPU"]
    values = [cpu, gpu if gpu is not None else 0.0]

    fig, ax = plt.subplots(figsize=(5, 2.8))
    ax.bar(labels, values, color=["#3b82f6", "#22c55e"])
    ax.set_ylabel("Time (s)")
    ax.set_title(title)
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    if gpu is None:
        ax.text(1, values[1], "GPU not run", ha="center", va="bottom", fontsize=9)

    buf = io.BytesIO()
    fig.tight_layout()
    fig.savefig(buf, format="png", dpi=150)
    plt.close(fig)
    logger.info("Graph generated.")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _safe_time(block: dict | None, *, key: str) -> float | None:
    if not block:
        return None
    t = block.get(key)
    try:
        return float(t) if t is not None else None
    except Exception:
        return None


def _speedup_and_winner(cpu: float | None, gpu: float | None) -> dict:
    if cpu is None or gpu is None or gpu <= 0:
        return {"speedup": None, "winner": "CPU"}
    speedup = cpu / gpu
    return {"speedup": round(float(speedup), 3), "winner": "GPU" if speedup > 1.0 else "CPU"}
