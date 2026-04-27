from __future__ import annotations

import logging
import time

logger = logging.getLogger(__name__)


def run_system_benchmarks(timeout_s: float = 10.0) -> dict:
    logger.info("System benchmarks start.")
    out = {
        "cpu_bench": _cpu_bench(),
        "gpu_bench": _gpu_bench(),
        "memory_bench": _memory_bench(),
    }
    logger.info("System benchmarks done.")
    return out


def _cpu_bench() -> dict:
    try:
        import numpy as np
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    n = 512
    a = np.random.rand(n, n).astype(np.float32)
    b = np.random.rand(n, n).astype(np.float32)

    start = time.perf_counter()
    c = a @ b
    _ = float(c[0, 0])
    elapsed = time.perf_counter() - start
    return {"ok": True, "time_s": round(float(elapsed), 6), "n": n}


def _gpu_bench() -> dict:
    try:
        import cupy as cp  # type: ignore
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}", "note": "Install CuPy + CUDA to enable GPU benchmark."}

    n = 1024
    a = cp.random.rand(n, n, dtype=cp.float32)
    b = cp.random.rand(n, n, dtype=cp.float32)

    # Warmup
    _ = a @ b
    cp.cuda.Stream.null.synchronize()

    start = time.perf_counter()
    c = a @ b
    cp.cuda.Stream.null.synchronize()
    _ = float(c[0, 0].get())
    elapsed = time.perf_counter() - start
    return {"ok": True, "time_s": round(float(elapsed), 6), "n": n}


def _memory_bench() -> dict:
    try:
        import psutil  # type: ignore
    except Exception as e:
        return {"ok": False, "error": f"{type(e).__name__}: {e}"}

    vm = psutil.virtual_memory()
    return {
        "ok": True,
        "total_gb": round(vm.total / (1024**3), 2),
        "available_gb": round(vm.available / (1024**3), 2),
        "used_percent": float(vm.percent),
    }
