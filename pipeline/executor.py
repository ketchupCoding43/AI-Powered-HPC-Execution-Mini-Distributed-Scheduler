from __future__ import annotations

import json
import logging
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

logger = logging.getLogger(__name__)

_BENCH_WRAPPER = r"""
from __future__ import annotations

import importlib.util
import json
import runpy
import sys
import time
from types import ModuleType


def _maybe_sync_gpu() -> None:
    # Best-effort sync across common GPU libs.
    try:
        import cupy as cp  # type: ignore

        cp.cuda.Stream.null.synchronize()
    except Exception:
        pass
    try:
        import torch  # type: ignore

        if hasattr(torch, "cuda") and torch.cuda.is_available():
            torch.cuda.synchronize()
    except Exception:
        pass


def _load_module(path: str) -> tuple[ModuleType, float]:
    t0 = time.perf_counter()
    spec = importlib.util.spec_from_file_location("_bench_target", path)
    if spec is None or spec.loader is None:
        raise RuntimeError("Unable to create module spec.")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)  # type: ignore[union-attr]
    t1 = time.perf_counter()
    return module, t1 - t0


def main() -> int:
    out_path = sys.argv[1]
    user_path = sys.argv[2]
    device = (sys.argv[3] if len(sys.argv) > 3 else "cpu").lower()

    result: dict = {
        "mode": None,
        "load_time_s": None,
        "work_time_s": None,
        "script_time_s": None,
        "fair_time_s": None,
        "device": device,
    }

    try:
        module, load_s = _load_module(user_path)
        result["load_time_s"] = load_s

        work_fn = None
        if callable(getattr(module, "work", None)):
            work_fn = getattr(module, "work")
            result["mode"] = "callable:work"
        elif callable(getattr(module, "main", None)):
            work_fn = getattr(module, "main")
            result["mode"] = "callable:main"

        if work_fn is not None:
            t0 = time.perf_counter()
            work_fn()
            if device == "gpu":
                _maybe_sync_gpu()
            t1 = time.perf_counter()
            result["work_time_s"] = t1 - t0
            result["fair_time_s"] = result["work_time_s"]
        else:
            # Fall back to script execution for arbitrary snippets.
            t0 = time.perf_counter()
            runpy.run_path(user_path, run_name="__main__")
            if device == "gpu":
                _maybe_sync_gpu()
            t1 = time.perf_counter()
            result["mode"] = "script"
            result["script_time_s"] = t1 - t0
            result["fair_time_s"] = result["script_time_s"]

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(result, f)
        return 0
    except Exception as e:
        result["mode"] = result["mode"] or "error"
        result["error"] = f"{type(e).__name__}: {e}"
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(result, f)
        except Exception:
            pass
        raise


if __name__ == "__main__":
    raise SystemExit(main())
"""


def execute_variants(
    original_code: str,
    optimized_code: str,
    predicted_target: str,
    force_gpu: bool = False,
    timeout_s: float = 10.0,
) -> dict:
    logger.info("Executor start (predicted_target=%s, force_gpu=%s, timeout_s=%s).", predicted_target, force_gpu, timeout_s)
    cpu = _run_code_subprocess(original_code, label="cpu", timeout_s=timeout_s)

    gpu_enabled = predicted_target.upper() == "GPU" or force_gpu
    gpu = None
    if gpu_enabled:
        gpu = _run_code_subprocess(optimized_code, label="gpu", timeout_s=timeout_s)
    else:
        logger.info("GPU run skipped (not predicted and not forced).")

    out = {
        "cpu": cpu,
        "gpu": gpu,
        "gpu_enabled": gpu_enabled,
    }
    logger.info(
        "Executor results: cpu_ok=%s cpu_time=%s gpu_enabled=%s gpu_ok=%s gpu_time=%s",
        cpu.get("ok"),
        cpu.get("time_s"),
        gpu_enabled,
        (gpu or {}).get("ok") if gpu is not None else None,
        (gpu or {}).get("time_s") if gpu is not None else None,
    )
    return out


def _run_code_subprocess(code: str, label: str, timeout_s: float) -> dict:
    # NOTE: This is a PoC runner. Do not execute untrusted code.
    run_id = uuid.uuid4().hex
    file_name = f"sem_exec_{label}_{run_id}.py"

    with tempfile.TemporaryDirectory(prefix="sem_exec_") as td:
        wrapper_path = Path(td) / "bench_wrapper.py"
        wrapper_path.write_text(_BENCH_WRAPPER.strip() + "\n", encoding="utf-8")

        script_path = Path(td) / file_name
        script_path.write_text(code, encoding="utf-8")

        metrics_path = Path(td) / f"metrics_{label}_{run_id}.json"
        cmd = [sys.executable, "-I", "-u", str(wrapper_path), str(metrics_path), str(script_path), label]
        start = time.perf_counter()
        try:
            logger.info("Running %s variant via subprocess.", label)
            p = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_s,
                check=False,
            )
            elapsed = time.perf_counter() - start
            if p.returncode != 0:
                logger.warning("%s variant returned non-zero exit code: %s", label, p.returncode)

            metrics = _read_metrics(metrics_path)
            return {
                "ok": p.returncode == 0,
                "returncode": p.returncode,
                "time_s": round(float(elapsed), 6),  # end-to-end
                "fair_time_s": metrics.get("fair_time_s"),
                "load_time_s": metrics.get("load_time_s"),
                "mode": metrics.get("mode"),
                "stdout": (p.stdout or "").strip(),
                "stderr": (p.stderr or "").strip(),
                "timeout": False,
            }
        except subprocess.TimeoutExpired as e:
            elapsed = time.perf_counter() - start
            logger.warning("%s variant timed out after %ss.", label, timeout_s)
            return {
                "ok": False,
                "returncode": None,
                "time_s": round(float(elapsed), 6),
                "fair_time_s": None,
                "load_time_s": None,
                "mode": "timeout",
                "stdout": (e.stdout or "").strip() if isinstance(e.stdout, str) else "",
                "stderr": (e.stderr or "").strip() if isinstance(e.stderr, str) else "",
                "timeout": True,
            }
        except Exception as e:
            logger.exception("%s variant failed to execute.", label)
            return {
                "ok": False,
                "returncode": None,
                "time_s": None,
                "fair_time_s": None,
                "load_time_s": None,
                "mode": "error",
                "stdout": "",
                "stderr": f"{type(e).__name__}: {e}",
                "timeout": False,
            }


def _read_metrics(path: Path) -> dict:
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        # Normalize numeric fields
        for k in ("fair_time_s", "load_time_s"):
            if k in data and data[k] is not None:
                try:
                    data[k] = round(float(data[k]), 6)
                except Exception:
                    data[k] = None
        return data
    except Exception:
        return {}
