from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import time
import uuid
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class SubprocessOutcome:
    ok: bool
    returncode: int | None
    stdout: str
    stderr: str
    timeout: bool
    end_to_end_s: float | None
    fair_s: float | None
    load_s: float | None
    mode: str | None
    error: str | None = None


_BENCH_WRAPPER = r"""
from __future__ import annotations

import importlib.util
import json
import runpy
import sys
import time
from types import ModuleType


def _maybe_sync_gpu() -> None:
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

    result: dict = {"mode": None, "load_time_s": None, "fair_time_s": None, "device": device}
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

        t0 = time.perf_counter()
        if work_fn is not None:
            work_fn()
        else:
            runpy.run_path(user_path, run_name="__main__")
            result["mode"] = "script"
        if device == "gpu":
            _maybe_sync_gpu()
        t1 = time.perf_counter()

        result["fair_time_s"] = t1 - t0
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


def run_code_subprocess(code: str, *, label: str, timeout_s: float, device: str) -> SubprocessOutcome:
    run_id = uuid.uuid4().hex
    file_name = f"hpc_job_{label}_{run_id}.py"

    with tempfile.TemporaryDirectory(prefix="hpc_job_") as td:
        td_path = Path(td)
        wrapper_path = td_path / "bench_wrapper.py"
        wrapper_path.write_text(_BENCH_WRAPPER.strip() + "\n", encoding="utf-8")

        script_path = td_path / file_name
        script_path.write_text(code, encoding="utf-8")

        metrics_path = td_path / f"metrics_{label}_{run_id}.json"
        cmd = [sys.executable, "-I", "-u", str(wrapper_path), str(metrics_path), str(script_path), device]

        start = time.perf_counter()
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, check=False)
            elapsed = time.perf_counter() - start
            metrics = _read_metrics(metrics_path)
            return SubprocessOutcome(
                ok=p.returncode == 0,
                returncode=p.returncode,
                stdout=(p.stdout or "").strip(),
                stderr=(p.stderr or "").strip(),
                timeout=False,
                end_to_end_s=round(float(elapsed), 6),
                fair_s=metrics.get("fair_time_s"),
                load_s=metrics.get("load_time_s"),
                mode=metrics.get("mode"),
                error=metrics.get("error"),
            )
        except subprocess.TimeoutExpired as e:
            elapsed = time.perf_counter() - start
            return SubprocessOutcome(
                ok=False,
                returncode=None,
                stdout=(e.stdout or "").strip() if isinstance(e.stdout, str) else "",
                stderr=(e.stderr or "").strip() if isinstance(e.stderr, str) else "",
                timeout=True,
                end_to_end_s=round(float(elapsed), 6),
                fair_s=None,
                load_s=None,
                mode="timeout",
                error="TimeoutExpired",
            )
        except Exception as e:
            return SubprocessOutcome(
                ok=False,
                returncode=None,
                stdout="",
                stderr=f"{type(e).__name__}: {e}",
                timeout=False,
                end_to_end_s=None,
                fair_s=None,
                load_s=None,
                mode="error",
                error=f"{type(e).__name__}: {e}",
            )


def _read_metrics(path: Path) -> dict:
    try:
        if not path.exists():
            return {}
        data = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(data, dict):
            return {}
        for k in ("fair_time_s", "load_time_s"):
            if k in data and data[k] is not None:
                try:
                    data[k] = round(float(data[k]), 6)
                except Exception:
                    data[k] = None
        return data
    except Exception:
        return {}

