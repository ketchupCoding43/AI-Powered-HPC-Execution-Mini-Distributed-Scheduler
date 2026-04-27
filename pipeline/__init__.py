from __future__ import annotations

import logging
import uuid

from logging_ctx import log_run_context
from logging_setup import get_memory_handler

from .analyzer import analyze_code
from .benchmark import build_graph_base64, summarize_performance
from .cost_model import predict_target
from .executor import execute_variants
from .system_bench import run_system_benchmarks
from .translator import translate_code

logger = logging.getLogger("pipeline")


def run_pipeline(code: str, exec_timeout_s: float = 10.0, force_gpu: bool = False) -> dict:
    run_id = uuid.uuid4().hex[:10]
    with log_run_context(run_id):
        logger.info("Pipeline start (force_gpu=%s).", force_gpu)
        try:
            features = analyze_code(code)
            decision = predict_target(features)

            translation_target = "GPU" if force_gpu else decision["predicted"]
            translated = translate_code(code, translation_target)
            execution = execute_variants(
                original_code=code,
                optimized_code=translated["code"],
                predicted_target=decision["predicted"],
                force_gpu=force_gpu,
                timeout_s=exec_timeout_s,
            )

            perf = summarize_performance(execution)
            graph_fair_b64 = build_graph_base64(perf, kind="fair")
            graph_e2e_b64 = build_graph_base64(perf, kind="e2e")
            sysbench = run_system_benchmarks(timeout_s=exec_timeout_s)

            logs = _collect_logs_for_run(run_id)
            logger.info("Pipeline end.")

            return {
                "run_id": run_id,
                "decision": decision,
                "features": features,
                "translated": translated,
                "execution": execution,
                "performance": perf,
                "graph_fair_base64": graph_fair_b64,
                "graph_e2e_base64": graph_e2e_b64,
                "system_bench": sysbench,
                "force_gpu": force_gpu,
                "logs": logs,
            }
        except Exception as e:
            logger.exception("Pipeline crashed.")
            logs = _collect_logs_for_run(run_id)
            return {
                "run_id": run_id,
                "error": f"{type(e).__name__}: {e}",
                "force_gpu": force_gpu,
                "logs": logs,
            }


def _collect_logs_for_run(run_id: str) -> list[str]:
    handler = get_memory_handler()
    if handler is None:
        return []

    lines: list[str] = []
    for rec in handler.snapshot():
        if rec.get("run_id") != run_id:
            continue
        lines.append(str(rec.get("message") or ""))

    return lines[-800:]
