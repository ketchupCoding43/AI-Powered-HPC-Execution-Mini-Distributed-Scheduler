from __future__ import annotations

import logging
import time
import uuid

from logging_ctx import log_run_context
from logging_setup import get_memory_handler

from .analyzer import analyze
from .benchmark import build_benchmark
from .benchmark import build_graph_base64
from .config import AppConfig
from .executors import cpu_executor, gpu_executor
from .models import Job, JobStatus
from .node_manager import NodeManager
from .predictor import predict
from .scheduler import Scheduler

logger = logging.getLogger(__name__)


class JobManager:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.node_manager = NodeManager(config)
        self.scheduler = Scheduler()
        self.jobs: list[Job] = []

    def list_jobs(self) -> list[Job]:
        return list(self.jobs)

    def get_job(self, job_id: str) -> Job | None:
        for j in self.jobs:
            if j.job_id == job_id:
                return j
        return None

    def clear(self) -> None:
        self.jobs = []

    def submit_and_run(self, *, name: str, code: str, compare: bool, force_gpu: bool) -> Job:
        job_id = f"job_{uuid.uuid4().hex[:8]}"
        job = Job(job_id=job_id, name=name or job_id, code=code, status="pending", created_at=time.time())
        self.jobs.insert(0, job)

        run_id = uuid.uuid4().hex[:10]
        with log_run_context(run_id):
            try:
                logger.info("Job submit (job_id=%s compare=%s force_gpu=%s).", job_id, compare, force_gpu)
                self._run_job(job, compare=compare, force_gpu=force_gpu)
            except Exception as e:
                job.status = "failed"
                job.error = f"{type(e).__name__}: {e}"
                logger.exception("Job failed (job_id=%s).", job_id)
            finally:
                job.logs = _collect_logs_for_run(run_id)
        return job

    def _run_job(self, job: Job, *, compare: bool, force_gpu: bool) -> None:
        job.status = "scheduled"
        nodes = self.node_manager.list_nodes()

        job.features = analyze(job.code)
        job.prediction = predict(job.features)

        requested = job.prediction.device
        if force_gpu:
            requested = "GPU"
            job.prediction.device = "GPU"
            job.prediction.reason = f"{job.prediction.reason} (forced GPU run)"

        node_id, device_used, note = self.scheduler.assign(requested, nodes)
        job.assigned_node = node_id
        job.scheduled_device = device_used
        job.scheduling_note = note

        if node_id is None:
            job.status = "failed"
            job.error = "No available nodes to schedule the job."
            return

        job.status = "running"
        self.node_manager.set_busy(node_id, job.job_id)
        try:
            # Always run CPU as baseline for benchmarking
            job.execution_cpu = cpu_executor.execute(job.code, node_id=(node_id if device_used == "CPU" else None), timeout_s=self.config.exec_timeout_s)

            job.execution_gpu = None
            if compare or device_used == "GPU":
                job.execution_gpu = gpu_executor.execute(job.code, node_id=(node_id if device_used == "GPU" else None), timeout_s=self.config.exec_timeout_s)

            job.benchmark = build_benchmark(job.execution_cpu, job.execution_gpu)
            job.graph_fair_base64 = build_graph_base64(
                cpu_s=job.execution_cpu.fair_s if job.execution_cpu else None,
                gpu_s=(job.execution_gpu.fair_s if job.execution_gpu and job.execution_gpu.ok else None),
                title="Fair compute time",
            )
            job.graph_e2e_base64 = build_graph_base64(
                cpu_s=job.execution_cpu.end_to_end_s if job.execution_cpu else None,
                gpu_s=(job.execution_gpu.end_to_end_s if job.execution_gpu and job.execution_gpu.ok else None),
                title="End-to-end latency",
            )
            job.status = "completed"
        finally:
            self.node_manager.set_idle(node_id)


def _collect_logs_for_run(run_id: str) -> list[str]:
    handler = get_memory_handler()
    if handler is None:
        return []
    lines: list[str] = []
    for rec in handler.snapshot():
        if rec.get("run_id") == run_id:
            lines.append(str(rec.get("message") or ""))
    return lines[-1000:]
