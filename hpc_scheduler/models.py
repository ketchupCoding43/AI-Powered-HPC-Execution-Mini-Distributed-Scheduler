from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

Device = Literal["CPU", "GPU"]
JobStatus = Literal["pending", "scheduled", "running", "completed", "failed"]
NodeStatus = Literal["idle", "busy", "offline"]
NodeType = Literal["CPU", "GPU"]


@dataclass
class CodeFeatures:
    loop_count: int = 0
    uses_numpy: bool = False
    uses_cupy: bool = False
    uses_torch: bool = False
    uses_cuda_hint: bool = False
    matrix_ops: int = 0
    array_ops: int = 0
    large_constants: int = 0
    estimated_intensity: Literal["low", "medium", "high"] = "low"


@dataclass
class PredictionResult:
    device: Device
    reason: str
    confidence: float | None = None
    model: str = "rules"


@dataclass
class ExecutionResult:
    ok: bool
    device: Device
    node_id: str | None
    returncode: int | None
    stdout: str
    stderr: str
    timeout: bool
    end_to_end_s: float | None
    fair_s: float | None
    load_s: float | None
    mode: str | None
    error: str | None = None


@dataclass
class BenchmarkResult:
    speedup_fair: float | None
    speedup_end_to_end: float | None
    winner_fair: Device
    winner_end_to_end: Device
    insight: str


@dataclass
class Node:
    node_id: str
    type: NodeType
    status: NodeStatus = "idle"
    running_job_id: str | None = None


@dataclass
class Job:
    job_id: str
    name: str
    code: str
    status: JobStatus = "pending"
    features: CodeFeatures | None = None
    prediction: PredictionResult | None = None
    assigned_node: str | None = None
    scheduled_device: Device | None = None
    scheduling_note: str | None = None
    execution_cpu: ExecutionResult | None = None
    execution_gpu: ExecutionResult | None = None
    benchmark: BenchmarkResult | None = None
    graph_fair_base64: str | None = None
    graph_e2e_base64: str | None = None
    logs: list[str] = field(default_factory=list)
    created_at: float | None = None
    error: str | None = None
