from __future__ import annotations

import logging

from .models import CodeFeatures, PredictionResult

logger = logging.getLogger(__name__)


def predict(features: CodeFeatures) -> PredictionResult:
    # Strong signals
    if features.uses_cupy or features.uses_cuda_hint:
        return PredictionResult(device="GPU", reason="CuPy/CUDA usage detected", confidence=0.95)

    if features.matrix_ops > 0 and features.estimated_intensity in {"medium", "high"}:
        return PredictionResult(device="GPU", reason="Matrix operations with moderate/high intensity detected", confidence=0.85)

    if features.loop_count >= 1 and not features.uses_numpy and features.matrix_ops == 0:
        return PredictionResult(device="CPU", reason="Loop-heavy Python workload without vectorized ops", confidence=0.85)

    if features.array_ops > 0 and features.estimated_intensity == "low" and features.matrix_ops == 0:
        return PredictionResult(device="CPU", reason="Small array operations; GPU overhead likely dominates", confidence=0.8)

    return PredictionResult(device="CPU", reason="Insufficient signal; defaulting to CPU", confidence=0.75)

