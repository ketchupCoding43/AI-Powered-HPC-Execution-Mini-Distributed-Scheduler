from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def predict_target(features: dict) -> dict:
    logger.info("Cost model start.")
    model_path = Path("models") / "decision_tree.joblib"
    if model_path.exists():
        predicted = _predict_with_tree(features, model_path)
        if predicted:
            logger.info("Cost model predicted via tree: %s", predicted)
            return predicted

    predicted = _predict_with_rules(features)
    logger.info("Cost model predicted via rules: %s", predicted)
    return predicted


def _predict_with_rules(features: dict) -> dict:
    num_loops = int(features.get("num_loops") or 0)
    uses_numpy = bool(features.get("uses_numpy"))
    uses_cupy = bool(features.get("uses_cupy"))
    uses_torch = bool(features.get("uses_torch"))
    uses_cuda_hint = bool(features.get("uses_cuda_hint"))
    matrix_ops = bool(features.get("matrix_ops"))
    data_size = features.get("data_size")

    gpu_score = 0
    reasons: list[str] = []

    if uses_cupy:
        gpu_score += 5
        reasons.append("CuPy usage detected")
    if uses_cuda_hint:
        gpu_score += 4
        reasons.append("CUDA usage hint detected")
    if uses_torch:
        gpu_score += 2
        reasons.append("PyTorch usage detected")
    if matrix_ops:
        gpu_score += 3
        reasons.append("matrix operations detected")
    if uses_numpy:
        gpu_score += 1
        reasons.append("NumPy usage detected")
    if num_loops >= 2:
        gpu_score += 1
        reasons.append("multiple loops detected")
    if isinstance(data_size, int):
        if data_size >= 100000:
            gpu_score += 2
            reasons.append(f"large range size ({data_size}) detected")
        elif data_size >= 20000 and uses_numpy:
            gpu_score += 1
            reasons.append(f"moderate range size ({data_size}) with NumPy detected")

    predicted = "GPU" if gpu_score >= 3 else "CPU"
    confidence = min(0.95, max(0.55, 0.55 + 0.1 * gpu_score)) if predicted == "GPU" else min(0.95, max(0.55, 0.75 - 0.08 * gpu_score))
    reason = ", ".join(reasons) if reasons else "insufficient signal; defaulting to CPU"

    return {
        "predicted": predicted,
        "confidence": round(float(confidence), 2),
        "reason": reason,
        "model": "rules",
    }


def _predict_with_tree(features: dict, model_path: Path) -> dict | None:
    try:
        import joblib  # type: ignore
    except Exception:
        return None

    try:
        model = joblib.load(model_path)
    except Exception:
        return None

    x = [[
        int(features.get("num_loops") or 0),
        int(bool(features.get("uses_numpy"))),
        int(bool(features.get("matrix_ops"))),
        int(features.get("data_size") or 0),
    ]]

    try:
        pred = model.predict(x)[0]
        proba = model.predict_proba(x)[0] if hasattr(model, "predict_proba") else None
    except Exception:
        return None

    label = "GPU" if str(pred).upper() in {"GPU", "1", "TRUE"} else "CPU"
    confidence = None
    if proba is not None and len(proba) == 2:
        confidence = float(max(proba))

    return {
        "predicted": label,
        "confidence": round(confidence, 2) if confidence is not None else None,
        "reason": "decision tree prediction",
        "model": f"tree:{model_path.as_posix()}",
    }
