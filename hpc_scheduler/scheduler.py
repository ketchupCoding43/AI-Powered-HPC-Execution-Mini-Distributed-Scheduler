from __future__ import annotations

import logging

from .models import Device, Node

logger = logging.getLogger(__name__)


class Scheduler:
    def __init__(self) -> None:
        self._rr_index: dict[str, int] = {"CPU": 0, "GPU": 0}

    def assign(self, requested: Device, nodes: list[Node]) -> tuple[str | None, Device, str]:
        """
        Returns (node_id, device_used, note).
        device_used may differ from requested when falling back.
        """
        desired_type = requested
        eligible = [n for n in nodes if n.type == desired_type and n.status == "idle"]

        if not eligible and requested == "GPU":
            # Graceful fallback
            note = "No GPU node available; falling back to CPU."
            eligible = [n for n in nodes if n.type == "CPU" and n.status == "idle"]
            if not eligible:
                return None, "CPU", "No available nodes."
            return self._round_robin("CPU", eligible), "CPU", note

        if not eligible:
            return None, requested, "No available nodes."

        return self._round_robin(desired_type, eligible), requested, "Scheduled successfully."

    def _round_robin(self, node_type: str, eligible: list[Node]) -> str:
        idx = self._rr_index.get(node_type, 0) % len(eligible)
        self._rr_index[node_type] = (idx + 1) % len(eligible)
        return eligible[idx].node_id

