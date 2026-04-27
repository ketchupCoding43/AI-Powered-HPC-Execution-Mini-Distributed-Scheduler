from __future__ import annotations

import logging

from .config import AppConfig, gpu_available
from .models import Node

logger = logging.getLogger(__name__)


class NodeManager:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.nodes: list[Node] = []
        self._init_nodes()

    def _init_nodes(self) -> None:
        self.nodes = []
        for i in range(self.config.cpu_nodes):
            self.nodes.append(Node(node_id=f"cpu_{i+1}", type="CPU"))

        if gpu_available():
            for i in range(self.config.gpu_nodes):
                self.nodes.append(Node(node_id=f"gpu_{i+1}", type="GPU"))
            logger.info("GPU available: enabled %s GPU node(s).", self.config.gpu_nodes)
        else:
            logger.info("GPU not available: running in CPU-only mode.")

    def list_nodes(self) -> list[Node]:
        return list(self.nodes)

    def set_busy(self, node_id: str, job_id: str) -> None:
        for n in self.nodes:
            if n.node_id == node_id:
                n.status = "busy"
                n.running_job_id = job_id
                return

    def set_idle(self, node_id: str) -> None:
        for n in self.nodes:
            if n.node_id == node_id:
                n.status = "idle"
                n.running_job_id = None
                return

