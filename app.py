from __future__ import annotations

import logging
import os

from flask import Flask, redirect, render_template, request, url_for

from logging_setup import configure_logging

logger = logging.getLogger("app")

from hpc_scheduler.config import AppConfig
from hpc_scheduler.job_manager import JobManager


DEMO_JOBS: dict[str, dict[str, str]] = {
    "cpu_loop": {
        "name": "CPU Loop Test",
        "code": "total = 0\nfor i in range(10_000_000):\n    total += i\nprint(total)\n",
    },
    "gpu_matrix": {
        "name": "Matrix Multiplication Test",
        "code": "import numpy as np\n\n"
        "def work():\n"
        "    a = np.random.rand(2000, 2000).astype(np.float32)\n"
        "    b = np.random.rand(2000, 2000).astype(np.float32)\n"
        "    c = a @ b\n"
        "    print(float(c[0, 0]))\n",
    },
    "small_edge": {
        "name": "Small Array Edge Case",
        "code": "import numpy as np\n\ndef work():\n    a = np.array([1, 2, 3])\n    b = np.array([4, 5, 6])\n    print(a + b)\n",
    },
}


def create_app() -> Flask:
    configure_logging()
    app = Flask(__name__)
    cfg = AppConfig(
        exec_timeout_s=float(os.getenv("EXEC_TIMEOUT_S", "15")),
        max_code_chars=int(os.getenv("MAX_CODE_CHARS", "80000")),
        cpu_nodes=int(os.getenv("CPU_NODES", "2")),
        gpu_nodes=int(os.getenv("GPU_NODES", "1")),
    )
    job_manager = JobManager(cfg)

    @app.get("/")
    def index():
        demo = request.args.get("demo") or ""
        selected_code = DEMO_JOBS.get(demo, {}).get("code", "")
        selected_name = DEMO_JOBS.get(demo, {}).get("name", "")

        job_id = request.args.get("job_id")
        selected_job = job_manager.get_job(job_id) if job_id else None

        return render_template(
            "index.html",
            jobs=job_manager.list_jobs(),
            nodes=job_manager.node_manager.list_nodes(),
            selected_job=selected_job,
            demo_jobs=DEMO_JOBS,
            demo=demo,
            code=selected_code,
            name=selected_name,
        )

    @app.post("/submit")
    def submit():
        code = (request.form.get("code") or "").strip()
        force_gpu = bool(request.form.get("force_gpu"))
        compare = bool(request.form.get("compare"))
        name = (request.form.get("name") or "").strip()

        if not code:
            return redirect(url_for("index"))
        if len(code) > cfg.max_code_chars:
            code = code[: cfg.max_code_chars]

        logger.info("Submit requested (compare=%s force_gpu=%s code_chars=%s).", compare, force_gpu, len(code))
        job = job_manager.submit_and_run(name=name or "Untitled Job", code=code, compare=compare, force_gpu=force_gpu)
        return redirect(url_for("index", job_id=job.job_id))

    @app.post("/clear")
    def clear():
        job_manager.clear()
        return redirect(url_for("index"))

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.getenv("PORT", "5000")), debug=True)
