# AGENTS.md

## Project Context

This repository contains an AI-Powered HPC Execution & Mini Distributed Scheduling System.

The project is a Python Proof of Concept that:

- Accepts multiple Python jobs.
- Analyzes each job.
- Predicts whether it should run on CPU or GPU.
- Schedules jobs across simulated CPU/GPU nodes.
- Executes jobs.
- Benchmarks performance.
- Displays results through a Flask dashboard.

The goal is to upgrade this into a clean, modular, runnable, demo-ready project.

---

## Main Objective

Keep `app.py` as the main entry point and ensure:

```text
python app.py
```

launches the dashboard at:

```text
http://localhost:5000
```

---

## Implementation Rules

1. Keep the code simple and readable.
2. Prefer modular files over one large script (but keep `app.py` working).
3. Do not remove the educational purpose of the project.
4. Make GPU support optional.
5. If CuPy or CUDA is unavailable, fall back gracefully.
6. Add clear error handling.
7. Add tests where possible.
8. Avoid unsafe assumptions when executing user code.
9. Use subprocess timeouts for execution.
10. Keep the project runnable on a normal laptop without GPU.

---

## Target Structure (Guidance)

```text
hpc_scheduler/
├── __init__.py
├── config.py
├── models.py
├── job_manager.py
├── analyzer.py
├── predictor.py
├── scheduler.py
├── node_manager.py
├── benchmark.py
└── executors/
    ├── __init__.py
    ├── base_executor.py
    ├── cpu_executor.py
    └── gpu_executor.py
```

