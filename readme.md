# AI-Powered HPC Execution & Mini Distributed Scheduling System (Flask)

## Overview

This is a Proof of Concept project that simulates an intelligent execution layer for heterogeneous CPU/GPU environments.

It:

1. Accepts multiple user-submitted Python jobs (in a queue).
2. Analyzes code features.
3. Predicts CPU vs GPU.
4. Schedules jobs to simulated CPU/GPU nodes.
5. Executes jobs (GPU/CuPy is optional).
6. Benchmarks both **fair compute time** and **end-to-end latency**.
7. Shows results in a local Flask dashboard.

## Safety Note

This project executes user-provided code via subprocess for demo/educational purposes.
It is **not** a secure sandbox. Do not run untrusted code.

## Install (Windows PowerShell)

```powershell
cd "D:\Sem Project"
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

If your `.venv` was copied from another machine and Python fails to run, delete the `.venv/` folder and recreate it.

## Run

```powershell
python app.py
```

Open: http://localhost:5000

## Demo Jobs

The dashboard includes demo buttons:

- CPU loop
- GPU matrix (NumPy; will attempt CuPy translation when GPU is available)
- Edge case (small arrays)

## Timing Definitions

- **End-to-end**: includes Python process startup, imports, setup, and execution.
- **Fair**: measured inside the child process. If your job defines `work()` (preferred) or `main()`, only that function is timed.

## GPU Notes (Optional)

- GPU execution uses CuPy when available.
- CuPy is not installed by default via `requirements.txt` because it depends on your CUDA version.

