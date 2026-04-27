$ErrorActionPreference = "Stop"

Set-Location $PSScriptRoot

$pythonCmd = $null
if (Get-Command python -ErrorAction SilentlyContinue) {
  $pythonCmd = "python"
} elseif (Get-Command py -ErrorAction SilentlyContinue) {
  $pythonCmd = "py"
}

if (-not $pythonCmd) {
  throw "Python not found. Install Python 3.10+ and ensure it is on PATH, then re-run."
}

if (-not (Test-Path ".venv")) {
  & $pythonCmd -m venv .venv
}

.\.venv\Scripts\Activate.ps1
& $pythonCmd -m pip install --upgrade pip
pip install -r requirements.txt

& $pythonCmd app.py
