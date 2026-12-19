#!/usr/bin/env bash
# One-step launcher (Linux/macOS): creates a virtual environment on the first run, installs the
# requirements and starts NeuroViz AI at http://localhost:8000
# If the file is not executable after unzipping, start it with:  bash run_linux.sh
set -e
cd "$(dirname "$0")/backend"
if [ ! -d .venv ]; then python3 -m venv .venv; fi
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
