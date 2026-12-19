@echo off
rem One-step launcher (Windows): creates a virtual environment on the first run, installs the
rem requirements and starts NeuroViz AI at http://localhost:8000
cd /d "%~dp0backend"
if not exist .venv (
    where py >nul 2>nul && (py -m venv .venv) || (python -m venv .venv)
)
call .venv\Scripts\activate.bat
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
