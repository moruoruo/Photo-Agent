@echo off
setlocal
cd /d "%~dp0"
set PYTHONUTF8=1
if exist "data\runtime\dml\onnxruntime" set "PYTHONPATH=%CD%\data\runtime\dml;%PYTHONPATH%"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" main.py --mode web
) else (
    python main.py --mode web
)
if errorlevel 1 pause
