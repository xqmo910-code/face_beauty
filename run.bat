@echo off
chcp 65001 >nul 2>&1
setlocal

cd /d "%~dp0"

if exist ".venv\Scripts\python.exe" (
    set "PYTHON_BIN=.venv\Scripts\python.exe"
) else (
    set "PYTHON_BIN=python"
)

%PYTHON_BIN% app.py %*
