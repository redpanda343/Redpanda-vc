@echo off
setlocal
title Tensorboard
cd /d "%~dp0"

set "PYTHON="
if exist "env\Scripts\python.exe" set "PYTHON=env\Scripts\python.exe"
if not defined PYTHON if exist "env\python.exe" set "PYTHON=env\python.exe"
if not defined PYTHON (
    echo Please run 'run-install.bat' first to set up the environment.
    pause
    exit /b 1
)

"%PYTHON%" core.py tensorboard
echo.
pause
