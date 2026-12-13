@echo off
setlocal
title Applio

set "PYTHON="
if exist "env\Scripts\python.exe" set "PYTHON=env\Scripts\python.exe"
if not defined PYTHON if exist "env\python.exe" set "PYTHON=env\python.exe"
if not defined PYTHON (
    echo Please run 'run-install.bat' first to set up the environment.
    pause
    exit /b 1
)

set HIP_VISIBLE_DEVICES="0"
set ZLUDA_COMGR_LOG_LEVEL=1
SET DISABLE_ADDMM_CUDA_LT=1
zluda\zluda.exe -- "%PYTHON%" app.py --open
echo.
pause
