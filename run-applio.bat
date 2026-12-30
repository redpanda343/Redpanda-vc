@echo off
setlocal

if /i "%cd%"=="C:\Windows\System32" (
    color 0C
    echo Applio does not require administrator permissions and should be run as a regular user.
    echo.
    pause
    exit /b 1
)

cd /d "%~dp0"
for %%F in ("%~dp0.") do set "folder_name=%%~nF"
title %folder_name%

set "PYTHON="
if exist "env\Scripts\python.exe" set "PYTHON=env\Scripts\python.exe"
if not defined PYTHON if exist "env\python.exe" set "PYTHON=env\python.exe"
if not defined PYTHON (
    echo Please run 'run-install.bat' first to set up the environment.
    pause
    exit /b 1
)

"%PYTHON%" app.py --open
echo.
pause
