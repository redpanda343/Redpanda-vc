@echo off
setlocal enabledelayedexpansion
title Redpanda-VC Installer

echo Welcome to the Redpanda-VC Installer!
echo.

cd /d "%~dp0"
set "INSTALL_DIR=%cd%"
set "ENV_DIR=%INSTALL_DIR%\env"
set "ENV_PYTHON=%ENV_DIR%\Scripts\python.exe"
set "PYTHON_VERSION=3.13"
set "TORCH_BACKEND=%UV_TORCH_BACKEND%"
if "%TORCH_BACKEND%"=="" set "TORCH_BACKEND=auto"

for /f %%T in ('powershell -NoProfile -Command "[DateTimeOffset]::UtcNow.ToUnixTimeSeconds()"') do set "startEpoch=%%T"

call :install_uv
if errorlevel 1 goto :fail

call :create_venv
if errorlevel 1 goto :fail

call :install_dependencies
if errorlevel 1 goto :fail

if defined startEpoch (
    for /f %%E in ('powershell -NoProfile -Command "[Math]::Max(0, [DateTimeOffset]::UtcNow.ToUnixTimeSeconds() - %startEpoch%)"') do set "elapsed=%%E"
)
if defined elapsed (
    set /a hours=elapsed / 3600
    set /a minutes=(elapsed %% 3600) / 60
    set /a seconds=elapsed %% 60
    echo Installation time: !hours! hours, !minutes! minutes, !seconds! seconds.
    echo.
)

echo Redpanda-VC has been installed successfully!
echo To start the WebUI, run 'run-applio.bat'.
echo.
pause
exit /b 0

:find_uv
set "UV_BIN="
for /f "delims=" %%I in ('where uv 2^>nul') do (
    if not defined UV_BIN set "UV_BIN=%%I"
)
if not defined UV_BIN if exist "%UserProfile%\.local\bin\uv.exe" set "UV_BIN=%UserProfile%\.local\bin\uv.exe"
if not defined UV_BIN if exist "%UserProfile%\.cargo\bin\uv.exe" set "UV_BIN=%UserProfile%\.cargo\bin\uv.exe"
exit /b 0

:install_uv
call :find_uv
if defined UV_BIN (
    echo Using uv at "%UV_BIN%"
    echo.
    exit /b 0
)

echo uv not found. Installing standalone uv...
powershell -NoProfile -ExecutionPolicy ByPass -Command "$ProgressPreference = 'SilentlyContinue'; irm https://astral.sh/uv/install.ps1 | iex"
if errorlevel 1 (
    echo uv installation failed. Please check your internet connection and try again.
    exit /b 1
)

call :find_uv
if not defined UV_BIN (
    echo uv was installed, but uv.exe could not be located.
    exit /b 1
)
echo uv installation complete ("%UV_BIN%").
echo.
exit /b 0

:create_venv
if exist "%ENV_PYTHON%" if exist "%ENV_DIR%\pyvenv.cfg" (
    echo Existing virtual environment found at "%ENV_DIR%". Reusing it...
    echo.
    exit /b 0
)

if exist "%ENV_DIR%" (
    echo Replacing legacy or incomplete environment at "%ENV_DIR%"...
    "%UV_BIN%" venv --python %PYTHON_VERSION% --clear "%ENV_DIR%"
) else (
    echo Creating Python %PYTHON_VERSION% virtual environment at "%ENV_DIR%"...
    "%UV_BIN%" venv --python %PYTHON_VERSION% "%ENV_DIR%"
)
if errorlevel 1 exit /b 1
echo Virtual environment ready.
echo.
exit /b 0

:install_dependencies
echo Installing dependencies (PyTorch backend: %TORCH_BACKEND%)...
"%UV_BIN%" pip install --python "%ENV_PYTHON%" --torch-backend=%TORCH_BACKEND% -r "%INSTALL_DIR%\requirements.txt"
if errorlevel 1 exit /b 1
"%UV_BIN%" pip install --python "%ENV_PYTHON%" --no-deps swift-f0==0.3.0
if errorlevel 1 exit /b 1
echo Dependencies installation complete.
echo.
exit /b 0

:fail
echo.
echo An error occurred during installation. Please check the output above for details.
pause
exit /b 1
