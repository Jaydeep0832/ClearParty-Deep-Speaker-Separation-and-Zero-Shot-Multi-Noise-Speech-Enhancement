@echo off
setlocal EnableExtensions EnableDelayedExpansion
title ClearParty Speech Demo (CPU only)
cd /d "%~dp0"

echo ======================================================================
echo   ClearParty - Speech Enhancement and Two-Speaker Separation (CPU demo)
echo ======================================================================
echo.

rem ---------------------------------------------------------------- 1. Python 3.12
set "PY="
where py >nul 2>nul
if not errorlevel 1 (
    py -3.12 -c "import sys" >nul 2>nul
    if not errorlevel 1 set "PY=py -3.12"
)
if not defined PY (
    where python >nul 2>nul
    if not errorlevel 1 (
        for /f "delims=" %%v in ('python -c "import sys;print('%%d.%%d'%%sys.version_info[:2])" 2^>nul') do set "PYV=%%v"
        if "!PYV!"=="3.12" set "PY=python"
    )
)
if not defined PY (
    echo [ERROR] Python 3.12 ^(64-bit^) was not found.
    echo         Install it from https://www.python.org/downloads/release/python-3128/
    echo         and tick "Add python.exe to PATH" during setup, then run this file again.
    goto :fail
)
echo [1/4] Using Python: %PY%

rem ---------------------------------------------------------------- 2. virtual environment
if not exist ".venv\Scripts\python.exe" (
    echo [2/4] Creating virtual environment in .venv ...
    %PY% -m venv .venv
    if errorlevel 1 ( echo [ERROR] Could not create the virtual environment. & goto :fail )
) else (
    echo [2/4] Virtual environment found ^(.venv^)
)
set "VPY=%~dp0.venv\Scripts\python.exe"

rem ---------------------------------------------------------------- 3. dependencies (installed once)
if not exist ".venv\deps_installed.txt" (
    echo [3/4] Installing dependencies - first run only, about 1.5 GB download, 5-15 min ...
    "%VPY%" -m pip install --upgrade pip >nul
    "%VPY%" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo [ERROR] Installing requirements.txt failed. Check the internet connection / proxy and run again.
        goto :fail
    )
    echo        Trying the optional PESQ package ^(needs Microsoft C++ Build Tools^) ...
    "%VPY%" -m pip install -r requirements-optional.txt >nul 2>nul
    if errorlevel 1 (
        echo        [note] optional 'pesq' not installed - live PESQ disabled, pre-computed PESQ is still shown.
    ) else (
        echo        PESQ installed.
    )
    echo ok> ".venv\deps_installed.txt"
) else (
    echo [3/4] Dependencies already installed
)

rem ---------------------------------------------------------------- 3b. pretrained weights (only missing in a git checkout)
if not exist "models\pretrained\MossFormer2_SS_16K.pt" (
    echo        Downloading pretrained models from HuggingFace ^(about 1.2 GB, once^) ...
    "%VPY%" download_models.py
    if errorlevel 1 ( echo [ERROR] Model download failed. Check the internet connection. & goto :fail )
)

rem ---------------------------------------------------------------- 4. choose what to run
echo.
echo [4/4] What would you like to do?
echo    1 = Open the pre-computed results report        (instant, recommended for the presentation)
echo    2 = LIVE CPU demo: 20 s excerpt per task + report (about 5-10 minutes)
echo    3 = FULL pipeline on CPU: all 10 files            (about 1.5-3 hours on a laptop CPU)
echo    (option 1 is chosen automatically after 30 seconds)
choice /c 123 /t 30 /d 1 /n /m "Your choice [1/2/3]: "
set "SEL=%errorlevel%"
echo.

if "%SEL%"=="3" (
    "%VPY%" src\run_pipeline.py --mode full --model finetuned
) else if "%SEL%"=="2" (
    "%VPY%" src\run_pipeline.py --mode quick --excerpt 20
) else (
    "%VPY%" src\run_pipeline.py --mode report
)
if errorlevel 1 (
    echo [ERROR] The pipeline stopped with an error - see the messages above.
    goto :fail
)

if exist "outputs\results_report.html" (
    echo Opening outputs\results_report.html in your browser ...
    start "" "%~dp0outputs\results_report.html"
) else (
    echo [ERROR] outputs\results_report.html was not created.
    goto :fail
)
echo.
echo Done. Close this window when you are finished.
pause
exit /b 0

:fail
echo.
echo The demo did not finish. Read the message above; README.md has a troubleshooting section.
pause
exit /b 1
