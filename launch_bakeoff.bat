@echo off
setlocal EnableExtensions
set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
for /f %%i in ('powershell -NoProfile -Command "Get-Date -Format yyyy-MM-dd_HH:mm:ss"') do set "TS=%%i"
echo([%TS%] Local Skin Editor - Phase 0 Bake-Off Launcher
echo([%TS%] Root: %ROOT%
set "VENV_PY=%ROOT%\.venv\Scripts\python.exe"
if not exist "%VENV_PY%" (
    echo([ERROR] Virtual environment not found at "%VENV_PY%".
    pause
    exit /b 1
)
set "HF_HOME=%ROOT%\hf_cache"
set "HUGGINGFACE_HUB_CACHE=%ROOT%\hf_cache\hub"
set "TMP=%ROOT%\.tmp"
set "TEMP=%ROOT%\.tmp"
echo([%TS%] Starting dashboard on http://127.0.0.1:8749 ...
"%VENV_PY%" "%ROOT%\bakeoff\dashboard.py" --port 8749
endlocal
