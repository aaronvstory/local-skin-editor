@echo off
setlocal
set ROOT=%~dp0
echo [%DATE% %TIME%] Starting Local Skin Editor GPU Bridge on http://127.0.0.1:8742
echo Root: %ROOT%
"%ROOT%.venv\Scripts\python.exe" "%ROOT%bridge\server.py" --port 8742
pause
