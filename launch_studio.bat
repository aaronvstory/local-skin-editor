@echo off
setlocal
set ROOT=%~dp0
echo [%DATE% %TIME%] Starting Local Skin Editor Desktop Studio
echo Root: %ROOT%
if exist "%ROOT%electron\node_modules\.bin\electron.cmd" (
  cd /d "%ROOT%electron"
  call npm start
) else (
  start "" "http://127.0.0.1:8742"
  "%ROOT%.venv\Scripts\python.exe" -u "%ROOT%engine\server.py" --port 8742 --idle-unload 300
)
