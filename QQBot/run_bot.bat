@echo off
setlocal
cd /d "%~dp0"
set "MUTSUMI_PYTHONW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%MUTSUMI_PYTHONW%" set "MUTSUMI_PYTHONW=%~dp0..\.venv\Scripts\pythonw.exe"
if not exist "%MUTSUMI_PYTHONW%" exit /b 1
set "HTTP_PROXY="
set "HTTPS_PROXY="
set "ALL_PROXY="
set "WS_PROXY="
set "WSS_PROXY="
start "" /b "%MUTSUMI_PYTHONW%" -X utf8 -u "%~dp0bot.py" >> "%~dp0bot_standalone.log" 2>&1
