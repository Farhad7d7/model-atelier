@echo off
setlocal
cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
  echo Virtual environment not found. Running install first...
  call install.bat
  if errorlevel 1 exit /b 1
)

call reset_app.bat
if errorlevel 1 exit /b 1

echo Starting LLM Atelier at http://127.0.0.1:7860
start "" "http://127.0.0.1:7860"
".venv\Scripts\python.exe" -m atelier.server
