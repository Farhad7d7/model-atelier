@echo off
setlocal
cd /d "%~dp0"

for /f "usebackq delims=" %%P in (`powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\find_python.ps1"`) do set "PY=%%P"
if not defined PY (
  echo Python 3.10, 3.11, 3.12, or 3.13 is required.
  echo Python 3.14 is currently too new for the local training stack.
  exit /b 1
)

if not exist ".venv\Scripts\python.exe" (
  %PY% -m venv .venv
  if errorlevel 1 exit /b 1
)

call ".venv\Scripts\activate.bat"
python -m pip install --upgrade pip
if exist "wheelhouse" (
  echo Installing from local wheelhouse...
  python -m pip install --no-index --find-links wheelhouse -r requirements.txt
) else (
  echo Installing from internet...
  python -m pip install -r requirements.txt
)
if errorlevel 1 exit /b 1

echo.
echo Install complete. Run start.bat to open the local web app.
