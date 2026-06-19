@echo off
setlocal
cd /d "%~dp0"

set "PORT=7860"
echo Resetting LLM Atelier on port %PORT%...

powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-CimInstance Win32_Process | Where-Object { $_.CommandLine -like '* -m atelier.server*' -and $_.CommandLine -like '*python*' } | ForEach-Object { Write-Output ('Stopping Atelier process ' + $_.ProcessId); Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":%PORT% .*LISTENING"') do (
  echo Stopping process %%P
  taskkill /PID %%P /F >nul 2>nul
)

powershell -NoProfile -ExecutionPolicy Bypass -Command "Start-Sleep -Seconds 1" >nul

for /f "tokens=5" %%P in ('netstat -ano ^| findstr /R /C:":%PORT% .*LISTENING"') do (
  echo Process %%P is still using port %PORT%.
  exit /b 1
)

del /q server.log server.err.log 2>nul
echo Reset complete.
