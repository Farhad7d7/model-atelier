@echo off
setlocal
cd /d "%~dp0"

set "DIST=dist\llm-atelier-portable"
if exist "dist" rmdir /s /q "dist"
mkdir "%DIST%"
mkdir "%DIST%\wheelhouse"

for /f "usebackq delims=" %%P in (`powershell -NoProfile -ExecutionPolicy Bypass -File "scripts\find_python.ps1"`) do set "PY=%%P"
if not defined PY (
  echo Python 3.10, 3.11, 3.12, or 3.13 is required.
  echo Python 3.14 is currently too new for the local training stack.
  exit /b 1
)

echo Downloading Python wheels for offline install...
%PY% -m pip download -r requirements.txt -d "%DIST%\wheelhouse"
if errorlevel 1 exit /b 1

echo Copying app files...
xcopy atelier "%DIST%\atelier\" /e /i /y >nul
xcopy web "%DIST%\web\" /e /i /y >nul
xcopy scripts "%DIST%\scripts\" /e /i /y >nul
mkdir "%DIST%\data\uploads"
mkdir "%DIST%\data\datasets"
mkdir "%DIST%\data\knowledge_bases"
mkdir "%DIST%\models\base"
mkdir "%DIST%\models\adapters"
mkdir "%DIST%\models\embeddings"
copy data\uploads\.gitkeep "%DIST%\data\uploads\" >nul
copy data\datasets\.gitkeep "%DIST%\data\datasets\" >nul
copy data\knowledge_bases\.gitkeep "%DIST%\data\knowledge_bases\" >nul
copy models\base\.gitkeep "%DIST%\models\base\" >nul
copy models\adapters\.gitkeep "%DIST%\models\adapters\" >nul
copy models\embeddings\.gitkeep "%DIST%\models\embeddings\" >nul
copy requirements.txt "%DIST%\" >nul
copy pyproject.toml "%DIST%\" >nul
copy install.bat "%DIST%\" >nul
copy start.bat "%DIST%\" >nul
copy reset_app.bat "%DIST%\" >nul
copy README.md "%DIST%\" >nul

powershell -NoProfile -ExecutionPolicy Bypass -Command "Get-ChildItem -LiteralPath '%DIST%' -Recurse -Directory -Filter '__pycache__' | Remove-Item -Recurse -Force"
if errorlevel 1 exit /b 1

if exist "dist\llm-atelier-portable.zip" del /q "dist\llm-atelier-portable.zip"
tar -a -cf "dist\llm-atelier-portable.zip" -C "%DIST%" .
if errorlevel 1 exit /b 1

echo.
echo Package created: dist\llm-atelier-portable.zip
