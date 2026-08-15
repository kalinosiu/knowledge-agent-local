@echo off
setlocal
cd /d "%~dp0"
set "UV_CACHE_DIR=%CD%\.uv-cache"
set "UV_PROJECT_ENVIRONMENT=%CD%\.knowledge-agent-venv"
set "UV_CMD="

uv --version >nul 2>nul
if not errorlevel 1 set "UV_CMD=uv"

if not defined UV_CMD (
  python -m uv --version >nul 2>nul
  if not errorlevel 1 set "UV_CMD=python -m uv"
)

if not defined UV_CMD (
  py -m uv --version >nul 2>nul
  if not errorlevel 1 set "UV_CMD=py -m uv"
)

if not defined UV_CMD (
  echo [ERROR] Nie znaleziono uv ani modulu Python uv.
  echo Uruchom w terminalu: python -m pip install --user uv
  echo Dokumentacja: https://docs.astral.sh/uv/
  pause
  exit /b 1
)

echo.
echo Knowledge Agent uruchomi sie tylko na tym komputerze:
echo http://127.0.0.1:8765
echo.
if /I "%~1"=="--no-browser" goto run_server
start "" powershell.exe -NoProfile -WindowStyle Hidden -Command "Start-Sleep -Seconds 3; Start-Process 'http://127.0.0.1:8765'"

:run_server
%UV_CMD% run python -m knowledge_agent.app

if errorlevel 1 (
  echo.
  echo [ERROR] Serwer zakonczyl sie bledem.
  pause
)
