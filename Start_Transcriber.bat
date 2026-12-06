@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0"
set "TRANSCRIBER_INSTALL_ROOT=%~dp0"
set "APP_VERSION_ROOT=%~dp0"
if defined TRANSCRIBER_DATA_DIR (set "APP_DATA_ROOT=%TRANSCRIBER_DATA_DIR%") else (set "APP_DATA_ROOT=%LOCALAPPDATA%\LocalAITranscriber")
set "APP_VERSION="
if exist "%APP_DATA_ROOT%\current-version.txt" set /p APP_VERSION=<"%APP_DATA_ROOT%\current-version.txt"
if defined APP_VERSION set "APP_VERSION_ROOT=%APP_DATA_ROOT%\versions\%APP_VERSION%"
if not exist "%APP_VERSION_ROOT%\.venv\Scripts\python.exe" set "APP_VERSION_ROOT=%~dp0"

if not exist "%APP_VERSION_ROOT%\.venv\Scripts\python.exe" (
    echo Die lokale Python-Umgebung fehlt.
    echo Bitte fuehren Sie zuerst setup_windows.ps1 aus:
    echo powershell -ExecutionPolicy Bypass -File "%~dp0setup_windows.ps1"
    pause
    exit /b 1
)

pushd "%APP_VERSION_ROOT%"
"%APP_VERSION_ROOT%\.venv\Scripts\python.exe" -m transcriber_app
set "APP_EXIT_CODE=%ERRORLEVEL%"
popd
if not "%APP_EXIT_CODE%"=="0" (
    echo.
    echo Die Anwendung wurde mit einem Fehler beendet.
    echo Bitte pruefen Sie die Meldungen oben oder starten Sie setup_windows.ps1 erneut.
    pause
    exit /b %APP_EXIT_CODE%
)
