@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title Chat Digest

echo.
echo   ==========================================
echo     Chat Digest
echo   ==========================================
echo.

set "PY_EXE="
if exist "C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe" (
    set "PY_EXE=C:\Users\fares\AppData\Local\Programs\Python\Python312\python.exe"
) else (
    where py >nul 2>&1
    if not errorlevel 1 (
        set "PY_EXE=py -3.12"
    ) else (
        set "PY_EXE=python"
    )
)

echo   Using Python: %PY_EXE%
%PY_EXE% --version
if errorlevel 1 (
    echo.
    echo   Python was not found.
    echo   Please install Python 3.10 or newer from python.org/downloads
    echo   Then run this file again.
    echo.
    pause
    exit /b 1
)

echo.
echo   Checking dependencies...
%PY_EXE% -c "import fastapi, uvicorn, sklearn, joblib, gensim" >nul 2>&1
if errorlevel 1 (
    echo   Installing dependencies - first run only...
    echo.
    %PY_EXE% -m pip install -r requirements.txt
    if errorlevel 1 (
        echo.
        echo   Failed to install dependencies.
        echo   Check your internet connection and try again.
        echo.
        pause
        exit /b 1
    )
    echo.
)

echo   Starting Chat Digest...
echo   Close this window to stop the app.
echo.
%PY_EXE% src\app.py

if errorlevel 1 (
    echo.
    echo   The app stopped with an error.
    pause
)
