@echo off
setlocal
cd /d "%~dp0"
title Connect Label Studio

echo ==================================================
echo    Connect to Label Studio
echo ==================================================
echo.

rem Find a working python: launcher first, then plain python.
where py >nul 2>&1
if %errorlevel%==0 (
    py -3.10 src\set_token.py
    goto done
)
where python >nul 2>&1
if %errorlevel%==0 (
    python src\set_token.py
    goto done
)

echo [ERROR] Python not found. Install Python 3.10 first.

:done
echo.
pause
