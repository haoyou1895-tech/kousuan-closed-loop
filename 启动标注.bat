@echo off
setlocal
cd /d "%~dp0"
title Label Studio - Annotation Platform

echo ==================================================
echo    Label Studio
echo    http://localhost:8080
echo ==================================================
echo.

rem ---- 1. Port already in use? Then just open the browser.
netstat -ano | findstr /R /C:":8080 .*LISTENING" >nul 2>&1
if %errorlevel%==0 (
    echo [OK] Service is already running. Opening browser...
    start "" http://localhost:8080
    echo.
    echo Nothing else to do. Closing this window is safe.
    pause
    exit /b 0
)

rem ---- 2. Is the environment actually installed?
if not exist ".venv-ls\Scripts\label-studio.exe" (
    echo [ERROR] Cannot find: .venv-ls\Scripts\label-studio.exe
    echo.
    echo This file must sit in the project root:
    echo   ...\AI-course-practice\big-assignment\
    echo.
    pause
    exit /b 1
)

rem ---- 3. Start. First load takes 20-40 seconds.
echo [1/2] Starting server, please wait 20-40 seconds...
echo.
echo  ###  KEEP THIS WINDOW OPEN  ###
echo  Closing this window stops the service.
echo.
echo  If the browser does not open by itself, type this manually:
echo      http://localhost:8080
echo.

rem 后台等端口真的通了再开浏览器，而不是死等固定秒数。
rem 用 TcpClient 直连 127.0.0.1:8080 判断，不看 HTTP 响应 —— 这样不受系统代理影响。
start "" /min powershell -NoProfile -WindowStyle Hidden -Command "for($i=0;$i -lt 90;$i++){ try { $c=New-Object Net.Sockets.TcpClient; $c.Connect('127.0.0.1',8080); $c.Close(); Start-Process 'http://localhost:8080'; break } catch { Start-Sleep -Milliseconds 800 } }"

set LABEL_STUDIO_DISABLE_SENTRY=1
".venv-ls\Scripts\label-studio.exe" start --port 8080 --no-browser --data-dir "./ls_data"

echo.
echo [Service stopped]
pause
