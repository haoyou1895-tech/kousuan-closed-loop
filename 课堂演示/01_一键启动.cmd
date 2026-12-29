@echo off
cd /d "%~dp0.."
start "" /b pythonw.exe src\classroom.py
powershell.exe -NoProfile -ExecutionPolicy Bypass -File src\start_live.ps1
