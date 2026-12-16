@echo off
chcp 65001 >nul
cd /d "%~dp0.."
"server\.venv\Scripts\python.exe" "server\main.py"
pause
