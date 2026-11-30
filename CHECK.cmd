@echo off
setlocal
if not exist "%~dp0site\index.html" exit /b 1
echo Website entry point present.
