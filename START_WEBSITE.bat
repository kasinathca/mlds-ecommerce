@echo off
setlocal
cd /d "%~dp0"
if not exist "site\index.html" (
  echo ERROR: site\index.html was not found.
  pause
  exit /b 1
)
start "" "site\index.html"
exit /b 0
