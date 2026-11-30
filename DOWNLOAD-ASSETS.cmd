@echo off
setlocal
python -B "%~dp0src\fetch_data.py" %*
exit /b %errorlevel%
