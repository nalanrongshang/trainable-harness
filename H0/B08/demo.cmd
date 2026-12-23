@echo off
setlocal
pushd "%~dp0" || exit /b 1
python show.py
set "result=%errorlevel%"
popd
if /i not "%~1"=="--no-pause" pause
exit /b %result%
