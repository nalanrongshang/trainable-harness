@echo off
setlocal
pushd "%~dp0" || exit /b 1
python demo.py
set "result=%errorlevel%"
popd
if /i not "%~1"=="--no-pause" pause
exit /b %result%
