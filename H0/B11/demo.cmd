@echo off
setlocal
pushd "%~dp0"
python demo.py
set result=%errorlevel%
popd
pause
exit /b %result%
