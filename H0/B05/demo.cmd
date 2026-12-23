@echo off
setlocal
pushd "%~dp0" || exit /b 1
python agent_store.py
set "result=%errorlevel%"
popd
if /i not "%~1"=="--no-pause" pause
exit /b %result%
