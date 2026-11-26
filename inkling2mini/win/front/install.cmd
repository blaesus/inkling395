@echo off
rem Copy the release build (build.cmd) and the front to %USERPROFILE%\inkfront, which the inkfront task runs.
rem Stop the task first (schtasks /end /tn inkfront, then end inkling.exe): Windows locks a running exe.
cd /d %~dp0..
set D=%USERPROFILE%\inkfront
if not exist %D%\bin\shaders mkdir %D%\bin\shaders
copy /y build\inkling.exe %D%\bin\ >nul || exit /b 1
copy /y build\shaders\*.spv %D%\bin\shaders\ >nul || exit /b 1
copy /y front\inkfront.py %D%\ >nul || exit /b 1
copy /y front\run.cmd %D%\ >nul || exit /b 1
if not exist %D%\venv (
  python -m venv %D%\venv && %D%\venv\Scripts\python -m pip install -q -r front\requirements.txt || exit /b 1
)
if not exist %D%\api-key echo inkfront: put the API key in %D%\api-key (readable only by you)
echo installed to %D%
