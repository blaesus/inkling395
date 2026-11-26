@echo off
rem The inkfront task's command: the front on 127.0.0.1:8395, the engine behind it (official checkpoint, exact,
rem with its drafter), restarted 10 s after either exits. Logs: front.log (the front) and engine.log (the engine's
rem stderr), sizes and timings only.
cd /d %~dp0
set M=%USERPROFILE%\models\inkling-2-mini-tm
:again
venv\Scripts\python.exe -u inkfront.py --engine bin\inkling.exe --model %M% --spec %M%\mtp.safetensors ^
  --ctx 131072 --port 8395 --key-file api-key --engine-log engine.log >> front.log 2>&1
echo %date% %time% run.cmd: the front exited with %errorlevel%; again in 10 s >> front.log
timeout /t 10 /nobreak >nul
goto again
