@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title GOAT v1.0 - Lichess

set "BRIDGE=%~dp0.lichess-bot"
if defined LICHESS_BOT_BRIDGE set "BRIDGE=%LICHESS_BOT_BRIDGE%"

if not exist "%BRIDGE%\lichess-bot.py" (
    echo ERROR: lichess-bot bridge not found at "%BRIDGE%".
    echo Clone https://github.com/lichess-bot-devs/lichess-bot into .lichess-bot
    echo or set LICHESS_BOT_BRIDGE to your lichess-bot folder and try again.
    echo.
    pause
    exit /b 1
)

set "PY=%BRIDGE%\.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

"%PY%" -B goat_lichess.py %*
if errorlevel 1 (
    echo.
    echo Lichess bridge exited with an error.
    pause
    exit /b 1
)
echo.
pause
endlocal
