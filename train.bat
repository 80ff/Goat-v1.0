@echo off
setlocal EnableExtensions
cd /d "%~dp0"
title GOAT v1.0 training

rem ---- Default: continue from the current 5M-game checkpoint with NO game limit ----
rem Optional overrides: train.bat [games] [run_dir]
rem   games = 0 means no limit; default run_dir is runs
set "TARGET_GAMES=0"
set "RUN_DIR=runs"
set "MILESTONES=6000000,7000000,8000000,9000000,10000000,11000000,12000000,13000000,14000000,15000000,16000000,17000000,18000000,19000000,20000000,25000000,30000000,40000000,50000000"
if not "%~1"=="" set "TARGET_GAMES=%~1"
if not "%~2"=="" set "RUN_DIR=%~2"
rem -------------------------------------------------------------------------------

set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if /I "%PY%"=="python" (
    where python >nul 2>nul
    if errorlevel 1 (
        echo ERROR: Python was not found in PATH.
        echo Install Python 3.11 and run: pip install -r requirements.txt
        echo.
        pause
        exit /b 1
    )
)

echo ============================================================
echo  GOAT v1.0 - self-play training
echo  Folder:      %CD%
echo  Run folder:  %RUN_DIR%
if "%TARGET_GAMES%"=="0" (
    echo  Limit:       none - train until stopped with Ctrl+C
) else (
    echo  Target:      %TARGET_GAMES% games
)
echo ============================================================
echo.

%PY% -c "import sys, torch, chess; print('Python', sys.version.split()[0]); print('PyTorch', torch.__version__); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); sys.exit(0 if torch.cuda.is_available() else 1)"
if errorlevel 1 (
    echo.
    echo ERROR: PyTorch, python-chess, or a CUDA GPU is not available.
    echo Install dependencies with: %PY% -m pip install -r requirements.txt
    echo.
    pause
    exit /b 1
)
echo.

set "RESUME_FLAG="
if exist "%RUN_DIR%\latest_train.pt" set "RESUME_FLAG=--resume"
if defined RESUME_FLAG (
    echo Existing checkpoint found - resuming from %RUN_DIR%\latest_train.pt
) else (
    echo No existing checkpoint found - starting from a fresh network.
)
echo.
echo Training... press Ctrl+C to stop. Latest weights are saved on exit.
echo.

%PY% train.py --target-games %TARGET_GAMES% --envs 32768 --steps-per-launch 16 --max-plies 300 --topk 4 --ratio 2.0 --batch 2048 --window 2000000 --lr 0.001 --milestones %MILESTONES% --checkpoint-every-sec 180 --run-dir "%RUN_DIR%" %RESUME_FLAG%
if errorlevel 1 (
    echo.
    echo Training ended early or was interrupted. Progress is kept in "%RUN_DIR%".
    echo Run train.bat again to resume.
    echo.
    pause
    exit /b 1
)

echo.
echo Training stopped. Exporting final.bin for engine.exe...
%PY% export_raw.py "%RUN_DIR%\final.pt" "%RUN_DIR%\final.bin"
if errorlevel 1 (
    echo.
    echo Raw export failed. You can run it manually:
    echo   %PY% export_raw.py "%RUN_DIR%\final.pt" "%RUN_DIR%\final.bin"
    echo.
    pause
    exit /b 1
)

echo.
echo Done.
echo   PyTorch checkpoint: %RUN_DIR%\final.pt
echo   Engine weights:      %RUN_DIR%\final.bin
echo   Play with it:        engine.exe uci "%RUN_DIR%\final.bin"
echo.
pause
endlocal
