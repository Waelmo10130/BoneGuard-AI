@echo off
setlocal
set OMP_NUM_THREADS=2
set MKL_NUM_THREADS=2
set OPENBLAS_NUM_THREADS=1
set BONEGUARD_DEVICE=cpu

cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    set PY=.venv\Scripts\python.exe
) else (
    set PY=python
)

if "%~1"=="" (
    echo Usage: run_local_inference.bat path\to\xray.jpeg [--gradcam] [--roi x1,y1,x2,y2]
    exit /b 1
)

if /I "%~1"=="--image" (
    "%PY%" scripts\predict_image.py %*
) else if /I "%~1"=="--help" (
    "%PY%" scripts\predict_image.py %*
) else if /I "%~1"=="-h" (
    "%PY%" scripts\predict_image.py %*
) else (
    "%PY%" scripts\predict_image.py --image %*
)
endlocal
