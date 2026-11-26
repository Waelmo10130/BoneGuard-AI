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

echo [BoneGuard AI] Starting local CPU training (profile=low_ram_cpu, resume=auto)...
"%PY%" scripts\run_local_training.py --profile low_ram_cpu --task classification --resume auto %*
endlocal
