@echo off
setlocal EnableExtensions

title ComfyUI - AMD ROCm 10.2.0 Installation

REM ==========================================
REM Configuration
REM ==========================================

set "PYTHON=%~dp0..\python_embeded\python.exe"
set "PIP_CACHE=%~dp0pip_cache"
set "ROCM_INDEX=https://stable.repo.amd.com/rocm/whl-next/"

REM ==========================================
REM Check embedded Python
REM ==========================================

if not exist "%PYTHON%" (
    echo ERROR: Embedded Python not found:
    echo %PYTHON%
    pause
    exit /b 1
)

if not exist "%PIP_CACHE%" mkdir "%PIP_CACHE%"

echo.
echo ==========================================
echo ComfyUI AMD ROCm 10.2.0 - gfx1100
echo ==========================================
echo.
echo Python: %PYTHON%
echo Cache:  %PIP_CACHE%
echo.

REM ==========================================
REM Install matching PyTorch packages
REM ==========================================

echo Installing PyTorch ROCm 10.2.0...
echo.

"%PYTHON%" -m pip install --upgrade ^
    --index-url "%ROCM_INDEX%" ^
    --cache-dir "%PIP_CACHE%" ^
    "torch[device-gfx1100]==2.15.0+rocm10.2.0" ^
    "torchvision[device-gfx1100]==0.29.2+rocm10.2.0" ^
    "torchaudio==2.11.1+rocm10.2.0"

if errorlevel 1 goto INSTALL_FAILED

REM ==========================================
REM Verify installation
REM ==========================================

echo.
echo ==========================================
echo Verifying PyTorch installation
echo ==========================================
echo.

"%PYTHON%" -c "import torch; import torchvision; import torchaudio; print('PyTorch:',torch.__version__); print('Torchvision:',torchvision.__version__); print('Torchaudio:',torchaudio.__version__); print('HIP:',torch.version.hip); print('GPU available:',torch.cuda.is_available()); print('GPU:',torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NOT DETECTED')"

if errorlevel 1 goto VERIFY_FAILED

echo.
echo ==========================================
echo INSTALLATION SUCCESSFUL
echo ==========================================
echo.
echo ROCm 10.2.0 and PyTorch installed.
echo Local pip cache: %PIP_CACHE%
echo.
pause
exit /b 0

:INSTALL_FAILED
echo.
echo ==========================================
echo INSTALLATION FAILED
echo ==========================================
echo Check the pip error messages above.
echo Your downloaded packages remain in the cache.
echo.
pause
exit /b 1

:VERIFY_FAILED
echo.
echo ==========================================
echo VERIFICATION FAILED
echo ==========================================
echo Check the Python import errors above.
echo.
pause
exit /b 1
