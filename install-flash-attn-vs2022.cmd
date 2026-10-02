@echo off
setlocal
set "LOG=%~dp0flash-attn-install.log"

call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=x64 -host_arch=x64
if errorlevel 1 goto :failed

where cl
if errorlevel 1 goto :failed

set "MAX_JOBS=2"
set "NVCC_THREADS=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
set "FLASH_ATTENTION_FORCE_BUILD=TRUE"
set "DISTUTILS_USE_SDK=1"

powershell.exe -NoProfile -ExecutionPolicy Bypass -Command "uv pip install --python '%~dp0.venv\Scripts\python.exe' --no-build-isolation --verbose flash-attn 2>&1 | Tee-Object -FilePath '%LOG%'; exit $LASTEXITCODE"
if errorlevel 1 goto :failed

"%~dp0.venv\Scripts\python.exe" -c "import flash_attn; print('flash-attn', flash_attn.__version__)"
if errorlevel 1 goto :failed

echo.
echo Installation completed successfully.
pause
exit /b 0

:failed
set "RESULT=%errorlevel%"
echo.
echo Installation failed with exit code %RESULT%.
echo Log: "%LOG%"
pause
exit /b %RESULT%
