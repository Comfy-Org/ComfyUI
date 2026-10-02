@echo off
setlocal

set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "PATH=%CUDA_HOME%\bin;%PATH%"

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%

set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"
set "GPU_ARCH=89"

where cl.exe || exit /b 1
where nvcc.exe || exit /b 1

"D:\ComfyUI312\ComfyUI\.venv\Scripts\python.exe" -m pip install --force-reinstall --no-deps --no-build-isolation "C:\Users\caleb\AppData\Local\pytorch-correlation-win"
if errorlevel 1 exit /b %errorlevel%

"D:\ComfyUI312\ComfyUI\.venv\Scripts\python.exe" -c "import torch, xformers, spatial_correlation_sampler_backend; print('Torch:', torch.__version__); print('CUDA:', torch.version.cuda); print('xFormers:', xformers.__version__); print('Correlation extension: LOADED')"
