@echo off
setlocal

set "CUDA_HOME=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v12.8"
set "PATH=%CUDA_HOME%\bin;%PATH%"

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat"
if errorlevel 1 exit /b %errorlevel%

set "DISTUTILS_USE_SDK=1"
set "MSSdk=1"
set "TORCH_CUDA_ARCH_LIST=8.9"
set "MAX_JOBS=8"
set "FLASH_ATTENTION_FORCE_BUILD=TRUE"

where cl.exe || exit /b 1
where nvcc.exe || exit /b 1

"D:\ComfyUI312\ComfyUI\.venv\Scripts\python.exe" -m pip install flash-attn==2.8.3.post1 --no-build-isolation --no-deps -c "D:\ComfyUI312\ComfyUI\constraints.txt"
