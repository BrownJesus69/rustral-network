@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul 2>&1
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "PATH=%CUDA_PATH%\bin;%CUDA_PATH%\bin\x64;%PATH%"
set CUDA_COMPUTE_CAP=89
set "NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor"
cd /d "%~dp0\.."
%*
