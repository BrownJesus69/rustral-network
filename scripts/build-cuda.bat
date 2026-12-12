@echo off
call "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat" >nul
set "CUDA_PATH=C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.4"
set "PATH=%CUDA_PATH%\bin;%PATH%"
set CUDA_COMPUTE_CAP=89
set "NVCC_APPEND_FLAGS=-Xcompiler /Zc:preprocessor"
cd /d "%~dp0\.."
cargo build --release -p rustral-cli --features cuda
