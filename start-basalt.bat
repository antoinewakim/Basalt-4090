@echo off
rem start-basalt.bat [arguments of "basalt serve"] - the server, with the CUDA libraries on PATH.
rem Without them basalt.exe closes at once and says nothing.
setlocal
cd /d "%~dp0"

if not exist bin\basalt.exe (
  echo bin\basalt.exe is missing: run build-4090.bat, or use the Windows zip from the Releases page.
  goto :fail
)
if not exist .venv\Scripts\python.exe (
  echo The Python packages are missing. In this folder, run:
  echo   py -3.12 -m venv .venv
  echo   .venv\Scripts\pip install -r requirements.txt
  goto :fail
)

set "CUDA_ROOT="
for /f "delims=" %%v in ('dir /b /ad /o-n "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13*" 2^>nul') do if not defined CUDA_ROOT set "CUDA_ROOT=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%v"
if defined CUDA_ROOT set "PATH=%CUDA_ROOT%\bin;%CUDA_ROOT%\bin\x64;%PATH%"
where cudart64_13.dll >nul 2>&1
if errorlevel 1 (
  echo The CUDA 13 libraries were not found. Install the CUDA Toolkit 13: https://developer.nvidia.com/cuda-downloads
  goto :fail
)

bin\basalt.exe serve --config basalt_config.json %*
if errorlevel 1 goto :fail
exit /b 0

:fail
echo.
pause
exit /b 1
