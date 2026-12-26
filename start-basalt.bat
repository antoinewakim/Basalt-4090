@echo off
rem start-basalt.bat                      the model in models\ (a list to choose from when there are several)
rem start-basalt.bat MODEL.basalt [...]    this model file; dropping one on this file does the same
rem start-basalt.bat --config FILE [...]   a config file
rem Each model has its settings in a file, settings\MODEL.json: tools\start_settings.py makes it at the first start (a long context, the
rem 8-bit KV cache, pictures), and the cogwheel on Basalt's page changes it. Anything after the model goes to "basalt serve" (--port 8081,
rem say) and wins over the file. The very first start makes the Python environment in .venv.
setlocal enabledelayedexpansion
title Basalt-4090
cd /d "%~dp0"
if not exist bin\basalt.exe (
  echo bin\basalt.exe is missing: download the Windows zip from the Releases page, or run build-4090.bat.
  goto :fail
)

rem ---- the CUDA 13 libraries: beside basalt.exe, on PATH, or the newest toolkit's
set "CUDA_ROOT="
for /f "delims=" %%v in ('dir /b /ad /o-n "%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\v13*" 2^>nul') do if not defined CUDA_ROOT set "CUDA_ROOT=%ProgramFiles%\NVIDIA GPU Computing Toolkit\CUDA\%%v"
if defined CUDA_ROOT set "PATH=%CUDA_ROOT%\bin;%CUDA_ROOT%\bin\x64;%PATH%"
if not exist bin\cublas64_13.dll (
  where cublas64_13.dll >nul 2>&1
  if errorlevel 1 (
    echo The CUDA 13 libraries were not found. Install the CUDA Toolkit 13: https://developer.nvidia.com/cuda-downloads
    goto :fail
  )
)

rem ---- the server's Python packages
if exist .venv\Scripts\python.exe goto :python_ready
echo First start: making the Python environment in .venv, a download of about 100 MB.
where uv >nul 2>&1
if not errorlevel 1 (
  uv sync
  if exist .venv\Scripts\python.exe goto :python_ready
)
set "PY="
for %%v in (3.14 3.13 3.12) do if not defined PY (
  py -%%v -c "pass" >nul 2>&1
  if not errorlevel 1 set "PY=py -%%v"
)
if not defined PY (
  python -c "import sys; sys.exit(not (3,12) <= sys.version_info[:2] <= (3,14))" >nul 2>&1
  if not errorlevel 1 set "PY=python"
)
if not defined PY (
  echo Python 3.12 to 3.14 was not found. Install it from https://www.python.org/downloads/ and start this file again.
  goto :fail
)
%PY% -m venv .venv
if not errorlevel 1 .venv\Scripts\python.exe -m pip install --disable-pip-version-check -q -r requirements.txt
if errorlevel 1 (
  echo The Python packages could not be installed. Delete the .venv folder and start this file again.
  goto :fail
)
:python_ready

rem ---- what to serve
if "%~x1"==".basalt" (
  set "MODEL=%~f1"
  shift
  goto :serve_model
)
if not "%~1"=="" (
  bin\basalt.exe serve %*
  goto :ended
)
if exist basalt_config.json (
  bin\basalt.exe serve --config basalt_config.json
  goto :ended
)
set N=0
if not exist models mkdir models
if exist models for /r models %%f in (*.basalt) do (
  set /a N+=1
  set "M!N!=%%f"
  set "T!N!=%%~nxf"
)
if %N%==0 (
  echo No model yet. Put a .basalt file in the models folder beside this file, or drop one on this file.
  echo Where to get one: README.md
  goto :fail
)
set PICK=1
if %N% gtr 1 (
  echo.
  for /l %%i in (1,1,%N%) do echo   %%i  !T%%i!
  echo.
  set /p "PICK=Which model? [1] "
)
set "MODEL=!M%PICK%!"
if not defined MODEL (
  echo There is no number %PICK%.
  goto :fail
)

:serve_model
set "REST="
:rest
if "%~1"=="" goto :go
set REST=%REST% %1
shift
goto :rest
:go
rem ---- a control vector beside Flash-Next (a small .gguf that makes it refuse less): used only when you say so
set "VECTOR="
for /f "usebackq delims=" %%s in (`.venv\Scripts\python.exe tools\start_settings.py --vector "%MODEL%"`) do set "VECTOR=%%s"
if not defined VECTOR goto :chosen
echo.
echo There is a control vector beside this model:
echo   %VECTOR%
echo With it the model is "abliterated": it refuses less. Use it only if you want that.
set "YES="
set /p "YES=Use it? [y/N] "
if /i "%YES%"=="y" set REST=%REST% --control-vector "%VECTOR%" --cvec-mode project --control-vector-layer-range 4 44
:chosen
set "SETTINGS="
for /f "usebackq delims=" %%s in (`.venv\Scripts\python.exe tools\start_settings.py "%MODEL%"%REST%`) do set "SETTINGS=%%s"
echo Starting %MODEL%
echo with %SETTINGS%%REST%
echo Wait for "loaded", then open http://127.0.0.1:8080 . Stop with Ctrl+C.
if "%SETTINGS:~0,8%"=="--config" goto :with_file
bin\basalt.exe serve --model "%MODEL%" %SETTINGS%%REST%
goto :ended
:with_file
echo To change the settings: the cogwheel on that page, then close this window and start again.
bin\basalt.exe serve %SETTINGS%%REST%

:ended
if not errorlevel 1 exit /b 0
:fail
echo.
pause
exit /b 1
