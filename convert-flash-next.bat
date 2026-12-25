@echo off
rem convert-flash-next.bat MODEL-00001-of-0000N.gguf [mmproj.gguf] [output.basalt]
rem
rem Makes a .basalt file from a Qwen3.8-Flash-Next GGUF you already have. The first shard is enough: the others are found beside it.
rem The GGUF files are only read. Downloads the draft layer (4.9 GB, resumable, checked by SHA-256) from Qwen's checkpoint on Hugging
rem Face. Stop any running engine first: converting takes a lot of memory.
setlocal
if "%~1"=="" (
  echo convert-flash-next.bat MODEL-00001-of-0000N.gguf [mmproj.gguf] [output.basalt]
  exit /b 1
)
set "GGUF=%~f1"
set "MMPROJ=%~2"
if not "%~2"=="" set "MMPROJ=%~f2"
set "OUT=%~f3"
if "%~3"=="" set "OUT=%~dp0models\%~n1.basalt"
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"
if not exist "%GGUF%" (
  echo Not found: "%GGUF%"
  exit /b 1
)
if not exist "%PY%" (
  echo The Python packages are missing. Run start-basalt.bat once: it installs them.
  exit /b 1
)
set VISION=--no-vision
if not "%MMPROJ%"=="" (
  if not exist "%MMPROJ%" (
    echo Not found: "%MMPROJ%"
    exit /b 1
  )
  set VISION=--mmproj "%MMPROJ%"
)
if not exist models mkdir models

echo [1/2] The draft layer, 4.9 GB. If it stops, run this again: it carries on where it was.
"%PY%" tools\convert\mtp_fetch.py fetch --out models\hf\mtp-bf16 || exit /b 1
"%PY%" tools\convert\mtp_fetch.py verify --out models\hf\mtp-bf16 || exit /b 1

echo [2/2] The .basalt file, about as large as the GGUF
"%PY%" tools\convert\convert.py --gguf "%GGUF%" %VISION% --mtp-source models\hf\mtp-bf16 --out "%OUT%" --name "Qwen3.8-Flash-Next" || exit /b 1

echo.
echo Made %OUT%
echo Now run start-basalt.bat
