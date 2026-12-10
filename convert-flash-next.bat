@echo off
rem convert-flash-next.bat MODEL-00001-of-0000N.gguf [mmproj.gguf] [output.basalt]
rem
rem Makes a .basalt pack from a Qwen3.8-Flash-Next GGUF you already have. The first shard is enough: the others are
rem found beside it. The GGUF files are only read. Downloads the draft layer (4.9 GB, resumable, checked by SHA-256) from
rem Qwen's checkpoint on Hugging Face. Stop any running engine first: converting takes a lot of memory.
setlocal
set "GGUF=%~f1"
set "MMPROJ=%~2"
if not "%~2"=="" set "MMPROJ=%~f2"
set "OUT=%~3"
if "%OUT%"=="" set "OUT=models\Qwen3.8-FN-GSQ-RCO-IQ3_XXS.basalt"
cd /d "%~dp0"
set "PY=.venv\Scripts\python.exe"

if "%~1"=="" (
  echo convert-flash-next.bat MODEL-00001-of-0000N.gguf [mmproj.gguf] [output.basalt]
  exit /b 1
)
if not exist "%GGUF%" (
  echo Not found: "%GGUF%"
  exit /b 1
)
if not exist "%PY%" (
  echo The Python packages are missing. In this folder, run:
  echo   py -3.12 -m venv .venv
  echo   .venv\Scripts\pip install -r requirements.txt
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

echo [1/3] The draft layer, 4.9 GB. If it stops, run this again: it carries on where it was.
"%PY%" tools\convert\mtp_fetch.py fetch --out models\hf\mtp-bf16 || exit /b 1
"%PY%" tools\convert\mtp_fetch.py verify --out models\hf\mtp-bf16 || exit /b 1

echo [2/3] The draft vocabulary
"%PY%" -c "import sys; sys.path.insert(0, 'tools/convert'); import convert; open('models/hf/draft-vocab.int32', 'wb').write(convert.qwen4_draft_vocab(248320))" || exit /b 1

echo [3/3] The pack, about 75 GB
"%PY%" tools\convert\convert.py --gguf "%GGUF%" %VISION% --mtp-source models\hf\mtp-bf16 --draft-vocab models\hf\draft-vocab.int32 --out "%OUT%" --name "Qwen3.8-Flash-Next" || exit /b 1

echo.
echo Made %OUT%
echo If that is not the name in basalt_config.json, change it there. Then run start-basalt.bat
