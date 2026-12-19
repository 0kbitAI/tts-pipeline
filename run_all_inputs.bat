@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

REM ===== Settings (Edit here if needed) =====
set LLM_BASE_URL=http://127.0.0.1:1234/v1
set LLM_MODEL=qwen4-35b-a3b-enpitsu-ja
set LLM_CTX=8192

set SPEECH_BASE_URL=http://192.168.1.26:8080
set TTS_MODEL_ID=Irodori-TTS-v5-Small-PDD-4step
set ASR_MODEL_ID=Qwen3-ASR-1.7B

set DEFAULT_SPEAKER=none
set DEFAULT_SPEED=0.92
set PATTERNS=3
set RETRIES=3

REM Set 1 to unload LLM from memory after batch finishes, 0 to keep loaded
set UNLOAD_ON_FINISH=1
REM ==========================================

echo [0/2] Ensuring LLM server and model are ready...
call lms server start --port 1234 > nul 2>&1
powershell -NoProfile -Command "$m=(Invoke-RestMethod '%LLM_BASE_URL%/models').data[0].id; if($m -ne '%LLM_MODEL%'){ exit 1 }"
if errorlevel 1 (
    call lms unload --all
    call lms load "%LLM_MODEL%" --context-length %LLM_CTX%
)

echo [1/2] Running pipeline for all .txt files in inputs\ ...
uv run python -m scripts.run_batch --default-speaker "%DEFAULT_SPEAKER%" --speed %DEFAULT_SPEED% --patterns %PATTERNS% --retries %RETRIES%
set RUN_EXIT=%errorlevel%

if "%UNLOAD_ON_FINISH%"=="1" (
    echo [2/2] Unloading LLM model to release RAM/VRAM...
    call lms unload --all
)

if not "%RUN_EXIT%"=="0" (
    echo.
    echo [STOPPED] Pipeline stopped with errors. Fix the issue and rerun to resume.
    pause
    exit /b %RUN_EXIT%
)

echo.
echo [DONE] All inputs processed successfully! Check outputs\ folder.
pause