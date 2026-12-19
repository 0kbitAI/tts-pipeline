@echo off
chcp 65001 > nul
setlocal

REM ===== Settings (Edit here if needed) =====
set LLM_MODEL=qwen4-35b-a3b-enpitsu-ja
set LLM_PORT=1234
set LLM_CTX=8192
set SPEECH_SERVER_URL=http://192.168.1.26:8080
REM ==========================================

echo [1/4] Starting LM Studio server on port %LLM_PORT%...
call lms server start --port %LLM_PORT%

echo [2/4] Unloading any leftover models to free memory...
call lms unload --all

echo [3/4] Loading %LLM_MODEL% (context=%LLM_CTX%)...
call lms load "%LLM_MODEL%" --context-length %LLM_CTX%
if errorlevel 1 (
    echo [ERROR] Failed to load model.
    pause
    exit /b 1
)

echo [4/4] Checking Speech Server (%SPEECH_SERVER_URL%)...
powershell -NoProfile -Command "try { (Invoke-RestMethod '%SPEECH_SERVER_URL%/v1/models').data.id } catch { Write-Host '[WARN] Speech server is not reachable yet.' }"

echo.
echo [READY] AI Agent PC is standing by.
pause