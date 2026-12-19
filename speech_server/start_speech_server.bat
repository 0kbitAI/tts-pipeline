@echo off
setlocal enabledelayedexpansion

set TTS_MODEL=irodori-tts-v5-pdd4
set ASR_MODEL=qwen3-asr-1.7b
set HOST=0.0.0.0
set PORT=8080
set VOICES_DIR=%~dp0voices

set "VOICE_ARGS="
if exist "%VOICES_DIR%\*.voice.gguf" (
    for %%F in ("%VOICES_DIR%\*.voice.gguf") do (
        set "VNAME=%%~nF"
        set "VNAME=!VNAME:.voice=!"
        set "VOICE_ARGS=!VOICE_ARGS! --add-voice !VNAME!="%%~fF""
        echo [Found Voice] !VNAME! ^<= %%~nxF
    )
) else (
    echo [WARN] No .voice.gguf files found in "%VOICES_DIR%". Starting without reference voices.
)

echo.
echo Starting speech.cpp server on %HOST%:%PORT% ...
speech serve %TTS_MODEL% %ASR_MODEL% --host %HOST% --port %PORT% %VOICE_ARGS%

pause