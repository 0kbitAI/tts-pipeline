@echo off
setlocal

set MODEL=irodori-tts-v5-pdd4
set OUT_DIR=%~dp0voices

if "%~1"=="" (
    echo [INFO] Please drag and drop .wav file^(s^) onto this batch file.
    pause
    exit /b 1
)

if not exist "%OUT_DIR%" mkdir "%OUT_DIR%"

for %%A in (%*) do (
    echo Converting "%%~fA" -^> "%OUT_DIR%\%%~nA.voice.gguf" ...
    speech voice %MODEL% "%%~fA" "%OUT_DIR%\%%~nA.voice.gguf"
    if errorlevel 1 (
        echo [ERROR] Failed to convert "%%~fA"
        pause
        exit /b 1
    )
    echo [OK] Created: "%OUT_DIR%\%%~nA.voice.gguf"
    echo.
)

echo All conversions completed!
pause