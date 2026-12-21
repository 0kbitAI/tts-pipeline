@echo off
chcp 65001 > nul
setlocal
cd /d "%~dp0"

set EDITOR_HOST=0.0.0.0
set EDITOR_PORT=8090

echo Starting Irodori-TTS Cut Editor WebUI on port %EDITOR_PORT%...
TITLE Editor
uv run python -m scripts.cut_editor_server --host %EDITOR_HOST% --port %EDITOR_PORT%
pause