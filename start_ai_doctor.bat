@echo off
REM ---------------------------------------------------------------
REM Workaround launcher for AI_Doctor.exe
REM
REM The models bundled INSIDE the .exe are packaged incorrectly
REM (files nested inside themselves), so model lookups fail with
REM HTTP 503 "Service Unavailable". This launcher points the exe at
REM the real, working model folders next to this script instead.
REM
REM Double-click this file to start the app.
REM ---------------------------------------------------------------
setlocal
set "HERE=%~dp0"

set "MEDIMAGING_MODELS_DIR=%HERE%models"
set "MEDIMAGING_CANDIDATES_DIR=%HERE%models_candidates"
set "MEDIMAGING_LAB_MODEL_DIR=%HERE%models\lab_qwen3_vl_4b"
set "MEDIMAGING_PRELOAD=0"

echo Starting AI Doctor with models from: %HERE%
start "" "%HERE%AI_Doctor.exe"
endlocal
