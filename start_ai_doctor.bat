@echo off
REM ---------------------------------------------------------------
REM AI Doctor launcher
REM
REM Starts the freshly built AI Doctor app (all 3 new models
REM integrated: TorchXRayVision, MONAI BraTS, PaddleOCR).
REM Models are loaded from the folders next to the exe.
REM
REM Double-click this file to start the app, then open:
REM     http://127.0.0.1:8000
REM ---------------------------------------------------------------
setlocal
set "HERE=%~dp0"
set "APP=%HEREdist\MedImagingAPI\MedImagingAPI.exe"

if not exist "%APP%" (
    echo [ERROR] App not found: "%APP%"
    echo Run the build first:  .venv\Scripts\pyinstaller.exe medimaging.spec
    pause
    exit /b 1
)

echo Starting AI Doctor...
start "" "%APP%"
endlocal
