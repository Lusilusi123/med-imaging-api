@echo off
set MEDIMAGING_PRELOAD=0
set MEDIMAGING_OPEN_BROWSER=0
"C:\Users\rayane kh\AppData\Local\Temp\opencode\medmodels\.venv\Scripts\python.exe" -m uvicorn server:app --host 127.0.0.1 --port 8000