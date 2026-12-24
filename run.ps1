# Starts the MedImaging API on http://127.0.0.1:8000
# Uses the prepared venv if present; otherwise create one from requirements.txt.
$ErrorActionPreference = "Stop"
$proj = Split-Path -Parent $MyInvocation.MyCommand.Path
$venv = $env:MEDIMAGING_PYTHON
if (-not $venv) {
  $local = Join-Path $proj ".venv\Scripts\python.exe"
  if (Test-Path $local) { $venv = $local }
}
if (-not $venv) {
  $venv = "C:\Users\rayane kh\AppData\Local\Temp\opencode\medmodels\.venv\Scripts\python.exe"
}
if (-not (Test-Path $venv)) {
  Write-Host "Python env not found. Create one:"
  Write-Host "  uv venv .venv --python 3.12"
  Write-Host "  uv pip install --python .venv\Scripts\python.exe -r requirements.txt"
  exit 1
}
Set-Location $proj
$env:MEDIMAGING_PORT = if ($env:MEDIMAGING_PORT) { $env:MEDIMAGING_PORT } else { "8000" }
$env:MEDIMAGING_OPEN_BROWSER = if ($env:MEDIMAGING_OPEN_BROWSER) { $env:MEDIMAGING_OPEN_BROWSER } else { "1" }
& $venv -m uvicorn server:app --host 127.0.0.1 --port $env:MEDIMAGING_PORT
