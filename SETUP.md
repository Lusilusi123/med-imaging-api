# SETUP / Development Guide

This is for developers continuing work on this project.

## What is where

| Path | What it is |
|---|---|
| `server.py` | FastAPI server (endpoints, uvicorn entry) |
| `candidate_pipelines.py` | All AI model pipelines (registry + loaders) |
| `medimaging.spec` | PyInstaller build spec for the exe |
| `web/` | Browser GUI (index.html, app.js, styles.css) |
| `models/` | Model folders — **NOT in git** (too big) |
| `models_candidates/` | Candidate models — **NOT in git** |
| `samples/` | Test images (blood_report_synthetic.png, cxr_0_NORMAL.jpg, mri_0_glioma.jpg, ...) |
| `third_party/` | Cloned repos: torchxrayvision, MONAI model-zoo (brats bundle), PaddleOCR — NOT in git, re-clone if needed |
| `smoke_test_models.py` | Local test of all pipelines (no HTTP) |
| `test_exe_endpoints.py` | HTTP test against a running server/exe |
| `start_ai_doctor.bat` | Starts `dist\MedImagingAPI\MedImagingAPI.exe` |

## Getting the models

Two options:

1. **Full ready app** (fastest): download the Release "AI Doctor - Full App"
   (`v1.0-full`) — 13 zip parts + `JOIN_APP.bat`. Join, extract, and you have
   `MedImagingAPI/` containing the exe AND all models under `MedImagingAPI/models/`.
   You can copy that `models/` folder back into the repo root for development.
2. **Per model**: the big models live in `models/` at runtime:
   - `models/lab_qwen3_vl_4b` — Qwen3-VL 4B (modality router + lab VLM)
   - `models/blood` — MiniCPM-V 4.6 (lab VLM + fallback router)
   - `models/brain_tumor` — legacy CNN ensemble (.pth)
   - `models_candidates/cxr_densenet121_calibrated` — ONNX + platt_params.json
   - `models_candidates/brain_tumor_siglip2` — SigLIP2 classifier
   - `models_candidates/brats_mri_segmentation` — MONAI bundle
     (download: `python -c "from monai.bundle import download; download(name='brats_mri_segmentation', bundle_dir='models_candidates')"`)

TorchXRayVision weights auto-download on first use. PaddleOCR models
auto-download to `~/.paddlex/official_models/`.

## Python environment (development)

```powershell
# Python 3.12 recommended. Create venv:
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip uv

# IMPORTANT: install torch with CUDA first (do NOT use requirements.txt's
# cpu extra-index line for GPU machines):
.\.venv\Scripts\python.exe -m uv pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# then the rest:
.\.venv\Scripts\python.exe -m uv pip install torchxrayvision opencv-python-headless pillow numpy onnxruntime timm albumentations transformers accelerate safetensors huggingface_hub "kernels" fastapi "uvicorn[standard]" python-multipart pymupdf python-dotenv httpx scikit-image pandas scipy tqdm monai paddlepaddle paddleocr pyinstaller
```

`kernels` is REQUIRED (transformers 5.x needs it, else 503
"Cannot load dependency data").

## Run the dev server

```powershell
.\.venv\Scripts\python.exe -m uvicorn server:app --host 127.0.0.1 --port 8000
# or just: .\run.ps1
```

Open http://127.0.0.1:8000 (GUI) or http://127.0.0.1:8000/docs (API docs).

## Endpoints

- `POST /v1/analyze` — multipart `file` + `modality=auto|chest_xray|brain_mri|lab_report`
- `POST /v1/chest-xray/calibrated` — calibrated DenseNet121 (ChestX-ray14)
- `POST /v1/chest-xray/txrv` — torchxrayvision second opinion
- `POST /v1/chest-xray/compare` — both models side-by-side
- `POST /v1/brain-mri/siglip` — SigLIP2 tumor classification
- `POST /v1/brain-mri/segment` — MONAI BraTS segmentation (+ overlay PNG)
- `POST /v1/lab-report/ocr` — fast PaddleOCR parsing
- `POST /v1/lab-report/qwen` — MiniCPM/Qwen VLM lab parsing
- `GET /health` — status + loaded models

First call per model takes 20-40 s (CUDA warmup).

## Build the exe

```powershell
.\.venv\Scripts\pyinstaller.exe medimaging.spec --noconfirm --log-level WARN
```

Output: `dist\MedImagingAPI\MedImagingAPI.exe` (onedir, ~100 MB exe + `_internal`).

**After building you MUST copy the 3 big excluded model folders next to the exe:**

```powershell
robocopy models\lab_qwen3_vl_4b dist\MedImagingAPI\models\lab_qwen3_vl_4b /E
robocopy models\blood          dist\MedImagingAPI\models\blood /E
robocopy models\brain_tumor    dist\MedImagingAPI\models\brain_tumor /E
```

The frozen app looks for `models/` NEXT TO the exe first (exe folder before
`_internal`), so this is what makes the big models work.

### Common build/run pitfalls (already fixed, do not regress)

1. `EXE(... exclude_binaries=True)` — required (onedir). Without it the exe
   embeds everything and fails to boot (missing `encodings`).
2. `server.py` `__main__` must call `uvicorn.run(app, ...)` with the app
   OBJECT, not `"server:app"` (frozen exe entry is `__main__`, not importable).
3. `medimaging.spec` datas: destination must be the parent DIRECTORY, not the
   full path incl. filename (else files get nested inside themselves → 503).
4. `hiddenimports` must include `"kernels"` AND
   `datas += collect_data_files("kernels")` (needs its `python_depends.json`).
5. transformers 5.x lazy-loads submodules → spec adds
   `collect_submodules("transformers")` to hiddenimports.
6. PaddleOCR on Windows: `enable_mkldnn=False` in the constructor (oneDNN/PIR
   crashes otherwise).
7. **Never rebuild the exe while it is running** (locked .pyd files) and never
   run two PyInstaller builds at once.
8. Large models are excluded from the bundle on purpose
   (`_LARGE_MODEL_DIRS` in the spec) — copy them next to the exe (see above).

## Config (env vars)

- `MEDIMAGING_PORT` (default 8000)
- `MEDIMAGING_MODELS_DIR`, `MEDIMAGING_CANDIDATES_DIR`, `MEDIMAGING_LAB_MODEL_DIR`
- `MEDIMAGING_PRELOAD=0` skips legacy-model preload at startup
- `MEDIMAGING_OPEN_BROWSER` opens the GUI automatically

## Research/education disclaimer

This app is for research and education only. It is not a medical device and
not a substitute for review by a qualified clinician.
