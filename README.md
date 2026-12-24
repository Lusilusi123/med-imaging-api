# MedImaging API (local REST service)

Running service for the medical-imaging models, ready to call from any application.
Base URL: `http://127.0.0.1:8000` (interactive docs: `http://127.0.0.1:8000/docs`)

> **Research / education only. Outputs are not medical diagnoses and are not a substitute for review by a qualified clinician.** No model can guarantee that a patient has "nothing"; results below threshold mean only that the model did not detect the modeled findings above the configured threshold.

## Built-in picture-analysis app (GUI)

Open **`http://127.0.0.1:8000/`** in your browser (while the server is running). You can also open it through `http://127.0.0.1:8000/docs`; the GUI is served from `web/` and needs no external assets or internet connection.

1. **Choose your own picture** - drag and drop it onto the upload box, or click the box to browse. Supported: PNG, JPG/JPEG, WEBP, BMP, TIFF, or PDF (first page only; PDFs are treated as lab reports). Maximum 30 MB.
2. **Pick the image type** - Auto-detect (local router, slower on CPU), Chest X-ray, Brain MRI, or Lab report. Choosing a type explicitly is faster and avoids a router mismatch.
3. Click **Analyze picture**. A local browser preview appears immediately; the result arrives with an elapsed timer (you can Cancel a slow request).
4. **Read the result banner:**
   - **FINDING ABOVE THRESHOLD** (`abnormal`) - the detected finding(s), their model probabilities, severity/source tags, thresholds, and model caveats.
   - **NO FINDING ABOVE THRESHOLD** (`no_finding`) - the model did not detect a modeled finding above threshold (or all extracted lab values were inside the printed ranges). This does **not** mean there is nothing wrong.
   - **UNCERTAIN - NEEDS REVIEW** (`uncertain`) - borderline confidence, conflicting model signals (e.g. the uncalibrated binary pneumonia ViTs fire high but the calibrated DenseNet does not confirm a finding), or insufficient extraction; needs human review.
   - **UNSUPPORTED IMAGE — NOT ANALYZED** (`unsupported`) - the auto-router did not recognize a chest X-ray, brain MRI, or lab report; nothing was analyzed.
5. Every result shows the model name, confidence/probabilities, measured caveats, a research-only disclaimer, and expandable raw JSON. Lab reports additionally show an extracted-tests table with printed reference ranges and LOW/HIGH/IN RANGE/UNPARSED flags.

A **"No picture handy?"** section lists bundled test pictures from `samples/` for one-click demos; selecting a sample runs the matching explicit modality for speed. Nothing is sent to the cloud - analysis runs on this computer, and CPU lab extraction can take roughly 4-5 minutes.

`start_server.bat` and `run.ps1` set `MEDIMAGING_OPEN_BROWSER=1` by default so the GUI opens automatically. Set `MEDIMAGING_OPEN_BROWSER=0` to stop that. Read-only sample endpoints for the GUI: `GET /v1/samples` (list bundled samples) and `GET /v1/samples/{name}` (serve a whitelisted sample file; path traversal rejected). Existing API endpoints below are unchanged.

## New unified endpoint

| Method | Path | Input | What it returns |
|---|---|---|---|
| POST | `/v1/analyze` | multipart `file` (png/jpg/pdf), form `modality=auto\|chest_xray\|brain_mri\|lab_report` | One structured result with `modality`, `status`, `findings`, `summary`, `routing`, and `disclaimer` |

`status` values:

- `abnormal` — one or more findings/values crossed the configured threshold; `findings` names them.
- `no_finding` — nothing was detected above threshold (or all extracted lab values were inside the printed range). This does **not** rule out disease.
- `uncertain` - borderline score, conflicting model signals (an uncalibrated pneumonia specialist high without calibrated DenseNet confirmation), low confidence, unparseable report, or insufficient extraction. Needs human review.
- `unsupported` — auto-router did not recognize the image as a supported chest X-ray, brain MRI, or lab report; nothing was analyzed.

Auto-routing uses the local `Qwen/Qwen3-VL-4B-Instruct` model to classify the image. That takes extra CPU time; pass `modality=chest_xray`, `brain_mri`, or `lab_report` when the caller already knows the image type. PDFs are routed directly to `lab_report` (first page only).

### New model-specific endpoints

| Path | Model / pipeline | Notes |
|---|---|---|
| `POST /v1/chest-xray/calibrated` | Calibrated ChestX-ray14 DenseNet121 (ONNX + Platt) for findings + two binary pneumonia ViTs (uncalibrated secondary signal) | Forms: `threshold=0.5`, `uncertain_threshold=0.3`. Findings above threshold come **only** from the calibrated 14-label DenseNet. A high binary-ViT pneumonia score without calibrated support is returned as `status=uncertain` with `specialist_signal.conflict=true`, never as a standalone Pneumonia finding. |
| `POST /v1/brain-mri/siglip` | `prithivMLmods/BrainTumor-Classification-Mini` (SigLIP2) | Forms: `threshold=0.5`, `no_tumor_threshold=0.8`. Classes: No Tumor / Glioma / Meningioma / Pituitary. It cannot rule out other diseases or small tumours. |
| `POST /v1/lab-report/qwen` | Local `Qwen/Qwen3-VL-4B-Instruct` + deterministic range check | Form: `max_new_tokens=1024`. Accepts image or PDF (first page). Compares each extracted value with the reference range printed on the report; no invented critical-value logic. |

### Existing endpoints (preserved)

| Method | Path | Input | What it returns |
|---|---|---|---|
| GET | `/health` | — | service status, device, which old and candidate models are loaded, endpoint list |
| POST | `/v1/chest-xray` | multipart `file`, form `explain=true\|false` | 18 pathology probabilities (torchxrayvision DenseNet-all), top-5 findings; optional Grad-CAM overlay |
| POST | `/v1/chest-xray/pneumonia` | multipart `file` | `NORMAL` / `PNEUMONIA` + probabilities (ViT `lxyuan/vit-xray-pneumonia-classification`) |
| POST | `/v1/brain-mri` | multipart `file`, form `model=ensemble\|convnext\|vit\|efficientnetv2` | old 3-model weighted ensemble |
| POST | `/v1/blood-test` | multipart `file` (png/jpg/pdf), forms `max_pages=1`, `correct_flags=true` | old MiniCPM-V 4.6 lab extraction with API-recomputed flags |

## cURL examples

```bash
curl http://127.0.0.1:8000/health

# Auto-route any supported image (slower on CPU because of the router model)
curl -X POST http://127.0.0.1:8000/v1/analyze -F "file=@samples/cxr_pneu_2000.jpg"
curl -X POST http://127.0.0.1:8000/v1/analyze -F "file=@samples/mri_0_glioma.jpg"
curl -X POST http://127.0.0.1:8000/v1/analyze -F "file=@samples/blood_report_synthetic.png"

# Skip the router when the image type is known (faster)
curl -X POST http://127.0.0.1:8000/v1/analyze -F "file=@samples/cxr_pneu_2000.jpg" -F "modality=chest_xray"
curl -X POST http://127.0.0.1:8000/v1/analyze -F "file=@samples/mri_0_glioma.jpg" -F "modality=brain_mri"
curl -X POST http://127.0.0.1:8000/v1/analyze -F "file=@samples/blood_report_synthetic.png" -F "modality=lab_report"

# Candidate endpoints directly
curl -X POST http://127.0.0.1:8000/v1/chest-xray/calibrated -F "file=@samples/cxr_pneu_2000.jpg"
curl -X POST http://127.0.0.1:8000/v1/brain-mri/siglip -F "file=@samples/mri_0_glioma.jpg"
curl -X POST http://127.0.0.1:8000/v1/lab-report/qwen -F "file=@samples/blood_report_synthetic.png"
```

## Example `/v1/analyze` response

```json
{
  "modality": "chest_xray",
  "status": "uncertain",
  "findings": [],
  "summary": "Conflicting model signals: the uncalibrated pneumonia specialist ViTs scored 99.3% for Pneumonia, but the calibrated 14-finding DenseNet did not confirm Pneumonia (or any finding) above threshold. This can happen with other conditions such as edema, or with non-standard images (crops, screenshots, labels). Needs clinical review; do not treat the specialist score as a diagnosis.",
  "specialist_signal": {
    "name": "Pneumonia",
    "probability": 0.9933,
    "uncalibrated": true,
    "above_threshold": true,
    "confirmed_by_calibrated_model": false,
    "conflict": true
  },
  "calibrated_pneumonia_probability": 0.0348,
  "disclaimer": "Research and education only. Not a medical diagnosis and not a substitute for review by a qualified clinician.",
  "routing": {
    "requested": "chest_xray",
    "router": "explicit",
    "detected": "chest_xray"
  }
}
```

Findings above threshold come **only** from the calibrated 14-label DenseNet. A high binary-pneumonia-ViT score without calibrated support is reported as `uncertain` with `specialist_signal.conflict=true` and `findings: []` — never as a standalone Pneumonia finding.

## Measured behaviour on this machine (RTX 5060 8 GB, torch CPU build)

- Old chest-xray: ~0.3 s/image; old pneumonia ViT: ~0.1 s/image; old brain ensemble: ~0.2 s/image; old blood-test: ~2.5–3 min/page on CPU.
- Candidate chest-xray and brain models: fast after the first load (about 9 s for the pneumonia ViTs, <1 s for the brain SigLIP model). Qwen3-VL-4B reload takes about 20 s; CPU lab extraction took about 4.5 min for the synthetic report. Auto-routing adds CPU inference time (roughly 12–40 s per image in testing, longer on the first call).
- For the fastest CPU path, pass `modality=...` explicitly. PDF uploads bypass the auto-router automatically.
- Candidate models are lazy-loaded and cached. The old models still preload on startup unless `MEDIMAGING_PRELOAD=0`. To run only the candidate stack on a memory-limited machine, start with `MEDIMAGING_PRELOAD=0`.
- Model caveats: calibrated DenseNet probabilities are not clinical truth and its calibrated Pneumonia score rarely crosses 0.5; the binary ViTs were uncalibrated and produced confident false positives (e.g. ~99% Pneumonia on an Edema case and on cropped/screenshot images), so they are now only a secondary signal that can flag a conflict (`status=uncertain`) but cannot create a finding. The brain SigLIP2 classifier only knows four categories and was evaluated on a very small local sample set. Lab extraction compares values with the printed range only and does not detect critical values.

## Files

```
server.py               FastAPI service (old + candidate endpoints, /v1/analyze, GUI + samples)
web/                    Built-in picture-analysis GUI (index.html, styles.css, app.js)
candidate_pipelines.py  Candidate pipelines tested by candidate_tester.py
candidate_tester.py     Standalone offline tester (does not modify server.py)
requirements.txt        Python deps (includes onnxruntime for the CXR ONNX model)
run.ps1                 PowerShell launcher (uvicorn on :8000, opens the GUI in your browser)
start_server.bat        Double-click launcher (opens the GUI in your browser)
test_candidate_api.py   End-to-end smoke test for the candidate endpoints
test_api.py             Existing end-to-end test
extraction_prompt.txt   Extraction prompt for the old blood-test model
models/brain_tumor/     old ConvNeXt / ViT / EfficientNetV2 checkpoints
models/blood/           old MiniCPM-V 4.6 medreason
models/lab_qwen3_vl_4b/ Qwen3-VL-4B-Instruct
models_candidates/      calibrated CXR DenseNet, pneumonia ViT, brain SigLIP2
samples/                test images (chest xray, brain MRI, synthetic CBC report)
logs/                   api logs
```

## Run / restart

```powershell
cd "C:\Users\rayane kh\Desktop\med-imaging-api"
$env:MEDIMAGING_PRELOAD = "0"   # optional: skip old models at startup for candidate-only testing
.\run.ps1                        # starts uvicorn on 127.0.0.1:8000
```

Keep the terminal open while testing. Open `http://127.0.0.1:8000/` for the picture-analysis app, `http://127.0.0.1:8000/docs` for the API docs, or `http://127.0.0.1:8000/health` for status. On Windows you can also double-click `start_server.bat` (it starts the server and opens the GUI). Both launchers default `MEDIMAGING_OPEN_BROWSER=1`; set it to `0` to suppress the automatic browser window.
The launcher resolves Python from `MEDIMAGING_PYTHON`, then `.venv\Scripts\python.exe`, then the prepared temp venv fallback. If you create a fresh local environment, run `uv pip install --python .venv\Scripts\python.exe -r requirements.txt` (or `pip install -r requirements.txt`) first.

Environment variables: `MEDIMAGING_PORT` (default 8000), `MEDIMAGING_OPEN_BROWSER` (1 opens the GUI automatically; default 1 in the launchers, 0 in bare `server.py`), `MEDIMAGING_MODELS_DIR`, `MEDIMAGING_PRELOAD` (1/0), `MEDIMAGING_CANDIDATES_DIR`, `MEDIMAGING_LAB_MODEL_DIR`.

Backups of the files changed for the GUI were saved next to them as `server.py.backup-before-gui`, `README.md.backup-before-gui`, `start_server.bat.backup-before-gui`, `run.ps1.backup-before-gui`, and `medimaging.spec.backup-before-gui`.
