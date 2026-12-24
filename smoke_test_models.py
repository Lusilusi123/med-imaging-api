"""Smoke test for the newly integrated models (torchxrayvision, MONAI BraTS, PaddleOCR).

Run after the .venv install finishes:
    .venv\\Scripts\\python.exe smoke_test_models.py
"""
import glob
import os
import sys
import time

print("=" * 60)
print("Smoke test: new AI model integrations")
print("=" * 60)

# --- 1. Environment checks -------------------------------------------------
print("\n[1] Environment checks")
import torch
print(f"    torch {torch.__version__}  cuda_available={torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"    device: {torch.cuda.get_device_name(0)}")

import torchxrayvision as xrv
print("    torchxrayvision OK")

import monai
print(f"    monai {monai.__version__} OK")

try:
    from paddleocr import PaddleOCR
    print("    paddleocr OK")
except Exception as e:
    print(f"    paddleocr FAIL: {e}")

import candidate_pipelines as candidates

# --- 2. Find sample images ---------------------------------------------------
SAMPLES_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "samples")


def pick_sample(prefix):
    hits = sorted(glob.glob(os.path.join(SAMPLES_DIR, prefix + "*")))
    hits = [h for h in hits if h.lower().endswith((".png", ".jpg", ".jpeg"))]
    return hits[0] if hits else None


from PIL import Image

cxr_path = pick_sample("cxr") or pick_sample("chest")
brain_path = pick_sample("mri") or pick_sample("brain")
lab_path = pick_sample("blood") or pick_sample("lab") or pick_sample("report")

print("\n[2] Samples:")
print(f"    cxr:   {cxr_path}")
print(f"    brain: {brain_path}")
print(f"    lab:   {lab_path}")

# --- 3. TorchXRayVision CXR --------------------------------------------------
if cxr_path:
    print("\n[3] TorchXRayVision CXR (densenet121-res224-all)")
    print("    (weights auto-download from GitHub releases on first use...)")
    t0 = time.time()
    try:
        img = Image.open(cxr_path).convert("RGB")
        res = candidates.predict_cxr_txrv(img)
        print(f"    OK in {time.time() - t0:.1f}s  status={res.get('status')}  "
              f"top={[ (f['name'], round(f['probability'], 3)) for f in res.get('findings', [])[:3] ]}")
    except Exception as e:
        print(f"    FAIL: {type(e).__name__}: {e}")

    print("\n[3b] CXR model comparison (calibrated DenseNet vs torchxrayvision)")
    t0 = time.time()
    try:
        cmp_res = candidates.compare_cxr_models(img)
        print(f"    OK in {time.time() - t0:.1f}s  mean_abs_delta="
              f"{cmp_res.get('mean_abs_delta')}  disagreements={len(cmp_res.get('disagreements', []))}")
    except Exception as e:
        print(f"    FAIL: {type(e).__name__}: {e}")
else:
    print("\n[3] skipped (no CXR sample)")

# --- 4. MONAI BraTS segmentation ---------------------------------------------
if brain_path:
    print("\n[4] MONAI BraTS segmentation (2D slice adaptation)")
    t0 = time.time()
    try:
        img = Image.open(brain_path).convert("RGB")
        res = candidates.predict_brain_segment(img)
        print(f"    OK in {time.time() - t0:.1f}s  status={res.get('status')}  "
              f"areas={ {k: v for k, v in res.items() if k.endswith('_percent')} }")
    except FileNotFoundError as e:
        print(f"    MISSING WEIGHTS: {e}")
    except Exception as e:
        print(f"    FAIL: {type(e).__name__}: {e}")
else:
    print("\n[4] skipped (no MRI sample)")

# --- 5. PaddleOCR lab report ---------------------------------------------------
if lab_path:
    print("\n[5] PaddleOCR lab report (fast OCR + rule parsing)")
    t0 = time.time()
    try:
        img = Image.open(lab_path).convert("RGB")
        res = candidates.predict_lab_ocr(img)
        n = len(res.get("tests", []))
        print(f"    OK in {time.time() - t0:.1f}s  rows_parsed={n}  status={res.get('status')}")
        for t in res.get("tests", [])[:5]:
            print(f"      - {t.get('marker')}: {t.get('value')} {t.get('unit', '')} [{t.get('status', '')}]")
    except Exception as e:
        print(f"    FAIL: {type(e).__name__}: {e}")
else:
    print("\n[5] skipped (no lab sample)")

print("\n[6] Loaded model status:")
for k, v in candidates.loaded_status().items():
    print(f"    {k}: {'loaded' if v else '-'}")

print("\nDone.")
