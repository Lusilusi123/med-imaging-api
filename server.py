"""MedImaging API - local REST service backing the three medical models.

Endpoints
---------
GET  /health
POST /v1/analyze                multipart image/pdf (+ form: modality=auto|chest_xray|brain_mri|lab_report)
                                CXR: calibrated DenseNet121 findings (ONNX + Platt)
                                Brain MRI: SigLIP2 classifier + legacy 3-model ensemble cross-check
                                Lab: Qwen3-VL extraction + printed-range comparison
POST /v1/chest-xray/calibrated  multipart image  (calibrated 14-label DenseNet121 findings)
POST /v1/brain-mri             multipart image  (+ form: model=ensemble|convnext|vit|efficientnetv2)
POST /v1/brain-mri/siglip      multipart image  (SigLIP2 4-class tumour classifier)
POST /v1/blood-test            multipart image or pdf (+ form: max_pages=1, correct_flags=true)
POST /v1/lab-report/qwen       multipart image/pdf (Qwen3-VL extraction + printed-range check)

All inference runs on CPU by default (torch.cuda used automatically if a CUDA build is present).
Models are loaded lazily and cached in-process; the legacy models preload at startup when
MEDIMAGING_PRELOAD is not 0. Candidate models load on first request.
"""

from __future__ import annotations

import base64
import gc
import io
import json
import os
import re
import sys
import tempfile
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Optional

from dotenv import load_dotenv

# Load .env file if present (for NVIDIA_API_KEY etc.)
load_dotenv()

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

try:
    import httpx
except Exception:  # pragma: no cover - httpx required for chat endpoint
    httpx = None

def _resource_bases() -> list:
    """Directories to search for models/data/resources.

    In a PyInstaller build, ``__file__`` points inside the extraction bundle
    (``sys._MEIPASS``), which is wiped on exit and never contains the large
    model folders excluded from the bundle. Prefer the folder next to the
    .exe (stable, writable, holds the large models), then fall back to the
    bundle dir for data that was bundled."""
    if getattr(sys, "frozen", False):
        bases = [Path(sys.executable).resolve().parent]
        meipass = getattr(sys, "_MEIPASS", "")
        if meipass:
            bases.append(Path(meipass))
        return bases
    return [Path(__file__).resolve().parent]


def _resource_path(rel: str) -> Path:
    rel_path = Path(rel)
    bases = _resource_bases()
    for base in bases:
        candidate = base / rel_path
        if candidate.exists():
            return candidate
    return bases[0] / rel_path


_MODELS_ENV = os.getenv("MEDIMAGING_MODELS_DIR")
MODELS_DIR = Path(_MODELS_ENV) if _MODELS_ENV else _resource_path("models")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MAX_UPLOAD_BYTES = 30 * 1024 * 1024
PROMPT_FILE = _resource_path("extraction_prompt.txt")
WEB_DIR = _resource_path("web")
SAMPLES_DIR = _resource_path("samples")
SAMPLE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".pdf"}

import candidate_pipelines as candidates

# --------------------------------------------------------------------------- #
# Lazy model registry
# --------------------------------------------------------------------------- #
_load_lock = threading.Lock()
_models: dict[str, Any] = {}
_loaded: dict[str, bool] = {}


def _get(key: str, loader):
    if key not in _models:
        with _load_lock:
            if key not in _models:
                t0 = time.time()
                _models[key] = loader()
                _loaded[key] = True
                print(f"[load] {key} in {time.time() - t0:.1f}s", flush=True)
    return _models[key]


# --------------------------------------------------------------------------- #
# 3. Brain tumour MRI (3-model ensemble)
# --------------------------------------------------------------------------- #
BRAIN_CLASSES = ["glioma", "meningioma", "notumor", "pituitary"]
_IMAGE_MEAN = [0.485, 0.456, 0.406]
_IMAGE_STD = [0.229, 0.224, 0.225]


class _ConvNeXtModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.3):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "convnext_base", pretrained=False, num_classes=0, drop_rate=dropout
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.backbone.num_features),
            nn.Dropout(dropout),
            nn.Linear(self.backbone.num_features, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


class _ViTModel(nn.Module):
    def __init__(self, num_classes=4, dropout=0.3):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "vit_base_patch16_224", pretrained=False, num_classes=0, drop_rate=dropout
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(self.backbone.num_features),
            nn.Dropout(dropout),
            nn.Linear(self.backbone.num_features, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


class _EffNetV2Model(nn.Module):
    def __init__(self, num_classes=4, dropout=0.3):
        super().__init__()
        import timm

        self.backbone = timm.create_model(
            "tf_efficientnetv2_m",
            pretrained=False,
            num_classes=0,
            drop_rate=dropout,
            drop_path_rate=0.2,
        )
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.backbone.num_features),
            nn.Dropout(dropout),
            nn.Linear(self.backbone.num_features, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def _load_brain():
    import albumentations as A
    from albumentations.pytorch import ToTensorV2

    files = {
        "convnext": ("convnext_best.pth", _ConvNeXtModel),
        "vit": ("vit_best.pth", _ViTModel),
        "efficientnetv2": ("efficientnetv2_best.pth", _EffNetV2Model),
    }
    models = {}
    for name, (fn, cls) in files.items():
        path = MODELS_DIR / "brain_tumor" / fn
        if not path.exists():
            raise FileNotFoundError(f"missing brain model file: {path}")
        m = cls()
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m.load_state_dict(ck["model_state_dict"], strict=False)
        m.to(DEVICE).eval()
        models[name] = m
    tf = A.Compose(
        [
            A.Resize(224, 224),
            A.Normalize(mean=_IMAGE_MEAN, std=_IMAGE_STD),
            ToTensorV2(),
        ]
    )
    return models, tf


def predict_brain(img: Image.Image, which: str = "ensemble") -> dict:
    models, tf = _get("brain", _load_brain)
    arr = np.array(img.convert("RGB").resize((224, 224)))
    x = tf(image=arr)["image"].unsqueeze(0).to(DEVICE)
    weights = {"convnext": 0.40, "vit": 0.35, "efficientnetv2": 0.25}
    probs: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for name, m in models.items():
            probs[name] = torch.softmax(m(x), 1)[0].cpu().numpy()
    if which == "ensemble":
        mixed = sum(weights[k] * probs[k] for k in weights)
    elif which in probs:
        mixed = probs[which]
    else:
        raise HTTPException(
            400, f"unknown model '{which}'; use ensemble|convnext|vit|efficientnetv2"
        )
    idx = int(np.argmax(mixed))
    return {
        "model": which,
        "predicted_class": BRAIN_CLASSES[idx],
        "confidence": round(float(mixed[idx]), 4),
        "probabilities": {
            c: round(float(mixed[i]), 4) for i, c in enumerate(BRAIN_CLASSES)
        },
        "per_model": {k: BRAIN_CLASSES[int(np.argmax(v))] for k, v in probs.items()}
        if which == "ensemble"
        else None,
        "disclaimer": "Research/education only. Not a medical diagnosis.",
    }


_BRAIN_LEGACY_TO_SIGLIP = {
    "glioma": "Glioma",
    "meningioma": "Meningioma",
    "notumor": "No Tumor",
    "pituitary": "Pituitary",
}


def _cross_check_brain(img: Image.Image, result: dict) -> dict:
    """Attach the existing 3-model MRI ensemble as a second pretrained opinion.

    No training/fine-tuning happens here. When the two pretrained models
    disagree confidently, the result is downgraded to uncertain rather than
    reported as a finding. The single-model /v1/brain-mri/siglip endpoint is
    unchanged; this cross-check applies to the unified /v1/analyze path.
    """
    try:
        legacy = predict_brain(img, "ensemble")
        probs = {
            _BRAIN_LEGACY_TO_SIGLIP[k]: float(v)
            for k, v in legacy.get("probabilities", {}).items()
            if k in _BRAIN_LEGACY_TO_SIGLIP
        }
        pred = _BRAIN_LEGACY_TO_SIGLIP.get(
            legacy.get("predicted_class"), legacy.get("predicted_class")
        )
        second = {
            "model": (
                "Legacy 3-model ensemble "
                "(ConvNeXt 0.40 + ViT 0.35 + EfficientNetV2 0.25)"
            ),
            "predicted_class": pred,
            "confidence": float(legacy.get("confidence", 0.0)),
            "probabilities": {
                k: round(v, 4)
                for k, v in sorted(probs.items(), key=lambda kv: kv[1], reverse=True)
            },
            "per_model": legacy.get("per_model"),
        }
    except Exception as exc:  # noqa: BLE001 - second opinion is optional
        result["second_opinion"] = {
            "error": f"legacy 3-model ensemble unavailable: {exc}"
        }
        return result

    siglip_probs = result.get("probabilities") or {}
    siglip_top = next(iter(siglip_probs), None)
    siglip_conf = float(siglip_probs.get(siglip_top, 0.0)) if siglip_top else 0.0
    second_top = second["predicted_class"]
    second_conf = float(second["confidence"])
    different_confident = bool(
        siglip_top
        and siglip_top != second_top
        and siglip_conf >= 0.5
        and second_conf >= 0.5
    )
    abnormal_vs_no_tumor = bool(
        (
            result.get("status") == "abnormal"
            and second_top == "No Tumor"
            and second_conf >= 0.8
        )
        or (
            result.get("status") == "no_finding"
            and second_top != "No Tumor"
            and second_conf >= 0.5
        )
    )
    conflict = different_confident or abnormal_vs_no_tumor
    second["agreement"] = bool(not conflict and siglip_top == second_top)
    second["conflict"] = bool(conflict)
    result["second_opinion"] = second

    if conflict:
        result["status"] = "uncertain"
        result["findings"] = []
        result["summary"] = (
            "Conflicting pretrained model opinions on this MRI slice: the SigLIP2 "
            f"4-class classifier top class is {siglip_top} ({siglip_conf:.1%}) while "
            f"the legacy 3-model ensemble top class is {second_top} "
            f"({second_conf:.1%}). Needs clinical review."
        )
        result["note"] = (
            str(result.get("note", "")).rstrip()
            + " Two independently trained pretrained classifiers disagreed on the "
            "top class, so the result was downgraded to uncertain rather than "
            "reported as a finding."
        ).strip()
    elif result.get("status") == "abnormal":
        result["summary"] = (
            str(result.get("summary", "")).rstrip()
            + f" Legacy 3-model ensemble cross-check: {second_top} "
            f"({second_conf:.1%})"
            + (
                " - agrees."
                if siglip_top == second_top
                else " - differs (below conflict confidence)."
            )
        )
    elif result.get("status") == "no_finding":
        result["summary"] = (
            str(result.get("summary", "")).rstrip()
            + f" Legacy 3-model ensemble cross-check: {second_top} "
            f"({second_conf:.1%})."
        )
    return result


# --------------------------------------------------------------------------- #
# 4. Blood test report extraction (MiniCPM-V 4.6 medreason)
# --------------------------------------------------------------------------- #
def _load_blood():
    from transformers import AutoModelForImageTextToText, AutoProcessor

    local = MODELS_DIR / "blood"
    src = (
        str(local)
        if local.exists()
        else "build-small-hackathon/blood-test-minicpmv-4_6-medreason"
    )
    proc = AutoProcessor.from_pretrained(src)
    model = AutoModelForImageTextToText.from_pretrained(src, dtype=torch.bfloat16)
    model.eval()
    return proc, model


def _pdf_first_pages(data: bytes, max_pages: int) -> list[Image.Image]:
    import pymupdf

    doc = pymupdf.open(stream=data, filetype="pdf")
    out = []
    for i in range(min(max_pages, doc.page_count)):
        pix = doc[i].get_pixmap(dpi=150)
        out.append(Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB"))
    return out


def _fix_unit(u: Optional[str]) -> Optional[str]:
    if not u:
        return u
    return u.replace("\ufffd", "µ").replace("μ", "µ")


def _recompute_status(
    value: Optional[str], ref: Optional[str], fallback: str
) -> tuple[str, bool]:
    """Derive low/normal/high from value vs reference_range; returns (status, changed)."""
    if not value or not ref:
        return fallback, False
    nums = re.findall(r"-?\d+(?:\.\d+)?", ref.replace(",", ""))
    m = re.search(r"-?\d+(?:\.\d+)?", value.replace(",", ""))
    if not m:
        v = value.strip().lower()
        if v in ("negative", "normal"):
            return "normal", fallback != "normal"
        if v in ("positive", "reactive"):
            return "abnormal", fallback != "abnormal"
        return fallback, False
    val = float(m.group(0))
    if re.search(r"<|less than", ref, re.I):
        if len(nums) >= 1:
            return ("high" if val > float(nums[0]) else "normal"), fallback not in (
                "high",
                "normal",
            )
    if re.search(r">|greater than", ref, re.I):
        if len(nums) >= 1:
            return ("low" if val < float(nums[0]) else "normal"), fallback not in (
                "low",
                "normal",
            )
    if len(nums) >= 2:
        lo, hi = float(nums[0]), float(nums[1])
        new = "low" if val < lo else "high" if val > hi else "normal"
        return new, new != fallback
    return fallback, False


def _postprocess_blood(parsed: dict, correct_flags: bool) -> dict:
    tests = []
    for t in parsed.get("tests", []):
        t = dict(t)
        t["unit"] = _fix_unit(t.get("unit"))
        if correct_flags:
            old = t.get("status")
            new, changed = _recompute_status(
                t.get("value"), t.get("reference_range"), old or "unknown"
            )
            t["status"] = new
            if changed:
                t["status_model"] = old
        tests.append(t)
    parsed["tests"] = tests
    return parsed


def _extract_blood_page(image: Image.Image) -> str:
    proc, model = _get("blood", _load_blood)
    prompt = (
        PROMPT_FILE.read_text(encoding="utf-8")
        if PROMPT_FILE.exists()
        else (
            "Extract the lab test results from this document as JSON with patient, tests and notes."
        )
    )
    messages = [
        {
            "role": "user",
            "content": [{"type": "image"}, {"type": "text", "text": prompt}],
        }
    ]
    text = proc.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = proc(text=[text], images=[image.convert("RGB")], return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=2048, do_sample=False)
    gen = out[:, inputs["input_ids"].shape[1] :]
    return proc.decode(gen[0], skip_special_tokens=True)


def predict_blood(
    data: bytes, filename: str, max_pages: int = 1, correct_flags: bool = True
) -> dict:
    t0 = time.time()
    is_pdf = filename.lower().endswith(".pdf") or data[:5] == b"%PDF-"
    if is_pdf:
        pages = _pdf_first_pages(data, max_pages)
    else:
        try:
            pages = [Image.open(io.BytesIO(data)).convert("RGB")]
        except Exception:
            raise HTTPException(400, "could not read image")
    all_tests, patient, notes = [], {}, []
    raw_pages = []
    for page in pages:
        raw = _extract_blood_page(page)
        raw_pages.append(raw)
        if "```" in raw:
            start = raw.find("```")
            end = raw.rfind("```")
            if end > start:
                cleaned = raw[start + 3 : end].strip()
                if cleaned.lower().startswith("json"):
                    cleaned = cleaned[4:].strip()
            else:
                cleaned = raw.strip()
        else:
            cleaned = raw.strip()
        try:
            parsed = json.loads(cleaned[cleaned.find("{") : cleaned.rfind("}") + 1])
        except Exception:
            return {
                "error": "Model did not return valid JSON",
                "raw_response": raw,
                "elapsed_sec": round(time.time() - t0, 1),
            }
        parsed = _postprocess_blood(parsed, correct_flags)
        all_tests.extend(parsed.get("tests", []))
        if not patient and parsed.get("patient"):
            patient = parsed["patient"]
        notes.extend(parsed.get("notes", []))
    return {
        "model": "build-small-hackathon/blood-test-minicpmv-4_6-medreason",
        "patient": patient,
        "tests": all_tests,
        "notes": notes,
        "marker_count": len(all_tests),
        "flags_recomputed": correct_flags,
        "pages": len(pages),
        "elapsed_sec": round(time.time() - t0, 1),
        "disclaimer": "Research/education only. Not a medical diagnosis.",
    }


# --------------------------------------------------------------------------- #
# FastAPI app
# --------------------------------------------------------------------------- #
def _preload():
    for key, loader in (
        ("brain", _load_brain),
        ("blood", _load_blood),
    ):
        try:
            _get(key, loader)
        except Exception as e:  # noqa: BLE001
            print(f"[preload] {key} failed: {e}", flush=True)
    gc.collect()


def _open_browser_when_ready():
    """Open the built-in picture-analysis GUI in the default browser."""
    import webbrowser

    time.sleep(1.5)
    port = os.getenv("MEDIMAGING_PORT", "8000")
    try:
        webbrowser.open(f"http://127.0.0.1:{port}/")
    except Exception as e:  # noqa: BLE001
        print(f"[gui] could not open browser: {e}", flush=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    if os.getenv("MEDIMAGING_PRELOAD", "1") != "0":
        threading.Thread(target=_preload, daemon=True).start()
    if os.getenv("MEDIMAGING_OPEN_BROWSER", "0") == "1":
        threading.Thread(target=_open_browser_when_ready, daemon=True).start()
    yield


app = FastAPI(title="MedImaging API", version="1.0.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)


# --------------------------------------------------------------------------- #
# 5. Medical Chat (NVIDIA NIM - Nemotron)
# --------------------------------------------------------------------------- #
NVIDIA_API_KEY = os.getenv("NVIDIA_API_KEY", "")
CHAT_BASE_URL = os.getenv("CHAT_BASE_URL", "https://integrate.api.nvidia.com/v1")
CHAT_MODEL = os.getenv("CHAT_MODEL", "nvidia/nemotron-3.5-lightning-30b-a3b")
CHAT_SYSTEM_PROMPT = (
    "You are MedImaging AI, a medical imaging assistant. "
    "You help interpret chest X-rays, brain MRI scans, blood test reports, and related medical images. "
    "Always include a disclaimer that you are not a substitute for professional medical advice, "
    "diagnosis, or treatment. Keep answers concise, accurate, and in plain language. "
    "If a user asks about a specific uploaded image, reference the findings from the imaging analysis "
    "but do not provide definitive diagnoses."
)


async def _chat_with_llm(messages: list[dict]) -> str:
    if httpx is None:
        raise HTTPException(500, "httpx not installed; cannot call chat API")
    if not NVIDIA_API_KEY:
        raise HTTPException(
            500,
            "NVIDIA_API_KEY not set. Set it as an environment variable and restart the server.",
        )
    payload = {
        "model": CHAT_MODEL,
        "messages": messages,
        "temperature": 0.2,
        "max_tokens": 1500,
        "stream": False,
    }
    headers = {
        "Authorization": f"Bearer {NVIDIA_API_KEY}",
        "Accept": "application/json",
        "Content-Type": "application/json",
    }
    async with httpx.AsyncClient(timeout=60.0) as client:
        resp = await client.post(
            f"{CHAT_BASE_URL}/chat/completions",
            json=payload,
            headers=headers,
        )
    if resp.status_code != 200:
        raise HTTPException(
            502, f"NVIDIA API error {resp.status_code}: {resp.text[:200]}"
        )
    data = resp.json()
    return data["choices"][0]["message"]["content"]


@app.post("/v1/chat")
async def chat(message: str = Form(...), context: str = Form("")):
    """Medical chat endpoint backed by NVIDIA Nemotron NIM."""
    msgs = [
        {"role": "system", "content": CHAT_SYSTEM_PROMPT},
    ]
    if context:
        msgs.append({"role": "user", "content": f"Context: {context}"})
    msgs.append({"role": "user", "content": message})
    reply = await _chat_with_llm(msgs)
    return {
        "reply": reply,
        "model": CHAT_MODEL,
        "disclaimer": "Research/education only. Not a medical diagnosis.",
    }


async def _read_upload(file: UploadFile) -> bytes:
    data = await file.read()
    if not data:
        raise HTTPException(400, "empty file")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, "file too large (max 30 MB)")
    return data


def _to_image(data: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(data))
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"could not read image: {e}")


@app.get("/health")
def health():
    loaded = {k: bool(_loaded.get(k)) for k in ("brain", "blood")}
    loaded.update(candidates.loaded_status())
    return {
        "status": "ok",
        "device": str(DEVICE),
        "loaded": loaded,
        "endpoints": [
            "/v1/analyze",
            "/v1/chest-xray/calibrated",
            "/v1/brain-mri",
            "/v1/brain-mri/siglip",
            "/v1/blood-test",
            "/v1/lab-report/qwen",
        ],
    }


@app.post("/v1/brain-mri")
async def brain_mri(file: UploadFile = File(...), model: str = Form("ensemble")):
    img = _to_image(await _read_upload(file))
    return await run_in_threadpool(predict_brain, img, model)


@app.post("/v1/blood-test")
async def blood_test(
    file: UploadFile = File(...),
    max_pages: int = Form(1),
    correct_flags: bool = Form(True),
):
    data = await _read_upload(file)
    return await run_in_threadpool(
        predict_blood, data, file.filename or "upload.png", max_pages, correct_flags
    )


# --------------------------------------------------------------------------- #
# 6. Candidate pipelines wired from candidate_tester.py
# --------------------------------------------------------------------------- #
def _is_pdf_upload(data: bytes, filename: str) -> bool:
    return filename.lower().endswith(".pdf") or data[:5] == b"%PDF-"


def _first_upload_image(data: bytes, filename: str) -> tuple[Image.Image, bool]:
    """Return (RGB PIL image, is_pdf). PDFs use only the first page here."""
    if _is_pdf_upload(data, filename):
        try:
            pages = _pdf_first_pages(data, 1)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, f"could not read pdf: {e}")
        if not pages:
            raise HTTPException(400, "pdf has no pages")
        return pages[0].convert("RGB"), True
    try:
        return _to_image(data).convert("RGB"), False
    except HTTPException:
        raise
    except Exception as e:  # noqa: BLE001
        raise HTTPException(400, f"could not read image: {e}")


@app.post("/v1/chest-xray/calibrated")
async def chest_xray_calibrated(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
    uncertain_threshold: float = Form(0.3),
):
    """Calibrated 14-finding DenseNet121 plus multi-dataset second opinion and binary pneumonia ViTs."""
    img = _to_image(await _read_upload(file))
    try:
        return await run_in_threadpool(
            candidates.predict_cxr, img, threshold, uncertain_threshold
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/v1/brain-mri/siglip")
async def brain_mri_siglip(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
    no_tumor_threshold: float = Form(0.8),
):
    """SigLIP2 4-class brain tumour classifier (research only)."""
    img = _to_image(await _read_upload(file))
    try:
        return await run_in_threadpool(
            candidates.predict_brain, img, threshold, no_tumor_threshold
        )
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/v1/lab-report/qwen")
async def lab_report_qwen(
    file: UploadFile = File(...),
    max_new_tokens: int = Form(1024),
):
    """Qwen3-VL lab extraction + printed-range status checks (first page)."""
    data = await _read_upload(file)
    filename = file.filename or "upload.png"
    img, _is_pdf = _first_upload_image(data, filename)
    try:
        return await run_in_threadpool(candidates.predict_lab, img, max_new_tokens)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/v1/chest-xray/txrv")
async def chest_xray_txrv(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
):
    """TorchXRayVision DenseNet121 second opinion (18 pathologies, ~1M-image ensemble)."""
    img = _to_image(await _read_upload(file))
    try:
        return await run_in_threadpool(candidates.predict_cxr_txrv, img, threshold)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/v1/chest-xray/compare")
async def chest_xray_compare(
    file: UploadFile = File(...),
):
    """Compare the calibrated DenseNet121 vs TorchXRayVision on shared labels."""
    img = _to_image(await _read_upload(file))
    try:
        return await run_in_threadpool(candidates.compare_cxr_models, img)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/v1/brain-mri/segment")
async def brain_mri_segment(
    file: UploadFile = File(...),
    threshold: float = Form(0.5),
):
    """MONAI BraTS SegResNet tumour sub-region segmentation (ET/TC/WT) on one slice."""
    img = _to_image(await _read_upload(file))
    try:
        return await run_in_threadpool(candidates.predict_brain_segment, img, threshold)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


@app.post("/v1/lab-report/ocr")
async def lab_report_ocr(
    file: UploadFile = File(...),
):
    """Fast PaddleOCR lab extraction + rule-based row parsing (first page)."""
    data = await _read_upload(file)
    filename = file.filename or "upload.png"
    img, _is_pdf = _first_upload_image(data, filename)
    try:
        return await run_in_threadpool(candidates.predict_lab_ocr, img)
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))


_MODALITY_ALIASES = {
    "auto": "auto",
    "chest_xray": "chest_xray",
    "xray": "chest_xray",
    "x-ray": "chest_xray",
    "cxr": "chest_xray",
    "brain_mri": "brain_mri",
    "brain": "brain_mri",
    "mri": "brain_mri",
    "lab_report": "lab_report",
    "lab": "lab_report",
    "report": "lab_report",
}


def _analyze_upload(data: bytes, filename: str, modality: str) -> dict:
    requested = _MODALITY_ALIASES.get((modality or "auto").strip().lower())
    if requested is None:
        raise HTTPException(
            400, "modality must be auto, chest_xray, brain_mri, or lab_report"
        )

    try:
        is_pdf = _is_pdf_upload(data, filename)
        routing: dict[str, Any] = {"requested": requested}
        if is_pdf:
            if requested not in ("auto", "lab_report"):
                raise HTTPException(
                    400, "PDF uploads are only supported for lab_report analysis"
                )
            routing["router"] = "pdf_document"
            routing["detected"] = "lab_report"
            routing["confidence"] = 1.0
            image, _ = _first_upload_image(data, filename)
            detected = "lab_report"
        else:
            image, _ = _first_upload_image(data, filename)
            if requested == "auto":
                route = candidates.classify_modality(image)
                detected = route["modality"]
                routing["router"] = candidates.LAB_MODEL_NAME
                routing["detected"] = detected
                routing["confidence"] = route.get("confidence")
                if route.get("raw_model_output"):
                    routing["router_output"] = route["raw_model_output"]
            else:
                detected = requested
                routing["router"] = "explicit"
                routing["detected"] = detected

        if detected == "chest_xray":
            result = candidates.predict_cxr(image)
            try:
                result["second_opinion_txrv"] = candidates.predict_cxr_txrv(image)
            except Exception as e:  # noqa: BLE001  (best-effort second opinion)
                result["second_opinion_txrv"] = {"error": str(e)[:200]}
        elif detected == "brain_mri":
            result = candidates.predict_brain(image)
            result = _cross_check_brain(image, result)
        elif detected == "lab_report":
            # Fast OCR path first; fall back to the VLM extractor when the
            # report is not a clean table (fewer than 2 parsed rows).
            try:
                result = candidates.predict_lab_ocr(image)
                ocr_row_count = len(result.get("tests", []))
            except Exception:  # noqa: BLE001  (OCR not available -> VLM)
                result = None
                ocr_row_count = 0
            if result is None or ocr_row_count < 2:
                vlm_result = candidates.predict_lab(image)
                vlm_result["ocr_fast_path"] = {
                    "used": result is not None,
                    "rows_parsed": ocr_row_count,
                    "fallback": "minicpm_vlm",
                    "ocr_result": result,
                }
                result = vlm_result
        else:
            result = candidates.unsupported_result()
    except HTTPException:
        raise
    except ValueError as e:
        raise HTTPException(400, str(e))
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))

    result["routing"] = routing
    return result


@app.post("/v1/analyze")
async def analyze(
    file: UploadFile = File(...),
    modality: str = Form("auto"),
):
    """One-image gateway: routes a CXR, brain MRI, or lab report automatically.

    Use modality=chest_xray / brain_mri / lab_report to skip the auto-router
    (faster, and useful when the caller already knows the image type).
    """
    data = await _read_upload(file)
    filename = file.filename or "upload"
    return await run_in_threadpool(_analyze_upload, data, filename, modality)


# --------------------------------------------------------------------------- #
# 7. Built-in picture-analysis GUI + bundled test samples
# --------------------------------------------------------------------------- #
_SAMPLE_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
    ".pdf": "application/pdf",
}


def _sample_modality(name: str) -> str:
    low = name.lower()
    if low.startswith("cxr_"):
        return "chest_xray"
    if low.startswith("mri_"):
        return "brain_mri"
    if "blood" in low or "lab" in low:
        return "lab_report"
    return "auto"


@app.get("/v1/samples")
def list_samples():
    """List bundled non-sensitive test pictures for the built-in GUI."""
    if not SAMPLES_DIR.is_dir():
        return {"samples": []}
    samples = []
    for p in sorted(SAMPLES_DIR.iterdir(), key=lambda x: x.name.lower()):
        if p.is_file() and p.suffix.lower() in SAMPLE_EXTS:
            samples.append(
                {
                    "name": p.name,
                    "modality": _sample_modality(p.name),
                    "size": p.stat().st_size,
                }
            )
    return {"samples": samples}


@app.get("/v1/samples/{name}")
def get_sample(name: str):
    """Serve one whitelisted test picture from the bundled samples/ folder."""
    safe = Path(name).name
    if safe != name or not SAMPLES_DIR.is_dir():
        raise HTTPException(404, "sample not found")
    samples_root = SAMPLES_DIR.resolve()
    p = (SAMPLES_DIR / safe).resolve()
    if p.parent != samples_root or not p.is_file() or p.suffix.lower() not in SAMPLE_EXTS:
        raise HTTPException(404, "sample not found")
    return FileResponse(
        p,
        media_type=_SAMPLE_MIME.get(p.suffix.lower(), "application/octet-stream"),
        headers={"Cache-Control": "no-store"},
    )


if WEB_DIR.is_dir():
    app.mount("/ui", StaticFiles(directory=str(WEB_DIR)), name="ui")


@app.get("/", include_in_schema=False)
def gui_index():
    index = WEB_DIR / "index.html"
    if not index.is_file():
        raise HTTPException(404, "GUI not found")
    return FileResponse(
        index,
        media_type="text/html; charset=utf-8",
        headers={"Cache-Control": "no-store"},
    )


if __name__ == "__main__":
    import uvicorn

    # Pass the app OBJECT, not the "server:app" string: in a frozen exe the
    # entry script is compiled as __main__, so re-importing "server" fails
    # ("Could not import module 'server'").
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=int(os.getenv("MEDIMAGING_PORT", "8000")),
        log_level="info",
    )
