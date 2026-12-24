"""Candidate medical-imaging pipelines (research / education only).

These are the validated candidate models that were tested in
``candidate_tester.py``:

* Chest X-ray: calibrated ChestX-ray14 DenseNet121 (ONNX + Platt
  calibration) drives all findings. No uncalibrated models are used.
* Brain MRI: SigLIP2 4-class tumour classifier (the unified endpoint also
  cross-checks it against the existing 3-model ConvNeXt/ViT/EfficientNetV2
  ensemble in server.py).
* Lab report: MiniCPM-V 4.6 extracts table rows from lab / blood test
  reports; deterministic local range checking compares values with the
  reference range printed on the report. Qwen3-VL-4B remains available as a
  fallback (too slow on CPU/GPU for this class of hardware).

The models are loaded lazily and cached in-process. Nothing in this module
makes a diagnosis or replaces review by a qualified clinician.
"""

from __future__ import annotations

import json
import os
import re
import sys

# Disable transformers 5.x hub kernels to avoid triton dependency on Python 3.14 / Windows.
# This allows Qwen3-VL to load on GPU (device_map="auto") without triton installed.
os.environ.setdefault("USE_HUB_KERNELS", "NO")
import threading
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np
from PIL import Image

def _resource_bases() -> list:
    """Directories to search for model folders.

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


def _resolve_model_dir(default_rel: str) -> Path:
    bases = _resource_bases()
    for base in bases:
        candidate = base / default_rel
        if candidate.exists():
            return candidate
    return bases[0] / default_rel


_MODELS_ENV = os.getenv("MEDIMAGING_MODELS_DIR")
MODELS_DIR = Path(_MODELS_ENV) if _MODELS_ENV else _resolve_model_dir("models")
_CANDIDATES_ENV = os.getenv("MEDIMAGING_CANDIDATES_DIR")
CANDIDATES_DIR = Path(_CANDIDATES_ENV) if _CANDIDATES_ENV else _resolve_model_dir("models_candidates")
CXR_DIR = CANDIDATES_DIR / "cxr_densenet121_calibrated"
BRAIN_DIR = CANDIDATES_DIR / "brain_tumor_siglip2"
if os.getenv("MEDIMAGING_LAB_MODEL_DIR"):
    LAB_DIR = Path(os.environ["MEDIMAGING_LAB_MODEL_DIR"])
elif _MODELS_ENV:
    LAB_DIR = MODELS_DIR / "lab_qwen3_vl_4b"
else:
    LAB_DIR = _resolve_model_dir(os.path.join("models", "lab_qwen3_vl_4b"))
MINICPM_LAB_DIR = MODELS_DIR / "blood"

DISCLAIMER = (
    "Research and education only. Not a medical diagnosis and not a substitute "
    "for review by a qualified clinician."
)

CXR_MODEL_NAME = "Calibrated ChestX-ray14 DenseNet121 (ONNX + Platt calibration)"
BRAIN_MODEL_NAME = "prithivMLmods/BrainTumor-Classification-Mini (SigLIP2)"
LAB_MODEL_NAME = "MiniCPM-V 4.6 (models/blood)"
LAB_MODEL_QWEN = "Qwen/Qwen3-VL-4B-Instruct (local, slow fallback)"

# Conditions explicitly compared between the two pretrained CXR models.
CXR_COMPARE_LABELS = (
    "Edema",
    "Effusion",
    "Pneumonia",
    "Consolidation",
    "Atelectasis",
    "Cardiomegaly",
)
# Clinical-ish labels we treat as more concerning when present above threshold.
SERIOUS_CXR = {
    "Pneumonia",
    "Pneumothorax",
    "Effusion",
    "Edema",
    "Consolidation",
    "Mass",
    "Nodule",
    "Cardiomegaly",
    "Atelectasis",
    "Lung Opacity",
    "Lung opacity",
    "Lung Lesion",
    "Lung lesion",
    "Enlarged Cardiomediastinum",
    "Enlarged cardiomediastinum",
}
PRETTY_CXR = {
    "Pleural_Thickening": "Pleural thickening",
    "No Finding": "No finding",
    "Lung Opacity": "Lung opacity",
    "Lung Lesion": "Lung lesion",
    "Enlarged Cardiomediastinum": "Enlarged cardiomediastinum",
}

# --------------------------------------------------------------------------- #
# Lazy model registry
# --------------------------------------------------------------------------- #
_REGISTRY: dict[str, Any] = {}
_LOAD_LOCKS: dict[str, threading.Lock] = {}
_REGISTRY_GUARD = threading.Lock()


def _get(key: str, loader: Callable[[], Any]):
    if key in _REGISTRY:
        return _REGISTRY[key]
    with _REGISTRY_GUARD:
        lock = _LOAD_LOCKS.setdefault(key, threading.Lock())
    with lock:
        if key not in _REGISTRY:
            t0 = time.time()
            _REGISTRY[key] = loader()
            print(f"[candidate load] {key} in {time.time() - t0:.1f}s", flush=True)
    return _REGISTRY[key]


def loaded_status() -> dict[str, bool]:
    """Which candidate models are currently resident in this process."""
    return {
        "cxr_calibrated_onnx": "cxr_densenet" in _REGISTRY,
        "cxr_txrv": "cxr_txrv" in _REGISTRY,
        "brain_siglip": "brain_siglip" in _REGISTRY,
        "brain_segment_monai": "brain_segment" in _REGISTRY,
        "lab_qwen": "lab_qwen" in _REGISTRY,
        "lab_ocr_paddle": "lab_ocr" in _REGISTRY,
    }


def _top(items: dict[str, float], n: int = 8) -> dict[str, float]:
    return {
        k: round(float(v), 4)
        for k, v in sorted(items.items(), key=lambda kv: kv[1], reverse=True)[:n]
    }


def _result(
    modality: str, status: str, findings: list[dict], summary: str, **extra: Any
) -> dict:
    return {
        "modality": modality,
        "status": status,
        "findings": findings,
        "summary": summary,
        "disclaimer": DISCLAIMER,
        **extra,
    }


# --------------------------------------------------------------------------- #
# Chest X-ray: calibrated DenseNet121 + pneumonia ViTs
# --------------------------------------------------------------------------- #
def _load_cxr_densenet():
    import onnxruntime as ort

    onnx_path = CXR_DIR / "chest_xray_densenet121.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing CXR model: {onnx_path}")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    platt = json.loads((CXR_DIR / "platt_params.json").read_text(encoding="utf-8"))[
        "labels"
    ]
    labels = [c["label"] for c in platt]
    a = np.array([c["a"] for c in platt], dtype=np.float32)
    b = np.array([c["b"] for c in platt], dtype=np.float32)
    return sess, labels, a, b


def _cxr_densenet_probs(
    image: Image.Image, sess, labels, a, b
) -> dict[str, float]:
    g = (
        np.asarray(
            image.convert("L").resize((224, 224), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    # Model card: grayscale repeated on 3 channels, scaled to 0..1, ImageNet norm.
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
    x = (np.stack([g, g, g]) - mean) / std
    raw = sess.run(["probs"], {"image": x[None].astype(np.float32)})[0][0]
    raw = np.clip(raw, 1e-6, 1 - 1e-6)
    z = np.log(raw / (1 - raw))
    cal = 1.0 / (1.0 + np.exp(-(a * z + b)))
    return {label: float(p) for label, p in zip(labels, cal)}


def predict_cxr(
    image: Image.Image, threshold: float = 0.5, uncertain_threshold: float = 0.3
) -> dict:
    if not (0.0 < float(threshold) <= 1.0):
        raise ValueError("threshold must be > 0 and <= 1")
    if not (0.0 <= float(uncertain_threshold) <= float(threshold)):
        raise ValueError("uncertain_threshold must be >= 0 and <= threshold")

    threshold = float(threshold)
    uncertain_threshold = float(uncertain_threshold)

    sess, labels, a, b = _get("cxr_densenet", _load_cxr_densenet)
    dense = _cxr_densenet_probs(image, sess, labels, a, b)

    calibrated_pneu = float(dense.get("Pneumonia", 0.0))

    # Findings above threshold come ONLY from the calibrated 14-label DenseNet.
    findings = []
    for label, prob in sorted(dense.items(), key=lambda kv: kv[1], reverse=True):
        if prob >= threshold:
            name = PRETTY_CXR.get(label, label)
            findings.append(
                {
                    "name": name,
                    "probability": round(float(prob), 4),
                    "serious": name in SERIOUS_CXR,
                    "source": "densenet121_calibrated",
                }
            )

    findings.sort(key=lambda f: (not f["serious"], -f["probability"]))
    dense_max = max(dense.values()) if dense else 0.0

    if findings:
        status = "abnormal"
        names = ", ".join(f["name"] for f in findings)
        summary = (
            f"Finding(s) above threshold from the calibrated model: {names}. "
            "Needs clinical review."
        )
    elif dense_max >= uncertain_threshold:
        status = "uncertain"
        summary = (
            "No confident finding above threshold, but a score is borderline. "
            "Needs review."
        )
    else:
        status = "no_finding"
        summary = (
            "No abnormality detected above threshold by the calibrated DenseNet. "
            "This does not rule out disease; clinical correlation is required."
        )

    return _result(
        "chest_xray",
        status,
        findings,
        summary,
        model=CXR_MODEL_NAME,
        calibrated_pneumonia_probability=round(calibrated_pneu, 4),
        calibrated_findings_top={
            PRETTY_CXR.get(k, k): round(v, 4) for k, v in _top(dense, 8).items()
        },
        thresholds={"finding": threshold, "uncertain": uncertain_threshold},
        note=(
            "Findings above threshold come only from the calibrated 14-label "
            "DenseNet-121 (ONNX + Platt calibration). Not a diagnosis; "
            "thresholds are configurable."
        ),
    )


# --------------------------------------------------------------------------- #
# Brain MRI: SigLIP2 4-class tumour classifier
# --------------------------------------------------------------------------- #
def _load_brain_siglip():
    import torch
    from transformers import AutoImageProcessor, SiglipForImageClassification

    if not (BRAIN_DIR / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing brain model: {BRAIN_DIR}")
    proc = AutoImageProcessor.from_pretrained(str(BRAIN_DIR))
    model = SiglipForImageClassification.from_pretrained(str(BRAIN_DIR))
    model.eval()
    return proc, model


def predict_brain(
    image: Image.Image, threshold: float = 0.5, no_tumor_threshold: float = 0.8
) -> dict:
    import torch

    if not (0.0 < float(threshold) <= 1.0):
        raise ValueError("threshold must be > 0 and <= 1")
    if not (0.0 < float(no_tumor_threshold) <= 1.0):
        raise ValueError("no_tumor_threshold must be > 0 and <= 1")
    threshold = float(threshold)
    no_tumor_threshold = float(no_tumor_threshold)

    proc, model = _get("brain_siglip", _load_brain_siglip)
    rgb = image.convert("RGB")
    inputs = proc(images=rgb, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    probs = torch.softmax(logits, dim=1)[0].tolist()
    labels = model.config.id2label
    scores = {str(labels[i]): float(probs[i]) for i in range(len(probs))}
    top_label, top_prob = max(scores.items(), key=lambda kv: kv[1])

    if top_label == "No Tumor":
        if top_prob >= no_tumor_threshold:
            status = "no_finding"
            findings = []
            summary = (
                "No tumor detected by this model above the confidence threshold. "
                "This does not rule out other diseases or a small tumor."
            )
        else:
            status = "uncertain"
            findings = []
            summary = "No-tumor score is not confident enough. Needs review."
    elif top_prob >= threshold:
        status = "abnormal"
        findings = [
            {
                "name": top_label,
                "probability": round(top_prob, 4),
                "serious": True,
                "source": "siglip2_brain_tumor_mini",
            }
        ]
        summary = f"Possible {top_label} on this MRI slice. Needs clinical review."
    else:
        status = "uncertain"
        findings = []
        summary = "No class is confident enough. Needs review."

    return _result(
        "brain_mri",
        status,
        findings,
        summary,
        model=BRAIN_MODEL_NAME,
        probabilities={
            k: round(v, 4)
            for k, v in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        },
        thresholds={"finding": threshold, "no_tumor": no_tumor_threshold},
        note=(
            "This model only distinguishes 4 categories "
            "(No Tumor/Glioma/Meningioma/Pituitary); it cannot rule out other "
            "diseases or a small tumor, and single-slice classification is not "
            "a radiology report."
        ),
    )


# --------------------------------------------------------------------------- #
# Lab report: Qwen3-VL extraction + deterministic printed-range checking
# --------------------------------------------------------------------------- #
LAB_PROMPT = """You are reading a medical laboratory report image for a research prototype.
Return ONLY valid JSON with this exact shape:
{
  "tests": [
    {"marker": "test name", "value": "printed value", "unit": "printed unit", "reference_range": "printed reference range"}
  ],
  "notes": "short note"
}
Rules:
- Copy test names, values, units and reference ranges exactly as printed.
- Do not invent values.
- Do not diagnose or explain.
- If the image is unreadable or not a lab report, return {"tests": [], "notes": "unreadable"}.
"""

MODALITY_PROMPT = """You are sorting one image into exactly one category for a research prototype.

Categories:
- chest_xray: a chest X-ray radiograph (grayscale X-ray of the lungs and rib cage)
- brain_mri: a brain MRI scan (cross-sectional head/brain scan)
- lab_report: a laboratory or blood test report document with text, tables, values or reference ranges
- other: anything else, including photos, non-medical images, CT scans, or unclear images

Return ONLY valid JSON in this exact shape:
{"modality": "chest_xray|brain_mri|lab_report|other", "confidence": 0.0}

Do not explain. If unsure, use "other" with low confidence.
"""


def _load_lab():
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not (LAB_DIR / "model.safetensors.index.json").exists() and not (
        LAB_DIR / "model.safetensors"
    ).exists():
        raise FileNotFoundError(f"Missing lab model: {LAB_DIR}")
    processor = AutoProcessor.from_pretrained(str(LAB_DIR))
    model = AutoModelForImageTextToText.from_pretrained(
        str(LAB_DIR), dtype=torch.float16, device_map="auto"
    )
    model.eval()
    return processor, model


def _qwen_generate(
    image: Image.Image, prompt: str, max_new_tokens: int = 1024
) -> str:
    import torch
    import time

    start_time = time.time()
    load_start = time.time()
    processor, model = _get("lab_qwen", _load_lab)
    print(f"DEBUG: Qwen get/load took {time.time() - load_start:.2f}s")

    rgb = image.convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": rgb},
                {"type": "text", "text": prompt},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )
    gen_start = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=int(max_new_tokens), do_sample=False
        )
    print(f"DEBUG: Qwen model.generate took {time.time() - gen_start:.2f}s")
    input_len = inputs["input_ids"].shape[1]
    print(f"DEBUG: Qwen total _qwen_generate took {time.time() - start_time:.2f}s")
    return processor.batch_decode(out[:, input_len:], skip_special_tokens=True)[0]


def _load_minicpm_lab():
    """Load MiniCPM-V 4.6 lab model from models/blood (local, smaller, faster)."""
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    local = MINICPM_LAB_DIR
    if not local.exists():
        raise FileNotFoundError(f"Missing MiniCPM lab model: {local}")
    processor = AutoProcessor.from_pretrained(str(local))
    model = AutoModelForImageTextToText.from_pretrained(
        str(local), dtype=torch.bfloat16, device_map="auto"
    )
    model.eval()
    return processor, model


def _minicpm_generate(image: Image.Image, prompt: str, max_new_tokens: int = 1024) -> str:
    """Generate text with MiniCPM-V 4.6 (different processor call format than Qwen)."""
    import torch
    import time

    start_time = time.time()
    load_start = time.time()
    processor, model = _get("lab_minicpm", _load_minicpm_lab)
    print(f"DEBUG: MiniCPM get/load took {time.time() - load_start:.2f}s")

    rgb = image.convert("RGB")
    # MiniCPM-V 4.6 uses apply_chat_template to insert <|image_pad|> tokens,
    # then processor(text=[text], images=[image], return_tensors="pt")
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": rgb},
            {"type": "text", "text": prompt},
        ]}
    ]
    text = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = processor(
        text=[text], images=[rgb], return_tensors="pt"
    )
    # Move inputs to the same device as the model (device_map="auto" may
    # place weights on GPU while processor outputs CPU tensors).
    device = next(model.parameters()).device
    inputs = {k: v.to(device) if hasattr(v, "to") else v for k, v in inputs.items()}
    gen_start = time.time()
    with torch.no_grad():
        out = model.generate(
            **inputs, max_new_tokens=int(max_new_tokens), do_sample=False
        )
    print(f"DEBUG: MiniCPM model.generate took {time.time() - gen_start:.2f}s")
    input_len = inputs["input_ids"].shape[1]
    print(f"DEBUG: MiniCPM total _minicpm_generate took {time.time() - start_time:.2f}s")
    return processor.batch_decode(out[:, input_len:], skip_special_tokens=True)[0]


def _extract_json(text: str) -> dict:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    return json.loads(text[start : end + 1])


def _to_float(value: str) -> float | None:
    if value is None:
        return None
    m = re.search(r"[-+]?\d+(?:\.\d+)?", str(value).replace(",", ""))
    return float(m.group(0)) if m else None


def _range_status(value: str, ref: str) -> str:
    v = _to_float(value)
    if v is None or not ref:
        return "unknown"
    ref = str(ref).strip()

    # e.g. 70-100, 70 - 100, 3.5–5.0, 70 to 100
    m = re.match(
        r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:-|\u2013|\u2014|\bto\b)\s*"
        r"([-+]?\d+(?:\.\d+)?)\s*$",
        ref,
        flags=re.IGNORECASE,
    )
    if m:
        lo, hi = sorted([float(m.group(1)), float(m.group(2))])
        if v < lo:
            return "low"
        if v > hi:
            return "high"
        return "normal"

    # e.g. <100, <=100, ≤100, less than 100, up to 100
    m = re.match(
        r"^\s*(?:<=|\u2264|<|less than|up to)\s*([-+]?\d+(?:\.\d+)?)",
        ref,
        flags=re.IGNORECASE,
    )
    if m:
        return "normal" if v <= float(m.group(1)) else "high"

    # e.g. >40, >=40, ≥40, greater than 40, over 40
    m = re.match(
        r"^\s*(?:>=|\u2265|>|greater than|over)\s*([-+]?\d+(?:\.\d+)?)",
        ref,
        flags=re.IGNORECASE,
    )
    if m:
        return "normal" if v >= float(m.group(1)) else "low"

    return "unknown"


def predict_lab(image: Image.Image, max_new_tokens: int = 1024) -> dict:
    if not (32 <= int(max_new_tokens) <= 4096):
        raise ValueError("max_new_tokens must be between 32 and 4096")

    text = _minicpm_generate(image, LAB_PROMPT, max_new_tokens=int(max_new_tokens))

    try:
        parsed = _extract_json(text)
    except Exception:  # noqa: BLE001
        return _result(
            "lab_report",
            "uncertain",
            [],
            "Could not reliably parse the lab report. Needs manual review.",
            model=LAB_MODEL_NAME,
            tests=[],
            notes="",
            raw_model_output=text[:1000],
            note=(
                "Comparison is against the reference range printed on the report "
                "only. No critical-value logic is applied."
            ),
        )

    tests = []
    for row in parsed.get("tests", []) or []:
        if not isinstance(row, dict):
            continue
        marker = str(row.get("marker", "")).strip()
        value = str(row.get("value", "")).strip()
        unit = str(row.get("unit", "")).strip()
        ref = str(row.get("reference_range", "")).strip()
        status = _range_status(value, ref)
        tests.append(
            {
                "marker": marker,
                "value": value,
                "unit": unit,
                "reference_range": ref,
                "status": status,
            }
        )

    abnormal = [t for t in tests if t["status"] in ("low", "high")]
    unknown = [t for t in tests if t["status"] == "unknown"]
    if not tests:
        status = "uncertain"
        summary = "No lab tests could be extracted. Needs manual review."
    elif abnormal:
        status = "abnormal"
        names = ", ".join(
            f"{t['marker']} {t['value']} {t['status']}" for t in abnormal[:6]
        )
        summary = (
            f"Values outside the printed reference range: {names}. "
            "Needs clinical review."
        )
    elif unknown:
        status = "uncertain"
        summary = (
            "Some values or ranges could not be parsed reliably. "
            "Needs manual review."
        )
    else:
        status = "no_finding"
        summary = "All extracted values were within the printed reference ranges."

    return _result(
        "lab_report",
        status,
        [
            {
                "name": t["marker"],
                "value": t["value"],
                "unit": t["unit"],
                "status": t["status"],
            }
            for t in abnormal
        ],
        summary,
        model=LAB_MODEL_NAME,
        tests=tests,
        notes=str(parsed.get("notes", ""))[:500],
        raw_model_output=text[:1000],
        note=(
            "Comparison is against the reference range printed on the report "
            "only. No critical-value logic is applied; critical limits differ "
            "by lab, age, sex and test and require local rules."
        ),
    )


# --------------------------------------------------------------------------- #
# Auto modality routing
# --------------------------------------------------------------------------- #
def classify_modality(image: Image.Image) -> dict:
    """Classify an image as chest_xray, brain_mri, lab_report, or other."""
    text = _qwen_generate(image, MODALITY_PROMPT, max_new_tokens=64)
    allowed = {"chest_xray", "brain_mri", "lab_report", "other"}
    try:
        parsed = _extract_json(text)
        modality = str(parsed.get("modality", "other")).strip().lower()
        if modality not in allowed:
            modality = "other"
        confidence = float(parsed.get("confidence", 0.0))
        confidence = max(0.0, min(1.0, confidence))
    except Exception:  # noqa: BLE001
        modality = "other"
        confidence = 0.0
    return {
        "modality": modality,
        "confidence": round(confidence, 4),
        "raw_model_output": text[:300],
    }


def unsupported_result() -> dict:
    return _result(
        "unknown",
        "unsupported",
        [],
        "This image is not a supported chest X-ray, brain MRI, or lab report. "
        "It was not analyzed. Needs manual review.",
        model="Qwen/Qwen3-VL-4B-Instruct (modality router)",
    )


# --------------------------------------------------------------------------- #
# Chest X-ray: TorchXRayVision DenseNet121 (18 pathologies, ~1M-image ensemble)
# --------------------------------------------------------------------------- #
CXR_TXRV_MODEL_NAME = (
    "TorchXRayVision DenseNet121 (densenet121-res224-all, 18 pathologies, "
    "NIH + PC-CheXpert + MIMIC-CXR + Google + OpenI ensemble)"
)
CXR_TXRV_WEIGHTS = "densenet121-res224-all"


def _load_cxr_txrv():
    import torch
    import torchxrayvision as xrv

    model = xrv.models.DenseNet(weights=CXR_TXRV_WEIGHTS)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device).eval()
    return model, device


def _cxr_txrv_probs(image: Image.Image) -> dict[str, float]:
    """Run TorchXRayVision with its documented preprocessing pipeline.

    Grayscale -> normalize(255) (maps 0..255 to -1024..1024) -> centre crop
    -> resize 224 -> (1, 1, 224, 224) tensor."""
    import torch
    import torchvision.transforms as T
    import torchxrayvision as xrv

    model, device = _get("cxr_txrv", _load_cxr_txrv)
    g = np.asarray(image.convert("L"), dtype=np.float32)
    g = xrv.datasets.normalize(g, 255)
    # torchxrayvision 1.5.x transforms expect a (C, H, W) array and the
    # resizer already returns (1, size, size).
    g = g[None, :, :]
    transform = T.Compose(
        [
            xrv.datasets.XRayCenterCrop(),
            # torchxrayvision >=1.2 exposes the resize engine via `engine=`.
            xrv.datasets.XRayResizer(224, engine="cv2"),
        ]
    )
    x = transform(g)
    with torch.no_grad():
        out = model(
            torch.from_numpy(x).unsqueeze(0).to(device)
        )
    return {
        p: float(v)
        for p, v in zip(model.pathologies, out[0].detach().cpu().numpy())
    }


def predict_cxr_txrv(image: Image.Image, threshold: float = 0.5) -> dict:
    """Second-opinion CXR model: TorchXRayVision multi-dataset ensemble."""
    if not (0.0 < float(threshold) <= 1.0):
        raise ValueError("threshold must be > 0 and <= 1")
    threshold = float(threshold)

    probs = _cxr_txrv_probs(image)

    findings = []
    for label, prob in sorted(probs.items(), key=lambda kv: kv[1], reverse=True):
        if prob >= threshold:
            findings.append(
                {
                    "name": PRETTY_CXR.get(label, label),
                    "probability": round(prob, 4),
                    "serious": label in SERIOUS_CXR,
                    "source": "torchxrayvision_densenet121_all",
                }
            )
    findings.sort(key=lambda f: (not f["serious"], -f["probability"]))

    if findings:
        status = "abnormal"
        names = ", ".join(f["name"] for f in findings)
        summary = (
            f"TorchXRayVision finding(s) above threshold: {names}. "
            "Needs clinical review."
        )
    elif max(probs.values(), default=0.0) >= threshold - 0.2:
        status = "uncertain"
        summary = (
            "No confident TorchXRayVision finding, but a score is borderline. "
            "Needs review."
        )
    else:
        status = "no_finding"
        summary = (
            "No abnormality detected above threshold by TorchXRayVision. "
            "This does not rule out disease; clinical correlation is required."
        )

    return _result(
        "chest_xray",
        status,
        findings,
        summary,
        model=CXR_TXRV_MODEL_NAME,
        probabilities={
            PRETTY_CXR.get(k, k): round(v, 4)
            for k, v in _top(probs, 10).items()
        },
        thresholds={"finding": threshold},
        note=(
            "TorchXRayVision is trained on ~1M chest X-rays across five public "
            "datasets. Probabilities are uncalibrated; use the calibrated "
            "DenseNet121 endpoint as the primary opinion and this as a "
            "second opinion. Not a diagnosis."
        ),
    )


def compare_cxr_models(image: Image.Image) -> dict:
    """Side-by-side comparison of the two CXR models on shared labels.

    Runs the calibrated ChestX-ray14 DenseNet121 (ONNX + Platt) and the
    TorchXRayVision densenet121-res224-all ensemble on the same image and
    reports per-label probabilities, deltas and disagreements."""
    sess, labels, a, b = _get("cxr_densenet", _load_cxr_densenet)
    dense = _cxr_densenet_probs(image, sess, labels, a, b)
    txrv = _cxr_txrv_probs(image)

    shared = [l for l in labels if l in txrv]
    per_label = {
        l: {
            "calibrated_densenet121": round(float(dense[l]), 4),
            "torchxrayvision": round(float(txrv[l]), 4),
            "delta_txrv_minus_calibrated": round(float(txrv[l]) - float(dense[l]), 4),
        }
        for l in shared
    }

    disagreements = []
    for l in shared:
        a1, a2 = dense[l] >= 0.5, txrv[l] >= 0.5
        if a1 != a2:
            disagreements.append(
                {
                    "label": l,
                    "calibrated": a1,
                    "torchxrayvision": a2,
                    "probabilities": per_label[l],
                }
            )
    mean_abs_delta = (
        float(np.mean([abs(v["delta_txrv_minus_calibrated"]) for v in per_label.values()]))
        if per_label
        else 0.0
    )

    return _result(
        "chest_xray",
        "comparison",
        [],
        (
            f"Compared {len(shared)} shared labels. Mean absolute "
            f"difference {mean_abs_delta:.3f}; {len(disagreements)} label(s) "
            "disagree at the 0.5 threshold."
        ),
        model=f"{CXR_MODEL_NAME} vs {CXR_TXRV_MODEL_NAME}",
        per_label=per_label,
        disagreements=disagreements,
        mean_abs_delta=round(mean_abs_delta, 4),
        note=(
            "The calibrated DenseNet121 is the primary model (its outputs are "
            "Platt-calibrated). TorchXRayVision was trained on ~1M images "
            "across five datasets, which can make it more sensitive but less "
            "precise. Agreement between them increases confidence; "
            "disagreement means review."
        ),
    )


# --------------------------------------------------------------------------- #
# Brain MRI: MONAI Model Zoo brats_mri_segmentation (SegResNet, 3D)
# --------------------------------------------------------------------------- #
BRAINS_SEG_BUNDLE_DIR = CANDIDATES_DIR / "brats_mri_segmentation"
BRAIN_SEG_MODEL_NAME = "MONAI Model Zoo brats_mri_segmentation (SegResNet, ET/TC/WT)"
BRAIN_SEG_CHANNELS = ("ET", "TC", "WT")  # Enhancing Tumour, Tumour Core, Whole Tumour


def _load_brain_segment():
    import torch
    from monai.bundle import ConfigParser

    cfg = BRAINS_SEG_BUNDLE_DIR / "configs" / "inference.json"
    weights = BRAINS_SEG_BUNDLE_DIR / "models" / "model.pt"
    if not weights.exists():
        raise FileNotFoundError(
            f"Missing BraTS bundle weights: {weights}. Download them with: "
            "python -c \"from monai.bundle import download; "
            f"download(name='brats_mri_segmentation', bundle_dir=r'{CANDIDATES_DIR}')\""
        )
    if not cfg.exists():
        raise FileNotFoundError(f"Missing BraTS bundle config: {cfg}")
    parser = ConfigParser()
    parser.read_config(str(cfg))
    net = parser.get_parsed_content("network_def")
    state = torch.load(str(weights), map_location="cpu")
    net.load_state_dict(state)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    net.to(device).eval()
    return net, device


def _overlay_png_b64(overlay_rgb: np.ndarray) -> str:
    import base64
    import io

    img = Image.fromarray((np.clip(overlay_rgb, 0.0, 1.0) * 255).astype(np.uint8))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def predict_brain_segment(image: Image.Image, threshold: float = 0.5) -> dict:
    """Segment tumour sub-regions on a single MRI slice with the MONAI
    BraTS SegResNet bundle.

    A 2D upload is adapted to the 3D model by repeating the grayscale slice
    across the four BraTS input channels (T1, T1ce, T2, FLAIR) and using a
    single-slice depth. Overlays are returned as a base64 PNG."""
    import torch

    if not (0.0 < float(threshold) <= 1.0):
        raise ValueError("threshold must be > 0 and <= 1")
    threshold = float(threshold)

    net, device = _get("brain_segment", _load_brain_segment)

    g = image.convert("L").resize((128, 128), Image.Resampling.BILINEAR)
    arr = np.asarray(g, dtype=np.float32) / 255.0
    vol = np.stack([arr] * 4)[None]  # (1, 4, 128, 128) -> repeat as modalities
    x = torch.from_numpy(vol)[..., None]  # (1, 4, 128, 128, 1)

    with torch.no_grad():
        logits = net(x.to(device))
    probs = torch.sigmoid(logits)[0].detach().cpu().numpy()  # (3, 128, 128, 1)

    masks = {}
    pct = {}
    for i, name in enumerate(BRAIN_SEG_CHANNELS):
        m = probs[i][..., 0] >= threshold
        masks[name] = m
        pct[name] = round(float(m.sum()) / (128.0 * 128.0) * 100.0, 3)

    base = np.stack([arr] * 3, axis=-1)
    overlay = base.copy()
    overlay[masks["WT"]] = [1.0, 0.25, 0.25]  # whole tumour: red
    overlay[masks["TC"]] = [0.25, 0.9, 0.25]  # tumour core: green
    overlay[masks["ET"]] = [1.0, 0.9, 0.1]    # enhancing: yellow

    max_pct = max(pct.values())
    if max_pct >= 2.0:
        status = "abnormal"
        summary = (
            "Segmentation outlines a region consistent with tumour tissue on "
            "this slice. Needs clinical review."
        )
    elif max_pct >= 0.5:
        status = "uncertain"
        summary = (
            "A small possible tumour region was segmented. Single-slice "
            "adaptation of a 3D model is approximate. Needs review."
        )
    else:
        status = "no_finding"
        summary = (
            "No tumour sub-regions segmented above threshold on this slice. "
            "This does not rule out disease on other slices."
        )

    return _result(
        "brain_mri",
        status,
        [
            {
                "name": name,
                "area_percent": pct[name],
                "serious": True,
                "source": "monai_brats_segresnet",
            }
            for name in BRAIN_SEG_CHANNELS
            if pct[name] > 0
        ],
        summary,
        model=BRAIN_SEG_MODEL_NAME,
        area_percent=pct,
        overlay_png_base64=_overlay_png_b64(overlay),
        thresholds={"finding": threshold},
        note=(
            "This 3D BraTS model was trained on multi-modal volumetric MRI "
            "(T1, T1ce, T2, FLAIR). A single 2D slice is replicated across "
            "the four channels, so results are indicative only and much "
            "weaker than a full volume study. Not a diagnosis."
        ),
    )


# --------------------------------------------------------------------------- #
# Lab report: PaddleOCR fast path + deterministic row parsing
# --------------------------------------------------------------------------- #
LAB_OCR_MODEL_NAME = "PaddleOCR PP-OCR (fast OCR + rule-based row parsing)"

# One parsed line: "<marker> <value> <unit?> <reference-range?>"
_LAB_ROW_RE = re.compile(
    r"(?P<marker>[A-Za-z][A-Za-z0-9 ()/\.\-\+&%,]{1,48}?)"
    r"[\s:]+"
    r"(?P<value>[-+]?\d[\d,]*(?:\.\d+)?)"
    r"\s*(?P<unit>[A-Za-z\u00b5\u03bc\u00b0%/^\d\.\-\s]{0,15}?)"
    r"\s*(?P<ref>"
    r"[-+]?\d[\d,]*(?:\.\d+)?\s*(?:-|\u2013|\u2014|to|TO)\s*[-+]?\d[\d,]*(?:\.\d+)?"
    r"|[<>≤≥]=?\s*[-+]?\d[\d,]*(?:\.\d+)?"
    r")"
)


def _load_lab_ocr():
    from paddleocr import PaddleOCR

    return PaddleOCR(
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        use_textline_orientation=False,
        lang="en",
        # PaddlePaddle 3.x oneDNN/PIR path crashes on Windows
        # (NotImplementedError: ConvertPirAttribute2RuntimeAttribute) — disable it.
        enable_mkldnn=False,
    )


def _ocr_lines(image: Image.Image) -> list[str]:
    """Run OCR and group detected text boxes into visual lines."""
    import time

    t0 = time.time()
    ocr = _get("lab_ocr", _load_lab_ocr)
    arr = np.asarray(image.convert("RGB"))
    results = ocr.predict(arr)
    print(f"DEBUG: OCR predict took {time.time() - t0:.2f}s")

    boxes = []
    for res in results:
        texts = res.get("rec_texts") or []
        polys = res.get("rec_polys") or res.get("rec_boxes") or []
        for i, text in enumerate(texts):
            poly = None
            if i < len(polys):
                poly = np.asarray(polys[i], dtype=np.float32)
            if poly is None or poly.size == 0:
                boxes.append({"text": str(text), "yc": 0.0, "xc": 0.0, "h": 0.0})
                continue
            poly = poly.reshape(-1, 2)
            yc = float(poly[:, 1].mean())
            xc = float(poly[:, 0].mean())
            h = float(poly[:, 1].max() - poly[:, 1].min())
            boxes.append({"text": str(text), "yc": yc, "xc": xc, "h": h})

    if not boxes:
        return []
    boxes.sort(key=lambda b: b["yc"])
    avg_h = float(np.mean([b["h"] for b in boxes])) or 16.0
    lines: list[list[dict]] = []
    for b in boxes:
        if lines and abs(b["yc"] - lines[-1][0]["yc"]) <= max(avg_h, b["h"]) * 0.8:
            lines[-1].append(b)
        else:
            lines.append([b])
    out = []
    for line in lines:
        line.sort(key=lambda b: b["xc"])
        out.append(" ".join(b["text"] for b in line))
    return out


def predict_lab_ocr(image: Image.Image) -> dict:
    """Fast lab-report reading: OCR the image, parse table rows with rules,
    then compare values against the printed reference ranges (same logic as
    the VLM path). Returns fewer than 2 tests when the report is not a clean
    table, so callers can fall back to the VLM extraction."""
    lines = _ocr_lines(image)

    tests = []
    for line in lines:
        m = _LAB_ROW_RE.search(line)
        if not m:
            continue
        value = m.group("value").replace(",", "")
        unit = (m.group("unit") or "").strip()
        ref = (m.group("ref") or "").replace(",", "").strip()
        status = _range_status(value, ref)
        marker = m.group("marker").strip().rstrip(":").strip()
        if len(marker) < 2:
            continue
        tests.append(
            {
                "marker": marker,
                "value": value,
                "unit": unit,
                "reference_range": ref,
                "status": status,
            }
        )

    abnormal = [t for t in tests if t["status"] in ("low", "high")]
    unknown = [t for t in tests if t["status"] == "unknown"]
    if not tests:
        status = "uncertain"
        summary = (
            "OCR did not find recognisable test rows. Falling back to the "
            "VLM extractor may help."
        )
    elif abnormal:
        status = "abnormal"
        names = ", ".join(
            f"{t['marker']} {t['value']} {t['status']}" for t in abnormal[:6]
        )
        summary = (
            f"Values outside the printed reference range: {names}. "
            "Needs clinical review."
        )
    elif unknown:
        status = "uncertain"
        summary = "Some values or ranges could not be parsed reliably."
    else:
        status = "no_finding"
        summary = "All extracted values were within the printed reference ranges."

    return _result(
        "lab_report",
        status,
        [
            {
                "name": t["marker"],
                "value": t["value"],
                "unit": t["unit"],
                "status": t["status"],
            }
            for t in abnormal
        ],
        summary,
        model=LAB_OCR_MODEL_NAME,
        tests=tests,
        ocr_lines=lines[:40],
        note=(
            "Fast OCR path: rows are parsed with deterministic rules and "
            "compared against the reference range printed on the report only. "
            "Not a diagnosis; critical limits differ by lab, age and sex."
        ),
    )
