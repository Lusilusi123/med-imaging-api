"""Standalone tester for candidate pretrained models.

This file is intentionally NOT imported by server.py and does not modify the
running MedImaging API. It is research/education only and never a diagnosis.

Examples:
  python candidate_tester.py cxr samples/cxr_pneu_2000.jpg
  python candidate_tester.py brain samples/mri_0_glioma.jpg
  python candidate_tester.py lab samples/blood_report_synthetic.png

Run it with the temp venv used for the downloads:
  & "C:\\Users\\rayane kh\\AppData\\Local\\Temp\\opencode\\medmodels\\.venv\\Scripts\\python.exe" candidate_tester.py cxr samples/cxr_pneu_2000.jpg
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
CXR_DIR = ROOT / "models_candidates" / "cxr_densenet121_calibrated"
PNEU_DIR = ROOT / "models_candidates" / "cxr_pneumonia_vit"
BRAIN_DIR = ROOT / "models_candidates" / "brain_tumor_siglip2"
LAB_DIR = ROOT / "models" / "lab_qwen3_vl_4b"

DISCLAIMER = (
    "Research and education only. Not a medical diagnosis and not a substitute "
    "for review by a qualified clinician."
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
}
PRETTY_CXR = {
    "Pleural_Thickening": "Pleural thickening",
    "No Finding": "No finding",
}


def _top(items: dict[str, float], n: int = 8) -> dict[str, float]:
    return {
        k: round(float(v), 4)
        for k, v in sorted(items.items(), key=lambda kv: kv[1], reverse=True)[:n]
    }


def _result(modality: str, status: str, findings: list[dict], summary: str, **extra) -> dict:
    return {
        "modality": modality,
        "status": status,
        "findings": findings,
        "summary": summary,
        "disclaimer": DISCLAIMER,
        **extra,
    }


# ---------------------------------------------------------------------------
# Chest X-ray
# ---------------------------------------------------------------------------
def _load_cxr():
    import onnxruntime as ort

    onnx_path = CXR_DIR / "chest_xray_densenet121.onnx"
    if not onnx_path.exists():
        raise FileNotFoundError(f"Missing CXR model: {onnx_path}")
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    platt = json.loads((CXR_DIR / "platt_params.json").read_text(encoding="utf-8"))["labels"]
    labels = [c["label"] for c in platt]
    a = np.array([c["a"] for c in platt], dtype=np.float32)
    b = np.array([c["b"] for c in platt], dtype=np.float32)
    return sess, labels, a, b


def _cxr_densenet_probs(image: Image.Image, sess, labels, a, b) -> dict[str, float]:
    g = np.asarray(image.convert("L").resize((224, 224), Image.Resampling.BILINEAR), dtype=np.float32) / 255.0
    # Model card: grayscale repeated on 3 channels, scaled to 0..1, ImageNet norm.
    x = (np.stack([g, g, g]) - np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]) / np.array(
        [0.229, 0.224, 0.225], dtype=np.float32
    )[:, None, None]
    raw = sess.run(["probs"], {"image": x[None].astype(np.float32)})[0][0]
    raw = np.clip(raw, 1e-6, 1 - 1e-6)
    z = np.log(raw / (1 - raw))
    cal = 1.0 / (1.0 + np.exp(-(a * z + b)))
    return {label: float(p) for label, p in zip(labels, cal)}


def _load_pneumonia_models():
    """Load the new ViT and, if cached, the app's existing ViT as second opinion."""
    from transformers import AutoImageProcessor, AutoModelForImageClassification

    models = []
    if PNEU_DIR.exists():
        proc = AutoImageProcessor.from_pretrained(str(PNEU_DIR))
        model = AutoModelForImageClassification.from_pretrained(str(PNEU_DIR))
        model.eval()
        models.append(("vit_finetuned_pneumonia", proc, model))
    else:
        raise FileNotFoundError(f"Missing pneumonia model: {PNEU_DIR}")

    # Optional second opinion. It is already in the HF cache from the app.
    try:
        proc = AutoImageProcessor.from_pretrained("lxyuan/vit-xray-pneumonia-classification", local_files_only=True)
        model = AutoModelForImageClassification.from_pretrained(
            "lxyuan/vit-xray-pneumonia-classification", local_files_only=True
        )
        model.eval()
        models.append(("vit_xray_pneumonia", proc, model))
    except Exception:
        pass
    return models


def _pneumonia_prob(image: Image.Image, models) -> tuple[float, dict[str, float]]:
    import torch

    out = {}
    for name, proc, model in models:
        rgb = image.convert("RGB")
        inputs = proc(images=rgb, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        probs = torch.softmax(logits, dim=1)[0].tolist()
        labels = model.config.id2label
        pneumonia_idx = next((i for i, lab in labels.items() if "PNEUMONIA" in str(lab).upper()), 1)
        out[name] = float(probs[pneumonia_idx])
    # If both are present, take the max so a confident pneumonia specialist is not
    # overruled by the other model. This is a research heuristic, not a diagnosis.
    return (max(out.values()) if out else 0.0), out


def predict_cxr(path: Path, threshold: float = 0.5, uncertain_threshold: float = 0.3) -> dict:
    sess, labels, a, b = _load_cxr()
    image = Image.open(path)
    dense = _cxr_densenet_probs(image, sess, labels, a, b)
    pneu_prob, pneu_models = _pneumonia_prob(image, _load_pneumonia_models())
    calibrated_pneu = float(dense.get("Pneumonia", 0.0))
    specialist_high = pneu_prob >= threshold
    specialist_unconfirmed = specialist_high and calibrated_pneu < threshold

    # Only calibrated DenseNet findings can cross the finding threshold.
    # Binary pneumonia ViTs are an uncalibrated secondary signal.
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
        summary = f"Finding(s) above threshold from the calibrated model: {names}. Needs clinical review."
    elif specialist_unconfirmed:
        status = "uncertain"
        summary = (
            "Conflicting model signals: the uncalibrated pneumonia specialist ViTs "
            f"scored {pneu_prob:.1%}, but the calibrated 14-finding DenseNet did not "
            "confirm Pneumonia (or any finding) above threshold. Needs clinical review; "
            "do not treat the specialist score as a diagnosis."
        )
    elif dense_max >= uncertain_threshold or pneu_prob >= uncertain_threshold:
        status = "uncertain"
        summary = "No confident finding above threshold, but a score is borderline. Needs review."
    else:
        status = "no_finding"
        summary = "No abnormality detected above threshold."

    return _result(
        "chest_xray",
        status,
        findings,
        summary,
        pneumonia_probability=round(pneu_prob, 4),
        calibrated_pneumonia_probability=round(calibrated_pneu, 4),
        pneumonia_models={k: round(v, 4) for k, v in pneu_models.items()},
        specialist_signal={
            "name": "Pneumonia",
            "probability": round(pneu_prob, 4),
            "uncalibrated": True,
            "above_threshold": bool(specialist_high),
            "confirmed_by_calibrated_model": bool(calibrated_pneu >= threshold),
            "conflict": bool(specialist_unconfirmed),
        },
        calibrated_findings_top={PRETTY_CXR.get(k, k): round(v, 4) for k, v in _top(dense, 8).items()},
        thresholds={"finding": threshold, "uncertain": uncertain_threshold},
    )


# ---------------------------------------------------------------------------
# Brain MRI
# ---------------------------------------------------------------------------
def predict_brain(path: Path, threshold: float = 0.5, no_tumor_threshold: float = 0.8) -> dict:
    import torch
    from transformers import AutoImageProcessor, SiglipForImageClassification

    if not (BRAIN_DIR / "model.safetensors").exists():
        raise FileNotFoundError(f"Missing brain model: {BRAIN_DIR}")
    proc = AutoImageProcessor.from_pretrained(str(BRAIN_DIR))
    model = SiglipForImageClassification.from_pretrained(str(BRAIN_DIR))
    model.eval()

    image = Image.open(path).convert("RGB")
    inputs = proc(images=image, return_tensors="pt")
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
            summary = "No tumor detected by this model above the confidence threshold."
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
        probabilities={k: round(v, 4) for k, v in sorted(scores.items(), key=lambda kv: kv[1], reverse=True)},
        thresholds={"finding": threshold, "no_tumor": no_tumor_threshold},
        note="This model only distinguishes 4 categories (No Tumor/Glioma/Meningioma/Pituitary); it cannot rule out other diseases or a small tumor.",
    )


# ---------------------------------------------------------------------------
# Lab report: document VLM extraction + deterministic range checking
# ---------------------------------------------------------------------------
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
    # e.g. 70-100, 70 - 100, 3.5â€“5.0
    m = re.match(r"^\s*([-+]?\d+(?:\.\d+)?)\s*(?:-|â€“|â€”|to)\s*([-+]?\d+(?:\.\d+)?)\s*$", ref, flags=re.IGNORECASE)
    if m:
        lo, hi = sorted([float(m.group(1)), float(m.group(2))])
        if v < lo:
            return "low"
        if v > hi:
            return "high"
        return "normal"
    m = re.match(r"^\s*(?:<|â‰¤|<=)\s*([-+]?\d+(?:\.\d+)?)", ref)
    if m:
        return "normal" if v <= float(m.group(1)) else "high"
    m = re.match(r"^\s*(?:>|â‰¥|>=)\s*([-+]?\d+(?:\.\d+)?)", ref)
    if m:
        return "normal" if v >= float(m.group(1)) else "low"
    return "unknown"


def predict_lab(path: Path, max_new_tokens: int = 1024) -> dict:
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    if not (LAB_DIR / "model.safetensors.index.json").exists():
        raise FileNotFoundError(f"Missing lab model: {LAB_DIR}")

    processor = AutoProcessor.from_pretrained(str(LAB_DIR))
    model = AutoModelForImageTextToText.from_pretrained(
        str(LAB_DIR), dtype=torch.bfloat16, device_map="cpu"
    )
    model.eval()

    image = Image.open(path).convert("RGB")
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image", "image": image},
                {"type": "text", "text": LAB_PROMPT},
            ],
        }
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt"
    )
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    input_len = inputs["input_ids"].shape[1]
    text = processor.batch_decode(out[:, input_len:], skip_special_tokens=True)[0]

    try:
        parsed = _extract_json(text)
    except Exception:
        return _result(
            "lab_report",
            "uncertain",
            [],
            "Could not reliably parse the lab report. Needs manual review.",
            raw_model_output=text[:1000],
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
        names = ", ".join(f"{t['marker']} {t['value']} {t['status']}" for t in abnormal[:6])
        summary = f"Values outside the printed reference range: {names}. Needs clinical review."
    elif unknown:
        status = "uncertain"
        summary = "Some values or ranges could not be parsed reliably. Needs manual review."
    else:
        status = "no_finding"
        summary = "All extracted values were within the printed reference ranges."

    # NOTE: "critical" is intentionally not inferred from a generic cutoff.
    # Critical limits differ by lab, age, sex, and test; local rules are required.
    return _result(
        "lab_report",
        status,
        [{"name": t["marker"], "value": t["value"], "unit": t["unit"], "status": t["status"]} for t in abnormal],
        summary,
        tests=tests,
        notes=str(parsed.get("notes", ""))[:500],
        raw_model_output=text[:1000],
        note="Comparison is against the reference range printed on the report only. No critical-value logic is applied.",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Standalone candidate model tester (research only)")
    sub = parser.add_subparsers(dest="modality", required=True)

    p = sub.add_parser("cxr", help="Chest X-ray image")
    p.add_argument("image", type=Path)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--uncertain-threshold", type=float, default=0.3)

    p = sub.add_parser("brain", help="Brain MRI image")
    p.add_argument("image", type=Path)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--no-tumor-threshold", type=float, default=0.8)

    p = sub.add_parser("lab", help="Lab report image")
    p.add_argument("image", type=Path)
    p.add_argument("--max-new-tokens", type=int, default=1024)

    args = parser.parse_args()
    if not args.image.exists():
        print(json.dumps({"error": f"File not found: {args.image}"}, indent=2))
        return 2

    if args.modality == "cxr":
        result = predict_cxr(args.image, args.threshold, args.uncertain_threshold)
    elif args.modality == "brain":
        result = predict_brain(args.image, args.threshold, args.no_tumor_threshold)
    else:
        result = predict_lab(args.image, args.max_new_tokens)

    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())

