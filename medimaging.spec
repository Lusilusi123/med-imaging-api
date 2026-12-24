# -*- mode: python ; coding: utf-8 -*-

import os
from pathlib import Path

block_cipher = None

ROOT = Path(os.getcwd()).resolve()
MODELS_DIR = ROOT / "models"

# Collect model files and data files
datas = []

# Add models directory recursively, but skip large model dirs that exceed
# PyInstaller's 4GB PKG archive limit. Those models are expected to live
# alongside the .exe at runtime instead.
_LARGE_MODEL_DIRS = {
    "lab_qwen3_vl_4b",   # several GB - Qwen3-VL fallback
    "blood",             # ~2.6GB - MiniCPM-V 4.6
    "brain_tumor",       # large - legacy ensemble .pth checkpoints
}

if MODELS_DIR.exists():
    for model_file in MODELS_DIR.rglob("*"):
        if not model_file.is_file():
            continue
        # Skip files inside excluded large model directories
        try:
            rel_parts = model_file.relative_to(MODELS_DIR).parts
        except ValueError:
            continue
        if rel_parts and rel_parts[0] in _LARGE_MODEL_DIRS:
            continue
        # Skip .cache directories
        if ".cache" in model_file.parts:
            continue
        rel = model_file.relative_to(ROOT)
        # PyInstaller treats the destination as a DIRECTORY; giving it a path
        # that includes the filename nests every file inside itself, which
        # breaks model lookups at runtime (HTTP 503). Use the parent dir.
        dest = str(rel.parent) if rel.parent != Path(".") else "."
        datas.append((str(model_file), dest))

# Add the web GUI (served by the API at /ui and /)
web_dir = ROOT / "web"
if web_dir.exists():
    for web_file in web_dir.rglob("*"):
        if web_file.is_file():
            datas.append((str(web_file), "web"))

# Add extraction prompt if it exists
prompt_file = ROOT / "extraction_prompt.txt"
if prompt_file.exists():
    datas.append((str(prompt_file), "."))

# Add models_candidates directory (CXR ONNX, SigLIP2, etc.)
models_candidates_dir = ROOT / "models_candidates"
if models_candidates_dir.exists():
    for model_file in models_candidates_dir.rglob("*"):
        if model_file.is_file():
            rel = model_file.relative_to(ROOT)
            dest = str(rel.parent) if rel.parent != Path(".") else "."
            datas.append((str(model_file), dest))

# Add samples directory
samples_dir = ROOT / "samples"
if samples_dir.exists():
    for sample_file in samples_dir.rglob("*"):
        if sample_file.is_file():
            rel = sample_file.relative_to(ROOT)
            dest = str(rel.parent) if rel.parent != Path(".") else "."
            datas.append((str(sample_file), dest))

# PaddleOCR ships dictionaries/configs as package data; collect them
try:
    from PyInstaller.utils.hooks import collect_data_files
    datas += collect_data_files("paddleocr")
except Exception:
    pass

# kernels ships python_depends.json as package data; without it the frozen
# exe raises FileNotFoundError("Cannot load dependency data, is `kernels`
# correctly installed?") at import time (observed as HTTP 503 on /v1/analyze).
try:
    from PyInstaller.utils.hooks import collect_data_files
    datas += collect_data_files("kernels")
except Exception:
    pass

# transformers uses a lazy _LazyModule loader, so PyInstaller's static
# analysis misses submodules reached only via __getattr__ (observed in the
# frozen exe: cannot import AutoModelForImageTextToText). Collect them all.
try:
    from PyInstaller.utils.hooks import collect_submodules
    TRANSFORMERS_SUBMODULES = collect_submodules("transformers")
except Exception:
    TRANSFORMERS_SUBMODULES = []

a = Analysis(
    ["server.py"],
    pathex=[str(ROOT)],
    binaries=[],
    datas=datas,
    hiddenimports=[
        "fastapi",
        "uvicorn",
        "starlette",
        "torch",
        "torchvision",
        "torchxrayvision",
        "transformers",
        "kernels",
        "timm",
        "albumentations",
        "cv2",
        "PIL",
        "numpy",
        "safetensors",
        "huggingface_hub",
        "accelerate",
        "pymupdf",
        "httpx",
        "onnxruntime",
        "monai",
        "paddleocr",
        "paddle",
        "paddle.utils",
        "paddle.inference",
        "paddle.base",
        "paddle.base.core",
        "skimage",
        "scipy",
        "pandas",
    ] + TRANSFORMERS_SUBMODULES,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,  # onedir: keep binaries OUT of the exe (COLLECT puts them in _internal)
    name="MedImagingAPI",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=True,
    upx_exclude=[],
    name="MedImagingAPI",
)
