"""Quick end-to-end test against the running exe server (http://127.0.0.1:8000).

Usage: .venv\\Scripts\\python.exe test_exe_endpoints.py
"""
import json
import sys
import time
import urllib.request

BASE = "http://127.0.0.1:8000"


def post(path, file_path, extra_fields=None):
    boundary = "----TestBoundary123"
    fields = extra_fields or {}
    body = b""
    for k, v in fields.items():
        body += f"--{boundary}\r\nContent-Disposition: form-data; name=\"{k}\"\r\n\r\n{v}\r\n".encode()
    with open(file_path, "rb") as f:
        data = f.read()
    body += (
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; "
        f"filename=\"{file_path.replace(chr(92), '/')}\"\r\n"
        f"Content-Type: application/octet-stream\r\n\r\n"
    ).encode() + data + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    req = urllib.request.Request(
        BASE + path,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=300) as r:
        res = json.loads(r.read().decode())
    return res, time.time() - t0


def show(label, res, secs):
    tests = res.get("tests")
    seg = res.get("area_percent")
    findings = res.get("findings")
    print(f"\n== {label}  ({secs:.1f}s)  status={res.get('status')} model={res.get('model', '')}")
    if findings:
        print("   findings:", [(f.get("name") or f.get("label"), round(f.get("probability", 0), 3)) for f in findings[:3]])
    if tests is not None:
        print("   tests parsed:", len(tests))
    if seg is not None:
        print("   segmentation areas:", seg)
    if res.get("routing"):
        print("   routing:", res["routing"].get("detected"), res["routing"].get("confidence"))
    if res.get("second_opinion_txrv"):
        so = res["second_opinion_txrv"]
        print("   txrv second opinion:", so.get("status") if isinstance(so, dict) and "status" in so else so)


S = r"C:\Users\rayane kh\Desktop\med-imaging-api\samples"

with urllib.request.urlopen(BASE + "/health", timeout=30) as r:
    print("HEALTH:", r.read().decode()[:300])

res, t = post("/v1/analyze", S + r"\blood_report_synthetic.png")
show("analyze (lab PNG)", res, t)

res, t = post("/v1/analyze", S + r"\cxr_0_NORMAL.jpg")
show("analyze (CXR jpg)", res, t)

res, t = post("/v1/lab-report/ocr", S + r"\blood_report_synthetic.png")
show("lab-report/ocr (PNG)", res, t)

print("\nALL EXE TESTS DONE")
