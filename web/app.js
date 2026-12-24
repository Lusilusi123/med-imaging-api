/* MedImaging picture-analysis UI (vanilla JS, no external dependencies). */
(function () {
  "use strict";

  const $ = (id) => document.getElementById(id);

  const DEFAULT_DISCLAIMER =
    "Research and education only. Not a medical diagnosis and not a substitute for review by a qualified clinician.";

  const ALLOWED_EXT = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff", "pdf"];
  const MAX_BYTES = 30 * 1024 * 1024;

  const MODALITY_LABEL = {
    chest_xray: "Chest X-ray",
    brain_mri: "Brain MRI",
    lab_report: "Lab report",
    other: "Unrecognized image",
    unknown: "Unknown / unsupported",
  };

  const HINTS = {
    auto:
      "Auto-detect asks a local vision model which type of picture it is first — slower (roughly 15–60 s extra on CPU). Choose the type yourself for a faster result.",
    chest_xray:
      "Calibrated DenseNet-121 (14 findings) drives the result. A multi-dataset TorchXRayVision DenseNet-121 (18 pathologies, ppv80 thresholds) is a second opinion that can confirm or flag a conflict, and binary pneumonia ViTs are an uncalibrated secondary signal — neither creates a standalone finding.",
    brain_mri:
      "SigLIP2 4-class classifier: No Tumor / Glioma / Meningioma / Pituitary. In Analyze, the existing 3-model ConvNeXt/ViT/EfficientNetV2 ensemble is added as a second pretrained opinion; confident disagreement is reported as uncertain.",
    lab_report:
      "Local Qwen3-VL reads each test, then values are compared only with the reference range printed on the report. The existing MiniCPM-V 4.6 lab model is also available via /v1/blood-test. On CPU this can take about 4–5 minutes per picture (PDF: first page only).",
  };

  const STATUS_META = {
    abnormal: {
      cls: "alert",
      title: "FINDING ABOVE THRESHOLD",
      icon:
        '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M10.3 3.9 2.4 17.5A1.8 1.8 0 0 0 4 20h16a1.8 1.8 0 0 0 1.6-2.5L13.7 3.9a2 2 0 0 0-3.4 0z"/><path d="M12 9v4"/><path d="M12 17h.01"/></svg>',
    },
    no_finding: {
      cls: "ok",
      title: "NO FINDING ABOVE THRESHOLD",
      icon:
        '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="m8.5 12.4 2.4 2.4 4.6-5.1"/></svg>',
    },
    uncertain: {
      cls: "warn",
      title: "UNCERTAIN — NEEDS REVIEW",
      icon:
        '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M9.4 9.2a2.7 2.7 0 1 1 3.9 2.4c-.8.4-1.3 1-1.3 1.9"/><path d="M12 17h.01"/></svg>',
    },
    unsupported: {
      cls: "neutral",
      title: "UNSUPPORTED IMAGE — NOT ANALYZED",
      icon:
        '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="m5.7 5.7 12.6 12.6"/></svg>',
    },
  };

  const STATUS_CAVEAT = {
    no_finding:
      "This does not mean there is nothing wrong. It means the model did not detect a modeled finding above the configured threshold — it does not rule out disease.",
    uncertain:
      "The model could not reach a confident answer (borderline or conflicting signals). A qualified clinician should review the original image.",
    unsupported:
      "The picture was not analyzed because it did not match a supported type: chest X-ray, brain MRI, or lab report.",
    abnormal:
      "This is a model output, not a diagnosis. A qualified clinician should review the original image and clinical context.",
  };

  const SAMPLE_PLAN = [
    {
      modality: "chest_xray",
      label: "Chest X-ray",
      picks: [
        ["cxr_0_NORMAL.jpg", "Normal chest X-ray"],
        ["cxr_pneu_2000.jpg", "Pneumonia chest X-ray"],
      ],
    },
    {
      modality: "brain_mri",
      label: "Brain MRI",
      picks: [
        ["mri_0_glioma.jpg", "Glioma MRI"],
        ["mri_1_notumor.jpg", "No-tumor MRI"],
      ],
    },
    {
      modality: "lab_report",
      label: "Lab report",
      picks: [["blood_report_synthetic.png", "Synthetic lab report"]],
    },
  ];

  const state = {
    file: null,
    modality: "auto",
    busy: false,
    isPdf: false,
    previewUrl: null,
    abort: null,
    timer: null,
    startedAt: 0,
  };

  // ───────────────────────── helpers ─────────────────────────
  function esc(value) {
    return String(value === null || value === undefined ? "" : value)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function pct(value) {
    const n = Number(value);
    if (!Number.isFinite(n)) return "—";
    return (n * 100).toFixed(1) + "%";
  }

  function fmtBytes(bytes) {
    if (!Number.isFinite(bytes)) return "";
    if (bytes < 1024) return bytes + " B";
    if (bytes < 1024 * 1024) return (bytes / 1024).toFixed(1) + " KB";
    return (bytes / (1024 * 1024)).toFixed(2) + " MB";
  }

  function fmtElapsed(sec) {
    if (!Number.isFinite(sec)) return "";
    if (sec < 10) return Math.max(0, sec).toFixed(1) + "s";
    const s = Math.max(0, Math.round(sec));
    const m = Math.floor(s / 60);
    return m > 0 ? m + "m " + String(s % 60).padStart(2, "0") + "s" : s + "s";
  }

  function modLabel(m) {
    return MODALITY_LABEL[m] || String(m || "Unknown");
  }

  function sourceLabel(s) {
    const map = {
      pneumonia_binary_vit: "Binary pneumonia ViT specialists",
      densenet121_calibrated: "Calibrated DenseNet-121 (14 findings)",
      torchxrayvision_multi_dataset: "TorchXRayVision multi-dataset DenseNet-121 (second opinion)",
      siglip2_brain_tumor_mini: "SigLIP2 4-class brain classifier",
      legacy_brain_ensemble: "Legacy 3-model brain MRI ensemble (second opinion)",
    };
    return map[s] || s;
  }

  function flagClass(status) {
    if (status === "low" || status === "high") return "alert";
    if (status === "normal") return "ok";
    return "warn";
  }

  function flagLabel(status) {
    if (status === "normal") return "IN RANGE";
    if (status === "unknown") return "UNPARSED";
    return String(status || "unknown").toUpperCase();
  }

  // ───────────────────────── service status ─────────────────────────
  async function loadHealth() {
    const pill = $("serviceStatus");
    try {
      const controller = new AbortController();
      const t = setTimeout(() => controller.abort(), 4000);
      const resp = await fetch("/health", { signal: controller.signal, cache: "no-store" });
      clearTimeout(t);
      if (!resp.ok) throw new Error("bad status");
      const data = await resp.json();
      const device = (data.device || "").toUpperCase();
      pill.className = "pill pill-ok";
      pill.textContent = "Service online" + (device ? " · " + device : "");
    } catch (err) {
      pill.className = "pill pill-bad";
      pill.textContent = "Service offline";
    }
  }

  // ───────────────────────── samples ─────────────────────────
  async function loadSamples() {
    const host = $("sampleGroups");
    try {
      const resp = await fetch("/v1/samples", { cache: "no-store" });
      if (!resp.ok) throw new Error("no samples");
      const data = await resp.json();
      const available = new Set((data.samples || []).map((s) => s.name));
      const groups = [];
      SAMPLE_PLAN.forEach((plan) => {
        const picks = plan.picks.filter((p) => available.has(p[0]));
        if (picks.length) groups.push({ label: plan.label, modality: plan.modality, picks });
      });
      // Fallback: show a couple of samples per modality if the curated names changed.
      if (!groups.length && (data.samples || []).length) {
        const byMod = {};
        data.samples.forEach((s) => {
          const m = s.modality || "auto";
          if (m === "auto") return;
          (byMod[m] = byMod[m] || []).push(s.name);
        });
        Object.keys(byMod).forEach((m) => {
          groups.push({
            label: modLabel(m),
            modality: m,
            picks: byMod[m].slice(0, 2).map((n) => [n, n]),
          });
        });
      }
      host.innerHTML = "";
      groups.forEach((g) => {
        const row = document.createElement("div");
        row.className = "sample-group";
        const lab = document.createElement("span");
        lab.className = "sample-group-label";
        lab.textContent = g.label;
        row.appendChild(lab);
        g.picks.forEach(([name, label]) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "sample-chip";
          btn.textContent = label;
          btn.title = name;
          btn.addEventListener("click", () => loadSample(name, g.modality));
          row.appendChild(btn);
        });
        host.appendChild(row);
      });
      if (!groups.length) {
        document.querySelector(".samples").classList.add("hidden");
      }
    } catch (err) {
      const sec = document.querySelector(".samples");
      if (sec) sec.classList.add("hidden");
    }
  }

  async function loadSample(name, modality) {
    if (state.busy) return;
    hideMessages();
    try {
      const resp = await fetch("/v1/samples/" + encodeURIComponent(name), { cache: "no-store" });
      if (!resp.ok) throw new Error("Could not load sample " + name);
      const blob = await resp.blob();
      const type = blob.type || guessMime(name);
      const file = new File([blob], name, { type });
      selectFile(file, modality);
      // Samples are meant for a one-click demo: run the analysis immediately.
      analyze();
    } catch (err) {
      showError(err && err.message ? err.message : "Could not load the sample picture.");
    }
  }

  function guessMime(name) {
    const ext = String(name).split(".").pop().toLowerCase();
    if (ext === "pdf") return "application/pdf";
    if (ext === "png") return "image/png";
    if (ext === "webp") return "image/webp";
    if (ext === "bmp") return "image/bmp";
    if (ext === "tif" || ext === "tiff") return "image/tiff";
    return "image/jpeg";
  }

  // ───────────────────────── file selection ─────────────────────────
  function extensionOf(name) {
    const parts = String(name || "").toLowerCase().split(".");
    return parts.length > 1 ? parts.pop() : "";
  }

  function selectFile(file, presetModality) {
    if (!file) return;
    const ext = extensionOf(file.name);
    const typeOk = ALLOWED_EXT.indexOf(ext) !== -1 || (file.type && file.type.indexOf("image/") === 0);
    if (!typeOk) {
      showError("Unsupported file type (“" + file.name + "”). Choose a PNG, JPG, WEBP, BMP, TIFF, or PDF.");
      return;
    }
    if (file.size > MAX_BYTES) {
      showError("That file is " + fmtBytes(file.size) + ". The maximum upload size is 30 MB.");
      return;
    }
    if (file.size === 0) {
      showError("That file is empty. Choose a different picture.");
      return;
    }

    hideMessages();
    clearResult();
    state.file = file;
    state.isPdf = ext === "pdf" || file.type === "application/pdf";

    // Preview
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    $("dropEmpty").classList.add("hidden");
    $("previewWrap").classList.remove("hidden");
    $("fileName").textContent = file.name;
    $("fileSize").textContent = fmtBytes(file.size);
    if (state.isPdf) {
      $("previewImg").classList.add("hidden");
      $("previewImg").removeAttribute("src");
      $("pdfPreview").classList.remove("hidden");
    } else {
      $("pdfPreview").classList.add("hidden");
      $("previewImg").classList.remove("hidden");
      state.previewUrl = URL.createObjectURL(file);
      $("previewImg").src = state.previewUrl;
    }

    // Modality: PDFs are only supported for lab reports.
    if (state.isPdf) {
      setModality("lab_report");
    } else if (presetModality && MODALITY_LABEL[presetModality]) {
      setModality(presetModality);
    }

    syncButtons();
  }

  function setModality(modality) {
    state.modality = modality;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const active = btn.dataset.modality === modality;
      btn.classList.toggle("active", active);
      btn.setAttribute("aria-checked", active ? "true" : "false");
    });
    $("modalityHint").textContent = state.isPdf
      ? "PDF selected: the first page will be analyzed as a lab report. Other image types are not available for PDFs."
      : HINTS[modality] || "";
    syncButtons();
  }

  function syncButtons() {
    const hasFile = !!state.file;
    $("analyzeBtn").disabled = state.busy || !hasFile;
    $("clearBtn").disabled = state.busy || !hasFile;
    document.querySelectorAll(".seg-btn").forEach((btn) => {
      const m = btn.dataset.modality;
      btn.disabled = state.busy || (state.isPdf && m !== "lab_report");
    });
    document.querySelectorAll(".sample-chip").forEach((btn) => {
      btn.disabled = state.busy;
    });
    $("dropzone").setAttribute("aria-disabled", state.busy ? "true" : "false");
  }

  function clearAll() {
    if (state.busy) return;
    state.file = null;
    state.isPdf = false;
    if (state.previewUrl) {
      URL.revokeObjectURL(state.previewUrl);
      state.previewUrl = null;
    }
    $("previewWrap").classList.add("hidden");
    $("dropEmpty").classList.remove("hidden");
    $("previewImg").removeAttribute("src");
    $("fileInput").value = "";
    hideMessages();
    clearResult();
    setModality("auto");
    syncButtons();
  }

  // ───────────────────────── progress / messages ─────────────────────────
  function showError(msg) {
    $("errorBox").textContent = msg;
    $("errorBox").classList.remove("hidden");
    $("infoBox").classList.add("hidden");
  }

  function showInfo(msg) {
    $("infoBox").textContent = msg;
    $("infoBox").classList.remove("hidden");
    $("errorBox").classList.add("hidden");
  }

  function hideMessages() {
    $("errorBox").classList.add("hidden");
    $("infoBox").classList.add("hidden");
  }

  function startProgress() {
    const labels = {
      auto: ["Analyzing picture…", "Detecting image type with the local router, then running the matching model."],
      chest_xray: ["Analyzing chest X-ray…", "Calibrated DenseNet-121 + binary pneumonia specialists. First run loads the models (~10 s)."],
      brain_mri: ["Analyzing brain MRI…", "SigLIP2 4-class classifier. First run loads the model."],
      lab_report: ["Reading lab report…", "Local Qwen3-VL extracts tests; each value is compared with the printed range. CPU runs can take 4–5 minutes."],
    };
    const text = labels[state.modality] || labels.auto;
    $("progressTitle").textContent = text[0];
    $("progressDetail").textContent = text[1];
    $("progress").classList.remove("hidden");
    state.startedAt = performance.now();
    $("elapsed").textContent = "Elapsed 0s";
    clearInterval(state.timer);
    state.timer = setInterval(() => {
      $("elapsed").textContent = "Elapsed " + fmtElapsed((performance.now() - state.startedAt) / 1000);
    }, 250);
  }

  function stopProgress() {
    clearInterval(state.timer);
    state.timer = null;
    $("progress").classList.add("hidden");
  }

  // ───────────────────────── analyze ─────────────────────────
  async function analyze() {
    if (state.busy || !state.file) return;
    state.busy = true;
    hideMessages();
    clearResult();
    syncButtons();
    startProgress();

    state.abort = new AbortController();
    const form = new FormData();
    form.append("file", state.file, state.file.name);
    form.append("modality", state.modality);
    const started = performance.now();

    try {
      const resp = await fetch("/v1/analyze", {
        method: "POST",
        body: form,
        signal: state.abort.signal,
        cache: "no-store",
      });
      if (!resp.ok) {
        let detail = "";
        try {
          const body = await resp.json();
          detail = body.detail || body.error || "";
        } catch (e) {
          detail = "";
        }
        if (Array.isArray(detail)) {
          detail = detail.map((d) => (d && d.msg) || JSON.stringify(d)).join("; ");
        } else if (detail && typeof detail === "object") {
          detail = JSON.stringify(detail);
        }
        if (!detail) {
          if (resp.status === 413) detail = "The file is too large for the server.";
          else if (resp.status === 503) detail = "A required model is not available on this machine.";
          else if (resp.status === 400) detail = "The server could not read this file as an image or PDF.";
          else detail = "The server returned an error (HTTP " + resp.status + ").";
        }
        throw new Error(detail);
      }
      const data = await resp.json();
      const elapsed = (performance.now() - started) / 1000;
      renderResult(data, elapsed, state.file.name);
    } catch (err) {
      if (err && err.name === "AbortError") {
        showInfo("Analysis cancelled. You can change the image type or choose another picture.");
      } else if (err && err.message) {
        showError(err.message);
      } else {
        showError("Something went wrong while analyzing the picture.");
      }
    } finally {
      state.busy = false;
      state.abort = null;
      stopProgress();
      syncButtons();
    }
  }

  function cancelAnalysis() {
    if (state.abort) {
      state.abort.abort();
    }
  }

  // ───────────────────────── result rendering ─────────────────────────
  function clearResult() {
    $("resultContent").classList.add("hidden");
    $("emptyResult").classList.remove("hidden");
    $("resultMeta").textContent = "";
    $("statusBanner").innerHTML = "";
    $("routingInfo").innerHTML = "";
    $("routingInfo").classList.add("hidden");
    $("findingsSection").innerHTML = "";
    $("extraSection").innerHTML = "";
    $("caveatSection").innerHTML = "";
    $("rawJson").textContent = "";
  }

  function statBox(label, value, sub) {
    return (
      '<div class="stat"><div class="stat-label">' +
      esc(label) +
      '</div><div class="stat-value">' +
      esc(value) +
      "</div>" +
      (sub ? '<div class="stat-sub">' + esc(sub) + "</div>" : "") +
      "</div>"
    );
  }

  function scoreRows(scores, opts) {
    const o = opts || {};
    const entries = Object.entries(scores || {}).sort((a, b) => Number(b[1]) - Number(a[1]));
    if (!entries.length) return "";
    return (
      '<div class="score-list">' +
      entries
        .map((pair, idx) => {
          const name = pair[0];
          const val = Number(pair[1]);
          const width = Number.isFinite(val) ? Math.max(0, Math.min(100, val * 100)) : 0;
          const threshold = typeof o.threshold === "number" ? o.threshold : null;
          const cls =
            threshold !== null && val >= threshold ? (o.alertClass || "alert") : o.defaultBar || "";
          return (
            '<div class="score-row' +
            (idx === 0 ? " top" : "") +
            '"><span class="score-name" title="' +
            esc(name) +
            '">' +
            esc(name) +
            '</span><div class="bar ' +
            cls +
            '"><span style="width:' +
            width.toFixed(1) +
            '%"></span></div><span class="score-val">' +
            pct(val) +
            "</span></div>"
          );
        })
        .join("") +
      "</div>"
    );
  }

  function renderFindings(data) {
    const findings = Array.isArray(data.findings) ? data.findings : [];
    let html = "";
    if (data.modality === "lab_report") {
      if (findings.length) {
        html +=
          '<div class="result-section"><h3>Values outside the printed range <span class="tag alert">' +
          findings.length +
          '</span></h3><div class="chip-list">' +
          findings
            .map((f) => {
              const value = [f.value, f.unit].filter(Boolean).join(" ");
              return (
                '<span class="abnormal-chip">' +
                esc(f.name) +
                ": " +
                esc(value) +
                ' <span class="chip-status">' +
                esc(f.status || "") +
                "</span></span>"
              );
            })
            .join("") +
          "</div></div>";
      }
      return html;
    }

    if (!findings.length) return "";

    html +=
      '<div class="result-section"><h3>Finding' +
      (findings.length > 1 ? "s" : "") +
      ' above threshold</h3><p class="section-sub">Model probability for each detected finding. This is not a diagnosis.</p><div class="finding-list">';
    findings.forEach((f) => {
      const p = Number(f.probability);
      const width = Number.isFinite(p) ? Math.max(0, Math.min(100, p * 100)) : 0;
      html +=
        '<div class="finding-card' +
        (f.serious ? " serious" : "") +
        '">' +
        '<div class="finding-top"><span class="finding-name">' +
        esc(f.name) +
        '</span><span class="finding-prob">' +
        pct(f.probability) +
        "</span></div>" +
        '<div class="bar ' +
        (f.serious ? "alert" : "warn") +
        '"><span style="width:' +
        width.toFixed(1) +
        '%"></span></div>' +
        '<div class="finding-tags">' +
        (f.serious
          ? '<span class="tag alert">Needs clinical review</span>'
          : '<span class="tag warn">Above threshold</span>') +
        "</div>" +
        (f.source ? '<div class="finding-source">Source: ' + esc(sourceLabel(f.source)) + "</div>" : "") +
        "</div>";
    });
    html += "</div></div>";
    return html;
  }

  function renderExtra(data) {
    const thresholds = data.thresholds || {};
    if (data.modality === "chest_xray") {
      let html = '<div class="result-section"><h3>Chest X-ray scores</h3>';
      const signal = data.specialist_signal;
      const conflict = signal && signal.conflict;
      if (conflict) {
        html +=
          '<div class="conflict-box"><span class="conflict-title">Conflicting specialist signal — not confirmed</span>' +
          "The uncalibrated binary pneumonia ViTs scored <strong>" +
          pct(signal.probability) +
          "</strong> for Pneumonia, but the calibrated 14-finding DenseNet scored Pneumonia at <strong>" +
          (data.calibrated_pneumonia_probability !== undefined
            ? pct(data.calibrated_pneumonia_probability)
            : "below threshold") +
          "</strong> (finding threshold " +
          (thresholds.finding !== undefined ? Number(thresholds.finding).toFixed(2) : "0.50") +
          "). A specialist score alone is <strong>not</strong> a finding above threshold: false positives can occur with other conditions (e.g. edema) or non-standard images (crops, screenshots, text labels). Needs clinical review.</div>";
      }
      let stats = "";
      if (data.pneumonia_probability !== undefined && data.pneumonia_probability !== null) {
        stats += statBox(
          "Pneumonia specialist (uncalibrated)",
          pct(data.pneumonia_probability),
          "max of the binary pneumonia ViTs — secondary signal only"
        );
      }
      if (data.calibrated_pneumonia_probability !== undefined && data.calibrated_pneumonia_probability !== null) {
        stats += statBox(
          "Calibrated Pneumonia score",
          pct(data.calibrated_pneumonia_probability),
          "14-label DenseNet-121 (calibrated)"
        );
      }
      if (thresholds.finding !== undefined) {
        stats += statBox(
          "Finding threshold",
          Number(thresholds.finding).toFixed(2),
          thresholds.uncertain !== undefined
            ? "borderline / review band ≥ " + Number(thresholds.uncertain).toFixed(2)
            : ""
        );
      }
      if (stats) html += '<div class="stat-grid">' + stats + "</div>";

      const xrv = data.multi_dataset_opinion;
      if (xrv && Array.isArray(xrv.unconfirmed_above_threshold) && xrv.unconfirmed_above_threshold.length) {
        const hits = xrv.unconfirmed_above_threshold.map(
          (h) =>
            esc(h.name) +
            " " +
            pct(h.probability) +
            " (ppv80 threshold " +
            pct(h.threshold) +
            ")"
        );
        html +=
          '<div class="conflict-box"><span class="conflict-title">Multi-dataset second opinion — above its threshold, not confirmed</span>' +
          "TorchXRayVision DenseNet-121 (18 pathologies, trained on NIH/CheXpert/MIMIC-CXR/PadChest and other chest X-ray datasets) scored " +
          hits.join(", ") +
          ". The calibrated 14-finding DenseNet did <strong>not</strong> confirm this as a finding above threshold. This is a second opinion only and can disagree on other conditions (e.g. edema vs effusion) or on screenshots/crops. Needs clinical review.</div>";
      }
      if (xrv && data.condition_comparison && Object.keys(data.condition_comparison).length) {
        html +=
          '<p class="section-sub" style="margin-top:10px">Pretrained model comparison (findings are created only from the calibrated model; the multi-dataset model is a second opinion at its ppv80 thresholds).</p>' +
          '<div class="table-wrap"><table class="lab-table"><thead><tr><th>Condition</th><th>Calibrated DenseNet-121</th><th>Multi-dataset DenseNet-121 (threshold)</th><th>Calibrated finding?</th></tr></thead><tbody>';
        Object.entries(data.condition_comparison).forEach(([cond, row]) => {
          const calHit = Boolean(row.calibrated_above_threshold);
          const multiHit = Boolean(row.multi_dataset_above_threshold);
          const multiCell =
            pct(row.multi_dataset_probability) +
            (row.multi_dataset_ppv80_threshold !== null && row.multi_dataset_ppv80_threshold !== undefined
              ? ' <span class="unit">thr ' + pct(row.multi_dataset_ppv80_threshold) + "</span>"
              : "") +
            (multiHit ? " — above" : " — below");
          const verdict = calHit ? "Yes (finding)" : multiHit ? "No — second opinion only" : "No";
          html +=
            '<tr class="' +
            (calHit ? "abn-high" : "") +
            '"><td>' +
            esc(cond) +
            '</td><td class="val">' +
            pct(row.calibrated_probability) +
            (calHit ? " — above" : " — below") +
            '</td><td class="val">' +
            multiCell +
            "</td><td>" +
            esc(verdict) +
            "</td></tr>";
        });
        html += "</tbody></table></div>";
      }
      if (xrv && xrv.above_threshold && xrv.above_threshold.length) {
        html +=
          '<p class="section-sub" style="margin-top:10px">Multi-dataset model above its ppv80 thresholds — ' +
          xrv.above_threshold
            .map(
              (h) =>
                esc(h.name) +
                " " +
                pct(h.probability) +
                (h.confirmed_by_calibrated_model ? " (confirmed)" : " (unconfirmed)")
            )
            .join(" · ") +
          "</p>";
      } else if (xrv) {
        html +=
          '<p class="section-sub" style="margin-top:10px">Multi-dataset model: no pathology crossed its ppv80 thresholds on this image.</p>';
      }

      if (data.calibrated_findings_top && Object.keys(data.calibrated_findings_top).length) {
        html +=
          '<p class="section-sub">Calibrated DenseNet-121 top scores (bars turn red at the finding threshold).</p>' +
          scoreRows(data.calibrated_findings_top, {
            threshold: thresholds.finding !== undefined ? Number(thresholds.finding) : undefined,
            alertClass: "alert",
            defaultBar: "",
          });
      }
      if (data.pneumonia_models && typeof data.pneumonia_models === "object") {
        const parts = Object.entries(data.pneumonia_models).map(
          (pair) => esc(pair[0]) + ": " + pct(pair[1])
        );
        if (parts.length) {
          html +=
            '<p class="section-sub" style="margin-top:10px">Uncalibrated secondary signals — individual pneumonia ViT scores — ' +
            parts.join(" · ") +
            "</p>";
        }
      }
      html += "</div>";
      return html;
    }

    if (data.modality === "brain_mri") {
      let html = '<div class="result-section"><h3>Brain MRI class probabilities</h3>';
      let stats = "";
      if (thresholds.finding !== undefined) {
        stats += statBox("Tumour threshold", Number(thresholds.finding).toFixed(2));
      }
      if (thresholds.no_tumor !== undefined) {
        stats += statBox("No-tumor confidence required", Number(thresholds.no_tumor).toFixed(2), "below this → needs review");
      }
      if (stats) html += '<div class="stat-grid">' + stats + "</div>";
      if (data.probabilities && Object.keys(data.probabilities).length) {
        html +=
          '<p class="section-sub">The classifier only knows four categories: No Tumor, Glioma, Meningioma, Pituitary.</p>' +
          scoreRows(data.probabilities, {
            threshold: thresholds.finding !== undefined ? Number(thresholds.finding) : undefined,
            alertClass: "alert",
            defaultBar: "ok",
          });
      }
      html += "</div>";

      let secondHtml = "";
      const so = data.second_opinion;
      if (so) {
        if (so.error) {
          secondHtml =
            '<div class="result-section"><h3>Second pretrained opinion</h3><div class="notes-box">' +
            esc(so.error) +
            "</div></div>";
        } else {
          secondHtml =
            '<div class="result-section"><h3>Second pretrained opinion — legacy 3-model ensemble</h3>';
          if (so.conflict) {
            secondHtml +=
              '<div class="conflict-box"><span class="conflict-title">Pretrained models disagree — result downgraded to uncertain</span>' +
              "The SigLIP2 classifier and the legacy ConvNeXt/ViT/EfficientNetV2 ensemble do not agree at sufficient confidence. Needs clinical review; this is a cross-check of two pretrained models, not a diagnosis.</div>";
          }
          secondHtml +=
            '<div class="stat-grid">' +
            statBox("Ensemble top class", so.predicted_class, pct(so.confidence)) +
            statBox(
              "Agreement with SigLIP2",
              so.agreement ? "Agrees" : so.conflict ? "Conflict" : "Differs (low confidence)"
            ) +
            "</div>";
          if (so.probabilities && Object.keys(so.probabilities).length) {
            secondHtml +=
              '<p class="section-sub">Legacy 3-model ensemble probabilities (ConvNeXt 0.40 / ViT 0.35 / EfficientNetV2 0.25), trained on the same 4-class brain-tumour task.</p>' +
              scoreRows(so.probabilities, {
                threshold: thresholds.finding !== undefined ? Number(thresholds.finding) : undefined,
                alertClass: "alert",
                defaultBar: "ok",
              });
          }
          if (so.per_model && typeof so.per_model === "object") {
            secondHtml +=
              '<p class="section-sub" style="margin-top:8px">Per-model top classes: ' +
              Object.entries(so.per_model)
                .map((pair) => esc(pair[0]) + ": " + esc(pair[1]))
                .join(" · ") +
              "</p>";
          }
          secondHtml += "</div>";
        }
      }
      return html + secondHtml;
    }

    if (data.modality === "lab_report") {
      const tests = Array.isArray(data.tests) ? data.tests : [];
      const count = (st) => tests.filter((t) => (t.status || "unknown") === st).length;
      const outside = count("low") + count("high");
      const inside = count("normal");
      const unknown = count("unknown");
      let html = '<div class="result-section"><h3>Extracted tests vs printed ranges</h3>';
      html +=
        '<div class="stat-grid">' +
        statBox("Tests extracted", String(tests.length)) +
        statBox("Outside printed range", String(outside), outside ? "needs clinical review" : "") +
        statBox("Within printed range", String(inside)) +
        statBox("Could not parse", String(unknown), unknown ? "manual check needed" : "") +
        "</div>";

      if (tests.length) {
        html +=
          '<div class="table-wrap"><table class="lab-table"><thead><tr><th>Test</th><th>Value</th><th>Printed reference range</th><th>Flag</th></tr></thead><tbody>';
        tests.forEach((t) => {
          const st = t.status || "unknown";
          const rowCls = st === "low" || st === "high" ? "abn-" + st : "";
          html +=
            '<tr class="' +
            rowCls +
            '"><td>' +
            esc(t.marker) +
            '</td><td class="val">' +
            esc(t.value) +
            (t.unit ? '<span class="unit">' + esc(t.unit) + "</span>" : "") +
            '</td><td class="ref">' +
            esc(t.reference_range || "—") +
            '</td><td><span class="flag ' +
            esc(st) +
            '">' +
            esc(flagLabel(st)) +
            "</span></td></tr>";
        });
        html += "</tbody></table></div>";
      } else {
        html +=
          '<div class="notes-box">No test rows could be extracted from this picture. Try a clearer, closer, well-lit picture of the report — or review it manually.</div>';
      }

      if (data.notes) {
        html +=
          '<div class="notes-box"><span class="notes-label">Extraction note</span>' + esc(data.notes) + "</div>";
      }
      html += "</div>";
      return html;
    }

    if (data.status === "unsupported") {
      return (
        '<div class="result-section"><h3>Supported pictures</h3><div class="notes-box">' +
        "This app can analyze: chest X-ray radiographs, brain MRI slices, and laboratory/blood test reports (picture or PDF). " +
        "If you believe the picture is one of these, choose the image type explicitly and try again — or use a clearer picture." +
        "</div></div>"
      );
    }
    return "";
  }

  function renderResult(data, elapsed, filename) {
    const status = data && data.status ? data.status : "unknown";
    const meta = STATUS_META[status] || {
      cls: "neutral",
      title: String(status).toUpperCase().replace(/_/g, " "),
      icon: "",
    };

    // Status banner
    $("statusBanner").className = "status-banner " + meta.cls;
    const bannerHtml =
      '<div class="status-title">' +
      meta.icon +
      "<span>" +
      esc(meta.title) +
      "</span></div>" +
      '<p class="status-summary">' +
      esc(data.summary || "") +
      "</p>" +
      (STATUS_CAVEAT[status]
        ? '<p class="status-caveat">' + esc(STATUS_CAVEAT[status]) + "</p>"
        : "");
    $("statusBanner").innerHTML = bannerHtml;

    // Routing info
    const routing = data.routing;
    const routingEl = $("routingInfo");
    if (routing && typeof routing === "object") {
      let txt = "";
      if (routing.router === "explicit") {
        txt = "Image type used: " + modLabel(routing.detected || routing.requested) + " (chosen by you).";
      } else if (routing.router === "pdf_document") {
        txt = "PDF document: analyzed as a lab report (first page only).";
      } else {
        txt =
          "Auto-detected as " +
          modLabel(routing.detected) +
          (routing.confidence !== undefined && routing.confidence !== null
            ? " · router confidence " + pct(routing.confidence)
            : "") +
          (routing.router ? " · router: " + routing.router : "");
      }
      routingEl.textContent = txt;
      routingEl.classList.remove("hidden");
    } else {
      routingEl.classList.add("hidden");
    }

    // Meta
    $("resultMeta").textContent =
      modLabel(data.modality) + " · " + fmtElapsed(elapsed) + (filename ? " · " + filename : "");

    // Sections
    $("findingsSection").innerHTML = renderFindings(data);
    $("extraSection").innerHTML = renderExtra(data);

    let caveatHtml =
      '<div class="result-section"><h3>Model &amp; caveats</h3><div class="caveat-box">';
    if (data.model) {
      caveatHtml +=
        '<div class="caveat-row"><span class="caveat-label">Model</span><span class="model-name">' +
        esc(data.model) +
        "</span></div>";
    }
    if (data.note) {
      caveatHtml +=
        '<div class="caveat-row"><span class="caveat-label">Limitations</span><span class="caveat-text">' +
        esc(data.note) +
        "</span></div>";
    }
    caveatHtml +=
      '<div class="caveat-row"><span class="caveat-label">Reminder</span><span class="caveat-text">' +
      "Single-picture model output is not a radiology or laboratory report. Always correlate with the original picture and clinical context." +
      "</span></div></div>" +
      '<div class="disclaimer-note">' +
      esc(data.disclaimer || DEFAULT_DISCLAIMER) +
      "</div></div>";
    $("caveatSection").innerHTML = caveatHtml;

    $("rawJson").textContent = JSON.stringify(data, null, 2);

    $("emptyResult").classList.add("hidden");
    $("resultContent").classList.remove("hidden");
  }

  // ───────────────────────── wiring ─────────────────────────
  function bind() {
    const dropzone = $("dropzone");
    const fileInput = $("fileInput");

    dropzone.addEventListener("click", () => {
      if (!state.busy) fileInput.click();
    });
    dropzone.addEventListener("keydown", (e) => {
      if (state.busy) return;
      if (e.key === "Enter" || e.key === " ") {
        e.preventDefault();
        fileInput.click();
      }
    });
    fileInput.addEventListener("change", () => {
      const f = fileInput.files && fileInput.files[0];
      fileInput.value = "";
      if (f) selectFile(f);
    });

    ["dragenter", "dragover"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        e.stopPropagation();
        if (!state.busy) dropzone.classList.add("dragover");
      });
    });
    ["dragleave", "dragend"].forEach((evt) => {
      dropzone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropzone.classList.remove("dragover");
      });
    });
    dropzone.addEventListener("drop", (e) => {
      e.preventDefault();
      e.stopPropagation();
      dropzone.classList.remove("dragover");
      if (state.busy) return;
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0];
      if (f) selectFile(f);
    });
    // Prevent the browser from navigating away if a file is dropped outside the zone.
    window.addEventListener("dragover", (e) => e.preventDefault());
    window.addEventListener("drop", (e) => e.preventDefault());

    document.querySelectorAll(".seg-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (state.busy || btn.disabled) return;
        setModality(btn.dataset.modality);
      });
    });

    $("analyzeBtn").addEventListener("click", analyze);
    $("clearBtn").addEventListener("click", clearAll);
    $("cancelBtn").addEventListener("click", cancelAnalysis);
  }

  function init() {
    bind();
    setModality("auto");
    syncButtons();
    loadHealth();
    loadSamples();
  }

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", init);
  } else {
    init();
  }
})();
