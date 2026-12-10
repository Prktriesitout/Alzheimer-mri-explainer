from __future__ import annotations

import base64
import io
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from explainer_app.components.gradcam_view import build_gradcam_payload
from explainer_app.components.probability_panel import build_probability_payload
from explainer_app.components.stage_explorer import build_stage_stepper_payload, pil_to_base64_png
from src.data.dataset import CLASS_NAMES
from src.eval.trainer import run_demo_pipeline
from src.models.transfer_model import build_model
from src.utils.io import load_checkpoint, load_config, load_json, resolve_path

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"

app = FastAPI(
    title="Alzheimer's MRI Distill-Style Explainer",
    description="Interactive stage-by-stage tensor, activation, probability, and Grad-CAM explorer.",
    version="1.0.0",
)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_STATE: Dict[str, Any] = {
    "config": None,
    "manifest": None,
    "models": {},
}


class InspectRequest(BaseModel):
    sample_id: Optional[str] = None
    image_base64: Optional[str] = None
    arch: str = "baseline_cnn"
    image_size: int = Field(default=128, ge=64, le=256)
    normalization: str = "zscore"
    rotation_deg: float = Field(default=0.0, ge=-25.0, le=25.0)
    brightness: float = Field(default=1.0, ge=0.5, le=1.5)
    gradcam_target_class: Optional[int] = None
    gradcam_alpha: float = Field(default=0.45, ge=0.0, le=1.0)


class CompareRequest(BaseModel):
    sample_id_a: str
    sample_id_b: str
    arch: str = "baseline_cnn"
    image_size: int = Field(default=128, ge=64, le=256)
    normalization: str = "zscore"
    gradcam_alpha: float = Field(default=0.45, ge=0.0, le=1.0)


def _ensure_ready() -> Dict[str, Any]:
    """Ensure config, sample manifest, and demo checkpoint exist."""
    if _STATE["config"] is None:
        _STATE["config"] = load_config(PROJECT_ROOT / "configs" / "config.yaml")

    config = _STATE["config"]
    exports_dir = resolve_path(config["outputs"]["exports"])
    manifest_path = exports_dir / "manifest.json"
    ckpt_path = resolve_path(config["outputs"]["checkpoints"]) / "baseline_cnn_demo.pt"

    if not manifest_path.exists() or not ckpt_path.exists():
        run_demo_pipeline(PROJECT_ROOT / "configs" / "config.yaml")

    if _STATE["manifest"] is None or not manifest_path.exists():
        _STATE["manifest"] = load_json(manifest_path)

    return _STATE["manifest"]


def _get_model(arch: str) -> Any:
    """Load and cache the requested architecture."""
    _ensure_ready()
    arch_key = arch.lower().strip()
    if arch_key not in ("baseline_cnn", "resnet18", "efficientnet_b0"):
        raise HTTPException(status_code=400, detail=f"Unsupported architecture: {arch}")

    if arch_key not in _STATE["models"]:
        config = _STATE["config"]
        model = build_model(
            arch=arch_key,
            in_channels=int(config["data"]["channels"]),
            num_classes=int(config["model"]["num_classes"]),
            dropout=float(config["model"]["dropout"]),
            pretrained=False,
        )
        ckpt_path = resolve_path(config["outputs"]["checkpoints"]) / f"{arch_key}_demo.pt"
        if ckpt_path.exists():
            model, _ = load_checkpoint(model, ckpt_path)
        model.eval()
        _STATE["models"][arch_key] = model

    return _STATE["models"][arch_key]


def _load_sample_image(sample_id: str) -> Dict[str, Any]:
    manifest = _ensure_ready()
    exports_dir = resolve_path(_STATE["config"]["outputs"]["exports"])
    for item in manifest["samples"]:
        if item["sample_id"] == sample_id:
            img_path = exports_dir / item["image_rel_path"]
            with Image.open(img_path) as im:
                return {"image": im.copy(), "meta": item}
    raise HTTPException(status_code=404, detail=f"Unknown sample_id: {sample_id}")


def _decode_base64_image(data_str: str) -> Image.Image:
    payload = data_str.split(",", 1)[1] if "," in data_str else data_str
    try:
        raw = base64.b64decode(payload)
        with Image.open(io.BytesIO(raw)) as im:
            return im.copy()
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid uploaded image payload: {exc}")


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    """Serve the interactive Distill-style Alzheimer's MRI explainer page."""
    html = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Alzheimer's MRI Classification — Distill-Style Interactive Explainer</title>
  <link rel="stylesheet" href="/static/style.css" />
</head>
<body>
  <header class="hero">
    <div class="container">
      <div class="eyebrow">Interactive ML Interpretability Playground</div>
      <h1>Inside 4-Class Alzheimer's MRI Classification</h1>
      <p class="subtitle">
        Step slice-by-slice through preprocessing tensors, convolutional activation maps,
        4-stage softmax probabilities, and Grad-CAM spatial attribution across
        <strong>NonDemented</strong>, <strong>VeryMildDemented</strong>,
        <strong>MildDemented</strong>, and <strong>ModerateDemented</strong>.
      </p>
      <div class="disclaimer" role="note">
        <strong>Educational Scope Note:</strong> This is an educational/research machine learning
        visualization built on 2D skull-stripped MRI slices from an upsampled dataset (or stylized
        synthetic demo slices when raw scans are absent). It is <em>not</em> a medical diagnostic tool.
      </div>
    </div>
  </header>

  <main class="container">
    <section class="card controls-card">
      <div class="controls-grid">
        <div class="control-group">
          <label for="sampleSelect">1. Select MRI Slice</label>
          <select id="sampleSelect"></select>
          <div class="upload-row">
            <label class="upload-btn" for="uploadInput">Or Upload .JPG / .PNG</label>
            <input type="file" id="uploadInput" accept="image/jpeg,image/png" />
            <span id="uploadStatus" class="muted"></span>
          </div>
        </div>

        <div class="control-group">
          <label for="archSelect">2. Model Backbone</label>
          <select id="archSelect">
            <option value="baseline_cnn" selected>BaselineAlzheimerCNN (Trained Demo)</option>
            <option value="resnet18">ResNet-18 Transfer Wrapper</option>
          </select>
          <label for="normSelect" class="mt-sm">Normalization</label>
          <select id="normSelect">
            <option value="zscore" selected>Per-Slice Z-Score</option>
            <option value="minmax">Min-Max [0, 1]</option>
            <option value="imagenet">ImageNet Mean/Std</option>
          </select>
        </div>

        <div class="control-group">
          <label for="sizeSelect">3. Input Size &amp; Perturbations</label>
          <select id="sizeSelect">
            <option value="128" selected>128 x 128</option>
            <option value="224">224 x 224</option>
          </select>
          <div class="slider-row">
            <span>Rotation: <strong id="rotVal">0°</strong></span>
            <input type="range" id="rotRange" min="-15" max="15" step="1" value="0" />
          </div>
          <div class="slider-row">
            <span>Brightness: <strong id="brightVal">1.00x</strong></span>
            <input type="range" id="brightRange" min="0.7" max="1.3" step="0.05" value="1.0" />
          </div>
        </div>

        <div class="control-group">
          <label for="gradcamClassSelect">4. Grad-CAM Controls</label>
          <select id="gradcamClassSelect">
            <option value="auto" selected>Auto (Predicted Class)</option>
            <option value="0">NonDemented</option>
            <option value="1">VeryMildDemented</option>
            <option value="2">MildDemented</option>
            <option value="3">ModerateDemented</option>
          </select>
          <div class="slider-row">
            <span>Overlay Alpha: <strong id="alphaVal">0.45</strong></span>
            <input type="range" id="alphaRange" min="0.1" max="0.85" step="0.05" value="0.45" />
          </div>
          <button id="runInspectBtn" class="primary-btn">Run Stage Inspection</button>
        </div>
      </div>
    </section>

    <section class="card">
      <div class="section-header">
        <h2>Pipeline Stage Stepper</h2>
        <div class="stepper-nav">
          <button id="prevStageBtn" class="ghost-btn">← Prev</button>
          <button id="nextStageBtn" class="ghost-btn">Next →</button>
        </div>
      </div>
      <div id="stagePills" class="stage-pills"></div>
      <div id="stageDetail" class="stage-detail"></div>
    </section>

    <section class="two-col">
      <article class="card">
        <h2>4-Class Probabilities &amp; Error Context</h2>
        <div id="errorBanner" class="error-banner"></div>
        <div id="probBars" class="prob-bars"></div>
        <div id="probMeta" class="muted meta-line"></div>
      </article>

      <article class="card">
        <h2>Grad-CAM Spatial Attribution</h2>
        <div id="gradcamGrid" class="gradcam-grid"></div>
        <div id="gradcamMeta" class="muted meta-line"></div>
      </article>
    </section>

    <section class="card">
      <div class="section-header">
        <h2>Side-by-Side Disease Stage Comparison</h2>
        <div class="compare-controls">
          <select id="compareSelectA"></select>
          <span>vs.</span>
          <select id="compareSelectB"></select>
          <button id="runCompareBtn" class="secondary-btn">Compare Stages</button>
        </div>
      </div>
      <div id="compareResult" class="compare-grid"></div>
    </section>
  </main>

  <script src="/static/explainer.js"></script>
</body>
</html>
"""
    return HTMLResponse(content=html)


@app.get("/api/samples")
def list_samples() -> Dict[str, Any]:
    """Return available MRI sample slices across all 4 severity classes with preview thumbnails."""
    manifest = _ensure_ready()
    exports_dir = resolve_path(_STATE["config"]["outputs"]["exports"])
    items: List[Dict[str, Any]] = []
    for sample in manifest["samples"]:
        img_path = exports_dir / sample["image_rel_path"]
        with Image.open(img_path) as im:
            thumb_b64 = pil_to_base64_png(im.convert("RGB").resize((64, 64), Image.Resampling.BILINEAR))
        items.append(
            {
                "sample_id": sample["sample_id"],
                "true_class": sample["true_class"],
                "true_index": sample["true_index"],
                "split": sample["split"],
                "predicted_class": sample["predicted_class"],
                "confidence": sample["confidence"],
                "thumb_b64": thumb_b64,
            }
        )
    return {
        "classes": manifest["classes"],
        "samples": items,
    }


def _inspect_single(
    pil_img: Image.Image,
    true_class: Optional[str],
    req: InspectRequest,
) -> Dict[str, Any]:
    model = _get_model(req.arch)
    channels = int(_STATE["config"]["data"]["channels"])
    classes = _STATE["config"].get("classes", CLASS_NAMES)

    stage_payload = build_stage_stepper_payload(
        model=model,
        pil_image=pil_img,
        image_size=req.image_size,
        channels=channels,
        normalization=req.normalization,
        rotation_deg=req.rotation_deg,
        brightness=req.brightness,
        class_names=classes,
        top_k_maps=8,
    )
    insp = stage_payload["inspection"]
    prob_payload = build_probability_payload(
        probabilities=insp["probabilities"],
        logits=insp["logits"],
        predicted_index=insp["predicted_index"],
        true_class=true_class,
        class_names=classes,
    )
    gradcam_payload = build_gradcam_payload(
        model=model,
        tensor_chw=stage_payload["tensor_chw"],
        raw_rgb=stage_payload["raw_rgb"],
        target_class=req.gradcam_target_class,
        alpha=req.gradcam_alpha,
        class_names=classes,
    )

    return {
        "arch": req.arch,
        "true_class": true_class,
        "stages": stage_payload["stepper_stages"],
        "probabilities": prob_payload,
        "gradcam": gradcam_payload,
    }


@app.post("/api/inspect")
def inspect_sample(req: InspectRequest) -> Dict[str, Any]:
    """Run full tensor stepper, softmax probability analysis, and Grad-CAM on a sample or upload."""
    manifest = _ensure_ready()
    if req.image_base64:
        pil_img = _decode_base64_image(req.image_base64)
        true_class = None
    else:
        sid = req.sample_id or manifest["samples"][0]["sample_id"]
        loaded = _load_sample_image(sid)
        pil_img = loaded["image"]
        true_class = loaded["meta"]["true_class"]

    return _inspect_single(pil_img=pil_img, true_class=true_class, req=req)


@app.post("/api/compare")
def compare_samples(req: CompareRequest) -> Dict[str, Any]:
    """Compare predictions, tensor stats, and Grad-CAM overlays side by side for two samples."""
    loaded_a = _load_sample_image(req.sample_id_a)
    loaded_b = _load_sample_image(req.sample_id_b)

    req_a = InspectRequest(
        sample_id=req.sample_id_a,
        arch=req.arch,
        image_size=req.image_size,
        normalization=req.normalization,
        gradcam_alpha=req.gradcam_alpha,
    )
    req_b = InspectRequest(
        sample_id=req.sample_id_b,
        arch=req.arch,
        image_size=req.image_size,
        normalization=req.normalization,
        gradcam_alpha=req.gradcam_alpha,
    )

    res_a = _inspect_single(loaded_a["image"], loaded_a["meta"]["true_class"], req_a)
    res_b = _inspect_single(loaded_b["image"], loaded_b["meta"]["true_class"], req_b)

    return {
        "sample_a": {"sample_id": req.sample_id_a, **res_a},
        "sample_b": {"sample_id": req.sample_id_b, **res_b},
    }


if __name__ == "__main__":
    import uvicorn

    _ensure_ready()
    uvicorn.run("explainer_app.app:app", host="127.0.0.1", port=8000, reload=False)
