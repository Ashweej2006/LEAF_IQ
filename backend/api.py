"""LEAF_IQ FastAPI Offline Backend.

Serves real ONNX Runtime predictions, Grad-CAM model attention overlays, fixed
source-cited ICAR/SAU prevention steps, evaluation metrics, and confusion matrix
images to the React/TypeScript frontend (and serves frontend/dist if built).
"""

from __future__ import annotations

import base64
import io
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from backend.multimodal import (
    answer_multimodal_query,
    assess_multimodal_context,
    get_multimodal_status,
)
from ml.inference import LeafIQPredictor

PROJECT_ROOT = Path(__file__).resolve().parent.parent
REPORTS_METRICS_DIR = PROJECT_ROOT / "reports" / "metrics"
REPORTS_PLOTS_DIR = PROJECT_ROOT / "reports" / "plots"
FRONTEND_DIST = PROJECT_ROOT / "frontend" / "dist"

app = FastAPI(title="LEAF_IQ Offline API", version="1.0.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)

predictor = LeafIQPredictor()

if REPORTS_PLOTS_DIR.exists():
    app.mount("/reports/plots", StaticFiles(directory=str(REPORTS_PLOTS_DIR)), name="report_plots")


def _pil_to_data_url(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    encoded = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/{fmt.lower()};base64,{encoded}"


@app.get("/api/health")
def health() -> dict:
    crops = predictor.available_crops()
    trained = sum(1 for c in crops if c["status"] == "trained")
    mm = get_multimodal_status()
    return {
        "status": "ok",
        "offline": mm["offline_ready"],
        "trained_crops": trained,
        "multimodal_engine": mm["engine"],
    }


@app.get("/api/multimodal/status")
def multimodal_status() -> dict:
    return get_multimodal_status()


@app.get("/api/crops")
def list_crops() -> dict:
    items = []
    for c in predictor.available_crops():
        entry = dict(c)
        meta_path = PROJECT_ROOT / "models" / c["key"] / "metadata.json"
        if c["status"] == "trained" and meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            entry["classes"] = list(meta.get("display_labels", {}).values())
            entry["confidence_threshold"] = meta.get("confidence_threshold", 0.70)
            entry["test_accuracy"] = meta.get("test_accuracy")
            entry["backbone"] = meta.get("backbone")
            entry["num_classes"] = len(meta.get("classes", []))
            entry["latency_ms"] = meta.get("latency", {}).get("onnx_cpu_ms_median")
            entry["dataset_source"] = meta.get("dataset_source", "")
        items.append(entry)
    return {
        "crops": items,
        "disclaimer": predictor.disclaimer,
    }


@app.get("/api/metrics")
def get_metrics() -> dict:
    results: List[dict] = []
    for c in predictor.available_crops():
        key = c["key"]
        m_path = REPORTS_METRICS_DIR / f"{key}_metrics.json"
        if not m_path.exists():
            continue
        with open(m_path, "r", encoding="utf-8") as f:
            m = json.load(f)
        cm_file = REPORTS_PLOTS_DIR / f"{key}_confusion_matrix.png"
        curves_file = REPORTS_PLOTS_DIR / f"{key}_training_curves.png"
        m["confusion_matrix_url"] = f"/reports/plots/{cm_file.name}" if cm_file.exists() else None
        m["training_curves_url"] = f"/reports/plots/{curves_file.name}" if curves_file.exists() else None
        m["note"] = c.get("note", "")
        results.append(m)
    return {"metrics": results, "disclaimer": predictor.disclaimer}


@app.post("/api/predict")
async def predict(
    crop: str = Form(...),
    file: UploadFile = File(...),
    plant_part: str = Form(""),
    weather: str = Form(""),
    growth_stage: str = Form(""),
    symptoms: str = Form("[]"),
    symptom_text: str = Form(""),
) -> dict:
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Please upload a valid image file.")
    raw = await file.read()
    try:
        img = Image.open(io.BytesIO(raw))
        img.load()
    except Exception:
        raise HTTPException(status_code=400, detail="Could not decode uploaded image.")

    try:
        parsed_symptoms = json.loads(symptoms) if symptoms else []
        if not isinstance(parsed_symptoms, list):
            parsed_symptoms = []
    except Exception:
        parsed_symptoms = []

    try:
        res = predictor.predict(crop=crop, image=img)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc))

    try:
        cam_img = predictor.generate_attention_map(
            crop=crop, image=img, target_class=res["predicted_class"]
        )
        gradcam_data_url: Optional[str] = _pil_to_data_url(cam_img, fmt="PNG")
    except Exception:
        gradcam_data_url = None

    multimodal_assessment = assess_multimodal_context(
        crop=crop,
        predicted_class=res["predicted_class"],
        predicted_label=res["predicted_label"],
        is_uncertain=bool(res["is_uncertain"]),
        confidence=float(res["confidence"]),
        plant_part=plant_part,
        weather=weather,
        growth_stage=growth_stage,
        symptoms=parsed_symptoms,
        symptom_text=symptom_text,
    )

    # Save timestamp & metadata for UI display
    res["timestamp"] = datetime.now().strftime("%b %d, %Y %H:%M:%S")
    res["time_short"] = datetime.now().strftime("%H:%M:%S")
    res["gradcam_url"] = gradcam_data_url
    res["is_healthy"] = "healthy" in res["predicted_class"]
    res["multimodal"] = multimodal_assessment
    return res


@app.post("/api/chat")
async def multimodal_chat(
    message: str = Form(...),
    crop: str = Form(""),
    prediction_json: str = Form(""),
    field_context_json: str = Form(""),
    file: Optional[UploadFile] = File(None),
) -> dict:
    prediction = None
    if prediction_json:
        try:
            prediction = json.loads(prediction_json)
        except Exception:
            prediction = None
    field_context = None
    if field_context_json:
        try:
            field_context = json.loads(field_context_json)
        except Exception:
            field_context = None

    image_bytes: Optional[bytes] = None
    image_mime = "image/jpeg"
    if file is not None:
        if file.content_type and file.content_type.startswith("image/"):
            image_bytes = await file.read()
            image_mime = file.content_type

    try:
        return answer_multimodal_query(
            message=message,
            crop=crop,
            prediction=prediction,
            field_context=field_context,
            image_bytes=image_bytes,
            image_mime=image_mime,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))


# Serve built React frontend in single-command offline mode
if FRONTEND_DIST.exists():
    assets_dir = FRONTEND_DIST / "assets"
    if assets_dir.exists():
        app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")

    @app.get("/{full_path:path}")
    def serve_spa(full_path: str):
        if full_path.startswith(("api/", "reports/")):
            raise HTTPException(status_code=404, detail="Not found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(str(candidate))
        return FileResponse(str(FRONTEND_DIST / "index.html"))


def main() -> None:
    import uvicorn

    host = os.getenv("LEAF_IQ_HOST", "127.0.0.1")
    port = int(os.getenv("LEAF_IQ_PORT", "8000"))
    uvicorn.run(app, host=host, port=port)


if __name__ == "__main__":
    main()
