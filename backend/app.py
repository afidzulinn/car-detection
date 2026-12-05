import asyncio
import base64
import io
import json
import os
import sys
import uuid
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel
from torchvision import transforms

ROOT_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT_DIR / "model"
if str(MODEL_DIR) not in sys.path:
    sys.path.insert(0, str(MODEL_DIR))

from architecture import LABELS, ROI_BOX_NORM, CarComponentCNN, crop_car_roi
from change_detector import ChangeDetectorWrapper
from decision_policy import confidence_of_predicted_class, predict_from_prob

# ── Setup & Restricted CORS ──────────────────────────────────
_default_origins = "http://localhost:8000,http://127.0.0.1:8000,http://localhost:3000,http://127.0.0.1:3000"
ALLOWED_ORIGINS = [
    o.strip() for o in os.getenv("ALLOWED_ORIGINS", _default_origins).split(",") if o.strip()
]

app = FastAPI(title="Car Component Detector API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization"],
)

_req_device = os.getenv("PASCAN_DEVICE", "").strip().lower()
if _req_device in ("cpu", "cuda", "mps"):
    DEVICE = _req_device
else:
    DEVICE = "cuda" if (torch.cuda.is_available() and torch.cuda.device_count() > 0) else "cpu"

# Load CNN model & track mtime for live hot-reload (never silently serve random weights)
cnn_model = CarComponentCNN().to(DEVICE)
ckpt = ROOT_DIR / "checkpoints" / "best_model.pt"
thr_file = ROOT_DIR / "checkpoints" / "thresholds.json"
_ckpt_mtime = 0.0
_thr_mtime = 0.0
_model_ready = False
_opt_thresholds = [0.5] * len(LABELS)


def _ensure_latest_weights() -> bool:
    global _ckpt_mtime, _thr_mtime, _opt_thresholds, _model_ready
    if ckpt.exists():
        mtime = ckpt.stat().st_mtime
        if (not _model_ready) or (mtime > _ckpt_mtime):
            state_dict = torch.load(ckpt, map_location=torch.device(DEVICE), weights_only=True)
            cnn_model.load_state_dict(state_dict)
            cnn_model.eval()
            _ckpt_mtime = mtime
            _model_ready = True
            print(f"Model loaded from {ckpt} ({DEVICE})")
    else:
        _model_ready = False

    if thr_file.exists():
        t_mtime = thr_file.stat().st_mtime
        if t_mtime > _thr_mtime:
            with open(thr_file, encoding="utf-8") as f:
                t_map = json.load(f)
            _opt_thresholds = [float(t_map.get(l, 0.5)) for l in LABELS]
            _thr_mtime = t_mtime
    return _model_ready


def _require_model_ready():
    if not _ensure_latest_weights():
        raise HTTPException(
            status_code=503,
            detail=f"Model checkpoint not found at '{ckpt}'. Refusing inference with uninitialized weights.",
        )


_ensure_latest_weights()
cnn_model.eval()

preprocess = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _empty_prediction() -> dict:
    return {
        label: {
            "status": "unknown",
            "confidence": 0.0,
            "prob_open": 0.0,
            "open_probability": 0.0,
            "class_confidence": 0.0,
            "predicted_confidence": 0.0,
            "threshold": 0.5,
        }
        for label in LABELS
    }


# ── Per-Session / Per-Vehicle State Isolation ────────────────
class SessionStateStore:
    def __init__(self):
        self._detectors: Dict[str, ChangeDetectorWrapper] = {}
        self._latest: Dict[str, dict] = {}

    def get_detector(self, session_id: str) -> ChangeDetectorWrapper:
        det = self._detectors.get(session_id)
        if det is None:
            det = ChangeDetectorWrapper(cnn_model)
            self._detectors[session_id] = det
        return det

    def get_latest(self, session_id: str) -> dict:
        return self._latest.get(session_id, _empty_prediction())

    def set_latest(self, session_id: str, pred: dict):
        self._latest[session_id] = pred

    def remove_session(self, session_id: str):
        det = self._detectors.pop(session_id, None)
        if det is not None:
            det.reset()
        self._latest.pop(session_id, None)

    @property
    def active_sessions(self) -> int:
        return len(self._detectors)


session_store = SessionStateStore()
dashboard_clients: list[WebSocket] = []


# ── Utilities ────────────────────────────────────────────────
def decode_image(b64_str: str) -> Image.Image:
    if "," in b64_str:
        b64_str = b64_str.split(",")[1]
    return Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")


def image_to_tensor(img: Image.Image) -> torch.Tensor:
    return preprocess(crop_car_roi(img)).unsqueeze(0).to(DEVICE)


def _format_component_output(pred_open: int, prob_open: float, threshold: float) -> dict:
    cls_conf = confidence_of_predicted_class(prob_open, pred_open)
    return {
        "status": "open" if pred_open else "closed",
        "confidence": float(prob_open),
        "prob_open": float(prob_open),
        "open_probability": float(prob_open),
        "class_confidence": float(cls_conf),
        "predicted_confidence": float(cls_conf),
        "threshold": float(threshold),
    }


def run_cnn_inference(img: Image.Image, threshold: Optional[float] = None) -> dict:
    _require_model_ready()
    tensor = image_to_tensor(img)
    with torch.no_grad():
        logits = cnn_model(tensor)
        probs = torch.sigmoid(logits).squeeze().cpu().numpy()
    thrs = [threshold] * len(LABELS) if threshold is not None else _opt_thresholds
    preds = [predict_from_prob(float(probs[i]), thrs[i]) for i in range(len(LABELS))]
    return {
        LABELS[i]: _format_component_output(preds[i], float(probs[i]), float(thrs[i]))
        for i in range(len(LABELS))
    }


def run_smoothed_inference(img: Image.Image, session_id: str = "default") -> tuple[dict, list]:
    _require_model_ready()
    detector = session_store.get_detector(session_id)
    tensor = image_to_tensor(img)
    confirmed_state, changed_labels, avg_probs = detector.update(tensor)
    prediction = {
        LABELS[i]: _format_component_output(
            int(confirmed_state[i]),
            float(avg_probs[i]),
            float(_opt_thresholds[i]),
        )
        for i in range(len(LABELS))
    }
    return prediction, [
        LABELS[c] if isinstance(c, int) else c for c in changed_labels
    ]


def detect_changes(old: dict, new: dict) -> list:
    changed = []
    for label in LABELS:
        old_status = old.get(label, {}).get("status") if old else None
        if old_status and old_status != "unknown" and old_status != new[label]["status"]:
            changed.append(label)
    return changed


async def broadcast_to_dashboards(payload: dict):
    disconnected = []
    for client in dashboard_clients:
        try:
            await client.send_json(payload)
        except Exception:
            disconnected.append(client)
    for c in disconnected:
        if c in dashboard_clients:
            dashboard_clients.remove(c)


# ── Objective 1: Extension WebSocket (Per-Session Isolated) ──
@app.websocket("/ws/extension")
async def extension_ws(ws: WebSocket, vehicle_id: Optional[str] = Query(default=None)):
    """Receives frames from Chrome Extension with isolated per-session temporal state."""
    await ws.accept()
    if not _ensure_latest_weights():
        await ws.send_json({"error": "Model checkpoint not loaded; refusing random-weight inference."})
        await ws.close(code=1013)
        return

    session_id = vehicle_id or f"ext_{uuid.uuid4().hex[:8]}"
    detector = session_store.get_detector(session_id)
    detector.reset()
    print(f"Extension connected (session={session_id})")
    try:
        while True:
            b64_frame = await ws.receive_text()
            img = decode_image(b64_frame)
            t0 = asyncio.get_event_loop().time()
            new_pred, changed = run_smoothed_inference(img, session_id=session_id)
            infer_ms = round((asyncio.get_event_loop().time() - t0) * 1000.0, 2)
            session_store.set_latest(session_id, new_pred)
            session_store.set_latest("default", new_pred)
            img_src = b64_frame if b64_frame.startswith("data:") else f"data:image/jpeg;base64,{b64_frame}"
            payload = {
                "session_id": session_id,
                "predictions": new_pred,
                "changed_components": changed,
                "timestamp": asyncio.get_event_loop().time(),
                "inference_ms": infer_ms,
                "source": "extension",
                "image_b64": img_src,
            }
            await broadcast_to_dashboards(payload)
    except WebSocketDisconnect:
        session_store.remove_session(session_id)
        print(f"Extension disconnected (session={session_id})")


# ── Objective 1: Dashboard WebSocket ─────────────────────────
@app.websocket("/ws/dashboard")
async def dashboard_ws(ws: WebSocket):
    """Sends predictions to dashboard frontend."""
    await ws.accept()
    dashboard_clients.append(ws)
    await ws.send_json({
        "predictions": session_store.get_latest("default"),
        "changed_components": [],
        "timestamp": 0,
    })
    try:
        while True:
            await asyncio.sleep(30)
            await ws.send_json({"ping": True})
    except (WebSocketDisconnect, Exception):
        if ws in dashboard_clients:
            dashboard_clients.remove(ws)


# ── Objective 1: Direct Image Inspection Endpoint ─────────────
class InspectRequest(BaseModel):
    image_b64: str
    filename: str = ""
    vehicle_id: str = "default"


@app.post("/api/cnn/predict")
async def cnn_predict(req: InspectRequest):
    _require_model_ready()
    try:
        img = decode_image(req.image_b64)
        t0 = asyncio.get_event_loop().time()
        pred = run_cnn_inference(img)
        infer_ms = round((asyncio.get_event_loop().time() - t0) * 1000.0, 2)
        prev = session_store.get_latest(req.vehicle_id)
        changed = detect_changes(prev, pred)
        session_store.set_latest(req.vehicle_id, pred)

        gt = None
        angle = None
        elevation = None
        if req.filename:
            ann_file = ROOT_DIR / "dataset" / "raw" / "annotations.json"
            if ann_file.exists():
                with open(ann_file, encoding="utf-8") as f:
                    anns = json.load(f)
                fname_only = Path(req.filename).name
                for item in anns:
                    if Path(item["file"]).name == fname_only:
                        gt = item["labels"]
                        angle = item.get("angle", 0)
                        elevation = item.get("elevation", "mid")
                        break

        return {
            "success": True,
            "vehicle_id": req.vehicle_id,
            "sample_file": req.filename or "uploaded_frame.jpg",
            "angle": angle,
            "elevation": elevation,
            "ground_truth": gt,
            "predictions": pred,
            "changed_components": changed,
            "inference_ms": infer_ms,
            "roi_norm": list(ROI_BOX_NORM),
        }
    except HTTPException:
        raise
    except Exception as e:
        return {"success": False, "error": str(e)}


# ── Objective 2: VLM Endpoint ─────────────────────────────────
class ImageRequest(BaseModel):
    image_b64: str


@app.post("/api/vlm/describe")
async def vlm_describe(req: ImageRequest):
    try:
        img = decode_image(req.image_b64)
        description = run_vlm_inference(img)
        return {"description": description, "success": True}
    except HTTPException:
        raise
    except Exception as e:
        return {"description": f"Error: {str(e)}", "success": False}


def run_vlm_inference(img: Image.Image) -> str:
    try:
        from vlm_module import describe_car_state
        return describe_car_state(img)
    except ImportError:
        pred = run_cnn_inference(img)
        name_map = {
            "front_left_door": "front left door",
            "front_right_door": "front right door",
            "rear_left_door": "rear left door",
            "rear_right_door": "rear right door",
            "hood": "hood",
        }
        parts = [f"{name_map[label]} is {result['status']}" for label, result in pred.items()]
        return "The car has the following states: " + ", ".join(parts) + "."


# ── Objective 3: Visual Grounding Endpoint ────────────────────
class GroundingRequest(BaseModel):
    image_b64: str
    prompt: str


@app.post("/api/grounding/locate")
async def grounding_locate(req: GroundingRequest):
    try:
        img = decode_image(req.image_b64)
        annotated_b64, boxes, labels = run_grounding_inference(img, req.prompt)
        return {"annotated_image": annotated_b64, "boxes": boxes, "detected_labels": labels, "success": True}
    except Exception as e:
        return {"success": False, "error": str(e)}


_grounding_model = None


def get_grounding_model():
    global _grounding_model
    if _grounding_model is None:
        from groundingdino.util.inference import load_model

        config_path = ROOT_DIR / "groundingdino" / "config" / "GroundingDINO_SwinT_OGC.py"
        if not config_path.exists():
            try:
                import groundingdino  # type: ignore
                pkg_dir = Path(groundingdino.__file__).resolve().parent
                candidate = pkg_dir / "config" / "GroundingDINO_SwinT_OGC.py"
                if candidate.exists():
                    config_path = candidate
            except Exception:
                config_path = Path("groundingdino/config/GroundingDINO_SwinT_OGC.py")

        weights_path = ROOT_DIR / "weights" / "groundingdino_swint_ogc.pth"
        if not weights_path.exists():
            weights_path = Path("weights/groundingdino_swint_ogc.pth")

        _grounding_model = load_model(str(config_path), str(weights_path))
    return _grounding_model


def run_grounding_inference(img: Image.Image, prompt: str):
    import cv2
    from groundingdino.util.inference import annotate, predict

    img_np = np.array(img)
    prompt_clean = prompt.strip().rstrip(".") + " ."
    model = get_grounding_model()

    boxes, logits, phrases = predict(
        model=model,
        image=torch.from_numpy(img_np).permute(2, 0, 1).float() / 255.0,
        caption=prompt_clean,
        box_threshold=0.35,
        text_threshold=0.25,
    )

    annotated = annotate(image_source=img_np, boxes=boxes, logits=logits, phrases=phrases)
    _, buffer = cv2.imencode(".jpg", annotated)
    b64 = base64.b64encode(buffer).decode("utf-8")
    return b64, boxes.tolist(), phrases


# ── Health Check & Live Demo Simulator ───────────────────────
@app.get("/health")
def health():
    ready = _ensure_latest_weights()
    return {
        "status": "ok" if ready else "degraded",
        "ready": ready,
        "device": DEVICE,
        "dashboard_clients": len(dashboard_clients),
        "active_extension_sessions": session_store.active_sessions,
        "model_loaded": ready,
    }


_demo_cursor = 0


@app.post("/api/demo/sample")
async def demo_sample(direction: str = "next", elevation: str = "all", vehicle_id: str = "simulator"):
    """
    Feeds a real 3D car sample from dataset/raw through the PA-SCAN pipeline,
    broadcasts the prediction over /ws/dashboard, and returns high-clarity preview + ground truth.
    """
    global _demo_cursor
    _require_model_ready()

    raw_dir = ROOT_DIR / "dataset" / "raw"
    ann_file = raw_dir / "annotations.json"
    if not ann_file.exists():
        return {"success": False, "error": "dataset/raw/annotations.json not found"}

    with open(ann_file, encoding="utf-8") as f:
        anns = json.load(f)

    elev_filter = elevation.strip().lower()
    if elev_filter in ("mid", "high", "top"):
        filtered = [a for a in anns if str(a.get("elevation", "mid")).lower() == elev_filter]
        if filtered:
            anns = filtered

    step = -1 if direction.strip().lower() == "prev" else 1
    idx = (_demo_cursor * 19) % len(anns)
    _demo_cursor = (_demo_cursor + step) % max(len(anns), 1)
    item = anns[idx]
    img_path = raw_dir / Path(item["file"]).name
    img = Image.open(img_path).convert("RGB")

    t0 = asyncio.get_event_loop().time()
    pred = run_cnn_inference(img)
    infer_ms = round((asyncio.get_event_loop().time() - t0) * 1000.0, 2)
    prev = session_store.get_latest(vehicle_id)
    changed = detect_changes(prev, pred)
    session_store.set_latest(vehicle_id, pred)
    session_store.set_latest("default", pred)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=95)
    b64_img = "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")

    payload = {
        "session_id": vehicle_id,
        "predictions": pred,
        "changed_components": changed,
        "timestamp": asyncio.get_event_loop().time(),
        "inference_ms": infer_ms,
        "source": "simulator",
        "sample_file": Path(item["file"]).name,
        "angle": item.get("angle", 0),
        "elevation": item.get("elevation", "mid"),
        "ground_truth": item["labels"],
    }
    await broadcast_to_dashboards(payload)

    return {
        "success": True,
        "sample_file": Path(item["file"]).name,
        "angle": item.get("angle", 0),
        "elevation": item.get("elevation", "mid"),
        "ground_truth": item["labels"],
        "predictions": pred,
        "changed_components": changed,
        "inference_ms": infer_ms,
        "roi_norm": list(ROI_BOX_NORM),
        "image_b64": b64_img,
    }


# Serve frontend static files at root (must be declared after API routes)
FRONTEND_DIR = ROOT_DIR / "frontend"
if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
