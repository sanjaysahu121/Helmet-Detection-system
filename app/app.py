import csv
import io
import json
import os
import shutil
import threading
import time
import uuid
import platform

if platform.system() == "Windows":
    import winsound
else:
    winsound = None
from datetime import datetime

import cv2
import torch
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse
from pydantic import BaseModel
from ultralytics import YOLO

try:
    from app.db import HelmetMongoStore
except Exception:
    HelmetMongoStore = None

# ---------------- PATHS & CONFIGURATION ----------------
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(PROJECT_ROOT, "model", "best.pt")
ALERT_SOUND_PATH = os.path.join(PROJECT_ROOT, "alert.wav")
UPLOAD_DIR = os.path.join(PROJECT_ROOT, "app", "uploads")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "app", "results")
VIOLATIONS_DIR = os.path.join(RESULTS_DIR, "violations")
VIDEO_FEED_DIR = os.path.join(PROJECT_ROOT, "video_feed")
TEMPLATES_DIR = os.path.join(PROJECT_ROOT, "app", "templates")
INDEX_HTML_PATH = os.path.join(TEMPLATES_DIR, "index.html")

for folder in (UPLOAD_DIR, RESULTS_DIR, VIOLATIONS_DIR, VIDEO_FEED_DIR, TEMPLATES_DIR):
    os.makedirs(folder, exist_ok=True)

ALLOWED_VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv"}
ACTIVE_DEVICE = 0 if torch.cuda.is_available() else "cpu"

db_store = None
if HelmetMongoStore is not None:
    try:
        db_store = HelmetMongoStore()
    except Exception:
        db_store = None

app = FastAPI(
    title="TRINETRA AI — YOLO26 Helmet Safety Surveillance",
    description="Real-time YOLO26 helmet detection, live camera feed, audio alerts, snapshot capture, and batch inference API",
)

try:
    model = YOLO(MODEL_PATH)
except Exception as err:
    raise RuntimeError(f"Could not load YOLO26 model from {MODEL_PATH}: {err}")


# ---------------- THREAD-SAFE TELEMETRY & LIVE STREAM STATE ----------------
state_lock = threading.Lock()
stream_lock = threading.Lock()

telemetry = {
    "total_detections": 0,
    "helmet_detections": 0,
    "no_helmet_violations": 0,
    "live_frames_processed": 0,
    "snapshots_saved": 0,
    "last_alert_time": 0.0,
    "last_alert_display": "None",
    "violation_active": False,
    "inference_times_ms": [],
    "history": [],
    "alerts": [],
}

stream_control = {
    "running": False,
    "camera_index": 0,
    "record": True,
    "conf_threshold": 0.50,
    "alert_threshold": 0.70,
    "cooldown_sec": 5.0,
    "save_snapshots": True,
}

active_capture = {"cap": None, "writer": None}


class StreamConfig(BaseModel):
    camera_index: int = 0
    record: bool = True
    conf_threshold: float = 0.50
    alert_threshold: float = 0.70
    cooldown_sec: float = 5.0
    save_snapshots: bool = True


def _release_camera_resources() -> None:
    """Force-release active OpenCV VideoCapture and VideoWriter handles immediately."""
    with stream_lock:
        cap = active_capture.get("cap")
        writer = active_capture.get("writer")
        active_capture["cap"] = None
        active_capture["writer"] = None

    if writer is not None:
        try:
            writer.release()
        except Exception:
            pass

    if cap is not None:
        try:
            cap.release()
        except Exception:
            pass


def _is_no_helmet(label: str) -> bool:
    """Return True when class label indicates a missing helmet."""
    norm = (label or "").strip().lower().replace("-", "_").replace(" ", "_")
    return "no_helmet" in norm or norm.startswith("no")


def _trigger_alert_and_snapshot(
    annotated_bgr,
    max_viol_conf: float,
    source_label: str,
    cooldown_sec: float,
    save_snapshot: bool,
) -> bool:
    """Play alert.wav, store alert event, and capture violation snapshot after cooldown."""
    now = time.time()
    with state_lock:
        if (now - telemetry["last_alert_time"]) < cooldown_sec:
            return False
        telemetry["last_alert_time"] = now
        ts_clock = datetime.now().strftime("%H:%M:%S")
        telemetry["last_alert_display"] = ts_clock

    snap_filename = None
    if save_snapshot and annotated_bgr is not None:
        ts_file = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        snap_filename = f"violation_{ts_file}.jpg"
        snap_path = os.path.join(VIOLATIONS_DIR, snap_filename)
        if cv2.imwrite(snap_path, annotated_bgr):
            with state_lock:
                telemetry["snapshots_saved"] += 1

    if os.path.exists(ALERT_SOUND_PATH):
        try:
            winsound.PlaySound(
                ALERT_SOUND_PATH,
                winsound.SND_FILENAME | winsound.SND_ASYNC,
            )
        except Exception:
            pass

    alert_item = {
        "time": ts_clock,
        "source": source_label,
        "confidence": f"{max_viol_conf * 100:.1f}%",
        "snapshot_url": f"/download/violations/{snap_filename}" if snap_filename else None,
    }

    with state_lock:
        telemetry["alerts"].insert(0, alert_item)
        telemetry["alerts"] = telemetry["alerts"][:50]

    if db_store is not None:
        try:
            db_store.insert_violation_alert(alert_item)
        except Exception:
            pass

    return True


def _extract_and_record(
    pred_obj,
    source_mode: str,
    elapsed_ms: float,
    frame_idx: int | None = None,
) -> list[dict]:
    """Extract bounding boxes from YOLO26 output and update telemetry."""
    detections = []
    helmet_cnt = 0
    violation_cnt = 0

    if pred_obj.boxes is not None:
        for box in pred_obj.boxes:
            x1, y1, x2, y2 = map(float, box.xyxy[0])
            conf = float(box.conf[0])
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            is_viol = _is_no_helmet(label)

            if is_viol:
                violation_cnt += 1
            else:
                helmet_cnt += 1

            item = {
                "class_id": cls_id,
                "label": label,
                "status": "Violation" if is_viol else "Helmet",
                "confidence": round(conf, 3),
                "latency_ms": round(elapsed_ms, 1),
                "box": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            }
            if frame_idx is not None:
                item["frame"] = frame_idx
            detections.append(item)

    total_new = helmet_cnt + violation_cnt
    history_entry = None

    with state_lock:
        telemetry["inference_times_ms"].append(round(elapsed_ms, 1))
        if len(telemetry["inference_times_ms"]) > 300:
            telemetry["inference_times_ms"] = telemetry["inference_times_ms"][-300:]

        telemetry["total_detections"] += total_new
        telemetry["helmet_detections"] += helmet_cnt
        telemetry["no_helmet_violations"] += violation_cnt

        if total_new > 0:
            history_entry = {
                "Time": datetime.now().strftime("%H:%M:%S"),
                "Source": source_mode,
                "Total": total_new,
                "Helmet": helmet_cnt,
                "No Helmet": violation_cnt,
                "Latency (ms)": round(elapsed_ms, 1),
            }
            telemetry["history"].insert(0, history_entry)
            telemetry["history"] = telemetry["history"][:200]

    if history_entry is not None and db_store is not None:
        try:
            db_store.insert_detection_log(history_entry, detections)
        except Exception:
            pass

    return detections


# ---------------- FRONTEND & TELEMETRY ENDPOINTS ----------------
@app.get("/", response_class=HTMLResponse)
async def root():
    if not os.path.exists(INDEX_HTML_PATH):
        raise HTTPException(
            status_code=404,
            detail="index.html not found at app/templates/index.html",
        )
    with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/telemetry")
async def get_telemetry():
    with state_lock:
        total = telemetry["total_detections"]
        helmet = telemetry["helmet_detections"]
        viol = telemetry["no_helmet_violations"]
        latencies = telemetry["inference_times_ms"]
        avg_lat = round(sum(latencies) / len(latencies), 1) if latencies else 0.0
        est_fps = round(1000.0 / avg_lat, 1) if avg_lat > 0 else 0.0
        compliance = round((helmet / total) * 100.0, 1) if total > 0 else 0.0

        return {
            "device": "CUDA GPU (0)" if ACTIVE_DEVICE == 0 else "CPU",
            "model_name": os.path.basename(MODEL_PATH),
            "architecture": "YOLO26",
            "audio_ready": os.path.exists(ALERT_SOUND_PATH),
            "stream_running": stream_control["running"],
            "violation_active": telemetry["violation_active"],
            "total_detections": total,
            "helmet_detections": helmet,
            "no_helmet_violations": viol,
            "compliance_rate": compliance,
            "live_frames_processed": telemetry["live_frames_processed"],
            "snapshots_saved": telemetry["snapshots_saved"],
            "last_alert_display": telemetry["last_alert_display"],
            "avg_latency_ms": avg_lat,
            "throughput_fps": est_fps,
            "history": telemetry["history"],
            "alerts": telemetry["alerts"],
            "mongodb_connected": bool(db_store and db_store.is_ready()),
        }


@app.post("/api/telemetry/reset")
async def reset_telemetry():
    with state_lock:
        telemetry["total_detections"] = 0
        telemetry["helmet_detections"] = 0
        telemetry["no_helmet_violations"] = 0
        telemetry["live_frames_processed"] = 0
        telemetry["snapshots_saved"] = 0
        telemetry["last_alert_time"] = 0.0
        telemetry["last_alert_display"] = "None"
        telemetry["violation_active"] = False
        telemetry["inference_times_ms"] = []
        telemetry["history"] = []
        telemetry["alerts"] = []

    if db_store is not None:
        try:
            db_store.clear_all()
        except Exception:
            pass

    return {"status": "reset"}


@app.get("/api/export/{fmt}")
async def export_history(fmt: str, violations_only: bool = False):
    with state_lock:
        rows = list(telemetry["history"])
    if violations_only:
        rows = [r for r in rows if r.get("No Helmet", 0) > 0]

    if fmt.lower() == "json":
        payload = json.dumps(rows, indent=2).encode("utf-8")
        return StreamingResponse(
            io.BytesIO(payload),
            media_type="application/json",
            headers={"Content-Disposition": "attachment; filename=helmet_telemetry.json"},
        )

    buf = io.StringIO()
    fieldnames = ["Time", "Source", "Total", "Helmet", "No Helmet", "Latency (ms)"]
    writer = csv.DictWriter(buf, fieldnames=fieldnames)
    writer.writeheader()
    writer.writerows(rows)
    return StreamingResponse(
        io.BytesIO(buf.getvalue().encode("utf-8")),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=helmet_telemetry.csv"},
    )


# ---------------- LIVE WEBCAM STREAMING ENDPOINTS ----------------
@app.post("/api/stream/start")
async def start_stream(cfg: StreamConfig):
    stream_control["running"] = False
    _release_camera_resources()

    stream_control["camera_index"] = cfg.camera_index
    stream_control["record"] = cfg.record
    stream_control["conf_threshold"] = cfg.conf_threshold
    stream_control["alert_threshold"] = cfg.alert_threshold
    stream_control["cooldown_sec"] = cfg.cooldown_sec
    stream_control["save_snapshots"] = cfg.save_snapshots
    stream_control["running"] = True

    if db_store is not None:
        try:
            db_store.update_camera_status(cfg.camera_index, "Active")
        except Exception:
            pass

    return {"status": "started", "camera_index": cfg.camera_index}


@app.post("/api/stream/stop")
async def stop_stream():
    cam_idx = stream_control["camera_index"]
    stream_control["running"] = False
    _release_camera_resources()
    with state_lock:
        telemetry["violation_active"] = False

    if db_store is not None:
        try:
            db_store.update_camera_status(cam_idx, "Stopped")
        except Exception:
            pass

    return {"status": "stopped"}


def _mjpeg_generator():
    cam_idx = int(stream_control["camera_index"])
    cap = cv2.VideoCapture(cam_idx, cv2.CAP_DSHOW)
    writer = None

    if not cap.isOpened():
        stream_control["running"] = False
        cap.release()
        return

    fps = cap.get(cv2.CAP_PROP_FPS)
    if fps <= 0 or fps != fps:
        fps = 15.0

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if width <= 0 or height <= 0:
        width, height = 640, 480

    if stream_control["record"]:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        rec_path = os.path.join(VIDEO_FEED_DIR, f"webcam_live_{ts}.avi")
        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        writer = cv2.VideoWriter(rec_path, fourcc, fps, (width, height))

    with stream_lock:
        active_capture["cap"] = cap
        active_capture["writer"] = writer

    try:
        while stream_control["running"]:
            with stream_lock:
                cur_cap = active_capture.get("cap")
                cur_writer = active_capture.get("writer")
            if cur_cap is None or not cur_cap.isOpened():
                break

            ok, frame = cur_cap.read()
            if not ok or frame is None:
                break

            t0 = time.perf_counter()
            results = model.predict(
                source=frame,
                device=ACTIVE_DEVICE,
                conf=float(stream_control["conf_threshold"]),
                verbose=False,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0

            pred_obj = results[0]
            _extract_and_record(pred_obj, source_mode=f"CAM {cam_idx}", elapsed_ms=elapsed_ms)

            with state_lock:
                telemetry["live_frames_processed"] += 1

            annotated = pred_obj.plot()
            viol_detected = False
            max_viol_conf = 0.0

            if pred_obj.boxes is not None:
                for box in pred_obj.boxes:
                    cls_id = int(box.cls[0])
                    conf_val = float(box.conf[0])
                    label = model.names[cls_id]
                    if _is_no_helmet(label) and conf_val >= float(stream_control["alert_threshold"]):
                        viol_detected = True
                        if conf_val > max_viol_conf:
                            max_viol_conf = conf_val

            with state_lock:
                telemetry["violation_active"] = viol_detected

            if viol_detected:
                _trigger_alert_and_snapshot(
                    annotated_bgr=annotated,
                    max_viol_conf=max_viol_conf,
                    source_label=f"CAM {cam_idx}",
                    cooldown_sec=float(stream_control["cooldown_sec"]),
                    save_snapshot=bool(stream_control["save_snapshots"]),
                )

            if cur_writer is not None:
                out_frame = annotated
                if out_frame.shape[1] != width or out_frame.shape[0] != height:
                    out_frame = cv2.resize(out_frame, (width, height))
                try:
                    cur_writer.write(out_frame)
                except Exception:
                    break

            ok_enc, buffer = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
            if ok_enc:
                yield (
                    b"--frame\r\n"
                    b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                )
            time.sleep(0.01)
    finally:
        stream_control["running"] = False
        with state_lock:
            telemetry["violation_active"] = False
        _release_camera_resources()


@app.get("/video_feed")
async def video_feed():
    if not stream_control["running"]:
        raise HTTPException(status_code=400, detail="Stream is not started.")
    return StreamingResponse(
        _mjpeg_generator(),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ---------------- IMAGE & VIDEO INFERENCE ENDPOINTS ----------------
@app.post("/predict/")
async def predict(
    file: UploadFile = File(...),
    conf: float = Form(0.50),
):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="Only image files are supported.")

    file_id = str(uuid.uuid4())[:8]
    input_path = os.path.join(UPLOAD_DIR, f"{file_id}.jpg")
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    try:
        t0 = time.perf_counter()
        results = model.predict(
            source=input_path,
            device=ACTIVE_DEVICE,
            save=False,
            conf=conf,
            verbose=False,
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Inference failed: {err}")

    pred_obj = results[0]
    detections = _extract_and_record(pred_obj, source_mode="Image", elapsed_ms=elapsed_ms)

    annotated_img = pred_obj.plot()
    result_filename = f"{file_id}_result.jpg"
    result_path = os.path.join(RESULTS_DIR, result_filename)
    cv2.imwrite(result_path, annotated_img)

    return JSONResponse(
        {
            "filename": file.filename or f"{file_id}.jpg",
            "latency_ms": round(elapsed_ms, 1),
            "detections": detections,
            "result_url": f"/download/{result_filename}",
        }
    )


@app.post("/predict/video")
async def predict_video(
    file: UploadFile = File(...),
    conf: float = Form(0.50),
    frame_stride: int = Form(2),
):
    ext = os.path.splitext(file.filename or "")[1].lower()
    is_video_mime = bool(file.content_type and file.content_type.startswith("video/"))
    if not is_video_mime and ext not in ALLOWED_VIDEO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"Only video files are supported ({', '.join(sorted(ALLOWED_VIDEO_EXTENSIONS))})",
        )

    file_id = str(uuid.uuid4())[:8]
    safe_ext = ext if ext in ALLOWED_VIDEO_EXTENSIONS else ".mp4"
    input_path = os.path.join(UPLOAD_DIR, f"{file_id}{safe_ext}")
    with open(input_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result_filename = f"{file_id}_result.avi"
    result_path = os.path.join(RESULTS_DIR, result_filename)
    stride = max(1, min(int(frame_stride), 5))

    cap = None
    out = None
    all_detections = []
    frame_index = 0
    last_annotated = None

    try:
        cap = cv2.VideoCapture(input_path)
        if not cap.isOpened():
            raise HTTPException(status_code=400, detail="Could not open uploaded video file.")

        fps = cap.get(cv2.CAP_PROP_FPS)
        if fps <= 0 or fps != fps:
            fps = 15.0

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if width <= 0 or height <= 0:
            width, height = 640, 480

        fourcc = cv2.VideoWriter_fourcc(*"XVID")
        out = cv2.VideoWriter(result_path, fourcc, fps, (width, height))

        while True:
            success, frame = cap.read()
            if not success:
                break

            if frame_index % stride == 0:
                t0 = time.perf_counter()
                results = model.predict(
                    source=frame,
                    device=ACTIVE_DEVICE,
                    imgsz=640,
                    save=False,
                    conf=conf,
                    verbose=False,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                pred_obj = results[0]

                frame_dets = _extract_and_record(
                    pred_obj,
                    source_mode="Video",
                    elapsed_ms=elapsed_ms,
                    frame_idx=frame_index,
                )
                all_detections.extend(frame_dets)
                last_annotated = pred_obj.plot()

            out_frame = last_annotated if last_annotated is not None else frame
            if out_frame.shape[1] != width or out_frame.shape[0] != height:
                out_frame = cv2.resize(out_frame, (width, height))

            out.write(out_frame)
            frame_index += 1

    except HTTPException:
        raise
    except Exception as err:
        raise HTTPException(status_code=500, detail=f"Video inference failed: {err}")
    finally:
        if cap is not None:
            cap.release()
        if out is not None:
            out.release()

    return JSONResponse(
        {
            "filename": file.filename or f"{file_id}{safe_ext}",
            "frames_processed": frame_index,
            "detections": all_detections,
            "result_url": f"/download/{result_filename}",
        }
    )


# ---------------- DOWNLOAD ENDPOINTS ----------------
@app.get("/download/violations/{filename}")
async def download_violation_snapshot(filename: str):
    safe_name = os.path.basename(filename)
    path = os.path.join(VIOLATIONS_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Snapshot not found")
    return FileResponse(path, media_type="image/jpeg", filename=safe_name)


@app.get("/download/{filename}")
async def download_result(filename: str):
    safe_name = os.path.basename(filename)
    path = os.path.join(RESULTS_DIR, safe_name)
    if not os.path.exists(path):
        raise HTTPException(status_code=404, detail="Result not found")

    ext = os.path.splitext(safe_name)[1].lower()
    if ext == ".avi":
        media_type = "video/x-msvideo"
    elif ext == ".mp4":
        media_type = "video/mp4"
    else:
        media_type = "image/jpeg"

    return FileResponse(path, media_type=media_type, filename=safe_name)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app.app:app", host="127.0.0.1", port=8000, reload=True)