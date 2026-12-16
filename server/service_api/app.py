from __future__ import annotations

import os
import time
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import List, Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse, Response

from server.ocr_engine import OcrEngineServer, OcrRunConfig
from server.performance_measurement import ServerMetricsRecorder

SERVER_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = Path(os.environ.get("OCR_MODEL_DIR", str(SERVER_ROOT / "models")))
LOG_CSV_PATH = Path(
    os.environ.get("OCR_SERVER_LOG_CSV", str(SERVER_ROOT / "logs" / "server_metrics.csv"))
)
NUM_THREADS = int(os.environ.get("OCR_NUM_THREADS", "4"))

ocr_engine: Optional[OcrEngineServer] = None
metrics_recorder: Optional[ServerMetricsRecorder] = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global ocr_engine, metrics_recorder
    metrics_recorder = ServerMetricsRecorder(LOG_CSV_PATH)
    ocr_engine = OcrEngineServer(model_dir=MODEL_DIR, num_threads=NUM_THREADS)
    warmup_ms = ocr_engine.warmup(loops=1)
    print(
        f"[OCR Server] Loaded PP-OCRv5 ONNX models from {MODEL_DIR} "
        f"(CPU threads={NUM_THREADS}, warmup={warmup_ms} ms)"
    )
    yield


app = FastAPI(
    title="Mobile OCR Computation Partitioning Server (P1)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
async def health():
    return {
        "status": "ok",
        "model": "PP-OCRv5-mobile-onnx",
        "num_threads": NUM_THREADS,
        "ready": ocr_engine is not None,
    }


@app.get("/net/download")
async def net_download(size_kb: int = 512):
    """Fixed-size binary payload for downlink bandwidth calibration."""
    clamped_kb = max(16, min(size_kb, 4096))
    return Response(content=b"0" * (clamped_kb * 1024), media_type="application/octet-stream")


@app.post("/net/upload")
async def net_upload(request: Request):
    """Receives raw binary payload for uplink bandwidth calibration."""
    data = await request.body()
    return {"received_bytes": len(data)}


@app.post("/ocr/warmup")
async def warmup(loops: int = Form(2)):
    if ocr_engine is None:
        raise HTTPException(status_code=503, detail="OCR engine not initialized")
    ms = ocr_engine.warmup(loops=max(1, min(loops, 10)))
    return {"status": "ok", "loops": loops, "warmup_ms": ms}


@app.post("/ocr/full")
async def ocr_full(
    image: UploadFile = File(...),
    request_id: Optional[str] = Form(None),
    padding: int = Form(50),
    max_side_len: int = Form(1024),
    box_score_thresh: float = Form(0.5),
    box_thresh: float = Form(0.3),
    un_clip_ratio: float = Form(1.6),
    do_angle: bool = Form(False),
    most_angle: bool = Form(True),
):
    """
    P1 (Full Cloud Execution) endpoint.
    Accepts an uploaded image via multipart/form-data, executes M1-M5 OCR on server CPU,
    and returns recognized text along with per-stage server timing metrics.
    """
    if ocr_engine is None or metrics_recorder is None:
        raise HTTPException(status_code=503, detail="OCR engine not initialized")

    req_id = request_id or uuid.uuid4().hex[:12]
    t_req_start = time.perf_counter()
    image_bytes = await image.read()
    upload_bytes = len(image_bytes)
    if upload_bytes == 0:
        raise HTTPException(status_code=400, detail="Uploaded image is empty")

    cfg = OcrRunConfig(
        padding=padding,
        max_side_len=max_side_len,
        box_score_thresh=box_score_thresh,
        box_thresh=box_thresh,
        un_clip_ratio=un_clip_ratio,
        do_angle=do_angle,
        most_angle=most_angle,
    )

    try:
        result = ocr_engine.run_full_from_bytes(image_bytes, cfg)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t_resp_encode_start = time.perf_counter()
    timings_dict = result.timings.to_dict()
    # Include async body read + response prep in total server processing time
    server_request_total_ms = round((time.perf_counter() - t_req_start) * 1000.0, 3)
    timings_dict["server_request_total_ms"] = server_request_total_ms

    payload = {
        "request_id": req_id,
        "mode": "P1",
        "model": result.model_version,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "upload_bytes": upload_bytes,
        "box_count": result.box_count,
        "text": result.text,
        "blocks": [
            {
                "box": b.box,
                "box_score": b.box_score,
                "angle_index": b.angle_index,
                "angle_score": b.angle_score,
                "text": b.text,
                "crnn_time_ms": b.crnn_time_ms,
            }
            for b in result.blocks
        ],
        "timings": timings_dict,
    }
    payload["timings"]["server_resp_build_ms"] = round(
        (time.perf_counter() - t_resp_encode_start) * 1000.0, 3
    )

    metrics_recorder.record(
        {
            "request_id": req_id,
            "mode": "P1",
            "image_name": image.filename or "upload.jpg",
            "image_width": result.image_width,
            "image_height": result.image_height,
            "upload_bytes": upload_bytes,
            "box_count": result.box_count,
            **result.timings.to_dict(),
        }
    )

    return JSONResponse(content=payload)


@app.post("/ocr/recognize")
async def ocr_recognize_crops(
    crops: List[UploadFile] = File(default=[]),
    request_id: Optional[str] = Form(None),
    image_name: str = Form("hybrid_crops"),
    image_width: int = Form(0),
    image_height: int = Form(0),
    do_angle: bool = Form(False),
    most_angle: bool = Form(True),
):
    """
    P2 (Hybrid Execution) endpoint.
    Accepts cropped text-region images produced on the mobile device,
    runs server-side recognition (M4) + postprocessing (M5), and returns text & stage timings.
    """
    if ocr_engine is None or metrics_recorder is None:
        raise HTTPException(status_code=503, detail="OCR engine not initialized")

    req_id = request_id or uuid.uuid4().hex[:12]
    t_req_start = time.perf_counter()

    crop_bytes_list: List[bytes] = []
    for f in crops:
        data = await f.read()
        if data:
            crop_bytes_list.append(data)
    upload_bytes = sum(len(b) for b in crop_bytes_list)

    try:
        result = ocr_engine.run_recognize_crops_from_bytes(
            crop_bytes_list=crop_bytes_list,
            do_angle=do_angle,
            most_angle=most_angle,
            image_width=image_width,
            image_height=image_height,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    t_resp_encode_start = time.perf_counter()
    timings_dict = result.timings.to_dict()
    server_request_total_ms = round((time.perf_counter() - t_req_start) * 1000.0, 3)
    timings_dict["server_request_total_ms"] = server_request_total_ms

    payload = {
        "request_id": req_id,
        "mode": "P2",
        "model": result.model_version,
        "image_width": result.image_width,
        "image_height": result.image_height,
        "upload_bytes": upload_bytes,
        "box_count": result.box_count,
        "text": result.text,
        "blocks": [
            {
                "angle_index": b.angle_index,
                "angle_score": b.angle_score,
                "text": b.text,
                "crnn_time_ms": b.crnn_time_ms,
            }
            for b in result.blocks
        ],
        "timings": timings_dict,
    }
    payload["timings"]["server_resp_build_ms"] = round(
        (time.perf_counter() - t_resp_encode_start) * 1000.0, 3
    )

    metrics_recorder.record(
        {
            "request_id": req_id,
            "mode": "P2",
            "image_name": image_name,
            "image_width": result.image_width,
            "image_height": result.image_height,
            "upload_bytes": upload_bytes,
            "box_count": result.box_count,
            **result.timings.to_dict(),
        }
    )

    return JSONResponse(content=payload)
