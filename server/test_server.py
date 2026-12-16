from __future__ import annotations

import io
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw, ImageFont

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.service_api.app import app


def make_test_image_bytes() -> bytes:
    img = Image.new("RGB", (960, 420), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    font_candidates = [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\simsun.ttc",
        r"C:\Windows\Fonts\arial.ttf",
    ]
    font = None
    for path in font_candidates:
        if Path(path).exists():
            font = ImageFont.truetype(path, 38)
            break
    if font is None:
        font = ImageFont.load_default()

    draw.text((60, 60), "软件体系架构 OCR P1 测试", fill=(0, 0, 0), font=font)
    draw.text((60, 160), "Computation Partitioning 2026", fill=(0, 0, 0), font=font)
    draw.text((60, 260), "华南理工大学 Android 云端识别", fill=(0, 0, 0), font=font)

    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def main() -> None:
    img_bytes = make_test_image_bytes()
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200, r_health.text
        print("GET /health ->", r_health.json())

        # Test P1: /ocr/full
        r_p1 = client.post(
            "/ocr/full",
            files={"image": ("test_sample.jpg", img_bytes, "image/jpeg")},
            data={
                "request_id": "selftest-p1",
                "padding": "50",
                "max_side_len": "1024",
                "do_angle": "false",
            },
        )
        assert r_p1.status_code == 200, r_p1.text
        body_p1 = r_p1.json()
        print("POST /ocr/full (P1) -> text:", repr(body_p1["text"]))
        print("  timings:", json.dumps(body_p1["timings"], ensure_ascii=False))
        assert body_p1["box_count"] >= 1

        # Build cropped text regions from P1 boxes and test P2: /ocr/recognize
        arr = np.frombuffer(img_bytes, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        crop_files = []
        for idx, blk in enumerate(body_p1["blocks"]):
            pts = np.array(blk["box"], dtype=np.int32)
            x1, y1 = np.clip(pts[:, 0].min(), 0, bgr.shape[1] - 1), np.clip(pts[:, 1].min(), 0, bgr.shape[0] - 1)
            x2, y2 = np.clip(pts[:, 0].max(), 0, bgr.shape[1]), np.clip(pts[:, 1].max(), 0, bgr.shape[0])
            crop = bgr[y1:y2, x1:x2]
            ok, enc = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 90])
            assert ok
            crop_files.append(("crops", (f"crop_{idx}.jpg", enc.tobytes(), "image/jpeg")))

        r_p2 = client.post(
            "/ocr/recognize",
            files=crop_files,
            data={
                "request_id": "selftest-p2",
                "image_name": "test_sample.jpg",
                "image_width": "960",
                "image_height": "420",
                "do_angle": "false",
            },
        )
        assert r_p2.status_code == 200, r_p2.text
        body_p2 = r_p2.json()
        print("POST /ocr/recognize (P2) -> text:", repr(body_p2["text"]))
        print("  timings:", json.dumps(body_p2["timings"], ensure_ascii=False))
        assert body_p2["box_count"] == body_p1["box_count"]
        print("\n[PASS] Server P1 + P2 OCR self-test succeeded!")


if __name__ == "__main__":
    main()
