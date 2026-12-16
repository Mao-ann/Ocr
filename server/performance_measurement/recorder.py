from __future__ import annotations

import csv
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict


class ServerMetricsRecorder:
    FIELDNAMES = [
        "timestamp_utc",
        "request_id",
        "mode",
        "image_name",
        "image_width",
        "image_height",
        "upload_bytes",
        "box_count",
        "server_decode_ms",
        "server_pre_ms",
        "server_det_ms",
        "server_crop_ms",
        "server_cls_ms",
        "server_rec_ms",
        "server_post_ms",
        "server_total_ms",
    ]

    def __init__(self, csv_path: Path) -> None:
        self.csv_path = Path(csv_path)
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        if not self.csv_path.exists():
            with self.csv_path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writeheader()

    def record(self, row: Dict[str, Any]) -> None:
        payload = {k: row.get(k, "") for k in self.FIELDNAMES}
        if not payload["timestamp_utc"]:
            payload["timestamp_utc"] = datetime.now(timezone.utc).isoformat()
        with self._lock:
            with self.csv_path.open("a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
                writer.writerow(payload)
