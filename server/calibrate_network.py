from __future__ import annotations

import statistics
import sys
import time
import urllib.request
from pathlib import Path
from typing import List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.net_proxy import DEFAULT_PROFILES


def measure_rtt(base_url: str, count: int = 20) -> float:
    url = f"{base_url}/health"
    rtts: List[float] = []
    # 1 warmup
    with urllib.request.urlopen(url, timeout=10) as r:
        r.read()
    for _ in range(count):
        t0 = time.perf_counter()
        with urllib.request.urlopen(url, timeout=10) as r:
            r.read()
        rtts.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(rtts)


def measure_upload_mbps(base_url: str, size_kb: int = 512) -> float:
    url = f"{base_url}/net/upload"
    payload = b"1" * (size_kb * 1024)
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/octet-stream"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=30) as r:
        r.read()
    elapsed = max(1e-6, time.perf_counter() - t0)
    return (len(payload) * 8.0) / (elapsed * 1_000_000.0)


def measure_download_mbps(base_url: str, size_kb: int = 512) -> float:
    url = f"{base_url}/net/download?size_kb={size_kb}"
    t0 = time.perf_counter()
    with urllib.request.urlopen(url, timeout=30) as r:
        body = r.read()
    elapsed = max(1e-6, time.perf_counter() - t0)
    return (len(body) * 8.0) / (elapsed * 1_000_000.0)


def main() -> None:
    host = sys.argv[1] if len(sys.argv) > 1 else "127.0.0.1"
    targets: List[Tuple[str, int, str, str]] = [
        ("LAN", 8000, "direct", "direct"),
        *[(p.name, p.port, f"{p.rtt_ms:.0f} ms", f"{p.bandwidth_mbps:.0f} Mbps") for p in DEFAULT_PROFILES],
    ]

    print(f"Calibrating network profiles against host: {host}\n")
    print("| 档位 | 端口 | 配置 RTT | 配置带宽 | 实测 RTT 中位数 (ms) | 实测上行 (Mbps) | 实测下行 (Mbps) |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    for name, port, cfg_rtt, cfg_bw in targets:
        base_url = f"http://{host}:{port}"
        try:
            # Use smaller probe for N3 (1 Mbps) so it finishes in ~2s
            probe_kb = 256 if name == "N3" else 512
            rtt = measure_rtt(base_url, count=10 if name == "N3" else 20)
            up = measure_upload_mbps(base_url, size_kb=probe_kb)
            down = measure_download_mbps(base_url, size_kb=probe_kb)
            print(f"| {name} | {port} | {cfg_rtt} | {cfg_bw} | {rtt:.2f} | {up:.2f} | {down:.2f} |")
        except Exception as exc:
            print(f"| {name} | {port} | {cfg_rtt} | {cfg_bw} | ERROR: {exc} | - | - |")


if __name__ == "__main__":
    main()
