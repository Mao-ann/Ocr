from __future__ import annotations

import socket
import sys
from pathlib import Path

import uvicorn

# Ensure project root is on sys.path so `server.*` imports work regardless of CWD
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from server.net_proxy import DEFAULT_PROFILES, start_throttle_proxies_in_background


def _print_lan_ips(port: int) -> None:
    print("=" * 68)
    print("OCR Computation Partitioning Server (P1 + P2) Starting...")
    try:
        hostname = socket.gethostname()
        _, _, ips = socket.gethostbyname_ex(hostname)
        lan_ips = [ip for ip in ips if not ip.startswith("127.")]
    except OSError:
        lan_ips = []
    display_ip = lan_ips[0] if lan_ips else "127.0.0.1"
    if lan_ips:
        print("Detected LAN IPs:", ", ".join(lan_ips))
    print("-" * 68)
    print("Available Experiment Network Endpoints (aligned with 实验数据记录模板.md):")
    print(f"  [LAN]  http://{display_ip}:{port}   (Direct LAN, no throttle)")
    for prof in DEFAULT_PROFILES:
        print(
            f"  [{prof.name:3s}]  http://{display_ip}:{prof.port}   "
            f"(Throttled: {prof.bandwidth_mbps:.0f} Mbps, RTT +{prof.rtt_ms:.0f} ms)"
        )
    print("=" * 68)


if __name__ == "__main__":
    port = 8000
    start_throttle_proxies_in_background(target_port=port, profiles=DEFAULT_PROFILES)
    _print_lan_ips(port)
    uvicorn.run(
        "server.service_api.app:app",
        host="0.0.0.0",
        port=port,
        reload=False,
        workers=1,
    )
