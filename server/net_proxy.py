from __future__ import annotations

import asyncio
import threading
import time
from dataclasses import dataclass
from typing import List


@dataclass(frozen=True)
class NetworkProfile:
    port: int
    name: str
    bandwidth_mbps: float
    rtt_ms: float


# Aligned with docs/实验数据记录模板.md Section 4 (N1 / N2 / N3)
DEFAULT_PROFILES: List[NetworkProfile] = [
    NetworkProfile(port=8001, name="N1", bandwidth_mbps=20.0, rtt_ms=20.0),
    NetworkProfile(port=8002, name="N2", bandwidth_mbps=5.0, rtt_ms=80.0),
    NetworkProfile(port=8003, name="N3", bandwidth_mbps=1.0, rtt_ms=200.0),
]


async def _pipe_throttled(
    reader: asyncio.StreamReader,
    writer: asyncio.StreamWriter,
    bytes_per_sec: float,
    one_way_delay_sec: float,
    chunk_size: int = 8192,
) -> None:
    """
    Deadline-paced TCP stream throttler.
    Tracks cumulative bytes per burst instead of sleeping per chunk so high rates
    like 20 Mbps remain accurate under Windows ~15.6 ms timer granularity.
    """
    last_activity = 0.0
    burst_start = 0.0
    burst_bytes = 0
    try:
        while True:
            data = await reader.read(chunk_size)
            if not data:
                break
            now = time.perf_counter()
            if last_activity == 0.0 or (now - last_activity > 0.05):
                if one_way_delay_sec > 0:
                    await asyncio.sleep(one_way_delay_sec)
                burst_start = time.perf_counter()
                burst_bytes = 0

            burst_bytes += len(data)
            if bytes_per_sec > 0:
                expected_elapsed = burst_bytes / bytes_per_sec
                actual_elapsed = time.perf_counter() - burst_start
                sleep_needed = expected_elapsed - actual_elapsed
                if sleep_needed >= 0.012:
                    await asyncio.sleep(sleep_needed)

            writer.write(data)
            await writer.drain()
            last_activity = time.perf_counter()
    except (ConnectionResetError, BrokenPipeError, asyncio.CancelledError, OSError):
        pass
    finally:
        try:
            writer.write_eof()
        except Exception:
            pass


async def _handle_client(
    client_reader: asyncio.StreamReader,
    client_writer: asyncio.StreamWriter,
    target_host: str,
    target_port: int,
    profile: NetworkProfile,
) -> None:
    try:
        server_reader, server_writer = await asyncio.open_connection(target_host, target_port)
    except OSError:
        client_writer.close()
        return

    bytes_per_sec = (profile.bandwidth_mbps * 1_000_000.0) / 8.0
    one_way_delay = (profile.rtt_ms / 1000.0) / 2.0

    t1 = asyncio.create_task(
        _pipe_throttled(client_reader, server_writer, bytes_per_sec, one_way_delay)
    )
    t2 = asyncio.create_task(
        _pipe_throttled(server_reader, client_writer, bytes_per_sec, one_way_delay)
    )
    await asyncio.gather(t1, t2, return_exceptions=True)
    for w in (client_writer, server_writer):
        try:
            w.close()
            await w.wait_closed()
        except Exception:
            pass


async def _serve_profiles(target_host: str, target_port: int, profiles: List[NetworkProfile]) -> None:
    servers = []
    for p in profiles:
        srv = await asyncio.start_server(
            lambda r, w, prof=p: _handle_client(r, w, target_host, target_port, prof),
            host="0.0.0.0",
            port=p.port,
        )
        servers.append(srv)
    await asyncio.gather(*(s.serve_forever() for s in servers))


def start_throttle_proxies_in_background(
    target_port: int = 8000, profiles: List[NetworkProfile] = DEFAULT_PROFILES
) -> threading.Thread:
    def _runner() -> None:
        asyncio.run(_serve_profiles("127.0.0.1", target_port, profiles))

    thread = threading.Thread(target=_runner, name="net-throttle-proxy", daemon=True)
    thread.start()
    return thread
