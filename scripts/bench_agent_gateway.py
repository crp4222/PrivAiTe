"""Replay the public privaite-bench agent fixture against a local capturing transport.

Run each profile in a fresh process. The ASGI client and captured HTTP request
are in memory; timings include request admission, real detection, JSON relay
and restore. No remote inference, user traffic or provider credentials.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import httpx

from privaite.app import create_app
from privaite.config.schema import PrivAiTeConfig

MARKER = "gateway.check@example.com"
STRICT_POLICY = {
    "system": "sanitize",
    "instructions": "sanitize",
    "tool_definitions": "block_only",
    "opaque_content": "reject",
    "unknown_fields": "reject",
}


async def bench(opts: argparse.Namespace) -> dict:
    doc = (opts.fixture / "README.md").read_text()
    keys = [
        f"synthetic-tenant-{i}" for i in range(math.ceil(opts.sessions / opts.sessions_per_tenant))
    ]
    os.environ["PRIVAITE_GATEWAY_KEYS"] = ",".join(keys)
    gateway = {"enabled": True}
    if opts.profile == "enterprise":
        gateway.update(
            mode="enterprise",
            content_policy=STRICT_POLICY,
            max_concurrent_requests=opts.sessions,
            requests_per_minute=10000,
        )
    cfg = PrivAiTeConfig.model_validate(
        {
            "server": {"host": "127.0.0.1"},
            "gateway": gateway,
            "pii": {
                "preset": opts.preset,
                "detection_cache": {
                    "enabled": opts.cache,
                    **({"scope": opts.scope} if opts.profile == "enterprise" else {}),
                },
                "detectors": {"presidio": {"languages": ["en"]}},
                "max_concurrent_detections": opts.detection_workers,
            },
            "logging": {"level": "error"},
        }
    )
    app = create_app(cfg)
    latencies: list[float] = []
    statuses: Counter = Counter()
    requests = exposed = header_leaks = 0

    def capture(req: httpx.Request) -> httpx.Response:
        nonlocal requests, exposed, header_leaks
        requests += 1
        exposed += MARKER.encode() in req.content
        header_leaks += "x-privaite-key" in req.headers or "x-privaite-session" in req.headers
        return httpx.Response(200, json={"output": []})

    async with app.router.lifespan_context(app):
        cache = app.state.pii_engine._cache
        initial_hits, initial_misses = (cache.hits, cache.misses) if cache is not None else (0, 0)
        await app.state.gateway_client.aclose()
        app.state.gateway_client = httpx.AsyncClient(transport=httpx.MockTransport(capture))
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://local") as client:

            async def session(index: int) -> None:
                # Each turn appends a new tool output and resends the growing prefix.
                history = [{"role": "user", "content": doc}]
                if opts.shared_tool:
                    history = [{"type": "function_call_output", "call_id": "read", "output": doc}]
                headers = {"authorization": f"Bearer synthetic-provider-{index}"}
                if opts.profile == "enterprise":
                    headers.update(
                        {
                            "x-privaite-key": keys[index // opts.sessions_per_tenant],
                            "x-privaite-session": str(index),
                        }
                    )
                for turn in range(opts.turns):
                    history.append(
                        {
                            "type": "function_call_output",
                            "call_id": f"call_{turn}",
                            "output": f"Ticket {index}-{turn} for {MARKER}",
                        }
                    )
                    start = time.perf_counter()
                    resp = await client.post(
                        "/v1/responses",
                        headers=headers,
                        json={
                            "model": "local",
                            "instructions": f"Send reports to {MARKER}",
                            "input": history,
                        },
                    )
                    latencies.append((time.perf_counter() - start) * 1000)
                    statuses[resp.status_code] += 1

            start = time.perf_counter()
            await asyncio.gather(*(session(i) for i in range(opts.sessions)))
            elapsed = time.perf_counter() - start
        hits, misses = (
            (cache.hits - initial_hits, cache.misses - initial_misses)
            if cache is not None
            else (0, 0)
        )
    latencies.sort()

    def percentile(q: float) -> float:
        return round(latencies[math.ceil(q * len(latencies)) - 1], 1)

    return {
        "profile": opts.profile,
        "preset": opts.preset,
        "sessions": opts.sessions,
        "tenants": len(keys),
        "scope": opts.scope if opts.profile == "enterprise" else "legacy",
        "turns": opts.turns,
        "cache": opts.cache,
        "statuses": dict(statuses),
        "provider_requests": requests,
        "bodies_with_marker": exposed,
        "requests_with_local_headers": header_leaks,
        "hits": hits,
        "misses": misses,
        "p50_ms": percentile(0.5),
        "p95_ms": percentile(0.95),
        "p99_ms": percentile(0.99),
        "requests_per_second": round(len(latencies) / elapsed, 2),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--sessions", type=int, default=10)
    parser.add_argument("--sessions-per-tenant", type=int, default=1)
    parser.add_argument("--scope", choices=["session", "segments", "tenant"], default="session")
    parser.add_argument("--shared-tool", action="store_true")
    parser.add_argument("--turns", type=int, default=5)
    parser.add_argument("--detection-workers", type=int, default=2)
    parser.add_argument("--profile", choices=["legacy", "enterprise"], default="enterprise")
    parser.add_argument("--preset", default="light")
    parser.add_argument("--cache", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()
    if min(args.sessions, args.turns, args.detection_workers, args.sessions_per_tenant) < 1:
        parser.error("sessions, turns and detection-workers must be positive")
    result = asyncio.run(bench(args))
    print(json.dumps(result))
    if result["provider_requests"] != args.sessions * args.turns or (
        args.profile == "enterprise"
        and (result["bodies_with_marker"] or result["requests_with_local_headers"])
    ):
        raise SystemExit(1)
