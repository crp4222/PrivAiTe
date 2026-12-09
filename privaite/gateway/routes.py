"""Gateway endpoints: scrub -> relay -> restore.

Opt-in routes that let agent CLIs (Claude Code, Codex) point their base URL at
PrivAiTe. The client's own provider token is relayed verbatim upstream; the
request is scrubbed under the same fail-closed policy as the OpenAI-compatible
endpoints, and the response (streaming or not) is restored before it reaches
the client. With PII off, or nothing detected, the relay is a pure passthrough
that streams without buffering.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import httpx
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

from privaite.api.dependencies import get_config, get_pii_engine, record_pii_stats
from privaite.api.pipeline import SSE_HEADERS, resolve_input
from privaite.config.schema import GatewayContentPolicy, GatewayUpstreamConfig, PrivAiTeConfig
from privaite.gateway.protocols import ANTHROPIC_MESSAGES, OPENAI_RESPONSES, ProtocolSpec
from privaite.gateway.relay import (
    forward_request_headers,
    passthrough_stream,
    relay_response_headers,
    send_upstream,
)
from privaite.gateway.restore import restore_sse_stream, restore_tree
from privaite.gateway.scrub import scrub_anthropic_request, scrub_responses_request
from privaite.gateway.tool_paths import ToolBoundary, read_bounded
from privaite.pii.engine import PIIEngine
from privaite.pii.mapping import PIIMapping
from privaite.utils.errors import openai_error

logger = logging.getLogger("privaite.gateway")

ScrubFn = Callable[
    [PIIEngine, dict[str, Any], GatewayContentPolicy | None],
    Awaitable[tuple[dict[str, Any], PIIMapping]],
]

_SECURE_HEADERS = (
    "authorization",
    "x-api-key",
    "anthropic-version",
    "anthropic-beta",
    "openai-beta",
    "chatgpt-account-id",
    "accept",
    "content-type",
    "user-agent",
)


def _relay_headers(request: Request, upstream: GatewayUpstreamConfig) -> list[tuple[str, str]]:
    allowed = upstream.forward_headers
    if allowed is None and get_config(request).gateway.mode != "legacy":
        allowed = list(_SECURE_HEADERS)
    return forward_request_headers(request.headers, allowed)


def build_gateway_router(config: PrivAiTeConfig) -> APIRouter | None:
    """The gateway routes, or None when gateway mode is disabled (the app is
    then byte-for-byte identical to a gateway-less build)."""
    if not config.gateway.enabled:
        return None
    router = APIRouter(tags=["gateway"])
    wiring: tuple[tuple[ProtocolSpec, GatewayUpstreamConfig, ScrubFn], ...] = (
        (ANTHROPIC_MESSAGES, config.gateway.anthropic, scrub_anthropic_request),
        (OPENAI_RESPONSES, config.gateway.openai_responses, scrub_responses_request),
    )
    for spec, upstream, scrub in wiring:
        for local_path, upstream_path in spec.routes:
            router.add_api_route(
                local_path,
                _make_handler(spec, upstream, upstream_path, scrub),
                methods=["POST"],
                response_model=None,
            )
    return router


def _make_handler(
    spec: ProtocolSpec, upstream: GatewayUpstreamConfig, upstream_path: str, scrub: ScrubFn
) -> Callable[[Request], Awaitable[Response]]:
    async def handler(request: Request) -> Response:
        return await _gateway_call(request, spec, upstream, upstream_path, scrub)

    handler.__name__ = f"gateway_{spec.name}{upstream_path.replace('/', '_')}"
    return handler


async def _gateway_call(
    request: Request,
    spec: ProtocolSpec,
    upstream: GatewayUpstreamConfig,
    upstream_path: str,
    scrub: ScrubFn,
) -> Response:
    config = get_config(request)
    engine = get_pii_engine(request)
    policy = getattr(request.state, "content_policy", config.gateway.content_policy)
    if engine is None and (
        policy != GatewayContentPolicy()
        or config.gateway.mode != "legacy"
        or config.gateway.tool_paths
        or config.gateway.code_privacy
    ):
        return openai_error("Privacy engine unavailable.", "server_error", 503)
    raw = await request.body()
    mapping: PIIMapping | None = None
    content = raw
    wants_stream = False

    if config.pii.enabled and engine is not None:
        try:
            body = json.loads(raw)
        except (ValueError, RecursionError):
            return openai_error("Request body must be valid JSON.", "invalid_request_error", 400)
        if not isinstance(body, dict):
            return openai_error("Request body must be a JSON object.", "invalid_request_error", 400)
        wants_stream = bool(body.get("stream"))

        async def _anonymize() -> tuple[dict[str, Any], PIIMapping]:
            scrubbed, new_mapping = await scrub(
                engine, body, policy if policy != GatewayContentPolicy() else None
            )
            record_pii_stats(request, new_mapping)
            return scrubbed, new_mapping

        # Fail closed: on a scrub error the request is rejected here and nothing
        # is forwarded (unless pii.on_error is the explicit "allow" opt-out, in
        # which case resolve_input hands back the raw body).
        payload, mapping, error = await resolve_input(True, body, _anonymize, config, logger)
        if error is not None:
            return error
        content = json.dumps(payload, ensure_ascii=False).encode()

    url = upstream.base_url.rstrip("/") + upstream_path
    headers = _relay_headers(request, upstream)
    upstream_resp = await send_upstream(
        request.app.state.gateway_client,
        url,
        request.url.query,
        headers,
        content,
        secure=config.gateway.mode != "legacy",
    )
    if isinstance(upstream_resp, JSONResponse):
        return upstream_resp

    content_type = upstream_resp.headers.get("content-type", "")
    is_stream = "text/event-stream" in content_type or (
        wants_stream and upstream_resp.status_code == 200
    )
    if (
        config.gateway.tool_paths
        and upstream_resp.is_success
        and upstream_path != "/messages/count_tokens"
    ):
        assert mapping is not None
        boundary = ToolBoundary(config.gateway.tool_paths, mapping, spec)
        try:
            data = await read_bounded(upstream_resp, config.gateway.max_tool_response_bytes)
            if is_stream:
                data = boundary.sse_response(data)
            else:
                data = boundary.json_response(data)
        except httpx.TimeoutException:
            return openai_error("Provider request timed out.", "timeout_error", 504, "timeout")
        except Exception:
            logger.warning("gateway tool response withheld")
            return openai_error(
                "Gateway withheld an unverified tool response.", "provider_error", 502
            )
        # The body has been decoded by httpx. The replay must not reapply the
        # upstream compression or reuse its original content length.
        upstream_resp = httpx.Response(
            upstream_resp.status_code,
            content=data,
            headers=relay_response_headers(upstream_resp.headers),
        )

    do_restore = (
        engine is not None
        and mapping is not None
        and not mapping.is_empty
        and config.pii.deanonymization.enabled
    )
    resp_headers = relay_response_headers(upstream_resp.headers)
    logger.info(
        "gateway %s -> %d (%s)",
        upstream_path,
        upstream_resp.status_code,
        "restore" if do_restore else "passthrough",
    )

    if not do_restore or engine is None or mapping is None:
        return StreamingResponse(
            passthrough_stream(upstream_resp),
            status_code=upstream_resp.status_code,
            headers=resp_headers,
        )

    # Trust the client's own `stream: true` over the response content-type: some
    # provider backends (the ChatGPT Codex backend) send an SSE body with no
    # text/event-stream content-type, and routing that into the JSON path would
    # relay it unrestored. Errors come back as JSON, so a non-200 always takes
    # the JSON path regardless of what was requested.
    if is_stream:
        return StreamingResponse(
            restore_sse_stream(upstream_resp, engine, mapping, spec),
            status_code=upstream_resp.status_code,
            headers={**resp_headers, **SSE_HEADERS},
        )

    try:
        data = await upstream_resp.aread()
    except httpx.TimeoutException:
        return openai_error("Provider request timed out.", "timeout_error", 504, "timeout")
    except httpx.HTTPError:
        return openai_error("Provider response interrupted.", "provider_error", 502)
    finally:
        await upstream_resp.aclose()
    try:
        parsed = json.loads(data)
    except ValueError:
        # Non-JSON body: placeholders cannot appear outside JSON text payloads
        # from these APIs, relay it unchanged.
        return Response(content=data, status_code=upstream_resp.status_code, headers=resp_headers)
    try:
        restored = restore_tree(engine, parsed, mapping, spec.skip_restore_types)
    except Exception:
        # Withhold the response rather than relay a half-restored body, and keep
        # the documented error shape: an unexpected restore failure used to reach
        # the client as a bare 500 with a traceback on stdout. The SSE path
        # already funnels everything through PIIProcessingError this way.
        logger.error("gateway restore failed; response withheld")
        return openai_error(
            "PII restore failed. Response withheld for privacy.", "server_error", 500, "pii_error"
        )
    return Response(
        content=json.dumps(restored, ensure_ascii=False).encode(),
        status_code=upstream_resp.status_code,
        headers=resp_headers,
    )


async def relay_models(request: Request) -> Response:
    """Answer GET /v1/models from the Responses upstream, with the caller's own
    credentials, exactly as the POST routes relay them.

    Codex refreshes its model catalog here before and during a session. PrivAiTe's
    own list is the core proxy's provider aliases, empty in a gateway-only
    deployment and in a shape Codex does not parse, so answering it made the CLI
    log a 401 on every turn (an older Codex exited on the equivalent 404). The
    route carries no user text: nothing to scrub on the way out, nothing to
    restore on the way back, so it is a pure passthrough.
    """
    config = get_config(request)
    upstream = config.gateway.openai_responses
    url = upstream.base_url.rstrip("/") + "/models"
    headers = _relay_headers(request, upstream)
    upstream_resp = await send_upstream(
        request.app.state.gateway_client,
        url,
        request.url.query,
        headers,
        None,
        method="GET",
        secure=config.gateway.mode != "legacy",
    )
    if isinstance(upstream_resp, JSONResponse):
        return upstream_resp
    logger.info("gateway /models -> %d (passthrough)", upstream_resp.status_code)
    return StreamingResponse(
        passthrough_stream(upstream_resp),
        status_code=upstream_resp.status_code,
        headers=relay_response_headers(upstream_resp.headers),
    )
