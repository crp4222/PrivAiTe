"""Bound work before buffering, and keep request-scoped identity through SSE."""

from __future__ import annotations

import logging
import os
import re
import time
from collections import deque

from starlette._utils import get_route_path
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from privaite.config.schema import GatewayTenantConfig, PrivAiTeConfig
from privaite.gateway.access import session_identity
from privaite.gateway.code_privacy import current_code_policy
from privaite.pii.cache_scope import cache_namespace, private_digest, segment_namespace

logger = logging.getLogger("privaite.gateway.audit")


class GatewayAdmissionMiddleware:
    def __init__(self, app: ASGIApp, config: PrivAiTeConfig) -> None:
        self.app = app
        self.config = config
        self.active = 0
        self.held: dict[bytes, int] = {}
        # Only configured identities enter this table. Personal mode has a
        # single local quota. Arbitrary session IDs never allocate buckets.
        self.recent: dict[bytes, deque[float]] = {}

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        state = scope.setdefault("state", {})
        gateway = self.config.gateway
        tenant = state.get("gateway_tenant")
        policy = (
            tenant.content_policy if tenant and tenant.content_policy else gateway.content_policy
        )
        state["content_policy"] = policy
        secure = gateway.mode != "legacy" and (
            state.get("gateway_relay", False)
            or get_route_path(scope)
            in ("/v1/chat/completions", "/v1/completions", "/v1/embeddings")
        )
        identity = state.get("tenant_id")
        # The pool is shared, so each enterprise caller holds a bounded part of
        # it. Personal mode is one installation: the pool is its own.
        holder = identity if secure and gateway.mode == "enterprise" else None
        if secure:
            query = scope.get("query_string", b"")
            if query and not re.fullmatch(
                rb"(?:beta=true|client_version=[0-9]+(?:\.[0-9]+){1,3})", query
            ):
                logger.info("gateway rejected query (400)")
                response = JSONResponse(
                    {
                        "error": {
                            "message": "Unsupported gateway query",
                            "type": "invalid_request_error",
                        }
                    },
                    status_code=400,
                )
                await response(scope, receive, send)
                return
            bucket = identity if gateway.mode == "enterprise" else b"local"
            limit = (tenant.requests_per_minute if tenant else None) or gateway.requests_per_minute
            if (
                self.active >= gateway.max_concurrent_requests
                or (holder is not None and self.held.get(holder, 0) >= self._share(tenant))
                or not self._admit(bucket, limit)
            ):
                logger.info("gateway admission limit reached (429)")
                response = JSONResponse(
                    {
                        "error": {
                            "message": "Gateway request limit reached",
                            "type": "rate_limit_error",
                        }
                    },
                    status_code=429,
                )
                await response(scope, receive, send)
                return
        context = None
        segments = None
        code_context = None
        if gateway.code_privacy and state.get("gateway_relay"):
            code_context = current_code_policy.set(scope["app"].state.code_policy)
        if self.config.pii.detection_cache.enabled or code_context is not None:
            # A local session identifier can narrow a partition, never claim one.
            session = b""
            scope_mode = self.config.pii.detection_cache.scope
            if scope_mode != "tenant":
                session = session_identity(Headers(scope=scope), gateway.mode != "legacy")
            principal = identity
            if (
                principal is None
                and not self.config.auth.enabled
                and not state.get("gateway_relay")
            ):
                # With auth off the core endpoints have no caller to tell
                # apart: the operator declared one trust boundary, and a fresh
                # partition per request would mean a cache that never hits.
                principal = b"core"
            tenant_partition = private_digest(
                principal or os.urandom(32), policy.model_dump_json().encode()
            )
            if scope_mode == "segments":
                segments = segment_namespace.set(private_digest(tenant_partition, b"immutable"))
            context = cache_namespace.set(private_digest(tenant_partition, b"session", session))
        started = time.monotonic()
        status: int | None = None

        async def audit_send(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        if secure:
            self.active += 1
        if holder is not None:
            self.held[holder] = self.held.get(holder, 0) + 1
        try:
            await self.app(scope, receive, audit_send if secure else send)
        finally:
            if holder is not None:
                self.held[holder] -= 1
                if not self.held[holder]:
                    del self.held[holder]
            if secure:
                self.active -= 1
                logger.info(
                    "gateway route=%s status=%s elapsed_ms=%d",
                    get_route_path(scope),
                    status or "aborted",
                    (time.monotonic() - started) * 1000,
                )
            if context is not None:
                cache_namespace.reset(context)
            if segments is not None:
                segment_namespace.reset(segments)
            if code_context is not None:
                current_code_policy.reset(code_context)

    def _share(self, tenant: GatewayTenantConfig | None) -> int:
        gateway = self.config.gateway
        return (
            (tenant.max_concurrent_requests if tenant else None)
            or gateway.max_concurrent_requests_per_caller
            or max(1, gateway.max_concurrent_requests // 2)
        )

    def _admit(self, identity: bytes, limit: int) -> bool:
        now = time.monotonic()
        history = self.recent.setdefault(identity, deque())
        while history and now - history[0] >= 60:
            history.popleft()
        if len(history) >= limit:
            return False
        history.append(now)
        return True
