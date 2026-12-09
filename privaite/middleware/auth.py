from __future__ import annotations

import logging

from fastapi import Request
from fastapi.responses import JSONResponse
from starlette._utils import get_route_path
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint
from starlette.responses import Response

from privaite.gateway.access import KEY_HEADER
from privaite.gateway.protocols import GATEWAY_MODELS_PATH, GATEWAY_ROUTE_PATHS
from privaite.pii.cache_scope import private_digest
from privaite.utils.security import get_api_keys, verify_api_key

_PUBLIC_PATHS = {"/health", "/ready", "/docs", "/openapi.json", "/redoc"}
logger = logging.getLogger("privaite.gateway.access")


class AuthMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next: RequestResponseEndpoint) -> Response:
        config = request.app.state.config
        path = get_route_path(request.scope)

        if config.gateway.enabled and (path in GATEWAY_ROUTE_PATHS or path == GATEWAY_MODELS_PATH):
            if path == GATEWAY_MODELS_PATH and config.auth.enabled and _holds_privaite_key(request):
                request.state.privaite_client = True
                return await call_next(request)
            request.state.gateway_relay = True
            if config.gateway.mode == "enterprise":
                keys = request.headers.getlist(KEY_HEADER)
                registry = request.app.state.gateway_keys
                principal = (
                    registry.get(private_digest(b"gateway", keys[0].encode()))
                    if len(keys) == 1
                    else None
                )
                if principal is None:
                    logger.info("gateway authentication rejected")
                    return JSONResponse(
                        {"error": {"message": "Invalid gateway credential", "type": "auth_error"}},
                        status_code=401,
                    )
                # A local credential accidentally placed in a provider header
                # must never travel with an otherwise correctly keyed request.
                for header in ("authorization", "x-api-key"):
                    for value in request.headers.getlist(header):
                        scheme, _, credential = value.partition(" ")
                        token = credential.strip() if scheme.lower() == "bearer" else value
                        if private_digest(b"gateway", token.encode()) in registry or verify_api_key(
                            token, get_api_keys()
                        ):
                            return JSONResponse(
                                {
                                    "error": {
                                        "message": "Invalid upstream credential",
                                        "type": "auth_error",
                                    }
                                },
                                status_code=401,
                            )
                request.state.tenant_id = principal.identity
                request.state.gateway_tenant = principal.tenant
            elif config.pii.detection_cache.enabled or config.gateway.code_privacy:
                bearer = request.headers.getlist("authorization")
                keys = request.headers.getlist("x-api-key")
                if len(bearer) <= 1 and len(keys) <= 1 and (any(bearer) or any(keys)):
                    # Legacy/personal clients present only an upstream secret.
                    # A session hint alone never grants cross-request reuse.
                    request.state.tenant_id = private_digest(
                        b"provider", (bearer or [""])[0].encode(), (keys or [""])[0].encode()
                    )
            return await call_next(request)

        if not config.auth.enabled:
            return await call_next(request)

        if path in _PUBLIC_PATHS:
            return await call_next(request)

        allowed_keys = get_api_keys()
        if not allowed_keys:
            # Fail closed: auth is on but nothing can authenticate, so reject
            # rather than silently forwarding every request to the provider.
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": (
                            "Authentication is enabled but no API keys are configured. "
                            "Set PRIVAITE_API_KEYS or disable auth (auth.enabled=false)."
                        ),
                        "type": "auth_error",
                    }
                },
            )

        auth_header = request.headers.get("authorization", "")
        if not auth_header.startswith("Bearer "):
            return JSONResponse(
                status_code=401,
                content={
                    "error": {
                        "message": "Missing or invalid authorization header",
                        "type": "auth_error",
                    }
                },
            )

        token = auth_header[7:]
        if not verify_api_key(token, allowed_keys):
            return JSONResponse(
                status_code=401,
                content={"error": {"message": "Invalid API key", "type": "auth_error"}},
            )

        request.state.tenant_id = private_digest(b"core", token.encode())
        return await call_next(request)


def _holds_privaite_key(request: Request) -> bool:
    allowed_keys = get_api_keys()
    auth_header = request.headers.get("authorization", "")
    if not allowed_keys or not auth_header.startswith("Bearer "):
        return False
    return verify_api_key(auth_header[7:], allowed_keys)
