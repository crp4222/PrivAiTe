"""Local gateway credentials and per-tenant policy selection."""

from __future__ import annotations

import os

from starlette.datastructures import Headers

from privaite.config.schema import GatewayConfig, GatewayTenantConfig
from privaite.pii.cache_scope import private_digest

KEY_HEADER = "x-privaite-key"
SESSION_HEADER = "x-privaite-session"


def session_identity(headers: Headers, secure: bool) -> bytes:
    names = (SESSION_HEADER, "x-claude-code-session-id", "session_id", "x-codex-session-id")
    for name in names if secure else (SESSION_HEADER,):
        values = headers.getlist(name)
        if values:
            if len(values) == 1 and values[0]:
                return values[0].encode()
            break
    # A missing/ambiguous ID is not a shared default conversation in a
    # secure profile. Legacy installations retain their per-credential cache.
    return os.urandom(32) if secure else b""


def gateway_keys(config: GatewayConfig) -> dict[bytes, GatewayTenantConfig | None]:
    keys: dict[bytes, GatewayTenantConfig | None] = {}

    def register(secret: str, tenant: GatewayTenantConfig | None) -> None:
        if not secret or not secret.isascii() or secret.strip() != secret:
            raise ValueError("gateway tenant key must be a nonempty ASCII header value")
        identity = private_digest(b"gateway", secret.encode())
        if identity in keys:
            raise ValueError("gateway tenant keys must be distinct")
        keys[identity] = tenant

    for key in os.environ.get("PRIVAITE_GATEWAY_KEYS", "").split(","):
        if key.strip():
            register(key.strip(), None)
    for tenant in config.tenants.values():
        register(os.environ.get(tenant.key_env, ""), tenant)
    if not keys:
        raise ValueError("enterprise mode requires PRIVAITE_GATEWAY_KEYS or named tenant keys")
    return keys
