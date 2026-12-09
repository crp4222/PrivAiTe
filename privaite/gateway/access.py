"""Local gateway credentials and per-tenant policy selection."""

from __future__ import annotations

import os
from dataclasses import dataclass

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


@dataclass(frozen=True)
class GatewayPrincipal:
    """Who a local key stands for. `identity` partitions the cache, the quotas
    and the statistics. A named account derives it from its name, so the
    account stays one caller whichever key presents it; a key listed in
    PRIVAITE_GATEWAY_KEYS has no name and is its own caller."""

    identity: bytes
    tenant: GatewayTenantConfig | None = None


def gateway_keys(config: GatewayConfig) -> dict[bytes, GatewayPrincipal]:
    keys: dict[bytes, GatewayPrincipal] = {}

    def register(secret: str, name: str | None, tenant: GatewayTenantConfig | None) -> None:
        if not secret or not secret.isascii() or secret.strip() != secret:
            raise ValueError("gateway tenant key must be a nonempty ASCII header value")
        digest = private_digest(b"gateway", secret.encode())
        if digest in keys:
            raise ValueError("gateway tenant keys must be distinct")
        identity = digest if name is None else private_digest(b"account", name.encode())
        keys[digest] = GatewayPrincipal(identity, tenant)

    for key in os.environ.get("PRIVAITE_GATEWAY_KEYS", "").split(","):
        if key.strip():
            register(key.strip(), None, None)
    for name, tenant in config.tenants.items():
        register(os.environ.get(tenant.key_env, ""), name, tenant)
    if not keys:
        raise ValueError("enterprise mode requires PRIVAITE_GATEWAY_KEYS or named tenant keys")
    return keys
