"""Listener and relay constraints for the opt-in secure gateway profiles."""

from __future__ import annotations

import ipaddress
import os
import stat
from pathlib import Path
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

if TYPE_CHECKING:
    from privaite.config.schema import ServerConfig


def _loopback(host: str | None) -> bool:
    try:
        return ipaddress.ip_address(host or "").is_loopback
    except ValueError:
        return False


def check_listener(mode: str, server: ServerConfig, host: str) -> None:
    if mode == "legacy" or _loopback(host):
        return
    if mode == "personal" or not server.tls_certfile:
        raise ValueError("use a numeric loopback listener or configure enterprise TLS")


def check_socket(path: str) -> None:
    # Uvicorn can chmod the socket to 0666. The containing directory must
    # therefore enforce the local access boundary before the socket exists.
    parent = Path(path).parent
    if not Path(path).is_absolute() or not parent.is_dir():
        raise ValueError("server.uds requires an absolute path in a private directory")
    info = parent.stat()
    if info.st_uid != os.getuid() or stat.S_IMODE(info.st_mode) & 0o077:
        raise ValueError("server.uds requires a directory owned by the server with mode 0700")


def check_upstream(url: str) -> None:
    # Only the two operator-configured roots are used. Never resolve a
    # request-supplied destination or follow a provider redirect.
    try:
        parts = urlsplit(url)
        _ = parts.port
        safe = (
            parts.hostname
            and parts.username is None
            and parts.password is None
            and not parts.query
            and not parts.fragment
            and not any(c.isspace() or c == "\\" for c in url)
            and (parts.scheme == "https" or (parts.scheme == "http" and _loopback(parts.hostname)))
        )
    except ValueError:
        safe = False
    if not safe:
        raise ValueError(
            "secure upstreams require HTTPS or numeric loopback HTTP without credentials"
        )
