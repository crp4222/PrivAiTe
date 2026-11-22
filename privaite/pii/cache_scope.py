"""Process-private identifiers for HTTP cache partitions and request quotas."""

from __future__ import annotations

import hashlib
import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

_SALT = os.urandom(32)
cache_namespace: ContextVar[bytes] = ContextVar("privaite_cache_namespace", default=b"")
segment_namespace: ContextVar[bytes | None] = ContextVar("tenant_segment_namespace", default=None)
_immutable: ContextVar[bool] = ContextVar("immutable_tool_result", default=False)


@contextmanager
def immutable_segment() -> Iterator[None]:
    token = _immutable.set(True)
    try:
        yield
    finally:
        _immutable.reset(token)


def detection_namespace() -> bytes:
    if _immutable.get() and (partition := segment_namespace.get()) is not None:
        return partition
    return cache_namespace.get()


def private_digest(*parts: bytes) -> bytes:
    digest = hashlib.blake2b(key=_SALT, digest_size=32)
    for part in parts:
        digest.update(len(part).to_bytes(8, "big"))
        digest.update(part)
    return digest.digest()
