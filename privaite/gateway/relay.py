"""Shared httpx passthrough for the gateway.

One long-lived AsyncClient (created in the app lifespan) relays the scrubbed
body with the client's own allowlisted headers, and maps transport failures to
the OpenAI error shape. Log lines here carry method, path and status only:
never a body, a header or an entity value.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Iterable, Mapping
from http.cookiejar import Cookie, CookieJar, DefaultCookiePolicy
from urllib.request import Request

import httpx
from fastapi.responses import JSONResponse

from privaite.gateway.access import KEY_HEADER, SESSION_HEADER
from privaite.utils.errors import openai_error

logger = logging.getLogger("privaite.gateway.relay")

# Agent turns can run many minutes: no read timeout, only connection setup and
# writes are bounded.
UPSTREAM_TIMEOUT = httpx.Timeout(connect=10.0, read=None, write=60.0, pool=10.0)

# The secure profiles count a request against max_concurrent_requests until its
# body is fully read, so a provider that goes silent forever would hold a slot
# forever. The bound is how long the CLIs themselves wait (Claude Code gives a
# request 600 s, Codex gives a silent stream 300 s): a model reasoning at high
# effort sends nothing for minutes, and a shorter bound cut those turns off.
SECURE_READ_TIMEOUT = 600.0

# Never forwarded upstream, even if an operator lists them. httpx derives the
# connection and payload ones from the request it actually sends. accept-encoding
# is dropped for a different reason: the gateway must READ the response to
# restore it, so it may only negotiate an encoding it can decode. Relaying the
# client's own accept-encoding lets the provider answer in brotli or zstd, which
# httpx then hands back compressed; the JSON parse fails, restore is silently
# skipped and the client gets a body it cannot read either (content-encoding is
# stripped downstream). httpx advertises exactly the decoders it has.
_NEVER_FORWARD = frozenset(
    {
        "host",
        "content-length",
        "content-encoding",
        "transfer-encoding",
        "connection",
        "accept-encoding",
        KEY_HEADER,
        SESSION_HEADER,
    }
)

# Forwarded even when an operator's allowlist omits them: the protocols do not
# work without them (a provider rejects the JSON body with no content-type, the
# Anthropic Messages API rejects a request with no version header). Dropping one
# turns a valid request into a 400 that looks like the client's fault.
# _NEVER_FORWARD still wins over this set.
_ALWAYS_FORWARD = frozenset({"content-type", "anthropic-version"})

# Stripped from the relayed response: the restored body has a different length
# and httpx already decoded any content/transfer encoding.
_STRIP_RESPONSE_HEADERS = frozenset(
    {"content-length", "content-encoding", "transfer-encoding", "connection", "keep-alive"}
)


class _NoCookies(DefaultCookiePolicy):
    def set_ok(self, cookie: Cookie, request: Request) -> bool:
        return False


def create_gateway_client(
    *, secure: bool = False, read_timeout: float | None = None
) -> httpx.AsyncClient:
    """`read_timeout` is `gateway.upstream_read_timeout_seconds`: the longest
    silence accepted from the provider. Unset, a secure profile uses
    SECURE_READ_TIMEOUT and legacy mode waits without limit."""
    if read_timeout is None and secure:
        read_timeout = SECURE_READ_TIMEOUT
    # A shared relay must never remember one caller's upstream Set-Cookie.
    return httpx.AsyncClient(
        timeout=httpx.Timeout(
            connect=UPSTREAM_TIMEOUT.connect,
            read=read_timeout,
            write=UPSTREAM_TIMEOUT.write,
            pool=UPSTREAM_TIMEOUT.pool,
        ),
        follow_redirects=False,
        trust_env=not secure,
        cookies=CookieJar(policy=_NoCookies()),
    )


def forward_request_headers(
    incoming: Mapping[str, str], allowlist: Iterable[str] | None
) -> list[tuple[str, str]]:
    """Relay the client's request headers verbatim to the upstream.

    A transparent gateway must be invisible: the client already chose which
    provider to trust and which headers to send it, and some providers select
    their request schema from a header (a dropped one makes the backend reject
    an otherwise valid body). So by default every incoming header is forwarded
    except _NEVER_FORWARD. An explicit allowlist restricts the set for operators
    who want it; _NEVER_FORWARD is still stripped in that case, and the headers
    the protocols require (_ALWAYS_FORWARD) are still relayed.

    Returns pairs, not a mapping: a header name may legally appear more than
    once on the wire (several `anthropic-beta` lines is the common case), and
    collapsing those into one entry is not a verbatim relay. `incoming` is the
    request's own header object, whose `items()` yields one entry per wire
    header rather than one per distinct name.
    """
    pairs = list(incoming.items())
    if allowlist is None:
        return [(name, value) for name, value in pairs if name.lower() not in _NEVER_FORWARD]
    allowed = {name.lower() for name in allowlist} | _ALWAYS_FORWARD
    return [
        (name, value)
        for name, value in pairs
        if name.lower() in allowed and name.lower() not in _NEVER_FORWARD
    ]


def relay_response_headers(headers: httpx.Headers) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _STRIP_RESPONSE_HEADERS}


async def send_upstream(
    client: httpx.AsyncClient,
    url: str,
    query: str,
    headers: list[tuple[str, str]],
    content: bytes | None,
    method: str = "POST",
    *,
    secure: bool = False,
) -> httpx.Response | JSONResponse:
    """Send the request upstream, always in streaming mode: the caller decides
    from the response content type whether to buffer+restore or stream through.
    Transport failures map to the OpenAI error shape."""
    request = client.build_request(
        method, url, params=query or None, headers=headers, content=content
    )
    try:
        response = await client.send(request, stream=True)
        if secure and response.is_redirect:
            await response.aclose()
            return openai_error("Gateway declined a provider redirect.", "provider_error", 502)
        return response
    except httpx.TimeoutException:
        logger.error("gateway upstream timed out (%s)", method)
        return openai_error("Provider request timed out.", "timeout_error", 504, "timeout")
    except httpx.HTTPError:
        logger.error("gateway upstream request failed (%s)", method)
        return openai_error(
            "An error occurred with the provider.", "server_error", 502, "provider_error"
        )


async def passthrough_stream(upstream: httpx.Response) -> AsyncIterator[bytes]:
    """Relay the upstream body without buffering it whole."""
    try:
        async for chunk in upstream.aiter_bytes():
            yield chunk
    finally:
        await upstream.aclose()
