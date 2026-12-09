"""Exercise the public endpoints. Assert on the outgoing HTTP bytes and headers."""

import asyncio
from types import SimpleNamespace

import httpx
import pytest
from pydantic import ValidationError

from privaite.config.schema import PrivAiTeConfig
from tests.test_gateway.conftest import BoomDetector, make_gateway_app

STRICT = {
    "system": "sanitize",
    "instructions": "sanitize",
    "tool_definitions": "block_only",
    "opaque_content": "reject",
    "unknown_fields": "reject",
}
MAIL = "marie@acme.com"
NAME = "Marie Dupont"
KEY = "synthetic-local-key"
PROVIDER = "Bearer synthetic-provider"


def client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")


@pytest.mark.parametrize(
    "route,body",
    [
        (
            "messages",
            {
                "system": [{"type": "text", "text": MAIL, "cache_control": {"type": "ephemeral"}}],
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "content": [
                                    {"type": "document", "source": {"type": "text", "data": MAIL}}
                                ],
                            }
                        ],
                    }
                ],
            },
        ),
        (
            "messages/count_tokens",
            {"system": MAIL, "messages": [{"role": "user", "content": MAIL}]},
        ),
        (
            "responses",
            {
                "instructions": [
                    {"role": "developer", "content": [{"type": "input_text", "text": MAIL}]}
                ],
                "input": [
                    {"type": "custom_tool_call_output", "call_id": "c", "output": [{"text": MAIL}]},
                    {
                        "type": "function_call",
                        "name": "read",
                        "arguments": '{"email":"marie@acme.com"}',
                    },
                    {"type": "mcp_call", "arguments": "{}", "output": MAIL},
                ],
                "prompt": {"id": "p", "variables": {"file": MAIL}},
            },
        ),
    ],
)
async def test_wire_matrix(monkeypatch, route, body):
    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", KEY)
    app, upstream = make_gateway_app(
        auth_enabled=True, gateway_options={"mode": "enterprise", "content_policy": STRICT}
    )
    async with client(app) as c:
        headers = {"authorization": PROVIDER, "x-privaite-key": KEY, "x-privaite-session": "local"}
        resp = await c.post("/v1/" + route, json={"model": "test", **body}, headers=headers)
    assert resp.status_code == 200
    req = upstream.request
    assert req is not None and MAIL.encode() not in req.content
    assert b"<EMAIL_ADDRESS_1>" in req.content
    assert req.headers["authorization"] == PROVIDER
    assert KEY.encode() not in repr(req.headers.raw).encode()
    assert "x-privaite-session" not in req.headers
    assert req.url.host in ("api.anthropic.com", "api.openai.com")


@pytest.mark.parametrize(
    "route,body",
    [
        ("responses", {"future": MAIL}),
        ("messages", {"messages": [{"role": "user", "future": MAIL}]}),
        (
            "messages",
            {"system": [{"type": "text", "text": "ok", "cache_control": {"future": MAIL}}]},
        ),
        (
            "messages",
            {
                "messages": [
                    {
                        "role": "assistant",
                        "content": [{"type": "thinking", "thinking": MAIL, "signature": "signed"}],
                    }
                ]
            },
        ),
        ("messages/count_tokens", {"system": {"unrecognized": MAIL}}),
        (
            "responses",
            {
                "input": [
                    {"type": "message", "content": [{"type": "input_image", "image_url": MAIL}]}
                ]
            },
        ),
        ("responses", {"input": [{"type": "future_item", "payload": MAIL}]}),
        ("responses", {"input": [{"type": "function_call", "arguments": {"email": MAIL}}]}),
        ("responses", {"input": [{"type": "reasoning", "encrypted_content": "opaque"}]}),
        (
            "responses",
            {"input": [{"type": "function_call_output", "output": [{"type": "input_file"}]}]},
        ),
        ("messages", {"tools": [{"input_schema": {"properties": {NAME: {"type": "string"}}}}]}),
        ("responses", {"input": [{"type": "additional_tools", "tools": [{"description": NAME}]}]}),
        ("responses", {"tools": [{"description": {"nested": NAME}}]}),
    ],
)
async def test_refused_surfaces_never_reach_wire(route, body):
    app, upstream = make_gateway_app(
        gateway_options={"content_policy": STRICT}, block_entities=["PERSON"]
    )
    async with client(app) as c:
        resp = await c.post("/v1/" + route, json=body)
    assert resp.status_code == 400
    assert upstream.request is None and MAIL not in resp.text and NAME not in resp.text


async def test_partial_policy_preserves_signed_bytes_and_blocks_tools():
    app, up = make_gateway_app(
        gateway_options={
            "content_policy": {"system": "sanitize", "tool_definitions": "block_only"}
        },
        block_entities=["PERSON"],
    )
    signed = {"type": "thinking", "thinking": NAME, "signature": "abc+/="}
    async with client(app) as c:
        resp = await c.post(
            "/v1/messages",
            json={"system": MAIL, "messages": [{"role": "assistant", "content": [signed]}]},
        )
        assert resp.status_code == 200 and up.sent_json()["messages"][0]["content"] == [signed]
        assert up.sent_json()["system"] == "<EMAIL_ADDRESS_1>"
        first = up.request
        resp = await c.post("/v1/messages/count_tokens", json={"tools": [{"description": NAME}]})
        assert resp.status_code == 400 and first is up.request


@pytest.mark.parametrize(
    "path", ["/v1/models", "/v1/messages", "/v1/messages/count_tokens", "/v1/responses"]
)
async def test_key_before_body_and_catalog(monkeypatch, path):
    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", KEY)
    monkeypatch.setenv("PRIVAITE_API_KEYS", "core-key")
    app, up = make_gateway_app(auth_enabled=True, gateway_options={"mode": "enterprise"})
    app.state.provider_router = SimpleNamespace(models=["local"])
    async with client(app) as c:
        for values in ([], ["wrong"], [KEY, KEY]):
            resp = await c.request(
                "GET" if path.endswith("models") else "POST",
                path,
                content=b"!",
                headers=[("x-privaite-key", v) for v in values],
            )
            assert resp.status_code == 401 and up.request is None
        if path.endswith("models"):
            local = await c.get(path, headers={"authorization": "Bearer core-key"})
            assert local.json()["data"][0]["id"] == "local" and up.request is None
            relayed = await c.get(path, headers={"authorization": PROVIDER, "x-privaite-key": KEY})
            assert relayed.status_code == 200 and "x-privaite-key" not in up.request.headers
        else:
            bad = await c.post(
                path, headers={"authorization": "Bearer " + KEY, "x-privaite-key": KEY}
            )
            assert bad.status_code == 401 and up.request is None


@pytest.mark.parametrize("scope,expected", [("session", 4), ("tenant", 2)])
async def test_cache_partitions_and_replay(monkeypatch, scope, expected):
    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "a,b")
    app, _ = make_gateway_app(
        auth_enabled=True,
        gateway_options={"mode": "enterprise"},
        pii_options={"detection_cache": {"enabled": True, "scope": scope}},
    )
    async with client(app) as c:

        async def send(key, session):
            resp = await c.post(
                "/v1/responses",
                json={"input": MAIL},
                headers={"x-privaite-key": key, "x-privaite-session": session},
            )
            assert resp.status_code == 200

        for session in ("first", "second", "second"):
            await asyncio.gather(send("a", session), send("b", session))
    cache = app.state.pii_engine._cache
    assert cache.misses == expected and cache.hits == 6 - expected
    assert MAIL not in repr(cache._entries)


async def test_tenant_policy_quota_and_detector_errors(monkeypatch):
    monkeypatch.setenv("TENANT_A", "a")
    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "b")
    app, up = make_gateway_app(
        auth_enabled=True,
        gateway_options={
            "mode": "enterprise",
            "tenants": {
                "account-a": {
                    "key_env": "TENANT_A",
                    "requests_per_minute": 1,
                    "content_policy": {"instructions": "reject"},
                }
            },
        },
    )
    async with client(app) as c:
        for key, status in (("a", 400), ("a", 429), ("b", 200)):
            resp = await c.post(
                "/v1/responses", json={"instructions": MAIL}, headers={"x-privaite-key": key}
            )
            assert resp.status_code == status
            if status != 200:
                assert up.request is None
    app, up = make_gateway_app(detector=BoomDetector(), gateway_options={"content_policy": STRICT})
    async with client(app) as c:
        resp = await c.post("/v1/responses", json={"instructions": MAIL})
    assert resp.status_code == 500 and MAIL not in resp.text and up.request is None


async def test_stats_show_an_enterprise_caller_only_its_own_counters(monkeypatch):
    from unittest.mock import AsyncMock

    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "a")
    monkeypatch.setenv("PRIVAITE_API_KEYS", "first,second")
    app, _ = make_gateway_app(auth_enabled=True, gateway_options={"mode": "enterprise"})
    app.state.provider_router = SimpleNamespace(
        has_model=lambda _: True, completion=AsyncMock(return_value={"choices": []})
    )
    chat = {"model": "test", "messages": [{"role": "user", "content": MAIL}]}

    async def sessions(c, key):
        resp = await c.get("/stats", headers={"authorization": f"Bearer {key}"})
        assert resp.status_code == 200
        return list(resp.json()["sessions"].values())

    async with client(app) as c:
        resp = await c.post("/v1/responses", json={"input": MAIL}, headers={"x-privaite-key": "a"})
        assert resp.status_code == 200
        resp = await c.post(
            "/v1/chat/completions", json=chat, headers={"authorization": "Bearer first"}
        )
        assert resp.status_code == 200
        # Two callers were counted, and each core key reads its own line only:
        # neither the account behind the gateway key nor the other core key.
        assert len(app.state.pii_tracker._sessions) == 2
        assert await sessions(c, "first") == [
            {"requests": 1, "total_pii": 1, "by_type": {"EMAIL_ADDRESS": 1}}
        ]
        assert await sessions(c, "second") == []

    # Outside enterprise mode nothing tells the callers apart: one operator,
    # one view, as before.
    app, _ = make_gateway_app()
    async with client(app) as c:
        for token in ("one", "two"):
            await c.post(
                "/v1/responses", json={"input": MAIL}, headers={"authorization": f"Bearer {token}"}
            )
        assert len((await c.get("/stats")).json()["sessions"]) == 2


def test_a_named_account_is_one_caller_whichever_key_presents_it(monkeypatch):
    from privaite.config.schema import GatewayConfig
    from privaite.gateway.access import gateway_keys
    from privaite.pii.cache_scope import private_digest

    gateway = GatewayConfig(
        enabled=True, mode="enterprise", tenants={"support": {"key_env": "SUPPORT_KEY"}}
    )
    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "plain")

    def principals(secret):
        monkeypatch.setenv("SUPPORT_KEY", secret)
        registry = gateway_keys(gateway)
        return (
            registry[private_digest(b"gateway", secret.encode())],
            registry[private_digest(b"gateway", b"plain")],
        )

    first, plain = principals("first")
    second, _ = principals("second")
    # The cache partition, the quota and the statistics follow the account,
    # not the secret: replacing its key does not make it a new caller.
    assert first.identity == second.identity and first.tenant is gateway.tenants["support"]
    # An unnamed key has nothing else to be known by.
    assert plain.identity == private_digest(b"gateway", b"plain") and plain.tenant is None
    assert plain.identity != first.identity


@pytest.mark.parametrize(
    "changes",
    [
        {"server": {"host": "0.0.0.0"}},
        {"server": {"max_request_bytes": 0}},
        {"server": {"workers": 2}},
        {"pii": {"enabled": False}},
        {"pii": {"on_error": "allow"}},
        {
            "gateway": {
                "enabled": True,
                "mode": "personal",
                "anthropic": {"base_url": "http://example.org/v1"},
            }
        },
        {"gateway": {"enabled": True, "mode": "enterprise"}, "auth": {"enabled": False}},
    ],
)
def test_unsafe_boot_refused(changes):
    with pytest.raises(ValidationError):
        PrivAiTeConfig.model_validate({"gateway": {"enabled": True, "mode": "personal"}, **changes})


def test_personal_listener_and_legacy_default():
    cfg = PrivAiTeConfig.model_validate({"gateway": {"enabled": True, "mode": "personal"}})
    assert cfg.server.host == "127.0.0.1"
    assert PrivAiTeConfig().server.host == "0.0.0.0"


async def test_distinct_cache_tiers_for_historical_tool_outputs(monkeypatch):
    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "a,b")
    app, _ = make_gateway_app(
        auth_enabled=True,
        gateway_options={"mode": "enterprise", "content_policy": STRICT},
        pii_options={"detection_cache": {"enabled": True, "scope": "segments"}},
    )
    cache = app.state.pii_engine._cache
    async with client(app) as c:
        for tenant, session, expected in (
            ("a", "1", (0, 2)),
            ("a", "2", (1, 3)),
            ("b", "2", (1, 5)),
        ):
            resp = await c.post(
                "/v1/responses",
                headers={"x-privaite-key": tenant, "x-privaite-session": session},
                json={"input": [{"type": "function_call_output", "output": MAIL}, "a message"]},
            )
            assert resp.status_code == 200
            assert (cache.hits, cache.misses) == expected


async def test_secure_cache_requires_an_identifiable_conversation(monkeypatch):
    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "fixture-key")
    app, _ = make_gateway_app(
        auth_enabled=True,
        gateway_options={"mode": "enterprise"},
        pii_options={"detection_cache": {"enabled": True}},
    )
    cache = app.state.pii_engine._cache
    async with client(app) as c:
        for headers, expected in (
            ({}, (0, 1)),
            ({}, (0, 2)),
            ({"session_id": "first"}, (0, 3)),
            ({"session_id": "first"}, (1, 3)),
            ({"x-privaite-session": "second", "session_id": "first"}, (1, 4)),
        ):
            r = await c.post(
                "/v1/responses",
                headers={"x-privaite-key": "fixture-key", **headers},
                json={"input": MAIL},
            )
            assert r.status_code == 200 and (cache.hits, cache.misses) == expected


@pytest.mark.parametrize(
    "parts",
    [
        [{"type": "input_text", "text": "marie@"}, {"type": "input_text", "text": "acme.com"}],
        [{"type": "input_text", "text": "data:text/plain;base64,YmVuaWdu"}],
    ],
)
async def test_strict_split_and_declared_encoded_text(parts):
    app, up = make_gateway_app(gateway_options={"content_policy": STRICT})
    async with client(app) as c:
        resp = await c.post("/v1/responses", json={"input": [{"role": "user", "content": parts}]})
    assert resp.status_code == 400 and up.request is None


async def test_cli_context_edits_and_serialized_client_metadata():
    import json

    app, provider = make_gateway_app(gateway_options={"content_policy": STRICT})
    edits = {"edits": [{"type": "clear_thinking_20251015", "keep": "all"}]}
    metadata = {
        "turn_id": MAIL,
        "x-codex-turn-metadata": json.dumps({"thread_id": MAIL}).replace("@", r"\u0040"),
    }
    async with client(app) as c:
        r = await c.post(
            "/v1/messages",
            json={"context_management": edits, "output_config": {"effort": "high"}},
        )
        assert r.status_code == 200 and provider.sent_json()["context_management"] == edits
        r = await c.post("/v1/responses", json={"client_metadata": metadata})
        assert r.status_code == 200
        sent = provider.sent_json()["client_metadata"]
        assert sent["turn_id"] == json.loads(sent["x-codex-turn-metadata"])["thread_id"]
        assert sent["turn_id"] == "<EMAIL_ADDRESS_1>"
        previous = provider.request
        for endpoint, body in (
            ("messages", {"context_management": {"edits": [{"type": "unknown"}]}}),
            ("messages", {"output_config": {"effort": MAIL}}),
            ("responses", {"client_metadata": {"x-codex-turn-metadata": "incomplete"}}),
        ):
            r = await c.post("/v1/" + endpoint, json=body)
            assert r.status_code == 400 and provider.request is previous


async def test_chat_policy_scrubs_auxiliary_data_and_uses_local_provider():
    import json
    from unittest.mock import AsyncMock

    app, _ = make_gateway_app(gateway_options={"content_policy": STRICT}, block_entities=["PERSON"])
    router = SimpleNamespace(
        has_model=lambda _: True, completion=AsyncMock(return_value={"choices": []})
    )
    app.state.provider_router = router
    payload = {
        "model": "test",
        "messages": [
            {"role": "system", "content": MAIL},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": "call",
                        "function": {"name": "read", "arguments": json.dumps({"x": MAIL})},
                    }
                ],
            },
        ],
        "metadata": {"contact": MAIL},
        "user": MAIL,
    }
    async with client(app) as c:
        resp = await c.post("/v1/chat/completions", json=payload)
        assert resp.status_code == 200
        assert MAIL not in json.dumps(router.completion.await_args.kwargs)
        assert router.completion.await_args.kwargs["metadata"]["contact"] == "<EMAIL_ADDRESS_1>"
        for field in (
            {"tools": [{"description": NAME}]},
            {"messages": [{"role": "user", "unknown": MAIL}]},
            {MAIL: None},
        ):
            rejected = await c.post("/v1/chat/completions", json={**payload, **field})
            assert (
                rejected.status_code == 400
                and NAME not in rejected.text
                and MAIL not in rejected.text
            )
        assert router.completion.await_count == 1


async def test_concurrent_stream_occupies_slot_until_cancellation():
    import contextlib

    app, _ = make_gateway_app(gateway_options={"mode": "personal", "max_concurrent_requests": 1})
    entered = asyncio.Event()
    closed = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield b""

        async def aclose(self):
            closed.set()

    await app.state.gateway_client.aclose()

    def upstream(req):
        if not entered.is_set():
            return httpx.Response(200, stream=Stream())
        return httpx.Response(200, json={"ok": True})

    app.state.gateway_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    async with client(app) as c:
        pending = asyncio.create_task(
            c.post("/v1/responses", json={"input": "hello", "stream": True})
        )
        await asyncio.wait_for(entered.wait(), 3)
        try:
            assert (await c.post("/v1/responses", json={})).status_code == 429
        finally:
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pending
        await asyncio.wait_for(closed.wait(), 3)
        assert (await c.post("/v1/responses", json={})).status_code == 200


async def test_one_enterprise_caller_cannot_hold_every_slot(monkeypatch):
    import contextlib

    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "a,b")
    app, _ = make_gateway_app(
        auth_enabled=True, gateway_options={"mode": "enterprise", "max_concurrent_requests": 2}
    )
    entered = asyncio.Event()
    closed = asyncio.Event()

    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            entered.set()
            await asyncio.Event().wait()
            yield b""

        async def aclose(self):
            closed.set()

    await app.state.gateway_client.aclose()

    def upstream(req):
        if not entered.is_set():
            return httpx.Response(200, stream=Stream())
        return httpx.Response(200, json={"ok": True})

    app.state.gateway_client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))

    async def send(c, key, **body):
        return await c.post("/v1/responses", json=body, headers={"x-privaite-key": key})

    async with client(app) as c:
        pending = asyncio.create_task(send(c, "a", input="hello", stream=True))
        await asyncio.wait_for(entered.wait(), 3)
        try:
            # One slot of the two is still free, and it is not for the caller
            # that already holds its half of the pool.
            assert (await send(c, "a")).status_code == 429
            assert (await send(c, "b")).status_code == 200
        finally:
            pending.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await pending
        await asyncio.wait_for(closed.wait(), 3)
        assert (await send(c, "a")).status_code == 200
        assert app.state.config.gateway.max_concurrent_requests_per_caller is None


def test_the_share_of_a_caller_is_half_the_pool_unless_configured(monkeypatch):
    from privaite.middleware.gateway import GatewayAdmissionMiddleware

    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", "a")
    monkeypatch.setenv("WIDE", "w")

    def share(**gateway):
        app, _ = make_gateway_app(
            auth_enabled=True,
            gateway_options={
                "mode": "enterprise",
                "tenants": {"wide": {"key_env": "WIDE", "max_concurrent_requests": 12}},
                **gateway,
            },
        )
        config = app.state.config
        admission = GatewayAdmissionMiddleware(app, config)
        return admission._share(None), admission._share(config.gateway.tenants["wide"])

    assert share() == (8, 12)
    assert share(max_concurrent_requests=1) == (1, 12)
    assert share(max_concurrent_requests_per_caller=3) == (3, 12)


async def test_security_events_are_written_whatever_the_log_level(monkeypatch):
    import logging

    from privaite.utils.logging import setup_logging

    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", KEY)
    app, _ = make_gateway_app(auth_enabled=True, gateway_options={"mode": "enterprise"})
    root = logging.getLogger("privaite")
    saved = root.level, root.handlers[:]
    seen: list[tuple[str, str]] = []

    class Collect(logging.Handler):
        def emit(self, record: logging.LogRecord) -> None:
            seen.append((record.name, record.getMessage()))

    try:
        setup_logging("error")
        root.addHandler(Collect())
        logging.getLogger("privaite.gateway.relay").info("a diagnostic")
        async with client(app) as c:
            assert (await c.post("/v1/responses", json={})).status_code == 401
            resp = await c.post("/v1/responses", json={}, headers={"x-privaite-key": KEY})
            assert resp.status_code == 200
    finally:
        root.setLevel(saved[0])
        root.handlers[:] = saved[1]
    assert [name for name, _ in seen] == ["privaite.gateway.access", "privaite.gateway.audit"]
    assert seen[0][1] == "gateway authentication rejected"
    assert seen[1][1].startswith("gateway route=/v1/responses status=200 elapsed_ms=")


@pytest.mark.parametrize(
    ("path", "field", "wrap"),
    [
        ("/v1/messages", "system", lambda text: text),
        (
            "/v1/messages",
            "system",
            lambda text: [{"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}],
        ),
        ("/v1/responses", "instructions", lambda text: text),
    ],
)
async def test_a_sanitized_agent_prompt_is_identical_from_turn_to_turn(path, field, wrap):
    """An agent with a memory file resends it in its prompt on every request
    (#53). The provider caches that prefix by content: the placeholders in it
    must not move when later messages bring other people and addresses."""
    from tests.test_gateway.conftest import FakeDetector

    terms = {
        NAME: "PERSON",
        MAIL: "EMAIL_ADDRESS",
        "Paul Martin": "PERSON",
        "paul@acme.com": "EMAIL_ADDRESS",
    }
    memory = f"Memory: the user is {NAME} ({MAIL})."
    turns = [
        ["hello"],
        ["hello", "write to Paul Martin at paul@acme.com"],
        [f"Paul Martin asked about {NAME}", "and paul@acme.com again"],
    ]
    app, up = make_gateway_app(
        detector=FakeDetector(terms),
        gateway_options={"content_policy": {"system": "sanitize", "instructions": "sanitize"}},
    )
    sent = []
    async with client(app) as c:
        for texts in turns:
            messages = [{"role": "user", "content": text} for text in texts]
            body = {field: wrap(memory), "messages" if field == "system" else "input": messages}
            if field == "system":
                body.update(model="claude", max_tokens=16)
            assert (await c.post(path, json=body)).status_code == 200
            sent.append(up.sent_json()[field])
    assert sent[0] == sent[1] == sent[2]
    assert NAME not in str(sent[0]) and MAIL not in str(sent[0])


def test_safe_bind_override_and_socket_permissions(tmp_path):
    from privaite.gateway.network import check_listener, check_socket

    cfg = PrivAiTeConfig.model_validate({"gateway": {"enabled": True, "mode": "personal"}})
    with pytest.raises(ValueError):
        check_listener("personal", cfg.server, "0.0.0.0")
    private = tmp_path / "socket"
    private.mkdir(mode=0o700)
    check_socket(str(private / "privaite.sock"))
    private.chmod(0o755)
    with pytest.raises(ValueError):
        check_socket(str(private / "privaite.sock"))


async def test_shared_client_does_not_replay_provider_cookies():
    from privaite.gateway.relay import create_gateway_client

    async with create_gateway_client(secure=True) as c:
        req = c.build_request("POST", "https://provider.example/messages")
        c.cookies.extract_cookies(
            httpx.Response(200, request=req, headers={"set-cookie": "session=one; Path=/"})
        )
        assert "cookie" not in c.build_request("POST", req.url).headers


def test_cache_respects_total_span_budget():
    from privaite.pii.cache import DetectionCache

    c = DetectionCache(10, 60, max_spans=2)
    row = (0, 1, "PERSON", 0.9, "detector")
    two = ((row, row), (), ())
    c.put(b"a", two)
    c.put(b"b", two)
    assert c.get(b"a") is None and c.get(b"b") == two
    c.put(b"c", ((row, row, row), (), ()))
    assert not c.peek(b"c")
    c.clear()
    assert c._spans == 0


async def test_secure_relay_waits_as_long_as_the_clis_do():
    from privaite.gateway.relay import SECURE_READ_TIMEOUT, UPSTREAM_TIMEOUT, create_gateway_client

    # Claude Code gives a request 600 s and Codex a silent stream 300 s: a
    # shorter bound here cut off turns the client was still waiting for.
    assert SECURE_READ_TIMEOUT == 600
    for options, expected in (
        ({}, None),
        ({"secure": True}, SECURE_READ_TIMEOUT),
        ({"secure": True, "read_timeout": 900}, 900),
        ({"read_timeout": 30}, 30),
    ):
        async with create_gateway_client(**options) as c:
            assert c.timeout.read == expected
            assert (c.timeout.connect, c.timeout.write, c.timeout.pool) == (
                UPSTREAM_TIMEOUT.connect,
                UPSTREAM_TIMEOUT.write,
                UPSTREAM_TIMEOUT.pool,
            )


async def test_configured_read_timeout_reaches_the_relay_client():
    from privaite.app import create_app, lifespan

    base = {"gateway": {"enabled": True}, "pii": {"enabled": False}}
    for seconds, expected in ((None, None), (45, 45)):
        base["gateway"]["upstream_read_timeout_seconds"] = seconds
        app = create_app(PrivAiTeConfig.model_validate(base))
        async with lifespan(app):
            assert app.state.gateway_client.timeout.read == expected
    with pytest.raises(ValidationError):
        PrivAiTeConfig.model_validate({"gateway": {"upstream_read_timeout_seconds": 0}})


def _chat_app(policy, **options):
    from unittest.mock import AsyncMock

    app, _ = make_gateway_app(gateway_options={"content_policy": policy}, **options)
    app.state.provider_router = SimpleNamespace(
        has_model=lambda _: True, completion=AsyncMock(return_value={"choices": []})
    )
    return app, app.state.provider_router.completion


def test_strict_chat_map_covers_every_forwarded_parameter():
    from privaite.api.pipeline import CHAT_PARAMS
    from privaite.gateway.chat_policy import _CHAT

    # A parameter the endpoint forwards and the strict map does not know is
    # refused as an unrecognized field: `thinking` was.
    assert set(_CHAT) == CHAT_PARAMS


async def test_strict_chat_accepts_thinking_and_checks_its_shape():
    app, completion = _chat_app(STRICT)
    body = {"model": "test", "messages": [{"role": "user", "content": "hello"}]}
    thinking = {"type": "enabled", "budget_tokens": 1024}
    async with client(app) as c:
        resp = await c.post("/v1/chat/completions", json={**body, "thinking": thinking})
        assert resp.status_code == 200 and completion.await_args.kwargs["thinking"] == thinking
        resp = await c.post(
            "/v1/chat/completions", json={**body, "thinking": {**thinking, "note": MAIL}}
        )
        assert resp.status_code == 400 and MAIL not in resp.text
    assert completion.await_count == 1


async def test_strict_chat_keeps_the_operator_passthrough():
    import json

    call = {
        "type": "function",
        "id": "call",
        "function": {"name": "read", "arguments": json.dumps({"x": MAIL})},
    }
    messages = [
        {"role": "system", "content": MAIL},
        {"role": "assistant", "content": None, "tool_calls": [call]},
        {"role": "assistant", "content": None, "function_call": call["function"]},
        {"role": "user", "content": MAIL},
    ]
    app, completion = _chat_app(
        {"unknown_fields": "reject"},
        pii_options={"passthrough": {"system_messages": True, "tool_calls": True}},
        block_entities=["PERSON"],
    )
    async with client(app) as c:
        resp = await c.post("/v1/chat/completions", json={"model": "test", "messages": messages})
        assert resp.status_code == 200
        sent = completion.await_args.kwargs["messages"]
        # What pii.passthrough names goes out as it came, the rest is scrubbed.
        assert sent[:3] == messages[:3] and sent[3]["content"] == "<EMAIL_ADDRESS_1>"
        # Verbatim is not unchecked: strict shapes and the block gate still apply.
        for index, change in (
            (0, {"unknown": "x"}),
            (0, {"content": NAME}),
            (1, {"tool_calls": [{**call, "unknown": "x"}]}),
            (1, {"tool_calls": [{**call, "function": {"name": "read", "arguments": "{"}}]}),
            (2, {"function_call": {"name": "read", "arguments": json.dumps({"x": NAME})}}),
        ):
            changed = [dict(m) for m in messages]
            changed[index].update(change)
            resp = await c.post("/v1/chat/completions", json={"model": "test", "messages": changed})
            assert resp.status_code == 400 and NAME not in resp.text
    assert completion.await_count == 1


async def test_cache_partition_without_a_credential(monkeypatch):
    monkeypatch.setenv("PRIVAITE_API_KEYS", "first,second")
    body = {"model": "test", "messages": [{"role": "user", "content": MAIL}]}
    cached = {"pii_options": {"detection_cache": {"enabled": True}}}

    async def counts(app, path, sends, json=body):
        async with client(app) as c:
            for headers in sends:
                assert (await c.post(path, json=json, headers=headers)).status_code == 200
        cache = app.state.pii_engine._cache
        return cache.hits, cache.misses

    # Auth off: the core endpoints have one trust boundary and no caller to
    # tell apart, so a resent history is served from the cache.
    app, _ = _chat_app({}, gateway_enabled=False, **cached)
    assert await counts(app, "/v1/chat/completions", [{}, {}, {}]) == (2, 1)
    # Auth on: one partition per key.
    app, _ = _chat_app({}, gateway_enabled=False, auth_enabled=True, **cached)
    keys = [{"authorization": f"Bearer {key}"} for key in ("first", "second", "first")]
    assert await counts(app, "/v1/chat/completions", keys) == (1, 2)
    # A native route carries the caller's provider token: without one there is
    # no principal, whatever the auth setting, and nothing is shared.
    app, _ = make_gateway_app(**cached)
    assert await counts(app, "/v1/responses", [{}, {}], {"input": MAIL}) == (0, 2)


IMAGE = {"type": "image_url", "image_url": {"url": "https://example.org/a.png"}}
AUDIO = {"id": "audio_1", "data": "QUJD", "transcript": f"call {MAIL}", "expires_at": 1700000000}
HELLO = [{"role": "user", "content": "hello"}]
ENCODED = "data:text/plain;base64,YmVuaWdu"


async def _chat(app, **body):
    async with client(app) as c:
        return await c.post("/v1/chat/completions", json={"model": "test", **body})


async def test_strict_chat_scrubs_parts_and_transcripts_and_keeps_the_rest():
    app, completion = _chat_app({"unknown_fields": "reject"})
    parts = [
        {"type": "text", "text": f"mail {MAIL}"},
        IMAGE,
        f"again {MAIL}",
        {"type": "refusal", "refusal": f"no {MAIL}"},
    ]
    resp = await _chat(
        app,
        messages=[{"role": "user", "content": parts}, {"role": "assistant", "audio": AUDIO}],
        stream_options={"include_usage": True},
        audio={"voice": "alloy", "format": "wav"},
        modalities=["text", "audio"],
    )
    assert resp.status_code == 200
    sent = completion.await_args.kwargs
    assert sent["messages"][0]["content"] == [
        {"type": "text", "text": "mail <EMAIL_ADDRESS_1>"},
        IMAGE,
        "again <EMAIL_ADDRESS_1>",
        {"type": "refusal", "refusal": "no <EMAIL_ADDRESS_1>"},
    ]
    # The audio bytes are relayed, the transcript next to them is text.
    assert sent["messages"][1]["audio"] == {**AUDIO, "transcript": "call <EMAIL_ADDRESS_1>"}
    assert sent["stream_options"] == {"include_usage": True}
    assert sent["audio"] == {"voice": "alloy", "format": "wav"}


@pytest.mark.parametrize(
    "policy,body",
    [
        ({}, {"messages": "hello"}),
        ({}, {"messages": ["hello"]}),
        ({}, {"messages": [{"role": "user", "content": 5}]}),
        ({}, {"messages": [{"role": "user", "content": [{"type": "video", "url": MAIL}]}]}),
        ({}, {"messages": [{"role": "user", "content": [{"text": MAIL}]}]}),
        ({}, {"messages": [{"role": "assistant", "audio": MAIL}]}),
        ({}, {"messages": HELLO, "stream_options": {"note": MAIL}}),
        ({}, {"messages": HELLO, "audio": {"voice": "alloy", "note": MAIL}}),
        ({"opaque_content": "reject"}, {"messages": [{"role": "user", "content": [IMAGE]}]}),
        ({"opaque_content": "reject"}, {"messages": [{"role": "assistant", "audio": AUDIO}]}),
        ({"opaque_content": "reject"}, {"messages": [{"role": "user", "content": ENCODED}]}),
        ({"system": "reject"}, {"messages": [{"role": "developer", "content": "be brief"}]}),
    ],
)
async def test_strict_chat_refuses_what_it_has_no_decision_for(policy, body):
    app, completion = _chat_app({"unknown_fields": "reject", **policy})
    resp = await _chat(app, **body)
    assert resp.status_code == 400 and MAIL not in resp.text
    assert completion.await_count == 0


@pytest.mark.parametrize(
    "policy,body",
    [
        # Each field that can carry a tool definition goes through the gate.
        *[
            ({"tool_definitions": "block_only"}, {"messages": HELLO, **field})
            for field in (
                {"tools": [{"type": "function", "function": {"name": "f", "description": NAME}}]},
                {"functions": [{"name": "f", "description": NAME}]},
                {"tool_choice": {"type": "function", "function": {"name": NAME}}},
                {"function_call": {"name": NAME}},
                {"response_format": {"type": "json_schema", "json_schema": {"description": NAME}}},
            )
        ],
        ({"tool_definitions": "reject"}, {"messages": HELLO, "response_format": {"type": "text"}}),
        ({"system": "reject"}, {"messages": [{"role": "system", "content": "be brief"}]}),
        ({"system": "reject"}, {"messages": [{"role": "developer", "content": "be brief"}]}),
        ({"opaque_content": "reject"}, {"messages": [{"role": "assistant", "audio": AUDIO}]}),
        ({"opaque_content": "reject"}, {"messages": [{"role": "user", "content": [IMAGE]}]}),
        (
            {"opaque_content": "reject"},
            {"messages": [{"role": "user", "content": [{"text": "x"}]}]},
        ),
        ({"opaque_content": "reject"}, {"messages": ["hello"]}),
        # A declared Base64 payload is opaque wherever it sits in the request.
        ({"opaque_content": "reject"}, {"messages": [{"role": "user", "content": ENCODED}]}),
        ({"opaque_content": "reject"}, {"messages": HELLO, "prediction": {"content": ENCODED}}),
    ],
)
async def test_partial_chat_policy_gates_the_request(policy, body):
    # Without `unknown_fields: reject` the engine scrubs as usual and these
    # checks only ever refuse: nothing here rewrites a field.
    app, completion = _chat_app(policy, block_entities=["PERSON"])
    resp = await _chat(app, **body)
    assert resp.status_code == 400 and NAME not in resp.text
    assert completion.await_count == 0


async def test_partial_chat_policy_lets_through_what_passes_its_gates():
    tools = [{"type": "function", "function": {"name": "f", "description": "Look up an order."}}]
    app, completion = _chat_app(
        {"tool_definitions": "block_only", "opaque_content": "reject"},
        block_entities=["PERSON"],
        pii_options={"passthrough": {"system_messages": True}},
    )
    messages = [
        {"role": "system", "content": MAIL},
        {"role": "user", "content": [{"type": "text", "text": MAIL}]},
        {"role": "assistant", "content": "ok", "audio": {"id": "audio_1"}},
    ]
    resp = await _chat(app, messages=messages, tools=tools)
    assert resp.status_code == 200
    sent = completion.await_args.kwargs
    # The passthrough system message is gated, never rewritten.
    assert sent["messages"][0] == messages[0] and sent["tools"] == tools
    assert sent["messages"][1]["content"] == [{"type": "text", "text": "<EMAIL_ADDRESS_1>"}]
    # A blocked type in that passthrough message still stops the request.
    resp = await _chat(app, messages=[{"role": "system", "content": NAME}])
    assert resp.status_code == 400 and completion.await_count == 1


@pytest.mark.parametrize("route,body", [("responses", {"input": ENCODED}), ("messages", None)])
async def test_native_routes_refuse_the_same_encoded_text(route, body):
    # The chat endpoint follows the rule the native routes already had.
    app, up = make_gateway_app(gateway_options={"content_policy": {"opaque_content": "reject"}})
    body = body or {"messages": [{"role": "user", "content": ENCODED}]}
    async with client(app) as c:
        resp = await c.post("/v1/" + route, json=body)
    assert resp.status_code == 400 and up.request is None
