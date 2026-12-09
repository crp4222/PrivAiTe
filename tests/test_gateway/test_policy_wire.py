"""A real loopback HTTP provider sees the post-policy wire representation."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Thread

from privaite.app import create_app
from privaite.config.schema import PrivAiTeConfig

from .test_privacy_profiles import STRICT, client


async def test_live_http_request_bytes_and_zero_calls_after_rejection(monkeypatch):
    mailbox = "fixture.contact@example.com"
    local = "test-gateway-only-credential"
    records = []

    class Provider(BaseHTTPRequestHandler):
        def do_POST(self):  # noqa: N802
            records.append(
                (
                    self.path,
                    self.rfile.read(int(self.headers["content-length"])),
                    list(self.headers.raw_items()),
                )
            )
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.end_headers()
            if self.path.endswith("/chat/completions"):
                self.wfile.write(
                    json.dumps(
                        {
                            "id": "fixture",
                            "object": "chat.completion",
                            "model": "gpt-4o-mini",
                            "created": 1,
                            "choices": [
                                {
                                    "index": 0,
                                    "message": {
                                        "role": "assistant",
                                        "content": "<EMAIL_ADDRESS_1>",
                                    },
                                    "finish_reason": "stop",
                                }
                            ],
                        }
                    ).encode()
                )
            else:
                self.wfile.write(b"{}")

        def log_message(self, *args):
            pass

    monkeypatch.setenv("PRIVAITE_GATEWAY_KEYS", local)
    monkeypatch.setenv("PRIVAITE_API_KEYS", "fixture-core-auth")
    with ThreadingHTTPServer(("127.0.0.1", 0), Provider) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            upstream = {"base_url": f"http://127.0.0.1:{server.server_port}/v1"}
            app = create_app(
                PrivAiTeConfig.model_validate(
                    {
                        "gateway": {
                            "enabled": True,
                            "mode": "enterprise",
                            "content_policy": STRICT,
                            "anthropic": upstream,
                            "openai_responses": upstream,
                        },
                        "providers": [
                            {
                                "model_name": "test",
                                "litellm_params": {
                                    "model": "openai/gpt-4o-mini",
                                    "api_base": upstream["base_url"],
                                    "api_key": "fixture-configured-provider",
                                },
                            }
                        ],
                        "pii": {
                            "preset": "light",
                            "block_entities": ["CREDIT_CARD"],
                            "detectors": {"presidio": {"nlp_engine": "blank", "languages": ["en"]}},
                        },
                    }
                )
            )
            async with app.router.lifespan_context(app), client(app) as http:
                headers = {
                    "authorization": "Bearer fixture-provider",
                    "x-privaite-key": local,
                    "x-privaite-session": "fixture-local-session",
                }
                messages = {
                    "system": [{"type": "text", "text": mailbox}],
                    "messages": [
                        {"role": "user", "content": [{"type": "text", "text": mailbox}]},
                        {
                            "role": "assistant",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "t",
                                    "name": "notify",
                                    "input": {"contact": mailbox},
                                }
                            ],
                        },
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": "t", "content": mailbox}
                            ],
                        },
                    ],
                }
                responses = {
                    "instructions": mailbox,
                    "input": [
                        {"role": "user", "content": mailbox},
                        {
                            "type": "function_call",
                            "name": "notify",
                            "arguments": json.dumps({"to": mailbox}),
                        },
                        {
                            "type": "function_call_output",
                            "output": [{"type": "input_text", "text": mailbox}],
                        },
                    ],
                    "prompt": {"id": "p", "variables": {"contact": mailbox}},
                }
                for route, body in (
                    ("messages", messages),
                    ("messages/count_tokens", messages),
                    ("responses", responses),
                ):
                    reply = await http.post(
                        "/v1/" + route, json={"model": "test", **body}, headers=headers
                    )
                    assert reply.status_code == 200
                    path, raw, pairs = records[-1]
                    assert path == "/v1/" + route and raw.count(b"<EMAIL_ADDRESS_1>") >= 4
                    assert mailbox.encode() not in raw and local.encode() not in raw
                    lower = {k.lower(): v for k, v in pairs}
                    assert lower["authorization"] == "Bearer fixture-provider"
                    assert "x-privaite-key" not in lower and "x-privaite-session" not in lower
                chat = await http.post(
                    "/v1/chat/completions",
                    json={
                        "model": "test",
                        "messages": [
                            {"role": "system", "content": mailbox},
                            {"role": "user", "content": mailbox},
                        ],
                        "user": mailbox,
                    },
                    headers={**headers, "authorization": "Bearer fixture-core-auth"},
                )
                assert chat.status_code == 200
                assert chat.json()["choices"][0]["message"]["content"] == mailbox
                path, raw, pairs = records[-1]
                assert path == "/v1/chat/completions" and raw.count(b"<EMAIL_ADDRESS_1>") == 3
                assert mailbox.encode() not in raw
                lower = {k.lower(): v for k, v in pairs}
                assert lower["authorization"] == "Bearer fixture-configured-provider"
                assert "x-privaite-key" not in lower and "x-privaite-session" not in lower
                for body in (
                    {"tools": [{"description": "4111 1111 1111 1111"}]},
                    {"input": [{"type": "reasoning", "encrypted_content": "fixture"}]},
                    {"unknown": mailbox},
                ):
                    reply = await http.post("/v1/responses", json=body, headers=headers)
                    assert reply.status_code == 400
                assert len(records) == 4
        finally:
            server.shutdown()
            thread.join()
