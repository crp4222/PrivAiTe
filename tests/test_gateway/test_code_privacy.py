import json
import shutil
import subprocess

import httpx
import pytest

from tests.test_gateway.conftest import FakeDetector, make_gateway_app

from .test_privacy_profiles import STRICT, client

DOMAIN = "api.internal.fr"
MAIL = "engineer@example.com"


@pytest.mark.parametrize(
    "language,code",
    [
        (
            "python",
            'class CustomerService:\n    endpoint = "api.internal.fr"\n'
            '    email = "engineer@example.com"',
        ),
        (
            "java",
            'class CustomerService { String endpoint = "api.internal.fr"; '
            'String email = "engineer@example.com"; }',
        ),
    ],
)
async def test_protected_code_compiles_and_echo_restores(language, code, tmp_path):
    pytest.importorskip("tree_sitter_java")
    app, _ = make_gateway_app(
        detector=FakeDetector({DOMAIN: "DOMAIN", MAIL: "EMAIL_ADDRESS"}),
        gateway_options={"content_policy": STRICT, "code_privacy": True},
    )
    before = f"```{language}\n{code}\n```"
    sent = []

    def echo(req):
        text = json.loads(req.content)["input"]
        sent.append(text)
        return httpx.Response(200, json={"output_text": text})

    await app.state.gateway_client.aclose()
    app.state.gateway_client = httpx.AsyncClient(transport=httpx.MockTransport(echo))
    async with client(app) as c:
        for key in ("one", "one", "two"):
            resp = await c.post(
                "/v1/responses", json={"input": before}, headers={"authorization": f"Bearer {key}"}
            )
            assert resp.status_code == 200 and resp.json()["output_text"] == before
    assert sent[0] == sent[1] and sent[0] != sent[2]
    assert DOMAIN not in sent[0] and MAIL not in sent[0]
    assert "CustomerService" in sent[0] and ".example.invalid" in sent[0]
    rewritten = "\n".join(sent[0].splitlines()[1:-1])
    if language == "python":
        compile(rewritten, "<protected>", "exec")
    elif shutil.which("javac"):
        source = tmp_path / "CustomerService.java"
        source.write_text(rewritten)
        subprocess.run(["javac", str(source)], check=True, capture_output=True)


async def test_unknown_structural_substitution_is_withheld():
    pytest.importorskip("tree_sitter_python")
    app, up = make_gateway_app(
        detector=FakeDetector({"class LocalSymbol": "PERSON"}),
        gateway_options={"code_privacy": True},
    )
    async with client(app) as c:
        resp = await c.post(
            "/v1/responses", json={"input": "```python\nclass LocalSymbol:\n    pass\n```"}
        )
    assert resp.status_code == 400 and up.request is None


@pytest.mark.parametrize("protocol", ["messages", "responses"])
@pytest.mark.parametrize("stream", [False, True])
async def test_verified_tool_path_round_trip(tmp_path, protocol, stream):
    target = tmp_path / "notes.txt"
    target.write_text("synthetic note")
    app, _ = make_gateway_app(
        detector=FakeDetector({str(target): "FILE_PATH"}),
        gateway_options={"tool_paths": {"read_file": {"argument": "path", "root": str(tmp_path)}}},
    )
    alias = "<FILE_PATH_1>"
    arguments = json.dumps({"path": alias})
    item = {"type": "function_call", "name": "read_file", "id": "item", "arguments": arguments}
    block = {"type": "tool_use", "name": "read_file", "id": "tool", "input": {"path": alias}}

    def capture(req):
        assert str(target).encode() not in req.content and alias.encode() in req.content
        if not stream:
            return httpx.Response(
                200, json={"content": [block]} if protocol == "messages" else {"output": [item]}
            )
        if protocol == "messages":
            events = [
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {**block, "input": {}},
                },
                *[
                    {
                        "type": "content_block_delta",
                        "index": 0,
                        "delta": {"type": "input_json_delta", "partial_json": s},
                    }
                    for s in (arguments[:11], arguments[11:])
                ],
                {"type": "content_block_stop", "index": 0},
                {"type": "message_stop"},
            ]
        else:
            events = [
                {
                    "type": "response.output_item.added",
                    "output_index": 0,
                    "item": {**item, "arguments": ""},
                },
                *[
                    {
                        "type": "response.function_call_arguments.delta",
                        "output_index": 0,
                        "item_id": "item",
                        "delta": s,
                    }
                    for s in (arguments[:11], arguments[11:])
                ],
                {
                    "type": "response.function_call_arguments.done",
                    "output_index": 0,
                    "item_id": "item",
                    "arguments": arguments,
                },
                {"type": "response.output_item.done", "output_index": 0, "item": item},
                {"type": "response.completed", "response": {"output": [item]}},
            ]
        data = "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events)
        return httpx.Response(200, content=data, headers={"content-type": "text/event-stream"})

    await app.state.gateway_client.aclose()
    app.state.gateway_client = httpx.AsyncClient(transport=httpx.MockTransport(capture))
    body = (
        {"messages": [{"role": "user", "content": str(target)}]}
        if protocol == "messages"
        else {"input": str(target)}
    )
    async with client(app) as c:
        r = await c.post("/v1/" + protocol, json={**body, "stream": stream})
    assert r.status_code == 200, r.text
    if stream:
        events = [json.loads(line[6:]) for line in r.text.splitlines() if line.startswith("data: ")]
        if protocol == "messages":
            args = "".join(
                e["delta"]["partial_json"] for e in events if e["type"] == "content_block_delta"
            )
        else:
            args = "".join(
                e["delta"] for e in events if e["type"] == "response.function_call_arguments.delta"
            )
        restored = json.loads(args)["path"]
    elif protocol == "messages":
        restored = r.json()["content"][0]["input"]["path"]
    else:
        restored = json.loads(r.json()["output"][0]["arguments"])["path"]
    assert restored == str(target)
    assert target.read_text() == "synthetic note"


@pytest.mark.parametrize("argument", ["<FILE_PATH_1>/other", "<FILE_PATH_2>", "new-file"])
async def test_ambiguous_tool_path_withheld(tmp_path, argument):
    target = str(tmp_path / "notes")
    app, up = make_gateway_app(
        detector=FakeDetector({target: "FILE_PATH"}),
        gateway_options={"tool_paths": {"read_file": {"argument": "path", "root": str(tmp_path)}}},
    )
    up.set_json(
        {
            "output": [
                {
                    "type": "function_call",
                    "name": "read_file",
                    "arguments": json.dumps({"path": argument}),
                }
            ]
        }
    )
    async with client(app) as c:
        r = await c.post("/v1/responses", json={"input": target})
    assert r.status_code == 502 and argument not in r.text


async def test_truncated_or_outside_tool_call_stream_emits_no_event(tmp_path):
    outside = str(tmp_path.parent / "outside.txt")
    app, up = make_gateway_app(
        detector=FakeDetector({outside: "FILE_PATH"}),
        gateway_options={"tool_paths": {"read_file": {"argument": "path", "root": str(tmp_path)}}},
    )
    start = {
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "tool_use",
            "id": "t",
            "name": "read_file",
            "input": {"path": "<FILE_PATH_1>"},
        },
    }
    async with client(app) as c:
        for frames in ([start], [start, {"type": "content_block_stop", "index": 0}]):
            up.set_sse([(e["type"], e) for e in frames])
            r = await c.post(
                "/v1/messages",
                json={"messages": [{"role": "user", "content": outside}], "stream": True},
            )
            assert r.status_code == 502 and "event:" not in r.text and outside not in r.text


@pytest.mark.parametrize("fault", ["wrong_index", "early_done", "after_stop", "changed_call_id"])
async def test_action_events_must_agree_before_release(tmp_path, fault):
    target = str(tmp_path / "fixture.txt")
    app, provider = make_gateway_app(
        detector=FakeDetector({target: "FILE_PATH"}),
        gateway_options={"tool_paths": {"read_file": {"argument": "path", "root": str(tmp_path)}}},
    )
    item = {
        "type": "function_call",
        "id": "i",
        "call_id": "c",
        "name": "read_file",
        "arguments": json.dumps({"path": "<FILE_PATH_1>"}),
    }
    start = {"type": "response.output_item.added", "output_index": 0, "item": item}
    stop = {
        "type": "response.output_item.done",
        "output_index": 1 if fault == "wrong_index" else 0,
        "item": {**item, "call_id": "other"} if fault == "changed_call_id" else item,
    }
    done = {"type": "response.completed", "response": {"output": [item]}}
    frames = [start, stop, done]
    if fault == "early_done":
        frames.insert(1, None)
    if fault == "after_stop":
        frames.append(start)
    provider.headers = {"content-type": "text/event-stream"}
    provider.body = "".join(
        "data: [DONE]\n\n" if frame is None else f"data: {json.dumps(frame)}\n\n"
        for frame in frames
    ).encode()
    async with client(app) as c:
        r = await c.post("/v1/responses", json={"input": target, "stream": True})
    assert r.status_code == 502 and "data:" not in r.text and target not in r.text


async def test_identifier_renaming_across_two_python_modules(tmp_path):
    import sys

    pytest.importorskip("tree_sitter_python")
    app, capture = make_gateway_app(
        detector=FakeDetector({"PrivateClass": "ORGANIZATION"}),
        gateway_options={"code_privacy": True, "content_policy": STRICT},
    )
    sources = {
        "alpha.py": '"""élève"""\nclass PrivateClass:\n    value = 42',
        "beta.py": "from alpha import PrivateClass as Selected\nassert Selected.value == 42",
    }
    for name, code in sources.items():
        (tmp_path / name).write_text(code)
    subprocess.run([sys.executable, "-B", "beta.py"], cwd=tmp_path, check=True, capture_output=True)
    async with client(app) as c:
        for name, code in sources.items():
            r = await c.post(
                "/v1/responses",
                json={"input": f"```python\n{code}\n```"},
                headers={"authorization": "Bearer fixture"},
            )
            assert r.status_code == 200
            protected = capture.sent_json()["input"]
            assert "PrivateClass" not in protected
            (tmp_path / name).write_text("\n".join(protected.splitlines()[1:-1]))
    subprocess.run([sys.executable, "-B", "beta.py"], cwd=tmp_path, check=True, capture_output=True)


async def test_decoded_argument_literal_is_reserved_before_prompt():
    app, capture = make_gateway_app(
        detector=FakeDetector({MAIL: "EMAIL_ADDRESS"}), gateway_options={"content_policy": STRICT}
    )
    body = {
        "instructions": MAIL,
        "input": [
            {
                "type": "function_call",
                "name": "read",
                "arguments": r'{"literal":"\u003cEMAIL_ADDRESS_1\u003e"}',
            }
        ],
    }
    async with client(app) as c:
        r = await c.post("/v1/responses", json=body)
    assert r.status_code == 200
    assert capture.sent_json()["instructions"] == "<EMAIL_ADDRESS_2>"
    assert (
        json.loads(capture.sent_json()["input"][0]["arguments"])["literal"] == "<EMAIL_ADDRESS_1>"
    )
