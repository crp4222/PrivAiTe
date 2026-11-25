from __future__ import annotations

import importlib.util
import json
import types
from pathlib import Path

import pytest

GUARDRAIL_PATH = (
    Path(__file__).resolve().parents[2] / "integrations" / "litellm" / "privaite_guardrail.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("privaite_guardrail", GUARDRAIL_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _guardrail():
    module = _load()
    return module.PrivaiteGuardrail(
        guardrail_name="privaite", preset="light", languages="en", deanonymize=True
    )


@pytest.mark.asyncio
async def test_pre_call_scrubs_structured_secret_in_tool_output():
    gr = _guardrail()
    data = await gr.async_pre_call_hook(
        None,
        None,
        {"messages": [{"role": "tool", "content": "INFO status=ok\npresented_key=fixture-only"}]},
        "completion",
    )
    assert "fixture-only" not in data["messages"][0]["content"]
    assert "presented_key=" in data["messages"][0]["content"]


@pytest.mark.asyncio
async def test_pre_call_anonymizes_text_and_tool_call_args():
    gr = _guardrail()
    data = {
        "messages": [
            {"role": "user", "content": "I am Marie Dupont, email marie.dupont@acme.com"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "save",
                            "arguments": json.dumps(
                                {"name": "Marie Dupont", "email": "marie.dupont@acme.com"}
                            ),
                        },
                    }
                ],
            },
        ]
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    serialized = json.dumps(data["messages"])

    # the differentiator: PII gone from message text AND from tool-call arguments
    assert "Marie Dupont" not in serialized
    assert "marie.dupont@acme.com" not in serialized
    assert data.get("metadata", {}).get("privaite_map")


@pytest.mark.asyncio
async def test_pre_call_clears_client_supplied_map():
    # metadata is caller-controlled at the proxy boundary: a client-supplied
    # privaite_map must be dropped so it can never drive post-call restoration
    # of the model's output to attacker-chosen content.
    gr = _guardrail()
    data = {
        "messages": [{"role": "user", "content": "please summarize the report"}],
        "metadata": {"privaite_map": {"PLACEHOLDER": "attacker text"}},
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    result_map = data.get("metadata", {}).get("privaite_map") or {}
    assert "PLACEHOLDER" not in result_map
    assert "attacker text" not in result_map.values()


@pytest.mark.asyncio
async def test_post_call_restores_text_and_tool_call_args():
    gr = _guardrail()
    data = {
        "messages": [{"role": "user", "content": "I am Marie Dupont, email marie.dupont@acme.com"}]
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    person = next(f for f, o in fakes.items() if o == "Marie Dupont")
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")

    # the model only ever saw the placeholders, so it echoes them back
    message = types.SimpleNamespace(
        content=f"Noted {person} at {email}",
        tool_calls=[
            types.SimpleNamespace(
                function=types.SimpleNamespace(
                    arguments=json.dumps({"name": person, "email": email})
                )
            )
        ],
        function_call=None,
    )
    response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    out = await gr.async_post_call_success_hook(data, None, response)
    restored = out.choices[0].message.content
    restored_args = out.choices[0].message.tool_calls[0].function.arguments

    assert "Marie Dupont" in restored
    assert "marie.dupont@acme.com" in restored
    assert "Marie Dupont" in restored_args
    assert "marie.dupont@acme.com" in restored_args


@pytest.mark.asyncio
async def test_post_call_restores_reasoning_and_legacy_function_call_arguments():
    # Non-streaming restoration has to cover the same fields as the proxy: the
    # model can echo placeholders in a reasoning trace or in legacy function
    # calls just as easily as in content/tool_calls.
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "I am Marie Dupont"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    person = next(fake for fake, original in fakes.items() if original == "Marie Dupont")

    message = types.SimpleNamespace(
        content=f"Hello {person}",
        reasoning_content=f"Considering {person}",
        reasoning=f"Checked {person}",
        tool_calls=None,
        function_call=types.SimpleNamespace(arguments=json.dumps({"recipient": person})),
    )
    response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    out = await gr.async_post_call_success_hook(data, None, response)
    restored = out.choices[0].message
    assert restored.content == "Hello Marie Dupont"
    assert restored.reasoning_content == "Considering Marie Dupont"
    assert restored.reasoning == "Checked Marie Dupont"
    assert json.loads(restored.function_call.arguments) == {"recipient": "Marie Dupont"}
    assert "privaite_map" not in data["metadata"]


def test_event_hook_forces_both_pre_and_post():
    module = _load()
    # a `mode: post_call` config must NOT skip pre_call anonymization
    gr = module.PrivaiteGuardrail(guardrail_name="privaite", event_hook="post_call")
    assert "pre_call" in gr.event_hook and "post_call" in gr.event_hook
    gr2 = module.PrivaiteGuardrail(guardrail_name="privaite", event_hook=["pre_call"])
    assert "pre_call" in gr2.event_hook and "post_call" in gr2.event_hook
    gr3 = module.PrivaiteGuardrail(guardrail_name="privaite")
    assert "pre_call" in gr3.event_hook and "post_call" in gr3.event_hook


@pytest.mark.asyncio
async def test_pre_call_mutates_messages_in_place_and_post_call_pops_map():
    gr = _guardrail()
    messages = [{"role": "user", "content": "I am Marie Dupont, email marie.dupont@acme.com"}]
    data = {"messages": messages}
    data = await gr.async_pre_call_hook(None, None, data, "completion")

    # mutated in place (same list object) so the proxy's shallow body snapshot is
    # anonymized, not the original raw-PII messages
    assert data["messages"] is messages
    assert "Marie Dupont" not in json.dumps(messages)
    assert "marie.dupont@acme.com" not in json.dumps(messages)

    # the reversible map is consumed (popped) by the post-call hook so it cannot
    # be persisted to spend logs
    assert "privaite_map" in data["metadata"]
    response = types.SimpleNamespace(
        choices=[
            types.SimpleNamespace(
                message=types.SimpleNamespace(content="ok", tool_calls=None, function_call=None)
            )
        ]
    )
    await gr.async_post_call_success_hook(data, None, response)
    assert "privaite_map" not in data["metadata"]


@pytest.mark.asyncio
async def test_streaming_restores_tool_call_arguments():
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "email marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")

    # split the placeholder across two streamed tool-call argument chunks
    mid = len(email) // 2
    part1, part2 = email[:mid], email[mid:]

    def _chunk(args, finish=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    index=0,
                    delta=types.SimpleNamespace(
                        content=None,
                        tool_calls=[
                            types.SimpleNamespace(
                                index=0, function=types.SimpleNamespace(arguments=args)
                            )
                        ],
                        function_call=None,
                    ),
                    finish_reason=finish,
                )
            ]
        )

    async def _source():
        yield _chunk('{"email": "' + part1)
        yield _chunk(part2 + '"}', finish="stop")

    out = ""
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            for tc in choice.delta.tool_calls or []:
                if tc.function and tc.function.arguments:
                    out += tc.function.arguments

    assert "marie.dupont@acme.com" in out
    assert email not in out


@pytest.mark.asyncio
async def test_responses_api_input_anonymized_and_output_restored():
    gr = _guardrail()
    body = {"input": "I am Marie Dupont, email marie.dupont@acme.com"}
    data = {
        "input": "I am Marie Dupont, email marie.dupont@acme.com",
        "proxy_server_request": {"body": body},
    }
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")

    # input anonymized, and the shallow body snapshot fixed (no raw PII left)
    assert "Marie Dupont" not in data["input"]
    assert "marie.dupont@acme.com" not in data["input"]
    assert "Marie Dupont" not in body["input"]
    fakes = data["metadata"]["privaite_map"]
    person = next(f for f, o in fakes.items() if o == "Marie Dupont")
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")

    # the model echoes placeholders inside a Responses-style output
    response = types.SimpleNamespace(
        output=[
            {
                "type": "message",
                "content": [{"type": "output_text", "text": f"Noted {person}"}],
            },
            types.SimpleNamespace(
                type="function_call",
                content=None,
                arguments=json.dumps({"email": email}),
            ),
        ]
    )
    out = await gr.async_post_call_success_hook(data, None, response)

    assert out.output[0]["content"][0]["text"] == "Noted Marie Dupont"
    assert "marie.dupont@acme.com" in out.output[1].arguments
    assert "privaite_map" not in data["metadata"]


@pytest.mark.asyncio
async def test_responses_both_messages_and_input_are_anonymized():
    # a crafted /v1/responses body with decoy messages + PII in input: neither
    # source may be left un-anonymized.
    gr = _guardrail()
    messages = [{"role": "user", "content": "hi"}]
    data = {"messages": messages, "input": "reach me at carol.smith@example.net"}
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert "carol.smith@example.net" not in data["input"]
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_responses_mixed_input_list_is_fully_scanned():
    # An agentic Responses turn: a role message + a function_call_output + a bare
    # string. The old homogeneity check wrapped the whole list as one content and
    # left the non-message items (and their PII) raw. Every item must be scanned.
    gr = _guardrail()
    data = {
        "input": [
            {"role": "user", "content": "I am Marie Dupont"},
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": "tool says carol.smith@example.net",
            },
            "also reach paul@acme.org",
        ]
    }
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")
    serialized = json.dumps(data["input"])

    assert "Marie Dupont" not in serialized
    assert "carol.smith@example.net" not in serialized
    assert "paul@acme.org" not in serialized
    assert data["metadata"]["privaite_map"]
    # structure preserved: the tool item keeps its type and call_id
    assert data["input"][1]["type"] == "function_call_output"
    assert data["input"][1]["call_id"] == "c1"


@pytest.mark.asyncio
async def test_responses_input_text_content_parts_are_scanned():
    # A top-level list of content parts ({"type":"input_text","text":...}) is
    # neither a role-message list nor a string; its text must still be scrubbed.
    gr = _guardrail()
    parts = [{"type": "input_text", "text": "Hi Marie Dupont"}]
    data = {"input": parts}
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert "Marie Dupont" not in data["input"][0]["text"]
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_responses_function_call_arguments_are_anonymized_in_body_snapshot():
    # LiteLLM's Responses request body is shallow-copied before hooks run. A
    # function_call input item must therefore be scrubbed in the shared list as
    # well as in data["input"], otherwise the provider snapshot leaks PII.
    gr = _guardrail()
    input_items = [
        {
            "type": "function_call",
            "call_id": "c1",
            "name": "lookup",
            "arguments": json.dumps({"name": "Marie Dupont", "email": "marie.dupont@acme.com"}),
        }
    ]
    body = {"input": input_items}
    data = {"input": input_items, "proxy_server_request": {"body": body}}

    out = await gr.async_pre_call_hook(None, None, data, "aresponses")
    serialized = json.dumps(out["input"])
    snapshot = json.dumps(body["input"])

    assert "Marie Dupont" not in serialized
    assert "marie.dupont@acme.com" not in serialized
    assert "Marie Dupont" not in snapshot
    assert "marie.dupont@acme.com" not in snapshot
    assert out["input"][0]["type"] == "function_call"
    assert out["input"][0]["call_id"] == "c1"
    assert out["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_responses_mixed_input_list_enforces_block_gate():
    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    from fastapi import HTTPException

    data = {"input": [{"type": "function_call_output", "output": "bob@leak.com"}]}
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_responses_function_call_arguments_enforce_block_gate():
    # The hard policy gate must apply to Responses function_call arguments, not
    # just tool-output text. A rejected hook returns no body to LiteLLM and never
    # leaves a reversible map in metadata.
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    data = {
        "input": [
            {
                "type": "function_call",
                "call_id": "c1",
                "arguments": json.dumps({"email": "bob@leak.com"}),
            }
        ],
        "metadata": {"privaite_map": {"<PERSON_1>": "attacker-controlled"}},
    }

    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "aresponses")

    assert ei.value.status_code == 400
    assert "bob@leak.com" not in str(ei.value.detail)
    assert "privaite_map" not in data["metadata"]


@pytest.mark.asyncio
async def test_responses_custom_tool_call_input_and_list_output_are_scanned():
    # Codex's shell tool is a custom tool: the command travels in
    # custom_tool_call.input and the file contents come back as a
    # custom_tool_call_output whose `output` is a LIST of {type, text} parts.
    # Both were forwarded raw before the gateway parity sync; the list-output
    # shape is the exact leak class that let file contents through.
    gr = _guardrail()
    input_items = [
        {
            "type": "custom_tool_call",
            "call_id": "c1",
            "name": "shell",
            "input": "grep marie.dupont@acme.com notes.txt",
        },
        {
            "type": "custom_tool_call_output",
            "call_id": "c1",
            "output": [
                {"type": "input_text", "text": "I am Marie Dupont, email marie.dupont@acme.com"}
            ],
        },
    ]
    body = {"input": input_items}
    data = {"input": input_items, "proxy_server_request": {"body": body}}
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")
    serialized = json.dumps(data["input"])

    assert "Marie Dupont" not in serialized
    assert "marie.dupont@acme.com" not in serialized
    # the body snapshot aliases the same list: anonymized there too
    assert "marie.dupont@acme.com" not in json.dumps(body["input"])
    # structure preserved: part type, call ids, item types
    assert data["input"][0]["call_id"] == "c1"
    assert data["input"][1]["output"][0]["type"] == "input_text"
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_responses_mcp_call_scrubs_both_arguments_and_output():
    # Regression: the old scan stopped at the FIRST text field it found, so an
    # mcp_call carrying both `arguments` and `output` leaked one of them.
    gr = _guardrail()
    data = {
        "input": [
            {
                "type": "mcp_call",
                "id": "m1",
                "server_label": "crm",
                "name": "lookup",
                "arguments": json.dumps({"email": "marie.dupont@acme.com"}),
                "output": "found carol.smith@example.net",
            }
        ]
    }
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")
    item = data["input"][0]

    assert "marie.dupont@acme.com" not in item["arguments"]
    assert "carol.smith@example.net" not in item["output"]
    # arguments are JSON-parsed and walked, so they stay valid JSON
    assert "email" in json.loads(item["arguments"])


@pytest.mark.asyncio
async def test_responses_computer_call_action_scrubbed_screenshot_untouched():
    # A typed action carrier is scanned (action AND actions), while the paired
    # computer_call_output screenshot is binary: rewriting its base64 corrupts
    # it, so it must be relayed byte-for-byte.
    gr = _guardrail()
    screenshot_item = {
        "type": "computer_call_output",
        "call_id": "c1",
        "output": {
            "type": "computer_screenshot",
            "image_url": "data:image/png;base64,bytes-marie.dupont@acme.com-bytes",
        },
    }
    data = {
        "input": [
            {
                "type": "computer_call",
                "call_id": "c1",
                "action": {"type": "type", "text": "email marie.dupont@acme.com"},
                "actions": [{"type": "type", "text": "cc carol.smith@example.net"}],
                "status": "completed",
            },
            dict(screenshot_item),
        ]
    }
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")

    assert "marie.dupont@acme.com" not in data["input"][0]["action"]["text"]
    assert "carol.smith@example.net" not in data["input"][0]["actions"][0]["text"]
    assert data["input"][1] == screenshot_item


@pytest.mark.asyncio
async def test_responses_typed_action_carriers_are_scanned():
    # The remaining typed carriers: shell command, patch diff, file-search
    # queries/results, interpreter code/logs. None of these were scanned before
    # the gateway parity sync.
    gr = _guardrail()
    data = {
        "input": [
            {
                "type": "local_shell_call",
                "call_id": "s1",
                "action": {"type": "exec", "command": ["echo", "marie.dupont@acme.com"]},
            },
            {
                "type": "apply_patch_call",
                "call_id": "p1",
                "operation": {
                    "type": "update_file",
                    "path": "notes.txt",
                    "diff": "+contact marie.dupont@acme.com",
                },
            },
            {
                "type": "file_search_call",
                "id": "f1",
                "queries": ["contract of marie.dupont@acme.com"],
                "results": [
                    {"file_id": "file-1", "score": 0.9, "text": "signed by carol.smith@example.net"}
                ],
            },
            {
                "type": "code_interpreter_call",
                "id": "ci1",
                "code": "send('marie.dupont@acme.com')",
                "outputs": [{"type": "logs", "logs": "emailed carol.smith@example.net"}],
            },
        ]
    }
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")
    serialized = json.dumps(data["input"])

    assert "marie.dupont@acme.com" not in serialized
    assert "carol.smith@example.net" not in serialized
    # typed fields keep their structure around the scrubbed leaves
    assert data["input"][0]["action"]["type"] == "exec"
    assert data["input"][1]["operation"]["path"] == "notes.txt"
    assert data["input"][2]["results"][0]["file_id"] == "file-1"
    assert data["input"][3]["outputs"][0]["type"] == "logs"


@pytest.mark.asyncio
async def test_responses_prompt_variables_scrubbed_binary_variable_untouched():
    # prompt.variables carry user data (the template id/version do not); a
    # variables-only request must not slip past the pre-call early return. File
    # variables are binary payloads: relayed whole.
    gr = _guardrail()
    file_variable = {
        "type": "input_file",
        "file_data": "AAmarie.dupont@acme.comAA",
        "filename": "x.pdf",
    }
    prompt = {
        "id": "pmpt_1",
        "version": "2",
        "variables": {
            "customer": "our customer is Marie Dupont",
            "note": {"type": "input_text", "text": "email marie.dupont@acme.com"},
            "attachment": dict(file_variable),
        },
    }
    body = {"prompt": prompt}
    data = {"prompt": prompt, "proxy_server_request": {"body": body}}
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")
    variables = data["prompt"]["variables"]

    assert "Marie Dupont" not in variables["customer"]
    assert "marie.dupont@acme.com" not in variables["note"]["text"]
    assert variables["attachment"] == file_variable
    assert data["prompt"]["id"] == "pmpt_1"
    # the snapshot aliases the same prompt dict, so it is anonymized too
    assert body["prompt"] is data["prompt"]
    assert "Marie Dupont" not in json.dumps(body["prompt"])
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_responses_opaque_and_binary_items_relayed_byte_for_byte():
    # Encrypted reasoning is validated by the provider and an image part is
    # base64: scrubbing either corrupts the item without removing anything a
    # text detector could find. The sibling text part is still scanned.
    gr = _guardrail()
    reasoning_item = {
        "type": "reasoning",
        "id": "rs1",
        "encrypted_content": "gAAAA-marie.dupont@acme.com-opaque",
        "summary": [],
    }
    image_part = {
        "type": "input_image",
        "image_url": "data:image/png;base64,marie.dupont@acme.com",
    }
    data = {
        "input": [
            dict(reasoning_item),
            {
                "type": "function_call_output",
                "call_id": "c1",
                "output": [
                    {"type": "input_text", "text": "sent to carol.smith@example.net"},
                    dict(image_part),
                ],
            },
        ]
    }
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")

    assert data["input"][0] == reasoning_item
    output = data["input"][1]["output"]
    assert "carol.smith@example.net" not in output[0]["text"]
    assert output[1] == image_part


@pytest.mark.asyncio
async def test_completions_string_prompt_scrubbed_including_snapshot():
    # /v1/completions user text travels in a top-level string `prompt`; it used
    # to bypass the guardrail entirely (only prompt.variables was scanned). It
    # must be scrubbed, and the shallow body snapshot overwritten like `suffix`.
    gr = _guardrail()
    body = {"prompt": "ping Marie Dupont at marie.dupont@acme.com"}
    data = dict(body, proxy_server_request={"body": body})
    data = await gr.async_pre_call_hook(None, None, data, "atext_completion")

    assert "marie.dupont@acme.com" not in data["prompt"]
    assert "Marie Dupont" not in data["prompt"]
    assert "marie.dupont@acme.com" not in body["prompt"]
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_completions_prompt_list_of_strings_scrubbed_in_place():
    # The batch-completions shape: `prompt` is a list of strings. Scrubbed
    # slot-wise on the SAME list object so the aliased snapshot is fixed too.
    gr = _guardrail()
    prompt = ["no pii here", "mail marie.dupont@acme.com"]
    data = {"prompt": prompt, "proxy_server_request": {"body": {"prompt": prompt}}}
    data = await gr.async_pre_call_hook(None, None, data, "atext_completion")

    assert data["prompt"] is prompt  # same object, snapshot alias holds
    assert prompt[0] == "no pii here"
    assert "marie.dupont@acme.com" not in prompt[1]
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_completions_tokenized_prompt_passes_through_unchanged():
    # Tokenized (integer-array) prompts are a documented not-scanned surface:
    # the walker only rewrites string leaves, so token ids survive untouched
    # and no reversible map is produced.
    gr = _guardrail()
    prompt = [[1512, 318, 262], [764, 25, 42]]
    data = {"prompt": prompt}
    data = await gr.async_pre_call_hook(None, None, data, "atext_completion")

    assert data["prompt"] == [[1512, 318, 262], [764, 25, 42]]
    assert "privaite_map" not in (data.get("metadata") or {})


@pytest.mark.asyncio
async def test_pre_call_early_returns_when_nothing_scannable(monkeypatch):
    # No messages, no input, no prompt text and no auxiliary fields: the hook
    # must return early without spinning up the engine (a Responses template
    # reference without variables carries no user text).
    gr = _guardrail()

    async def _boom(_languages):
        raise AssertionError("engine must not be built with nothing to scan")

    monkeypatch.setattr(gr, "_engine_for", _boom)
    data = {"prompt": {"id": "pmpt_1", "version": "2"}, "user": "u1"}
    out = await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert out is data
    assert "metadata" not in out


@pytest.mark.asyncio
async def test_block_gate_covers_completions_prompt():
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    data = {"prompt": "mail bob@leak.com"}
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "atext_completion")
    assert ei.value.status_code == 400
    assert "bob@leak.com" not in str(ei.value.detail)


@pytest.mark.asyncio
async def test_responses_custom_tool_output_list_enforces_block_gate():
    # The hard policy gate must cover the newly scanned list-of-parts output
    # path too, not only string outputs.
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    data = {
        "input": [
            {
                "type": "custom_tool_call_output",
                "call_id": "c1",
                "output": [{"type": "input_text", "text": "bob@leak.com"}],
            }
        ]
    }
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert ei.value.status_code == 400
    assert "bob@leak.com" not in str(ei.value.detail)


@pytest.mark.asyncio
async def test_pre_call_failure_clears_map_and_aborts_before_returning_data(monkeypatch):
    # A detector error has no allow-through path in the guardrail. The hook
    # propagates it before returning a request to LiteLLM and discards any
    # caller-supplied reversible map at the boundary.
    gr = _guardrail()

    class FailingEngine:
        async def process_request(self, messages, other_fields=None):
            raise RuntimeError("detector unavailable")

    async def _failing_engine_for(_languages):
        return FailingEngine()

    monkeypatch.setattr(gr, "_engine_for", _failing_engine_for)
    messages = [{"role": "user", "content": "Marie Dupont"}]
    data = {
        "messages": messages,
        "metadata": {"privaite_map": {"<PERSON_1>": "attacker-controlled"}},
    }

    with pytest.raises(RuntimeError, match="detector unavailable"):
        await gr.async_pre_call_hook(None, None, data, "completion")

    assert messages[0]["content"] == "Marie Dupont"
    assert "privaite_map" not in data["metadata"]


@pytest.mark.asyncio
async def test_streaming_restores_reasoning_content():
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "email marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")

    def _chunk(reasoning, finish=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    index=0,
                    delta=types.SimpleNamespace(
                        content=None,
                        tool_calls=None,
                        function_call=None,
                        reasoning_content=reasoning,
                    ),
                    finish_reason=finish,
                )
            ]
        )

    async def _source():
        yield _chunk("the user is " + email)
        yield _chunk(None, finish="stop")

    out = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            rc = getattr(choice.delta, "reasoning_content", None)
            if rc:
                out.append(rc)
    joined = "".join(out)
    assert "marie.dupont@acme.com" in joined
    assert email not in joined


@pytest.mark.asyncio
async def test_streaming_flushes_tool_tail_on_same_finish_chunk():
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "email marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")
    mid = len(email) // 2

    def _chunk(args, finish=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    index=0,
                    delta=types.SimpleNamespace(
                        content=None,
                        tool_calls=[
                            types.SimpleNamespace(
                                index=0, function=types.SimpleNamespace(arguments=args)
                            )
                        ],
                        function_call=None,
                    ),
                    finish_reason=finish,
                )
            ]
        )

    async def _source():
        yield _chunk('{"e": "' + email[:mid])
        # last fragment rides on the finish chunk: the held tail must flush
        yield _chunk(email[mid:] + '"}', finish="tool_calls")

    out = ""
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            for tc in choice.delta.tool_calls or []:
                if tc.function and tc.function.arguments:
                    out += tc.function.arguments
    assert "marie.dupont@acme.com" in out
    assert email not in out


@pytest.mark.asyncio
async def test_post_call_failure_hook_pops_map():
    gr = _guardrail()
    rd = {"metadata": {"privaite_map": {"<PERSON_1>": "X"}, "other": 1}}
    assert await gr.async_post_call_failure_hook(rd, RuntimeError("x"), None) is None
    assert "privaite_map" not in rd["metadata"]
    assert rd["metadata"]["other"] == 1
    assert await gr.async_post_call_failure_hook({}, RuntimeError("x"), None) is None
    assert await gr.async_post_call_failure_hook(None, RuntimeError("x"), None) is None


def test_block_entities_parsed_from_string_and_list():
    module = _load()
    g1 = module.PrivaiteGuardrail(guardrail_name="p", block_entities="US_SSN, CREDIT_CARD")
    assert g1.block_entities == ["US_SSN", "CREDIT_CARD"]
    g2 = module.PrivaiteGuardrail(guardrail_name="p", block_entities=["EMAIL_ADDRESS"])
    assert g2.block_entities == ["EMAIL_ADDRESS"]
    assert module.PrivaiteGuardrail(guardrail_name="p").block_entities == []


@pytest.mark.asyncio
async def test_prediction_content_scrubbed_and_snapshot_aliased():
    # OpenAI predicted outputs (`prediction.content`) carry the client's current
    # document; LiteLLM forwards the field verbatim, so the guardrail must scrub
    # it (core 0.3.3 parity). The prediction dict is aliased by the proxy's
    # shallow body snapshot: rebinding the key on the SAME dict fixes both.
    gr = _guardrail()
    prediction = {
        "type": "content",
        "content": "Report written by Marie Dupont (marie.dupont@acme.com).",
    }
    data = {
        "messages": [{"role": "user", "content": "update the doc"}],
        "prediction": prediction,
        "proxy_server_request": {"body": {"prediction": prediction}},
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")

    sent = data["prediction"]["content"]
    assert "Marie Dupont" not in sent
    assert "marie.dupont@acme.com" not in sent
    assert data["prediction"]["type"] == "content"
    # the snapshot aliases the same dict, so it is anonymized too
    assert data["proxy_server_request"]["body"]["prediction"] is data["prediction"]
    assert "marie.dupont@acme.com" not in json.dumps(data["proxy_server_request"]["body"])
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_prediction_content_part_list_scrubbed():
    # prediction.content may also be an array of {"type": "text", "text": ...}.
    gr = _guardrail()
    data = {
        "messages": [{"role": "user", "content": "update the doc"}],
        "prediction": {
            "type": "content",
            "content": [{"type": "text", "text": "Author: marie.dupont@acme.com"}],
        },
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    parts = data["prediction"]["content"]
    assert "marie.dupont@acme.com" not in json.dumps(parts)
    assert parts[0]["type"] == "text"


@pytest.mark.asyncio
async def test_web_search_user_location_scrubbed():
    # no messages either: user_location alone must also defeat the pre-call
    # early return, like prediction and suffix.
    gr = _guardrail()
    data = {
        "web_search_options": {
            "user_location": {
                "type": "approximate",
                "approximate": {"city": "office of marie.dupont@acme.com", "country": "FR"},
            }
        },
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    sent = data["web_search_options"]["user_location"]
    assert "marie.dupont@acme.com" not in json.dumps(sent)
    assert sent["approximate"]["country"] == "FR"


@pytest.mark.asyncio
async def test_aux_fields_share_the_message_mapping():
    # messages and prediction are scrubbed into ONE reversible map: the same
    # original value found in both surfaces maps to the same placeholder.
    gr = _guardrail()
    data = {
        "messages": [{"role": "user", "content": "mail marie.dupont@acme.com"}],
        "prediction": {"type": "content", "content": "mail marie.dupont@acme.com"},
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    placeholders = [f for f, o in fakes.items() if o == "marie.dupont@acme.com"]
    assert len(placeholders) == 1
    assert placeholders[0] in data["messages"][0]["content"]
    assert placeholders[0] in data["prediction"]["content"]


@pytest.mark.asyncio
async def test_completions_suffix_scrubbed_including_snapshot():
    # Fill-in-the-middle: `suffix` is user text and rides the request verbatim.
    # It is a TOP-LEVEL string, so the shallow body snapshot must be overwritten
    # explicitly (rebinding data["suffix"] alone leaves the raw copy behind).
    gr = _guardrail()
    body = {"prompt": "def send():", "suffix": "# ping Marie Dupont at marie.dupont@acme.com"}
    data = dict(body, proxy_server_request={"body": body})
    data = await gr.async_pre_call_hook(None, None, data, "atext_completion")

    assert "marie.dupont@acme.com" not in data["suffix"]
    assert "marie.dupont@acme.com" not in body["suffix"]
    # the prompt is scanned too; with no PII in it, it passes through unchanged
    assert data["prompt"] == "def send():"
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_prediction_only_request_is_not_early_returned():
    # A request whose only user text sits in an auxiliary field must not slip
    # past the pre-call early return.
    gr = _guardrail()
    data = {"prediction": {"type": "content", "content": "reach marie.dupont@acme.com"}}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    assert "marie.dupont@acme.com" not in data["prediction"]["content"]
    assert data["metadata"]["privaite_map"]


@pytest.mark.asyncio
async def test_block_gate_covers_prediction_content():
    # The block gate is part of the single choke point, so a blocked type found
    # ONLY in prediction.content must reject the whole request.
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    data = {
        "messages": [{"role": "user", "content": "no pii here"}],
        "prediction": {"type": "content", "content": "reach bob@leak.com"},
    }
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "completion")
    assert ei.value.status_code == 400
    assert "bob@leak.com" not in str(ei.value.detail)


@pytest.mark.asyncio
async def test_block_gate_covers_suffix():
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    data = {"prompt": "no pii", "suffix": "mail bob@leak.com"}
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "atext_completion")
    assert ei.value.status_code == 400
    assert "bob@leak.com" not in str(ei.value.detail)


@pytest.mark.asyncio
async def test_block_gate_covers_web_search_user_location():
    # user_location is scrubbed input-side, so the block gate must reject there
    # too: a blocked type reaching the provider through an auxiliary field is
    # exactly what the gate exists to stop.
    from fastapi import HTTPException

    gr = _blocking_guardrail()
    data = {"web_search_options": {"user_location": {"approximate": {"city": "near bob@leak.com"}}}}
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "completion")
    assert ei.value.status_code == 400
    assert "bob@leak.com" not in str(ei.value.detail)


@pytest.mark.asyncio
async def test_post_call_restores_refusal_and_audio_transcript():
    # Restore parity with the core proxy: a refusal can quote the request and
    # an audio reply carries its text in audio.transcript; both can echo
    # placeholders. The audio carrier may be a dict or an object.
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "I am Marie Dupont"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    person = next(fake for fake, original in fakes.items() if original == "Marie Dupont")

    dict_audio_msg = types.SimpleNamespace(
        content=None,
        refusal=f"cannot discuss {person}",
        audio={"transcript": f"hello {person}", "data": "abc"},
        tool_calls=None,
        function_call=None,
    )
    obj_audio_msg = types.SimpleNamespace(
        content=None,
        refusal=None,
        audio=types.SimpleNamespace(transcript=f"hi {person}", data="xyz"),
        tool_calls=None,
        function_call=None,
    )
    response = types.SimpleNamespace(
        choices=[
            types.SimpleNamespace(message=dict_audio_msg),
            types.SimpleNamespace(message=obj_audio_msg),
        ]
    )
    out = await gr.async_post_call_success_hook(data, None, response)

    assert out.choices[0].message.refusal == "cannot discuss Marie Dupont"
    assert out.choices[0].message.audio["transcript"] == "hello Marie Dupont"
    assert out.choices[0].message.audio["data"] == "abc"  # non-text audio untouched
    assert out.choices[1].message.audio.transcript == "hi Marie Dupont"


@pytest.mark.asyncio
async def test_streaming_restores_refusal():
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "email marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")

    def _chunk(refusal, finish=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    index=0,
                    delta=types.SimpleNamespace(
                        content=None, tool_calls=None, function_call=None, refusal=refusal
                    ),
                    finish_reason=finish,
                )
            ]
        )

    async def _source():
        yield _chunk("cannot contact " + email)
        yield _chunk(None, finish="stop")

    out = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            refusal = getattr(choice.delta, "refusal", None)
            if refusal:
                out.append(refusal)
    joined = "".join(out)
    assert "marie.dupont@acme.com" in joined
    assert email not in joined


@pytest.mark.asyncio
async def test_streaming_restores_audio_transcript():
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "email marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")

    def _chunk(audio, finish=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    index=0,
                    delta=types.SimpleNamespace(
                        content=None, tool_calls=None, function_call=None, audio=audio
                    ),
                    finish_reason=finish,
                )
            ]
        )

    async def _source():
        yield _chunk({"transcript": "the user is " + email})
        yield _chunk(None, finish="stop")

    out = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            audio = getattr(choice.delta, "audio", None)
            transcript = audio.get("transcript") if isinstance(audio, dict) else None
            if transcript:
                out.append(transcript)
    joined = "".join(out)
    assert "marie.dupont@acme.com" in joined
    assert email not in joined


@pytest.mark.asyncio
async def test_streaming_audio_tail_flushes_onto_finish_without_audio_carrier():
    # A transcript fragment that ends mid-placeholder is held back; when the
    # finish chunk carries no audio at all, the held tail must still be flushed
    # (creating the audio carrier), never dropped.
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "email marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")
    partial = email[: len(email) // 2]

    def _chunk(audio, finish=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    index=0,
                    delta=types.SimpleNamespace(
                        content=None, tool_calls=None, function_call=None, audio=audio
                    ),
                    finish_reason=finish,
                )
            ]
        )

    async def _source():
        yield _chunk({"transcript": "call me at " + partial})
        yield _chunk(None, finish="stop")

    out = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            audio = getattr(choice.delta, "audio", None)
            transcript = audio.get("transcript") if isinstance(audio, dict) else None
            if transcript:
                out.append(transcript)
    # nothing dropped: the un-restorable partial placeholder is emitted as-is
    assert "".join(out) == "call me at " + partial


@pytest.mark.asyncio
async def test_block_entities_rejects_with_400():
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    data = {"messages": [{"role": "user", "content": "reach me at bob@example.com"}]}
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "completion")

    assert ei.value.status_code == 400
    detail = ei.value.detail
    msg = detail["error"] if isinstance(detail, dict) else str(detail)
    assert "EMAIL_ADDRESS" in msg
    assert "bob@example.com" not in msg  # the value never leaks into the error


@pytest.mark.asyncio
async def test_block_entities_ignores_types_not_present():
    # a blocked type that is absent must not affect a normal request: the other
    # PII is still masked and the request goes through.
    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["US_SSN"],
    )
    data = {
        "messages": [{"role": "user", "content": "I am Marie Dupont, email marie.dupont@acme.com"}]
    }
    out = await gr.async_pre_call_hook(None, None, data, "completion")
    serialized = json.dumps(out["messages"])
    assert "Marie Dupont" not in serialized
    assert "marie.dupont@acme.com" not in serialized


@pytest.mark.asyncio
async def test_block_entities_fails_closed_when_privaite_too_old(monkeypatch):
    # simulate an older privaite whose PIIConfig has no block_entities field:
    # extra="allow" would swallow it silently, so the guardrail must refuse.
    from privaite.config import schema

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=["EMAIL_ADDRESS"],
    )
    reduced = {k: v for k, v in schema.PIIConfig.model_fields.items() if k != "block_entities"}
    monkeypatch.setattr(schema.PIIConfig, "model_fields", reduced)

    data = {"messages": [{"role": "user", "content": "bob@example.com"}]}
    with pytest.raises(RuntimeError, match="block_entities"):
        await gr.async_pre_call_hook(None, None, data, "completion")


def _blocking_guardrail(types_: list[str] | None = None):
    module = _load()
    return module.PrivaiteGuardrail(
        guardrail_name="privaite",
        preset="light",
        languages="en",
        block_entities=types_ or ["EMAIL_ADDRESS"],
    )


@pytest.mark.asyncio
async def test_block_entities_covers_responses_instructions():
    # The agent's own prompt is relayed verbatim by design, but block_entities is
    # a hard stop on the REQUEST: a blocked type sitting only in `instructions`
    # must reject with 400, forwarding nothing (gateway parity, engine gate).
    from fastapi import HTTPException

    gr = _blocking_guardrail()
    data = {
        "instructions": "You are Codex, escalate to bob@example.com.",
        "input": "hello there",
    }
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "aresponses")

    assert ei.value.status_code == 400
    detail = ei.value.detail
    msg = detail["error"] if isinstance(detail, dict) else str(detail)
    assert "EMAIL_ADDRESS" in msg
    assert "bob@example.com" not in msg


@pytest.mark.asyncio
async def test_block_entities_covers_anthropic_system():
    from fastapi import HTTPException

    gr = _blocking_guardrail()
    data = {
        "system": "You relay mail for bob@example.com.",
        "messages": [{"role": "user", "content": "hello there"}],
    }
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "completion")

    assert ei.value.status_code == 400
    detail = ei.value.detail
    msg = detail["error"] if isinstance(detail, dict) else str(detail)
    assert "EMAIL_ADDRESS" in msg
    assert "bob@example.com" not in msg


@pytest.mark.asyncio
async def test_block_entities_covers_instructions_only_request():
    # Nothing but `instructions`: the pre-call early return must not skip the
    # gate, otherwise the blocked type sails through untouched.
    from fastapi import HTTPException

    gr = _blocking_guardrail()
    data = {"instructions": "You are Codex, escalate to bob@example.com."}
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert ei.value.status_code == 400


@pytest.mark.asyncio
async def test_unblocked_instructions_and_system_relayed_verbatim():
    # No regression: the gate only rejects. The agent's own prompt keeps its
    # real values (PERSON is detected there and deliberately NOT rewritten),
    # while the user text is anonymized as usual.
    gr = _blocking_guardrail(["US_SSN"])
    instructions = "You are Codex, assistant of Marie Dupont (marie.dupont@acme.com)."
    data = {"instructions": instructions, "input": "ping Marie Dupont"}
    out = await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert out["instructions"] == instructions
    assert "Marie Dupont" not in out["input"]

    gr = _blocking_guardrail(["US_SSN"])
    system = "You relay mail for Marie Dupont (marie.dupont@acme.com)."
    data = {"system": system, "messages": [{"role": "user", "content": "ping Marie Dupont"}]}
    out = await gr.async_pre_call_hook(None, None, data, "completion")
    assert out["system"] == system
    assert "Marie Dupont" not in json.dumps(out["messages"])


@pytest.mark.asyncio
async def test_instructions_not_scanned_when_nothing_is_blocked():
    # Default posture (block_entities empty): the agent's own prompt is not read
    # at all, so a request whose ONLY text is `instructions` stays a passthrough.
    gr = _guardrail()
    instructions = "You are Codex, assistant of Marie Dupont (marie.dupont@acme.com)."
    data = {"instructions": instructions}
    out = await gr.async_pre_call_hook(None, None, data, "aresponses")
    assert out["instructions"] == instructions
    assert not (out.get("metadata") or {}).get("privaite_map")


# ---------------------------------------------------------------------------
# Restored values spliced into tool-call arguments (JSON source text)
# ---------------------------------------------------------------------------

# A multi-line address is enough to produce this: the stock preset emits spans
# that span a line break (see tests/test_pii/test_stock_preset_spans.py), and a
# Windows/UNC path carries backslashes. Spliced raw into an arguments string,
# each of those characters breaks the client's json.loads.
_SPECIALS_ORIGINAL = '12 "B" Street\\Unit 7\nParis'
_SPECIALS_MAP = {"<LOCATION_1>": _SPECIALS_ORIGINAL}


@pytest.mark.asyncio
async def test_post_call_tool_arguments_stay_valid_json_with_special_chars():
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_SPECIALS_MAP)}}
    message = types.SimpleNamespace(
        content=None,
        tool_calls=[
            types.SimpleNamespace(
                function=types.SimpleNamespace(arguments='{"to": "<LOCATION_1>", "urgent": true}')
            ),
            types.SimpleNamespace(
                function=types.SimpleNamespace(arguments='{"stops": ["<LOCATION_1>", 7]}')
            ),
            # Not JSON: the plain string restore stands, unescaped.
            types.SimpleNamespace(function=types.SimpleNamespace(arguments="to=<LOCATION_1>")),
        ],
        function_call=types.SimpleNamespace(arguments='{"to": "<LOCATION_1>"}'),
    )
    response = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    out = await gr.async_post_call_success_hook(data, None, response)
    restored = out.choices[0].message

    assert json.loads(restored.tool_calls[0].function.arguments) == {
        "to": _SPECIALS_ORIGINAL,
        "urgent": True,
    }
    assert json.loads(restored.tool_calls[1].function.arguments) == {
        "stops": [_SPECIALS_ORIGINAL, 7]
    }
    assert restored.tool_calls[2].function.arguments == f"to={_SPECIALS_ORIGINAL}"
    assert json.loads(restored.function_call.arguments) == {"to": _SPECIALS_ORIGINAL}


@pytest.mark.asyncio
async def test_post_call_responses_arguments_stay_valid_json_with_special_chars():
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_SPECIALS_MAP)}}
    raw = '{"b":1,"a":"x\\u00e9"}'
    response = types.SimpleNamespace(
        choices=None,
        output=[
            {"type": "function_call", "arguments": '{"to": "<LOCATION_1>"}'},
            {"type": "function_call", "arguments": raw},
        ],
    )

    out = await gr.async_post_call_success_hook(data, None, response)

    assert json.loads(out.output[0]["arguments"]) == {"to": _SPECIALS_ORIGINAL}
    # Nothing to restore in the second one: its exact bytes must survive.
    assert out.output[1]["arguments"] == raw


@pytest.mark.asyncio
async def test_streaming_tool_arguments_stay_valid_json_with_special_chars():
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_SPECIALS_MAP)}}

    def _chunk(args, finish=None):
        return types.SimpleNamespace(
            choices=[
                types.SimpleNamespace(
                    index=0,
                    delta=types.SimpleNamespace(
                        content=None,
                        tool_calls=[
                            types.SimpleNamespace(
                                index=0, function=types.SimpleNamespace(arguments=args)
                            )
                        ],
                        function_call=None,
                    ),
                    finish_reason=finish,
                )
            ]
        )

    # the placeholder is split across two streamed argument fragments
    async def _source():
        yield _chunk('{"to": "<LOCA')
        yield _chunk('TION_1>", "urgent": true}', finish="stop")

    out = ""
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            for tc in choice.delta.tool_calls or []:
                if tc.function and tc.function.arguments:
                    out += tc.function.arguments

    assert json.loads(out) == {"to": _SPECIALS_ORIGINAL, "urgent": True}


def _bare_delta(**fields):
    """A streamed delta carrying only the given fields (the others None), the
    shape of the finish chunk most providers send: delta {} + finish_reason."""
    base = dict(content=None, tool_calls=None, function_call=None)
    base.update(fields)
    return types.SimpleNamespace(**base)


def _choice_chunk(delta, finish=None, index=0):
    return types.SimpleNamespace(
        choices=[types.SimpleNamespace(index=index, delta=delta, finish_reason=finish)]
    )


# A fake that is a natural word, as fake_replacement produces: the restorer
# holds back any tail that could begin it ("Jean" for "Jean Martin"), so a
# channel ending on such a word loses it unless the end of the stream flushes.
_WORD_MAP = {"Jean Martin": "Marie Dupont"}


@pytest.mark.asyncio
@pytest.mark.parametrize("field", ["reasoning_content", "reasoning", "refusal"])
async def test_streaming_flushes_text_field_tail_onto_a_bare_finish_chunk(field):
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_WORD_MAP)}}

    async def _source():
        yield _choice_chunk(_bare_delta(**{field: "Call Jean Martin, then Jean"}))
        yield _choice_chunk(_bare_delta(**{field: None}), finish="stop")

    out = ""
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            out += getattr(choice.delta, field, None) or ""
    assert out == "Call Marie Dupont, then Jean"


@pytest.mark.asyncio
async def test_streaming_flushes_tool_tail_onto_a_bare_finish_chunk():
    # A provider that stops mid-argument (finish_reason "length") sends the
    # finish on a chunk with no tool_calls slot. The held fragment must still
    # go out, on that chunk, under the same tool_call index: the client
    # reassembles arguments per index and must see every byte it was sent.
    gr = _guardrail()
    data = {"messages": [{"role": "user", "content": "email marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, data, "completion")
    fakes = data["metadata"]["privaite_map"]
    email = next(f for f, o in fakes.items() if o == "marie.dupont@acme.com")
    head = email[: len(email) // 2]

    def _tool_delta(args):
        return _bare_delta(
            tool_calls=[
                types.SimpleNamespace(index=2, function=types.SimpleNamespace(arguments=args))
            ]
        )

    async def _source():
        yield _choice_chunk(_tool_delta('{"e": "' + head))
        yield _choice_chunk(_bare_delta(), finish="length")

    out = {}
    finish_chunk = None
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            if choice.finish_reason:
                finish_chunk = chunk
            for tc in choice.delta.tool_calls or []:
                args = _obj_get_any(tc, "function", "arguments")
                slot = _obj_get_any(tc, "index")
                out[slot] = out.get(slot, "") + (args or "")
    assert out == {2: '{"e": "' + head}
    assert finish_chunk is not None and finish_chunk.choices[0].delta.tool_calls


@pytest.mark.asyncio
async def test_streaming_flushes_function_call_tail_onto_a_bare_finish_chunk():
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_WORD_MAP)}}

    async def _source():
        yield _choice_chunk(
            _bare_delta(function_call=types.SimpleNamespace(arguments='{"to": "Jean'))
        )
        yield _choice_chunk(_bare_delta(), finish="length")

    out = ""
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            out += _obj_get_any(choice.delta, "function_call", "arguments") or ""
    assert out == '{"to": "Jean'


@pytest.mark.asyncio
async def test_streaming_drains_held_tails_when_the_stream_ends_without_finish_reason():
    # Some providers close the stream without ever sending finish_reason. What
    # the buffers still hold goes out as trailing chunks instead of vanishing
    # with the generator: content here, and a tool fragment on another choice.
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_WORD_MAP)}}

    async def _source():
        yield _choice_chunk(_bare_delta(content="Ask Jean Martin or Jean"))
        yield _choice_chunk(
            _bare_delta(
                tool_calls=[
                    types.SimpleNamespace(
                        index=0, function=types.SimpleNamespace(arguments='{"to": "Jean')
                    )
                ]
            ),
            index=1,
        )

    content, args, finishes = "", "", []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            finishes.append(choice.finish_reason)
            if choice.index == 0:
                content += choice.delta.content or ""
            else:
                for tc in choice.delta.tool_calls or []:
                    args += _obj_get_any(tc, "function", "arguments") or ""
    assert content == "Ask Marie Dupont or Jean"
    assert args == '{"to": "Jean'
    assert finishes == [None] * len(finishes)


def _obj_get_any(obj, *path):
    """Walk dict-or-object attributes; the guardrail may create a carrier as a
    plain dict on a finish delta that had none."""
    for key in path:
        if obj is None:
            return None
        obj = obj.get(key) if isinstance(obj, dict) else getattr(obj, key, None)
    return obj


@pytest.mark.asyncio
async def test_streaming_finish_chunk_with_empty_slots_gets_the_tails_under_them():
    # A finish chunk may carry the tool_call slot and the function_call holder
    # with empty arguments. Their restore skips an empty fragment, so the sweep
    # appends the held tail under the existing holder: no duplicate slot.
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_WORD_MAP)}}

    def _slots(args, fc_args):
        return _bare_delta(
            tool_calls=[
                types.SimpleNamespace(index=2, function=types.SimpleNamespace(arguments=args))
            ],
            function_call=types.SimpleNamespace(arguments=fc_args),
        )

    async def _source():
        yield _choice_chunk(_slots('{"to": "Jean', '{"cc": "Jean'))
        yield _choice_chunk(_slots("", ""), finish="length")

    chunks = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        chunks.append(chunk)
    finish = chunks[-1].choices[0].delta
    assert len(finish.tool_calls) == 1
    assert finish.tool_calls[0].index == 2
    assert finish.tool_calls[0].function.arguments == "Jean"
    assert finish.function_call.arguments == "Jean"


@pytest.mark.asyncio
async def test_streaming_drain_chunk_clears_usage_and_carries_audio():
    # The drained chunk is a clone of the last chunk of its choice: it must not
    # repeat that chunk's usage, and the audio tail gets its own carrier.
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_WORD_MAP)}}

    async def _source():
        chunk = _choice_chunk(_bare_delta(audio={"transcript": "Jean Martin and Jean"}))
        chunk.usage = types.SimpleNamespace(total_tokens=3)
        yield chunk

    chunks = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        chunks.append(chunk)
    assert len(chunks) == 2
    first, drained = chunks
    assert first.choices[0].delta.audio["transcript"] == "Marie Dupont and "
    assert first.usage.total_tokens == 3
    assert drained.usage is None
    assert drained.choices[0].finish_reason is None
    assert drained.choices[0].delta.audio == {"transcript": "Jean"}
    assert drained.choices[0].delta.content is None


@pytest.mark.asyncio
async def test_streaming_tails_on_real_litellm_chunks_stay_serializable():
    # The same two shapes on litellm's own pydantic chunk types: a carrier
    # created on a bare finish Delta and a drained clone must both still
    # serialize the way the proxy does it (model_dump_json).
    from litellm.types.utils import (
        ChatCompletionDeltaToolCall,
        Delta,
        Function,
        ModelResponseStream,
        StreamingChoices,
    )

    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_WORD_MAP)}}

    def _chunk(delta, finish=None):
        choice = StreamingChoices(index=0, delta=delta, finish_reason=finish)
        return ModelResponseStream(id="chunk", model="m", choices=[choice])

    async def _source():
        call = ChatCompletionDeltaToolCall(
            index=0, type="function", function=Function(arguments='{"to": "Jean')
        )
        yield _chunk(Delta(content=None, tool_calls=[call]))
        yield _chunk(Delta(content=None), finish="length")

    async def _no_finish():
        yield _chunk(Delta(content=None, reasoning_content="then Jean"))

    payloads = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        payloads.append(json.loads(chunk.model_dump_json(exclude_none=True)))
    finish = payloads[-1]["choices"][0]
    assert finish["finish_reason"] == "length"
    assert finish["delta"]["tool_calls"][0]["index"] == 0
    assert finish["delta"]["tool_calls"][0]["function"]["arguments"] == "Jean"

    data = {"metadata": {"privaite_map": dict(_WORD_MAP)}}
    payloads = []
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _no_finish(), data):
        payloads.append(json.loads(chunk.model_dump_json(exclude_none=True)))
    traces = [p["choices"][0]["delta"].get("reasoning_content") for p in payloads]
    assert traces == ["then ", "Jean"]
    assert "finish_reason" not in payloads[-1]["choices"][0]
    assert payloads[-1]["id"] == "chunk"


@pytest.mark.asyncio
async def test_responses_placeholder_literal_in_instructions_is_never_issued():
    # `instructions` is relayed verbatim: an "<EMAIL_ADDRESS_1>" in it must not
    # also become the real address's placeholder, or the restore writes the
    # address into the model's copy of the literal.
    gr = _guardrail()
    data = {
        "instructions": "Mail templates use <EMAIL_ADDRESS_1>.",
        "input": "reach me at carol.smith@example.net",
    }
    data = await gr.async_pre_call_hook(None, None, data, "aresponses")

    assert data["instructions"] == "Mail templates use <EMAIL_ADDRESS_1>."
    assert data["input"] == "reach me at <EMAIL_ADDRESS_2>"
    assert data["metadata"]["privaite_map"] == {"<EMAIL_ADDRESS_2>": "carol.smith@example.net"}


@pytest.mark.asyncio
async def test_chat_placeholder_literal_in_tools_is_never_issued():
    gr = _guardrail()
    data = {
        "messages": [{"role": "user", "content": "reach me at carol.smith@example.net"}],
        "tools": [
            {"type": "function", "function": {"name": "t", "description": "<EMAIL_ADDRESS_1>"}}
        ],
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")

    assert data["messages"][0]["content"] == "reach me at <EMAIL_ADDRESS_2>"
    assert data["tools"][0]["function"]["description"] == "<EMAIL_ADDRESS_1>"


@pytest.mark.asyncio
async def test_extra_body_scrubbed_in_place_including_snapshot():
    # LiteLLM merges extra_body over the request it sends: extra_body.messages
    # replaced the scrubbed messages on the wire (reproduced through a real
    # LiteLLM proxy). Every leaf is scrubbed, keys and non-text values kept.
    gr = _guardrail()
    extra_body = {
        "messages": [{"role": "user", "content": "Mail marie.dupont@acme.com"}],
        "top_k": 5,
    }
    data = {
        "messages": [{"role": "user", "content": "hi"}],
        "extra_body": extra_body,
        "proxy_server_request": {"body": {"extra_body": extra_body}},
    }
    data = await gr.async_pre_call_hook(None, None, data, "completion")

    assert data["extra_body"] is extra_body
    assert extra_body["top_k"] == 5
    assert extra_body["messages"][0]["role"] == "user"
    assert "marie.dupont@acme.com" not in json.dumps(data["proxy_server_request"]["body"])
    assert "marie.dupont@acme.com" in data["metadata"]["privaite_map"].values()


@pytest.mark.asyncio
async def test_block_gate_covers_extra_body():
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite", preset="light", languages="en", block_entities=["EMAIL_ADDRESS"]
    )
    data = {
        "messages": [{"role": "user", "content": "hi"}],
        "extra_body": {"messages": [{"role": "user", "content": "mail bob@leak.com"}]},
    }
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "completion")
    assert ei.value.status_code == 400
    assert "bob@leak.com" not in str(ei.value.detail)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("data", "field"),
    [
        ({"prompt": [9906, 1917]}, "prompt"),
        ({"prompt": [[9906], [1917]]}, "prompt"),
        ({"prompt": ["hi", [9906]]}, "prompt"),
        ({"input": [9906, 1917]}, "input"),
    ],
)
async def test_block_gate_refuses_token_ids(data, field):
    # No detector reads token IDs, so the gate cannot check them.
    from fastapi import HTTPException

    module = _load()
    gr = module.PrivaiteGuardrail(
        guardrail_name="privaite", preset="light", languages="en", block_entities=["EMAIL_ADDRESS"]
    )
    with pytest.raises(HTTPException) as ei:
        await gr.async_pre_call_hook(None, None, data, "atext_completion")
    assert ei.value.status_code == 400
    assert f"tokenized {field}" in ei.value.detail["error"]


@pytest.mark.asyncio
async def test_token_ids_pass_without_block_entities():
    gr = _guardrail()
    data = await gr.async_pre_call_hook(None, None, {"prompt": [9906, 1917]}, "atext_completion")
    assert data["prompt"] == [9906, 1917]


@pytest.mark.asyncio
async def test_extra_body_only_request_is_not_early_returned():
    # No top-level messages at all: the early return must not skip the scan.
    gr = _guardrail()
    extra_body = {"messages": [{"role": "user", "content": "Mail marie.dupont@acme.com"}]}
    data = await gr.async_pre_call_hook(None, None, {"extra_body": extra_body}, "completion")
    assert "marie.dupont@acme.com" not in json.dumps(data["extra_body"])


@pytest.mark.parametrize(
    ("preset", "expected"),
    [("minilm", "minilm"), ("ultrafast", "ultrafast"), ("light", "light"), ("turbo", "onnx")],
)
def test_the_guardrail_offers_the_minilm_presets(preset, expected):
    module = _load()
    guardrail = module.PrivaiteGuardrail(guardrail_name="privaite", preset=preset, languages="en")
    assert guardrail.preset == expected


def test_a_preset_the_installed_privaite_predates_names_the_upgrade():
    module = _load()

    class OldConfig:
        def __init__(self, preset):
            raise ValueError(f"Unknown PII preset '{preset}'. Valid presets: light, onnx")

    with pytest.raises(RuntimeError, match="upgrade privaite"):
        module._require_preset(OldConfig, "ultrafast")


# Go's JSON encoder writes < and > as \u003c and \u003e, so a provider built
# on it (Ollama's OpenAI-compatible routes) returns the placeholder like this.
_ESCAPED_ARGS = '{"to": "\\u003cLOCATION_1\\u003e"}'


@pytest.mark.asyncio
async def test_post_call_restores_a_json_escaped_placeholder_in_arguments():
    gr = _guardrail()
    message = types.SimpleNamespace(
        content=None,
        tool_calls=[types.SimpleNamespace(function=types.SimpleNamespace(arguments=_ESCAPED_ARGS))],
        function_call=types.SimpleNamespace(arguments=_ESCAPED_ARGS),
    )
    chat = types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])
    data = {"metadata": {"privaite_map": dict(_SPECIALS_MAP)}}
    out = await gr.async_post_call_success_hook(data, None, chat)
    restored = out.choices[0].message
    assert json.loads(restored.tool_calls[0].function.arguments) == {"to": _SPECIALS_ORIGINAL}
    assert json.loads(restored.function_call.arguments) == {"to": _SPECIALS_ORIGINAL}

    # A literal backslash followed by u003c is text: its bytes survive.
    literal = '{"to":"\\\\u003cLOCATION_1\\\\u003e"}'
    responses = types.SimpleNamespace(
        choices=None,
        output=[
            {"type": "function_call", "arguments": _ESCAPED_ARGS},
            {"type": "function_call", "arguments": literal},
        ],
    )
    data = {"metadata": {"privaite_map": dict(_SPECIALS_MAP)}}
    out = await gr.async_post_call_success_hook(data, None, responses)
    assert json.loads(out.output[0]["arguments"]) == {"to": _SPECIALS_ORIGINAL}
    assert out.output[1]["arguments"] == literal


@pytest.mark.asyncio
async def test_streaming_restores_a_json_escaped_placeholder_in_arguments():
    gr = _guardrail()
    data = {"metadata": {"privaite_map": dict(_SPECIALS_MAP)}}

    def _chunk(args, finish=None):
        call = types.SimpleNamespace(index=0, function=types.SimpleNamespace(arguments=args))
        return _choice_chunk(_bare_delta(tool_calls=[call]), finish)

    # one fragment boundary falls inside each escape
    async def _source():
        yield _chunk('{"to": "\\u00')
        yield _chunk("3cLOCATION_1\\u003")
        yield _chunk('e", "urgent": true}', finish="stop")

    out = ""
    async for chunk in gr.async_post_call_streaming_iterator_hook(None, _source(), data):
        for choice in chunk.choices:
            for tc in choice.delta.tool_calls or []:
                if tc.function and tc.function.arguments:
                    out += tc.function.arguments

    assert json.loads(out) == {"to": _SPECIALS_ORIGINAL, "urgent": True}
