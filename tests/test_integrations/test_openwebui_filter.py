from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

FILTER_PATH = (
    Path(__file__).resolve().parents[2] / "integrations" / "openwebui" / "privaite_filter.py"
)


def _load_filter():
    spec = importlib.util.spec_from_file_location("privaite_filter", FILTER_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_filter_uses_engine_api_that_exists():
    """The filter calls these engine and mapping methods. Lock the contract so a
    refactor of the engine cannot silently break the integration."""
    from privaite.pii.engine import PIIEngine
    from privaite.pii.mapping import PIIMapping

    for name in (
        "process_request",
        "process_response",
        "process_response_tool_calls",
        "process_response_function_call",
    ):
        assert hasattr(PIIEngine, name), f"PIIEngine.{name} missing"
    assert hasattr(PIIMapping, "get_all_fakes")
    assert hasattr(PIIMapping, "is_empty")


@pytest.mark.asyncio
async def test_inlet_scrubs_structured_secret_in_tool_output():
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"
    meta: dict = {}
    out = await flt.inlet(
        {"messages": [{"role": "tool", "content": "INFO status=ok\npresented_key=fixture-only"}]},
        meta,
    )
    assert "fixture-only" not in out["messages"][0]["content"]
    assert "presented_key=" in out["messages"][0]["content"]


@pytest.mark.asyncio
async def test_inlet_outlet_roundtrip():
    """inlet anonymizes the request and stashes the mapping; outlet restores the
    real values in the assistant reply, exactly as Open WebUI drives it."""
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en,fr"

    meta: dict = {}
    body = {
        "messages": [{"role": "user", "content": "I am Marie Dupont, email marie.dupont@acme.com"}]
    }
    body = await flt.inlet(body, meta)
    anonymized = body["messages"][0]["content"]

    assert "Marie Dupont" not in anonymized
    assert "marie.dupont@acme.com" not in anonymized
    assert meta.get("privaite_map")

    reply = {"messages": [{"role": "assistant", "content": f"Hello {anonymized}"}]}
    reply = await flt.outlet(reply, meta)
    restored = reply["messages"][0]["content"]

    assert "Marie Dupont" in restored
    assert "marie.dupont@acme.com" in restored


@pytest.mark.asyncio
async def test_outlet_pops_map_so_originals_cannot_persist():
    # Open WebUI may persist message metadata; the fake->original map must be
    # consumed by outlet, never left behind.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    assert "privaite_map" in meta

    reply = {"messages": [{"role": "assistant", "content": "ok"}]}
    await flt.outlet(reply, meta)
    assert "privaite_map" not in meta


@pytest.mark.asyncio
async def test_inlet_never_stashes_when_restore_disabled():
    # with deanonymize off, outlet never consumes the map: stashing it would
    # park the ORIGINAL values in metadata for nothing.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"
    flt.valves.deanonymize = False

    meta: dict = {}
    await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    assert "privaite_map" not in meta


@pytest.mark.asyncio
async def test_inlet_clears_attacker_supplied_map():
    # a client-injected map must not drive outlet restoration to attacker text.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {"privaite_map": {"the report": "ATTACKER CONTROLLED"}}
    await flt.inlet({"messages": [{"role": "user", "content": "summarize"}]}, meta)

    reply = {"messages": [{"role": "assistant", "content": "here is the report"}]}
    out = await flt.outlet(reply, meta)
    assert "ATTACKER CONTROLLED" not in out["messages"][0]["content"]


@pytest.mark.asyncio
async def test_outlet_restores_multimodal_text_parts():
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    body = await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    placeholder = body["messages"][0]["content"].replace("I am ", "")

    reply = {
        "messages": [
            {
                "role": "assistant",
                "content": [{"type": "text", "text": f"Hello {placeholder}"}],
            }
        ]
    }
    out = await flt.outlet(reply, meta)
    assert out["messages"][0]["content"][0]["text"] == "Hello Marie Dupont"


@pytest.mark.asyncio
async def test_outlet_restores_structured_output_items():
    # Open WebUI >= 0.10 stores the reply as structured `output` items and leaves
    # message["content"] empty; restoring only "content" would be a no-op and the
    # user would see placeholders. The message AND reasoning output_text parts
    # must be restored, and a NEW output object must be returned (Open WebUI only
    # persists the restored reply if the output object changed).
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    body = await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    placeholder = body["messages"][0]["content"].replace("I am ", "")

    original_output = [
        {
            "type": "reasoning",
            "content": [{"type": "output_text", "text": f"Thinking about {placeholder}"}],
        },
        {
            "type": "message",
            "content": [{"type": "output_text", "text": f"Hello {placeholder}"}],
        },
    ]
    reply = {"messages": [{"role": "assistant", "content": "", "output": original_output}]}
    out = await flt.outlet(reply, meta)

    restored = out["messages"][0]["output"]
    assert restored[0]["content"][0]["text"] == "Thinking about Marie Dupont"
    assert restored[1]["content"][0]["text"] == "Hello Marie Dupont"
    # A new object is returned so Open WebUI detects the change and persists it.
    assert restored is not original_output
    assert original_output[1]["content"][0]["text"] == f"Hello {placeholder}"
    # The 0.10 frontend applies the chat:outlet sync only when content differs,
    # so the restored text of "message" items (never reasoning) must be mirrored
    # into the empty content or the on-screen reply keeps the placeholders.
    assert out["messages"][0]["content"] == "Hello Marie Dupont"


@pytest.mark.asyncio
async def test_outlet_output_mirror_never_overwrites_existing_content():
    # When the message already carries its own content, that content is restored
    # by the content branch and must NOT be replaced by the output items' text.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    body = await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    placeholder = body["messages"][0]["content"].replace("I am ", "")

    reply = {
        "messages": [
            {
                "role": "assistant",
                "content": f"Reply for {placeholder}",
                "output": [
                    {
                        "type": "message",
                        "content": [{"type": "output_text", "text": f"Other {placeholder}"}],
                    }
                ],
            }
        ]
    }
    out = await flt.outlet(reply, meta)
    assert out["messages"][0]["content"] == "Reply for Marie Dupont"
    assert out["messages"][0]["output"][0]["content"][0]["text"] == "Other Marie Dupont"


@pytest.mark.asyncio
async def test_outlet_restores_structured_function_call_arguments():
    # Structured Open WebUI output may contain a function_call item rather than
    # chat-shaped message["tool_calls"]. Its arguments are user-visible output
    # too, so a placeholder there must be restored before the reply is stored.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    body = await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    placeholder = body["messages"][0]["content"].replace("I am ", "")
    original_output = [
        {
            "type": "function_call",
            "name": "send_email",
            "arguments": json.dumps({"recipient": placeholder}),
        }
    ]

    reply = {"messages": [{"role": "assistant", "content": "", "output": original_output}]}
    out = await flt.outlet(reply, meta)

    restored = out["messages"][0]["output"]
    assert json.loads(restored[0]["arguments"]) == {"recipient": "Marie Dupont"}
    # Open WebUI needs a replacement object to persist the changed output, and
    # the original provider object must not be mutated behind its back.
    assert restored is not original_output
    assert json.loads(original_output[0]["arguments"]) == {"recipient": placeholder}
    # No "message" items here, so there is no reply text to mirror into content.
    assert out["messages"][0]["content"] == ""


@pytest.mark.asyncio
async def test_outlet_restores_all_chat_response_fields():
    # Keep OpenWebUI in lockstep with the proxy response contract: every
    # reversible request path has a non-streaming restoration path.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    body = await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    placeholder = body["messages"][0]["content"].replace("I am ", "")
    reply = {
        "messages": [
            {
                "role": "assistant",
                "content": f"Hello {placeholder}",
                "reasoning_content": f"Considering {placeholder}",
                "reasoning": f"Checked {placeholder}",
                "tool_calls": [
                    {
                        "id": "c1",
                        "type": "function",
                        "function": {
                            "name": "save",
                            "arguments": json.dumps({"name": placeholder}),
                        },
                    }
                ],
                "function_call": {
                    "name": "save_legacy",
                    "arguments": json.dumps({"name": placeholder}),
                },
            }
        ]
    }

    out = await flt.outlet(reply, meta)
    message = out["messages"][0]
    assert message["content"] == "Hello Marie Dupont"
    assert message["reasoning_content"] == "Considering Marie Dupont"
    assert message["reasoning"] == "Checked Marie Dupont"
    assert json.loads(message["tool_calls"][0]["function"]["arguments"]) == {"name": "Marie Dupont"}
    assert json.loads(message["function_call"]["arguments"]) == {"name": "Marie Dupont"}


@pytest.mark.asyncio
async def test_outlet_leaves_output_untouched_when_no_pii():
    # A clean reply (nothing to restore) must not be rewritten: outlet returns the
    # SAME output object so Open WebUI treats it as unchanged and skips persisting.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)

    original_output = [
        {"type": "message", "content": [{"type": "output_text", "text": "no pii here"}]}
    ]
    reply = {"messages": [{"role": "assistant", "content": "", "output": original_output}]}
    out = await flt.outlet(reply, meta)
    assert out["messages"][0]["output"] is original_output


@pytest.mark.asyncio
async def test_inlet_blocks_configured_type():
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"
    flt.valves.block_entities = "EMAIL_ADDRESS"

    meta: dict = {}
    body = {"messages": [{"role": "user", "content": "email me at bob@example.com"}]}
    with pytest.raises(Exception) as ei:
        await flt.inlet(body, meta)

    assert "EMAIL_ADDRESS" in str(ei.value)
    assert "bob@example.com" not in str(ei.value)  # value never leaks
    assert "privaite_map" not in meta  # nothing stashed, nothing forwarded


@pytest.mark.asyncio
async def test_inlet_ignores_types_not_present():
    # a blocked type that is absent must not disturb a normal request.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"
    flt.valves.block_entities = "US_SSN"

    meta: dict = {}
    body = {
        "messages": [{"role": "user", "content": "I am Marie Dupont, email marie.dupont@acme.com"}]
    }
    body = await flt.inlet(body, meta)
    anonymized = body["messages"][0]["content"]

    assert "Marie Dupont" not in anonymized
    assert "marie.dupont@acme.com" not in anonymized


@pytest.mark.asyncio
async def test_inlet_failure_clears_map_and_aborts_before_returning_body(monkeypatch):
    # A detector/engine failure must not fall back to a raw body. inlet() clears
    # caller-controlled state first and propagates the failure, so outlet cannot
    # later restore from a stale map that OpenWebUI might persist.
    module = _load_filter()
    flt = module.Filter()

    class FailingEngine:
        async def process_request(self, messages, other_fields=None):
            raise RuntimeError("detector unavailable")

    async def _failing_engine_for(_languages):
        return FailingEngine()

    monkeypatch.setattr(flt, "_engine_for", _failing_engine_for)
    body = {"messages": [{"role": "user", "content": "Marie Dupont"}]}
    meta = {"privaite_map": {"<PERSON_1>": "attacker-controlled"}}

    with pytest.raises(RuntimeError, match="detector unavailable"):
        await flt.inlet(body, meta)

    assert body["messages"][0]["content"] == "Marie Dupont"
    assert "privaite_map" not in meta


@pytest.mark.asyncio
async def test_outlet_output_arguments_stay_valid_json_with_special_chars():
    # A multi-line address is enough to produce this: the stock preset emits
    # spans that span a line break (see tests/test_pii/test_stock_preset_spans.py),
    # and a Windows/UNC path carries backslashes. Spliced raw into an arguments
    # string, each of those characters breaks the client's json.loads.
    original = '12 "B" Street\\Unit 7\nParis'
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {"privaite_map": {"<LOCATION_1>": original}}
    raw = '{"b":1,"a":"x\\u00e9"}'
    output = [
        {"type": "function_call", "name": "ship", "arguments": '{"to": "<LOCATION_1>"}'},
        {"type": "function_call", "name": "noop", "arguments": raw},
        {"type": "function_call", "name": "tour", "arguments": '{"stops": ["<LOCATION_1>", 7]}'},
        # Not JSON: the plain string restore stands, unescaped.
        {"type": "function_call", "name": "plain", "arguments": "to=<LOCATION_1>"},
    ]
    reply = {"messages": [{"role": "assistant", "content": "", "output": output}]}

    out = await flt.outlet(reply, meta)
    restored = out["messages"][0]["output"]

    assert json.loads(restored[0]["arguments"]) == {"to": original}
    # Nothing to restore in the second one: its exact bytes must survive.
    assert restored[1]["arguments"] == raw
    assert json.loads(restored[2]["arguments"]) == {"stops": [original, 7]}
    assert restored[3]["arguments"] == f"to={original}"


@pytest.mark.asyncio
async def test_inlet_never_issues_a_placeholder_literal_from_the_body():
    # Open WebUI's body carries more than messages (tools with native function
    # calling): a "<EMAIL_ADDRESS_1>" there must keep that number to itself.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"
    meta: dict = {}
    body = {
        "messages": [{"role": "user", "content": "reach me at carol.smith@example.net"}],
        "tools": [
            {"type": "function", "function": {"name": "t", "description": "<EMAIL_ADDRESS_1>"}}
        ],
    }

    out = await flt.inlet(body, meta)

    assert out["messages"][0]["content"] == "reach me at <EMAIL_ADDRESS_2>"
    assert meta["privaite_map"] == {"<EMAIL_ADDRESS_2>": "carol.smith@example.net"}


@pytest.mark.parametrize(
    ("valve", "expected"),
    [("minilm", "minilm"), ("ultrafast", "ultrafast"), ("onnx", "onnx"), ("turbo", "light")],
)
@pytest.mark.asyncio
async def test_the_preset_valve_offers_the_minilm_presets(monkeypatch, valve, expected):
    from privaite.pii.engine import PIIEngine

    built: list[str] = []

    async def fake_initialize(self):
        built.append(self.config.preset)

    monkeypatch.setattr(PIIEngine, "initialize", fake_initialize)
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = valve

    await flt._engine_for(["en"])

    assert built == [expected]


def test_a_preset_the_installed_privaite_predates_names_the_upgrade():
    module = _load_filter()

    class OldConfig:
        def __init__(self, preset):
            raise ValueError(f"Unknown PII preset '{preset}'. Valid presets: light, onnx")

    with pytest.raises(RuntimeError, match="upgrade privaite"):
        module._require_preset(OldConfig, "minilm")


@pytest.mark.asyncio
async def test_outlet_restores_a_json_escaped_placeholder_in_arguments():
    # Go's JSON encoder writes < and > as \u003c and \u003e, so a provider
    # built on it (Ollama's OpenAI-compatible routes) returns the placeholder
    # that way inside the arguments string.
    module = _load_filter()
    flt = module.Filter()
    flt.valves.preset = "light"
    flt.valves.languages = "en"

    meta: dict = {}
    body = await flt.inlet({"messages": [{"role": "user", "content": "I am Marie Dupont"}]}, meta)
    placeholder = body["messages"][0]["content"].replace("I am ", "")
    escaped = json.dumps({"recipient": placeholder}).replace("<", "\\u003c").replace(">", "\\u003e")
    assert placeholder not in escaped
    # A literal backslash followed by u003c is text: its bytes survive.
    literal = escaped.replace("\\u", "\\\\u")
    output = [
        {"type": "function_call", "name": "send_email", "arguments": escaped},
        {"type": "function_call", "name": "send_email", "arguments": literal},
    ]

    reply = {"messages": [{"role": "assistant", "content": "", "output": output}]}
    out = await flt.outlet(reply, meta)

    restored = out["messages"][0]["output"]
    assert json.loads(restored[0]["arguments"]) == {"recipient": "Marie Dupont"}
    assert restored[1]["arguments"] == literal
