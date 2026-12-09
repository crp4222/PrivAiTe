"""Field decisions on the native agent routes.

A strict envelope admits only fields for which the adapter has a decision.
Arbitrary JSON is allowed inside tool data, where every value is scanned.
Diagnostics are constants because even an unknown field name can contain PII.
"""

from __future__ import annotations

import json
import re
from bisect import bisect_right
from typing import Any

from privaite.config.schema import GatewayContentPolicy
from privaite.gateway import scrub
from privaite.pii.cache_scope import immutable_segment
from privaite.pii.engine import PIIEngine, UnsupportedContentError
from privaite.pii.mapping import PIIMapping

_UNKNOWN = "Gateway content policy declined an unrecognized field or shape."
_OPAQUE = "Gateway content policy declined opaque or signed content."
_TOOLS = "Gateway content policy declined a tool definition."
_ENCODED_URI = re.compile(r"\bdata:[a-z0-9!#$&^_.+/-]{0,127};base64,", re.I)

# Map protocol fields to the treatment of their values. 'id' is a string
# controlled by the protocol, left in its original form behind the block gate.
_COMMON = {
    "model": "id",
    "stream": "bool",
    "temperature": "number",
    "top_p": "number",
    "tools": "tools",
    "tool_choice": "tools",
    "metadata": "data",
}
_ANTHROPIC = {
    **_COMMON,
    "messages": "messages",
    "system": "system",
    "max_tokens": "number",
    "top_k": "number",
    "stop_sequences": "strings",
    "thinking": "thinking_config",
    "context_management": "context_management",
    "output_config": "output_config",
    "cache_control": "cache_control",
    "service_tier": "id",
}
_RESPONSES = {
    **_COMMON,
    "input": "input",
    "instructions": "instructions",
    "store": "bool",
    "parallel_tool_calls": "bool",
    "max_output_tokens": "number",
    "max_tool_calls": "number",
    "previous_response_id": "id",
    "prompt": "prompt",
    "reasoning": "reasoning_config",
    "include": "ids",
    "text": "text_config",
    "service_tier": "id",
    "truncation": "id",
    "prompt_cache_key": "text",
    "safety_identifier": "text",
    "user": "text",
    "client_metadata": "client_metadata",
}
_OPTIONS = {
    "cache_control": {"type": "id", "ttl": "id"},
    "thinking_config": {"type": "id", "budget_tokens": "number", "display": "id"},
    "context_management": {"edits": "context_edits"},
    "output_config": {"effort": "effort", "format": "tools"},
    "reasoning_config": {"effort": "id", "summary": "id", "generate_summary": "id"},
    "text_config": {"verbosity": "id", "format": "tools"},
    "prompt": {"id": "id", "version": "id", "variables": "variable_map"},
}
_ANTHROPIC_BLOCKS = {
    "text": {"text": "text"},
    **{
        t: {"id": "id", "name": "id", "server_name": "id", "input": "data"}
        for t in scrub._TOOL_USE_TYPES
    },
    **{
        t: {"tool_use_id": "id", "content": "result_blocks", "is_error": "bool"}
        for t in scrub._TOOL_RESULT_TYPES
    },
    "document": {"source": "source", "title": "text", "context": "text"},
    "search_result": {"source": "text", "title": "text", "content": "blocks"},
}
_RESPONSE_ITEMS = {
    "function_call": {"name": "id", "arguments": "arguments", "namespace": "id"},
    "custom_tool_call": {"name": "id", "input": "text", "namespace": "id"},
    "mcp_call": {
        "name": "id",
        "arguments": "arguments",
        "output": "data",
        "server_label": "id",
        "error": "data",
        "approval_request_id": "id",
    },
    **{t: dict.fromkeys(fields, "data") for t, fields in scrub._RESPONSES_DATA_FIELDS.items()},
    **{
        t: {"output": "result_data"}
        for t in (
            "function_call_output",
            "custom_tool_call_output",
            "shell_call_output",
            "local_shell_call_output",
            "apply_patch_call_output",
        )
    },
}
_TOOL_ITEMS = {"additional_tools", "mcp_list_tools", "tool_search_output"}
_OPAQUE_TAGS = (
    scrub._THINKING_TYPES
    | scrub._ANTHROPIC_OPAQUE_TYPES
    | scrub._BINARY_PART_TYPES
    | (scrub._RESPONSES_OPAQUE_TYPES - _TOOL_ITEMS)
    | {"base64", "file", "url"}
)
_PARTS = {
    "input_text": {"text": "text"},
    "output_text": {"text": "text"},
    "summary_text": {"text": "text"},
    "refusal": {"refusal": "text"},
}


def _deny(message: str = _UNKNOWN) -> UnsupportedContentError:
    return UnsupportedContentError(message)


def _keys(value: Any):
    if isinstance(value, dict):
        for key, child in value.items():
            yield key
            yield from _keys(child)
    elif isinstance(value, list):
        for child in value:
            yield from _keys(child)


def _encoded(value: Any) -> bool:
    if isinstance(value, str):
        return bool(_ENCODED_URI.search(value))
    if isinstance(value, dict):
        return any(_encoded(v) for v in value.values())
    return isinstance(value, list) and any(_encoded(v) for v in value)


class FieldAdapter:
    def __init__(
        self,
        engine: PIIEngine,
        mapping: PIIMapping,
        policy: GatewayContentPolicy,
        *,
        gate_only: bool = False,
    ):
        self.engine = engine
        self.mapping = mapping
        self.policy = policy
        self.gate_only = gate_only

    async def object(self, value: Any, fields: dict[str, str]) -> dict[str, Any]:
        if not isinstance(value, dict) or value.keys() - fields.keys():
            raise _deny()
        # Prompt first makes aliases stable when a client grows its history.
        result = {}
        for key, rule in fields.items():
            if key in value:
                result[key] = await self.value(rule, value[key])
        return result

    async def gate(self, value: Any) -> None:
        if self.engine.config.block_entities:
            await self.engine.gate_document(value)
            await self.engine.gate_document(list(_keys(value)))

    async def tool_definition(self, value: Any) -> Any:
        if self.policy.tool_definitions == "reject":
            raise _deny(_TOOLS)
        if self.policy.tool_definitions == "block_only":
            await self.gate(value)
        return value

    async def prompt(self, rule: str, value: Any) -> Any:
        action = self.policy.system if rule == "system" else self.policy.instructions
        if action == "reject":
            raise _deny("Gateway content policy declined the agent prompt.")
        if action == "block_only":
            if self.policy.unknown_fields == "reject":
                checker = FieldAdapter(self.engine, self.mapping, self.policy, gate_only=True)
                return await checker.prompt_value(rule, value)
            await self.gate(value)
            return value
        return await self.prompt_value(rule, value)

    async def prompt_value(self, rule: str, value: Any) -> Any:
        if isinstance(value, str):
            return await self.value("text", value)
        if not isinstance(value, list):
            raise _deny()
        if rule == "system":
            await self.check_text_parts(value)
            return [await self.anthropic_block(part, prompt=True) for part in value]
        return [await self.message(item, instructions=True) for item in value]

    def opaque(self, value: Any) -> Any:
        if self.policy.opaque_content == "reject":
            raise _deny(_OPAQUE)
        return value

    async def check_text_parts(self, parts: list) -> None:
        """A detector may see a value only when adjacent plaintext parts join."""
        if len(parts) < 2:
            return
        run: list[str] = []
        for part in [*parts, None]:
            text = part if isinstance(part, str) else None
            if isinstance(part, dict) and part.get("type") in (
                "text",
                "input_text",
                "output_text",
                "summary_text",
            ):
                text = part.get("text")
            if isinstance(text, str):
                if text:
                    run.append(text)
                continue
            if len(run) > 1:
                positions = []
                offset = 0
                for piece in run[:-1]:
                    offset += len(piece)
                    positions.append(offset)
                for span in await self.engine.inspect_text("".join(run)):
                    boundary = bisect_right(positions, span.start)
                    if (
                        boundary < len(positions)
                        and positions[boundary] < span.end
                        and (
                            not self.gate_only
                            or span.entity_type in self.engine.config.block_entities
                        )
                    ):
                        raise _deny("Gateway declined a detected value split across text parts.")
            run.clear()

    async def anthropic_block(self, block: Any, *, prompt: bool = False) -> Any:
        if isinstance(block, str) and not prompt:
            return await self.value("text", block)
        kind = _kind(block)
        if prompt and kind != "text":
            raise _deny()
        if kind in scrub._THINKING_TYPES or kind in scrub._ANTHROPIC_OPAQUE_TYPES:
            return self.opaque(block)
        if kind not in _ANTHROPIC_BLOCKS:
            raise _deny()
        return await self.object(
            block, {"type": "id", "cache_control": "cache_control", **_ANTHROPIC_BLOCKS[kind]}
        )

    async def message(self, item: Any, *, instructions: bool = False) -> Any:
        if not isinstance(item, dict) or item.get("type", "message") != "message":
            raise _deny()
        fields = {"type": "id", "role": "role", "id": "id", "status": "id"}
        if instructions:
            fields["content"] = "prompt_parts"
        else:
            fields.update(content="parts", phase="id", tools="tools")
        return await self.object(item, fields)

    async def response_item(self, item: Any) -> Any:
        if isinstance(item, str):
            return await self.value("text", item)
        if isinstance(item, dict) and item.get("type", "message") == "message":
            return await self.message(item)
        kind = _kind(item)
        if kind in _TOOL_ITEMS:
            return await self.tool_definition(item)
        if kind in scrub._RESPONSES_OPAQUE_TYPES:
            return self.opaque(item)
        if kind in _PARTS or kind in scrub._BINARY_PART_TYPES:
            return await self.part(item)
        if kind not in _RESPONSE_ITEMS:
            raise _deny()
        return await self.object(
            item,
            {"type": "id", "id": "id", "status": "id", "call_id": "id", **_RESPONSE_ITEMS[kind]},
        )

    async def part(self, item: Any, *, prompt: bool = False) -> Any:
        if isinstance(item, str) and not prompt:
            return await self.value("text", item)
        kind = _kind(item)
        if kind in scrub._BINARY_PART_TYPES and not prompt:
            return self.opaque(item)
        if kind not in _PARTS:
            raise _deny()
        return await self.object(item, {"type": "id", **_PARTS[kind]})

    async def value(self, rule: str, value: Any) -> Any:
        if rule in ("text", "data") and self.policy.opaque_content == "reject" and _encoded(value):
            raise _deny(_OPAQUE)
        if rule in ("result_blocks", "result_data"):
            with immutable_segment():
                return await self.value(
                    "blocks" if rule == "result_blocks" else "output_data", value
                )
        if rule in ("system", "instructions"):
            return await self.prompt(rule, value)
        if rule == "tools":
            return await self.tool_definition(value)
        if rule == "effort" and value in ("low", "medium", "high", "xhigh", "max"):
            return value
        if rule == "context_edits" and isinstance(value, list):
            edits = []
            for edit in value:
                if _kind(edit) != "clear_thinking_20251015":
                    raise _deny()
                edits.append(await self.object(edit, {"type": "id", "keep": "keep_thinking"}))
            return edits
        if rule == "keep_thinking":
            if value == "all":
                return value
            if isinstance(value, dict) and _kind(value) == "thinking_turns":
                return await self.object(value, {"type": "id", "value": "number"})
        if rule == "client_metadata" and isinstance(value, dict):
            await self.engine.gate_document(list(value))
            return {
                k: await self.value("arguments" if k == "x-codex-turn-metadata" else "text", v)
                for k, v in value.items()
            }
        if rule == "variable_map" and isinstance(value, dict):
            await self.engine.gate_document(list(value))
            return {k: await self.value("output_data", v) for k, v in value.items()}
        if rule == "output_data":
            if isinstance(value, list):
                return [await self.value("output_data", v) for v in value]
            if isinstance(value, dict):
                kind = value.get("type")
                if isinstance(kind, str) and kind in scrub._BINARY_PART_TYPES:
                    return self.opaque(value)
                await self.engine.gate_document(list(value))
                return {k: await self.value("output_data", v) for k, v in value.items()}
            rule = "data"
        if rule == "data":
            if self.engine.config.block_entities:
                await self.engine.gate_document(list(_keys(value)))
            # This is application data; a field named 'type' in a tool's
            # arbitrary JSON is not permission to skip scanning the document.
            return (await self.engine.scrub_document(value, self.mapping))[0]
        if rule == "arguments" and isinstance(value, str):
            try:
                parsed = json.loads(value)
            except ValueError:
                raise _deny() from None
            self.mapping.reserve(parsed)
            return json.dumps(await self.value("data", parsed), ensure_ascii=False)
        if rule == "text" and isinstance(value, str):
            if self.gate_only:
                await self.engine.gate_document(value)
                return value
            return (await self.engine.scrub_document(value, self.mapping))[0]
        if rule == "id" and isinstance(value, str):
            await self.engine.gate_document(value)
            return value
        if rule == "role" and value in ("system", "developer", "user", "assistant", "tool"):
            return value
        if rule == "bool" and isinstance(value, bool):
            return value
        if rule == "number" and type(value) in (int, float):
            await self.engine.gate_document(value)
            return value
        if rule in _OPTIONS:
            return await self.object(value, _OPTIONS[rule])
        if rule == "source":
            kind = _kind(value)
            if kind in ("base64", "url", "file"):
                return self.opaque(value)
            if kind in ("text", "content"):
                return await self.object(
                    value,
                    {
                        "type": "id",
                        "media_type": "id",
                        ("data" if kind == "text" else "content"): (
                            "text" if kind == "text" else "blocks"
                        ),
                    },
                )
        if rule == "blocks" and isinstance(value, dict):
            return await self.anthropic_block(value)
        if rule in ("input", "parts", "prompt_parts", "blocks") and isinstance(value, str):
            return await self.value("text", value)
        if isinstance(value, list):
            if rule in ("blocks", "parts", "prompt_parts"):
                await self.check_text_parts(value)
            if rule == "messages":
                return [await self.object(m, {"role": "role", "content": "blocks"}) for m in value]
            if rule == "blocks":
                return [await self.anthropic_block(v) for v in value]
            if rule == "input":
                return [await self.response_item(v) for v in value]
            if rule in ("parts", "prompt_parts"):
                return [await self.part(v, prompt=rule == "prompt_parts") for v in value]
            if rule in ("ids", "strings"):
                return [await self.value("id" if rule == "ids" else "text", v) for v in value]
        raise _deny()

    async def strict_request(self, body: dict, anthropic: bool) -> dict:
        fields = _ANTHROPIC if anthropic else _RESPONSES
        prompt = "system" if anthropic else "instructions"
        return await self.object(body, {prompt: prompt, **fields})

    async def check_special(self, value: Any) -> None:
        """Catch nested binary parts and tool catalogues even in permissive envelopes."""
        if (
            isinstance(value, str)
            and self.policy.opaque_content == "reject"
            and _ENCODED_URI.search(value)
        ):
            raise _deny(_OPAQUE)
        if isinstance(value, list):
            for child in value:
                await self.check_special(child)
        if not isinstance(value, dict):
            return
        kind = value.get("type")
        if isinstance(kind, str):
            if kind in _TOOL_ITEMS:
                await self.tool_definition(value)
                return
            if kind in _OPAQUE_TAGS:
                self.opaque(value)
                return
        for key, child in value.items():
            if key in ("tools", "tool_choice"):
                await self.tool_definition(child)
            else:
                await self.check_special(child)


def _kind(value: Any) -> str:
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        raise _deny()
    return value["type"]
