"""Optional HTTP field policy for the gateway's OpenAI-compatible chat surface."""

from __future__ import annotations

from typing import Any

from privaite.config.schema import GatewayContentPolicy
from privaite.gateway.field_policy import FieldAdapter, _deny, _encoded, _kind
from privaite.pii.engine import PIIEngine
from privaite.pii.mapping import PIIMapping
from privaite.pii.window_cache import inference_request

_OPAQUE = {"image_url", "input_audio", "file", "audio"}
_MESSAGE = {
    "role": "role",
    "name": "id",
    "tool_call_id": "id",
    "content": "chat_parts",
    "audio": "chat_audio",
    "tool_calls": "chat_calls",
    "function_call": "chat_function",
    "reasoning": "text",
    "reasoning_content": "text",
    "refusal": "text",
}
_CHAT = {
    "tools": "tools",
    "functions": "tools",
    "function_call": "tools",
    "tool_choice": "tools",
    "response_format": "tools",
    "prediction": "data",
    "web_search_options": "data",
    "metadata": "data",
    "user": "text",
    "safety_identifier": "text",
    "prompt_cache_key": "text",
    "stop": "data",
    "stream_options": "chat_stream",
    "audio": "chat_audio_config",
    "modalities": "ids",
    "logit_bias": "data",
    "reasoning_effort": "id",
    "thinking": "thinking_config",
    "service_tier": "id",
    "verbosity": "id",
    "prompt_cache_retention": "id",
    **dict.fromkeys(("parallel_tool_calls", "logprobs", "store"), "bool"),
    **dict.fromkeys(
        (
            "frequency_penalty",
            "max_completion_tokens",
            "max_tokens",
            "n",
            "presence_penalty",
            "seed",
            "temperature",
            "top_logprobs",
            "top_p",
        ),
        "number",
    ),
}


class ChatAdapter(FieldAdapter):
    async def value(self, rule: str, value: Any) -> Any:
        if value is None:
            return None
        if rule == "chat_parts":
            if isinstance(value, str):
                return await super().value("text", value)
            if not isinstance(value, list):
                raise _deny()
            await self.check_text_parts(value)
            parts = []
            for part in value:
                if isinstance(part, str):
                    parts.append(await super().value("text", part))
                elif _kind(part) in _OPAQUE:
                    parts.append(self.opaque(part))
                elif _kind(part) in ("text", "refusal"):
                    parts.append(await self.object(part, {"type": "id", part["type"]: "text"}))
                else:
                    raise _deny()
            return parts
        if rule == "chat_audio":
            if not isinstance(value, dict):
                raise _deny()
            audio = dict(value)
            if "data" in audio:
                self.opaque(audio.pop("data"))
            audio = await self.object(
                audio, {"id": "id", "transcript": "text", "expires_at": "number"}
            )
            if "data" in value:
                audio["data"] = value["data"]
            return audio
        if rule == "chat_function":
            return await self.object(value, {"name": "id", "arguments": "arguments"})
        if rule == "chat_calls" and isinstance(value, list):
            return [
                await self.object(item, {"id": "id", "type": "id", "function": "chat_function"})
                for item in value
            ]
        if rule == "chat_stream":
            return await self.object(
                value, {"include_usage": "bool", "include_obfuscation": "bool"}
            )
        if rule == "chat_audio_config":
            return await self.object(value, {"voice": "id", "format": "id"})
        return await super().value(rule, value)


@inference_request
async def scrub_chat(engine: PIIEngine, body: dict, kwargs: dict, policy: GatewayContentPolicy):
    mapping = PIIMapping()
    mapping.reserve(body)
    adapter = ChatAdapter(engine, mapping, policy)
    # What pii.passthrough keeps verbatim is still held to the strict shapes
    # and to the block gate, like the system message of the non-strict path
    # (check_chat_policy). Its own mapping is thrown away: nothing it read was
    # replaced, so nothing of it belongs in the restore map or in /stats.
    verbatim = ChatAdapter(engine, PIIMapping(), policy, gate_only=True)
    passthrough = engine.config.passthrough
    messages = body.get("messages", [])
    if not isinstance(messages, list):
        raise _deny()
    result = []
    for message in messages:
        if not isinstance(message, dict):
            raise _deny()
        if message.get("role") in ("system", "developer") and policy.system == "reject":
            raise _deny("Gateway content policy declined the agent prompt.")
        if passthrough.system_messages and message.get("role") == "system":
            await verbatim.object(message, _MESSAGE)
            result.append(dict(message))
            continue
        kept = (
            {key: message[key] for key in ("tool_calls", "function_call") if key in message}
            if passthrough.tool_calls
            else {}
        )
        await verbatim.object(kept, _MESSAGE)
        scrubbed = await adapter.object(
            {key: value for key, value in message.items() if key not in kept}, _MESSAGE
        )
        result.append({**scrubbed, **kept})
    return result, await adapter.object(kwargs, _CHAT), mapping


async def check_chat_policy(engine: PIIEngine, body: dict, policy: GatewayContentPolicy) -> None:
    """Additional explicit gates on a compatibility-mode core chat request."""
    adapter = ChatAdapter(engine, PIIMapping(), policy)
    # A declared Base64 data URI is opaque wherever it sits, as in strict mode
    # and on the native routes: the detectors cannot read what it encodes.
    if _encoded(body):
        adapter.opaque(body)
    for field in ("tools", "functions", "tool_choice", "function_call", "response_format"):
        if field in body:
            await adapter.tool_definition(body[field])
    for message in body.get("messages", []):
        if not isinstance(message, dict):
            raise _deny()
        if message.get("role") in ("system", "developer") and policy.system == "reject":
            raise _deny("Gateway content policy declined the agent prompt.")
        if message.get("role") == "system" and engine.config.passthrough.system_messages:
            await adapter.gate(message.get("content"))
        if policy.opaque_content == "reject":
            if isinstance(message.get("audio"), dict) and "data" in message["audio"]:
                adapter.opaque(message["audio"])
            parts = message.get("content")
            if isinstance(parts, list):
                for part in parts:
                    if isinstance(part, dict) and _kind(part) in _OPAQUE:
                        adapter.opaque(part)
