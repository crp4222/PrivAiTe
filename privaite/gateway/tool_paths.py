"""Validate opt-in, single-path local tool calls before exposing them to an agent."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from privaite.config.schema import ToolPathRule
from privaite.gateway.protocols import ANTHROPIC_MESSAGES, ProtocolSpec
from privaite.pii.mapping import PIIMapping


class ToolPolicyError(ValueError):
    def __init__(self) -> None:
        super().__init__("Gateway withheld an unverified tool response.")


# Responses events that carry text or a status, never an action: a reasoning
# model emits the summary ones on every turn, and a provider error arrives as
# one. Only function-call events are held back and verified. An item of any
# other tool type is refused when it is announced (ToolBoundary.item), so the
# events of an unsupported tool stay outside this list on purpose.
_RESPONSES_PASSIVE = frozenset(
    {
        "response.output_text.delta",
        "response.output_text.done",
        "response.output_text.annotation.added",
        "response.content_part.added",
        "response.content_part.done",
        "response.refusal.delta",
        "response.refusal.done",
        "response.reasoning_summary_part.added",
        "response.reasoning_summary_part.done",
        "response.reasoning_summary_text.delta",
        "response.reasoning_summary_text.done",
        "response.reasoning_text.delta",
        "response.reasoning_text.done",
        # Not in the public API: the ChatGPT backend Codex talks to sends its
        # moderation metadata this way on every stream of a real session.
        "response.metadata",
        "error",
    }
)
_RESPONSES_OPENING = ("response.created", "response.queued", "response.in_progress")
# A turn that stops early still ends the stream: nothing may follow it, and a
# call left open at that point was never verified.
_RESPONSES_STOPPED = ("response.incomplete", "response.failed")


def _unique(pairs: list[tuple[str, Any]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ToolPolicyError()
    return obj


def _json(text: str | bytes) -> Any:
    return json.loads(text, object_pairs_hook=_unique)


async def read_bounded(response: httpx.Response, limit: int) -> bytes:
    data = bytearray()
    try:
        async for chunk in response.aiter_bytes():
            if len(data) + len(chunk) > limit:
                raise ToolPolicyError()
            data.extend(chunk)
    finally:
        await response.aclose()
    return bytes(data)


@dataclass
class _Call:
    name: str
    initial: Any
    call_id: str | None = None
    fragments: list[tuple[dict, str]] = field(default_factory=list)
    sealed: bool = False


class ToolBoundary:
    def __init__(self, rules: dict[str, ToolPathRule], mapping: PIIMapping, spec: ProtocolSpec):
        self.rules = rules
        self.mapping = mapping
        self.anthropic = spec is ANTHROPIC_MESSAGES
        self.completed: dict[str, tuple[str, str, str | None]] = {}
        self.output_ids: dict[int, str] = {}

    def check(self, name: str, args: Any) -> None:
        rule = self.rules.get(name)
        if rule is None or not isinstance(args, dict) or set(args) != {rule.argument}:
            raise ToolPolicyError()
        alias = args[rule.argument]
        original = self.mapping.get_original(alias) if isinstance(alias, str) else None
        if not original or not Path(original).is_absolute() or ".." in Path(original).parts:
            raise ToolPolicyError()
        if any(fake in name for fake in self.mapping.get_all_fakes()):
            raise ToolPolicyError()
        root = Path(rule.root).resolve()
        target = Path(original).resolve()
        if target == root or not target.is_relative_to(root):
            raise ToolPolicyError()

    def item(self, item: dict) -> None:
        kind = item["type"]
        if self.anthropic and kind == "tool_use":
            if item.keys() - {"type", "name", "id", "input"}:
                raise ToolPolicyError()
            self.check(item["name"], item["input"])
        elif not self.anthropic and kind == "function_call":
            if item.keys() - {"type", "name", "id", "call_id", "arguments", "status"}:
                raise ToolPolicyError()
            parsed = _json(item["arguments"])
            self.check(item["name"], parsed)
            item["arguments"] = json.dumps(parsed, ensure_ascii=False)
        elif kind == "message" and not self.anthropic:
            if any(part["type"] not in ("output_text", "refusal") for part in item["content"]):
                raise ToolPolicyError()
        elif kind not in (
            ("text", "thinking", "redacted_thinking")
            if self.anthropic
            else ("message", "reasoning")
        ):
            raise ToolPolicyError()

    def document(self, data: Any) -> None:
        items = data["content" if self.anthropic else "output"]
        if not isinstance(items, list):
            raise ToolPolicyError()
        action_ids: set[str] = set()
        for item in items:
            self.item(item)
            if item["type"] in ("tool_use", "function_call"):
                identifier = item["id"]
                if not isinstance(identifier, str) or not identifier or identifier in action_ids:
                    raise ToolPolicyError()
                action_ids.add(identifier)

    def json_response(self, data: bytes) -> bytes:
        parsed = _json(data)
        self.document(parsed)
        return json.dumps(parsed, ensure_ascii=False).encode()

    def sse_response(self, data: bytes) -> bytes:
        # The complete stream is bounded and withheld until all argument
        # fragments have been admitted. Normalizing a tool's JSON delta only
        # after parsing also handles aliases written with JSON unicode escapes.
        pending: dict[int | str, _Call] = {}
        ended: set[int | str] = set()
        output: list[str | tuple[list[str], dict]] = []
        terminal = False
        for block in data.decode().replace("\r\n", "\n").replace("\r", "\n").split("\n\n"):
            lines = block.split("\n")
            fields = [s[5:].removeprefix(" ") for s in lines if s.startswith("data:")]
            if not fields:
                output.append(block)
                continue
            if fields == ["[DONE]"]:
                if pending:
                    raise ToolPolicyError()
                terminal = True
                output.append(block)
                continue
            if terminal:
                raise ToolPolicyError()
            event = _json("\n".join(fields))
            kind = event["type"]
            event_names = [s[6:].strip() for s in lines if s.startswith("event:")]
            if event_names and event_names != [kind]:
                raise ToolPolicyError()
            if self.anthropic:
                self._anthropic_event(event, pending, ended)
            else:
                self._responses_event(event, pending, ended)
            if kind in ("message_stop", "response.completed", *_RESPONSES_STOPPED):
                if pending:
                    raise ToolPolicyError()
                terminal = True
            output.append(([s for s in lines if not s.startswith("data:")], event))
        if pending:
            raise ToolPolicyError()
        return "\n\n".join(
            frame
            if isinstance(frame, str)
            else "\n".join([*frame[0], "data: " + json.dumps(frame[1], ensure_ascii=False)])
            for frame in output
        ).encode()

    def _finish(self, call: _Call) -> str:
        if call.fragments:
            if call.initial not in ({}, "", None):
                raise ToolPolicyError()
            args = _json("".join(obj[key] for obj, key in call.fragments))
        else:
            args = _json(call.initial) if isinstance(call.initial, str) else call.initial
        self.check(call.name, args)
        canonical = json.dumps(args, ensure_ascii=False)
        for i, (obj, key) in enumerate(call.fragments):
            obj[key] = canonical if i == 0 else ""
        return canonical

    def _anthropic_event(self, event: dict, pending: dict, ended: set) -> None:
        kind = event["type"]
        idx = event.get("index")
        if kind == "message_start":
            self.document(event["message"])
        elif kind == "content_block_start":
            block = event["content_block"]
            if idx in pending or idx in ended:
                raise ToolPolicyError()
            if block["type"] == "tool_use":
                if block.keys() - {"type", "name", "id", "input"}:
                    raise ToolPolicyError()
                pending[idx] = _Call(block["name"], block["input"])
            else:
                self.item(block)
        elif kind == "content_block_delta":
            delta = event["delta"]
            if delta["type"] == "input_json_delta":
                pending[idx].fragments.append((delta, "partial_json"))
            elif idx in pending or delta["type"] not in (
                "text_delta",
                "thinking_delta",
                "signature_delta",
            ):
                raise ToolPolicyError()
        elif kind == "content_block_stop":
            if idx in pending:
                self._finish(pending.pop(idx))
            ended.add(idx)
        elif kind not in ("message_delta", "message_stop", "ping", "error"):
            raise ToolPolicyError()

    def _responses_event(self, event: dict, pending: dict, ended: set) -> None:
        kind = event["type"]
        if kind in ("response.completed", *_RESPONSES_OPENING, *_RESPONSES_STOPPED):
            self.document(event["response"])
            actions = {
                item["id"]: (item["name"], item["arguments"], item.get("call_id"))
                for item in event["response"]["output"]
                if item["type"] == "function_call"
            }
            if kind == "response.completed":
                agreed = actions == self.completed
            elif kind in _RESPONSES_STOPPED:
                # The calls it lists are the ones this stream verified, though
                # not always all of them: a failed turn comes back empty.
                agreed = all(self.completed.get(key) == call for key, call in actions.items())
            else:
                agreed = not actions
            if not agreed:
                raise ToolPolicyError()
            if kind not in _RESPONSES_OPENING and any(
                self.output_ids.get(index) != item["id"]
                for index, item in enumerate(event["response"]["output"])
                if item["type"] == "function_call"
            ):
                raise ToolPolicyError()
        elif kind == "response.output_item.added":
            item = event["item"]
            index = event["output_index"]
            if type(index) is not int or index < 0 or index in self.output_ids:
                raise ToolPolicyError()
            self.output_ids[index] = item["id"]
            if item["type"] == "function_call":
                key = item["id"]
                if (
                    key in pending
                    or key in ended
                    or item.keys() - {"type", "name", "id", "call_id", "arguments", "status"}
                ):
                    raise ToolPolicyError()
                if item["arguments"]:
                    self.item(item)
                pending[key] = _Call(item["name"], item["arguments"], item.get("call_id"))
            else:
                self.item(item)
        elif kind == "response.function_call_arguments.delta":
            call = self._pending_call(event, event["item_id"], pending)
            if call.sealed:
                raise ToolPolicyError()
            call.fragments.append((event, "delta"))
        elif kind == "response.function_call_arguments.done":
            call = self._pending_call(event, event["item_id"], pending)
            canonical = self._finish(call)
            if call.sealed or _json(canonical) != _json(event["arguments"]):
                raise ToolPolicyError()
            event["arguments"] = canonical
            call.sealed = True
        elif kind == "response.output_item.done":
            item = event["item"]
            self.item(item)
            if item["type"] == "function_call":
                call = self._pending_call(event, item["id"], pending)
                del pending[item["id"]]
                if (
                    call.name != item["name"]
                    or call.call_id != item.get("call_id")
                    or _json(self._finish(call)) != _json(item["arguments"])
                ):
                    raise ToolPolicyError()
                ended.add(item["id"])
                self.completed[item["id"]] = (item["name"], item["arguments"], call.call_id)
        elif kind not in _RESPONSES_PASSIVE:
            raise ToolPolicyError()

    def _pending_call(self, event: dict, identifier: str, pending: dict) -> _Call:
        index = event["output_index"]
        if type(index) is not int or self.output_ids.get(index) != identifier:
            raise ToolPolicyError()
        return pending[identifier]
