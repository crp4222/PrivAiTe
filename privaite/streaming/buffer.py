from __future__ import annotations

import json

from privaite.pii.mapping import PIIMapping


def json_escape(value: str) -> str:
    """The JSON string-literal encoding of value, without the surrounding
    quotes: what a restored original must look like when spliced into streamed
    JSON fragments (tool-call arguments arrive as JSON source text, so a raw
    quote, backslash or newline would break the client's parse)."""
    return json.dumps(value, ensure_ascii=False)[1:-1]


class JsonSourceMapping(PIIMapping):
    """What json_escaped_mapping returns. A buffer built on one restores JSON
    source text, where the provider is free to write a character as an escape:
    it recognises a fake spelled `\\u003cPERSON_1\\u003e` (see _units)."""


def json_escaped_mapping(mapping: PIIMapping) -> PIIMapping:
    """A derived mapping whose originals are JSON-string-escaped, for holdback
    buffers restoring inside JSON source text. The fakes are left as-is: a
    placeholder needs no escaping, and the buffer reads through the optional
    escapes a provider may still write it with (a fake holding a quote, a
    backslash or a control character would never match either way)."""
    escaped = JsonSourceMapping()
    for fake, original in mapping.get_all_fakes().items():
        escaped.add(json_escape(original), fake, mapping.get_entity_type(original) or "")
    return escaped


_HEX = frozenset("0123456789abcdefABCDEF")


def _units(text: str) -> tuple[list[tuple[str, str]], str]:
    """JSON source text as (written, meant) pairs, and the unfinished escape
    left at the end of `text`.

    Tool-call arguments stream as JSON source, and JSON lets an encoder escape
    any character. Go's encoder writes `<` and `>` as `\\u003c` and `\\u003e`,
    so every server built on it (Ollama's OpenAI-compatible routes) sent
    `\\u003cEMAIL_ADDRESS_1\\u003e`: the placeholder was never recognised and
    the agent ran its tool on `<EMAIL_ADDRESS_1>`. Others escape every
    non-ASCII character, or `/`.

    `meant` is the character an optional escape stands for, which is what a
    fake is matched on; `written` goes out untouched when nothing matches, so
    the provider's own spelling survives. An escape the string cannot do
    without means nothing but itself and so never matches: a quote, a
    backslash, a control character, the halves of a surrogate pair. `\\\\` is
    one unit, so the text `\\\\u003c` (a literal backslash followed by `u003c`)
    is never taken for an escape."""
    if "\\" not in text:
        return [(char, char) for char in text], ""
    units: list[tuple[str, str]] = []
    i, end = 0, len(text)
    while i < end:
        if text[i] != "\\":
            units.append((text[i], text[i]))
            i += 1
            continue
        if i + 1 == end:
            break
        kind = text[i + 1]
        if kind == "/":
            units.append((text[i : i + 2], "/"))
            i += 2
            continue
        digits = text[i + 2 : i + 6]
        if kind != "u" or any(digit not in _HEX for digit in digits):
            units.append((text[i : i + 2], text[i : i + 2]))
            i += 2
            continue
        if len(digits) < 4:
            break
        code = int(digits, 16)
        optional = code >= 0x20 and code not in (0x22, 0x5C) and not 0xD800 <= code <= 0xDFFF
        written = text[i : i + 6]
        units.append((written, chr(code) if optional else written))
        i += 6
    return units, text[i:]


class _TrieNode:
    __slots__ = ("children", "value")

    def __init__(self) -> None:
        self.children: dict[str, _TrieNode] = {}
        self.value: str | None = None


class StreamingDeAnonymizer:
    def __init__(self, mapping: PIIMapping) -> None:
        self.mapping = mapping
        self.buffer: str = ""
        self._root = _TrieNode()
        self._max_fake_length = 0
        # JSON source text only: the held-back units, and an escape cut by a
        # fragment boundary waiting for its end (five characters at most).
        self._json_source = isinstance(mapping, JsonSourceMapping)
        self._held: list[tuple[str, str]] = []
        self._escape: str = ""

        for fake, original in mapping.get_all_fakes().items():
            self._insert_trie(fake, original)
            if len(fake) > self._max_fake_length:
                self._max_fake_length = len(fake)

    def _insert_trie(self, key: str, value: str) -> None:
        node = self._root
        for char in key:
            if char not in node.children:
                node.children[char] = _TrieNode()
            node = node.children[char]
        node.value = value

    def _trie_lookup(self, text: str) -> tuple[str | None, int]:
        node = self._root
        last_match_value: str | None = None
        last_match_len = 0

        for i, char in enumerate(text):
            if char not in node.children:
                break
            node = node.children[char]
            if node.value is not None:
                last_match_value = node.value
                last_match_len = i + 1

        return last_match_value, last_match_len

    def _has_prefix(self, text: str) -> bool:
        node = self._root
        for char in text:
            if char not in node.children:
                return False
            node = node.children[char]
        return True

    def _feed_json_source(self, token: str) -> str:
        """feed() for JSON source text: the same walk, over units, so that an
        escaped fake is recognised and everything else keeps its spelling."""
        units, self._escape = _units(self._escape + token)
        held = self._held + units
        output: list[str] = []
        i, end = 0, len(held)
        while i < end:
            node = self._root
            match: str | None = None
            match_len = 0
            for j in range(i, end):
                child = node.children.get(held[j][1])
                if child is None:
                    break
                node = child
                if node.value is not None:
                    match, match_len = node.value, j - i + 1
            else:
                # Every held unit continues a fake: wait for what comes next,
                # unless one already matched in full.
                if match is None and end - i <= self._max_fake_length:
                    break
            if match is not None:
                output.append(match)
                i += match_len
            else:
                output.append(held[i][0])
                i += 1
        self._held = held[i:]
        return "".join(output)

    def feed(self, token: str) -> str:
        if self._json_source:
            return self._feed_json_source(token)
        self.buffer += token
        output: list[str] = []

        while self.buffer:
            match_value, match_len = self._trie_lookup(self.buffer)

            if match_value is not None:
                output.append(match_value)
                self.buffer = self.buffer[match_len:]
                continue

            if len(self.buffer) <= self._max_fake_length and self._has_prefix(self.buffer):
                break

            output.append(self.buffer[0])
            self.buffer = self.buffer[1:]

        return "".join(output)

    def flush(self) -> str:
        remaining = self.buffer + "".join(written for written, _ in self._held) + self._escape
        self.buffer = ""
        self._held = []
        self._escape = ""
        return remaining
