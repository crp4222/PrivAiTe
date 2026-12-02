"""Reversible aliases for detected code values and syntax checks for complete snippets."""

from __future__ import annotations

import re
from bisect import bisect_left
from collections.abc import Iterator
from contextvars import ContextVar

from privaite.pii.cache_scope import cache_namespace, private_digest
from privaite.pii.entity import PIIEntity

ALIAS_TOKEN = re.compile(r"pvt[0-9a-f]{24}")
_OPEN_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(java|python|py)[ \t]*\Z")
_DOMAIN = re.compile(r"(?:[A-Za-z0-9-]+\.)+[A-Za-z]{2,63}\Z")
_EMAIL = re.compile(r"[^\s@/]+@[^\s@/]+\Z")
_PATH = re.compile(r"/(?:[^/\s\\\x00-\x1f]+/)*[^/\s\\\x00-\x1f]+\Z")
_EXTENSIONS = {".py", ".java", ".json", ".toml", ".yaml", ".yml", ".txt", ".md", ".csv", ".log"}
current_code_policy: ContextVar[CodePrivacy | None] = ContextVar(
    "gateway_code_policy", default=None
)


class CodePrivacy:
    @staticmethod
    def tokens(text: str) -> list[str]:
        return ALIAS_TOKEN.findall(text)

    def __init__(self) -> None:
        try:
            import tree_sitter_java
            import tree_sitter_python
            from tree_sitter import Language
        except ImportError:
            raise ValueError("gateway.code_privacy requires the privaite[code] extra") from None
        self.languages = {
            "python": Language(tree_sitter_python.language()),
            "java": Language(tree_sitter_java.language()),
        }

    def alias(self, value: str, kind: str, variant: int) -> str | None:
        # Use only reserved domains, never a real mailbox or network endpoint.
        def token(part: str) -> str:
            digest = private_digest(cache_namespace.get(), part.encode(), str(variant).encode())
            return "pvt" + digest.hex()[:24]

        if kind == "CODE_IDENTIFIER" and value.isascii() and value.isidentifier():
            return token(value)
        if kind in ("EMAIL_ADDRESS", "CONTACT") and _EMAIL.fullmatch(value):
            return token(value) + "@example.invalid"
        if kind in ("URL", "DOMAIN", "HOSTNAME", "CONTACT", "ORGANIZATION", "ORG"):
            if _DOMAIN.fullmatch(value):
                return token(value) + ".example.invalid"
            for scheme in ("https://", "http://"):
                if value.startswith(scheme) and _DOMAIN.fullmatch(value[len(scheme) :]):
                    return scheme + token(value[len(scheme) :]) + ".example.invalid"
        if (
            kind in ("FILE_PATH", "PATH", "LOCATION", "CONTACT")
            and len(value) <= 4096
            and value.count("/") <= 128
            and _PATH.fullmatch(value)
        ):
            parts = value[1:].split("/")
            if any(part in (".", "..") for part in parts):
                return None
            suffix = "." + parts[-1].rsplit(".", 1)[-1] if "." in parts[-1] else ""
            # Each directory is identified by its full prefix. Paths sharing
            # a directory still share its alias within the same principal.
            aliases = [token("/".join(parts[: i + 1])) for i in range(len(parts))]
            if suffix in _EXTENSIONS:
                aliases[-1] += suffix
            return "/" + "/".join(aliases)
        return None

    @staticmethod
    def _snippets(text: str) -> Iterator[tuple[str, int, str]]:
        """The complete fences of a text. One that is never closed (a reply cut
        off inside its code block) is not a snippet: it is scrubbed as the plain
        text it is, and it stays in the history every later turn resends."""
        fence = language = ""
        offset = start = 0
        lines: list[str] = []
        for line in text.splitlines(keepends=True):
            marker = line.rstrip("\r\n")
            if not fence:
                match = _OPEN_FENCE.fullmatch(marker)
                if match:
                    fence, language = match.groups()
                    start = offset + len(line)
            elif marker.strip() == fence:
                yield language, start, "".join(lines)
                fence = ""
                lines.clear()
            else:
                lines.append(line)
            offset += len(line)

    def _tree(self, language: str, code: str):
        from tree_sitter import Parser

        from privaite.pii.engine import UnsupportedContentError

        root = (
            Parser(self.languages["python" if language == "py" else language])
            .parse(code.encode())
            .root_node
        )
        if root.has_error:
            raise UnsupportedContentError("Gateway could not parse a protected code block.")
        return root

    def identifiers(self, text: str, entities: list[PIIEntity]) -> set[tuple[int, int]]:
        """Only a whole identifier token may receive a syntactic identifier alias."""
        if not entities or ("```" not in text and "~~~" not in text):
            return set()
        candidates = sorted((e.start, e.end) for e in entities if e.text.isidentifier())
        result = set()
        for lang, start, code in self._snippets(text):
            end = start + len(code)
            spans = candidates[bisect_left(candidates, (start,)) : bisect_left(candidates, (end,))]
            if not spans:
                continue
            root = self._tree(lang, code)
            # Tree-sitter uses UTF-8 byte offsets, detector spans use characters.
            previous = byte = 0
            for left, right in spans:
                a, b = left - start, right - start
                if b > len(code) or a < previous:
                    continue
                byte += len(code[previous:a].encode())
                stop = byte + len(code[a:b].encode())
                node = root.descendant_for_byte_range(byte, stop)
                if (
                    node is not None
                    and node.type in ("identifier", "type_identifier")
                    and (node.start_byte, node.end_byte) == (byte, stop)
                ):
                    result.add((left, right))
                previous, byte = b, stop
        return result

    def check_syntax(self, before: str, after: str) -> None:
        """Refuse a substitution that changed the shape of a fenced snippet.

        Only a snippet a value was replaced in is parsed. Agent CLIs resend
        their whole history, so a block the scrub left alone must never be a
        reason to refuse: one pasted fragment or one pseudo-code block would
        reject every later turn of the session."""
        if before == after or ("```" not in before and "~~~" not in before):
            return
        from itertools import zip_longest

        from privaite.pii.engine import UnsupportedContentError

        def signature(block: tuple[str, int, str]) -> Iterator[tuple[str, int]]:
            stack = [self._tree(block[0], block[2])]
            while stack:
                node = stack.pop()
                yield node.type, node.child_count
                stack.extend(reversed(node.children))

        for a, b in zip_longest(self._snippets(before), self._snippets(after)):
            # A fence that appeared or vanished is a substitution over the
            # fence line itself, refused like any other change of shape.
            if a is None or b is None or a[0] != b[0]:
                raise UnsupportedContentError("Gateway declined a syntax-changing substitution.")
            if a[2] == b[2]:
                continue
            if any(left != right for left, right in zip_longest(signature(a), signature(b))):
                raise UnsupportedContentError("Gateway declined a syntax-changing substitution.")
