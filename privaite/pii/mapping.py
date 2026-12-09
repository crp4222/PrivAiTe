from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from privaite.gateway.code_privacy import CodePrivacy

# The shape of an issued numbered placeholder (<PERSON_1>, <EMAIL_ADDRESS_12>).
# The type part is loose on purpose (any run without brackets): a custom entity
# type is a free-form name, and a missed literal is a collision while a junk
# match only reserves a string no placeholder would ever take.
PLACEHOLDER_LITERAL = re.compile(r"<([^<>]{1,100}?)_(\d+)>")


@dataclass
class PIIMapping:
    _original_to_fake: dict[str, str] = field(default_factory=dict)
    _fake_to_original: dict[str, str] = field(default_factory=dict)
    _entity_types: dict[str, str] = field(default_factory=dict)
    _type_counters: dict[str, int] = field(default_factory=dict)
    # Placeholder-shaped strings that were already in the request. The restore
    # replaces every occurrence of an issued placeholder, so issuing one of
    # these would write a real value into the client's own "<PERSON_1>" (a test
    # fixture, a template variable, or a planted "?to=<EMAIL_ADDRESS_1>").
    _reserved: set[str] = field(default_factory=set)
    _known: dict[str, str] = field(default_factory=dict)
    code_policy: CodePrivacy | None = field(default=None, repr=False)

    def add(self, original: str, fake: str, entity_type: str) -> None:
        self._original_to_fake[original] = fake
        self._fake_to_original[fake] = original
        self._entity_types[original] = entity_type
        self._type_counters[entity_type] = self._type_counters.get(entity_type, 0) + 1

    def note(self, original: str, entity_type: str) -> None:
        # Record a detection for stats/counting WITHOUT a reversible substitution.
        # Used by lossy methods (mask, redact): they must never be restored, and
        # two different originals that mask to the same string ("****") must not
        # collide in the reverse map and cross-restore each other's PII. Counts
        # once per unique original, matching add()'s semantics, so /stats does not
        # inflate when the same value is masked at several positions.
        if original not in self._entity_types:
            self._type_counters[entity_type] = self._type_counters.get(entity_type, 0) + 1
        self._entity_types[original] = entity_type

    def add_literal(self, literal: str, fake: str) -> None:
        # A placeholder-shaped string from the input that an earlier text of the
        # same request already got issued as a placeholder. It is sent as a
        # fresh placeholder and restored to itself. Not a detection: it stays
        # out of the type counts and /stats.
        self._original_to_fake[literal] = fake
        self._fake_to_original[fake] = literal

    def reserve(
        self, value: Any, _seen: set[int] | None = None, *, _arguments: bool = True
    ) -> None:
        """Reserve every placeholder-shaped string in value (a string or a
        JSON-like tree, dict keys included) so no placeholder issued for this
        request can equal it. Read only: value is not modified. An in-process
        host (the LiteLLM guardrail) passes its whole request dict, which may
        hold a container twice or reference itself: each is walked once."""
        if isinstance(value, str):
            self._reserved.update(m.group(0) for m in PLACEHOLDER_LITERAL.finditer(value))
            if self.code_policy is not None:
                self._reserved.update(self.code_policy.tokens(value))
            return
        if not isinstance(value, (dict, list, tuple)):
            return
        seen = set() if _seen is None else _seen
        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, dict):
            for key, item in value.items():
                self.reserve(key, seen, _arguments=_arguments)
                self.reserve(item, seen, _arguments=_arguments)
                # JSON arguments can encode the brackets or alias letters as
                # Unicode escapes. Reserve their decoded literals before an
                # earlier message gets to issue a colliding placeholder.
                if (
                    _arguments
                    and key in ("arguments", "x-codex-turn-metadata")
                    and isinstance(item, str)
                    and "\\" in item
                ):
                    try:
                        decoded = json.loads(item)
                    except ValueError:
                        continue
                    self.reserve(decoded, _arguments=False)
        else:
            for item in value:
                self.reserve(item, seen, _arguments=_arguments)

    def is_taken(self, fake: str) -> bool:
        if self.code_policy is not None and any(
            token in self._reserved for token in self.code_policy.tokens(fake)
        ):
            return True
        return fake in self._reserved or fake in self._fake_to_original

    def next_index(self, entity_type: str) -> int:
        return self._type_counters.get(entity_type, 0) + 1

    def get_fake(self, original: str) -> str | None:
        return self._original_to_fake.get(original)

    def get_original(self, fake: str) -> str | None:
        return self._fake_to_original.get(fake)

    def has_original(self, original: str) -> bool:
        return original in self._original_to_fake

    def get_all_fakes(self) -> dict[str, str]:
        return dict(self._fake_to_original)

    def get_entity_type(self, original: str) -> str | None:
        return self._entity_types.get(original)

    def remember(self, value: str, entity_type: str) -> None:
        # A value the engine propagates to the rest of the request (see
        # PIIEngine._with_known_values). Kept apart from _entity_types, which a
        # later detection of the same string under another type overwrites.
        self._known.setdefault(value, entity_type)

    def known_values(self) -> dict[str, str]:
        return dict(self._known)

    def entity_type_counts(self) -> dict[str, int]:
        # Per-type detection counts, including lossy mask/redact ones that never
        # enter the reversible map. Used for /stats.
        return dict(self._type_counters)

    @property
    def has_detections(self) -> bool:
        # True if ANY PII was detected (reversible or lossy). is_empty only tracks
        # reversible substitutions, so a mask-only request is is_empty but not this.
        return bool(self._entity_types)

    @property
    def count(self) -> int:
        return len(self._original_to_fake)

    @property
    def is_empty(self) -> bool:
        return len(self._original_to_fake) == 0
