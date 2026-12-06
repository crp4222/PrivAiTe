"""A commit pinned after owner/repo@ and an image digest are not credentials.

Measured on 0.8.4 with the default preset: the model labels forty hexadecimal
characters SECRET, and the shipped configs redact that type for good, so a
workflow file reached the provider as `uses: actions/[SECRET] # v7` and an
agent wrote the redacted text back into the file (first described in
danielabelski's fork). A model detection inside such a content address is let
through; one that reaches outside it, or that the credential rules made, is not.
"""

from __future__ import annotations

import pytest

from privaite.config.schema import PIIConfig
from privaite.pii.allow_list import content_address_spans
from privaite.pii.detector_base import PIIDetector
from privaite.pii.engine import PIIBlockedError, PIIEngine
from privaite.pii.entity import PIIEntity

SHA = "3d3c42e5aac5ba805825da76410c181273ba90b1"
DIGEST = "e48f59cdba69a3cbd9ed2cf0f348d90d45a8d350d98134cf1070bc106ee9ed90"
STEP = f"      - uses: actions/checkout@{SHA} # v4.7.0"
IMAGE = f"FROM python:3.13-slim@sha256:{DIGEST}"
REDACT = {"method": "placeholder", "entity_overrides": {"SECRET": {"method": "redact"}}}


class ShapeModel(PIIDetector):
    """Stands for a model: reports the given substrings with the given types."""

    def __init__(self, finds: list[tuple[str, str]], source: str = "onnx") -> None:
        self.finds, self.source = finds, source

    @property
    def name(self) -> str:
        return "shape-model"

    async def initialize(self) -> None:
        pass

    async def detect(self, text: str, language: str = "en") -> list[PIIEntity]:
        return [
            PIIEntity(
                kind, value, text.index(value), text.index(value) + len(value), 0.9, self.source
            )
            for value, kind in self.finds
            if value in text
        ]


async def scrub(text: str, finds: list[tuple[str, str]], source: str = "onnx", **config) -> str:
    engine = PIIEngine(PIIConfig(preset=None, anonymization=REDACT, **config))
    engine.detectors = [ShapeModel(finds, source)]
    engine._ready = True
    messages, _ = await engine.process_request([{"role": "user", "content": text}], {})
    return messages[0]["content"]


@pytest.mark.parametrize(
    ("text", "address"),
    [
        (STEP, f"actions/checkout@{SHA} # v4.7.0"),
        (f"uses: docker/login-action@{SHA}", f"docker/login-action@{SHA}"),
        (f"pip install git+https://github.com/acme/tool@{SHA}", f"github.com/acme/tool@{SHA}"),
        (IMAGE, f"python:3.13-slim@sha256:{DIGEST}"),
        (f"image: ghcr.io/acme/api@sha256:{DIGEST}", f"ghcr.io/acme/api@sha256:{DIGEST}"),
    ],
)
def test_content_addresses_are_found_whole(text, address):
    assert [text[start:end] for start, end in content_address_spans(text)] == [address]


@pytest.mark.parametrize(
    "text",
    [
        f"commit {SHA}",  # a bare hash: nothing says what it addresses
        f"api_key: {SHA}",
        f"token@{SHA}",  # no owner/repo before the @
        f"actions/checkout@{SHA}0",  # forty-one characters
        "actions/checkout@v4",
        f"sha256:{DIGEST}",  # a digest with nothing before it
        "marie.dupont@example.org",
    ],
)
def test_other_shapes_are_not_content_addresses(text):
    assert content_address_spans(text) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "finds",
    [
        # The spans the privacy filter returned on such lines, measured on 0.8.4.
        [(f"@{SHA}", "SECRET")],
        [(f"checkout@{SHA}", "SECRET")],
        [(f"actions/checkout@{SHA} # v4", "SECRET"), ("7.0", "SECRET")],
        [(SHA, "FINANCIAL")],
    ],
)
async def test_a_model_detection_inside_a_pinned_action_is_let_through(finds):
    assert await scrub(STEP, finds) == STEP


@pytest.mark.asyncio
async def test_a_model_detection_inside_an_image_digest_is_let_through():
    assert await scrub(IMAGE, [(".13-slim@", "EMAIL_ADDRESS"), (DIGEST, "SECRET")]) == IMAGE


@pytest.mark.asyncio
async def test_a_detection_that_reaches_outside_the_address_is_kept():
    text = f"{STEP}\n        token: hunter2"
    out = await scrub(text, [(f"@{SHA} # v4.7.0\n        token: hunter2", "SECRET")])
    assert SHA not in out and "hunter2" not in out


@pytest.mark.asyncio
async def test_a_bare_hash_is_still_redacted():
    assert await scrub(f"commit {SHA}", [(SHA, "SECRET")]) == "commit [SECRET]"


@pytest.mark.asyncio
async def test_a_secret_from_the_credential_rules_outranks_the_shape():
    # Same text, but the detection comes from a rule that read a field name.
    out = await scrub(STEP, [(f"checkout@{SHA}", "SECRET")], source="presidio")
    assert SHA not in out


@pytest.mark.asyncio
async def test_a_blocked_type_still_blocks():
    with pytest.raises(PIIBlockedError):
        await scrub(STEP, [(f"@{SHA}", "SECRET")], block_entities=["SECRET"])


@pytest.mark.asyncio
async def test_the_exemption_can_be_turned_off():
    out = await scrub(STEP, [(f"@{SHA}", "SECRET")], exempt_content_addresses=False)
    assert out == "      - uses: actions/checkout[SECRET] # v4.7.0"


@pytest.mark.asyncio
async def test_inspect_reports_what_was_let_through():
    engine = PIIEngine(PIIConfig(preset=None))
    engine.detectors = [ShapeModel([(f"@{SHA}", "SECRET")])]
    engine._ready = True
    report = await engine.inspect_text_detailed(STEP)
    assert [e.text for e in report.allowed] == [f"@{SHA}"]
    assert report.entities == []
