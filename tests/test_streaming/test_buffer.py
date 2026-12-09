import itertools
import json

import pytest

from privaite.pii.mapping import PIIMapping
from privaite.streaming.buffer import StreamingDeAnonymizer, json_escaped_mapping


def _make_deanon(*pairs: tuple[str, str, str]) -> StreamingDeAnonymizer:
    mapping = PIIMapping()
    for original, fake, etype in pairs:
        mapping.add(original, fake, etype)
    return StreamingDeAnonymizer(mapping)


def test_no_fakes_passthrough():
    mapping = PIIMapping()
    deanon = StreamingDeAnonymizer(mapping)

    assert deanon.feed("Hello world") == "Hello world"
    assert deanon.flush() == ""


def test_complete_fake_in_one_token():
    deanon = _make_deanon(("Jean Eude", "Michel Deus", "PERSON"))

    result = deanon.feed("Michel Deus")
    assert result == "Jean Eude"
    assert deanon.flush() == ""


def test_fake_split_across_tokens():
    deanon = _make_deanon(("Jean Eude", "Michel Deus", "PERSON"))

    out1 = deanon.feed("Mic")
    out2 = deanon.feed("hel")
    out3 = deanon.feed(" De")
    out4 = deanon.feed("us")

    combined = out1 + out2 + out3 + out4
    assert combined == "Jean Eude"


def test_fake_prefix_false_alarm():
    deanon = _make_deanon(("Jean Eude", "Michel Deus", "PERSON"))

    out1 = deanon.feed("Mic")
    out2 = deanon.feed("key Mouse")

    combined = out1 + out2 + deanon.flush()
    assert "Mickey Mouse" in combined
    assert "Jean Eude" not in combined


def test_multiple_fakes_in_sequence():
    deanon = _make_deanon(
        ("Jean", "Michel", "PERSON"),
        ("jean@acme.com", "michel@example.net", "EMAIL_ADDRESS"),
    )

    out = deanon.feed("Michel at michel@example.net")
    out += deanon.flush()
    assert "Jean" in out
    assert "jean@acme.com" in out


def test_flush_emits_remaining():
    deanon = _make_deanon(("Jean Eude", "Michel Deus", "PERSON"))

    out1 = deanon.feed("Mic")
    remaining = deanon.flush()

    assert out1 + remaining == "Mic"


def test_interleaved_text_and_fakes():
    deanon = _make_deanon(("Jean Eude", "Michel Deus", "PERSON"))

    tokens = ["Hello ", "Michel", " Deus", ", how are you?"]
    output = ""
    for token in tokens:
        output += deanon.feed(token)
    output += deanon.flush()

    assert output == "Hello Jean Eude, how are you?"


def test_placeholder_in_one_token():
    deanon = _make_deanon(("jean michel", "<PERSON_1>", "PERSON"))

    output = deanon.feed("Bonjour <PERSON_1> !")
    output += deanon.flush()
    assert "jean michel" in output
    assert "<PERSON_1>" not in output


def test_placeholder_split_across_tokens():
    deanon = _make_deanon(("jean michel", "<PERSON_1>", "PERSON"))

    out = ""
    out += deanon.feed("Bonjour <PER")
    out += deanon.feed("SON_1")
    out += deanon.feed("> !")
    out += deanon.flush()
    assert "jean michel" in out
    assert "<PERSON_1>" not in out


def test_multiple_placeholders():
    deanon = _make_deanon(
        ("jean", "<PERSON_1>", "PERSON"),
        ("06123", "<PHONE_NUMBER_1>", "PHONE_NUMBER"),
    )

    out = deanon.feed("<PERSON_1> a le numero <PHONE_NUMBER_1>.")
    out += deanon.flush()
    assert "jean" in out
    assert "06123" in out
    assert "<PERSON_1>" not in out
    assert "<PHONE_NUMBER_1>" not in out


def test_swapped_literal_restores_to_itself_without_chaining():
    mapping = PIIMapping()
    mapping.add("Marie Dupont", "<PERSON_9>", "PERSON")
    mapping.add_literal("<PERSON_9>", "<PERSON_10>")
    d = StreamingDeAnonymizer(mapping)

    out = d.feed("<PERSON_1") + d.feed("0> and <PERSON_9>") + d.flush()

    assert out == "<PERSON_9> and Marie Dupont"


# ---------------------------------------------------------------------------
# JSON source text (streamed tool-call arguments): escaped spellings
# ---------------------------------------------------------------------------

MAIL = "marie.dupont@example.org"


def _json_deanon(*pairs: tuple[str, str, str]) -> StreamingDeAnonymizer:
    mapping = PIIMapping()
    for original, fake, etype in pairs:
        mapping.add(original, fake, etype)
    return StreamingDeAnonymizer(json_escaped_mapping(mapping))


def _every_cut(source: str, pieces: int = 3):
    """Every way to cut `source` into at most `pieces` fragments."""
    for count in range(pieces):
        for cuts in itertools.combinations(range(1, len(source)), count):
            yield [source[a:b] for a, b in zip((0, *cuts), (*cuts, len(source)))]


def _restore(deanon: StreamingDeAnonymizer, fragments: list[str]) -> str:
    return "".join(deanon.feed(fragment) for fragment in fragments) + deanon.flush()


@pytest.mark.parametrize(
    "source",
    [
        # Go's encoder, so Ollama's OpenAI-compatible routes: captured as is.
        '{"to": "\\u003cEMAIL_ADDRESS_1\\u003e"}',
        # The same escapes with upper-case digits.
        '{"to": "\\u003CEMAIL_ADDRESS_1\\u003E"}',
        # JSON lets an encoder escape any character it likes.
        '{"to": "\\u003cEMAIL\\u005fADDRESS\\u005F1>"}',
        '{"to": "<EMAIL_ADDRESS_1>"}',
    ],
)
def test_json_source_restores_a_placeholder_however_it_is_spelled(source):
    assert json.loads(source) == {"to": "<EMAIL_ADDRESS_1>"}
    for fragments in _every_cut(source):
        deanon = _json_deanon((MAIL, "<EMAIL_ADDRESS_1>", "EMAIL_ADDRESS"))
        assert _restore(deanon, fragments) == '{"to": "marie.dupont@example.org"}', fragments


def test_json_source_restores_fakes_an_encoder_escaped():
    # fake_replacement fakes are ordinary values: an encoder that escapes
    # non-ASCII characters, or "/", respells them too.
    pairs = (
        ("Marie Dupont", "Élodie Martin", "PERSON"),
        ("https://real.example/x", "https://fake.example/y", "URL"),
    )
    source = '{"name": "\\u00c9lodie Martin", "url": "https:\\/\\/fake.example\\/y"}'
    for fragments in _every_cut(source, pieces=2):
        out = _restore(_json_deanon(*pairs), fragments)
        assert json.loads(out) == {"name": "Marie Dupont", "url": "https://real.example/x"}


def test_json_source_restored_value_stays_a_valid_string_literal():
    original = '12 "B" Street\\Unit 7\nParis'
    source = '{"to": "\\u003cLOCATION_1\\u003e", "urgent": true}'
    for fragments in _every_cut(source, pieces=2):
        out = _restore(_json_deanon((original, "<LOCATION_1>", "LOCATION")), fragments)
        assert json.loads(out) == {"to": original, "urgent": True}


@pytest.mark.parametrize(
    "source",
    [
        # A literal backslash followed by u003c is text, not the placeholder.
        '{"text": "\\\\u003cEMAIL_ADDRESS_1\\\\u003e"}',
        # Escapes that respell nothing a fake holds keep the provider's spelling.
        '{"text": "a \\u003c b \\u0026 c\\/d \\u00e9"}',
        # What a JSON string cannot do without stays escaped.
        '{"text": "line\\nbreak \\"quoted\\" back\\\\slash \\u0000 \\u001f \\u0022 \\u005c"}',
        '{"text": "\\ud83d\\ude00 \\u003cEMAIL_ADDRESS_2\\u003e"}',
        # Not JSON at all, down to an escape the stream ends in the middle of.
        "not json \\u00zz \\x \\u003",
    ],
)
def test_json_source_relays_what_it_does_not_restore_byte_for_byte(source):
    for fragments in _every_cut(source):
        deanon = _json_deanon((MAIL, "<EMAIL_ADDRESS_1>", "EMAIL_ADDRESS"))
        assert _restore(deanon, fragments) == source, fragments


def test_text_channel_does_not_read_json_escapes():
    # Assistant text is not JSON source: there a backslash-u is six characters.
    deanon = _make_deanon((MAIL, "<EMAIL_ADDRESS_1>", "EMAIL_ADDRESS"))
    text = "write \\u003cEMAIL_ADDRESS_1\\u003e or <EMAIL_ADDRESS_1>"
    assert deanon.feed(text) + deanon.flush() == f"write \\u003cEMAIL_ADDRESS_1\\u003e or {MAIL}"
