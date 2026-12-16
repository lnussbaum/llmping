"""Fingerprint field picking: what counts as a fingerprint and what doesn't."""

from __future__ import annotations

from llmping.fingerprint import (
    RESPONSE_FIELDS,
    RESPONSE_HEADERS,
    capture,
    distinct,
    format_fields,
    keep_first,
)

HEADER = "llm_provider-x-litellm-model-api-base"


def test_the_hardcoded_field_set():
    # The set is hardcoded for now; these are the two fields it names.
    assert RESPONSE_FIELDS == ("system_fingerprint",)
    assert RESPONSE_HEADERS == (HEADER,)


def test_capture_reads_member_and_header():
    body = {"system_fingerprint": "fp_abc", "model": "m", "choices": []}
    assert capture({HEADER: "http://upstream.invalid/v1"}, body) == {
        "system_fingerprint": "fp_abc",
        HEADER: "http://upstream.invalid/v1",
    }


def test_capture_matches_header_name_case_insensitively():
    # HTTP/1.1 servers may spell headers in any case; the key is lowercase.
    assert capture({"LLM_PROVIDER-X-Litellm-Model-API-Base": "x"}, None) == {HEADER: "x"}
    assert capture({HEADER.upper(): "x"}, None) == {HEADER: "x"}


def test_capture_leaves_out_absent_null_and_empty():
    # An absent fingerprint is no fingerprint: null must not pass for a
    # backend, and an empty string is not one either.
    assert capture(None, None) == {}
    assert capture({}, {}) == {}
    assert capture({}, {"system_fingerprint": None}) == {}
    assert capture({}, {"system_fingerprint": ""}) == {}
    assert capture({HEADER: ""}, {}) == {}
    assert capture({HEADER: None}, {}) == {}  # type: ignore[dict-item]
    # ...but a falsey value that IS a value is kept, as sent
    assert capture({}, {"system_fingerprint": 0}) == {"system_fingerprint": 0}
    assert capture({}, {"system_fingerprint": False}) == {"system_fingerprint": False}


def test_capture_ignores_unrelated_members_and_nested_ones():
    # Only top-level members of the response object count.
    body = {"choices": [{"system_fingerprint": "nested"}], "usage": {}}
    assert capture({}, body) == {}


def test_capture_tolerates_a_body_that_is_not_an_object():
    assert capture({}, "oops") == {}
    assert capture({}, ["not", "an", "object"]) == {}
    assert capture({}, 7) == {}


def test_capture_keeps_non_string_values_as_sent():
    assert capture({}, {"system_fingerprint": 12}) == {"system_fingerprint": 12}
    assert capture({}, {"system_fingerprint": ["a", 1]}) == {"system_fingerprint": ["a", 1]}


def test_distinct_drops_repeats_keeping_first_seen_order():
    # A round keeps one fingerprint per turn; showing it means one per
    # backend, however many turns answered, and whatever order the fields
    # come in.
    a = {"system_fingerprint": "fp_a", HEADER: "http://a.invalid/v1"}
    b = {"system_fingerprint": "fp_b", HEADER: "http://b.invalid/v1"}
    a_other_order = dict(reversed(list(a.items())))
    assert distinct([a, b, a_other_order, a]) == [a, b]
    assert distinct([]) == []


def test_format_fields_spell_strings_bare_and_the_rest_as_json():
    # One spelling for the live line and the summary: strings as sent, any
    # other JSON value as JSON.
    fields = {"a": "fp_x", "b": 1, "c": ["q"], "d": True, "e": {"k": None}}
    assert format_fields(fields) == 'a=fp_x b=1 c=["q"] d=true e={"k": null}'
    assert format_fields({}) == ""


def test_keep_first_takes_the_first_value_seen():
    # A stream spreads one reply over several events; the pieces are merged
    # into one fingerprint, and the first value seen for a field wins.
    target: dict[str, object] = {}
    keep_first(target, capture(None, {"system_fingerprint": None}))  # a null piece adds nothing
    keep_first(target, capture(None, {"system_fingerprint": "fp_first"}))
    keep_first(target, capture(None, {"system_fingerprint": "fp_later"}))
    keep_first(target, capture({HEADER: "x"}, None))
    assert target == {"system_fingerprint": "fp_first", HEADER: "x"}
