"""SR-20261217-F1. Only invented, in-memory observations and temporary stores."""

from __future__ import annotations

import hashlib
import json

import pytest
from pydantic import ValidationError

from scenesmith.scene_expert.memory.experience_v2 import (
    VERSION,
    WitnessPlan,
    compare,
    parse_visible,
    visible,
)


def h(value: bytes | str) -> str:
    return hashlib.sha256(
        value.encode() if isinstance(value, str) else value
    ).hexdigest()


@pytest.mark.parametrize(
    "kind, expected",
    [
        ("joint", "451627dc35dcb95f503b4634f5bbcb0bba474e94f542d71147c4aff6105e78e4"),
        ("access", "423ea75aaf2131f3fdf73512678a52d79bd59e42697afe8aa0b197a042da6948"),
    ],
)
def test_public_bytes(kind: str, expected: str) -> None:
    data = visible(kind)
    assert type(data) is bytes and h(data) == expected and parse_visible(data) == kind
    for bad in (
        data + b"\n",
        b"\xef\xbb\xbf" + data,
        b'{"reobserve":true,' + data[1:],
        data.replace(b"true", b"NaN"),
        json.dumps(json.loads(data), sort_keys=True, separators=(",", ":")).encode(),
    ):
        with pytest.raises(ValueError):
            parse_visible(bad)


def test_public_sets() -> None:
    a = frozenset({"a"})
    ab = a | {"b"}
    assert compare(a, a) == "equal"
    assert compare(ab, a) == "superset"
    assert compare(a, ab) == "subset"
    assert compare(ab, frozenset({"a", "c", "d"})) == "incomparable"
    assert compare(a, frozenset()) == "superset"
    for missing in (None, {"a"}, frozenset({1}), frozenset({""})):
        with pytest.raises(ValueError):
            compare(a, missing)
    with pytest.raises(ValueError):
        visible("Z")


def test_public_witnesses() -> None:
    ids = [h(str(x)) for x in range(6)]
    fields = {
        "generator_sha": h("generator"),
        "tolerance_sha": h("metric"),
        "obligation_sha": h("next"),
    }
    plan = WitnessPlan.from_verified(ids + ids[:2], **fields)
    assert plan.generated == 8 and plan.unique == 6 and plan.truncated == 2
    assert plan.members == tuple(sorted(ids)[:4])
    assert plan == WitnessPlan.from_verified(list(reversed(ids + ids[:2])), **fields)
    assert WitnessPlan.from_verified([], **fields).members == ()
    for bad in (
        {"authorized": True},
        {"generated": "8"},
        {"unique": 3},
        {"members": tuple(ids[:2])},
    ):
        with pytest.raises(ValidationError):
            WitnessPlan.model_validate({**plan.model_dump(), **bad})


def test_public_version_and_record_strictness() -> None:
    assert VERSION == "scenersi.f1.v2"
    plan = WitnessPlan.from_verified(
        [h("a")], generator_sha=h("g"), tolerance_sha=h("t"), obligation_sha=h("o")
    )
    raw = plan.encode()
    assert WitnessPlan.decode(raw) == plan
    for bad in (
        raw + b"\n",
        b'{"unique":1,' + raw[1:],
        raw.replace(b'"generated":1', b'"generated":true'),
        raw.replace(b'"generated":1', b'"generated":NaN'),
        json.dumps(
            dict(reversed(list(json.loads(raw).items()))), separators=(",", ":")
        ).encode(),
    ):
        with pytest.raises(ValueError):
            WitnessPlan.decode(bad)
    with pytest.raises(ValidationError):
        WitnessPlan.from_verified(
            [h("a")] * 5 + ["wrong"],
            generator_sha=h("g"),
            tolerance_sha=h("t"),
            obligation_sha=h("o"),
        )
