"""C guidance detection at the decoded Chat boundary. No model files or service."""

import json

import pytest

from control import c_receiver as rx

CARD = rx.api.visible("joint").decode()
PROGRAM = rx.c.PROGRAM.decode()


@pytest.mark.parametrize("role", ["system", "user", "assistant"])
@pytest.mark.parametrize("text", [PROGRAM, PROGRAM.strip(), CARD, PROGRAM + CARD])
def test_guidance_in_one_visible_message(role: str, text: str) -> None:
    messages = [{"role": role, "content": "before\n" + text + "\nafter"}]
    if CARD in text:
        assert CARD not in rx._raw(messages).decode()
    assert rx._has_guidance(messages, "joint")


def test_real_sdk_projection_is_not_searched_as_json() -> None:
    items = [{"role": "user", "content": "Plan the room."}]
    messages = rx.sdk.initial_messages("Brief: " + CARD, items)
    decoded = json.loads(rx._raw(messages))
    assert rx._has_guidance(decoded, "joint")
    assert not rx._has_guidance(decoded, "access")
    assert rx._raw(decoded) == rx._raw(messages)


@pytest.mark.parametrize("field", ["id", "name", "arguments"])
def test_call_fields_are_not_advice(field: str) -> None:
    call = dict(id="x", type="function", function=dict(name="lookup", arguments="{}"))
    (call if field == "id" else call["function"])[field] = PROGRAM
    messages = [dict(role="assistant", content=None, tool_calls=[call])]
    assert not rx._has_guidance(messages, "joint")


@pytest.mark.parametrize(
    "text",
    [
        json.dumps(CARD)[1:-1],
        CARD[:-1],
        CARD.replace("true", "false"),
        json.dumps(json.loads(CARD)),
        PROGRAM.strip()[:-1],
        rx.api.visible("access").decode(),
        rx.c.CONTROL["joint"].decode(),
    ],
)
def test_no_recursive_decoding_or_semantic_matching(text: str) -> None:
    assert not rx._has_guidance([dict(role="user", content=text)], "joint")


def test_sdk_multimodal_text_only() -> None:
    parts = [
        dict(type="input_image", image_url="image-ref", detail="auto"),
        dict(type="input_text", text=CARD),
    ]
    messages = rx.sdk.initial_messages("Plan.", [dict(role="user", content=parts)])
    assert rx._has_guidance(messages, "joint")
    assert rx._has_guidance([dict(role="user", content=["first", CARD])], "joint")
    parts[1]["text"] = "Plan."
    parts[0]["image_url"] = PROGRAM
    messages = rx.sdk.initial_messages("Plan.", [dict(role="user", content=parts)])
    assert not rx._has_guidance(messages, "joint")


def test_no_concatenation_across_fields_or_messages() -> None:
    a, b = CARD[:40], CARD[40:]
    assert not rx._has_guidance(
        [dict(role="system", content=a), dict(role="user", content=b)], "joint"
    )
    parts = [dict(type="text", text=a), dict(type="text", text=b)]
    assert not rx._has_guidance([dict(role="user", content=parts)], "joint")


def test_exclude_non_content_and_non_text_fields() -> None:
    messages = [
        dict(role="assistant", reasoning_content=PROGRAM, content=None),
        dict(role="tool", tool_call_id=PROGRAM, content='{"result":' + CARD + "}"),
        dict(role="user", metadata=CARD, content={"type": "text", "text": CARD}),
        dict(role="system", content=[dict(type="image_url", text=CARD)]),
        dict(role="assistant", content=[dict(type="text", text={"text": CARD})]),
    ]
    assert not rx._has_guidance(messages, "joint")
    with pytest.raises(ValueError, match="unsafe insertion"):
        rx.c.inject(messages[1]["content"].encode() + rx.MARK, 0, "M", CARD.encode())
