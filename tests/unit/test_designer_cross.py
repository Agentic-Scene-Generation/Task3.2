"""Joint CPU differential replay. The controls never become supervision records."""

import os
import json
import hashlib
from collections import Counter
from copy import deepcopy
from pathlib import Path

import pytest

from scenesmith.scene_expert.qwen4.contract import ALIAS, BUNDLE_SHA, ROOT
from scenesmith.scene_expert.qwen4.designer_feedback import (
    FeedbackError,
    read_intent,
    verify_exchange,
)
from scenesmith.scene_expert.qwen4.designer_intent import (
    IntentError,
    freeze_turn,
)
from scenesmith.scene_expert.qwen4.encoding import TwoViewEncoder
from tests.unit.test_q4_encoding import _images, _measure, _row

pytestmark = pytest.mark.skipif(
    not os.environ.get("A_WORKER"), reason="sealed Worker CPU reference required"
)

PINS = {
    "native": "907c7682ab074a962ee0b7115d9d6dbbd7c039aa0781494ec7d49764524fbbd6",
    "sdk": "fad68e244696232a11b1aee0a2dd5c898349e754eb8b034e0d62aa254652bf4a",
    "intents": "84784ac2907a99daa38e8b34f04f49cbdbb2710cb9ba1285b0ac9d0fc79538c7",
    "lock": "196295774349b6e2b0af3fe70d57ec944b1eef3e622f7e571111c14a2d86e9c6",
}


def _pinned(path, expected):
    raw = path.read_bytes()
    assert hashlib.sha256(raw).hexdigest() == expected
    return raw


def _outcome(intents, wire, replies):
    try:
        receipts = verify_exchange(
            intents, wire, replies, [{"audit_move": "synthetic result"}, {}]
        )
    except (FeedbackError, IntentError) as error:
        return dict(status=error.category, position=error.position)
    return dict(status="pass", receipts=receipts)


def test_joint_designer():
    root = Path(os.environ["A_WORKER"])
    base = Path(os.environ["A_PI_ROOT"]) / "src/tmp"
    refs = {k: json.loads(_pinned(root / (k + ".json"), v)) for k, v in PINS.items()}
    native = refs["native"]
    cases = native["cases"]
    sdk = refs["sdk"]
    assert not sdk["model_started"] and refs["lock"]["pixel_tolerance"] == 0
    encoder = TwoViewEncoder(
        Path(os.environ["Q4_PROCESSOR_ROOT"]) / "q4_processor/tokenizer-compat",
        ROOT,
        BUNDLE_SHA,
    )
    for field in (
        "processor_sha256",
        "processor_template_sha256",
        "gguf_bundle_sha256",
        "processor_revision",
    ):
        assert encoder.binding[field] == native["mapping"][field]
    public = json.loads(
        _pinned(
            base / "pi_public_3MusVZ1C/result.json",
            "8b8c780577aeca78b5a749b50e828cb87a871c90281da954043a8b61e9ecee21",
        )
    )
    pi = json.loads(
        _pinned(
            base / "pi_cross_BTUN1MvN/result.json",
            "dda3633a40d52c74f0d2d4504349458bd6e7180c268baf67fad5466ce414cc09",
        )
    )
    params = pi["params"]
    assert (
        params
        == native["settings"]
        == dict(reasoning_effort="low", preserve_thinking=True)
    )
    tools = [public["move_schema"]]
    args = public["ordered_move_args"]
    msgs = _row(0)["prompt"]
    fn = dict(name="move_furniture_tool", arguments=json.dumps(args))
    reply = dict(
        role="assistant",
        content=None,
        tool_calls=[dict(type="function", id="audit_move", function=fn)],
        reasoning_content="AUDIT",
    )
    answer = dict(role="assistant", content="Done.", reasoning_content="CHECK")
    follow = msgs + [
        reply,
        dict(role="tool", content="synthetic result", tool_call_id="audit_move"),
    ]
    dynamic = [
        dict(
            type="function",
            function=dict(
                name="inspect_only",
                description="Read only.",
                parameters={
                    "type": "object",
                    "properties": {},
                    "required": [],
                    "additionalProperties": False,
                },
                strict=True,
            ),
        )
    ]
    first = freeze_turn(msgs, tools)
    second = freeze_turn(follow, tools)
    alternate = freeze_turn(follow, dynamic)
    evidence = {}

    def wire(m, t):
        return json.dumps(
            dict(messages=m, model=ALIAS, tools=t, chat_template_kwargs=params)
        ).encode()

    def compare(name, m, a, t, outcome):
        # Encoding a quarantined control is diagnostic only. Never return label tensors.
        ref = cases[name]
        if name in pi["cases"]:
            assert all(
                ref[k] == pi["cases"][name][k]
                for k in ("prefix", "complete", "labels", "grid", "n", "total")
            )
        images = _images(m)
        assert [im["sha256"] for im in images] == ref["images"]
        record = {
            k: ref[k]
            for k in (
                "prefix",
                "complete",
                "labels",
                "grid",
                "n",
                "total",
                "pixels",
                "supervised",
                "end",
                "images",
            )
        }
        record.update(outcome, exact=False)
        evidence[name] = record
        row = dict(
            prompt=m, assistant=a, tools=t, chat_template_kwargs=params, images=images
        )
        if outcome["status"] == "encoding":
            with pytest.raises(ValueError):
                _measure(encoder, row)
            assert not ref["exact"]
            return
        z = _measure(encoder, row)
        assert ref["exact"]
        for key, field in dict(
            prefix="prefix_ids",
            complete="ids",
            labels="labels",
            grid="grid",
            n="prefix",
            total="tokens",
            pixels="pixels",
            end="answer_end",
            supervised="supervision",
        ).items():
            assert z[field] == ref[key], (name, key)
        record.update(exact=True, pads=z["pads"], ranges=z["ranges"])

    compare("move", msgs, reply, tools, dict(status="control"))
    compare(
        "plain",
        msgs,
        {k: v for k, v in reply.items() if k != "reasoning_content"},
        tools,
        dict(status="control"),
    )
    compare(
        "strip",
        msgs,
        dict(reply, reasoning_content="\nAUDIT\n"),
        tools,
        dict(status="encoding"),
    )
    compare(
        "index",
        msgs,
        dict(reply, tool_calls=[dict(reply["tool_calls"][0], index=0)]),
        tools,
        dict(status="encoding"),
    )
    compare(
        "two_visits",
        msgs + [dict(role="assistant", content="OK"), deepcopy(msgs[-1])],
        reply,
        tools,
        dict(status="encoding"),
    )
    controls = dict(
        follow_clean="pass",
        follow_reason_changed="echo",
        follow_reason_dropped="echo",
        follow_schema="schema",
        follow_args="echo",
        dynamic="pass",
        missing_result="result",
        swap="history",
    )
    for name, want in controls.items():
        m, t = deepcopy(follow), deepcopy(tools)
        if name == "follow_reason_changed":
            m[-2]["reasoning_content"] = "CHANGED"
        elif name == "follow_reason_dropped":
            del m[-2]["reasoning_content"]
        elif name == "follow_schema":
            par = t[0]["function"]["parameters"]
            par["properties"] = dict(reversed(par["properties"].items()))
        elif name == "follow_args":
            m[-2]["tool_calls"][0]["function"]["arguments"] = json.dumps(
                dict(args, y=2)
            )
        elif name == "dynamic":
            t = deepcopy(dynamic)
        elif name == "missing_result":
            m.pop()
        elif name == "swap":
            m[8]["content"][1:] = m[8]["content"][1:][::-1]
        check = _outcome(
            [first, alternate if name == "dynamic" else second],
            [wire(msgs, tools), wire(m, t)],
            [reply, answer],
        )
        assert check["status"] == want, name
        compare(name, m, answer, t, check)
    # Bind independent SDK pre-dispatch receipts, not a projection reconstructed from requests.
    intents = list(map(read_intent, refs["intents"]))
    for mode, want in (("agents", "echo"), ("chat", "pass")):
        requests, replies = [], []
        for i, rec in enumerate(sdk["routes"][mode]):
            p = root / "private" / f"{mode}{i}"
            requests.append(_pinned(p.with_suffix(".request.bin"), rec["raw"]))
            replies.append(
                json.loads(_pinned(p.with_suffix(".response.bin"), rec["response"]))[
                    "choices"
                ][0]["message"]
            )
        assert len(requests) == len(replies) == 2
        result = _outcome(intents, requests, replies)
        assert result["status"] == want
        for i, request in enumerate(requests):
            body = json.loads(request)
            compare(
                mode + str(i),
                body["messages"],
                replies[i],
                body["tools"],
                dict(status="control") if i == 0 else result,
            )
    assert set(evidence) == set(cases)
    assert evidence["swap"]["prefix"] == evidence["follow_clean"]["prefix"]
    assert evidence["swap"]["pixels"] == evidence["follow_clean"]["pixels"][::-1]
    assert evidence["agents1"]["prefix"] == evidence["follow_reason_dropped"]["prefix"]
    assert evidence["chat1"]["prefix"] == evidence["follow_clean"]["prefix"]
    if folder := os.environ.get("SCENERSI_Q4_TEST_EVIDENCE"):
        report = dict(
            pins=PINS,
            versions=sdk["versions"],
            counts=Counter(z["status"] for z in evidence.values()),
            cases=evidence,
            tolerance=0,
            supervised_records=0,
            live_calls=0,
        )
        (Path(folder) / "cross.json").write_text(
            json.dumps(report, indent=2), encoding="utf8"
        )
