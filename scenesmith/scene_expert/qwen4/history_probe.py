"""Read-only audit of an engineering prefix, separate from the signed calibration."""

from __future__ import annotations

import base64
import json
from pathlib import Path

from .audit import read_ordered
from .contract import ALIAS, check_request, digest, require, sha
from .probe import check_loop

# Independent expectation for the unmodified, read-only calibration agent.
INSTRUCTIONS = (
    "Review the last two observations, top then side. Use the available "
    "read-only verification tool once before deciding on a repair. "
    "After verification, return a concise public repair recommendation."
)


def history_items(raw: bytes, expected_sha256: str) -> list[dict]:
    """Unwrap a pinned public transcript without consulting any private SDK state."""
    require(sha(raw) == expected_sha256, "history seal mismatch")
    (item,) = json.loads(raw)
    require(item["role"] == "user", "unexpected transcript envelope")
    events = json.loads(item["content"].split("\n", 1)[1])
    _messages(events)
    return events


def _messages(events: list[dict]) -> list[dict]:
    """Independently reconstruct the SDK's serial call and return messages."""
    require(
        isinstance(events, list) and len(events) >= 3 and len(events) % 2 == 1,
        "incomplete public history",
    )
    first = events[0]
    require(
        set(first) == {"role", "content"}
        and first["role"] == "user"
        and isinstance(first["content"], str)
        and first["content"].strip(),
        "invalid first observation",
    )
    result = [first]
    seen = set()
    for call, answer in zip(events[1::2], events[2::2], strict=True):
        cid = call["call_id"]
        require(
            set(call) == {"arguments", "call_id", "name", "type", "id"}
            and set(answer) == {"call_id", "output", "type"}
            and call["type"] == "function_call"
            and answer["type"] == "function_call_output"
            and isinstance(cid, str)
            and cid.strip()
            and cid not in seen
            and answer["call_id"] == cid
            and isinstance(call["name"], str)
            and call["name"].strip()
            and isinstance(json.loads(call["arguments"]), dict)
            and isinstance(answer["output"], str)
            and answer["output"].strip(),
            "broken public tool chain",
        )
        seen.add(cid)
        fn = {"name": call["name"], "arguments": call["arguments"]}
        result.extend(
            [
                {
                    "role": "assistant",
                    "tool_calls": [{"type": "function", "id": cid, "function": fn}],
                },
                {"role": "tool", "tool_call_id": cid, "content": answer["output"]},
            ]
        )
    return result


def freeze_prefix(events: list[dict], prompt: str, urls: list[str]) -> dict:
    """Freeze ordered evidence before dispatch. No raw inputs leave the run."""
    _messages(events)
    views = []
    for url in urls:
        require(url.startswith("data:image/png;base64,"), "expected native PNG")
        views.append(sha(base64.b64decode(url.split(",", 1)[1], validate=True)))
    require(
        len(views) == len(set(views)) == 2 and prompt.strip(),
        "missing distinct views or prompt",
    )
    return {
        "schema": "scenersi.q4.history_probe.v1",
        "events_sha256": digest(events),
        "prompt_sha256": sha(prompt.encode()),
        "views": views,
        "steps": [
            {
                "name": c["name"],
                "call_id_sha256": sha(c["call_id"].encode()),
                "arguments_sha256": sha(c["arguments"].encode()),
                "result_sha256": sha(a["output"].encode()),
            }
            for c, a in zip(events[1::2], events[2::2], strict=True)
        ],
    }


def verify_turns(
    exchanges: list,
    events: list[dict],
    prompt: str,
    urls: list[str],
    *,
    prefix_sha256: str,
    trial: dict,
) -> dict:
    """Compare both wire turns to the original inputs, not just to each other."""
    prefix = freeze_prefix(events, prompt, urls)
    require(
        digest(prefix) == prefix_sha256 and trial["views"] == prefix["views"],
        "prefix changed",
    )
    require(len(exchanges) == 2, "missing turn or retry")
    (first, action), (follow, stop) = exchanges
    expected = _messages(events)
    messages = first["messages"]
    require(
        len(messages) == len(expected) + 2
        and messages[0] == {"role": "system", "content": INSTRUCTIONS}
        and messages[1:-1] == expected,
        "history omitted, reordered or modified",
    )
    expected_content = [{"type": "text", "text": prompt}] + [
        {"type": "image_url", "image_url": {"url": url, "detail": "auto"}}
        for url in urls
    ]
    require(
        messages[-1] == {"role": "user", "content": expected_content},
        "changed current observation",
    )
    require(follow["messages"][:-2] == messages, "history changed on feedback")
    (tool,) = first["tools"]
    require(
        tool["type"] == "function" and tool["function"]["name"] == "verify_views",
        "unexpected tool",
    )
    params = tool["function"]["parameters"]
    require(
        params["type"] == "object"
        and set(params["required"]) == set(params["properties"]) == {"top", "side"}
        and all(v["type"] == "integer" for v in params["properties"].values())
        and params.get("additionalProperties") is False,
        "invalid view tool schema",
    )
    for request, response in exchanges:
        check_request(request, "calibration", "calibration")
        require(
            response["model"] == ALIAS
            and len(response["choices"]) == 1
            and response["choices"][0]["message"]["role"] == "assistant",
            "wrong actor",
        )
    (call,) = action["choices"][0]["message"]["tool_calls"]
    require(
        call["type"] == "function"
        and isinstance(call["id"], str)
        and call["id"].strip()
        and call["id"] not in {e["call_id"] for e in events[1::2]}
        and digest(json.loads(call["function"]["arguments"]))
        == digest({"top": 0, "side": 1}),
        "reused call or incorrect arguments",
    )
    receipt = json.dumps(
        {"top": prefix["views"][0], "side": prefix["views"][1], "status": "verified"}
    )
    final = stop["choices"][0]["message"]["content"]
    require(
        trial["executed"] == 1
        and trial["terminal"] is True
        and trial["retries"] == 0
        and isinstance(final, str)
        and final.strip()
        and sha(final.encode()) == trial["answer_sha256"],
        "invalid execution or terminal artifact",
    )
    require(follow["messages"][-2]["tool_calls"] == [call], "action echo changed")
    check_loop(exchanges, urls, receipt, final)
    return {
        "prefix_sha256": prefix_sha256,
        "turns": [
            {
                "messages": len(req["messages"]),
                "input_sha256": digest(req),
                "output_sha256": digest(resp),
            }
            for req, resp in exchanges
        ],
        "call_sha256": digest(call),
        "receipt_sha256": sha(receipt.encode()),
        "answer_sha256": trial["answer_sha256"],
    }


def read_probe(
    root: Path,
    inventory: dict,
    session: dict,
    trial: dict,
    events: list[dict],
    prompt: str,
    urls: list[str],
    prefix_sha256: str,
) -> dict:
    """Read a reconciled, offline-only gateway journal in recorded dispatch order."""
    require(
        type(trial["trial"]) is int
        and trial["trial"] == 0
        and session["plan_sha256"] == prefix_sha256
        and digest(json.loads((root / "prefix.json").read_bytes())) == prefix_sha256,
        "unbound offline prefix",
    )
    rows = inventory["index"]
    raw = (root / "worker_inventory.json").read_bytes()
    require(digest(json.loads(raw)) == digest(inventory), "inventory drift")
    require(
        json.loads((root / f"trial_{trial['trial']}.json").read_bytes()) == trial,
        "trial drift",
    )
    read_ordered(
        root,
        "calibration",
        session,
        inventory_sha256=sha(raw),
        ledger=rows,
        offline=True,
    )
    require(
        inventory["identity"] == session
        and inventory["case_id"] == "calibration"
        and inventory["offline"] is True
        and inventory["service_sha256"] is None
        and inventory["requests"] == len(rows) == 2
        and inventory["decisions"] == 1
        and len({row["request_id"] for row in rows}) == 2
        and len({row["response_id"] for row in rows}) == 2,
        "unbound offline inventory",
    )
    exchanges = []
    for i, row in enumerate(rows):
        require(
            row["ordinal"] == i
            and row["decision_id"] == trial["decision"]
            and row["served_model"] == ALIAS
            and row["role"] == row["stage"] == "calibration"
            and row["event"] == f"trial_{trial['trial']}"
            and row["http_status"] == 200,
            "misattributed turn",
        )
        pair = []
        for part in ("request", "response"):
            path = root / "q8_private" / (row["request_id"] + "." + part + ".bin")
            require(
                path.resolve() == path and path.parent == root / "q8_private",
                "redirected evidence",
            )
            raw = path.read_bytes()
            require(sha(raw) == row[part + "_sha256"], "changed journal bytes")
            pair.append(json.loads(raw))
        require(
            pair[1]["id"] == row["response_id"]
            and [
                c["id"]
                for c in pair[1]["choices"][0]["message"].get("tool_calls") or []
            ]
            == row["call_ids"],
            "response identity or call order mismatch",
        )
        exchanges.append(pair)
    result = verify_turns(
        exchanges, events, prompt, urls, prefix_sha256=prefix_sha256, trial=trial
    )
    return dict(
        result,
        offline=True,
        service_accepted=False,
        training_authorized=False,
        wire=[
            {k: row[k] for k in ("ordinal", "request_sha256", "response_sha256")}
            for row in rows
        ],
    )
