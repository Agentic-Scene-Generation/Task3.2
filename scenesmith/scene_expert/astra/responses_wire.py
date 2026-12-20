"""Responses-only wire checks shared by both clients. Persist hashes, never bodies."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

BASE = "https://wenzhan.services.ai.azure.com/openai/v1"
MODEL = "gpt-6.3-astra"
INCLUDE = ["reasoning.encrypted_content"]


def require(ok: Any, reason: str) -> None:
    if not ok:
        raise ValueError(reason)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    return sha(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    )


def parse(raw: str | bytes) -> Any:
    """Reject duplicate keys, NaN and exponent overflow, including nested fields."""

    def unique(pairs: list) -> dict:
        require(len(dict(pairs)) == len(pairs), "duplicate key")
        return dict(pairs)

    result = json.loads(raw, object_pairs_hook=unique)
    digest(result)
    return result


def schema_check(schema: dict, path: str = "$", strict: bool = True) -> None:
    """No remote references or lossy schema repair at the provider boundary."""
    from jsonschema import Draft202012Validator

    def walk(node: dict, at: str) -> None:
        require(isinstance(node, dict), at)
        if "$ref" in node:
            require(node["$ref"].startswith("#/") or node["$ref"] == "#", at + ".$ref")
        require(
            not {"$id", "$dynamicRef", "$recursiveRef"} & node.keys(), at + ".external"
        )
        if strict:
            require(
                not set(node).intersection(
                    {
                        "allOf",
                        "oneOf",
                        "not",
                        "if",
                        "then",
                        "else",
                        "patternProperties",
                        "dependentSchemas",
                    }
                ),
                at + ".unsupported",
            )
            if node.get("type") == "object" or "properties" in node:
                require(
                    node.get("additionalProperties") is False,
                    at + ".additionalProperties",
                )
                keys = set(node.get("properties", {}))
                require(
                    set(node.get("required", [])) == keys,
                    at
                    + ".required "
                    + str(sorted(keys - set(node.get("required", [])))),
                )
        for k, v in node.items():
            if k in ("properties", "$defs", "definitions"):
                for name, child in v.items():
                    walk(child, f"{at}.{k}.{name}")
            elif isinstance(v, dict) and k not in ("default", "const", "examples"):
                walk(v, at + "." + k)
            elif isinstance(v, list):
                for i, child in enumerate(v):
                    if isinstance(child, dict):
                        walk(child, f"{at}.{k}[{i}]")

    walk(schema, path)
    Draft202012Validator.check_schema(schema)


def validate_args(arguments: str, schema: dict) -> dict:
    from jsonschema import Draft202012Validator

    schema_check(schema, strict=False)
    params = parse(arguments)
    require(
        isinstance(params, dict) and Draft202012Validator(schema).is_valid(params),
        "invalid tool arguments",
    )
    return params


def tools_by_name(tools: list) -> dict:
    result = {}
    for tool in tools:
        name = tool["name"]
        require(
            tool["type"] == "function" and name and name not in result,
            "unknown or duplicate tool",
        )
        schema_check(tool["parameters"], f"tools.{name}", tool.get("strict") is True)
        result[name] = tool["parameters"]
    return result


def validate_body(body: dict, cap: int) -> None:
    allowed = {
        "model",
        "instructions",
        "input",
        "include",
        "store",
        "parallel_tool_calls",
        "max_output_tokens",
        "reasoning",
        "text",
        "tools",
        "tool_choice",
        "stream",
    }
    require(
        set(body) <= allowed and body.get("stream", False) is False,
        "unexpected wire option",
    )
    require(
        body["model"] == MODEL
        and body["store"] is False
        and body["parallel_tool_calls"] is False
        and body["include"] == INCLUDE
        and body["reasoning"] == {"effort": "medium"},
        "wrong deployment or policy",
    )
    require(
        type(body["max_output_tokens"]) is int and 0 < body["max_output_tokens"] <= cap,
        "output cap",
    )
    tools_by_name(body.get("tools", []))
    fmt = (body.get("text") or {}).get("format", {})
    if fmt.get("type") == "json_schema":
        require(fmt.get("strict") is True, "text.format.strict")
        schema_check(fmt["schema"], "text.format.schema")
    else:
        require(fmt.get("type", "text") in ("text", "json_object"), "text.format")


def decode(
    body: dict, reply: dict, *, capture_group: bool = False
) -> tuple[str, list, tuple[int, int, int]]:
    """Validate every output item before the SDK can dispatch a tool."""
    from jsonschema import Draft202012Validator

    require(
        reply.get("status") == "completed"
        and not reply.get("error")
        and not reply.get("incomplete_details"),
        "incomplete or filtered",
    )
    require(reply.get("id") and reply.get("model"), "missing identity")
    usage = reply.get("usage") or {}
    i, o, c = (
        usage.get("input_tokens"),
        usage.get("output_tokens"),
        (usage.get("input_tokens_details") or {}).get("cached_tokens"),
    )
    require(
        all(type(n) is int and n >= 0 for n in (i, o, c))
        and c <= i
        and usage.get("total_tokens") == i + o,
        "missing or inconsistent usage",
    )
    available = tools_by_name(body.get("tools", []))
    calls = []
    parts = []
    for item in reply["output"]:
        require(
            item.get("status", "completed") in ("completed", None), "incomplete item"
        )
        kind = item["type"]
        if kind == "reasoning":
            require(item.get("encrypted_content"), "missing opaque state")
        elif kind == "message":
            require(item["role"] == "assistant", "unexpected author")
            for part in item["content"]:
                require(part["type"] == "output_text", "refusal or filter")
                parts.append(part["text"])
        elif kind == "function_call":
            require(item.get("call_id") and item["name"] in available, "unknown tool")
            validate_args(item["arguments"], available[item["name"]])
            calls.append(item)
        else:
            raise ValueError("unsupported output item")
    require(
        (capture_group and len({c["call_id"] for c in calls}) == len(calls))
        or len(calls) <= 1,
        "parallel or duplicate calls",
    )
    text = "".join(parts)
    require(calls or text.strip(), "empty response")
    fmt = (body.get("text") or {}).get("format", {})
    if not calls and fmt.get("type") in ("json_schema", "json_object"):
        obj = parse(text)
        require(
            isinstance(obj, dict)
            and Draft202012Validator(fmt.get("schema", {})).is_valid(obj),
            "invalid structured result",
        )
    return text, calls, (i, o, c)


class Ledger:
    """One arm, including child processes. Prices are integer micro-units per token."""

    def __init__(self, path: Path, limits: dict):
        self.prior = []
        self.path = path
        self.limits = limits
        require(
            all(
                type(limits[k]) is int and limits[k] > 0
                for k in (
                    "requests",
                    "input",
                    "output",
                    "cost",
                    "seconds",
                    "per_input",
                    "per_output",
                    "input_price",
                    "output_price",
                )
            ),
            "missing limits",
        )
        require(
            all(
                type(limits[k]) is int and limits[k] >= 0
                for k in ("cached_price", "extras")
            ),
            "missing prices",
        )
        with self.transaction() as db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS events(n INTEGER PRIMARY KEY, kind TEXT, body TEXT)"
            )
            if not self.records(db):
                self.log(db, "open", limits=digest(limits), time=time.time())
            require(self.records(db)[0]["limits"] == digest(limits), "changed budget")

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=10)
        try:
            with db:
                db.execute("BEGIN IMMEDIATE")
                yield db
        finally:
            db.close()

    @staticmethod
    def records(db: sqlite3.Connection) -> list:
        return [
            dict(kind=k, **json.loads(b))
            for k, b in db.execute("SELECT kind,body FROM events ORDER BY n")
        ]

    @staticmethod
    def log(db: sqlite3.Connection, kind: str, **data: Any) -> None:
        db.execute(
            "INSERT INTO events(kind,body) VALUES(?,?)",
            (kind, json.dumps(data, allow_nan=False)),
        )

    def cost(self, i: int, o: int, c: int) -> int:
        p = self.limits
        return (
            (i - c) * p["input_price"]
            + c * p["cached_price"]
            + o * p["output_price"]
            + p["extras"]
        )

    def reserve(self, body: dict, identity: dict, *, check_only: bool = False) -> int:
        p = self.limits
        validate_body(body, p["per_output"])
        with self.transaction() as db:
            rows = self.prior + self.records(db)
            sent = [r for r in rows if r["kind"] == "sent"]
            done = [r for r in rows if r["kind"] == "settled"]
            require(
                len(sent) == len(done) and not any(r["kind"] == "stop" for r in rows),
                "pending_unknown or stopped",
            )
            i, o = p["per_input"], body["max_output_tokens"]
            future = max(self.cost(i, o, 0), self.cost(i, o, i))
            require(
                time.time() - rows[0]["time"] < p["seconds"]
                and len(sent) < p["requests"],
                "time or request budget",
            )
            for field, n in zip(("input", "output", "cost"), (i, o, future)):
                require(n + sum(r[field] for r in done) <= p[field], "budget " + field)
            role = identity["role"]
            require(
                sum(r["role"] == role for r in sent) < p["roles"].get(role, 0),
                "role budget",
            )
            seq = len(sent) + 1
            if check_only:
                return seq
            self.log(
                db,
                "sent",
                seq=seq,
                **identity,
                at=time.time(),
                body_sha=digest(body),
                reserved=future,
                cap=o,
            )
            return seq

    def settle(
        self, seq: int, reply: dict, usage: tuple, server_id: str | None, calls: list
    ) -> None:
        i, o, c = usage
        with self.transaction() as db:
            rows = self.prior + self.records(db)
            sent = next(r for r in rows if r.get("seq") == seq and r["kind"] == "sent")
            require(
                not any(
                    r["kind"] == "settled"
                    and (
                        r["seq"] == seq
                        or r["response"] == reply["id"]
                        or r["model"] != reply["model"]
                    )
                    for r in rows
                ),
                "response or version conflict",
            )
            require(
                not any(
                    set(r.get("calls", [])) & {t["call_id"] for t in calls}
                    for r in rows
                ),
                "duplicate call id",
            )
            self.log(
                db,
                "settled",
                seq=seq,
                response=reply["id"],
                response_sha=digest(reply),
                server=server_id,
                model=reply["model"],
                input=i,
                output=o,
                cached=c,
                cost=self.cost(i, o, c),
                calls=[t["call_id"] for t in calls],
                elapsed=time.time() - sent["at"],
            )
            over = i > self.limits["per_input"] or o > sent["cap"]
            if over:
                self.log(db, "stop", reason="provider usage exceeded reservation")
        require(not over, "usage breach")

    def report(self) -> dict:
        with self.transaction() as db:
            rows = self.records(db)
        done = [r for r in rows if r["kind"] == "settled"]
        sent = [r for r in rows if r["kind"] == "sent"]
        called = [t for r in done for t in r["calls"]]
        sdk = [r["response"] for r in rows if r["kind"] == "sdk"]
        ok = [r["call_id"] for r in rows if r["kind"] == "executed"]
        captured = (
            [c for r in rows if r["kind"] == "selected" for c in r["calls"]]
            if (
                getattr(getattr(self, "plan", None), "mode", None) == "prefix_pair"
                and self.window.arm in ("M", "P")
            )
            else []
        )
        return dict(
            sent=len(sent),
            settled=len(done),
            pending_unknown=len(sent) - len(done),
            sdk=len(sdk),
            requested_tools=len(called),
            tools_by_stage=sorted({(r["stage"], r["role"]) for r in sent}),
            versions=sorted({r["model"] for r in done}),
            exposed_requests=[r["seq"] for r in sent if r.get("slot_sha")],
            delivered_requests=[r["seq"] for r in sent if r.get("delivery_sha")],
            executed_tools=len(ok),
            roles=sorted({r["role"] for r in sent}),
            unvisited=sorted(set(self.limits["roles"]) - {r["role"] for r in sent}),
            clean=bool(sent)
            and len(sent) == len(done)
            and sorted(called) == sorted(ok + captured)
            and sorted(sdk) == sorted(r["response"] for r in done)
            and not any(r["kind"] == "stop" for r in rows),
            **{
                k: sum(r[k] for r in done)
                for k in ("cost", "cached", "input", "output")
            },
        )
