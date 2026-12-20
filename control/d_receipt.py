"""Exact D ledger primitives from 27/A, with a read-only file view."""
from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any, Protocol


class Frozen(Protocol):
    def get(self, path: str) -> bytes: ...
    def doc(self, path: str) -> dict: ...


APP = "sceneexpert.app_dispatch.v2"
Q8 = "scenersi.qwen4.inference.v1"
MODEL = "SceneRSI-Qwen4-35B-A3B-Q8_0"


ID = r"[a-f0-9]{32}"
OWN = ("assignment_id", "attempt_id", "plan_sha256", "job_uid", "worker_uid")
ROUTE = ("plan_sha256", "arm", "job_uid", "worker_uid")
MAX_BYTES = 64 * 1024**2


class Mismatch(ValueError):
    """A fixed, non-sensitive reason, never a raw exception from private inputs."""


def need(ok: Any, why: str) -> None:
    if not ok:
        raise Mismatch(why)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(value: Any, *, sort: bool = False, ascii_only: bool = False) -> bytes:
    return json.dumps(value, sort_keys=sort, ensure_ascii=ascii_only, allow_nan=False,
                      separators=(",", ":")).encode()


def ordered(value: Any) -> str:
    return sha(encode(value))


def same(left: Any, right: Any, why: str) -> None:
    # Python equality would silently treat True, 1 and 1.0 as equal.
    need(encode(left, sort=True) == encode(right, sort=True), why)


def subset(d: dict, keys: tuple) -> dict:
    return {k: d[k] for k in keys}


def parse(raw: bytes) -> Any:
    def unique(items: list) -> dict:
        result = dict(items)
        need(len(result) == len(items), "duplicate_key")
        return result

    def reject(_: str) -> None:
        raise Mismatch("nonfinite")

    value = json.loads(raw.decode("utf-8"), object_pairs_hook=unique, parse_constant=reject)
    encode(value)
    return value


def nat(v: Any, positive: bool = False) -> int:
    need(type(v) is int and int(positive) <= v < 2**63, "bad_integer")
    return v


def text_id(v: Any) -> str:
    need(isinstance(v, str) and v.strip() == v and 0 < len(v) <= 256, "bad_id")
    return v



def usage(reply: dict) -> int:
    u = reply["usage"]
    p, c, total = (nat(u[k]) for k in ("prompt_tokens", "completion_tokens", "total_tokens"))
    need(p + c == total and total > 0, "usage")
    return c



def exchange(x: Frozen, d: dict, req: bytes, rep: bytes, reply: dict, launch: dict,
             index: int) -> tuple[dict, dict]:
    """Validate the physical triple by its own request ID and independent service order."""
    rid = d["request_id"]
    stem = "q8_private/" + rid + "."
    need(x.get(stem+"request.bin") == req and x.get(stem+"response.bin") == rep, "wire_bytes")
    proof = x.doc(stem+"receipt.json")
    secs = proof["seconds"]
    need(type(secs) in (float, int) and math.isfinite(secs) and secs >= 0, "gateway_time")
    expected = dict(identity=launch["identity"], ordinal=index,
                    service_sha256=sha(x.get("service.json")), **d,
                    response_sha256=sha(rep), served_model=MODEL, observation_sha256=sha(req),
                    response_id=reply["id"], seconds=secs, usage=reply["usage"],
                    timings=reply.get("timings"))
    same(proof, expected, "gateway_receipt")
    row = dict(ordinal=index, request_sha256=sha(req), response_sha256=sha(rep),
               response_id=reply["id"], http_status=200)
    event = dict(**row, request_id=rid, receipt_sha256=sha(x.get(stem+"receipt.json")),
                 completion_tokens=usage(reply))
    return row, event


def application(x: Frozen, rid: str, base: dict, order: dict, pre: dict) -> tuple:
    need(re.fullmatch(ID,rid), "request_id")
    case = pre["case"]
    app = f"application_dispatch/{case}/{rid}."
    wire = f"repair_wire/{case}/{rid}."
    req, rep = (x.get(wire+k+".json") for k in ("request","response"))
    body, reply = parse(req), parse(rep)
    d = x.doc(app+"dispatch.json")
    same(d, dict(**base, request_id=rid, request_sha256=sha(req), http_read_timeout_sec=630,
                 requested_model=MODEL, repair_policy_schema="sceneexpert.furniture_repair_policy.v1",
                 request_body=dict(path=wire+"request.json",sha256=sha(req)),
                 **subset(d, ("designer_context","designer_binding","designer_intent"))), "dispatch")
    need(reply["model"] == MODEL and text_id(reply["id"]), "reply_identity")
    same(x.doc(app+"response.json"), dict(case_id=case, request_id=rid, http_status=200,
         served_model=MODEL, service_response_id=reply["id"], response_sha256=sha(rep),
         response_body=dict(path=wire+"response.json", sha256=sha(rep))), "http")
    choice, = reply["choices"]
    same(order, dict(**subset(d,("decision_id","request_id","stage","role","event","request_sha256")),
         response_sha256=sha(rep),call_ids=[c["id"] for c in choice["message"].get("tool_calls") or []]),
         "application_order")
    return d, req, rep, body, reply
