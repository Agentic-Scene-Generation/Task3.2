"""Pinned inference contract. No alias inference, token labels or adapter inheritance."""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path
from typing import Any

from scenesmith.agent_utils.thinking import QWEN4_Q8_ALIAS as ALIAS
from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort

BASE = Path("/mnt/afs/task3_2/L202500276_lwz")
ROOT = BASE / "models/Qwen4-35B-A3B-GGUF-Q8_0"
PROJECT = BASE / "projects/Task3.2-dev_lwz_pre_merge_v2"
SERVER = BASE / "tools/qwen4/b13358-e126b7aa-sm90/llama-server"
RUNTIME_SHA = "d8b1447e426bb67b2399ff9fe03cd138c9abf5b90b5cf9a8a30618528c799f9e"
EFFECTIVE_SHA = "32f281fe8dda4d01939d4e09d77804c507b5217f341525ec1b1e495638e9c64b"
CUDA = Path("/usr/local/cuda/lib64")
SERVER_SHA = "e126b7aa5036b8163ada502c8f9aad150e094d453599cb7288ddf22ea722404b"
TEMPLATE_SHA = "fa5c7fb06ab489f810663114f507c0473460162d89721c3b6b85081a1b65da4f"
BUNDLE_SHA = "efb58a49f05fa841f6455eaf1c5cf56951fe790f5b94a18f8258b3a75ea1452c"
SCHEMA = "scenersi.qwen4.inference.v1"
STAGES = ("floor_plan", "furniture", "wall_mounted", "ceiling_mounted", "manipuland")
TEAM = ("planner", "designer", "critic")
DIRECT = (
    "task_compiler",
    "intent_compiler",
    "global_planner",
    "scene_analyzer",
    "session_summary",
)
ARGS = (
    "--ctx-size",
    "32768",
    "--parallel",
    "1",
    "--n-gpu-layers",
    "auto",
    "--cache-type-k",
    "f16",
    "--cache-type-v",
    "f16",
    "--no-context-shift",
    "--temp",
    "0.7",
    "--top-p",
    "0.8",
    "--top-k",
    "20",
    "--min-p",
    "0.00",
    "--presence-penalty",
    "1.5",
    "--repeat-penalty",
    "1.0",
    "--reasoning",
    "auto",
    "--reasoning-preserve",
    "--jinja",
)


def require(valid: bool, message: str) -> None:
    """Reject incomplete observations, including when Python runs optimized."""
    if not valid:
        raise ValueError(message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def digest(value: Any) -> str:
    return sha(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    )


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def bundle() -> dict:
    """Match the PI canonical ordered inventory, including the projector."""
    # The PI handoff has CRLF. Git stores JSON as LF on both platforms.
    raw = Path(__file__).with_name("q8.json").read_bytes().replace(b"\r\n", b"\n")
    require(
        sha(raw.replace(b"\n", b"\r\n"))
        == "b3c6c005e1ec3b3a7c95c9863746551fbd3acbbc13303eab6fa5f8a84a1ccd7e",
        "Q8 transfer manifest drift",
    )
    spec = json.loads(raw)
    parts = [
        {
            "name": k,
            "size": n,
            "sha256": h,
            "role": "projection" if k.startswith("mmproj-") else "model",
        }
        for k, (n, h) in sorted(spec["files"].items())
    ]
    result = {
        "schema": "scenersi.qwen4.gguf.v1",
        "repo": spec["repo"],
        "revision": spec["revision"],
        "quant": "Q8_0",
        "entry": parts[0]["name"],
        "parts": parts,
    }
    require(digest(result) == BUNDLE_SHA, "Q8 bundle drift")
    return result


def stamp(path: Path) -> tuple:
    require(
        path.is_file() and path.resolve() == path, f"missing or redirected file {path}"
    )
    s = path.stat()
    return s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns


def check_files(root: Path, spec: dict) -> dict:
    """Full publication/startup check with a post-read race check."""
    parts = spec["parts"]
    require(
        root.resolve() == root
        and {p.name for p in root.iterdir()} == {p["name"] for p in parts},
        "missing, redirected or unexpected Q8 parts",
    )
    stamps = {root / p["name"]: stamp(root / p["name"]) for p in parts}
    for part in parts:
        path = root / part["name"]
        require(
            stamps[path][2] == part["size"] and file_sha(path) == part["sha256"],
            f"invalid {part['role']} {path.name}",
        )
    with (root / spec["entry"]).open("rb") as stream:
        require(
            struct.unpack("<4sIQ", stream.read(16)) == (b"GGUF", 3, 0),
            "wrong metadata shard",
        )
    require(
        all(stamp(p) == s for p, s in stamps.items()), "bundle changed during hashing"
    )
    return stamps


def profile() -> dict:
    """Immutable profile shared by the launcher, wire receipts and pairing audit."""
    require(
        file_sha(Path(__file__).with_name("runtime.json")) == RUNTIME_SHA,
        "unreviewed runtime profile",
    )
    return {
        "schema": SCHEMA,
        "engine": "b13358-08c00f2be",
        "effective_template_sha256": EFFECTIVE_SHA,
        "role_kwargs": {
            k: chat_template_kwargs_from_effort(k, ALIAS)["chat_template_kwargs"]
            for k in ("none", "off", "low", "high", "xhigh")
        },
        "alias": ALIAS,
        "model_root": str(ROOT),
        "bundle_sha256": BUNDLE_SHA,
        "template_sha256": TEMPLATE_SHA,
        "architecture": "qwen4exp",
        "quant": "Q8_0",
        "runtime_sha256": file_sha(Path(__file__).with_name("runtime.json")),
        "server_sha256": SERVER_SHA,
        "arguments": list(ARGS),
        "adapter": None,
        "mtp": False,
        "training_eligible": False,
    }


def identity(session: str, plan_sha: str) -> dict:
    require(
        bool(
            re.fullmatch("[0-9a-f]{32}", session)
            and re.fullmatch("[0-9a-f]{64}", plan_sha)
        ),
        "invalid Q8 session or plan",
    )
    return dict(profile(), session=session, plan_sha256=plan_sha)


def verify_pair(left: dict, right: dict, expected: dict) -> None:
    """Only pair public actions from the same frozen observation and session."""
    require(
        expected == identity(expected["session"], expected["plan_sha256"]),
        "untrusted Q8 identity",
    )
    for item in (left, right):
        require(digest(item["identity"]) == digest(expected), "mixed Q8 identity")
        require(
            re.fullmatch("[a-f0-9]{64}", item["observation_sha256"]) is not None,
            "unbound Q8 observation",
        )
    require(
        left["observation_sha256"] == right["observation_sha256"]
        and left["request_id"] != right["request_id"],
        "cross-observation or duplicate pair",
    )


def effort(stage: str, role: str) -> str:
    if role == "calibration":
        require(stage == "calibration", "calibration outside probe")
        return "off"
    require(role in TEAM + DIRECT, "unknown or disabled role")
    if role in ("task_compiler", "intent_compiler"):
        require(
            stage == ("task_compiler" if role == "task_compiler" else "scene"),
            "compiler stage",
        )
    else:
        require(stage in STAGES, "missing role stage")
    if role in ("designer", "critic"):
        return {"floor_plan": "high", "furniture": "low"}.get(stage, "off")
    return "low" if (stage, role) == ("floor_plan", "session_summary") else "off"


def check_request(body: dict, stage: str, role: str) -> None:
    """Validate after SDK serialization so a role override cannot escape the freeze."""
    options = chat_template_kwargs_from_effort(effort(stage, role), ALIAS)
    require(
        body.get("model") == ALIAS and body.get("messages") and not body.get("stream"),
        "wrong model or transport",
    )
    forbidden = {
        "lora",
        "adapter",
        "adapters",
        "lora_adapters",
        "chat_template",
        "enable_thinking",
        "reasoning_effort",
        "preserve_thinking",
        "provider",
        "model_path",
    }
    require(
        not forbidden.intersection(body)
        and digest(body.get("chat_template_kwargs"))
        == digest(options["chat_template_kwargs"]),
        "adapter, fallback or template override",
    )


def check_service(models: dict, props: dict, adapters: list) -> None:
    """Bind the live server's capabilities as well as its advertised alias."""
    require(
        [m["id"] for m in models["data"]] == [ALIAS] and adapters == [],
        "model or adapter mismatch",
    )
    # b13358 lexer removes exactly one final LF. Keep raw GGUF and server pins separate.
    effective = props["chat_template"].encode()
    require(
        sha(effective) == EFFECTIVE_SHA and sha(effective + b"\n") == TEMPLATE_SHA,
        "template mismatch",
    )
    require(
        props["default_generation_settings"]["n_ctx"] == 32768
        and props["total_slots"] == 1
        and props["modalities"]["vision"] is True,
        "context, slot or vision mismatch",
    )
