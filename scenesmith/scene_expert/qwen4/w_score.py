"""One approved Q8 P/M observability probe. Never trains or installs a head."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import time
from uuid import uuid4

from . import contract as q
from .score_adapter import D, PERMUTATION, TOKENIZER, permutation

NAMES = {"llama_decode", "llama_sampler_apply", "llama_get_logits_ith"}
SCOPE = "q8_designer_score_diagnostic_v1"


def capability(processor: Path) -> dict:
    """Offline header, binary and tokenizer inspection. Never start the executable."""
    from tokenizers import Tokenizer

    q.require(
        q.file_sha(q.SERVER) == q.SERVER_SHA
        and q.file_sha(processor / "tokenizer.json") == TOKENIZER
        and q.file_sha(processor / "chat_template.jinja") == q.TEMPLATE_SHA,
        "runtime drift",
    )
    tokenizer = Tokenizer.from_file(str(processor / "tokenizer.json"))
    ids = []
    for name in ("move", "remove"):
        text = f"<tool_call>\n<function={name}_furniture_tool>\n"
        ids.append(tokenizer.encode(text, add_special_tokens=False).ids)
    q.require(
        ids == [[248058, 198, 27, 1628, 28, t, 736, 23802, 22076, 29, 198] for t in D],
        "tool tokens changed",
    )
    parts = []
    for item in q.bundle()["parts"]:
        path = q.ROOT / item["name"]
        q.require(q.stamp(path)[2] == item["size"], "file length")
        with path.open("rb") as f:
            magic, version, tensors = struct.unpack("<4sIQ", f.read(16))
        q.require((magic, version) == (b"GGUF", 3), "header")
        parts.append(tensors)
    q.require(parts == [0, 118, 764, 334], "tensor counts")

    def symbols(*flags: str) -> list[str]:
        output = subprocess.check_output(
            ["nm", *flags, "--defined-only", str(q.SERVER.parent/"libllama.so")], text=True
        )
        return sorted(
            {line.split()[-1] for line in output.splitlines() if line.strip()} & NAMES
        )

    adjacent = [
        f.relative_to(q.SERVER.parent).as_posix()
        for pat in ("*.h", "*/*.h", "libllama.so*", "*/libllama.so*")
        for f in q.SERVER.parent.glob(pat)
    ]
    return dict(
        profile=q.profile(),
        tensors=parts,
        weights_check="size_and_header_only",
        symbol_source="libllama.so",
        static=symbols(),
        dynamic=symbols("-D"),
        adjacent=sorted(adjacent),
        tokenizer=TOKENIZER,
        choice_ids=ids,
        permutation=q.sha(permutation().tobytes()),
        native_interface_verified=False,
        http_scores_verified=False,
        bias_verified=False,
        calibration_370="not_checked_here",
        training_authorized=False,
    )


def admit(plan: dict, approval: dict, allocation: dict, env: dict, now: int) -> None:
    """Require external pins, platform identity, dedicated scope and separate calibration."""
    run = env["RUN_ID"]
    q.require(
        re.fullmatch(r"[a-zA-Z0-9_-]{1,72}", run)
        and env["KIND"] == "w_score"
        and plan["kind"] == "w_score"
        and plan["run_id"] == run
        and plan["applicant"] == "Worker"
        and plan["purpose"] == SCOPE
        and plan["source_sha256"] == env["PI_SOURCE_SHA"]
        and plan["entry_sha256"] == env["PI_ENTRY_SHA"]
        and plan["projection"] == PERMUTATION
        and plan["bias_ids"] == list(D)
        and plan["profile"] == q.profile(),
        "unregistered score plan",
    )
    q.require(
        approval["approved"] is True
        and approval["reviewer"] == "PI"
        and approval["purpose"] == SCOPE
        and approval["training"] is False
        and approval["plan_sha256"] == env["PI_PLAN_SHA"]
        and approval["allocation_sha256"] == env["PI_ALLOCATION_SHA"]
        and approval["passed_370"] is True
        and approval["passed_history"] is True
        and all(type(approval[k]) is int for k in ("start", "expires"))
        and approval["start"] <= now < approval["expires"],
        "approval or calibration",
    )
    q.require(
        all(
            allocation[k] == env[key]
            and re.fullmatch(r"[a-zA-Z0-9_-]{1,128}", env[key])
            for k, key in (
                ("job_uid", "JOB_UID"),
                ("worker_uid", "WORKER_UID"),
                ("run_id", "RUN_ID"),
            )
        )
        and allocation["plan_sha256"] == env["PI_PLAN_SHA"]
        and all(
            type(allocation[k]) is int and allocation[k] == v
            for k, v in dict(
                gpu_count=1, restarts=0, replicas=1, hard_limit_sec=3600
            ).items()
        ),
        "resource or worker mismatch",
    )


def requests_for(plan: dict) -> list[dict]:
    """Only the preapproved card slot changes. No token forcing or tool execution."""
    from .launch import TREE, calibration_inputs
    from ..astra.responses_wire import parse

    p = plan["prestate"]
    q.require(
        int(p["case_id"]) not in (461, 467, 468) and p["split"] == "development",
        "protected case",
    )
    urls, history, prompt = calibration_inputs(p)
    raw = (TREE / "control" / "designer.json").read_bytes()
    q.require(q.sha(raw) == plan["designer_sha256"], "designer material changed")
    ctx = parse(raw)
    q.require(
        ctx["card"].strip()
        and ctx["system"].strip()
        and ctx["tools"]
        and ctx["stage"] == "furniture"
        and ctx["role"] == "designer"
        and ctx["raw_row_sha256"] == p["raw_row_sha256"]
        and type(ctx["seed"]) is int
        and type(ctx["max_tokens"]) is int
        and 0 < ctx["max_tokens"] <= 32768,
        "missing or invalid prestate",
    )
    result = []
    for card in ("", ctx["card"]):
        messages = [
            dict(role="system", content=ctx["system"]),
            *history,
            dict(
                role="user",
                content=[
                    dict(type="text", text=prompt + card),
                    *(
                        dict(type="image_url", image_url=dict(url=u, detail="auto"))
                        for u in urls
                    ),
                ],
            ),
        ]
        body = dict(
            model=q.ALIAS,
            messages=messages,
            tools=ctx["tools"],
            tool_choice="auto",
            seed=ctx["seed"],
            max_tokens=ctx["max_tokens"],
            stream=False,
            logprobs=True,
            top_logprobs=20,
            **q.chat_template_kwargs_from_effort(
                q.effort("furniture", "designer"), q.ALIAS
            ),
        )
        q.check_request(body, "furniture", "designer")
        result.append(body)
    return result


def observe(raw: bytes) -> dict:
    """Report field presence only. Never tokenize cleaned response text to infer scores."""
    from ..astra.responses_wire import parse

    data = parse(raw)
    q.require(
        data["model"] == q.ALIAS and data["id"] and len(data["choices"]) == 1,
        "response identity",
    )
    choice = data["choices"][0]
    msg = choice["message"]
    calls = msg.get("tool_calls") or []
    q.require(
        choice["finish_reason"] == ("tool_calls" if calls else "stop")
        and (calls or (msg.get("content") or "").strip()),
        "nonterminal or empty response",
    )
    rows = (choice.get("logprobs") or {}).get("content") or []
    actions = [
        (c["function"]["name"], parse(c["function"]["arguments"])) for c in calls
    ]
    return dict(
        response=q.sha(raw),
        action=q.digest(actions) if actions else None,
        calls=len(actions),
        positions=len(rows),
        raw_ids=sum(type(r.get("token_id")) is int for r in rows),
        candidates=sum(bool(r.get("top_logprobs")) for r in rows),
        reasoning_field=bool(msg.get("reasoning_content")),
        tool_token_alignment=None,
        score_domain=None,
        native_effect=None,
    )


def run() -> None:
    """ACP-only entry. A consumed output directory is never resumed."""
    from ..astra.responses_wire import parse
    from .launch import FREE, PORT, TREE, source
    from .service import owned_service, record, validate_receipt

    os.umask(0o077)
    env = os.environ
    q.require(
        Path.cwd() == TREE == Path(env["RELEASE_TREE"]).resolve()
        and not env.get("SCENERSI_B_ASTRA_KEY"),
        "invalid release or credentials",
    )
    control = TREE / "control"
    docs = []
    for name in ("PLAN", "APPROVAL", "ALLOCATION"):
        raw = (control / (name + ".json")).read_bytes()
        q.require(q.sha(raw) == env["PI_" + name + "_SHA"], "external control digest")
        docs.append(parse(raw))
    plan, approval, allocation = docs
    admit(*docs, env, int(time.time()))
    q.require(
        q.file_sha(control / "entry.sh") == env["PI_ENTRY_SHA"]
        and q.file_sha(control / "source.sha256") == env["PI_SOURCE_SHA"]
        and q.digest(source()) == plan["runtime_sha256"]
        and shutil.disk_usage(TREE).free >= FREE,
        "release drift or disk reserve",
    )
    root = TREE / "outputs" / "scenersi" / env["RUN_ID"]
    q.require(root.resolve() == root, "output redirect")
    root.mkdir(parents=True, exist_ok=False)
    public, private = root / "review", root / "private"
    public.mkdir()
    private.mkdir()
    trace = []
    fault = None
    session = q.identity(uuid4().hex, env["PI_PLAN_SHA"])
    try:
        requests = requests_for(plan)
        admit(*docs, env, int(time.time()))
        with owned_service(private, PORT, session) as (client, verify):
            for arm, body in zip(("P", "M"), requests, strict=True):
                admit(*docs, env, int(time.time()))
                pin = verify()
                request = json.dumps(body, allow_nan=False, ensure_ascii=False).encode()
                event = dict(arm=arm, request=q.sha(request), status="pending")
                trace.append(event)
                record(private / (arm + ".intent.json"), event)
                reply = client.post(
                    "/v1/chat/completions",
                    content=request,
                    headers={"Content-Type": "application/json"},
                )
                q.require(
                    reply.status_code == 200 and verify() == pin,
                    "HTTP or runtime drift",
                )
                with (private / (arm + ".bin")).open("xb") as f:
                    f.write(reply.content)
                event.update(status="observed", **observe(reply.content))
                record(private / (arm + ".receipt.json"), event)
        validate_receipt(parse((private / "service.json").read_bytes()), session, PORT)
        admit(*docs, env, int(time.time()))
        q.require(q.digest(source()) == plan["runtime_sha256"], "runtime changed")
    except BaseException as exc:
        fault = type(exc).__name__
        raise
    finally:
        record(public / "trace.json", dict(events=trace))
        record(
            public / "config.json",
            dict(
                run_id=env["RUN_ID"],
                kind="w_score",
                plan=env["PI_PLAN_SHA"],
                source=env["PI_SOURCE_SHA"],
                profile=q.profile(),
            ),
        )
        record(
            public / "summary.json",
            dict(
                fault=fault,
                training=False,
                native_hook=False,
                status="failed" if fault else "observability_only",
            ),
        )
        record(
            public / "audit.json",
            dict(
                kl_eligible=False,
                reason="unverified_score_domain",
                omitted=[
                    "private responses",
                    "model",
                    "server log",
                    "prompts",
                    "media",
                ],
            ),
        )
        record(
            public / "metrics.json",
            dict(
                attempts=len(trace),
                action_changed=(
                    trace[0]["action"] != trace[1]["action"]
                    if not fault and all(x.get("action") for x in trace)
                    else None
                ),
            ),
        )
        (public / "run.log").write_text(fault or "observability_only", encoding="utf-8")
        record(
            public / "evidence_index.json",
            {p.name: q.file_sha(p) for p in public.iterdir()},
        )


if __name__ == "__main__":
    if sys.argv[1:] == ["run"]:
        run()
    elif len(sys.argv) == 3 and sys.argv[1] == "inspect":
        print(json.dumps(capability(Path(sys.argv[2]))))
    else:
        raise SystemExit("w_score inspect PROCESSOR | run")
