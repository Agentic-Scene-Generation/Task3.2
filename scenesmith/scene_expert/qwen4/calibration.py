"""Read-only bridge from the one approved b13358 calibration to structured probes."""

from __future__ import annotations

import base64
import json
import subprocess
import tempfile
from pathlib import Path
from . import contract as q
from .contract import require, sha, file_sha
from .history_probe import _intent, ordered_sha, history_items

PLAN = "67d80141d2059bb01e8873b7e9de29894205981261631dd7656598c45da8b55d"
REVIEW = "019971b4ddcb2a0add4466d3306278c926edb22c48bd407aa0a767282a2ac112"
NATIVE = {
    "probe": "bd71dd992ebaeaff998561d0ab49716d2fe67ee80d34174554863ba29b240fd1",
    "kw": "55150548bf76d6f2707438fb63b9ecf8bb824330dcbb08ed745d9683a1587dcf",
}


def _checked(root: Path, name: str, pin: str) -> bytes:
    path = root / name
    require(
        path.resolve() == path and path.is_relative_to(root) and path.is_file(),
        "missing or redirected calibration evidence",
    )
    raw = path.read_bytes()
    require(sha(raw) == pin, "calibration evidence drift")
    return raw


def verify(root: Path, plan: dict) -> tuple[str, bytes]:
    """Verify the signed-off archived run including real per-turn wires before admission."""
    ref = plan["calibration_370_receipt"]
    require(
        ref == dict(path="control/PI_CALIBRATION_REVIEW.json", sha256=REVIEW),
        "unapproved calibration",
    )
    review = json.loads(_checked(root, ref["path"], REVIEW))
    require(
        review["approved"] is True
        and review["calibration_plan_sha256"] == PLAN
        and review["runtime_sha256"] == q.RUNTIME_SHA
        and review["server_sha256"] == q.SERVER_SHA
        and review["effective_template_sha256"] == q.EFFECTIVE_SHA
        and review["raw_template_sha256"] == q.TEMPLATE_SHA
        and review["version"] == q.profile()["engine"]
        and plan["profile"] == q.profile()
        and review["next_run_approved"] is False
        and review["training_authorized"] is False,
        "unreviewed runtime",
    )
    base = root / "control/calibration"
    manifest = json.loads(
        _checked(base, "service_evidence.json", review["evidence_sha256"])
    )
    require(
        len(manifest) == 45 and manifest["src/control/PLAN.json"] == PLAN,
        "incomplete evidence",
    )
    files = {k: _checked(base, k, v) for k, v in manifest.items()}
    cal = json.loads(files["src/control/PLAN.json"])
    require(
        cal["source_sha256"] == review["source_sha256"]
        and cal["bundle"] == q.bundle()
        and all(v == q.profile()[k] for k, v in cal["profile"].items())
        and all(
            plan[k] == cal[k]
            for k in ("case_id", "split", "raw_row_sha256", "views", "render_manifest")
        ),
        "changed runtime or source inputs",
    )
    history = files["src/control/history.json"]
    events = history_items(history, cal["history"]["sha256"])
    if plan["mode"] == "structured_history":
        spec = plan["structured_history"]
        require(
            ordered_sha(json.loads(_checked(root, spec["path"], spec["sha256"])))
            == ordered_sha(events),
            "different structured history",
        )
    out = "src/outputs/critic_probe/" + review["run"] + "/"
    log = "src/tmp/acp_logs/" + review["run"] + "/"
    status = json.loads(files[log + "exit_status.json"])
    require(
        status["completed_loops"] == 4
        and status["status"] == "wire_verified_pending_review"
        and status["worker_failures"] == 0
        and status["attempted_requests"] == 8,
        "incomplete calibration",
    )
    rows = sorted(
        [json.loads(v) for k, v in files.items() if k.endswith(".receipt.json")],
        key=lambda x: x["ordinal"],
    )
    require(
        [r["ordinal"] for r in rows] == list(range(8))
        and len(set(r["request_id"] for r in rows)) == 8,
        "missing calibration turn",
    )
    usage = [0, 0]
    for i, r in enumerate(rows):
        trial = json.loads(files[out + f"trial_{i//2}.json"])
        key = out + "q8_private/" + r["request_id"]
        raw = files[key + ".request.bin"]
        resp = files[key + ".response.bin"]
        req = json.loads(raw)
        res = json.loads(resp)
        turn = i % 2
        require(
            r["decision_id"] == trial["decision"]
            and trial["terminal"] is True
            and trial["retries"] == 0
            and trial["executed"] == 1
            and trial["views"] == plan["views"]
            and r["job_uid"] == review["job_uid"]
            and r["plan_sha256"] == PLAN
            and sha(raw) == r["observation_sha256"]
            and sha(resp) == r["response_sha256"]
            and res["id"] == r["response_id"]
            and res["model"] == q.ALIAS
            and res["timings"] == r["timings"]
            and res["usage"] == r["usage"]
            and res["system_fingerprint"]
            and list(req)[0] == "messages"
            and ordered_sha({k: v for k, v in req.items() if k != "messages"})
            == ordered_sha(_intent(turn)),
            "calibration wire mismatch",
        )
        q.check_request(req, "calibration", "calibration")
        (choice,) = res["choices"]
        msg = choice["message"]
        usage[0] += res["usage"]["prompt_tokens"]
        usage[1] += res["usage"]["completion_tokens"]
        if not turn:
            prefix = req["messages"]
            (call,) = msg["tool_calls"]
            views = [
                sha(
                    base64.b64decode(
                        x["image_url"]["url"].split(",", 1)[1], validate=True
                    )
                )
                for x in prefix[-1]["content"]
                if x["type"] == "image_url"
            ]
            require(
                views == plan["views"]
                and choice["finish_reason"] == "tool_calls"
                and call["function"]["name"] == "verify_views"
                and json.loads(call["function"]["arguments"]) == {"top": 0, "side": 1},
                "calibration tool",
            )
        else:
            messages = req["messages"]
            require(
                messages[:-2] == prefix
                and messages[-2]["tool_calls"][0]["id"]
                == call["id"]
                == messages[-1]["tool_call_id"]
                and json.loads(messages[-1]["content"])
                == dict(top=views[0], side=views[1], status="verified")
                and choice["finish_reason"] == "stop"
                and not msg.get("tool_calls")
                and sha(msg["content"].encode()) == trial["answer_sha256"],
                "missing tool feedback or terminal answer",
            )
    require(usage == review["usage"], "usage mismatch")
    return (
        json.loads(history)[0]["content"],
        files[out + "q8_private/" + rows[0]["request_id"] + ".request.bin"],
    )


def native_check(processor: Path, history: str, request: bytes) -> dict:
    """Probe the installed loader and actual server parser without allocating a model context."""
    from tokenizers import Tokenizer
    from .service import environment, dependencies
    from .score_adapter import TOKENIZER

    libs = dependencies()
    loader = q.SERVER.parent
    for name, pin in NATIVE.items():
        require(file_sha(loader / name) == pin, "unreviewed native probe")
    tok = Tokenizer.from_buffer(_checked(processor, "tokenizer.json", TOKENIZER))
    model = q.ROOT / q.bundle()["entry"]
    require(
        file_sha(model) == q.bundle()["parts"][0]["sha256"], "invalid vocabulary shard"
    )
    texts = [
        f"<tool_call>\n<function={k}_furniture_tool>\n" for k in ("move", "remove")
    ]
    texts += [
        "stool_01",
        "stool_02",
        " 2.45",
        "-0.25",
        "0.8000",
        "保持通道畅通，坐标不能穿过墙面。",
        "<|vision_start|><|image_pad|><|vision_end|>",
        "<think>\n\n</think>\n\n",
        "<parameter=x>\n-1.25\n</parameter>",
        "🪑\n",
        "a19—x 1234567890",
        "  \n   \t abc\n",
        history,
    ]
    with tempfile.TemporaryDirectory() as d:
        tpl = Path(d) / "template"
        result = subprocess.run(
            [loader / "probe", model, tpl],
            input="".join(s.encode().hex() + "\n" for s in texts),
            text=True,
            capture_output=True,
            check=True,
            timeout=120,
            env=environment(),
        ).stdout.splitlines()
        require(
            result[0] == "vocab=248320"
            and file_sha(tpl) == q.TEMPLATE_SHA
            and [list(map(int, row.split())) for row in result[1:]]
            == [tok.encode(x, add_special_tokens=False).ids for x in texts],
            "native tokenizer drift",
        )
        body = json.loads(request)
        require(
            body["chat_template_kwargs"].pop("enable_thinking") is False,
            "off must be boolean",
        )
        source = Path(d) / "request"
        source.write_text(json.dumps(body), encoding="utf8")
        output = subprocess.run(
            [loader / "kw", model, source],
            env=environment(),
            capture_output=True,
            timeout=120,
            check=True,
        ).stdout
        require(output.rstrip().endswith(b"expected 8/8"), "server parser mismatch")
    return dict(
        tokenization=len(texts),
        history_tokens=len(result[-1].split()),
        parser=8,
        libraries=len(libs) - 1,
    )
