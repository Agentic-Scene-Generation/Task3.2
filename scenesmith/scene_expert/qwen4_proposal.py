"""Isolated Qwen4 proposal backend. Never forward teacher tokens or execute an action."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import re
import urllib.request

MODEL = Path("/mnt/afs/task3_2/L202500276_lwz/models/Qwen4-35B-A3B-FP8")
MANIFEST = "1adf46a100e4514918e988751dcaeec4bcca59513c49d8003619efa18a24c488"
ALIAS = "pi-q4-transport"


def inventory() -> dict:
    """Authenticate the pinned processor, local code and all FP8 shards before use."""
    manifest = MODEL / "MODEL_DOWNLOAD_MANIFEST.json"
    if not manifest.is_file():
        raise FileNotFoundError(
            f"Historical FP8 proposal inventory unavailable at {MODEL}. "
            "Restore the verified FP8 bundle and receipt to replay this policy. "
            "The SceneRSI Q8_0 inference profile cannot substitute for it."
        )
    raw = manifest.read_bytes()
    if manifest.resolve() != manifest or hashlib.sha256(raw).hexdigest() != MANIFEST:
        raise ValueError("unreviewed Qwen4 revision")
    files = json.loads(raw)["files"]
    actual = {
        str(p.relative_to(MODEL))
        for p in MODEL.rglob("*")
        if p.is_file() and p != manifest
    }
    if actual != set(files):
        raise ValueError("unexpected model inventory")
    stats = {}
    for name, meta in files.items():
        path = MODEL / name
        if path.resolve() != path:
            raise ValueError("redirected asset")
        stamp = path.stat()
        with path.open("rb") as stream:
            if (
                stamp.st_size != meta["size"]
                or hashlib.file_digest(stream, "sha256").hexdigest() != meta["sha256"]
            ):
                raise ValueError("changed model asset")
        stats[name] = (stamp.st_dev, stamp.st_ino, stamp.st_size, stamp.st_mtime_ns)
    return stats


def public_action(response: dict, alias: str = ALIAS) -> dict:
    """Discard private generation fields; emit only a typed proposal for fresh replay."""
    (choice,) = response["choices"]
    msg = choice["message"]
    if (
        response["model"] != alias
        or choice["finish_reason"] != "tool_calls"
        or msg["role"] != "assistant"
    ):
        raise ValueError("wrong provider or incomplete response")
    (call,) = msg["tool_calls"]
    fn = call["function"]
    if (
        call["type"] != "function"
        or not isinstance(call["id"], str)
        or not call["id"].strip()
    ):
        raise ValueError("unbound call")

    def unique(pairs: list) -> dict:
        if len(dict(pairs)) != len(pairs):
            raise ValueError("duplicate argument")
        return dict(pairs)

    args = json.loads(fn["arguments"], object_pairs_hook=unique)
    if fn["name"] == "move_furniture_tool":
        if (
            not isinstance(args, dict)
            or set(args) != {"object_id", "x", "y", "yaw"}
            or not isinstance(args["object_id"], str)
            or not args["object_id"].strip()
            or any(
                type(args[k]) not in (int, float) or not math.isfinite(args[k])
                for k in ("x", "y", "yaw")
            )
        ):
            raise ValueError("invalid public pose")
    elif fn["name"] != "get_current_scene_state" or args != {}:
        raise ValueError("unsupported proposal")
    return dict(name=fn["name"], arguments=args)


class ProposalService:
    """Bind a dedicated loopback vLLM server to its reviewed launch and exact alias."""

    def __init__(
        self, pid: int, port: int, argv: list[str], image_digest: str, context: int
    ):
        import psutil

        process = psutil.Process(pid)
        flags = {
            "--served-model-name": ALIAS,
            "--host": "127.0.0.1",
            "--port": str(port),
            "--tool-call-parser": "qwen4",
            "--reasoning-parser": "qwen4",
            "--max-model-len": str(context),
        }
        if (
            not re.fullmatch("sha256:[a-f0-9]{64}", image_digest)
            or argv[:3] != ["vllm", "serve", str(MODEL)]
            or "--enable-auto-tool-choice" not in argv
            or any(
                argv.count(k) != 1 or argv[argv.index(k) + 1] != v
                for k, v in flags.items()
            )
            or "--enable-lora" in argv
            or any(arg.startswith("--") and "=" in arg for arg in argv)
        ):
            raise ValueError("unreviewed deployment")
        self.argv = argv.copy()
        self.process = process
        self.started = process.create_time()
        self.port = port
        self.image = image_digest
        self.context = context
        self.stats = inventory()
        self.url = f"http://127.0.0.1:{port}/v1/"
        self.verify()

    def _request(self, route: str, body: bytes | None = None) -> bytes:
        class NoRedirect(urllib.request.HTTPRedirectHandler):
            def redirect_request(self, *args, **kwargs):
                raise ValueError("provider redirect")

        client = urllib.request.build_opener(
            urllib.request.ProxyHandler({}), NoRedirect()
        )
        request = urllib.request.Request(
            self.url + route, data=body, headers={"Content-Type": "application/json"}
        )
        with client.open(request, timeout=90) as stream:
            return stream.read()

    def verify(self) -> None:
        """Check the owner of the listening socket and the model list on both sides."""
        p = self.process
        command = p.cmdline()
        if (
            not p.is_running()
            or p.create_time() != self.started
            or command[-len(self.argv) + 1 :] != self.argv[1:]
            or not any(
                c.status == "LISTEN" and c.laddr == ("127.0.0.1", self.port)
                for c in p.net_connections(kind="tcp")
            )
        ):
            raise ValueError("unbound vLLM listener")
        for name, stamp in self.stats.items():
            path = MODEL / name
            st = path.stat()
            if (
                path.resolve() != path
                or (st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns) != stamp
            ):
                raise ValueError("deployment changed")
        (model,) = json.loads(self._request("models"))["data"]
        if (
            model["id"] != ALIAS
            or model["root"] != str(MODEL)
            or model["max_model_len"] != self.context
        ):
            raise ValueError("model identity or capacity mismatch")

    def propose(self, prompt: list, tools: list, reserve: int, directory: Path) -> dict:
        """No fallback or truncation. Keep the raw exchange even on rejection."""
        if type(reserve) is not int or not 0 < reserve < self.context:
            raise ValueError("invalid response budget")
        self.verify()
        directory.mkdir(parents=True)
        request = json.dumps(
            dict(
                model=ALIAS,
                messages=prompt,
                tools=tools,
                temperature=0,
                stream=False,
                max_tokens=reserve,
                tool_choice="auto",
                chat_template_kwargs={"reasoning_effort": "off"},
            )
        ).encode()
        (directory / "request.json").write_bytes(request)
        response = self._request("chat/completions", request)
        (directory / "response.json").write_bytes(response)
        self.verify()
        value = json.loads(response)
        if value["usage"]["prompt_tokens"] + reserve > self.context:
            raise ValueError("context overflow")
        evidence = dict(
            pid=self.process.pid,
            started=self.started,
            image=self.image,
            manifest=MANIFEST,
            argv=self.argv,
            request_sha=hashlib.sha256(request).hexdigest(),
            response_sha=hashlib.sha256(response).hexdigest(),
            proposal=public_action(value),
        )
        (directory / "proposal.json").write_text(json.dumps(evidence))
        return evidence


def incremental_coverage(
    panel: list[dict],
    ledger: list[dict],
    baseline24: dict[str, bool | None],
    teacher16: dict[str, bool] | None = None,
    *,
    additional_choices: bool = False,
    new_severe_harm: bool | None = None,
    extra_gpu_hours: float | None = None,
    reference_gpu_hours: float | None = None,
) -> dict:
    """Count eligible states within the frozen panel and new parents across both sides.

    Use None for unresolved nonpanel qualifications. The current deterministic
    re-solver has no proposal input and therefore no incremental supply channel.
    """
    from .slow_memory.demonstration_sources import comparison_panel

    if comparison_panel(ledger) != panel:
        raise ValueError("comparison does not match the frozen roster")
    parents = {
        r["decision_id"]: r["parent_sha"]
        for r in ledger
        if r["split"] == "train" and r["intervention_id"] in ("first", "second")
    }
    family = {r["id"]: r["family"] for r in panel}
    ids = set(family)
    if baseline24.keys() != parents.keys() or any(
        type(v) is not bool and not (v is None and k not in ids)
        for k, v in baseline24.items()
    ):
        raise ValueError("need all baseline keys and resolved panel outcomes")
    base = {k for k, v in baseline24.items() if v is True}
    possible = ids - base
    seen = {parents[k] for k in base}
    unknown = {parents[k] for k, v in baseline24.items() if v is None} - seen
    saturated = len(possible) < 3 or len({family[k] for k in possible}) < 2
    report = dict(
        saturated=saturated,
        max_state_gain=len(possible),
        max_parent_gain=12 - len(seen),
        compare_possible=additional_choices is True and not saturated,
        expand_supply=False,
    )
    if teacher16 is None:
        return report
    if teacher16.keys() != ids or any(type(v) is not bool for v in teacher16.values()):
        raise ValueError("unresolved or foreign teacher decisions")
    teacher = {k for k, v in teacher16.items() if v}
    delta = teacher - base
    families = {family[k] for k in delta}
    extra = {parents[k] for k in teacher} - seen
    confirmed = extra - unknown
    exact = confirmed == extra
    gate = len(delta) >= 3 and len(families) >= 2 and new_severe_harm is False
    report.update(
        extra_states=sorted(delta),
        extra_state_families=sorted(families),
        baseline_only=sorted((ids & base) - teacher),
        extra_parents_on_panel=sorted(
            {parents[k] for k in teacher} - {parents[k] for k in base & ids}
        ),
        extra_parents_global=sorted(extra) if exact else None,
        parent_bounds=[len(confirmed), len(extra)],
        state_gate=gate,
        hours_per_parent=None,
    )
    if (
        gate
        and report["compare_possible"]
        and exact
        and extra
        and all(
            type(v) in (float, int) and math.isfinite(v) and v >= 0
            for v in (extra_gpu_hours, reference_gpu_hours)
        )
    ):
        cost = extra_gpu_hours / len(extra)
        report.update(hours_per_parent=cost, expand_supply=cost <= reference_gpu_hours)
    return report
