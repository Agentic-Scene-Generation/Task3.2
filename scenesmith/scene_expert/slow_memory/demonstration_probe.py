"""Check independently pinned production captures and eight held-in probe replays."""

import hashlib
import json
import math
from pathlib import Path

from scenesmith.scene_expert.prospective_sources import verified_bytes
from .demonstration_sources import State, digest
from .demonstration_export import assess
from .demonstration_solver import QUERY, MOVE


def select_probe(rows: list[dict], ids: list[str]) -> list[dict]:
    """Preserve the exact order signed before fitting."""
    by_id = {r["decision_id"]: r for r in rows}
    if (
        not isinstance(ids, list)
        or len(ids) != 8
        or len(set(ids)) != 8
        or not set(ids) <= by_id.keys()
    ):
        raise ValueError("expected eight unique probe decisions")
    selected = [by_id[k] for k in ids]
    if {len(r["calls"]) for r in selected} != {1, 2}:
        raise ValueError("both observation conditions required")
    return selected


def deployment(capture: dict, grant: dict, rows: list[dict], base: str) -> None:
    """No performance claim from templating. Require frozen, matching base requests."""
    if (
        capture["role"] != grant["role"]
        or capture["mapping_sha"] != grant["mapping_sha"]
        or capture["base_sha256"] != base
        or capture["adapter"] is not None
        or capture["origin"] != "production_before_dispatch"
        or capture["units"] != ["absolute_m", "degrees"]
    ):
        raise ValueError("unverified deployment identity")
    for row in rows:
        key = row["decision_id"]
        record = capture["records"][key]
        if (
            record["decision_id"] != key
            or record["layout_sha"] != row["layout_sha"]
            or record["fast_sha"] != row["fast_sha"]
            or not record["base_response"]
            or [digest([q["messages"], q["tools"]]) for q in record["requests"]]
            != row["visible_prefix_sha"]
        ):
            raise ValueError("deployment differs from the training history")


def adapter_identity(root: Path) -> dict:
    """Hash the exact disposable probe adapter and configuration."""
    result = {}
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        p = root / name
        if p.is_symlink() or p.stat().st_size == 0:
            raise ValueError("invalid probe adapter")
        with p.open("rb") as stream:
            result[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def mean_nll(values: list[dict], turns: list[tuple[dict, float]]) -> float:
    """Recompute weighted eval NLL from ordered full assistant-turn sums."""
    total = 0.0
    for entry, (turn, w) in zip(values, turns, strict=True):
        nll = entry["sum_nll"]
        if (
            entry["turn_sha"] != digest(turn)
            or type(nll) not in (float, int)
            or nll < 0
            or not math.isfinite(nll)
        ):
            raise ValueError("invalid turn measurement")
        total += w * nll
    return total


def verify_probe(root: Path, grant: dict, rows: list[dict]) -> dict:
    """Recount decoded calls, actual protected endpoints and paired eval losses."""
    from .demonstration_fit import weighted_turns

    if not grant.get("replay_sha"):
        raise ValueError("independently pinned probe evidence required")
    review = json.loads(verified_bytes(root / "replay.json", grant["replay_sha"]))
    fit = json.loads(verified_bytes(root / "receipt.json", review["receipt_sha"]))
    if (
        fit["stage"] != "fit8"
        or fit["trained"] is not True
        or fit["grant_sha"] != grant["fit_grant_sha"]
        or any(
            fit[k] != grant[k]
            for k in ("mapping_sha", "export_sha", "deployment_sha", "role")
        )
        or fit["adapter"] != adapter_identity(root)
        or review["adapter"] != fit["adapter"]
        or fit["decisions"] != grant["probe_decisions"]
        or not 1 <= len(fit["loss"]) <= 32
    ):
        raise ValueError("probe provenance mismatch")
    selected = select_probe(rows, fit["decisions"])
    turns = weighted_turns(selected)
    pre, post = [mean_nll(fit[k], turns) for k in ("eval_before", "eval_after")]
    if not post < pre:
        raise ValueError("no same-batch eval improvement")
    passed = []
    for item, row in zip(review["records"], selected, strict=True):
        s = State.model_validate_json(json.dumps(item["state"]))
        native = item["native"]
        if (
            digest(s.model_dump()) != row["decision_id"]
            or item["decision_id"] != row["decision_id"]
            or s.layout_sha != row["layout_sha"]
            or item["adapter"] != fit["adapter"]
            or item["visible_prefix_sha"] != row["visible_prefix_sha"]
            or item["new_serious_damage"] is not False
            or item["deterministic"] is not True
        ):
            raise ValueError("unbound probe replay or damage")
        verdict = assess(s, native, decoded=True)
        if verdict not in {"verified_move", "no_improvement", "no_candidate", "keep"}:
            raise ValueError("unsafe or unverified probe")
        # The pre-supplied state read and the diagnostic post-read are not predictions.
        executed = native["receipts"][int(s.observed) : -1]
        predictions = []
        for response in item["decoded"]:
            (call,) = response["tool_calls"]
            fn = call["function"]
            if (
                response["role"] != "assistant"
                or call["type"] != "function"
                or fn["name"] not in {QUERY, MOVE}
            ):
                raise ValueError("unrecognized decoded turn")
            predictions.append([fn["name"], json.loads(fn["arguments"])])
        if digest(predictions) != digest(
            [[r["name"], r["arguments"]] for r in executed]
        ):
            raise ValueError("decoded and executed actions differ")
        if verdict == "verified_move":
            passed.append(row["decision_id"])
    if len(passed) < 7:
        raise ValueError("insufficient verified probe actions")
    return dict(
        passed=passed, eval_before=pre, eval_after=post, replay_sha=grant["replay_sha"]
    )
