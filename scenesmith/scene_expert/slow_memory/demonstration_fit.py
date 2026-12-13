"""Local warm-up only. Encode by default. No natural or engineering data admission."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import tempfile

from .demonstration_sources import digest, comparison_panel, validate_controls
from .demonstration_solver import QUERY, MOVE
from .demonstration_export import SCHEMA
from .demonstration_replay import message


def weighted_turns(rows: list[dict]) -> list[tuple[dict, float]]:
    """Uniform family, parent, distinct branch and approved turn; sum tokens per turn."""
    groups = defaultdict(lambda: defaultdict(dict))
    owners = {}
    for row in rows:
        family, parent = row["family"], row["parent_sha"]
        if not row["calls"] or owners.setdefault(parent, family) != family:
            raise ValueError("empty branch or disputed parent")
        branches = groups[family][parent]
        key = row["layout_sha"]
        if digest(branches.setdefault(key, row["calls"])) != digest(row["calls"]):
            raise ValueError("multiple labels on one layout")
    if not groups:
        raise ValueError("no approved demonstrations")
    return [
        (turn, 1 / (len(groups) * len(parents) * len(branches) * len(turns)))
        for parents in groups.values()
        for branches in parents.values()
        for turns in branches.values()
        for turn in turns
    ]


def check_turn(processor, turn: dict):
    """Round trip the pinned student template, including tool arguments and one stop."""
    from scripts.train_sceneexpert_repair_sft import encode_response

    msg = turn["assistant"]
    (call,) = msg["tool_calls"]
    name = call["function"]["name"]
    args = json.loads(call["function"]["arguments"])
    if (
        set(msg) != {"role", "content", "tool_calls"}
        or msg["role"] != "assistant"
        or msg["content"] != ""
        or call["type"] != "function"
        or name not in {QUERY, MOVE}
        or turn["chat_template_kwargs"] != {"enable_thinking": False}
    ):
        raise ValueError("non-student target")
    if name == QUERY and args != {}:
        raise ValueError("query has arguments")
    if name == MOVE and (
        set(args) != {"object_id", "x", "y", "yaw"}
        or not isinstance(args["object_id"], str)
        or not args["object_id"].isidentifier()
        or any(
            type(args[k]) not in (float, int) or not math.isfinite(args[k])
            for k in ("x", "y", "yaw")
        )
    ):
        raise ValueError("invalid public action")
    batch = encode_response(processor, turn)
    labels = batch["labels"][0]
    ids = labels[labels != -100].tolist()
    text = processor.tokenizer.decode(ids, skip_special_tokens=False)
    parts = ["<tool_call>", f"<function={name}>"]
    for k, v in args.items():
        parts.extend([f"<parameter={k}>", str(v), "</parameter>"])
    parts.extend(["</function>", "</tool_call><|im_end|>"])
    if text != "\n".join(parts):
        raise ValueError("student decode changed public tool syntax or values")
    return batch


def check_encoding(path: Path, expected: str, turns: list[dict]) -> dict:
    """Read only the processor; measure every student turn and its masked prefix."""
    from scripts.train_sceneexpert_repair_sft import processor_digest
    from scripts.train_sceneexpert_dpo import _load_processor

    if not turns or processor_digest(path) != expected:
        raise ValueError("empty export or processor mismatch")
    processor = _load_processor(
        {"model": {"multimodal": True, "trust_remote_code": False}}, str(path)
    )
    rows = []
    for turn in turns:
        batch = check_turn(processor, turn)
        labels = batch["labels"][0]
        mask = (labels != -100).nonzero().flatten()
        rows.append(
            dict(
                prefix=int(mask[0]),
                tokens=len(mask),
                images="pixel_values" in batch,
                image_tensors={
                    k: dict(
                        shape=list(v.shape),
                        dtype=str(v.dtype),
                        sha256=hashlib.sha256(
                            v.contiguous().numpy().tobytes()
                        ).hexdigest(),
                    )
                    for k, v in batch.items()
                    if k in {"pixel_values", "image_grid_thw"}
                },
                length=len(labels),
                turn_sha=digest(turn),
                ids_sha=hashlib.sha256(
                    batch["input_ids"].numpy().tobytes()
                ).hexdigest(),
            )
        )
    return dict(
        processor_sha=expected,
        template_sha256=hashlib.sha256(
            (path / "chat_template.jinja").read_bytes()
        ).hexdigest(),
        turns=rows,
        trained=False,
    )


def backward_turn(model, batch, weight: float) -> float:
    """Accumulate one whole assistant log loss without normalising by response length."""
    import torch

    count = (batch["labels"][:, 1:] != -100).sum()
    if count.item() == 0 or not math.isfinite(weight) or weight <= 0:
        raise ValueError("empty target or invalid weight")
    loss = model(**batch).loss * count * weight
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    loss.backward()
    return loss.item()


def verify_history(row: dict) -> None:
    """An edit may see the current observation, never a verification suffix."""
    calls = row["calls"]
    if len(calls) != (1 if row["observed"] else 2):
        raise ValueError("unexpected supervision length")
    edit = calls[-1]
    prefix = edit["prompt"]
    query = message(QUERY, {}, "observe")
    if (
        len(prefix) != 3
        or prefix[0]["role"] != "user"
        or prefix[1] != query
        or set(prefix[2]) != {"role", "tool_call_id", "content"}
        or prefix[2]["role"] != "tool"
        or prefix[2]["tool_call_id"] != "observe"
        or edit["assistant"]["tool_calls"][0]["function"]["name"] != MOVE
        or [part["type"] for part in prefix[0]["content"]]
        != (["text", "image_url", "image_url"] if row["observed"] else ["text"])
    ):
        raise ValueError("unrecognized student history")
    if not row["observed"] and (
        calls[0]["prompt"] != prefix[:1] or calls[0]["assistant"] != query
    ):
        raise ValueError("first target is not the required observation")


def admission(payload: dict) -> list[dict]:
    """Require the complete allocation denominator, including hard negative controls."""
    from .demonstration_cli import BASE, PROCESSOR

    if (
        payload.get("schema") != SCHEMA
        or "quarantine" in payload
        or payload["base_sha256"] != BASE
        or payload["processor_sha256"] != PROCESSOR
        or payload["behavior_condition"] != "base"
        or payload["fast_write"] is not False
    ):
        raise ValueError("not a local Qwen3.8 export")
    ledger = payload["ledger"]
    if len(ledger) != 64 or comparison_panel(ledger) != payload.get("panel"):
        raise ValueError("missing or changed preregistered panel")
    validate_controls(ledger)
    for item in ledger:
        if (
            item["origin"] != "authored_synthetic"
            or item["namespace"] != "sceneexpert.authored.v1"
            or item["split"] not in {"train", "dev"}
            or item["outcome"] in {"inconsistent", "incomplete", "unsafe"}
        ):
            raise ValueError("quarantined batch")
    if len({r["layout_sha"] for r in ledger}) != len(ledger) or any(
        r["eligible"] for r in ledger if r["split"] == "dev"
    ):
        raise ValueError("duplicate layout or development leakage")
    rows = payload["trajectories"]
    approved = {r["decision_id"]: r for r in ledger if r["eligible"]}
    if (
        len(approved) != len(rows)
        or len(rows) < 18
        or len({r["parent_sha"] for r in rows}) < 10
        or len({r["family"] for r in rows}) != 6
        or len({r["relation"] for r in rows}) < 2
        or len({r["layout_sha"] for r in rows}) != len(rows)
    ):
        raise ValueError("insufficient independently qualified edits")
    for r in rows:
        if (
            r["split"] != "train"
            or r["evidence_level"] != "local_verified"
            or r["outcome"] != "verified_move"
            or r.get("shortcut", {}).get("distinguishes") is not True
            or r["intervention_id"] not in {"first", "second"}
            or digest(r["calls"]) != r["turns_sha"]
            or any(digest(t["tools"]) != r["tool_schema_sha"] for t in r["calls"])
            or {k: v for k, v in r.items() if k != "calls"}
            != approved[r["decision_id"]]
            or [digest([t["prompt"], t["tools"]]) for t in r["calls"]]
            != r["visible_prefix_sha"]
        ):
            raise ValueError("unexpected branch or visible history")
        verify_history(r)
    return rows


def fit(model, processor, rows: list[dict], lr: float, steps: int) -> list[float]:
    """One full weighted gradient per update. A new run always starts at the base."""
    import torch

    params = [(k, p) for k, p in model.named_parameters() if p.requires_grad]
    if not params or any(
        ".lora_" not in k or "visual" in k or "vision_tower" in k for k, _ in params
    ):
        raise ValueError("unexpected gradient scope")
    optimizer = torch.optim.AdamW([p for _, p in params], lr=lr)
    history = []
    for _ in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = 0.0
        for turn, weight in weighted_turns(rows):
            loss += backward_turn(
                model, check_turn(processor, turn).to(model.device), weight
            )
        if any(
            p.grad is None or not torch.isfinite(p.grad).all() for _, p in params
        ) or not any(torch.count_nonzero(p.grad) for _, p in params):
            raise ValueError("missing or invalid adapter gradients")
        optimizer.step()
        history.append(loss)
    return history


def evaluate(model, processor, rows: list[dict]) -> list[dict]:
    """Evaluate the signed sample before the first and after the last update."""
    import torch

    scores = []
    model.eval()
    try:
        with torch.no_grad():
            for turn, _ in weighted_turns(rows):
                batch = check_turn(processor, turn).to(model.device)
                count = (batch["labels"][:, 1:] != -100).sum().item()
                value = model(**batch).loss.item() * count
                if not count or not math.isfinite(value):
                    raise ValueError("invalid eval NLL")
                scores.append(dict(turn_sha=digest(turn), sum_nll=value))
    finally:
        model.train()
    return scores


def main() -> None:
    """Gate any parameter update on a separately approved run and reviewed base mapping."""
    from scenesmith.scene_expert.prospective_sources import verified_bytes
    from scripts.train_sceneexpert_repair_sft import (
        verify_training_base,
        load_adapter_model,
    )
    from scripts.train_sceneexpert_dpo import _load_processor

    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("export", "model", "output", "grant", "mapping"):
        parser.add_argument(
            "--" + key, type=Path, required=key in {"export", "model", "output"}
        )
    parser.add_argument("--export-sha256", required=True)
    parser.add_argument("--grant-sha256")
    parser.add_argument("--deployment", type=Path)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--train", action="store_true")
    args = parser.parse_args()
    payload = json.loads(verified_bytes(args.export, args.export_sha256))
    rows = admission(payload)
    probe = None
    if args.train:
        from .demonstration_probe import (
            deployment,
            verify_probe,
            select_probe,
            adapter_identity,
        )

        if (
            not args.grant
            or not args.grant_sha256
            or not args.mapping
            or not args.deployment
        ):
            parser.error("new approval, deployment evidence and mapping required")
        grant = json.loads(verified_bytes(args.grant, args.grant_sha256))
        if (
            grant["export_sha"] != args.export_sha256
            or grant["stage"] not in {"fit8", "warmup"}
            or grant["role"] != ["furniture", "designer", "request_design_change"]
            or grant["deploy_verified"] is not True
            or grant["approved"] is not True
            or not math.isfinite(grant["lr"])
            or grant["lr"] <= 0
            or type(grant["steps"]) is not int
            or not 1 <= grant["steps"] <= 32
        ):
            raise ValueError("invalid grant")
        if grant["stage"] == "fit8":
            rows = select_probe(rows, grant["decisions"])
        elif args.probe is None:
            parser.error("independent fit replay evidence required")
        else:
            probe = verify_probe(args.probe, grant, rows)
        deployment(
            json.loads(verified_bytes(args.deployment, grant["deployment_sha"])),
            grant,
            rows,
            payload["base_sha256"],
        )
        verify_training_base(
            args.model,
            json.loads(verified_bytes(args.mapping, grant["mapping_sha"])),
            payload,
        )
    report = check_encoding(
        args.model, payload["processor_sha256"], [t for t, _ in weighted_turns(rows)]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
        stage = Path(tmp) / "completed"
        stage.mkdir()
        if args.train:
            processor = _load_processor(
                {"model": {"multimodal": True, "trust_remote_code": False}},
                str(args.model),
            )
            model = load_adapter_model(args.model, grant["seed"])
            if grant["stage"] == "fit8":
                report["eval_before"] = evaluate(model, processor, rows)
            report.update(
                loss=fit(model, processor, rows, grant["lr"], grant["steps"]),
                trained=True,
                grant_sha=args.grant_sha256,
                stage=grant["stage"],
                export_sha=args.export_sha256,
                mapping_sha=grant["mapping_sha"],
                deployment_sha=grant["deployment_sha"],
                role=grant["role"],
                decisions=[r["decision_id"] for r in rows],
                probe=probe,
            )
            if grant["stage"] == "fit8":
                report["eval_after"] = evaluate(model, processor, rows)
            model.save_pretrained(stage)
            report["adapter"] = adapter_identity(stage)
            processor.save_pretrained(stage)
        (stage / "receipt.json").write_text(json.dumps(report, indent=2))
        stage.rename(args.output)


if __name__ == "__main__":
    main()
