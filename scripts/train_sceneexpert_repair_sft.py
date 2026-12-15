"""Fit only complete repair-Designer responses, summing token NLL per trajectory."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
import os
import random
import sys
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scenesmith.scene_expert.choice_fork import embedded_images
from scenesmith.scene_expert.prospective_sources import verified_bytes
from scripts.train_sceneexpert_dpo import (
    _load_processor,
    _normalize_tool_arguments,
    require_multimodal,
)


def processor_digest(model: Path) -> str:
    """Bind the template, tokenizer and modality settings used by the local processor."""
    files = sorted(
        {
            *model.glob("*config.json"),
            *model.glob("*template*.jinja"),
            *model.glob("tokenizer.json"),
            *model.glob("*.tiktoken"),
            *model.glob("vocab.json"),
            *model.glob("merges.txt"),
        }
    )
    if (
        not (model / "chat_template.jinja").is_file()
        or not (model / "tokenizer.json").is_file()
    ):
        raise ValueError("local Qwen tokenizer and chat template required")
    inventory = [(p.name, hashlib.sha256(p.read_bytes()).hexdigest()) for p in files]
    return hashlib.sha256(
        json.dumps(inventory, separators=(",", ":")).encode()
    ).hexdigest()


def encode_response(processor, row: dict, *, max_length: int | None = None) -> dict:
    """Mask the complete generation prefix, including all expanded vision tokens."""
    import torch
    from PIL import Image

    require_multimodal(processor)
    messages = _normalize_tool_arguments(row["prompt"])
    (msg,) = _normalize_tool_arguments([row["assistant"]])
    images, media = [], []
    for part, data, expected in embedded_images(messages):
        with Image.open(BytesIO(data)) as image:
            if Image.MIME[image.format] != expected["mime"]:
                raise ValueError("image mime differs from wire input")
            images.append(image.convert("RGB"))
        media.append(expected)
        part.clear()
        part["type"] = "image"
    if hasattr(processor, "validate_row"):
        processor.validate_row(row, media, msg)
    kwargs = dict(tools=row["tools"], tokenize=False, **row["chat_template_kwargs"])
    prefix = processor.apply_chat_template(
        messages, add_generation_prompt=True, **kwargs
    )
    complete = processor.apply_chat_template(
        messages + [msg], add_generation_prompt=False, **kwargs
    )
    if not complete.startswith(prefix):
        raise ValueError("rendered assistant response changed the visible prompt")
    # A template silently dropping a reasoning field cannot supervise the complete response.
    thought = msg.get("reasoning_content") or msg.get("reasoning")
    if thought and thought not in complete[len(prefix) :]:
        raise ValueError("processor discarded returned reasoning")

    def encode(text):
        return processor(
            text=[text],
            images=images or None,
            return_tensors="pt",
            add_special_tokens=False,
        )

    inputs, pre = encode(complete), encode(prefix)
    if max_length is not None and inputs["input_ids"].shape[-1] > max_length:
        raise ValueError("refusing to truncate a complete response")
    n = pre["input_ids"].shape[-1]
    if inputs["input_ids"].shape[-1] <= n or not torch.equal(
        inputs["input_ids"][:, :n], pre["input_ids"]
    ):
        raise ValueError("processor token boundary differs at the response")
    labels = inputs["input_ids"].clone()
    labels[:, :n] = -100
    tokenizer = processor.tokenizer
    stop = tokenizer.eos_token_id
    if stop is None or tokenizer.eos_token != "<|im_end|>":
        raise ValueError("unrecognized Qwen turn termination protocol")
    stops = (labels[0, n:] == stop).nonzero().flatten()
    if stops.numel() != 1:
        raise ValueError("assistant turn requires one unambiguous stop token")
    if stops.item() == 0:
        raise ValueError("empty assistant action")
    end = n + stops.item() + 1
    suffix = tokenizer.decode(inputs["input_ids"][0, end:], skip_special_tokens=False)
    if suffix.strip():
        raise ValueError("unexpected content after assistant stop")
    labels[:, end:] = -100
    if hasattr(processor, "validate_row"):
        answer = tokenizer.decode(
            inputs["input_ids"][0, n:],
            skip_special_tokens=False,
            clean_up_tokenization_spaces=False,
        )
        if answer != complete[len(prefix) :] or suffix != "\n":
            raise ValueError("assistant token round-trip or end boundary mismatch")
        if (msg.get("content") or "").strip() not in answer or any(
            "<function=" + call["function"]["name"] + ">" not in answer
            for call in msg.get("tool_calls") or []
        ):
            raise ValueError("processor dropped assistant content")
    inputs["labels"] = labels
    return inputs


def reviewed_loss(logits, labels, weight: float):
    """Explicit causal token mean for one reviewed reply in a balanced batch."""
    import torch
    import torch.nn.functional as F

    if (
        not math.isfinite(weight)
        or not 0 < weight <= 1
        or labels.ndim != 2
        or labels.shape[0] != 1
        or logits.ndim != 3
        or logits.shape[:2] != labels.shape
    ):
        raise ValueError("expected a single weighted response")
    targets = labels[:, 1:]
    mask = targets != -100
    if not mask.any():
        raise ValueError("empty action supervision")
    loss = F.cross_entropy(logits[:, :-1][mask], targets[mask], reduction="mean")
    if not torch.isfinite(loss):
        raise ValueError("nonfinite loss")
    return weight * loss


def audit_reviewed(processor, rows: list[dict]) -> dict:
    """Verify complete prefixes and counts before any independently authorized update."""
    from scenesmith.scene_expert.slow_memory.reply_export import balanced_weights

    weights = balanced_weights(rows)
    counts = []
    for row in rows:
        batch = encode_response(processor, row["call"])
        count = int((batch["labels"][:, 1:] != -100).sum())
        if not count:
            raise ValueError("empty action supervision")
        counts.append(count)
    return dict(supervised_tokens=counts, weights=weights, trained=False)


def verify_training_base(model: Path, manifest: dict, payload: dict) -> None:
    """Bind the reviewed inference-to-training base mapping and every weight shard."""
    if (
        payload["behavior_condition"] != "base"
        or manifest["inference_base_sha256"] != payload["base_sha256"]
        or manifest["processor_sha256"] != payload["processor_sha256"]
    ):
        raise ValueError("first-round SFT requires the approved base-to-base mapping")
    if (
        not model.is_dir()
        or model.suffix.lower() == ".gguf"
        or any(model.glob("*.gguf"))
    ):
        raise ValueError("expected an independent HF base, GGUF is inference only")
    files = manifest["files"]
    actual = {p.name for p in model.glob("*.safetensors")}
    indices = {p.name for p in model.glob("*.safetensors.index.json")}
    if not actual or set(files) != actual | indices:
        raise ValueError("training weight inventory differs from the reviewed mapping")
    for name, expected in files.items():
        with (model / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError(f"training shard fingerprint mismatch: {name}")


def load_adapter_model(model_path: Path, seed: int):
    """Create a fresh language-only adapter on the verified training base."""
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForImageTextToText

    if not torch.cuda.is_available():
        raise RuntimeError("training requires an allocated GPU")
    torch.manual_seed(seed)
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, device_map={"": 0}
    )
    model = get_peft_model(
        model,
        LoraConfig(
            r=32,
            lora_alpha=64,
            lora_dropout=0,
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
            exclude_modules=".*(visual|vision_tower).*",
            task_type="CAUSAL_LM",
        ),
    )
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    model.config.use_cache = False
    model.train()
    return model


def train(args, data, processor, destination: Path) -> None:
    """One shuffled visit per accepted assignment per epoch, one trajectory per step."""
    import torch

    model = load_adapter_model(args.trainable_base, args.seed)
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=args.lr
    )
    rows = list(data)
    random.Random(args.seed).shuffle(rows)
    for trajectory in rows:
        optimizer.zero_grad(set_to_none=True)
        for call in trajectory["calls"]:
            batch = encode_response(processor, call).to(model.device)
            count = (batch["labels"][:, 1:] != -100).sum()
            # HF's native loss is a token mean. Undo that reduction. Each
            # assignment supplies one gradient step irrespective of call count.
            (model(**batch).loss * count).backward()
        optimizer.step()
    model.save_pretrained(destination)
    processor.save_pretrained(destination)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--export", type=Path, required=True)
    parser.add_argument("--export-sha256", required=True)
    parser.add_argument("--processor-sha256", required=True)
    parser.add_argument("--processor-path", "--model", type=Path, required=True)
    parser.add_argument("--trainable-base", type=Path)
    parser.add_argument("--served-gguf", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--train", action="store_true")
    parser.add_argument("--base-mapping", type=Path)
    parser.add_argument("--base-mapping-sha256")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=1e-5)
    args = parser.parse_args()
    payload = json.loads(verified_bytes(args.export, args.export_sha256))
    from scenesmith.scene_expert.slow_memory.reply_export import SCHEMA
    from scenesmith.scene_expert.qwen4.contract import BUNDLE_SHA
    from scenesmith.scene_expert.qwen4.processor import COMPAT_SHA
    from scenesmith.scene_expert.qwen4.encoding import TwoViewEncoder

    reviewed = payload.get("schema") == SCHEMA
    if reviewed and args.train:
        parser.error("reviewed reply exports are CPU audit only under this release")
    q4 = payload.get("base_sha256") == BUNDLE_SHA or args.processor_sha256 == COMPAT_SHA
    if q4 and (
        args.train
        or args.trainable_base
        or args.processor_sha256 != COMPAT_SHA
        or not args.served_gguf
    ):
        parser.error(
            "Qwen4 requires bound --served-gguf and processor for CPU audit only"
        )
    if not q4 and args.served_gguf:
        parser.error("--served-gguf requires the reviewed Qwen4 mapping")
    if not args.train and args.trainable_base:
        parser.error("an audit never loads training weights")
    if args.train and not args.trainable_base:
        parser.error("training requires an explicit --trainable-base")
    if not reviewed and payload.get("schema") != "sceneexpert.success_trajectories.v1":
        raise ValueError("expected a reviewed single-trajectory export")
    rows = payload["replies"] if reviewed else payload["trajectories"]
    if reviewed and not rows:
        parser.error("no approved replies")
    if not reviewed and (not rows or any(not r["calls"] for r in rows)):
        raise ValueError("no complete successful repair trajectories")
    if (
        processor_digest(args.processor_path) != args.processor_sha256
        or payload["processor_sha256"] != args.processor_sha256
    ):
        raise ValueError("processor differs from the frozen behavior policy")
    os.environ["HF_HUB_OFFLINE"] = "1"
    if q4:
        processor = TwoViewEncoder(
            args.processor_path, args.served_gguf, payload["base_sha256"]
        )
    else:
        processor = _load_processor(
            {"model": {"multimodal": True, "trust_remote_code": False}},
            str(args.processor_path),
        )
    if reviewed:
        report = audit_reviewed(processor, rows)
        if q4:
            report["binding"] = processor.binding
        print(json.dumps(report))
        return
    counts = []
    for row in rows:
        counts.append(
            sum(
                int((encode_response(processor, call)["labels"] != -100).sum())
                for call in row["calls"]
            )
        )
    if args.train:
        if args.output is None:
            parser.error("--train requires a new --output directory")
        if not args.base_mapping or not args.base_mapping_sha256:
            parser.error(
                "training requires the independently verified inference-to-HF weight mapping"
            )
        if not math.isfinite(args.lr) or args.lr <= 0:
            parser.error("expected a positive finite learning rate")
        verify_training_base(
            args.trainable_base,
            json.loads(verified_bytes(args.base_mapping, args.base_mapping_sha256)),
            payload,
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        if args.output.exists():
            raise FileExistsError(args.output)
        with tempfile.TemporaryDirectory(dir=args.output.parent) as tmp:
            stage = Path(tmp) / "completed"
            train(args, rows, processor, stage)
            (stage / "training_receipt.json").write_text(
                json.dumps(
                    dict(
                        export_sha256=args.export_sha256,
                        base_mapping_sha256=args.base_mapping_sha256,
                        processor_sha256=args.processor_sha256,
                        seed=args.seed,
                        learning_rate=args.lr,
                        trajectory_count=len(counts),
                        supervised_tokens=counts,
                    )
                ),
                encoding="utf-8",
            )
            stage.rename(args.output)
    print(
        json.dumps(
            {
                **({"binding": processor.binding} if q4 else {}),
                "trajectories": len(counts),
                "supervised_tokens_per_trajectory": counts,
                "trained": args.train,
                "seed": args.seed,
            }
        )
    )


if __name__ == "__main__":
    main()
