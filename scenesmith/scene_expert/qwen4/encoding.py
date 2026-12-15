"""Bound, CPU-only Qwen4 two-view encoding for reviewed reply audits."""

from __future__ import annotations

import json
from pathlib import Path

from .contract import BUNDLE_SHA, ROOT, bundle, digest, require
from .processor import COMPAT_SHA, verify


class TwoViewEncoder:
    """Use only installed operators and verified data files. Never execute model code."""

    def __init__(self, processor_path: Path, served_gguf: Path, base_sha256: str):
        from transformers import AutoTokenizer, Qwen2VLImageProcessor

        require(
            served_gguf == ROOT and base_sha256 == digest(bundle()) == BUNDLE_SHA,
            "unbound Qwen4 inference bundle",
        )
        require(
            processor_path.is_absolute() and processor_path == processor_path.resolve(),
            "processor path must be local and canonical",
        )
        self.binding = verify(
            processor_path.parent.parent,
            processor_path.parent.name + "/" + processor_path.name,
        )
        self.binding.update(
            served_gguf=str(served_gguf),
            processor_path=str(processor_path),
            trainable_base=None,
            inference_files_rehashed=False,
        )
        require(self.binding["processor_sha256"] == COMPAT_SHA, "processor binding")
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(processor_path), local_files_only=True, trust_remote_code=False
        )
        self.image_processor = Qwen2VLImageProcessor.from_pretrained(
            str(processor_path.parent), local_files_only=True
        )
        self._vision = self.tokenizer.convert_tokens_to_ids(
            ["<|vision_start|>", "<|image_pad|>", "<|vision_end|>"]
        )
        require(
            None not in self._vision and len(set(self._vision)) == 3,
            "missing Qwen vision vocabulary",
        )

    def validate_row(self, row: dict, media: list[dict], msg: dict) -> None:
        """Bind the raw view order to the reviewed call before image expansion."""
        require(
            len(media) == 2 and media == row.get("images"), "two ordered views required"
        )
        require(
            msg.get("role") == "assistant"
            and set(msg)
            <= {"role", "content", "reasoning", "reasoning_content", "tool_calls"}
            and (msg.get("content") is None or isinstance(msg["content"], str))
            and ((msg.get("content") or "").strip() or msg.get("tool_calls")),
            "expected complete assistant reply",
        )
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            require(
                call.get("type") == "function"
                and set(call) <= {"type", "id", "function"}
                and set(fn) == {"name", "arguments"}
                and fn["name"]
                and isinstance(fn["arguments"], dict),
                "unsupported assistant tool call",
            )
        # Literal special tokens would be reinterpreted by a flat template tokenizer.
        wire = json.dumps([row["prompt"], row["tools"], msg], ensure_ascii=False)
        require("<|" not in wire, "reserved token in visible input or reply")

    def apply_chat_template(self, *args, **kwargs) -> str:
        """Render in the original message and property order."""
        return self.tokenizer.apply_chat_template(*args, **kwargs)

    def __call__(self, *, text, images, return_tensors, add_special_tokens):
        """Expand each delimited placeholder at ID level using its own image grid."""
        import torch
        from transformers.feature_extraction_utils import BatchFeature

        require(
            len(text) == 1
            and len(images or []) == 2
            and return_tensors == "pt"
            and not add_special_tokens,
            "expected one pair of views",
        )
        visual = self.image_processor(images=images, return_tensors="pt")
        grid = visual["image_grid_thw"]
        merge = self.image_processor.merge_size
        require(
            grid.shape == (2, 3)
            and (grid[:, 0] == 1).all()
            and (grid > 0).all()
            and (grid[:, 1:] % merge == 0).all()
            and int(grid.prod(-1).sum()) == visual["pixel_values"].shape[0],
            "invalid packed image grid",
        )
        counts = (grid.prod(-1) // (merge**2)).tolist()
        ids = self.tokenizer.encode(text[0], add_special_tokens=False, truncation=False)
        start, pad, stop = self._vision
        slots = [i for i, token in enumerate(ids) if token == pad]
        require(
            len(slots) == ids.count(start) == ids.count(stop) == 2
            and all(ids[i - 1 : i + 2] == self._vision for i in slots),
            "unbound or truncated vision placeholder",
        )
        for pos, size in reversed(list(zip(slots, counts, strict=True))):
            ids[pos : pos + 1] = [pad] * size
        tensor = torch.tensor([ids], dtype=torch.long)
        return BatchFeature(
            dict(input_ids=tensor, attention_mask=torch.ones_like(tensor), **visual)
        )
