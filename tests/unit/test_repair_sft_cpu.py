"""Offline processor and PEFT metrology for the pinned training environment."""

import base64
import hashlib
import io
import json
from pathlib import Path

import pytest

from scripts.train_sceneexpert_repair_sft import (
    encode_response,
    processor_digest,
    verify_training_base,
)


def test_training_mapping_protects_weights(tmp_path):
    path = tmp_path / "model.safetensors"
    path.write_bytes(b"fixture")
    files = {path.name: hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = dict(inference_base_sha256="q", processor_sha256="p", files=files)
    payload = dict(base_sha256="q", processor_sha256="p", behavior_condition="base")
    verify_training_base(tmp_path, manifest, payload)
    path.write_bytes(b"different")
    with pytest.raises(ValueError, match="shard"):
        verify_training_base(tmp_path, manifest, payload)


def test_frozen_processor_and_vision(record_property):
    from scripts.train_sceneexpert_dpo import _load_processor
    from PIL import Image

    path = Path("/mnt/afs/task3_2/share_model/Qwen/Qwen3.8-27B")
    fixture = Path(
        "tmp/sceneexpert_loop/pi_v11_110a553_tnOEpfsJ/controls/fork/fixed_cpu_fixture_only.jsonl"
    )
    if not path.is_dir() or not fixture.is_file():
        pytest.skip("requires the exposed 407 fixture and the local target processor")
    processor = _load_processor(
        {"model": {"multimodal": True, "trust_remote_code": False}}, str(path)
    )
    digest = processor_digest(path)
    record_property("processor_sha256", digest)
    x = json.loads(fixture.read_text().splitlines()[0])
    for side, n in (("chosen", 103), ("rejected", 97)):
        data = encode_response(
            processor,
            dict(
                prompt=x["prompt"],
                tools=x["tools"],
                assistant=x[side][0],
                chat_template_kwargs={"enable_thinking": False},
            ),
        )
        assert int((data["labels"] != -100).sum()) == n
        assert (data["labels"][0, :20219] == -100).all()
        assert data["labels"][0, 20219] != -100
        assert data["labels"][0, -2:].tolist() == [
            processor.tokenizer.eos_token_id,
            -100,
        ]
    buf = io.BytesIO()
    Image.new("RGB", (64, 64)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    data = encode_response(
        processor,
        dict(
            prompt=[
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": url}},
                        {"type": "text", "text": "Observe the room."},
                    ],
                }
            ],
            tools=[],
            assistant={"role": "assistant", "content": "Done."},
            chat_template_kwargs={"enable_thinking": False},
        ),
    )
    assert "pixel_values" in data and int((data["labels"] != -100).sum()) == 3


def test_cpu_adapter_round_trip(tmp_path, record_property):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from peft import LoraConfig, get_peft_model, PeftModel

    torch.manual_seed(42)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_hidden_layers=1,
        intermediate_size=32,
    )
    model = LlamaForCausalLM(config).eval()
    weights = {k: t.detach().clone() for k, t in model.state_dict().items()}
    inputs = torch.tensor([[1, 4, 7]])
    with torch.no_grad():
        base = model(inputs).logits.clone()
    adapter = get_peft_model(
        model,
        LoraConfig(r=2, lora_alpha=4, target_modules=["v_proj"], task_type="CAUSAL_LM"),
    ).eval()
    with torch.no_grad():
        for name, param in adapter.named_parameters():
            if "lora_B" in name:
                param.fill_(0.2)
        expected = adapter(inputs).logits.clone()
    adapter.save_pretrained(tmp_path)
    replica = LlamaForCausalLM(config)
    replica.load_state_dict(weights)
    restored = PeftModel.from_pretrained(replica, tmp_path).eval()
    with torch.no_grad():
        actual = restored(inputs).logits
    record_property("max_base_logit_delta", (base - expected).abs().max().item())
    record_property("max_reload_logit_error", (actual - expected).abs().max().item())
    assert torch.equal(actual, expected) and not torch.equal(actual, base)
