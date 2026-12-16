"""Inference-only positive SDK control and negative identity tests. No GPU or remote APIs."""

import asyncio
import copy
import json
import os
import struct
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

from scenesmith.scene_expert.qwen4 import contract as q
from scenesmith.scene_expert.qwen4.audit import reconcile
from scenesmith.scene_expert.qwen4.probe import check_loop, images, sdk_loop
from scenesmith.scene_expert.qwen4.service import gateway, record
from scenesmith.scene_expert.routing_dispatch import CAPTURE_SCHEMA

# Two unmodified historical EEVEE renders for CPU wire checks only.
VIEW_PINS = [
    "a88f1a02c652edf69796a1b0e29444a6bf2c41b293ee4645feb69ba875ad0e3f",
    "1f2dd24da25e5325efdf38f7868d73e0c582206fa6c54f2a66a24e58d2f1268f",
]
RENDER_PIN = "02e8598ec1b608e31d89d9b81b667bf56a4e3dffc3d6b7163154c6ef69a2cb16"


class ContractTest(unittest.TestCase):
    def test_native_hydra_role_resolutions(self):
        from hydra import compose, initialize_config_dir
        from omegaconf import OmegaConf

        from scenesmith.scene_expert.config_utils import (
            resolve_component_flags,
            resolve_scene_expert_config,
        )
        from scenesmith.scene_expert.qwen4.audit import resolved_roles

        path = Path(__file__).resolve().parents[2] / "configurations"
        with (
            patch.dict(os.environ, {"SCENEEXPERT_MODEL_ID": q.ALIAS}),
            initialize_config_dir(config_dir=str(path), version_base=None),
        ):
            cfg = OmegaConf.to_container(
                compose(
                    config_name="config", overrides=["experiment=scene_rsi_community"]
                ),
                resolve=True,
            )
        se = resolve_scene_expert_config(cfg)
        flags = resolve_component_flags(cfg)
        resolved_roles(cfg, se, flags)
        for stage in q.STAGES:
            key = stage.removesuffix("_mounted") + "_agent"
            for group, role in (
                ("openai", "model"),
                ("session_memory", "summarization_model"),
            ):
                with (
                    patch.dict(cfg[key][group], {role: "unsloth/Qwen3.8-27B-GGUF"}),
                    self.assertRaises(ValueError),
                ):
                    resolved_roles(cfg, se, flags)
        with self.assertRaises(ValueError):
            resolved_roles(cfg, se, dict(flags, memory_writer=True))

    def test_old_approval_and_gpu_allocation_rejected(self):
        from scenesmith.scene_expert.qwen4.launch import admit

        resources = {
            "gpu_count": 1,
            "replicas": 1,
            "restarts": 0,
            "hard_limit_sec": 3600,
        }
        plan = dict(resources, phase="calibration", pair_id="q8_test")
        approval = {
            "scope": "q8_service_only",
            "approved": True,
            "training_authorized": False,
            "authorized_arms": ["base"],
            "reviewer": "offline",
            "plan_sha256": "0" * 64,
            "pair_id": "q8_test",
        }
        allocation = dict(
            resources, job_uid="fixture", worker_uid="cpu", plan_sha256="0" * 64
        )
        admit(plan, "0" * 64, approval, allocation)
        for change in (
            {"scope": "one_natural_train_first_visit"},
            {"approved": False},
            {"training_authorized": True},
            {"plan_sha256": "a" * 64},
        ):
            with self.assertRaises(ValueError):
                admit(plan, "0" * 64, {**approval, **change}, allocation)
        with self.assertRaises(ValueError):
            admit(plan, "0" * 64, approval, dict(allocation, gpu_count=2))

    def test_canonical_manifest(self):
        bundle = q.bundle()
        self.assertEqual(sum(p["size"] for p in bundle["parts"]), 49618160064)
        self.assertEqual(q.digest(bundle), q.BUNDLE_SHA)
        self.assertTrue(bundle["entry"].endswith("00001-of-00003.gguf"))

    def test_projection_missing_or_swapped_part(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            data = [
                struct.pack("<4sIQ", b"GGUF", 3, 0),
                b"weights_2",
                b"weights_3",
                b"proj",
            ]
            spec = {"entry": "0", "parts": []}
            for i, raw in enumerate(data):
                (root / str(i)).write_bytes(raw)
                spec["parts"].append(
                    {
                        "name": str(i),
                        "size": len(raw),
                        "sha256": q.sha(raw),
                        "role": "projection" if i == 3 else "model",
                    }
                )
            self.assertEqual(len(q.check_files(root, spec)), 4)
            for i in range(4):
                p = root / str(i)
                p.unlink()
                with self.assertRaises(ValueError):
                    q.check_files(root, spec)
                p.write_bytes(b"x" * len(data[i]))
                with self.assertRaises(ValueError):
                    q.check_files(root, spec)
                p.write_bytes(data[i])

    def test_legacy_service_alias_template_and_adapter(self):
        models = {"data": [{"id": q.ALIAS}]}
        props = {
            "chat_template": Path(__file__).with_name("qwen4_effective.jinja").read_bytes().decode(),
            "total_slots": 1,
            "modalities": {"vision": True},
            "default_generation_settings": {"n_ctx": 32768},
        }
        with self.subTest(runtime="b13358"):
            q.check_service(models, props, [])
            for bad in (
                {"chat_template": "old"},
                {"chat_template": props["chat_template"]+"\n"},
                {"chat_template": props["chat_template"]+" "},
                {"chat_template": props["chat_template"][:-1]},
                {"chat_template": props["chat_template"].replace("user","User",1)},
                {"modalities": {"vision": False}},
                {"default_generation_settings": {"n_ctx": 4096}},
            ):
                with self.assertRaises(ValueError):
                    q.check_service(models, {**props, **bad}, [])
            with self.assertRaises(ValueError):
                q.check_service(models, props, [{"id": 0, "scale": 0}])
            with self.assertRaises(ValueError):
                q.check_service(
                    {"data": [{"id": "unsloth/Qwen3.8-27B-GGUF"}]}, props, []
                )

    def test_every_role_and_override(self):
        for stage in q.STAGES:
            for role in (
                *q.TEAM,
                "global_planner",
                "scene_analyzer",
                "session_summary",
            ):
                request = dict(
                    model=q.ALIAS,
                    messages=[{}],
                    **q.chat_template_kwargs_from_effort(
                        q.effort(stage, role), q.ALIAS
                    ),
                )
                q.check_request(request, stage, role)
                for bad in [
                    {"model": "Qwen3.8"},
                    {"chat_template_kwargs": {}},
                    {"lora": []},
                    {"provider": {}},
                    {"stream": True},
                    {"enable_thinking": True},
                ]:
                    with self.assertRaises(ValueError):
                        q.check_request({**request, **bad}, stage, role)
        with self.assertRaises(ValueError):
            q.effort("scene", "memory_writer")

    def test_mixed_pair(self):
        session = q.identity("a" * 32, "b" * 64)
        left = {
            "identity": session,
            "request_id": "1" * 32,
            "observation_sha256": "2" * 64,
        }
        right = dict(left, request_id="3" * 32)
        q.verify_pair(left, right, session)
        for key in (
            "alias",
            "session",
            "adapter",
            "quant",
            "template_sha256",
            "bundle_sha256",
            "plan_sha256",
            "training_eligible",
        ):
            with self.assertRaises(ValueError):
                q.verify_pair(
                    left, dict(right, identity={**session, key: "different"}), session
                )
        with self.assertRaises(ValueError):
            q.verify_pair(left, left, session)

    def test_real_sdk_offline_tool_loop(self):
        folder = os.environ.get("Q8_CPU_VIEWS")
        urls = (
            images(Path(folder), RENDER_PIN, VIEW_PINS)
            if folder
            else ["data:image/png;base64," + s for s in ("dG9w", "c2lkZQ==")]
        )
        exchanges = []
        verification = []

        def reply(request):
            raw = json.loads(request.content)
            call = {
                "id": "call_two_views",
                "type": "function",
                "function": {"name": "verify_views", "arguments": '{"top":0,"side":1}'},
            }
            message = (
                {"role": "assistant", "content": None, "tool_calls": [call]}
                if not exchanges
                else {"role": "assistant", "content": "Recheck clearance."}
            )
            body = {
                "id": f"chatcmpl-{len(exchanges)}",
                "model": q.ALIAS,
                "object": "chat.completion",
                "created": 1,
                "choices": [
                    {
                        "index": 0,
                        "message": message,
                        "finish_reason": "stop" if exchanges else "tool_calls",
                    }
                ],
            }
            exchanges.append((raw, body))
            return httpx.Response(200, json=body)

        with (
            tempfile.TemporaryDirectory() as tmp,
            httpx.Client(
                base_url="http://127.0.0.1:8001", transport=httpx.MockTransport(reply)
            ) as client,
        ):
            output = Path(tmp).resolve()
            session = q.identity("1" * 32, "2" * 64)
            launch = {
                "schema_version": q.SCHEMA,
                "arm": "base",
                "job_uid": "offline",
                "worker_uid": "cpu",
                "identity": session,
                "plan_sha256": session["plan_sha256"],
                "dispatch_capture": {
                    "schema_version": CAPTURE_SCHEMA,
                    "cases_by_scene": {"scene_000": "calibration"},
                },
            }
            with gateway(
                output, "calibration", session, client, lambda: verification.append(1)
            ) as endpoint:
                record(
                    output / "policy_run_receipt.json", dict(launch, endpoint=endpoint)
                )
                with patch.dict(
                    os.environ,
                    {
                        "SCENEEXPERT_ROUTING_CAPTURE_ROOT": str(output),
                        "OPENAI_AGENTS_DISABLE_TRACING": "1",
                    },
                ):
                    history = [
                        {
                            "role": "user",
                            "content": "Preserve the existing layout. " * 200,
                        },
                        {"role": "assistant", "content": "Understood."},
                    ]
                    asyncio.run(
                        sdk_loop(
                            output, endpoint, urls, history, "Review these views.", 0
                        )
                    )
            self.assertEqual(len(verification), 4)
            report = reconcile(output, "calibration", session)
            self.assertEqual((report["requests"], report["decisions"]), (2, 1))
            broken = copy.deepcopy(exchanges)
            tool = broken[1][0]["messages"][-1]
            tool["tool_call_id"] = "different"
            with self.assertRaises(ValueError):
                check_loop(broken, urls, tool["content"], "Recheck clearance.")
            with self.assertRaises(ValueError):
                reconcile(output, "calibration", q.identity("3" * 32, "2" * 64))
