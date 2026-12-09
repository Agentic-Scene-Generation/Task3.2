"""CPU-only engineering acceptance against immutable TRAIN fixtures in the project AFS."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path
from time import monotonic
from types import SimpleNamespace
from unittest.mock import patch

from scenesmith.scene_expert.prospective_sources import EVIDENCE, training_sources


class OfflineService:
    """Adapter for unused render/decomposition servers during a fixed keep call."""

    _gpu_id = None

    def __init__(self, *args, **kwargs):
        pass

    def start(self):
        pass

    def wait_until_ready(self, *args, **kwargs):
        pass

    def get_client(self):
        return SimpleNamespace()

    def is_running(self):
        return False


def readonly_replay(root: Path, out: Path) -> list[dict]:
    from scenesmith.scene_expert.slow_memory.paired import digest, write_json
    from scenesmith.scene_expert.slow_memory.paired_runtime import json_value
    from scenesmith.scene_expert.slow_memory.paired_scoring import score_raw_candidate

    path = root / EVIDENCE / "audit_ext_states.py"
    spec = importlib.util.spec_from_file_location("pi_native_train_audit", path)
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    def twice(scene, cfg):
        before = digest(json_value(scene.to_state_dict()))
        first, proof = score_raw_candidate(scene, cfg)
        second, other = score_raw_candidate(scene, cfg)
        if (before != digest(json_value(scene.to_state_dict()))
                or before != proof["raw_state_sha256"] or before != other["raw_state_sha256"]
                or first["results"] != second["results"]
                or proof["physics_sha256"] != other["physics_sha256"]):
            raise ValueError("native double scoring changed state or endpoint")
        return first, proof

    with patch.object(audit, "score_raw_candidate", twice):
        rows = [audit.inspect(137, 166), audit.inspect(105, 187)]
    write_json(out / "readonly.json", rows)
    if any(r["status"] != "rescored" or not r["original_recorded_raw_match"]
           or not r["comparison"]["rotation_only_equivalent"] for r in rows):
        raise ValueError("historical score regression")
    return [dict(id=r["id"], status=r["status"], collisions=r["collisions"]) for r in rows]


def bridge_pair(root: Path, source: Path, out: Path) -> dict:
    from omegaconf import OmegaConf
    from scenesmith.scene_expert.prospective_bridge import import_condition, observe_return
    from scenesmith.scene_expert.slow_memory.paired import write_json
    from scenesmith.furniture_agents import base_furniture_agent as base
    from scenesmith.furniture_agents.stateful_furniture_agent import StatefulFurnitureAgent
    from scenesmith.utils.logging import ConsoleLogger

    snapshot = root / ("outputs/slow_memory/qwen38_extended210_187/attempts/attempt_000/"
                       "runs/paired_initial/group_000/snapshot.json")
    buf = snapshot.read_bytes()
    config = json.loads(buf)
    results = {}
    for condition in ("near", "far"):
        dest = out / condition
        scene, lineage = import_condition(source, condition, dest)
        write_json(dest / "import.json", lineage)
        with ExitStack() as stack:
            for name in ("BlenderServer", "ConvexDecompositionServer"):
                stack.enter_context(patch.object(base, name, OfflineService))
            stack.enter_context(patch.object(base, "AssetManager", return_value=SimpleNamespace(
                articulated_client=None, materials_client=None)))
            stack.enter_context(patch.object(base, "VLMService", return_value=SimpleNamespace()))
            owner = StatefulFurnitureAgent(cfg=OmegaConf.create(config["cfg"]), logger=ConsoleLogger(dest),
                                           **config["constructor"])
            result = observe_return(owner, scene, dest)
            write_json(dest / "measurement.json", result)
        results[condition] = dict(access=result["access"]["label"], ring=result["ring"]["label"],
                                  collisions=len(result["physics"]["collisions"]), hard_valid=result["hard_valid"],
                                  core_rows=len(result["native_core_rows"]), original_load=result["original_task_load"])
    return dict(conditions=results, configuration_sha256=sha256(buf).hexdigest())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bridge", required=True, type=Path)
    args = parser.parse_args()
    root = Path.cwd()
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.environ.update(CUDA_VISIBLE_DEVICES="", OPENAI_BASE_URL="http://127.0.0.1:1/v1",
                      OPENAI_API_KEY="offline-fixture", OPENAI_AGENTS_DISABLE_TRACING="1")
    start = monotonic()
    result = dict(scope="CPU metrology and historical read-only scoring", formal_admissions=0)
    try:
        sources = training_sources(root)
        result["train_sources"] = {k: dict(preference_row=v["card"]["geometry_seed"]["row_index_0"],
                                           group_size=v["card"]["group"]["count"],
                                           calibration_row=v["calibration_parent"]["row_index_0"])
                                   for k, v in sources.items()}
        result["readonly"] = readonly_replay(root, out)
        result["bridge"] = bridge_pair(root, args.bridge.resolve(), out)
        conditions = result["bridge"]["conditions"]
        result["fixture_polarity_matched"] = (conditions["near"]["access"] == "fail"
                                             and conditions["far"]["access"] == "pass")
        result["status"] = "measured"
        result["next_stage"] = ("review_complete_context_protections" if result["fixture_polarity_matched"]
                                else "hold_at_fixture_measurement")
    except Exception as exc:
        result.update(status="blocked", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        result["seconds"] = round(monotonic() - start, 2)
        (out / "receipt.json").write_text(json.dumps(result, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
