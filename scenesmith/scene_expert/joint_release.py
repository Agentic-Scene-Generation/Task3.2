"""Link a SceneRSI text-start release to training, frozen memory and native serving."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scenesmith.scene_expert.model_routing import FURNITURE_INITIAL_SDK_SCOPE, is_sha256
from scenesmith.scene_expert.replay_provenance import bound_json, inside
from scenesmith.scene_expert.slow_memory.paired import digest


def file_hash(path: Path) -> str:
    with path.open("rb") as stream:
        h = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
        return h.hexdigest()


def train_lineage(path: Path) -> list[dict]:
    """Keep exact training rows and the two executed decision references."""
    rows = []
    for line in path.read_bytes().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        rows.append(
            {
                k: row[k]
                for k in (
                    "pair_id",
                    "context_hash",
                    "leakage_group",
                    "chosen_trajectory_id",
                    "rejected_trajectory_id",
                )
            }
            | {
                "row_sha256": hashlib.sha256(line).hexdigest(),
                "native_originals": row["provenance"].get("native_originals", {}),
            }
        )
    return rows


def checkpoint_files(directory: Path) -> dict:
    """Fingerprint the local Hugging Face checkpoint actually passed to the trainer."""
    if not directory.is_dir() or not (directory / "config.json").is_file():
        raise ValueError(
            "SceneRSI release training needs an explicit local base checkpoint"
        )
    weights = sorted(directory.glob("*.safetensors"))
    if not weights:
        raise ValueError("no local safetensors in base checkpoint")
    files = [
        directory / "config.json",
        *weights,
        *sorted(directory.glob("*.safetensors.index.json")),
    ]
    return {p.name: file_hash(p) for p in files}


def audit_split_rows(
    path: Path, split: str, targets: list[dict], *, official_rows: dict
) -> int:
    """Check every exposed row against every member of the frozen evaluation cohort."""
    from scenesmith.scene_expert.replay_provenance import overlaps_target
    from scenesmith.scene_expert.group_census import row_sha256

    count = 0
    for line_no, line in enumerate(path.read_bytes().splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        binding = row.get("provenance", {}).get("roster_binding") or {}
        family = binding.get("family")
        number = binding.get("dataset_task_id")
        if (
            not all(
                isinstance(binding.get(k), str) and binding[k].strip()
                for k in ("family", "namespace", "task_id")
            )
            or type(number) is not int
            or number <= 0
            or not is_sha256(binding.get("raw_row_sha256"))
            or family != row.get("leakage_group")
            or binding["task_id"] != row.get("task_id")
            or binding.get("split") != split
        ):
            raise ValueError(
                f"{split} row {line_no}: missing or inconsistent roster identity"
            )
        source = dict(binding, case_id=number, family=family.strip().casefold())
        prompt_sha = None
        if binding["namespace"] == "sceneeval500":
            original = official_rows.get(str(number))
            if original is None or row_sha256(original) != binding["raw_row_sha256"]:
                raise ValueError(
                    f"{split} row {line_no}: official row identity differs"
                )
            prompt_sha = hashlib.sha256(original["Description"].encode()).hexdigest()
        for target in targets:
            if prompt_sha == target["prompt_sha256"] or overlaps_target(
                source, target["family"].strip().casefold(), target
            ):
                raise ValueError(
                    f"{split} row {line_no} overlaps evaluation family {target['family']} "
                    f"or task {target['namespace']}/{target['case_id']} ({target['raw_row_sha256']})"
                )
        count += 1
    return count


def validate_release(root: Path, plan: dict, runtime: dict, *, live=False) -> dict:
    """Validate reviewed conversion lineage before routing the release through C/D."""
    from scenesmith.scene_expert.bank_admission import (
        _held_out_targets,
        verify_bank_bytes,
    )

    release = bound_json(root, plan["scene_rsi_release"], "SceneRSI release")
    if (
        release.get("schema_version") != "sceneexpert.joint_release.v1"
        or plan["contrast"] != "C-D"
        or plan["start_mode"] != "text"
        or plan["dataset_namespace"] != "sceneeval500"
        or plan.get("adapter_intervention_scope") != FURNITURE_INITIAL_SDK_SCOPE
    ):
        raise ValueError(
            "release requires the reviewed text-start role-scoped policy pair"
        )
    train = bound_json(root, release["training"], "training manifest")
    conversion = bound_json(root, release["conversion"], "reviewed GGUF conversion")
    base = runtime["base_model_sha256"]
    adapter = runtime["adapter_route"]["adapter_sha256"]
    weights = train.get("adapter_files") or {}
    pairs = train.get("selected_train_pairs") or []
    if (
        train.get("training_profile") != "full"
        or train["completion"].get("completed") is not True
        or not train.get("promotion_gate", {}).get("promotable")
        or not train.get("training_base_files")
        or not all(is_sha256(v) for v in train["training_base_files"].values())
        or not is_sha256(weights.get("adapter_model.safetensors"))
        or not is_sha256(weights.get("adapter_config.json"))
        or not pairs
        or len({p["pair_id"] for p in pairs}) != len(pairs)
        or any(set(p["native_originals"]) != {"chosen", "rejected"} for p in pairs)
    ):
        raise ValueError("release lacks qualified training provenance")
    train_rows = inside(root, release["train_rows"]["path"])
    if (
        file_hash(train_rows) != release["train_rows"]["sha256"]
        or train["dataset_snapshot"].get("train.jsonl")
        != release["train_rows"]["sha256"]
        or train_lineage(train_rows) != pairs
    ):
        raise ValueError("release pairs differ from the selected training rows")
    cohort = bound_json(root, plan["cohort_manifest"], "frozen evaluation cohort")
    from scenesmith.scene_expert.policy_pair import _rows, _verified_file

    official = _rows(_verified_file(root, plan["original_csv"]))
    targets = _held_out_targets(root, plan, cohort, original=official)
    audit_split_rows(train_rows, "train", targets, official_rows=official)
    # Final confirmation also excludes validation exposures, regardless of whether
    # the trainer reports selecting its last checkpoint or a validation optimum.
    if cohort["phase"] == "confirmation" and train["dataset_snapshot"].get(
        "validation.jsonl"
    ):
        ref = release.get("validation_rows") or {}
        if ref.get("sha256") != train["dataset_snapshot"]["validation.jsonl"]:
            raise ValueError(
                "final confirmation requires the frozen validation exposure rows"
            )
        from scenesmith.scene_expert.replay_provenance import bound_file

        audit_split_rows(
            bound_file(root, ref, "validation exposure"),
            "validation",
            targets,
            official_rows=official,
        )
    if (
        conversion.get("input_base_files") != train["training_base_files"]
        or conversion.get("input_adapter_files") != weights
        or conversion.get("training_manifest_sha256") != release["training"]["sha256"]
        or conversion.get("output_base_sha256") != base
        or conversion.get("output_adapter_sha256") != adapter
    ):
        raise ValueError("serving artifacts differ from reviewed training conversion")
    for k in ("converter", "conversion_log"):
        from scenesmith.scene_expert.replay_provenance import bound_file

        bound_file(root, conversion[k], k)
    if runtime["adapter_route"].get("upstream") != runtime["base_endpoint"]:
        raise ValueError("adapter router lacks the frozen backend binding")
    if release["memory_sha256"] != plan["memory_sha256"]:
        raise ValueError("release memory revision mismatch")
    verify_bank_bytes(inside(root, plan["memory_dir"]), release["memory_sha256"])
    if (
        runtime.get("base_endpoint")
        != f"http://127.0.0.1:{release['service']['port']}/v1"
    ):
        raise ValueError("worker socket differs from the approved base endpoint")
    if live:
        verify_loaded_service(root, release["service"], base, adapter)
    return {
        "release_sha256": plan["scene_rsi_release"]["sha256"],
        "training_sha256": release["training"]["sha256"],
        "pair_count": len(pairs),
        "memory_snapshot": digest(release["memory_sha256"]),
    }


def _worker_maps_checkpoint(path: Path, pid: int) -> bool:
    """Compare kernel mapping identities in the same namespace on overlay and AFS."""
    import ctypes
    import mmap

    with (
        path.open("rb") as checkpoint,
        mmap.mmap(checkpoint.fileno(), 1, access=mmap.ACCESS_COPY) as probe,
    ):
        address = ctypes.addressof(ctypes.c_char.from_buffer(probe))
        for line in Path("/proc/self/maps").read_text().splitlines():
            fields = line.split(maxsplit=5)
            start, end = (int(n, 16) for n in fields[0].split("-"))
            if start <= address < end and int(fields[4]) != 0:
                identity = fields[3:5]  # device and inode from the mapped filesystem
                return any(
                    row.split(maxsplit=5)[3:5] == identity
                    for row in Path(f"/proc/{pid}/maps").read_text().splitlines()
                )
    return False


def verify_loaded_service(root, service, base_sha, adapter_sha):
    """Support a local llama.cpp worker with mmap and a readable adapter inventory."""
    import os
    import psutil
    import time
    from urllib.request import build_opener, ProxyHandler

    port = service["port"]
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("invalid worker port")
    owners = {
        c.pid
        for c in psutil.net_connections(kind="inet")
        if c.status == "LISTEN"
        and c.laddr.port == port
        and c.laddr.ip in ("127.0.0.1", "0.0.0.0", "::", "::1")
    }
    if len(owners) != 1 or None in owners:
        raise ValueError("serving socket has no unique visible local process")
    proc = psutil.Process(owners.pop())
    base_path = inside(root, service["base_path"])
    adapter_path = inside(root, service["adapter_path"])
    if not any(
        c.status == "LISTEN"
        and c.laddr.port == port
        and c.laddr.ip in ("127.0.0.1", "0.0.0.0", "::", "::1")
        for c in (getattr(proc, "net_connections", None) or proc.connections)(
            kind="inet"
        )
    ):
        raise ValueError("worker does not own serving socket")
    # Verify the device/inode of the live mapped base, not just its pathname.
    # Linux /proc/stat btime is rounded to whole seconds. Compare file times
    # against a conservative lower bound from the high-resolution boot clock.
    process_stat = Path(f"/proc/{proc.pid}/stat").read_text().rsplit(")", 1)[1].split()
    boot_epoch = time.time() - time.clock_gettime(time.CLOCK_BOOTTIME)
    start_lower_bound = boot_epoch + int(process_stat[19]) / os.sysconf("SC_CLK_TCK")
    paths = (base_path, adapter_path)
    staged = [path.stat() for path in paths]
    if max(info.st_ctime for info in staged) >= start_lower_bound:
        raise ValueError("worker predates the current model files")
    if not _worker_maps_checkpoint(base_path, proc.pid):
        raise ValueError("base checkpoint is not mapped by the serving process")
    local = build_opener(ProxyHandler({}))
    with local.open(f"http://127.0.0.1:{port}/lora-adapters", timeout=5) as reply:
        inventory = json.load(reply)
    if (
        len(inventory) != 1
        or Path(inventory[0]["path"]).resolve() != adapter_path
        or inventory[0].get("id") != 0
        or inventory[0].get("scale") != 0
    ):
        raise ValueError("live adapter inventory differs")
    if file_hash(base_path) != base_sha or file_hash(adapter_path) != adapter_sha:
        raise ValueError("loaded checkpoint bytes differ from release")
    for path, before in zip(paths, staged):
        after = path.stat()
        if (
            not os.path.samestat(before, after)
            or before.st_ctime_ns != after.st_ctime_ns
        ):
            raise ValueError("model file changed during release verification")
