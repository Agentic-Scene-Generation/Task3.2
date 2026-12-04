"""Review archives preserve evidence, bound transfers and never alter source runs."""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import subprocess
import sys
import tarfile
from pathlib import Path

import pytest

from scenesmith.scene_expert.review_package import MIB, package_results, verify_package
from tests.unit.test_native_completion import _final_view_fixture

ROOT = Path(__file__).resolve().parents[2]
RUN = "qwen38_initial_pairs_007"
RESULTS = f"outputs/slow_memory/{RUN}"
LOGS = f"tmp/acp_logs/{RUN}"


def _write(root: Path, relative: str, data: bytes = b"{}\n") -> Path:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def _bundle(root: Path, **kwargs: object) -> tuple[dict, dict, dict[str, bytes]]:
    summary = package_results(
        project_root=root, run_id=RUN, output=root / "review.tar.gz", **kwargs
    )
    with tarfile.open(summary["archive"], "r:gz") as archive:
        content = {
            item.name.removeprefix(f"{RUN}_review/"): archive.extractfile(item).read()
            for item in archive.getmembers()
        }
    return summary, json.loads(content["_package/manifest.json"]), content


def test_original_layout_evidence_and_source_bytes_are_preserved(
    tmp_path: Path,
) -> None:
    pair = f"{RESULTS}/runs/paired_initial"
    keep = [
        f"{pair}/pair_audit.json",
        f"{pair}/group_1/snapshot.json",
        f"{pair}/group_1/A/raw_state.json",
        f"{pair}/group_1/A/report.json",
        f"{pair}/group_1/A/first_request.json",
        f"{pair}/group_1/B/failure.json",
        f"{pair}/group_1/B/tool_execution_failure.json",
        f"{pair}/group_1/A/slow_memory/trajectories.jsonl",
        f"{pair}/group_1/A/slow_memory/media/tool.png",
        f"{pair}/dpo/images/input.jpg",
        f"{pair}/dpo/all.jsonl",
        f"{RESULTS}/memory/skills.jsonl",
        f"{RESULTS}/runs/metrics/summary.csv",
        f"{LOGS}/llama_qwen38_27b.log",
    ]
    for name in keep:
        _write(tmp_path, name, name.encode())
    omit = [
        f"{pair}/group_1/input_scene/asset.obj",
        f"{pair}/group_1/A/raw_scene/asset.glb",
        f"{pair}/group_1/B/scene/asset.png",
        f"{pair}/group_1/A/candidate_payload.json",
        f"{RESULTS}/runs/session.db",
        f"{RESULTS}/model.gguf",
        f"{RESULTS}/cache/__pycache__/code.pyc",
        f"{RESULTS}/runs/render/texture.png",
    ]
    for name in omit:
        _write(tmp_path, name, b"unnecessary payload")
    before = {name: (tmp_path / name).read_bytes() for name in keep + omit}
    summary, manifest, content = _bundle(tmp_path)
    assert set(content) == {*keep, "_package/manifest.json", "_package/README.txt"}
    for name, data in before.items():
        assert (tmp_path / name).read_bytes() == data
        if name in keep:
            assert content[name] == data
    assert manifest["full_pair_reaudit_available"] is False
    assert manifest["experiment_verdict_recomputed"] is False
    assert verify_package(Path(summary["archive"]))["integrity_verified"] is True
    digest = hashlib.sha256(Path(summary["archive"]).read_bytes()).hexdigest()
    assert Path(summary["checksum"]).read_text().split()[0] == digest


@pytest.mark.parametrize("finalized", [False, True])
def test_pair_snapshot_reports_missing_end_markers_without_claiming_success(
    tmp_path: Path, finalized: bool
) -> None:
    pair = f"{RESULTS}/runs/paired_initial"
    _write(tmp_path, f"{pair}/group_000/status.json", b'{"status":"completed"}')
    if finalized:
        # Failed exits still count as end markers, never as a successful run.
        _write(tmp_path, f"{pair}/pair_audit.json", b'{"status":"execution_failed"}')
        _write(tmp_path, f"{pair}/exit_status.env", b"pair_audit_exit=2\n")
        _write(
            tmp_path,
            f"{RESULTS}/runs/collection/collection_exit_status.env",
            b"exit_code=2\n",
        )
        _write(tmp_path, f"{LOGS}/exit_status.env", b"exit_code=2\n")
    summary, manifest, _ = _bundle(tmp_path)
    end = manifest["finalization"]
    assert summary["finalization"] == end
    assert end["mode"] == "initial_pair_collection"
    assert end["process_state"] == "unknown"
    assert end["success_verified"] is False
    assert end["state"] == (
        "finalization_markers_present" if finalized else "finalization_markers_missing"
    )
    assert len(end["missing_from_package"]) == (0 if finalized else 4)
    assert (
        "finalization_not_established_by_package" in manifest["warnings"]
    ) is not finalized


def test_interrupted_training_is_classified_with_missing_final_manifest(tmp_path: Path):
    _write(tmp_path, f"{RESULTS}/effective_config.json")
    _write(tmp_path, f"{RESULTS}/exit_status.env", b"exit_code=0\n")
    summary, manifest, _ = _bundle(tmp_path)
    assert summary['finalization']['mode'] == 'dpo_training'
    assert summary['finalization']['state'] == 'finalization_markers_missing'
    assert f"{RESULTS}/training_manifest.json" in manifest['finalization']['missing_from_package']


@pytest.mark.parametrize("finalized", [False, True])
def test_policy_diagnostic_finalization_is_independent_of_training(tmp_path: Path, finalized: bool):
    _write(tmp_path, f"{RESULTS}/diagnostic_preflight.json")
    _write(tmp_path, f"{RESULTS}/exit_status.env", b"diagnostic_exit_code=0\n")
    if finalized:
        _write(tmp_path, f"{RESULTS}/policy_diagnostics.json", b'{"completed":true}')
    summary, manifest, _ = _bundle(tmp_path)
    assert summary["finalization"]["mode"] == "dpo_policy_diagnostic"
    assert summary["finalization"]["state"] == (
        "finalization_markers_present" if finalized else "finalization_markers_missing"
    )
    assert manifest["finalization"]["success_verified"] is False


@pytest.mark.parametrize("mode", ["rescore", "audit"])
def test_short_jobs_do_not_require_collection_end_markers(tmp_path: Path, mode: str):
    pair = f"{RESULTS}/runs/paired_initial"
    _write(tmp_path, f"{pair}/pair_audit.json")
    _write(tmp_path, f"{LOGS}/exit_status.env", b"exit_code=0\n")
    marker = (
        "rescore_status.json" if mode == "rescore" else "audit_code_provenance.json"
    )
    _write(tmp_path, f"{pair}/{marker}")
    _, manifest, _ = _bundle(tmp_path)
    assert manifest["finalization"]["state"] == "finalization_markers_present"
    assert not manifest["finalization"]["missing_from_package"]
    assert manifest["finalization"]["success_verified"] is False


def test_campaign_keeps_service_logs_under_original_project_paths(tmp_path: Path):
    _write(tmp_path, f"{RESULTS}/campaign.json")
    _write(tmp_path, f"{RESULTS}/campaign_audit.json")
    _write(tmp_path, f"{RESULTS}/campaign_exit_status.env", b"exit_code=0\n")
    service = f"tmp/acp_logs/{RUN}_attempt_003/llama.log"
    _write(tmp_path, service, b"model service diagnostics")
    media = f"{RESULTS}/datasets/verified_relative_v1/images/context.png"
    _write(tmp_path, media, b"test media bytes")
    _write(
        tmp_path,
        f"{RESULTS}/attempts/attempt_003/runs/paired_initial/group_000/A/raw_scene/model.obj",
    )
    _, manifest, content = _bundle(tmp_path)
    assert service in content
    assert media in content
    assert manifest["finalization"]["mode"] == "sceneeval_campaign"
    assert manifest["finalization"]["state"] == "finalization_markers_present"
    assert all(not name.endswith(".obj") for name in content)


def test_campaign_budget_keeps_late_attempt_summaries_before_early_payloads(tmp_path):
    early = f"{RESULTS}/attempts/attempt_001/payload.json"
    late = f"{RESULTS}/attempts/attempt_006/runs/metrics/run_metrics.json"
    failure = f"{RESULTS}/attempts/attempt_006/failure.json"
    status = f"{LOGS}/late/workflow_exit_status.env"
    log = f"{LOGS}/late/collection.log"
    _write(tmp_path, early, b"x" * 150)
    for name in (late, failure, status, log):
        _write(tmp_path, name, b"a" * 20)
    summary, manifest, content = _bundle(tmp_path, max_total_bytes=100)
    assert all(name in content for name in (late, failure, status, log))
    assert early not in content
    assert summary["selected_bytes"] == 80
    assert any(row["path"] == early for row in manifest["omitted"])


def test_intermediate_campaign_audit_is_not_a_finalization_marker(tmp_path: Path):
    _write(tmp_path, f"{RESULTS}/campaign.json")
    _write(tmp_path, f"{RESULTS}/campaign_audit.json")
    _, manifest, _ = _bundle(tmp_path)
    assert manifest["finalization"]["state"] == "finalization_markers_missing"
    assert manifest["finalization"]["success_verified"] is False


def test_identical_latest_run_is_deduplicated_only_against_archived_bytes(
    tmp_path: Path,
) -> None:
    hydra = f"{RESULTS}/runs/hydra"
    latest = f"{RESULTS}/runs/latest-run"
    for directory in (hydra, latest):
        _write(tmp_path, f"{directory}/same.json", b"same")
        _write(tmp_path, f"{directory}/huge.json", b"x" * 100)
    _write(tmp_path, f"{hydra}/changed.json", b"old")
    _write(tmp_path, f"{latest}/changed.json", b"new")
    _, manifest, content = _bundle(tmp_path, max_file_bytes=32)
    assert f"{latest}/same.json" not in content
    assert content[f"{hydra}/same.json"] == b"same"
    assert content[f"{latest}/changed.json"] == b"new"
    reasons = {row["path"]: row["reason"] for row in manifest["omitted"]}
    assert reasons[f"{latest}/same.json"] == "identical_latest_run_copy"
    assert reasons[f"{latest}/huge.json"] == "per_file_limit"


def test_counterpart_outside_selected_roots_does_not_discard_latest_copy(
    tmp_path: Path,
) -> None:
    for name in ("hydra", "latest-run"):
        _write(tmp_path, f"{RESULTS}/runs/{name}/audit.json", b"audit")
    _, _, content = _bundle(
        tmp_path, collection_root=tmp_path / RESULTS / "runs/latest-run"
    )
    assert content[f"{RESULTS}/runs/latest-run/audit.json"] == b"audit"


def test_log_excerpts_are_explicit_and_limits_have_omission_records(
    tmp_path: Path,
) -> None:
    _write(tmp_path, f"{RESULTS}/pair_audit.json")
    _write(tmp_path, f"{RESULTS}/oversized.json", b"x" * 1024)
    _write(tmp_path, f"{LOGS}/terminal.log", b"START\n" + b"m" * MIB + b"\nCRASH END")
    summary, manifest, content = _bundle(tmp_path, max_file_bytes=100)
    assert f"{LOGS}/terminal.log" not in content
    excerpt = content[f"_package/log_excerpts/{LOGS}/terminal.log.excerpt.txt"]
    assert b"byte ranges" in excerpt and b"START" in excerpt and b"CRASH END" in excerpt
    assert len(excerpt) < 321 * 1024
    assert summary["warnings"]
    assert any(row["reason"] == "per_file_limit" for row in manifest["omitted"])


def test_total_budget_prioritizes_structured_evidence_and_records_missing_logs(
    tmp_path: Path,
) -> None:
    _write(tmp_path, f"{RESULTS}/report.json", b"1" * 70)
    _write(tmp_path, f"{RESULTS}/terminal.log", b"2" * 60)
    summary, manifest, content = _bundle(tmp_path, max_total_bytes=100)
    assert summary["selected_bytes"] <= 100
    assert f"{RESULTS}/report.json" in content
    assert f"{RESULTS}/terminal.log" not in content
    assert "total_size_limit_reached" in summary["warnings"]
    assert any(
        warning.startswith("source_missing:") for warning in manifest["warnings"]
    )


def test_logs_only_startup_failure_can_be_packaged(tmp_path: Path) -> None:
    _write(tmp_path, f"{LOGS}/terminal.log", b"preflight failed")
    _, manifest, content = _bundle(tmp_path)
    assert content[f"{LOGS}/terminal.log"] == b"preflight failed"
    assert f"source_missing: {RESULTS}" in manifest["warnings"]


def test_symlinks_are_never_followed(tmp_path: Path) -> None:
    _write(tmp_path, f"{RESULTS}/audit.json")
    external = _write(tmp_path, "outside/secrets.json", b"outside")
    try:
        (tmp_path / RESULTS / "file.json").symlink_to(external)
        (tmp_path / RESULTS / "cycle").symlink_to(
            tmp_path / RESULTS, target_is_directory=True
        )
    except OSError:
        pytest.skip("Symlink creation is unavailable")
    _, manifest, content = _bundle(tmp_path)
    assert all(b"outside" != value for value in content.values())
    assert {row["reason"] for row in manifest["omitted"]} >= {
        "symlink_or_special_file",
        "symlink_not_followed",
    }


@pytest.mark.parametrize("existing", ["review.tar.gz", "review.tar.gz.sha256"])
def test_preexisting_packages_are_not_overwritten(
    tmp_path: Path, existing: str
) -> None:
    _write(tmp_path, f"{RESULTS}/audit.json")
    original = _write(tmp_path, existing, b"keep")
    with pytest.raises(FileExistsError):
        _bundle(tmp_path)
    assert original.read_bytes() == b"keep"


def test_exclusive_creation_race_never_deletes_another_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, f"{RESULTS}/audit.json")
    open_file = Path.open
    output = tmp_path / "review.tar.gz"

    def racing_open(path: Path, mode: str = "r", *args: object, **kwargs: object):
        if path == output and mode == "xb":
            with open_file(path, "wb") as stream:
                stream.write(b"another invocation")
            raise FileExistsError("concurrent output")
        return open_file(path, mode, *args, **kwargs)

    monkeypatch.setattr(Path, "open", racing_open)
    with pytest.raises(FileExistsError):
        _bundle(tmp_path)
    assert output.read_bytes() == b"another invocation"


def test_changed_sources_abort_and_remove_only_owned_archive(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _write(tmp_path, f"{RESULTS}/audit.json")
    read_bytes = Path.read_bytes

    def changing_read(path: Path) -> bytes:
        data = read_bytes(path)
        if path == source:
            path.write_bytes(b"new live result")
        return data

    monkeypatch.setattr(Path, "read_bytes", changing_read)
    with pytest.raises(ValueError, match="source changed"):
        _bundle(tmp_path)
    assert not (tmp_path / "review.tar.gz").exists()
    assert source.read_text() == "new live result"


@pytest.mark.parametrize("tamper", ["bytes", "extra", "unsafe", "duplicate"])
def test_integrity_verifier_rejects_tampered_archives(
    tmp_path: Path, tamper: str
) -> None:
    source_key = f"{RESULTS}/audit.json"
    _write(tmp_path, source_key, b"true")
    _, _, content = _bundle(tmp_path)
    if tamper == "bytes":
        content[source_key] = b"fake"
    elif tamper == "extra":
        content["extra.json"] = b"{}"
    elif tamper == "unsafe":
        content["../escape.json"] = b"{}"
    elif tamper == "duplicate":
        manifest = json.loads(content["_package/manifest.json"])
        manifest["included"].append(manifest["included"][0])
        content["_package/manifest.json"] = json.dumps(manifest).encode()
    output = tmp_path / "tampered.tar.gz"
    with tarfile.open(output, "w:gz") as archive:
        for name, data in content.items():
            item = tarfile.TarInfo(f"{RUN}_review/{name}")
            item.size = len(data)
            archive.addfile(item, io.BytesIO(data))
    with pytest.raises(ValueError):
        verify_package(output)


def test_cli_runs_without_any_installed_packages(tmp_path: Path) -> None:
    _write(tmp_path, f"{RESULTS}/audit.json")
    output = tmp_path / "review.tar.gz"
    command = [
        sys.executable,
        "-S",
        str(ROOT / "scripts/package_sceneexpert_results.py"),
    ]
    result = subprocess.run(
        command
        + ["--project-root", str(tmp_path), "--run-id", RUN, "--output", str(output)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    verified = subprocess.run(
        command + ["--verify", str(output)], capture_output=True, text=True, check=False
    )
    assert verified.returncode == 0, verified.stderr
    assert json.loads(verified.stdout)["integrity_verified"] is True


def test_acp_packaging_wrapper_uses_explicit_roots_and_requires_no_gpu(
    tmp_path: Path,
) -> None:
    git_bash = Path("C:/Program Files/Git/bin/bash.exe")
    bash = (
        str(git_bash)
        if os.name == "nt" and git_bash.is_file()
        else shutil.which("bash")
    )
    if not bash:
        pytest.skip("Bash is required")

    def shell_path(path: Path) -> str:
        value = path.resolve().as_posix()
        return f"/{value[0].lower()}{value[2:]}" if os.name == "nt" else value

    _write(tmp_path, "result/audit.json")
    # Exercise the stdlib-only package and native view checker in a bare project.
    for name in (
        "scripts/package_sceneexpert_results.py",
        "scenesmith/scene_expert/review_package.py",
        "scenesmith/scene_expert/native_completion.py",
    ):
        _write(tmp_path, name, (ROOT / name).read_bytes())
    output = tmp_path / "download/review.tar.gz"
    result = subprocess.run(
        [bash, shell_path(ROOT / "tmp/acp/pack_qwen38_initial_pairs.sh")],
        env={
            **os.environ,
            "PROJECT_ROOT": shell_path(tmp_path),
            "RUN_ID": RUN,
            "PYTHON_BIN": shell_path(Path(sys.executable)),
            "COLLECTION_ROOT": shell_path(tmp_path / "result"),
            "ACP_LOG_DIR": shell_path(tmp_path / "missing-logs"),
            "PACKAGE_PATH": shell_path(output),
        },
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert verify_package(output)["integrity_verified"] is True


@pytest.mark.parametrize(
    "damage", [None, "swapped", "missing", "house", "file_cap", "total_cap"]
)
def test_fixed_view_delivery_is_verified_and_all_or_none(tmp_path, damage):
    from tests.unit.test_native_completion import _png

    result_root = tmp_path / "result"
    scene = result_root / "scene_000"
    house, manifest, top, side = _final_view_fixture(scene, 1536)
    # Use different valid PNGs so swapping views changes both digests.
    other = _png(1536)
    top.write_bytes(other[:33] + _text_chunk() + other[33:])
    rendered = json.loads(manifest.read_bytes())
    rendered["render_sha256"][top.name] = hashlib.sha256(top.read_bytes()).hexdigest()
    manifest.write_text(json.dumps(rendered), encoding="utf-8")
    original = {path.name: path.read_bytes() for path in (top, side, manifest)}
    if damage == "swapped":
        top.write_bytes(original[side.name])
        side.write_bytes(original[top.name])
    elif damage == "missing":
        side.unlink()
    elif damage == "house":
        house.write_bytes(b"another house")
    _write(tmp_path, "result/metrics/run_metrics.json")
    archive = tmp_path / "review.tar.gz"
    result = package_results(
        project_root=tmp_path,
        run_id=RUN,
        collection_root=result_root,
        output=archive,
        require_final_views=True,
        max_file_bytes=1000 if damage == "file_cap" else 32 * MIB,
        max_total_bytes=2000 if damage == "total_cap" else 192 * MIB,
    )
    checked = verify_package(archive)
    assert checked["integrity_verified"]
    assert checked["visual_delivery"] == result["visual_delivery"]
    assert result["visual_delivery"]["state"] == (
        "incomplete" if damage else "complete"
    )
    with tarfile.open(archive) as bundle:
        prefix = f"{RUN}_review/result/scene_000/critic_final_views/"
        for name, payload in original.items():
            if damage:
                assert prefix + name not in bundle.getnames()
            else:
                assert bundle.extractfile(prefix + name).read() == payload


def _text_chunk() -> bytes:
    import struct
    import zlib

    payload = b"tEXtlabel\0different view"
    return (
        struct.pack(">I", len(payload) - 4)
        + payload
        + struct.pack(">I", zlib.crc32(payload))
    )


def test_pack_keeps_early_failure_receipts_without_requiring_images(tmp_path):
    _write(tmp_path, "result/scene_000/scene_status.json", b'{"status":"failed"}')
    _write(tmp_path, "result/policy_exit.json", b'{"process_exit_code":2}')
    archive = tmp_path / "review.tar.gz"
    result = package_results(
        project_root=tmp_path,
        run_id=RUN,
        collection_root=tmp_path / "result",
        output=archive,
    )
    assert result["visual_delivery"]["scenes"][0]["state"] == "failure_record_present"
    with tarfile.open(archive) as bundle:
        assert f"{RUN}_review/result/scene_000/scene_status.json" in bundle.getnames()
        assert f"{RUN}_review/result/policy_exit.json" in bundle.getnames()


def test_final_control_audit_survives_competing_logs_and_raw_payloads(tmp_path):
    control = f"{LOGS}/current_invocation"
    required = [
        f"{control}/final_readonly_evidence_audit.json",
        f"{control}/failure_analysis.json",
        f"{control}/direct_smoke_029_dry_run.json",
        f"{control}/workflow_exit_status.env",
    ]
    for name in required:
        _write(tmp_path, name, b"a" * 20)
    payload = f"{RESULTS}/attempts/attempt_000/payload.json"
    service_log = f"{LOGS}/service.log"
    _write(tmp_path, payload, b"x" * 80)
    _write(tmp_path, service_log, b"l" * 90)
    before = {name: (tmp_path / name).read_bytes() for name in required}
    summary, manifest, content = _bundle(tmp_path, max_total_bytes=140)
    assert all(name in content for name in required)
    assert payload not in content and service_log not in content
    assert summary["selected_bytes"] == 80
    assert all((tmp_path / name).read_bytes() == data for name, data in before.items())
    assert verify_package(Path(summary["archive"]))["integrity_verified"] is True
    omitted = {row["path"]: row["reason"] for row in manifest["omitted"]}
    assert omitted[payload] == omitted[service_log] == "total_size_limit"


@pytest.mark.parametrize(
    "condition,required,state",
    [
        ("assigned", True, "complete"),
        ("missing", True, "incomplete"),
        ("failed", True, "incomplete"),
        ("missing_sibling_complete", True, "incomplete"),
        ("failed_sibling_complete", True, "incomplete"),
        ("failed_sibling_complete", False, "unassessed"),
    ],
)
def test_delivery_is_bound_to_the_planned_case(tmp_path, condition, required, state):
    from scenesmith.scene_expert.policy_pair import AssignedCase

    raw = {
        "ID": "370",
        "Description": "Arrange a furnished office",
        "SceneScope": "single_room",
        "Difficulty": "hard",
    }
    csv_path = _write(
        tmp_path,
        "registry.csv",
        (",".join(raw) + "\n" + ",".join(raw.values()) + "\n").encode(),
    )
    ref = {
        "path": csv_path.name,
        "sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    plan = {
        "schema_version": "sceneexpert.policy_pair.v1",
        "pair_id": "fixture",
        "contrast": "B-C",
        "arm_order": ["priority", "exact"],
        "start_mode": "text",
        "dataset_namespace": "synthetic",
        "original_csv": ref,
        "registry_csv": ref,
        "cases": [
            {
                "id": raw["ID"],
                "family": "office",
                "raw_row_sha256": hashlib.sha256(
                    json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()
                ).hexdigest(),
            }
        ],
    }
    plan_path = _write(tmp_path, "plan.json", json.dumps(plan).encode())
    output = tmp_path / "outputs/critic_probe/fixture_exact"
    scene = AssignedCase(0, raw["Description"]).artifacts(output)["status"].parent
    scene.mkdir(parents=True)
    if condition == "assigned":
        _final_view_fixture(scene, 1536)
    if "failed" in condition:
        (scene / "scene_status.json").write_text('{"status":"failed"}')
    if "sibling" in condition:
        _final_view_fixture(scene.with_name("scene_001"), 1536)
    archive = tmp_path / "review.tar.gz"
    result = package_results(
        project_root=tmp_path,
        run_id="fixture_exact",
        plan=plan_path,
        collection_root=output,
        output=archive,
        require_final_views=required,
    )
    verified = verify_package(archive, plan=plan_path, project_root=tmp_path)
    assert result["visual_delivery"] == verified["visual_delivery"]
    assert verified["visual_delivery"]["state"] == state
    [assigned] = verified["visual_delivery"]["scenes"]
    assert assigned["scene"] == scene.relative_to(tmp_path).as_posix()
    if not required:
        assert assigned["state"] == "failure_record_present"
    if condition == "assigned":
        plan["arm_order"].reverse()
        plan_path.write_text(json.dumps(plan))
        with pytest.raises(ValueError, match="differs from frozen plan"):
            verify_package(archive, plan=plan_path, project_root=tmp_path)


def test_unbound_arm_cannot_claim_failed_or_complete_delivery(tmp_path):
    root = tmp_path / "outputs/critic_probe/unbound"
    _write(root, "scene_000/scene_status.json", b'{"status":"failed"}')
    archive = tmp_path / "delivery.tar.gz"
    packed = package_results(
        project_root=tmp_path, run_id="unbound", collection_root=root, output=archive
    )
    verified = verify_package(archive, project_root=tmp_path)
    assert packed["visual_delivery"] == verified["visual_delivery"]
    assert verified["visual_delivery"]["state"] == "incomplete"
