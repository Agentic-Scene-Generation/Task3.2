"""Offline acceptance, limited receipts and the separately pinned cold-source worker."""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import zipfile
from pathlib import Path

from .bank import EMPTY
from .oriented import source
from .responses_wire import BASE, MODEL, Ledger, digest, parse, require, sha

ROOT = Path("outputs/scenersi_b")
CSV = Path("scripts/assets/annotations.csv")
STAGES = ("floor_plan", "furniture", "wall", "ceiling", "manipuland")
SOURCES = {
    "461": ("stool", "workbench", "bench"),
    "467": ("laundry cart", "dryer", "dryer"),
}
FILES = (
    "revision.json",
    "sources.json",
    "checks.json",
    "blind.json",
    "joint.json",
    "outcome.json",
    "accounting.json",
)


def revision() -> dict:
    """No reliance on a checkout or remote network inside a worker."""
    import importlib.metadata as meta

    versions = {n: meta.version(n) for n in ("openai", "openai-agents", "jsonschema")}
    files = {
        p.as_posix(): sha(p.read_bytes())
        for root in ("scenesmith", "configurations")
        for p in sorted(Path(root).rglob("*"))
        if p.suffix in (".py", ".yaml", ".jinja2") and p.is_file()
    }
    require(len(files) > 0, "missing code")
    return dict(
        deployment=MODEL,
        base=BASE,
        versions=versions,
        source_sha256=digest(files),
        files=len(files),
    )


def write(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, sort_keys=True, allow_nan=False)


def package(directory: Path) -> Path:
    """Explicit allow-list, including failure receipts, never a recursive log dump."""
    target = directory.with_suffix(".zip")
    require(
        directory.parent == ROOT and directory.is_dir() and not directory.is_symlink(),
        "unexpected run directory",
    )
    with zipfile.ZipFile(target, "x", compression=zipfile.ZIP_DEFLATED) as archive:
        manifest = []
        total = 0
        for name in FILES:
            path = directory / name
            entry = dict(path=path.as_posix(), truncated=False)
            manifest.append(entry)
            if not path.is_file() or path.is_symlink():
                entry["omitted"] = "missing or unsafe"
                continue
            raw = path.read_bytes()
            entry.update(size=len(raw), original_sha256=sha(raw))
            if len(raw) > 256 * 1024 or total + len(raw) > 1024**2:
                entry["omitted"] = "size"
                continue
            parse(raw)
            archive.writestr(entry["path"], raw)
            total += len(raw)
            entry["packed_sha256"] = sha(raw)
        archive.writestr(
            "manifest.json",
            json.dumps(
                dict(
                    files=manifest,
                    excluded=sorted(
                        p.name for p in directory.iterdir() if p.name not in FILES
                    ),
                    policy="receipts only; no raw states, model inputs, media, databases or assets",
                )
            ),
        )
    return target


def verify(target: Path) -> None:
    with zipfile.ZipFile(target) as archive:
        manifest = parse(archive.read("manifest.json"))
        paths = ["manifest.json"]
        for row in manifest["files"]:
            require(
                row["path"] in [(target.with_suffix("") / f).as_posix() for f in FILES],
                "wrong receipt",
            )
            if "omitted" not in row:
                paths.append(row["path"])
                require(
                    sha(archive.read(row["path"]))
                    == row["original_sha256"]
                    == row["packed_sha256"],
                    "package checksum",
                )
        require(sorted(paths) == sorted(archive.namelist()), "unlisted member")


def development_assignment(packet: dict) -> dict:
    """Bind an independently reviewed B slot to the complete frozen cold plan."""
    roster = packet["development"]
    require(
        packet["split"] == "development"
        and roster["phase"] == "development"
        and roster["owner"] == "B"
        and roster["execution_order"] == ["A", "B"]
        and roster["approved"] is True
        and roster["reviewer"].strip().casefold() not in ("", "a", "b")
        and roster["isolated"] is True
        and roster["training"] is False
        and roster["official_test"] is False
        and roster["family"] == packet["family"]
        and roster["source"] == packet["source"]
        and roster["run"] == packet["run"]
        and roster["budget"] == digest(packet["limits"])
        and re.fullmatch("[a-f0-9]{64}", roster["a_terminal_sha256"])
        and packet["pins"]["assignment"] == digest(roster),
        "independent development assignment required",
    )
    return dict(
        split=packet["split"],
        assignment=digest(roster),
        training=False,
        official_test=False,
    )


def prepare(packet: dict, path: Path, revision_info: dict) -> tuple[dict, dict]:
    """B's only supported research launch is one cold source after a separate PI pin."""
    from .provider import reject_overlap

    reject_overlap()
    spec, origin = source(CSV, packet["source"]["case_id"], *packet["roles"])
    require(
        origin["case_id"] == "461"
        and tuple(packet["roles"]) == SOURCES["461"]
        and origin == packet["source"]
        and spec == packet["spec"]
        and packet["revision"] == revision_info,
        "source mismatch",
    )
    require(
        packet["arm"] == "X"
        and packet["run"] == path.name
        and packet["split"] == "development"
        and packet["parent"] == EMPTY,
        "not a cold source",
    )
    require(
        packet["purpose"] == "fast_only"
        and packet["export"] is False
        and packet["teacher_eligible"] is False,
        "wrong purpose",
    )
    require(
        packet["expiry"] > time.time()
        and packet["family"]
        and packet["approved_roles"] == sorted(packet["limits"]["roles"]),
        "expired or incomplete scope",
    )
    for gate in (
        "assignment",
        "family_audit",
        "geometry_audit",
        "outbound_media",
        "retention",
        "reuse",
        "protocol",
        "billing",
        "runtime",
    ):
        require(
            re.fullmatch("[a-f0-9]{64}", packet["pins"].get(gate, "")),
            "missing PI pin " + gate,
        )
    require(
        packet["limits"]["currency"]
        and packet["limits"]["seconds"] <= 14400
        and packet["limits"]["returned_model"],
        "budget or version",
    )
    require(
        (
            revision_info["versions"]["openai-agents"],
            revision_info["versions"]["openai"],
        )
        == ("0.6.4", "2.44.0"),
        "unverified SDK pair",
    )
    cfg = packet["resolved_config"]
    validate_config(cfg, path, origin)
    scope = dict(
        run=path.name,
        arm="X",
        dir=str(path.resolve()),
        use=development_assignment(packet),
        limits=packet["limits"],
        spec=spec,
        slot="",
        rejections=[],
    )
    cfg["_astra"] = scope
    return cfg, scope


def validate_config(cfg: dict, path: Path, origin: dict) -> None:
    """Validate the audited five-stage cold environment and isolate its outputs."""
    from scenesmith.scene_expert.config_utils import resolve_component_flags

    exp = cfg["experiment"]
    with CSV.open(encoding="utf-8-sig", newline="") as f:
        prompt = next(
            row["Description"]
            for row in csv.DictReader(f)
            if row["ID"] == origin["case_id"]
        )
    require(
        not exp.get("csv_path")
        and exp["prompts"] == [prompt]
        and exp["num_workers"] == 1
        and exp["scene_retry_attempts"] == 0,
        "single prompt only",
    )
    pipeline = exp["pipeline"]
    require(
        pipeline["start_stage"] == "floor_plan"
        and pipeline["stop_stage"] == "manipuland"
        and not pipeline["parallel_rooms"]
        and not pipeline.get("resume_from_path"),
        "five fresh stages required",
    )
    require(
        all(cfg[s + "_agent"]["openai"]["model"] == MODEL for s in STAGES),
        "mixed model",
    )
    flags = resolve_component_flags(cfg)
    require(
        all(
            flags[k]
            for k in (
                "task_compiler",
                "harness",
                "global_planner",
                "prompt_injection",
                "verifier",
                "structured_llm",
            )
        )
        and not any(
            flags[k]
            for k in ("memory_writer", "slow_memory_capture", "fast_memory_retrieval")
        ),
        "invalid B components",
    )
    require(
        not any(
            os.getenv(k)
            for k in (
                "OPENAI_API_KEY",
                "OPENAI_BASE_URL",
                "GOOGLE_API_KEY",
                "SCENEEXPERT_ACTIVE_MEMORY_BANK_DIR",
                "SCENEEXPERT_GROUP_DEPLOY",
            )
        ),
        "unscoped client or bank",
    )
    exp["output_dir"] = str((path / "scene").resolve())
    for section in [cfg, exp]:
        section.setdefault("scene_expert", {}).setdefault("memory", {}).update(
            dir=str((path / "memory").resolve()), read_only=True
        )


def cold(packet_path: Path, path: Path, rev: dict) -> None:
    raw = packet_path.read_bytes()
    require(
        os.environ.get("SCENERSI_B_APPROVED_PLAN_SHA256") == sha(raw),
        "independent reviewed plan required",
    )
    require(os.environ.get("SCENERSI_B_ASTRA_KEY"), "no dedicated key")
    require(
        all(
            os.getenv(k) == "1"
            for k in (
                "OPENAI_AGENTS_DONT_LOG_MODEL_DATA",
                "OPENAI_AGENTS_DONT_LOG_TOOL_DATA",
            )
        ),
        "sensitive logging",
    )
    packet = parse(raw)
    cfg, scope = prepare(packet, path, rev)
    from omegaconf import OmegaConf

    from scenesmith.experiments.indoor_scene_generation import (
        IndoorSceneGenerationExperiment,
    )

    ledger = Ledger(path / "wire.db", scope["limits"])
    for name in ("tmp", "cache", "scene", "memory"):
        (path / name).mkdir(mode=0o700)
    os.environ.update(
        SCENERSI_B_WORKER=path.name,
        SCENERSI_B_SCOPE=digest(scope),
        TMPDIR=str((path / "tmp").resolve()),
        XDG_CACHE_HOME=str((path / "cache").resolve()),
    )
    try:
        config = OmegaConf.create(cfg)
        require(
            digest(OmegaConf.to_container(config, resolve=True)) == digest(cfg),
            "unresolved values",
        )
        IndoorSceneGenerationExperiment(config).generate_scenes()
    finally:
        report = ledger.report()
        with ledger.transaction() as db:
            rows = ledger.records(db)
        report["house_pins"] = [r["sha256"] for r in rows if r["kind"] == "house"]
        report["frames"] = [r["phase"] for r in rows if r["kind"] == "frame"]
        report["plan_sha256"] = sha(raw)
        report["use"] = scope["use"]
        write(path / "accounting.json", report)
    require(
        report["clean"]
        and len(report["house_pins"]) == 1
        and "furniture" in report["frames"],
        "incomplete source receipt",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "command", choices=["offline", "fork-only", "cold", "package", "verify"]
    )
    parser.add_argument("tag")
    parser.add_argument("--plan", type=Path)
    parser.add_argument("--processor", type=Path)
    parser.add_argument("--failure-fixture", action="store_true")
    args = parser.parse_args()
    require(re.fullmatch("[A-Za-z0-9_-]{1,72}", args.tag), "invalid tag")
    path = ROOT / args.tag
    if args.command == "verify":
        verify(path.with_suffix(".zip"))
        return
    if args.command == "package":
        verify(package(path))
        return
    path.mkdir(parents=True, mode=0o700)
    start = time.monotonic()
    status = "incomplete"
    try:
        rev = revision()
        write(path / "revision.json", rev)
        write(
            path / "sources.json",
            {i: source(CSV, i, *roles)[1] for i, roles in SOURCES.items()},
        )
        if args.command in ("offline", "fork-only"):
            focused = args.command == "fork-only"
            require(not args.plan, "offline takes no plan")
            if args.failure_fixture:
                raise ValueError("intentional offline failure")
            import pytest

            blind = {}

            class Checks:
                def __init__(self):
                    self.passed = []
                    self.fork_audit = None
                    self.continuations = None
                    self.geometry = {}
                    self.choices = {}
                    self.durations = {}
                    self.skipped = []
                    self.failed = []

                def pytest_runtest_logreport(self, report):
                    if report.when == "call":
                        self.durations[report.nodeid] = report.duration
                    if report.skipped:
                        self.skipped.append(report.nodeid)
                    elif report.failed:
                        self.failed.append(report.nodeid)
                    elif report.when == "call":
                        self.passed.append(report.nodeid)
                        if "test_astra_blind.py::" in report.nodeid:
                            if raw := dict(report.user_properties).get("blind"):
                                blind[report.nodeid.rsplit("::", 1)[-1]] = parse(raw)
                        if "test_astra_choices.py::" in report.nodeid:
                            self.choices[report.nodeid] = parse(
                                dict(report.user_properties)["choice"]
                            )
                        if "test_astra_geometry.py::" in report.nodeid:
                            props = dict(report.user_properties)
                            self.geometry[report.nodeid] = parse(
                                props.get("control") or props["offsets"]
                            )
                        if report.nodeid.endswith(
                            "test_astra_fork.py::test_continuations"
                        ):
                            self.continuations = parse(
                                dict(report.user_properties)["continuations"]
                            )
                        if report.nodeid.endswith("test_astra_fork.py::test_receivers"):
                            self.fork_audit = parse(
                                dict(report.user_properties)["fork_audit"]
                            )

            checks = Checks()
            rc = pytest.main(
                [
                    "-q",
                    "--noconftest",
                    "-p",
                    "no:cacheprovider",
                    "--tb=short",
                    *(
                        [
                            "tests/unit/test_astra_fork.py",
                            "tests/unit/test_astra_geometry.py",
                            "tests/unit/test_astra_choices.py",
                            "tests/unit/test_astra_blind.py",
                            "tests/unit/test_astra_serial.py",
                        ]
                        if focused
                        else sorted(
                            map(str, Path("tests/unit").glob("test_astra_*.py"))
                        )
                    ),
                ],
                plugins=[checks],
            )
            write(path / "blind.json", blind)
            write(
                path / "checks.json",
                dict(exit_code=int(rc), live_attempted=0, **vars(checks)),
            )
            require(
                rc == 0
                and {
                    "test_blind_forks",
                    "test_isolated_dispatch",
                    "test_references",
                    "test_uncertainty",
                    "test_common_support",
                }
                <= blind.keys()
                and checks.choices
                and checks.geometry
                and checks.fork_audit is not None
                and not checks.skipped
                and not checks.failed
                and checks.continuations is not None
                and any(x.endswith("::test_development_only") for x in checks.passed)
                and (
                    focused
                    or any(
                        x.endswith("::test_handoff_through_native_group_replay")
                        for x in checks.passed
                    )
                )
                and all(
                    any(
                        x.endswith("::test_serial_cold[" + case + "]")
                        for x in checks.passed
                    )
                    for case in ("single", "parallel", "serial")
                ),
                "offline regression incomplete",
            )
            if focused:
                status = "offline_only"
                return
            from .fixture import handshake

            require(
                not args.processor
                or os.environ.get("CUDA_VISIBLE_DEVICES") == ""
                and os.environ.get("HF_HUB_OFFLINE") == "1",
                "CPU offline processor only",
            )
            write(path / "joint.json", handshake(path / "synthetic", args.processor))
            status = "offline_only"
        else:
            require(args.plan and not args.failure_fixture, "missing approved plan")
            cold(args.plan, path, rev)
            status = "pending_independent_review"
    finally:
        write(
            path / "outcome.json",
            dict(
                status=status,
                elapsed=time.monotonic() - start,
                command=args.command,
                trained=False,
                published=False,
            ),
        )
        verify(package(path))


if __name__ == "__main__":
    main()
