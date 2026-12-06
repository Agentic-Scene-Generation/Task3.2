"""Private PI/custodian copy of the calibration references for a 477 handoff (stdlib, no Git)."""

import argparse, hashlib, io, json, os, tarfile, tempfile
from pathlib import Path


def checksum(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def make(root, plan, parent, output, incomplete):
    root = root.resolve()

    def local(value):
        p = root / value
        if p.absolute() != p.resolve() or not p.resolve().is_relative_to(root):
            raise ValueError("expected an in-project regular path")
        return p.resolve()

    plan, parent, output = map(local, (plan, parent, output))
    if not parent.is_file() or output.exists() or not output.parent.is_dir():
        raise ValueError("require a sealed parent archive and a fresh output path")
    files, external, omitted = {}, {}, {}
    visited = set()
    total = 0

    def missing(key, reason):
        if not incomplete:
            raise ValueError(f"{key}: {reason}")
        omitted[key] = {"reason": str(reason)}

    def collect(ref, *, outside=False):
        nonlocal total
        p = local(ref["path"])
        key = p.relative_to(root).as_posix()
        if not p.is_file():
            missing(key, "missing frozen reference, expected SHA " + ref["sha256"])
            return None
        actual = checksum(p)
        if actual != ref["sha256"]:
            raise ValueError("changed bytes at " + key)
        if key in visited:
            return p
        visited.add(key)
        size = p.stat().st_size
        meta = {"sha256": actual, "bytes": size}
        if outside or size > 32 * 2**20 or total + size > 192 * 2**20:
            external[key] = dict(
                meta, reason="retained on AFS: mesh/dependency or size limit"
            )
        else:
            files[key] = meta
            total += size
        return p

    def data(ref):
        p = collect(ref)
        return json.loads(p.read_bytes()) if p else {}

    def required(obj, field, label):
        if not obj.get(field):
            missing(label, "missing reference")
            return {}
        return data(obj[field])

    plan_sha = checksum(plan)
    plan_key = plan.relative_to(root).as_posix()
    with tarfile.open(parent) as tar:
        original = json.load(tar.extractfile("PI_package_manifest.json"))
        if original.get("state") != ("incomplete" if incomplete else "signed"):
            raise ValueError("parent state differs")
        if original.get("files", {}).get(plan_key, {}).get("sha256") != plan_sha:
            raise ValueError("parent does not contain this frozen plan")
        if hashlib.sha256(tar.extractfile(plan_key).read()).hexdigest() != plan_sha:
            raise ValueError("different parent plan bytes")
    pd = data({"path": plan.relative_to(root).as_posix(), "sha256": plan_sha})
    required(pd, "reader_roster", "logical/plan_reader_roster")
    rubric = required(pd.get("spec", {}), "mesh_rubric", "logical/rubric")
    cal = required(rubric, "calibration", "logical/calibration")
    views = required(cal, "packet", "logical/views")
    private = required(cal, "custodian_key", "logical/custodian")
    selection = required(private, "selection", "logical/selection")
    required(selection, "reader_roster", "logical/selection_reader_roster")
    required(cal, "reader_roster", "logical/calibration_reader_roster")
    if "supplement" in selection:
        supplement = data(selection["supplement"])
        required(supplement, "approval", "logical/supplement_approval")
        exposure = required(supplement, "exposure_audit", "logical/exposure_audit")
        for ref in exposure.get("sources", []):
            collect(ref, outside=True)
    if selection.get("cohort"):
        data(selection["cohort"])
    if views:
        subdir = Path(cal["packet"]["path"]).parent / "reader"
        for alias, images in views["controls"].items():
            for role, image in images.items():
                if (
                    image["file"] != f"{alias}_{role}.png"
                    or Path(image["file"]).name != image["file"]
                ):
                    raise ValueError("invalid anonymous image name")
                collect(
                    {"path": str(subdir / image["file"]), "sha256": image["sha256"]}
                )
    for control in private.get("controls", []):
        source = control["source"]
        collect(source["state"])
        for image in source["views"].values():
            collect(image, outside=True)
    for rating in cal.get("controls", []):
        collect(rating["source"])
        for field, verdict in rating.get("fields", {}).items():
            if verdict.get("status") != "applicable":
                continue
            required(verdict, "threshold_source", rating["anonymous_id"] + "/" + field)
            if field == "altar":
                contact = required(verdict, "mesh_contact", "logical/mesh_contact")
                if contact:
                    required(contact, "measurement", "logical/contact_measurement")
                    collect(contact["state"])
                    for name in ("object_mesh", "support_mesh"):
                        collect(contact[name], outside=True)
                    for name, value in contact["assets"].items():
                        collect({"path": name, "sha256": value}, outside=True)
    manifest = {
        "scope": "PRIVATE: PI and custodian only",
        "input_mode": "incomplete" if incomplete else "signed",
        "plan_sha256": plan_sha,
        "parent": {
            "path": parent.relative_to(root).as_posix(),
            "sha256": checksum(parent),
        },
        "files": files,
        "external": external,
        "omitted": omitted,
        "truncations": [],
        "max_file_mib": 32,
        "max_total_mib": 192,
    }
    name = "PI_private_calibration_manifest.json"
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as f:
        staging = Path(f.name)
    try:
        with tarfile.open(staging, "w:gz") as tar:
            for rel, member in files.items():
                info = tarfile.TarInfo(rel)
                info.size = member["bytes"]
                with (root / rel).open("rb") as stream:
                    tar.addfile(info, stream)
            raw = json.dumps(manifest, ensure_ascii=False, indent=2).encode()
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
        with tarfile.open(staging) as tar:
            if len(tar.getnames()) != len(files) + 1 or set(tar.getnames()) != set(
                files
            ) | {name}:
                raise ValueError("unexpected private archive inventory")
            if json.load(tar.extractfile(name)) != manifest:
                raise ValueError("private manifest readback failed")
            for rel, item in files.items():
                raw = tar.extractfile(rel).read()
                if (
                    len(raw) != item["bytes"]
                    or hashlib.sha256(raw).hexdigest() != item["sha256"]
                ):
                    raise ValueError("private payload readback failed: " + rel)
        os.link(staging, output)
    finally:
        staging.unlink(missing_ok=True)
    return dict(
        files=len(files),
        external=len(external),
        omitted=omitted,
        sha256=checksum(output),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path.cwd())
    for key in ("plan", "parent", "output"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--incomplete", action="store_true")
    ns = cli.parse_args()
    print(json.dumps(make(ns.root, ns.plan, ns.parent, ns.output, ns.incomplete)))
