"""Stage the pinned non-weight processor files in a new deployment only."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

from .contract import BUNDLE_SHA, TEMPLATE_SHA, digest, file_sha, require

FULL_SHA = "679c67dbeb78cac2477e8933075c687eb667164e0b089aec744ba594308bbd92"
COMPAT_SHA = "60a2d064d8f2f56b1776f8aab9197fb20fbf866dd321e3fbe48d43623c084cc4"


def inventory(folder: Path) -> dict:
    """Check every byte, including processor Python sources outside tokenizer-compat."""
    expected = json.loads(Path(__file__).with_name("processor_files.json").read_bytes())
    require(
        digest(expected) == FULL_SHA and len(expected["files"]) == 17,
        "processor manifest drift",
    )
    require(
        folder.is_dir() and folder.absolute() == folder.resolve(),
        "redirected processor",
    )
    files = []
    for path in sorted(
        folder.rglob("*"), key=lambda p: p.relative_to(folder).as_posix()
    ):
        require(not path.is_symlink(), "redirected processor member")
        if not path.is_dir():
            require(path.is_file(), "invalid processor member")
            files.append([path.relative_to(folder).as_posix(), path.stat().st_size])
    require(
        files == [row[:2] for row in expected["files"]],
        "unexpected processor inventory",
    )
    actual = dict(
        expected, files=[[n, size, file_sha(folder / n)] for n, size in files]
    )
    require(digest(actual) == FULL_SHA, "processor content drift")
    return actual


def verify(root: Path, relative: str) -> dict:
    """Resolve only the local staged copy. Never import the staged model code."""
    from ..base_worker_observer import model_path
    from scripts.train_sceneexpert_repair_sft import processor_digest

    path = Path(relative)
    require(
        not path.is_absolute()
        and ".." not in path.parts
        and path.name == "tokenizer-compat",
        "bad processor path",
    )
    compat = model_path(root, relative)
    require(compat == root.resolve() / path, "external or redirected processor")
    spec = inventory(compat.parent)
    require(
        processor_digest(compat) == COMPAT_SHA
        and file_sha(compat / "chat_template.jinja") == TEMPLATE_SHA,
        "processor compatibility mismatch",
    )
    return dict(
        processor_inventory_sha256=FULL_SHA,
        processor_sha256=COMPAT_SHA,
        processor_template_sha256=TEMPLATE_SHA,
        gguf_bundle_sha256=BUNDLE_SHA,
        processor_source=spec["source"],
        processor_revision=spec["revision"],
    )


def stage(root: Path, source: Path) -> dict:
    """Copy only verified small inputs, without overwriting an existing deployment."""
    spec = inventory(source)
    dest = root / "q4_processor"
    dest.mkdir(mode=0o700)
    for name, _, _ in spec["files"]:
        path = dest / name
        path.parent.mkdir(parents=True, exist_ok=True)
        with (source / name).open("rb") as src, path.open("xb") as out:
            shutil.copyfileobj(src, out)
    return verify(root, "q4_processor/tokenizer-compat")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage-from", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[3]
    result = (
        stage(root, args.stage_from)
        if args.stage_from
        else verify(root, "q4_processor/tokenizer-compat")
    )
    print(json.dumps(result, sort_keys=True))
