"""Verify a published SceneRSI maintenance commit from the local project root.

Run after the workspace push and the CCI fast-forward, never inside an ACP job.
Only local Git contacts origin. CCI uses the supplied AFS checkout, never a mirror.
The output distinguishes untracked files from verified tracked content.
Use Mira Source Control for publication as described in AGENTS.md. Supply
--expected with the reviewed SHA before push, --cci-root with the maintenance
path and --known-hosts if the alias needs an explicit trusted host pin file.
A match verifies existing content only. It does not grant write permission.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

BRANCH = "dev_lwz_maintain"
REFS = (BRANCH, "main")
REPO = "github.com/Agentic-Scene-Generation/Task3.2"
SHA = re.compile(r"[0-9a-f]{40}")


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise ValueError(reason)


def git(*args: str) -> bytes:
    """Keep URLs, credentials and file names out of failure reports."""
    result = subprocess.run(
        ["git", "--no-optional-locks", *args],
        check=False,
        capture_output=True,
        timeout=90,
    )
    require(result.returncode == 0, f"git {args[0]} failed ({result.returncode})")
    return result.stdout


def rev(name: str) -> str:
    return git("rev-parse", "--verify", name).decode().strip()


def origin() -> dict[str, str]:
    """Require both live refs, independently of local tracking refs."""
    raw = (
        git("config", "--local", "--get-all", "remote.origin.url").decode().splitlines()
    )
    allowed = {
        "https://" + REPO,
        "git@" + REPO.replace("/", ":", 1),
        "ssh://git@" + REPO,
    }
    require(
        len(raw) == 1 and raw[0].removesuffix(".git") in allowed, "unexpected origin"
    )
    refs = {}
    for line in (
        git(
            "ls-remote",
            "--refs",
            "--exit-code",
            "origin",
            *("refs/heads/" + b for b in REFS),
        )
        .decode()
        .splitlines()
    ):
        sha, name = line.split()
        branch = name.removeprefix("refs/heads/")
        require(
            name == "refs/heads/" + branch
            and branch not in refs
            and SHA.fullmatch(sha) is not None,
            "invalid remote ref",
        )
        refs[branch] = sha
    require(set(refs) == set(REFS), "missing remote branch")
    return refs


def state() -> dict:
    """Read the branch, tracking refs, index and tracked status without refreshing Git."""
    require(
        Path(git("rev-parse", "--show-toplevel").decode().strip()).resolve()
        == Path.cwd(),
        "wrong checkout root",
    )
    require(git("branch", "--show-current").decode().strip() == BRANCH, "wrong branch")
    upstream = git("rev-parse", "--symbolic-full-name", "@{upstream}").decode().strip()
    require(upstream == "refs/remotes/origin/" + BRANCH, "wrong upstream")
    require(not git("status", "--porcelain", "-uno"), "tracked or staged edits")
    flags = git("ls-files", "-v", "-z").split(b"\0")[:-1]
    require(all(row.startswith(b"H ") for row in flags), "hidden or unmerged entries")
    return {
        "head": rev("HEAD"),
        "tree": rev("HEAD^{tree}"),
        "tracking": rev(upstream),
        "main": rev("refs/remotes/origin/main"),
        "index": hashlib.sha256(git("ls-files", "--stage", "-z")).hexdigest(),
    }


def fingerprint() -> dict:
    """Compare the actual bytes with every blob and every index entry."""
    initial = state()
    index = git("ls-files", "--stage", "-z").split(b"\0")[:-1]
    rows = git("ls-tree", "-r", "-z", initial["head"]).split(b"\0")[:-1]
    require(len(index) == len(rows) > 0, "different path counts")
    digest = hashlib.sha256()
    size = 0
    for entry, row in zip(index, rows):
        header, name = row.split(b"\t", 1)
        mode, kind, oid = header.split()
        require(
            kind == b"blob" and entry == mode + b" " + oid + b" 0\t" + name,
            "index differs from commit",
        )
        path = Path(name.decode("utf-8"))
        require(path.is_symlink() == (mode == b"120000"), "symlink mismatch")
        data = (
            os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        )
        blob = hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()
        require(blob.encode() == oid, "worktree bytes differ from commit")
        size += len(data)
        digest.update(name + b"\0" + hashlib.sha256(data).digest())
    require(state() == initial, "checkout changed during verification")
    extra = git("ls-files", "--others", "--exclude-standard", "-z").count(b"\0")
    return dict(
        **initial,
        count=len(rows),
        size=size,
        digest=digest.hexdigest(),
        untracked=extra,
    )


def cci(root: str, known_hosts: Path | None) -> dict:
    """Run this reader from memory on the existing project SSH alias."""
    require(
        root.startswith("/mnt/afs/")
        and ".." not in root.split("/")
        and re.fullmatch(r"[/a-zA-Z0-9_.-]+", root) is not None,
        "invalid AFS root",
    )
    options = [
        "-T",
        "-oBatchMode=yes",
        "-oStrictHostKeyChecking=yes",
        "-oUpdateHostKeys=no",
        "-oConnectTimeout=20",
    ]
    if known_hosts:
        require(known_hosts.is_file(), "missing host pin file")
        options.append("-oUserKnownHostsFile=" + known_hosts.resolve().as_posix())
    safe = root + "/tmp/sceneexpert_loop/git_safe_034.config"
    command = (
        f"cd {shlex.quote(root)} && GIT_CONFIG_GLOBAL={shlex.quote(safe)} "
        "python3 -I -B - --read-cci"
    )
    r = subprocess.run(
        ["ssh", *options, "slai_debug_workspace_1", command],
        check=False,
        input=Path(__file__).read_bytes(),
        capture_output=True,
        timeout=300,
    )
    if r.returncode != 0:
        require(r.returncode != 255, "CCI SSH connection failed")
        raise ValueError("CCI tracked tree verification failed")
    return json.loads(r.stdout)


def compare(
    expected: str, before: dict, after: dict, local: dict, remote: dict
) -> None:
    """Reject concurrent publication, stale tracking refs or a mismatched tree."""
    require(before == after, "origin changed during verification")
    require(after[BRANCH] == expected, "unexpected GitHub commit")
    for name, repo in (("local", local), ("CCI", remote)):
        require(
            repo["head"] == repo["tracking"] == expected,
            f"{name} HEAD or upstream mismatch",
        )
        require(repo["main"] == after["main"], f"{name} stale origin/main")
    for key in ("tree", "index", "count", "size", "digest"):
        require(local[key] == remote[key], f"{key} mismatch")


def main() -> dict:
    """Return machine-readable proof scoped to one pinned, already published commit."""
    if sys.argv[1:] == ["--read-cci"]:
        return fingerprint()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expected", required=True, help="full intended commit ID")
    parser.add_argument(
        "--cci-root", required=True, help="absolute maintenance checkout on AFS"
    )
    parser.add_argument(
        "--known-hosts", type=Path, help="existing trusted SSH host pins"
    )
    args = parser.parse_args()
    require(SHA.fullmatch(args.expected) is not None, "need full commit ID")
    os.environ["GIT_TERMINAL_PROMPT"] = "0"
    before = origin()
    require(before[BRANCH] == args.expected, "GitHub does not have intended tip")
    git("merge-base", "--is-ancestor", before["main"], args.expected)
    local = fingerprint()
    remote = cci(args.cci_root, args.known_hosts)
    after = origin()
    compare(args.expected, before, after, local, remote)
    require(all(local[k] == v for k, v in state().items()), "local checkout moved")
    return {
        "status": "TRACKED_MATCH",
        "at": datetime.now().astimezone().isoformat(),
        "branch": BRANCH,
        "origin": after,
        "main_ancestor": True,
        "local": local,
        "cci": remote,
    }


if __name__ == "__main__":
    try:
        print(json.dumps(main(), sort_keys=True))
    except (ValueError, OSError, subprocess.SubprocessError, KeyError) as exc:
        reason = str(exc) if type(exc) is ValueError else type(exc).__name__
        print(json.dumps({"status": "UNVERIFIED", "reason": reason}))
        sys.exit(1)
