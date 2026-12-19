"""Offline regression checks for the maintenance reader. No remote operations."""

import hashlib
from pathlib import Path

import pytest

from scripts import check_scenersi_sync as sync

TIP, MAIN = "1" * 40, "2" * 40
LIVE = {sync.BRANCH: TIP, "main": MAIN}
COPY = {
    "head": TIP,
    "tracking": TIP,
    "main": MAIN,
    "tree": "t",
    "index": "i",
    "count": 1,
    "size": 2,
    "digest": "d",
}


def test_extra_untracked_files_are_counted_separately() -> None:
    sync.compare(TIP, LIVE, LIVE, dict(COPY, untracked=2), dict(COPY, untracked=0))


@pytest.mark.parametrize("key", COPY)
def test_one_stale_field_is_enough_to_fail(key: str) -> None:
    with pytest.raises(ValueError):
        sync.compare(TIP, LIVE, LIVE, COPY, {**COPY, key: "stale"})


def test_publication_race() -> None:
    with pytest.raises(ValueError, match="origin changed"):
        sync.compare(TIP, LIVE, dict(LIVE, main=TIP), COPY, COPY)


def test_both_checkouts_can_be_ahead_of_github() -> None:
    stale = {**LIVE, sync.BRANCH: MAIN}
    with pytest.raises(ValueError, match="unexpected GitHub"):
        sync.compare(TIP, stale, stale, COPY, COPY)


def test_missing_branch_is_not_a_match(monkeypatch: pytest.MonkeyPatch) -> None:
    answers = iter([f"https://{sync.REPO}.git\n", f"{TIP}\trefs/heads/{sync.BRANCH}\n"])
    monkeypatch.setattr(sync, "git", lambda *args: next(answers).encode())
    with pytest.raises(ValueError, match="missing remote branch"):
        sync.origin()


@pytest.mark.parametrize("root", ["/tmp/tree", "/mnt/afs/../tmp", "/mnt/afs/x;echo"])
def test_invalid_root_rejected_before_ssh(root: str) -> None:
    with pytest.raises(ValueError, match="invalid AFS"):
        sync.cci(root, None)


def test_index_and_binary_content_even_when_git_status_is_clean(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sync, "state", lambda: {"head": TIP})
    path = tmp_path / "data file"
    data = b"a\n"
    oid = hashlib.sha1(b"blob 2\0" + data).hexdigest().encode()
    index = b"100644 " + oid + b" 0\tdata file\0"
    tree = b"100644 blob " + oid + b"\tdata file\0"

    def git(command: str, flag: str, *args: str) -> bytes:
        if command == "ls-tree":
            return tree
        return index if flag == "--stage" else b"untracked\0"

    monkeypatch.setattr(sync, "git", git)
    path.write_bytes(data)
    actual = sync.fingerprint()
    assert actual["untracked"] == 1
    assert (
        actual["digest"]
        == hashlib.sha256(b"data file\0" + hashlib.sha256(data).digest()).hexdigest()
    )
    path.write_bytes(b"a\r\n")
    with pytest.raises(ValueError, match="bytes differ"):
        sync.fingerprint()
    path.write_bytes(data)
    index = index.replace(b"100644", b"100755")
    with pytest.raises(ValueError, match="index differs"):
        sync.fingerprint()
