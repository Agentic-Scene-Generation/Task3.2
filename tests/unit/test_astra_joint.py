"""An importer must not trust bytes or grant flags supplied by the producer."""

import json
import pytest
from scenesmith.scene_expert.astra import joint as j
from scenesmith.scene_expert.astra.fixture import fixture, handshake
from scenesmith.scene_expert.astra.responses_wire import digest


def test_receipts(tmp_path):
    result = handshake(tmp_path)
    assert result["receive"] == dict(
        total=2, accepted=1, duplicate=0, isolation=1, unknown=0
    )
    assert result["feedback"] == dict(events=1, duplicates=1, families=1, freeze=[])
    assert result["real_rows"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "return",
        "media",
        "wrong",
        "future",
        "path",
        "actor",
        "duplicate",
        "nan",
        "wrong_arg_type",
        "name",
        "family",
        "alias",
        "geometry",
        "split",
        "late",
        "scope",
        "teacher",
        "mixed",
        "privileged",
        "free_text",
        "invented",
    ],
)
def test_reject(tmp_path, fault):
    tables, media, g = fixture()
    d = tables["decisions"][0]
    e = tables["evidence"][0]
    a = d["ordered_calls"][0]
    if fault == "return":
        e["call_returns"] = []
    if fault == "media":
        media.clear()
    if fault == "wrong":
        media["media/chip.png"] = b"other image"
    if fault == "future":
        d["visible_prefix"].append(dict(role="tool", call_id="call_1", text="future"))
    if fault == "path":
        d["ordered_media"][0]["path"] = "../asset"
    if fault == "actor":
        d["actor"] = "qwen_open"
    if fault == "duplicate":
        a["arguments"] = '{"x":1,"x":1.25,"y":-0.5,"object_id":"mock_09","yaw":null}'
    if fault == "nan":
        a["arguments"] = '{"x":NaN}'
    if fault == "wrong_arg_type":
        a["normalized"]["x"] = True
        a["arguments"] = json.dumps(a["normalized"])
    if fault == "name":
        a["name"] = "wrong_tool"
    if fault == "family":
        g.exclusions.append(d["family"])
    if fault == "alias":
        g.exclusions.append("sibling")
    if fault == "geometry":
        g.exclusions.append(d["parent_geometry"])
    if fault == "split":
        d["split"] = "test"
    if fault == "late":
        g.expires = 0
    if fault == "scope":
        g.allowed["derived_rl"] = True
    if fault == "teacher":
        g.purpose = "teacher_bc"
    if fault == "mixed":
        d["memory_exposure"] = ["other"]
    if fault == "privileged":
        d["logprobs"] = [0.0]
    if fault == "free_text":
        a["text"] = "more"
    if fault == "invented":
        tables["skills"][0]["steps"] = ["private_answer"]
    g.content_sha256 = digest(j.inventory(j.content(tables, media)))
    with pytest.raises(ValueError):
        j.export(tmp_path, tables, media, g)


def test_independent_grant(tmp_path):
    tables, media, g = fixture()
    with pytest.raises(ValueError):
        j.export(tmp_path, tables, media)
    root = j.export(tmp_path, tables, media, g)
    with pytest.raises(ValueError):
        j.read_bundle(root, lambda *a: None)
    with pytest.raises(ValueError):
        j.export(tmp_path, tables, media, g)
    (root / "media/chip.png").write_bytes(b"swap")
    with pytest.raises(ValueError):
        j.read_bundle(root, lambda *a: g)


def test_group_and_visible_history(tmp_path):
    tables, media, g = fixture()
    d = tables["decisions"][0]
    e = tables["evidence"][0]
    act = d["ordered_calls"][0]
    d["ordered_calls"].append(dict(act, call_id="two"))
    e["call_returns"].append(dict(e["call_returns"][0], call_id="two"))
    d["visible_prefix"].append(
        dict(
            role="assistant",
            calls=[dict(act, call_id="old")],
            returns=[dict(call_id="old", text="seen")],
        )
    )
    g.content_sha256 = digest(j.inventory(j.content(tables, media)))
    path = j.export(tmp_path, tables, media, g)
    call = j.read_bundle(path, lambda *a: g)[2][0]["call"]
    assert [c["id"] for c in call["assistant"]["tool_calls"]] == ["call_1", "two"]
    assert call["prompt"][-1]["tool_call_id"] == "old" and len(call["images"]) == 1
    e["call_returns"].reverse()
    g.content_sha256 = digest(j.inventory(j.content(tables, media)))
    with pytest.raises(ValueError):
        j.export(tmp_path / "other", tables, media, g)


def test_decoder():
    text = "<tool_call>\n<function=move>\n<parameter=x>\n1.25\n</parameter>\n<parameter=yaw>\nnull\n</parameter>\n</function>\n</tool_call><|im_end|>"
    calls = [dict(function=dict(name="move", arguments=dict(x=1.25, yaw=None)))]
    j.validate_decoded(text, calls)
    for bad in (
        text.replace("1.25", "1.2"),
        text.replace("yaw", "x"),
        text + text,
        "claim" + text,
    ):
        with pytest.raises(ValueError):
            j.validate_decoded(bad, calls)


def test_empty(tmp_path):
    tables, media, g = fixture()
    tables = dict.fromkeys(tables, [])
    g.content_sha256 = digest(j.inventory(j.content(tables, {})))
    root = j.export(tmp_path, tables, {}, g)
    assert j.receive(root, lambda *a: g, tmp_path / "empty", None, set())["total"] == 0


def test_publication_retries_only_transient_local_lock(tmp_path, monkeypatch):
    from pathlib import Path
    from scenesmith.scene_expert.astra.bank import publish_directory

    stage = tmp_path / "ready"
    stage.mkdir()
    (stage / "check").write_text("original")
    target = tmp_path / "slot"
    calls = []
    rename = Path.rename

    def locked(self, destination):
        calls.append(destination)
        if len(calls) == 1:
            exc = PermissionError()
            exc.winerror = 5
            raise exc
        return rename(self, destination)

    monkeypatch.setattr(Path, "rename", locked)
    publish_directory(stage, target)
    assert calls == [target, target]
    stage.mkdir()
    (stage / "check").write_text("competitor")
    with pytest.raises(FileExistsError):
        publish_directory(stage, target)
    assert (target / "check").read_text() == "original" and len(calls) == 2


def test_adverse_duplicate_not_masked(tmp_path):
    handshake(tmp_path)
    _, _, g = fixture()
    row = json.loads((tmp_path / "A" / "feedback.jsonl").read_bytes())
    seen = set()
    assert j.feedback([row], g, {"sample"}, seen)["events"] == 1
    changed = dict(row, protections={"door": False})
    assert j.feedback([changed], g, {"sample"}, seen)["freeze"] == ["sample"]
    with pytest.raises(ValueError):
        j.feedback([dict(row, scope="validation")], g, {"sample"}, seen)


def test_relative_receipt_root(tmp_path, monkeypatch):
    from pathlib import Path

    monkeypatch.chdir(tmp_path)
    assert handshake(Path("relative"))["real_rows"] == 0


def test_tool_order_survives_wire_and_binds_receiver(tmp_path):
    tables, media, g = fixture()
    root = j.export(tmp_path, tables, media, g)
    _, _, views = j.read_bundle(root, lambda *a: g)
    call = views[0]["call"]
    original = tables["decisions"][0]["tools"][0]["parameters"]
    exported = call["tools"][0]["function"]["parameters"]
    assert list(exported) == list(original)
    before = j.prefix_digest(call)
    reordered = json.loads(json.dumps(original, sort_keys=True))
    assert original == reordered and j.ordered_digest(original) != j.ordered_digest(
        reordered
    )

    def inspect(kind, item):
        if kind == "memory_id":
            raise ValueError("not under test")
        changed = item["call"]
        changed["tools"][0]["function"]["parameters"] = reordered
        assert j.prefix_digest(changed) != before
        return dict(
            student_policy=g.student_policy,
            template_hash=g.template_hash,
            observed_prefix_hash=j.prefix_digest(changed),
            visible_equivalent=True,
            replay_status="matched",
            token_boundary_verified=True,
            decoded_calls_sha256=j.ordered_digest(changed["assistant"]["tool_calls"]),
        )

    counts = j.receive(root, lambda *a: g, tmp_path / "receipt", inspect, set())
    assert counts["isolation"] == 1 and counts["accepted"] == 0
    tables["decisions"][0]["tools"][0]["parameters"] = reordered
    g.content_sha256 = digest(j.inventory(j.content(tables, media)))
    with pytest.raises(ValueError, match="tool drift"):
        j.export(tmp_path / "drift", tables, media, g)
