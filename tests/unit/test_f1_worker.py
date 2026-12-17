"""SR-20261217-F1 Worker. Synthetic CPU controls, never deployment evidence."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scenesmith.scene_expert.qwen4 import add_gate as g
from scenesmith.scene_expert.qwen4 import binding_v2 as b, native_score_v2 as n
from scenesmith.scene_expert.qwen4.contract import digest, sha
from scenesmith.scene_expert.qwen4.score_adapter import TOKENIZER

HEAD = (248058, 198, 27, 1628, 89587, 736, 23802, 2270, 36061, 22076, 29, 198)
ASSET = (27, 15704, 28, 9560, 816, 29, 198)
X = (27, 15704, 24582, 29, 198)
Y = (27, 15704, 28408, 29, 198)
YAW = (27, 15704, 28408, 654, 29, 198)
END = (198, 510, 15704, 29, 198)
CLOSE = (510, 1628, 29, 198, 248059)
NAME = (267, 1687, 62, 15, 16)
START = (248068, 42, 248069, 198) + HEAD
BOUND = START + ASSET + NAME + END
XY = BOUND + X + (12, 16, 13, 17) + END + Y + (15,) + END
REPLY = XY + YAW + (24, 15) + END + CLOSE
PIN = sha(b"synthetic-registry")
JOINT = (b'{"condition":"competing_space","relation":"joint_fit",'
         b'"procedure":"preserve_future_slots","boundary":"unbound_role","reobserve":true}')
ACCESS = (b'{"condition":"access_bottleneck","relation":"access",'
          b'"procedure":"keep_route_clear","boundary":"unverified_path","reobserve":true}')


def snapshot(**overrides: object) -> g.AddSnapshot:
    """Return an independent public observation for each vector."""
    values = dict(role="furniture/designer", observed_version=1, current_version=1,
                  assets=(NAME,), registry_sha=PIN, tokenizer_sha=TOKENIZER)
    return g.AddSnapshot(**{**values, **overrides})


def test_add_exact_fused_header_and_numbers() -> None:
    """Only explicit numeric fields after a complete asset tag are eligible."""
    assert g.ADD == HEAD and g.ASSET == ASSET
    for tag, name in ((X, "x"), (Y, "y"), (YAW, "yaw")):
        prefix = BOUND + tag
        assert g.gate_add(prefix, snapshot()) == (name, (12, *range(15, 25)))
        assert g.gate_add(prefix + (15,), snapshot()) == (name, (13,))
        assert g.gate_add(prefix + (12, 16, 13), snapshot()) == (name, tuple(range(15, 25)))
    assert g.map_role("furniture.designer") == "furniture/designer"
    assert g.map_role("furniture.critic") is None


@pytest.mark.parametrize("changes", [
    {"assets": ()}, {"assets": (NAME[:-1],)}, {"assets": (NAME + (17,),)},
    {"current_version": 2}, {"role": "furniture/planner"},
    {"role": "furniture.designer"}, {"tokenizer_sha": "b" * 64},
])
def test_add_unbound(changes: dict) -> None:
    assert g.gate_add(BOUND + X, snapshot(**changes)) == (None, ())


@pytest.mark.parametrize("prefix", [
    START + X, START + ASSET + NAME + END[:-1] + X,
    START + (27, 15704, 28, 1640, 816, 29, 198) + NAME + END + X,
    BOUND + X + (15, 16), BOUND + X + (16,) + END + X,
    BOUND + ASSET + NAME + END + Y, REPLY + BOUND + X,
    BOUND[:8] + (28, 89587) + BOUND[9:] + X, BOUND + X + (True,),
])
def test_add_malformed(prefix: tuple[int, ...]) -> None:
    assert g.gate_add(prefix, snapshot()) == (None, ())


def test_add_coverage() -> None:
    before = START + X + (16,) + END + ASSET + NAME + END + Y + (17,) + END + CLOSE
    assert [s.field for s in g.positions(before, snapshot())] == ["y"]
    assert [s.field for s in g.positions(REPLY, snapshot())] == ["x"] * 4 + ["y", "yaw", "yaw"]
    assert not g.positions(REPLY + REPLY, snapshot())
    assert not g.positions(REPLY[:-1], snapshot())
    assert not g.positions(XY + X + (16,) + END + CLOSE, snapshot())
    assert g.coverage([REPLY, XY + CLOSE, before, REPLY + REPLY], snapshot()) == {
        "adds": 5, "attributable": 3, "first_tool": 4, "batch_omitted": 2,
        "x": 2, "y": 3, "yaw": 1,
    }


def trace(stream: str = "student", reply: tuple[int, ...] = REPLY) -> b.Trace:
    """Synthetic slot spans and coordinates, never estimated deployment positions."""
    card = JOINT if stream == "teacher" else b""
    inserted = (37, 38) if card else ()
    shift = len(inserted)
    wire = b"P" + card + b"AB"
    return b.Trace(
        origin="synthetic", stream=stream, role="furniture.designer",
        policy_sha=sha(b"policy"), controller_sha=sha(b"controller"),
        tools_sha=sha(b"tools"), history_sha=sha(b"history"), cache_sha=sha(stream.encode()),
        observation=snapshot(), wire=wire, wire_sha=sha(wire), byte_offset=1, card=card,
        token_offset=1, inserted=inserted, prompt=(1, *inserted, None, 2, None, 3),
        coordinates=tuple((i, i) for i in range(5 + shift)),
        views=tuple(b.Span(image_sha=sha(bytes([i])), start=i + shift, end=i + shift + 1)
                    for i in (1, 3)), reply=reply, clipped=False,
    )


def capture(t: b.Trace, delta: float = 0.0) -> n.Capture:
    """Fabricate known full rows with deliberately different physical indices."""
    rows = []
    chunks = []
    for k, site in enumerate(g.positions(t.reply, t.observation)):
        z = np.zeros(n.V, dtype="<f4")
        z[0] = 1
        z[site.support[-1]] = delta
        raw = z.tobytes()
        chunks.append(raw)
        rows.append(n.ScoreRow(
            j=site.j, logical=len(t.prompt) + site.j - 1, batch=9, row=100 + k,
            token=t.reply[site.j], field=site.field, prefix_sha=digest(t.reply[:site.j]),
            support=site.support, support_sha=digest(site.support), raw_sha=sha(raw),
        ))
    raw = b"".join(chunks)
    block = n.ScoreBlock(
        trace_sha=t.identity(), stream=t.stream, policy_sha=t.policy_sha,
        controller_sha=t.controller_sha, tokenizer_sha=TOKENIZER, domain=n.DOMAIN,
        precision=n.PRECISION, shape=(len(rows), n.V), rows=tuple(rows), raw=raw,
        raw_sha=sha(raw),
    )
    return n.Capture(t, (block,))


def test_public_card_bytes() -> None:
    for kind, vector in (("joint", JOINT), ("access", ACCESS)):
        assert b.card_bytes(vector) == vector == b.visible(kind)
        assert sha(vector) == b.CARD_SHA[kind]
    for bad in (JOINT + b"\n", b'{"a":1,"a":2}', b'{"value":NaN}',
                JOINT.replace(b"true", b"1"), JOINT.replace(b"joint_fit", b"access"),
                JOINT[:-1] + b',"answer":1}', json.dumps(json.loads(JOINT), sort_keys=True,
                                                        separators=(",", ":")).encode()):
        with pytest.raises(ValueError):
            b.card_bytes(bad)
    with pytest.raises(ValueError, match="tokenizer"):
        b.encode_card(b"wrong", JOINT)


def test_card_and_prefix_isolation() -> None:
    s, t = trace(), trace("teacher")
    b.align(s, t)
    b.align(s, trace("repeat"))
    assert b.common_prefix((1, 2, 3), (1, 0, 3)) == 1
    for change in [
        dict(cache_sha=s.cache_sha), dict(tools_sha=PIN), dict(history_sha=PIN),
        dict(policy_sha=PIN), dict(controller_sha=PIN),
        dict(observation=snapshot(current_version=2, observed_version=2)),
        dict(reply=REPLY[:-1]), dict(coordinates=t.coordinates[::-1]),
        dict(views=tuple(v.model_copy(update={"image_sha": other.image_sha})
                         for v, other in zip(t.views, reversed(t.views)))),
        dict(wire=t.wire + b"extra", wire_sha=sha(t.wire + b"extra")),
    ]:
        with pytest.raises(ValueError):
            b.align(s, b.Trace.model_validate(t.model_copy(update=change)))
    for change in [dict(clipped=True), dict(views=t.views[::-1]), dict(origin="open"),
                   dict(native_verified=True), dict(stream="student"), dict(card=ACCESS),
                   dict(wire=t.wire[:-1]), dict(reply=(1,) * 32768)]:
        with pytest.raises(ValueError):
            b.Trace.model_validate({**t.model_dump(), **change})


def test_score_missing_and_empty() -> None:
    assert n.Capture(trace(reply=(1,)), ()).verify() == "NOOP_EMPTY"
    with pytest.raises(ValueError, match="missing row"):
        n.Capture(trace(), ()).verify()
    good = capture(trace())
    assert good.verify() == "REFERENCE_ONLY"
    block = good.blocks[0]
    first, *rest = block.rows
    assert first.row != first.logical
    for change in [dict(logical=first.logical + 1), dict(batch=True), dict(row=2.5),
                   dict(row=rest[0].row), dict(token=1), dict(j=0), dict(prefix_sha=PIN),
                   dict(support=(16,), support_sha=digest((16,))), dict(raw_sha=PIN)]:
        corrupt = first.model_copy(update=change)
        modified = block.model_copy(update=dict(rows=(corrupt, *rest)))
        with pytest.raises(ValueError):
            n.Capture(good.trace, (modified,)).verify()
    bad = np.full(n.V, np.nan, dtype="<f4").tobytes()
    for change in [dict(domain="top_k"), dict(precision="fp16"), dict(raw=bad, raw_sha=sha(bad),
                   shape=(1, n.V), rows=(first,)), dict(raw=block.raw[:-4]),
                   dict(rows=(first,) * 17), dict(shape=(len(rest), n.V)),
                   dict(trace_sha=PIN), dict(policy_sha=PIN), dict(stream="teacher")]:
        with pytest.raises(ValueError):
            n.Capture(good.trace, (block.model_copy(update=change),)).verify()
    with pytest.raises(ValueError, match="excess"):
        n.Capture(good.trace, (block, block)).verify()


def test_noise_and_teacher() -> None:
    s = capture(trace())
    repeats = (capture(trace("repeat")), capture(trace("repeat").model_copy(
        update=dict(cache_sha=sha(b"repeat2"))), 0.01))
    lock = n.lock_noise(s, repeats, kl_error=1e-15, gradient_error=1e-15)
    assert lock.kl_floor > 1e-15 and lock.gradient_floor > 1e-15
    t = capture(trace("teacher"), 2.0)
    kl, grad = n.compare_teacher(s, repeats, t, lock)
    assert kl > lock.kl_floor and grad > lock.gradient_floor
    with pytest.raises(ValueError, match="noise drift"):
        n.compare_teacher(s, repeats[:1], t, lock)
    with pytest.raises(ValueError, match="cache"):
        n.lock_noise(s, repeats * 2, kl_error=0.0, gradient_error=0.0)
    with pytest.raises(ValueError, match="cache"):
        n.compare_teacher(s, repeats, capture(t.trace.model_copy(
            update=dict(cache_sha=repeats[0].trace.cache_sha))), lock)
    with pytest.raises(ValueError, match="error bound"):
        n.lock_noise(s, repeats, kl_error=float("inf"), gradient_error=0.0)


def test_add_reload_and_role_isolation(tmp_path: Path) -> None:
    t = trace()
    z = np.random.default_rng(19).normal(size=n.V).astype("<f4")
    u = np.zeros((n.V, n.RANK), dtype="<f4")
    prefix = BOUND + X
    args = (t.role, prefix, t.observation)
    np.testing.assert_array_equal(n.before_sampling(z, None, *args), n.before_sampling(z, u, *args))
    r = n.project(z)
    u[16] = r / (r @ r)
    u[30] = u[16]
    raw = u.tobytes()
    meta = n.ReferenceHead(
        purpose="synthetic", policy_sha=t.policy_sha, controller_sha=t.controller_sha,
        tools_sha=t.tools_sha, projection_sha=n.PERMUTATION, tokenizer_sha=TOKENIZER,
        weights_sha=sha(raw), shape=u.shape, precision=n.PRECISION,
    )
    manifest = meta.model_dump_json().encode()
    pin = sha(manifest)
    loaded = meta.load(raw, pin, t)
    assert not loaded.flags.writeable
    out = n.before_sampling(z, loaded, *args)
    assert np.flatnonzero(out != z).tolist() == [16]
    assert out[16] - z[16] == pytest.approx(1.0)
    for role in ("furniture.planner", "furniture.critic", "furniture/designer", "wall.designer"):
        assert n.before_sampling(z, loaded, role, prefix, t.observation) is z
    assert n.before_sampling(z, loaded, t.role, prefix, snapshot(current_version=2)) is z
    assert n.before_sampling(z, None, *args) is z
    with pytest.raises(ValueError):
        meta.load(raw, PIN, t)
    with pytest.raises(ValueError):
        meta.load(raw[:-4], pin, t)
    (tmp_path / "weights").write_bytes(raw)
    (tmp_path / "manifest").write_bytes(manifest)
    check = """
from pathlib import Path
import sys
from tests.unit.test_f1_worker import n, trace, np, BOUND, X, sha
root, pin, expected = Path(sys.argv[1]), sys.argv[2], sys.argv[3]
meta = n.ReferenceHead.from_bytes((root / 'manifest').read_bytes())
t = trace()
head = meta.load((root / 'weights').read_bytes(), pin, t)
z = np.random.default_rng(19).normal(size=n.V).astype('<f4')
out = n.before_sampling(z, head, t.role, BOUND + X, t.observation)
if sha(out.tobytes()) != expected or n.before_sampling(z, None, t.role, BOUND + X, t.observation) is not z:
    raise SystemExit(1)
"""
    subprocess.run([sys.executable, "-B", "-c", check, str(tmp_path), pin, sha(out.tobytes())],
                   check=True, timeout=45)


def test_optimized_rejections() -> None:
    code = """
from tests.unit.test_f1_worker import n, trace, g, snapshot, BOUND, X, b, JOINT, capture
if __debug__ or g.gate_add(BOUND + X, snapshot(assets=())) != (None, ()):
    raise SystemExit(1)
row = capture(trace()).blocks[0].rows[0]
for check, reason in [(lambda: n.Capture(trace(), ()).verify(), "missing row"),
                      (lambda: b.card_bytes(JOINT + b" "), "noncanonical"),
                      (lambda: n.ScoreRow.model_validate(row.model_copy(update={"row": True})),
                       "valid integer")]:
    try:
        check()
    except ValueError as error:
        if reason not in str(error):
            raise
    else:
        raise SystemExit(2)
"""
    subprocess.run([sys.executable, "-B", "-O", "-c", code], check=True, timeout=45)


def test_add_bad_registry_and_version() -> None:
    for change in (dict(observed_version=True), dict(protocol="legacy"),
                   dict(assets=(NAME, NAME)), dict(assets=((248058,),)),
                   dict(registry_sha="invalid"), dict(object_id=NAME)):
        with pytest.raises(ValueError):
            snapshot(**change)
    for change in (dict(current_version=True), dict(assets=((True,),)), dict(protocol="v1")):
        assert g.gate_add(BOUND + X, snapshot().model_copy(update=change)) == (None, ())
    with pytest.raises(ValueError, match="pin"):
        g.load_snapshot(b"{}", PIN, b"wrong", "furniture.designer", 1)
    raw = (b'{"protocol":"scenersi.f1.v2","version":1,"status":"success",'
           b'"available_assets":["chair"]}')
    assert g._Registry.from_bytes(raw).available_assets == ("chair",)
    with pytest.raises(ValueError, match="noncanonical"):
        g._Registry.from_bytes(raw.replace(b'"version":1', b'"version":1,"version":1'))
    assert not g.positions(REPLY[:-1] + (248059.0,), snapshot())
    assert not g.positions(BOUND + X + (24,) * 320 + END + Y + (16,) + END + CLOSE, snapshot())


def test_add_boundaries() -> None:
    partial = BOUND + X + (16,) * 127 + END + Y
    assert len(g.positions(partial + (16,) + END + CLOSE, snapshot())) == 128
    with pytest.raises(ValueError, match="position limit"):
        g.positions(partial + (16, 16) + END + CLOSE, snapshot())
    early = START + X + (16,) + END + Y + (15,) + END + ASSET + NAME + END + CLOSE
    assert not g.positions(early, snapshot())
    assert g.gate_add(BOUND + X + (16, 13, 13), snapshot()) == (None, ())
    assert g.gate_add(BOUND + Y + (15, 13, 17) + END + X, snapshot())[0] == "x"


def test_add_split_blocks_and_noise_floor() -> None:
    s = capture(trace())
    block, = s.blocks

    def split(start: int, end: int) -> n.ScoreBlock:
        raw = block.matrix()[start:end].tobytes()
        return n.ScoreBlock.model_validate({
            **block.model_dump(), "rows": block.rows[start:end],
            "shape": (end - start, n.V), "raw": raw, "raw_sha": sha(raw),
        })

    a, c = split(0, 3), split(3, 7)
    assert n.Capture(s.trace, (a, c)).verify() == "REFERENCE_ONLY"
    with pytest.raises(ValueError, match="alignment"):
        n.Capture(s.trace, (c, a)).verify()
    with pytest.raises(ValueError, match="missing row"):
        n.Capture(s.trace, (a,)).verify()
    with pytest.raises(ValueError, match="reused physical row"):
        first = c.rows[0].model_copy(update=dict(row=a.rows[0].row))
        n.Capture(s.trace, (a, c.model_copy(update=dict(rows=(first, *c.rows[1:]))))).verify()
    repeats = (capture(trace("repeat")),)
    lock = n.lock_noise(s, repeats, kl_error=1e-14, gradient_error=2e-14)
    assert (lock.kl_floor, lock.gradient_floor) == (1e-14, 2e-14)
    assert n.compare_teacher(s, repeats, capture(trace("teacher")), lock) == (0.0, 0.0)


def test_w2_closed() -> None:
    result = subprocess.run(
        [sys.executable, "-B", "-m", n.__name__, "f1_w_native", "synthetic",
         "absent-plan", "absent-approval", "absent-allocation"],
        timeout=30, capture_output=True, text=True,
    )
    assert result.returncode == 2 and "REFERENCE_ONLY" in result.stderr
