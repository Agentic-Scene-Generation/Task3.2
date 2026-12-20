"""SR-20261217-F1 Worker. Synthetic CPU controls, never deployment evidence."""

from __future__ import annotations

from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scenesmith.scene_expert.qwen4 import add_gate as g
from scenesmith.scene_expert.qwen4 import decision_spans as ds
from scenesmith.scene_expert.qwen4 import bf16_runtime as rt
from scenesmith.scene_expert.qwen4 import bf16_readonly as ro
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


# BF16-F2. Byte pieces are explicit synthetic vectors, not a tokenizer implementation.
_PIECES = {
    248068: b"<think>", 42: b"K", 248069: b"</think>", 198: b"\n",
    248058: b"<tool_call>", 248059: b"</tool_call>", 27: b"<", 1628: b"function",
    89587: b"=add", 736: b"_f", 23802: b"urniture", 2270: b"_to", 36061: b"_scene",
    22076: b"_tool", 29: b">", 15704: b"parameter", 28: b"=", 9560: b"asset",
    816: b"_id", 24582: b"=x", 28408: b"=y", 654: b"aw", 510: b"</",
    267: b"ch", 1687: b"air", 62: b"_", 12: b"-", 13: b".",
    **{15 + i: str(i).encode() for i in range(10)},
}
_PUBLIC = frozenset({"chair_01"})
_CONTROL = (
    b'{"condition":"archive_file_summary","relation":"catalog_entry",'
    b'"procedure":"describe_record_type","boundary":"record_type_only","reobserve":true}',
    b'{"condition":"archive_file_type_summary","relation":"metadata",'
    b'"procedure":"describe_record_type","boundary":"record_type_only","reobserve":true}',
)


def _segments(ids: tuple[int, ...], **kwargs: object) -> tuple[ds.Segment, ...]:
    pieces = tuple(_PIECES[i] for i in ids)
    return ds.segment_reply(b"".join(pieces), pieces, **{
        "assets": _PUBLIC, "observed": True, **kwargs,
    })


def test_f2_same_replies() -> None:
    cases = [
        (REPLY, b"", 3, 5), (XY + CLOSE, b"", 2, 4),
        (REPLY + (198,) + REPLY[4:], b"", 0, 0), (REPLY + (198,), b"\n", 0, 5),
    ]
    for ids, terminal, old, new in cases:
        segments = _segments(ids, terminal=terminal)
        assert len({p.field for p in g.positions(ids, snapshot())}) == old
        assert sum(p.reason is None for p in segments) == new
        if new == 0:
            assert len(segments) == 10 and {s.call for s in segments} == {0, 1}
            assert all(s.reason == "AMBIGUOUS_BATCH" for s in segments)
    parts = _segments(REPLY)
    assert [s.kind for s in parts] == ["write", "asset", "x", "y", "yaw"]
    assert [len(s.indices) for s in parts] == [6, 5, 4, 1, 2]
    assert ds.loss_mask(parts, frozenset({"x"})) == (38, 39, 40, 41)
    assert ds.loss_mask(parts, frozenset()) == ()
    assert all(p.kind != "yaw" for p in _segments(XY + CLOSE))
    assert not ds.loss_mask(_segments(REPLY, observed=False), ds.KINDS)
    assert not ds.loss_mask(_segments(REPLY, assets=frozenset({"chair_02"})), ds.KINDS)


def test_f2_action_edges() -> None:
    observe = b"<tool_call>\n<function=observe_scene>\n</function>\n</tool_call>"
    chars = tuple(bytes([x]) for x in observe)
    parts = ds.segment_reply(observe, chars, assets=frozenset(), observed=False)
    assert parts[0].kind == "observe" and parts[0].reason is None
    assert ds.loss_mask(parts, frozenset({"write"})) == ()
    pieces = tuple(_PIECES[i] for i in REPLY)
    raw = b"".join(pieces)
    fused = pieces[:37] + (pieces[37] + pieces[38],) + pieces[39:]
    crossed = ds.segment_reply(raw, fused, assets=_PUBLIC, observed=True)
    assert crossed[2].crossing == (37,) and crossed[2].reason == "CROSSING_TOKEN"
    assert not ds.loss_mask(crossed, frozenset({"x"}))
    multi = BOUND + X + (12, 16, 17, 13, 20) + END + Y + (18, 15) + END
    turn = _segments(multi + YAW + (18, 21, 15) + END + CLOSE)
    assert turn[-1].reason == "DEFAULT_EQUIVALENT"
    assert tuple(len(p.indices) for p in turn[2:]) == (5, 2, 0)
    assert not ds.loss_mask(_segments(REPLY, observed=False), frozenset({"write"}))
    with pytest.raises(ValueError):
        ds.segment_reply(raw, pieces[:-1], assets=_PUBLIC, observed=True)
    for bad in (raw + b" ", raw + b"\n", raw.replace(b"-1.2", b"NaN"),
                raw.replace(b"=y>", b"=x>"), raw[:-1], b"<think>" + raw):
        with pytest.raises(ValueError):
            ds.segment_reply(bad, (bad,), assets=_PUBLIC, observed=True)
    end = b"<|im_end|>"
    assert ds.segment_reply(raw + end, pieces + (end,), assets=_PUBLIC, observed=True,
                            terminal=end) == _segments(REPLY)


@pytest.mark.parametrize(("control", "card"), list(zip(_CONTROL, (JOINT, ACCESS))))
def test_f2_control_boundary(control: bytes, card: bytes) -> None:
    # Synthetic tokenizer merges adjacent newlines and treats words as atoms.
    import re

    vocab: dict[str, int] = {}

    def encode(text: str) -> tuple[int, ...]:
        return tuple(vocab.setdefault(x, len(vocab))
                     for x in re.findall(r"\n\n|\w+|[^\w]", text))

    for after in ("images", "<|vision_start|>"):
        empty, z, m = b.check_slots(encode, "P\n", after, control, card)
        assert empty == () and len(z) == len(m)
    with pytest.raises(ValueError, match="empty boundary"):
        b.check_slots(encode, "P\n", "\nimages", control, card)
    with pytest.raises(ValueError, match="control pin"):
        b.check_slots(encode, "P", "images", control + b"\n", card)
    with pytest.raises(ValueError, match="unmatched control"):
        b.check_slots(lambda s: tuple(s.encode()), "P", "images", control, card)


def _identity(**updates: object) -> rt.PairIdentity:
    pieces = tuple(_PIECES[i] for i in REPLY)
    history = ((sha(b"read"), sha(b"receipt"), sha(b"observed")),)
    data = dict(
        origin="synthetic", revision=rt.REVISION, index_sha=rt.INDEX_SHA,
        role=rt.DESIGNER, family_sha=sha(b"family"), parent_house_sha=sha(b"parent"),
        purpose="R-reference", turn=2, library_sha=sha(b"M1"), state_sha=sha(b"pre"),
        budget_sha=sha(b"budget"), instance_sha=sha(b"instance"), policy_sha=sha(b"policy"),
        adapter_sha=sha(b"U0"), sampling_sha=sha(b"natural"), processor_sha=sha(b"processor"),
        history=history, raw=b"".join(pieces), pieces=pieces, assets=_PUBLIC,
        reply_ids=REPLY, registry_sha=PIN, observed=True, terminal=b"", approved=frozenset({"x"}),
    )
    return rt.PairIdentity(**{**data, **updates})


def _stream(kind: str, ctx: rt.PairIdentity, t: b.Trace | None = None) -> rt.ScoreStream:
    """Use cumulative sums for teacher forcing and a streaming state for decoding."""
    if t is None:
        t = trace(kind).model_copy(update={"history_sha": digest(ctx.history)})
    tokens = [0 if token is None else token for token in t.prompt] + list(t.reply)
    forced = np.cumsum(tokens, dtype=np.int64)
    indices = ctx.mask()
    rows = []
    state = 0
    for offset, token in enumerate(tokens):
        state += token
        i = offset + 1 - len(t.prompt)
        if i in indices:
            step = np.zeros(n.V, dtype=np.float32)
            full = np.zeros_like(step)
            step[16] = (state % 101) / 10
            full[16] = (int(forced[offset]) % 101) / 10
            rows.append(rt.ScoreRow(i, offset, rt.prefix_pin(t, ctx, i), step, full))
    return rt.ScoreStream(t, ctx, tuple(rows))


def test_f2_forward_kl_near_ties_and_direction() -> None:
    """A rare-token change must preserve the order of two nearby proposals."""
    import math

    teacher = np.zeros(n.V, dtype=np.float32)
    teacher[0] = 10.0
    q = 1.0 / (n.V - 1 + math.exp(10.0))
    observed = []
    for delta in (0.0, 0.0625, 0.125, 0.25):
        student = teacher.copy()
        student[1] = delta
        # Only one unnormalized probability changes, by a factor exp(delta).
        normalizer = math.log1p(q * math.expm1(delta))
        expected = normalizer - q * delta
        loss = rt.forward_kl(student, teacher)
        assert isinstance(loss, np.float32)
        assert float(loss) == pytest.approx(expected, rel=2e-6, abs=1e-16)
        assert rt.forward_kl(student + 32, teacher - 16) == loss
        reverse = delta * q * math.exp(delta - normalizer) - normalizer
        assert float(rt.forward_kl(teacher, student)) == pytest.approx(reverse, rel=2e-6, abs=1e-16)
        observed.append(loss)
    assert all(x < y for x, y in zip(observed, observed[1:]))


def test_f2_forward_kl_far_apart_and_invalid() -> None:
    """Opposite point masses exercise both tails without exponentiating large ratios."""
    teacher = np.full(n.V, -2000.0, dtype=np.float32)
    teacher[1] = 0.0
    student = teacher[::-1].copy()
    assert rt.forward_kl(student, teacher) == 2000.0
    assert rt.forward_kl(teacher, teacher) == 0.0
    for bad in (teacher[:-1], teacher.astype(np.float64), np.full_like(teacher, np.nan)):
        with pytest.raises(ValueError, match="logits"):
            rt.forward_kl(bad, teacher)
        with pytest.raises(ValueError, match="logits"):
            rt.forward_kl(teacher, bad)


def test_f2_same_prefix_alignment() -> None:
    ctx = _identity(approved=ds.KINDS)
    s, t = _stream("student", ctx), _stream("teacher", ctx)
    pairs = list(rt.pair_scores(s, t, ctx.mask()))
    assert len(pairs) == 18
    for (i, p, q), sr, tr in zip(pairs, s.rows, t.rows, strict=True):
        assert (sr.causal, tr.causal) == (i + 4, i + 6)
        assert rt.forward_kl(p, p) == 0
        assert np.isfinite(rt.forward_kl(p, q))
    for field in ("family_sha", "instance_sha", "processor_sha", "budget_sha", "adapter_sha",
                  "sampling_sha", "policy_sha", "state_sha", "library_sha", "parent_house_sha"):
        changed = replace(t, identity=ctx.model_copy(update={field: PIN}))
        with pytest.raises(ValueError, match="identity"):
            rt.pair_scores(s, changed, ctx.mask())
    assert not _identity(observed=False).mask()
    assert not _identity(approved=frozenset()).mask()


def test_f2_first_error_before_pair_delivery() -> None:
    ctx = _identity()
    s, t = _stream("student", ctx), _stream("teacher", ctx)
    indices = ctx.mask()
    for update in (dict(causal=t.rows[-1].causal + 1), dict(prefix_sha=PIN),
                   dict(i=True), dict(forced=np.array([1], dtype=np.float32)),
                   dict(incremental=t.rows[-1].forced),
                   dict(forced=t.rows[-1].forced + np.float32(1.0))):
        # Last row is wrong: no earlier row may be released.
        bad = replace(t, rows=(*t.rows[:-1], replace(t.rows[-1], **update)))
        with pytest.raises(ValueError):
            rt.pair_scores(s, bad, indices)
    for update in (dict(views=t.trace.views[::-1]), dict(history_sha=digest(())),
                   dict(reply=REPLY[:-1]), dict(cache_sha=s.trace.cache_sha),
                   dict(views=tuple(v.model_copy(update=dict(image_sha=w.image_sha))
                                    for v, w in zip(t.trace.views, reversed(t.trace.views)))),
                   dict(clipped=True), dict(role="furniture.planner")):
        with pytest.raises(ValueError):
            rt.pair_scores(s, replace(t, trace=t.trace.model_copy(update=update)), indices)
    with pytest.raises(ValueError, match="duplicate"):
        _identity(history=ctx.history * 2)
    with pytest.raises(ValueError, match="identity"):
        rt.pair_scores(s, _stream("teacher", _identity(history=())), indices)
    with pytest.raises(ValueError, match="decision drift"):
        rt.pair_scores(s, t, indices[:-1])
    with pytest.raises(ValueError, match="missing row"):
        rt.pair_scores(s, replace(t, rows=t.rows[:-1]), indices)


def _weights(nonzero: bool) -> bytes:
    chunks = []
    for out_dim, in_dim in rt.TARGETS.values():
        a = np.zeros((8, in_dim), dtype="<f4")
        bmat = np.zeros((out_dim, 8), dtype="<f4")
        a[0, 0] = 1
        bmat[-1, 0] = float(nonzero)
        chunks.extend([a.tobytes(), bmat.tobytes()])
    return b"".join(chunks)


def test_f2_exact_targets() -> None:
    names = {f"model.language_model.layers.{layer}.self_attn.{key}_proj": (size, 2048)
             for layer in (35, 39) for key, size in (("q", 8192), ("v", 512))}
    assert rt.validate_targets(names) == len(_weights(True)) // 4 == 204800
    for wrong in ("visual", "mlp.experts", "embed_tokens", "lm_head", "bias", "layers.36"):
        bad = dict(names)
        bad[wrong] = bad.pop(next(iter(bad)))
        with pytest.raises(ValueError, match="target paths"):
            rt.validate_targets(bad)
    for update in (dict(rank=4), dict(alpha=8), dict(bias="all"), dict(dropout=0.1)):
        with pytest.raises(ValueError, match="configuration"):
            rt.validate_targets(names, **update)
    with pytest.raises(ValueError, match="shape"):
        rt.validate_targets({k: shape[::-1] for k, shape in names.items()})


def test_f2_reload_and_cache_isolation(tmp_path: Path) -> None:
    runtime = rt.SerialRuntime(PIN)
    x = np.ones(2048, dtype=np.float32)
    for nonzero in (False, True):
        raw = _weights(nonzero)
        pin = rt.adapter_pin(raw, PIN)
        path = tmp_path / f"fixture-{nonzero}.bin"
        path.write_bytes(raw)
        for payload in (raw, path.read_bytes()):
            head = rt.Adapter(payload, parent=PIN, pin=pin)
            with runtime.turn(rt.DESIGNER, head, expected=pin) as (apply, cache):
                assert not cache
                cache["state"] = b"isolated"
                for name, (size, _) in rt.TARGETS.items():
                    base = np.zeros(size, dtype=np.float32)
                    out = apply(name, x, base)
                    assert out[-1] == (2.0 if nonzero else 0.0)
                    assert np.count_nonzero(out) == int(nonzero)
                with pytest.raises(ValueError, match="concurrent"):
                    with runtime.turn(rt.DESIGNER, None, expected=None):
                        pytest.fail("overlapping turn")
            assert not cache
            with pytest.raises(ValueError, match="expired"):
                apply(name, x, base)
            for role in ("furniture.planner", "furniture.critic", rt.DESIGNER):
                with runtime.turn(role, None, expected=None) as (off, fresh):
                    assert not fresh and fresh is not cache
                    assert off(name, x, base) is base
                if role != rt.DESIGNER:
                    with pytest.raises(ValueError, match="scope"):
                        with runtime.turn(role, head, expected=pin):
                            pytest.fail("unauthorized adapter")
        with pytest.raises(ValueError, match="binding"):
            rt.Adapter(raw, parent=sha(b"other"), pin=pin)
        with pytest.raises(ValueError, match="missing"):
            with runtime.turn(rt.DESIGNER, None, expected=pin):
                pytest.fail("lost parent")


def test_f2_host_table() -> None:
    shards = tuple(np.full((1 + i % 3, 8), i, dtype=np.uint16) for i in range(128))
    ids = np.array([0, 1, 2, 15, 9, 254, 0], dtype=np.int64)
    np.testing.assert_array_equal(rt.host_lookup(shards, ids), np.concatenate(shards)[ids])
    for bad in (-1, 255):
        with pytest.raises(ValueError, match="index"):
            rt.host_lookup(shards, np.array([bad]))


def test_f2_shared_faults_and_future_prefix() -> None:
    ctx = _identity()
    s, t = _stream("student", ctx), _stream("teacher", ctx)
    first = s.rows[0]
    # Future tokens are not part of an earlier causal prefix.
    later = s.trace.model_copy(update=dict(reply=REPLY[:-1] + (42,)))
    assert rt.prefix_pin(later, ctx, first.i) == first.prefix_sha
    with pytest.raises(ValueError, match="public asset"):
        bad_s = replace(s, trace=s.trace.model_copy(update=dict(observation=snapshot(assets=()))))
        bad_t = replace(t, trace=t.trace.model_copy(update=dict(observation=snapshot(assets=()))))
        rt.pair_scores(bad_s, bad_t, ctx.mask())
    with pytest.raises(ValueError, match="missing observation"):
        missing = _identity(history=())
        rt.pair_scores(_stream("student", missing), _stream("teacher", missing), missing.mask())
    with pytest.raises(ValueError, match="prefix drift"):
        changed = ctx.model_copy(update=dict(instance_sha=PIN))
        rt.pair_scores(replace(s, identity=changed), replace(t, identity=changed), ctx.mask())
    with pytest.raises(ValueError, match="token byte drift"):
        _identity(reply_ids=(REPLY[1], *REPLY[1:]))


def test_f2_restart_and_revocation(tmp_path: Path) -> None:
    raw = _weights(True)
    pin = rt.adapter_pin(raw, PIN)
    (tmp_path / "probe.bin").write_bytes(raw)
    with pytest.raises(ValueError, match="binding"):
        rt.Adapter(raw[:-1] + b"x", parent=PIN, pin=pin)
    child = """
from tests.unit.test_f1_worker import rt, PIN, np, Path, sys
data = Path(sys.argv[1]).read_bytes()
adapter = rt.Adapter(data, parent=PIN, pin=sys.argv[2])
runtime = rt.SerialRuntime(PIN)
with runtime.turn(rt.DESIGNER, adapter, expected=sys.argv[2]) as (apply, cache):
    for name, (out_dim, in_dim) in rt.TARGETS.items():
        out = apply(name, np.ones(in_dim, np.float32), np.zeros(out_dim, np.float32))
        if out[-1] != 2.0 or np.count_nonzero(out) != 1:
            raise SystemExit(1)
"""
    subprocess.run([sys.executable, "-B", "-c", child, str(tmp_path / "probe.bin"), pin],
                   timeout=30, check=True)
    runtime = rt.SerialRuntime(PIN)
    with pytest.raises(RuntimeError, match="aborted"):
        with runtime.turn(rt.DESIGNER, None, expected=None) as (_, cache):
            cache["private"] = b"fixture"
            raise RuntimeError("aborted")
    with runtime.turn("furniture.critic", None, expected=None) as (_, fresh):
        assert not cache and not fresh and fresh is not cache


def test_f2_optimized_rejection() -> None:
    child = """
from tests.unit.test_f1_worker import rt, replace, _identity, _stream, ds
if __debug__:
    raise SystemExit(1)
ctx = _identity()
s, t = _stream("student", ctx), _stream("teacher", ctx)
moved = replace(t.rows[0], causal=t.rows[0].causal-1)
for fn, reason in [
    (lambda: rt.pair_scores(s, replace(t, rows=(moved, *t.rows[1:])),ctx.mask()),"causal offset"),
    (lambda: rt.validate_targets({}), "target paths"),
    (lambda: ds.segment_reply(b"x", (b"y",), assets=frozenset(), observed=True),"token byte replay"),
]:
    try:
        fn()
    except ValueError as err:
        if reason not in str(err):
            raise
    else:
        raise SystemExit(2)
"""
    subprocess.run([sys.executable, "-O", "-B", "-c", child], check=True, timeout=30)


_REG = (b'{"protocol":"scenersi.f1.v2","version":1,"status":"success",'
        b'"available_assets":["chair_01","stool_01"]}')
_RAW = (b"<think>K</think>\n<tool_call>\n<function=add_furniture_to_scene_tool>\n"
        b"<parameter=asset_id>\nchair_01\n</parameter>\n"
        b"<parameter=x>\n-1.2\n</parameter>\n<parameter=y>\n0\n</parameter>\n"
        b"<parameter=yaw>\n90\n</parameter>\n</function>\n</tool_call>")
_NAMES = frozenset({"chair_01", "stool_01"})


@pytest.fixture(scope="module")
def processor_root() -> Path:
    import os

    if "WORKER_F2_PROCESSOR" not in os.environ:
        pytest.skip("requires explicitly mounted frozen Qwen4 processor")
    return Path(os.environ["WORKER_F2_PROCESSOR"])


def _reposition(stream: rt.ScoreStream, j: int, delta: int) -> rt.ScoreStream:
    coords = list(stream.trace.coordinates)
    coords[j] = tuple(x + delta for x in coords[j])
    t = stream.trace.model_copy(update={"coordinates": tuple(coords)})
    return replace(stream, trace=t, rows=tuple(
        replace(r, prefix_sha=rt.prefix_pin(t, stream.identity, r.i)) for r in stream.rows
    ))


def test_rehashed_insertion() -> None:
    ctx = _identity()
    s, t = _stream("student", ctx), _stream("teacher", ctx)
    assert b'"layout"' not in t.trace.model_dump_json().encode()
    for j in range(t.trace.token_offset, t.trace.token_offset + len(t.trace.inserted)):
        with pytest.raises(ValueError, match="inserted position drift"):
            rt.pair_scores(s, _reposition(t, j, 1), ctx.mask())


def test_frozen_replay(processor_root: Path) -> None:
    vocab = b.FrozenVocabulary(processor_root)
    snap = g.load_snapshot(_REG, sha(_REG), vocab.raw, rt.DESIGNER, 1)
    assert snap.assets == ((33064, 62, 15, 16), NAME)
    assert b"".join(vocab.recover(NAME, b"stool_01")) == b"stool_01"
    vocab.registry(_REG, snap, _NAMES)
    with pytest.raises(ValueError, match="reply ID drift"):
        vocab.recover(REPLY, _RAW)
    for wrong in (snap.assets[::-1], (snap.assets[0], NAME[:-1])):
        with pytest.raises(ValueError, match="asset encoding drift"):
            vocab.registry(_REG, snap.model_copy(update={"assets": wrong}), _NAMES)
    with pytest.raises(ValueError, match="public asset names"):
        vocab.registry(_REG, snap, _PUBLIC)
    for raw, terminal, expected, size, simulated in (
        (_RAW, b"", 5, 17, REPLY),
        (_RAW.replace(b"<parameter=yaw>\n90\n</parameter>\n", b""), b"", 4, 15, XY + CLOSE),
        (_RAW + b"\n" + _RAW[_RAW.index(b"<tool_call>"):], b"", 0, 0, REPLY + (198,) + REPLY[4:]),
        (_RAW + b"\n", b"\n", 5, 17, REPLY + (198,)),
    ):
        assert raw == b"".join(_PIECES[i] for i in simulated)
        ids = vocab.encode(raw.decode())
        pieces = vocab.recover(ids, raw)
        spans = ds.segment_reply(raw, pieces, assets=_NAMES, observed=True, terminal=terminal)
        assert sum(s.reason is None for s in spans) == expected
        assert len(ds.loss_mask(spans, ds.KINDS)) == size
        assert len(ds.loss_mask(_segments(simulated, terminal=terminal), ds.KINDS)) == (
            size + int(size > 0)
        )
        if not expected:
            assert len(spans) == 10 and all(s.reason == "AMBIGUOUS_BATCH" for s in spans)
        else:
            assert tuple(ids[i] for i in spans[1].indices) == snap.assets[0]
        assert not ds.loss_mask(ds.segment_reply(
            raw, pieces, assets=_NAMES, observed=False, terminal=terminal), ds.KINDS)


def _source(raw: bytes, index: int = 0) -> b.FrozenSource:
    from io import BytesIO
    from PIL import Image

    def png(color: str) -> bytes:
        buf = BytesIO()
        Image.new("RGB", (1536, 1536), color).save(buf, format="PNG")
        return buf.getvalue()

    messages = [{"role": "system", "content": "Design."},
                {"role": "user", "content": [{"type": "text", "text": "Inspect.\n"},
                                             {"type": "image"}, {"type": "image"}]}]
    tools = [{"type": "function", "function": {"name": "add_furniture_to_scene_tool",
              "parameters": {"type": "object", "properties": {}}}}]
    return b.FrozenSource(json.dumps(messages).encode(), json.dumps(tools).encode(),
                          (png("blue"), png("green")), _REG, _CONTROL[index],
                          (JOINT, ACCESS)[index], raw)


@pytest.mark.parametrize("index", [0, 1])
def test_visual_slot(processor_root: Path, index: int) -> None:
    src = _source(_RAW, index)
    p, z, m = b.rebuild_views(processor_root, src, src.pin())
    assert [len(x.inserted) for x in (p, z, m)] == [0, 29, 29]
    assert z.inserted != m.inserted
    for x, slot in zip((p, z, m), (b"", src.control, src.card), strict=True):
        assert x.layout.grid == ((1, 96, 96),) * 2
        assert x.layout.attention == (1,) * (len(x.prompt) + len(x.layout.reply_coordinates))
        assert sum(x.layout.modality) == 4608
        assert all(v.end - v.start == 2304 for v in x.views)
        assert len(x.prompt) == x.text_tokens + 4606 == len(x.coordinates)
        assert x.wire[x.byte_offset + len(slot):].startswith(b"<|vision_start|>")
    with pytest.raises(ValueError, match="source drift"):
        b.rebuild_views(processor_root, replace(src, images=src.images[::-1]), src.pin())
    before, after = p.wire[:p.byte_offset].decode(), p.wire[p.byte_offset:].decode()
    with pytest.raises(ValueError, match="empty boundary"):
        b.check_slots(b.FrozenVocabulary(processor_root).encode, before, "\n" + after,
                      src.control, src.card)


def _receipts(
    ctx: rt.PairIdentity, src: b.FrozenSource, precision: str = "Q8",
) -> tuple[rt.CardGrant, rt.StudentRead]:
    receiver = rt.Receiver(
        precision="BF16", parent=rt.INDEX_SHA, adapter=ctx.adapter_sha, policy=ctx.policy_sha,
        runtime=sha(b"runtime"), processor=rt.PROCESSOR_PIN, template=rt.EFFECTIVE_SHA,
        tools=sha(src.tools),
    )
    grant = rt.CardGrant(
        purpose="synthetic-card-only", donor_precision=precision, donor_event=sha(b"event"),
        donor_lineage="pure-qwen", donor_tools=receiver.tools, donor_sample=sha(b"D"),
        donor_policy=sha(b"q8") if precision == "Q8" else ctx.policy_sha, card=sha(src.card),
        review=sha(b"review"), calibration=sha(b"C-proof"), calibration_sample=sha(b"C"),
        receiver=receiver, fields=("x",),
    )
    return grant, rt.StudentRead(receiver=receiver, sample=sha(b"R"), source=src.pin(),
                                 identity=ctx.fingerprint(), grant=grant.pin())


@pytest.mark.parametrize("precision", ["Q8", "BF16"])
def test_card_transfer(precision: str) -> None:
    ctx = _identity(processor_sha=rt.PROCESSOR_PIN)
    src = b.FrozenSource(b"[]", b"[]", (b"a", b"b"), _REG, _CONTROL[0], JOINT, ctx.raw)
    grant, read = _receipts(ctx, src, precision)
    rt.verify_transfer(grant, read, ctx, src, grant_pin=grant.pin(), read_pin=read.pin())
    for field in ("donor_policy", "donor_event", "review", "calibration"):
        changed = grant.model_copy(update={field: PIN})
        replay = read.model_copy(update={"grant": changed.pin()})
        with pytest.raises(ValueError, match="external pins"):
            rt.verify_transfer(changed, replay, ctx, src,
                               grant_pin=grant.pin(), read_pin=replay.pin())
    for update in ({"donor_tools": PIN}, {"fields": ("y",)}, {"card": sha(ACCESS)},
                   {"donor_precision": "Q8", "donor_policy": ctx.policy_sha},
                   {"donor_lineage": "unknown"}, {"purpose": "unreviewed"}):
        changed = grant.model_copy(update=update)
        replay = read.model_copy(update={"grant": changed.pin()})
        with pytest.raises(ValueError):
            rt.verify_transfer(changed, replay, ctx, src,
                               grant_pin=changed.pin(), read_pin=replay.pin())
    for field in ("policy", "runtime", "tools", "adapter", "template", "processor", "parent"):
        changed = read.receiver.model_copy(update={field: PIN})
        replay = read.model_copy(update={"receiver": changed})
        with pytest.raises(ValueError):
            rt.verify_transfer(grant, replay, ctx, src,
                               grant_pin=grant.pin(), read_pin=replay.pin())
    for sample in (grant.donor_sample, grant.calibration_sample):
        replay = read.model_copy(update={"sample": sample})
        with pytest.raises(ValueError, match="reused sample"):
            rt.verify_transfer(grant, replay, ctx, src,
                               grant_pin=grant.pin(), read_pin=replay.pin())
    with pytest.raises(ValueError, match="sample drift"):
        rt.verify_transfer(grant, read, ctx, replace(src, reply=b"previous"),
                           grant_pin=grant.pin(), read_pin=read.pin())


def _capture_visual(root: Path, src: b.FrozenSource) -> tuple[rt.ScoreStream, rt.ScoreStream]:
    vocab = b.FrozenVocabulary(root)
    ids = vocab.encode(src.reply.decode())
    ctx = _identity(raw=src.reply, reply_ids=ids, pieces=vocab.recover(ids, src.reply),
                    registry_sha=sha(src.registry), assets=_NAMES, processor_sha=rt.PROCESSOR_PIN)
    obs = g.load_snapshot(src.registry, ctx.registry_sha, vocab.raw, rt.DESIGNER, 1)
    p, _, m = b.rebuild_views(root, src, src.pin())

    def capture(kind: str, x: b.Expansion, card: bytes) -> rt.ScoreStream:
        t = trace(kind, ids).model_copy(update=dict(
            history_sha=digest(ctx.history), tools_sha=sha(src.tools), observation=obs,
            wire=x.wire, wire_sha=sha(x.wire), byte_offset=x.byte_offset, card=card,
            token_offset=x.token_offset, inserted=x.inserted, prompt=x.prompt,
            coordinates=x.coordinates, views=x.views, layout=x.layout,
        ))
        return _stream(kind, ctx, b.Trace.model_validate(t))

    return capture("student", p, b""), capture("teacher", m, src.card)


def test_frozen_pair(processor_root: Path) -> None:
    src = _source(_RAW)
    student, teacher = _capture_visual(processor_root, src)
    ctx = student.identity
    grant, read = _receipts(ctx, src)

    def score(s: rt.ScoreStream, t: rt.ScoreStream) -> list:
        return list(rt.frozen_pair_scores(
            s, t, ctx.mask(), root=processor_root, source=src, grant=grant,
            read=read, grant_pin=grant.pin(), read_pin=read.pin(),
        ))

    assert [r[0] for r in score(student, teacher)] == list(ctx.mask())
    assert len(student.rows) == 4
    assert all(t.causal == s.causal + 29 for s, t in zip(student.rows, teacher.rows, strict=True))
    with pytest.raises(ValueError, match="use frozen"):
        rt.pair_scores(student, teacher, ctx.mask())
    with pytest.raises(ValueError, match="reconstructed position"):
        score(student, _reposition(teacher, teacher.trace.token_offset, 1))
    # Relative alignment alone cannot catch identical drift in both visual streams.
    s = _reposition(student, student.trace.views[0].start, 1)
    t = _reposition(teacher, teacher.trace.views[0].start, 1)
    b.align(s.trace, t.trace)
    with pytest.raises(ValueError, match="reconstructed position"):
        score(s, t)
    layout = teacher.trace.layout
    assert layout is not None
    for change in (
        dict(pixels_sha=PIN),
        dict(grid=((1, 48, 192), layout.grid[1])),
        dict(attention=(*layout.attention[:-1], 0)),
        dict(modality=(1, *layout.modality[1:])),
        dict(reply_coordinates=(*layout.reply_coordinates[:-1], (999, 999, 999))),
    ):
        altered = teacher.trace.model_copy(update={"layout": layout.model_copy(update=change)})
        with pytest.raises(ValueError, match="grid, mask or reply"):
            score(student, replace(teacher, trace=altered))


# Worker revision 02. The recorder and scorer below operate only on self-made inputs.
def test_readonly_freeze() -> None:
    row = np.zeros(n.V, dtype=np.float32)
    frozen, = ro._freeze_rows((row,))
    row[0] = 77
    assert frozen[0] == 0
    with pytest.raises(ValueError):
        frozen.setflags(write=True)
    for bad in (row[:20], row.astype(np.float16), row + np.float32(np.nan)):
        with pytest.raises(ValueError, match="raw FP32"):
            ro._freeze_rows((bad,))


class _Ledger:
    def __init__(self) -> None:
        self.time = 101
        self.keys = set()
        self.records = {}

    def now(self) -> int:
        return self.time

    def claim(self, key: str) -> bool:
        if key in self.keys:
            return False
        self.keys.add(key)
        return True

    def receipt(self, request: str) -> str:
        return self.records.get(request, "")


class _Reader:
    def __init__(self, root: Path, index: int, precision: str) -> None:
        src = _source(_RAW, index)
        messages = json.loads(src.messages)
        messages[-1]["content"][-3]["text"] = (
            _REG.decode() + "\nCheck the public obligations, geometry, support, collisions "
            "and access; reobserve after a change.\n"
        )
        self.src = replace(src, messages=json.dumps(messages).encode())
        self.empty = replace(self.src, reply=b"")
        self.vocab = b.FrozenVocabulary(root)
        ids = self.vocab.encode(_RAW.decode())
        self.ctx = _identity(raw=_RAW, pieces=self.vocab.recover(ids, _RAW), reply_ids=ids,
                             registry_sha=sha(_REG), assets=_NAMES, processor_sha=rt.PROCESSOR_PIN)
        self.grant, self.read = _receipts(self.ctx, self.src, precision)
        self.plan = ro.Reservation(
            purpose="synthetic-R", job=sha(b"job"), input_pin=sha(b"input"),
            source=self.empty.pin(), grant=self.grant.pin(), controller=sha(b"controller"),
            start=100, expiry=110, max_tokens=128, prior_proposals=(sha(b"old"),),
            current=1, terminal="", family_sha=self.ctx.family_sha,
            parent_house_sha=self.ctx.parent_house_sha, turn=self.ctx.turn,
            library_sha=self.ctx.library_sha, state_sha=self.ctx.state_sha,
            budget_sha=self.ctx.budget_sha, instance_sha=self.ctx.instance_sha,
            sampling_sha=self.ctx.sampling_sha, history=self.ctx.history,
        )
        self.before = b.prepare_views(root, self.empty, self.plan.source)
        self.after = b.rebuild_views(root, self.src, self.src.pin())
        self.root = root
        self.reset()

    def reset(self, fault: str = "") -> None:
        self.fault = fault
        self.calls = []
        self.book = _Ledger()
        self.previous = None

    def run(self, **changes: object) -> ro.Result:
        plan = self.plan.model_copy(update=changes)
        return ro.collect(self.root, plan, plan.pin(), self.empty, self.grant, self, self.book)

    def draw(self, prompt: ro.Prompt, sampling: str, limit: int) -> ro.Draw:
        self.calls.append("draw")
        assert prompt.wire == self.before[0].wire and prompt.images == self.src.images
        assert not any(card in prompt.wire for card in (JOINT, ACCESS, *_CONTROL))
        assert sampling == self.plan.sampling_sha and limit == 128
        if self.fault == "interrupted":
            raise TimeoutError
        observed = self.before[0]
        if self.fault == "wrong images":
            observed = replace(observed, views=observed.views[::-1])
        raw = _RAW if self.fault != "wrong reply" else _RAW.replace(b"chair", b"stool")
        ids = self.ctx.reply_ids
        if self.fault in ("batch", "over budget"):
            if self.fault == "batch":
                raw = raw.replace(b"<parameter=yaw>\n90\n</parameter>\n", b"")
            raw += b"\n" + raw[raw.index(b"<tool_call>"):]
            ids = self.vocab.encode(raw.decode())
        draw = ro.Draw(prompt.request, 99 if self.fault == "old" else 101,
                       sha(b"draw"), observed, ids, raw, prompt.receiver)
        if self.fault != "no receipt":
            self.book.records[prompt.request] = draw.pin()
        sample = digest([self.plan.job, self.plan.input_pin, 101, sha(raw)])
        if self.fault != "no read":
            self.book.records[sample] = self.read.model_copy(update={"sample": sample}).pin()
        return draw

    def score(self, req: ro.ScoreRequest) -> ro.Reading:
        self.calls.append((req.arm, req.mode))
        teacher = req.arm == "teacher"
        x = self.after[2 if teacher else 0]
        assert req.prompt.wire == x.wire and req.ids == self.ctx.reply_ids
        assert req.indices == self.ctx.mask() and req.prompt.images == self.src.images
        tokens = tuple(248056 if z is None else z for z in x.prompt) + req.ids
        pos = tuple(len(x.prompt) + i - 1 for i in req.indices)
        if req.mode == "forced":
            state = np.cumsum(tokens, dtype=np.int64)
            values = [int(state[j]) for j in pos]
        else:
            total = 0
            values = []
            for j, token in enumerate(tokens):
                total += token
                if j in pos:
                    values.append(total)
        rows = tuple(np.zeros(n.V, dtype=np.float32) for _ in pos)
        for z, value in zip(rows, values, strict=True):
            z[16] = (value % 101) / 10
        if self.fault == "common drift" or (teacher and self.fault == "slot"):
            j = x.views[0].start if self.fault == "common drift" else x.token_offset
            coords = list(x.coordinates)
            coords[j] = tuple(v + 1 for v in coords[j])
            x = replace(x, coordinates=tuple(coords))
        key = req.prompt.request
        read = ro.Reading(key, sha(key.encode()), x, req.ids, pos, rows,
                          "synthetic-raw-fp32-causal", req.prompt.receiver, req.arm, req.mode)
        if teacher and req.mode == "forced":
            if self.fault == "late":
                self.book.time = 110
            elif self.fault == "last offset":
                read = replace(read, positions=(*pos[:-1], pos[-1] + 1))
            elif self.fault == "shared":
                read = replace(read, logits=self.previous.logits)
            elif self.fault == "cache":
                read = replace(read, cache=sha(b"draw"))
            elif self.fault == "filtered":
                read = replace(read, origin="top-p")
            elif self.fault == "same mode":
                read = replace(read, mode="incremental")
            elif self.fault == "wrong arm":
                read = replace(read, arm="student")
            elif self.fault == "wrong parent":
                read = replace(read, receiver=read.receiver.model_copy(update={"adapter": PIN}))
            elif self.fault == "different":
                rows[-1][0] += 8
        self.book.records[key] = read.pin()
        if teacher and self.fault == "both forged":
            rows[-1][0] += 8
        self.previous = read
        return read


@pytest.mark.parametrize("index,precision", [(0, "Q8"), (1, "BF16")])
def test_readonly_fresh(processor_root: Path, index: int, precision: str) -> None:
    reader = _Reader(processor_root, index, precision)
    out = reader.run()
    assert len(set(out.receipts)) == 5
    assert reader.calls == ["draw", ("student", "incremental"), ("student", "forced"),
                            ("teacher", "incremental"), ("teacher", "forced")]
    s, t = out.pairs
    assert s.identity == t.identity == reader.ctx
    assert [r.i for r in s.rows] == [37, 38, 39, 40]
    assert [q.causal - p.causal for p, q in zip(s.rows, t.rows, strict=True)] == [29] * 4
    assert all(not r.forced.flags.writeable for stream in out.pairs for r in stream.rows)
    assert out.read.sample == digest([reader.plan.job, reader.plan.input_pin, 101, sha(_RAW)])


def test_readonly_refusal(processor_root: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    reader = _Reader(processor_root, 0, "Q8")
    # Keep the real frozen processor oracle fixed across single-fault perturbations.
    def prepared(root: Path, src: b.FrozenSource, pin: str) -> tuple:
        assert root == processor_root and src == reader.empty and pin == src.pin()
        return reader.before

    def expanded(root: Path, src: b.FrozenSource, pin: str) -> tuple:
        assert root == processor_root and src == reader.src and pin == src.pin()
        return reader.after

    with pytest.raises(ValueError, match="source drift"):
        ro.collect(processor_root, reader.plan, reader.plan.pin(),
                   replace(reader.empty, messages=reader.empty.messages + b" "),
                   reader.grant, reader, reader.book)
    with pytest.raises(ValueError, match="prefilled"):
        b.prepare_views(processor_root, reader.src, reader.src.pin())
    with pytest.raises(ValueError, match="history"):
        reader.run(history=reader.plan.history * 2)
    with pytest.raises(ValueError, match="expired"):
        reader.run(expiry=101)
    with pytest.raises(ValueError, match="reservation drift"):
        ro.collect(processor_root, reader.plan, PIN, reader.empty,
                   reader.grant, reader, reader.book)
    assert not reader.calls
    monkeypatch.setattr(b, "prepare_views", prepared)
    monkeypatch.setattr(b, "rebuild_views", expanded)
    reader.run()
    with pytest.raises(ValueError, match="already claimed"):
        reader.run(expiry=120)
    assert reader.calls.count("draw") == 1
    reader.reset("interrupted")
    with pytest.raises(TimeoutError):
        reader.run()
    with pytest.raises(ValueError, match="already claimed"):
        reader.run()
    assert reader.calls == ["draw"]
    reader.reset()
    with pytest.raises(ValueError, match="old proposal"):
        reader.run(prior_proposals=(sha(_RAW),))
    assert reader.calls == ["draw"]
    for fault, reason in (
        ("old", "stale"), ("wrong images", "wrong draw"), ("no receipt", "unattested draw"),
        ("wrong reply", "reply ID drift"), ("batch", "no eligible segment"),
        ("over budget", "reply over budget"), ("same mode", "origin"), ("wrong arm", "origin"),
        ("no read", "external pins"), ("common drift", "score input drift"),
        ("slot", "score input drift"), ("last offset", "causal rows"), ("cache", "origin"),
        ("wrong parent", "origin"), ("shared", "shared buffer"), ("filtered", "origin"),
        ("different", "incremental drift"), ("both forged", "unattested score"),
        ("late", "expired window"),
    ):
        reader.reset(fault)
        delivered = []
        with pytest.raises(ValueError, match=reason):
            delivered.extend(reader.run().pairs)
        assert not delivered and reader.calls.count("draw") == 1


def _tensor_case(root: Path) -> tuple:
    import time
    from scenesmith.scene_expert.qwen4 import tensor_reader as tr
    from scenesmith.scene_expert.qwen4.tensor_recorder import Slot

    f = _Reader(root, 0, "Q8")
    prefix, suffix = _RAW.split(b"-1.2")
    slot = Slot(prefix + b"-1.", suffix, 937)
    model = tr.TinyAttention()
    runtime = tr.fingerprint(model)
    receiver = f.grant.receiver.model_copy(update={
        "runtime": runtime, "policy": digest(["synthetic-tiny-attention", runtime]),
    })
    grant = f.grant.model_copy(update=dict(receiver=receiver))
    start = int(time.time())
    plan = f.plan.model_copy(update=dict(grant=grant.pin(), start=start, expiry=start + 900,
                                         sampling_sha=slot.pin()))
    return plan, grant, f.empty, slot, model


def test_tensor_cpu(processor_root: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import logging
    import os
    import sqlite3
    from scenesmith.scene_expert.qwen4 import tensor_reader as tr
    from scenesmith.scene_expert.qwen4.tensor_recorder import Recorder

    root = processor_root
    plan, grant, empty, slot, model = _tensor_case(root)
    path = tmp_path / "tensor.db"
    before = tr.fingerprint(model)
    with Recorder(path, root, plan, grant, empty, slot) as book:
        assert book.pid != os.getpid()

        class Capture(tr.TensorReader):
            def draw(self, *args: object) -> ro.Draw:
                self.drawn = super().draw(*args)
                return self.drawn

            def score(self, req: ro.ScoreRequest) -> ro.Reading:
                value = super().score(req)
                readings[req.arm, req.mode] = value
                return value

        readings = {}
        reader = Capture(root, model, book, empty.card, slot)
        out = ro.collect(root, plan, plan.pin(), empty, grant, reader, book)
        assert len(reader.caches) == 5 and all(not x.count_nonzero() for x in reader.caches)
        assert not model.head._forward_hooks
        assert before == tr.fingerprint(model)
        _check_tensor_faults(reader, readings, plan, grant, empty, out, monkeypatch)
    s, t = out.pairs
    assert len(s.rows) == len(t.rows) == 4
    assert all(np.array_equal(row.incremental, row.forced) for st in (s, t) for row in st.rows)
    assert all(q.causal - p.causal == 29 for p, q in zip(s.rows, t.rows, strict=True))
    with sqlite3.connect(path) as db:
        rows = db.execute("SELECT kind,raw,pid FROM evidence ORDER BY rowid").fetchall()
    assert len(rows) == 6 and {x[2] for x in rows} == {book.pid}
    assert rows[0][1] == sha(s.rows[-1].forced.tobytes())
    assert rows[2][1] == rows[3][1] != rows[4][1] == rows[5][1]
    logging.info("tensor runtime=%s params=%d inference_pid=%d recorder_pid=%d source=%s reply=%s",
                 before, sum(p.numel() for p in model.parameters()), os.getpid(), book.pid,
                 empty.pin(), sha(out.source.reply))
    logging.info("tensor sites=%s student=%s teacher=%s raw=%s", s.identity.mask(),
                 [r.causal for r in s.rows], [r.causal for r in t.rows], rows)
    logging.info("tensor caches=%d incremental_forced_max_abs=0 sampled_row_exact=true",
                 len(reader.caches))


def _claim_probe(args: tuple, barrier: object, reply: object, kill: str) -> None:
    """Independent spawn process. Stop abruptly after a durable claim when requested."""
    import os
    from scenesmith.scene_expert.qwen4.tensor_recorder import Recorder

    db, root, plan, grant, empty, slot = args
    with Recorder(*args) as book:
        barrier.wait(timeout=120)
        if not book.claim(plan.key()):
            reply.put(("blocked", os.getpid(), book.pid))
            return
        if kill == "before":
            os._exit(73)
        from scenesmith.scene_expert.qwen4 import tensor_reader as tr

        p = b.prepare_views(root, empty, plan.source)[0]
        reader = tr.TensorReader(root, tr.TinyAttention(), book, empty.card, slot)
        request = digest([plan.pin(), "draw", ro._layout(p)])
        draw = reader.draw(ro.Prompt(grant.receiver, p.wire, empty.images, request),
                           plan.sampling_sha, plan.max_tokens)
        assert draw.pin() == book.receipt(request)
        if kill == "after":
            os._exit(73)
        reply.put(("draw", os.getpid(), book.pid))


def test_tensor_concurrency(processor_root: Path, tmp_path: Path) -> None:
    import logging
    import multiprocessing as mp
    import sqlite3
    from scenesmith.scene_expert.qwen4.tensor_recorder import Recorder

    plan, grant, empty, slot, _ = _tensor_case(processor_root)
    ctx = mp.get_context("spawn")
    for kill in ("", "before", "after"):
        db = tmp_path / (f"crash-{kill}.db" if kill else "race.db")
        args = db, processor_root, plan, grant, empty, slot
        size = 1 if kill else 2
        barrier, reply = ctx.Barrier(size), ctx.Queue()
        processes = [ctx.Process(target=_claim_probe, args=(args, barrier, reply, kill))
                     for _ in range(size)]
        try:
            for proc in processes:
                proc.start()
            for proc in processes:
                proc.join(180)
                assert proc.exitcode == (73 if kill else 0)
            events = [reply.get(timeout=10) for _ in range(0 if kill else size)]
            assert sorted(e[0] for e in events) == ([] if kill else ["blocked", "draw"])
            assert len({p for e in events for p in e[1:]}) == len(events) * 2
        finally:
            for proc in processes:
                if proc.is_alive():
                    proc.terminate()
                    proc.join()
            reply.close()
        with Recorder(*args) as book:
            assert book.claim(plan.key()) is False
        with sqlite3.connect(db) as connection:
            intents = connection.execute("SELECT count(*) FROM intent").fetchone()[0]
            draws = connection.execute("SELECT count(*) FROM evidence WHERE kind='draw'").fetchone()[0]
        assert intents == 1 and draws == int(kill != "before")
        logging.info("tensor race kill=%s events=%s intent=%d draws=%d recovery=blocked",
                     kill, events, intents, draws)


def _check_tensor_faults(
    reader: object, readings: dict, plan: ro.Reservation, grant: rt.CardGrant,
    empty: b.FrozenSource, result: ro.Result, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Perturb the real capture, never issue another draw or write new evidence."""
    import logging
    import torch
    from scenesmith.scene_expert.qwen4 import tensor_reader as tr

    s, t = result.pairs
    module = reader.model
    prompt = ro.Prompt(grant.receiver, s.trace.wire, empty.images, PIN)
    inputs = tr.materialize(reader.root, reader.vocab, prompt, b"", s.trace.reply)
    positions = tuple(row.causal for row in s.rows)
    with torch.inference_mode():
        changed = inputs.ids.clone()
        changed[positions[0]+1] += 1
        later = module(replace(inputs, ids=changed), positions, "forced", module.new_cache())
        assert np.array_equal(later[0].numpy(), s.rows[0].forced)
        assert not np.array_equal(later[1].numpy(), s.rows[1].forced)
        blank = module(replace(inputs, pixels=torch.zeros_like(inputs.pixels)),
                       positions, "forced", module.new_cache())
        assert not np.array_equal(blank[0].numpy(), s.rows[0].forced)
        with monkeypatch.context() as m:
            m.setattr(module, "new_cache", lambda: reader.caches[0])
            with pytest.raises(ValueError, match="shared or dirty cache"):
                reader._forward(prompt, inputs, positions, "forced", lambda *_: None)
    logging.info("tensor future intervention prior_equal=true next_changed=true pixel_effect=true")

    # Replay only. The real recorder remains the sole source of the accepted pins.
    class Replay:
        def now(self) -> int:
            # Replay the original event time. The live recorder still checks wall time.
            return reader.drawn.sampled

        def claim(self, key: str) -> bool:
            return key == plan.key()

        def receipt(self, key: str) -> str:
            return "" if fault == "invalid" and key == last.request else reader.recorder.receipt(key)

        def draw(self, *args: object) -> ro.Draw:
            draw = reader.drawn
            if fault == "prior reply":
                return replace(draw, request=args[0].request)
            if fault == "images":
                x = draw.observed
                return replace(draw, observed=replace(x, views=x.views[::-1]))
            if fault == "old":
                return replace(draw, sampled=plan.start-1)
            return draw

        def score(self, request: ro.ScoreRequest) -> ro.Reading:
            row = readings[request.arm, request.mode]
            if fault == "both" and request.arm == "teacher":
                return corrupted[request.mode]
            if row is last:
                if fault == "row":
                    return replace(row, positions=(*row.positions[:-1], row.positions[-1] + 1))
                if fault == "cache":
                    return replace(row, cache=reader.drawn.cache)
            return row

    last = readings["teacher", "forced"]
    corrupted = {}
    for mode in ("incremental", "forced"):
        orig = readings["teacher", mode]
        z = orig.logits[-1].copy()
        z[0] += 8
        corrupted[mode] = replace(orig, logits=(*orig.logits[:-1], z))
    assert np.array_equal(corrupted["incremental"].logits[-1], corrupted["forced"].logits[-1])
    assert not np.array_equal(corrupted["forced"].logits[-1], t.rows[-1].forced)
    replay = Replay()
    for fault, expected in (("both", "unattested score"), ("images", "wrong draw"),
                            ("row", "causal rows"), ("old", "stale"),
                            ("cache", "score origin or cache"), ("invalid", "unattested score"),
                            ("prior reply", "old proposal")):
        checked = plan
        if fault == "prior reply":
            checked = plan.model_copy(update={"prior_proposals": (sha(result.source.reply),)})
        with pytest.raises(ValueError, match=expected) as err:
            ro.collect(reader.root, checked, checked.pin(), empty, grant, replay, replay)
        logging.info("tensor reject=%s rows=0 cause=%s", fault, err.value)


def _full_case(runtime: str, seed: int) -> tuple:
    import time
    from scenesmith.scene_expert.qwen4 import designer_reply as dr

    src = _source(b"")
    registry = _REG.replace(b"chair_01", b"chair").replace(b"stool_01", b"desk")
    system, user = json.loads(src.messages)
    call = {"id": "roster-1", "type": "function",
            "function": {"name": "list_available_assets", "arguments": {}}}
    messages = [system, {"role": "user", "content": "Inspect the inventory."},
                {"role": "assistant", "content": "", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": registry.decode()}, user]
    history = ((digest(call), sha(registry), digest(list(map(sha, src.images)))),)
    tools = []
    for tool in dr.TOOLS:
        fields = {"asset_id": {"type": "string"}, **{
            k: {"type": "integer"} for k in ("x", "y", "yaw")}} if tool == dr.ADD else {}
        tools.append({"type": "function", "function": {"name": tool, "parameters": {
            "type": "object", "properties": fields, "required": list(fields)}}})
    src = replace(src, messages=json.dumps(messages).encode(), tools=json.dumps(tools).encode(),
                  registry=registry)
    receiver = rt.Receiver(
        precision="BF16", parent=rt.INDEX_SHA, adapter=sha(b"U0"),
        policy=digest(["synthetic-tiny-attention", runtime]), runtime=runtime,
        processor=rt.PROCESSOR_PIN, template=rt.EFFECTIVE_SHA, tools=sha(src.tools))
    grant = rt.CardGrant(
        purpose="synthetic-card-only", donor_precision="BF16", donor_event=sha(b"event"),
        donor_lineage="pure-qwen", donor_tools=receiver.tools, donor_sample=sha(b"D"),
        donor_policy=receiver.policy, card=sha(src.card), review=sha(b"review"),
        calibration=sha(b"C-proof"), calibration_sample=sha(b"C"),
        receiver=receiver, fields=("asset", "x", "y", "yaw"))
    spec = dr.FullReply(seed)
    start = int(time.time())
    plan = ro.Reservation(
        purpose="synthetic-R", job=sha(b"full-reply"), input_pin=digest([src.pin(), seed]),
        source=src.pin(), grant=grant.pin(), controller=sha(b"controller"),
        start=start, expiry=start + 900, max_tokens=128, prior_proposals=(sha(_RAW),),
        current=1, terminal=dr.TERMINAL.decode(), family_sha=sha(b"family"),
        parent_house_sha=sha(b"parent"), turn=2, library_sha=sha(b"M1"),
        state_sha=sha(b"pre"), budget_sha=sha(b"budget"), instance_sha=sha(b"instance"),
        sampling_sha=spec.pin(), history=history)
    return plan, grant, src, spec


def _replay_all(root: Path, vocab: b.FrozenVocabulary, model: object, src: b.FrozenSource,
                draw: ro.Draw, trace: list, sites: tuple[int, ...]) -> None:
    """Check every pre-token head in chunks. Perturb the target itself at each teachable site."""
    import torch
    from scenesmith.scene_expert.qwen4 import tensor_reader as tr

    prompt = ro.Prompt(draw.receiver, draw.observed.wire, src.images, draw.request)
    batch = tr.materialize(root, vocab, prompt, b"", draw.ids)
    n = len(batch.view.prompt)
    with torch.inference_mode():
        for j in range(0, len(trace), 4):
            group = trace[j:j+4]
            rows = model(batch, tuple(x[0] for x in group), "forced", model.new_cache())
            assert [sha(row.numpy().tobytes()) for row in rows] == [x[4] for x in group]
            del rows
        for i in sites:
            changed = batch.ids.clone()
            changed[n+i] += 1
            check = [k for k in sites if k <= i] + [i+1]
            positions = tuple(n+k-1 for k in check)
            rows = model(replace(batch, ids=changed), positions, "forced", model.new_cache())
            hashes = [sha(row.numpy().tobytes()) for row in rows]
            assert hashes[:-1] == [trace[k][4] for k in check[:-1]]
            assert hashes[-1] != trace[i+1][4]
            del rows


def test_full_reply(processor_root: Path, tmp_path: Path) -> None:
    import logging
    import os
    import sqlite3
    from collections import Counter
    from itertools import groupby
    from scenesmith.scene_expert.qwen4 import designer_reply as dr, tensor_reader as tr
    from scenesmith.scene_expert.qwen4.tensor_recorder import Recorder

    class Capture(tr.TensorReader):
        def draw(self, *args: object) -> ro.Draw:
            self.drawn = super().draw(*args)
            return self.drawn

    root = processor_root
    model = tr.TinyAttention()
    before = tr.fingerprint(model)
    vocab = b.FrozenVocabulary(root)
    results = Counter()
    for seed in range(6):
        plan, grant, empty, spec = _full_case(before, seed)
        names = frozenset(dr.verify_context(empty, plan.history, plan.terminal))
        path = tmp_path / f"full-{seed}.db"
        args = path, root, plan, grant, empty, spec
        with Recorder(*args) as book:
            assert book.pid != os.getpid()
            reader = Capture(root, model, book, empty.card, spec)
            try:
                out = ro.collect(root, plan, plan.pin(), empty, grant, reader, book)
            except ValueError as exc:
                if str(exc) != "no eligible segment":
                    raise
                out = None
        with Recorder(*args) as restarted:
            assert not restarted.claim(plan.key())
        with sqlite3.connect(path) as db:
            encoded, pin, pid = db.execute(
                "SELECT raw,pin,pid FROM evidence WHERE kind='origins'").fetchone()
            stored = dict(db.execute("SELECT kind,raw FROM evidence"))
        origins, trace = json.loads(encoded)
        assert pid == book.pid and digest([origins, trace]) == pin
        draw = reader.drawn
        assert stored["sample"] == sha(draw.raw) and stored["draw"] == digest(trace)
        with pytest.raises(ValueError, match="ID drift"):
            vocab.recover(draw.ids, draw.raw + b" ")
        n = len(draw.observed.prompt)
        assert len(origins) == n and origins.count("image") == 4608
        assert [row[0] for row in trace] == list(range(n - 1, n - 1 + len(draw.ids)))
        assert tuple(row[1] for row in trace) == draw.ids
        pieces = vocab.recover(draw.ids, draw.raw)
        result = dr.audit_attempt(draw.raw, pieces, names)
        results[result] += 1
        assert any(row[2] == "tool" and row[3] > 1 for row in trace)
        assert (result, bool(out)) in (("PARSED_WRITE", True), ("READ_ONLY", False))
        assert not model.head._forward_hooks and tr.fingerprint(model) == before
        assert len(reader.caches) == (5 if out else 1)
        assert all(not x.count_nonzero() for x in reader.caches)
        sites = ()
        teacher = []
        if out:
            s, t = out.pairs
            sites = s.identity.mask()
            teacher = [(r.causal, sha(r.forced.tobytes())) for r in t.rows]
            with pytest.raises(ValueError):
                rt.PairIdentity.model_validate(s.identity.model_copy(update={"role": "planner"}))
            with pytest.raises(ValueError, match="sample drift"):
                rt.verify_transfer(grant, out.read, s.identity, replace(out.source, reply=b""),
                                   grant_pin=plan.grant, read_pin=out.read.pin())
            assert {trace[i][2] for i in sites} == set(grant.fields)
            for i, p, q in zip(sites, s.rows, t.rows, strict=True):
                assert trace[i][3] > 1 and trace[i][4] == sha(p.forced.tobytes())
                assert p.causal == n + i - 1 and q.causal == p.causal + 29
                assert all(np.array_equal(r.incremental, r.forced) for r in (p, q))
        _replay_all(root, vocab, model, empty, draw, trace, sites)
        choices = sum(row[3] > 1 for row in trace)
        logging.info("FULL %s", json.dumps(dict(
            seed=seed, source=empty.pin(), runtime=before, plan=plan.pin(), result=result,
            reply=draw.raw.decode(), sha=sha(draw.raw), recorder=pid, inference=os.getpid(),
            restart_refused=True, prompt=n, origins=[(k, len(list(g))) for k, g in groupby(origins)],
            sampled=choices, singleton=len(trace) - choices, selected=sites, trace=trace,
            teacher=teacher, replayed=len(trace), future_checks=len(sites),
            pixels=draw.observed.layout.pixels_sha, history=plan.history,
            cache_bytes=sum(x.numel() * x.element_size() for x in reader.caches),
            score_bytes_per_pass=len(sites) * dr.ROW_BYTES)))
        del out, reader
    assert results["PARSED_WRITE"] and results["READ_ONLY"] and sum(results.values()) == 6
    logging.info("OUTCOMES %s", results)


def test_full_reply_denominators() -> None:
    import logging
    from scenesmith.scene_expert.qwen4 import designer_reply as dr

    write = _RAW + dr.TERMINAL
    variants = {
        "PARSED_WRITE": write,
        "UNPARSEABLE": write.replace(b"</function>", b"<bad>"),
        "MISSING_FIELD": write.replace(b"<parameter=x>\n-1.2\n</parameter>\n", b""),
        "MULTI_ACTION": _RAW + b"\n<tool_call>" + write.split(b"<tool_call>")[1],
        "EXECUTOR_REWRITE": write,
        "NO_ACTION": b"none" + dr.TERMINAL,
        "REJECTED_FIELD": write.replace(b"chair_01", b"unknown"),
    }
    for expected, raw in variants.items():
        executed = raw.replace(b"-1.2", b"2.4") if expected == "EXECUTOR_REWRITE" else None
        assert dr.audit_attempt(raw, tuple(bytes([i]) for i in raw), _NAMES, executed) == expected
    logging.info("CONTROLS n=%d labels=%s", len(variants), list(variants))


def test_full_reply_guards(processor_root: Path) -> None:
    import logging
    from scenesmith.scene_expert.qwen4 import designer_reply as dr

    plan, _, src, spec = _full_case(PIN, 0)
    names = dr.verify_context(src, plan.history, plan.terminal)
    changed = {
        "prefill": replace(src, reply=_RAW),
        "order": replace(src, images=src.images[::-1]),
        "pixels": replace(src, images=src.images[:1] * 2),
        "role": replace(src, messages=src.messages.replace(b'"assistant"', b'"system"')),
        "result": replace(src, messages=src.messages.replace(b"desk", b"chair")),
        "call": replace(src, messages=src.messages.replace(b"roster-1", b"roster-2", 1)),
    }
    for example in changed.values():
        with pytest.raises(ValueError):
            dr.verify_context(example, plan.history, plan.terminal)
    with pytest.raises(ValueError, match="history"):
        dr.verify_context(src, ((PIN, PIN, PIN),), plan.terminal)
    vocab = b.FrozenVocabulary(processor_root)
    with pytest.raises(ValueError, match="row budget"):
        replace(spec, max_selected=17).pin()
    with pytest.raises(ValueError, match="context budget"):
        dr.Decoder(spec, vocab, names, 32768, 1)
    decoder = dr.Decoder(spec, vocab, names, 101, 1)
    row = np.zeros(rt.V, np.float32)
    for pos, pin in ((99, digest([])), (101, digest([])), (100, PIN)):
        with pytest.raises(ValueError, match="offset"):
            decoder.step(pos, pin, row)
    with pytest.raises(ValueError, match="vocabulary"):
        decoder.step(100, digest([]), row[:-1])
    assert not decoder.ids
    _, done = decoder.step(100, digest([]), row)
    assert not done
    with pytest.raises(ValueError, match="budget"):
        decoder.step(101, digest(decoder.ids), row)
    with pytest.raises(ValueError, match="incomplete"):
        decoder.raw()
    # Hold the seed and prefix fixed. Only the raw head changes at the tool branch.
    branches = []
    for branch in range(3):
        decoder = dr.Decoder(spec, vocab, names, 101, 128)
        while len(decoder.pending[1]) == 1:
            decoder.step(100 + len(decoder.ids), digest(decoder.ids), row)
        field, allowed = decoder.pending
        assert field == "tool" and len(allowed) == 3
        logits = row.copy()
        logits[allowed[branch]] = 1000
        token, _ = decoder.step(100 + len(decoder.ids), digest(decoder.ids), logits)
        branches.append(token)
    assert tuple(branches) == allowed
    logging.info("REFUSED %s history row_limit context +/-1 prefix width overrun partial "
                 "tool_counterfactual=%s", list(changed), branches)


def _native_input() -> tuple:
    import base64
    import os
    from scenesmith.scene_expert.qwen4 import native_history as nh

    raw_tools = Path(os.environ["WORKER_NATIVE_TOOLS"]).read_bytes()
    # Frozen after constructing the SDK's 13 actual closures.
    assert sha(raw_tools) == "b07ab262bfe24882a6d254045f69106ee1e18d3ce70669f8e8c69596c9f979d6"
    src = _source(b"")
    rows = [dict(id=name, name=name, description="Synthetic " + name, type="furniture",
                 dimensions=dict(width=1, depth=1, height=1), scale_factor=1.0)
            for name in ("desk", "chair", "lamp")]
    messages = [dict(role="system", content="Design using the public tools."),
                dict(role="user", content="Arrange the room after inspecting it.")]
    for i, (name, result) in enumerate(zip(nh.CALLS, (
        json.dumps(dict(success=True, assets=rows, count=3, message="Three assets.")),
        "Two synthetic views of the same room."), strict=True)):
        cid = "worker-read-" + str(i)
        call = dict(id=cid, type="function", function=dict(name=name, arguments="{ }"))
        messages.extend([dict(role="assistant", tool_calls=[call]),
                         dict(role="tool", tool_call_id=cid, content=result)])
    parts = [dict(type="image_url", image_url=dict(detail="auto",
             url="data:image/png;base64," + base64.b64encode(im).decode())) for im in src.images]
    messages.append(dict(role="user", content=parts))
    wire = json.dumps(dict(messages=messages, tools=json.loads(raw_tools))).encode()
    capture = nh.NativeInput(wire, sha(raw_tools), tuple(map(sha, src.images)))
    empty, history = capture.project(src.control, src.card)
    return capture, empty, history


def test_native_history_controls(processor_root: Path, tmp_path: Path) -> None:
    import logging
    from scenesmith.scene_expert.qwen4 import designer_reply as dr, native_history as nh
    from transformers.utils.chat_template_utils import render_jinja_template

    root = processor_root
    capture, empty, history = _native_input()
    vocab = b.FrozenVocabulary(root)
    with pytest.raises(ValueError, match="history order") as old:
        dr.verify_context(empty, history, dr.TERMINAL.decode())
    logging.info("BASELINE %s", old.value)
    for label in ("order", "images", "call_id", "missing_observe", "changed_tools"):
        data = json.loads(capture.wire)
        m = data["messages"]
        if label == "order":
            m[2:6] = m[4:6] + m[2:4]
        elif label == "images":
            m[-1]["content"].reverse()
        elif label == "call_id":
            m[5]["tool_call_id"] = m[3]["tool_call_id"]
        elif label == "missing_observe":
            del m[4:6]
        else:
            data["tools"].pop()
        with pytest.raises(ValueError) as failure:
            replace(capture, wire=json.dumps(data).encode()).project(empty.control, empty.card)
        logging.info("REFUSED %s %s", label, failure.value)
    spec = nh.NativeReply(0, capture=capture)
    names = spec.context(empty, history, dr.TERMINAL.decode())
    decoder = dr.Decoder(spec, vocab, names, 5000, 128)
    with pytest.raises(ValueError, match="offset") as bad:
        decoder.step(4998, digest([]), np.zeros(rt.V, dtype=np.float32))
    logging.info("REFUSED wrong_row %s", bad.value)
    vectors = {"SINGLE_ADD": _RAW + dr.TERMINAL, "INCOMPLETE": _RAW[:-9],
               "MULTI_CALL": _RAW + b"\n<tool_call>" + _RAW.split(b"<tool_call>")[1] + dr.TERMINAL,
               "EXECUTOR_REWRITE": _RAW + dr.TERMINAL,
               "READ_ONLY": b"<tool_call>\n<function=observe_scene>\n</function>\n</tool_call>" + dr.TERMINAL}
    for label, raw in vectors.items():
        raw = raw.replace(b"chair_01", b"chair")
        assert spec.classify(raw, vocab.encode(raw.decode()), vocab, names,
                             raw + b" " if label == "EXECUTOR_REWRITE" else None) == label
        logging.info("FIXED %s %s", label, sha(raw))
    p, _, m = b.prepare_views(root, empty, empty.pin())
    # Independent no-slot projection, using only the two image markers from the native carrier.
    projected = json.loads(empty.messages)
    projected[-1]["content"] = projected[-1]["content"][1:]
    template = (root/"tokenizer-compat/chat_template.jinja").read_bytes().removesuffix(b"\n")
    reference, _ = render_jinja_template(conversations=[projected], tools=json.loads(empty.tools),
        chat_template=template.decode(), add_generation_prompt=True, reasoning_effort="high",
        preserve_thinking=True)
    assert p.wire == reference[0].encode()
    assert m.wire == p.wire[:p.byte_offset] + empty.card + p.wire[p.byte_offset:]
    labels = spec.origins(vocab, p, empty)
    assert len(labels) == len(p.prompt) and labels.count("image") == 4608
    artifacts = {"sdk.json": capture.wire, "template-input.json": empty.messages,
                 "student.txt": p.wire, "teacher.txt": m.wire}
    for name, data in artifacts.items():
        (tmp_path/name).write_bytes(data)
    mapping = dict(source=empty.pin(), wire=sha(capture.wire), tools=capture.schema_sha,
                   messages=[digest(v) for v in json.loads(capture.wire)["messages"]],
                   history=history, images=capture.images, pixels=p.layout.pixels_sha,
                   prompt=p.prompt, teacher_tokens=m.prompt, spans=[x.model_dump() for x in p.views],
                   student_receipts=nh.receipt_ranges(vocab,p,empty),
                   teacher_receipts=nh.receipt_ranges(vocab,m,empty), card=sha(empty.card))
    (tmp_path/"mapping.json").write_text(json.dumps(mapping))
    logging.info("MAPPING source=%s prefix=%d teacher=%d", empty.pin(), len(p.prompt), len(m.prompt))


@pytest.mark.parametrize("seed,limit", [(i, 192) for i in range(16)] + [(16, 10)])
def test_native_history_draw(processor_root: Path, tmp_path: Path, seed: int, limit: int) -> None:
    import logging
    import os
    import sqlite3
    from scenesmith.scene_expert.qwen4 import native_history as nh, tensor_reader as tr
    from scenesmith.scene_expert.qwen4.tensor_recorder import Recorder

    root = processor_root
    model = tr.TinyAttention()
    runtime = tr.fingerprint(model)
    plan, grant, _, _ = _full_case(runtime, seed)
    capture, empty, history = _native_input()
    spec = nh.NativeReply(seed, capture=capture)
    receiver = grant.receiver.model_copy(update={"tools": sha(empty.tools)})
    grant = grant.model_copy(update={"receiver": receiver, "donor_tools": receiver.tools})
    plan = plan.model_copy(update=dict(source=empty.pin(), input_pin=sha(capture.wire),
        job=digest(["synthetic-native-replica",seed,limit]), grant=grant.pin(), history=history,
        sampling_sha=spec.pin(), max_tokens=limit))
    path = tmp_path/"native.db"
    args = path, root, plan, grant, empty, spec
    with Recorder(*args) as book:
        reader = tr.TensorReader(root, model, book, empty.card, spec)
        result = None
        try:
            result = ro.collect(root, plan, plan.pin(), empty, grant, reader, book)
            label = "SINGLE_ADD"
        except ValueError as exc:
            if not str(exc).startswith("native outcome "):
                raise
            label = str(exc).removeprefix("native outcome ")
    with Recorder(*args) as restart:
        assert not restart.claim(plan.key())
    assert not model.head._forward_hooks and all(not c.count_nonzero() for c in reader.caches)
    with sqlite3.connect(path) as db:
        raw, pin, pid = db.execute("SELECT raw,pin,pid FROM evidence WHERE kind='native_attempt'").fetchone()
    reply, trace, origins, outcome = json.loads(raw)
    assert pid == book.pid != os.getpid() and pin == digest([reply, trace, origins, outcome])
    assert outcome == label
    n = len(origins)
    assert [row[0] for row in trace] == list(range(n-1,n-1+len(trace)))
    assert reader.vocab.decode(tuple(row[1] for row in trace)) == reply.encode()
    paired = []
    if result:
        s, t = result.pairs
        assert s.trace.wire[:s.trace.byte_offset] + empty.card + s.trace.wire[s.trace.byte_offset:] == t.trace.wire
        for i, sr, teacher in zip(s.identity.mask(), s.rows, t.rows, strict=True):
            assert trace[i][3] > 1 and sr.causal == n+i-1 and teacher.causal == len(t.trace.prompt)+i-1
            assert trace[i][4] == sha(sr.incremental.tobytes()) == sha(sr.forced.tobytes())
            assert np.array_equal(teacher.incremental, teacher.forced)
            paired.append([i,trace[i][1],sr.causal,teacher.causal,trace[i][4],sha(teacher.forced.tobytes())])
    record = dict(seed=seed,limit=limit,kind=label,plan=plan.pin(),sample=sha(capture.wire),
                  runtime=runtime,key=plan.key(),source=empty.pin(),pid=pid,inference=os.getpid(),
                  reply=reply,reply_sha=sha(reply.encode()),paired=paired,trace=trace,
                  prefix=n,teacher_prefix=len(t.trace.prompt) if result else None,restart_refused=True)
    (tmp_path/"rows.json").write_text(json.dumps(record))
    logging.info("NATIVE seed=%s limit=%s kind=%s rows=%s reply=%s",seed,limit,label,len(paired),reply)
