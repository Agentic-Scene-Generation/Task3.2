"""Deterministic controls for the score boundary, no server, model or training."""

import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from scenesmith.scene_expert.qwen4 import score_adapter as s

CTX = s.ActionContext(((267, 1687, 62, 15, 16), (267, 1687, 62, 15, 17)), 1, 1)
PREFIX = (248068, 123, 248069, 198) + s.CHOICE


def test_mask_and_reloaded_hook(tmp_path: Path) -> None:
    assert s.action_field(PREFIX) == "verb"
    assert not s.action_field(PREFIX[:-1])
    assert not s.action_field(s.CHOICE)
    assert not s.action_field(PREFIX + (248059,) + s.CHOICE)
    obj = PREFIX + (
        s.D[0],
        736,
        23802,
        22076,
        29,
        198,
        27,
        15704,
        28,
        1640,
        816,
        29,
        198,
    )
    assert s.action_field(obj) == "object_id"
    assert not s.action_field(obj + (12,))
    assert (
        s.action_field(obj + (12, 198, 510, 15704, 29, 198, 27, 15704, 24582, 29, 198))
        == "x"
    )
    z = np.random.default_rng(7).normal(size=s.V).astype("<f4")
    r = s.project(z)
    np.testing.assert_allclose(s.project(z.astype(float) + 3), r, atol=1e-12)
    u = np.zeros((s.V, s.RANK), dtype="<f4")
    role = "furniture/designer"
    np.testing.assert_array_equal(s.raw_hook(z, u, role, PREFIX), z)
    u[s.D[0]] = r / (r @ r)
    (tmp_path / "projection.i32").write_bytes(s.permutation().tobytes())
    (tmp_path / "candidate.f32").write_bytes(u.tobytes())
    pins = ("a" * 64, "b" * 64)
    meta = json.dumps(
        dict(binding=s.binding(*pins), weights=s.sha(u.tobytes()))
    ).encode()
    (tmp_path / "head.json").write_bytes(meta)
    pin = s.sha(meta)
    head = s.load_head(tmp_path, pin, *pins)
    assert not head.flags.writeable
    assert s.raw_hook(z, head, "furniture/critic", PREFIX) is z
    assert s.raw_hook(z, head, role, PREFIX[:-1]) is z
    assert s.raw_hook(z, None, role, PREFIX) is z
    assert s.raw_hook(z, head, role, PREFIX) is z
    out = s.raw_hook(z, head, role, PREFIX, CTX)
    assert np.flatnonzero(out != z).tolist() == [s.D[0]]
    assert out[s.D[0]] - z[s.D[0]] == pytest.approx(1)
    code = """
import sys,numpy as np
from pathlib import Path
from scenesmith.scene_expert.qwen4 import score_adapter as s
z = np.random.default_rng(7).normal(size=s.V).astype('<f4')
head = s.load_head(Path(sys.argv[1]), *sys.argv[2:5])
out = s.raw_hook(z, head, 'furniture/designer', (248068,123,248069,198)+s.CHOICE,s.ActionContext(((15,),),1,1))
if s.sha(out.tobytes()) != sys.argv[5]:
    raise ValueError('fresh-process score drift')
"""
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-c",
            code,
            str(tmp_path),
            pin,
            *pins,
            s.sha(out.tobytes()),
        ],
        check=True,
        timeout=60,
    )
    with pytest.raises(ValueError):
        s.load_head(tmp_path, pin, *pins[::-1])
    (tmp_path / "projection.i32").write_bytes(b"")
    with pytest.raises(ValueError):
        s.load_head(tmp_path, pin, *pins)


def _pos(prefix: tuple, token: int, probs: tuple, domain: str = s.RAW) -> s.Position:
    return s.Position(
        token,
        dict(zip((*s.D, 8, 9), np.log(probs).tolist())),
        domain,
        s.digest(list(prefix)),
    )


def test_no_splicing_and_missing_mass() -> None:
    a = [_pos(PREFIX[:i], v, ()) for i, v in enumerate(PREFIX)]
    b = a.copy()
    a.append(_pos(PREFIX, s.D[0], (0.6, 0.3)))
    b.append(_pos(PREFIX, s.D[1], (0.06, 0.03)))
    a.append(_pos(PREFIX + (s.D[0],), 8, (0.2, 0.3)))
    b.append(_pos(PREFIX + (s.D[1],), 8, (0.2, 0.3)))
    rep = s.compare(a, b, context=CTX)
    assert rep["eligible"] == []
    assert rep["diagnostic"] == 1 and rep["aligned"] == len(a) - 1
    row = rep["rows"][-1]
    assert abs(row["conditional_kl"]) < 1e-14
    assert row["p_missing"] is row["q_missing"] is None
    b[1] = _pos(PREFIX[:1], 55, ())
    rep = s.compare(a, b, context=CTX)
    assert rep["aligned"] == 2 and rep["action"] == 1 and rep["eligible"] == []
    assert s.compare(a, a[:-2] + [_pos(PREFIX, s.D[0], (0.4,))])["eligible"] == []
    with pytest.raises(ValueError):
        s.compare(a, [b[1]])


def test_bias_controls() -> None:
    p = np.array([0.23, 0.22, 0.19, 0.11, 0.25])
    base = _pos(PREFIX, 1, tuple(p[:4]))
    observations = [base, base]
    for i in range(2):
        for sign in (1, -1):
            biased = p.copy()
            biased[i] *= np.exp(sign * 0.1)
            observations.append(_pos(PREFIX, 1, tuple((biased / biased.sum())[:4])))
    observations.append(base)

    def full(row: s.Position) -> np.ndarray:
        outside = 1 - sum(np.exp(list(row.logp.values())))
        z = np.full(s.V, np.log(outside / (s.V - 4)))
        for token, value in row.logp.items():
            z[token] = value
        return z

    reference = np.stack([full(row) for row in observations])
    assert s.bias_audit(PREFIX, observations, reference=reference)["noise"] == 0
    with pytest.raises(ValueError, match="full logits"):
        s.bias_audit(PREFIX, observations)
    with pytest.raises(ValueError, match="denominator"):
        s.bias_audit(PREFIX, observations, reference=reference * 0)
    # The PI counterexample passes ratio checks even after seven observations.
    forged = []
    original = []
    for j in range(7):
        mass = np.array([0.04, 0.03, 0.02, 0.01, 0.9])
        if 2 <= j < 6:
            mass[(j - 2) // 2] *= np.exp(0.1 if j % 2 == 0 else -0.1)
        forged.append(_pos(PREFIX, 1, tuple(mass[:4] / mass[:4].sum())))
        original.append(full(_pos(PREFIX, 1, tuple((mass / mass.sum())[:4]))))
    with pytest.raises(ValueError, match="denominator"):
        s.bias_audit(PREFIX, forged, reference=np.stack(original))
    for index, replacement in [
        (2, base),
        (6, observations[2]),
        (2, _pos(PREFIX, 1, (0.2, 0.2))),
        (3, _pos(PREFIX, 1, tuple(p[:4]), s.LOCAL)),
    ]:
        bad = observations.copy()
        bad[index] = replacement
        with pytest.raises(ValueError):
            s.bias_audit(PREFIX, bad, reference=reference)
    with pytest.raises(ValueError):
        s.features(True, 1, False)


def test_reply_constant_normalization_and_role_isolation() -> None:
    flags = (True, False, True)
    matrix = np.array([[0.1, 0.2, 0.4, 0.5], [0.0, -0.2, 0.0, 0.0]])
    result = s.reply_bias(matrix, flags, "furniture/designer")
    assert tuple(result) == s.D
    np.testing.assert_allclose(
        list(result.values()), np.array([0.8, -0.2]) / np.sqrt(3)
    )
    assert s.reply_bias(matrix, flags, "wall_mounted/designer") == {}
    assert s.action_field((248069, 248068) + s.CHOICE) is None
    assert s.action_field((248069, 248059) + s.CHOICE) is None


def test_against_updates_and_direct_full_kl() -> None:
    """A's proposed step must mean the same thing after Worker feature encoding."""
    from scenesmith.scene_expert.slow_memory.opsd import loss

    np.testing.assert_array_equal(loss.projection(), s.permutation())
    z = np.random.default_rng(7).normal(size=s.V).astype("<f4")
    np.testing.assert_array_equal(s.project(z), loss.feature(z, loss.projection()))
    p = np.array([[0.10, 0.15, 0.45, 0.30], [0.24, 0.31, 0.25, 0.20]])
    q = np.array([[0.23, 0.32, 0.35, 0.10], [0.14, 0.16, 0.36, 0.34]])
    flags = [(True, False, False), (True, True, True)]
    w = np.array([0.5, 0.5])
    matrix, expected = loss.restricted_step(p[:, :2], q[:, :2], np.array(flags), w)
    changed = p.copy()
    for i, values in enumerate(flags):
        bias = s.reply_bias(matrix, values, "furniture/designer")
        changed[i, :2] *= np.exp(list(bias.values()))
        changed[i] /= changed[i].sum()
    actual = float(w @ (q * np.log(p / changed)).sum(axis=1))
    assert actual < 0 and abs(actual - expected) < 1e-14
