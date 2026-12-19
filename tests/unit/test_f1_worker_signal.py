"""Read-only Worker gate. No platform, release, or training entry points."""

from __future__ import annotations

from dataclasses import replace
from unittest.mock import patch

import pytest

from scenesmith.scene_expert.qwen4 import native_signal as signal
from scenesmith.scene_expert.qwen4.native_attribution import Audit


def test_field_normalization() -> None:
    """Two decimal tokens must not double a field's weight."""
    branches = tuple(signal.Branch(i, field, 0, (0, 1)) for i, field in enumerate(("x", "y", "y")))
    left = [[0.5, 0.5]] * 3
    right = [[0.75, 0.25], *left[1:]]
    result = signal.differences(branches, left, right)
    assert result["decision_tv"] == 0.125
    assert result["positions_changed"] == 1
    assert signal.differences(branches, left, left)["decision_tv"] == 0
    with pytest.raises(ValueError):
        signal.differences(branches, left, right[:-1])
    with pytest.raises(ValueError, match="probabilities"):
        signal.differences(branches, left, [[1, 0], *left[1:]])


def test_empty_witness_and_wrong_domain(tmp_path) -> None:
    """A synthetic probe cannot be requested as a formal or production reader."""
    case = signal.Action(None, None, None, None, None)
    with patch.object(signal, "_measure", side_effect=AssertionError) as read:
        for domain in ("", "production", "f1_r", "f1_update", "worker.synthetic.signal.v2"):
            with pytest.raises(ValueError, match="synthetic diagnostics only"):
                signal.probe(case, tmp_path, None, None, domain=domain)
        assert signal.probe(case, tmp_path, None, None, domain=signal.DOMAIN)["status"] == "UNKNOWN"
        read.assert_not_called()


def test_nonempty_mask_cannot_override_controller(tmp_path) -> None:
    """Defence in depth if a classifier ever returns conflicting evidence."""
    case = signal.Action(None, None, None, None, None)
    clean = Audit(unchanged=True, replayed=True, fallback="none", rewrite=False, candidates=(1,))
    for change in (
        {"unchanged": False},
        {"replayed": None},
        {"fallback": "wall"},
        {"fallback": "opening"},
        {"fallback": None},
        {"rewrite": True},
        {"candidates": ()},
    ):
        with (
            patch.object(signal.attr, "audit", return_value=replace(clean, **change)),
            patch.object(signal, "_inputs", side_effect=AssertionError) as prepare,
        ):
            result = signal.probe(case, tmp_path, object(), object(), domain=signal.DOMAIN)
            assert result["status"] in ("UNKNOWN", "BLOCKED")
            assert result["forwards"] == result["paired"] == result["trainable"] == 0
            prepare.assert_not_called()
