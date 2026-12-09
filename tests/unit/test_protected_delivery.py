"""Independent endpoint checks must follow the actual returned and final states."""

import hashlib

import pytest

from scenesmith.scene_expert.slow_memory.protected_delivery import protected_delivery


def test_complete_failed_rolled_back_or_partial(tmp_path):
    contract = dict(
        assignment_id="assignment",
        attempt_id="visit",
        raw_row_sha256="a" * 64,
        assessor_sha256="b" * 64,
        checks={"returned": ["collision"], "final": ["payload", "access"]},
    )
    measurement = {k: v for k, v in contract.items() if k != "checks"}
    for stage, names in contract["checks"].items():
        data = stage.encode()
        (tmp_path / stage).write_bytes(data)
        ref = {"path": stage, "sha256": hashlib.sha256(data).hexdigest()}
        measurement[stage] = dict(
            artifact=ref,
            checks={
                k: dict(outcome="pass", state_sha256=ref["sha256"], evidence=ref)
                for k in names
            },
        )
    assert protected_delivery(tmp_path, contract, measurement) == ("success", [])
    assert protected_delivery(tmp_path, contract, None)[0] == "unknown"
    del measurement["final"]["checks"]["access"]
    assert protected_delivery(tmp_path, contract, measurement) == (
        "unknown",
        ["final/access"],
    )
    measurement["final"]["checks"]["payload"]["outcome"] = "fail"
    assert protected_delivery(tmp_path, contract, measurement) == (
        "failure",
        ["final/payload", "final/access"],
    )
    measurement["final"]["checks"]["payload"]["state_sha256"] = measurement["returned"][
        "artifact"
    ]["sha256"]
    with pytest.raises(ValueError, match="another state"):
        protected_delivery(tmp_path, contract, measurement)
