"""Independent endpoint checks must follow the actual returned and final states."""

import hashlib
import json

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

        def evidence(outcome):
            path = tmp_path / (stage + outcome + ".json")
            path.write_text(
                json.dumps(
                    dict(stage=stage, artifact=ref, checks={k: outcome for k in names})
                )
            )
            return dict(
                path=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest()
            )

        measurement[stage] = dict(
            artifact=ref,
            checks={
                k: dict(
                    outcome="pass",
                    state_sha256=ref["sha256"],
                    evidence=evidence("pass"),
                )
                for k in names
            },
        )
    expected = {k: measurement[k]["artifact"] for k in contract["checks"]}
    assert protected_delivery(tmp_path, contract, measurement, expected=expected) == (
        "success",
        [],
    )
    assert (
        protected_delivery(tmp_path, contract, None, expected=expected)[0] == "unknown"
    )
    del measurement["final"]["checks"]["access"]
    assert protected_delivery(tmp_path, contract, measurement, expected=expected) == (
        "unknown",
        ["final/access"],
    )
    measurement["final"]["checks"]["payload"].update(
        outcome="fail", evidence=evidence("fail")
    )
    assert protected_delivery(tmp_path, contract, measurement, expected=expected) == (
        "failure",
        ["final/payload", "final/access"],
    )
    measurement["final"]["checks"]["payload"]["state_sha256"] = measurement["returned"][
        "artifact"
    ]["sha256"]
    with pytest.raises(ValueError, match="another state"):
        protected_delivery(tmp_path, contract, measurement, expected=expected)
