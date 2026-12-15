"""Pinned control packs stay in AFS. They can never produce expert rows."""

import json
import os
from pathlib import Path
from copy import deepcopy

import pytest
from scenesmith.scene_expert.qwen4.receipt_consumer import consume_controls, read_pair

pins = [
    (
        "68602ba4e63df2a8ba83a20e67e87f9da4a79eb695b4444bf501fe102df1c08c",
        "05edb97e424b3902829a7ada3c85abeea5c439b04bdcfac2be7d12a2ec6ab946",
    ),
    (
        "9033d8db99d00699f31a760d719ddddb4b4ad0b458c10dc9d66a789dae03a9f4",
        "92029cd20bdeb15c89285fbf61c38807e469bb31be4913813e1e9e0e9ccaa183",
    ),
]


@pytest.mark.skipif(
    not os.getenv("A_PROBE_ROOT"), reason="needs immutable B and PI controls"
)
def test_independent_readback():
    root = Path(os.environ["A_PROBE_ROOT"]) / "tmp/local_only"
    folders = [
        root / "scenersi_b_cpu_blind_32fe107/outputs/scenersi_b/b_blind_32fe107_02",
        root
        / "pi_evidence/20261215_joint_cd1886f/src/outputs/scenersi_b/pi_blind_20261215T122055979744787_357166",
    ]
    reports = []
    for folder, pair in zip(folders, pins, strict=True):
        report = consume_controls(folder, *pair)
        assert report["arms"] == 28 and len(report["splits"]) == 2
        assert not report["expert_rows"] and report["delivery"] is None
        reports.append(report)
        blind = json.loads((folder / "blind.json").read_bytes())["test_blind_forks"]
        for i, _, _ in report["splits"]:
            for tag in (
                "swap",
                "origin",
                "delivery",
                "link",
                "stale",
                "nan",
                "serial",
                "wrong_args",
            ):
                trial = deepcopy(blind["trials"][i])
                lane = trial["arms"]["M"]
                w = lane["writes"][0]
                if tag == "swap":
                    lane["writes"] = trial["arms"]["P"]["writes"]
                elif tag == "origin":
                    w["origin"] = "astra"
                elif tag == "delivery":
                    w["delivery"] = True
                elif tag == "link":
                    lane["outcome"]["pre"] = trial["pre"]
                elif tag == "stale":
                    w["frozen"] = "0" * 64
                elif tag == "nan":
                    w["landed"][0] = float("nan")
                elif tag == "serial":
                    w["selection"]["serial"] = "0" * 64
                else:
                    w["sent_args"]["x"] += 0.1
                with pytest.raises(ValueError):
                    read_pair(trial, blind["decisions"][i], i)
    assert reports[0] == reports[1]
    if folder := os.getenv("SCENERSI_Q4_TEST_EVIDENCE"):
        with (Path(folder) / "consumer.json").open("x") as out:
            json.dump(dict(pins=pins, report=reports[0]), out, indent=2)
