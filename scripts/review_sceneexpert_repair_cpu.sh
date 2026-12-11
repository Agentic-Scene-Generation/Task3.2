#!/usr/bin/env bash
# Run on the mounted project with the historical TRAIN archives and pinned CPU environments.
set -euo pipefail
export CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 OPENAI_AGENTS_DISABLE_TRACING=1
export OMP_NUM_THREADS=1 PYTHONPATH="$PWD"
evidence=$(mktemp -d tmp/sceneexpert_loop/repair_sft_review_XXXXXX)
echo "$evidence"
mkdir "$evidence/native" "$evidence/audit"
time .venv/bin/python -m scenesmith.scene_expert.slow_memory.repair_census --output "$evidence/native/census.json"
.venv/bin/python -m pytest -q tests/unit/test_sceneexpert_repair_policy.py \
  tests/unit/test_natural_visit.py tests/unit/test_protected_delivery.py tests/unit/test_success_trajectory.py \
  tests/unit/test_visit_review_evidence.py \
  tests/unit/test_scenersi_prospective_sources.py tests/unit/test_sceneexpert_review_revision.py \
  --junitxml="$evidence/audit/native.xml" | tee "$evidence/audit/native.log"
.venv_dpo/bin/python -m pytest --noconftest -q tests/unit/test_repair_sft_cpu.py \
  --junitxml="$evidence/audit/processor.xml" | tee "$evidence/audit/processor.log"
.venv/bin/python - "$evidence" <<'PY'
from pathlib import Path
import sys
import xml.etree.ElementTree as ET
for report in (Path(sys.argv[1]) / "audit").glob("*.xml"):
    root = ET.parse(report).getroot()
    if not root.findall(".//testcase") or root.findall(".//skipped"):
        raise SystemExit(f"Required CPU coverage missing from {report}")
PY
.venv/bin/python tmp/sceneexpert_loop/pi_v12_2325_20261209151928/pack_evidence.py \
  --native "$evidence/native" --audit-root "$evidence/audit" --out "$evidence/review.tar.gz"
