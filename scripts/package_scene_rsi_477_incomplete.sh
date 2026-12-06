#!/usr/bin/env bash
# Seal the existing partial review, then bind its checksum to the original allocation ledger.
set -euo pipefail
cd "${PROJECT_ROOT:?}"
: "${PLAN:?}" "${FROZEN_BATCH:?}" "${PI_APPROVAL:?}" "${ALLOCATION_RECEIPT:?}" "${REVIEW_DIR:?}" "${INCOMPLETE_REASON:?}"
packer="$PROJECT_ROOT/tmp/sceneexpert_loop/pi_477_guard_ddf5fb0_r93qwu9r/pi_pack_evidence.py"
parent="$REVIEW_DIR/incomplete.tar.gz"
output="$REVIEW_DIR/allocation_evidence.tar.gz"
if [[ ! -f "$parent" ]]; then
  "${PYTHON_BIN:?}" "$packer" --incomplete --output "$parent"
fi
"${PYTHON_BIN:?}" -m scenesmith.scene_expert.group_incomplete \
  --plan "$PLAN" --batch "$FROZEN_BATCH" --approval "$PI_APPROVAL" --allocation "$ALLOCATION_RECEIPT" \
  --incomplete-package "$parent" --output "$output"
