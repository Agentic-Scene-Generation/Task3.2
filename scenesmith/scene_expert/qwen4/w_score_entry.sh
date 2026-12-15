#!/usr/bin/env bash
# Release as control/entry.sh. Approval and allocation pins come from the signer.
set -euo pipefail
umask 077
test "$PWD" = "$(realpath "${RELEASE_TREE:?}")"
test "$#" -eq 5
test "$1" = w_score && test "$1" = "${KIND:?}" || exit 2
[[ "$2" =~ ^[a-zA-Z0-9_-]{1,72}$ && "$2" == "${RUN_ID:?}" ]]
test "$3" = control/PLAN.json
test "$4" = control/APPROVAL.json
test "$5" = control/ALLOCATION.json
for key in PI_PLAN_SHA PI_ENTRY_SHA PI_SOURCE_SHA PI_APPROVAL_SHA PI_ALLOCATION_SHA; do
  [[ "${!key}" =~ ^[a-f0-9]{64}$ ]]
done
printf '%s  %s\n' "$PI_PLAN_SHA" "$3" "$PI_ENTRY_SHA" control/entry.sh \
    "$PI_SOURCE_SHA" control/source.sha256 "$PI_APPROVAL_SHA" "$4" "$PI_ALLOCATION_SHA" "$5" | sha256sum -c -
sha256sum --quiet -c control/source.sha256
unset PYTHONOPTIMIZE SCENERSI_B_ASTRA_KEY
export PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export OPENAI_AGENTS_DISABLE_TRACING=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
limit=$(python -B -c 'import json,time;print(min(3570,int(json.load(open("control/APPROVAL.json"))["expires"]-time.time())-30))')
(( limit > 0 ))
exec timeout --kill-after=10s "$limit" python -B -m scenesmith.scene_expert.qwen4.w_score run
