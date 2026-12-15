#!/usr/bin/env bash
# Install as control/entry.sh. Only the independently approved B release uses it.
set -euo pipefail
umask 077
[[ $# -eq 5 && "$1" = "${KIND:?}" && "$2" = "${RUN_ID:?}" && "$2" =~ ^[a-zA-Z0-9_-]{1,72}$ ]]
[[ "$3" = control/PLAN.json && "$4" = control/APPROVAL.json && "$5" = control/ALLOCATION.json ]]
[[ "$PWD" = "${RELEASE_TREE:?}" && ! -e "outputs/scenersi/$2" ]]
case "$1" in
  b_decisions) seconds=1785 ;;
  b_x|b_y|b_m|b_p) seconds=14385 ;;
  *) exit 2 ;;
esac
for k in PI_PLAN_SHA PI_ENTRY_SHA PI_SOURCE_SHA PI_APPROVAL_SHA; do
  [[ -v "$k" && "${!k}" =~ ^[0-9a-f]{64}$ ]] || exit 2
done
printf '%s  %s\n' "$PI_PLAN_SHA" "$3" "$PI_ENTRY_SHA" control/entry.sh "$PI_SOURCE_SHA" control/source.sha256 "$PI_APPROVAL_SHA" "$4" | sha256sum --quiet -c -
sha256sum --quiet -c control/source.sha256
test -s control/ORDER.json
test -s "$5"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$PWD"
export OPENAI_AGENTS_DISABLE_TRACING=1 OPENAI_AGENTS_DONT_LOG_MODEL_DATA=1 OPENAI_AGENTS_DONT_LOG_TOOL_DATA=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
unset PYTHONOPTIMIZE
exec timeout -k 15s "${seconds}s" .venv/bin/python -B -m scenesmith.scene_expert.astra.dev_cycle entry "$1" "$2"
