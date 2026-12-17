#!/usr/bin/env bash
# F1 release-tree contract only. No production route in the CPU review build.
set -euo pipefail
[[ $# == 5 && "$2" =~ ^[A-Za-z0-9_-]{1,72}$ ]] || exit 2
: "${ACP_JOB_UID:?}" "${ACP_WORKER_UID:?}"
case "$1" in
  f1_w_native) module=scenesmith.scene_expert.qwen4.native_score_v2 ;;
  f1_d|f1_c_[npzm]|f1_r|f1_update|f1_v_[01]off|f1_v_[01]on|f1_r2)
    module=scenesmith.scene_expert.slow_memory.opsd.entry_v2 ;;
  *) exit 2 ;;
esac
exec .venv/bin/python -B -m "$module" "$@"
