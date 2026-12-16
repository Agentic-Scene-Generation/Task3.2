#!/usr/bin/env bash
# Install in control/entry.sh in the private release. Preparation never reads a key.
set -euo pipefail
umask 077
cd "${RELEASE_TREE:?}"
[[ "$(pwd -P)" = "$RELEASE_TREE" && ! -e .env && -x .venv/bin/python ]] || exit 2
R=/mnt/afs/task3_2/L202500276_lwz/projects/Task3.2-dev_lwz_pre_merge_v2
G="$R/tmp/sceneexpert_loop/renderer_runtime_preparation_144"
B=/mnt/afs/task3_2/L202500276_lwz
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OPENAI_AGENTS_DISABLE_TRACING=1
export OPENAI_AGENTS_DONT_LOG_MODEL_DATA=1 OPENAI_AGENTS_DONT_LOG_TOOL_DATA=1
export SCENEEXPERT_HSSD_DATA_DIR="$R/tmp/hssd_runtime_qwen38" SCENEEXPERT_DATA_DIR="$B/data"
export SCENEEXPERT_OPENCLIP_CHECKPOINT="$B/data/openclip/DFN5B-CLIP-ViT-H-14-378/open_clip_pytorch_model.bin"
export SCENEEXPERT_REQUIRE_LOCAL_OPENCLIP=1 HSSD_RETRIEVAL_BACKEND=clip
export SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR=/mnt/afs/task3_2/share_model/Memory/bge-m3
export SCENEEXPERT_DISABLE_BWRAP=1 SCENEEXPERT_CONVEX_MAX_OMP_THREADS=2 PYTHONHASHSEED=42
export SCENEEXPERT_RENDERER_SCOPE=eval158_private_mesa
export LD_LIBRARY_PATH="$G/private_lib:$G/software_gl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export LIBGL_ALWAYS_SOFTWARE=1 MESA_LOADER_DRIVER_OVERRIDE=swrast GALLIUM_DRIVER=llvmpipe
export LIBGL_DRIVERS_PATH="$G/software_gl/dri" __EGL_VENDOR_LIBRARY_FILENAMES="$G/software_gl/mesa_egl_vendor.json"
export VK_ICD_FILENAMES="" VK_DRIVER_FILES="" MESA_SHADER_CACHE_DISABLE=true LP_NUM_THREADS=2
export PYTHON_BIN="$PWD/.venv/bin/python"
unset PYTHONOPTIMIZE OPENAI_API_KEY OPENAI_BASE_URL GOOGLE_API_KEY SCENERSI_B_WORKER SCENERSI_B_SCOPE
[[ "${B_CAMPAIGN:?}" =~ ^[A-Za-z0-9_]{1,66}$ && "${RUN_ID:?}" =~ ^[A-Za-z0-9_]{1,72}$ ]]
unset SCENERSI_B_READ_AUDIT
# Later v1 stages require distinct signed control trees, UIDs and receipts
# while the campaign fingerprint requires the very same entry bytes.
if [[ $# -eq 5 && ( ( "$1" = b_y && "$RUN_ID" = "${B_CAMPAIGN}_y" ) ||
    ( "$1" = b_decisions && ( "$RUN_ID" = "${B_CAMPAIGN}_m" || "$RUN_ID" = "${B_CAMPAIGN}_p" ) ) ) ]]; then
    exec bash scenesmith/scene_expert/astra/dev_entry.sh "$@"
fi
[[ "$RUN_ID" = "${B_CAMPAIGN}_x" && "${KIND:?}" = b_x ]]
export SCENERSI_B_READ_AUDIT=1
journal="$(dirname "$PWD")/journal/$B_CAMPAIGN"
[[ -d "$journal" && ( "${1:-}" = review || ! -e "outputs/scenersi/$RUN_ID" ) ]]
if [[ $# -eq 1 && "$1" = prepare ]]; then
    sha256sum --quiet -c control/source.sha256
else
    printf '%s  %s\n' "${PI_SOURCE_SHA:?}" control/source.sha256 "${PI_ENTRY_SHA:?}" control/entry.sh | sha256sum --quiet -c -
    sha256sum --quiet -c control/source.sha256
fi
function check_cold_release() {
    if [[ "$1" != prepare && "$1" != review ]]; then
        [[ -f control/TERMS.json && ! -L control/TERMS.json && "${PI_TERMS_SHA:-}" =~ ^[a-f0-9]{64}$ ]] || { echo 'HOLD missing independent terms' >&2; return 2; }
        printf '%s  %s\n' "$PI_TERMS_SHA" control/TERMS.json | sha256sum --quiet -c -
    fi
    env -u SCENERSI_B_ASTRA_KEY CUDA_VISIBLE_DEVICES='' "$PYTHON_BIN" -B -m scenesmith.scene_expert.astra.x_release "$1" "$B_CAMPAIGN" "$journal"
}
if [[ $# -eq 1 && "$1" =~ ^(prepare|assemble|order|check|review)$ ]]; then
    check_cold_release "$1"
    exit 0
fi
[[ $# -eq 5 && "$1" = b_x && "${KIND:?}" = b_x && "$2" = "$RUN_ID" ]]
[[ -n "${SCENERSI_B_ASTRA_KEY:+present}" && "${PI_TERMS_SHA:?}" =~ ^[0-9a-f]{64}$ ]]
check_cold_release check
exec bash scenesmith/scene_expert/astra/dev_entry.sh "$@"
