#!/usr/bin/env bash
# Run SceneExpert critic-on probes in isolated processes with non-overlapping
# service ports. This script intentionally has no critic-off, embedding, or VLM
# annotation path: SceneBenchmark feedback is injected only into existing LLM
# critic prompts.
#
# Shared-base replay:
#   GENERATE_SHARED_BASE=true ... bash scripts/run_parallel_critic_on.sh
# generates OUTPUT_ROOT/shared_base and branches the critic run from it.
# To reuse a previous base, set BRANCH_FROM_SHARED_BASE=true and point
# SHARED_BASE_ROOT at either the prior output root or its shared_base directory.
# Output defaults to ``outputs/critic_probe/<run-id>``. Override it with
# OUTPUT_ROOT, ``--output-root <directory>``, or ``--output-dir <directory>``
# for disposable probes.

set -euo pipefail

# Bash parses top-level input incrementally. These probes can run for many
# hours, so replacing this file while a controller is still running can make
# that process read the beginning from the old file and the tail from the new
# one. Run the controller and every re-entered batch from one syntax-checked
# snapshot to keep a live run independent of later checkouts or edits.
if [ "${CRITIC_PROBE_SCRIPT_SNAPSHOT:-false}" != "true" ]; then
    source_script="$(readlink -f "${BASH_SOURCE[0]}")"
    source_script_dir="$(dirname "$source_script")"
    source_project_root="$(dirname "$source_script_dir")"
    snapshot_dir="$(mktemp -d "${TMPDIR:-/tmp}/critic-probe-script.XXXXXX")"
    snapshot_path="$snapshot_dir/run_parallel_critic_on.sh"
    snapshot_pid=""

    cleanup_script_snapshot() {
        rm -f -- "$snapshot_path"
        rmdir -- "$snapshot_dir" 2>/dev/null || true
    }
    forward_snapshot_signal() {
        if [ -n "$snapshot_pid" ] && kill -0 "$snapshot_pid" 2>/dev/null; then
            kill -s "$1" "$snapshot_pid" 2>/dev/null || true
        fi
    }
    trap cleanup_script_snapshot EXIT
    trap 'forward_snapshot_signal INT' INT
    trap 'forward_snapshot_signal TERM' TERM
    trap 'forward_snapshot_signal HUP' HUP

    cp -- "$source_script" "$snapshot_path"
    if ! bash -n "$snapshot_path"; then
        echo "ERROR: critic probe script snapshot failed syntax validation: $source_script" >&2
        exit 2
    fi
    env \
        CRITIC_PROBE_SCRIPT_SNAPSHOT=true \
        CRITIC_PROBE_SOURCE_SCRIPT_DIR="$source_script_dir" \
        CRITIC_PROBE_SOURCE_PROJECT_ROOT="$source_project_root" \
        bash "$snapshot_path" "$@" &
    snapshot_pid=$!
    if wait "$snapshot_pid"; then
        snapshot_exit_code=0
    else
        snapshot_exit_code=$?
        while kill -0 "$snapshot_pid" 2>/dev/null; do
            if wait "$snapshot_pid"; then
                snapshot_exit_code=0
            else
                snapshot_exit_code=$?
            fi
        done
    fi
    exit "$snapshot_exit_code"
fi

SCRIPT_DIR="${CRITIC_PROBE_SOURCE_SCRIPT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
PROJECT_ROOT="${CRITIC_PROBE_SOURCE_PROJECT_ROOT:-$(dirname "$SCRIPT_DIR")}"
cd "$PROJECT_ROOT"

# Critic probes normally run the non-memory harness. Memory experiments remain
# opt-in so an omitted environment variable cannot load BGE-M3 unexpectedly.
EXPERIMENT="${SCENEEXPERT_EXPERIMENT:-ablation_3_qwen3_harness}"
if [ -n "${PYTHON_BIN:-}" ]; then
    PYTHON_BIN="$PYTHON_BIN"
else
    # A linked worktree normally shares Task3.2's environment rather than
    # carrying its own .venv. Prefer either project-local location before the
    # host interpreter so every batch has Hydra and the SceneSmith deps.
    PYTHON_BIN="python"
    for candidate in \
        "$PROJECT_ROOT/.venv/bin/python" \
        "$PROJECT_ROOT/../../Task3.2/.venv/bin/python"; do
        if [ -x "$candidate" ]; then
            PYTHON_BIN="$candidate"
            break
        fi
    done
fi
if ! "$PYTHON_BIN" -c 'import hydra' >/dev/null 2>&1; then
    echo "ERROR: PYTHON_BIN cannot import hydra: $PYTHON_BIN" >&2
    echo "       Set PYTHON_BIN to the Task3.2 virtualenv interpreter." >&2
    exit 1
fi

# A linked worktree has no local ``models`` directory. Resolve BGE-M3 before
# launching any batch so hybrid/vector-memory workers cannot fail only after
# their retrieval servers have started. The shared-model fallback is derived
# from a sibling Task3.2 checkout when one exists, not from the worktree name.
MEMORY_EMBEDDING_MODEL_DIR="${SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR:-}"
if [ -z "$MEMORY_EMBEDDING_MODEL_DIR" ]; then
    MODEL_LAYOUT_ROOT="$PROJECT_ROOT"
    if [ -d "$PROJECT_ROOT/../../Task3.2" ]; then
        MODEL_LAYOUT_ROOT="$PROJECT_ROOT/../../Task3.2"
    fi
    for candidate in \
        "${SCENEEXPERT_MODELS_DIR:-}/bge-m3" \
        "$PROJECT_ROOT/models/bge-m3" \
        "$MODEL_LAYOUT_ROOT/models/bge-m3" \
        "$(cd "$MODEL_LAYOUT_ROOT/../../.." && pwd)/share_model/Memory/bge-m3"; do
        if [ -n "$candidate" ] && [ -d "$candidate" ]; then
            MEMORY_EMBEDDING_MODEL_DIR="$candidate"
            break
        fi
    done
fi
if [ "$EXPERIMENT" = "ablation_4b_qwen3_vector_memory" ] \
    || [ "$EXPERIMENT" = "ablation_4c_qwen3_hybrid_memory" ] \
    || [ "$EXPERIMENT" = "ablation_5_qwen3_full" ] \
    || [ "$EXPERIMENT" = "scene_rsi_community" ]; then
    if [ -z "$MEMORY_EMBEDDING_MODEL_DIR" ] || [ ! -d "$MEMORY_EMBEDDING_MODEL_DIR" ]; then
        echo "ERROR: local BGE-M3 directory is required for $EXPERIMENT" >&2
        echo "       Set SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR to a valid bge-m3 directory." >&2
        exit 1
    fi
    export SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR="$MEMORY_EMBEDDING_MODEL_DIR"
fi
MODEL_NAME="${MODEL_NAME:-${SCENEEXPERT_MODEL_ID:-Qwen3.6-27B-Q8_0}}"
RUN_ID="${RUN_ID:-critic_on_$(date +%Y-%m-%d_%H-%M-%S)}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$PROJECT_ROOT/outputs/critic_probe/$RUN_ID}"
CASE_SET="${CASE_SET:-new3}"
SCENE_SELECTION="${SCENE_SELECTION:-all}"
SCENE_SELECTION_EXPLICIT="false"
SCENEEVAL_SIZE="${SCENEEVAL_SIZE:-100}"
SCENEEVAL_ANNOTATIONS="${SCENEEVAL_ANNOTATIONS:-$SCRIPT_DIR/assets/annotations.csv}"
# Custom prompt suites are deliberately independent from SceneEval: unlike
# SceneEval, their case IDs do not need to be consecutive integers.
PROMPT_CSV="${PROMPT_CSV:-}"
PROMPT_CSV_SHA256=""
DIFFICULTY_SELECTION="${DIFFICULTY_SELECTION:-all}"
CLI_PARALLELISM=""
REPLAY_FROM_PATH="${REPLAY_FROM_PATH:-}"
REPLAY_MODE="${REPLAY_MODE:-floor_plan}"
RESUME_FURNITURE_RENDER_MODE=""

usage() {
    cat <<'EOF'
Usage: bash scripts/run_parallel_critic_on.sh [options]

Options:
  --case-set <set>         new3 (default), legacy8, sceneeval100, sceneeval500,
                           or promptcsv
  --scene-eval <size>      run SceneEval-100 or SceneEval-500 (size: 100 or 500)
  --prompt-csv <path>      run an independent prompt CSV; selects promptcsv
  --difficulty <levels>    SceneEval difficulty: all (default), easy, medium, hard,
                           or a comma-separated combination
  --parallelism <count>    number of scene batches to run concurrently (default: 1)
  --scenes <selection>     all, or a comma-separated list chosen from:
                           the selected case registry
  --output-root <dir>      write probe output below <dir>
  --output-dir <dir>       alias for --output-root
  --resume-from <dir>      reuse prior critic batch outputs below <dir>
  --resume-mode <mode>     floor_plan (default), furniture_initial_render, or
                           furniture_latest_render
  -h, --help               show this help

Case registries:
  new3      bedroom, office, long_living_room
  legacy8   default_bedroom, default_living_room, default_classroom,
            default_rustic_bedroom, meeting_room_mixed_edge_seating,
            study_desk_access_crunch, bedroom_bedside_blockage,
            dining_room_service_squeeze
  sceneeval100  IDs 0-99 from scripts/assets/annotations.csv
  sceneeval500  IDs 0-499 from scripts/assets/annotations.csv
  promptcsv     arbitrary unique IDs from --prompt-csv (or PROMPT_CSV).
                Required columns: ID, Description, Difficulty, SceneScope.
                Optional CriticGoal becomes the per-case critic goal.

Examples:
  bash scripts/run_parallel_critic_on.sh --scene-eval 100 --parallelism 4
  bash scripts/run_parallel_critic_on.sh --scene-eval 500 --difficulty hard --parallelism 2
  bash scripts/run_parallel_critic_on.sh --case-set sceneeval100 --difficulty easy,medium
  bash scripts/run_parallel_critic_on.sh --prompt-csv scripts/assets/style_prompt_cases.csv --parallelism 4

CASE_FILTER remains available for legacy substring filtering when --scenes is
not supplied. An explicit --scenes selection takes precedence. A reusable
shared base must use the same case registry and fixed scene ordering.
EOF
}

# Internal children receive positional batch payloads and must bypass the
# public option parser. The top-level parser accepts options in any order.
if [ "${1:-}" != "--internal-run-batch" ]; then
    while [ "$#" -gt 0 ]; do
        case "$1" in
            --output-root|--output-dir)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: $1 requires a directory" >&2
                    exit 2
                fi
                OUTPUT_ROOT="$2"
                shift 2
                ;;
            --output-root=*|--output-dir=*)
                OUTPUT_ROOT="${1#*=}"
                if [ -z "$OUTPUT_ROOT" ]; then
                    echo "ERROR: --output-root/--output-dir requires a directory" >&2
                    exit 2
                fi
                shift
                ;;
            --scenes)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: --scenes requires all or a comma-separated scene list" >&2
                    exit 2
                fi
                SCENE_SELECTION="$2"
                SCENE_SELECTION_EXPLICIT="true"
                shift 2
                ;;
            --scenes=*)
                SCENE_SELECTION="${1#*=}"
                if [ -z "$SCENE_SELECTION" ]; then
                    echo "ERROR: --scenes requires all or a comma-separated scene list" >&2
                    exit 2
                fi
                SCENE_SELECTION_EXPLICIT="true"
                shift
                ;;
            --case-set)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: --case-set requires new3, legacy8, sceneeval100, or sceneeval500" >&2
                    exit 2
                fi
                CASE_SET="$2"
                shift 2
                ;;
            --case-set=*)
                CASE_SET="${1#*=}"
                if [ -z "$CASE_SET" ]; then
                    echo "ERROR: --case-set requires new3, legacy8, sceneeval100, or sceneeval500" >&2
                    exit 2
                fi
                shift
                ;;
            --scene-eval)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: --scene-eval requires 100 or 500" >&2
                    exit 2
                fi
                CASE_SET="sceneeval"
                SCENEEVAL_SIZE="$2"
                shift 2
                ;;
            --scene-eval=*)
                CASE_SET="sceneeval"
                SCENEEVAL_SIZE="${1#*=}"
                if [ -z "$SCENEEVAL_SIZE" ]; then
                    echo "ERROR: --scene-eval requires 100 or 500" >&2
                    exit 2
                fi
                shift
                ;;
            --prompt-csv)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: --prompt-csv requires a CSV path" >&2
                    exit 2
                fi
                PROMPT_CSV="$2"
                CASE_SET="promptcsv"
                shift 2
                ;;
            --prompt-csv=*)
                PROMPT_CSV="${1#*=}"
                if [ -z "$PROMPT_CSV" ]; then
                    echo "ERROR: --prompt-csv requires a CSV path" >&2
                    exit 2
                fi
                CASE_SET="promptcsv"
                shift
                ;;
            --difficulty|--difficulties)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: $1 requires all, easy, medium, hard, or a comma-separated combination" >&2
                    exit 2
                fi
                DIFFICULTY_SELECTION="$2"
                shift 2
                ;;
            --difficulty=*|--difficulties=*)
                DIFFICULTY_SELECTION="${1#*=}"
                if [ -z "$DIFFICULTY_SELECTION" ]; then
                    echo "ERROR: --difficulty requires all, easy, medium, hard, or a comma-separated combination" >&2
                    exit 2
                fi
                shift
                ;;
            --parallelism|--concurrency)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: $1 requires a positive integer" >&2
                    exit 2
                fi
                CLI_PARALLELISM="$2"
                shift 2
                ;;
            --parallelism=*|--concurrency=*)
                CLI_PARALLELISM="${1#*=}"
                if [ -z "$CLI_PARALLELISM" ]; then
                    echo "ERROR: --parallelism requires a positive integer" >&2
                    exit 2
                fi
                shift
                ;;
            --resume-from)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: --resume-from requires a directory" >&2
                    exit 2
                fi
                REPLAY_FROM_PATH="$2"
                shift 2
                ;;
            --resume-from=*)
                REPLAY_FROM_PATH="${1#*=}"
                if [ -z "$REPLAY_FROM_PATH" ]; then
                    echo "ERROR: --resume-from requires a directory" >&2
                    exit 2
                fi
                shift
                ;;
            --resume-mode)
                if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                    echo "ERROR: --resume-mode requires floor_plan, furniture_initial_render, or furniture_latest_render" >&2
                    exit 2
                fi
                REPLAY_MODE="$2"
                shift 2
                ;;
            --resume-mode=*)
                REPLAY_MODE="${1#*=}"
                if [ -z "$REPLAY_MODE" ]; then
                    echo "ERROR: --resume-mode requires floor_plan, furniture_initial_render, or furniture_latest_render" >&2
                    exit 2
                fi
                shift
                ;;
            -h|--help)
                usage
                exit 0
                ;;
            *)
                echo "ERROR: unknown argument: $1" >&2
                usage >&2
                exit 2
                ;;
        esac
    done
fi

case "${CASE_SET,,}" in
    old8) CASE_SET="legacy8" ;;
    new3|legacy8) CASE_SET="${CASE_SET,,}" ;;
    sceneeval|scene-eval) CASE_SET="sceneeval${SCENEEVAL_SIZE}" ;;
    sceneeval100|sceneeval-100|sceneeval_100) CASE_SET="sceneeval100"; SCENEEVAL_SIZE=100 ;;
    sceneeval500|sceneeval-500|sceneeval_500) CASE_SET="sceneeval500"; SCENEEVAL_SIZE=500 ;;
    promptcsv|prompt-csv|customcsv|custom-csv) CASE_SET="promptcsv" ;;
    *)
        echo "ERROR: CASE_SET must be new3, legacy8, sceneeval100, sceneeval500, or promptcsv; got '$CASE_SET'" >&2
        exit 2
        ;;
esac
if [[ "$SCENEEVAL_SIZE" != "100" && "$SCENEEVAL_SIZE" != "500" ]]; then
    echo "ERROR: SceneEval size must be 100 or 500, got '$SCENEEVAL_SIZE'" >&2
    exit 2
fi
if [ "$CASE_SET" = "promptcsv" ] && [ -z "$PROMPT_CSV" ]; then
    echo "ERROR: promptcsv requires --prompt-csv <path> or PROMPT_CSV" >&2
    exit 2
fi

SCENE_BATCH_SIZE="${SCENE_BATCH_SIZE:-1}"
SCENE_WORKERS_PER_PROCESS="${SCENE_WORKERS_PER_PROCESS:-1}"
# Native Drake/solver crashes cannot be caught in-process.  Keep two clean
# process retries by default; only failures classified as transient retry.
SCENE_RETRY_ATTEMPTS="${SCENE_RETRY_ATTEMPTS:-2}"
# A complete shared base is required before critic branches can start.  Native
# rendering services occasionally disconnect near floor-plan export, so retry
# only failed shared-base scenes once in fresh, serialized batch processes.
SHARED_BASE_BATCH_RETRIES="${SHARED_BASE_BATCH_RETRIES:-1}"
SHARED_BASE_RETRY_PARALLELISM="${SHARED_BASE_RETRY_PARALLELISM:-1}"
SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE="${SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE:-false}"
CRITIC_PROBE_PARALLEL="${CRITIC_PROBE_PARALLEL:-true}"
# A Qwen llama-server already reserves tens of GiB in the ACP cgroup.  Keep
# one Python scene process by default; callers can opt into more concurrency
# explicitly after checking the allocation budget.
CRITIC_PROBE_INNER_PARALLELISM="${CRITIC_PROBE_INNER_PARALLELISM:-1}"
CRITIC_PROBE_MAX_SAFE_INNER_PARALLELISM="${CRITIC_PROBE_MAX_SAFE_INNER_PARALLELISM:-1}"
CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM="${CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM:-false}"
CRITIC_PROBE_PORT_BASE="${CRITIC_PROBE_PORT_BASE:-9000}"
CRITIC_PROBE_PORT_BLOCK_SIZE="${CRITIC_PROBE_PORT_BLOCK_SIZE:-400}"
CRITIC_PROBE_SHUTDOWN_GRACE_SECONDS="${CRITIC_PROBE_SHUTDOWN_GRACE_SECONDS:-30}"
# Continue other batches after one batch fails; the script still exits nonzero
# after all batches finish if any batch failed. Set false for fail-fast mode.
CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE="${CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE:-true}"

if [ -n "$CLI_PARALLELISM" ]; then
    CRITIC_PROBE_INNER_PARALLELISM="$CLI_PARALLELISM"
    CRITIC_PROBE_PARALLEL="true"
    # A command-line concurrency value is an explicit resource opt-in. The
    # environment-only path retains the conservative safety ceiling below.
    CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM="true"
fi

PIPELINE_STOP_STAGE="${PIPELINE_STOP_STAGE:-manipuland}"
# Keep strict furniture-stage validation by default. Set this to false only
# when intentionally allowing unresolved furniture hard constraints through.
# Example: FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS=false bash scripts/run_parallel_critic_on.sh
FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS="${FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS:-true}"
# Preserve failed quality trajectories and final renders by default in probes.
# Production experiments keep their base-config default of "strict".
QUALITY_FAILURE_POLICY="${QUALITY_FAILURE_POLICY:-degraded}"
# A typed scene-local failure remains visible in artifacts and metrics but does
# not block critic-probe batches. Shared-base generation overrides this to strict.
SCENE_FAILURE_POLICY="${SCENE_FAILURE_POLICY:-record}"
# Stream active Chat Completions so the HTTP read timeout measures idle time,
# not the total duration of a long llama.cpp generation. The client wrapper
# assembles the chunks back into the standard non-streaming response contract.
SCENEEXPERT_CHAT_COMPLETIONS_STREAM="${SCENEEXPERT_CHAT_COMPLETIONS_STREAM:-true}"
BRANCH_FROM_SHARED_BASE="${BRANCH_FROM_SHARED_BASE:-false}"
SHARED_BASE_STOP_STAGE="${SHARED_BASE_STOP_STAGE:-floor_plan}"
SHARED_BASE_ROOT="${SHARED_BASE_ROOT:-}"
GENERATE_SHARED_BASE="${GENERATE_SHARED_BASE:-false}"
MAX_CASES="${MAX_CASES:-0}"
CASE_FILTER="${CASE_FILTER:-}"
INCLUDE_HOLDOUT_CASES="${INCLUDE_HOLDOUT_CASES:-false}"
DRY_RUN="${DRY_RUN:-false}"
SCENEEVAL_AFTER_RUN="${SCENEEVAL_AFTER_RUN:-auto}"
CRITIC_PROBE_RENDER_FINAL_VIEWS="${CRITIC_PROBE_RENDER_FINAL_VIEWS:-false}"
CRITIC_PROBE_FINAL_VIEW_PARALLELISM="${CRITIC_PROBE_FINAL_VIEW_PARALLELISM:-1}"
CRITIC_PROBE_FINAL_VIEW_RESOLUTION="${CRITIC_PROBE_FINAL_VIEW_RESOLUTION:-1536}"
CRITIC_PROBE_FINAL_VIEW_SAMPLES="${CRITIC_PROBE_FINAL_VIEW_SAMPLES:-4}"
CRITIC_PROBE_FINAL_VIEW_ENGINE="${CRITIC_PROBE_FINAL_VIEW_ENGINE:-eevee}"
FINAL_VIEW_PYTHON_BIN="${FINAL_VIEW_PYTHON_BIN:-$PYTHON_BIN}"
DISABLE_ARTICULATED="${SCENEEXPERT_DISABLE_ARTICULATED:-false}"
DISABLE_MATERIALS="${SCENEEXPERT_DISABLE_MATERIALS:-false}"
DISABLE_BWRAP="${SCENEEXPERT_DISABLE_BWRAP:-false}"
# The probe uses only external BlenderServer instances. Avoid importing bpy in
# the controller process, which otherwise allocates hundreds of idle threads.
SKIP_MAIN_BPY_IMPORT="${SCENEEXPERT_SKIP_MAIN_BPY_IMPORT:-true}"
HSSD_RETRIEVAL_BACKEND="${HSSD_RETRIEVAL_BACKEND:-clip}"
HSSD_RENDERED_ASSET_CHOICE="${HSSD_RENDERED_ASSET_CHOICE:-false}"
HSSD_ZVEC_COLLECTION_PATH="${HSSD_ZVEC_COLLECTION_PATH:-}"
HSSD_ALL_ASSETS_MANIFEST_PATH="${HSSD_ALL_ASSETS_MANIFEST_PATH:-}"
HSSD_EMBEDDING_BASE_URL="${HSSD_EMBEDDING_BASE_URL:-http://127.0.0.1:8014}"
# A directory check alone is insufficient for BGE-M3: recent Transformers
# releases reject pickle checkpoints when the active Torch is too old. Load it
# once in the controller before any batch starts so an incompatible runtime
# cannot waste several retrieval-server startups and produce failed batches.
# Memory embedding is opt-in. Critic replays use the harness by default and
# must not start BGE-M3 merely because the model directory is present.
SCENEEXPERT_MEMORY_EMBEDDING_PREFLIGHT="${SCENEEXPERT_MEMORY_EMBEDDING_PREFLIGHT:-false}"
# os.cpu_count() sees the host's 192 logical CPUs in the CCI container.  A
# critic replay should never inherit the 32-thread YAML default implicitly:
# each isolated decomposition server gets a small explicit cap.
CONVEX_MAX_OMP_THREADS="${SCENEEXPERT_CONVEX_MAX_OMP_THREADS:-2}"
# Native BLAS/OpenMP libraries otherwise see all host CPUs. Six simultaneous
# BGE initializations can then create more than one thousand threads before
# scene generation even starts.
SCENEEXPERT_OMP_NUM_THREADS="${SCENEEXPERT_OMP_NUM_THREADS:-2}"

INTERNAL_RUN_BATCH="false"
if [ "${1:-}" = "--internal-run-batch" ]; then
    INTERNAL_RUN_BATCH="true"
fi

# Match the classmate's vLLM run. The agent code maps these values to Qwen
# directives: none/minimal -> /no_think, all other values -> /think.
# Keep them as environment overrides so an ablation can change one stage
# without editing this script.
FLOOR_PLAN_DESIGNER_THINKING="${FLOOR_PLAN_DESIGNER_THINKING:-high}"
FLOOR_PLAN_CRITIC_THINKING="${FLOOR_PLAN_CRITIC_THINKING:-high}"
FURNITURE_DESIGNER_THINKING="${FURNITURE_DESIGNER_THINKING:-low}"
FURNITURE_CRITIC_THINKING="${FURNITURE_CRITIC_THINKING:-low}"
WALL_DESIGNER_THINKING="${WALL_DESIGNER_THINKING:-none}"
WALL_CRITIC_THINKING="${WALL_CRITIC_THINKING:-none}"
CEILING_DESIGNER_THINKING="${CEILING_DESIGNER_THINKING:-none}"
CEILING_CRITIC_THINKING="${CEILING_CRITIC_THINKING:-none}"
MANIPULAND_DESIGNER_THINKING="${MANIPULAND_DESIGNER_THINKING:-none}"
MANIPULAND_CRITIC_THINKING="${MANIPULAND_CRITIC_THINKING:-none}"

export OPENAI_API_KEY="${OPENAI_API_KEY:-sk-123}"
export OPENAI_BASE_URL="${OPENAI_BASE_URL:-http://127.0.0.1:8002/v1}"
export OPENAI_USE_RESPONSES="false"
export SCENEEXPERT_MODEL_ID="$MODEL_NAME"

# Match the ACP hybrid-memory job environment while keeping one worker per
# shell process for forkserver-safe parallel scene runs.
export SCENEEXPERT_MEMORY_EMBEDDING_DEVICE="cpu"
export SCENEEXPERT_MEMORY_EMBEDDING_INDEX_DEVICE="cpu"
export SCENEEXPERT_MEMORY_INDEX_AUTO_BUILD_MISSING="1"
export SCENEEXPERT_MP_START_METHOD="forkserver"
export OMP_NUM_THREADS="$SCENEEXPERT_OMP_NUM_THREADS"
export MKL_NUM_THREADS="$SCENEEXPERT_OMP_NUM_THREADS"
export OPENBLAS_NUM_THREADS="$SCENEEXPERT_OMP_NUM_THREADS"
export NUMEXPR_NUM_THREADS="$SCENEEXPERT_OMP_NUM_THREADS"

normalize_bool() {
    case "${1,,}" in
        1|true|yes|y|on) printf 'true' ;;
        0|false|no|n|off|'') printf 'false' ;;
        *) return 1 ;;
    esac
}

normalize_difficulty_selection() {
    local raw="${1,,}" level seen="," normalized=""
    raw="${raw//[[:space:]]/}"
    if [ -z "$raw" ] || [[ "$raw" == ,* || "$raw" == *, || "$raw" == *,,* ]]; then
        return 1
    fi
    IFS=',' read -r -a difficulty_levels <<< "$raw"
    for level in "${difficulty_levels[@]}"; do
        case "$level" in
            all)
                if [ "${#difficulty_levels[@]}" -ne 1 ]; then
                    return 1
                fi
                printf 'all'
                return 0
                ;;
            easy|medium|hard) ;;
            *) return 1 ;;
        esac
        if [[ "$seen" == *",$level,"* ]]; then
            return 1
        fi
        seen+="$level,"
        if [ -n "$normalized" ]; then normalized+=","; fi
        normalized+="$level"
    done
    printf '%s' "$normalized"
}

require_positive_integer() {
    local name="$1"
    local value="$2"
    if [[ ! "$value" =~ ^[0-9]+$ ]] || [ "$value" -lt 1 ]; then
        echo "ERROR: $name must be a positive integer, got '$value'" >&2
        exit 1
    fi
}

next_stage_after() {
    case "$1" in
        floor_plan) printf 'furniture' ;;
        furniture) printf 'wall_mounted' ;;
        wall_mounted) printf 'ceiling_mounted' ;;
        ceiling_mounted) printf 'manipuland' ;;
        *) return 1 ;;
    esac
}

pipeline_stage_index() {
    case "$1" in
        floor_plan) printf '0' ;;
        furniture) printf '1' ;;
        wall_mounted) printf '2' ;;
        ceiling_mounted) printf '3' ;;
        manipuland) printf '4' ;;
        *) return 1 ;;
    esac
}

csv_quote() {
    local value="$1"
    value=${value//\"/\"\"}
    printf '"%s"' "$value"
}

normalize_replay_source_root() {
    local requested_root="$1"
    local candidate

    if [ ! -d "$requested_root" ]; then
        echo "ERROR: --resume-from directory does not exist: $requested_root" >&2
        return 1
    fi

    # Normal runs write batches below <output>/critic_on, while a shared base
    # uses <output>/shared_base. Accept those output roots and either already
    # normalized batch root.
    for candidate in "$requested_root" "$requested_root/critic_on" "$requested_root/shared_base"; do
        if find "$candidate" -mindepth 1 -maxdepth 1 -type d \
            -name 'batch_[0-9][0-9][0-9]' -print -quit 2>/dev/null | grep -q .; then
            printf '%s' "$candidate"
            return 0
        fi
    done

    # Permit targeting one failed batch; its parent is the batch root used by
    # run_batch below.
    if [[ "$(basename "$requested_root")" =~ ^batch_[0-9]{3}$ ]]; then
        printf '%s' "$(dirname "$requested_root")"
        return 0
    fi

    echo "ERROR: --resume-from must be an output root, critic_on/shared_base root, or batch_XXX directory containing reusable batches: $requested_root" >&2
    return 1
}

normalize_shared_base_root() {
    local requested_root="$1"
    local candidate batch_csv

    if [ ! -d "$requested_root" ]; then
        echo "ERROR: SHARED_BASE_ROOT does not exist: $requested_root" >&2
        return 1
    fi

    # An output root may contain both critic_on/ and shared_base/. Prefer the
    # immutable shared base explicitly; critic_on batches are later-stage
    # results and must never be selected just because they also have manifests.
    for candidate in "$requested_root/shared_base" "$requested_root"; do
        for batch_csv in "$candidate"/batch_[0-9][0-9][0-9]/batch_cases.csv; do
            if [ -f "$batch_csv" ]; then
                readlink -f "$candidate"
                return 0
            fi
        done
    done

    echo "ERROR: SHARED_BASE_ROOT has no reusable batch manifests: $requested_root" >&2
    echo "       Expected batch_NNN/batch_cases.csv under that directory or its shared_base/ child." >&2
    return 1
}

require_positive_integer SCENE_BATCH_SIZE "$SCENE_BATCH_SIZE"
require_positive_integer SCENE_WORKERS_PER_PROCESS "$SCENE_WORKERS_PER_PROCESS"
if [[ ! "$SCENE_RETRY_ATTEMPTS" =~ ^[0-9]+$ ]]; then
    echo "ERROR: SCENE_RETRY_ATTEMPTS must be a non-negative integer, got '$SCENE_RETRY_ATTEMPTS'" >&2
    exit 1
fi
if [[ ! "$SHARED_BASE_BATCH_RETRIES" =~ ^[0-9]+$ ]]; then
    echo "ERROR: SHARED_BASE_BATCH_RETRIES must be a non-negative integer, got '$SHARED_BASE_BATCH_RETRIES'" >&2
    exit 1
fi
require_positive_integer SHARED_BASE_RETRY_PARALLELISM "$SHARED_BASE_RETRY_PARALLELISM"
require_positive_integer CRITIC_PROBE_INNER_PARALLELISM "$CRITIC_PROBE_INNER_PARALLELISM"
require_positive_integer CRITIC_PROBE_MAX_SAFE_INNER_PARALLELISM "$CRITIC_PROBE_MAX_SAFE_INNER_PARALLELISM"
require_positive_integer CRITIC_PROBE_PORT_BASE "$CRITIC_PROBE_PORT_BASE"
require_positive_integer CRITIC_PROBE_PORT_BLOCK_SIZE "$CRITIC_PROBE_PORT_BLOCK_SIZE"
require_positive_integer CRITIC_PROBE_SHUTDOWN_GRACE_SECONDS "$CRITIC_PROBE_SHUTDOWN_GRACE_SECONDS"
require_positive_integer CRITIC_PROBE_FINAL_VIEW_PARALLELISM "$CRITIC_PROBE_FINAL_VIEW_PARALLELISM"
require_positive_integer CRITIC_PROBE_FINAL_VIEW_RESOLUTION "$CRITIC_PROBE_FINAL_VIEW_RESOLUTION"
require_positive_integer CRITIC_PROBE_FINAL_VIEW_SAMPLES "$CRITIC_PROBE_FINAL_VIEW_SAMPLES"
if [ -n "$CONVEX_MAX_OMP_THREADS" ]; then
    require_positive_integer SCENEEXPERT_CONVEX_MAX_OMP_THREADS "$CONVEX_MAX_OMP_THREADS"
fi
require_positive_integer SCENEEXPERT_OMP_NUM_THREADS "$SCENEEXPERT_OMP_NUM_THREADS"

if ! DIFFICULTY_SELECTION="$(normalize_difficulty_selection "$DIFFICULTY_SELECTION")"; then
    echo "ERROR: DIFFICULTY_SELECTION/--difficulty must be all or a unique comma-separated selection of easy, medium, hard" >&2
    exit 2
fi
if [[ "$CASE_SET" != sceneeval* && "$CASE_SET" != "promptcsv" && "$DIFFICULTY_SELECTION" != "all" ]]; then
    echo "ERROR: --difficulty is supported only with SceneEval or promptcsv case sets" >&2
    exit 2
fi
CRITIC_PROBE_FINAL_VIEW_ENGINE="${CRITIC_PROBE_FINAL_VIEW_ENGINE,,}"
if [[ "$CRITIC_PROBE_FINAL_VIEW_ENGINE" != "eevee" && "$CRITIC_PROBE_FINAL_VIEW_ENGINE" != "cycles" ]]; then
    echo "ERROR: CRITIC_PROBE_FINAL_VIEW_ENGINE must be eevee or cycles" >&2
    exit 2
fi
case "${SCENEEVAL_AFTER_RUN,,}" in
    auto)
        if [[ "$CASE_SET" == sceneeval* ]]; then
            SCENEEVAL_AFTER_RUN=true
        else
            SCENEEVAL_AFTER_RUN=false
        fi
        ;;
    true|false) ;;
    *)
        echo "ERROR: SCENEEVAL_AFTER_RUN must be auto, true, or false" >&2
        exit 2
        ;;
esac

if [ $((CRITIC_PROBE_PORT_BASE + 374)) -gt 65535 ]; then
    echo "ERROR: CRITIC_PROBE_PORT_BASE leaves no room for one 375-port service block: $CRITIC_PROBE_PORT_BASE" >&2
    exit 2
fi
max_port_slot=$(((65535 - CRITIC_PROBE_PORT_BASE - 374) / CRITIC_PROBE_PORT_BLOCK_SIZE + 1))
if [ "$max_port_slot" -lt 1 ] \
    || [ "$CRITIC_PROBE_INNER_PARALLELISM" -gt "$max_port_slot" ]; then
    echo "ERROR: parallelism $CRITIC_PROBE_INNER_PARALLELISM does not fit the configured service-port range" >&2
    echo "       base=$CRITIC_PROBE_PORT_BASE block=$CRITIC_PROBE_PORT_BLOCK_SIZE max_parallelism=$max_port_slot" >&2
    exit 2
fi

if ! CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM="$(normalize_bool "$CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM")"; then
    echo "ERROR: CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM must be true or false" >&2
    exit 1
fi

if [ "$CRITIC_PROBE_PORT_BLOCK_SIZE" -lt 375 ]; then
    echo "ERROR: CRITIC_PROBE_PORT_BLOCK_SIZE must be at least 375" >&2
    exit 1
fi
if ! CRITIC_PROBE_PARALLEL="$(normalize_bool "$CRITIC_PROBE_PARALLEL")"; then
    echo "ERROR: CRITIC_PROBE_PARALLEL must be true or false" >&2
    exit 1
fi
if ! BRANCH_FROM_SHARED_BASE="$(normalize_bool "$BRANCH_FROM_SHARED_BASE")"; then
    echo "ERROR: BRANCH_FROM_SHARED_BASE must be true or false" >&2
    exit 1
fi
if ! GENERATE_SHARED_BASE="$(normalize_bool "$GENERATE_SHARED_BASE")"; then
    echo "ERROR: GENERATE_SHARED_BASE must be true or false" >&2
    exit 1
fi
if [ -n "$REPLAY_FROM_PATH" ]; then
    if [ "$GENERATE_SHARED_BASE" != "false" ]; then
        echo "ERROR: --resume-from cannot be combined with GENERATE_SHARED_BASE=true" >&2
        exit 2
    fi
    case "$REPLAY_MODE" in
        floor_plan)
            RESUME_FURNITURE_RENDER_MODE=""
            ;;
        furniture_initial_render)
            RESUME_FURNITURE_RENDER_MODE="initial"
            ;;
        furniture_latest_render)
            RESUME_FURNITURE_RENDER_MODE="latest"
            ;;
        *)
            echo "ERROR: --resume-mode must be floor_plan, furniture_initial_render, or furniture_latest_render" >&2
            exit 2
            ;;
    esac
    BRANCH_FROM_SHARED_BASE="true"
    if ! SHARED_BASE_ROOT="$(normalize_replay_source_root "$REPLAY_FROM_PATH")"; then
        exit 2
    fi
    # Both furniture-render modes add a saved furniture snapshot before the
    # furniture stage; floor-plan resume starts from the persisted geometry.
    SHARED_BASE_STOP_STAGE="floor_plan"
elif [ "$REPLAY_MODE" != "floor_plan" ]; then
    echo "ERROR: --resume-mode requires --resume-from" >&2
    exit 2
fi
if ! DRY_RUN="$(normalize_bool "$DRY_RUN")"; then
    echo "ERROR: DRY_RUN must be true or false" >&2
    exit 1
fi
if ! INCLUDE_HOLDOUT_CASES="$(normalize_bool "$INCLUDE_HOLDOUT_CASES")"; then
    echo "ERROR: INCLUDE_HOLDOUT_CASES must be true or false" >&2
    exit 1
fi
if ! CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE="$(normalize_bool "$CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE")"; then
    echo "ERROR: CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE must be true or false" >&2
    exit 1
fi
if ! SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE="$(normalize_bool "$SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE")"; then
    echo "ERROR: SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE must be true or false" >&2
    exit 2
fi
if [ "$SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE" = "true" ] \
    && { [ "$SCENE_BATCH_SIZE" != "1" ] || [ "$GENERATE_SHARED_BASE" != "true" ]; }; then
    echo "ERROR: partial shared-base collection requires generated bases and SCENE_BATCH_SIZE=1" >&2
    exit 2
fi
if ! DISABLE_ARTICULATED="$(normalize_bool "$DISABLE_ARTICULATED")"; then
    echo "ERROR: SCENEEXPERT_DISABLE_ARTICULATED must be true or false" >&2
    exit 1
fi
if ! DISABLE_MATERIALS="$(normalize_bool "$DISABLE_MATERIALS")"; then
    echo "ERROR: SCENEEXPERT_DISABLE_MATERIALS must be true or false" >&2
    exit 1
fi
if ! DISABLE_BWRAP="$(normalize_bool "$DISABLE_BWRAP")"; then
    echo "ERROR: SCENEEXPERT_DISABLE_BWRAP must be true or false" >&2
    exit 1
fi
if ! SKIP_MAIN_BPY_IMPORT="$(normalize_bool "$SKIP_MAIN_BPY_IMPORT")"; then
    echo "ERROR: SCENEEXPERT_SKIP_MAIN_BPY_IMPORT must be true or false" >&2
    exit 1
fi
if [[ "$HSSD_RETRIEVAL_BACKEND" != "clip" && "$HSSD_RETRIEVAL_BACKEND" != "embedding" && "$HSSD_RETRIEVAL_BACKEND" != "all_assets_embedding" ]]; then
    echo "ERROR: HSSD_RETRIEVAL_BACKEND must be clip, embedding, or all_assets_embedding" >&2
    exit 1
fi
if ! HSSD_RENDERED_ASSET_CHOICE="$(normalize_bool "$HSSD_RENDERED_ASSET_CHOICE")"; then
    echo "ERROR: HSSD_RENDERED_ASSET_CHOICE must be true or false" >&2
    exit 1
fi
if ! SCENEEXPERT_MEMORY_EMBEDDING_PREFLIGHT="$(normalize_bool "$SCENEEXPERT_MEMORY_EMBEDDING_PREFLIGHT")"; then
    echo "ERROR: SCENEEXPERT_MEMORY_EMBEDDING_PREFLIGHT must be true or false" >&2
    exit 1
fi
if ! FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS="$(normalize_bool "$FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS")"; then
    echo "ERROR: FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS must be true or false" >&2
    exit 1
fi
if [[ "$QUALITY_FAILURE_POLICY" != "strict" && "$QUALITY_FAILURE_POLICY" != "degraded" ]]; then
    echo "ERROR: QUALITY_FAILURE_POLICY must be strict or degraded" >&2
    exit 1
fi
if [[ "$SCENE_FAILURE_POLICY" != "strict" && "$SCENE_FAILURE_POLICY" != "record" ]]; then
    echo "ERROR: SCENE_FAILURE_POLICY must be strict or record" >&2
    exit 1
fi
if ! SCENEEXPERT_CHAT_COMPLETIONS_STREAM="$(normalize_bool "$SCENEEXPERT_CHAT_COMPLETIONS_STREAM")"; then
    echo "ERROR: SCENEEXPERT_CHAT_COMPLETIONS_STREAM must be true or false" >&2
    exit 1
fi
if ! CRITIC_PROBE_RENDER_FINAL_VIEWS="$(normalize_bool "$CRITIC_PROBE_RENDER_FINAL_VIEWS")"; then
    echo "ERROR: CRITIC_PROBE_RENDER_FINAL_VIEWS must be true or false" >&2
    exit 1
fi
if [ "$CRITIC_PROBE_RENDER_FINAL_VIEWS" = "true" ] && [ "$SCENE_BATCH_SIZE" -ne 1 ]; then
    echo "ERROR: immediate per-scene final rendering requires SCENE_BATCH_SIZE=1 (got $SCENE_BATCH_SIZE)" >&2
    echo "       Set SCENE_BATCH_SIZE=1 so each completed batch maps to exactly one scene." >&2
    exit 1
fi

# Some containers expose /usr/bin/bwrap but forbid unprivileged namespaces.
# Keep the active Python directory available while hiding only bwrap from
# BlenderServer's capability check; the server then runs without GPU namespace
# isolation and still uses its configured port ranges.
if [ "$DISABLE_BWRAP" = "true" ]; then
    PYTHON_EXEC_DIR="$(dirname "$(readlink -f "$(command -v "$PYTHON_BIN")")")"
fi

if [ "$SCENE_WORKERS_PER_PROCESS" -ne 1 ]; then
    echo "ERROR: use one worker per process to avoid fork-after-bpy-import." >&2
    exit 1
fi
if [ "$CRITIC_PROBE_PARALLEL" = "true" ] \
    && [ "$CRITIC_PROBE_INNER_PARALLELISM" -gt "$CRITIC_PROBE_MAX_SAFE_INNER_PARALLELISM" ] \
    && [ "$CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM" != "true" ]; then
    echo "ERROR: refusing unsafe critic batch concurrency: inner=$CRITIC_PROBE_INNER_PARALLELISM (safe default max=$CRITIC_PROBE_MAX_SAFE_INNER_PARALLELISM)." >&2
    echo "       Set CRITIC_PROBE_INNER_PARALLELISM=1, or explicitly opt in with CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM=true." >&2
    exit 1
fi
if [ "$CRITIC_PROBE_PARALLEL" = "true" ] && ! command -v setsid >/dev/null 2>&1; then
    echo "ERROR: setsid is required for isolated parallel batch cleanup" >&2
    exit 1
fi
if [ "$INTERNAL_RUN_BATCH" = "false" ] \
    && [ "$DRY_RUN" = "false" ] \
    && [ "$SCENEEXPERT_MEMORY_EMBEDDING_PREFLIGHT" = "true" ] \
    && { [ "$EXPERIMENT" = "ablation_4b_qwen3_vector_memory" ] \
        || [ "$EXPERIMENT" = "ablation_4c_qwen3_hybrid_memory" ]; }; then
    echo "preflighting SceneExpert memory embedding runtime: $SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR"
    if ! "$PYTHON_BIN" -c 'from scenesmith.scene_expert.memory.embedding import SceneMemoryEmbedder; SceneMemoryEmbedder(device="cpu")'; then
        echo "ERROR: SceneExpert memory embedding preflight failed; no critic batches were started." >&2
        echo "       Use a runtime that can load the configured BGE-M3 checkpoint." >&2
        exit 1
    fi
fi

case "$PIPELINE_STOP_STAGE" in
    furniture|wall_mounted|ceiling_mounted|manipuland) ;;
    *)
        echo "ERROR: PIPELINE_STOP_STAGE must be furniture, wall_mounted, ceiling_mounted, or manipuland" >&2
        exit 1
        ;;
esac

BRANCH_START_STAGE=""
if [ "$BRANCH_FROM_SHARED_BASE" = "true" ] || [ "$GENERATE_SHARED_BASE" = "true" ]; then
    BRANCH_FROM_SHARED_BASE="true"
    case "$SHARED_BASE_STOP_STAGE" in
        floor_plan|furniture|wall_mounted|ceiling_mounted) ;;
        *)
            echo "ERROR: SHARED_BASE_STOP_STAGE must precede the target stage" >&2
            exit 1
            ;;
    esac
    BRANCH_START_STAGE="$(next_stage_after "$SHARED_BASE_STOP_STAGE")"
    if [ "$(pipeline_stage_index "$PIPELINE_STOP_STAGE")" -le "$(pipeline_stage_index "$SHARED_BASE_STOP_STAGE")" ]; then
        echo "ERROR: PIPELINE_STOP_STAGE must be after SHARED_BASE_STOP_STAGE when using a shared base" >&2
        exit 1
    fi
    if [ -z "$SHARED_BASE_ROOT" ]; then
        SHARED_BASE_ROOT="$OUTPUT_ROOT/shared_base"
    fi
    if [ "$GENERATE_SHARED_BASE" = "false" ]; then
        if ! SHARED_BASE_ROOT="$(normalize_shared_base_root "$SHARED_BASE_ROOT")"; then
            exit 1
        fi
    fi
fi

validate_scene_selection() {
    local scene_id seen="," selection_count=0
    if [ "$SCENE_SELECTION" = "all" ]; then
        return 0
    fi
    # Bash's ``read -a`` drops a trailing empty field, so reject malformed CSV
    # before splitting rather than relying only on the per-item empty check.
    if [[ "$SCENE_SELECTION" == ,* \
        || "$SCENE_SELECTION" == *, \
        || "$SCENE_SELECTION" == *,,* ]]; then
        echo "ERROR: --scenes contains an empty scene ID" >&2
        exit 2
    fi
    IFS=',' read -r -a selected_scene_ids <<< "$SCENE_SELECTION"
    for scene_id in "${selected_scene_ids[@]}"; do
        if [ -z "$scene_id" ]; then
            echo "ERROR: --scenes contains an empty scene ID" >&2
            exit 2
        fi
        case "$scene_id" in
            all)
                echo "ERROR: --scenes all cannot be combined with individual scene IDs" >&2
                exit 2
                ;;
        esac
        if ! case_registry_contains "$scene_id"; then
            echo "ERROR: unknown scene ID '$scene_id' for case set '$CASE_SET'; choose an ID from: $CASE_SET_IDS" >&2
            echo "       Or use --scenes all." >&2
            exit 2
        fi
        if [ "${CASE_SCOPE_BY_ID[$scene_id]:-single_room}" = "multi_room" ]; then
            echo "ERROR: scene ID '$scene_id' is marked multi_room in the $CASE_SET registry" >&2
            echo "       This runner supports only single_room cases." >&2
            exit 2
        fi
        if [[ "$seen" == *",$scene_id,"* ]]; then
            echo "ERROR: duplicate scene ID in --scenes: $scene_id" >&2
            exit 2
        fi
        seen+="$scene_id,"
        selection_count=$((selection_count + 1))
    done
    if [ "$selection_count" -eq 0 ]; then
        echo "ERROR: --scenes did not select any scenes" >&2
        exit 2
    fi
}

case_registry_contains() {
    local requested_id="$1"
    local case_entry case_id
    for case_entry in "${CASES[@]}"; do
        IFS='|' read -r case_id _ <<< "$case_entry"
        if [ "$case_id" = "$requested_id" ]; then
            return 0
        fi
    done
    return 1
}

load_sceneeval_registry() {
    local expected_count="$SCENEEVAL_SIZE"
    if [ ! -f "$SCENEEVAL_ANNOTATIONS" ]; then
        echo "ERROR: SceneEval annotations file not found: $SCENEEVAL_ANNOTATIONS" >&2
        exit 2
    fi

    # NUL-delimited records preserve commas and shell metacharacters in scene
    # descriptions. The script's internal record separator is rejected below.
    mapfile -d '' -t CASES < <(
        "$PYTHON_BIN" - "$SCENEEVAL_ANNOTATIONS" "$SCENEEVAL_SIZE" <<'PY'
import csv
import sys

path = sys.argv[1]
limit = int(sys.argv[2])
with open(path, newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))

required = {"ID", "Description", "Difficulty", "SceneScope"}
if not rows or not required.issubset(rows[0]):
    raise SystemExit(
        f"ERROR: SceneEval CSV must contain columns {sorted(required)}: {path}"
    )
if len(rows) < limit:
    raise SystemExit(
        f"ERROR: SceneEval-{limit} requires {limit} rows, but {path} has {len(rows)}"
    )

for expected_id, row in enumerate(rows[:limit]):
    try:
        scene_id = int(row["ID"])
    except (TypeError, ValueError):
        raise SystemExit(f"ERROR: invalid SceneEval ID at CSV row {expected_id + 2}")
    if scene_id != expected_id:
        raise SystemExit(
            f"ERROR: expected SceneEval ID {expected_id}, got {scene_id} "
            f"at CSV row {expected_id + 2}"
        )
    description = (row["Description"] or "").strip()
    difficulty = (row["Difficulty"] or "").strip().lower()
    scene_scope = (row["SceneScope"] or "").strip().lower()
    if not description:
        raise SystemExit(f"ERROR: SceneEval ID {scene_id} has an empty Description")
    if difficulty not in {"easy", "medium", "hard"}:
        raise SystemExit(
            f"ERROR: SceneEval ID {scene_id} has invalid Difficulty {difficulty!r}"
        )
    if scene_scope not in {"single_room", "multi_room"}:
        raise SystemExit(
            f"ERROR: SceneEval ID {scene_id} has invalid SceneScope {scene_scope!r}"
        )
    if "|" in description or "\x00" in description or "\n" in description or "\r" in description:
        raise SystemExit(
            f"ERROR: SceneEval ID {scene_id} contains an unsupported record separator"
        )
    record = (
        f"{scene_id}|SceneEval {difficulty}|{description}|{scene_scope}"
    ).encode("utf-8")
    sys.stdout.buffer.write(record + b"\x00")
PY
    )
    if [ "${#CASES[@]}" -ne "$expected_count" ]; then
        echo "ERROR: failed to load all SceneEval-$SCENEEVAL_SIZE entries from $SCENEEVAL_ANNOTATIONS" >&2
        exit 2
    fi
}

load_prompt_csv_registry() {
    if [ ! -f "$PROMPT_CSV" ]; then
        echo "ERROR: prompt CSV not found: $PROMPT_CSV" >&2
        exit 2
    fi

    # Reuse the normal difficulty/scope filters, but do not impose SceneEval's
    # contiguous numeric ID contract on locally curated prompt suites.
    mapfile -d '' -t CASES < <(
        "$PYTHON_BIN" - "$PROMPT_CSV" <<'PY'
import csv
import sys

path = sys.argv[1]
with open(path, newline="", encoding="utf-8-sig") as handle:
    rows = list(csv.DictReader(handle))

required = {"ID", "Description", "Difficulty", "SceneScope"}
if not rows or not required.issubset(rows[0]):
    raise SystemExit(f"ERROR: prompt CSV must contain columns {sorted(required)}: {path}")

seen_ids: set[str] = set()
for line_number, row in enumerate(rows, start=2):
    case_id = (row["ID"] or "").strip()
    description = (row["Description"] or "").strip()
    difficulty = (row["Difficulty"] or "").strip().lower()
    scene_scope = (row["SceneScope"] or "").strip().lower()
    critic_goal = (row.get("CriticGoal") or f"custom prompt {case_id}").strip()
    if not case_id:
        raise SystemExit(f"ERROR: prompt CSV row {line_number} has an empty ID")
    if case_id in seen_ids:
        raise SystemExit(f"ERROR: prompt CSV has duplicate ID {case_id!r}")
    if not description:
        raise SystemExit(f"ERROR: prompt CSV ID {case_id!r} has an empty Description")
    if difficulty not in {"easy", "medium", "hard"}:
        raise SystemExit(f"ERROR: prompt CSV ID {case_id!r} has invalid Difficulty {difficulty!r}")
    if scene_scope not in {"single_room", "multi_room"}:
        raise SystemExit(f"ERROR: prompt CSV ID {case_id!r} has invalid SceneScope {scene_scope!r}")
    for field_name, value in {"ID": case_id, "Description": description, "CriticGoal": critic_goal}.items():
        if "|" in value or "\x00" in value or "\n" in value or "\r" in value:
            raise SystemExit(f"ERROR: prompt CSV ID {case_id!r} has an unsupported record separator in {field_name}")
    seen_ids.add(case_id)
    record = f"{case_id}|{critic_goal}|{description}|{scene_scope}|{difficulty}".encode("utf-8")
    sys.stdout.buffer.write(record + b"\x00")
PY
    )
    if [ "${#CASES[@]}" -eq 0 ]; then
        echo "ERROR: prompt CSV contains no cases: $PROMPT_CSV" >&2
        exit 2
    fi
    PROMPT_CSV_SHA256="$("$PYTHON_BIN" - "$PROMPT_CSV" <<'PY'
import hashlib
import sys

with open(sys.argv[1], "rb") as stream:
    print(hashlib.file_digest(stream, "sha256").hexdigest())
PY
)"
}

declare -A CASE_DIFFICULTY_BY_ID=()
declare -A CASE_SCOPE_BY_ID=()
SCENEEVAL_SINGLE_ROOM_COUNT=0
SCENEEVAL_MULTI_ROOM_COUNT=0
SCENEEVAL_MULTI_ROOM_IDS=""

select_case_registry() {
    case "$CASE_SET" in
        legacy8)
            # Preserved verbatim from commit 1c45466. Both ID order and
            # prompts define the persisted shared-base batch/scene mapping.
            CASES=(
                "default_bedroom|ACP default scene 0|A bedroom with a bed, two nightstands, and a wardrobe in the corner of the room."
                "default_living_room|ACP default scene 1|A living room with a two-seater sofa against the wall, a square rug in the middle in front of the sofa, and two large plants on the floor near the sofa."
                "default_classroom|ACP default scene 2|A classroom with six student desks, each with a chair. A teacher's desk sits at the front near the chalkboard, which hangs on the wall."
                "default_rustic_bedroom|ACP default scene 3|A bedroom featuring rustic farmhouse decor with exposed wooden beams."
                "meeting_room_mixed_edge_seating|conference-table mixed long-and-short-side equal chair distribution|A meeting room with one rectangular conference table centered in the room and seven office chairs. Arrange six office chairs in two equal groups of three, evenly spaced along the table's two long sides, with all chairs facing the table. Place one remaining office chair centered along one short side, facing the table. Keep the opposite short side free of chairs. Keep clear circulation around the table."
                "study_desk_access_crunch|desk-chair-monitor functional relation and study access|A study with a desk centered against the back wall, an office chair tucked under the desk, a computer monitor on the desk, two guest chairs against the side wall with their usable fronts perpendicular to the wall and facing into the room, and a bookshelf on the adjacent wall with its usable front perpendicular to the wall and facing into the room. A desk lamp and a notebook sit on the desk, a pen holder next to the monitor, and a small trash can beside the desk."
                "bedroom_bedside_blockage|bed-nightstand-lamp functional relation and bed-side/wardrobe accessibility|A bedroom with a bed centered on the main wall, a nightstand with a table lamp on each side of the bed, a dresser against the opposite wall directly facing the bed, and a wardrobe placed next to the dresser. An alarm clock sits on one nightstand, a book on the other, and a small wastebasket near the dresser."
                "dining_room_service_squeeze|dining table-chair-place-setting relation and dining/sideboard accessibility|A dining room with a dining table in the center, four dining chairs arranged around it with one on each side, a sideboard against the wall behind the chairs on one side, and table settings for four including plates, cutlery, and glasses. A centerpiece vase with flowers sits in the middle of the table, and a set of coasters sits on the sideboard."
            )
            ;;
        new3)
            CASES=(
                "bedroom|bed-nightstand flanking, dressing station alignment, storage access, and wall mirror|A functional bedroom with one bed centered against the back wall. Place two nightstands, one on each side of the bed. Place one wardrobe against a side wall. Position one low freestanding dressing table against a free wall, with one stool centered in front of and facing the dressing table. Mount one separate mirror on the wall, centered directly above the dressing table; the mirror must not be integrated into the table. Keep the entrance route clear and leave enough usable space in front of the wardrobe and dressing table."
                "office|four one-to-one desk-chair-monitor workstations, shared circulation, and corner wastebasket|A practical office with four separate desks forming four workstations. Pair each desk with exactly one office chair positioned at its usable side and facing the desk. Place exactly one computer monitor on top of each desk, for four monitors in total, with every monitor facing its paired chair. Place one freestanding water dispenser against a wall and keep its front accessible. Place one wastebasket on the floor in one corner of the room. Maintain a clear central aisle and enough clearance to use every workstation."
                "long_living_room|living-media alignment, five-seat dining edge distribution, wall storage, and distinct-corner plants|A long rectangular living room with separate living and dining areas. In the living area, place one sofa against a wall facing one TV stand on the opposite side, with one television supported on top of the TV stand. Center one coffee table between the sofa and the TV stand. In the dining area, place one rectangular dining table with five complete table settings, each including a plate, cutlery, and a drinking glass. Arrange five dining chairs around the table: two evenly spaced along each long side and one centered on one short side, all facing the table; keep the opposite short side free of chairs. Place one storage cabinet against a wall without blocking circulation. Place four large floor plants in four distinct room corners, exactly one plant per corner. Keep a clear route between the entrance, living area, dining area, and storage cabinet."
            )
            ;;
        sceneeval100|sceneeval500)
            load_sceneeval_registry
            ;;
        promptcsv)
            load_prompt_csv_registry
            ;;
        *)
            echo "ERROR: unsupported case set '$CASE_SET'" >&2
            exit 2
            ;;
    esac

    local case_entry case_id critic_goal prompt scene_scope difficulty
    CASE_SET_IDS=""
    for case_entry in "${CASES[@]}"; do
        IFS='|' read -r case_id critic_goal prompt scene_scope difficulty <<< "$case_entry"
        scene_scope="${scene_scope:-single_room}"
        CASE_SCOPE_BY_ID["$case_id"]="$scene_scope"
        if [[ "$CASE_SET" == sceneeval* ]]; then
            difficulty="${critic_goal#SceneEval }"
            CASE_DIFFICULTY_BY_ID["$case_id"]="$difficulty"
            if [ "$scene_scope" = "multi_room" ]; then
                SCENEEVAL_MULTI_ROOM_COUNT=$((SCENEEVAL_MULTI_ROOM_COUNT + 1))
                if [ -n "$SCENEEVAL_MULTI_ROOM_IDS" ]; then
                    SCENEEVAL_MULTI_ROOM_IDS+=","
                fi
                SCENEEVAL_MULTI_ROOM_IDS+="$case_id"
            else
                SCENEEVAL_SINGLE_ROOM_COUNT=$((SCENEEVAL_SINGLE_ROOM_COUNT + 1))
            fi
            continue
        fi
        if [ "$CASE_SET" = "promptcsv" ]; then
            CASE_DIFFICULTY_BY_ID["$case_id"]="$difficulty"
        fi
        if [ -n "$CASE_SET_IDS" ]; then
            CASE_SET_IDS+=", "
        fi
        CASE_SET_IDS+="$case_id"
    done
    if [[ "$CASE_SET" == sceneeval* ]]; then
        CASE_SET_IDS="0-$((SCENEEVAL_SIZE - 1))"
    fi
}

select_case_registry

# Reject invalid selections before creating shared-base metadata, an output
# directory, or a lock file.
validate_scene_selection

SHARED_BASE_CASE_SET_FILE=""
if [ "$BRANCH_FROM_SHARED_BASE" = "true" ]; then
    SHARED_BASE_CASE_SET_FILE="$SHARED_BASE_ROOT/.critic_on_case_set"
    if [ "$GENERATE_SHARED_BASE" = "true" ]; then
        if [ "$DRY_RUN" = "false" ]; then
            mkdir -p "$SHARED_BASE_ROOT"
            printf '%s\n' "$CASE_SET" > "$SHARED_BASE_CASE_SET_FILE"
        fi
    elif [ -f "$SHARED_BASE_CASE_SET_FILE" ]; then
        shared_base_case_set="$(tr -d '[:space:]' < "$SHARED_BASE_CASE_SET_FILE")"
        if [ "$shared_base_case_set" != "$CASE_SET" ]; then
            echo "ERROR: shared base case set is '$shared_base_case_set', but this run requested '$CASE_SET'" >&2
            echo "       Reuse only a shared base generated for the same case registry." >&2
            exit 2
        fi
    else
        echo "WARNING: reusable shared base has no .critic_on_case_set metadata; compatibility is inferred from batch files." >&2
    fi
    if [ "$CASE_SET" = "promptcsv" ]; then
        shared_base_prompt_sha_file="$SHARED_BASE_ROOT/.critic_on_prompt_csv_sha256"
        if [ "$GENERATE_SHARED_BASE" = "true" ]; then
            if [ "$DRY_RUN" = "false" ]; then
                printf '%s\n' "$PROMPT_CSV_SHA256" > "$shared_base_prompt_sha_file"
            fi
        elif [ -f "$shared_base_prompt_sha_file" ]; then
            shared_base_prompt_sha="$(tr -d '[:space:]' < "$shared_base_prompt_sha_file")"
            if [ "$shared_base_prompt_sha" != "$PROMPT_CSV_SHA256" ]; then
                echo "ERROR: shared base was generated from a different prompt CSV content hash." >&2
                echo "       Regenerate the shared base or use the exact CSV that produced it." >&2
                exit 2
            fi
        else
            echo "WARNING: reusable prompt CSV shared base has no CSV hash metadata; compatibility is inferred from batch files." >&2
        fi
    fi
fi

# Parallel batches re-enter this script in a new session. Export every value
# that may have been normalized or defaulted above so the child uses exactly
# the same run configuration as the parent.
export SCENEEXPERT_EXPERIMENT="$EXPERIMENT"
export PYTHON_BIN MODEL_NAME RUN_ID OUTPUT_ROOT CASE_SET CASE_SET_IDS
export SCENEEVAL_SIZE SCENEEVAL_ANNOTATIONS PROMPT_CSV PROMPT_CSV_SHA256 DIFFICULTY_SELECTION
export SCENE_BATCH_SIZE SCENE_WORKERS_PER_PROCESS SCENE_RETRY_ATTEMPTS
export SHARED_BASE_BATCH_RETRIES SHARED_BASE_RETRY_PARALLELISM
export SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE
export CRITIC_PROBE_PARALLEL CRITIC_PROBE_INNER_PARALLELISM
export CRITIC_PROBE_MAX_SAFE_INNER_PARALLELISM CRITIC_PROBE_ALLOW_UNSAFE_PARALLELISM
export CRITIC_PROBE_PORT_BASE CRITIC_PROBE_PORT_BLOCK_SIZE
export CRITIC_PROBE_SHUTDOWN_GRACE_SECONDS
export CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE
export CRITIC_PROBE_RENDER_FINAL_VIEWS
export CRITIC_PROBE_FINAL_VIEW_PARALLELISM
export CRITIC_PROBE_FINAL_VIEW_RESOLUTION
export CRITIC_PROBE_FINAL_VIEW_SAMPLES
export CRITIC_PROBE_FINAL_VIEW_ENGINE
export FINAL_VIEW_PYTHON_BIN
export PIPELINE_STOP_STAGE BRANCH_FROM_SHARED_BASE SHARED_BASE_STOP_STAGE
export SHARED_BASE_ROOT GENERATE_SHARED_BASE MAX_CASES CASE_FILTER
export INCLUDE_HOLDOUT_CASES DRY_RUN SCENE_SELECTION SCENE_SELECTION_EXPLICIT
export SCENEEVAL_AFTER_RUN
export REPLAY_FROM_PATH REPLAY_MODE RESUME_FURNITURE_RENDER_MODE
export SCENEEXPERT_DISABLE_ARTICULATED="$DISABLE_ARTICULATED"
export SCENEEXPERT_DISABLE_MATERIALS="$DISABLE_MATERIALS"
export SCENEEXPERT_DISABLE_BWRAP="$DISABLE_BWRAP"
export SCENEEXPERT_SKIP_MAIN_BPY_IMPORT="$SKIP_MAIN_BPY_IMPORT"
export FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS
export QUALITY_FAILURE_POLICY SCENE_FAILURE_POLICY
export SCENEEXPERT_CHAT_COMPLETIONS_STREAM
export HSSD_RETRIEVAL_BACKEND HSSD_RENDERED_ASSET_CHOICE
export HSSD_ZVEC_COLLECTION_PATH
export HSSD_ALL_ASSETS_MANIFEST_PATH
export HSSD_EMBEDDING_BASE_URL
export CONVEX_MAX_OMP_THREADS SCENEEXPERT_OMP_NUM_THREADS
export FLOOR_PLAN_DESIGNER_THINKING FLOOR_PLAN_CRITIC_THINKING
export FURNITURE_DESIGNER_THINKING FURNITURE_CRITIC_THINKING
export WALL_DESIGNER_THINKING WALL_CRITIC_THINKING
export CEILING_DESIGNER_THINKING CEILING_CRITIC_THINKING
export MANIPULAND_DESIGNER_THINKING MANIPULAND_CRITIC_THINKING

mkdir -p "$OUTPUT_ROOT"

read_cgroup_memory_value() {
    local path value
    for path in /sys/fs/cgroup/memory.max /sys/fs/cgroup/memory/memory.limit_in_bytes; do
        if [ -r "$path" ]; then
            value=$(tr -d '[:space:]' < "$path")
            if [ -n "$value" ] && [ "$value" != "max" ]; then
                printf '%s\n' "$value"
                return 0
            fi
        fi
    done
    return 1
}

read_cgroup_memory_current() {
    local path value
    for path in /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory/memory.usage_in_bytes; do
        if [ -r "$path" ]; then
            value=$(tr -d '[:space:]' < "$path")
            if [[ "$value" =~ ^[0-9]+$ ]]; then
                printf '%s\n' "$value"
                return 0
            fi
        fi
    done
    return 1
}

if [ "$INTERNAL_RUN_BATCH" = "false" ]; then
    # Serialize only re-entry into the same output root.  Independent replay
    # roots have non-overlapping service-port blocks and can safely share a
    # llama server configured for concurrent requests.
    LOCK_FILE="${CRITIC_PROBE_LOCK_FILE:-${OUTPUT_ROOT}.lock}"
    mkdir -p "$(dirname "$LOCK_FILE")"
    if ! command -v flock >/dev/null 2>&1; then
        echo "ERROR: flock is required to prevent overlapping critic probes" >&2
        exit 1
    fi
    exec 9>"$LOCK_FILE"
    if ! flock -n 9; then
        echo "ERROR: another critic probe already owns output lock $LOCK_FILE" >&2
        echo "       Wait for it to finish or inspect its process/log before retrying." >&2
        exit 1
    fi

    if memory_limit_bytes=$(read_cgroup_memory_value) \
        && memory_current_bytes=$(read_cgroup_memory_current); then
        # Refuse a new run when less than 15% of the cgroup remains.  This is
        # intentionally a startup guard; an explicit override is available for
        # allocations whose memory is accounted outside this cgroup.
        if [ "${CRITIC_PROBE_ALLOW_HIGH_MEMORY_START:-0}" != "1" ] \
            && [ "$memory_current_bytes" -gt $((memory_limit_bytes * 85 / 100)) ]; then
            echo "ERROR: cgroup memory is already at ${memory_current_bytes}/${memory_limit_bytes} bytes; refusing a new critic probe." >&2
            echo "       Set CRITIC_PROBE_ALLOW_HIGH_MEMORY_START=1 only after verifying stale processes are gone." >&2
            exit 1
        fi
    fi
fi

echo "========== PARALLEL CRITIC-ON PROBE =========="
echo "project: $PROJECT_ROOT"
echo "experiment: $EXPERIMENT"
echo "run id: $RUN_ID"
echo "output root: $OUTPUT_ROOT"
echo "case set: $CASE_SET"
if [[ "$CASE_SET" == sceneeval* ]]; then
    echo "SceneEval annotations: $SCENEEVAL_ANNOTATIONS"
    echo "SceneEval difficulty: $DIFFICULTY_SELECTION"
    echo "SceneEval scope: single_room only ($SCENEEVAL_SINGLE_ROOM_COUNT supported, $SCENEEVAL_MULTI_ROOM_COUNT filtered)"
    echo "SceneEval filtered multi_room IDs: ${SCENEEVAL_MULTI_ROOM_IDS:-none}"
fi
if [ "$CASE_SET" = "promptcsv" ]; then
    echo "Prompt CSV: $PROMPT_CSV"
    echo "Prompt CSV SHA-256: $PROMPT_CSV_SHA256"
    echo "Prompt CSV difficulty: $DIFFICULTY_SELECTION"
fi
echo "model: $MODEL_NAME"
echo "OpenAI base URL: $OPENAI_BASE_URL"
if [ -n "${SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR:-}" ]; then
    echo "SceneExpert memory embedding model: $SCENEEXPERT_MEMORY_EMBEDDING_MODEL_DIR"
fi
echo "batch size: $SCENE_BATCH_SIZE"
echo "parallel batches: $CRITIC_PROBE_PARALLEL ($CRITIC_PROBE_INNER_PARALLELISM)"
echo "scene retries after transient/native failure: $SCENE_RETRY_ATTEMPTS"
echo "shared-base failed-batch recovery attempts: $SHARED_BASE_BATCH_RETRIES (parallelism $SHARED_BASE_RETRY_PARALLELISM)"
echo "port allocation: base=$CRITIC_PROBE_PORT_BASE block=$CRITIC_PROBE_PORT_BLOCK_SIZE"
echo "continue after batch failure: $CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE"
echo "final-view parallelism: $CRITIC_PROBE_FINAL_VIEW_PARALLELISM"
echo "final-view quality: engine=$CRITIC_PROBE_FINAL_VIEW_ENGINE resolution=${CRITIC_PROBE_FINAL_VIEW_RESOLUTION}px samples=$CRITIC_PROBE_FINAL_VIEW_SAMPLES"
echo "fail unresolved furniture hard constraints: $FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS"
echo "quality failure policy: $QUALITY_FAILURE_POLICY"
echo "critic-on scene failure policy: $SCENE_FAILURE_POLICY (shared-base: strict)"
echo "Chat Completions streaming: $SCENEEXPERT_CHAT_COMPLETIONS_STREAM"
echo "HSSD retrieval: backend=$HSSD_RETRIEVAL_BACKEND rendered_asset_choice=$HSSD_RENDERED_ASSET_CHOICE"
if [ "$HSSD_RETRIEVAL_BACKEND" = "embedding" ] || [ "$HSSD_RETRIEVAL_BACKEND" = "all_assets_embedding" ]; then
    if [ -z "$HSSD_ZVEC_COLLECTION_PATH" ]; then
        echo "ERROR: HSSD_ZVEC_COLLECTION_PATH is required for embedding retrieval" >&2
        exit 1
    fi
    if ! compgen -G "$HSSD_ZVEC_COLLECTION_PATH/0/embedding.index.*.proxima" > /dev/null; then
        echo "ERROR: Zvec index is missing or unreadable: $HSSD_ZVEC_COLLECTION_PATH" >&2
        exit 1
    fi
    echo "HSSD zvec collection: $HSSD_ZVEC_COLLECTION_PATH"
    if [ "$HSSD_RETRIEVAL_BACKEND" = "all_assets_embedding" ]; then
        if [ -z "$HSSD_ALL_ASSETS_MANIFEST_PATH" ] || [ ! -f "$HSSD_ALL_ASSETS_MANIFEST_PATH" ]; then
            echo "ERROR: HSSD_ALL_ASSETS_MANIFEST_PATH must name the shared all-assets JSONL manifest" >&2
            exit 1
        fi
        echo "HSSD all-assets manifest: $HSSD_ALL_ASSETS_MANIFEST_PATH"
    fi
    if [ "$INTERNAL_RUN_BATCH" = "false" ] && [ "$DRY_RUN" = "false" ]; then
        echo "preflighting HSSD embedding service: $HSSD_EMBEDDING_BASE_URL/embeddings"
        if ! "$PYTHON_BIN" - <<'PY'
import os
from pathlib import Path

from scenesmith.agent_utils.hssd_retrieval.config import HssdZvecConfig
from scenesmith.agent_utils.hssd_retrieval.zvec_similarity import (
    LlamaTextEmbeddingClient,
)

config = HssdZvecConfig(
    collection_path=Path(os.environ["HSSD_ZVEC_COLLECTION_PATH"]),
    base_url=os.environ["HSSD_EMBEDDING_BASE_URL"],
    timeout_seconds=10.0,
    request_retries=0,
)
embedding = LlamaTextEmbeddingClient(config).embed_text(
    "HSSD embedding service readiness probe"
)
if not embedding:
    raise RuntimeError("embedding service returned an empty vector")
print(f"HSSD embedding service ready: dimension={len(embedding)}")
PY
        then
            echo "ERROR: HSSD embedding service preflight failed; no critic batches were started." >&2
            echo "       Check $HSSD_EMBEDDING_BASE_URL and the embedding llama.cpp log." >&2
            exit 1
        fi
    fi
fi
echo "skip controller bpy import: $SKIP_MAIN_BPY_IMPORT"
if [ -n "$CONVEX_MAX_OMP_THREADS" ]; then
    echo "convex decomposition max OMP threads: $CONVEX_MAX_OMP_THREADS"
fi
echo "native OMP/BLAS threads per scene: $SCENEEXPERT_OMP_NUM_THREADS"
if [ "$INTERNAL_RUN_BATCH" = "false" ] \
    && memory_limit_bytes=$(read_cgroup_memory_value) \
    && memory_current_bytes=$(read_cgroup_memory_current); then
    echo "cgroup memory: current=$memory_current_bytes limit=$memory_limit_bytes"
fi
echo "thinking profile: floor_plan=${FLOOR_PLAN_DESIGNER_THINKING}/${FLOOR_PLAN_CRITIC_THINKING}, furniture=${FURNITURE_DESIGNER_THINKING}/${FURNITURE_CRITIC_THINKING}, wall=${WALL_DESIGNER_THINKING}/${WALL_CRITIC_THINKING}, ceiling=${CEILING_DESIGNER_THINKING}/${CEILING_CRITIC_THINKING}, manipuland=${MANIPULAND_DESIGNER_THINKING}/${MANIPULAND_CRITIC_THINKING}"
echo "shared base: $BRANCH_FROM_SHARED_BASE (generate=$GENERATE_SHARED_BASE)"
if [ "$BRANCH_FROM_SHARED_BASE" = "true" ]; then
    echo "shared base root: $SHARED_BASE_ROOT"
fi
echo "replay source: ${REPLAY_FROM_PATH:-none} (mode=$REPLAY_MODE)"
echo "holdout cases: $INCLUDE_HOLDOUT_CASES"
echo "SceneEval no-VLM geometry after run: $SCENEEVAL_AFTER_RUN"
echo "scene selection: $SCENE_SELECTION"
echo "==============================================="

difficulty_selected() {
    local case_id="$1" level
    if { [[ "$CASE_SET" != sceneeval* ]] && [ "$CASE_SET" != "promptcsv" ]; } \
        || [ "$DIFFICULTY_SELECTION" = "all" ]; then
        return 0
    fi
    IFS=',' read -r -a difficulty_levels <<< "$DIFFICULTY_SELECTION"
    for level in "${difficulty_levels[@]}"; do
        if [ "${CASE_DIFFICULTY_BY_ID[$case_id]:-}" = "$level" ]; then
            return 0
        fi
    done
    return 1
}

case_selected() {
    local case_id="$1"
    local filter
    if [ "${CASE_SCOPE_BY_ID[$case_id]:-single_room}" != "single_room" ]; then
        return 1
    fi
    if ! difficulty_selected "$case_id"; then
        return 1
    fi
    if [ "$SCENE_SELECTION_EXPLICIT" = "true" ] || [ "$SCENE_SELECTION" != "all" ]; then
        if [ "$SCENE_SELECTION" = "all" ]; then
            return 0
        fi
        IFS=',' read -r -a selected_scene_ids <<< "$SCENE_SELECTION"
        for filter in "${selected_scene_ids[@]}"; do
            if [ "$case_id" = "$filter" ]; then
                return 0
            fi
        done
        return 1
    fi
    if [ -z "$CASE_FILTER" ]; then
        return 0
    fi
    IFS=',' read -r -a case_filters <<< "$CASE_FILTER"
    for filter in "${case_filters[@]}"; do
        if [ -n "$filter" ] && [[ "$case_id" == *"$filter"* ]]; then
            return 0
        fi
    done
    return 1
}

validate_nonempty_case_selection() {
    local entry case_id
    for entry in "${CASES[@]}"; do
        IFS='|' read -r case_id _ <<< "$entry"
        if case_selected "$case_id"; then
            return 0
        fi
    done
    echo "ERROR: the scene and difficulty filters select no cases from '$CASE_SET'" >&2
    exit 2
}

validate_nonempty_case_selection

validate_shared_base_case_mapping() {
    local index entry case_id _critic_goal _prompt _scene_scope batch_index batch_csv selected=0

    if [ "$BRANCH_FROM_SHARED_BASE" != "true" ] \
        || [ "$GENERATE_SHARED_BASE" = "true" ]; then
        return 0
    fi

    for index in "${!CASES[@]}"; do
        entry="${CASES[$index]}"
        IFS='|' read -r case_id _critic_goal _prompt _scene_scope <<< "$entry"
        if ! case_selected "$case_id"; then
            continue
        fi
        if [ "$MAX_CASES" -gt 0 ] && [ "$selected" -ge "$MAX_CASES" ]; then
            break
        fi
        batch_index=$((index / SCENE_BATCH_SIZE + 1))
        batch_csv="$SHARED_BASE_ROOT/$(printf 'batch_%03d' "$batch_index")/batch_cases.csv"
        if [ ! -f "$batch_csv" ]; then
            echo "ERROR: reusable shared base has no batch manifest: $batch_csv" >&2
            echo "       Expected case '$case_id' at scene index $index for case set '$CASE_SET'." >&2
            exit 2
        fi
        if ! awk -F',' -v expected_index="$index" -v expected_id="$case_id" \
            '$1 == expected_index && index($0, "\"" expected_id "\"") { found = 1 } END { exit !found }' \
            "$batch_csv"; then
            echo "ERROR: reusable shared base batch mapping does not contain case '$case_id' at scene index $index: $batch_csv" >&2
            echo "       The base belongs to another case registry or was generated with a different ordering." >&2
            exit 2
        fi
        selected=$((selected + 1))
    done
}

validate_shared_base_case_mapping

COMMON_ARGS=(
    "experiment.num_workers=${SCENE_WORKERS_PER_PROCESS}"
    "experiment.scene_retry_attempts=${SCENE_RETRY_ATTEMPTS}"
    "experiment.quality_failure_policy=${QUALITY_FAILURE_POLICY}"
    "furniture_agent.fail_stage_on_unresolved_hard_constraints=${FAIL_STAGE_ON_UNRESOLVED_HARD_CONSTRAINTS}"
    "experiment.pipeline.parallel_rooms=false"
    "experiment.pipeline.max_parallel_rooms=1"
    "experiment.scenebenchmark_critic.enabled=true"
    "experiment.scenebenchmark_critic.inject_into_llm_critic=true"
    "experiment.scenebenchmark_critic.fd_relation_proposer_mode=template"
    "experiment.scenebenchmark_critic.max_fd_relation_proposals=8"
    "floor_plan_agent.openai.reasoning_effort.designer=${FLOOR_PLAN_DESIGNER_THINKING}"
    "floor_plan_agent.openai.reasoning_effort.critic=${FLOOR_PLAN_CRITIC_THINKING}"
    "furniture_agent.openai.reasoning_effort.designer=${FURNITURE_DESIGNER_THINKING}"
    "furniture_agent.openai.reasoning_effort.critic=${FURNITURE_CRITIC_THINKING}"
    "wall_agent.openai.reasoning_effort.designer=${WALL_DESIGNER_THINKING}"
    "wall_agent.openai.reasoning_effort.critic=${WALL_CRITIC_THINKING}"
    "ceiling_agent.openai.reasoning_effort.designer=${CEILING_DESIGNER_THINKING}"
    "ceiling_agent.openai.reasoning_effort.critic=${CEILING_CRITIC_THINKING}"
    "manipuland_agent.openai.reasoning_effort.designer=${MANIPULAND_DESIGNER_THINKING}"
    "manipuland_agent.openai.reasoning_effort.critic=${MANIPULAND_CRITIC_THINKING}"
    "furniture_agent.asset_manager.hssd.retrieval_backend=${HSSD_RETRIEVAL_BACKEND}"
    "wall_agent.asset_manager.hssd.retrieval_backend=${HSSD_RETRIEVAL_BACKEND}"
    "ceiling_agent.asset_manager.hssd.retrieval_backend=${HSSD_RETRIEVAL_BACKEND}"
    "manipuland_agent.asset_manager.hssd.retrieval_backend=${HSSD_RETRIEVAL_BACKEND}"
    "furniture_agent.asset_manager.hssd.rendered_asset_choice.enabled=${HSSD_RENDERED_ASSET_CHOICE}"
    "wall_agent.asset_manager.hssd.rendered_asset_choice.enabled=${HSSD_RENDERED_ASSET_CHOICE}"
    "ceiling_agent.asset_manager.hssd.rendered_asset_choice.enabled=${HSSD_RENDERED_ASSET_CHOICE}"
    "manipuland_agent.asset_manager.hssd.rendered_asset_choice.enabled=${HSSD_RENDERED_ASSET_CHOICE}"
)

# Optional SceneExpert ablation controls. An unset variable adds no Hydra
# override, preserving the selected experiment and main's existing defaults.
# ``++`` supports both keys inherited from the root SceneExpert config and keys
# absent from an experiment-specific override block.
append_sceneexpert_component_override() {
    local env_name="$1" component="$2" raw normalized
    raw="${!env_name:-}"
    if [ -z "$raw" ]; then
        return 0
    fi
    case "${raw,,}" in
        1|true|yes|on) normalized="true" ;;
        0|false|no|off) normalized="false" ;;
        *)
            echo "ERROR: $env_name must be a boolean, got '$raw'" >&2
            exit 2
            ;;
    esac
    COMMON_ARGS+=(
        "++experiment.scene_expert.components.${component}.enabled=${normalized}"
    )
    echo "SceneExpert component override: ${component}=${normalized}"
}

append_sceneexpert_component_override SCENEEXPERT_COMPONENT_TASK_COMPILER_ENABLED task_compiler
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_HARNESS_ENABLED harness
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_HARNESS_BUDGET_ENABLED harness_budget
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_GLOBAL_PLANNER_ENABLED global_planner
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_PROMPT_INJECTION_ENABLED prompt_injection
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_FAST_MEMORY_RETRIEVAL_ENABLED fast_memory_retrieval
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_MEMORY_WRITER_ENABLED memory_writer
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_STAGE_WORKING_MEMORY_ENABLED stage_working_memory
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_VERIFIER_ENABLED verifier
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_REPAIR_ENABLED repair
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_CRITIC_BRIDGE_ENABLED critic_bridge
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_TRACE_ENABLED trace
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_STRUCTURED_LLM_ENABLED structured_llm
append_sceneexpert_component_override SCENEEXPERT_COMPONENT_SLOW_MEMORY_CAPTURE_ENABLED slow_memory_capture

if [ "$HSSD_RETRIEVAL_BACKEND" = "embedding" ] || [ "$HSSD_RETRIEVAL_BACKEND" = "all_assets_embedding" ]; then
    # Do not rely on paths.hssd_data_dir for the zvec index: on ACP hosts it
    # resolves through the protected /mnt/afs FUSE mount. Explicitly override
    # every agent so the override survives internal batch re-entry and Hydra
    # composes the same writable local collection in each scene process.
    COMMON_ARGS+=(
        "furniture_agent.asset_manager.hssd.zvec.collection_path=${HSSD_ZVEC_COLLECTION_PATH}"
        "wall_agent.asset_manager.hssd.zvec.collection_path=${HSSD_ZVEC_COLLECTION_PATH}"
        "ceiling_agent.asset_manager.hssd.zvec.collection_path=${HSSD_ZVEC_COLLECTION_PATH}"
        "manipuland_agent.asset_manager.hssd.zvec.collection_path=${HSSD_ZVEC_COLLECTION_PATH}"
        "furniture_agent.asset_manager.hssd.zvec.base_url=${HSSD_EMBEDDING_BASE_URL}"
        "wall_agent.asset_manager.hssd.zvec.base_url=${HSSD_EMBEDDING_BASE_URL}"
        "ceiling_agent.asset_manager.hssd.zvec.base_url=${HSSD_EMBEDDING_BASE_URL}"
        "manipuland_agent.asset_manager.hssd.zvec.base_url=${HSSD_EMBEDDING_BASE_URL}"
    )
fi

if [ -n "$CONVEX_MAX_OMP_THREADS" ]; then
    COMMON_ARGS+=(
        "furniture_agent.collision_geometry.max_omp_threads=${CONVEX_MAX_OMP_THREADS}"
        "wall_agent.collision_geometry.max_omp_threads=${CONVEX_MAX_OMP_THREADS}"
        "ceiling_agent.collision_geometry.max_omp_threads=${CONVEX_MAX_OMP_THREADS}"
        "manipuland_agent.collision_geometry.max_omp_threads=${CONVEX_MAX_OMP_THREADS}"
    )
fi

if [ "$DISABLE_ARTICULATED" = "true" ]; then
    COMMON_ARGS+=(
        "furniture_agent.asset_manager.router.strategies.articulated.enabled=false"
        "manipuland_agent.asset_manager.router.strategies.articulated.enabled=false"
        "wall_agent.asset_manager.router.strategies.articulated.enabled=false"
        "ceiling_agent.asset_manager.router.strategies.articulated.enabled=false"
        "furniture_agent.asset_manager.articulated.sources.partnet_mobility.enabled=false"
        "furniture_agent.asset_manager.articulated.sources.artvip.enabled=false"
        "manipuland_agent.asset_manager.articulated.sources.partnet_mobility.enabled=false"
        "manipuland_agent.asset_manager.articulated.sources.artvip.enabled=false"
        "wall_agent.asset_manager.articulated.sources.partnet_mobility.enabled=false"
        "wall_agent.asset_manager.articulated.sources.artvip.enabled=false"
        "ceiling_agent.asset_manager.articulated.sources.partnet_mobility.enabled=false"
        "ceiling_agent.asset_manager.articulated.sources.artvip.enabled=false"
    )
fi
if [ "$DISABLE_MATERIALS" = "true" ]; then
    COMMON_ARGS+=(
        "floor_plan_agent.materials.use_retrieval_server=false"
        "furniture_agent.asset_manager.router.strategies.thin_covering.enabled=false"
        "furniture_agent.asset_manager.router.strategies.thin_covering.generator.enabled=false"
        "manipuland_agent.asset_manager.router.strategies.thin_covering.enabled=false"
        "manipuland_agent.asset_manager.router.strategies.thin_covering.generator.enabled=false"
        "wall_agent.asset_manager.router.strategies.thin_covering.enabled=false"
        "wall_agent.asset_manager.router.strategies.thin_covering.generator.enabled=false"
        "ceiling_agent.asset_manager.router.strategies.thin_covering.enabled=false"
        "ceiling_agent.asset_manager.router.strategies.thin_covering.generator.enabled=false"
    )
fi

port_args=()
build_port_args() {
    local port_slot="$1"
    local block_base=$((CRITIC_PROBE_PORT_BASE + (port_slot - 1) * CRITIC_PROBE_PORT_BLOCK_SIZE))
    if [ $((block_base + 374)) -gt 65535 ]; then
        echo "ERROR: concurrency slot $port_slot port block exceeds 65535" >&2
        exit 1
    fi
    port_args=(
        "experiment.geometry_generation_server.port=$((block_base + 5))"
        "experiment.hssd_retrieval_server.port=$((block_base + 6))"
        "experiment.articulated_retrieval_server.port=$((block_base + 7))"
        "experiment.materials_retrieval_server.port=$((block_base + 8))"
        "experiment.objaverse_retrieval_server.port=$((block_base + 9))"
        "floor_plan_agent.rendering.blender_server_port_range=[$((block_base + 100)),$((block_base + 124))]"
        "furniture_agent.rendering.blender_server_port_range=[$((block_base + 125)),$((block_base + 199))]"
        "wall_agent.rendering.blender_server_port_range=[$((block_base + 200)),$((block_base + 224))]"
        "ceiling_agent.rendering.blender_server_port_range=[$((block_base + 225)),$((block_base + 249))]"
        "manipuland_agent.rendering.blender_server_port_range=[$((block_base + 200)),$((block_base + 249))]"
        "furniture_agent.collision_geometry.server_port_range=[$((block_base + 250)),$((block_base + 324))]"
        "wall_agent.collision_geometry.server_port_range=[$((block_base + 325)),$((block_base + 349))]"
        "ceiling_agent.collision_geometry.server_port_range=[$((block_base + 350)),$((block_base + 374))]"
        "manipuland_agent.collision_geometry.server_port_range=[$((block_base + 325)),$((block_base + 374))]"
    )
}

run_batch() {
    local run_kind="$1"
    local batch_index="$2"
    local port_slot="$3"
    shift 3
    local batch_entries=("$@")
    local batch_label
    batch_label=$(printf 'batch_%03d' "$batch_index")
    local run_root="$OUTPUT_ROOT/$run_kind/$batch_label"
    local batch_csv="$run_root/batch_cases.csv"
    local stop_stage="$PIPELINE_STOP_STAGE"
    local critic_enabled=true
    local scene_failure_policy="$SCENE_FAILURE_POLICY"
    local start_stage=""
    local resume_from=""
    local shared_base_batch_root=""
    local asset_choice_audit_path="$run_root/hydra/asset_choice_audit.jsonl"

    build_port_args "$port_slot"
    mkdir -p "$run_root"
    printf 'scene_index,prompt,case_id,critic_goal\n' > "$batch_csv"
    for entry in "${batch_entries[@]}"; do
        IFS='|' read -r scene_index case_id critic_goal prompt <<< "$entry"
        printf '%s,%s,%s,%s\n' "$scene_index" "$(csv_quote "$prompt")" "$(csv_quote "$case_id")" "$(csv_quote "$critic_goal")" >> "$batch_csv"
    done

    if [ "$run_kind" = "shared_base" ]; then
        stop_stage="$SHARED_BASE_STOP_STAGE"
        critic_enabled=false
        scene_failure_policy="strict"
    elif [ "$BRANCH_FROM_SHARED_BASE" = "true" ]; then
        start_stage="$BRANCH_START_STAGE"
        shared_base_batch_root="$SHARED_BASE_ROOT/$batch_label"
        # This script puts Hydra's scene directory below a per-batch
        # ``hydra`` directory to avoid latest-run symlink races.  The
        # single-room probe uses the batch directory directly, so accept both
        # layouts when replaying a shared base.
        if [ -d "$shared_base_batch_root/hydra" ]; then
            resume_from="$shared_base_batch_root/hydra"
        else
            resume_from="$shared_base_batch_root"
        fi
        if [ "$DRY_RUN" = "false" ] && [ ! -d "$resume_from" ]; then
            echo "ERROR: missing reusable shared-base batch: $resume_from" >&2
            exit 1
        fi
        if [ "$DRY_RUN" = "false" ]; then
            for entry in "${batch_entries[@]}"; do
                IFS='|' read -r scene_index _case_id _critic_goal _prompt <<< "$entry"
                if [ ! -d "$resume_from/scene_$(printf '%03d' "$scene_index")" ]; then
                    echo "ERROR: shared-base scene directory not found: $resume_from/scene_$(printf '%03d' "$scene_index")" >&2
                    echo "       Expected the shared base under $shared_base_batch_root/hydra or $shared_base_batch_root." >&2
                    exit 1
                fi
            done
        fi
    fi

    local cmd=(
        "$PYTHON_BIN" main.py "experiment=$EXPERIMENT"
        "+name=critic_on_${batch_label}"
        "${COMMON_ARGS[@]}" "${port_args[@]}"
        "experiment.tasks=[generate_scenes]"
        "experiment.scene_failure_policy=${scene_failure_policy}"
        "experiment.pipeline.stop_stage=${stop_stage}"
        "experiment.scenebenchmark_critic.enabled=${critic_enabled}"
        "hydra.run.dir=${run_root}/hydra"
        "experiment.csv_path=${batch_csv}"
    )
    if [ -n "$start_stage" ]; then
        cmd+=("experiment.pipeline.start_stage=${start_stage}" "experiment.pipeline.resume_from_path=${resume_from}")
        if [ -n "$RESUME_FURNITURE_RENDER_MODE" ]; then
            cmd+=("experiment.pipeline.resume_furniture_from_render=${RESUME_FURNITURE_RENDER_MODE}")
        fi
    fi

    echo "[$run_kind/$batch_label slot=$port_slot] ${cmd[*]}"
    if [ "$DRY_RUN" = "true" ]; then
        return 0
    fi
    if [ "$DISABLE_BWRAP" = "true" ]; then
        HSSD_RENDERED_ASSET_CHOICE_AUDIT_PATH="$asset_choice_audit_path" \
            PATH="$PYTHON_EXEC_DIR:/usr/local/sbin:/usr/local/bin" "${cmd[@]}"
    else
        HSSD_RENDERED_ASSET_CHOICE_AUDIT_PATH="$asset_choice_audit_path" "${cmd[@]}"
    fi

    # Render only the scene represented by this completed batch. Immediate
    # rendering keeps usable views available even when a later batch fails.
    # Rendering is best-effort: a renderer/Blender failure must not change the
    # already successful scene-generation result.
    if [ "$run_kind" = "critic_on" ] \
        && [ "$CRITIC_PROBE_RENDER_FINAL_VIEWS" = "true" ] \
        && [ "$PIPELINE_STOP_STAGE" = "manipuland" ]; then
        for entry in "${batch_entries[@]}"; do
            IFS='|' read -r scene_index _case_id _critic_goal _prompt <<< "$entry"
            local scene_dir="$run_root/hydra/scene_$(printf '%03d' "$scene_index")"
            local blend_path="$scene_dir/combined_house/house.blend"
            if [ ! -f "$blend_path" ]; then
                echo "WARNING: completed $run_kind/$batch_label has no final blend; skipping render: $blend_path" >&2
                continue
            fi
            echo "[$run_kind/$batch_label] rendering final views for scene $(printf '%03d' "$scene_index")"
            if "$FINAL_VIEW_PYTHON_BIN" "$SCRIPT_DIR/render_critic_final_views.py" \
                --resolution "$CRITIC_PROBE_FINAL_VIEW_RESOLUTION" \
                --samples "$CRITIC_PROBE_FINAL_VIEW_SAMPLES" \
                --engine "$CRITIC_PROBE_FINAL_VIEW_ENGINE" \
                --parallelism 1 -- "$blend_path"; then
                echo "[$run_kind/$batch_label] final views ready: $scene_dir/critic_final_views"
            else
                echo "WARNING: final-view rendering failed for $blend_path; continuing" >&2
            fi
        done
    fi
}

run_batches() {
    local run_kind="$1"
    local active_pids=()
    local active_labels=()
    local active_slots=()
    local batch_index=0
    local source_batch_index=0
    local selected=0
    local batch_entries=()
    local batch_failure=0
    local cleanup_started=false

    mkdir -p "$OUTPUT_ROOT/$run_kind"

    process_group_alive() {
        ps -eo pgid=,stat= | awk -v pgid="$1" \
            '$1 == pgid && $2 !~ /^Z/ { found = 1 } END { exit !found }'
    }

    terminate_failed_batch_group() {
        local pid="$1" deadline any_alive

        # The session leader has already been reaped by wait_one, but a
        # crashed Python process can leave its forkserver, Blender, or
        # retrieval-server descendants alive. Clean only this batch's process
        # group before starting a replacement batch.
        if ! process_group_alive "$pid"; then
            return 0
        fi
        echo "WARNING: terminating failed batch process group $pid" >&2
        kill -TERM -- "-$pid" 2>/dev/null || true
        deadline=$((SECONDS + CRITIC_PROBE_SHUTDOWN_GRACE_SECONDS))
        while [ "$SECONDS" -lt "$deadline" ]; do
            if ! process_group_alive "$pid"; then
                return 0
            fi
            sleep 1
        done
        if process_group_alive "$pid"; then
            echo "WARNING: force-killing failed batch process group $pid" >&2
            kill -KILL -- "-$pid" 2>/dev/null || true
        fi
    }

    cleanup_active_batches() {
        local pid deadline any_alive
        local cleanup_pids=("${active_pids[@]}")
        if [ "$cleanup_started" = "true" ]; then
            return 0
        fi
        cleanup_started=true

        # Every parallel batch is started in its own session/process group.
        # Signal the whole group so Python, Blender, and retrieval-server
        # descendants cannot outlive the batch shell.
        for pid in "${cleanup_pids[@]}"; do
            kill -TERM -- "-$pid" 2>/dev/null || true
        done

        deadline=$((SECONDS + CRITIC_PROBE_SHUTDOWN_GRACE_SECONDS))
        while [ "$SECONDS" -lt "$deadline" ]; do
            any_alive=false
            for pid in "${cleanup_pids[@]}"; do
                if process_group_alive "$pid"; then
                    any_alive=true
                    break
                fi
            done
            if [ "$any_alive" = "false" ]; then
                break
            fi
            sleep 1
        done

        for pid in "${cleanup_pids[@]}"; do
            if process_group_alive "$pid"; then
                echo "WARNING: force-killing batch process group $pid" >&2
                kill -KILL -- "-$pid" 2>/dev/null || true
            fi
            wait "$pid" 2>/dev/null || true
        done
        active_pids=()
        active_labels=()
        active_slots=()
    }

    on_batch_signal() {
        cleanup_active_batches
        exit "$1"
    }

    # A signal must not leave the background batch shells, Python workers, or
    # their Blender children behind. The EXIT trap is deliberately local to
    # this function so completed batches do not affect the next run kind.
    trap 'cleanup_active_batches' EXIT
    trap 'on_batch_signal 130' INT
    trap 'on_batch_signal 143' TERM
    trap 'on_batch_signal 129' HUP

    wait_one() {
        local finished_pid="" rc=0 label i pid state

        # Do not rely on wait -n -p here. If a child has already been reaped
        # by the shell, wait -n can return without a PID that matches our
        # bookkeeping array, leaving the outer wait loop stuck forever.
        # Polling also lets us recognize zombie children and reap them.
        while [ -z "$finished_pid" ]; do
            for i in "${!active_pids[@]}"; do
                pid="${active_pids[$i]}"
                state="$(ps -o stat= -p "$pid" 2>/dev/null | awk '{print $1}' || true)"
                if ! kill -0 "$pid" 2>/dev/null || [[ "$state" == Z* ]]; then
                    finished_pid="$pid"
                    if wait "$pid" 2>/dev/null; then rc=0; else rc=$?; fi
                    break
                fi
            done
            if [ -z "$finished_pid" ]; then
                sleep 1
            fi
        done

        label="pid_${finished_pid}"
        for i in "${!active_pids[@]}"; do
            if [ "${active_pids[$i]}" = "$finished_pid" ]; then
                label="${active_labels[$i]}"
                unset 'active_pids[i]' 'active_labels[i]' 'active_slots[i]'
                active_pids=("${active_pids[@]}")
                active_labels=("${active_labels[@]}")
                active_slots=("${active_slots[@]}")
                break
            fi
        done
        if [ "$rc" -ne 0 ]; then
            echo "ERROR: $run_kind/$label failed with exit code $rc" >&2
            batch_failure="$rc"
            if [ "$CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE" = "true" ]; then
                terminate_failed_batch_group "$finished_pid"
                echo "WARNING: continuing remaining $run_kind batches after $run_kind/$label failure; final exit will report failure" >&2
                return 0
            fi
            # Preserve the original fail-fast behavior when explicitly disabled.
            # The batch leader may have exited while native descendants remain
            # in its process group. Keep that group in cleanup's input.
            active_pids+=("$finished_pid")
            active_labels+=("$label")
            active_slots+=("0")
            # Fail fast. Waiting for unrelated scenes after one batch crashes
            # can keep an ACP allocation alive indefinitely if one of them is
            # also stuck in native or server shutdown code.
            cleanup_active_batches
            return "$rc"
        else
            echo "completed: $run_kind/$label"
        fi
    }

    launch() {
        local label port_slot=0 used_slot candidate active_slot
        label=$(printf 'batch_%03d' "$batch_index")
        if [ "$CRITIC_PROBE_PARALLEL" = "true" ]; then
            for ((candidate = 1; candidate <= CRITIC_PROBE_INNER_PARALLELISM; candidate++)); do
                used_slot=false
                for active_slot in "${active_slots[@]}"; do
                    if [ "$active_slot" -eq "$candidate" ]; then
                        used_slot=true
                        break
                    fi
                done
                if [ "$used_slot" = "false" ]; then
                    port_slot="$candidate"
                    break
                fi
            done
            if [ "$port_slot" -eq 0 ]; then
                echo "ERROR: no free service-port slot for $run_kind/$label" >&2
                return 1
            fi
            # A distinct process group makes cleanup include all descendants.
            # Re-entering this script avoids exporting shell functions/arrays.
            setsid bash "$0" --internal-run-batch "$run_kind" "$batch_index" "$port_slot" "${batch_entries[@]}" \
                > "$OUTPUT_ROOT/$run_kind/${label}.log" 2>&1 &
            active_pids+=("$!")
            active_labels+=("$label")
            active_slots+=("$port_slot")
            while [ "${#active_pids[@]}" -ge "$CRITIC_PROBE_INNER_PARALLELISM" ]; do wait_one; done
        else
            local rc=0
            if run_batch "$run_kind" "$batch_index" 1 "${batch_entries[@]}"; then
                :
            else
                rc=$?
                echo "ERROR: $run_kind/batch_$(printf '%03d' "$batch_index") failed with exit code $rc" >&2
                batch_failure="$rc"
                if [ "$CRITIC_PROBE_CONTINUE_ON_BATCH_FAILURE" = "true" ]; then
                    echo "WARNING: continuing remaining $run_kind batches after $run_kind/batch_$(printf '%03d' "$batch_index") failure; final exit will report failure" >&2
                else
                    return "$rc"
                fi
            fi
        fi
    }

    for index in "${!CASES[@]}"; do
        IFS='|' read -r case_id critic_goal prompt _scene_scope <<< "${CASES[$index]}"
        if ! case_selected "$case_id"; then continue; fi
        if [ "$MAX_CASES" -gt 0 ] && [ "$selected" -ge "$MAX_CASES" ]; then break; fi
        source_batch_index=$((index / SCENE_BATCH_SIZE + 1))
        if [ "${#batch_entries[@]}" -gt 0 ] && [ "$batch_index" -ne "$source_batch_index" ]; then
            launch
            batch_entries=()
            batch_index=0
        fi
        if [ "$batch_index" -eq 0 ]; then batch_index="$source_batch_index"; fi
        batch_entries+=("$index|$case_id|$critic_goal|$prompt")
        selected=$((selected + 1))
        if [ "${#batch_entries[@]}" -eq "$SCENE_BATCH_SIZE" ]; then
            launch; batch_entries=(); batch_index=0
        fi
    done
    if [ "${#batch_entries[@]}" -gt 0 ]; then launch; fi
    while [ "${#active_pids[@]}" -gt 0 ]; do wait_one; done
    trap - EXIT INT TERM HUP
    if [ "$batch_failure" -ne 0 ]; then
        return "$batch_failure"
    fi
}

shared_base_incomplete_scene_ids() {
    local index case_id critic_goal prompt batch_index status_path status
    local selected=0 ids=""

    for index in "${!CASES[@]}"; do
        IFS='|' read -r case_id critic_goal prompt _scene_scope <<< "${CASES[$index]}"
        if ! case_selected "$case_id"; then continue; fi
        if [ "$MAX_CASES" -gt 0 ] && [ "$selected" -ge "$MAX_CASES" ]; then break; fi
        selected=$((selected + 1))
        batch_index=$((index / SCENE_BATCH_SIZE + 1))
        status_path="$OUTPUT_ROOT/shared_base/$(printf 'batch_%03d' "$batch_index")/hydra/scene_$(printf '%03d' "$index")/scene_status.json"
        status=""
        if [ -f "$status_path" ]; then
            status=$(sed -n 's/^[[:space:]]*"status"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$status_path" | head -n 1)
        fi
        case "$status" in
            completed|completed_with_quality_issues) ;;
            *)
                if [ -n "$ids" ]; then ids+=","; fi
                ids+="$case_id"
                ;;
        esac
    done
    printf '%s' "$ids"
}

run_shared_base_with_recovery() {
    local attempt failed_scene_ids=""
    local saved_scene_selection="$SCENE_SELECTION"
    local saved_scene_selection_explicit="$SCENE_SELECTION_EXPLICIT"
    local saved_max_cases="$MAX_CASES"
    local saved_parallelism="$CRITIC_PROBE_INNER_PARALLELISM"
    local saved_parallel="$CRITIC_PROBE_PARALLEL"

    if run_batches shared_base; then
        return 0
    fi

    for ((attempt = 1; attempt <= SHARED_BASE_BATCH_RETRIES; attempt++)); do
        failed_scene_ids=$(shared_base_incomplete_scene_ids)
        if [ -z "$failed_scene_ids" ]; then
            echo "shared-base batches reported an error but every selected scene has a completion marker; continuing"
            return 0
        fi
        echo "WARNING: retrying incomplete shared-base scenes (attempt $attempt/$SHARED_BASE_BATCH_RETRIES) with parallelism $SHARED_BASE_RETRY_PARALLELISM: $failed_scene_ids" >&2
        SCENE_SELECTION="$failed_scene_ids"
        SCENE_SELECTION_EXPLICIT="true"
        MAX_CASES=0
        CRITIC_PROBE_INNER_PARALLELISM="$SHARED_BASE_RETRY_PARALLELISM"
        CRITIC_PROBE_PARALLEL="true"
        if run_batches shared_base; then
            :
        fi
        failed_scene_ids=$(shared_base_incomplete_scene_ids)
        if [ -z "$failed_scene_ids" ]; then
            SCENE_SELECTION="$saved_scene_selection"
            SCENE_SELECTION_EXPLICIT="$saved_scene_selection_explicit"
            MAX_CASES="$saved_max_cases"
            CRITIC_PROBE_INNER_PARALLELISM="$saved_parallelism"
            CRITIC_PROBE_PARALLEL="$saved_parallel"
            return 0
        fi
    done

    SCENE_SELECTION="$saved_scene_selection"
    SCENE_SELECTION_EXPLICIT="$saved_scene_selection_explicit"
    MAX_CASES="$saved_max_cases"
    CRITIC_PROBE_INNER_PARALLELISM="$saved_parallelism"
    CRITIC_PROBE_PARALLEL="$saved_parallel"
    echo "ERROR: shared-base recovery exhausted; incomplete scene IDs: $failed_scene_ids" >&2
    return 1
}

if [ "${1:-}" = "--internal-run-batch" ]; then
    shift
    run_batch "$@"
    exit $?
fi

# Evaluation-only inventory: write the whole assignment before workers launch.
# Per-batch manifests alone omit cases never started after an early failure.
if [ "$DRY_RUN" = "false" ]; then
    mkdir -p "$OUTPUT_ROOT"
    printf 'batch_id,scene_index,prompt,case_id,critic_goal\n' > "$OUTPUT_ROOT/assigned_cases.csv"
    assigned_count=0
    for index in "${!CASES[@]}"; do
        IFS='|' read -r case_id critic_goal prompt _scene_scope <<< "${CASES[$index]}"
        if ! case_selected "$case_id"; then continue; fi
        if [ "$MAX_CASES" -gt 0 ] && [ "$assigned_count" -ge "$MAX_CASES" ]; then break; fi
        batch_index=$((index / SCENE_BATCH_SIZE + 1))
        printf 'batch_%03d,%s,%s,%s,%s\n' "$batch_index" "$index" \
            "$(csv_quote "$prompt")" "$(csv_quote "$case_id")" "$(csv_quote "$critic_goal")" \
            >> "$OUTPUT_ROOT/assigned_cases.csv"
        assigned_count=$((assigned_count + 1))
    done
fi

run_exit_code=0
if [ "$GENERATE_SHARED_BASE" = "true" ]; then
    if run_shared_base_with_recovery; then
        :
    else
        run_exit_code=$?
    fi
fi
run_critic_branches=false
if [ "$run_exit_code" -eq 0 ]; then run_critic_branches=true; fi
original_scene_selection="$SCENE_SELECTION"
original_scene_selection_explicit="$SCENE_SELECTION_EXPLICIT"
original_max_cases="$MAX_CASES"
if [ "$SCENEEXPERT_CONTINUE_PARTIAL_SHARED_BASE" = "true" ] && [ "$DRY_RUN" = "false" ]; then
    if subset_wire=$("$PYTHON_BIN" -m scenesmith.scene_expert.slow_memory.shared_base_subset \
        --output-root "$OUTPUT_ROOT" --shared-base-root "$SHARED_BASE_ROOT" \
        --report "$OUTPUT_ROOT/shared_base_subset.json"); then
        IFS='|' read -r SCENE_SELECTION excluded_count <<< "$subset_wire"
        SCENE_SELECTION_EXPLICIT=true
        MAX_CASES=0
        run_critic_branches=true
        if [ "$excluded_count" -ne 0 ] && [ "$run_exit_code" -eq 0 ]; then run_exit_code=1; fi
        echo "Collection branches use validated shared bases: $SCENE_SELECTION; excluded=$excluded_count"
    else
        subset_exit=$?
        run_critic_branches=false
        if [ "$run_exit_code" -eq 0 ]; then run_exit_code="$subset_exit"; fi
    fi
fi
if [ "$run_critic_branches" = "true" ]; then
    if run_batches critic_on; then
        :
    else
        branch_exit=$?
        if [ "$run_exit_code" -eq 0 ]; then run_exit_code="$branch_exit"; fi
    fi
fi
SCENE_SELECTION="$original_scene_selection"
SCENE_SELECTION_EXPLICIT="$original_scene_selection_explicit"
MAX_CASES="$original_max_cases"

# Metrics are generated for successful and failed probes alike. A metrics write
# failure is a probe failure, but it never replaces an earlier generation code.
if [ "$DRY_RUN" = "false" ]; then
    echo "collecting independent run metrics: $OUTPUT_ROOT/metrics"
    metrics_exit_code=0
    if "$PYTHON_BIN" -m scenesmith.scene_expert.run_metrics \
        --output-root "$OUTPUT_ROOT" \
        --run-id "$RUN_ID" \
        --process-exit-code "$run_exit_code"; then
        :
    else
        metrics_exit_code=$?
        echo "ERROR: run metrics collection failed with exit code $metrics_exit_code; generation artifacts are unchanged" >&2
        if [ "$run_exit_code" -eq 0 ]; then
            run_exit_code="$metrics_exit_code"
        fi
    fi
    if [ "$SCENEEVAL_AFTER_RUN" = "true" ]; then
        echo "collecting SceneEval no-VLM geometry metrics: $OUTPUT_ROOT/sceneeval"
        sceneeval_exit_code=0
        if "$PYTHON_BIN" -m scenesmith.scene_expert.sceneeval_geometry \
            --output-root "$OUTPUT_ROOT"; then
            :
        else
            sceneeval_exit_code=$?
            echo "ERROR: SceneEval geometry collection failed with exit code $sceneeval_exit_code; generation artifacts are unchanged" >&2
            if [ "$run_exit_code" -eq 0 ]; then
                run_exit_code="$sceneeval_exit_code"
            fi
        fi
    fi
fi
if [ "$CRITIC_PROBE_RENDER_FINAL_VIEWS" = "true" ] \
    && [ "$PIPELINE_STOP_STAGE" != "manipuland" ]; then
    echo "skipping final combined-house views: pipeline stops at $PIPELINE_STOP_STAGE"
fi
if [ "$run_exit_code" -ne 0 ]; then
    echo "critic-on probe failed with exit code $run_exit_code: $OUTPUT_ROOT" >&2
    exit "$run_exit_code"
fi
echo "critic-on probe complete: $OUTPUT_ROOT"
