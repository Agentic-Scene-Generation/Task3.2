#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$root"
exec "${PYTHON_BIN:-python}" -m scenesmith.scene_expert.policy_pair "$@"
