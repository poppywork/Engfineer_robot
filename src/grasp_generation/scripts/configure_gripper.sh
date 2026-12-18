#!/usr/bin/env bash
set -euo pipefail
pkg="$(cd "$(dirname "$0")/.." && pwd)"
ref="${REALMAN_WS:-$HOME/work/realman_zx_x86_ws}"
export PYTHONDONTWRITEBYTECODE=1 GRASPGENX_SKIP_DEPENDENCY_SETUP=1
export GRASPGENX_GRIPPER_CFG_DIR="$ref/assets/gripper_descriptions"
export PYTHONPATH="$ref/third_party:${PYTHONPATH:-}"
cd "$pkg/scripts"
exec "$ref/.runtime/x86/main/bin/python" -u wizard_local.py \
    --urdf "$pkg/../description/urdf/engineer_gripper/gripper.urdf" \
    --name engineer_gripper --port "${1:-8081}" --output-dir "$pkg/assets/x_grippers"
