#!/usr/bin/env bash
export REALMAN_WS="${REALMAN_WS:-$HOME/work/realman_zx_x86_ws}"
export GRASPGENX_CHECKPOINT_DIR="${GRASPGENX_CHECKPOINT_DIR:-$REALMAN_WS/assets/models/graspgenx_model_v6}"
export GRASPGENX_GRIPPER_CFG_DIR="$REALMAN_WS/assets/gripper_descriptions"
export GRASPGENX_SKIP_DEPENDENCY_SETUP=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$REALMAN_WS/third_party:${PYTHONPATH:-}" OMP_NUM_THREADS=4
export ENGINEER_PYTHON="$REALMAN_WS/.runtime/x86/main/bin/python"
