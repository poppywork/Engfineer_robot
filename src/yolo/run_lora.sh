#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONPATH PYTHONHOME
export PATH="$HOME/.local/share/energy-lora/bin:$PATH"
export YOLO_CONFIG_DIR="$HOME/.local/share/energy-lora/ultralytics-config"
export YOLO_OFFLINE=true YOLO_AUTOINSTALL=false OMP_NUM_THREADS=4
export MPLBACKEND=Agg PYTHONUNBUFFERED=1
mkdir -p "$YOLO_CONFIG_DIR" runs
case "${1:-}" in
    --smoke) log=runs/smoke.log ;;
    '') log=runs/train.log ;;
    *) echo "Usage: bash run_lora.sh [--smoke]"; exit 2 ;;
esac
exec >> "$log" 2>&1
date -Is
python -m yolo.train_lora "$@"
python -m yolo.merge_lora "$@"
python -m yolo.evaluate "$@"
echo "Training, merge and evaluation complete"
date -Is
