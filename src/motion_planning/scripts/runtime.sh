#!/usr/bin/env bash
export REALMAN_WS="${REALMAN_WS:-$HOME/work/realman_zx_x86_ws}"
export CUROBO_DIR="$REALMAN_WS/.runtime/x86/vendor/curobo-v0.9.0"
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.1}"
export PATH="$CUDA_HOME/bin:$PATH" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONPATH="$CUROBO_DIR:${PYTHONPATH:-}"
export TORCH_CUDA_ARCH_LIST=8.9 MAX_JOBS=3 OMP_NUM_THREADS=4
cache="${XDG_CACHE_HOME:-$HOME/.cache}/engineer_curobo"
export TORCH_EXTENSIONS_DIR="$cache/extensions" CUROBO_CACHE_DIR="$cache/kernels" TORCHINDUCTOR_CACHE_DIR="$cache/inductor"
export ENGINEER_PYTHON="$REALMAN_WS/.runtime/x86/main/bin/python"
