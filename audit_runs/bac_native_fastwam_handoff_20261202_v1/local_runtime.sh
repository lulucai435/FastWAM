#!/usr/bin/env bash
set -euo pipefail
repo="${BAC_LOCAL_REPO:?Run through run_local.py}"
out="${BAC_LOCAL_OUT:?Run through run_local.py}"
audit="$repo/audit_runs"
base="$audit/action_residual_acs_20261019_v1"
deps="$repo/data/robotwin_h64_assets"
py="$repo/.venv/bin/python"
cache="$out/cache"
export NVIDIA_DRIVER_CAPABILITIES="${NVIDIA_DRIVER_CAPABILITIES:-all}"
if [[ -n "${VK_DRIVER_FILES:-${VK_ICD_FILENAMES:-}}" ]]; then
    : # Honor an already configured NVIDIA Vulkan runtime.
elif [[ -r /etc/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json
elif [[ -r /usr/share/vulkan/icd.d/nvidia_icd.json ]]; then
    export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
elif [[ -r "$deps/nvidia_graphics_580_95_05_local_v1/env.sh" ]]; then
    source "$deps/nvidia_graphics_580_95_05_local_v1/env.sh"
else
    echo "An NVIDIA Vulkan ICD or the validated local graphics overlay is required." >&2
    exit 1
fi
export LD_LIBRARY_PATH="/lib/x86_64-linux-gnu:/usr/lib/x86_64-linux-gnu${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
cudnn=$("$py" -c 'from pathlib import Path; import sysconfig; p=sorted((Path(sysconfig.get_path("purelib"))/"nvidia/cudnn/lib").glob("libcudnn*.so.9")); assert p; print(":".join(map(str,p)))')
export LD_PRELOAD="$cudnn:/lib/x86_64-linux-gnu/libffi.so.7${LD_PRELOAD:+:$LD_PRELOAD}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONFAULTHANDLER=1
export TOKENIZERS_PARALLELISM=false DIFFSYNTH_SKIP_DOWNLOAD=true
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 MAX_JOBS=2 TORCHINDUCTOR_COMPILE_THREADS=2
export PYTHONPATH="$out:$audit/world_action_temporal_20261110_v1:$audit/world_action_value_probe_20261108_v2:$base:$audit/dynamic_budget_value_20261103_v1:$audit/global_dynamic_cache_20261025_v1:$audit/world_read_diagnostic_20261020_v1:$audit/video_refresh_20261021_v1:$base/source/src:$deps/runtime_numpy126_v1:$deps/runtime_extra_deps_v1:$deps/runtime_deps_v1/rmbench_eval_deps:$deps/runtime_deps_v1/curobo-v0.7.8/src"
export XDG_CACHE_HOME="$cache/xdg" HF_HOME="$cache/hf" MPLCONFIGDIR="$cache/matplotlib"
export TORCH_EXTENSIONS_DIR="$cache/torch_extensions" TORCHINDUCTOR_CACHE_DIR="$cache/inductor" TRITON_CACHE_DIR="$cache/triton"
export CUDA_CACHE_PATH="$cache/cuda" DIFFSYNTH_MODEL_BASE_PATH="${DIFFSYNTH_MODEL_BASE_PATH:-/share/L202500128/ckpt/MemoryWAM/models}"
mkdir -p "$XDG_CACHE_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$TORCHINDUCTOR_CACHE_DIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$out/bin"
ffmpeg=$("$py" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
ln -sfn "$ffmpeg" "$out/bin/ffmpeg"
export PATH="$out/bin:$repo/.venv/bin:$PATH"
exec "$py" -B "$@"
