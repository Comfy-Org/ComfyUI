#!/usr/bin/env bash
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)"
app="$(cd -- "$here/../../.." && pwd -P)"
python="${COMFY_PYTHON:-python3}"
export LTX25_IRIS_PREFETCH="${LTX25_IRIS_PREFETCH:-0}"
case "$LTX25_IRIS_PREFETCH" in 0|1) ;; *) echo 'LTX25_IRIS_PREFETCH must be 0 or 1'; exit 2 ;; esac
export LTX25_IRIS_CPU_UNPACK=1 LTX25_IRIS_NATIVE_UNPACK=1 LTX25_IRIS_NATIVE_MIXED=1 LTX25_IRIS_CPU_UPSCALER=1
export OMP_NUM_THREADS="${LTX_CPU_THREADS:-8}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS" OPENBLAS_NUM_THREADS="$OMP_NUM_THREADS"
args=(--fp32-unet --fp32-vae --lowvram --disable-dynamic-vram --use-quad-cross-attention --cache-lru 5)
case "${COMFY_INTEL_IRIS_XE:-1}" in
  1) args+=(--intel-iris-xe) ;;
  0) ;;
  *) echo 'COMFY_INTEL_IRIS_XE must be 0 or 1'; exit 2 ;;
esac
case "${COMFY_CPU_VAE:-1}" in
  1) args+=(--cpu-vae) ;;
  0) ;;
  *) echo 'COMFY_CPU_VAE must be 0 or 1'; exit 2 ;;
esac
"$python" "$here/prepare_ui.py"
mkdir -p "$here/logs"
log="$here/logs/prefetch-${LTX25_IRIS_PREFETCH}-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "Prefetch=$LTX25_IRIS_PREFETCH; log=$log"
echo '60 секунд на охлаждение перед запуском сервера'
sleep 60
cd "$app"
"$python" -u main.py \
  --listen "${COMFY_LISTEN:-0.0.0.0}" --port "${COMFY_PORT:-8188}" \
  --base-directory "$here/ui" --user-directory "$app/user" \
  --output-directory "$app/output" \
  "${args[@]}" \
  "$@" 2>&1 | tee "$log"
