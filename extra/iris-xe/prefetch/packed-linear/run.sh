#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
venv="${IRIS_VENV:-$(realpath ../../../../../..)/venv-xpu}"
mkdir -p build logs
log="logs/bench-$(date +%Y%m%d-%H%M%S)-$$.log"
echo "Log: $PWD/$log"
bash build.sh "$venv"
export LTX25_IRIS_CPU_UNPACK=1 LTX25_IRIS_NATIVE_UNPACK=1 LTX25_IRIS_NATIVE_MIXED=1
echo "60 seconds cooldown"
sleep 60
"$venv/bin/python" -u bench.py "$@" 2>&1 | tee "$log"
