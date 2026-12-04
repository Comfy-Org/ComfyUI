#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

exec .venv/bin/python main.py \
  --listen 0.0.0.0 \
  --port 8188 \
  --lowvram \
  --fp8_e4m3fn-unet \
  --fp8_e4m3fn-text-enc \
  --cache-none
