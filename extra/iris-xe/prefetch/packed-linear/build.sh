#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
venv="${1:?expected XPU venv directory}"
mkdir -p build
stage="$(mktemp -d build/.link-XXXXXX)"
trap 'rm -f "$stage/libiris_linear.so" "$stage/libffn.so"; rmdir "$stage"' EXIT
g++ -std=c++17 -O2 -fPIC -shared -isystem "$venv/include" bridge.cpp \
    -L"$venv/lib" -Wl,-rpath,"$venv/lib" -lsycl -o "$stage/libiris_linear.so"
g++ -std=c++17 -O2 -fPIC -shared -isystem "$venv/include" bridge_ffn.cpp \
    -L"$venv/lib" -Wl,-rpath,"$venv/lib" -lsycl -o "$stage/libffn.so"
mv "$stage/libiris_linear.so" "$stage/libffn.so" build/
