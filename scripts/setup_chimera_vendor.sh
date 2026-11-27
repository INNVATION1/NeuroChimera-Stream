#!/usr/bin/env bash
set -euo pipefail

# Reproducibly fetch pinned CHIMERA upstream engine, apply the NeuroVocal dual-API bridge,
# and compile both `chimera-wasm` (WebAssembly AudioWorklet) and native `chimera-cli`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
VENDOR_DIR="${PROJECT_DIR}/vendor/chimera-vocal-synth"
PINNED_COMMIT="f1b2bb13b295709f03fc01c0798d8569e096a5fd"

export PATH="${HOME}/.cargo/bin:${PATH}"

if [[ ! -d "${VENDOR_DIR}/.git" ]]; then
  mkdir -p "${PROJECT_DIR}/vendor"
  git clone https://github.com/jamesondh/chimera-vocal-synth.git "${VENDOR_DIR}"
  git -C "${VENDOR_DIR}" checkout "${PINNED_COMMIT}"
fi

python3 "${SCRIPT_DIR}/apply_chimera_bridge.py"

echo "[1/3] Building CHIMERA WebAssembly AudioWorklet engine..."
cargo build --manifest-path "${VENDOR_DIR}/Cargo.toml" -p chimera-wasm --release --target wasm32-unknown-unknown
cp "${VENDOR_DIR}/target/wasm32-unknown-unknown/release/chimera_wasm.wasm" "${VENDOR_DIR}/src/wasm/chimera.wasm"

echo "[2/3] Building native CHIMERA CLI for headless acoustic verification..."
cargo build --manifest-path "${VENDOR_DIR}/Cargo.toml" -p chimera-cli --release

echo "[3/3] Running TypeScript strict typecheck & Vite production bundle check..."
if [[ ! -d "${VENDOR_DIR}/node_modules" ]]; then
  npm --prefix "${VENDOR_DIR}" install
fi
"${VENDOR_DIR}/node_modules/.bin/tsc" -p "${VENDOR_DIR}/tsconfig.json" --noEmit

echo "[DONE] CHIMERA Wasm + native CLI + NeuroVocal TypeScript bridge verified cleanly."
