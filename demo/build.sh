#!/usr/bin/env bash
# Build the browser demo into demo/site/ (static files: index.html + simkit_demo.wasm).
set -euo pipefail
cd "$(dirname "$0")/.."
rustup target add wasm32-unknown-unknown >/dev/null
CARGO_PROFILE_RELEASE_DEBUG=0 CARGO_PROFILE_RELEASE_STRIP=true CARGO_PROFILE_RELEASE_LTO=true \
CARGO_PROFILE_RELEASE_OPT_LEVEL=s CARGO_PROFILE_RELEASE_CODEGEN_UNITS=1 \
  cargo build --release --target wasm32-unknown-unknown -p simkit-demo
cp target/wasm32-unknown-unknown/release/simkit_demo.wasm demo/site/
ls -l demo/site/simkit_demo.wasm
