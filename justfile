WORKSPACE_FLAGS := "--workspace --all-targets --locked"

import "recipes/release.just"

# Format code
format:
    cargo +nightly fmt --all
    cargo sort --workspace
    cargo sort-derives

# Check unused dependencies
deps:
    cargo +nightly udeps {{WORKSPACE_FLAGS}}

# Check for errors
check: format
    cargo clippy {{WORKSPACE_FLAGS}} --fix --allow-no-vcs
    @just format

# Unit tests
test: check
    cargo test

# Coverage report
coverage: check
    cargo tarpaulin {{WORKSPACE_FLAGS}} --out Html --output-dir coverage

# Build Typst WASM plugin
wasm-typst:
    cargo build -p minilamb-typst --target wasm32-unknown-unknown --profile wasm-release
    wasm-opt -Oz --strip-debug --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals target/wasm32-unknown-unknown/wasm-release/minilamb_typst.wasm -o typst/minilamb_typst.wasm

# Lint staged Typst package bundle using typst-package-check
lint-typst:
    #!/usr/bin/env bash
    set -euo pipefail
    stage=$(mktemp -d)
    trap 'rm -rf "$stage"' EXIT
    cp typst/typst.toml typst/lib.typ typst/minilamb.typ typst/README.md typst/LICENSE-MIT typst/LICENSE-Apache typst/minilamb_typst.wasm "$stage/"
    if command -v typst-package-check >/dev/null 2>&1; then
        typst-package-check check "$stage"
    elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
        docker run --rm -v "$stage:/data" ghcr.io/typst/package-check:0.8.0 check .
    else
        echo "error: install typst-package-check (cargo install --git https://github.com/typst/package-check.git --tag v0.8.0 --locked) or start Docker" >&2
        exit 1
    fi

# Build Web WASM package
wasm-web:
    cargo build -p minilamb-web --target wasm32-unknown-unknown --profile wasm-release
    rm -rf web/pkg
    wasm-bindgen target/wasm32-unknown-unknown/wasm-release/minilamb_web.wasm --target web --out-dir web/pkg
    wasm-opt -Oz --strip-debug --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals web/pkg/minilamb_web_bg.wasm -o web/pkg/minilamb_web_bg.wasm

