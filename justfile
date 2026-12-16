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

# Build Web WASM package
wasm-web:
    cargo build -p minilamb-web --target wasm32-unknown-unknown --profile wasm-release
    rm -rf web/pkg
    wasm-bindgen target/wasm32-unknown-unknown/wasm-release/minilamb_web.wasm --target web --out-dir web/pkg
    wasm-opt -Oz --strip-debug --enable-bulk-memory --enable-nontrapping-float-to-int --enable-sign-ext --enable-mutable-globals web/pkg/minilamb_web_bg.wasm -o web/pkg/minilamb_web_bg.wasm

