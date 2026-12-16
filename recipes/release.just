# Bump workspace, Typst, and npm package versions and regenerate CHANGELOG.md (no tag or publish).
[working-directory: '.']
bump LEVEL="": test
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "{{LEVEL}}" ]; then
        TARGET="{{LEVEL}}"
    else
        RAW=$(git cliff --bump --bumped-version)
        TARGET="${RAW#v}"
    fi
    cargo release "$TARGET" --workspace
    echo "Will bump version using target: $TARGET"
    read -r -p "Continue? [y/N] " yn
    if [ "$yn" != "y" ] && [ "$yn" != "Y" ]; then
        echo "Aborting."
        exit 1
    fi
    cargo release "$TARGET" --workspace --no-confirm -x

# Create and push the release tag for the current version (triggers CI release workflow).
[working-directory: '.']
tag:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "$(git status --porcelain)" ]; then
        echo "error: working tree is not clean; commit or run 'just bump' first" >&2
        exit 1
    fi
    VERSION=$(python3 -c '
    import json, tomllib
    with open("Cargo.toml", "rb") as f:
        cargo = tomllib.load(f)
    ws_ver = cargo["workspace"]["package"]["version"]
    dep_ver = cargo["workspace"]["dependencies"]["minilamb"]["version"]
    with open("typst/typst.toml", "rb") as f:
        typst_ver = tomllib.load(f)["package"]["version"]
    with open("web/package.json", "r", encoding="utf-8") as f:
        npm_ver = json.load(f)["version"]
    if not (ws_ver == dep_ver == typst_ver == npm_ver):
        raise SystemExit(f"version mismatch: cargo={ws_ver}, dep={dep_ver}, typst={typst_ver}, npm={npm_ver}")
    print(ws_ver)
    ')
    TAG="v${VERSION}"
    if git rev-parse "$TAG" >/dev/null 2>&1; then
        echo "error: tag $TAG already exists" >&2
        exit 1
    fi
    echo "Will create and push tag $TAG at $(git rev-parse --short HEAD)"
    read -r -p "Continue? [y/N] " yn
    if [ "$yn" != "y" ] && [ "$yn" != "Y" ]; then
        echo "Aborting."
        exit 1
    fi
    git tag -a "$TAG" -m "Release $TAG"
    git push origin "$TAG"
