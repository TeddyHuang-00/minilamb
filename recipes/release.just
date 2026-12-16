CLIFF_OPTS := "--tag-pattern '^v[0-9]+\\.[0-9]+\\.[0-9]+$'"

# Preview the release notes since the last tagged version.
[group("release")]
[working-directory: '.']
changelog:
    git cliff {{ CLIFF_OPTS }} --unreleased

# Bump workspace, Typst, and npm versions, update CHANGELOG.md, commit, and push main.
[group("release")]
[working-directory: '.']
bump VERSION="": test
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "$(jj diff -r @ --summary)" ]; then
        echo "error: working copy has uncommitted changes; commit them before running 'just bump'" >&2
        exit 1
    fi
    if [ -z "$(jj log -r 'ancestors(@-) & main' --no-graph -T commit_id)" ]; then
        echo "error: current parent @- is not a descendant of bookmark 'main'" >&2
        exit 1
    fi
    raw="{{ VERSION }}"
    if [ -z "$raw" ]; then
        raw=$(git cliff {{ CLIFF_OPTS }} --bumped-version)
    fi
    version=$(python3 - "$raw" <<'PY'
    import re, sys, tomllib

    raw = sys.argv[1].strip()
    if raw.startswith("v"):
        raw = raw[1:]

    with open("Cargo.toml", "rb") as f:
        cur = tomllib.load(f)["workspace"]["package"]["version"]

    m_cur = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)(?:[+-].*)?", cur)
    if not m_cur:
        raise SystemExit(f"error: cannot parse current version '{cur}'")
    major, minor, patch = (int(m_cur.group(1)), int(m_cur.group(2)), int(m_cur.group(3)))

    if raw == "major":
        target = f"{major + 1}.0.0"
    elif raw == "minor":
        target = f"{major}.{minor + 1}.0"
    elif raw == "patch":
        target = f"{major}.{minor}.{patch + 1}"
    elif re.fullmatch(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?", raw):
        target = raw
    else:
        raise SystemExit(f"error: invalid target version '{raw}' (expected X.Y.Z, patch, minor, or major)")

    if target == cur:
        raise SystemExit(f"error: target version '{target}' matches current version '{cur}'")
    print(target)
    PY
    )
    read -r -p "Release v$version (commit and push main)? [y/N] " yn
    if [ "$yn" != "y" ] && [ "$yn" != "Y" ]; then
        echo "Aborting."
        exit 1
    fi
    python3 - "$version" <<'PY'
    import pathlib, re, sys

    ver = sys.argv[1]
    updates = [
        (
            "Cargo.toml",
            r'(?ms)(\[workspace\.package\].*?^version = )"[^"]+"',
            rf'\g<1>"{ver}"',
            1,
        ),
        (
            "Cargo.toml",
            r'(?m)^(minilamb = \{ path = "crates/minilamb", version = )"[^"]+"',
            rf'\g<1>"{ver}"',
            1,
        ),
        (
            "typst/typst.toml",
            r'(?m)^version = "[^"]+"',
            f'version = "{ver}"',
            1,
        ),
        (
            "typst/README.md",
            r'@preview/minilamb:[0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?',
            f'@preview/minilamb:{ver}',
            1,
        ),
        (
            "web/package.json",
            r'(?m)^  "version": "[^"]+"',
            f'  "version": "{ver}"',
            1,
        ),
        (
            "web/package-lock.json",
            r'("name": "minilamb",\s+"version": )"[^"]+"',
            rf'\g<1>"{ver}"',
            2,
        ),
    ]
    for path_str, pattern, repl, expected in updates:
        path = pathlib.Path(path_str)
        text = path.read_text(encoding="utf-8")
        new_text, count = re.subn(pattern, repl, text)
        if count != expected:
            raise SystemExit(f"error: expected {expected} match(es) for {pattern!r} in {path_str}, found {count}")
        path.write_text(new_text, encoding="utf-8")
    PY
    cargo update --workspace --offline --quiet
    # Prereleases keep their notes under [unreleased] until the stable version.
    case "$version" in
        *-*) ;;
        *) git cliff {{ CLIFF_OPTS }} --tag "v$version" -o CHANGELOG.md ;;
    esac
    cargo package -p minilamb --locked --allow-dirty --offline >/dev/null
    jj commit -m "chore(release): v$version"
    jj bookmark set main -r @-
    jj git push --bookmark main
    echo "Pushed main. Once CI passes, run: just tag"

alias release := bump

# Once main's CI has passed, tag main and push the tag (triggers release workflow).
[group("release")]
[working-directory: '.']
tag:
    #!/usr/bin/env bash
    set -euo pipefail
    if [ -n "$(jj diff -r @ --summary)" ]; then
        echo "error: working copy has uncommitted changes; commit them before tagging" >&2
        exit 1
    fi
    if [ -n "$(jj diff --from main --to @ --summary)" ]; then
        echo "error: working copy differs from bookmark 'main'; run 'just bump' or advance main first" >&2
        exit 1
    fi
    version=$(python3 -c '
    import json, re, tomllib
    with open("Cargo.toml", "rb") as f:
        cargo = tomllib.load(f)
    ws_ver = cargo["workspace"]["package"]["version"]
    dep_ver = cargo["workspace"]["dependencies"]["minilamb"]["version"]
    with open("typst/typst.toml", "rb") as f:
        typst_ver = tomllib.load(f)["package"]["version"]
    with open("typst/README.md", "r", encoding="utf-8") as f:
        readme_m = re.search(r"@preview/minilamb:([0-9]+\.[0-9]+\.[0-9]+(?:-[0-9A-Za-z.-]+)?)", f.read())
    readme_ver = readme_m.group(1) if readme_m else None
    with open("web/package.json", "r", encoding="utf-8") as f:
        npm_ver = json.load(f)["version"]
    with open("web/package-lock.json", "r", encoding="utf-8") as f:
        npm_lock_ver = json.load(f)["version"]
    versions = {
        "Cargo.toml": ws_ver,
        "Cargo.toml minilamb dep": dep_ver,
        "typst/typst.toml": typst_ver,
        "typst/README.md": readme_ver,
        "web/package.json": npm_ver,
        "web/package-lock.json": npm_lock_ver,
    }
    if len(set(versions.values())) != 1:
        raise SystemExit(f"version mismatch: {versions}")
    print(ws_ver)
    ')
    tag_name="v$version"
    commit=$(jj log -r main --no-graph -T commit_id)
    if [ -z "$commit" ]; then
        echo "error: bookmark 'main' not found" >&2
        exit 1
    fi
    if [ -n "$(jj tag list "exact:$tag_name" 2>/dev/null)" ]; then
        echo "error: tag $tag_name already exists" >&2
        exit 1
    fi
    ci=$(gh run list --workflow ci.yml --commit "$commit" --json status,conclusion \
        --jq '.[0] | "\(.status) \(.conclusion)"')
    if [ "$ci" != "completed success" ]; then
        echo "error: CI on main (${commit:0:8}) is '${ci:-not started}', not 'completed success'." >&2
        exit 1
    fi
    echo "Will create and push tag $tag_name on main (${commit:0:8})."
    read -r -p "Continue? [y/N] " yn
    if [ "$yn" != "y" ] && [ "$yn" != "Y" ]; then
        echo "Aborting."
        exit 1
    fi
    jj tag set "$tag_name" -r main
    jj git push --tag "$tag_name"
