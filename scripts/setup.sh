#!/bin/sh
# Run from the audit root. Keep the two checkouts separate and local.
set -eu
unset PYTHONPATH
pin=b3cba989d99f334fc076b3153e46172607e10535
base=.local/upstream
work=.local/patched
mkdir -p .local
if [ ! -e "$base" ]; then
    nice -n 15 git init -q "$base"
    nice -n 15 git -C "$base" fetch --depth 1 https://github.com/embeddings-benchmark/mteb.git "$pin"
    nice -n 15 git -C "$base" checkout -q --detach FETCH_HEAD
fi
test "$(git -C "$base" rev-parse HEAD)" = "$pin"
git -C "$base" diff --quiet HEAD
if [ ! -e "$work" ]; then
    nice -n 15 git clone --no-hardlinks "$base" "$work"
    for patch in "$PWD"/upstream/*.patch; do
        nice -n 15 git -C "$work" apply --check --whitespace=error "$patch"
        nice -n 15 git -C "$work" apply --intent-to-add "$patch"
    done
fi
nice -n 15 uv sync --frozen
nice -n 15 uv run --frozen --no-sync python -m audit.registry
