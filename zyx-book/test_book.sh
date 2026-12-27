#!/bin/bash
# Test the book's Rust examples. With --docs, also rebuild the committed HTML
# output in ../docs (publishing).
set -e

cd "$(dirname "$0")"

docs=0
if [ "${1:-}" = "--docs" ]; then
    docs=1
fi

export CARGO_TARGET_DIR=target

echo "=== Building dependencies ==="
cargo build 2>&1

if [ "$docs" = "1" ]; then
    echo ""
    echo "=== Building book ==="
    mdbook build 2>&1
fi

echo ""
echo "=== Testing code examples from markdown ==="
# Book-local target dir: the shared cache holds many stale duplicate rlibs per
# crate and rustdoc fails on multiple candidates. Cargo may place dependency
# rlibs/proc-macro .so files directly in target/debug/deps or under
# target/debug/build/<crate>/<hash>/out, so put every directory holding build
# artifacts on the crate search path.
lib_dirs=$(find target/debug -type f \( -name '*.rlib' -o -name '*.so' \) -printf '%h\n' | sort -u | paste -sd, -)
mdbook test --library-path "$lib_dirs" 2>&1

echo ""
echo "=== All book tests passed ==="
