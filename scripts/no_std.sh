#!/bin/bash
# The static family without `std`: the three checks that hold it (docs/parallel.md, "Without std").
#
#   scripts/no_std.sh [flags for cargo's build and test, e.g. --release]
#
# 1. The crate builds without its `std` feature, warnings denied. It is `#![no_std]` there, so
#    it cannot name `std`, the heap or rayon; and an item only dynamic code reads shows as dead,
#    which is how a missing fence is found.
# 2. Its dependencies without `std` are `bigbits-fft` and `bigbits-ntt` alone.
# 3. tests/no_std.rs passes against that build and against the build with `std`, and the two
#    print one digest for the approximate entries. The exact entries' digest is pinned in the
#    test, so it is held in each run.
#
# Not run: a target with no operating system (x86_64-unknown-none, aarch64-unknown-none). Once
# one is installed, `cargo build --lib --no-default-features --target <it>` is the check.
set -euo pipefail
cd "$(dirname "$0")/.."

echo "== 1. the build without std, warnings denied"
cargo rustc --lib --no-default-features "$@" -- -D warnings
cargo rustc --lib --no-default-features --features fft-verify-120 "$@" -- -D warnings

echo "== 2. its dependencies"
deps=$(cargo tree --no-default-features -e normal --prefix none | sed 's/ .*//' | sort -u | tr '\n' ' ')
if [ "$deps" != "big_bits bigbits-fft bigbits-ntt " ]; then
    echo "expected big_bits, bigbits-fft and bigbits-ntt alone, found: $deps"
    exit 1
fi
echo "big_bits, bigbits-fft and bigbits-ntt alone"

# Runs tests/no_std.rs under the given cargo flags and leaves the approximate entries' digest in
# `digest`.
suite() {
    local out
    if ! out=$(cargo test "$@" --test no_std -- --nocapture 2>&1); then
        echo "$out"
        exit 1
    fi
    echo "$out" | grep "^test result"
    digest=$(echo "$out" | sed -n 's/.*approximate digest: \(0x[0-9a-f]*\).*/\1/p')
    if [ -z "$digest" ]; then
        echo "tests/no_std.rs printed no digest"
        exit 1
    fi
}

echo "== 3. tests/no_std.rs without std"
suite --no-default-features "$@"
without=$digest
echo "== 3. tests/no_std.rs with std"
suite "$@"
if [ "$without" != "$digest" ]; then
    echo "the approximate entries differ between the builds: $without without std, $digest with it"
    exit 1
fi
echo "the approximate entries agree: $digest"
