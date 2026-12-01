#!/bin/bash
# The series' pick network: every measurement that wants the machine to itself, as unattended
# runs (docs/nn_dispatch.md, "The end batch"). From the repository's root, on mains power with
# nothing else running (no other session building or benchmarking):
#
#   scripts/series_net_batch.sh collect   time every shape of the thorough range, once, into
#                                         target/tuning/series_net_thorough.tsv. Stopped, it
#                                         resumes. About 35 minutes of timing.
#   scripts/series_net_batch.sh analyze   a thorough tune replayed from that file, with what the
#                                         inputs are worth: nothing is timed, so on a busy machine
#                                         too. About 10 minutes of training.
#   scripts/series_net_batch.sh final     the section tuned at the thorough level into
#                                         target/tuning/series_final.toml (no build reads it, and
#                                         the preset is not written), then this tree under that
#                                         file against the tree before, item by item, on the pool
#                                         and on one thread.
#
# FORCE=1 runs a timing step on battery or beside other load. BASE is the tree before (the
# commit this work started from). Logs go beside the files, under target/tuning/.
set -euo pipefail
cd "$(dirname "$0")/.."

step=${1:-}
BASE=${BASE:-dc08965}
out=target/tuning
tune=target/release/examples/tune
mkdir -p "$out"

# A timing step's machine: mains, and nothing else taking a core.
steady() {
    local why=""
    pmset -g batt | head -1 | grep -q "AC Power" || why="on battery"
    local busy
    busy=$(ps -Ao %cpu,comm -r | awk 'NR > 1 && $1 > 50 { print $2 " at " $1 "%" }' | head -3)
    [ -z "$busy" ] || why="${why:+$why; }other load: $(echo "$busy" | tr '\n' ' ')"
    if [ -n "$why" ]; then
        echo "not a steady machine ($why)" >&2
        [ "${FORCE:-0}" = 1 ] || { echo "FORCE=1 runs it anyway" >&2; exit 1; }
    fi
}

# A tree's tuning_bias executable, copied to $2. $1 is the tree; the rest is the environment.
bias() {
    local tree=$1 to=$2
    shift 2
    local exe
    exe=$(cd "$tree" && env "$@" cargo bench --bench tuning_bias --no-run 2>&1 | sed -n 's/.*Executable.*(\(.*\))$/\1/p' | tail -1)
    [ -n "$exe" ] || { echo "no tuning_bias executable from $tree" >&2; exit 1; }
    cp "$tree/$exe" "$to"
}

case "$step" in
collect)
    steady
    cargo build --release --features tune --example tune
    caffeinate -i "$tune" series --net --collect "$out/series_net_thorough.tsv" --level thorough 2>&1 | tee -a "$out/series_net_collect.log"
    ;;
analyze)
    cargo build --release --features tune --example tune
    "$tune" series --net --timings "$out/series_net_thorough.tsv" --level thorough --analyze 2>&1 | tee "$out/series_net_analyze.log"
    ;;
final)
    steady
    cargo build --release --features tune --example tune
    caffeinate -i "$tune" tune series --level thorough --out "$out/series_final.toml" 2>&1 | tee "$out/series_final_tune.log"
    # The tree before, built as it builds itself (its preset); this tree under the tune just made.
    before="$out/tree_before"
    [ -d "$before" ] || git worktree add --detach "$before" "$BASE"
    bias "$before" "$out/bias_before"
    bias . "$out/bias_after" BIGBITS_TUNING="$PWD/$out/series_final.toml"
    # A few idle minutes: a tune's heat reads the next timing slow.
    sleep 300
    {
        echo "== series, on the pool: after / before"
        caffeinate -i "$out/bias_after" --compare "$out/bias_before" "$out/bias_after" --section series
        sleep 120
        echo "== series, on one thread: after / before"
        RAYON_NUM_THREADS=1 caffeinate -i "$out/bias_after" --compare "$out/bias_before" "$out/bias_after" --section series
        sleep 120
        echo "== exp, ln, theta, the AGM (callers of the series), on the pool: after / before"
        caffeinate -i "$out/bias_after" --compare "$out/bias_before" "$out/bias_after" --section trans
    } 2>&1 | tee "$out/series_final_ab.log"
    echo "the tune: $out/series_final.toml and series_final_tune.log; the A/B: $out/series_final_ab.log"
    echo "(the worktree of the tree before is $before: 'git worktree remove $before' when done)"
    ;;
*)
    sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
