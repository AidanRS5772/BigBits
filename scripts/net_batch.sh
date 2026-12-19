#!/bin/bash
# A pick network's measurements that want the machine to itself, as unattended steps
# (docs/nn_dispatch.md, "The end batch"). STACK is `mul`, `mul-static`, `mid`, `mid-static`,
# `bnm1`, `batch`, `batch-static`, `bz-top`, `div`, `rect`, `series`, or `ln`. From the repository's
# root, on mains power with nothing else running (no other session building or benchmarking):
#
#   scripts/net_batch.sh STACK collect   time every shape of the thorough range, once, into
#                                        target/tuning/STACK_net_thorough.tsv. Stopped, it
#                                        resumes. Tens of minutes of timing.
#   scripts/net_batch.sh STACK analyze   a thorough tune replayed from that file, with what the
#                                        inputs are worth: nothing is timed, so on a busy machine
#                                        too. Minutes of training.
#   scripts/net_batch.sh STACK final     the network's section tuned at the thorough level into
#                                        target/tuning/STACK_final.toml (no build reads it, and
#                                        the preset is not written; div: its tables measured
#                                        first, against the network's decision; rect: the
#                                        series tuned after it, under its lengths), then this tree
#                                        under that file against the tree before, item by item,
#                                        on the pool and on one thread, and the stack's callers.
#
# FORCE=1 runs a timing step on battery or beside other load. BASE is the tree before: the commit
# the stack's network was built on (series: dc08965; batch: 74a5884; div: c147896; rect: 316339c,
# where the equations still picked). Logs go beside the files, under target/tuning/.
set -euo pipefail
cd "$(dirname "$0")/.."

stack=${1:-}
step=${2:-}
case "$stack" in
mul)
    cmd=mul
    section=mul_pick
    base=HEAD
    own=mul
    callers="batch div sqrt series trans"
    ;;
mul-static)
    cmd=mul-static
    section=mul_static_pick
    base=HEAD
    own=mul
    callers="batch div sqrt"
    ;;
mid)
    cmd=mid
    section=mid_pick
    base=HEAD
    own=mul
    callers="div sqrt"
    ;;
mid-static)
    cmd=mid-static
    section=mid_static_pick
    base=HEAD
    own=mul
    callers="div"
    ;;
bnm1)
    cmd=bnm1
    section=bnm1_pick
    base=HEAD
    own=mul
    callers="sqrt"
    ;;
batch-static)
    cmd=batch-static
    section=batch_static_pick
    base=HEAD
    own=batch
    callers="series"
    ;;
bz-top)
    cmd=bz-top
    section=bz_top_pick
    base=HEAD
    own=div
    callers="sqrt series"
    ;;
ln)
    cmd=ln
    section=ln_pick
    base=HEAD
    own=trans
    callers=""
    ;;
series)
    cmd=series
    section=series
    base=dc08965
    # The A/B's groups of items: the stack's own, on the pool and on one thread, then its callers'.
    own=series
    callers=trans
    ;;
batch)
    cmd=batch
    section=batch_pick
    base=74a5884
    own=batch
    callers="series trans"
    ;;
div)
    cmd=division
    section=div_pick
    # Its tables were measured against the equations' decision: measured again against the network's.
    tables=div
    base=c147896
    own=div
    callers="sqrt series trans"
    ;;
rect)
    cmd=rect
    section=rect_len
    base=316339c
    # The series' table and network time rect at its lengths: tuned after it, into the same file.
    also=series
    # Rect runs inside the series' items and their callers'.
    own=series
    callers=trans
    ;;
*)
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
BASE=${BASE:-$base}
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
    caffeinate -i "$tune" "$cmd" --net --collect "$out/${stack}_net_thorough.tsv" --level thorough 2>&1 | tee -a "$out/${stack}_net_collect.log"
    ;;
analyze)
    cargo build --release --features tune --example tune
    "$tune" "$cmd" --net --timings "$out/${stack}_net_thorough.tsv" --level thorough --analyze 2>&1 | tee "$out/${stack}_net_analyze.log"
    ;;
final)
    steady
    cargo build --release --features tune --example tune
    if [ -n "${tables:-}" ]; then
        caffeinate -i "$tune" tune "$tables" --tables --level thorough --out "$out/${stack}_final.toml" 2>&1 | tee "$out/${stack}_final_tables.log"
        sleep 120
    fi
    caffeinate -i "$tune" tune "$section" --level thorough --out "$out/${stack}_final.toml" 2>&1 | tee "$out/${stack}_final_tune.log"
    if [ -n "${also:-}" ]; then
        sleep 120
        caffeinate -i "$tune" tune "$also" --level thorough --out "$out/${stack}_final.toml" 2>&1 | tee "$out/${stack}_final_${also}.log"
    fi
    # The tree before, built as it builds itself (its preset); this tree under the tune just made.
    before="$out/tree_before_$stack"
    [ -d "$before" ] || git worktree add --detach "$before" "$BASE"
    bias "$before" "$out/bias_before_$stack"
    bias . "$out/bias_after_$stack" BIGBITS_TUNING="$PWD/$out/${stack}_final.toml"
    # A few idle minutes: a tune's heat reads the next timing slow.
    sleep 300
    {
        echo "== $own, on the pool: after / before"
        caffeinate -i "$out/bias_after_$stack" --compare "$out/bias_before_$stack" "$out/bias_after_$stack" --section "$own"
        sleep 120
        echo "== $own, on one thread: after / before"
        RAYON_NUM_THREADS=1 caffeinate -i "$out/bias_after_$stack" --compare "$out/bias_before_$stack" "$out/bias_after_$stack" --section "$own"
        for group in $callers; do
            sleep 120
            echo "== $group (callers), on the pool: after / before"
            caffeinate -i "$out/bias_after_$stack" --compare "$out/bias_before_$stack" "$out/bias_after_$stack" --section "$group"
        done
    } 2>&1 | tee "$out/${stack}_final_ab.log"
    echo "the tune: $out/${stack}_final.toml and ${stack}_final_tune.log; the A/B: $out/${stack}_final_ab.log"
    echo "(the worktree of the tree before is $before: 'git worktree remove $before' when done)"
    ;;
*)
    sed -n '2,22p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
