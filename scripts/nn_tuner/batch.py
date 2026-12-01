"""The batch dispatcher's pick network, read off a tune's own rows: which of its input groups a
network needs, and whether it picks well on a caller's form set it never saw.

    uv run python batch.py [FILE] [--seeds 3]

FILE is `target/tuning/batch_net_timed.tsv` (the default), which `cargo tune batch --net` writes:
a row a timed batch a thread count, its network inputs by name (`utils::mul::BATCH_NET_INPUTS`),
each way's ns (`ns_terms`, `ns_shared`, `ns_apart`: term by term, the shared transform, products
apart; nan where it can't run), the
equations' pick (`live`), and `held`: 0 trained on, 1 held out, 2 unseen. The tuner's own
`--analyze` says what each group is worth to its council; this adds encodings built up from the
summary groups, and each caller's form set held out whole (trained on every other set).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

import nnlib

WAYS = ["ns_terms", "ns_shared", "ns_apart"]
SETS = {
    0: "a2 ab b2", 1: "complex", 2: "four squares", 3: "limb shifts", 5: "bit shifts", 6: "a2+ab+b2",
    7: "six in two", 8: "ab, ac", 9: "chain of three", 10: "ab+cd",
    11: "BBP merge", 12: "Hyper merge", 13: "ln chain pair", 14: "AGM step", 15: "rect round", 16: "theta group",
    17: "ln short chain",
}
CALLERS = [11, 12, 13, 14, 15, 16, 17]
SUMMARY = ["longest", "shortest", "mean", "inputs", "outputs", "terms", "products", "pass_whole", "pass_bits",
           "shared", "ntt", "digits", "digits_octave", "shifted", "apart", "apart_digits", "apart_octave",
           "windowed", "floor", "shift", "threads"]
EACH_INPUT = [f"in{i}" for i in range(6)]
EACH_TERM = [f"t{j}_{w}" for j in range(8) for w in ("long", "ratio", "shift")]


def load(path):
    with open(path) as f:
        names = f.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in f if line.strip()]
    col = {n: i for i, n in enumerate(names)}
    num = lambda n: np.array([float(r[col[n]]) for r in rows])
    return rows, col, num


def main():
    args = sys.argv[1:]
    path = Path(args[0]) if args and not args[0].startswith("--") else Path(__file__).parents[2] / "target/tuning/batch_net_timed.tsv"
    seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 3
    rows, col, num = load(path)
    held, mode = num("held").astype(int), num("mode").astype(int)
    sets = np.array([int(r[col["name"]].split(":")[0]) for r in rows])
    t = np.stack([num(w) for w in WAYS], 1)
    live = num("live").astype(int)

    def data(cols, sel, one_hot=False):
        X = np.stack([num(c) for c in cols], 1)
        if one_hot:
            X = np.concatenate([X, np.stack([(sets == s).astype(float) for s in SETS], 1)], 1)
        X = X[sel]
        return nnlib.Dataset("batch", X, cols, WAYS, t[sel], t[sel], np.full(sel.sum(), np.nan), live[sel], np.zeros(sel.sum()), X)

    def lost(picks, ds):
        return nnlib.summary(nnlib.time_lost(picks, ds.test_t), ds.test_t, picks)

    encodings = {
        "A summary": (SUMMARY, False),
        "B + each input": (SUMMARY + EACH_INPUT, False),
        "C + each term": (SUMMARY + EACH_TERM, False),
        "all inputs": (SUMMARY + EACH_INPUT + EACH_TERM, False),
        "D all + the set": (SUMMARY + EACH_INPUT + EACH_TERM, True),
    }
    # A file of a pruned network has no columns for the groups pruned: those encodings are left out.
    encodings = {k: v for k, v in encodings.items() if all(c in col for c in v[0])}
    train, test, unseen = held == 0, held == 1, held == 2
    print(f"{path.name}: {len(rows)} rows ({train.sum()} trained on, {test.sum()} held out, {unseen.sum()} unseen)")
    for label, sel in (("held out", test), ("unseen", unseen)):
        ds = data(SUMMARY, sel)
        print(f"  the equations' picks, {label}: {nnlib.fmt(lost(ds.cur, ds))}")
    print("a network of 32 on each encoding (mean over seeds; time lost on the held out | the unseen):")
    for name, (cols, hot) in encodings.items():
        tr, te, un = data(cols, train, hot), data(cols, test, hot), data(cols, unseen, hot)
        got = []
        for seed in range(seeds):
            model, obj = nnlib.fit(tr, (32,), "soft", seed=seed)
            got.append((nnlib.evaluate(model, obj, te)[0], nnlib.evaluate(model, obj, un)[0]))
        m = lambda i, k: 100 * np.mean([g[i][k] for g in got])
        print(f"  {name:18} ({tr.X.shape[1]:2} inputs)  mean {m(0, 'mean'):5.2f}% weighted {m(0, 'weighted'):5.2f}%  |  mean {m(1, 'mean'):5.2f}% weighted {m(1, 'weighted'):5.2f}%")
    print("each caller's form set held out whole (trained on every other set's rows trained on; mean time lost on all of its rows):")
    for s in CALLERS:
        on = sets == s
        if not on.any():
            continue
        eq = data(SUMMARY, on)
        line = [f"eq {100 * lost(eq.cur, eq)['mean']:5.2f}%"]
        for name in [n for n in ("A summary", "B + each input", "C + each term", "all inputs") if n in encodings]:
            cols, _ = encodings[name]
            model, obj = nnlib.fit(data(cols, train & ~on), (32,), "soft", seed=0)
            line.append(f"{name.split()[0]} {100 * nnlib.evaluate(model, obj, data(cols, on))[0]['mean']:5.2f}%")
        print(f"  {s:2} {SETS[s]:14} {on.sum():5} rows  " + "  ".join(line))
    print("by mode (held out, the equations | a network on all inputs, seed 0):")
    cols, _ = encodings.get("all inputs", encodings["A summary"])
    model, obj = nnlib.fit(data(cols, train), (32,), "soft", seed=0)
    for m_, label in ((0, "pool"), (1, "one thread")):
        sel = test & (mode == m_)
        if sel.any():
            ds = data(cols, sel)
            print(f"  {label:10} eq {100 * lost(ds.cur, ds)['mean']:5.2f}% | net {100 * nnlib.evaluate(model, obj, ds)[0]['mean']:5.2f}%")


if __name__ == "__main__":
    main()
