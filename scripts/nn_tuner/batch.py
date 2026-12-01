"""The batch dispatcher's pick as a network: which encoding of a component (`batch_facts_at`)
lets a network pick term by term, the shared transform or products apart as well as or better
than `BatchEq`'s prices.

    uv run python batch.py FILE [--seeds 3] [--hidden 32]

FILE is `cargo tune batch --net --collect`'s: a row a shape a mode (the pool, one thread), with
what the decision reads, the equations' prices and pick, each way forced in two passes, and the
dispatcher's own time. A network trains on the first pass and is charged at the second; a shape's
two modes are held out together. Reported: time lost on held-out shapes by the equations' picks
and by a network on each encoding (mean over seeds, with their spread), by mode and by form set,
and with each caller's form set held out whole (a set the network never saw).
"""

from __future__ import annotations

import sys
import zlib
from pathlib import Path

import numpy as np

import nnlib
from nnlib import plog2, octave

WAYS = ["terms", "shared", "apart"]
# The batch section's form sets (src/tuning/tuner/sections/batch.rs): the family 0-10, the callers 11-16.
SETS = {
    0: "a2 ab b2", 1: "complex", 2: "four squares", 3: "limb shifts", 5: "bit shifts", 6: "a2+ab+b2",
    7: "six in two", 8: "ab, ac", 9: "chain of three", 10: "ab+cd",
    11: "BBP merge", 12: "Hyper merge", 13: "ln chain pair", 14: "AGM step", 15: "rect round", 16: "theta group",
}
CALLERS = [11, 12, 13, 14, 15, 16]
MOST_INPUTS, MOST_TERMS = 6, 8


def load(path):
    with open(path) as f:
        names = f.readline().rstrip("\n").split("\t")
        rows = [dict(zip(names, line.rstrip("\n").split("\t"))) for line in f if line.strip()]
    return rows


def fnum(v):
    return float("nan") if v in ("-", "nan", "") else float(v)


def facts(r):
    lens = [int(x) for x in r["lens"].split(",")]
    floor = [int(x) for x in r["floor"].split(",")]
    terms = [tuple(int(x) for x in t.split(":")) for t in r["terms"].split(",") if t]
    return lens, floor, terms


def summary(r):
    """A: what the dispatcher counts already, and the thread count."""
    lens, floor, terms = facts(r)
    used = [l for l in lens if l]
    sh = r["shared"]
    sd, ad = fnum(r["sh_digits"]), fnum(r["apart_digits"])
    shifts = [s for (_, _, _, s) in terms]
    # A way that can't run shows zeros where its shape would be, and its flag says so.
    lg = lambda v: float(plog2(v)) if np.isfinite(v) else 0.0
    oc = lambda v: float(octave(v)) if np.isfinite(v) else 0.0
    return [
        plog2(max(used)), plog2(min(used)), plog2(sum(used) / len(used)),
        float(r["used"]), float(r["outs"]), float(len(terms)), float(r["products"]),
        plog2(fnum(r["pass_whole"]) + 1), plog2(fnum(r["pass_bits"]) + 1),
        float(sh != "-"), float(sh == "ntt"), lg(sd), oc(sd), float(np.nan_to_num(fnum(r["sh_shifted"]))),
        float(np.isfinite(ad)), lg(ad), oc(ad),
        float(r["windowed"]), plog2(max(floor) + 1),
        plog2(max(shifts) / 64 + 1),
        plog2(float(r["threads"])),
    ]


def inputs_each(r):
    """B's addition: each input's limbs, longest first, padded."""
    lens, _, _ = facts(r)
    used = sorted((l for l in lens if l), reverse=True)[:MOST_INPUTS]
    return [plog2(l + 1) for l in used] + [0.0] * (MOST_INPUTS - len(used))


def terms_each(r):
    """C's addition: each term's two operands' limbs and its shift in limbs, the largest product
    first, padded."""
    lens, _, terms = facts(r)
    each = sorted(((lens[a], lens[b], s) for (_, a, b, s) in terms), key=lambda t: -(t[0] + t[1]))[:MOST_TERMS]
    out = []
    for la, lb, s in each:
        hi, lo = max(la, lb), min(la, lb)
        out += [plog2(hi), plog2(hi) - plog2(lo), plog2(s / 64 + 1)]
    return out + [0.0] * (3 * (MOST_TERMS - len(each)))


def which_set(r):
    """D's addition: the form set (not general: an upper bound)."""
    return [float(int(r["set"]) == s) for s in SETS]


ENCODINGS = {
    "A summary": lambda r: summary(r),
    "B + inputs": lambda r: summary(r) + inputs_each(r),
    "C + terms": lambda r: summary(r) + terms_each(r),
    "D + set": lambda r: summary(r) + terms_each(r) + which_set(r),
}


def dataset(rows, encode):
    t0 = np.array([[fnum(r[f"p0_{w}"]) for w in WAYS] for r in rows])
    t1 = np.array([[fnum(r[f"p1_{w}"]) for w in WAYS] for r in rows])
    X = np.array([encode(r) for r in rows], np.float64)
    entry = np.array([fnum(r["entry"]) for r in rows])
    cur = np.array([int(r["eq_pick"]) for r in rows])
    cost = np.array([fnum(r["secs"]) for r in rows])
    return nnlib.Dataset("batch", X, [], WAYS, t0, t1, entry, cur, cost, X)


def held(rows, every=4):
    """A shape's two modes held out together, by its name."""
    return np.array([zlib.crc32(r["name"].encode()) % every == 0 for r in rows])


def score(picks, ds):
    lost = nnlib.time_lost(picks, ds.test_t)
    return nnlib.summary(lost, ds.test_t, picks)


def line(label, s):
    print(f"  {label:28} {nnlib.fmt(s)}")


def networks(train, test, seeds, hidden):
    """Each seed's network on `train`, scored on `test`: their scores and picks."""
    out = []
    for seed in range(seeds):
        model, obj = nnlib.fit(train, (hidden,), "soft", seed=seed)
        out.append(nnlib.evaluate(model, obj, test))
    return out


def mean_of(scores, key):
    v = [s[key] for s in scores]
    return float(np.mean(v)), float(np.max(v) - np.min(v))


def main():
    args = sys.argv[1:]
    path = Path(args[0])
    seeds = int(args[args.index("--seeds") + 1]) if "--seeds" in args else 3
    hidden = int(args[args.index("--hidden") + 1]) if "--hidden" in args else 32
    rows = load(path)
    sets = np.array([int(r["set"]) for r in rows])
    modes = np.array([int(r["mode"]) for r in rows])
    out = held(rows)
    print(f"{path.name}: {len(rows) // 2} shapes, {len(rows)} rows (pool and one thread); {out.sum() // 2} shapes held out")
    base = dataset(rows, ENCODINGS["A summary"])
    test = base.subset(out)
    can = np.isfinite(base.test_t)
    print(f"  ways that can run: shared {can[:, 1].mean():.0%} of rows, apart {can[:, 2].mean():.0%}; "
          f"the fastest by the second pass: {np.bincount(nnlib.oracle_picks(base.test_t), minlength=3)}")
    print("held out, time lost against the fastest way (charged at the second pass):")
    line("one pass's own fastest", score(nnlib.oracle_picks(test.train_t), test))
    line("the equations' pick", score(test.cur, test))
    with np.errstate(invalid="ignore"):
        over = test.entry / np.nanmin(test.test_t, 1) - 1
    print(f"  the dispatcher's own call over the fastest way: mean {100 * np.nanmean(over):.2f}% (its decision and its pick together)")
    results = {}
    for name, encode in ENCODINGS.items():
        ds = dataset(rows, encode)
        tr, te = ds.subset(~out), ds.subset(out)
        got = networks(tr, te, seeds, hidden)
        scores = [g[0] for g in got]
        results[name] = (got, te)
        m, spread = mean_of(scores, "mean")
        w, _ = mean_of(scores, "weighted")
        worst = max(s["worst"] for s in scores)
        print(f"  {name:28} mean {100 * m:5.2f}% (seeds {100 * spread:.2f} apart)  weighted {100 * w:5.2f}%  worst {100 * worst:6.1f}%  "
              f"({ds.X.shape[1]} inputs)")
    print("by mode (held out; the equations, then each encoding's first seed):")
    for mode, label in ((0, "pool"), (1, "one thread")):
        sel = modes[out] == mode
        print(f" {label}:")
        line("the equations", score(test.cur[sel], test.subset(sel)))
        for name, (got, te) in results.items():
            line(name, score(got[0][1][sel], te.subset(sel)))
    print("by form set (held out; mean time lost: the equations | each encoding's first seed):")
    for s in sorted(set(sets)):
        sel = sets[out] == s
        if not sel.any():
            continue
        eq = score(test.cur[sel], test.subset(sel))["mean"]
        nets = "  ".join(f"{100 * score(got[0][1][sel], te.subset(sel))['mean']:6.2f}%" for got, te in results.values())
        print(f"  {s:2} {SETS[s]:16} {sel.sum():4} rows  eq {100 * eq:6.2f}% | {nets}")
    print("each caller's form set held out whole (trained on every other set; mean time lost on it):")
    for s in CALLERS:
        sel = sets == s
        if not sel.any():
            continue
        row = []
        for name, encode in list(ENCODINGS.items())[:3]:
            ds = dataset(rows, encode)
            got = networks(ds.subset(~sel), ds.subset(sel), 1, hidden)
            row.append(f"{name.split()[0]} {100 * got[0][0]['mean']:6.2f}%")
        eq = score(base.cur[sel], base.subset(sel))["mean"]
        print(f"  {s:2} {SETS[s]:16} {sel.sum():4} rows  eq {100 * eq:6.2f}%  " + "  ".join(row))


if __name__ == "__main__":
    main()
