"""The experiments of the neural-network dispatch exploration.

    uv run explore.py landscape mul      what there is to learn: classes, ties, noise, the live dispatcher
    uv run explore.py capacity mul       time lost against network size, and against other learners
    uv run explore.py losses mul         the training targets compared
    uv run explore.py data mul           time lost against the shapes measured (and the tune's seconds)
    uv run explore.py active mul         the same, choosing each next shape where the network is unsure
    uv run explore.py machines mul p e   how far apart two machines' landscapes are
    uv run explore.py transfer mul p e   a network of machine `e` as the seed for machine `p`
    uv run explore.py extrapolate mul    past the sizes a tune measured
    uv run explore.py floor mul          where a network's decision is too dear, and what decides there
    uv run explore.py table mul          the network's decision as a table: its change points

`mul` may be `div`; a third word picks the machine's file (`p` the performance cores).
Every time lost is on shapes held out of training, charged at measurements the training never
saw (the later reps), so it holds both kinds of error: between shapes and between measurements.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import nnlib
from nnlib import evaluate, fit, fmt, oracle_picks, split, summary, time_lost

JOBS = 4
ARCHS = [[], [4], [8], [16], [32], [8, 8], [16, 16], [32, 32], [64, 64], [16, 16, 16]]
SIZES = [25, 50, 100, 200, 400, 800, 1600, 3200]
SEEDS = 5


def load(which, tag="p"):
    return nnlib.load_mul(tag) if which == "mul" else nnlib.load_div(tag)


def arch_name(h):
    return "linear" if not h else "-".join(map(str, h))


def pool_map(fn, jobs):
    if JOBS <= 1:
        return [fn(*j) for j in jobs]
    with ProcessPoolExecutor(JOBS) as ex:
        return list(ex.map(fn, *zip(*jobs)))


def save(name, obj):
    nnlib.OUT.mkdir(exist_ok=True)
    (nnlib.OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))


# ---------------------------------------------------------------------------------------------


def landscape(which, tag="p"):
    ds = load(which, tag)
    tr, te = split(ds)
    k = len(ds.algs)
    best = oracle_picks(ds.test_t)
    print(f"{ds.name}: {len(ds)} shapes ({len(tr)} to train on, {len(te)} held out), inputs {ds.input_names}")
    print(f"  one tune of every shape: {ds.cost.sum():.0f} s (one rep, with elimination)")
    print("  the fastest algorithm: " + ", ".join(f"{a} {100 * np.mean(best == i):.1f}%" for i, a in enumerate(ds.algs)))
    # How close the runner-up is: a shape within a few percent is a tie no learner needs right.
    t = np.sort(np.where(np.isfinite(ds.test_t), ds.test_t, np.inf), 1)
    gap = t[:, 1] / t[:, 0] - 1
    print("  runner-up within 2% of the best: {:.1f}% of shapes; within 5%: {:.1f}%; within 10%: {:.1f}%".format(*(100 * np.mean(gap < g) for g in (0.02, 0.05, 0.10))))
    # Measurement noise: the first rep against the later ones, for each shape's best algorithm.
    first, later = ds.train_t[np.arange(len(ds)), best], ds.test_t[np.arange(len(ds)), best]
    r = np.log(first / later)
    print(f"  one measurement against the later ones (the best algorithm's): rms {100 * np.sqrt(np.mean(r**2)):.1f}%, median {100 * np.median(r):+.1f}%")
    print("  time lost on the held-out shapes:")
    print(f"    the fastest by one measurement of the shape itself   {fmt(summary(time_lost(oracle_picks(te.train_t), te.test_t)))}")
    for i, a in enumerate(ds.algs):
        picks = np.where(te.mask[:, i], i, oracle_picks(te.train_t))
        print(f"    always {a:<10} (where it can run)                {fmt(summary(time_lost(picks, te.test_t)))}")
    if te.cur is not None:
        ok = te.cur >= 0
        print(f"    the live dispatcher's pick                           {fmt(summary(time_lost(te.cur[ok], te.test_t[ok]), te.test_t[ok], te.cur[ok]))}")
    ok = np.isfinite(te.entry)
    entry = te.entry[ok] / np.nanmin(te.test_t[ok], 1) - 1
    print(f"    the public entry, its dispatch included              {fmt(summary(np.maximum(entry, 0)))}")
    print(f"      (the entry's median against the best forced algorithm: {100 * np.median(entry):+.2f}%)")


def _fit_eval(which, tag, hidden, kind, n, seed, kw):
    """One training: `n` shapes of the pool (all when None), evaluated on the held-out shapes."""
    tr, te = split(load(which, tag))
    if n is not None and n < len(tr):
        tr = tr.subset(np.random.default_rng(seed).choice(len(tr), n, replace=False))
    model, obj = fit(tr, hidden, kind, seed=seed, **kw)
    s, _ = evaluate(model, obj, te)
    s.update(train=evaluate(model, obj, tr)[0]["mean"], n=len(tr), cost=float(tr.cost.sum()), params=model.n_params)
    return s


def _mean(rows, key):
    return float(np.mean([r[key] for r in rows]))


def _seeded(which, tag, hidden, kind, n, kw=None, seeds=SEEDS):
    return [(which, tag, hidden, kind, n, s, kw or {}) for s in range(seeds)]


def _run_grid(grid):
    """`grid`: {label: jobs}. Returns {label: the jobs' results}."""
    flat = [j for jobs in grid.values() for j in jobs]
    res = pool_map(_fit_eval, flat)
    out, at = {}, 0
    for label, jobs in grid.items():
        out[label] = res[at : at + len(jobs)]
        at += len(jobs)
    return out


def _line(label, rows):
    return (
        f"  {label:<22} mean {100 * _mean(rows, 'mean'):5.2f}%  p95 {100 * _mean(rows, 'p95'):5.1f}%  p99 {100 * _mean(rows, 'p99'):5.1f}%  "
        f"worst {100 * _mean(rows, 'worst'):6.1f}%  >2%: {100 * _mean(rows, 'over2'):4.1f}%  weighted {100 * _mean(rows, 'weighted'):5.2f}%  (train {100 * _mean(rows, 'train'):.2f}%)"
    )


def capacity(which, tag="p"):
    """Time lost against the network's size, all the training pool, 3 seeds."""
    grid = {arch_name(h): _seeded(which, tag, h, "soft", None, seeds=3) for h in ARCHS}
    res = _run_grid(grid)
    print(f"{which}/{tag}: time lost on held-out shapes against network size (soft labels, the whole pool, mean of 3 seeds)")
    for label, rows in res.items():
        print(_line(f"{label} ({rows[0]['params']} w)", rows))
    others(which, tag)
    save(f"capacity_{which}_{tag}", res)


def others(which, tag="p"):
    """Other learners on the same pool and the same held-out shapes: what the network is up against."""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    tr, te = split(load(which, tag))
    y = oracle_picks(tr.train_t)
    mu, sd = tr.X.mean(0), tr.X.std(0)
    scale = lambda X: (X - mu) / sd
    models = {
        "nearest measured shape": KNeighborsClassifier(1),
        "5 nearest shapes": KNeighborsClassifier(5),
        "tree, 16 leaves": DecisionTreeClassifier(max_leaf_nodes=16, random_state=0),
        "tree, 64 leaves": DecisionTreeClassifier(max_leaf_nodes=64, random_state=0),
        "tree, unbounded": DecisionTreeClassifier(random_state=0),
        "boosted trees": HistGradientBoostingClassifier(random_state=0),
    }
    print("  other learners, trained on the fastest algorithm's label:")
    for name, m in models.items():
        m.fit(scale(tr.X), y)
        proba = np.zeros((len(te), tr.train_t.shape[1]))
        proba[:, m.classes_] = m.predict_proba(scale(te.X))
        picks = np.argmax(np.where(te.mask, proba, -1.0), 1)
        print(f"    {name:<24} {fmt(summary(time_lost(picks, te.test_t), te.test_t, picks))}")


def losses(which, tag="p"):
    """The training targets, on two network sizes and two amounts of data."""
    kinds = {
        "ce (hard label)": ("ce", {}),
        "soft tau=0.02": ("soft", {"tau": 0.02}),
        "soft tau=0.05": ("soft", {"tau": 0.05}),
        "soft tau=0.15": ("soft", {"tau": 0.15}),
        "soft tau=0.5": ("soft", {"tau": 0.5}),
        "expected regret": ("regret", {}),
        "regression of ln t": ("reg", {}),
    }
    for n in (200, None):
        for h in ([16], [32, 32]):
            grid = {label: _seeded(which, tag, h, kind, n, kw) for label, (kind, kw) in kinds.items()}
            res = _run_grid(grid)
            print(f"{which}/{tag}: targets, network {arch_name(h)}, {res['ce (hard label)'][0]['n']} shapes, mean of {SEEDS} seeds")
            for label, rows in res.items():
                print(_line(label, rows))
            save(f"losses_{which}_{tag}_{arch_name(h)}_{n}", res)


def data(which, tag="p"):
    """Time lost against the number of shapes measured, from scratch."""
    out = {}
    for h in ([8], [16], [16, 16], [32, 32]):
        grid = {n: _seeded(which, tag, h, "soft", n) for n in SIZES}
        res = _run_grid(grid)
        out[arch_name(h)] = res
        print(f"{which}/{tag}: network {arch_name(h)}, from scratch, mean of {SEEDS} seeds (a tune's seconds: one rep of each shape's algorithms)")
        for n, rows in res.items():
            print(_line(f"{rows[0]['n']:>5} shapes {_mean(rows, 'cost'):6.0f} s", rows))
    save(f"data_{which}_{tag}", out)


def _active(which, tag, hidden, seed, start, step, total):
    """Shapes chosen where the network is least sure, `step` at a time from `start` random ones."""
    pool, te = split(load(which, tag))
    rng = np.random.default_rng(seed)
    have = list(rng.choice(len(pool), start, replace=False))
    rows = []
    while True:
        tr = pool.subset(np.array(have))
        model, obj = fit(tr, hidden, "soft", seed=seed)
        s, _ = evaluate(model, obj, te)
        s.update(n=len(have), cost=float(tr.cost.sum()), train=0.0)
        rows.append(s)
        if len(have) >= total:
            return rows
        # The margin between the two most likely algorithms, on the shapes not yet measured.
        rest = np.setdiff1d(np.arange(len(pool)), have)
        p = np.sort(nnlib.masked_softmax(model.forward(pool.X[rest]), pool.mask[rest]), 1)
        margin = p[:, -1] - p[:, -2]
        # Half by margin, half at random: the network can't be unsure of a region it has never seen.
        take = min(step, total - len(have))
        by_margin = rest[np.argsort(margin)[: take - take // 2]]
        others = np.setdiff1d(rest, by_margin)
        have += list(by_margin) + list(rng.choice(others, take // 2, replace=False))


def active(which, tag="p"):
    h = [16, 16]
    sizes = [50, 100, 200, 400, 800]
    runs = pool_map(_active, [(which, tag, h, s, 50, 50, sizes[-1]) for s in range(SEEDS)])
    scratch = _run_grid({n: _seeded(which, tag, h, "soft", n) for n in sizes})
    print(f"{which}/{tag}: network {arch_name(h)}, shapes chosen where the network is unsure against shapes at random, mean of {SEEDS} seeds")
    for n in sizes:
        chosen = [next(r for r in run if r["n"] == n) for run in runs]
        print(_line(f"{n:>5} chosen  {_mean(chosen, 'cost'):5.0f} s", chosen))
        print(_line(f"{n:>5} random  {_mean(scratch[n], 'cost'):5.0f} s", scratch[n]))
    save(f"active_{which}_{tag}", {"chosen": runs, "random": scratch})


def _transfer(which, target, seed_tag, hidden, n, seed, mode):
    """`n` shapes of `target`, a network trained from scratch or started from `seed_tag`'s."""
    tr, te = split(load(which, target))
    if n:
        sub = tr.subset(np.random.default_rng(seed).choice(len(tr), n, replace=False))
    if mode == "scratch":
        model, obj = fit(sub, hidden, "soft", seed=seed)
    else:
        src = load(which, seed_tag)
        base, obj = fit(src, hidden, "soft", seed=seed)
        if n:
            # The seed as a prior: a pull back toward it that weakens as the shapes measured grow.
            model, obj = fit(sub, hidden, "soft", seed=seed, init=base, steps=1500, lr=5e-3, lr_end=1e-4, anchor=30.0 / n)
        else:
            model, obj = base, nnlib.Objective("soft", te.train_t)
    s, _ = evaluate(model, obj, te)
    s.update(n=n, cost=float(sub.cost.sum()) if n else 0.0, train=0.0)
    return s


def transfer(which, target="p", seed_tag="e"):
    sizes = [0, 10, 25, 50, 100, 200, 400, 800]
    for h in ([16], [16, 16]):
        jobs = {}
        for n in sizes:
            jobs[("seeded", n)] = [(which, target, seed_tag, h, n, s, "seeded") for s in range(SEEDS)]
            if n:
                jobs[("scratch", n)] = [(which, target, seed_tag, h, n, s, "scratch") for s in range(SEEDS)]
        flat = [j for js in jobs.values() for j in js]
        res = pool_map(_transfer, flat)
        print(f"{which}: network {arch_name(h)} for machine `{target}`, seeded with machine `{seed_tag}`'s network or from scratch, mean of {SEEDS} seeds")
        at, out = 0, {}
        for (mode, n), js in jobs.items():
            rows = res[at : at + len(js)]
            at += len(js)
            out[f"{mode}_{n}"] = rows
            print(_line(f"{mode:<8}{n:>5} {_mean(rows, 'cost'):5.0f} s", rows))
        save(f"transfer_{which}_{target}_from_{seed_tag}_{arch_name(h)}", out)


def machines(which, a="p", b="e"):
    """How far apart two machines' landscapes are: machine `b`'s best picks, run on machine `a`."""
    A, B = load(which, a), load(which, b)
    n = min(len(A), len(B))
    assert np.array_equal(A.inputs[:n], B.inputs[:n]), "the two files' shapes differ"
    A, B = A.subset(np.arange(n)), B.subset(np.arange(n))
    ta, tb = np.nanmin(A.test_t, 1), np.nanmin(B.test_t, 1)
    print(f"{which}: machines `{a}` and `{b}` on the same {n} shapes")
    print(f"  `{b}` takes {np.median(tb / ta):.2f} times `{a}`'s time (median; the tenth and ninetieth percentiles {np.quantile(tb / ta, 0.1):.2f} and {np.quantile(tb / ta, 0.9):.2f})")
    for name, ds in ((a, A), (b, B)):
        best = oracle_picks(ds.test_t)
        print(f"  `{name}`'s fastest: " + ", ".join(f"{alg} {100 * np.mean(best == i):.1f}%" for i, alg in enumerate(ds.algs)))
    pa, pb = oracle_picks(A.test_t), oracle_picks(B.test_t)
    print(f"  the fastest algorithm differs at {100 * np.mean(pa != pb):.1f}% of the shapes")
    ok = np.isfinite(A.test_t[np.arange(n), pb])
    print(f"  `{b}`'s best picks on `{a}`: {fmt(summary(time_lost(pb[ok], A.test_t[ok])))}")
    ok = np.isfinite(B.test_t[np.arange(n), pa])
    print(f"  `{a}`'s best picks on `{b}`: {fmt(summary(time_lost(pa[ok], B.test_t[ok])))}")


def _extrapolate(ds, col, cut, hidden, seed):
    """Trained under `cut` in input `col`, tested at and past it: (as it is, inputs held at the cut)."""
    inside = ds.inputs[:, col] < cut
    tr, te = ds.subset(inside), ds.subset(~inside)
    model, obj = fit(tr, hidden, "soft", seed=seed)
    raw = obj.picks(model.forward(te.X), te.mask)
    # Held: every feature kept inside the range the training saw.
    held = obj.picks(model.forward(np.clip(te.X, tr.X.min(0), tr.X.max(0))), te.mask)
    return [summary(time_lost(p, te.test_t), te.test_t, p) for p in (raw, held)], len(tr), len(te)


def extrapolate(which, tag="p"):
    """Past the sizes a tune measured: what a network picks where it has no data."""
    ds = load(which, tag)
    col, name = (1, "s") if which == "mul" else (2, "d")
    for cut in (64, 256, 1024, 3000):
        res = [_extrapolate(ds, col, cut, [16], seed) for seed in range(3)]
        (_, n_tr, n_te) = res[0]
        mean = lambda i, k: float(np.mean([r[0][i][k] for r in res]))
        print(f"{ds.name}: trained on {name} < {cut} ({n_tr} shapes), tested on {name} >= {cut} ({n_te} shapes), network 16, mean of 3 seeds")
        for i, label in enumerate(("as it is", "inputs held at the trained range")):
            print(f"    {label:<34} mean {100 * mean(i, 'mean'):6.2f}%  p99 {100 * mean(i, 'p99'):6.1f}%  worst {100 * mean(i, 'worst'):7.1f}%  >2%: {100 * mean(i, 'over2'):4.1f}%")


def floor(which, tag="p"):
    """Where a network's decision is too dear for the call, and whether a table is needed there.

    A decision of c ns is past the rule's 5% of a call faster than 20 c. If one algorithm is the
    fastest for every such call, a plain floor under the network does the job of a table.
    """
    ds = load(which, tag)
    best_t, best = np.nanmin(ds.test_t, 1), oracle_picks(ds.test_t)
    print(f"{ds.name}: {len(ds)} shapes; the fastest call {best_t.min():.0f} ns, the median {np.median(best_t):.0f} ns")
    for c in (5.0, 10.0, 20.0, 30.0, 45.0):
        small = best_t < 20 * c
        if not small.any():
            print(f"  a decision of {c:.0f} ns: within 5% of every call")
            continue
        counts = np.bincount(best[small], minlength=len(ds.algs))
        top = int(np.argmax(counts))
        picks = np.where(ds.mask[small][:, top], top, best[small])
        lost = time_lost(picks, ds.test_t[small])
        print(
            f"  a decision of {c:.0f} ns is past 5% of {100 * small.mean():.1f}% of the shapes (calls under {20 * c:.0f} ns); "
            f"there {ds.algs[top]} is the fastest for {100 * counts[top] / small.sum():.1f}%, and always taking it loses mean {100 * lost.mean():.2f}%, worst {100 * lost.max():.1f}%"
        )


def table(which, tag="p"):
    """The network's decision written out as a table over the sizes, and its change points."""
    ds = load(which, tag)
    model, obj = fit(ds, [16], "soft", seed=0)
    if which != "mul":
        print("table: written for mul only")
        return
    # Every (s, l) a table like `mul.kara` could index: l from s to 8s.
    for top in (64, 128, 256, 512):
        points = cells = 0
        for s in range(3, top + 1):
            l = np.arange(s, 8 * s + 1)
            x = nnlib.mul_features(np.stack([l, np.full_like(l, s)], 1).astype(float))
            p = np.argmax(model.forward(x), 1)
            points += 1 + int(np.count_nonzero(np.diff(p)))
            cells += len(l)
        print(f"  rows s = 3..{top}, l to 8s: {cells} cells, {points} change points ({points - (top - 2)} past one a row)")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["help"]
    fns = {"landscape": landscape, "capacity": capacity, "others": others, "losses": losses, "data": data, "active": active, "transfer": transfer, "machines": machines, "floor": floor, "extrapolate": extrapolate, "table": table}
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd](*rest)
