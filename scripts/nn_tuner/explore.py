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

import sys

import numpy as np

import nnlib
from nnlib import (
    LOSS_KINDS, active_loop, arch_name, eval_sklearn, evaluate, fit, fmt, fmt_rows as _line,
    load_dataset as load, mean_metric as _mean, oracle_picks, pool_map, report_extrapolate,
    run_grid, runner_up_line, save_json as save, split, summary, time_lost,
)

JOBS = nnlib.DEFAULT_JOBS
ARCHS = [[], [4], [8], [16], [32], [8, 8], [16, 16], [32, 32], [64, 64], [16, 16, 16]]
SIZES = [25, 50, 100, 200, 400, 800, 1600, 3200]
SEEDS = 5


# ---------------------------------------------------------------------------------------------


def landscape(which, tag="p"):
    ds = load(which, tag)
    tr, te = split(ds)
    best = oracle_picks(ds.test_t)
    print(f"{ds.name}: {len(ds)} shapes ({len(tr)} to train on, {len(te)} held out), inputs {ds.input_names}")
    print(f"  one tune of every shape: {ds.cost.sum():.0f} s (one rep, with elimination)")
    print("  the fastest algorithm: " + ", ".join(f"{a} {100 * np.mean(best == i):.1f}%" for i, a in enumerate(ds.algs)))
    # How close the runner-up is: a shape within a few percent is a tie no learner needs right.
    print(runner_up_line(ds.test_t, suffix=" of shapes"))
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


def _seeded(which, tag, hidden, kind, n, kw=None, seeds=SEEDS):
    return [(which, tag, hidden, kind, n, s, kw or {}) for s in range(seeds)]


def _run_grid(grid):
    return run_grid(_fit_eval, grid, workers=JOBS)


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
    eval_sklearn(*split(load(which, tag)))


def losses(which, tag="p"):
    """The training targets, on two network sizes and two amounts of data."""
    for n in (200, None):
        for h in ([16], [32, 32]):
            grid = {label: _seeded(which, tag, h, kind, n, kw) for label, (kind, kw) in LOSS_KINDS.items()}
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
        for rows in res.values():
            print(_line(f"{rows[0]['n']:>5} shapes {_mean(rows, 'cost'):6.0f} s", rows))
    save(f"data_{which}_{tag}", out)


def _active(which, tag, hidden, seed, start, step, total):
    """Shapes chosen where the network is least sure, `step` at a time from `start` random ones."""
    pool, te = split(load(which, tag))
    return list(active_loop(pool, te, hidden, seed, start, step, total).values())


def active(which, tag="p"):
    h = [16, 16]
    sizes = [50, 100, 200, 400, 800]
    runs = pool_map(_active, [(which, tag, h, s, 50, 50, sizes[-1]) for s in range(SEEDS)], workers=JOBS)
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
        res = run_grid(_transfer, jobs, workers=JOBS)
        print(f"{which}: network {arch_name(h)} for machine `{target}`, seeded with machine `{seed_tag}`'s network or from scratch, mean of {SEEDS} seeds")
        out = {}
        for (mode, n), rows in res.items():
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


def extrapolate(which, tag="p"):
    """Past the sizes a tune measured: what a network picks where it has no data."""
    ds = load(which, tag)
    col, name = (1, "s") if which == "mul" else (2, "d")
    report_extrapolate(ds, col, name, (64, 256, 1024, 3000), [16], ds.name)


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
