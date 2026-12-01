"""The series dispatcher as the hard case: 13 inputs, three algorithms, a decision that costs.

    uv run series.py baseline        the live dispatcher on the test set: its picks, its entry
    uv run series.py capacity        time lost against network size, and against other learners
    uv run series.py data            time lost against the workloads measured
    uv run series.py entry           picks and the decision's own cost together, against the entry
    uv run series.py hybrid          where the network should decide: everywhere, beside the table, above a floor
    uv run series.py active          workloads chosen where the network is unsure, against workloads at random
    uv run series.py extrapolate     trained on the shorter outputs, tested on the longer

Data: `cargo tune series --level thorough` with BIGBITS_TUNE_VERBOSE=1 and BIGBITS_SERIES_FROM
(data/series_<k><a|b>.tsv): set 0 is the tuner's own unseen workloads and the test set, sets 1-4
the training pool. A network trains on the `a` measurements and is charged at the `b` ones.
"""

from __future__ import annotations

import sys

import numpy as np

import nnlib
from explore import _line, _mean, arch_name, pool_map, save
from nnlib import evaluate, fit, fmt, load_series, oracle_picks, summary, time_lost

TEST, POOL = (0,), (1, 2, 3, 4)
ARCHS = [[], [8], [16], [32], [64], [16, 16], [32, 32], [64, 64]]
SIZES = [50, 100, 200, 400, 800, 1600, 3200]
SEEDS = 5
# A network decision's ns on the M1 (`examples/nn_infer.rs`, 13 inputs, chained): by hidden layers.
NN_NS = {"linear": 30.0, "8": 33.0, "16": 35.4, "32": 50.9, "64": 80.0, "16-16": 47.0, "32-32": 92.2, "64-64": 346.0}


def baseline():
    te = load_series(TEST)
    print(f"{te.name}: {len(te)} workloads; the fastest: " + ", ".join(f"{a} {100 * np.mean(oracle_picks(te.test_t) == i):.0f}%" for i, a in enumerate(te.algs)))
    t = np.sort(np.where(np.isfinite(te.test_t), te.test_t, np.inf), 1)
    gap = t[:, 1] / t[:, 0] - 1
    print("  runner-up within 2% of the best: {:.1f}%; within 5%: {:.1f}%; within 10%: {:.1f}%".format(*(100 * np.mean(gap < g) for g in (0.02, 0.05, 0.10))))
    best = np.nanmin(te.test_t, 1)
    r = np.log(np.nanmin(te.train_t, 1) / best)
    print(f"  one measurement against the other (the best algorithm's): rms {100 * np.sqrt(np.mean(r**2)):.1f}%")
    tabled = te.extra["tabled"]
    print("  time lost, charged at the second measurement:")
    print(f"    the fastest by the first measurement              {fmt(summary(time_lost(oracle_picks(te.train_t), te.test_t)))}")
    for name, m in (("all", np.ones(len(te), bool)), ("where the table decides", tabled), ("where the equations are read", ~tabled)):
        print(f"   {name} ({m.sum()} workloads)")
        print(f"    the live dispatcher's pick                        {fmt(summary(time_lost(te.cur[m], te.test_t[m]), te.test_t[m], te.cur[m]))}")
        print(f"    the equations' pick alone                         {fmt(summary(time_lost(te.extra['eq_pick'][m], te.test_t[m])))}")
        entry = np.maximum(te.entry[m] / best[m] - 1, 0)
        print(f"    the entry, its decision included                  {fmt(summary(entry))}   total time {100 * (te.entry[m].sum() / best[m].sum() - 1):+.2f}%")
    d = te.extra["decide"][~tabled] / best[~tabled]
    print(f"  the equations' decision against the call, where read: median {100 * np.median(d):.1f}%, mean {100 * d.mean():.1f}%, worst {100 * d.max():.0f}%; median {np.median(te.extra['decide'][~tabled]):.0f} ns")


def _fit_eval(hidden, kind, n, seed, kw):
    pool, te = load_series(POOL), load_series(TEST)
    if n is not None and n < len(pool):
        pool = pool.subset(np.random.default_rng(seed).choice(len(pool), n, replace=False))
    model, obj = fit(pool, hidden, kind, seed=seed, **kw)
    s, picks = evaluate(model, obj, te)
    # The decision's own cost with the pick: what the entry would take, against the fastest forced.
    best = np.nanmin(te.test_t, 1)
    got = te.test_t[np.arange(len(te)), picks] + NN_NS[arch_name(hidden)]
    s.update(train=evaluate(model, obj, pool)[0]["mean"], n=len(pool), cost=float(pool.cost.sum()), params=model.n_params)
    s.update(entry_mean=float(np.mean(got / best - 1)), entry_total=float(got.sum() / best.sum() - 1), entry_over2=float(np.mean(got / best - 1 > 0.02)))
    return s


def _grid(grid):
    flat = [j for jobs in grid.values() for j in jobs]
    res = pool_map(_fit_eval, flat)
    out, at = {}, 0
    for label, jobs in grid.items():
        out[label] = res[at : at + len(jobs)]
        at += len(jobs)
    return out


def capacity():
    res = _grid({arch_name(h): [(h, "soft", None, s, {}) for s in range(3)] for h in ARCHS})
    print("series: time lost on the test set against network size (soft labels, the whole pool, mean of 3 seeds)")
    for label, rows in res.items():
        print(_line(f"{label} ({rows[0]['params']} w)", rows))
    others()
    save("capacity_series", res)


def others():
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.tree import DecisionTreeClassifier

    tr, te = load_series(POOL), load_series(TEST)
    y = oracle_picks(tr.train_t)
    mu, sd = tr.X.mean(0), tr.X.std(0)
    scale = lambda X: (X - mu) / sd
    models = {
        "nearest measured shape": KNeighborsClassifier(1),
        "5 nearest shapes": KNeighborsClassifier(5),
        "tree, 16 leaves": DecisionTreeClassifier(max_leaf_nodes=16, random_state=0),
        "tree, 64 leaves": DecisionTreeClassifier(max_leaf_nodes=64, random_state=0),
        "tree, unbounded": DecisionTreeClassifier(random_state=0),
        "random forest": RandomForestClassifier(200, random_state=0),
        "boosted trees": HistGradientBoostingClassifier(random_state=0),
    }
    print("  other learners, trained on the fastest algorithm's label:")
    for name, m in models.items():
        m.fit(scale(tr.X), y)
        proba = np.zeros((len(te), 3))
        proba[:, m.classes_] = m.predict_proba(scale(te.X))
        picks = np.argmax(np.where(te.mask, proba, -1.0), 1)
        print(f"    {name:<24} {fmt(summary(time_lost(picks, te.test_t), te.test_t, picks))}")


def losses():
    kinds = {
        "ce (hard label)": ("ce", {}),
        "soft tau=0.02": ("soft", {"tau": 0.02}),
        "soft tau=0.05": ("soft", {"tau": 0.05}),
        "soft tau=0.15": ("soft", {"tau": 0.15}),
        "soft tau=0.5": ("soft", {"tau": 0.5}),
        "expected regret": ("regret", {}),
        "regression of ln t": ("reg", {}),
    }
    for n in (400, None):
        for h in ([32], [32, 32]):
            res = _grid({label: [(h, kind, n, s, kw) for s in range(SEEDS)] for label, (kind, kw) in kinds.items()})
            print(f"series: targets, network {arch_name(h)}, {res['ce (hard label)'][0]['n']} workloads, mean of {SEEDS} seeds")
            for label, rows in res.items():
                print(_line(label, rows))


def data():
    out = {}
    for h in ([16], [32], [32, 32]):
        res = _grid({n: [(h, "soft", n, s, {}) for s in range(SEEDS)] for n in SIZES + [None]})
        out[arch_name(h)] = res
        print(f"series: network {arch_name(h)}, from scratch, mean of {SEEDS} seeds (a tune's seconds: one measurement of each workload's algorithms)")
        for rows in res.values():
            print(_line(f"{rows[0]['n']:>5} workloads {_mean(rows, 'cost'):4.0f} s", rows))
    save("data_series", out)


def _active(hidden, seed, start, step, total):
    """Workloads chosen where the network is least sure, `step` at a time from `start` random ones."""
    pool, te = load_series(POOL), load_series(TEST)
    rng = np.random.default_rng(seed)
    have = list(rng.choice(len(pool), start, replace=False))
    rows = {}
    while True:
        tr = pool.subset(np.array(have))
        model, obj = fit(tr, hidden, "soft", seed=seed)
        s, _ = evaluate(model, obj, te)
        s.update(n=len(have), cost=float(tr.cost.sum()), train=0.0)
        rows[len(have)] = s
        if len(have) >= total:
            return rows
        rest = np.setdiff1d(np.arange(len(pool)), have)
        p = np.sort(nnlib.masked_softmax(model.forward(pool.X[rest]), pool.mask[rest]), 1)
        take = min(step, total - len(have))
        by_margin = rest[np.argsort(p[:, -1] - p[:, -2])[: take - take // 2]]
        have += list(by_margin) + list(rng.choice(np.setdiff1d(rest, by_margin), take // 2, replace=False))


def active():
    h, sizes = [32], [200, 400, 800, 1600]
    runs = pool_map(_active, [(h, s, 200, 200, sizes[-1]) for s in range(SEEDS)])
    scratch = _grid({n: [(h, "soft", n, s, {}) for s in range(SEEDS)] for n in sizes})
    print(f"series: network {arch_name(h)}, workloads chosen where the network is unsure against workloads at random, mean of {SEEDS} seeds")
    for n in sizes:
        print(_line(f"{n:>5} chosen", [run[n] for run in runs]))
        print(_line(f"{n:>5} random", scratch[n]))


def extrapolate():
    """Trained on the shorter outputs, tested on the longer: a network past its data."""
    from explore import _extrapolate

    ds = load_series((0, 1, 2, 3, 4))
    col = nnlib.SERIES_DIALS.index("len")
    for cut in (64, 200, 500):
        res = [_extrapolate(ds, col, cut, [32], seed) for seed in range(3)]
        mean = lambda i, k: float(np.mean([r[0][i][k] for r in res]))
        print(f"series: trained on len < {cut} ({res[0][1]} workloads), tested on len >= {cut} ({res[0][2]}), network 32, mean of 3 seeds")
        for i, label in enumerate(("as it is", "inputs held at the trained range")):
            print(f"    {label:<34} mean {100 * mean(i, 'mean'):6.2f}%  p99 {100 * mean(i, 'p99'):6.1f}%  worst {100 * mean(i, 'worst'):7.1f}%  >2%: {100 * mean(i, 'over2'):4.1f}%")


def entry():
    """The whole call: the pick's time and the decision's, against the live dispatcher's.

    Both sides are costed the same way, a pick's forced time plus its decision's: the live one's
    is the equations' measured ns where it reads them and nothing where its table decides (a
    lookup, taken as free). The entry's own measured time is printed beside it as a check; that
    ratio also holds the noise of two measurements, which the costed ones do not.
    """
    te = load_series(TEST)
    best = np.nanmin(te.test_t, 1)
    tabled = te.extra["tabled"]
    res = _grid({arch_name(h): [(h, "soft", None, s, {}) for s in range(3)] for h in ([16], [32], [32, 32])})
    print("series: the call's time over the fastest forced algorithm, the decision's own time included")
    live = (te.test_t[np.arange(len(te)), te.cur] + np.where(tabled, 0.0, te.extra["decide"])) / best - 1
    show = lambda name, v, total: print(f"  {name:<44} mean {100 * v.mean():5.2f}%   total time {100 * total:+5.2f}%   >2%: {100 * np.mean(v > 0.02):4.1f}%   >10%: {100 * np.mean(v > 0.10):4.1f}%")
    show("the live dispatcher (pick + decision)", live, (live + 1) @ best / best.sum() - 1)
    show("  where its table decides", live[tabled], (live[tabled] + 1) @ best[tabled] / best[tabled].sum() - 1)
    show("  where its equations are read", live[~tabled], (live[~tabled] + 1) @ best[~tabled] / best[~tabled].sum() - 1)
    measured = te.entry / best - 1
    show("the live entry as measured (with noise)", measured, te.entry.sum() / best.sum() - 1)
    for label, rows in res.items():
        print(
            f"  network {label:<6} at {NN_NS[label]:3.0f} ns a decision          mean {100 * _mean(rows, 'entry_mean'):5.2f}%   total time {100 * _mean(rows, 'entry_total'):+5.2f}%   "
            f">2%: {100 * _mean(rows, 'entry_over2'):4.1f}%   (its picks alone lose {100 * _mean(rows, 'mean'):.2f}%)"
        )


def hybrid():
    """Where the network should decide: everywhere, beside the live table, or above a floor.

    A decision's ns is taken twice: back to back (`stream`) and waiting on the pick (`chain`),
    as `examples/nn_infer.rs` measures them. Every layout is costed as `entry` costs them.
    """
    pool, te = load_series(POOL), load_series(TEST)
    best = np.nanmin(te.test_t, 1)
    tabled, rows = te.extra["tabled"], np.arange(len(te))
    live_t = te.test_t[rows, te.cur] + np.where(tabled, 0.0, te.extra["decide"])

    def show(name, t):
        v = t / best - 1
        print(f"  {name:<58} mean {100 * v.mean():5.2f}%   total time {100 * (t.sum() / best.sum() - 1):+5.2f}%   >2%: {100 * np.mean(v > 0.02):4.1f}%   >10%: {100 * np.mean(v > 0.10):4.1f}%   worst {100 * v.max():4.0f}%")

    print(f"series: {len(te)} test workloads, {100 * np.mean(best < 1e3):.0f}% under 1 us and {100 * np.mean(best < 1e4):.0f}% under 10 us; the call over the fastest forced algorithm")
    show("the live dispatcher: its table, else its equations", live_t)
    for hidden, (stream, chain) in (([16], (15.9, 35.4)), ([32], (29.6, 50.9))):
        picks = [evaluate(*fit(pool, hidden, "soft", seed=s), te)[1] for s in range(3)]
        for what, c in (("stream", stream), ("chain", chain)):
            print(f" network {arch_name(hidden)}, {c:.0f} ns a decision ({what}), mean of 3 seeds:")
            layouts = {
                "the network everywhere": lambda t: t + c,
                "the network for the equations, the live table kept": lambda t: np.where(tabled, te.test_t[rows, te.cur], t + c),
                "the network past 20 decisions' time, the table's pick under": lambda t: np.where((best < 20 * c) & tabled, te.test_t[rows, te.cur], t + c),
            }
            for name, f in layouts.items():
                ts = [f(te.test_t[rows, p]) for p in picks]
                v = np.mean([t / best - 1 for t in ts], 0)
                tot = np.mean([t.sum() / best.sum() - 1 for t in ts])
                print(f"  {name:<58} mean {100 * v.mean():5.2f}%   total time {100 * tot:+5.2f}%   >2%: {100 * np.mean([np.mean(t / best - 1 > 0.02) for t in ts]):4.1f}%   >10%: {100 * np.mean([np.mean(t / best - 1 > 0.10) for t in ts]):4.1f}%")
    # What a floor would have to decide: the small calls' fastest algorithms.
    for c in (16.0, 35.0):
        small = best < 20 * c
        b = oracle_picks(te.test_t[small])
        print(f"  calls under {20 * c:.0f} ns: {small.sum()} workloads, the fastest " + ", ".join(f"{a} {100 * np.mean(b == i):.0f}%" for i, a in enumerate(te.algs)) + f"; always Horner there loses mean {100 * time_lost(np.zeros(small.sum(), int), te.test_t[small]).mean():.1f}%")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["help"]
    fns = {"baseline": baseline, "capacity": capacity, "others": others, "losses": losses, "data": data, "entry": entry, "hybrid": hybrid, "active": active, "extrapolate": extrapolate}
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd](*rest)
