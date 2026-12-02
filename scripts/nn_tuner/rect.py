"""Rect's block length as a classifier: a test (docs/nn_dispatch.md, "Rect's block length: the test").

    uv run rect.py FILE [FILE ...]          the baselines and the networks of each width, by mode
    uv run rect.py modes POOL ONE           whether the pool and one thread want the same length
    uv run rect.py curve FILE [FILE ...]    the standard network against the shapes it trains on
    uv run rect.py council POOL ONE OUT     the two files as a collection of rect's block length
                                            network (`cargo tune rect --net --timings OUT`)

Data: `cargo tune series --rect-lengths FILE --level thorough --shapes 100000` at 316339c, the
test's collector, which `rect --net --collect` replaced (set 0 the training pool, set 1 another
stretch of the family, unseen). A way is a rung of the ladder
(round(sqrt(2)^i), 1 to 1,024); the top rung a range allows runs at its term count, every term
in one block. Rect is timed at each rung near its best: two passes within 1.3 times the fastest
(a network trains on the first and is charged at the second), one reading past that, nothing
past the walk's end (charged here as the last rung read, a lower bound, and counted). The
equations' length (`Shape::rect_len`) is timed beside them; a pick's loss is over the fastest
of everything timed at the shape, the equations' length among them.

Several files: each is a mode (the pool, one thread), trained together, reported apart.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from explore import pool_map
from nnlib import MLP, Objective, train

LADDER = [1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024]
R = len(LADDER)
INPUTS = [
    "bbp", "engel", "hyper", "terms", "len", "zeros", "k", "shift", "x_bits", "x_limbs", "q_bits", "r_bits", "p_bits", "lq", "lr",
    "gq0", "gq1", "qs", "q1", "p_limbs", "q_limbs", "r_limbs", "signed", "len_octave", "p_octave", "threads",
]
WIDTHS = [[], [8], [16], [32], [64], [32, 32]]
SEEDS = 5
# A network's decision on the M1 (`examples/nn_infer.rs`, the series' 26 inputs, 3 outputs), ns;
# 20 outputs add 32 x 17 multiply-adds, a few ns.
NET_NS = 55.0


class Data:
    def __init__(self, paths):
        cols, rows = None, []
        for mode, p in enumerate(paths):
            with open(p) as f:
                head = f.readline().rstrip("\n").split("\t")
                assert cols is None or head == cols, "files of one layout"
                cols = head
                rows += [[mode] + line.rstrip("\n").split("\t") for line in f if line.strip()]
        cols = ["mode"] + cols
        at = {c: i for i, c in enumerate(cols)}
        num = lambda c: np.array([float(r[at[c]]) for r in rows])
        self.n = len(rows)
        self.mode = num("mode").astype(int)
        self.name = np.array([r[at["name"]] for r in rows])
        self.set = num("set").astype(int)
        self.frame, self.terms, self.xbits = num("frame"), num("nterms"), num("xbits")
        self.live, self.eq_m, self.rungs = num("live").astype(int), num("eq_m").astype(int), num("rungs").astype(int)
        self.decide = num("decide_ns")
        self.X = np.stack([num(c) for c in INPUTS], 1).astype(np.float32)
        a = np.stack([num(f"r{m}_a") for m in LADDER], 1)
        b = np.stack([num(f"r{m}_b") for m in LADDER], 1)
        self.allowed = np.arange(R)[None, :] < self.rungs[:, None]
        # An allowed rung past the walk's end: the last rung read, a lower bound.
        self.filled = self.allowed & ~np.isfinite(a)
        edge_a, edge_b = np.nanmax(np.where(self.allowed, a, np.nan), 1), np.nanmax(np.where(self.allowed, b, np.nan), 1)
        self.a = np.where(self.filled, edge_a[:, None], np.where(self.allowed, a, np.nan))
        self.b = np.where(self.filled, edge_b[:, None], np.where(self.allowed, b, np.nan))
        self.eq_a, self.eq_b = num("eq_a"), num("eq_b")
        self.best = np.minimum(np.nanmin(self.b, 1), self.eq_b)
        # The rung each m is on (the equations' length, rounded in log).
        m_eff = np.minimum(np.array(LADDER)[None, :], self.terms[:, None])
        self.eq_rung = np.argmin(np.where(self.allowed, np.abs(np.log(m_eff) - np.log(self.eq_m)[:, None]), np.inf), 1)

    def charge(self, picks, idx):
        """(each shape's loss, picks on a rung past the walk) for rung picks on rows `idx`."""
        got = self.b[idx, picks]
        return got / self.best[idx] - 1.0, int(self.filled[idx, picks].sum())


def summary(lost, got, best):
    return {
        "mean": float(np.mean(lost)),
        "weighted": float(got.sum() / best.sum() - 1.0),
        "p95": float(np.quantile(lost, 0.95)),
        "worst": float(np.max(lost)),
        "over5": float(np.mean(lost > 0.05)),
    }


def line(label, s, extra=""):
    return (
        f"  {label:<44} mean {100 * s['mean']:5.2f}%  by time {100 * s['weighted']:5.2f}%  p95 {100 * s['p95']:5.1f}%  "
        f"worst {100 * s['worst']:5.0f}%  >5%: {100 * s['over5']:4.1f}%{extra}"
    )


def of(d, idx, picks=None, eq=False):
    got = d.eq_b[idx] if eq else d.b[idx, picks]
    return summary(got / d.best[idx] - 1.0, got, d.best[idx])


def fit_net(d, idx, hidden, seed, steps=3000):
    t = d.a[idx]
    obj = Objective("soft", t, tau=0.05)
    best = None
    for r in range(2):
        model = MLP(d.X.shape[1], hidden, R, np.random.default_rng(1000 * seed + r))
        loss = train(model, d.X[idx], obj, steps=steps, seed=1000 * seed + r)
        if best is None or loss < best[0]:
            best = (loss, model)
    return best[1]


def net_picks(model, d, idx):
    z = model.forward(d.X[idx])
    return np.argmax(np.where(d.allowed[idx], z, -np.inf), 1)


def _job(paths, train_idx, hidden, seed):
    d = Data(paths)
    model = fit_net(d, train_idx, hidden, seed)
    return net_picks(model, d, np.arange(d.n))


def sqrt_rule(d, idx, k):
    """The rung nearest k sqrt(terms) (a swept scale, the proposal's option 4)."""
    m_eff = np.minimum(np.array(LADDER)[None, :], d.terms[idx, None])
    want = np.log(np.maximum(k * np.sqrt(d.terms[idx]), 1.0))
    return np.argmin(np.where(d.allowed[idx], np.abs(np.log(m_eff) - want[:, None]), np.inf), 1)


def report(paths):
    d = Data(paths)
    pool, unseen = np.flatnonzero(d.set == 0), np.flatnonzero(d.set == 1)
    # Every fourth shape of the pool held out: the same stretch of the family as the training.
    held = pool[np.arange(len(pool)) % 4 == 3]
    train_idx = pool[np.arange(len(pool)) % 4 != 3]
    modes = sorted(set(d.mode))
    print(f"{d.n} shapes: {len(train_idx)} to train, {len(held)} held out, {len(unseen)} unseen; modes {modes}")
    print(f"  the series' network picks rect on {100 * np.mean(d.live == 1):.0f}%; rungs a shape allows: median {np.median(d.rungs):.0f}")
    timed = np.isfinite(d.a) & ~d.filled
    print(f"  rungs timed a shape: mean {timed.sum(1).mean():.1f}; untimed rungs past the walk: {d.filled.sum()} of {d.allowed.sum()}")
    bi = np.nanargmin(d.b, 1)
    noise = np.log(d.a[np.arange(d.n), bi] / d.b[np.arange(d.n), bi])
    print(f"  one pass against the other at the fastest rung: rms {100 * np.sqrt(np.mean(noise**2)) / np.sqrt(2):.1f}% a pass")
    d_share = d.decide / d.best
    print(
        f"  the equations' decision (rect_len and one pricing more) against the call: median {100 * np.median(d_share):.1f}%, "
        f"mean {100 * d_share.mean():.1f}%, over 5% on {100 * np.mean(d_share > 0.05):.0f}%; median {np.median(d.decide):.0f} ns, worst {d.decide.max():.0f} ns"
    )
    n_share = NET_NS / d.best
    print(f"  a network's (about {NET_NS:.0f} ns): median {100 * np.median(n_share):.2f}%, over 5% on {100 * np.mean(n_share > 0.05):.1f}%")

    # Train every width and seed once, on the training rows of every mode together.
    jobs = [(paths, train_idx, h, s) for h in WIDTHS for s in range(SEEDS)]
    picks = pool_map(_job, jobs)
    by = {}
    for (_, _, h, s), p in zip(jobs, picks):
        by.setdefault(tuple(h), []).append(p)
    # The swept scale's k, on the training rows.
    ks = np.exp(np.linspace(np.log(0.05), np.log(4.0), 60))
    k_best = min(ks, key=lambda k: np.mean(d.charge(sqrt_rule(d, train_idx, k), train_idx)[0]))
    # Powers of two only (every other rung, and the top one a shape allows).
    even = (np.arange(R) % 2 == 0)[None, :] | (np.arange(R)[None, :] == d.rungs[:, None] - 1)

    def block(title, idx):
        if len(idx) == 0:
            return
        print(f"\n{title} ({len(idx)} shapes)")
        print(line("the fastest rung by the first pass", of(d, idx, np.nanargmin(d.a[idx], 1)), "   (noise and the ladder)"))
        p2 = np.nanargmin(np.where(even[idx] & d.allowed[idx], d.a[idx], np.nan), 1)
        print(line("  the same on a ladder of powers of two", of(d, idx, p2)))
        print(line("the equations' length (today)", of(d, idx, eq=True)))
        print(line("  the equations' length to the nearest rung", of(d, idx, d.eq_rung[idx])))
        print(line(f"a swept scale, k sqrt(terms), k = {k_best:.2f}", of(d, idx, sqrt_rule(d, idx, k_best))))
        for h, ps in by.items():
            name = "linear" if not h else "-".join(map(str, h))
            stats = [of(d, idx, p[idx]) for p in ps]
            past = sum(d.charge(p[idx], idx)[1] for p in ps) / len(ps)
            mean = {k: float(np.mean([s[k] for s in stats])) for k in stats[0]}
            spread = np.std([s["mean"] for s in stats])
            tag = "  (the standard)" if h == (32,) else ""
            print(line(f"network {name}, {len(ps)} seeds{tag}", mean, f"  seeds +-{100 * spread:.2f}  past the walk {past:.1f}"))

    for mode in modes:
        tag = f"mode {mode} ({Path(paths[mode]).stem})"
        block(f"Unseen, {tag}", unseen[d.mode[unseen] == mode])
        block(f"Unseen where the series picks rect, {tag}", unseen[(d.mode[unseen] == mode) & (d.live[unseen] == 1)])
        block(f"Held out of the pool, {tag}", held[d.mode[held] == mode])
    # Where the standard network loses against the equations, by frame.
    std = by[(32,)]
    print("\nBy frame, unseen and held out together (the standard network's mean over seeds against the equations):")
    idx = np.concatenate([unseen, held])
    for lo, hi in [(0, 64), (64, 256), (256, 1024), (1024, 4097)]:
        s = idx[(d.frame[idx] > lo) & (d.frame[idx] <= hi)]
        if len(s):
            net = np.mean([of(d, s, p[s])["mean"] for p in std])
            net_w = np.mean([of(d, s, p[s])["weighted"] for p in std])
            eq = of(d, s, eq=True)
            print(f"  frames ({lo:>4}, {hi:>4}]: {len(s):>5} shapes  equations {100 * eq['mean']:5.2f}% (by time {100 * eq['weighted']:5.2f}%)   network {100 * net:5.2f}% (by time {100 * net_w:5.2f}%)")


def modes(paths):
    """The same shapes timed on the pool and on one thread: each mode run at the other's best rung."""
    d = Data(paths)
    n = d.n // 2
    assert (d.name[:n] == d.name[n:]).all(), "the same shapes in both files"
    bp, bo = np.nanargmin(d.b[:n], 1), np.nanargmin(d.b[n:], 1)
    print(f"the same best rung on the pool and one thread: {100 * np.mean(bp == bo):.0f}%; within one rung {100 * np.mean(abs(bp - bo) <= 1):.0f}%")
    for lo, hi in [(0, 256), (256, 1024), (1024, 4097)]:
        k = np.flatnonzero((d.frame[:n] > lo) & (d.frame[:n] <= hi))
        x, y = of(d, n + k, bp[k]), of(d, k, bo[k])
        print(
            f"  frames ({lo:>4}, {hi:>4}]: the same rung {100 * np.mean(bp[k] == bo[k]):.0f}%; one thread at the pool's best "
            f"{100 * x['mean']:.2f}% (by time {100 * x['weighted']:.2f}%), the pool at one thread's {100 * y['mean']:.2f}% (by time {100 * y['weighted']:.2f}%)"
        )


def curve(paths, seeds=3):
    """The standard network trained on subsets of the training rows (every mode), on the unseen."""
    d = Data(paths)
    pool, unseen = np.flatnonzero(d.set == 0), np.flatnonzero(d.set == 1)
    train_idx = pool[np.arange(len(pool)) % 4 != 3]
    sizes = [m for m in (500, 1000, 2000, 4000) if m < len(train_idx)] + [len(train_idx)]
    jobs = [(paths, np.sort(np.random.default_rng(s).choice(train_idx, m, replace=False)), [32], s) for m in sizes for s in range(seeds)]
    picks = pool_map(_job, jobs)
    print("the standard network (32), unseen, against the shapes trained on:")
    for i in range(0, len(jobs), seeds):
        st = [of(d, unseen, p[unseen]) for p in picks[i : i + seeds]]
        print(f"  {len(jobs[i][1]):>5} shapes: mean {100 * np.mean([s['mean'] for s in st]):.2f}%  by time {100 * np.mean([s['weighted'] for s in st]):.2f}%")


def council(pool, one, out):
    """The test's two files as a collection of rect's block length network, in `council::collect`'s
    layout, for `cargo tune rect --net --timings OUT` (the default `rect_len.net` was trained on it).

    A line is a shape's name, the seconds its timing took (the pool's, and one thread's from 128
    limbs), then its run on the pool and its run on one thread (the pool's again under 128 limbs,
    as a collection takes them): the live pick, the entry (0: nothing of rect's is the entry's),
    then each rung's ns (the lesser pass), its first pass and its second. The live pick is the
    equations' length to the nearest rung. A rung read once has that reading for both passes; a
    rung the walk did not reach, the last it read that way (a lower bound, as the stack charges
    it); a rung the range doesn't allow, NaN."""
    rows = {}
    for mode, path in enumerate([pool, one]):
        with open(path) as f:
            head = f.readline().rstrip("\n").split("\t")
            # The first of a name: `threads` is the pool's size, then (last) the input.
            at = {}
            for i, c in enumerate(head):
                at.setdefault(c, i)
            for line in f:
                r = line.rstrip("\n").split("\t")
                rows.setdefault(r[at["name"]], [None, None])[mode] = (r, at)
    fmt = lambda v: "NaN" if not np.isfinite(v) else repr(float(v))
    threads = None
    lines = []
    for name, (p, o) in rows.items():
        assert p is not None and o is not None, f"{name}: in one file alone"

        def run(row):
            r, at = row
            n = int(r[at["rungs"]])
            a = np.array([float(r[at[f"r{m}_a"]]) for m in LADDER])
            b = np.array([float(r[at[f"r{m}_b"]]) for m in LADDER])
            read = [i for i in range(n) if np.isfinite(a[i])]
            lo, hi = read[0], read[-1]
            assert read == list(range(lo, hi + 1)), f"{name}: a walk reads its rungs in a row"
            for i in range(n):
                j = lo if i < lo else hi if i > hi else i
                a[i], b[i] = a[j], b[j]
            a[n:], b[n:] = np.nan, np.nan
            terms, eq_m = float(r[at["nterms"]]), float(r[at["eq_m"]])
            m = np.minimum(np.array(LADDER[:n], float), terms)
            live = int(np.argmin(np.abs(np.log(m) - np.log(eq_m))))
            ns = np.fmin(a, b)
            return [str(live), "0"] + [fmt(v) for v in np.concatenate([ns, a, b])], float(r[at["secs"]])

        (rp, sp), (ro, so) = run(p), run(o)
        wide = int(p[0][p[1]["nlen"]]) >= 128
        threads = threads or int(p[0][p[1]["threads"]])
        lines.append("\t".join([name, repr(sp + so if wide else sp)] + rp + (ro if wide else rp)))
    with open(out, "w") as f:
        f.write(f"# rect block length network timings, a pool of {threads}\n")
        f.write("\n".join(lines) + "\n")
    print(f"{len(lines)} shapes to {out}, a pool of {threads}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["council", pool, one, out]:
            council(pool, one, out)
        case ["modes", *paths]:
            modes(paths)
        case ["curve", *paths]:
            curve(paths)
        case paths:
            report(paths)
