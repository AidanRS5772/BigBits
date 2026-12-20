"""Shared pieces of the neural-network dispatch exploration.

A dataset is a set of shapes of one dispatcher (`examples/nn_collect.rs`, or the series tuner's
dump), each with the time of every algorithm that can take it, measured several times. A model
maps a shape's inputs to a pick. Everything is judged the way the tuner judges a decision: by
*time lost*, the pick's time over the fastest algorithm's, less one.

The network is a plain MLP in numpy with Adam, as small as the thing that would be ported to
Rust: no framework.
"""

from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent
DATA = HERE / "data"
OUT = HERE / "out"

# The collector's protocol (examples/nn_collect.rs), for costing a tune from its timings.
BATCH_NS = 250e3
ROUNDS = 3
SLOW_NS = 1e8
DEFAULT_JOBS = 4
LOSS_KINDS = {
    "ce (hard label)": ("ce", {}),
    "soft tau=0.02": ("soft", {"tau": 0.02}),
    "soft tau=0.05": ("soft", {"tau": 0.05}),
    "soft tau=0.15": ("soft", {"tau": 0.15}),
    "soft tau=0.5": ("soft", {"tau": 0.5}),
    "expected regret": ("regret", {}),
    "regression of ln t": ("reg", {}),
}


def read_tsv(path, *, skip_empty=True, first_col=False):
    """Read a headered TSV; returns `(header, rows, col_index, num)`."""
    with open(path) as f:
        header = f.readline().rstrip("\n").split("\t")
        rows = [line.rstrip("\n").split("\t") for line in f if not skip_empty or line.strip()]
    col = {}
    for i, name in enumerate(header):
        if not first_col or name not in col:
            col[name] = i
    return header, rows, col, lambda name: np.array([float(r[col[name]]) for r in rows], dtype=np.float64)


def read_tsvs(paths):
    """Read identically-headed TSVs, prepending a `mode` column per file."""
    cols, rows = None, []
    for mode, path in enumerate(paths):
        head, file_rows, _, _ = read_tsv(path)
        assert cols is None or head == cols, "files of one layout"
        cols = head
        rows.extend([mode] + r for r in file_rows)
    col = {c: i for i, c in enumerate(["mode"] + (cols or []))}
    return rows, col, lambda c: np.array([float(r[col[c]]) for r in rows], dtype=np.float64)


def standardize(X_tr, *others, eps=1e-6):
    """Standardize `X_tr` (zero mean, std >= `eps`) and apply the same scaling to `others`."""
    X_tr = np.asarray(X_tr, dtype=np.float64)
    mu, sd = X_tr.mean(0), np.maximum(X_tr.std(0), eps)
    scaled = tuple((np.asarray(X, dtype=np.float64) - mu) / sd for X in (X_tr, *others))
    return scaled[0] if not others else scaled


def arch_name(hidden):
    return "linear" if not hidden else "-".join(map(str, hidden))


def pool_map(fn, jobs, workers=DEFAULT_JOBS):
    if workers <= 1 or not jobs:
        return [fn(*j) for j in jobs]
    with ProcessPoolExecutor(workers) as ex:
        return list(ex.map(fn, *zip(*jobs)))


def run_grid(fn, grid, workers=DEFAULT_JOBS):
    """Run `{label: [job_args...]}` via `pool_map` and regroup results by label."""
    res = pool_map(fn, [j for jobs in grid.values() for j in jobs], workers=workers)
    out, at = {}, 0
    for label, jobs in grid.items():
        out[label], at = res[at : at + len(jobs)], at + len(jobs)
    return out


def save_json(name, obj):
    OUT.mkdir(exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))


def save_plot(fig, filename, dpi=110):
    """Tight-layout and save a matplotlib figure into `OUT/filename`."""
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    path = OUT / filename
    fig.savefig(path, dpi=dpi)
    print(path)
    return path


def mean_metric(rows, key):
    return float(np.mean([r[key] for r in rows]))


def fmt_rows(label, rows):
    return (
        f"  {label:<22} mean {100 * mean_metric(rows, 'mean'):5.2f}%  p95 {100 * mean_metric(rows, 'p95'):5.1f}%  p99 {100 * mean_metric(rows, 'p99'):5.1f}%  "
        f"worst {100 * mean_metric(rows, 'worst'):6.1f}%  >2%: {100 * mean_metric(rows, 'over2'):4.1f}%  weighted {100 * mean_metric(rows, 'weighted'):5.2f}%  (train {100 * mean_metric(rows, 'train'):.2f}%)"
    )


def runner_up_line(t, suffix=""):
    """How often the runner-up is within 2%, 5%, and 10% of the fastest algorithm."""
    ordered = np.sort(np.where(np.isfinite(t), t, np.inf), 1)
    gap = ordered[:, 1] / ordered[:, 0] - 1.0
    p2, p5, p10 = (100.0 * np.mean(gap < g) for g in (0.02, 0.05, 0.10))
    return f"  runner-up within 2% of the best: {p2:.1f}%{suffix}; within 5%: {p5:.1f}%; within 10%: {p10:.1f}%"


def plog2(x):
    """Piecewise-linear log2: the exponent plus (mantissa - 1), at most 0.086 from log2.

    What a dispatcher computes from `leading_zeros` and a shift, with no call into libm. The
    networks are trained on it, so its distortion is part of what they learn.
    """
    m, e = np.frexp(np.asarray(x, dtype=np.float64))  # x = m 2^e, m in [0.5, 1)
    return (e - 1) + (2.0 * m - 1.0)


@dataclass
class Dataset:
    name: str
    inputs: np.ndarray  # (N, d) the dispatcher's raw inputs
    input_names: list[str]
    algs: list[str]
    train_t: np.ndarray  # (N, K) ns in the first rep: what one tune sees. nan: can't take the shape
    test_t: np.ndarray  # (N, K) ns over the later reps: what a pick is charged
    entry: np.ndarray  # (N,) the public entry's ns over the later reps (nan: not timed)
    cur: np.ndarray | None  # (N,) the live dispatcher's pick, where known
    cost: np.ndarray  # (N,) seconds one tune spends on the shape (estimated, one rep)
    X: np.ndarray = field(default=None)  # (N, f) features
    extra: dict = field(default_factory=dict)  # other columns a shape, by name

    def __len__(self):
        return len(self.inputs)

    @property
    def mask(self):
        return np.isfinite(self.train_t)

    def subset(self, idx):
        return Dataset(
            self.name,
            self.inputs[idx],
            self.input_names,
            self.algs,
            self.train_t[idx],
            self.test_t[idx],
            self.entry[idx],
            None if self.cur is None else self.cur[idx],
            self.cost[idx],
            self.X[idx],
            {k: v[idx] for k, v in self.extra.items()},
        )


def probe_cost_s(t_ns):
    """Seconds the collector spends on one probe of `t_ns` a call, in one rep."""
    t = np.asarray(t_ns, dtype=np.float64)
    fast = 0.35 * BATCH_NS + ROUNDS * BATCH_NS  # calibration, then a batch a round
    mid = t * (1 + np.where(t >= 5e6, 2, ROUNDS))  # a call longer than a batch
    c = np.where(t >= SLOW_NS, t, np.where(t >= BATCH_NS, mid, t + fast))
    return np.where(np.isfinite(t), c, 0.0) * 1e-9


def _reps(table, names, alg):
    cols = [i for i, n in enumerate(names) if n.rsplit("_r", 1)[0] == alg and "_r" in n]
    return table[:, cols]


def _split_reps(reps):
    """(first rep, mean of the later reps, falling back to the first where they are missing)."""
    first = reps[:, 0]
    later = reps[:, 1:]
    with np.errstate(invalid="ignore"):
        n = np.isfinite(later).sum(1)
        mean = np.where(n > 0, np.nansum(later, 1) / np.maximum(n, 1), first)
    return first, mean


def load_collected(path, n_inputs, algs, features, name=None):
    """A file of `nn_collect`: `n_inputs` input columns, an optional `cur`, then reps, then cost."""
    path = Path(path)
    with open(path) as f:
        names = f.readline().rstrip("\n").split("\t")
    table = np.genfromtxt(path, delimiter="\t", skip_header=1)
    inputs = table[:, :n_inputs]
    cur = table[:, names.index("cur")].astype(int) if "cur" in names else None
    first, later = zip(*(_split_reps(_reps(table, names, a)) for a in algs))
    train_t, test_t = np.stack(first, 1), np.stack(later, 1)
    entry = _split_reps(_reps(table, names, "entry"))[1]
    cost = probe_cost_s(train_t).sum(1)
    return Dataset(name or path.stem, inputs, names[:n_inputs], list(algs), train_t, test_t, entry, cur, cost, features(inputs))


def octave(x):
    """Where a size sits in its power of two, in [0, 1): the mantissa a dispatcher has already
    shifted out for `plog2`. Lets a network see steps that fall at fixed places of every octave
    (a transform's sizes) without being told what steps there."""
    m, _ = np.frexp(np.asarray(x, dtype=np.float64))
    return 2.0 * m - 1.0


def mul_features(inputs):
    """NN_FEATS picks what a product's network sees beside the two logarithms: nothing (the
    default), `out` the output length's place in its octave, `all` each size's and the output's."""
    l, s = inputs[:, 0], inputs[:, 1]
    cols = [plog2(s), plog2(l) - plog2(s)]
    kind = os.environ.get("NN_FEATS", "")
    if kind in ("out", "all"):
        cols.append(octave(l + s))
    if kind == "all":
        cols += [octave(l), octave(s)]
    return np.stack(cols, 1)


def div_features(inputs):
    """NN_FEATS as for a product: `out` adds the numerator length's place in its octave, `all`
    the quotient's and the divisor's too."""
    rem, q, d = inputs[:, 0], inputs[:, 1], inputs[:, 2]
    cols = [plog2(q), plog2(d), rem]
    kind = os.environ.get("NN_FEATS", "")
    if kind in ("out", "all"):
        cols.append(octave(q + d - 1))
    if kind == "all":
        cols += [octave(q), octave(d)]
    return np.stack(cols, 1)


def load_mul(tag="p"):
    return load_collected(DATA / f"mul_{tag}.tsv", 2, ["school", "kara", "transform"], mul_features, f"mul/{tag}")


def load_div(tag="p"):
    return load_collected(DATA / f"div_{tag}.tsv", 3, ["knuth", "bz", "nr"], div_features, f"div/{tag}")


def load_dataset(which, tag="p"):
    return load_mul(tag) if which == "mul" else load_div(tag)


SERIES_ALGS = ["horner", "rect", "bin_split"]
SERIES_DIALS = ["family", "terms", "len", "zeros", "k", "shift", "x_bits", "x_limbs", "q_bits", "r_bits", "lq", "lr", "p_limbs"]
# A forced algorithm the tuner did not time because it was hopeless (50 times the best, or 0.1 s)
# is charged this many times the best: a pick the network must learn to avoid, not one it is spared.
HOPELESS = 50.0


def series_features(inputs):
    """The 13 dials: the family as three flags, the two logarithms as they are, the rest as plog2(v + 1)."""
    d = dict(zip(SERIES_DIALS, inputs.T))
    cols = [(d["family"] == f).astype(float) for f in (0, 1, 2)]
    cols += [plog2(d[n] + 1.0) for n in ("terms", "len", "zeros", "k", "shift", "x_bits", "x_limbs", "q_bits", "r_bits", "p_limbs")]
    cols += [d["lq"], d["lr"]]
    return np.stack(cols, 1)


def _series_file(path):
    names, rows, _, _ = read_tsv(path, skip_empty=False)
    table = np.array([[float(v) for v in r[1:]] for r in rows])
    return [r[0] for r in rows], {n: table[:, j] for j, n in enumerate(names[1:])}


def _series_times(c):
    """(N, 3) ns of the three algorithms: nan where one can't sum the range, the penalty where hopeless."""
    t = np.stack([c[a] for a in SERIES_ALGS], 1)
    can = np.stack([(c["can"].astype(int) >> i) & 1 == 1 for i in range(3)], 1)
    best = np.min(np.where(np.isfinite(t), t, np.inf), 1, keepdims=True)
    t = np.where(np.isfinite(t), t, HOPELESS * best)
    return np.where(can, t, np.nan)


def load_series(sets=(0, 1, 2, 3, 4)):
    """The series tuner's workload dumps (`cargo tune series`, verbose): set k measured twice.

    The `a` measurement is what a tune sees, the `b` what a pick is charged. `cur` is the live
    dispatcher's pick (its table where the table names one, else its equations) and `entry` the
    public entry's own time, decision included.
    """
    parts = []
    for k in sets:
        names, a = _series_file(DATA / f"series_{k}a.tsv")
        bpath = DATA / f"series_{k}b.tsv"
        b = _series_file(bpath)[1] if bpath.exists() else a
        inputs = np.stack([a[n] for n in SERIES_DIALS], 1)
        train_t, test_t = _series_times(a), _series_times(b)
        cur = np.where(a["table"] >= 0, a["table"], a["equations"]).astype(int)
        extra = {
            "set": np.full(len(inputs), k),
            "decide": b["decide"],  # the equations' decision at explicit knobs, ns
            "tabled": a["table"] >= 0,  # the small-series table names the algorithm
            "eq_pick": a["equations"].astype(int),
            "name": np.array(names),
        }
        parts.append(Dataset(f"series/{k}", inputs, SERIES_DIALS, SERIES_ALGS, train_t, test_t, b["auto"], cur, probe_cost_s(train_t).sum(1), series_features(inputs), extra))
    if len(parts) == 1:
        return parts[0]
    cat = lambda f: np.concatenate([f(p) for p in parts])
    return Dataset(
        "series/" + "".join(map(str, sets)),
        cat(lambda p: p.inputs),
        SERIES_DIALS,
        SERIES_ALGS,
        cat(lambda p: p.train_t),
        cat(lambda p: p.test_t),
        cat(lambda p: p.entry),
        cat(lambda p: p.cur),
        cat(lambda p: p.cost),
        cat(lambda p: p.X),
        {k: cat(lambda p, k=k: p.extra[k]) for k in parts[0].extra},
    )


# ---------------------------------------------------------------------------------------------
# Time lost


def time_lost(picks, t):
    """Each shape's time lost by its pick: t[pick] / min t - 1. A pick that can't run: inf."""
    best = np.nanmin(t, 1)
    got = t[np.arange(len(t)), picks]
    return np.where(np.isfinite(got), got / best - 1.0, np.inf)


def summary(lost, t=None, picks=None):
    """The numbers a decision is judged by. `weighted`: total time over the total of the best."""
    lost = np.asarray(lost)
    out = {
        "mean": float(np.mean(lost)),
        "p95": float(np.quantile(lost, 0.95)),
        "p99": float(np.quantile(lost, 0.99)),
        "worst": float(np.max(lost)),
        "over2": float(np.mean(lost > 0.02)),
        "over10": float(np.mean(lost > 0.10)),
    }
    if t is not None and picks is not None:
        got = t[np.arange(len(t)), picks]
        out["weighted"] = float(got.sum() / np.nanmin(t, 1).sum() - 1.0)
    return out


def fmt(s):
    w = f" weighted {100 * s['weighted']:5.2f}%" if "weighted" in s else ""
    return (
        f"mean {100 * s['mean']:5.2f}%  p95 {100 * s['p95']:5.1f}%  p99 {100 * s['p99']:5.1f}%  "
        f"worst {100 * s['worst']:6.1f}%  >2%: {100 * s['over2']:4.1f}%  >10%: {100 * s['over10']:4.1f}%{w}"
    )


def oracle_picks(t):
    """The fastest algorithm by `t`: with the training times, a measurement at the shape itself."""
    return np.nanargmin(t, 1)


# ---------------------------------------------------------------------------------------------
# The network


class MLP:
    """n_in -> hidden... -> n_out, ReLU (or tanh) between, float32."""

    def __init__(self, n_in, hidden, n_out, rng, act="relu"):
        sizes = [n_in, *hidden, n_out]
        self.W = [(rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32) for a, b in zip(sizes, sizes[1:])]
        self.b = [np.zeros(b, np.float32) for b in sizes[1:]]
        self.act = act
        # Features are standardized inside the model: a Rust port folds this into the first layer.
        self.mu = np.zeros(n_in, np.float32)
        self.sd = np.ones(n_in, np.float32)

    def copy(self):
        m = MLP.__new__(MLP)
        m.W, m.b = [w.copy() for w in self.W], [b.copy() for b in self.b]
        m.act, m.mu, m.sd = self.act, self.mu.copy(), self.sd.copy()
        return m

    @property
    def n_params(self):
        return sum(w.size + b.size for w, b in zip(self.W, self.b))

    @property
    def mul_adds(self):
        return sum(w.size for w in self.W)

    def fit_scaler(self, X):
        self.mu = X.mean(0).astype(np.float32)
        self.sd = np.maximum(X.std(0), 1e-6).astype(np.float32)

    def forward(self, X, keep=False):
        h = (np.asarray(X, np.float32) - self.mu) / self.sd
        acts = [h]
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            h = h @ W + b
            if i < len(self.W) - 1:
                h = np.maximum(h, 0.0) if self.act == "relu" else np.tanh(h)
            acts.append(h)
        return (h, acts) if keep else h

    def backward(self, acts, dz):
        gW, gb = [None] * len(self.W), [None] * len(self.W)
        for i in reversed(range(len(self.W))):
            gW[i] = acts[i].T @ dz
            gb[i] = dz.sum(0)
            if i > 0:
                dh = dz @ self.W[i].T
                dz = dh * (acts[i] > 0) if self.act == "relu" else dh * (1.0 - acts[i] ** 2)
        return gW, gb


def masked_softmax(z, mask):
    z = np.where(mask, z, -1e9)
    z = z - z.max(1, keepdims=True)
    p = np.exp(z) * mask
    return p / p.sum(1, keepdims=True)


class Objective:
    """What a network is trained toward, from the times one tune measured.

    ce      the fastest algorithm's label, cross-entropy
    soft    soft labels q_k ~ exp(-ln(t_k / t_best) / tau): a 5% loss at tau = 0.05 counts e times
            less than the best. Its optimal logits are -ln(t_k) / tau up to a constant a shape.
    regret  the expected time lost under the network's probabilities, each loss capped at `cap`
    reg     regression of every algorithm's ln t (standardized); the pick is the least prediction.
            The runtime-fit approach with a network for an equation.
    """

    def __init__(self, kind, t, tau=0.05, cap=1.0):
        self.kind = kind
        self.mask = np.isfinite(t)
        lt = np.log(np.where(self.mask, t, np.inf))
        rel = lt - lt.min(1, keepdims=True)  # ln(t / best), inf where the algorithm can't run
        n, k = t.shape
        if kind == "ce":
            self.q = np.zeros((n, k), np.float32)
            self.q[np.arange(n), np.argmin(rel, 1)] = 1.0
        elif kind == "soft":
            q = np.exp(-rel / tau)
            self.q = (q / q.sum(1, keepdims=True)).astype(np.float32)
        elif kind == "regret":
            self.r = np.where(self.mask, np.minimum(np.expm1(np.minimum(rel, 50.0)), cap), 0.0).astype(np.float32)
        elif kind == "reg":
            v = lt[self.mask]
            self.mu, self.sd = float(v.mean()), float(v.std())
            self.y = np.where(self.mask, (lt - self.mu) / self.sd, 0.0).astype(np.float32)
        else:
            raise ValueError(kind)

    def loss_grad(self, z, idx):
        m = self.mask[idx]
        n = len(z)
        if self.kind == "reg":
            d = (z - self.y[idx]) * m
            return float((d**2).sum() / m.sum()), (2.0 * d / m.sum()).astype(np.float32)
        p = masked_softmax(z, m)
        if self.kind == "regret":
            r = self.r[idx]
            e = (p * r).sum(1, keepdims=True)
            return float(e.mean()), (p * (r - e) / n).astype(np.float32)
        q = self.q[idx]
        loss = -(q * np.log(np.maximum(p, 1e-30))).sum(1).mean()
        return float(loss), ((p - q) / n).astype(np.float32)

    def picks(self, z, mask):
        if self.kind == "reg":
            return np.argmin(np.where(mask, z, np.inf), 1)
        return np.argmax(np.where(mask, z, -np.inf), 1)


def train(model, X, obj, steps=3000, lr=1e-2, lr_end=2e-4, wd=1e-5, batch=4096, seed=0, fit_scaler=True, anchor=0.0):
    """Adam with a cosine step size and decoupled weight decay. Returns the last losses' mean.

    `anchor`: a pull of every weight toward where it started, in place of the decay toward zero
    (fine-tuning: the seed is the prior, and a few shapes should move it only a little).
    """
    rng = np.random.default_rng(seed)
    X = np.asarray(X, np.float32)
    if fit_scaler:
        model.fit_scaler(X)
    params = model.W + model.b
    start = [p.copy() for p in params] if anchor else None
    m1 = [np.zeros_like(p) for p in params]
    m2 = [np.zeros_like(p) for p in params]
    n, nW = len(X), len(model.W)
    tail = []
    for step in range(1, steps + 1):
        idx = np.arange(n) if n <= batch else rng.choice(n, batch, replace=False)
        z, acts = model.forward(X[idx], keep=True)
        loss, dz = obj.loss_grad(z, idx)
        gW, gb = model.backward(acts, dz)
        rate = lr_end + 0.5 * (lr - lr_end) * (1 + np.cos(np.pi * step / steps))
        for j, (p, g) in enumerate(zip(params, gW + gb)):
            m1[j] = 0.9 * m1[j] + 0.1 * g
            m2[j] = 0.999 * m2[j] + 0.001 * g * g
            p -= rate * (m1[j] / (1 - 0.9**step)) / (np.sqrt(m2[j] / (1 - 0.999**step)) + 1e-8)
            if start is not None:
                p -= rate * anchor * (p - start[j])
            elif j < nW:
                p -= rate * wd * p
        if step > steps - 20:
            tail.append(loss)
    return float(np.mean(tail))


def fit_arrays(X, train_t, hidden, kind="soft", seed=0, restarts=2, init=None, **kw):
    """A network of `hidden` trained on feature matrix `X` and first-rep times `train_t`."""
    tau, cap = kw.pop("tau", 0.05), kw.pop("cap", 1.0)
    obj = Objective(kind, train_t, tau=tau, cap=cap)
    best = None
    train_kw = {k: v for k, v in kw.items() if k != "act"}
    for r in range(1 if init is not None else restarts):
        rng = np.random.default_rng(1000 * seed + r)
        model = init.copy() if init is not None else MLP(X.shape[1], hidden, train_t.shape[1], rng, act=kw.get("act", "relu"))
        loss = train(model, X, obj, seed=1000 * seed + r, fit_scaler=init is None, **train_kw)
        if best is None or loss < best[0]:
            best = (loss, model)
    return best[1], obj


def fit(ds, hidden, kind="soft", seed=0, restarts=2, init=None, **kw):
    """A network of `hidden` trained on `ds`'s first-rep times; the restart with the least loss.

    `init`: a model to start from (fine-tuning), its scaler kept.
    """
    return fit_arrays(ds.X, ds.train_t, hidden, kind=kind, seed=seed, restarts=restarts, init=init, **kw)


def evaluate(model, obj, ds):
    """Time lost by the model's picks on `ds`, charged at its later reps."""
    picks = obj.picks(model.forward(ds.X), ds.mask)
    return summary(time_lost(picks, ds.test_t), ds.test_t, picks), picks


def split(ds, test_every=4):
    """(train pool, test set): every `test_every`-th shape of the sequence is held out."""
    i = np.arange(len(ds))
    return ds.subset(i % test_every != test_every - 1), ds.subset(i % test_every == test_every - 1)


def eval_sklearn(tr, te, models=None, *, forest=False):
    """Train standard (or supplied) sklearn classifiers on `tr`'s fastest labels and report losses."""
    if models is None:
        from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
        from sklearn.neighbors import KNeighborsClassifier
        from sklearn.tree import DecisionTreeClassifier

        models = {
            "nearest measured shape": KNeighborsClassifier(1),
            "5 nearest shapes": KNeighborsClassifier(5),
            "tree, 16 leaves": DecisionTreeClassifier(max_leaf_nodes=16, random_state=0),
            "tree, 64 leaves": DecisionTreeClassifier(max_leaf_nodes=64, random_state=0),
            "tree, unbounded": DecisionTreeClassifier(random_state=0),
        }
        if forest:
            models["random forest"] = RandomForestClassifier(200, random_state=0)
        models["boosted trees"] = HistGradientBoostingClassifier(random_state=0)
    y, (X_tr, X_te), k = oracle_picks(tr.train_t), standardize(tr.X, te.X), tr.train_t.shape[1]
    print("  other learners, trained on the fastest algorithm's label:")
    for name, m in models.items():
        m.fit(X_tr, y)
        proba = np.zeros((len(te), k))
        proba[:, m.classes_] = m.predict_proba(X_te)
        picks = np.argmax(np.where(te.mask, proba, -1.0), 1)
        print(f"    {name:<24} {fmt(summary(time_lost(picks, te.test_t), te.test_t, picks))}")


def active_loop(pool, te, hidden, seed, start, step, total):
    """Active selection: start from `start` random points, add `step` at a time until `total`."""
    rng = np.random.default_rng(seed)
    have, rows = list(rng.choice(len(pool), start, replace=False)), {}
    while True:
        tr = pool.subset(np.array(have))
        model, obj = fit(tr, hidden, "soft", seed=seed)
        s, _ = evaluate(model, obj, te)
        s.update(n=len(have), cost=float(tr.cost.sum()), train=0.0)
        rows[len(have)] = s
        if len(have) >= total:
            return rows
        rest = np.setdiff1d(np.arange(len(pool)), have)
        p = np.sort(masked_softmax(model.forward(pool.X[rest]), pool.mask[rest]), 1)
        take = min(step, total - len(have))
        by_margin = rest[np.argsort(p[:, -1] - p[:, -2])[: take - take // 2]]
        have += list(by_margin) + list(rng.choice(np.setdiff1d(rest, by_margin), take // 2, replace=False))


def extrapolate_cut(ds, col, cut, hidden, seed):
    """Trained under `cut` in input `col`, tested at and past it: (as it is, inputs held at cut)."""
    inside = ds.inputs[:, col] < cut
    tr, te = ds.subset(inside), ds.subset(~inside)
    model, obj = fit(tr, hidden, "soft", seed=seed)
    raw = obj.picks(model.forward(te.X), te.mask)
    held = obj.picks(model.forward(np.clip(te.X, tr.X.min(0), tr.X.max(0))), te.mask)
    return [summary(time_lost(p, te.test_t), te.test_t, p) for p in (raw, held)], len(tr), len(te)


def report_extrapolate(ds, col, col_name, cuts, hidden, label, unit="shapes", seeds=3):
    """Evaluate and print extrapolation loss across `cuts` for `ds`."""
    for cut in cuts:
        res = [extrapolate_cut(ds, col, cut, hidden, seed) for seed in range(seeds)]
        _, n_tr, n_te = res[0]
        mean = lambda i, k: float(np.mean([r[0][i][k] for r in res]))
        print(f"{label}: trained on {col_name} < {cut} ({n_tr} {unit}), tested on {col_name} >= {cut} ({n_te} {unit}), network {arch_name(hidden)}, mean of {seeds} seeds")
        for i, mode in enumerate(("as it is", "inputs held at the trained range")):
            print(f"    {mode:<34} mean {100 * mean(i, 'mean'):6.2f}%  p99 {100 * mean(i, 'p99'):6.1f}%  worst {100 * mean(i, 'worst'):7.1f}%  >2%: {100 * mean(i, 'over2'):4.1f}%")
