"""Pictures of the exploration, into out/.

    uv run plots.py map mul [tag]        the decision landscape, and where each decider loses time
    uv run plots.py curves mul [tag]     time lost against shapes measured (needs `explore.py data`;
                                         `curves series` needs `series.py data`)
"""

from __future__ import annotations

import json
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import nnlib
from explore import arch_name, load
from nnlib import fit, oracle_picks, split, time_lost

COLORS = ["#4477aa", "#ee6677", "#228833"]


def _axes(ds):
    """The two inputs a map is drawn over, with their names."""
    if ds.name.startswith("mul"):
        l, s = ds.inputs[:, 0], ds.inputs[:, 1]
        return np.log2(s), np.log2(l / s), "log2 s (the shorter operand's limbs)", "log2 (l / s)"
    q, d = ds.inputs[:, 1], ds.inputs[:, 2]
    return np.log2(d), np.log2(q), "log2 d (the divisor's limbs)", "log2 q (the quotient's limbs)"


def decision_map(which, tag="p", hidden=(16, 16)):
    ds = load(which, tag)
    tr, te = split(ds)
    model, obj = fit(tr, list(hidden), "soft", seed=0)
    nn = obj.picks(model.forward(te.X), te.mask)
    panels = [("fastest measured", None), (f"network {arch_name(list(hidden))}: time lost", time_lost(nn, te.test_t))]
    if te.cur is not None:
        panels.append(("live dispatcher: time lost", time_lost(np.maximum(te.cur, 0), te.test_t)))
    else:
        panels.append(("public entry: time over the best", np.maximum(te.entry / np.nanmin(te.test_t, 1) - 1, 0)))
    x, y, xl, yl = _axes(te)
    best = oracle_picks(te.test_t)
    fig, axs = plt.subplots(1, len(panels), figsize=(6.2 * len(panels), 5.4), sharex=True, sharey=True)
    for ax, (title, lost) in zip(axs, panels):
        for k, a in enumerate(te.algs):
            m = best == k
            ax.scatter(x[m], y[m], s=5, color=COLORS[k], alpha=0.35 if lost is not None else 0.9, label=a, linewidths=0)
        if lost is not None:
            m = lost > 0.02
            sc = ax.scatter(x[m], y[m], s=20 + 400 * np.minimum(lost[m], 0.5), c=100 * np.minimum(lost[m], 0.3), cmap="inferno_r", vmin=0, vmax=30, edgecolors="k", linewidths=0.4)
            fig.colorbar(sc, ax=ax, label="time lost, % (past 2%)", fraction=0.046)
            title += f"\nmean {100 * lost.mean():.2f}%, {m.sum()} of {len(lost)} shapes past 2%, worst {100 * lost.max():.0f}%"
        ax.set_title(title, fontsize=10)
        ax.set_xlabel(xl)
    axs[0].set_ylabel(yl)
    axs[0].legend(markerscale=3, fontsize=8, loc="upper left")
    fig.suptitle(f"{ds.name}: {len(te)} held-out shapes (the dots' colour: the fastest algorithm)", fontsize=11)
    fig.tight_layout()
    nnlib.OUT.mkdir(exist_ok=True)
    path = nnlib.OUT / f"map_{which}_{tag}.png"
    fig.savefig(path, dpi=110)
    print(path)


def curves(which, tag="p"):
    stem = "series" if which == "series" else f"{which}_{tag}"
    res = json.loads((nnlib.OUT / f"data_{stem}.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(11, 4.4))
    for arch, by_n in res.items():
        n = [np.mean([r["n"] for r in rows]) for rows in by_n.values()]
        for ax, key in zip(axs, ("mean", "over2")):
            ax.plot(n, [100 * np.mean([r[key] for r in rows]) for rows in by_n.values()], marker="o", ms=3, label=arch)
    for ax, name in zip(axs, ("mean time lost, %", "shapes losing more than 2%, %")):
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel("shapes measured")
        ax.set_ylabel(name)
        ax.grid(alpha=0.3, which="both")
    axs[0].legend(title="network", fontsize=8)
    fig.suptitle(f"{stem}: held-out time lost against the shapes a tune measures (from scratch)")
    fig.tight_layout()
    path = nnlib.OUT / f"curves_{stem}.png"
    fig.savefig(path, dpi=110)
    print(path)


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:] or ["help"]
    fns = {"map": decision_map, "curves": curves}
    if cmd not in fns:
        sys.exit(__doc__)
    fns[cmd](*rest)
