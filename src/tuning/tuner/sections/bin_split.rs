//! Section `bin_split`: the leaf cutoffs and the parallel gates. Each acts at every level of a
//! tree, so each is a parameter sweep over workloads: trees built through `bin_split_tree_at`
//! with explicit cutoffs, and whole exp_dyn and ln_dyn_at calls (the gates through those alone).
//! The dynamic set is swept twice, as its knobs are coupled. Static trees at N = 1100 only.

use crate::tuning::resolve::Value;
use crate::tuning::tuner::check_items::EXP_FRACTION;
use crate::tuning::tuner::measure::{pad, rest, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{
    int, ints, keep, param_sweep, param_sweep_lowest, restore_stability, stability_snapshot,
    with_knob,
};
use crate::utils::consts::consts::Ln2S;
use crate::utils::series::{
    bin_split_tree_at, DynHyperCtx, DynNodeBBP, DynNodeEngel, DynNodeHyper, Node, Shift,
    SplitCutoffs, StaticHyperCtx, StaticNodeBBP, StaticNodeEngel, StaticNodeHyper,
};
use crate::utils::trans::{exp_dyn, ln_dyn_at, ATanh, Exp};
use std::hint::black_box;

const N: usize = 1100;

// The fewest terms n with n * bits_per_term + (fact ? log2 n! : 0) >= 64 * limbs.
fn terms(limbs: usize, bits_per_term: f64, fact: bool) -> u64 {
    let (want, mut got, mut n) = (64.0 * limbs as f64, 0.0, 0u64);
    while got < want {
        n += 1;
        got += bits_per_term + if fact { (n as f64).log2() } else { 0.0 };
    }
    n.max(2)
}

// A tree of `Nd` over [a, a + t) under `cut`.
fn tree<Nd>(
    ctx: Nd::Ctx,
    a: u64,
    t: u64,
    cut: impl Fn() -> SplitCutoffs + 'static,
) -> Probe<'static>
where
    Nd: Node + Send + 'static,
    Nd::Ctx: Sync + 'static,
{
    Probe::new("tree", move || {
        black_box(bin_split_tree_at::<Nd>(&ctx, a, a + t, true, cut()));
    })
}

// An x of `limbs` limbs with its top bit set.
fn x_of(limbs: usize) -> Vec<u64> {
    let mut x: Vec<u64> = (0..limbs as u64)
        .map(|i| 0x9e37_79b9_7f4a_7c15u64.wrapping_mul(i + 1) | 1)
        .collect();
    x[limbs - 1] |= 1 << 63;
    x
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let saved = crate::tuning::snapshot();
    let mut out: Vec<Tuned> = Vec::new();
    // Each swept value is live for the sweeps after it (`keep`). Every default is among the
    // candidates, so the tie band can keep it.
    let leaves = ints(&[32, 48, 64, 96, 128, 192, 256]);
    let wide_leaves = ints(&[64, 128, 192, 256, 512]);

    // The dynamic knobs are coupled (with the split gate low, large leaves win only by avoiding
    // splits that cost more than they save), so the set is swept up to twice, each sweep under the
    // values of the ones before it, resting on the reference probe between sweeps to avoid thermal
    // drift across back-to-back parallel runs.
    type Ln2 = Ln2S<6, 1>;
    let floors = ints(&[4, 8, 16, 32, 64]);
    let first = super::batch::reference();
    let wait_cap: f64 = if matches!(level, Level::Thorough) {
        180.0
    } else {
        45.0
    };
    let mut waited = 0.0_f64;
    let mut rested = |what: &str| {
        let budget = 60.0_f64.min((wait_cap - waited).max(0.0));
        if budget < 1.0 {
            return;
        }
        let (w, now) = rest(&super::batch::reference, first, budget);
        waited += w;
        if w >= 1.0 {
            eprintln!(
                "  rested {w:.0} s before {what}: the reference {:.1}% over its first",
                100.0 * (now - 1.0)
            );
        }
    };
    let dyn_paths = [
        "bin_split.dyn_bbp_leaf_limbs",
        "bin_split.dyn_engel_leaf_limbs",
        "bin_split.dyn_hyper_leaf_limbs",
        "bin_split.dyn_hyper_leaf_terms",
        "bin_split.dyn_par",
        "bin_split.dyn_par_work",
    ];
    let stab_before = stability_snapshot();
    for round in 0..2 {
        if round > 0 {
            // Round 2 overwrites every dynamic knob, so discard round 1's stability tallies.
            restore_stability(stab_before);
            rested("bin_split round 2");
        }
        let before_round: Vec<_> = dyn_paths.iter().map(|p| crate::tuning::get(p)).collect();
        // The callers: whole exp_dyn (0-2) and ln_dyn_at (3-5) calls on the tune's pool. A tree's best
        // cutoff depends on the series, and the trees below are exp's and ln 2's: swept on those alone
        // the Hyper leaf read 192 limbs where ln's atanh chunks want about 48.
        let caller = |w: usize, pass: usize| -> Probe<'static> {
            let n = [256usize, 1024, 4096, 256, 512, 1024][w];
            let (x, mut o) = (pad(n, n as u64 * 7 + 1, pass), pad(n, 3, pass));
            // ln's series as ln_dyn runs it: under the live square-root scale.
            let a = crate::tuning::k::ln::dyn_sqrt_a();
            if w < 3 {
                Probe::new("exp_dyn", move || {
                    black_box(exp_dyn(black_box(&x), EXP_FRACTION, &mut o).expect("X < 1"));
                })
            } else {
                Probe::new("ln_dyn_at", move || {
                    black_box(ln_dyn_at(black_box(&x), 1 - n as i64, &mut o, a).expect("X > 0"));
                })
            }
        };
        // A leaf knob's sweep: its trees, then the callers that build such trees.
        let through = |path: &'static str,
                       trees: usize,
                       callers: &[usize],
                       cands: &[Value],
                       tree_at: &dyn Fn(usize, u64) -> Probe<'static>|
         -> Tuned {
            let loads: Vec<usize> = (0..trees + callers.len()).collect();
            param_sweep(level, path, &loads, cands, &|w, c, pass| {
                if w < trees {
                    tree_at(w, int(c))
                } else {
                    with_knob(path, c, caller(callers[w - trees], pass))
                }
            })
        };

        // Dynamic BBP: ln 2's first series (6 bits a term) at 256-4096 limbs, atanh's at 64 bits a
        // term at 1024 limbs, and ln's calls.
        let bbp = |w: usize, cut: Box<dyn Fn() -> SplitCutoffs>| -> Probe<'static> {
            match w {
                0..=2 => tree::<DynNodeBBP<Ln2>>(
                    Shift(6),
                    0,
                    terms([256, 1024, 4096][w], 6.0, false),
                    cut,
                ),
                _ => tree::<DynNodeBBP<ATanh>>(Shift(64), 1, terms(1024, 64.0, false), cut),
            }
        };
        keep(
            "bin_split",
            &mut out,
            through(
                "bin_split.dyn_bbp_leaf_limbs",
                4,
                &[3, 4, 5],
                &leaves,
                &|w, c| {
                    bbp(
                        w,
                        Box::new(move || SplitCutoffs {
                            leaf_limbs: c,
                            ..SplitCutoffs::of::<DynNodeBBP<Ln2>>()
                        }),
                    )
                },
            ),
        );

        // Dynamic Engel: 1/n! at shifts 1, 8 and 64, at 256 and 1024 limbs, and exp's calls.
        rested("bin_split.dyn_engel_leaf_limbs");
        let es: Vec<(u64, usize)> = vec![(1, 1024), (8, 1024), (64, 256)];
        keep(
            "bin_split",
            &mut out,
            through(
                "bin_split.dyn_engel_leaf_limbs",
                es.len(),
                &[0, 1, 2],
                &leaves,
                &|w, c| {
                    let (k, limbs) = es[w];
                    tree::<DynNodeEngel<Exp>>(
                        Shift(k),
                        1,
                        terms(limbs, k as f64, true),
                        move || SplitCutoffs {
                            leaf_limbs: c,
                            ..SplitCutoffs::of::<DynNodeEngel<Exp>>()
                        },
                    )
                },
            ),
        );

        // Dynamic Hyper: exp's chunk series with an x of 1, 4 and 16 limbs at shift 2 bits(x). Leaf
        // limbs first, then the term floor under it. Every caller's chunks are Hyper series.
        rested("bin_split.dyn_hyper_leaf_limbs");
        let hyper_shapes: Vec<(usize, usize)> = vec![(1, 1024), (4, 1024), (16, 256)];
        let hyper = |(xl, limbs): (usize, usize), cut: Box<dyn Fn() -> SplitCutoffs>| {
            let bits = 64 * xl as u64;
            tree::<DynNodeHyper<Exp>>(
                DynHyperCtx::new(&x_of(xl), 2 * bits),
                1,
                terms(limbs, bits as f64, true),
                cut,
            )
        };
        let hs = &hyper_shapes;
        keep(
            "bin_split",
            &mut out,
            through(
                "bin_split.dyn_hyper_leaf_limbs",
                hs.len(),
                &[0, 1, 2, 3, 4, 5],
                &leaves,
                &|w, c| {
                    hyper(
                        hs[w],
                        Box::new(move || SplitCutoffs {
                            leaf_limbs: c,
                            ..SplitCutoffs::of::<DynNodeHyper<Exp>>()
                        }),
                    )
                },
            ),
        );
        rested("bin_split.dyn_hyper_leaf_terms");
        keep(
            "bin_split",
            &mut out,
            through(
                "bin_split.dyn_hyper_leaf_terms",
                hs.len(),
                &[0, 1, 2, 3, 4, 5],
                &floors,
                &|w, c| {
                    hyper(
                        hs[w],
                        Box::new(move || SplitCutoffs {
                            leaf_terms: c,
                            ..SplitCutoffs::of::<DynNodeHyper<Exp>>()
                        }),
                    )
                },
            ),
        );

        // The gates, under the leaves just found, through their callers alone: on an isolated tree a
        // split started from the main thread has to wake the pool, which misleads (inside exp and ln
        // the trees are built by chunks already on workers).
        rested("bin_split.dyn_par");
        let gates = ints(&[64, 128, 256, 512, 1024, 1 << 40]);
        keep(
            "bin_split",
            &mut out,
            param_sweep(
                level,
                "bin_split.dyn_par",
                &[0, 1, 2, 3, 4, 5],
                &gates,
                &|w, c, pass| with_knob("bin_split.dyn_par", c, caller(w, pass)),
            ),
        );

        // The split's work gate applies only off the pool, where a split has to wake it. Its loads:
        // few wide terms, where the wake costs several times the tree (Engel trees of 2 to 125 terms
        // at 1024 and 4096 limbs); many narrow terms, which gain most of a factor of two from the
        // split (atanh's BBP trees); and the callers, where the pool is already busy with chunks.
        rested("bin_split.dyn_par_work");
        let work = ints(&[
            0,
            1 << 14,
            1 << 16,
            1 << 17,
            1 << 18,
            1 << 19,
            1 << 20,
            1 << 21,
            1 << 22,
            1 << 24,
        ]);
        let few: Vec<(u64, usize)> = vec![
            (32768, 1024),
            (8192, 1024),
            (2048, 1024),
            (512, 1024),
            (131072, 4096),
            (4096, 4096),
        ];
        let many: Vec<(u64, usize)> = vec![(6, 256), (2, 256), (8, 1024)];
        let loads: Vec<usize> = (0..few.len() + many.len() + 6).collect();
        // The lowest value that does the job: past it the loss is flat.
        keep(
            "bin_split",
            &mut out,
            param_sweep_lowest(
                level,
                "bin_split.dyn_par_work",
                &loads,
                &work,
                &|w, c, pass| {
                    let par_work = int(c);
                    if w < few.len() {
                        let (k, limbs) = few[w];
                        tree::<DynNodeEngel<Exp>>(
                            Shift(k),
                            1,
                            terms(limbs, k as f64, true),
                            move || SplitCutoffs {
                                par_work,
                                ..SplitCutoffs::of::<DynNodeEngel<Exp>>()
                            },
                        )
                    } else if w < few.len() + many.len() {
                        let (k, limbs) = many[w - few.len()];
                        tree::<DynNodeBBP<ATanh>>(
                            Shift(k),
                            1,
                            terms(limbs, k as f64, false),
                            move || SplitCutoffs {
                                par_work,
                                ..SplitCutoffs::of::<DynNodeBBP<ATanh>>()
                            },
                        )
                    } else {
                        with_knob(
                            "bin_split.dyn_par_work",
                            c,
                            caller(w - few.len() - many.len(), pass),
                        )
                    }
                },
            ),
        );
        let after_round: Vec<_> = dyn_paths.iter().map(|p| crate::tuning::get(p)).collect();
        if after_round == before_round {
            break;
        }
    }

    rested("bin_split static sweeps");

    // Static trees at N = 1100 over multiple tree widths (256, 512, 1000 limbs) so static leaf
    // sweeps settle stably across callers (Ln2 + ATanh for BBP, Exp for Engel and Hyper).
    let static_sizes = [256usize, 512, 1000];
    keep(
        "bin_split",
        &mut out,
        param_sweep(
            level,
            "bin_split.static_bbp_leaf_limbs",
            &static_sizes,
            &wide_leaves,
            &|limbs, c, _| {
                let c = int(c);
                let mut p1 = tree::<StaticNodeBBP<N, Ln2>>(
                    Shift(6),
                    0,
                    terms(limbs, 6.0, false),
                    move || SplitCutoffs {
                        leaf_limbs: c,
                        ..SplitCutoffs::of::<StaticNodeBBP<N, Ln2>>()
                    },
                );
                let mut p2 = tree::<StaticNodeBBP<N, ATanh>>(
                    Shift(8),
                    1,
                    terms(limbs, 8.0, false),
                    move || SplitCutoffs {
                        leaf_limbs: c,
                        ..SplitCutoffs::of::<StaticNodeBBP<N, ATanh>>()
                    },
                );
                Probe::new("static_bbp", move || {
                    (p1.run)();
                    (p2.run)();
                })
            },
        ),
    );
    keep(
        "bin_split",
        &mut out,
        param_sweep(
            level,
            "bin_split.static_engel_leaf_limbs",
            &static_sizes,
            &wide_leaves,
            &|limbs, c, _| {
                let c = int(c);
                tree::<StaticNodeEngel<N, Exp>>(Shift(8), 1, terms(limbs, 8.0, true), move || {
                    SplitCutoffs {
                        leaf_limbs: c,
                        ..SplitCutoffs::of::<StaticNodeEngel<N, Exp>>()
                    }
                })
            },
        ),
    );
    // bin_split.static_hyper_leaf_limbs keeps its default: on this one workload it read 768, which
    // made pi_static 1.30x slower.
    keep(
        "bin_split",
        &mut out,
        param_sweep(
            level,
            "bin_split.static_hyper_leaf_terms",
            &static_sizes,
            &floors,
            &|limbs, c, _| {
                let c = int(c);
                tree::<StaticNodeHyper<N, Exp>>(
                    StaticHyperCtx::<N>::new(&x_of(4), 512),
                    1,
                    terms(limbs, 256.0, true),
                    move || SplitCutoffs {
                        leaf_terms: c,
                        ..SplitCutoffs::of::<StaticNodeHyper<N, Exp>>()
                    },
                )
            },
        ),
    );
    crate::tuning::restore(&saved);
    out
}
