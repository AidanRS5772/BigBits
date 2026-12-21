//! Sections `exp`, `ln` and `theta`: algorithm parameters as sweeps through the public entries
//! (the knob installed per probe) and the `_at` entries (which take the parameter), each under
//! the values found before it. ln's chunk gate and theta term counts (serial and parallel) live
//! here; dynamic series-vs-AGM dispatch lives downstream in `ln_pick` (`ln_net.rs`). Static at
//! N = 1100 only; the static chunk gates keep their defaults.

use crate::tuning::tuner::check_items::EXP_FRACTION;
use crate::tuning::tuner::measure::{on_one_thread, pad, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{
    cutoff_sweep_whole, geo_to, int, ints, keep, param_sweep, param_sweep_highest, with_knob,
};
use crate::utils::trans::{
    agm_first_dyn, exp_dyn, exp_dyn_at, exp_static, exp_static_at, ln_agm_dyn_terms, ln_dyn_at,
    theta_dyn_at, ThetaMode,
};
use std::hint::black_box;

const N: usize = 1100;

fn sizes(hi: usize) -> Vec<usize> {
    // Multi-phase sizes including chunk-boundary transitions (o = 4, 6, 9, 20) as well as powers of two.
    [4, 6, 9, 16, 20, 32, 64, 128, 256, 512, 1024, 2048, 4096]
        .into_iter()
        .filter(|&n| n <= hi)
        .collect()
}

// Pass-invariant operand values at pass-shifted buffer alignments, paired across q = 0 (X < ln 2)
// and q = 1 (X >= 0.75 > ln 2) so both range-reduction branches are exercised identically in both
// passes of `measure_twice`.
fn exp_pair(n: usize, pass: usize) -> (PadBuf, PadBuf) {
    let base = pad(n, n as u64 * 7 + 1, 0);
    let mut x0 = pad(n, 1, pass);
    x0.copy_from_slice(&base);
    x0[n - 1] &= (1u64 << 62) - 1;
    let mut x1 = pad(n, 2, pass);
    x1.copy_from_slice(&base);
    x1[n - 1] |= 3u64 << 62;
    (x0, x1)
}

pub fn tune_exp(level: Level) -> Vec<Tuned> {
    let saved = crate::tuning::snapshot();
    let mut out = Vec::new();
    // e^X for paired full-precision X in [0, 1) (q = 0 and q = 1) of n limbs, to n limbs.
    type Exp = fn(&[u64], i64, &mut [u64]);
    let run = |f: Exp, n: usize, p: usize| {
        let ((x0, x1), mut o) = (exp_pair(n, p), pad(n, 3, p));
        Probe::new("exp", move || {
            f(black_box(&x0), EXP_FRACTION, &mut o);
            f(black_box(&x1), EXP_FRACTION, &mut o);
        })
    };
    let dynamic: Exp = |x, m, o| {
        black_box(exp_dyn(x, m, o).expect("X < 1"));
    };
    let stat: Exp = |x, m, o| {
        black_box(exp_static::<N>(x, m, o).expect("N holds the frame"));
    };
    let widths = ints(&[4, 8, 16, 32, 64]);
    // Serial dynamic first-chunk width, measured on one thread.
    keep(
        "exp",
        &mut out,
        param_sweep(
            level,
            "exp.dyn_chunk_min_bits",
            &sizes(4096),
            &widths,
            &|n, c, p| {
                let ((x0, x1), mut o) = (exp_pair(n, p), pad(n, 3, p));
                with_knob(
                    "exp.dyn_chunk_min_bits",
                    c,
                    Probe::new("exp_ser", move || {
                        on_one_thread(|| {
                            black_box(
                                exp_dyn(black_box(&x0), EXP_FRACTION, &mut o).expect("X < 1"),
                            );
                            black_box(
                                exp_dyn(black_box(&x1), EXP_FRACTION, &mut o).expect("X < 1"),
                            );
                        })
                    }),
                )
            },
        ),
    );
    keep(
        "exp",
        &mut out,
        param_sweep(
            level,
            "exp.static_chunk_min_bits",
            &sizes(1024),
            &widths,
            &|n, c, p| with_knob("exp.static_chunk_min_bits", c, run(stat, n, p)),
        ),
    );
    let squares = ints(&[0, 12, 24, 36, 48]);
    keep(
        "exp",
        &mut out,
        param_sweep(
            level,
            "exp.dyn_sqr_bits",
            &sizes(4096),
            &squares,
            &|n, c, p| {
                let ((x0, x1), mut o, b) = (exp_pair(n, p), pad(n, 3, p), int(c));
                Probe::new("exp_dyn_at", move || {
                    black_box(exp_dyn_at(black_box(&x0), EXP_FRACTION, &mut o, b).expect("X < 1"));
                    black_box(exp_dyn_at(black_box(&x1), EXP_FRACTION, &mut o, b).expect("X < 1"));
                })
            },
        ),
    );
    keep(
        "exp",
        &mut out,
        param_sweep(
            level,
            "exp.static_sqr_bits",
            &sizes(1024),
            &squares,
            &|n, c, p| {
                let ((x0, x1), mut o, b) = (exp_pair(n, p), pad(n, 3, p), int(c));
                Probe::new("exp_static_at", move || {
                    black_box(
                        exp_static_at::<N>(black_box(&x0), EXP_FRACTION, &mut o, b)
                            .expect("N holds the frame"),
                    );
                    black_box(
                        exp_static_at::<N>(black_box(&x1), EXP_FRACTION, &mut o, b)
                            .expect("N holds the frame"),
                    );
                })
            },
        ),
    );
    // The chunk gate (chunks x working limbs >= knob: the chunks run on the pool), through whole
    // exp_dyn calls across the sizes where it opens. Dynamic only.
    let work = ints(&[256, 512, 768, 1280, 2048, 4096, 1 << 40]);
    let around: Vec<usize> = vec![32, 64, 96, 128, 192, 256, 512, 1024];
    keep(
        "exp",
        &mut out,
        param_sweep(
            level,
            "exp.dyn_chunk_par_work",
            &around,
            &work,
            &|n, c, p| with_knob("exp.dyn_chunk_par_work", c, run(dynamic, n, p)),
        ),
    );
    // Parallel first-chunk width, swept on the pool at sizes where parallel chunks open.
    let par_widths = ints(&[1, 2, 4, 8, 16, 32, 64]);
    let par_sizes: Vec<usize> = vec![128, 256, 384, 512, 1024, 2048, 4096];
    keep(
        "exp",
        &mut out,
        param_sweep(
            level,
            "exp.dyn_chunk_par_min_bits",
            &par_sizes,
            &par_widths,
            &|n, c, p| with_knob("exp.dyn_chunk_par_min_bits", c, run(dynamic, n, p)),
        ),
    );
    // Small-o node-free Taylor loop cutoff (shared by dyn and static).
    let taylor_cands = ints(&[0, 1, 2, 3, 4, 6, 8, 12, 16]);
    keep(
        "exp",
        &mut out,
        param_sweep(
            level,
            "exp.small_taylor_max",
            &[1, 2, 3, 4, 6, 8, 12, 16],
            &taylor_cands,
            &|n, c, p| with_knob("exp.small_taylor_max", c, run(dynamic, n, p)),
        ),
    );
    crate::tuning::restore(&saved);
    out
}

pub fn tune_ln(level: Level) -> Vec<Tuned> {
    let saved = crate::tuning::snapshot();
    let mut out = Vec::new();
    // ln X by the series, for a generic X of n limbs with one integer limb, under the live
    // square-root scale (not swept: below).
    let a_dyn = crate::tuning::k::ln::dyn_sqrt_a();
    // X and the output, n limbs each.
    let xo = |n: usize, p: usize| (pad(n, n as u64 * 11 + 5, p), pad(n, 3, p));
    let dynamic = |n: usize, a: f64, p: usize| {
        let (x, mut o) = xo(n, p);
        Probe::new("ln_dyn_at", move || {
            black_box(ln_dyn_at(black_box(&x), 1 - n as i64, &mut o, a).expect("X > 0"));
        })
    };
    // The chunk gate, as exp's: whole series logarithms across the sizes where it opens.
    let work = ints(&[128, 256, 512, 768, 1280, 2048, 1 << 40]);
    let around: Vec<usize> = vec![32, 64, 96, 128, 192, 256, 512, 1024];
    keep(
        "ln",
        &mut out,
        param_sweep(
            level,
            "ln.dyn_chunk_par_work",
            &around,
            &work,
            &|n, c, p| with_knob("ln.dyn_chunk_par_work", c, dynamic(n, a_dyn, p)),
        ),
    );
    // First AGM step batching cutoff (`agm_first_by` with hi_sqr/hi_mul vs `batch_mul_dyn`),
    // swept over `th3.len() = g + 1` before `dyn_agm_terms` / `dyn_agm_par_terms`.
    let first_ends = ints(&[1 << 40, 0]);
    keep(
        "ln",
        &mut out,
        cutoff_sweep_whole(
            level,
            "ln.dyn_agm_first_batch",
            &geo_to(96.0, 4.0, 1024),
            1,
            &|n, p| {
                let g = n - 1;
                [0, 1].map(|side| {
                    let mut th2 = pad(g, n as u64 * 17 + 1, p);
                    th2[g - 1] >>= 1;
                    let mut th3_src = pad(n, n as u64 * 17 + 2, p);
                    th3_src[g] = 1;
                    th3_src[g - 1] >>= 7;
                    let mut th3 = pad(n, 3, p);
                    let mut b1 = pad(g, 4, p);
                    let mut s = pad(n, 5, p);
                    let probe = Probe::new("agm_first_dyn", move || {
                        th3.copy_from_slice(&th3_src);
                        agm_first_dyn(
                            black_box(&th2),
                            black_box(&mut th3),
                            black_box(&mut b1),
                            black_box(&mut s),
                        );
                        black_box((b1[0], s[0]));
                    });
                    with_knob("ln.dyn_agm_first_batch", &first_ends[side], probe)
                })
            },
        ),
    );
    // ln.dyn_sqrt_a and ln.static_sqrt_a keep their values: their best differs by size.
    // Theta's AGM term count T on one thread (`dyn_agm_terms`) and on a pool where `theta_dyn`
    // runs its parallel plan (`dyn_agm_par_terms`): highest within the tie band (2026-11-20).
    // Series-vs-AGM dispatch lives downstream in section `ln_pick` (`ln_pick.net`).
    let counts = ints(&[3, 4, 5, 6, 8, 10]);
    keep(
        "ln",
        &mut out,
        param_sweep_highest(
            level,
            "ln.dyn_agm_terms",
            &[128, 1024, 4096],
            &counts,
            &|n, c, p| {
                let ((x, mut o), terms) = (xo(n, p), int(c) as usize);
                Probe::new("ln_agm", move || {
                    on_one_thread(|| {
                        black_box(
                            ln_agm_dyn_terms(terms, &x, 1 - n as i64, &mut o).expect("X > 0"),
                        );
                    })
                })
            },
        ),
    );
    let par_gate = crate::tuning::k::theta::dyn_par_limbs();
    let mut par_sizes: Vec<usize> = if par_gate <= 1024 {
        vec![1024, 4096]
    } else if par_gate <= 4096 {
        vec![par_gate, 4096]
    } else {
        vec![par_gate]
    };
    par_sizes.dedup();
    let par_counts = ints(&[3, 4, 5, 6, 8, 10, 12]);
    keep(
        "ln",
        &mut out,
        param_sweep_highest(
            level,
            "ln.dyn_agm_par_terms",
            &par_sizes,
            &par_counts,
            &|n, c, p| {
                let ((x, mut o), terms) = (xo(n, p), int(c) as usize);
                Probe::new("ln_agm_par", move || {
                    black_box(ln_agm_dyn_terms(terms, &x, 1 - n as i64, &mut o).expect("X > 0"));
                })
            },
        ),
    );
    crate::tuning::restore(&saved);
    out
}

/// Section `theta`: dynamic theta's batched-levels cutoff (`theta.dyn_levels_limbs`) and parallel
/// plan gate (`theta.dyn_par_limbs`), swept over canonical AGM term counts `[4, 6]` without
/// reading `ln.dyn_agm_par_terms` (which is downstream). Static theta has no gate: it runs its
/// serial plan on the caller's thread.
pub fn tune_theta(level: Level) -> Vec<Tuned> {
    let saved = crate::tuning::snapshot();
    let mut out = Vec::new();
    // x of n limbs with its top bit set, and the shift that gives q the lead the AGM would.
    let input = |n: usize, t: u64, p: usize| {
        let mut x = pad(n, n as u64 * 13 + 7, p).to_vec();
        x[n - 1] |= 1 << 63;
        let lead = (64 * n as u64 / (4 * (t + 1) * (t + 1))).max(2);
        (x, 64 * n as u64 + lead)
    };
    // theta at a term count known at run time: a const generic, one arm a valid value.
    fn dynamic(t: usize, x: &[u64], shift: u64, th2: &mut [u64], th3: &mut [u64], mode: ThetaMode) {
        macro_rules! at {
            ($($n:literal)*) => {
                match t {
                    $($n => { black_box(theta_dyn_at::<$n>(black_box(x), shift, th2, th3, mode)); })*
                    _ => unreachable!("a theta term count past 16"),
                }
            };
        }
        at!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
    }
    const TERMS: [usize; 2] = [4, 6];
    // 1. Batched level evaluation cutoff (`theta.dyn_levels_limbs`), swept on one thread comparing
    // serial op-by-op (`ThetaMode::Serial`) against batched levels (`ThetaMode::Levels`).
    let levels_modes = [ThetaMode::Serial, ThetaMode::Levels { parallel: false }];
    keep(
        "theta",
        &mut out,
        cutoff_sweep_whole(
            level,
            "theta.dyn_levels_limbs",
            &geo_to(96.0, 3.0, 2048),
            2,
            &|n, p| {
                [0, 1].map(|side| {
                    let mode = levels_modes[side];
                    let mut cases: Vec<_> = TERMS
                        .iter()
                        .map(|&td| {
                            (
                                td,
                                input(n, td as u64, p),
                                pad(n, 3 + td as u64, p),
                                pad(n + 1, 5 + td as u64, p),
                            )
                        })
                        .collect();
                    Probe::new("theta_levels", move || {
                        on_one_thread(|| {
                            for (td, (x, shift), th2, th3) in cases.iter_mut() {
                                dynamic(*td, x, *shift, th2, th3, mode);
                            }
                        })
                    })
                })
            },
        ),
    );
    // 2. Parallel plan gate (`theta.dyn_par_limbs`), with the freshly tuned `dyn_levels_limbs`
    // live on the serial side.
    let grid = |hi: usize| geo_to(32.0, 3.0, hi);
    let ends = ints(&[1 << 40, 0]);
    keep(
        "theta",
        &mut out,
        cutoff_sweep_whole(level, "theta.dyn_par_limbs", &grid(4096), 2, &|n, p| {
            [0, 1].map(|side| {
                let mut cases: Vec<_> = TERMS
                    .iter()
                    .map(|&td| {
                        (
                            td,
                            input(n, td as u64, p),
                            pad(n, 3 + td as u64, p),
                            pad(n + 1, 5 + td as u64, p),
                        )
                    })
                    .collect();
                let probe = Probe::new("theta_dyn", move || {
                    for (td, (x, shift), th2, th3) in cases.iter_mut() {
                        dynamic(*td, x, *shift, th2, th3, ThetaMode::Auto);
                    }
                });
                with_knob("theta.dyn_par_limbs", &ends[side], probe)
            })
        }),
    );
    crate::tuning::restore(&saved);
    out
}
