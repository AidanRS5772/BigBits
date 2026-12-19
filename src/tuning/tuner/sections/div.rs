//! Section `div`. Sweeps with the algorithm forced through the prepared drivers: the dynamic
//! reciprocal cutoff (Knuth against NR) and BZ's leaf. `fit_equations` fits Knuth's and BZ's
//! runtime equations to `division_timings`, for dynamic BZ's top block; `small_table` measures
//! the quotient dispatchers' tables for divisions too small for their network's decision (the
//! network is section `div_pick`: `div_net.rs`); and `division` is `cargo tune division`.

use crate::tuning::resolve::Value;
use crate::tuning::tuner::design::{Design, UNSEEN};
use crate::tuning::tuner::measure::{
    less_harness, on_big_stack, pad, time_fit, Level, PadBuf, Probe,
};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{cutoff_sweep, geo_to, keep, lost, with_knob};
use crate::tuning::tuner::tables::{self, Plan, Row, Spec};
use crate::tuning::{install, prepare};
use crate::utils::div::{
    bz_top_pick_at, div_dyn, div_prepared_dyn, div_prepared_static, div_rem_dyn,
    div_rem_prepared_dyn, div_rem_prepared_static, division_preflight, dyn_div_can,
    dyn_div_has_choice, dyn_div_pick_at, dyn_div_small, rcp_prepared_dyn, use_bz_for_top_block,
    use_bz_for_top_block_at, BzTopKnobs, DivAlg, DivKnobs, RcpAlg, BZ_TOP_FORCE, DIV_SMALL_PICKS,
    DIV_WAYS,
};
use std::hint::black_box;
use std::sync::atomic::Ordering;

// A divisor of n limbs with its top bit set.
fn divisor(n: usize, pass: usize) -> Vec<u64> {
    let mut d = pad(n, n as u64 * 41 + 3, pass).to_vec();
    d[n - 1] |= 1 << 63;
    d
}

/// The numerator of a probe with a logical quotient of q limbs by a divisor of d: (q - 1) + d limbs.
pub(crate) fn numerator(q: usize, d: usize, pass: usize) -> PadBuf {
    pad(q - 1 + d, (q * 31 + d) as u64, pass)
}

/// Its divisor, top bit set, 13 limbs further into its allocation in the second pass than the
/// numerator: Knuth's loads from the divisor can alias its stores to the numerator.
pub(crate) fn placed_divisor(d: usize, pass: usize) -> PadBuf {
    let mut dv = pad(d, d as u64 * 41 + 3, 2 * pass);
    dv[d - 1] |= 1 << 63;
    dv
}

/// A probe with a remainder restores its numerator before each call: that copy alone, timed on
/// its own and taken off the probe's time (`less_harness`).
pub(crate) fn copy_probe(q: usize, d: usize, pass: usize) -> Probe<'static> {
    let (src, mut dst) = (numerator(q, d, pass), numerator(q, d, pass));
    Probe::new("copy", move || {
        dst.copy_from_slice(&src);
        black_box(&dst);
    })
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let saved = crate::tuning::snapshot();
    let mut out = Vec::new();

    // Reciprocals of R limbs from an R-limb divisor: Knuth while R <= knob. Only the dynamic one:
    // the static cutoff also depends on N.
    let rcp: fn(&[u64], &mut [u64], RcpAlg) = rcp_prepared_dyn;
    let sizes: Vec<usize> = (6..=160).collect();
    out.push(cutoff_sweep(
        level,
        "div.dyn_rcp_knuth_nr",
        &sizes,
        None,
        0,
        &|r, p| {
            let at = |alg: RcpAlg| {
                let d = divisor(r, p);
                let mut x = pad(r, 7, p);
                Probe::new("rcp", move || {
                    rcp(black_box(&d), &mut x, alg);
                    black_box(&x);
                })
            };
            [at(RcpAlg::Knuth), at(RcpAlg::NR)]
        },
    ));

    // BZ's leaf at 2d / d: Knuth against one BZ level over Knuth leaves (the knob at half of d
    // inside the probe), each probe running both entries. The static entries share the knob and
    // cross later (approximate).
    let coarse = geo_to(16.0, 8.0, 600);
    let t = cutoff_sweep(level, "div.bz", &coarse, Some(600), 0, &|d_len, p| {
        let at = |alg: DivAlg, leaf: u64| {
            let (n, d) = (pad(2 * d_len, d_len as u64 * 43, p), divisor(d_len, p));
            let (mut q, mut work) = (pad(d_len, 11, p), n.to_vec());
            let hd = prepare("div.bz", &Value::Int(leaf)).expect("a valid div.bz");
            Probe::new("div", move || {
                install(hd);
                let r = division_preflight(&n, &d, &mut q).expect("a nonempty quotient");
                black_box(div_prepared_dyn(
                    black_box(&n),
                    black_box(&d),
                    &mut q,
                    r,
                    alg,
                ));
                work.copy_from_slice(&n);
                let r = division_preflight(&work, &d, &mut q).expect("a nonempty quotient");
                black_box(div_rem_prepared_dyn(
                    &mut work,
                    black_box(&d),
                    &mut q,
                    r,
                    alg,
                ));
            })
        };
        [
            at(DivAlg::Knuth, usize::MAX as u64),
            at(DivAlg::BZ, (d_len.div_ceil(2)).max(3) as u64),
        ]
    });
    // The leaf is live for what follows: BZ's timings and its equation read it.
    crate::tuning::restore(&saved);
    keep("div", &mut out, t);

    // Static BZ's top-block scale, swept directly on forced static BZ (`div_prepared_static::<2048>`
    // / `div_rem_prepared_static::<2048>`), forcing padded vs Knuth top block via the knob itself.
    // (Dynamic BZ's top block is chosen by `bz_top_pick.net`.)
    let timings = static_bz_top_timings(level);
    out.extend(top_block_scale(&timings, level.eps()));
    crate::tuning::restore(&saved);
    out
}

// Forced static BZ top-block timings (padded vs Knuth) over (q, d) fitting N = 2048, on a 64 MiB
// performance-core stack. No dead Knuth full-division probes and no `std` hook inside `no_std` BZ.
fn static_bz_top_timings(level: Level) -> Vec<DivTiming> {
    const N: usize = 2048;
    let leaf = crate::tuning::k::div::bz();
    let design = Design::of(
        0,
        level.fit_shapes(200),
        (4.0, (N - leaf) as f64),
        ((leaf + 1) as f64, (N - 4) as f64),
        |q, d| {
            let (q, d) = (q.round() as usize, d.round() as usize);
            (d > leaf && q >= 2 && q + d <= N && (q - 1) % d + 1 < d).then_some((q, d))
        },
    );
    let shapes: Vec<(bool, usize, usize, bool)> = [false, true]
        .into_iter()
        .flat_map(|rem| {
            design
                .shapes
                .iter()
                .zip(&design.held)
                .map(move |(&(q, d), &held)| (rem, q, d, held))
        })
        .collect();
    if shapes.is_empty() {
        return Vec::new();
    }
    on_big_stack("static-div-tuner", move || {
        let saved = crate::tuning::snapshot();
        let forces = [Value::Float(0.0), Value::Float(1e18)];
        let measured = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for &(rem, q, d, _) in &shapes {
                if rem {
                    probes.push(copy_probe(q, d, pass));
                }
                for force in &forces {
                    let dv = placed_divisor(d, pass);
                    let (n0, mut n, mut quo) = (
                        numerator(q, d, pass),
                        numerator(q, d, pass),
                        pad(q - 1, 7, pass),
                    );
                    let p = Probe::new("static_bz_top", move || {
                        if rem {
                            n.copy_from_slice(&n0);
                        }
                        let r = division_preflight(&n, &dv, &mut quo).expect("a nonempty request");
                        let top = if rem {
                            div_rem_prepared_static::<N>(&mut n, &dv, &mut quo, r, DivAlg::BZ)
                        } else {
                            div_prepared_static::<N>(&n, &dv, &mut quo, r, DivAlg::BZ)
                        };
                        black_box(top);
                    });
                    probes.push(with_knob("div.bz_top_padded_cost_scale", force, p));
                }
            }
            probes
        });
        crate::tuning::restore(&saved);
        let t = &measured.ns;
        let mut at = 0;
        let mut rates = Vec::new();
        for &(rem, q, d, _) in &shapes {
            if rem {
                rates.push(t[at] / (q - 1 + d) as f64);
            }
            at += rem as usize + 2;
        }
        rates.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let rate = rates.get(rates.len() / 2).copied().unwrap_or(0.0);
        let mut at = 0;
        shapes
            .iter()
            .map(|&(rem, q, d, held)| {
                let bound = 3.0 * rate * (q - 1 + d) as f64 + 5.0;
                let copy = if rem { t[at].min(bound) } else { 0.0 };
                at += rem as usize;
                let padded = less_harness(t[at], copy);
                let knuth = less_harness(t[at + 1], copy);
                at += 2;
                DivTiming {
                    rem,
                    held,
                    q,
                    d,
                    ns: [f64::INFINITY; 3],
                    bz_top: [padded, knuth],
                    auto: f64::INFINITY,
                }
            })
            .collect()
    })
}

/// Static BZ's top-block rule (`use_bz_for_top_block`) keeps one constant, swept here on the
/// static timings with the top block forced each way: the scale that loses least. `tie` is the
/// tie band.
fn top_block_scale(t: &[DivTiming], tie: f64) -> Option<Tuned> {
    let both: Vec<&DivTiming> = t
        .iter()
        .filter(|x| x.bz_top.iter().all(|v| v.is_finite()))
        .collect();
    if both.is_empty() {
        return None;
    }
    let leaf = crate::tuning::k::div::bz();
    // (padded ns, Knuth ns) of each shape.
    let tops: Vec<(f64, f64)> = both.iter().map(|x| (x.bz_top[0], x.bz_top[1])).collect();
    let loss = |scale: f64| {
        lost(&tops, |i| {
            use_bz_for_top_block_at(both[i].d, (both[i].q - 1) % both[i].d + 1, leaf, scale)
        })
    };
    // 1/4 to 16, eight a doubling.
    let cands: Vec<f64> = (-16..=32).map(|i| 2f64.powf(i as f64 / 8.0)).collect();
    let losses: Vec<(f64, f64)> = cands.iter().map(|&c| loss(c)).collect();
    let b = (0..cands.len())
        .min_by(|&a, &b| losses[a].0.partial_cmp(&losses[b].0).unwrap())
        .expect("candidates");
    let previous = crate::tuning::k::div::bz_top_padded_cost_scale();
    let (best, lb, lp) = (cands[b], losses[b], loss(previous));
    let range = format!(
        "sweep {:.2}-{:.0}, {} values over {} shapes of forced static BZ",
        cands[0],
        cands[cands.len() - 1],
        cands.len(),
        both.len()
    );
    let (value, evidence) = if lp.0 - lb.0 <= tie {
        (previous, format!("{range}: kept, measured time lost mean {:.2}%, worst {:.1}%, within the tie band of the best ({best:.3}: {:.2}%)", 100.0 * lp.0, 100.0 * lp.1, 100.0 * lb.0))
    } else {
        (best, format!("{range}: measured time lost mean {:.2}%, worst {:.1}%; the previous value {previous} lost {:.2}%, worst {:.1}%", 100.0 * lb.0, 100.0 * lb.1, 100.0 * lp.0, 100.0 * lp.1))
    };
    Some(Tuned {
        key: "bz_top_padded_cost_scale",
        value: Value::Float(value),
        evidence,
    })
}

/// One shape's timings: with or without remainder, logical quotient width q and divisor width
/// d, whether a fit holds it out, each forced algorithm's ns (infinite where not timed), BZ's
/// with its top block forced padded and Knuth, and the public entry's.
#[derive(Clone, Copy, Debug)]
pub struct DivTiming {
    pub rem: bool,
    pub held: bool,
    pub q: usize,
    pub d: usize,
    pub ns: [f64; 3],
    pub bz_top: [f64; 2],
    pub auto: f64,
}

pub const DIV_ALGS: [DivAlg; 3] = DIV_WAYS;

/// Knuth and BZ forced over (q, d) scattered from 4 to 4096 limbs each, for both entries, every
/// other shape held out; returns the timings and their noise. Knuth is skipped past 2^22 limb
/// products. A tune times only what the fits read (Knuth, and BZ with its top block forced each
/// way); `report` adds NR, BZ under its own top-block choice and the entry, on shapes no tune
/// takes.
pub fn division_timings(level: Level, report: bool) -> (Vec<DivTiming>, f64) {
    let design = Design::of(
        if report { UNSEEN } else { 0 },
        level.fit_shapes(200),
        (4.0, 4096.0),
        (4.0, 4096.0),
        |q, d| Some((q.round() as usize, d.round() as usize)),
    );
    let shapes: Vec<(bool, usize, usize, bool)> = [false, true]
        .into_iter()
        .flat_map(|rem| {
            design
                .shapes
                .iter()
                .zip(&design.held)
                .map(move |(&(q, d), &held)| (rem, q, d, held))
        })
        .collect();
    let knuth_ok = |q: usize, d: usize| q * d <= 1 << 22;
    let leaf = crate::tuning::k::div::bz();
    // A shape's probes, in order (force 1: top block padded, 2: Knuth).
    let runs = [
        (Some(DivAlg::Knuth), 0u8),
        (Some(DivAlg::BZ), 0),
        (Some(DivAlg::NR), 0),
        (None, 0),
        (Some(DivAlg::BZ), 1),
        (Some(DivAlg::BZ), 2),
    ];
    let timed = |alg: Option<DivAlg>, force: u8, q: usize, d: usize| {
        let can = !(alg == Some(DivAlg::Knuth) && !knuth_ok(q, d)) && !(force != 0 && d <= leaf);
        // The fits read Knuth and BZ's two forced top blocks.
        can && (report || force != 0 || alg == Some(DivAlg::Knuth))
    };
    let build = |pass: usize| -> Vec<Probe<'static>> {
        let mut probes = Vec::new();
        for &(rem, q, d, _) in &shapes {
            // The numerator's copy is the harness's work: timed first, taken off the shape's timings.
            if rem {
                probes.push(copy_probe(q, d, pass));
            }
            for (alg, force) in runs {
                if !timed(alg, force, q, d) {
                    continue;
                }
                let dv = placed_divisor(d, pass);
                let (n0, mut n, mut quo) = (
                    numerator(q, d, pass),
                    numerator(q, d, pass),
                    pad(q - 1, 7, pass),
                );
                probes.push(Probe::new("div", move || {
                    if rem {
                        n.copy_from_slice(&n0);
                    }
                    BZ_TOP_FORCE.store(force, Ordering::Relaxed);
                    let top = match (rem, alg) {
                        (false, Some(a)) => {
                            let r =
                                division_preflight(&n, &dv, &mut quo).expect("a nonempty request");
                            div_prepared_dyn(&n, &dv, &mut quo, r, a)
                        }
                        (true, Some(a)) => {
                            let r =
                                division_preflight(&n, &dv, &mut quo).expect("a nonempty request");
                            div_rem_prepared_dyn(&mut n, &dv, &mut quo, r, a)
                        }
                        (false, None) => div_dyn(&n, &dv, &mut quo),
                        (true, None) => div_rem_dyn(&mut n, &dv, &mut quo),
                    };
                    BZ_TOP_FORCE.store(0, Ordering::Relaxed);
                    black_box(top);
                }));
            }
        }
        probes
    };
    let measured = time_fit(level, build);
    let t = &measured.ns;
    // One mistimed copy would bend its shape's timings: each is held to three times the median
    // rate a limb over all copies, plus 5 ns for the call.
    let probes_of = |rem: bool, q: usize, d: usize| {
        rem as usize
            + runs
                .iter()
                .filter(|&&(alg, force)| timed(alg, force, q, d))
                .count()
    };
    let rate = {
        let mut at = 0;
        let mut r = Vec::new();
        for &(rem, q, d, _) in &shapes {
            if rem {
                r.push(t[at] / (q - 1 + d) as f64);
            }
            at += probes_of(rem, q, d);
        }
        r.sort_by(|a, b| a.partial_cmp(b).unwrap());
        r.get(r.len() / 2).copied().unwrap_or(0.0)
    };
    let mut bounded = 0;
    let mut at = 0;
    let timings = shapes
        .iter()
        .map(|&(rem, q, d, held)| {
            let bound = 3.0 * rate * (q - 1 + d) as f64 + 5.0;
            let copy = if rem { t[at].min(bound) } else { 0.0 };
            bounded += (rem && t[at] > bound) as usize;
            at += rem as usize;
            let (mut ns, mut bz_top, mut auto) =
                ([f64::INFINITY; 3], [f64::INFINITY; 2], f64::INFINITY);
            for (alg, force) in runs {
                if !timed(alg, force, q, d) {
                    continue;
                }
                let own = less_harness(t[at], copy);
                at += 1;
                match (alg, force) {
                    (Some(a), 0) => ns[alg_index(a)] = own,
                    (None, _) => auto = own,
                    (_, f) => bz_top[f as usize - 1] = own,
                }
            }
            DivTiming {
                rem,
                held,
                q,
                d,
                ns,
                bz_top,
                auto,
            }
        })
        .collect();
    if bounded > 0 {
        eprintln!("  division timings: {bounded} numerator copies timed past 3x the median rate ({rate:.3} ns a limb) and held to it");
    }
    (timings, measured.noise)
}

fn alg_index(a: DivAlg) -> usize {
    DIV_ALGS
        .iter()
        .position(|x| *x == a)
        .expect("one of the three")
}

// A small-division table's rows: eight divisor widths at a time, over quotient widths. It ends
// with the first eight rows that are the equations' throughout.
struct SmallSpec {
    rem: bool,
    next: usize,
    done: bool,
    rows: Vec<Row>,
}

impl Spec for SmallSpec {
    fn equations(&self) -> Option<u32> {
        Some((DIV_SMALL_PICKS.len() - 1) as u32)
    }

    fn min_end(&self) -> u32 {
        // Quotient-only NR activates at q = 8 and truncates the divisor to O(q) limbs, so the
        // decision share jumps back above 5% at q = 8..9 even when q = 2..7 are within 5%.
        if self.rem {
            0
        } else {
            8
        }
    }

    fn group(&mut self) -> Option<Vec<(u32, Vec<u32>)>> {
        // Divisor widths: every one to 64 limbs, then eight to the octave.
        let widths: Vec<u32> = (1..=64)
            .chain(tables::octave_steps(64, 4096, 8.0).into_iter().skip(1))
            .collect();
        if self.done || self.next >= widths.len() {
            return None;
        }
        let leaf = crate::tuning::k::div::bz();
        // A row's quotient widths, where the dispatch has a choice: every one to 24 limbs, then
        // eight to the octave.
        let quotients = |d: u32| -> Vec<u32> {
            (2..=24)
                .chain(tables::octave_steps(24, 4096, 8.0).into_iter().skip(1))
                .filter(|&q| dyn_div_has_choice(q as usize, d as usize, leaf))
                .collect()
        };
        let rows = widths[self.next..]
            .iter()
            .take(8)
            .map(|&d| (d, quotients(d)))
            .collect();
        self.next += 8;
        Some(rows)
    }

    fn probes(
        &self,
        key: u32,
        size: u32,
        pass: usize,
        probes: &mut Vec<Probe<'static>>,
    ) -> Vec<Plan> {
        let (d, q, rem) = (key as usize, size as usize, self.rem);
        let leaf = crate::tuning::k::div::bz();
        if rem {
            probes.push(copy_probe(q, d, pass));
        }
        let mut picks = Vec::new();
        for (i, alg) in DIV_ALGS.into_iter().enumerate() {
            debug_assert_eq!(DIV_SMALL_PICKS[i], Some(alg));
            // What can take the shape, as the dispatch asks.
            if !dyn_div_can(alg, q, d, leaf) {
                continue;
            }
            picks.push(i as u32);
            let dv = placed_divisor(d, pass);
            let (n0, mut n, mut quo) = (
                numerator(q, d, pass),
                numerator(q, d, pass),
                pad(q - 1, 7, pass),
            );
            probes.push(Probe::new("div", move || {
                if rem {
                    n.copy_from_slice(&n0);
                }
                let r = division_preflight(&n, &dv, &mut quo).expect("a nonempty request");
                let top = if rem {
                    div_rem_prepared_dyn(&mut n, &dv, &mut quo, r, alg)
                } else {
                    div_prepared_dyn(&n, &dv, &mut quo, r, alg)
                };
                black_box(top);
            }));
        }
        let kn = DivKnobs::read();
        probes.push(Probe::new("decide", move || {
            black_box(dyn_div_pick_at(
                black_box(q),
                black_box(d),
                rem,
                &kn,
                crate::utils::pool_width,
            ));
        }));
        vec![Plan {
            harness: rem,
            picks,
            decide: true,
            ..Plan::default()
        }]
    }

    fn settled(&mut self, rows: Vec<Row>) {
        let equations = self.equations();
        if self.rem {
            self.done = rows.iter().all(|r| r.all_equations(equations));
        } else {
            // Stop once a whole group past BZ's leaf has handed q < 8 to the network and repeats
            // the same tail (typically [(2, MODEL), (8, NR), (10, MODEL)]), avoiding premature
            // termination on the mid-table plateau (d = 70..181 where q = 2 is still Knuth).
            let leaf = crate::tuning::k::div::bz() as u32;
            let first = rows.first().map(|r| &r.points);
            self.done = !rows.is_empty()
                && rows.iter().all(|r| {
                    r.key > leaf
                        && r.sizes
                            .first()
                            .is_some_and(|&s0| r.points.first() == Some(&(s0, equations.unwrap())))
                        && first.is_some_and(|p| p == &r.points)
                });
        }
        self.rows.extend(rows);
    }
}

/// `div_small.dyn_small` (with `rem`, `div_small.dyn_rem_small`) and its evidence: at each (d, q) the
/// dispatch has a choice at, the algorithms that can take it forced, with the decision beside
/// them (`tables::measure`).
pub fn small_table(level: Level, rem: bool) -> (Vec<u32>, String) {
    let mut spec = SmallSpec {
        rem,
        next: 0,
        done: false,
        rows: Vec::new(),
    };
    let eps = level.eps().max(0.03);
    let tally = tables::measure(level, &mut spec, eps);
    let equations = spec.equations();
    let t = tables::assemble(&spec.rows, |_, _| true);
    let others = tables::sizes_above_from(&spec.rows, equations, eps, spec.min_end(), |_, _| true);
    // The widest divisor with an index of its own in the assembled table.
    let widest = t.chunks_exact(3).last().map_or(0, |c| c[0]);
    let ev = format!(
        "measured (table, {}): {} change points ({others}), the table's own indices at divisors to {widest} limbs; {}",
        if rem { "with remainder" } else { "quotient only" },
        t.len() / 3,
        tally.text()
    );
    (
        if t.is_empty() {
            vec![1, 1, equations.unwrap()]
        } else {
            t
        },
        ev,
    )
}

/// `cargo tune division`: every forced algorithm and the entries on shapes no tune takes, written
/// to `out`; for each entry, on the half held out, the time lost against the best forced
/// algorithm by the network's picks (on the shapes the tables leave it) and by the entry; and
/// BZ's top block, padded or Knuth, by its network (`bz_top_pick.net`) and by the static cutoff rule.
pub fn division(level: Level, out: &std::path::Path, _refit: bool) -> std::io::Result<()> {
    let (all, noise) = division_timings(level, true);
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    let mut text = String::from("rem\tq\td\tknuth\tbz\tnr\tauto\tbz_padded\tbz_knuth_top\theld\n");
    for x in &all {
        text += &format!(
            "{}\t{}\t{}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{:.1}\t{}\n",
            x.rem as u8,
            x.q,
            x.d,
            x.ns[0],
            x.ns[1],
            x.ns[2],
            x.auto,
            x.bz_top[0],
            x.bz_top[1],
            x.held as u8
        );
    }
    std::fs::write(out, text)?;
    println!(
        "dynamic division ({}), {} shapes written to {}; their two passes differ {:.1}%",
        level.name(),
        all.len(),
        out.display(),
        100.0 * noise
    );
    let (small, kn) = (
        [
            crate::tuning::k::div_small::dyn_small(),
            crate::tuning::k::div_small::dyn_rem_small(),
        ],
        DivKnobs::read(),
    );
    let bz_kn = BzTopKnobs::read();
    let t: Vec<DivTiming> = all.into_iter().filter(|x| x.held).collect();
    for rem in [false, true] {
        let rows: Vec<&DivTiming> = t.iter().filter(|x| x.rem == rem).collect();
        let best = |x: &DivTiming| x.ns.iter().cloned().fold(f64::INFINITY, f64::min);
        let v: Vec<f64> = rows.iter().map(|x| x.auto / best(x) - 1.0).collect();
        let auto = (
            v.iter().sum::<f64>() / v.len() as f64,
            v.iter().cloned().fold(f64::MIN, f64::max),
        );
        let wins: Vec<usize> = (0..3)
            .map(|i| rows.iter().filter(|x| x.ns[i] == best(x)).count())
            .collect();
        println!(
            "  {} ({} shapes; fastest: Knuth {}, BZ {}, NR {}):",
            if rem { "div_rem_dyn" } else { "div_dyn" },
            rows.len(),
            wins[0],
            wins[1],
            wins[2]
        );
        let mut worst: Vec<(f64, &DivTiming, DivAlg)> = rows
            .iter()
            .filter(|x| dyn_div_small(small[x.rem as usize], x.q, x.d, kn.bz_leaf).is_none())
            .map(|x| {
                let pick = dyn_div_pick_at(x.q, x.d, x.rem, &kn, crate::utils::pool_width);
                (x.ns[alg_index(pick)] / best(x) - 1.0, *x, pick)
            })
            .collect();
        let net = (
            worst.iter().map(|w| w.0).sum::<f64>() / worst.len().max(1) as f64,
            worst.iter().map(|w| w.0).fold(0.0, f64::max),
        );
        println!("    the network's picks: mean {:.2}%, worst {:.1}%   (on the {} shapes the table leaves it)", 100.0 * net.0, 100.0 * net.1, worst.len());
        println!(
            "    the entry itself:    mean {:.2}%, worst {:.1}%   (its dispatch included)",
            100.0 * auto.0,
            100.0 * auto.1
        );
        worst.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (loss, x, pick) in worst.iter().take(4).filter(|w| w.0 > 0.02) {
            println!(
                "      q {} d {}: picks {:?}, {:.0}% over; ns Knuth {:.0} BZ {:.0} NR {:.0}",
                x.q,
                x.d,
                pick,
                100.0 * loss,
                x.ns[0],
                x.ns[1],
                x.ns[2]
            );
        }
    }
    let both: Vec<&DivTiming> = t
        .iter()
        .filter(|x| x.bz_top.iter().all(|v| v.is_finite()))
        .collect();
    let stat = |padded: &dyn Fn(&DivTiming) -> bool| {
        let v: Vec<f64> = both
            .iter()
            .map(|x| x.bz_top[if padded(x) { 0 } else { 1 }] / x.bz_top[0].min(x.bz_top[1]) - 1.0)
            .collect();
        (
            v.iter().sum::<f64>() / v.len().max(1) as f64,
            v.iter().cloned().fold(0.0, f64::max),
        )
    };
    let top = |x: &DivTiming| (x.q - 1) % x.d + 1;
    let (new, old) = (
        stat(&|x| bz_top_pick_at(x.d, top(x), &bz_kn, crate::utils::pool_width)),
        stat(&|x| use_bz_for_top_block(x.d, top(x))),
    );
    println!(
        "  BZ's top block, padded or Knuth ({} shapes with both timed):",
        both.len()
    );
    println!(
        "    bz_top_pick.net:      mean {:.2}%, worst {:.1}%",
        100.0 * new.0,
        100.0 * new.1
    );
    println!(
        "    the cutoff rule:      mean {:.2}%, worst {:.1}%",
        100.0 * old.0,
        100.0 * old.1
    );
    Ok(())
}
