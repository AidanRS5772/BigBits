//! Dynamic logarithm pick network (`ln_pick.net`): 2-way dispatch between the argument-reduced
//! series (`ln_dyn_at`) and the theta-AGM logarithm (`ln_agm_dyn_at::<T>`) over output precision,
//! distance from a power of two (`lead`), cancellation (`X in [1/2, 2)`), and thread count.

use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{pad, time_fit, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::consts::consts::{ln2_dyn, pi_dyn};
use crate::utils::net::plog2;
use crate::utils::trans::{
    dyn_ln_pick_at, ln_agm_dyn_terms, ln_agm_uses_par_terms, ln_dyn_at, ln_net_inputs, ln_net_pool,
    ln_norm_lead_cancels, ln_ways, LnAlg, LnPickKnobs, LN_NET_GROUPS, LN_NET_INPUTS, LN_WAYS,
};
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;
use std::sync::OnceLock;

const K: usize = 2;
const TOP: f64 = 4096.0;
const DRAWN: (usize, usize) = (3000, 750);

/// `(output limbs o, leading zero bits of delta = |u - 1|, cancels: X in [1/2, 2))`.
type Shape = (usize, u64, bool);

fn range(level: Level) -> f64 {
    match level {
        Level::Quick => 1024.0,
        Level::Normal => 2048.0,
        Level::Thorough => TOP,
    }
}

fn way_index(a: LnAlg) -> usize {
    LN_WAYS.iter().position(|&w| w == a).unwrap_or(0)
}

fn label((o, lead, cancels): Shape) -> String {
    let c = if cancels { "c" } else { "n" };
    format!("ln o={o} l={lead} {c}")
}

// Pre-warm `pi_dyn` and `ln2_dyn` caches up to the widest AGM frame in the thorough range so no
// timed probe pays a first-call constant cache build.
fn warm_constants() {
    static WARMED: OnceLock<()> = OnceLock::new();
    WARMED.get_or_init(|| {
        let max_f = TOP as usize + (TOP as usize) / 3 + 32;
        let mut buf = vec![0u64; max_f];
        pi_dyn(&mut buf);
        ln2_dyn(&mut buf);
        black_box(&buf);
    });
}

// Construct `(x, m)` whose `LnNorm::new(&x, m)` has exact `(Some(lead), cancels)` and `o` full
// random fraction limbs below `delta`'s leading 1 bit.
fn build_input(o: usize, lead: u64, cancels: bool, pass: usize) -> (PadBuf, i64) {
    let zw = (lead / 64) as usize;
    let zb = (lead % 64) as u32;
    let len = o + 2 + zw;
    let seed = (o as u64)
        .wrapping_mul(31)
        .wrapping_add(lead.wrapping_mul(17))
        .wrapping_add(if cancels { 101 } else { 7 });
    let mut x = pad(len, seed, pass);
    x[len - 1] = 1;
    x[len - 1 - zw..len - 1].fill(0);
    let idx = len - 2 - zw;
    x[idx] &= u64::MAX >> zb;
    x[idx] |= 1u64 << (63 - zb);
    let m = if cancels { 0 } else { 2 };
    debug_assert_eq!(ln_norm_lead_cancels(&x, m), Some((Some(lead), cancels)));
    (x, m)
}

fn points(start: usize, n: usize, top: f64) -> Vec<Shape> {
    let gen_n = (35 * n) / 100;
    let mod_n = (35 * n) / 100;
    let wide_n = n - gen_n - mod_n;
    let mut out = Vec::with_capacity(n);

    // 35%: generic X (`lead = 0`) across `o in [1, top]`, half cancelling and half non-cancelling.
    for (i, (o_f, _)) in scatter(start, gen_n, (1.0, top), (1.0, 2.0))
        .into_iter()
        .enumerate()
    {
        let o = (o_f.round() as usize).clamp(1, top as usize);
        out.push((o, 0, i % 2 == 1));
    }
    // 35%: moderate `lead` in `[1, min(P/3 - 1, 256)]`, where series reduction and AGM crossover meet.
    for (i, (o_f, l_f)) in scatter(start + 40_000, mod_n, (1.0, top), (1.0, 256.0))
        .into_iter()
        .enumerate()
    {
        let o = (o_f.round() as usize).clamp(1, top as usize);
        let max_lead = (64u64 * o as u64 / 3).saturating_sub(1);
        if max_lead >= 1 {
            let lead = (l_f.round() as u64).clamp(1, max_lead);
            out.push((o, lead, i % 2 == 1));
        }
    }
    // 30%: wide `lead` across `[1, P/3 - 1]` up to the tail-only boundary.
    for (i, (o_f, frac)) in scatter(start + 80_000, wide_n, (1.0, top), (1e-4, 0.999))
        .into_iter()
        .enumerate()
    {
        let o = (o_f.round() as usize).clamp(1, top as usize);
        let max_lead = (64u64 * o as u64 / 3).saturating_sub(1);
        if max_lead >= 1 {
            let lead = ((max_lead as f64 * frac).round() as u64).clamp(1, max_lead);
            out.push((o, lead, i % 2 == 1));
        }
    }
    out
}

fn way(
    (o, lead, cancels): Shape,
    k: usize,
    kn: &LnPickKnobs,
    threads: usize,
    pass: usize,
) -> Probe<'static> {
    let (x, m) = build_input(o, lead, cancels, pass);
    let mut out = pad(o, 3, pass);
    let sqrt_a = kn.sqrt_a;
    let terms = if ln_agm_uses_par_terms(o, lead, cancels, kn, threads) {
        kn.agm_par_terms
    } else {
        kn.agm_terms
    };
    Probe::new("ln_dyn", move || {
        let res = match k {
            0 => ln_dyn_at(black_box(&x), m, &mut out, sqrt_a).expect("X > 0"),
            _ => ln_agm_dyn_terms(terms, black_box(&x), m, &mut out).expect("X > 0"),
        };
        black_box(res);
    })
}

struct LnStack;

impl Stack for LnStack {
    type Id = Shape;
    const WHAT: &'static str = "the dynamic ln pick network";
    const TAG: &'static str = "ln pick network";
    const DUMP: &'static str = "ln";
    const WAYS: &'static [&'static str] = &["ns_series", "ns_agm"];
    const SIZE: (&'static str, &'static str) = ("output precisions", "output limbs o");
    const SPAN: (f64, f64) = (1.0, TOP);
    const SHAPES: &'static str = "logarithms";
    const HIDDEN: usize = crate::tuning::schema::LN_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::LN_NET.2 as usize;
    const THREADS: Option<usize> = Some(LN_NET_INPUTS.len() - 1);

    fn inputs() -> &'static [&'static str] {
        &LN_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &LN_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range(level);
        (format!("outputs of 1 to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Shape>> {
        let (top, kn) = (range(level), LnPickKnobs::read());
        let mut seen: HashSet<Shape> = if unseen {
            points(0, DRAWN.0, TOP).into_iter().collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen {
            (UNSEEN, DRAWN.1)
        } else {
            (0, DRAWN.0)
        };
        let mut out = Vec::new();
        for at @ (o, lead, cancels) in points(start, n, TOP) {
            let can = ln_ways(o, Some(lead));
            if !can[1] || !seen.insert(at) {
                continue;
            }
            let x = ln_net_inputs(o, lead, cancels, &kn, rayon::current_num_threads).to_vec();
            let pool = ln_net_pool(o, lead, cancels, &kn);
            out.push(Cand {
                id: at,
                name: label(at),
                x,
                can: can.to_vec(),
                size: o as f64,
                inside: o as f64 <= top,
                pool,
            });
        }
        out
    }

    fn time_here(&self, level: Level, shapes: &[(Shape, Vec<bool>)], _entry: bool) -> Vec<Run> {
        warm_constants();
        let kn = LnPickKnobs::read();
        let threads = rayon::current_num_threads();
        let (mut runs, mut keep_w) = (
            Vec::with_capacity(shapes.len()),
            Vec::with_capacity(shapes.len()),
        );
        for &(at @ (o, lead, cancels), _) in shapes {
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> =
                (0..K).map(|k| (k, way(at, k, &kn, threads, 0))).collect();
            for (k, p) in probes.iter_mut() {
                ns[*k] = once(p);
            }
            let first = ns[0].min(ns[1]);
            for (k, p) in probes.iter_mut() {
                if ns[*k] > HOPELESS * first {
                    ns[*k] = ns[*k].min(once(p));
                }
            }
            let best = ns[0].min(ns[1]);
            keep_w.push([0, 1].map(|k| ns[k] <= HOPELESS * best));
            let live = way_index(dyn_ln_pick_at(o, Some(lead), cancels, &kn, || threads));
            runs.push(Run {
                ns: ns.to_vec(),
                pass: [ns.to_vec(), ns.to_vec()],
                entry: 0.0,
                live,
            });
        }
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for (&(at, _), want) in shapes.iter().zip(&keep_w) {
                probes.extend(
                    (0..K)
                        .filter(|&k| want[k])
                        .map(|k| way(at, k, &kn, threads, pass)),
                );
            }
            probes
        });
        let mut i = 0;
        for (run, want) in runs.iter_mut().zip(&keep_w) {
            for k in (0..K).filter(|&k| want[k]) {
                (run.ns[k], run.pass[0][k], run.pass[1][k]) =
                    (timed.ns[i], timed.passes[0][i], timed.passes[1][i]);
                i += 1;
            }
        }
        runs
    }

    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    fn own(t: f64, _: f64) -> f64 {
        t
    }

    fn threads_input(c: &Cand<Shape>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }

    fn adjust_inputs(c: &Cand<Shape>, x: &mut [f32], threads: usize) {
        let kn = LnPickKnobs::read();
        let (o, lead, cancels) = c.id;
        let fresh = ln_net_inputs(o, lead, cancels, &kn, || threads);
        x.copy_from_slice(&fresh);
    }
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(level, false, None) {
        Ok(t) => keep(
            "ln_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("ln_pick network: {e}"),
    }
    out
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&LnStack, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&LnStack, level, path)
}
