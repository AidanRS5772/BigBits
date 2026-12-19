//! Dynamic Burnikel-Ziegler top-block pick network (`bz_top_pick.net`): 2-way dispatch between
//! Knuth (0) and a padded 2/1 block (1) for top blocks with divisor `d > div.bz`.

use super::div::{numerator, placed_divisor};
use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{pad, time_fit, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::div::{
    bz_top_net_inputs, bz_top_net_pool, bz_top_pick_at, div_prepared_dyn, division_preflight,
    BzTopKnobs, DivAlg, BZ_TOP_FORCE, BZ_TOP_NET_GROUPS, BZ_TOP_NET_INPUTS,
};
use crate::utils::net::plog2;
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;
use std::sync::atomic::Ordering;

const K: usize = 2;
const TOP: f64 = 16_384.0;

fn range(level: Level) -> f64 {
    match level {
        Level::Quick => 4096.0,
        Level::Normal => 8192.0,
        Level::Thorough => TOP,
    }
}

// Single top block (blocks == 0, logical quotient q = top <= d): BZ_TOP_FORCE = 2 forces Knuth,
// 1 forces the padded 2/1 block.
fn way((d, top): (usize, usize), k: usize, pass: usize) -> Probe<'static> {
    let dv = placed_divisor(d, pass);
    let n = numerator(top, d, pass);
    let mut quo = pad(top - 1, 7, pass);
    let force: u8 = if k == 0 { 2 } else { 1 };
    Probe::new("bz_top", move || {
        BZ_TOP_FORCE.store(force, Ordering::Relaxed);
        let r = division_preflight(&n, &dv, &mut quo).expect("nonempty request");
        let hi = div_prepared_dyn(black_box(&n), black_box(&dv), &mut quo, r, DivAlg::BZ);
        BZ_TOP_FORCE.store(0, Ordering::Relaxed);
        black_box(hi);
    })
}

struct BzTopStack;

impl Stack for BzTopStack {
    type Id = (usize, usize);
    const WHAT: &'static str = "dynamic BZ's top-block pick network";
    const TAG: &'static str = "bz_top pick network";
    const DUMP: &'static str = "bz_top";
    const WAYS: &'static [&'static str] = &["ns_knuth", "ns_padded"];
    const SIZE: (&'static str, &'static str) = ("divisor widths", "divisor d");
    const SPAN: (f64, f64) = (64.0, TOP);
    const SHAPES: &'static str = "BZ top blocks";
    const HIDDEN: usize = crate::tuning::schema::BZ_TOP_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::BZ_TOP_NET.2 as usize;
    const THREADS: Option<usize> = Some(BZ_TOP_NET_INPUTS.len() - 1);

    fn inputs() -> &'static [&'static str] {
        &BZ_TOP_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &BZ_TOP_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range(level);
        (format!("divisors past div.bz up to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<(usize, usize)>> {
        let (top_lim, kn) = (range(level), BzTopKnobs::read());
        let lo = (kn.bz_leaf + 1).max(4) as f64;
        let gen = |start: usize, n: usize| -> Vec<(usize, usize)> {
            scatter(start, n, (lo, TOP), (0.02, 1.0))
                .into_iter()
                .filter_map(|(d_raw, fill)| {
                    let d = d_raw.round() as usize;
                    let top = ((d as f64 * fill).round() as usize).clamp(2, d);
                    (d > kn.bz_leaf).then_some((d, top))
                })
                .collect()
        };
        let mut seen: HashSet<(usize, usize)> = if unseen {
            gen(0, 2400).into_iter().collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen { (UNSEEN, 600) } else { (0, 2400) };
        let mut out = Vec::new();
        for at @ (d, top) in gen(start, n) {
            if !seen.insert(at) {
                continue;
            }
            out.push(Cand {
                id: at,
                name: format!("bz_top d={d} top={top}"),
                x: bz_top_net_inputs(d, top, &kn, rayon::current_num_threads).to_vec(),
                can: vec![true, true],
                size: d as f64,
                inside: d as f64 <= top_lim,
                pool: bz_top_net_pool(d, &kn),
            });
        }
        out
    }

    fn time_here(
        &self,
        level: Level,
        shapes: &[((usize, usize), Vec<bool>)],
        _entry: bool,
    ) -> Vec<Run> {
        let kn = BzTopKnobs::read();
        let (mut runs, mut keep_w) = (
            Vec::with_capacity(shapes.len()),
            Vec::with_capacity(shapes.len()),
        );
        for &(at @ (d, top), _) in shapes {
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> = (0..K).map(|k| (k, way(at, k, 0))).collect();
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
            runs.push(Run {
                ns: ns.to_vec(),
                pass: [ns.to_vec(), ns.to_vec()],
                entry: 0.0,
                live: bz_top_pick_at(d, top, &kn, rayon::current_num_threads) as usize,
            });
        }
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for (&(at, _), want) in shapes.iter().zip(&keep_w) {
                probes.extend((0..K).filter(|&k| want[k]).map(|k| way(at, k, pass)));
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

    fn threads_input(c: &Cand<(usize, usize)>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(level, false, None) {
        Ok(t) => keep(
            "bz_top_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("bz_top_pick network: {e}"),
    }
    out
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&BzTopStack, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&BzTopStack, level, path)
}
