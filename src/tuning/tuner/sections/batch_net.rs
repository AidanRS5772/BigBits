//! The batch's pick network (docs/nn_dispatch.md, "The batch"): which way a component past the
//! batch's floors takes (term by term, the shared transform, products apart), from
//! `utils::mul::BATCH_NET_INPUTS`. Candidates are the batch section's form sets but the one
//! product (its family, the family's windows, and its callers' batches as they hand them),
//! scattered over the thorough range, their inputs computed and nothing timed. The council's tune
//! is `tuner/council.rs`'s; this is the batch's side of it (`BatchStack`).

use super::batch::{case, family, lens_of, Engine, Shape, CALLERS, FULL, TOPS, WINDOW_SETS};
use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS};
use crate::tuning::tuner::design::{scatter, scatter3, UNSEEN};
use crate::tuning::tuner::measure::{pad, time_fit, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::mul::{
    batch_mul_static_at, batch_out_lens, batch_static_facts_at, fft_batch_mul_static,
    ntt_batch_mul_static, BatchFacts, BatchKnobs, BatchStaticFacts, BatchStaticKnobs, Form,
    BATCH_NET_GROUPS, BATCH_NET_INPUTS, BATCH_STATIC_NET_GROUPS, BATCH_STATIC_NET_INPUTS,
};
use crate::utils::net::plog2;
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;

// The family's form sets a network decides for: every one but the one product (4).
const FAMILY: [usize; 10] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10];
// The thorough range: the longest input a component reads, from 64 limbs to this many.
const TOP: f64 = 32768.0;
// Points drawn over the thorough range before those under the floors are dropped, for the
// candidates and for the unseen. 8,000 were too few: the loop timed every one before its stop
// decided (2026-12-01).
const DRAWN: (usize, usize) = (16000, 4000);
const F: usize = BATCH_NET_INPUTS.len();
// The four ways: term by term, shared FFT, shared NTT, products apart.
const K: usize = 4;

/// A level's range: the longest input to this many limbs (the user's decision: the range and the
/// stop follow the level, nothing else; the stop is the council's).
fn range(level: Level) -> f64 {
    match level {
        Level::Quick => 8192.0,
        Level::Normal => 16384.0,
        Level::Thorough => TOP,
    }
}

/// What a candidate's batch is built from on any thread: a form set, the longest input, the
/// ratio of the others, and the windows (`batch::case`).
type Point = (usize, f64, f64, usize);

// A point's batch and its one component's facts with floors zeroed (so `batch_pick` trains over
// the full `[64, TOP]` span before `batch` sweeps its pre-NN floors); None where the dispatcher
// has no choice to make there (one product, several components, or no transform that can run).
fn build(at: Point) -> (Shape, Option<BatchFacts>) {
    let shape = case(at.0, at.1, at.2, at.3);
    let kn = BatchKnobs {
        terms_to: 0,
        sparse_to: 0,
        ..BatchKnobs::read()
    };
    let mut facts = shape.facts(&kn);
    let one = facts.len() == 1
        && !facts[0].floored
        && (facts[0].can[1] || facts[0].can[2] || facts[0].can[3]);
    (shape, if one { facts.pop() } else { None })
}

// `n` points from `start` in each of three stretches of the sequence: four in ten of the family's
// sets in full, a quarter under its windows, the rest its callers' own.
fn points(start: usize, n: usize) -> Vec<Point> {
    let sizes = (64.0, TOP);
    let full = scatter(start, 2 * n / 5, sizes, (0.25, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| (FAMILY[i % FAMILY.len()], l, r, FULL));
    let windows = scatter3(start + 50_000, n / 4, sizes, (0.25, 1.0), TOPS)
        .into_iter()
        .enumerate()
        .map(|(i, (l, r, t))| (WINDOW_SETS[i % WINDOW_SETS.len()], l, r, t.round() as usize));
    let callers = scatter(start + 100_000, n - 2 * n / 5 - n / 4, sizes, (0.25, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| (CALLERS[i % CALLERS.len()], l, r, FULL));
    full.chain(windows).chain(callers).collect()
}

// A way's probe for a batch, or None where it can't run.
fn way(shape: &Shape, facts: &BatchFacts, k: usize, pass: usize) -> Option<Probe<'static>> {
    match k {
        0 => Some(shape.probe(Engine::Terms, pass)),
        1 => facts.can[1].then(|| shape.probe(Engine::Fft("fft"), pass)),
        2 => facts.can[2].then(|| shape.probe(Engine::Ntt, pass)),
        _ => facts.can[3].then(|| shape.probe(Engine::Apart, pass)),
    }
}

/// The batch's side of a pick network's tune.
struct BatchStack;

impl Stack for BatchStack {
    type Id = Point;
    const WHAT: &'static str = "the batch's pick network";
    const TAG: &'static str = "batch pick network";
    const DUMP: &'static str = "batch";
    // Apart from the inputs' names: the dump's columns.
    const WAYS: &'static [&'static str] = &["ns_terms", "ns_fft", "ns_ntt", "ns_apart"];
    const LIVE: &'static str = "the live network's picks";
    const SIZE: (&'static str, &'static str) = ("longest inputs", "longest input");
    const SPAN: (f64, f64) = (64.0, TOP);
    const SHAPES: &'static str = "batches";
    const OUTPUTS: usize = crate::tuning::schema::BATCH_NET.2 as usize;
    const THREADS: Option<usize> = Some(F - 1);

    fn inputs() -> &'static [&'static str] {
        &BATCH_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &BATCH_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range(level);
        (format!("longest inputs of 64 to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Point>> {
        let top = range(level);
        let (start, n) = if unseen {
            (UNSEEN, DRAWN.1)
        } else {
            (0, DRAWN.0)
        };
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for at in points(start, n) {
            let (shape, Some(facts)) = build(at) else {
                continue;
            };
            let name = shape.label();
            if !seen.insert(name.clone()) {
                continue;
            }
            let size = facts.longest as f64;
            out.push(Cand {
                id: at,
                name,
                x: facts.x,
                can: facts.can.to_vec(),
                size,
                inside: size <= top,
                pool: facts.pool,
            });
        }
        out
    }

    // Each way of a shape once (twice where it reads hopeless), and those within `HOPELESS` of
    // the fastest, through `time_fit`. `live` is the live network's pick on the pool the call is
    // on. `own(t, _) -> t` never reads `run.entry`, so the dispatcher itself is not timed here.
    fn time_here(&self, level: Level, shapes: &[(Point, Vec<bool>)], _entry: bool) -> Vec<Run> {
        let built: Vec<(Shape, BatchFacts)> = shapes
            .iter()
            .map(|(at, _)| build(*at))
            .map(|(s, f)| (s, f.expect("a candidate has a choice")))
            .collect();
        let (mut runs, mut keep) = (
            Vec::with_capacity(shapes.len()),
            Vec::with_capacity(shapes.len()),
        );
        let net = BatchKnobs::read().net;
        for (shape, facts) in &built {
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> = (0..K)
                .filter_map(|k| way(shape, facts, k, 0).map(|p| (k, p)))
                .collect();
            for (k, p) in probes.iter_mut() {
                ns[*k] = once(p);
            }
            let least = |ns: &[f64; K]| {
                ns.iter()
                    .copied()
                    .filter(|t| t.is_finite())
                    .fold(f64::INFINITY, f64::min)
            };
            let first = least(&ns);
            for (k, p) in probes.iter_mut() {
                if ns[*k] > HOPELESS * first {
                    ns[*k] = ns[*k].min(once(p));
                }
            }
            let best = least(&ns);
            keep.push([0, 1, 2, 3].map(|k| ns[k] <= HOPELESS * best));
            runs.push(Run {
                ns: ns.to_vec(),
                pass: [ns.to_vec(), ns.to_vec()],
                entry: f64::NAN,
                live: facts.net_pick(net, rayon::current_num_threads()),
            });
        }
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for ((shape, facts), want) in built.iter().zip(&keep) {
                probes.extend(
                    (0..K)
                        .filter(|&k| want[k])
                        .filter_map(|k| way(shape, facts, k, pass)),
                );
            }
            probes
        });
        let mut at = 0;
        for (run, want) in runs.iter_mut().zip(&keep) {
            for k in (0..K).filter(|&k| want[k]) {
                (run.ns[k], run.pass[0][k], run.pass[1][k]) =
                    (timed.ns[at], timed.passes[0][at], timed.passes[1][at]);
                at += 1;
            }
        }
        runs
    }

    // A complex product of 512 limbs term by term. Run for 30 ms before it is read: a thread
    // back from a sleep is on an idle core, which reads slow by itself.
    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    // An engine forced runs alone: the dispatcher's work is in none of them.
    fn own(t: f64, _: f64) -> f64 {
        t
    }

    // The dispatcher reads the pool's size only where the pool can matter (batch_net_pool).
    fn threads_input(c: &Cand<Point>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }
}

/// The section's tune: the network trained at `level`'s range (the batch's floors and prices in
/// force, which `batch` has tuned before it).
pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(level, false, None) {
        Ok(t) => keep(
            "batch_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("the batch's pick network: {e}"),
    }
    out
}

/// The batch's pick network trained at `level`'s range and reported: `cargo tune batch --net`.
pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&BatchStack, level, analyze, timings)
}

/// `cargo tune batch --net --collect FILE`.
pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&BatchStack, level, path)
}

// --- Static (`no_std`) 3-way batch pick network (`batch_static_pick.net`) ---

const STATIC_N: usize = 8192;
const STATIC_TOP: f64 = 3800.0;
const STATIC_K: usize = 3;

fn static_range(level: Level) -> f64 {
    match level {
        Level::Quick => 1024.0,
        Level::Normal => 2048.0,
        Level::Thorough => STATIC_TOP,
    }
}

type StaticPoint = (usize, [usize; 4]);

fn static_label((set, lens): StaticPoint) -> String {
    format!("s{set}:{lens:?}")
}

fn static_build(at @ (set, lens): StaticPoint, kn: &BatchStaticKnobs) -> Option<BatchStaticFacts> {
    let forms = family(set);
    let ins_v = lens.map(|l| vec![u64::MAX; l]);
    let ins = [&ins_v[0][..], &ins_v[1], &ins_v[2], &ins_v[3]];
    let out_lens = batch_out_lens(&ins, &forms);
    if out_lens.into_iter().max().unwrap_or(0) > STATIC_N {
        return None;
    }
    let mut facts = batch_static_facts_at::<STATIC_N, 4, 3>(&ins, &forms, kn);
    let one = facts.len() == 1 && !facts[0].floored && (facts[0].can[1] || facts[0].can[2]);
    let _ = at;
    if one {
        facts.pop()
    } else {
        None
    }
}

fn static_way((set, lens): StaticPoint, k: usize, pass: usize) -> Probe<'static> {
    let forms: [Form<4>; 3] = family(set);
    let ins_v: [PadBuf; 4] =
        std::array::from_fn(|i| pad(lens[i], 31 * (i as u64 + 1) + lens[i] as u64, pass));
    let out_lens =
        batch_out_lens(&[&ins_v[0][..], &ins_v[1], &ins_v[2], &ins_v[3]], &forms).map(|l| l.max(1));
    let mut outs: [PadBuf; 3] = std::array::from_fn(|j| pad(out_lens[j], 7 + j as u64, pass));
    let terms_kn = BatchStaticKnobs {
        terms_to: usize::MAX,
        ..BatchStaticKnobs::read()
    };
    Probe::new("batch_static", move || {
        let ins = black_box([&ins_v[0][..], &ins_v[1], &ins_v[2], &ins_v[3]]);
        let [o0, o1, o2] = &mut outs;
        match k {
            0 => {
                black_box(batch_mul_static_at::<STATIC_N, 4, 3>(
                    ins,
                    &forms,
                    [o0, o1, o2],
                    &terms_kn,
                ))
                .unwrap();
            }
            1 => {
                black_box(fft_batch_mul_static::<STATIC_N, 4, 3>(
                    ins,
                    &forms,
                    [o0, o1, o2],
                ))
                .unwrap();
            }
            _ => {
                black_box(ntt_batch_mul_static::<STATIC_N, 4, 3>(
                    ins,
                    &forms,
                    [o0, o1, o2],
                ))
                .unwrap();
            }
        }
    })
}

struct BatchStaticStack;

impl Stack for BatchStaticStack {
    type Id = StaticPoint;
    const WHAT: &'static str = "the static batch pick network";
    const TAG: &'static str = "batch_static pick network";
    const DUMP: &'static str = "batch_static";
    const WAYS: &'static [&'static str] = &["ns_terms", "ns_fft", "ns_ntt"];
    const LIVE: &'static str = "the live static network's picks";
    const SIZE: (&'static str, &'static str) = ("longest inputs", "longest input");
    const SPAN: (f64, f64) = (64.0, STATIC_TOP);
    const SHAPES: &'static str = "static batches";
    const HIDDEN: usize = crate::tuning::schema::BATCH_STATIC_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::BATCH_STATIC_NET.2 as usize;
    const THREADS: Option<usize> = None;

    fn inputs() -> &'static [&'static str] {
        &BATCH_STATIC_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &BATCH_STATIC_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = static_range(level);
        (format!("static longest inputs of 64 to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<StaticPoint>> {
        let top = static_range(level);
        let kn = BatchStaticKnobs {
            terms_to: 0,
            ..BatchStaticKnobs::read()
        };
        let gen = |start: usize, n: usize| -> Vec<StaticPoint> {
            scatter(start, n, (64.0, STATIC_TOP), (0.25, 1.0))
                .into_iter()
                .enumerate()
                .map(|(i, (l, r))| (FAMILY[i % FAMILY.len()], lens_of(l, r)))
                .collect()
        };
        let mut seen: HashSet<String> = if unseen {
            gen(0, 4000).into_iter().map(static_label).collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen { (UNSEEN, 1000) } else { (0, 4000) };
        let mut out = Vec::new();
        for at in gen(start, n) {
            let name = static_label(at);
            if !seen.insert(name.clone()) {
                continue;
            }
            let Some(facts) = static_build(at, &kn) else {
                continue;
            };
            let size = facts.longest as f64;
            out.push(Cand {
                id: at,
                name,
                x: facts.x,
                can: facts.can.to_vec(),
                size,
                inside: size <= top,
                pool: false,
            });
        }
        out
    }

    fn time_here(
        &self,
        level: Level,
        shapes: &[(StaticPoint, Vec<bool>)],
        _entry: bool,
    ) -> Vec<Run> {
        let owned: Vec<(StaticPoint, Vec<bool>)> = shapes.to_vec();
        crate::tuning::tuner::measure::on_big_stack("static-batch-tuner", move || {
            let kn = BatchStaticKnobs {
                terms_to: 0,
                ..BatchStaticKnobs::read()
            };
            let (mut runs, mut keep_w) = (
                Vec::with_capacity(owned.len()),
                Vec::with_capacity(owned.len()),
            );
            for &(at, ref can) in &owned {
                let mut ns = [f64::NAN; STATIC_K];
                let mut probes: Vec<(usize, Probe)> = (0..STATIC_K)
                    .filter(|&k| can[k])
                    .map(|k| (k, static_way(at, k, 0)))
                    .collect();
                for (k, p) in probes.iter_mut() {
                    ns[*k] = once(p);
                }
                let least = |ns: &[f64; STATIC_K]| {
                    ns.iter()
                        .copied()
                        .filter(|t| t.is_finite())
                        .fold(f64::INFINITY, f64::min)
                };
                let first = least(&ns);
                for (k, p) in probes.iter_mut() {
                    if ns[*k] > HOPELESS * first {
                        ns[*k] = ns[*k].min(once(p));
                    }
                }
                let best = least(&ns);
                keep_w.push([0, 1, 2].map(|k| can[k] && ns[k] <= HOPELESS * best));
                let live = static_build(at, &kn).map_or(0, |f| f.net_pick(kn.net));
                runs.push(Run {
                    ns: ns.to_vec(),
                    pass: [ns.to_vec(), ns.to_vec()],
                    entry: 0.0,
                    live,
                });
            }
            let timed = time_fit(level, |pass| {
                let mut probes = Vec::new();
                for (&(at, _), want) in owned.iter().zip(&keep_w) {
                    probes.extend(
                        (0..STATIC_K)
                            .filter(|&k| want[k])
                            .map(|k| static_way(at, k, pass)),
                    );
                }
                probes
            });
            let mut i = 0;
            for (run, want) in runs.iter_mut().zip(&keep_w) {
                for k in (0..STATIC_K).filter(|&k| want[k]) {
                    (run.ns[k], run.pass[0][k], run.pass[1][k]) =
                        (timed.ns[i], timed.passes[0][i], timed.passes[1][i]);
                    i += 1;
                }
            }
            runs
        })
    }

    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    fn own(t: f64, _: f64) -> f64 {
        t
    }
}

pub fn tune_static(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report_static(level, false, None) {
        Ok(t) => keep(
            "batch_static_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("batch_static_pick network: {e}"),
    }
    out
}

pub fn report_static(
    level: Level,
    analyze: bool,
    timings: Option<&Path>,
) -> Result<Trained, String> {
    council::report(&BatchStaticStack, level, analyze, timings)
}

pub fn collect_static(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&BatchStaticStack, level, path)
}
