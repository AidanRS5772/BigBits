//! The batch's pick network (docs/nn_dispatch.md, "The batch"): which way a component past the
//! batch's floors takes (term by term, the shared transform, products apart), from
//! `utils::mul::BATCH_NET_INPUTS`. Candidates are the batch section's form sets but the one
//! product (its family, the family's windows, and its callers' batches as they hand them),
//! scattered over the thorough range, their inputs computed and nothing timed. The council's tune
//! is `tuner/council.rs`'s; this is the batch's side of it (`BatchStack`).

use super::batch::{case, Engine, Shape, CALLERS, FULL, TOPS, WINDOW_SETS};
use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS};
use crate::tuning::tuner::design::{scatter, scatter3, UNSEEN};
use crate::tuning::tuner::measure::{dump, on_one_thread, time_fit, Level, Probe};
use crate::tuning::tuner::net::{self, Samples};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::mul::{BatchFacts, BatchKnobs, BATCH_NET_GROUPS, BATCH_NET_INPUTS};
use crate::utils::net::plog2;
use std::collections::HashSet;
use std::path::Path;
use std::time::Instant;

// The family's form sets a network decides for: every one but the one product (4).
const FAMILY: [usize; 10] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10];
// The thorough range: the longest input a component reads, from 64 limbs to this many.
const TOP: f64 = 32768.0;
// Points drawn over the thorough range before those under the floors are dropped, for the
// candidates and for the unseen. 8,000 were too few: the loop timed every one before its stop
// decided (2026-12-01).
const DRAWN: (usize, usize) = (16000, 4000);
const F: usize = BATCH_NET_INPUTS.len();
// The ways: term by term, the shared transform, products apart.
const K: usize = 3;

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

// A point's batch and its one component's facts at the live knobs, on the pool the call is on;
// None where the dispatcher has no choice to make there (one product, several components, under a
// floor, or no transform that can run).
fn build(at: Point) -> (Shape, Option<BatchFacts>) {
    let shape = case(at.0, at.1, at.2, at.3);
    let mut facts = shape.facts(&BatchKnobs::read());
    let one = facts.len() == 1 && !facts[0].floored && (facts[0].can[1] || facts[0].can[2]);
    (shape, if one { facts.pop() } else { None })
}

// `n` points from `start` in each of three stretches of the sequence: four in ten of the family's
// sets in full, a quarter under its windows, the rest its callers' own.
fn points(start: usize, n: usize) -> Vec<Point> {
    let sizes = (64.0, TOP);
    let full = scatter(start, 2 * n / 5, sizes, (0.25, 1.0)).into_iter().enumerate().map(|(i, (l, r))| (FAMILY[i % FAMILY.len()], l, r, FULL));
    let windows = scatter3(start + 50_000, n / 4, sizes, (0.25, 1.0), TOPS)
        .into_iter()
        .enumerate()
        .map(|(i, (l, r, t))| (WINDOW_SETS[i % WINDOW_SETS.len()], l, r, t.round() as usize));
    let callers = scatter(start + 100_000, n - 2 * n / 5 - n / 4, sizes, (0.25, 1.0)).into_iter().enumerate().map(|(i, (l, r))| (CALLERS[i % CALLERS.len()], l, r, FULL));
    full.chain(windows).chain(callers).collect()
}

// A way's probe for a batch, or None where it can't run.
fn way(shape: &Shape, facts: &BatchFacts, k: usize, pass: usize) -> Option<Probe<'static>> {
    match k {
        0 => Some(shape.probe(Engine::Terms, pass)),
        1 => facts.can[1].then(|| shape.probe(if facts.ntt { Engine::Ntt } else { Engine::Fft("fft") }, pass)),
        _ => facts.can[2].then(|| shape.probe(Engine::Apart, pass)),
    }
}

/// The batch's side of a pick network's tune.
struct BatchStack;

impl Stack for BatchStack {
    type Id = Point;
    const WHAT: &'static str = "the batch's pick network";
    const TAG: &'static str = "batch pick network";
    const DUMP: &'static str = "batch";
    // Apart from the inputs' names (which have a `terms`, a `shared` and an `apart`): the dump's columns.
    const WAYS: &'static [&'static str] = &["ns_terms", "ns_shared", "ns_apart"];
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
        let (start, n) = if unseen { (UNSEEN, DRAWN.1) } else { (0, DRAWN.0) };
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for at in points(start, n) {
            let (shape, Some(facts)) = build(at) else { continue };
            let name = shape.label();
            if !seen.insert(name.clone()) {
                continue;
            }
            let size = facts.longest as f64;
            out.push(Cand { id: at, name, x: facts.x, can: facts.can.to_vec(), size, inside: size <= top, pool: facts.pool });
        }
        out
    }

    // Each way of a shape once (twice where it reads hopeless), and those within `HOPELESS` of
    // the fastest, with the dispatcher, through `time_fit`. `live` is the live network's pick on
    // the pool the call is on.
    fn time_here(&self, level: Level, shapes: &[(Point, Vec<bool>)], entry: bool) -> Vec<Run> {
        let built: Vec<(Shape, BatchFacts)> = shapes.iter().map(|(at, _)| build(*at)).map(|(s, f)| (s, f.expect("a candidate has a choice"))).collect();
        let (mut runs, mut keep) = (Vec::with_capacity(shapes.len()), Vec::with_capacity(shapes.len()));
        let net = BatchKnobs::read().net;
        for (shape, facts) in &built {
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> = (0..K).filter_map(|k| way(shape, facts, k, 0).map(|p| (k, p))).collect();
            for (k, p) in probes.iter_mut() {
                ns[*k] = once(p);
            }
            let least = |ns: &[f64; K]| ns.iter().copied().filter(|t| t.is_finite()).fold(f64::INFINITY, f64::min);
            let first = least(&ns);
            for (k, p) in probes.iter_mut() {
                if ns[*k] > HOPELESS * first {
                    ns[*k] = ns[*k].min(once(p));
                }
            }
            let best = least(&ns);
            keep.push([0, 1, 2].map(|k| ns[k] <= HOPELESS * best));
            runs.push(Run { ns: ns.to_vec(), pass: [ns.to_vec(), ns.to_vec()], entry: f64::NAN, live: facts.net_pick(net, rayon::current_num_threads()) });
        }
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for ((shape, facts), want) in built.iter().zip(&keep) {
                probes.extend((0..K).filter(|&k| want[k]).filter_map(|k| way(shape, facts, k, pass)));
                if entry {
                    probes.push(shape.dispatch_probe("entry", BatchKnobs::read(), pass));
                }
            }
            probes
        });
        let mut at = 0;
        for (run, want) in runs.iter_mut().zip(&keep) {
            for k in (0..K).filter(|&k| want[k]) {
                (run.ns[k], run.pass[0][k], run.pass[1][k]) = (timed.ns[at], timed.passes[0][at], timed.passes[1][at]);
                at += 1;
            }
            if entry {
                run.entry = timed.ns[at];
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
        Ok(t) => keep("batch_pick", &mut out, Tuned { key: "net", value: Value::Net(t.weights), evidence: t.evidence }),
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
