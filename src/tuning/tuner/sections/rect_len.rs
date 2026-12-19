//! Rect's block length network (docs/nn_dispatch.md, "Rect's block length"): which rung of
//! `utils::series::RECT_LADDER` a dynamic rect runs at, from `Shape::inputs` (the series' pick
//! network's). Candidates are the series family's shapes rect can sum, their inputs computed and
//! nothing timed; the council's tune is `tuner/council.rs`'s, this rect's side of it
//! (`RectStack`). A shape is timed at the rungs near its best alone: read once each from the live
//! network's rung outward, two passes on those within `BAND` of the fastest.

use super::series::framed;
use super::series_net::{range, reference, walk, Id, Visit, PER_UNIT};
use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained};
use crate::tuning::tuner::design::UNSEEN;
use crate::tuning::tuner::measure::{time_fit, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::series::{rect_rung_len, rect_rungs, Series, SeriesNode, Shape, RECT_LADDER};
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;
use std::rc::Rc;

const R: usize = RECT_LADDER.len();
const F: usize = Shape::RECT_INPUTS.len();
// The thorough range's frames (the series' network's).
const TOP: f64 = 4096.0;
// A frame of this many limbs may run its products on the pool: the shape is timed on one thread
// too. Under every pool gate that reads a frame's limbs.
const POOL_FROM: usize = 128;
/// A rung past this many times its shape's fastest is read once, and two in a row end a walk.
/// Every rung the walk does not reach is charged the last it read that way: a lower bound.
const BAND: f64 = 1.3;

// A candidate of the family: rect can sum it.
struct Cands {
    reach: (f64, u64),
    list: Vec<Cand<Id>>,
    seen: HashSet<String>,
}

impl Visit for Cands {
    fn series<C: Series + 'static>(&mut self, id: Id, name: String, ctx: C, w: usize) {
        let Some((zeros, len, (a, b))) = framed(&ctx, w) else {
            return;
        };
        let node = ctx.dyn_ctx();
        if !(<C::Dyn as SeriesNode>::RECT
            && <C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros).rect)
            || !self.seen.insert(name.clone())
        {
            return;
        }
        let shape = <C::Dyn as SeriesNode>::shape(&node, a, b, len, zeros);
        let n = rect_rungs(b - a);
        self.list.push(Cand {
            id,
            name,
            x: shape.inputs(1)[3..].to_vec(),
            can: (0..R).map(|i| i < n).collect(),
            size: w as f64,
            inside: w as f64 <= self.reach.0 && w as u64 * (b - a) <= self.reach.1,
            pool: len >= POOL_FROM,
        });
    }
}

// A shape's terms and the live network's rung for it on the thread that asks.
struct Look(u64, usize);

impl Visit for Look {
    fn series<C: Series + 'static>(&mut self, _: Id, _: String, ctx: C, w: usize) {
        let (zeros, len, (a, b)) = framed(&ctx, w).expect("a candidate has a frame");
        let shape = <C::Dyn as SeriesNode>::shape(&ctx.dyn_ctx(), a, b, len, zeros);
        *self = Look(
            b - a,
            shape.rect_rung_at(
                crate::tuning::k::rect_len::net(),
                rayon::current_num_threads(),
            ),
        );
    }
}

// Rect forced at each of `ms`.
struct Build<'p> {
    ms: &'p [usize],
    probes: &'p mut Vec<Probe<'static>>,
}

impl Visit for Build<'_> {
    fn series<C: Series + 'static>(&mut self, _: Id, _: String, ctx: C, w: usize) {
        let (zeros, len, (a, b)) = framed(&ctx, w).expect("a candidate has a frame");
        let ctx = Rc::new(ctx);
        for &m in self.ms {
            let (ctx, mut out) = (ctx.clone(), vec![0u64; len]);
            self.probes.push(Probe::new("rect", move || {
                black_box(<C::Dyn as SeriesNode>::rect(
                    &ctx.dyn_ctx(),
                    a,
                    b,
                    zeros,
                    &mut out,
                    Some(m),
                ));
            }));
        }
    }
}

fn probes(id: Id, ms: &[usize]) -> Vec<Probe<'static>> {
    let mut probes = Vec::new();
    walk(
        0,
        0,
        Some(id),
        &mut Build {
            ms,
            probes: &mut probes,
        },
    );
    probes
}

// Each of a shape's `n` rungs near its best read once: from `start` down, then up, until two in a
// row read past `BAND` times the fastest so far. Those not reached are charged the last read that
// way (a lower bound: past the walk's end a rung's time rises).
fn walk_rungs(id: Id, terms: u64, start: usize, n: usize) -> [f64; R] {
    let mut ns = [f64::NAN; R];
    let time = |i: usize| once(&mut probes(id, &[rect_rung_len(i, terms)])[0]);
    ns[start] = time(start);
    let mut best = ns[start];
    for up in [false, true] {
        let (mut i, mut over) = (start, 0);
        while over < 2 {
            i = match up {
                false if i > 0 => i - 1,
                true if i + 1 < n => i + 1,
                _ => break,
            };
            ns[i] = time(i);
            best = best.min(ns[i]);
            over = if ns[i] > BAND * best { over + 1 } else { 0 };
        }
    }
    let first = (0..n)
        .find(|&i| ns[i].is_finite())
        .expect("the start is read");
    for i in 0..n {
        if ns[i].is_nan() {
            ns[i] = ns[if i < first { first } else { i - 1 }];
        }
    }
    ns
}

/// Rect's side of a pick network's tune.
struct RectStack;

impl Stack for RectStack {
    type Id = Id;
    const WHAT: &'static str = "rect's block length network";
    const TAG: &'static str = "rect block length network";
    const DUMP: &'static str = "rect_len";
    // Rect at each rung of RECT_LADDER: the dump's columns.
    const WAYS: &'static [&'static str] = &[
        "m1", "m2", "m3", "m4", "m6", "m8", "m11", "m16", "m23", "m32", "m45", "m64", "m91",
        "m128", "m181", "m256", "m362", "m512", "m724", "m1024",
    ];
    // Neighbouring rungs are near ties by nature: the stop does not count them as a split.
    const NEAR: usize = 1;
    const LIVE: &'static str = "the live network's lengths";
    const SIZE: (&'static str, &'static str) = ("frames", "frame");
    const SPAN: (f64, f64) = (4.0, TOP);
    const SHAPES: &'static str = "synthetic series rect can sum";
    const OUTPUTS: usize = crate::tuning::schema::RECT_LEN_NET.2 as usize;
    // Per 2026-12-01 ruling (docs/nn_dispatch.md): shape-only 20-rung classifier keeps time-weighted
    // loss under 1.0% while unseen mean plateaus around 1.1%-1.4% due to per-rung fill steps.
    const ACCEPT_MEAN: f64 = 0.015;
    const THREADS: Option<usize> = Some(F - 1);

    fn inputs() -> &'static [&'static str] {
        &Shape::RECT_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &Shape::RECT_INPUT_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let (frames, work) = range(level);
        (
            format!(
                "frames to {frames} limbs, a probe's work to 2^{}",
                work.ilog2()
            ),
            frames,
        )
    }

    // The series' network's shapes (the same names, so one stack's collection names the other's)
    // that rect can sum.
    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Id>> {
        let (from, per) = if unseen {
            (UNSEEN, PER_UNIT / 6)
        } else {
            (0, PER_UNIT)
        };
        let mut c = Cands {
            reach: range(level),
            list: Vec::new(),
            seen: HashSet::new(),
        };
        walk(from, per, None, &mut c);
        c.list
    }

    // Each shape's rungs near its best read once (`walk_rungs`, from the live network's rung),
    // and those within `BAND` of the fastest through `time_fit`. Nothing is the entry's: a rung's
    // time is rect forced there.
    fn time_here(&self, level: Level, shapes: &[(Id, Vec<bool>)], _: bool) -> Vec<Run> {
        let (mut runs, mut bands) = (
            Vec::with_capacity(shapes.len()),
            Vec::with_capacity(shapes.len()),
        );
        for (id, can) in shapes {
            let mut look = Look(0, 0);
            walk(0, 0, Some(*id), &mut look);
            let n = can.iter().filter(|&&c| c).count();
            let ns = walk_rungs(*id, look.0, look.1.min(n - 1), n);
            let best = ns
                .iter()
                .copied()
                .filter(|t| t.is_finite())
                .fold(f64::INFINITY, f64::min);
            bands.push((
                look.0,
                (0..n)
                    .filter(|&i| ns[i] <= BAND * best)
                    .collect::<Vec<usize>>(),
            ));
            let mut run = Run::new(R);
            run.live = look.1;
            for i in 0..n {
                (run.ns[i], run.pass[0][i], run.pass[1][i]) = (ns[i], ns[i], ns[i]);
            }
            runs.push(run);
        }
        let timed = time_fit(level, |_| {
            let mut all = Vec::new();
            for ((id, _), (terms, band)) in shapes.iter().zip(&bands) {
                let ms: Vec<usize> = band.iter().map(|&i| rect_rung_len(i, *terms)).collect();
                all.extend(probes(*id, &ms));
            }
            all
        });
        let mut at = 0;
        for (run, (_, band)) in runs.iter_mut().zip(&bands) {
            for &i in band {
                (run.ns[i], run.pass[0][i], run.pass[1][i]) =
                    (timed.ns[at], timed.passes[0][at], timed.passes[1][at]);
                at += 1;
            }
        }
        runs
    }

    // The series' own: Horner forced on a fixed series.
    fn reference(&self) -> f64 {
        reference()
    }

    fn own(t: f64, _: f64) -> f64 {
        t
    }
}

/// The section's tune: the network trained at `level`'s range (the batch's floors, engines and
/// network in force, which rect's powers run on).
pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(level, false, None) {
        Ok(t) => keep(
            "rect_len",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("rect's block length network: {e}"),
    }
    out
}

/// Rect's block length network trained at `level`'s range and reported: `cargo tune rect --net`.
pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&RectStack, level, analyze, timings)
}

/// `cargo tune rect --net --collect FILE`.
pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&RectStack, level, path)
}
