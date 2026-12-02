//! A test, not a tune (docs/nn_dispatch.md, "Rect's block length: the test"): rect's time at each
//! rung of a ladder of block lengths about √2 apart, on the series family's shapes that rect can
//! sum (`series_net`'s candidates), for `scripts/nn_tuner/rect.py` to train classifiers on.
//! Nothing in the library reads its output.
//!
//! `cargo tune series --rect-lengths FILE [--level L] [--shapes N] [--one-thread] [--dry]`

use super::series::{framed, ALGS};
use super::series_net::{candidates, range, walk, Id, Visit, PER_UNIT};
use crate::tuning::tuner::council::once;
use crate::tuning::tuner::design::UNSEEN;
use crate::tuning::tuner::measure::{on_one_thread, time_fit, Level, Probe};
use crate::utils::series::{Eligible, Series, SeriesEq, SeriesNode, Shape};
use std::fmt::Write as _;
use std::hint::black_box;
use std::io::Write as _;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

/// The ladder: round(√2^i), 1 to 1,024. A range of t terms allows the rungs under t and the
/// first at or past it, which runs at t: every term in one block, which needs no block product.
pub const LADDER: [usize; 20] = [1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024];
const R: usize = LADDER.len();
// A rung past this many times its shape's fastest is read once, and two in a row end a walk.
const BAND: f64 = 1.3;
// Shapes whose probes share one `time_fit`'s shuffled rounds.
const CHUNK: usize = 32;

// A shape as the collection sees it before timing.
struct Info {
    name: String,
    w: usize,
    terms: u64,
    x_bits: u64,
    len: usize,
    // The series' pick (0 Horner, 1 rect, 2 binary splitting) on the thread that asks.
    live: usize,
    // The equations' block length and rect's predicted ns there.
    eq_m: usize,
    eq_ns: f64,
    // The equations' decision of the length: the shape, `rect_len`, and one pricing more.
    decide_ns: f64,
    inputs: Vec<f32>,
}

struct Look(Option<Info>);

impl Visit for Look {
    fn series<C: Series + 'static>(&mut self, _: Id, name: String, ctx: C, w: usize) {
        let (zeros, len, (a, b)) = framed(&ctx, w).expect("a candidate has a frame");
        let node = ctx.dyn_ctx();
        let only = Eligible { horner: false, rect: true };
        let shape: Shape = <C::Dyn as SeriesNode>::shape(&node, a, b, len, zeros);
        let (eq_m, eq_ns) = shape.predictions_at(only, &SeriesEq::read()).rect.expect("rect can sum it");
        let alg = <C::Dyn as SeriesNode>::dispatch(&node, a, b, len, zeros);
        let mut p = Probe::new("decide", || {
            let s = <C::Dyn as SeriesNode>::shape(&node, a, b, len, zeros);
            black_box(s.predictions_at(only, &SeriesEq::read()));
        });
        let decide_ns = once(&mut p);
        self.0 = Some(Info {
            name,
            w,
            terms: b - a,
            x_bits: shape.dials()[6] as u64,
            len,
            live: ALGS.iter().position(|&x| x == alg).expect("one of the three"),
            eq_m,
            eq_ns,
            decide_ns,
            inputs: shape.inputs(rayon::current_num_threads()).to_vec(),
        });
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
            self.probes.push(Probe::new(format!("rect m {m}"), move || {
                black_box(<C::Dyn as SeriesNode>::rect(&ctx.dyn_ctx(), a, b, zeros, &mut out, Some(m)));
            }));
        }
    }
}

// Rung i's block length on a range of `terms`.
fn rung(i: usize, terms: u64) -> usize {
    LADDER[i].min(usize::try_from(terms).unwrap_or(usize::MAX))
}

fn probes(id: Id, ms: &[usize]) -> Vec<Probe<'static>> {
    let mut probes = Vec::new();
    walk(0, 0, Some(id), &mut Build { ms, probes: &mut probes });
    probes
}

// Rungs a range of `terms` allows: those under it and the first at or past it.
fn allowed(terms: u64) -> usize {
    (LADDER.iter().take_while(|&&m| (m as u64) < terms).count() + 1).min(R)
}

// Each rung near the equations' length read once: from the rung nearest it down, then up, until
// two in a row read past `BAND` times the fastest so far.
fn walk_rungs(id: Id, info: &Info) -> [f64; R] {
    let cap = allowed(info.terms);
    let near = |m: usize| (m as f64).ln();
    let start = (0..cap).min_by(|&i, &j| (near(LADDER[i]) - near(info.eq_m)).abs().total_cmp(&(near(LADDER[j]) - near(info.eq_m)).abs())).expect("rung 1 is allowed");
    let mut ns = [f64::NAN; R];
    let time = |i: usize| once(&mut probes(id, &[rung(i, info.terms)])[0]);
    ns[start] = time(start);
    let mut best = ns[start];
    for up in [false, true] {
        let (mut i, mut over) = (start, 0);
        while over < 2 {
            i = match up {
                false if i > 0 => i - 1,
                true if i + 1 < cap => i + 1,
                _ => break,
            };
            ns[i] = time(i);
            best = best.min(ns[i]);
            over = if ns[i] > BAND * best { over + 1 } else { 0 };
        }
    }
    ns
}

// 0..n in an order fixed by `seed`: the sets' shapes interleaved, so no set is timed in one stretch.
fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        order.swap(i, (x % (i as u64 + 1)) as usize);
    }
    order
}

// `n` of the candidates rect can sum within the level's range, evenly over their sequence.
fn pick(level: Level, from: usize, per: usize, n: usize) -> Vec<Id> {
    let c: Vec<Id> = candidates(from, per, range(level)).into_iter().filter(|c| c.can[1] && c.inside).map(|c| c.id).collect();
    let step = (c.len() as f64 / n.max(1) as f64).max(1.0);
    (0..n.min(c.len())).map(|i| c[(i as f64 * step) as usize]).collect()
}

fn header() -> String {
    let mut h = String::from("set\tname\tframe\tnterms\txbits\tnlen\tthreads\trungs\tlive\teq_m\teq_pred_ns\tdecide_ns");
    for name in Shape::INPUTS {
        write!(h, "\t{name}").unwrap();
    }
    for m in LADDER {
        write!(h, "\tr{m}_a\tr{m}_b").unwrap();
    }
    h.push_str("\teq_a\teq_b\tsecs");
    h
}

/// `n` shapes for training and a third as many unseen (another stretch of the family), rect timed
/// at each rung near its best: two passes of `time_fit` within `BAND` of the fastest (the first
/// to train on, the second to charge), one reading past it, nothing past the walk's end. With
/// `dry` nothing is timed. On one thread with `one`, else on the process's pool.
pub fn collect(level: Level, path: &Path, n: usize, one: bool, dry: bool) -> Result<(), String> {
    let run = || -> Result<(), String> {
        let mut shapes: Vec<(usize, Id)> = pick(level, 0, PER_UNIT, n).into_iter().map(|id| (0, id)).collect();
        shapes.extend(pick(level, UNSEEN, PER_UNIT / 6, n / 3).into_iter().map(|id| (1, id)));
        let unseen = shapes.iter().filter(|s| s.0 == 1).count();
        let order = shuffled(shapes.len(), 7);
        let mut file = std::fs::File::create(path).map_err(|e| format!("{}: {e}", path.display()))?;
        writeln!(file, "{}", header()).map_err(|e| e.to_string())?;
        let threads = rayon::current_num_threads();
        eprintln!("rect's block length: {} shapes ({unseen} unseen) on {threads} thread(s), {}", shapes.len(), if dry { "nothing timed" } else { "timing" });
        let start = Instant::now();
        let mut done = 0;
        for chunk in order.chunks(CHUNK) {
            let t0 = Instant::now();
            let chunk: Vec<(usize, Id, Info)> = chunk
                .iter()
                .map(|&i| {
                    let (set, id) = shapes[i];
                    let mut look = Look(None);
                    walk(0, 0, Some(id), &mut look);
                    (set, id, look.0.expect("the shape exists"))
                })
                .collect();
            let walked: Vec<[f64; R]> = chunk.iter().map(|(_, id, info)| if dry { [f64::NAN; R] } else { walk_rungs(*id, info) }).collect();
            // The rungs within the band, and the equations' length last.
            let ms: Vec<Vec<usize>> = walked
                .iter()
                .zip(&chunk)
                .map(|(ns, (_, _, info))| {
                    let best = ns.iter().copied().filter(|t| t.is_finite()).fold(f64::INFINITY, f64::min);
                    (0..R).filter(|&i| ns[i] <= BAND * best).map(|i| rung(i, info.terms)).chain([info.eq_m]).collect()
                })
                .collect();
            let timed = (!dry).then(|| time_fit(level, |_| chunk.iter().zip(&ms).flat_map(|((_, id, _), ms)| probes(*id, ms)).collect()));
            let secs = t0.elapsed().as_secs_f64() / chunk.len() as f64;
            let mut at = 0;
            for (((set, _, info), ns), ms) in chunk.iter().zip(&walked).zip(&ms) {
                let mut row = format!(
                    "{set}\t{}\t{}\t{}\t{}\t{}\t{threads}\t{}\t{}\t{}\t{:.1}\t{:.1}",
                    info.name,
                    info.w,
                    info.terms,
                    info.x_bits,
                    info.len,
                    allowed(info.terms),
                    info.live,
                    info.eq_m,
                    info.eq_ns,
                    info.decide_ns
                );
                for v in &info.inputs {
                    write!(row, "\t{v}").unwrap();
                }
                let pass = |k: usize, j: usize| timed.as_ref().map_or(f64::NAN, |t| t.passes[k][j]);
                for i in 0..R {
                    let (a, b) = match ms[..ms.len() - 1].iter().position(|&x| x == rung(i, info.terms)).filter(|_| i < allowed(info.terms)) {
                        Some(j) => (pass(0, at + j), pass(1, at + j)),
                        None => (ns[i], ns[i]),
                    };
                    write!(row, "\t{a:.1}\t{b:.1}").unwrap();
                }
                let e = at + ms.len() - 1;
                write!(row, "\t{:.1}\t{:.1}\t{secs:.3}", pass(0, e), pass(1, e)).unwrap();
                at += ms.len();
                writeln!(file, "{row}").map_err(|e| e.to_string())?;
            }
            file.flush().map_err(|e| e.to_string())?;
            done += chunk.len();
            if !dry {
                eprintln!("  {done}/{} shapes, {:.0} s", shapes.len(), start.elapsed().as_secs_f64());
            }
        }
        Ok(())
    };
    match one {
        true => on_one_thread(run),
        false => run(),
    }
}
