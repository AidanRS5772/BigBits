//! Division's pick network (docs/nn_dispatch.md, "Division"): which algorithm a dynamic division
//! past its tables runs (Knuth, BZ, NR), from `utils::div::DIV_NET_INPUTS`. Candidates are
//! (q, d) scattered over the thorough range, with and without the remainder, where the dispatch
//! has a choice, their inputs computed and nothing timed. The council's tune is
//! `tuner/council.rs`'s; this is division's side of it (`DivStack`), and `teach`, which trains
//! the network to the equations' prices with nothing timed: the default until a tune.

use super::div::{copy_probe, numerator, placed_divisor};
use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS, K};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{dump, less_harness, pad, time_fit, Level, Probe};
use crate::tuning::tuner::net::{self, Samples};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::div::{
    div_net_inputs, div_prepared_dyn, div_rem_prepared_dyn, division_preflight, dyn_div_has_choice, dyn_div_live, dyn_div_ways, DivAlg, DivEq, DivKnobs,
    DIV_NET_GROUPS, DIV_NET_INPUTS, DIV_WAYS,
};
use crate::utils::mul::MulEq;
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;
use std::time::Instant;

// The thorough range: the larger of the quotient and the divisor to this many limbs.
const TOP: f64 = 16384.0;
// Points drawn over the thorough range before those without a choice are dropped, for the
// candidates and for the unseen.
const DRAWN: (usize, usize) = (6000, 2000);
const F: usize = DIV_NET_INPUTS.len();

/// A level's range: the larger of the quotient and the divisor to this many limbs (the user's
/// decision: the range and the stop follow the level, nothing else; the stop is the council's).
fn range(level: Level) -> f64 {
    match level {
        Level::Quick => 4096.0,
        Level::Normal => 8192.0,
        Level::Thorough => TOP,
    }
}

/// A division: the logical quotient width q (the body's limbs and the structural one), the
/// divisor's d, and whether the remainder is formed.
type Shape = (usize, usize, bool);

fn label((q, d, rem): Shape) -> String {
    format!("q {q} d {d}{}", if rem { " rem" } else { "" })
}

// `n` points from `start`: q and d each from 2 limbs to the thorough range's top, every other one
// with the remainder.
fn points(start: usize, n: usize) -> Vec<Shape> {
    scatter(start, n, (2.0, TOP), (2.0, TOP)).into_iter().enumerate().map(|(i, (q, d))| (q.round() as usize, d.round() as usize, i % 2 == 1)).collect()
}

// A way's probe: the prepared driver forced (the dispatch is in none of them). With the remainder
// the numerator is restored before each call, which `copy_probe` times alone. The order of
// allocation is the division section's (Knuth's loads can alias its stores: docs/div.md).
fn way((q, d, rem): Shape, alg: DivAlg, pass: usize) -> Probe<'static> {
    let dv = placed_divisor(d, pass);
    let (n0, mut n, mut quo) = (numerator(q, d, pass), numerator(q, d, pass), pad(q - 1, 7, pass));
    Probe::new("div", move || {
        if rem {
            n.copy_from_slice(&n0);
        }
        let r = division_preflight(&n, &dv, &mut quo).expect("a nonempty request");
        let top = if rem { div_rem_prepared_dyn(&mut n, &dv, &mut quo, r, alg) } else { div_prepared_dyn(&n, &dv, &mut quo, r, alg) };
        black_box(top);
    })
}

fn way_index(alg: DivAlg) -> usize {
    DIV_WAYS.iter().position(|&a| a == alg).expect("one of the three")
}

/// Division's side of a pick network's tune.
struct DivStack;

impl Stack for DivStack {
    type Id = Shape;
    const WHAT: &'static str = "division's pick network";
    const TAG: &'static str = "division pick network";
    const DUMP: &'static str = "div";
    const WAYS: [&'static str; K] = ["ns_knuth", "ns_bz", "ns_nr"];
    const SIZE: (&'static str, &'static str) = ("quotients and divisors", "the larger of quotient and divisor");
    const SPAN: (f64, f64) = (4.0, TOP);
    const SHAPES: &'static str = "divisions";
    const OUTPUTS: usize = crate::tuning::schema::DIV_NET.2 as usize;
    // Nothing a division runs under the FFT's limit reads the pool.
    const THREADS: Option<usize> = None;

    fn inputs() -> &'static [&'static str] {
        &DIV_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &DIV_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range(level);
        (format!("quotients and divisors of 2 to {top} limbs"), top)
    }

    // The unseen leave out any shape the candidates hold: a name is a shape's timings in a
    // collection.
    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Shape>> {
        let (top, kn) = (range(level), DivKnobs::read());
        let mut seen: HashSet<String> = if unseen { points(0, DRAWN.0).into_iter().map(label).collect() } else { HashSet::new() };
        let (start, n) = if unseen { (UNSEEN, DRAWN.1) } else { (0, DRAWN.0) };
        let mut out = Vec::new();
        for at @ (q, d, rem) in points(start, n) {
            if !dyn_div_has_choice(q, d, kn.bz_leaf) || !seen.insert(label(at)) {
                continue;
            }
            let size = q.max(d) as f64;
            out.push(Cand { id: at, name: label(at), x: div_net_inputs(q, d, rem, &kn).to_vec(), can: dyn_div_ways(q, d, kn.bz_leaf), size, inside: size <= top, pool: false });
        }
        out
    }

    // Each way of a shape once (twice where it reads hopeless), and those within `HOPELESS` of
    // the fastest through `time_fit`, a remainder's numerator copy beside them (`entry`, taken
    // off by `own`). `live` is the live dispatch's pick.
    fn time_here(&self, level: Level, shapes: &[(Shape, [bool; K])], entry: bool) -> Vec<Run> {
        let (mut runs, mut keep) = (Vec::with_capacity(shapes.len()), Vec::with_capacity(shapes.len()));
        for &(at, can) in shapes {
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> = (0..K).filter(|&k| can[k]).map(|k| (k, way(at, DIV_WAYS[k], 0))).collect();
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
            runs.push(Run { ns, pass: [ns; 2], entry: 0.0, live: way_index(dyn_div_live(at.0, at.1, at.2)) });
        }
        let copies = |at: &Shape| entry && at.2;
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for (&(at, _), want) in shapes.iter().zip(&keep) {
                if copies(&at) {
                    probes.push(copy_probe(at.0, at.1, pass));
                }
                probes.extend((0..K).filter(|&k| want[k]).map(|k| way(at, DIV_WAYS[k], pass)));
            }
            probes
        });
        let mut i = 0;
        for ((run, want), (at, _)) in runs.iter_mut().zip(&keep).zip(shapes) {
            if copies(at) {
                run.entry = timed.ns[i];
                i += 1;
            }
            for k in (0..K).filter(|&k| want[k]) {
                (run.ns[k], run.pass[0][k], run.pass[1][k]) = (timed.ns[i], timed.passes[0][i], timed.passes[1][i]);
                i += 1;
            }
        }
        runs
    }

    // The batch section's product, not a division: a probe is built anew each reading, and a
    // Knuth division's time follows where its buffers fall (up to 2.45x: docs/div.md), which
    // read 154% over its first in a quick tune (2026-12-01).
    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    // A remainder's forced times hold the numerator's copy: taken off.
    fn own(t: f64, copy: f64) -> f64 {
        less_harness(t, copy)
    }
}

/// The section's tune: the network trained at `level`'s range (div's tables, sweeps and BZ's
/// equations in force, which `div` has tuned before it).
pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(level, false, None) {
        Ok(t) => keep("div_pick", &mut out, Tuned { key: "net", value: Value::Net(t.weights), evidence: t.evidence }),
        Err(e) => eprintln!("division's pick network: {e}"),
    }
    out
}

/// Division's pick network trained at `level`'s range and reported: `cargo tune division --net`.
pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&DivStack, level, analyze, timings)
}

/// `cargo tune division --net --collect FILE`.
pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&DivStack, level, path)
}

/// `cargo tune division --net --teach`: the network trained to the equations' prices over every
/// candidate in `level`'s range, with nothing timed: what the dispatcher did before the network,
/// as weights, for a default until a tune. A quarter of the candidates are held out of training
/// and the copy's picks reported on them against the equations' own, charged at the equations'
/// prices. BZ without a 2/1 block of its own is Knuth to the equations, priced a hair over it.
/// The weights go to target/tuning/div_pick_net.in, in the form `src/tuning/div_pick_net.in` takes.
pub fn teach(level: Level) -> Result<(), String> {
    let began = Instant::now();
    let cands: Vec<Cand<Shape>> = DivStack.candidates(level, false).into_iter().filter(|c| c.inside).collect();
    let (eq, mul, kara) = (DivEq::read(), MulEq::read(), crate::tuning::k::mul::kara());
    let price = |c: &Cand<Shape>| -> [f64; K] {
        let (q, d, rem) = c.id;
        let knuth = eq.knuth_ns(q, d);
        [
            knuth,
            if c.can[1] { eq.bz_plan(q, d, &mul, kara).unwrap_or(1.01 * knuth) } else { f64::NAN },
            if c.can[2] { eq.nr_ns(q, d, rem, &mul, kara) } else { f64::NAN },
        ]
    };
    let mut fit = Samples::new(F, K);
    let (mut fit_rows, mut held_rows) = ((Vec::new(), Vec::new(), Vec::new()), (Vec::new(), Vec::new(), Vec::new()));
    let (mut all_x, mut all_can) = (Vec::new(), Vec::new());
    for (i, c) in cands.iter().enumerate() {
        let ns = price(c);
        let rows = if i % 4 == 3 { &mut held_rows } else { &mut fit_rows };
        if i % 4 != 3 {
            fit.push_times(&c.x, &ns);
        }
        rows.0.extend(&c.x);
        rows.1.extend(c.can);
        rows.2.extend(ns);
        all_x.extend(&c.x);
        all_can.extend(c.can);
    }
    let members = net::council(&fit, 0);
    let copy = net::copy(&members, &all_x, &all_can, 100);
    let charged = |(x, can, ns): &(Vec<f32>, Vec<bool>, Vec<f64>)| {
        let picks = net::picks(&copy.logits(x), can, K);
        let least = |t: &[f64]| (1..K).fold(0, |b, k| if t[k] < t[b] { k } else { b });
        let same = picks.iter().zip(ns.chunks(K)).filter(|(p, t)| **p == least(t)).count() as f64 / picks.len().max(1) as f64;
        (net::lost_by(&picks, ns, K), same, picks.len())
    };
    let ((lost, same, n_held), (fit_lost, _, _)) = (charged(&held_rows), charged(&fit_rows));
    let ways: Vec<usize> = (0..K).map(|k| all_can.chunks(K).filter(|c| c[k]).count()).collect();
    println!(
        "division's pick network taught the equations' prices ({}): {} candidates of quotients and divisors to {} limbs; BZ can run on {} of them, NR on {}",
        level.name(),
        cands.len(),
        range(level),
        ways[1],
        ways[2]
    );
    println!(
        "  held out ({n_held}): the copy picks as the equations do on {:.1}%, and loses {:.2}% of their price (worst {:.0}%, {:.2}% of the total); on those trained on {:.2}%",
        100.0 * same,
        100.0 * lost.0,
        100.0 * lost.1,
        100.0 * lost.2,
        100.0 * fit_lost.0
    );
    let flat = copy.weights(crate::tuning::schema::DIV_NET.2 as usize);
    let mut text = format!(
        "// `div_pick.net`'s default (schema.rs includes this): {F}-{}-{}, flat as `utils::net::pick`\n// reads it. The equations' copy (`cargo tune division --net --teach`, {}), with nothing timed:\n// the picks of the dispatcher before the network, until a tune's network replaces it.\n[\n",
        net::HIDDEN,
        crate::tuning::schema::DIV_NET.2,
        level.name()
    );
    for row in flat.chunks(8) {
        text += &format!("    {},\n", row.iter().map(|w| format!("{w:e}")).collect::<Vec<_>>().join(", "));
    }
    text += "]\n";
    dump("div_pick_net.in", &text);
    println!("wrote target/tuning/div_pick_net.in; {:.0} s", began.elapsed().as_secs_f64());
    Ok(())
}
