//! The batch's pick network, explored (docs/nn_dispatch.md, "The batch"): timings for a network
//! in place of `batch_mul_dyn`'s pick past its floors, collected once into a file that the
//! exploration's script reads (`scripts/nn_tuner/batch.py`). Nothing reads a network yet.
//!
//! `cargo tune batch --net --collect FILE [--level L] [--n N]`: the batch section's form sets
//! but the one product, in full, under the family's windows and under each caller's own,
//! scattered over the level's range. A shape is kept where the dispatcher prices one component
//! past its floors. At each, every way it can take there runs forced (term by term, the shared
//! transform, products apart), and the dispatcher itself, on the pool and on one thread, beside
//! what its decision reads (`batch_facts_at`). Stopped, it resumes.

use super::batch::{case, Case, Engine, Shape, CALLERS, FULL, TOPS, WINDOW_SETS};
use crate::tuning::tuner::design::{scatter, scatter3};
use crate::tuning::tuner::measure::{on_one_thread, time_fit, Level, Probe};
use crate::utils::mul::{BatchFacts, BatchKnobs};
use std::collections::{HashSet, VecDeque};
use std::io::Write;
use std::path::Path;
use std::time::Instant;

// The ways: term by term, the shared transform, products apart.
const K: usize = 3;
// The family's form sets that a network decides for: every one but the one product (4).
const FAMILY: [usize; 10] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10];
// Shapes a call of `time_fit`.
const CHUNK: usize = 24;
// A shape is timed again, this many times at most, while two passes of a way are further apart
// than this.
const AGREE: f64 = 1.10;
const TRIES: u32 = 3;
// A way past this many times its shape's fastest in one run is charged that run.
const HOPELESS: f64 = 4.0;
// The reference may read this much over its first reading before a chunk waits.
const WARM: f64 = 1.05;

/// A level's range: the longest input's limbs from 64 to this, and the shapes drawn (before
/// those under the floors are dropped).
fn range(level: Level) -> (f64, usize) {
    match level {
        Level::Quick => (4096.0, 300),
        Level::Normal => (16384.0, 1500),
        Level::Thorough => (32768.0, 4000),
    }
}

/// A shape the network decides for: the point its batch is drawn from (a form set, the longest
/// input, the ratio of the others, the windows), which the one-thread side builds it again from
/// (a batch can't cross to another pool's thread), and its one component's facts on the pool.
struct Cand {
    name: String,
    at: (usize, f64, f64, usize),
    shape: Shape,
    facts: BatchFacts,
}

// A candidate's batch and its facts at the live knobs, on the pool the call is on.
fn build(at: (usize, f64, f64, usize)) -> (Shape, Vec<BatchFacts>) {
    let shape = case(at.0, at.1, at.2, at.3);
    let facts = shape.facts(&BatchKnobs::read());
    (shape, facts)
}

/// The candidates: four in ten of the family's sets in full, a quarter under its windows, the
/// rest the callers' own, each kept where the dispatcher prices one component.
fn candidates(top: f64, n: usize) -> Vec<Cand> {
    let sizes = (64.0, top);
    let full = scatter(31, 2 * n / 5, sizes, (0.25, 1.0)).into_iter().enumerate().map(|(i, (l, r))| (FAMILY[i % FAMILY.len()], l, r, FULL));
    let windows = scatter3(32, n / 4, sizes, (0.25, 1.0), TOPS)
        .into_iter()
        .enumerate()
        .map(|(i, (l, r, t))| (WINDOW_SETS[i % WINDOW_SETS.len()], l, r, t.round() as usize));
    let callers = scatter(33, n - 2 * n / 5 - n / 4, sizes, (0.25, 1.0)).into_iter().enumerate().map(|(i, (l, r))| (CALLERS[i % CALLERS.len()], l, r, FULL));
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for at in full.chain(windows).chain(callers) {
        let (shape, mut facts) = build(at);
        let name = shape.label();
        if facts.len() != 1 || facts[0].floored || !seen.insert(name.clone()) {
            continue;
        }
        let facts = facts.pop().expect("one component");
        if facts.shared.is_none() && facts.apart.is_none() {
            continue;
        }
        out.push(Cand { name, at, shape, facts });
    }
    out
}

/// A shape's timings in one mode: each way's ns (NaN: it can't run, or was charged a run),
/// both passes, and the dispatcher's.
#[derive(Clone, Copy)]
struct Run {
    ns: [f64; K],
    pass: [[f64; K]; 2],
    entry: f64,
}

impl Run {
    fn agrees(&self) -> bool {
        (0..K).all(|k| !(self.pass[0][k].is_finite() && self.pass[1][k].is_finite()) || (self.pass[0][k] / self.pass[1][k]).ln().abs() <= AGREE.ln())
    }
}

// A way's probe for a batch, or None where it can't run.
fn way(shape: &Shape, facts: &BatchFacts, k: usize, pass: usize) -> Option<Probe<'static>> {
    match k {
        0 => Some(shape.probe(Engine::Terms, pass)),
        1 => facts.shared.map(|(ntt, _, _)| shape.probe(if ntt { Engine::Ntt } else { Engine::Fft("fft") }, pass)),
        _ => facts.apart.map(|_| shape.probe(Engine::Apart, pass)),
    }
}

// ns a call of a probe: one run to warm it, then the mean of as many as fill 20 us.
fn once(p: &mut Probe) -> f64 {
    (p.run)();
    let t = Instant::now();
    (p.run)();
    let first = t.elapsed().as_nanos() as f64;
    if first >= 2e4 {
        return first;
    }
    let reps = (2e4 / first.max(1.0)).ceil() as u32;
    let t = Instant::now();
    for _ in 0..reps {
        (p.run)();
    }
    t.elapsed().as_nanos() as f64 / reps as f64
}

/// Times shapes where it is called: each way once (twice where it reads hopeless), and those
/// within `HOPELESS` of the fastest, with the dispatcher, through `time_fit`.
fn time_here(level: Level, batches: &[(Shape, BatchFacts)]) -> Vec<Run> {
    let mut runs = Vec::with_capacity(batches.len());
    let mut keep = Vec::with_capacity(batches.len());
    for (shape, facts) in batches {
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
        runs.push(Run { ns, pass: [ns; 2], entry: f64::NAN });
    }
    let timed = time_fit(level, |pass| {
        let mut probes = Vec::new();
        for ((shape, facts), want) in batches.iter().zip(&keep) {
            probes.extend((0..K).filter(|&k| want[k]).filter_map(|k| way(shape, facts, k, pass)));
            probes.push(shape.dispatch_probe("entry", BatchKnobs::read(), pass));
        }
        probes
    });
    let mut at = 0;
    for (run, want) in runs.iter_mut().zip(&keep) {
        for k in (0..K).filter(|&k| want[k]) {
            (run.ns[k], run.pass[0][k], run.pass[1][k]) = (timed.ns[at], timed.passes[0][at], timed.passes[1][at]);
            at += 1;
        }
        run.entry = timed.ns[at];
        at += 1;
    }
    runs
}

// The reference: a complex product of 512 limbs term by term. A machine that has warmed reads it
// slow. Run for 30 ms before it is read: a thread back from a sleep is on an idle core.
fn reference() -> f64 {
    let mut p = case(1, 512.0, 1.0, FULL).probe(Engine::Terms, 0);
    let t = Instant::now();
    while t.elapsed().as_millis() < 30 {
        (p.run)();
    }
    (0..5).map(|_| once(&mut p)).fold(f64::INFINITY, f64::min)
}

// A row's fields for a shape in one mode: what the decision reads, the equations' prices and
// pick, and the timings.
fn row(c: &Cand, mode: usize, threads: usize, secs: f64, facts: &BatchFacts, run: &Run) -> String {
    let join = |v: &[usize]| v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(",");
    let f = facts;
    let terms: Vec<String> = f.terms.iter().map(|(k, a, b, sh)| format!("{k}:{a}:{b}:{sh}")).collect();
    let shared = match f.shared {
        Some((ntt, digits, n)) => format!("{}\t{digits}\t{}\t{}\t{}\t{}", if ntt { "ntt" } else { "fft" }, n.used, n.outs, n.terms, n.shifted),
        None => "-\tnan\tnan\tnan\tnan\tnan".into(),
    };
    let apart = match f.apart {
        Some((digits, made, limbs)) => format!("{digits}\t{made}\t{limbs}"),
        None => "nan\tnan\tnan".into(),
    };
    let three = |v: [f64; K]| v.map(|x| x.to_string()).join("\t");
    format!(
        "{}\t{}\t{}\t{mode}\t{threads}\t{secs}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{shared}\t{apart}\t{}\t{}\t{}\t{}\t{}\t{}\n",
        c.name,
        c.at.0,
        c.shape.windowed() as u8,
        join(&f.lens),
        join(&f.floor),
        terms.join(","),
        f.used,
        f.outs,
        f.products,
        f.passes[0],
        f.passes[1],
        three(f.ns),
        f.pick(),
        three(run.ns),
        three(run.pass[0]),
        three(run.pass[1]),
        run.entry,
    )
}

const HEADER: &str = "name\tset\twindowed\tmode\tthreads\tsecs\tlens\tfloor\tterms\tused\touts\tproducts\tpass_whole\tpass_bits\tshared\tsh_digits\tsh_used\tsh_outs\tsh_terms\tsh_shifted\tapart_digits\tapart_made\tapart_limbs\teq_terms\teq_shared\teq_apart\teq_pick\tt_terms\tt_shared\tt_apart\tp0_terms\tp0_shared\tp0_apart\tp1_terms\tp1_shared\tp1_apart\tentry";

/// Times every candidate of the level's range into `path`, a row a shape a mode, skipping those
/// it holds already. `n`: the shapes drawn, in place of the level's.
pub fn collect(level: Level, path: &Path, n: Option<usize>) -> Result<(), String> {
    let (top, drawn) = range(level);
    let threads = rayon::current_num_threads();
    let text = std::fs::read_to_string(path).unwrap_or_default();
    let have: HashSet<String> = text.lines().skip(1).filter_map(|l| l.split('\t').next()).map(String::from).collect();
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if text.is_empty() {
        writeln!(file, "{HEADER}").map_err(|e| e.to_string())?;
    } else if text.lines().next() != Some(HEADER) {
        return Err(format!("{}: not a file of this collector's", path.display()));
    }
    let cands = candidates(top, n.unwrap_or(drawn));
    let todo: Vec<usize> = (0..cands.len()).filter(|&c| !have.contains(&cands[c].name)).collect();
    println!(
        "collecting the batch's pick timings ({}): longest inputs of 64 to {top} limbs, {} shapes past the floors, {} in {} already, a pool of {threads}",
        level.name(),
        cands.len(),
        cands.len() - todo.len(),
        path.display()
    );
    let first = reference();
    let (mut spent, mut waited, mut drift, mut again, mut noisy, mut done) = (0.0, 0.0, 1.0f64, 0usize, 0usize, 0usize);
    let mut queue: VecDeque<(usize, u32)> = todo.iter().map(|&c| (c, 0)).collect();
    let mut said = Instant::now();
    while !queue.is_empty() {
        let chunk: Vec<(usize, u32)> = (0..queue.len().min(CHUNK)).filter_map(|_| queue.pop_front()).collect();
        // Wait, a minute at most, while the reference reads warm.
        let t = Instant::now();
        let mut now = reference() / first;
        while now > WARM && t.elapsed().as_secs_f64() < 60.0 {
            std::thread::sleep(std::time::Duration::from_secs(5));
            now = reference() / first;
        }
        (drift, waited) = (drift.max(now), waited + t.elapsed().as_secs_f64());
        let t = Instant::now();
        let here: Vec<(Shape, BatchFacts)> = chunk.iter().map(|&(c, _)| (cands[c].shape.clone(), cands[c].facts.clone())).collect();
        let pool = time_here(level, &here);
        let points: Vec<(usize, f64, f64, usize)> = chunk.iter().map(|&(c, _)| cands[c].at).collect();
        let (one, facts_one) = on_one_thread(|| {
            let there: Vec<(Shape, BatchFacts)> = points.iter().map(|&at| build(at)).map(|(s, mut f)| (s, f.pop().expect("one component"))).collect();
            let runs = time_here(level, &there);
            (runs, there.into_iter().map(|(_, f)| f).collect::<Vec<_>>())
        });
        let secs = t.elapsed().as_secs_f64();
        spent += secs;
        let mut lines = String::new();
        for (i, &(c, tries)) in chunk.iter().enumerate() {
            let agree = pool[i].agrees() && one[i].agrees();
            if !agree && tries + 1 < TRIES {
                again += 1;
                queue.push_back((c, tries + 1));
                continue;
            }
            noisy += !agree as usize;
            let each = secs / chunk.len() as f64;
            lines.push_str(&row(&cands[c], 0, threads, each, &cands[c].facts, &pool[i]));
            lines.push_str(&row(&cands[c], 1, 1, each, &facts_one[i], &one[i]));
            done += 1;
        }
        file.write_all(lines.as_bytes()).and_then(|_| file.flush()).map_err(|e| e.to_string())?;
        if said.elapsed().as_secs() >= 60 || queue.is_empty() {
            println!("  {done} of {} shapes timed; {spent:.0} s of timing, {waited:.0} s of waiting for the machine", todo.len());
            said = Instant::now();
        }
    }
    println!(
        "{} shapes in {}; {again} timed again for passes over {:.0}% apart, {noisy} kept so after {TRIES}; the reference read up to {:.1}% over its first",
        have.len() + done,
        path.display(),
        100.0 * (AGREE - 1.0),
        100.0 * (drift - 1.0)
    );
    Ok(())
}
