//! The tuner's network trainer (`tuning/tuner/net.rs`) against the exploration's Python
//! (`scripts/nn_tuner/nnlib.py`), on the timings the exploration saved: the same shapes, inputs,
//! labels and held-out sets, so the two trainers' losses are to agree within their seeds' spread.
//!
//! ```text
//! cargo run --release --features tune --example nn_check
//! ```
//!
//! Needs `scripts/nn_tuner/data/` (`mul_p.tsv`, `series_{0a,0b,1a,2a,3a,4a}.tsv`), which is not
//! in the repository: `docs/nn_dispatch.md`, "Rerunning it".

use big_bits::tuning::tuner::net::{copy, council, lost_by, picks, split, vote, Samples};
use big_bits::utils::net::{octave, plog2};
use std::collections::HashMap;

const DATA: &str = "scripts/nn_tuner/data";

/// A file's rows by column name.
fn table(name: &str) -> Option<(Vec<String>, Vec<Vec<String>>)> {
    let text = std::fs::read_to_string(format!("{DATA}/{name}")).ok()?;
    let mut lines = text.lines();
    let head = lines.next()?.split('\t').map(str::to_string).collect();
    Some((head, lines.map(|l| l.split('\t').map(str::to_string).collect()).collect()))
}

fn num(v: &str) -> f64 {
    v.parse().unwrap_or(f64::NAN)
}

/// Shapes with the ns a tune sees and the ns a pick is charged.
#[derive(Default)]
struct Set {
    x: Vec<f32>,
    seen: Vec<f64>,
    charged: Vec<f64>,
}

impl Set {
    fn samples(&self, f: usize, keep: impl Fn(usize) -> bool) -> Samples {
        let mut s = Samples::new(f, 3);
        for (i, (x, t)) in self.x.chunks(f).zip(self.seen.chunks(3)).enumerate() {
            if keep(i) {
                s.push_times(x, t);
            }
        }
        s
    }
    fn held(&self, f: usize, keep: impl Fn(usize) -> bool) -> Set {
        let mut out = Set::default();
        for i in (0..self.x.len() / f).filter(|&i| keep(i)) {
            out.x.extend_from_slice(&self.x[f * i..f * (i + 1)]);
            out.seen.extend_from_slice(&self.seen[3 * i..3 * (i + 1)]);
            out.charged.extend_from_slice(&self.charged[3 * i..3 * (i + 1)]);
        }
        out
    }
    fn can(&self) -> Vec<bool> {
        self.seen.iter().map(|t| t.is_finite()).collect()
    }
}

/// `mul_p.tsv`: the first measurement is seen, the mean of the later ones charged (the first
/// where there is none). Inputs as `NN_FEATS=out`: plog2 s, plog2 l - plog2 s, octave(l + s).
fn mul() -> Option<Set> {
    let (head, rows) = table("mul_p.tsv")?;
    let col = |n: &str| head.iter().position(|h| h == n).expect("a column of mul_p.tsv");
    let mut set = Set::default();
    for r in &rows {
        let (l, s) = (num(&r[col("l")]) as u64, num(&r[col("s")]) as u64);
        set.x.extend([plog2(s), plog2(l) - plog2(s), octave(l + s)]);
        for alg in ["school", "kara", "transform"] {
            let reps: Vec<f64> = (0..3).map(|i| num(&r[col(&format!("{alg}_r{i}"))])).collect();
            let later: Vec<f64> = reps[1..].iter().cloned().filter(|v| v.is_finite()).collect();
            set.seen.push(reps[0]);
            set.charged.push(if later.is_empty() { reps[0] } else { later.iter().sum::<f64>() / later.len() as f64 });
        }
    }
    Some(set)
}

/// A series dump's shapes: the exploration's 15 inputs, and each algorithm's ns (not a number
/// where it can't sum the range, 50 times the best where it was not timed).
fn series(name: &str) -> Option<(Vec<f32>, Vec<f64>)> {
    let (head, rows) = table(name)?;
    let at: HashMap<&str, usize> = head.iter().enumerate().map(|(i, h)| (h.as_str(), i)).collect();
    let (mut x, mut t) = (Vec::new(), Vec::new());
    for r in &rows {
        let v = |n: &str| num(&r[at[n]]);
        x.extend([0.0, 1.0, 2.0].map(|f| (v("family") == f) as u8 as f32));
        x.extend(["terms", "len", "zeros", "k", "shift", "x_bits", "x_limbs", "q_bits", "r_bits", "p_limbs"].map(|n| plog2(v(n) as u64 + 1)));
        x.extend([v("lq") as f32, v("lr") as f32]);
        let ns = ["horner", "rect", "bin_split"].map(v);
        let best = ns.iter().cloned().filter(|t| t.is_finite()).fold(f64::INFINITY, f64::min);
        for (i, ns) in ns.into_iter().enumerate() {
            let can = (v("can") as u32 >> i) & 1 == 1;
            t.push(if !can { f64::NAN } else if ns.is_finite() { ns } else { 50.0 * best });
        }
    }
    Some((x, t))
}

fn pct(v: f64) -> String {
    format!("{:.2}%", 100.0 * v)
}

/// Mean and deviation of each member's mean time lost on `te`, the vote's, and a copy's.
fn report(what: &str, f: usize, train: &Samples, pool: &[f32], pool_can: &[bool], te: &Set) {
    let t = std::time::Instant::now();
    let members = council(train, 0);
    let secs = t.elapsed().as_secs_f64();
    let can = te.can();
    let each: Vec<f64> = members.iter().map(|m| lost_by(&picks(&m.logits(&te.x), &can, 3), &te.charged, 3).0).collect();
    let mean = each.iter().sum::<f64>() / each.len() as f64;
    let sd = (each.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / each.len() as f64).sqrt();
    let voted = lost_by(&picks(&vote(&members, &te.x, &can), &can, 3), &te.charged, 3);
    let copied = copy(&members, pool, pool_can, 100);
    let c = lost_by(&picks(&copied.logits(&te.x), &can, 3), &te.charged, 3);
    let splits = split(&members, &te.x, &can);
    println!(
        "{what}: {} shapes trained, {} held out, {f} inputs; a member loses {} (sd {}), the vote {} (worst {}), a copy {} (worst {}); the council splits on {:.1}% of the held out; {secs:.1} s to train its {} members",
        train.len(),
        can.len() / 3,
        pct(mean),
        pct(sd),
        pct(voted.0),
        pct(voted.1),
        pct(c.0),
        pct(c.1),
        100.0 * splits.iter().filter(|&&s| s).count() as f64 / splits.len() as f64,
        members.len()
    );
}

fn main() {
    match mul() {
        Some(all) => {
            // Every fourth shape of the sequence is held out.
            let (train, te) = (all.samples(3, |i| i % 4 != 3), all.held(3, |i| i % 4 == 3));
            report("mul (the Python: 0.02%)", 3, &train, &all.x, &all.can(), &te);
        }
        None => println!("no {DATA}/mul_p.tsv"),
    }
    let sets: Option<Vec<(Vec<f32>, Vec<f64>)>> = ["series_1a.tsv", "series_2a.tsv", "series_3a.tsv", "series_4a.tsv"].iter().map(|n| series(n)).collect();
    match (sets, series("series_0a.tsv"), series("series_0b.tsv")) {
        (Some(sets), Some(a), Some(b)) => {
            let mut train = Samples::new(15, 3);
            let (mut pool, mut pool_can) = (a.0.clone(), a.1.iter().map(|t| !t.is_nan()).collect::<Vec<bool>>());
            for (x, t) in &sets {
                for (x, t) in x.chunks(15).zip(t.chunks(3)) {
                    train.push_times(x, t);
                }
                pool.extend_from_slice(x);
                pool_can.extend(t.iter().map(|t| !t.is_nan()));
            }
            // Set 0 is the test set: its first measurement gives what can run, its second is charged.
            let te = Set { x: a.0, seen: a.1, charged: b.1 };
            report("series (the Python: 0.47%)", 15, &train, &pool, &pool_can, &te);
        }
        _ => println!("no {DATA}/series_*.tsv"),
    }
}
