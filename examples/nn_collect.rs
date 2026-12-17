//! Collects the timings the neural-network dispatch exploration trains on (`scripts/nn_tuner`):
//! at shapes scattered over a dispatcher's input space, every algorithm that can take the shape,
//! forced, and the public entry beside them. Exploratory: nothing in the library reads its output.
//!
//! ```text
//! cargo run --release --features tune --example nn_collect -- mul --out FILE [--n 5000]
//! cargo run --release --features tune --example nn_collect -- div --out FILE [--n 2500]
//!   --reps 3        independent measurements of each probe, its buffers moved each time
//!   --cores slow    the efficiency cores (macOS background QoS), as a second machine
//!   --from K        where the shapes start in their sequence (another K: other shapes)
//! ```
//!
//! A row is a shape: its inputs, the live dispatcher's pick (`mul`), then each algorithm's ns a
//! call in each rep (`nan`: it can't take the shape, or it was eliminated), and the seconds the
//! shape's probes took. A probe more than `--elim` times its shape's best in the first rep is
//! not timed again, as a tuner would drop it.

use big_bits::tuning::k;
use big_bits::tuning::tuner::design::scatter;
use big_bits::tuning::tuner::measure::{pad, prefer_fast_cores, PadBuf};
use big_bits::utils::div::{
    div_dyn, div_prepared_dyn, div_rem_dyn, div_rem_prepared_dyn, division_preflight, dyn_div_can,
    DivAlg,
};
use big_bits::utils::mul::{
    dyn_dispatch, fft_entry, karatsuba_core, karatsuba_level_scratch, karatsuba_split, mul_buf,
    mul_dyn, ntt_entry_dyn, MulDynDispatch,
};
use big_bits::utils::fft_product_allowed;
use std::hint::black_box;
use std::io::Write;
use std::time::Instant;

struct Cfg {
    reps: usize,
    /// A batch's length in ns, and the batches timed of each probe in a rep (their median).
    batch_ns: f64,
    rounds: usize,
    /// A first call this long is the probe's one sample.
    slow_ns: f64,
    /// A probe this many times its shape's best in the first rep is not timed again.
    elim: f64,
    /// Limbs of buffers a chunk of shapes may hold at once.
    chunk_limbs: usize,
}

/// One algorithm at one shape.
struct Probe {
    shape: usize,
    alg: usize,
    run: Box<dyn FnMut()>,
}

fn xorshift(x: &mut u64) -> u64 {
    *x ^= *x << 13;
    *x ^= *x >> 7;
    *x ^= *x << 17;
    *x
}

fn shuffled(n: usize, seed: u64) -> Vec<usize> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut order: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        order.swap(i, (xorshift(&mut x) % (i as u64 + 1)) as usize);
    }
    order
}

fn timed(run: &mut dyn FnMut(), iters: u64) -> f64 {
    let t = Instant::now();
    for _ in 0..iters {
        run();
    }
    t.elapsed().as_nanos() as f64 / iters as f64
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let n = v.len();
    if n % 2 == 1 {
        v[n / 2]
    } else {
        (v[n / 2 - 1] + v[n / 2]) / 2.0
    }
}

/// One rep of a chunk's probes: (ns a call, ns spent) of each. A probe is run once, calibrated
/// to a batch, then timed a batch a round in an order shuffled anew each round.
fn time_rep(probes: &mut [Probe], cfg: &Cfg, seed: u64) -> Vec<(f64, f64)> {
    let n = probes.len();
    let (mut cost, mut iters) = (vec![0.0f64; n], vec![0u64; n]);
    let mut samples: Vec<Vec<f64>> = (0..n).map(|_| Vec::with_capacity(cfg.rounds + 1)).collect();
    for i in shuffled(n, seed) {
        let run = &mut probes[i].run;
        let first = timed(run, 1);
        cost[i] += first;
        if first >= cfg.slow_ns {
            samples[i].push(first);
            continue;
        }
        if first >= cfg.batch_ns {
            iters[i] = 1;
            continue;
        }
        let mut k = 1u64;
        loop {
            let per = timed(run, k);
            cost[i] += per * k as f64;
            if per * k as f64 >= cfg.batch_ns / 4.0 || k >= 1 << 24 {
                iters[i] = ((cfg.batch_ns / per.max(1.0)).ceil() as u64).clamp(1, 1 << 26);
                break;
            }
            k *= 4;
        }
    }
    for round in 0..cfg.rounds {
        for i in shuffled(n, seed.wrapping_mul(31).wrapping_add(round as u64 + 1)) {
            // A call of milliseconds: two samples.
            if iters[i] == 0 || (round >= 2 && samples[i].first().is_some_and(|&t| t >= 5e6)) {
                continue;
            }
            let per = timed(&mut probes[i].run, iters[i]);
            cost[i] += per * iters[i] as f64;
            samples[i].push(per);
        }
    }
    samples
        .into_iter()
        .zip(cost)
        .map(|(s, c)| (median(s), c))
        .collect()
}

/// What a dispatcher's collection is: its shapes, and a shape's probes in a rep.
trait Space {
    /// The algorithms' names, the last the public entry.
    fn algs(&self) -> Vec<&'static str>;
    fn header(&self) -> String;
    fn shapes(&self) -> usize;
    fn row(&self, i: usize) -> String;
    /// Limbs of buffers shape i's probes hold.
    fn limbs(&self, i: usize) -> usize;
    /// Shape i's probes in rep `rep`, of the algorithms `keep` names.
    fn probes(&self, i: usize, rep: usize, keep: &[bool], out: &mut Vec<Probe>);
    /// Takes a harness's time off the others (division's numerator copy), in place.
    fn settle(&self, _ns: &mut [f64]) {}
}

fn collect(space: &dyn Space, cfg: &Cfg, out: &str) {
    let algs = space.algs();
    let na = algs.len();
    let mut f = std::io::BufWriter::new(std::fs::File::create(out).expect("the output file"));
    let cols: Vec<String> = algs
        .iter()
        .flat_map(|a| (0..cfg.reps).map(move |r| format!("{a}_r{r}")))
        .collect();
    writeln!(f, "{}\t{}\tcost_s", space.header(), cols.join("\t")).unwrap();
    let n = space.shapes();
    let started = Instant::now();
    let (mut at, mut chunk_no) = (0, 0u64);
    while at < n {
        // A chunk: shapes in sequence to the buffer budget, 256 at most.
        let (mut end, mut limbs) = (at, 0);
        while end < n
            && end - at < 256
            && (end == at || limbs + space.limbs(end) <= cfg.chunk_limbs)
        {
            limbs += space.limbs(end);
            end += 1;
        }
        let m = end - at;
        let mut ns = vec![f64::NAN; m * na * cfg.reps];
        let mut cost = vec![0.0f64; m];
        let mut keep = vec![true; m * na];
        for rep in 0..cfg.reps {
            let mut probes = Vec::new();
            for i in 0..m {
                space.probes(at + i, rep, &keep[i * na..(i + 1) * na], &mut probes);
            }
            let t = time_rep(&mut probes, cfg, 1000 * chunk_no + rep as u64 + 1);
            for (p, (v, c)) in probes.iter().zip(t) {
                ns[((p.shape - at) * na + p.alg) * cfg.reps + rep] = v;
                cost[p.shape - at] += c;
            }
            if rep == 0 {
                // Elimination: an algorithm far behind its shape's best is not timed again.
                for i in 0..m {
                    let first = |a: usize| ns[(i * na + a) * cfg.reps];
                    let best = (0..na - 1)
                        .map(first)
                        .filter(|v| v.is_finite())
                        .fold(f64::INFINITY, f64::min);
                    for a in 0..na - 1 {
                        keep[i * na + a] = first(a).is_finite()
                            && first(a) <= cfg.elim * best
                            && first(a) < cfg.slow_ns;
                    }
                }
            }
        }
        for i in 0..m {
            let row = &mut ns[i * na * cfg.reps..(i + 1) * na * cfg.reps];
            space.settle(row);
            let cells: Vec<String> = row
                .iter()
                .map(|v| {
                    if v.is_finite() {
                        format!("{v:.3}")
                    } else {
                        "nan".into()
                    }
                })
                .collect();
            writeln!(
                f,
                "{}\t{}\t{:.6}",
                space.row(at + i),
                cells.join("\t"),
                cost[i] * 1e-9
            )
            .unwrap();
        }
        f.flush().unwrap();
        at = end;
        chunk_no += 1;
        eprint!(
            "\r  {at}/{n} shapes, {:.0} s",
            started.elapsed().as_secs_f64()
        );
    }
    eprintln!();
}

type Mul = fn(&[u64], &[u64], &mut [u64]) -> u64;

/// The scratch `kara_level` needs for l x s, or None where a Karatsuba level has no room (3 x 3).
fn kara_level_scratch(l: usize, s: usize) -> Option<usize> {
    (l >= 4).then(|| karatsuba_level_scratch(l, s))
}

/// One Karatsuba level at l x s whatever `mul.kara` says of the shape, its sub-products by the
/// table: `karatsuba_entry_dyn` asks the table about its own shape first, so inside the table's
/// schoolbook region it would time schoolbook.
fn kara_level(long: &[u64], short: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
    let (split, cross) = karatsuba_split(long.len(), short.len());
    let (cross, rest) = scratch.split_at_mut(cross);
    karatsuba_core(long, short, split, out, cross, rest)
}

/// `mul_dyn` over (l, s): schoolbook, a Karatsuba level, the transform the shape may take (the
/// FFT to its soundness limit, the NTT past it), and the entry.
struct MulSpace {
    shapes: Vec<(usize, usize)>,
}

impl MulSpace {
    fn new(from: usize, n: usize, s_max: f64, r_max: f64, l_max: usize) -> Self {
        let mut shapes: Vec<(usize, usize)> = Vec::new();
        for (s, r) in scatter(from, n, (3.0, s_max), (1.0, r_max)) {
            let s = s.round() as usize;
            let l = ((s as f64 * r).round() as usize).max(s);
            if l <= l_max && !shapes.contains(&(l, s)) {
                shapes.push((l, s));
            }
        }
        MulSpace { shapes }
    }

    fn transform(l: usize, s: usize) -> Mul {
        if fft_product_allowed(l, s) {
            fft_entry
        } else {
            ntt_entry_dyn
        }
    }
}

impl Space for MulSpace {
    fn algs(&self) -> Vec<&'static str> {
        vec!["school", "kara", "transform", "entry"]
    }
    fn header(&self) -> String {
        "l\ts\tcur".into()
    }
    fn shapes(&self) -> usize {
        self.shapes.len()
    }
    fn row(&self, i: usize) -> String {
        let (l, s) = self.shapes[i];
        let cur = match dyn_dispatch(l, s) {
            MulDynDispatch::School => 0,
            MulDynDispatch::Karatsuba | MulDynDispatch::Toom3 => 1,
            MulDynDispatch::FFT | MulDynDispatch::NTT => 2,
            MulDynDispatch::Prim | MulDynDispatch::Prim2 => -1,
        };
        format!("{l}\t{s}\t{cur}")
    }
    fn limbs(&self, i: usize) -> usize {
        10 * (self.shapes[i].0 + self.shapes[i].1)
    }
    fn probes(&self, i: usize, rep: usize, keep: &[bool], out: &mut Vec<Probe>) {
        let (l, s) = self.shapes[i];
        let fs: [Mul; 4] = [mul_buf, mul_buf, Self::transform(l, s), mul_dyn];
        for (alg, f) in fs.into_iter().enumerate().filter(|&(a, _)| keep[a]) {
            let (a, b, mut o) = (
                pad(l, l as u64 * 53, rep),
                pad(s, s as u64 * 59, rep),
                pad(l + s - 1, 19, rep),
            );
            let run: Box<dyn FnMut()> = if alg == 1 {
                let Some(size) = kara_level_scratch(l, s) else {
                    continue;
                };
                let mut scratch = pad(size, 29, rep);
                Box::new(move || {
                    black_box(kara_level(
                        black_box(&a),
                        black_box(&b),
                        &mut o,
                        &mut scratch,
                    ));
                })
            } else {
                Box::new(move || {
                    black_box(f(black_box(&a), black_box(&b), &mut o));
                })
            };
            out.push(Probe { shape: i, alg, run });
        }
    }
}

const DIV_ALGS: [DivAlg; 3] = [DivAlg::Knuth, DivAlg::BZ, DivAlg::NR];

/// `div_dyn` and `div_rem_dyn` over (q, d), a logical quotient of q limbs by a divisor of d:
/// Knuth, Burnikel-Ziegler and Newton-Raphson where each can take the shape, and the entry.
/// Only shapes at which the dispatch has a choice. Probes are built as the tuner builds them
/// (`sections/div.rs`): a numerator of (q - 1) + d limbs, restored before a call with a
/// remainder, that copy timed alone and taken off.
struct DivSpace {
    shapes: Vec<(bool, usize, usize)>,
    leaf: usize,
}

impl DivSpace {
    fn new(from: usize, n: usize, max: f64) -> Self {
        let leaf = k::div::bz();
        let mut shapes: Vec<(bool, usize, usize)> = Vec::new();
        for (j, (q, d)) in scatter(from, n, (2.0, max), (1.0, max))
            .into_iter()
            .enumerate()
        {
            let (rem, q, d) = (j % 2 == 1, q.round() as usize, d.round() as usize);
            let choice = DIV_ALGS[1..].iter().any(|&a| dyn_div_can(a, q, d, leaf));
            if choice && !shapes.contains(&(rem, q, d)) {
                shapes.push((rem, q, d));
            }
        }
        DivSpace { shapes, leaf }
    }
}

fn numerator(q: usize, d: usize, rep: usize) -> PadBuf {
    pad(q - 1 + d, (q * 31 + d) as u64, rep)
}

fn placed_divisor(d: usize, rep: usize) -> PadBuf {
    let mut dv = pad(d, d as u64 * 41 + 3, 2 * rep);
    dv[d - 1] |= 1 << 63;
    dv
}

impl Space for DivSpace {
    fn algs(&self) -> Vec<&'static str> {
        // The copy sits before the entry so that the entry stays last (never eliminated).
        vec!["knuth", "bz", "nr", "copy", "entry"]
    }
    fn header(&self) -> String {
        "rem\tq\td".into()
    }
    fn shapes(&self) -> usize {
        self.shapes.len()
    }
    fn row(&self, i: usize) -> String {
        let (rem, q, d) = self.shapes[i];
        format!("{}\t{q}\t{d}", rem as u8)
    }
    fn limbs(&self, i: usize) -> usize {
        let (_, q, d) = self.shapes[i];
        5 * (3 * q + 3 * d)
    }
    fn probes(&self, i: usize, rep: usize, keep: &[bool], out: &mut Vec<Probe>) {
        let (rem, q, d) = self.shapes[i];
        // 0-2: the algorithm forced; 3: the numerator's copy (the harness); 4: the entry.
        for alg in 0..5 {
            if (alg < 3 && (!keep[alg] || !dyn_div_can(DIV_ALGS[alg], q, d, self.leaf)))
                || (alg == 3 && !rem)
            {
                continue;
            }
            let dv = placed_divisor(d, rep);
            let (n0, mut n, mut quo) = (
                numerator(q, d, rep),
                numerator(q, d, rep),
                pad(q - 1, 7, rep),
            );
            let run: Box<dyn FnMut()> = match alg {
                3 => Box::new(move || {
                    n.copy_from_slice(&n0);
                    black_box(&n);
                }),
                4 => Box::new(move || {
                    if rem {
                        n.copy_from_slice(&n0);
                        black_box(div_rem_dyn(&mut n, &dv, &mut quo));
                    } else {
                        black_box(div_dyn(&n, &dv, &mut quo));
                    }
                }),
                _ => {
                    let a = DIV_ALGS[alg];
                    Box::new(move || {
                        if rem {
                            n.copy_from_slice(&n0);
                        }
                        let r = division_preflight(&n, &dv, &mut quo).expect("a nonempty request");
                        let top = if rem {
                            div_rem_prepared_dyn(&mut n, &dv, &mut quo, r, a)
                        } else {
                            div_prepared_dyn(&n, &dv, &mut quo, r, a)
                        };
                        black_box(top);
                    })
                }
            };
            out.push(Probe { shape: i, alg, run });
        }
    }
    fn settle(&self, ns: &mut [f64]) {
        let reps = ns.len() / 5;
        for r in 0..reps {
            let copy = ns[3 * reps + r];
            if copy.is_finite() {
                for a in [0, 1, 2, 4] {
                    let t = &mut ns[a * reps + r];
                    *t = (*t - copy).max(0.25 * *t);
                }
            }
        }
    }
}

fn flag(args: &[String], name: &str) -> Option<String> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1).cloned())
}

fn num<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    flag(args, name).map_or(default, |v| {
        v.parse().unwrap_or_else(|_| panic!("bad {name}"))
    })
}

// The efficiency cores: macOS confines a background-QoS thread to them.
fn prefer_slow_cores() {
    #[cfg(target_os = "macos")]
    {
        extern "C" {
            fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
        }
        const QOS_CLASS_BACKGROUND: u32 = 0x09;
        // SAFETY: sets only the calling thread's scheduling class.
        unsafe {
            pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
        }
    }
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "nn_collect mul|div --out FILE [--n N] [--reps 3] [--from 0] [--cores fast|slow] [--elim 4] [--batch-us 250]";
    let Some(cmd) = args.first() else {
        panic!("{usage}")
    };
    let out = flag(&args, "--out").unwrap_or_else(|| panic!("{usage}"));
    let slow = flag(&args, "--cores").is_some_and(|c| c == "slow");
    let cores: fn() = if slow {
        prefer_slow_cores
    } else {
        prefer_fast_cores
    };
    let mut pool = rayon::ThreadPoolBuilder::new()
        .stack_size(64 << 20)
        .start_handler(move |_| cores());
    if slow {
        // The M1's four efficiency cores.
        pool = pool.num_threads(num(&args, "--threads", 4));
    } else if let Some(t) = flag(&args, "--threads") {
        pool = pool.num_threads(t.parse().expect("bad --threads"));
    }
    pool.build_global().expect("the pool");
    cores();
    let cfg = Cfg {
        reps: num(&args, "--reps", 3),
        batch_ns: 1e3 * num(&args, "--batch-us", 250.0),
        rounds: 3,
        slow_ns: 1e8,
        elim: num(&args, "--elim", 4.0),
        chunk_limbs: 24 << 20,
    };
    let from = num(&args, "--from", 0usize);
    match cmd.as_str() {
        "mul" => {
            let space = MulSpace::new(
                from,
                num(&args, "--n", 5000),
                num(&args, "--smax", 12000.0),
                num(&args, "--rmax", 32.0),
                num(&args, "--lmax", 200_000),
            );
            eprintln!("mul: {} shapes", space.shapes.len());
            collect(&space, &cfg, &out);
        }
        "div" => {
            let space = DivSpace::new(from, num(&args, "--n", 2500), num(&args, "--max", 6000.0));
            eprintln!("div: {} shapes", space.shapes.len());
            collect(&space, &cfg, &out);
        }
        _ => panic!("{usage}"),
    }
}
