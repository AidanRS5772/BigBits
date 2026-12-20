//! Dispatch networks, the trainer (docs/nn_dispatch.md, "The recipe that gave the numbers"): one
//! hidden layer of ReLU units and a logit an algorithm, trained toward soft labels of measured
//! times. A council is several from fixed seeds; where its members pick differently the timings
//! do not settle the pick. A copy is one network trained toward a council's vote, which is what
//! a tuning file holds. Nothing here is random between runs: the same samples give the same
//! weights.

use nalgebra::DMatrix;
use rayon::prelude::*;

/// A network's hidden units, on every machine.
pub const HIDDEN: usize = 32;
/// A council's members.
pub const COUNCIL: usize = 8;
/// The soft labels' temperature: a 5% loss counts e times less than the best.
pub const TAU: f64 = 0.05;
/// A network is accepted when its picks lose at most this share of the time on shapes no tune
/// chose or trained on, as a mean and weighted by time, at the thorough level (the user's number).
pub const ACCEPT: f64 = 0.01;

const STEPS: usize = 3000;
// The step size, a cosine from the first to the second.
const RATES: (f32, f32) = (1e-2, 2e-4);
// Decoupled decay, on the weights and not the biases.
const DECAY: f32 = 1e-5;
// The shapes a step takes, at random past this many.
const BATCH: usize = 4096;
// An input that varies less than this over the samples is not scaled by its deviation.
const FLAT: f32 = 1e-6;

/// SplitMix64, with normals by Box-Muller.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0xd1b5_4a32_d192_ed03)
    }
    pub fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
    /// In (0, 1).
    fn unit(&mut self) -> f64 {
        ((self.next() >> 11) as f64 + 0.5) / (1u64 << 53) as f64
    }
    fn normal(&mut self) -> f32 {
        ((-2.0 * self.unit().ln()).sqrt() * (std::f64::consts::TAU * self.unit()).cos()) as f32
    }
    pub fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// Shapes to train on, a row each: `f` inputs, and for each of `k` algorithms its share of the
/// label and whether it can run the shape.
#[derive(Clone, Default)]
pub struct Samples {
    pub f: usize,
    pub k: usize,
    pub x: Vec<f32>,
    pub q: Vec<f32>,
    pub can: Vec<bool>,
}

impl Samples {
    pub fn new(f: usize, k: usize) -> Self {
        Samples {
            f,
            k,
            ..Default::default()
        }
    }

    pub fn len(&self) -> usize {
        self.can.len() / self.k.max(1)
    }

    pub fn is_empty(&self) -> bool {
        self.can.is_empty()
    }

    /// A shape by its algorithms' ns (not finite: can't run it): the label is
    /// q ~ exp(-ln(t / t_best) / TAU) over those that can.
    pub fn push_times(&mut self, x: &[f32], ns: &[f64]) {
        debug_assert!(x.len() == self.f && ns.len() == self.k);
        let best = best_time(ns);
        let q: Vec<f64> = ns
            .iter()
            .map(|&t| {
                if t.is_finite() {
                    (-(t / best).ln() / TAU).exp()
                } else {
                    0.0
                }
            })
            .collect();
        let sum: f64 = q.iter().sum();
        self.x.extend_from_slice(x);
        self.q.extend(q.iter().map(|v| (v / sum) as f32));
        self.can.extend(ns.iter().map(|t| t.is_finite()));
    }

    /// A shape by its label.
    pub fn push_label(&mut self, x: &[f32], q: &[f32], can: &[bool]) {
        debug_assert!(x.len() == self.f && q.len() == self.k && can.len() == self.k);
        self.x.extend_from_slice(x);
        self.q.extend_from_slice(q);
        self.can.extend_from_slice(can);
    }
}

/// inputs -> `HIDDEN` ReLU units -> a logit an algorithm. Inputs are scaled inside (`mu`, `sd`),
/// which `weights` folds into the first layer.
#[derive(Clone)]
pub struct Mlp {
    pub f: usize,
    pub h: usize,
    pub k: usize,
    w1: DMatrix<f32>,
    b1: Vec<f32>,
    w2: DMatrix<f32>,
    b2: Vec<f32>,
    mu: Vec<f32>,
    sd: Vec<f32>,
    /// The inputs that did not vary over the samples: their first-layer weights are zero, so a
    /// caller that does vary one cannot move the pick with what was never learned.
    pub flat: Vec<usize>,
    /// The mean of the last steps' losses.
    pub loss: f32,
}

// Each row's probabilities over the algorithms that can run, from its logits.
fn softmax(z: &mut DMatrix<f32>, can: &DMatrix<f32>) {
    let (n, k) = z.shape();
    for r in 0..n {
        let mut top = f32::NEG_INFINITY;
        for c in 0..k {
            if can[(r, c)] != 0.0 {
                top = top.max(z[(r, c)]);
            }
        }
        let mut sum = 0.0;
        for c in 0..k {
            let p = if can[(r, c)] != 0.0 {
                (z[(r, c)] - top).exp()
            } else {
                0.0
            };
            z[(r, c)] = p;
            sum += p;
        }
        for c in 0..k {
            z[(r, c)] /= sum;
        }
    }
}

// Adam's state for one array of parameters.
struct Adam {
    m: Vec<f32>,
    v: Vec<f32>,
}

impl Adam {
    fn new(n: usize) -> Self {
        Adam {
            m: vec![0.0; n],
            v: vec![0.0; n],
        }
    }
    fn step(&mut self, p: &mut [f32], g: &[f32], rate: f32, step: i32, decay: f32) {
        let (c1, c2) = (1.0 - 0.9f32.powi(step), 1.0 - 0.999f32.powi(step));
        for i in 0..p.len() {
            self.m[i] = 0.9 * self.m[i] + 0.1 * g[i];
            self.v[i] = 0.999 * self.v[i] + 0.001 * g[i] * g[i];
            p[i] -= rate * (self.m[i] / c1) / ((self.v[i] / c2).sqrt() + 1e-8);
            p[i] -= rate * decay * p[i];
        }
    }
}

/// The least finite timing in `ns` (or `f64::INFINITY` if none is finite).
pub(crate) fn best_time(ns: &[f64]) -> f64 {
    ns.iter()
        .copied()
        .filter(|t| t.is_finite())
        .fold(f64::INFINITY, f64::min)
}

fn masked_top_sum(z: &[f32], can: &[bool]) -> (f32, f32) {
    let top = z
        .iter()
        .zip(can)
        .filter(|(_, &c)| c)
        .map(|(&v, _)| v)
        .fold(f32::NEG_INFINITY, f32::max);
    let total: f32 = z
        .iter()
        .zip(can)
        .filter(|(_, &c)| c)
        .map(|(&v, _)| (v - top).exp())
        .sum();
    (top, total)
}

fn init_weights(rows: usize, cols: usize, rng: &mut Rng) -> DMatrix<f32> {
    let scale = (2.0 / rows as f32).sqrt();
    let mut w = DMatrix::from_fn(rows, cols, |_, _| 0.0);
    for r in 0..rows {
        for c in 0..cols {
            w[(r, c)] = rng.normal() * scale;
        }
    }
    w
}

fn forward_pass(
    xs: &DMatrix<f32>,
    w1: &DMatrix<f32>,
    b1: &[f32],
    w2: &DMatrix<f32>,
    b2: &[f32],
) -> (DMatrix<f32>, DMatrix<f32>) {
    let mut hid = xs * w1;
    add_rows(&mut hid, b1);
    hid.apply(|v| *v = v.max(0.0));
    let mut z = &hid * w2;
    add_rows(&mut z, b2);
    (hid, z)
}

fn add_rows(m: &mut DMatrix<f32>, b: &[f32]) {
    for (c, &v) in b.iter().enumerate() {
        m.column_mut(c).add_scalar_mut(v);
    }
}

fn column_sums(m: &DMatrix<f32>) -> Vec<f32> {
    m.column_iter().map(|c| c.sum()).collect()
}

impl Mlp {
    /// A network trained on `s` from `seed` with `HIDDEN` hidden units: Adam, `STEPS` steps,
    /// every shape a step (`BATCH` at random past that).
    pub fn train(s: &Samples, seed: u64) -> Mlp {
        Self::train_hidden(s, seed, HIDDEN)
    }

    /// A network trained on `s` from `seed` with `h` hidden units.
    pub fn train_hidden(s: &Samples, seed: u64, h: usize) -> Mlp {
        let (n, f, k) = (s.len(), s.f, s.k);
        assert!(n > 0, "no shape to train on");
        let mut rng = Rng::new(seed);
        let mut x = DMatrix::from_row_slice(n, f, &s.x);
        let (mut mu, mut sd, mut flat) = (vec![0.0; f], vec![1.0; f], Vec::new());
        for c in 0..f {
            let col = x.column(c);
            let mean = col.iter().map(|&v| v as f64).sum::<f64>() / n as f64;
            let var = col.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n as f64;
            mu[c] = mean as f32;
            if (var.sqrt() as f32) < FLAT {
                flat.push(c);
            } else {
                sd[c] = var.sqrt() as f32;
            }
            let (m, d) = (mu[c], sd[c]);
            x.column_mut(c).apply(|v| *v = (*v - m) / d);
        }
        let q = DMatrix::from_row_slice(n, k, &s.q);
        let can = DMatrix::from_iterator(k, n, s.can.iter().map(|&c| c as u8 as f32)).transpose();
        // Weights normal at sqrt(2 / inputs), row by row; biases zero.
        let mut w1 = init_weights(f, h, &mut rng);
        for &r in &flat {
            w1.row_mut(r).fill(0.0);
        }
        let mut w2 = init_weights(h, k, &mut rng);
        let (mut b1, mut b2) = (vec![0.0f32; h], vec![0.0f32; k]);
        let mut adam = [
            Adam::new(f * h),
            Adam::new(h),
            Adam::new(h * k),
            Adam::new(k),
        ];
        let mut tail = Vec::new();
        let whole = n <= BATCH;
        let mut order: Vec<usize> = (0..n).collect();
        for step in 1..=STEPS {
            let (xb, qb, cb);
            let (xr, qr, cr) = if whole {
                (&x, &q, &can)
            } else {
                // The step's shapes: the first BATCH of a partial shuffle.
                for i in 0..BATCH {
                    order.swap(i, i + rng.below(n - i));
                }
                let rows = &order[..BATCH];
                xb = x.select_rows(rows);
                qb = q.select_rows(rows);
                cb = can.select_rows(rows);
                (&xb, &qb, &cb)
            };
            let nb = xr.nrows() as f32;
            let (hid, mut z) = forward_pass(xr, &w1, &b1, &w2, &b2);
            softmax(&mut z, cr);
            if step > STEPS - 20 {
                let loss: f32 = z
                    .iter()
                    .zip(qr.iter())
                    .map(|(&p, &t)| if t > 0.0 { -t * p.max(1e-30).ln() } else { 0.0 })
                    .sum();
                tail.push(loss / nb);
            }
            // z becomes the logits' gradient.
            z.zip_apply(qr, |p, t| *p = (*p - t) / nb);
            let gw2 = hid.tr_mul(&z);
            let gb2 = column_sums(&z);
            let mut dh = &z * w2.transpose();
            dh.zip_apply(&hid, |d, a| {
                if a <= 0.0 {
                    *d = 0.0
                }
            });
            let gw1 = xr.tr_mul(&dh);
            let gb1 = column_sums(&dh);
            let rate = RATES.1
                + 0.5
                    * (RATES.0 - RATES.1)
                    * (1.0 + (std::f32::consts::PI * step as f32 / STEPS as f32).cos());
            adam[0].step(w1.as_mut_slice(), gw1.as_slice(), rate, step as i32, DECAY);
            adam[1].step(&mut b1, &gb1, rate, step as i32, 0.0);
            adam[2].step(w2.as_mut_slice(), gw2.as_slice(), rate, step as i32, DECAY);
            adam[3].step(&mut b2, &gb2, rate, step as i32, 0.0);
        }
        Mlp {
            f,
            h,
            k,
            w1,
            b1,
            w2,
            b2,
            mu,
            sd,
            flat,
            loss: tail.iter().sum::<f32>() / tail.len().max(1) as f32,
        }
    }

    /// Each shape's logits, a row of `k`: `x` holds rows of `f` inputs.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / self.f;
        let mut xs = DMatrix::from_row_slice(n, self.f, x);
        for c in 0..self.f {
            let (m, d) = (self.mu[c], self.sd[c]);
            xs.column_mut(c).apply(|v| *v = (*v - m) / d);
        }
        let (_, z) = forward_pass(&xs, &self.w1, &self.b1, &self.w2, &self.b2);
        z.transpose().as_slice().to_vec()
    }

    /// The weights as the run-time network reads them, the inputs' scaling folded in: the first
    /// layer a row an input, its biases, the second a row a hidden unit, its biases, each row
    /// padded with zeros to `outs` logits.
    pub fn weights(&self, outs: usize) -> Vec<f32> {
        assert!(outs >= self.k);
        let (f, h) = (self.f, self.h);
        let mut out = Vec::with_capacity(f * h + h + h * outs + outs);
        let mut b1 = self.b1.clone();
        for r in 0..f {
            for c in 0..h {
                let w = self.w1[(r, c)] / self.sd[r];
                out.push(w);
                b1[c] -= w * self.mu[r];
            }
        }
        out.extend(b1);
        for r in 0..h {
            out.extend((0..outs).map(|c| if c < self.k { self.w2[(r, c)] } else { 0.0 }));
        }
        out.extend((0..outs).map(|c| if c < self.k { self.b2[c] } else { 0.0 }));
        out
    }
}

/// The greatest logit's algorithm among those that can run, a shape a row.
pub fn picks(z: &[f32], can: &[bool], k: usize) -> Vec<usize> {
    z.chunks(k)
        .zip(can.chunks(k))
        .map(|(z, can)| {
            let mut best = (f32::NEG_INFINITY, 0);
            for c in 0..k {
                if can[c] && z[c] > best.0 {
                    best = (z[c], c);
                }
            }
            best.1
        })
        .collect()
}

/// A council on `s`: member i from seed `seed + i`, each on a thread of the pool.
pub fn council(s: &Samples, seed: u64) -> Vec<Mlp> {
    council_hidden(s, seed, HIDDEN)
}

/// A council on `s` with `h` hidden units per member.
pub fn council_hidden(s: &Samples, seed: u64, h: usize) -> Vec<Mlp> {
    (0..COUNCIL as u64)
        .into_par_iter()
        .map(|i| Mlp::train_hidden(s, seed + i, h))
        .collect()
}

/// A council's vote, a row of `k` a shape: the mean of its members' log probabilities over the
/// algorithms that can run (0 for one that can't).
pub fn vote(members: &[Mlp], x: &[f32], can: &[bool]) -> Vec<f32> {
    let k = members[0].k;
    let mut sum = vec![0.0f32; can.len()];
    for m in members {
        let z = m.logits(x);
        for ((z, can), out) in z.chunks(k).zip(can.chunks(k)).zip(sum.chunks_mut(k)) {
            let (top, total) = masked_top_sum(z, can);
            let log_total = total.ln();
            for c in (0..k).filter(|&c| can[c]) {
                out[c] += (z[c] - top) - log_total;
            }
        }
    }
    sum.iter_mut().for_each(|v| *v /= members.len() as f32);
    sum
}

/// Whether a council's members pick differently, a shape each.
pub fn split(members: &[Mlp], x: &[f32], can: &[bool]) -> Vec<bool> {
    split_by(members, x, can, 0)
}

/// Whether a council's members' picks lie further apart than `near` ways, a shape each: for ways
/// in order of a size, where neighbours are near ties.
pub fn split_by(members: &[Mlp], x: &[f32], can: &[bool], near: usize) -> Vec<bool> {
    let k = members[0].k;
    let all: Vec<Vec<usize>> = members
        .iter()
        .map(|m| picks(&m.logits(x), can, k))
        .collect();
    (0..can.len() / k)
        .map(|i| {
            let (lo, hi) = all
                .iter()
                .fold((usize::MAX, 0), |(lo, hi), p| (lo.min(p[i]), hi.max(p[i])));
            hi - lo > near
        })
        .collect()
}

/// One network trained toward a council's vote over the shapes `x`, timed or not.
pub fn copy(members: &[Mlp], x: &[f32], can: &[bool], seed: u64) -> Mlp {
    copy_hidden(members, x, can, seed, members[0].h)
}

/// Exact KL(q || p) over a sample set `s` for a candidate student network `m`:
/// mean_i sum_{c: can[c]} q_ic * (ln q_ic - log_softmax(z_i)_c).
fn kl_loss(m: &Mlp, s: &Samples) -> f64 {
    let k = s.k;
    let z = m.logits(&s.x);
    let mut total = 0.0f64;
    let mut n = 0usize;
    for ((z, q), can) in z.chunks(k).zip(s.q.chunks(k)).zip(s.can.chunks(k)) {
        let top = (0..k)
            .filter(|&c| can[c])
            .map(|c| z[c] as f64)
            .fold(f64::NEG_INFINITY, f64::max);
        let denom: f64 = (0..k)
            .filter(|&c| can[c])
            .map(|c| (z[c] as f64 - top).exp())
            .sum();
        let log_denom = denom.ln();
        let mut row = 0.0f64;
        for c in (0..k).filter(|&c| can[c]) {
            let qc = q[c] as f64;
            if qc > 0.0 {
                let log_p = (z[c] as f64 - top) - log_denom;
                row += qc * (qc.ln() - log_p);
            }
        }
        total += row;
        n += 1;
    }
    if n == 0 {
        0.0
    } else {
        total / n as f64
    }
}

/// One network of `h` hidden units trained toward a council's vote over `x`. Trains `COUNCIL`
/// student candidates in parallel from fixed seeds `seed..seed + COUNCIL` over the full `x` and
/// returns the candidate with minimum `KL(vote || copy)`.
pub fn copy_hidden(members: &[Mlp], x: &[f32], can: &[bool], seed: u64, h: usize) -> Mlp {
    let (f, k) = (members[0].f, members[0].k);
    let v = vote(members, x, can);
    let mut s = Samples::new(f, k);
    for ((x, v), can) in x.chunks(f).zip(v.chunks(k)).zip(can.chunks(k)) {
        // The vote's probabilities: its log probabilities' softmax.
        let (top, total) = masked_top_sum(v, can);
        let q: Vec<f32> = (0..k)
            .map(|c| {
                if can[c] {
                    (v[c] - top).exp() / total
                } else {
                    0.0
                }
            })
            .collect();
        s.push_label(x, &q, can);
    }
    council_hidden(&s, seed, h)
        .into_par_iter()
        .enumerate()
        .map(|(i, m)| {
            let kl = kl_loss(&m, &s);
            (i, m, kl)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .min_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)))
        .expect("COUNCIL >= 1")
        .1
}

/// The time lost by a pick: its ns over the fastest's, less one. A pick that can't run: infinite.
pub fn lost(pick: usize, ns: &[f64]) -> f64 {
    let best = best_time(ns);
    if ns[pick].is_finite() {
        ns[pick] / best - 1.0
    } else {
        f64::INFINITY
    }
}

/// (mean, worst, of the summed time) lost by `picks` on shapes of `ns` (rows of `k`).
pub fn lost_by(picks: &[usize], ns: &[f64], k: usize) -> (f64, f64, f64) {
    if picks.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    let rows: Vec<&[f64]> = ns.chunks(k).collect();
    let each: Vec<f64> = picks.iter().zip(&rows).map(|(&p, t)| lost(p, t)).collect();
    let best: f64 = rows.iter().map(|t| best_time(t)).sum();
    let got: f64 = picks.iter().zip(&rows).map(|(&p, t)| t[p]).sum();
    (
        each.iter().sum::<f64>() / each.len() as f64,
        each.iter().cloned().fold(f64::MIN, f64::max),
        got / best - 1.0,
    )
}
