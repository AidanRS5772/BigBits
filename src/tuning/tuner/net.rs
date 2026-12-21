//! Dispatch networks, the trainer (docs/nn_dispatch.md, "The recipe that gave the numbers"): one
//! hidden layer of ReLU units and a logit an algorithm, trained toward soft labels of measured
//! times. A council is several from fixed seeds; where its members pick differently the timings
//! do not settle the pick. A copy is one network trained toward a council's vote, which is what
//! a tuning file holds. Nothing here is random between runs: the same samples give the same
//! weights.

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
// Rows per L1-resident tile during training and inference.
const TILE: usize = 64;
// Conservative staged pruning schedule for `copy_hidden` student restarts:
// all `COUNCIL` restarts run to `PRUNE_STEP_1`, keeping at least `PRUNE_KEEP_1` (plus any within
// `PRUNE_MARGIN` of the cutoff); survivors run to `PRUNE_STEP_2`, keeping at least `PRUNE_KEEP_2`
// (plus any within `PRUNE_MARGIN` of the cutoff); finalists finish the full `STEPS` cosine schedule.
const PRUNE_STEP_1: usize = 900;
const PRUNE_STEP_2: usize = 1800;
const PRUNE_KEEP_1: usize = 4;
const PRUNE_KEEP_2: usize = 2;
const PRUNE_MARGIN: f64 = 1.03;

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

    fn with_capacity(f: usize, k: usize, n: usize) -> Self {
        Samples {
            f,
            k,
            x: Vec::with_capacity(n * f),
            q: Vec::with_capacity(n * k),
            can: Vec::with_capacity(n * k),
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
        let k = self.k;
        self.x.extend_from_slice(x);
        if k <= 32 {
            let mut q = [0.0f64; 32];
            let mut sum = 0.0f64;
            for c in 0..k {
                let t = ns[c];
                if t.is_finite() {
                    let v = (-(t / best).ln() / TAU).exp();
                    q[c] = v;
                    sum += v;
                }
            }
            let inv_sum = 1.0 / sum;
            for c in 0..k {
                self.q.push((q[c] * inv_sum) as f32);
                self.can.push(ns[c].is_finite());
            }
        } else {
            let mut q = Vec::with_capacity(k);
            let mut sum = 0.0f64;
            for &t in ns {
                let v = if t.is_finite() {
                    (-(t / best).ln() / TAU).exp()
                } else {
                    0.0
                };
                q.push(v);
                sum += v;
            }
            let inv_sum = 1.0 / sum;
            self.q.extend(q.iter().map(|&v| (v * inv_sum) as f32));
            self.can.extend(ns.iter().map(|t| t.is_finite()));
        }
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
    /// First-layer weights in row-major `(f, h)`: input `r`, hidden `j` at `r * h + j`.
    w1: Vec<f32>,
    b1: Vec<f32>,
    /// Second-layer weights transposed in row-major `(k, h)`: output `c`, hidden `j` at `c * h + j`.
    w2_t: Vec<f32>,
    b2: Vec<f32>,
    mu: Vec<f32>,
    sd: Vec<f32>,
    /// The inputs that did not vary over the samples: their first-layer weights are zero, so a
    /// caller that does vary one cannot move the pick with what was never learned.
    pub flat: Vec<usize>,
    /// The mean of the last steps' losses.
    pub loss: f32,
}

// Pre-normalized training dataset shared across all parallel members of a council or copy.
struct PreparedSamples<'a> {
    n: usize,
    f: usize,
    k: usize,
    x: Vec<f32>,
    q: &'a [f32],
    can: &'a [bool],
    mu: Vec<f32>,
    sd: Vec<f32>,
    flat: Vec<usize>,
}

impl<'a> PreparedSamples<'a> {
    fn new(s: &'a Samples) -> Self {
        let (n, f, k) = (s.len(), s.f, s.k);
        assert!(n > 0, "no shape to train on");
        let mut sum = vec![0.0f64; f];
        for row in s.x.chunks_exact(f) {
            for c in 0..f {
                sum[c] += row[c] as f64;
            }
        }
        let inv_n = 1.0 / n as f64;
        let mean: Vec<f64> = sum.iter().map(|&v| v * inv_n).collect();
        let mut sq = vec![0.0f64; f];
        for row in s.x.chunks_exact(f) {
            for c in 0..f {
                let d = row[c] as f64 - mean[c];
                sq[c] += d * d;
            }
        }
        let mut mu = vec![0.0f32; f];
        let mut sd = vec![1.0f32; f];
        let mut flat = Vec::new();
        for c in 0..f {
            mu[c] = mean[c] as f32;
            let std_dev = (sq[c] * inv_n).sqrt() as f32;
            if std_dev < FLAT {
                flat.push(c);
            } else {
                sd[c] = std_dev;
            }
        }
        let mut x = Vec::with_capacity(n * f);
        for row in s.x.chunks_exact(f) {
            for c in 0..f {
                x.push((row[c] - mu[c]) / sd[c]);
            }
        }
        PreparedSamples {
            n,
            f,
            k,
            x,
            q: &s.q,
            can: &s.can,
            mu,
            sd,
            flat,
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

    #[inline]
    fn step_scaled(
        &mut self,
        p: &mut [f32],
        g: &mut [f32],
        inv_nb: f32,
        rate: f32,
        inv_c1: f32,
        inv_c2: f32,
        decay: f32,
    ) {
        let step_scale = rate * inv_c1;
        let decay_scale = rate * decay;
        for i in 0..p.len() {
            let gi = g[i] * inv_nb;
            g[i] = 0.0;
            let mi = 0.9 * self.m[i] + 0.1 * gi;
            let vi = 0.999 * self.v[i] + 0.001 * gi * gi;
            self.m[i] = mi;
            self.v[i] = vi;
            let mut pi = p[i] - step_scale * mi / ((vi * inv_c2).sqrt() + 1e-8);
            pi -= decay_scale * pi;
            p[i] = pi;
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
    let mut top = f32::NEG_INFINITY;
    for (&v, &c) in z.iter().zip(can) {
        if c && v > top {
            top = v;
        }
    }
    let mut total = 0.0f32;
    for (&v, &c) in z.iter().zip(can) {
        if c {
            total += (v - top).exp();
        }
    }
    (top, total)
}

#[inline(always)]
fn sum8(a: [f32; 8]) -> f32 {
    (a[0] + a[4]) + (a[1] + a[5]) + (a[2] + a[6]) + (a[3] + a[7])
}

// Reusable L1-resident tile scratch buffers (allocated once per trainer, zero per-step allocations).
struct TrainScratch {
    x_tile: Vec<f32>,
    q_tile: Vec<f32>,
    can_tile: Vec<bool>,
    hid_tile: Vec<f32>,
    dh_tile: Vec<f32>,
    dz_tile: Vec<f32>,
    gw1: Vec<f32>,
    gb1: Vec<f32>,
    gw2_t: Vec<f32>,
    gb2: Vec<f32>,
}

impl TrainScratch {
    fn new(f: usize, h: usize, k: usize) -> Self {
        TrainScratch {
            x_tile: vec![0.0; TILE * f],
            q_tile: vec![0.0; TILE * k],
            can_tile: vec![false; TILE * k],
            hid_tile: vec![0.0; TILE * h],
            dh_tile: vec![0.0; TILE * h],
            dz_tile: vec![0.0; TILE * k],
            gw1: vec![0.0; f * h],
            gb1: vec![0.0; h],
            gw2_t: vec![0.0; k * h],
            gb2: vec![0.0; k],
        }
    }
}

// Softmax + optional cross-entropy loss + gradient `dz = p - q` + `gb2 += dz` for a tile of `m` rows.
#[inline]
fn softmax_and_grad_tile(
    m: usize,
    k: usize,
    dz_tile: &mut [f32],
    q_tile: &[f32],
    can_tile: &[bool],
    gb2: &mut [f32],
    need_loss: bool,
) -> f32 {
    let mut loss = 0.0f32;
    for i in 0..m {
        let base = i * k;
        let z = &mut dz_tile[base..base + k];
        let q = &q_tile[base..base + k];
        let can = &can_tile[base..base + k];
        let mut top = f32::NEG_INFINITY;
        for c in 0..k {
            if can[c] && z[c] > top {
                top = z[c];
            }
        }
        let mut sum = 0.0f32;
        for c in 0..k {
            let e = if can[c] { (z[c] - top).exp() } else { 0.0 };
            z[c] = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        if need_loss {
            for c in 0..k {
                let p = z[c] * inv_sum;
                let t = q[c];
                if t > 0.0 {
                    loss -= t * p.max(1e-30).ln();
                }
                let d = p - t;
                z[c] = d;
                gb2[c] += d;
            }
        } else {
            for c in 0..k {
                let d = z[c] * inv_sum - q[c];
                z[c] = d;
                gb2[c] += d;
            }
        }
    }
    loss
}

// Specialized 4x8 register-blocked forward+backward tile kernel for H in {24, 32} (every BigBits net).
#[allow(clippy::too_many_arguments)]
fn accum_tile_fixed<const H: usize>(
    m: usize,
    f: usize,
    k: usize,
    x_tile: &[f32],
    q_tile: &[f32],
    can_tile: &[bool],
    w1: &[f32],
    b1: &[f32],
    w2_t: &[f32],
    b2: &[f32],
    hid_tile: &mut [f32],
    dh_tile: &mut [f32],
    dz_tile: &mut [f32],
    gw1: &mut [f32],
    gb1: &mut [f32],
    gw2_t: &mut [f32],
    gb2: &mut [f32],
    need_loss: bool,
) -> f32 {
    debug_assert_eq!(H % 8, 0);
    // 1. Forward Layer 1 + bias + ReLU: hid[m, H] = relu(b1 + x[m, f] * w1[f, H]).
    let mut i = 0;
    while i + 4 <= m {
        let x0 = &x_tile[i * f..(i + 1) * f];
        let x1 = &x_tile[(i + 1) * f..(i + 2) * f];
        let x2 = &x_tile[(i + 2) * f..(i + 3) * f];
        let x3 = &x_tile[(i + 3) * f..(i + 4) * f];
        let mut j = 0;
        while j < H {
            let mut a0 = [0.0f32; 8];
            a0.copy_from_slice(&b1[j..j + 8]);
            let mut a1 = a0;
            let mut a2 = a0;
            let mut a3 = a0;
            for r in 0..f {
                let w = &w1[r * H + j..r * H + j + 8];
                let (v0, v1, v2, v3) = (x0[r], x1[r], x2[r], x3[r]);
                for l in 0..8 {
                    let wl = w[l];
                    a0[l] += v0 * wl;
                    a1[l] += v1 * wl;
                    a2[l] += v2 * wl;
                    a3[l] += v3 * wl;
                }
            }
            for l in 0..8 {
                hid_tile[i * H + j + l] = a0[l].max(0.0);
                hid_tile[(i + 1) * H + j + l] = a1[l].max(0.0);
                hid_tile[(i + 2) * H + j + l] = a2[l].max(0.0);
                hid_tile[(i + 3) * H + j + l] = a3[l].max(0.0);
            }
            j += 8;
        }
        i += 4;
    }
    while i < m {
        let xr = &x_tile[i * f..(i + 1) * f];
        let hr = &mut hid_tile[i * H..(i + 1) * H];
        hr.copy_from_slice(&b1[..H]);
        for r in 0..f {
            let v = xr[r];
            let w = &w1[r * H..(r + 1) * H];
            for j in 0..H {
                hr[j] += v * w[j];
            }
        }
        for j in 0..H {
            hr[j] = hr[j].max(0.0);
        }
        i += 1;
    }

    // 2. Forward Layer 2 + bias: z[m, k] = b2 + hid[m, H] * w2_t[k, H]^T.
    i = 0;
    while i + 4 <= m {
        let h0 = &hid_tile[i * H..(i + 1) * H];
        let h1 = &hid_tile[(i + 1) * H..(i + 2) * H];
        let h2 = &hid_tile[(i + 2) * H..(i + 3) * H];
        let h3 = &hid_tile[(i + 3) * H..(i + 4) * H];
        for c in 0..k {
            let wc = &w2_t[c * H..(c + 1) * H];
            let (mut s0, mut s1, mut s2, mut s3) =
                ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
            let mut j = 0;
            while j < H {
                for l in 0..8 {
                    let w = wc[j + l];
                    s0[l] += h0[j + l] * w;
                    s1[l] += h1[j + l] * w;
                    s2[l] += h2[j + l] * w;
                    s3[l] += h3[j + l] * w;
                }
                j += 8;
            }
            let b = b2[c];
            dz_tile[i * k + c] = b + sum8(s0);
            dz_tile[(i + 1) * k + c] = b + sum8(s1);
            dz_tile[(i + 2) * k + c] = b + sum8(s2);
            dz_tile[(i + 3) * k + c] = b + sum8(s3);
        }
        i += 4;
    }
    while i < m {
        let hr = &hid_tile[i * H..(i + 1) * H];
        for c in 0..k {
            let wc = &w2_t[c * H..(c + 1) * H];
            let mut s = [0.0f32; 8];
            let mut j = 0;
            while j < H {
                for l in 0..8 {
                    s[l] += hr[j + l] * wc[j + l];
                }
                j += 8;
            }
            dz_tile[i * k + c] = b2[c] + sum8(s);
        }
        i += 1;
    }

    // 3. Softmax, optional cross-entropy loss, dz = p - q, and gb2 accumulation.
    let loss = softmax_and_grad_tile(m, k, dz_tile, q_tile, can_tile, gb2, need_loss);

    // 4. Backward 2a: gw2_t[k, H] += dz[m, k]^T * hid[m, H].
    let mut c = 0;
    while c + 4 <= k {
        let mut j = 0;
        while j < H {
            let mut a0 = [0.0f32; 8];
            let mut a1 = [0.0f32; 8];
            let mut a2 = [0.0f32; 8];
            let mut a3 = [0.0f32; 8];
            a0.copy_from_slice(&gw2_t[c * H + j..c * H + j + 8]);
            a1.copy_from_slice(&gw2_t[(c + 1) * H + j..(c + 1) * H + j + 8]);
            a2.copy_from_slice(&gw2_t[(c + 2) * H + j..(c + 2) * H + j + 8]);
            a3.copy_from_slice(&gw2_t[(c + 3) * H + j..(c + 3) * H + j + 8]);
            for row in 0..m {
                let dz = &dz_tile[row * k + c..row * k + c + 4];
                let hi = &hid_tile[row * H + j..row * H + j + 8];
                let (d0, d1, d2, d3) = (dz[0], dz[1], dz[2], dz[3]);
                for l in 0..8 {
                    let hl = hi[l];
                    a0[l] += d0 * hl;
                    a1[l] += d1 * hl;
                    a2[l] += d2 * hl;
                    a3[l] += d3 * hl;
                }
            }
            gw2_t[c * H + j..c * H + j + 8].copy_from_slice(&a0);
            gw2_t[(c + 1) * H + j..(c + 1) * H + j + 8].copy_from_slice(&a1);
            gw2_t[(c + 2) * H + j..(c + 2) * H + j + 8].copy_from_slice(&a2);
            gw2_t[(c + 3) * H + j..(c + 3) * H + j + 8].copy_from_slice(&a3);
            j += 8;
        }
        c += 4;
    }
    while c < k {
        let mut j = 0;
        while j < H {
            let mut a = [0.0f32; 8];
            a.copy_from_slice(&gw2_t[c * H + j..c * H + j + 8]);
            for row in 0..m {
                let d = dz_tile[row * k + c];
                let hi = &hid_tile[row * H + j..row * H + j + 8];
                for l in 0..8 {
                    a[l] += d * hi[l];
                }
            }
            gw2_t[c * H + j..c * H + j + 8].copy_from_slice(&a);
            j += 8;
        }
        c += 1;
    }

    // 5. Backward 2b: dh[m, H] = (dz[m, k] * w2_t[k, H]) * (hid > 0) and gb1 += sum_i dh[i].
    i = 0;
    while i + 4 <= m {
        let d0 = &dz_tile[i * k..(i + 1) * k];
        let d1 = &dz_tile[(i + 1) * k..(i + 2) * k];
        let d2 = &dz_tile[(i + 2) * k..(i + 3) * k];
        let d3 = &dz_tile[(i + 3) * k..(i + 4) * k];
        let mut j = 0;
        while j < H {
            let mut a0 = [0.0f32; 8];
            let mut a1 = [0.0f32; 8];
            let mut a2 = [0.0f32; 8];
            let mut a3 = [0.0f32; 8];
            for c in 0..k {
                let wc = &w2_t[c * H + j..c * H + j + 8];
                let (v0, v1, v2, v3) = (d0[c], d1[c], d2[c], d3[c]);
                for l in 0..8 {
                    let w = wc[l];
                    a0[l] += v0 * w;
                    a1[l] += v1 * w;
                    a2[l] += v2 * w;
                    a3[l] += v3 * w;
                }
            }
            for l in 0..8 {
                let m0 = if hid_tile[i * H + j + l] > 0.0 {
                    a0[l]
                } else {
                    0.0
                };
                let m1 = if hid_tile[(i + 1) * H + j + l] > 0.0 {
                    a1[l]
                } else {
                    0.0
                };
                let m2 = if hid_tile[(i + 2) * H + j + l] > 0.0 {
                    a2[l]
                } else {
                    0.0
                };
                let m3 = if hid_tile[(i + 3) * H + j + l] > 0.0 {
                    a3[l]
                } else {
                    0.0
                };
                dh_tile[i * H + j + l] = m0;
                dh_tile[(i + 1) * H + j + l] = m1;
                dh_tile[(i + 2) * H + j + l] = m2;
                dh_tile[(i + 3) * H + j + l] = m3;
                gb1[j + l] += (m0 + m1) + (m2 + m3);
            }
            j += 8;
        }
        i += 4;
    }
    while i < m {
        let dr = &dz_tile[i * k..(i + 1) * k];
        let hr = &hid_tile[i * H..(i + 1) * H];
        let dhr = &mut dh_tile[i * H..(i + 1) * H];
        dhr.fill(0.0);
        for c in 0..k {
            let v = dr[c];
            let wc = &w2_t[c * H..(c + 1) * H];
            for j in 0..H {
                dhr[j] += v * wc[j];
            }
        }
        for j in 0..H {
            let val = if hr[j] > 0.0 { dhr[j] } else { 0.0 };
            dhr[j] = val;
            gb1[j] += val;
        }
        i += 1;
    }

    // 6. Backward 1: gw1[f, H] += x[m, f]^T * dh[m, H].
    let mut r = 0;
    while r + 4 <= f {
        let mut j = 0;
        while j < H {
            let mut a0 = [0.0f32; 8];
            let mut a1 = [0.0f32; 8];
            let mut a2 = [0.0f32; 8];
            let mut a3 = [0.0f32; 8];
            a0.copy_from_slice(&gw1[r * H + j..r * H + j + 8]);
            a1.copy_from_slice(&gw1[(r + 1) * H + j..(r + 1) * H + j + 8]);
            a2.copy_from_slice(&gw1[(r + 2) * H + j..(r + 2) * H + j + 8]);
            a3.copy_from_slice(&gw1[(r + 3) * H + j..(r + 3) * H + j + 8]);
            for row in 0..m {
                let xi = &x_tile[row * f + r..row * f + r + 4];
                let dhi = &dh_tile[row * H + j..row * H + j + 8];
                let (x0, x1, x2, x3) = (xi[0], xi[1], xi[2], xi[3]);
                for l in 0..8 {
                    let dl = dhi[l];
                    a0[l] += x0 * dl;
                    a1[l] += x1 * dl;
                    a2[l] += x2 * dl;
                    a3[l] += x3 * dl;
                }
            }
            gw1[r * H + j..r * H + j + 8].copy_from_slice(&a0);
            gw1[(r + 1) * H + j..(r + 1) * H + j + 8].copy_from_slice(&a1);
            gw1[(r + 2) * H + j..(r + 2) * H + j + 8].copy_from_slice(&a2);
            gw1[(r + 3) * H + j..(r + 3) * H + j + 8].copy_from_slice(&a3);
            j += 8;
        }
        r += 4;
    }
    while r < f {
        let mut j = 0;
        while j < H {
            let mut a = [0.0f32; 8];
            a.copy_from_slice(&gw1[r * H + j..r * H + j + 8]);
            for row in 0..m {
                let x = x_tile[row * f + r];
                let dhi = &dh_tile[row * H + j..row * H + j + 8];
                for l in 0..8 {
                    a[l] += x * dhi[l];
                }
            }
            gw1[r * H + j..r * H + j + 8].copy_from_slice(&a);
            j += 8;
        }
        r += 1;
    }

    loss
}

// General fallback forward+backward tile kernel for any hidden width `h`.
#[allow(clippy::too_many_arguments)]
fn accum_tile_dyn(
    m: usize,
    f: usize,
    h: usize,
    k: usize,
    x_tile: &[f32],
    q_tile: &[f32],
    can_tile: &[bool],
    w1: &[f32],
    b1: &[f32],
    w2_t: &[f32],
    b2: &[f32],
    hid_tile: &mut [f32],
    dh_tile: &mut [f32],
    dz_tile: &mut [f32],
    gw1: &mut [f32],
    gb1: &mut [f32],
    gw2_t: &mut [f32],
    gb2: &mut [f32],
    need_loss: bool,
) -> f32 {
    // 1. Forward Layer 1 + bias + ReLU.
    for i in 0..m {
        let xr = &x_tile[i * f..(i + 1) * f];
        let hr = &mut hid_tile[i * h..(i + 1) * h];
        hr.copy_from_slice(b1);
        for r in 0..f {
            let v = xr[r];
            let w = &w1[r * h..(r + 1) * h];
            for j in 0..h {
                hr[j] += v * w[j];
            }
        }
        for v in hr.iter_mut() {
            *v = v.max(0.0);
        }
    }

    // 2. Forward Layer 2 + bias.
    for i in 0..m {
        let hr = &hid_tile[i * h..(i + 1) * h];
        for c in 0..k {
            let wc = &w2_t[c * h..(c + 1) * h];
            let mut s = b2[c];
            for j in 0..h {
                s += hr[j] * wc[j];
            }
            dz_tile[i * k + c] = s;
        }
    }

    // 3. Softmax, loss, dz = p - q, and gb2.
    let loss = softmax_and_grad_tile(m, k, dz_tile, q_tile, can_tile, gb2, need_loss);

    // 4. Backward 2a: gw2_t += dz^T * hid.
    for c in 0..k {
        let g = &mut gw2_t[c * h..(c + 1) * h];
        for i in 0..m {
            let d = dz_tile[i * k + c];
            let hi = &hid_tile[i * h..(i + 1) * h];
            for j in 0..h {
                g[j] += d * hi[j];
            }
        }
    }

    // 5. Backward 2b: dh = (dz * w2_t) * (hid > 0) and gb1 += sum dh.
    for i in 0..m {
        let dr = &dz_tile[i * k..(i + 1) * k];
        let hr = &hid_tile[i * h..(i + 1) * h];
        let dhr = &mut dh_tile[i * h..(i + 1) * h];
        dhr.fill(0.0);
        for c in 0..k {
            let v = dr[c];
            let wc = &w2_t[c * h..(c + 1) * h];
            for j in 0..h {
                dhr[j] += v * wc[j];
            }
        }
        for j in 0..h {
            let val = if hr[j] > 0.0 { dhr[j] } else { 0.0 };
            dhr[j] = val;
            gb1[j] += val;
        }
    }

    // 6. Backward 1: gw1 += x^T * dh.
    for r in 0..f {
        let g = &mut gw1[r * h..(r + 1) * h];
        for i in 0..m {
            let v = x_tile[i * f + r];
            let dhi = &dh_tile[i * h..(i + 1) * h];
            for j in 0..h {
                g[j] += v * dhi[j];
            }
        }
    }

    loss
}

// Forward-only tile kernel for inference (`logits` and `kl_loss`).
#[allow(clippy::too_many_arguments)]
fn forward_tile_fixed<const H: usize>(
    m: usize,
    f: usize,
    k: usize,
    x_tile: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2_t: &[f32],
    b2: &[f32],
    hid_tile: &mut [f32],
    z_out: &mut [f32],
) {
    let mut i = 0;
    while i + 4 <= m {
        let x0 = &x_tile[i * f..(i + 1) * f];
        let x1 = &x_tile[(i + 1) * f..(i + 2) * f];
        let x2 = &x_tile[(i + 2) * f..(i + 3) * f];
        let x3 = &x_tile[(i + 3) * f..(i + 4) * f];
        let mut j = 0;
        while j < H {
            let mut a0 = [0.0f32; 8];
            a0.copy_from_slice(&b1[j..j + 8]);
            let mut a1 = a0;
            let mut a2 = a0;
            let mut a3 = a0;
            for r in 0..f {
                let w = &w1[r * H + j..r * H + j + 8];
                let (v0, v1, v2, v3) = (x0[r], x1[r], x2[r], x3[r]);
                for l in 0..8 {
                    let wl = w[l];
                    a0[l] += v0 * wl;
                    a1[l] += v1 * wl;
                    a2[l] += v2 * wl;
                    a3[l] += v3 * wl;
                }
            }
            for l in 0..8 {
                hid_tile[i * H + j + l] = a0[l].max(0.0);
                hid_tile[(i + 1) * H + j + l] = a1[l].max(0.0);
                hid_tile[(i + 2) * H + j + l] = a2[l].max(0.0);
                hid_tile[(i + 3) * H + j + l] = a3[l].max(0.0);
            }
            j += 8;
        }
        i += 4;
    }
    while i < m {
        let xr = &x_tile[i * f..(i + 1) * f];
        let hr = &mut hid_tile[i * H..(i + 1) * H];
        hr.copy_from_slice(&b1[..H]);
        for r in 0..f {
            let v = xr[r];
            let w = &w1[r * H..(r + 1) * H];
            for j in 0..H {
                hr[j] += v * w[j];
            }
        }
        for j in 0..H {
            hr[j] = hr[j].max(0.0);
        }
        i += 1;
    }

    i = 0;
    while i + 4 <= m {
        let h0 = &hid_tile[i * H..(i + 1) * H];
        let h1 = &hid_tile[(i + 1) * H..(i + 2) * H];
        let h2 = &hid_tile[(i + 2) * H..(i + 3) * H];
        let h3 = &hid_tile[(i + 3) * H..(i + 4) * H];
        for c in 0..k {
            let wc = &w2_t[c * H..(c + 1) * H];
            let (mut s0, mut s1, mut s2, mut s3) =
                ([0.0f32; 8], [0.0f32; 8], [0.0f32; 8], [0.0f32; 8]);
            let mut j = 0;
            while j < H {
                for l in 0..8 {
                    let w = wc[j + l];
                    s0[l] += h0[j + l] * w;
                    s1[l] += h1[j + l] * w;
                    s2[l] += h2[j + l] * w;
                    s3[l] += h3[j + l] * w;
                }
                j += 8;
            }
            let b = b2[c];
            z_out[i * k + c] = b + sum8(s0);
            z_out[(i + 1) * k + c] = b + sum8(s1);
            z_out[(i + 2) * k + c] = b + sum8(s2);
            z_out[(i + 3) * k + c] = b + sum8(s3);
        }
        i += 4;
    }
    while i < m {
        let hr = &hid_tile[i * H..(i + 1) * H];
        for c in 0..k {
            let wc = &w2_t[c * H..(c + 1) * H];
            let mut s = [0.0f32; 8];
            let mut j = 0;
            while j < H {
                for l in 0..8 {
                    s[l] += hr[j + l] * wc[j + l];
                }
                j += 8;
            }
            z_out[i * k + c] = b2[c] + sum8(s);
        }
        i += 1;
    }
}

#[allow(clippy::too_many_arguments)]
fn forward_tile(
    m: usize,
    f: usize,
    h: usize,
    k: usize,
    x_tile: &[f32],
    w1: &[f32],
    b1: &[f32],
    w2_t: &[f32],
    b2: &[f32],
    hid_tile: &mut [f32],
    z_out: &mut [f32],
) {
    match h {
        24 => forward_tile_fixed::<24>(m, f, k, x_tile, w1, b1, w2_t, b2, hid_tile, z_out),
        32 => forward_tile_fixed::<32>(m, f, k, x_tile, w1, b1, w2_t, b2, hid_tile, z_out),
        _ => {
            for i in 0..m {
                let xr = &x_tile[i * f..(i + 1) * f];
                let hr = &mut hid_tile[i * h..(i + 1) * h];
                hr.copy_from_slice(b1);
                for r in 0..f {
                    let v = xr[r];
                    let w = &w1[r * h..(r + 1) * h];
                    for j in 0..h {
                        hr[j] += v * w[j];
                    }
                }
                for v in hr.iter_mut() {
                    *v = v.max(0.0);
                }
                for c in 0..k {
                    let wc = &w2_t[c * h..(c + 1) * h];
                    let mut s = b2[c];
                    for j in 0..h {
                        s += hr[j] * wc[j];
                    }
                    z_out[i * k + c] = s;
                }
            }
        }
    }
}

// Persistent training state for one seed, enabling multi-stage training / restart pruning.
struct TrainState {
    f: usize,
    h: usize,
    k: usize,
    w1: Vec<f32>,
    b1: Vec<f32>,
    w2_t: Vec<f32>,
    b2: Vec<f32>,
    adam_w1: Adam,
    adam_b1: Adam,
    adam_w2: Adam,
    adam_b2: Adam,
    scratch: TrainScratch,
    rng: Rng,
    order: Vec<usize>,
    tail_sum: f32,
    tail_count: usize,
    beta1_pow: f32,
    beta2_pow: f32,
}

impl TrainState {
    fn new(prep: &PreparedSamples<'_>, seed: u64, h: usize) -> Self {
        let (n, f, k) = (prep.n, prep.f, prep.k);
        let mut rng = Rng::new(seed);
        // Weights normal at sqrt(2 / inputs), drawn row-by-row in identical order to DMatrix init.
        let scale1 = (2.0 / f as f32).sqrt();
        let mut w1 = Vec::with_capacity(f * h);
        for _ in 0..f * h {
            w1.push(rng.normal() * scale1);
        }
        for &r in &prep.flat {
            w1[r * h..(r + 1) * h].fill(0.0);
        }
        let scale2 = (2.0 / h as f32).sqrt();
        let mut w2_t = vec![0.0f32; k * h];
        for r in 0..h {
            for c in 0..k {
                w2_t[c * h + r] = rng.normal() * scale2;
            }
        }
        let order = if n > BATCH {
            (0..n).collect()
        } else {
            Vec::new()
        };
        TrainState {
            f,
            h,
            k,
            w1,
            b1: vec![0.0f32; h],
            w2_t,
            b2: vec![0.0f32; k],
            adam_w1: Adam::new(f * h),
            adam_b1: Adam::new(h),
            adam_w2: Adam::new(k * h),
            adam_b2: Adam::new(k),
            scratch: TrainScratch::new(f, h, k),
            rng,
            order,
            tail_sum: 0.0,
            tail_count: 0,
            beta1_pow: 1.0,
            beta2_pow: 1.0,
        }
    }

    fn run_steps(&mut self, prep: &PreparedSamples<'_>, from_step: usize, to_step: usize) {
        let (n, f, h, k) = (prep.n, self.f, self.h, self.k);
        let whole = n <= BATCH;
        let nb = if whole { n } else { BATCH };
        let inv_nb = 1.0 / nb as f32;
        let step_pi = std::f32::consts::PI / STEPS as f32;

        for step in from_step..=to_step {
            let need_loss = step > STEPS - 20;
            let mut loss_sum = 0.0f32;

            if whole {
                let mut row0 = 0;
                while row0 < n {
                    let m = (n - row0).min(TILE);
                    let x_tile = &prep.x[row0 * f..(row0 + m) * f];
                    let q_tile = &prep.q[row0 * k..(row0 + m) * k];
                    let can_tile = &prep.can[row0 * k..(row0 + m) * k];
                    loss_sum += match h {
                        24 => accum_tile_fixed::<24>(
                            m,
                            f,
                            k,
                            x_tile,
                            q_tile,
                            can_tile,
                            &self.w1,
                            &self.b1,
                            &self.w2_t,
                            &self.b2,
                            &mut self.scratch.hid_tile,
                            &mut self.scratch.dh_tile,
                            &mut self.scratch.dz_tile,
                            &mut self.scratch.gw1,
                            &mut self.scratch.gb1,
                            &mut self.scratch.gw2_t,
                            &mut self.scratch.gb2,
                            need_loss,
                        ),
                        32 => accum_tile_fixed::<32>(
                            m,
                            f,
                            k,
                            x_tile,
                            q_tile,
                            can_tile,
                            &self.w1,
                            &self.b1,
                            &self.w2_t,
                            &self.b2,
                            &mut self.scratch.hid_tile,
                            &mut self.scratch.dh_tile,
                            &mut self.scratch.dz_tile,
                            &mut self.scratch.gw1,
                            &mut self.scratch.gb1,
                            &mut self.scratch.gw2_t,
                            &mut self.scratch.gb2,
                            need_loss,
                        ),
                        _ => accum_tile_dyn(
                            m,
                            f,
                            h,
                            k,
                            x_tile,
                            q_tile,
                            can_tile,
                            &self.w1,
                            &self.b1,
                            &self.w2_t,
                            &self.b2,
                            &mut self.scratch.hid_tile,
                            &mut self.scratch.dh_tile,
                            &mut self.scratch.dz_tile,
                            &mut self.scratch.gw1,
                            &mut self.scratch.gb1,
                            &mut self.scratch.gw2_t,
                            &mut self.scratch.gb2,
                            need_loss,
                        ),
                    };
                    row0 += m;
                }
            } else {
                // Partial Fisher-Yates shuffle for this step's BATCH rows.
                for i in 0..BATCH {
                    let j = i + self.rng.below(n - i);
                    self.order.swap(i, j);
                }
                let mut bi = 0;
                while bi < BATCH {
                    let m = (BATCH - bi).min(TILE);
                    for t in 0..m {
                        let idx = self.order[bi + t];
                        self.scratch.x_tile[t * f..(t + 1) * f]
                            .copy_from_slice(&prep.x[idx * f..(idx + 1) * f]);
                        self.scratch.q_tile[t * k..(t + 1) * k]
                            .copy_from_slice(&prep.q[idx * k..(idx + 1) * k]);
                        self.scratch.can_tile[t * k..(t + 1) * k]
                            .copy_from_slice(&prep.can[idx * k..(idx + 1) * k]);
                    }
                    loss_sum += match h {
                        24 => accum_tile_fixed::<24>(
                            m,
                            f,
                            k,
                            &self.scratch.x_tile,
                            &self.scratch.q_tile,
                            &self.scratch.can_tile,
                            &self.w1,
                            &self.b1,
                            &self.w2_t,
                            &self.b2,
                            &mut self.scratch.hid_tile,
                            &mut self.scratch.dh_tile,
                            &mut self.scratch.dz_tile,
                            &mut self.scratch.gw1,
                            &mut self.scratch.gb1,
                            &mut self.scratch.gw2_t,
                            &mut self.scratch.gb2,
                            need_loss,
                        ),
                        32 => accum_tile_fixed::<32>(
                            m,
                            f,
                            k,
                            &self.scratch.x_tile,
                            &self.scratch.q_tile,
                            &self.scratch.can_tile,
                            &self.w1,
                            &self.b1,
                            &self.w2_t,
                            &self.b2,
                            &mut self.scratch.hid_tile,
                            &mut self.scratch.dh_tile,
                            &mut self.scratch.dz_tile,
                            &mut self.scratch.gw1,
                            &mut self.scratch.gb1,
                            &mut self.scratch.gw2_t,
                            &mut self.scratch.gb2,
                            need_loss,
                        ),
                        _ => accum_tile_dyn(
                            m,
                            f,
                            h,
                            k,
                            &self.scratch.x_tile,
                            &self.scratch.q_tile,
                            &self.scratch.can_tile,
                            &self.w1,
                            &self.b1,
                            &self.w2_t,
                            &self.b2,
                            &mut self.scratch.hid_tile,
                            &mut self.scratch.dh_tile,
                            &mut self.scratch.dz_tile,
                            &mut self.scratch.gw1,
                            &mut self.scratch.gb1,
                            &mut self.scratch.gw2_t,
                            &mut self.scratch.gb2,
                            need_loss,
                        ),
                    };
                    bi += m;
                }
            }

            if need_loss {
                self.tail_sum += loss_sum * inv_nb;
                self.tail_count += 1;
            }

            self.beta1_pow *= 0.9;
            self.beta2_pow *= 0.999;
            let inv_c1 = 1.0 / (1.0 - self.beta1_pow);
            let inv_c2 = 1.0 / (1.0 - self.beta2_pow);
            let rate = RATES.1 + 0.5 * (RATES.0 - RATES.1) * (1.0 + (step_pi * step as f32).cos());
            self.adam_w1.step_scaled(
                &mut self.w1,
                &mut self.scratch.gw1,
                inv_nb,
                rate,
                inv_c1,
                inv_c2,
                DECAY,
            );
            self.adam_b1.step_scaled(
                &mut self.b1,
                &mut self.scratch.gb1,
                inv_nb,
                rate,
                inv_c1,
                inv_c2,
                0.0,
            );
            self.adam_w2.step_scaled(
                &mut self.w2_t,
                &mut self.scratch.gw2_t,
                inv_nb,
                rate,
                inv_c1,
                inv_c2,
                DECAY,
            );
            self.adam_b2.step_scaled(
                &mut self.b2,
                &mut self.scratch.gb2,
                inv_nb,
                rate,
                inv_c1,
                inv_c2,
                0.0,
            );
        }
    }

    /// Exact KL(q || p) over pre-normalized `prep`, reusing `self.scratch` (zero heap allocation).
    fn kl_loss_prepared(&mut self, prep: &PreparedSamples<'_>) -> f64 {
        let (n, f, h, k) = (prep.n, self.f, self.h, self.k);
        if n == 0 {
            return 0.0;
        }
        let mut total = 0.0f64;
        let mut row0 = 0;
        while row0 < n {
            let m = (n - row0).min(TILE);
            let x_tile = &prep.x[row0 * f..(row0 + m) * f];
            forward_tile(
                m,
                f,
                h,
                k,
                x_tile,
                &self.w1,
                &self.b1,
                &self.w2_t,
                &self.b2,
                &mut self.scratch.hid_tile,
                &mut self.scratch.dz_tile,
            );
            for i in 0..m {
                let z = &self.scratch.dz_tile[i * k..(i + 1) * k];
                let q = &prep.q[(row0 + i) * k..(row0 + i + 1) * k];
                let can = &prep.can[(row0 + i) * k..(row0 + i + 1) * k];
                let mut top = f64::NEG_INFINITY;
                for c in 0..k {
                    if can[c] {
                        let v = z[c] as f64;
                        if v > top {
                            top = v;
                        }
                    }
                }
                let mut denom = 0.0f64;
                for c in 0..k {
                    if can[c] {
                        denom += (z[c] as f64 - top).exp();
                    }
                }
                let log_denom = denom.ln();
                let mut row = 0.0f64;
                for c in 0..k {
                    if can[c] {
                        let qc = q[c] as f64;
                        if qc > 0.0 {
                            let log_p = (z[c] as f64 - top) - log_denom;
                            row += qc * (qc.ln() - log_p);
                        }
                    }
                }
                total += row;
            }
            row0 += m;
        }
        total / n as f64
    }

    fn into_mlp(self, prep: &PreparedSamples<'_>) -> Mlp {
        Mlp {
            f: self.f,
            h: self.h,
            k: self.k,
            w1: self.w1,
            b1: self.b1,
            w2_t: self.w2_t,
            b2: self.b2,
            mu: prep.mu.clone(),
            sd: prep.sd.clone(),
            flat: prep.flat.clone(),
            loss: self.tail_sum / self.tail_count.max(1) as f32,
        }
    }
}

// Conservative deterministic restart pruning: always keeps the `min_keep` lowest-KL restarts, plus
// any additional restart within `PRUNE_MARGIN` of the `min_keep`-th restart's KL.
fn prune_restarts(
    states: Vec<(usize, TrainState)>,
    prep: &PreparedSamples<'_>,
    min_keep: usize,
) -> Vec<(usize, TrainState)> {
    let mut scored: Vec<(usize, TrainState, f64)> = states
        .into_par_iter()
        .map(|(idx, mut st)| {
            let kl = st.kl_loss_prepared(prep);
            (idx, st, kl)
        })
        .collect();
    scored.sort_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)));
    let keep = min_keep.min(scored.len());
    if keep == 0 || keep >= scored.len() {
        return scored.into_iter().map(|(i, s, _)| (i, s)).collect();
    }
    let cutoff = scored[keep - 1].2 * PRUNE_MARGIN + 1e-6;
    scored
        .into_iter()
        .enumerate()
        .filter(|(rank, (_, _, kl))| *rank < keep || *kl <= cutoff)
        .map(|(_, (i, s, _))| (i, s))
        .collect()
}

impl Mlp {
    /// A network trained on `s` from `seed` with `HIDDEN` hidden units: Adam, `STEPS` steps,
    /// every shape a step (`BATCH` at random past that).
    pub fn train(s: &Samples, seed: u64) -> Mlp {
        Self::train_hidden(s, seed, HIDDEN)
    }

    /// A network trained on `s` from `seed` with `h` hidden units.
    pub fn train_hidden(s: &Samples, seed: u64, h: usize) -> Mlp {
        let prep = PreparedSamples::new(s);
        let mut st = TrainState::new(&prep, seed, h);
        st.run_steps(&prep, 1, STEPS);
        st.into_mlp(&prep)
    }

    /// Evaluates logits for `x` (rows of `self.f`) into `out` (rows of `self.k`), reusing `x_tile`
    /// and `hid_tile` scratch buffers.
    fn logits_into(&self, x: &[f32], out: &mut [f32], x_tile: &mut [f32], hid_tile: &mut [f32]) {
        let (f, h, k) = (self.f, self.h, self.k);
        let n = x.len() / f;
        debug_assert_eq!(out.len(), n * k);
        let mut row0 = 0;
        while row0 < n {
            let m = (n - row0).min(TILE);
            for i in 0..m {
                let src = &x[(row0 + i) * f..(row0 + i + 1) * f];
                let dst = &mut x_tile[i * f..(i + 1) * f];
                for c in 0..f {
                    dst[c] = (src[c] - self.mu[c]) / self.sd[c];
                }
            }
            forward_tile(
                m,
                f,
                h,
                k,
                x_tile,
                &self.w1,
                &self.b1,
                &self.w2_t,
                &self.b2,
                hid_tile,
                &mut out[row0 * k..(row0 + m) * k],
            );
            row0 += m;
        }
    }

    /// Each shape's logits, a row of `k`: `x` holds rows of `f` inputs.
    pub fn logits(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / self.f;
        let mut out = vec![0.0f32; n * self.k];
        if n == 0 {
            return out;
        }
        let mut x_tile = vec![0.0f32; TILE * self.f];
        let mut hid_tile = vec![0.0f32; TILE * self.h];
        self.logits_into(x, &mut out, &mut x_tile, &mut hid_tile);
        out
    }

    /// The weights as the run-time network reads them, the inputs' scaling folded in: the first
    /// layer a row an input, its biases, the second a row a hidden unit, its biases, each row
    /// padded with zeros to `outs` logits.
    pub fn weights(&self, outs: usize) -> Vec<f32> {
        assert!(outs >= self.k);
        let (f, h, k) = (self.f, self.h, self.k);
        let mut out = Vec::with_capacity(f * h + h + h * outs + outs);
        let mut b1 = self.b1.clone();
        for r in 0..f {
            let w1_row = &self.w1[r * h..(r + 1) * h];
            for c in 0..h {
                let w = w1_row[c] / self.sd[r];
                out.push(w);
                b1[c] -= w * self.mu[r];
            }
        }
        out.extend_from_slice(&b1);
        for r in 0..h {
            for c in 0..outs {
                out.push(if c < k { self.w2_t[c * h + r] } else { 0.0 });
            }
        }
        for c in 0..outs {
            out.push(if c < k { self.b2[c] } else { 0.0 });
        }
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
    let prep = PreparedSamples::new(s);
    (0..COUNCIL as u64)
        .into_par_iter()
        .map(|i| {
            let mut st = TrainState::new(&prep, seed + i, h);
            st.run_steps(&prep, 1, STEPS);
            st.into_mlp(&prep)
        })
        .collect()
}

/// A council's vote, a row of `k` a shape: the mean of its members' log probabilities over the
/// algorithms that can run (0 for one that can't).
pub fn vote(members: &[Mlp], x: &[f32], can: &[bool]) -> Vec<f32> {
    let (f, h, k) = (members[0].f, members[0].h, members[0].k);
    let mut sum = vec![0.0f32; can.len()];
    if can.is_empty() {
        return sum;
    }
    let mut z = vec![0.0f32; can.len()];
    let mut x_tile = vec![0.0f32; TILE * f];
    let mut hid_tile = vec![0.0f32; TILE * h];
    for m in members {
        m.logits_into(x, &mut z, &mut x_tile, &mut hid_tile);
        for ((z, can), out) in z.chunks(k).zip(can.chunks(k)).zip(sum.chunks_mut(k)) {
            let (top, total) = masked_top_sum(z, can);
            let log_total = total.ln();
            for c in 0..k {
                if can[c] {
                    out[c] += (z[c] - top) - log_total;
                }
            }
        }
    }
    let inv_m = 1.0 / members.len() as f32;
    sum.iter_mut().for_each(|v| *v *= inv_m);
    sum
}

/// Computes both `split_by(members, x, can, near)` and `vote(members, x, can)` in a single pass
/// over `members` (evaluating each member's logits once instead of twice).
pub(crate) fn split_and_vote(
    members: &[Mlp],
    x: &[f32],
    can: &[bool],
    near: usize,
) -> (Vec<bool>, Vec<f32>) {
    let (f, h, k) = (members[0].f, members[0].h, members[0].k);
    let n = can.len() / k.max(1);
    let mut sum = vec![0.0f32; can.len()];
    if n == 0 {
        return (Vec::new(), sum);
    }
    let mut lo = vec![usize::MAX; n];
    let mut hi = vec![0usize; n];
    let mut z = vec![0.0f32; can.len()];
    let mut x_tile = vec![0.0f32; TILE * f];
    let mut hid_tile = vec![0.0f32; TILE * h];
    for m in members {
        m.logits_into(x, &mut z, &mut x_tile, &mut hid_tile);
        for (i, ((zr, cr), out)) in z
            .chunks_exact(k)
            .zip(can.chunks_exact(k))
            .zip(sum.chunks_exact_mut(k))
            .enumerate()
        {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_c = 0usize;
            for c in 0..k {
                if cr[c] && zr[c] > best_v {
                    best_v = zr[c];
                    best_c = c;
                }
            }
            if best_c < lo[i] {
                lo[i] = best_c;
            }
            if best_c > hi[i] {
                hi[i] = best_c;
            }
            let mut total = 0.0f32;
            for c in 0..k {
                if cr[c] {
                    total += (zr[c] - best_v).exp();
                }
            }
            let log_total = total.ln();
            for c in 0..k {
                if cr[c] {
                    out[c] += (zr[c] - best_v) - log_total;
                }
            }
        }
    }
    let inv_m = 1.0 / members.len() as f32;
    sum.iter_mut().for_each(|v| *v *= inv_m);
    let splits: Vec<bool> = (0..n).map(|i| hi[i] - lo[i] > near).collect();
    (splits, sum)
}

/// Whether a council's members pick differently, a shape each.
pub fn split(members: &[Mlp], x: &[f32], can: &[bool]) -> Vec<bool> {
    split_by(members, x, can, 0)
}

/// Whether a council's members' picks lie further apart than `near` ways, a shape each: for ways
/// in order of a size, where neighbours are near ties.
pub fn split_by(members: &[Mlp], x: &[f32], can: &[bool], near: usize) -> Vec<bool> {
    let (f, h, k) = (members[0].f, members[0].h, members[0].k);
    let n = can.len() / k.max(1);
    if n == 0 {
        return Vec::new();
    }
    let mut lo = vec![usize::MAX; n];
    let mut hi = vec![0usize; n];
    let mut z = vec![0.0f32; can.len()];
    let mut x_tile = vec![0.0f32; TILE * f];
    let mut hid_tile = vec![0.0f32; TILE * h];
    for m in members {
        m.logits_into(x, &mut z, &mut x_tile, &mut hid_tile);
        for (i, (zr, cr)) in z.chunks_exact(k).zip(can.chunks_exact(k)).enumerate() {
            let mut best_v = f32::NEG_INFINITY;
            let mut best_c = 0usize;
            for c in 0..k {
                if cr[c] && zr[c] > best_v {
                    best_v = zr[c];
                    best_c = c;
                }
            }
            if best_c < lo[i] {
                lo[i] = best_c;
            }
            if best_c > hi[i] {
                hi[i] = best_c;
            }
        }
    }
    (0..n).map(|i| hi[i] - lo[i] > near).collect()
}

/// One network trained toward a council's vote over the shapes `x`, timed or not.
pub fn copy(members: &[Mlp], x: &[f32], can: &[bool], seed: u64) -> Mlp {
    copy_hidden(members, x, can, seed, members[0].h)
}

/// One network of `h` hidden units trained toward a council's vote over `x`. Trains `COUNCIL`
/// student candidates in parallel from fixed seeds `seed..seed + COUNCIL` over the full `x` using
/// deterministic staged pruning of clearly dominated restarts and returns the candidate with
/// minimum `KL(vote || copy)`.
pub fn copy_hidden(members: &[Mlp], x: &[f32], can: &[bool], seed: u64, h: usize) -> Mlp {
    let (f, k) = (members[0].f, members[0].k);
    let n = can.len() / k.max(1);
    let v = vote(members, x, can);
    let mut s = Samples::with_capacity(f, k, n);
    for ((xr, vr), cr) in x
        .chunks_exact(f)
        .zip(v.chunks_exact(k))
        .zip(can.chunks_exact(k))
    {
        // The vote's probabilities: its log probabilities' softmax.
        let (top, total) = masked_top_sum(vr, cr);
        let inv_total = 1.0 / total;
        s.x.extend_from_slice(xr);
        for c in 0..k {
            s.q.push(if cr[c] {
                (vr[c] - top).exp() * inv_total
            } else {
                0.0
            });
        }
        s.can.extend_from_slice(cr);
    }
    let prep = PreparedSamples::new(&s);
    // Stage 1: train all COUNCIL restarts to PRUNE_STEP_1, prune clearly dominated ones.
    let stage1: Vec<(usize, TrainState)> = (0..COUNCIL)
        .into_par_iter()
        .map(|i| {
            let mut st = TrainState::new(&prep, seed + i as u64, h);
            st.run_steps(&prep, 1, PRUNE_STEP_1);
            (i, st)
        })
        .collect();
    let stage1 = prune_restarts(stage1, &prep, PRUNE_KEEP_1);

    // Stage 2: continue survivors to PRUNE_STEP_2, prune clearly dominated ones.
    let stage2: Vec<(usize, TrainState)> = stage1
        .into_par_iter()
        .map(|(i, mut st)| {
            st.run_steps(&prep, PRUNE_STEP_1 + 1, PRUNE_STEP_2);
            (i, st)
        })
        .collect();
    let stage2 = prune_restarts(stage2, &prep, PRUNE_KEEP_2);

    // Stage 3: finish full cosine schedule on finalists and pick exact minimum KL(vote || copy).
    stage2
        .into_par_iter()
        .map(|(i, mut st)| {
            st.run_steps(&prep, PRUNE_STEP_2 + 1, STEPS);
            let kl = st.kl_loss_prepared(&prep);
            (i, st, kl)
        })
        .collect::<Vec<_>>()
        .into_iter()
        .min_by(|a, b| a.2.total_cmp(&b.2).then_with(|| a.0.cmp(&b.0)))
        .expect("COUNCIL >= 1")
        .1
        .into_mlp(&prep)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fixed_tile_kernels_match_dyn() {
        fn check<const H: usize>(m: usize, f: usize, k: usize) {
            let mut rng = Rng::new(1234 + H as u64 + m as u64 + k as u64);
            let x: Vec<f32> = (0..m * f).map(|_| rng.normal()).collect();
            let mut q = vec![0.0f32; m * k];
            let mut can = vec![true; m * k];
            for i in 0..m {
                if k > 2 && i % 3 == 0 {
                    can[i * k] = false;
                }
                let mut s = 0.0f32;
                for c in 0..k {
                    if can[i * k + c] {
                        let v = rng.unit() as f32 + 0.1;
                        q[i * k + c] = v;
                        s += v;
                    }
                }
                for c in 0..k {
                    q[i * k + c] /= s;
                }
            }
            let w1: Vec<f32> = (0..f * H).map(|_| rng.normal() * 0.3).collect();
            let b1: Vec<f32> = (0..H).map(|_| rng.normal() * 0.1).collect();
            let w2_t: Vec<f32> = (0..k * H).map(|_| rng.normal() * 0.3).collect();
            let b2: Vec<f32> = (0..k).map(|_| rng.normal() * 0.1).collect();

            let (mut hid_f, mut dh_f, mut dz_f) =
                (vec![0.0; m * H], vec![0.0; m * H], vec![0.0; m * k]);
            let (mut gw1_f, mut gb1_f, mut gw2_f, mut gb2_f) = (
                vec![0.0; f * H],
                vec![0.0; H],
                vec![0.0; k * H],
                vec![0.0; k],
            );
            let loss_f = accum_tile_fixed::<H>(
                m, f, k, &x, &q, &can, &w1, &b1, &w2_t, &b2, &mut hid_f, &mut dh_f, &mut dz_f,
                &mut gw1_f, &mut gb1_f, &mut gw2_f, &mut gb2_f, true,
            );
            let (mut hid_d, mut dh_d, mut dz_d) =
                (vec![0.0; m * H], vec![0.0; m * H], vec![0.0; m * k]);
            let (mut gw1_d, mut gb1_d, mut gw2_d, mut gb2_d) = (
                vec![0.0; f * H],
                vec![0.0; H],
                vec![0.0; k * H],
                vec![0.0; k],
            );
            let loss_d = accum_tile_dyn(
                m, f, H, k, &x, &q, &can, &w1, &b1, &w2_t, &b2, &mut hid_d, &mut dh_d, &mut dz_d,
                &mut gw1_d, &mut gb1_d, &mut gw2_d, &mut gb2_d, true,
            );
            assert!(
                (loss_f - loss_d).abs() <= 1e-4,
                "H={H} loss {loss_f} vs {loss_d}"
            );
            for (name, a, b) in [
                ("gw1", &gw1_f, &gw1_d),
                ("gb1", &gb1_f, &gb1_d),
                ("gw2_t", &gw2_f, &gw2_d),
                ("gb2", &gb2_f, &gb2_d),
            ] {
                for (i, (&x, &y)) in a.iter().zip(b).enumerate() {
                    assert!(
                        (x - y).abs() <= 1e-4 * (1.0 + y.abs()),
                        "H={H} {name}[{i}]: {x} vs {y}"
                    );
                }
            }
            // Forward-only kernel parity against scalar reference.
            let mut z_f = vec![0.0; m * k];
            forward_tile_fixed::<H>(m, f, k, &x, &w1, &b1, &w2_t, &b2, &mut hid_f, &mut z_f);
            for i in 0..m {
                let mut hr = [0.0f32; H];
                hr.copy_from_slice(&b1);
                for r in 0..f {
                    for j in 0..H {
                        hr[j] += x[i * f + r] * w1[r * H + j];
                    }
                }
                for v in &mut hr {
                    *v = v.max(0.0);
                }
                for c in 0..k {
                    let mut z = b2[c];
                    for j in 0..H {
                        z += hr[j] * w2_t[c * H + j];
                    }
                    let got = z_f[i * k + c];
                    assert!(
                        (got - z).abs() <= 1e-4 * (1.0 + z.abs()),
                        "H={H} z[{i},{c}]: {got} vs {z}"
                    );
                }
            }
        }
        for (m, f, k) in [(1, 3, 2), (4, 8, 4), (19, 15, 5), (64, 23, 20)] {
            check::<24>(m, f, k);
            check::<32>(m, f, k);
        }
    }
}
