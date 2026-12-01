//! What a dispatch decision costs when a small neural network makes it (`scripts/nn_tuner`):
//! ReLU MLPs of several sizes, features included, beside `mul_dyn`'s own decision (its table,
//! then its fitted equations) over the same shapes. Exploratory: the weights are random, as a
//! decision's time does not depend on them.
//!
//! ```text
//! cargo run --release --example nn_infer
//! ```
//!
//! Two times a decision: `stream`, back to back on independent shapes (the processor overlaps
//! them), and `chain`, each shape waiting on the pick before (the latency a call pays before
//! its algorithm can start). A normal build: `dyn_dispatch` reads constants, as it ships.

use big_bits::utils::mul::dyn_dispatch;
use std::hint::black_box;
use std::time::Instant;

/// Piecewise-linear log2: the exponent and the mantissa's top bits, no libm
/// (`scripts/nn_tuner/nnlib.py`, `plog2`).
#[inline(always)]
fn plog2(x: usize) -> f32 {
    let lz = x.leading_zeros();
    let frac = (((x << lz) << 1) >> 41) as f32 * (1.0 / (1u64 << 23) as f32);
    (63 - lz) as f32 + frac
}

/// A dense layer, b + W x, of O outputs (a multiple of four): four outputs at a time, each
/// four summed over four accumulators, so the sums stay in registers and form no long chain.
/// NEON by hand: the compiler leaves the portable loop below scalar.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn layer<const I: usize, const O: usize>(w: &[[f32; O]; I], b: &[f32; O], x: &[f32; I]) -> [f32; O] {
    use core::arch::aarch64::{vaddq_f32, vdupq_n_f32, vfmaq_n_f32, vld1q_f32, vst1q_f32};
    assert!(O % 4 == 0);
    let mut out = [0f32; O];
    let mut c = 0;
    while c < O {
        // SAFETY: c + 4 <= O, the length of every row of w, of b and of out.
        unsafe {
            let mut a = [vld1q_f32(b.as_ptr().add(c)), vdupq_n_f32(0.0), vdupq_n_f32(0.0), vdupq_n_f32(0.0)];
            let mut i = 0;
            while i + 4 <= I {
                a[0] = vfmaq_n_f32(a[0], vld1q_f32(w[i].as_ptr().add(c)), x[i]);
                a[1] = vfmaq_n_f32(a[1], vld1q_f32(w[i + 1].as_ptr().add(c)), x[i + 1]);
                a[2] = vfmaq_n_f32(a[2], vld1q_f32(w[i + 2].as_ptr().add(c)), x[i + 2]);
                a[3] = vfmaq_n_f32(a[3], vld1q_f32(w[i + 3].as_ptr().add(c)), x[i + 3]);
                i += 4;
            }
            let mut k = 0;
            while i < I {
                a[k] = vfmaq_n_f32(a[k], vld1q_f32(w[i].as_ptr().add(c)), x[i]);
                i += 1;
                k += 1;
            }
            vst1q_f32(out.as_mut_ptr().add(c), vaddq_f32(vaddq_f32(a[0], a[1]), vaddq_f32(a[2], a[3])));
        }
        c += 4;
    }
    out
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn layer<const I: usize, const O: usize>(w: &[[f32; O]; I], b: &[f32; O], x: &[f32; I]) -> [f32; O] {
    let mut out = *b;
    for i in 0..I {
        for o in 0..O {
            out[o] += w[i][o] * x[i];
        }
    }
    out
}

#[inline(always)]
fn relu<const N: usize>(mut x: [f32; N]) -> [f32; N] {
    for v in &mut x {
        *v = v.max(0.0);
    }
    x
}

/// The index of the greatest of the first three logits an eligible algorithm has.
#[inline(always)]
fn argmax(z: &[f32; 4], can: [bool; 3]) -> usize {
    let mut best = (f32::NEG_INFINITY, 0);
    for k in 0..3 {
        if can[k] && z[k] > best.0 {
            best = (z[k], k);
        }
    }
    best.1
}

/// I inputs, one hidden layer of H, four logits (the fourth unused: a whole vector).
struct Net1<const I: usize, const H: usize> {
    w1: [[f32; H]; I],
    b1: [f32; H],
    w2: [[f32; 4]; H],
    b2: [f32; 4],
}

/// Two hidden layers.
struct Net2<const I: usize, const H1: usize, const H2: usize> {
    w1: [[f32; H1]; I],
    b1: [f32; H1],
    w2: [[f32; H2]; H1],
    b2: [f32; H2],
    w3: [[f32; 4]; H2],
    b3: [f32; 4],
}

struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn weight(&mut self) -> f32 {
        (self.next() >> 40) as f32 / (1u64 << 23) as f32 - 1.0
    }
    fn fill<const A: usize, const B: usize>(&mut self) -> [[f32; B]; A] {
        let mut w = [[0f32; B]; A];
        for row in &mut w {
            for v in row {
                *v = self.weight();
            }
        }
        w
    }
    fn vec<const A: usize>(&mut self) -> [f32; A] {
        self.fill::<1, A>()[0]
    }
}

impl<const I: usize, const H: usize> Net1<I, H> {
    fn random(r: &mut Rng) -> Box<Self> {
        Box::new(Net1 { w1: r.fill(), b1: r.vec(), w2: r.fill(), b2: r.vec() })
    }
    #[inline(always)]
    fn pick(&self, x: &[f32; I]) -> usize {
        let h = relu(layer(&self.w1, &self.b1, x));
        argmax(&layer(&self.w2, &self.b2, &h), [true; 3])
    }
}

impl<const I: usize, const H1: usize, const H2: usize> Net2<I, H1, H2> {
    fn random(r: &mut Rng) -> Box<Self> {
        Box::new(Net2 { w1: r.fill(), b1: r.vec(), w2: r.fill(), b2: r.vec(), w3: r.fill(), b3: r.vec() })
    }
    #[inline(always)]
    fn pick(&self, x: &[f32; I]) -> usize {
        let h1 = relu(layer(&self.w1, &self.b1, x));
        let h2 = relu(layer(&self.w2, &self.b2, &h1));
        argmax(&layer(&self.w3, &self.b3, &h2), [true; 3])
    }
}

/// A shape's features for a network of I inputs: the two sizes' logarithms (as `mul_features`),
/// then, for a wider input, the logarithms of other numbers made from them, as a dispatcher of
/// many inputs would take one of each.
#[inline(always)]
fn features<const I: usize>(l: usize, s: usize) -> [f32; I] {
    let mut x = [0f32; I];
    let (ls, ll) = (plog2(s), plog2(l));
    x[0] = ls;
    x[1] = ll - ls;
    for (i, v) in x.iter_mut().enumerate().skip(2) {
        *v = plog2(l + i * s);
    }
    x
}

/// (stream, chain) ns a decision of `pick` over `shapes`.
fn time(shapes: &[(usize, usize)], pick: impl Fn(usize, usize) -> usize) -> (f64, f64) {
    let n = shapes.len();
    let run = |chained: bool| -> f64 {
        let mut best = f64::INFINITY;
        for _ in 0..7 {
            let (mut sum, mut at) = (0usize, 0usize);
            let t = Instant::now();
            for _ in 0..40 {
                for i in 0..n {
                    let (l, s) = shapes[(i + at) & (n - 1)];
                    let p = pick(black_box(l), black_box(s));
                    sum += p;
                    if chained {
                        // Always zero, but only once the pick is known.
                        at = black_box(p) >> 8;
                    }
                }
            }
            black_box(sum);
            best = best.min(t.elapsed().as_nanos() as f64 / (40 * n) as f64);
        }
        best
    };
    (run(false), run(true))
}

fn shapes(r: &mut Rng, s: (f64, f64), ratio: f64) -> Vec<(usize, usize)> {
    let unit = |r: &mut Rng| (r.next() >> 11) as f64 / (1u64 << 53) as f64;
    (0..4096)
        .map(|_| {
            let sv = (s.0 * (s.1 / s.0).powf(unit(r))).round() as usize;
            ((sv as f64 * ratio.powf(unit(r))).round() as usize, sv)
        })
        .collect()
}

fn main() {
    let mut r = Rng(0x9e37_79b9_7f4a_7c15);
    let all = shapes(&mut r, (3.0, 12000.0), 32.0);
    let small = shapes(&mut r, (3.0, 40.0), 4.0);
    let large = shapes(&mut r, (300.0, 12000.0), 8.0);
    let line = |name: &str, params: usize, t: (f64, f64)| println!("{name:<28}{params:>8}{:>10.2}{:>10.2}", t.0, t.1);
    println!("{:<28}{:>8}{:>10}{:>10}", "decision", "weights", "stream ns", "chain ns");

    let cur = |l: usize, s: usize| dyn_dispatch(l, s) as usize;
    line("mul_dyn's, small (table)", 0, time(&small, cur));
    line("mul_dyn's, large (equations)", 0, time(&large, cur));
    line("mul_dyn's, all sizes", 0, time(&all, cur));
    line("features alone (2 inputs)", 0, time(&all, |l, s| features::<2>(l, s)[1].to_bits() as usize & 1));

    macro_rules! net1 {
        ($i:literal, $h:literal) => {{
            let net = black_box(Net1::<$i, $h>::random(&mut r));
            line(concat!(stringify!($i), "-", stringify!($h), "-3"), $i * $h + $h + $h * 3 + 3, time(&all, |l, s| net.pick(&features::<$i>(l, s))));
        }};
    }
    macro_rules! net2 {
        ($i:literal, $h1:literal, $h2:literal) => {{
            let net = black_box(Net2::<$i, $h1, $h2>::random(&mut r));
            let params = $i * $h1 + $h1 + $h1 * $h2 + $h2 + $h2 * 3 + 3;
            line(concat!(stringify!($i), "-", stringify!($h1), "-", stringify!($h2), "-3"), params, time(&all, |l, s| net.pick(&features::<$i>(l, s))));
        }};
    }
    net1!(2, 4);
    net1!(2, 8);
    net1!(2, 16);
    net1!(2, 32);
    net2!(2, 8, 8);
    net2!(2, 16, 16);
    net2!(2, 32, 32);
    net2!(2, 64, 64);
    net2!(3, 16, 16);
    net2!(3, 32, 32);
    net1!(13, 16);
    net1!(13, 32);
    net2!(13, 16, 16);
    net2!(13, 32, 32);
    net2!(13, 64, 64);
}
