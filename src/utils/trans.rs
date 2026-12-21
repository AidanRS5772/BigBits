use self::theta_plan::{ThetaPlan, ThetaPlans, MAX_VALUES};
use crate::tuning::k;
#[cfg(feature = "std")]
use crate::utils::consts::{ln2_dyn, pi_dyn};
use crate::utils::consts::{ln2_static_unguarded, pi_static, LN2_LIMBS};
#[cfg(feature = "std")]
use crate::utils::div::{div_dyn, div_rem_dyn};
use crate::utils::div::{div_prim, div_rem_static, div_static};
#[cfg(feature = "std")]
use crate::utils::mul::{
    batch_floored, batch_mul_dyn, batch_out_lens, hi_mul_dyn, hi_sqr_dyn, sqr_dyn, Coef, Form,
    HI_MUL_GUARD_LIMBS,
};
use crate::utils::mul::{
    hi_mul_buf, hi_mul_static, hi_sqr_buf, hi_sqr_static, mul_prim2, sqr_static,
};
#[cfg(feature = "std")]
use crate::utils::series::{ratio_to_fraction_dyn, series_eval_dyn};
use crate::utils::series::{
    ratio_to_fraction_static, series_eval_static, BBPSeries, Bbp, Engel, EngelSeries, Hyper,
    HyperSeries, Series,
};
#[cfg(feature = "std")]
use crate::utils::sqrt::sqrt_approx_dyn;
use crate::utils::sqrt::sqrt_approx_static;
use crate::utils::utils::{
    add_buf, add_prim, add_shl1_buf, avg_asm, bit_len, bits, buf_len, cmp_buf, fmath, inc_buf,
    shifted, shl_buf, shr_buf, split_sh, sub_buf, twos_comp,
};
use crate::utils::{init_copy, init_zero, CapacityError, StaticScratch, THETA_STATIC_SLOTS};
#[cfg(feature = "std")]
use crate::utils::{join2, pool_width, section, DynScratch};

// `$f` called with `$T`, a const generic, set to a usize knob's value `$v`: a const argument in a
// normal build (where accessors are `const fn`), and in a tune build a match over the knob's valid
// values, each arm binding `const $T`. The listed values must be the knob's whole valid range.
macro_rules! knob_generic {
    ($v:expr; [$($n:literal)*]; $T:ident => $e:expr) => {{
        #[cfg(not(feature = "tune"))]
        let r = {
            const $T: usize = $v;
            $e
        };
        #[cfg(feature = "tune")]
        let r = match $v {
            $($n => {
                const $T: usize = $n;
                $e
            })*
            v => unreachable!("knob value {v} outside its valid range"),
        };
        r
    }};
}
use core::cmp::Ordering;
use core::f64::consts::LOG2_E;
use core::fmt;
use core::mem::MaybeUninit;
#[cfg(feature = "std")]
use rayon::prelude::*;
#[cfg(feature = "std")]
use std::sync::{Mutex, PoisonError};

const GUARD_LIMBS: usize = 1;
const EXP_RED_GUARD_BITS: u8 = 58;
// floor(ln 2 * 2^64): `0xb172_17f7_d1cf_79ab_c9e3_b398...`.
pub(crate) const LN2_TOP_LIMB: u64 = 0xb172_17f7_d1cf_79ab;

// Outer stage orchestrator fn pointer types (`exp_reduced`, `ln_reduced_norm`, `ln_agm_core`).
type UnOp = fn(&[u64], &mut [u64]) -> u64;
type SqrtOp = fn(&mut [u64], &mut [u64]);
type Ratio = fn(&[u64], &[u64], i64, &mut [u64]);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpError {
    Overflow,
    Capacity(CapacityError),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LnError {
    Zero,
    Capacity(CapacityError),
}

macro_rules! capacity_error {
    ($t:ident, $v:ident, $msg:literal) => {
        impl From<CapacityError> for $t {
            fn from(e: CapacityError) -> Self {
                $t::Capacity(e)
            }
        }

        impl fmt::Display for $t {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                match self {
                    $t::$v => write!(f, $msg),
                    $t::Capacity(e) => e.fmt(f),
                }
            }
        }

        impl core::error::Error for $t {}
    };
}

capacity_error!(ExpError, Overflow, "e^X's exponent doesn't fit i64");
capacity_error!(LnError, Zero, "ln(0) is undefined");

fn capacity<const N: usize>(min_n: usize) -> Result<(), CapacityError> {
    (N >= min_n).then_some(()).ok_or(CapacityError { min_n })
}

pub struct Exp;

pub(crate) const LOG2_PI: f64 = 1.651_496_129_472_318_8;

// A lower bound on log2 m!, m >= 1: Stirling's, less half a bit, read with fmath's quick log2.
// That log2 is never over the true one but by rounding, so this is a bound whatever its 16
// bits are worth, and the half bit (0.72 under Stirling's own lower bound) holds the rounding
// to 10^13 terms. What the 16 bits cost is (m + 1/2) 1.6e-5 of a bit, under one to 60,000
// terms: now and then a term more than the fewest.
pub(crate) const fn exp_log2_fact(m: u64) -> u64 {
    let c = (LOG2_E - LOG2_PI - 1.0) * 0.5;
    let mf = m as f64;
    ((mf + 0.5) * fmath::log2(mf) - mf * LOG2_E - c) as u64
}

// exp_log2_fact under this many terms, made at compile time: a term count asks the bound at
// every step of its search (26 times an exp of 2 limbs, 70 one of 30), and a load is cheaper
// there than any logarithm (5% of an exp of 2 limbs). Past it an exp is long.
pub(crate) const EXP_LOG2_FACTS: usize = 1024;
static EXP_LOG2_FACT: [u16; EXP_LOG2_FACTS] = {
    let mut table = [0; EXP_LOG2_FACTS];
    let mut m = 1;
    while m < EXP_LOG2_FACTS {
        let bound = exp_log2_fact(m as u64);
        assert!(bound <= u16::MAX as u64);
        table[m] = bound as u16;
        m += 1;
    }
    table
};

impl EngelSeries for Exp {
    const START: u64 = 1;
    // e^y - 1 < 2^(1 - s) for y <= 2^-s; from n >= 2 the tail is at most y^(n - 1) / (n - 1)!.
    fn tail_bits(n: u64, s: i64) -> u64 {
        let s = s.max(0) as u64;
        match n.checked_sub(1) {
            None | Some(0) => s.saturating_sub(1),
            Some(m) => {
                let log2_fact = if m < EXP_LOG2_FACTS as u64 {
                    EXP_LOG2_FACT[m as usize] as u64
                } else {
                    exp_log2_fact(m)
                };
                m.saturating_mul(s).saturating_add(log2_fact)
            }
        }
    }
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n
    }
}
impl HyperSeries for Exp {
    const START: u64 = 1;
    fn tail_bits(n: u64, s: i64) -> u64 {
        <Exp as EngelSeries>::tail_bits(n, s)
    }
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n
    }
    fn r(_: u64) -> u64 {
        1
    }
}

// atanh(x) = x (1 + ATanh(x^2)), summed from n = 1.
pub struct ATanh;
impl BBPSeries for ATanh {
    const START: u64 = 1;
    // Tail y^n / ((2n + 1)(1 - y)) <= 2 y^n / (2n + 1) for y <= 2^-s <= 1/2.
    fn tail_bits(n: u64, s: i64) -> u64 {
        let s = s.max(0) as u64;
        n.saturating_mul(s)
            .saturating_add((2 * n.min(u64::MAX / 4) + 1).ilog2() as u64)
            .saturating_sub(1)
    }
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        2 * n + 1
    }
}
impl HyperSeries for ATanh {
    const START: u64 = 1;
    fn tail_bits(n: u64, s: i64) -> u64 {
        <ATanh as BBPSeries>::tail_bits(n, s)
    }
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        2 * n + 1
    }
    fn r(n: u64) -> u64 {
        2 * n + 1
    }
}

// floor(x 2^-lo) mod 2^64.
fn window(x: &[u64], lo: i64) -> u64 {
    let get = |i: i64| {
        usize::try_from(i)
            .ok()
            .and_then(|i| x.get(i))
            .map_or(0, |&l| l as u128)
    };
    let l = lo.div_euclid(64);
    ((get(l + 1) << 64 | get(l)) >> lo.rem_euclid(64)) as u64
}

// An entry's result below 2^-lo, with at most one more leading zero bit: z zero limbs, then v
// working limbs, one extra when that bit can cross a limb boundary.
struct Frame {
    z: usize,
    v: usize,
    w: usize,
    extra: usize,
}

impl Frame {
    fn new(lo: u64, o: usize) -> Self {
        let extra = ((lo + 1) % 64 == 0) as usize;
        let (z, v) = ((lo / 64) as usize, o + GUARD_LIMBS + extra);
        Frame {
            z,
            v,
            w: z + v,
            extra,
        }
    }

    // out <- acc's top limbs, all ones after a rounding carry. Returns the zero limbs above.
    fn out(&self, acc: &[u64], carry: bool, out: &mut [u64]) -> u64 {
        if carry {
            out.fill(u64::MAX);
            return self.z as u64;
        }
        let d = (self.extra == 1 && acc[self.v - 1] == 0) as usize;
        out.copy_from_slice(&acc[self.v - d - out.len()..self.v - d]);
        (self.z + d) as u64
    }
}

// From bit s, a chunk spans [s, ~2s), at least min bits the first time, and stops at end.
fn chunk_width(s: u64, end: u64, min: &mut u64) -> u64 {
    (s & !1)
        .max(2)
        .max(core::mem::take(min))
        .min(end.saturating_sub(s))
}

fn exp_chunks(mut s: u64, end: u64, mut min: u64) -> impl Iterator<Item = (u64, u64)> {
    core::iter::from_fn(move || {
        let width = chunk_width(s, end, &mut min);
        (width != 0).then(|| {
            s += width;
            (s - width, width)
        })
    })
}

// For x 2^-64(m + x.len()) at o limbs: x's last bit e, its top bit's offset s, the frame, and
// where its chunks end.
fn exp_frame(x: &[u64], m: u64, o: usize) -> (u64, u64, Frame, u64) {
    assert!(x.last().is_some_and(|&l| l != 0));
    let e = 64 * (m + x.len() as u64);
    let s = 64 * m + x[x.len() - 1].leading_zeros() as u64;
    let f = Frame::new(s.saturating_sub(1), o);
    let end = (e - x[0].trailing_zeros() as u64).min(64 * f.w as u64);
    (e, s, f, end)
}

// Whether a dynamic entry sums n chunks of v limbs side by side on the pool.
#[cfg(feature = "std")]
fn chunks_par(n: usize, v: usize, work: usize) -> bool {
    n >= 2 && n.saturating_mul(v) >= work && pool_width() > 1
}

fn chunk_bits_finish<'r>(
    out: &'r mut [u64],
    s: u64,
    width: u64,
    sh: u8,
    n: usize,
) -> Option<(&'r [u64], u64)> {
    shr_buf(out, sh);
    out[n - 1] &= u64::MAX >> (64 * n as u64 - width);
    let skip = out[..n].iter().position(|&l| l != 0)?;
    let tz = out[skip].trailing_zeros();
    let r = &mut out[skip..n];
    shr_buf(r, tz as u8);
    let r = &r[..buf_len(r)];
    Some((r, s + width - 64 * skip as u64 - tz as u64))
}

// x's chunk [s, s + width) into out as an odd r with its bit offset k, or None when it's 0.
fn chunk_bits<'r>(
    x: &[u64],
    e: u64,
    s: u64,
    width: u64,
    out: &'r mut [MaybeUninit<u64>],
) -> Option<(&'r [u64], u64)> {
    let (l, sh) = split_sh(e - s - width);
    let n = width.div_ceil(64) as usize;
    let c = (n + 1).min(x.len() - l);
    let out = init_copy(&mut out[..c], &x[l..l + c]);
    chunk_bits_finish(out, s, width, sh, n)
}

#[cfg(feature = "std")]
fn chunk_bits_init<'r>(
    x: &[u64],
    e: u64,
    s: u64,
    width: u64,
    out: &'r mut [u64],
) -> Option<(&'r [u64], u64)> {
    let (l, sh) = split_sh(e - s - width);
    let n = width.div_ceil(64) as usize;
    let c = (n + 1).min(x.len() - l);
    let out = &mut out[..c];
    out.copy_from_slice(&x[l..l + c]);
    chunk_bits_finish(out, s, width, sh, n)
}

// Inner-loop arithmetic and series backend (`Dyn` under `std`, `Static<N>` in `core`).
// Outer stage orchestrators (`exp_reduced`, `ln_reduced_norm`, `ln_agm_core`) stay on `fn`
// pointers / `#[inline(never)]` boundaries so sequential `StaticScratch` frames never merge.
trait TransBackend {
    fn eval<C: Series>(ctx: &C, out: &mut [u64]);

    // ctx's series in a w-limb frame, below its zero limbs. Returns its limbs.
    fn frame<C: Series>(ctx: &C, w: usize, out: &mut [u64]) -> usize {
        let l = w - ctx.zeros();
        Self::eval(ctx, &mut out[..l]);
        l
    }

    fn hi_mul(a: &[u64], b: &[u64], out: &mut [u64]) -> u64;
    fn sqr(a: &[u64], out: &mut [u64]) -> u64;
    fn hi_sqr(a: &[u64], out: &mut [u64]) -> u64;
    fn div(n: &[u64], d: &[u64], q: &mut [u64]) -> u64;
    fn sqrt(x: &mut [u64], root: &mut [u64]);
    fn ratio(p: &[u64], q: &[u64], shift: i64, out: &mut [u64]);

    fn pair_shr(a: &[u64], b: [&[u64]; 2], sh: [u64; 2], [o0, o1]: [&mut [u64]; 2]) -> [usize; 2] {
        [
            mul_shr::<Self>(a, b[0], sh[0], o0),
            mul_shr::<Self>(a, b[1], sh[1], o1),
        ]
    }
}

#[cfg(feature = "std")]
struct Dyn;

#[cfg(feature = "std")]
impl TransBackend for Dyn {
    fn eval<C: Series>(ctx: &C, out: &mut [u64]) {
        series_eval_dyn(ctx, out);
    }
    fn hi_mul(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
        hi_mul_dyn(a, b, out)
    }
    fn sqr(a: &[u64], out: &mut [u64]) -> u64 {
        sqr_dyn(a, out)
    }
    fn hi_sqr(a: &[u64], out: &mut [u64]) -> u64 {
        hi_sqr_dyn(a, out)
    }
    fn div(n: &[u64], d: &[u64], q: &mut [u64]) -> u64 {
        div_dyn(n, d, q)
    }
    fn sqrt(x: &mut [u64], root: &mut [u64]) {
        sqrt_approx_dyn(x, root);
    }
    fn ratio(p: &[u64], q: &[u64], shift: i64, out: &mut [u64]) {
        ratio_to_fraction_dyn(p, q, shift, out);
    }
    fn pair_shr(a: &[u64], b: [&[u64]; 2], sh: [u64; 2], out: [&mut [u64]; 2]) -> [usize; 2] {
        pair_shr_dyn(a, b, sh, out)
    }
}

struct Static<const N: usize>;

impl<const N: usize> TransBackend for Static<N> {
    #[inline(never)]
    fn eval<C: Series>(ctx: &C, out: &mut [u64]) {
        series_eval_static::<N, C>(ctx, out)
            .expect("the static entries' bounds leave every series room");
    }
    #[inline(never)]
    fn hi_mul(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
        hi_mul_static::<N>(a, b, out)
    }
    #[inline(never)]
    fn sqr(a: &[u64], out: &mut [u64]) -> u64 {
        sqr_static::<N>(a, out)
    }
    #[inline(never)]
    fn hi_sqr(a: &[u64], out: &mut [u64]) -> u64 {
        hi_sqr_static::<N>(a, out)
    }
    #[inline(never)]
    fn div(n: &[u64], d: &[u64], q: &mut [u64]) -> u64 {
        div_static::<N>(n, d, q)
    }
    #[inline(never)]
    fn sqrt(x: &mut [u64], root: &mut [u64]) {
        sqrt_approx_static::<N>(x, root);
    }
    #[inline(never)]
    fn ratio(p: &[u64], q: &[u64], shift: i64, out: &mut [u64]) {
        ratio_to_fraction_static::<N>(p, q, shift, out);
    }
}

const EXP_CHUNK: &str = "a chunk's bits lie below 2^-1";

// e^(r 2^-k) - 1 for an odd r, r 2^-k < 1/2, in a w-limb frame: Engel when r = 1, else Hyper.
fn exp_series<B: TransBackend>(r: &[u64], k: u64, w: usize, out: &mut [u64]) -> usize {
    match r {
        [1] => B::frame(&Engel::<Exp>::new(k), w, out),
        _ => B::frame(&Hyper::<Exp>::new(r, k).expect(EXP_CHUNK), w, out),
    }
}

#[cfg(feature = "std")]
fn exp_zeros(r: &[u64], k: u64) -> usize {
    match r {
        [1] => Engel::<Exp>::new(k).zeros(),
        _ => Hyper::<Exp>::new(r, k).expect(EXP_CHUNK).zeros(),
    }
}

#[cfg(feature = "std")]
fn for_each_slot_par<'a, T: Sync>(
    items: &[T],
    slots: Vec<&'a mut [u64]>,
    f: impl Fn(&T, &mut [u64]) + Sync + Send,
) -> Vec<&'a mut [u64]> {
    debug_assert_eq!(items.len(), slots.len());
    items
        .par_iter()
        .zip(slots.into_par_iter())
        .map(|(t, s)| {
            section(|| {
                f(t, s);
                s
            })
        })
        .collect()
}

// a <- (1 + a)(1 + b) - 1, b below z zero limbs of a's frame.
fn exp_combine<B: TransBackend>(a: &mut [u64], b: &[u64], z: usize, c: &mut [u64]) {
    let o = b.len().saturating_sub(z);
    let carry = o != 0 && {
        c[o] = B::hi_mul(a, b, &mut c[..o]);
        add_buf(a, &c[1..=o])
    };
    if add_buf(a, b) | carry {
        // Only rounding can reach 2^-64z.
        a.fill(u64::MAX);
    }
}

#[cfg(feature = "std")]
fn exp_dyn_entry_core(
    x: &[u64],
    m: u64,
    out: &mut [u64],
    ser_min: u64,
    par_min: u64,
    par_work: usize,
    threads: impl FnOnce() -> usize,
) -> u64 {
    let (e, s, f, end) = exp_frame(x, m, out.len());
    let (z, v, w) = (f.z, f.v, f.w);
    let slot = |width: u64| width.div_ceil(64) as usize + 1;
    let count_chunks = |min: u64| {
        let (mut count, mut rs_len, mut r_max) = (0usize, 0usize, 0usize);
        for (_, wd) in exp_chunks(s + 1, end, min) {
            let sl = slot(wd);
            count += 1;
            rs_len += sl;
            r_max = r_max.max(sl);
        }
        (count, rs_len, r_max)
    };
    // Calm-pool gate: exp_chunks emits < 64 chunks for any u64 bit offset, so `v * 64 < par_work`
    // can never parallelize and must not query `pool_width()` / wake rayon.
    let want_par = v.saturating_mul(64) >= par_work && threads() > 1;
    let mut min = if want_par { par_min.max(1) } else { ser_min };
    let (mut count, mut rs_len, mut r_max) = count_chunks(min);
    let run_par = want_par && count >= 2 && count.saturating_mul(v) >= par_work;
    if want_par && !run_par && ser_min != min {
        min = ser_min;
        (count, rs_len, r_max) = count_chunks(min);
    }
    let chunks = || exp_chunks(s + 1, end, min);
    if count == 0 {
        let mut scratch = DynScratch::acquire_for(v);
        let a = scratch.get_init(v);
        let top = exp_series::<Dyn>(&[1], s + 1, w, a);
        a[top..].fill(0);
        return f.out(a, false, out);
    }
    if run_par {
        let mut scratch = DynScratch::acquire_for(v + (v + 1) + rs_len);
        let [a, c, mut rs] = scratch.get_splits_init([v, v + 1, rs_len]);
        const INLINE_PARTS: usize = 64;
        let mut inline_parts: [(&[u64], u64); INLINE_PARTS] = [(&[], 0); INLINE_PARTS];
        let mut n_parts = 0usize;
        let mut spilled: Vec<(&[u64], u64)> = Vec::new();
        for (cs, width) in chunks() {
            let (r, rest) = core::mem::take(&mut rs).split_at_mut(slot(width));
            rs = rest;
            if let Some(p) = chunk_bits_init(x, e, cs, width, r) {
                if !spilled.is_empty() {
                    spilled.push(p);
                } else if n_parts < INLINE_PARTS {
                    inline_parts[n_parts] = p;
                    n_parts += 1;
                } else {
                    spilled.reserve(INLINE_PARTS + 8);
                    spilled.extend_from_slice(&inline_parts);
                    spilled.push(p);
                }
            }
        }
        let parts: &[(&[u64], u64)] = if spilled.is_empty() {
            &inline_parts[..n_parts]
        } else {
            &spilled
        };
        if parts.is_empty() {
            let top = exp_series::<Dyn>(&[1], s + 1, w, a);
            a[top..].fill(0);
            return f.out(a, false, out);
        }
        if parts.len() >= 2 && parts.len().saturating_mul(v) >= par_work {
            let bs_total: usize = parts.iter().map(|&(r, k)| w - exp_zeros(r, k)).sum();
            let mut results = DynScratch::acquire_for(bs_total);
            let bs = results.get_split_vec_init(parts.iter().map(|&(r, k)| w - exp_zeros(r, k)));
            // The top bit's series beside the chunks'.
            let (top, bs) = join2(
                true,
                || exp_series::<Dyn>(&[1], s + 1, w, a),
                || {
                    for_each_slot_par(parts, bs, |&(r, k), b| {
                        exp_series::<Dyn>(r, k, w, b);
                    })
                },
            );
            a[top..].fill(0);
            for b in &bs {
                exp_combine::<Dyn>(a, b, z, c);
            }
            return f.out(a, false, out);
        }
        // Sparse input dropped below `par_work`: reuse `a`, `c`, and `parts` with one `b` buffer.
        let mut b_sc = DynScratch::acquire_for(v);
        let b = b_sc.get_init(v);
        let top = exp_series::<Dyn>(&[1], s + 1, w, a);
        a[top..].fill(0);
        for &(r, k) in parts {
            let bl = exp_series::<Dyn>(r, k, w, b);
            exp_combine::<Dyn>(a, &b[..bl], z, c);
        }
        return f.out(a, false, out);
    }
    // Serial path: zero Vec allocations and one reusable chunk buffer.
    let mut scratch = DynScratch::acquire_for(3 * v + 1 + r_max);
    let [a, b, c, r_raw] = scratch.get_splits_init([v, v, v + 1, r_max]);
    let top = exp_series::<Dyn>(&[1], s + 1, w, a);
    a[top..].fill(0);
    for (cs, width) in chunks() {
        if let Some((r, k)) = chunk_bits_init(x, e, cs, width, &mut r_raw[..slot(width)]) {
            let bl = exp_series::<Dyn>(r, k, w, b);
            exp_combine::<Dyn>(a, &b[..bl], z, c);
        }
    }
    f.out(a, false, out)
}

#[cfg(feature = "std")]
pub fn exp_dyn_entry(x: &[u64], m: u64, out: &mut [u64]) -> u64 {
    exp_dyn_entry_core(
        x,
        m,
        out,
        k::exp::dyn_chunk_min_bits(),
        k::exp::dyn_chunk_par_min_bits(),
        k::exp::dyn_chunk_par_work(),
        pool_width,
    )
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn exp_dyn_entry_knobs_for_test(
    x: &[u64],
    m: u64,
    out: &mut [u64],
    ser_min: u64,
    par_min: u64,
    par_work: usize,
    threads: impl FnOnce() -> usize,
) -> u64 {
    exp_dyn_entry_core(x, m, out, ser_min, par_min, par_work, threads)
}

// Fraction limbs for j squares: each at most doubles the error below it and adds about a unit,
// so j + 4 bits past o keep the total under a quarter of o's last limb.
fn exp_sqr(o: usize, j: u64) -> usize {
    o + (j > 0) as usize * (j + 4).div_ceil(64) as usize
}

// Maximum output limbs for the node-free small-`o` Taylor fast path (`exp.small_taylor_max`
// schema max) and maximum working frame limbs (`fs + 1 <= 16 + 5 + 1 = 22` for `sqr_bits <= 256`).
const EXP_TAYLOR_MAX_O: usize = 16;
const EXP_TAYLOR_MAX_W: usize = 24;

// Node-free fixed-point Taylor evaluation of `e^y - 1 = sum_{k=1..} y^k / k!` for
// `y = y_limbs * B^-s_y < 2^-4` (`y` trimmed, nonzero), writing `fs` fraction limbs into
// `out[..fs]` with one full guard limb (`w = fs + 1 <= EXP_TAYLOR_MAX_W`). Pure `core`, fixed
// stack arrays only, zero `DynScratch`/`StaticScratch`/`series_eval`.
fn exp_taylor_small(y: &[u64], s_y: usize, fs: usize, out: &mut [u64]) {
    let w = fs + 1;
    let yl = y.len();
    debug_assert!(w <= EXP_TAYLOR_MAX_W && s_y <= w && yl > 0 && yl <= s_y);
    let mut sum = [0u64; EXP_TAYLOR_MAX_W];
    let mut buf_a = [0u64; EXP_TAYLOR_MAX_W];
    let mut buf_b = [0u64; EXP_TAYLOR_MAX_W];
    let shift = w - s_y;
    sum[shift..shift + yl].copy_from_slice(y);
    buf_a[shift..shift + yl].copy_from_slice(y);
    let (mut term, mut next) = (&mut buf_a[..w], &mut buf_b[..w]);
    let mut tl = shift + yl;
    let mut k = 2u64;
    loop {
        let out_len = (tl + yl).saturating_sub(s_y);
        if out_len == 0 {
            break;
        }
        if out_len == 1 {
            // Limb `s_y = tl + yl - 1` of `term * y` with carry from column `s_y - 1`.
            let mut lo_hi: u128 = 0;
            if tl >= 2 {
                lo_hi += (term[tl - 2] as u128 * y[yl - 1] as u128) >> 64;
            }
            if yl >= 2 {
                lo_hi += (term[tl - 1] as u128 * y[yl - 2] as u128) >> 64;
            }
            next[0] = ((term[tl - 1] as u128 * y[yl - 1] as u128 + lo_hi) >> 64) as u64;
        } else if k == 2 && shift == 0 {
            next[out_len - 1] = hi_sqr_buf(y, &mut next[..out_len - 1]);
        } else {
            next[out_len - 1] = hi_mul_buf(&term[..tl], y, &mut next[..out_len - 1]);
        }
        let nl = buf_len(&next[..out_len]);
        if nl == 0 {
            break;
        }
        if nl == 1 {
            next[0] /= k;
        } else if k.is_power_of_two() {
            shr_buf(&mut next[..nl], k.trailing_zeros() as u8);
        } else {
            div_prim(&mut next[..nl], k);
        }
        tl = buf_len(&next[..nl]);
        if tl == 0 {
            break;
        }
        if add_buf(&mut sum[..w], &next[..tl]) {
            sum[..w].fill(u64::MAX);
            break;
        }
        core::mem::swap(&mut term, &mut next);
        k += 1;
    }
    out[..fs].copy_from_slice(&sum[1..=fs]);
}

// X = n ln 2 + r by one division, then e^r = (1 + u)^(2^j) with u = e^(r 2^-j) - 1 from the
// entry (or `exp_taylor_small` when `o <= small_taylor_max` and `r 2^-j < 2^-4`). xr holds o + 3
// limbs, l2 and t at least o + 2 and o + 1. The squares run only when l2 also holds fs + 1 and t
// fs + 3, and the entry would sum r's chunks in turn: `par` says whether it would go side by side
// for r, under rz zero limbs, at o limbs (never, for a static entry).
#[allow(clippy::too_many_arguments)]
fn exp_reduced(
    x: &[u64],
    m: i64,
    out: &mut [u64],
    [xr, l2, t]: [&mut [u64]; 3],
    sqr_bits: u64,
    small_taylor_max: usize,
    ln2: fn(&mut [u64]),
    div_rem: fn(&mut [u64], &[u64], &mut [u64]) -> u64,
    exp_entry: fn(&[u64], u64, &mut [u64]) -> u64,
    par: fn(&[u64], u64, usize) -> bool,
    hi_sqr: UnOp,
) -> Result<u64, ExpError> {
    let (len, o) = (buf_len(x), out.len());
    if len == 0 {
        out.fill(0);
        if let Some(top) = out.last_mut() {
            *top = 1;
        }
        return Ok(0);
    }
    let me = m as i128 - (x.len() - len) as i128;
    if me > 1 || (me == 1 && x[len - 1] > 22) {
        return Err(ExpError::Overflow);
    }
    let (f, g) = (o + 1, EXP_RED_GUARD_BITS);
    let lo = (f as i128 + me + 1 - len as i128).max(-(len as i128));
    let (k, b) = if me < -1 || (me == -1 && x[len - 1] < LN2_TOP_LIMB) {
        // 0 < X < ln 2: n = 0, r = X exactly (no ln2 fetch, 58-bit shifts, or div_rem).
        shifted(x, 64 * lo as i64, &mut xr[..f]);
        xr[f] = 0;
        (0, 0)
    } else if me == -1 && x[len - 1] > LN2_TOP_LIMB {
        // ln 2 < X < 1 < 2 ln 2: n = 1 (k = 0, b = 1), r = X - ln 2 by one subtraction.
        shifted(x, 64 * lo as i64, &mut xr[..f]);
        xr[f] = 0;
        let ln2b = &mut l2[..f];
        ln2(ln2b);
        let borrow = sub_buf(&mut xr[..f], ln2b);
        debug_assert!(!borrow, "X > ln 2");
        (0, 1)
    } else {
        // floor(X B^f) 2^g over floor(ln 2 B^(o + 2) 2^(g - 64)): guard bits, not a guard limb,
        // cover n < 2^69 times ln 2's truncation.
        shifted(x, 64 * lo as i64, xr);
        let carry = shl_buf(xr, g);
        debug_assert_eq!(carry, 0, "X < 2^69");
        let ln2b = &mut l2[..o + 2];
        ln2(ln2b);
        shr_buf(ln2b, 64 - g);
        let mut q = [0; 3];
        let xl = buf_len(xr);
        div_rem(&mut xr[..xl], ln2b, &mut q);
        if q[2] != 0 || q[1] >= 32 {
            // n >= 2^69, so n / 64 > i64::MAX
            return Err(ExpError::Overflow);
        }
        shr_buf(&mut xr[..=f], g);
        ((q[1] << 58) | (q[0] >> 6), q[0] & 63)
    };

    let rl = buf_len(&xr[..f]);
    t[..=o].fill(0);
    if rl != 0 {
        let rz = f - rl;
        let lead = 64 * rz as u64 + xr[rl - 1].leading_zeros() as u64;
        let mut j = sqr_bits.saturating_sub(lead);
        let mut fs = exp_sqr(o, j);
        let taylor_cap = small_taylor_max.min(EXP_TAYLOR_MAX_O);
        let use_taylor = |j: u64, fs: usize| {
            o > 0 && o <= taylor_cap && lead + j >= 4 && fs + 1 <= EXP_TAYLOR_MAX_W
        };
        if j > 0
            && (fs + 1 > l2.len()
                || fs + 3 > t.len()
                || (!use_taylor(j, fs) && par(&xr[..rl], rz as u64, o)))
        {
            (j, fs) = (0, o);
        }
        // r 2^-j exactly: r moves up 64 - jb bits into xr[f], under jl more zero limbs.
        let (jl, jb) = split_sh(j);
        let top = f + (jb != 0) as usize;
        let c = shl_buf(&mut xr[..top], (64 - jb) % 64);
        debug_assert_eq!(c, 0);
        let xl = buf_len(&xr[..top]);
        let z = ((lead + j).saturating_sub(1) / 64) as usize;
        if let Some(p) = fs.checked_sub(z).filter(|&p| p != 0) {
            if use_taylor(j, fs) {
                exp_taylor_small(&xr[..xl], top + jl, fs, &mut t[..fs]);
            } else {
                let off = exp_entry(&xr[..xl], (top - xl + jl) as u64, &mut t[..p]) as usize - z;
                debug_assert!(off <= 1);
                t.copy_within(off..p, 0);
                t[p - off..fs].fill(0);
            }
            let (u, c) = (&mut t[..fs], &mut l2[..fs + 1]);
            for _ in 0..j {
                // u <- 2u + u^2, u^2's limbs from fs up in c[1..=sl]. Only rounding carries
                // the last square past 1.
                let ul = buf_len(u);
                let sl = (2 * ul).saturating_sub(fs);
                let carry = if sl != 0 {
                    c[sl] = hi_sqr(&u[..ul], &mut c[..sl]);
                    add_shl1_buf(u, &c[1..=sl])
                } else {
                    shl_buf(u, 1)
                };
                if carry != 0 {
                    u.fill(u64::MAX);
                }
            }
            t.copy_within(fs - o..fs, 0);
        }
    }
    let t = &mut t[..=o];
    t[o] = 1;
    let carry = shl_buf(t, b as u8);
    debug_assert_eq!(carry, 0, "2^b e^r < 2^64");
    out.copy_from_slice(&t[1..]);
    Ok(k)
}

// e^X for X = 2^(64m) x, where x is a fixed-point number whose top limb is its integer part: the
// top limb is worth 2^(64m) and x[0] is worth 2^(64(m + 1 - x.len())). So m = 0 is X in
// [0, 2^64), and m = -1 a full-precision X in [0, 1); m = -(x.len()) puts X a limb below an
// out of x's length, where e^X is 1 to every limb.
#[cfg(feature = "std")]
pub fn exp_dyn(x: &[u64], m: i64, out: &mut [u64]) -> Result<u64, ExpError> {
    exp_dyn_at(x, m, out, k::exp::dyn_sqr_bits())
}

#[cfg(feature = "std")]
fn exp_dyn_core(
    x: &[u64],
    m: i64,
    out: &mut [u64],
    sqr_bits: u64,
    small_taylor_max: usize,
) -> Result<u64, ExpError> {
    let o = out.len();
    let fs = exp_sqr(o, sqr_bits);
    let sizes = [o + 3, (o + 2).max(fs + 1), (o + 1).max(fs + 3)];
    if o > 0 && o <= small_taylor_max.min(EXP_TAYLOR_MAX_O) && fs + 1 <= EXP_TAYLOR_MAX_W {
        let mut xr = [0u64; EXP_TAYLOR_MAX_O + 3];
        let mut l2 = [0u64; EXP_TAYLOR_MAX_W];
        let mut t = [0u64; EXP_TAYLOR_MAX_W + 2];
        let bufs = [&mut xr[..sizes[0]], &mut l2[..sizes[1]], &mut t[..sizes[2]]];
        return exp_reduced(
            x,
            m,
            out,
            bufs,
            sqr_bits,
            small_taylor_max,
            ln2_dyn,
            div_rem_dyn,
            exp_dyn_entry,
            exp_dyn_par,
            hi_sqr_dyn,
        );
    }
    let mut scratch = DynScratch::acquire_for(sizes.into_iter().sum());
    let bufs = scratch.get_splits_init(sizes);
    exp_reduced(
        x,
        m,
        out,
        bufs,
        sqr_bits,
        small_taylor_max,
        ln2_dyn,
        div_rem_dyn,
        exp_dyn_entry,
        exp_dyn_par,
        hi_sqr_dyn,
    )
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn exp_dyn_at(x: &[u64], m: i64, out: &mut [u64], sqr_bits: u64) -> Result<u64, ExpError> {
    exp_dyn_core(x, m, out, sqr_bits, k::exp::small_taylor_max())
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn exp_dyn_taylor_for_test(
    x: &[u64],
    m: i64,
    out: &mut [u64],
    sqr_bits: u64,
    small_taylor_max: usize,
) -> Result<u64, ExpError> {
    exp_dyn_core(x, m, out, sqr_bits, small_taylor_max)
}

// Whether exp_dyn_entry sums the chunks of r, under rz zero limbs, side by side at o limbs.
#[cfg(feature = "std")]
fn exp_dyn_par(r: &[u64], rz: u64, o: usize) -> bool {
    let (_, s, f, end) = exp_frame(r, rz, o);
    let par_work = k::exp::dyn_chunk_par_work();
    if f.v.saturating_mul(64) < par_work || pool_width() <= 1 {
        return false;
    }
    let chunks = exp_chunks(s + 1, end, k::exp::dyn_chunk_par_min_bits().max(1)).count();
    chunks >= 2 && chunks.saturating_mul(f.v) >= par_work
}

#[inline(never)]
fn exp_chunk_static<const N: usize>(
    x: &[u64],
    e: u64,
    s: u64,
    width: u64,
    w: usize,
    b: &mut [u64],
) -> Option<usize> {
    let mut r = StaticScratch::<N>::new();
    let need = (width.div_ceil(64) as usize + 1).min(N);
    let (r, k) = chunk_bits(x, e, s, width, r.get_uninit(need))?;
    Some(exp_series::<Static<N>>(r, k, w, b))
}

// Each series needs a guard limb past out, and static finalize 2 more.
pub fn exp_static_entry<const N: usize>(
    x: &[u64],
    m: u64,
    out: &mut [u64],
) -> Result<u64, CapacityError> {
    capacity::<N>(out.len() + 3)?;
    let (e, s, f, end) = exp_frame(x, m, out.len());
    let (z, v, w) = (f.z, f.v, f.w);
    let mut scratch = StaticScratch::<N, 3>::new();
    let [a, b, c] = scratch.get_splits_uninit([v, v, v + 1]).map(init_zero);
    // The top bit's series, then each chunk's in turn.
    let top = exp_series::<Static<N>>(&[1], s + 1, w, a);
    a[top..].fill(0);
    for (s, width) in exp_chunks(s + 1, end, k::exp::static_chunk_min_bits()) {
        if let Some(bl) = exp_chunk_static::<N>(x, e, s, width, w, b) {
            exp_combine::<Static<N>>(a, &b[..bl], z, c);
        }
    }
    Ok(f.out(a, false, out))
}

pub fn exp_static<const N: usize>(x: &[u64], m: i64, out: &mut [u64]) -> Result<u64, ExpError> {
    exp_static_at::<N>(x, m, out, k::exp::static_sqr_bits())
}

fn exp_static_core<const N: usize>(
    x: &[u64],
    m: i64,
    out: &mut [u64],
    sqr_bits: u64,
    small_taylor_max: usize,
) -> Result<u64, ExpError> {
    let o = out.len();
    capacity::<N>(o + 3 + (o + 2 > LN2_LIMBS) as usize)?;
    let fs = exp_sqr(o, sqr_bits);
    let mut scratch = StaticScratch::<N, 3>::new();
    let bufs = scratch
        .get_splits_uninit([
            o + 3,
            (o + 2).max(fs + 1).min(N),
            (o + 1).max(fs + 3).min(N),
        ])
        .map(init_zero);
    exp_reduced(
        x,
        m,
        out,
        bufs,
        sqr_bits,
        small_taylor_max,
        |l2| ln2_static_unguarded::<N>(l2).expect("exp_static checks N"),
        div_rem_static::<N>,
        |x, m, t| exp_static_entry::<N>(x, m, t).expect("exp_static checks N"),
        |_, _, _| false,
        hi_sqr_static::<N>,
    )
}

#[doc(hidden)]
pub fn exp_static_at<const N: usize>(
    x: &[u64],
    m: i64,
    out: &mut [u64],
    sqr_bits: u64,
) -> Result<u64, ExpError> {
    exp_static_core::<N>(x, m, out, sqr_bits, k::exp::small_taylor_max())
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn exp_static_taylor_for_test<const N: usize>(
    x: &[u64],
    m: i64,
    out: &mut [u64],
    sqr_bits: u64,
    small_taylor_max: usize,
) -> Result<u64, ExpError> {
    exp_static_core::<N>(x, m, out, sqr_bits, small_taylor_max)
}

// out <- floor(b 2^-sh) < B^out.len(), exact slice shift for a == [1]. Returns its length.
fn shr_slice(b: &[u64], sh: u64, out: &mut [u64]) -> usize {
    let (sl, sb) = split_sh(sh);
    if sl >= b.len() {
        out.fill(0);
        return 0;
    }
    let rem = b.len() - sl;
    let take = rem.min(out.len());
    out[..take].copy_from_slice(&b[sl..sl + take]);
    out[take..].fill(0);
    shr_buf(&mut out[..take], sb);
    if rem > take && sb != 0 && take > 0 {
        debug_assert_eq!(b[sl + take].checked_shr(sb as u32).unwrap_or(0), 0);
        out[take - 1] |= b[sl + take] << (64 - sb);
    }
    buf_len(&out[..take])
}

// out <- floor(a b 2^-sh) < B^out.len(), never rounded up. Returns its length.
fn mul_shr<B: TransBackend + ?Sized>(a: &[u64], b: &[u64], sh: u64, out: &mut [u64]) -> usize {
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return 0;
    }
    if a == [1] {
        return shr_slice(b, sh, out);
    }
    if b == [1] {
        return shr_slice(a, sh, out);
    }
    shr_prod(a.len() + b.len(), sh, out, |w| B::hi_mul(a, b, w))
}

// a b_0 and a b_1 as one batch reads them: two products with a in common.
#[cfg(feature = "std")]
pub(crate) const PAIR: [Form<3>; 2] = [
    Form::zero().with::<0, 1>(Coef::ONE),
    Form::zero().with::<0, 2>(Coef::ONE),
];

// shr_prod reading a precomputed batch product window `w` (low limbs below top, then top).
#[cfg(feature = "std")]
fn shr_window(full: usize, sh: u64, w: &[u64], out: &mut [u64]) -> usize {
    shr_prod(full, sh, out, |low| {
        low.copy_from_slice(&w[..low.len()]);
        w[low.len()]
    })
}

// mul_shr of a by each of two b, for the dynamic chain. Past the batch dispatcher's floor the
// two are one batch on one transform of a, each output a window: the product's limbs from its
// shift's whole limbs up, which is all mul_shr reads of it, and like hi_mul's never above the
// product's own. Under the floor, or when a is thin (schoolbook band for the kept window),
// mul_shr twice: the dispatcher's entry and transforms would cost more than the products.
#[cfg(feature = "std")]
pub(crate) fn pair_shr_dyn(
    a: &[u64],
    b: [&[u64]; 2],
    sh: [u64; 2],
    [o0, o1]: [&mut [u64]; 2],
) -> [usize; 2] {
    if a == [1] {
        return [shr_slice(b[0], sh[0], o0), shr_slice(b[1], sh[1], o1)];
    }
    let full = b.map(|b| a.len() + b.len());
    // What is left of each product above its shift's limbs: none of one, and it is zero.
    let kept: [usize; 2] = core::array::from_fn(|i| full[i].saturating_sub(split_sh(sh[i]).0));
    let eff_longest = kept[0].max(kept[1]);
    let none = a.is_empty() || b[0].is_empty() || b[1].is_empty() || kept.contains(&0);
    let thin = k::mul::kara().pick(a.len().min(eff_longest), a.len().max(eff_longest)) == 0;
    if none || thin || batch_floored(eff_longest, 2, 5) {
        return [
            mul_shr::<Dyn>(a, b[0], sh[0], o0),
            mul_shr::<Dyn>(a, b[1], sh[1], o1),
        ];
    }
    let mut guard = DynScratch::acquire_for(kept[0] + kept[1]);
    let [w0, w1] = guard.get_splits_init(kept);
    batch_mul_dyn([a, b[0], b[1]], &PAIR, [&mut *w0, &mut *w1]);
    [
        shr_window(full[0], sh[0], w0, o0),
        shr_window(full[1], sh[1], w1, o1),
    ]
}

// mul_shr(a, a, ..) through a high square.
fn sqr_shr<B: TransBackend + ?Sized>(a: &[u64], sh: u64, out: &mut [u64]) -> usize {
    shr_prod(2 * a.len(), sh, out, |w| B::hi_sqr(a, w))
}

// mul_shr for a product of full limbs whose window below its top limb hi writes, as hi_mul does.
fn shr_prod(full: usize, sh: u64, out: &mut [u64], hi: impl FnOnce(&mut [u64]) -> u64) -> usize {
    let (sl, sb) = split_sh(sh);
    let o = out.len();
    if full <= sl {
        out.fill(0);
        return 0;
    }
    // The product's limbs from sl up; one past out holds only bits the shift moves down.
    let r = full - sl;
    debug_assert!(r <= o + 1, "a b 2^-sh must fit out");
    let top = hi(&mut out[..r - 1]);
    if r <= o {
        out[r - 1] = top;
        out[r..].fill(0);
        shr_buf(&mut out[..r], sb);
    } else {
        debug_assert_eq!(top.checked_shr(sb as u32).unwrap_or(0), 0);
        shr_buf(out, sb);
        if sb != 0 {
            out[o - 1] |= top << (64 - sb);
        }
    }
    buf_len(&out[..r.min(o)])
}

// δ = |u - 1| as fraction limbs below f.len(): f's bits under u's leading one (moved up sh) for
// u >= 1, or !f + 1 for u < 1, whose carry stops at f's lowest nonzero limb l0.
struct Delta<'a> {
    f: &'a [u64],
    sh: u32,
    l0: Option<usize>,
}

impl<'a> Delta<'a> {
    fn new(f: &'a [u64], sh: u32, below: bool) -> Self {
        let l0 = below.then(|| f.iter().position(|&l| l != 0).unwrap_or(f.len()));
        Delta { f, sh, l0 }
    }

    // Limb i < f.len(). Below l0, f's limbs (and so their negation) are 0.
    fn limb(&self, i: i64) -> u64 {
        let l = window(self.f, 64 * i - self.sh as i64);
        match self.l0 {
            Some(l0) if i > l0 as i64 => !l,
            Some(_) => l.wrapping_neg(),
            None => l,
        }
    }

    // δ's top nonzero limb and leading zero bits, or None when δ = 0.
    fn top(&self) -> Option<(usize, u64)> {
        let len = self.f.len();
        (0..len).rev().find_map(|i| {
            let l = self.limb(i as i64);
            (l != 0).then(|| (i, 64 * (len - 1 - i) as u64 + l.leading_zeros() as u64))
        })
    }

    // Contiguous extraction of `win[k] = self.limb(base + k)` for `0 <= k < win.len()`,
    // bit-identical to calling `self.limb` per limb.
    fn extract_win(&self, base: i64, win: &mut [u64]) {
        let wlen = win.len();
        if wlen == 0 {
            return;
        }
        let eff_base = base - (self.sh / 64) as i64;
        let rem_sh = (self.sh % 64) as u8;
        let dst_start = if eff_base < 0 {
            ((-eff_base) as u128).min(wlen as u128) as usize
        } else {
            0
        };
        let src_start = if eff_base > 0 {
            (eff_base as u128).min(self.f.len() as u128) as usize
        } else {
            0
        };
        let copy_len = (wlen - dst_start).min(self.f.len() - src_start);
        win[..dst_start].fill(0);
        if copy_len > 0 {
            win[dst_start..dst_start + copy_len]
                .copy_from_slice(&self.f[src_start..src_start + copy_len]);
        }
        win[dst_start + copy_len..].fill(0);
        if rem_sh != 0 {
            shl_buf(win, rem_sh);
            if let Some(&prev) = usize::try_from(eff_base - 1)
                .ok()
                .and_then(|idx| self.f.get(idx))
            {
                win[0] |= prev >> (64 - rem_sh);
            }
        }
        if let Some(l0) = self.l0 {
            debug_assert_eq!(self.sh, 0);
            if base > l0 as i64 {
                for v in win.iter_mut() {
                    *v = !*v;
                }
            } else {
                let rel = (l0 as i64 - base) as usize;
                if rel < wlen {
                    win[rel] = win[rel].wrapping_neg();
                    for v in &mut win[rel + 1..] {
                        *v = !*v;
                    }
                }
            }
        }
    }
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn delta_extract_win_compare_for_test(
    f: &[u64],
    sh: u32,
    below: bool,
    base: i64,
    wlen: usize,
) -> (Vec<u64>, Vec<u64>) {
    let d = Delta::new(f, sh, below);
    let mut got = vec![0xDEAD_BEEF_CAFE_BABEu64; wlen];
    d.extract_win(base, &mut got);
    let want: Vec<u64> = (0..wlen).map(|i| d.limb(base + i as i64)).collect();
    (got, want)
}

// X = 2^(64m) x, x a fixed-point number whose top limb is its integer part: x trimmed, e = ⌊log2 X⌋, and δ = |u - 1| for u = X 2^-e,
// or u = X for X in [1/2, 1) (below), where -ln 2 + ln 2X would cancel.
struct LnNorm<'a> {
    x: &'a [u64],
    e: i128,
    below: bool,
    sh: u32,
}

impl<'a> LnNorm<'a> {
    // None for X = 0.
    fn new(x: &'a [u64], m: i64) -> Option<Self> {
        let len = buf_len(x);
        if len == 0 {
            return None;
        }
        let me = m as i128 - (x.len() - len) as i128;
        let x = &x[..len];
        let lz = x[len - 1].leading_zeros();
        let e = 64 * me + 63 - lz as i128;
        let below = e == -1;
        let sh = if below { 0 } else { lz + 1 };
        Some(LnNorm { x, e, below, sh })
    }

    // δ's top nonzero limb and leading zero bits, or None when δ = 0 (X = 2^e).
    fn top(&self) -> Option<(usize, u64)> {
        Delta::new(self.x, self.sh, self.below).top()
    }

    // δ's leading zero bits, or None when δ = 0 (X = 2^e).
    fn lead(&self) -> Option<u64> {
        self.top().map(|(_, lead)| lead)
    }

    // e ln 2 and ln u cancel only for X in [1/2, 2).
    fn cancels(&self) -> bool {
        self.e == 0 || self.below
    }
}

// |ln(1 ± δ)| < 2^-lo for δ = x 2^-64(m + x.len()), as ln(1 + δ) is in (δ / 2, δ) and
// -ln(1 - δ) in (δ, 2δ). Chunks end where atanh's cubic term is below the frame.
// Returns `(frame, sd, end)` where `sd` is δ's leading zero bits.
fn ln_frame(x: &[u64], m: u64, neg: bool, o: usize) -> (Frame, u64, u64) {
    assert!(x.last().is_some_and(|&l| l != 0));
    let sd = 64 * m + x[x.len() - 1].leading_zeros() as u64;
    let lo = if neg { sd.saturating_sub(1) } else { sd };
    let f = Frame::new(lo, o);
    let end = (64 * f.w as u64).div_ceil(3) + 2;
    (f, sd, end)
}

// n = δ / 4 at 2^-64w and d = (2 ± δ) / 4 at 2^-64v, d rounded up, so n / d <= δ / (2 ± δ).
fn ln_init(x: &[u64], m: u64, neg: bool, w: usize, nb: &mut [u64], db: &mut [u64], t: &mut [u64]) {
    let v = db.len();
    let e = (64 * (m + x.len() as u64) + 2) as i64;
    shifted(x, 64 * w as i64 - e, nb);
    shifted(x, 64 * v as i64 - e, t);
    db.fill(0);
    db[v - 1] = 1 << 63;
    let c = if neg {
        sub_buf(db, t)
    } else {
        add_buf(db, t) | inc_buf(db)
    };
    debug_assert!(!c);
}

// A <= z 2^k for z = n / d in [2^-s, 2^(1 - s)), k = s + wd - 1: floor(z 2^k) less about a
// unit, from n's top limbs over d's rounded up, and never below z's top bit. Returns A, in qn.
fn chunk_quotient<'q, B: TransBackend>(
    (n, d): (&[u64], &[u64]),
    zb: u64,
    (k, wd): (u64, u64),
    qn: &'q mut [u64],
    [qd, qq]: [&mut [u64]; 2],
) -> &'q mut [u64] {
    if wd == 1 {
        qn[0] = 1;
        return &mut qn[..1];
    }
    if wd <= 64 {
        let (bn, bd) = (bits(n), bits(d));
        // e = k + bn - bd - zb in {wd - 1, wd}, so 1 <= e <= 64.
        let e = (k as i64 + bn as i64 - bd as i64 - zb as i64) as u32;
        debug_assert!((1..=64).contains(&e));
        // Top 128 bits of n (truncated down): u * 2^(bn - 128) <= n.
        let u = ((window(n, bn as i64 - 64) as u128) << 64) | (window(n, bn as i64 - 128) as u128);
        // Top 128 bits of d, rounded up when bd > 128: d <= v * 2^(bd - 128).
        let d_raw =
            ((window(d, bd as i64 - 64) as u128) << 64) | (window(d, bd as i64 - 128) as u128);
        let (v, v_overflow) = if bd > 128 {
            d_raw.overflowing_add(1)
        } else {
            (d_raw, false)
        };
        let q = if v_overflow {
            // v = 2^128, so floor(u * 2^e / 2^128) = u >> (128 - e).
            (u >> (128 - e)) as u64
        } else {
            let (d1, d0) = ((v >> 64) as u64, v as u64);
            debug_assert!(d1 >= (1u64 << 63));
            // u * 2^e = num_hi * 2^64 + n0.
            let num_hi = u >> (64 - e);
            let n0 = if e == 64 { 0 } else { (u as u64) << e };
            let (mut q, mut r) = if (num_hi >> 64) as u64 >= d1 {
                debug_assert_eq!((num_hi >> 64) as u64, d1);
                (u64::MAX, (num_hi as u64) as u128 + d1 as u128)
            } else {
                ((num_hi / d1 as u128) as u64, num_hi % d1 as u128)
            };
            // Exact 3-by-2 Knuth adjustment (at most 2 steps since d1 >= 2^63).
            while (r >> 64) == 0 && (q as u128) * (d0 as u128) > ((r << 64) | n0 as u128) {
                q -= 1;
                r += d1 as u128;
            }
            q
        };
        qn[0] = q.max(1u64 << (wd - 1));
        return &mut qn[..1];
    }
    let cap = qn.len();
    let aw = wd.div_ceil(64) as usize;
    let ql = aw + 1;
    let t = (ql + 1).min(cap.saturating_sub(ql + 1)).max(1);
    let (cn, cd) = (n.len().saturating_sub(t), d.len().saturating_sub(t));
    let mut dl = d.len() - cd;
    qd[..dl].copy_from_slice(&d[cd..]);
    if cd > 0 && inc_buf(&mut qd[..dl]) {
        qd[dl] = 1;
        dl += 1;
    }
    // q = floor(n' 2^c / d') <= z 2^kq; shift directly to kq = k when it fits cap.
    let mut kq = k;
    let mut c = kq as i64 - zb as i64 + 64 * (cn as i64 - cd as i64);
    let nt = &n[cn..];
    let limbs = ((bits(nt) as i64 + c).max(0) as u64).div_ceil(64) as usize;
    if limbs > cap {
        let cut = 64 * (limbs - cap) as u64;
        (c, kq) = (c - cut as i64, kq - cut);
    }
    let nq = &mut qn[..limbs.min(cap)];
    shifted(nt, c, nq);
    let nl = buf_len(nq);
    if nl >= dl {
        let q = &mut qq[..nl - dl + 1];
        B::div(&qn[..nl], &qd[..dl], q);
        if kq == k {
            let take = q.len().min(aw);
            debug_assert!(q[take..].iter().all(|&l| l == 0));
            qn[..take].copy_from_slice(&q[..take]);
            qn[take..aw].fill(0);
        } else {
            shifted(q, k as i64 - kq as i64, &mut qn[..aw]);
        }
    } else {
        qn[..aw].fill(0);
    }
    let a = &mut qn[..aw];
    if bits(&a[..buf_len(a)]) < wd {
        a.fill(0);
        a[((wd - 1) / 64) as usize] = 1 << ((wd - 1) % 64);
    }
    a
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn chunk_quotient_dyn_for_test(
    n: &[u64],
    d: &[u64],
    zb: u64,
    k: u64,
    wd: u64,
    cap: usize,
) -> Vec<u64> {
    let mut qn = vec![0u64; cap];
    let mut qd = vec![0u64; cap + 2];
    let mut qq = vec![0u64; cap + 2];
    let a = chunk_quotient::<Dyn>((n, d), zb, (k, wd), &mut qn, [&mut qd, &mut qq]);
    a.to_vec()
}

// Chunks a = A 2^-k <= z (A odd) off z = n / d (n 2^-64w in nb, d 2^-64v in db), each passed to
// chunk with 2a in the w-limb frame, until z's top bit passes end and the first's.
// atanh(z) = atanh(a) + atanh((n - a d) / (d - a n)), so only a chunk's bits take a (short)
// division, and a step is two products by the chunk (`B::pair_shr`). qd and qq hold v + 1 limbs.
// Returns the remainder's top bit, or u64::MAX once n is 0.
fn ln_chain<B: TransBackend>(
    (nb, db): (&mut [u64], &mut [u64]),
    z: usize,
    end: u64,
    mut min: u64,
    [qn, qd, qq]: [&mut [u64]; 3],
    mut chunk: impl FnMut(&[u64], u64, &[u64]),
) -> u64 {
    let (zb, v) = (64 * z as u64, db.len());
    let w = z + v;
    let mut s0 = None;
    loop {
        let (l1, l2) = {
            let (n, d) = (&nb[..buf_len(nb)], &db[..buf_len(db)]);
            if n.is_empty() {
                return u64::MAX;
            }
            // z in [2^-s, 2^(1 - s)), from whether n's bits from its top one down reach d's.
            let (bn, bd) = (bits(n), bits(d));
            let ge = (1..=n.len().max(d.len()) as i64 + 1)
                .map(|j| (window(n, bn as i64 - 64 * j), window(d, bd as i64 - 64 * j)))
                .find(|(a, b)| a != b)
                .map_or(true, |(a, b)| a > b);
            let s = bd + zb + !ge as u64 - bn;
            let wd = match s0 {
                None => {
                    s0 = Some(s);
                    1
                }
                Some(t) if s >= end.max(t + 1) => return s,
                Some(_) => chunk_width(s, end, &mut min).max(1),
            };
            let mut k = s + wd - 1;
            let ab = chunk_quotient::<B>((n, d), zb, (k, wd), qn, [qd, qq]);
            let tl = ab.iter().position(|&l| l != 0).unwrap();
            let tb = ab[tl].trailing_zeros() as u8;
            shr_buf(&mut ab[tl..], tb);
            let a = &ab[tl..tl + buf_len(&ab[tl..])];
            k -= 64 * tl as u64 + tb as u64;
            // A is in qn, so qq and qd are free.
            let (t1, t2) = (&mut qq[..v + 1], &mut qd[..v + 1]);
            shifted(a, 64 * w as i64 + 1 - k as i64, t1);
            chunk(a, k, &t1[..buf_len(t1)]);
            // a d in n's units and a n in d's, both from the old n and d: two products by one
            // chunk.
            let [l1, l2] = B::pair_shr(a, [d, n], [k - zb, k + zb], [t1, t2]);
            (l1, l2)
        };
        let (bn, bd) = (sub_buf(nb, &qq[..l1]), sub_buf(db, &qd[..l2]));
        debug_assert!(!bn && !bd, "a <= n / d keeps n and d positive");
    }
}

// Where chunk a = A 2^-k's 2 a ATanh(a^2) lands in the w-limb frame, as (wi, zeros, sh): the
// series at wi limbs below at least `zeros` zero limbs, then A times it shifted down sh >= bits(A),
// so its last-limb error costs under a unit. None when it's below the frame.
type LnChunk = (usize, usize, u64);

fn ln_chunk(a: &[u64], k: u64, w: usize) -> Option<LnChunk> {
    let lead = k - bits(a);
    let wi = w - ((lead - 1) / 64) as usize;
    let zeros = ((2 * lead + 1) / 64) as usize;
    (zeros < wi).then(|| (wi, zeros, 64 * wi as u64 + k - 1 - 64 * w as u64))
}

// 2 a ATanh(a^2) into t (v + 1 limbs): BBP when A = 1, else Hyper in A^2. Returns its length.
fn ln_chunk_sum<B: TransBackend>(
    a: &[u64],
    k: u64,
    (wi, _, sh): LnChunk,
    [sq, s, t]: [&mut [u64]; 3],
) -> usize {
    let la = a.len();
    sq[2 * la - 1] = B::sqr(a, &mut sq[..2 * la - 1]);
    let a2 = &sq[..buf_len(&sq[..2 * la])];
    let sl = if a2 == [1] {
        B::frame(&Bbp::<ATanh>::new(2 * k), wi, s)
    } else {
        let ctx = Hyper::<ATanh>::new(a2, 2 * k).expect("a chunk is below 1/2");
        B::frame(&ctx, wi, s)
    };
    mul_shr::<B>(a, &s[..buf_len(&s[..sl])], sh, t)
}

// The tail 2 n / d < 2^-(sl - 2) into out (0 once n is 0, sl = u64::MAX), skipping its top
// (sl - 2) / 64 >= z limbs of the frame but keeping 2, as static finalize expects. Returns its
// length.
fn ln_tail<B: TransBackend>(
    n: &[u64],
    d: &[u64],
    sl: u64,
    (w, v): (usize, usize),
    out: &mut [u64],
) -> usize {
    let tl = match w.saturating_sub(((sl - 2) / 64) as usize) {
        0 => return 0,
        l => l.max(2).min(w),
    };
    let (n, d) = (&n[..buf_len(n)], &d[..buf_len(d)]);
    B::ratio(n, d, 64 * (tl as i64 - v as i64) - 1, &mut out[..tl]);
    buf_len(&out[..tl])
}

// Airtight upper bound on the chunks `ln_chain` emits when `z = δ / (2 ± δ) < 1/2`
// (`!neg`, or `δ < 2/3` when `neg`):
// - `s_0 >= max(2, sd + 1 - neg)`: step 0 (`wd = 1`) leaves `s_1 >= s_0`.
// - Each subsequent step with `wd >= 2` advances `s` by at least `wd - 1` (since
//   `z - a < (1 + 2^-62) * 2^-(s + wd - 1)` and `1 - a z > 3/4` give `z' < 2^(1 - (s + wd - 1))`).
// - A final `wd == 1` step (`end - s == 1`) repeats at most once before `s >= end`.
// Falls back to `usize::MAX` if `neg && δ >= 2/3` (out-of-contract direct calls with `|ln(1-δ)| > 1`).
#[cfg(feature = "std")]
pub(crate) fn ln_max_chunks(x: &[u64], sd: u64, neg: bool, end: u64, mut min: u64) -> usize {
    if neg && sd == 0 && x[x.len() - 1] >= (u64::MAX / 3) * 2 {
        return usize::MAX;
    }
    let mut s = if neg { sd } else { sd.saturating_add(1) }.max(2);
    let mut count = 2usize;
    while s < end {
        let wd = chunk_width(s, end, &mut min);
        if wd <= 1 {
            count = count.saturating_add(2);
            break;
        }
        count = count.saturating_add(1);
        s = s.saturating_add(wd - 1);
    }
    count
}

#[cfg(feature = "std")]
pub fn ln_dyn_entry(x: &[u64], m: u64, neg: bool, out: &mut [u64]) -> u64 {
    let (f, sd, end) = ln_frame(x, m, neg, out.len());
    let (z, v, w) = (f.z, f.v, f.w);
    let cq = 2 * ((end + 64).div_ceil(64) as usize + 1) + 3;
    let (min, par_work, mut carry) = (
        k::ln::dyn_chunk_min_bits(),
        k::ln::dyn_chunk_par_work(),
        false,
    );
    // Airtight upper bound on chunks: when it cannot reach `par_work`, skip `Vec` allocations
    // and evaluate chunks sequentially in-place into one reusable buffer inside the same scratch.
    let max_chunks = ln_max_chunks(x, sd, neg, end, min);
    let may_par = max_chunks >= 2 && max_chunks.saturating_mul(v) >= par_work;
    let b_inline = if may_par { 0 } else { v + 1 };
    let sizes = [v, v, v, cq, cq.max(v + 1), cq.max(v + 1), b_inline];
    let mut scratch = DynScratch::acquire_for(sizes.into_iter().sum());
    let [nb, db, acc, qn, qd, qq, b_buf] = scratch.get_splits_init(sizes);
    acc.fill(0);
    ln_init(x, m, neg, w, nb, db, &mut qq[..v]);

    let eval_chunk = |a: &[u64], k: u64, c: LnChunk, b: &mut [u64]| -> usize {
        let [l_sq, l_s] = [2 * a.len(), c.0 - c.1];
        let mut sc = DynScratch::acquire_for(l_sq + l_s);
        let [sq, s] = sc.get_splits_init([l_sq, l_s]);
        ln_chunk_sum::<Dyn>(a, k, c, [sq, s, b])
    };

    let bufs = [qn, qd, &mut *qq];
    let sl = if !may_par {
        ln_chain::<Dyn>((nb, db), z, end, min, bufs, |a, k, a2| {
            carry |= add_buf(acc, a2);
            if let Some(c) = ln_chunk(a, k, w) {
                let bl = eval_chunk(a, k, c, b_buf);
                carry |= add_buf(acc, &b_buf[..bl]);
            }
        })
    } else {
        let (mut pool, mut chunks) = (Vec::new(), Vec::new());
        let sl = ln_chain::<Dyn>((nb, db), z, end, min, bufs, |a, k, a2| {
            carry |= add_buf(acc, a2);
            if let Some(c) = ln_chunk(a, k, w) {
                chunks.push((pool.len(), a.len(), k, c));
                pool.extend_from_slice(a);
            }
        });
        debug_assert!(
            chunks.len() <= max_chunks,
            "ln_max_chunks ({max_chunks}) undercounted actual chunks ({})",
            chunks.len()
        );
        if chunks_par(chunks.len(), v, par_work) {
            let slot_len = |c: LnChunk| (w - c.1).min(v) + 1;
            let bs_total: usize = chunks.iter().map(|&(_, _, _, c)| slot_len(c)).sum();
            let mut results = DynScratch::acquire_for(bs_total);
            let bs = results.get_split_vec_init(chunks.iter().map(|&(_, _, _, c)| slot_len(c)));
            let (nb, db) = (&*nb, &*db);
            // The tail reuses qq, which the chain is done with.
            let (bs, tl) = join2(
                true,
                || {
                    for_each_slot_par(&chunks, bs, |&(i, l, k, c), b| {
                        eval_chunk(&pool[i..i + l], k, c, b);
                    })
                },
                || ln_tail::<Dyn>(nb, db, sl, (w, v), &mut *qq),
            );
            for b in &bs {
                carry |= add_buf(acc, &b[..buf_len(b)]);
            }
            carry |= add_buf(acc, &qq[..tl]);
            return f.out(acc, carry, out);
        }
        if !chunks.is_empty() {
            let mut b_sc = DynScratch::acquire_for(v + 1);
            let b = b_sc.get_init(v + 1);
            for &(i, l, k, c) in &chunks {
                let bl = eval_chunk(&pool[i..i + l], k, c, b);
                carry |= add_buf(acc, &b[..bl]);
            }
        }
        sl
    };
    let tl = ln_tail::<Dyn>(nb, db, sl, (w, v), &mut *qq);
    carry |= add_buf(acc, &qq[..tl]);
    f.out(acc, carry, out)
}

#[inline(never)]
fn ln_chunk_static<const N: usize>(a: &[u64], k: u64, c: LnChunk, b: &mut [u64]) -> usize {
    let mut scratch = StaticScratch::<N, 2>::new();
    let [sq, s] = scratch
        .get_splits_uninit([2 * a.len(), c.0 - c.1])
        .map(init_zero);
    ln_chunk_sum::<Static<N>>(a, k, c, [sq, s, b])
}

// Each series needs a guard limb past out, and static finalize 2 more.
pub fn ln_static_entry<const N: usize>(
    x: &[u64],
    m: u64,
    neg: bool,
    out: &mut [u64],
) -> Result<u64, CapacityError> {
    capacity::<N>(out.len() + 3)?;
    let (f, _, end) = ln_frame(x, m, neg, out.len());
    let (z, v, w) = (f.z, f.v, f.w);
    let cq = (2 * ((end + 64).div_ceil(64) as usize + 1) + 3).min(N);
    let q_side = cq.max(v + 1);
    let mut scratch = StaticScratch::<N, 7>::new();
    let [nb, db, acc, qn, qd, qq, b] = scratch
        .get_splits_uninit([v, v, v, cq, q_side, q_side, v + 1])
        .map(init_zero);
    ln_init(x, m, neg, w, nb, db, &mut qq[..v]);

    let (min, mut carry) = (k::ln::static_chunk_min_bits(), false);
    // The chain, adding each 2a and its chunk's series as it comes, then the tail into qq.
    let bufs = [&mut *qn, &mut *qd, &mut *qq];
    let sl = ln_chain::<Static<N>>((&mut *nb, &mut *db), z, end, min, bufs, |a, k, a2| {
        carry |= add_buf(acc, a2);
        if let Some(c) = ln_chunk(a, k, w) {
            let bl = ln_chunk_static::<N>(a, k, c, b);
            carry |= add_buf(acc, &b[..bl]);
        }
    });
    let tl = ln_tail::<Static<N>>(nb, db, sl, (w, v), &mut *qq);
    carry |= add_buf(acc, &qq[..tl]);
    Ok(f.out(acc, carry, out))
}

// j = floor(A log2(64 o)) square roots, less u's lead bits near 1, and the fraction limbs they
// keep: the entry's window below δ_y's top limb when e = 0, or the absolute frame and j's shift.
// Any j is sound (the frame follows it), so the logarithm's last bits only move a boundary.
fn ln_sqrt(o: usize, sqrt_a: f64, e0: bool, lead: u64) -> (u64, usize) {
    let j = ((sqrt_a * fmath::log2(64.0 * o as f64)).max(0.0) as u64).saturating_sub(lead);
    let fl = if e0 {
        ((lead + j) / 64) as usize + o + 5
    } else {
        o + 3 + j.div_ceil(64) as usize
    };
    (j, fl)
}

// Pure-`core` 52-bit approximation to `-ln(u)` for `u ∈ [0.5, 1.0)`: two hardware-rounded
// square roots move `u` to `r = u^(1/4) ∈ [0.8409, 1.0)`, where `s = (1 - r) / (1 + r) < 0.087`,
// `s^2 < 0.0075`, and 8 terms of `8 * s * sum s^(2k) / (2k + 1)` reach full f64 accuracy.
fn neg_ln_half_to_one(u: f64) -> f64 {
    debug_assert!((0.5..1.0).contains(&u));
    let r = fmath::sqrt(fmath::sqrt(u));
    let s = (1.0 - r) / (1.0 + r);
    let s2 = s * s;
    let poly = (((((((1.0 / 15.0) * s2 + 1.0 / 13.0) * s2 + 1.0 / 11.0) * s2 + 1.0 / 9.0) * s2
        + 1.0 / 7.0)
        * s2
        + 1.0 / 5.0)
        * s2
        + 1.0 / 3.0)
        * s2
        + 1.0;
    8.0 * s * poly
}

// Thresholds for stronger `ln` argument reduction via `u' * exp(z) = 1 ± delta'` (`|delta'| < 2^-49`):
// used from 16 output limbs when `sqrt_a > 0` and `u` is not already within `2^-20` of `1`.
const LN_EXP_RED_MIN_O: usize = 16;
const LN_EXP_RED_MAX_LEAD: u64 = 20;

#[inline]
fn ln_use_exp_red(o: usize, sqrt_a: f64, top: Option<(usize, u64)>) -> bool {
    o >= LN_EXP_RED_MIN_O && sqrt_a > 0.0 && top.is_some_and(|(_, lead)| lead < LN_EXP_RED_MAX_LEAD)
}

// |ln X| = |e ln 2 + 2^j L|, L = |ln y| from the entry, y = (X 2^-e)^(1 / 2^j), taking
// precomputed `(nx, top)` to avoid rescanning `x`. When `o >= 16`, `sqrt_a > 0`, and `lead < 20`,
// replaces the square-root chain with `u' * exp(z) = 1 ± delta'` (`u' ∈ [1/2, 1)`, `z ∈ (0, ln 2)`
// a 1-limb 52-bit approximation to `-ln(u')`), giving `|delta'| < 2^-49` with zero division.
// ys, sq and ent hold o + 4, o + 3 and o + 2 limbs; the roots run only when sq holds fl + 2,
// ys fl + 1 and ent o + 2 + ⌈j / 64⌉.
#[allow(clippy::too_many_arguments)]
fn ln_reduced_norm(
    nx: &LnNorm,
    top: Option<(usize, u64)>,
    out: &mut [u64],
    [ys, sq, ent]: [&mut [u64]; 3],
    sqrt_a: f64,
    ln2: fn(&mut [u64]),
    sqrt: SqrtOp,
    entry: fn(&[u64], u64, bool, &mut [u64]) -> u64,
    exp_entry: fn(&[u64], u64, &mut [u64]) -> u64,
    hi_mul: fn(&[u64], &[u64], &mut [u64]) -> u64,
) -> (i64, bool) {
    let o = out.len();
    if o == 0 {
        return (0, false);
    }
    let (x, below, sh) = (nx.x, nx.below, nx.sh);
    let len = x.len();
    let f = o + 1;
    if ln_use_exp_red(o, sqrt_a, top) {
        // Normalize X to `u' ∈ [1/2, 1)` with `ln X = c_ln2 * ln 2 + ln(u')`:
        // for `below` (`X ∈ [1/2, 1)`), `u' = X`, `c_ln2 = 0`; otherwise `u' = u / 2`, `c_ln2 = e + 1`.
        let lz = x[len - 1].leading_zeros();
        let c_ln2 = if below { 0 } else { nx.e + 1 };
        shifted(x, 64 * (f as i64 - len as i64) + lz as i64, &mut ent[..f]);
        debug_assert!(ent[f - 1] >= 1u64 << 63);
        let (z_limb, neg_d) = if !ent[f - 1] < (1u64 << 44) {
            // `u'` is already within `2^-20` of `1` (`u` near `2`): skip `exp` and reduce directly.
            ys[..f].copy_from_slice(&ent[..f]);
            twos_comp(&mut ys[..f]);
            (0u64, true)
        } else {
            let u_f64 = (ent[f - 1] >> 11) as f64 * f64::from_bits((1023 - 53) << 52);
            let z_f64 = neg_ln_half_to_one(u_f64);
            let z_limb =
                ((z_f64 * f64::from_bits((1023 + 64) << 52)) as u64).clamp(1, LN2_TOP_LIMB);
            // `E = e^z - 1` at `f` fraction limbs in `sq[..f]` (disjoint call before `ln_entry`).
            let ez = exp_entry(&[z_limb], 0, &mut sq[..f]);
            debug_assert_eq!(ez, 0);
            // `P = u' * (1 + E) = u' + u' * E = 1 ± delta'`, `|delta'| < 2^-49`.
            ys[f - 1] = hi_mul(&ent[..f], &sq[..f], &mut ys[..f - 1]);
            let carry = add_buf(&mut ys[..f], &ent[..f]);
            if !carry {
                twos_comp(&mut ys[..f]);
            }
            (z_limb, !carry)
        };
        sq[..f + 2].fill(0);
        sq[f - 1] = z_limb;
        let dl = buf_len(&ys[..f]);
        if dl != 0 {
            let md = (f - dl) as u64;
            let lead_d = 64 * md + ys[dl - 1].leading_zeros() as u64;
            let z_l = (lead_d.saturating_sub(neg_d as u64) / 64) as usize;
            if let Some(pe) = f.checked_sub(z_l).filter(|&pe| pe != 0) {
                let zl = entry(&ys[..dl], md, neg_d, &mut ent[..pe]) as usize;
                let off = (zl + pe).saturating_sub(f);
                debug_assert!(zl + pe >= f && off <= 1);
                let l_slice = &ent[off..pe];
                if neg_d {
                    let c = add_buf(&mut sq[..f], l_slice);
                    debug_assert!(!c, "-ln(u') < ln 2 < 1");
                } else {
                    let b = sub_buf(&mut sq[..f], l_slice);
                    debug_assert!(!b, "z > ln(1 + delta') >= 0");
                }
            }
        }
        return ln2_combine(c_ln2, false, &mut sq[..f + 2], ys, ln2, out);
    }
    let e = if below { 0 } else { nx.e };
    let mut j = 0;
    // (pe, zl) with L = ent 2^-64(zl + pe), or None when L is 0 or below the frame.
    let l = 'l: {
        let Some((it, lead)) = top else {
            break 'l None;
        };
        let fl;
        (j, fl) = ln_sqrt(o, sqrt_a, e == 0, lead);
        if fl + 2 > sq.len() {
            j = 0;
        }
        let (src, (it, lead), win) = if j > 0 {
            let yb = &mut ys[..fl + 1];
            shifted(x, 64 * (fl as i64 - len as i64) + sh as i64, yb);
            for _ in 0..j {
                // sqrt(4y B^(2fl + 1)) = sqrt(y) B^fl 2^33, with 4y's top limb nonzero.
                let rb = &mut sq[..fl + 2];
                shifted(yb, 66, rb);
                sqrt(rb, yb);
                shr_buf(yb, 33);
            }
            let src = Delta::new(&ys[..fl], 0, below);
            let Some(top) = src.top() else {
                break 'l None;
            };
            (src, top, &mut sq[..])
        } else {
            (Delta::new(x, sh, below), (it, lead), &mut ys[..])
        };
        // L < 2^-lead
        let pe = if e == 0 {
            o + 1
        } else {
            (f + j.div_ceil(64) as usize).saturating_sub((lead / 64) as usize)
        };
        if pe == 0 {
            break 'l None;
        }
        let win = &mut win[..pe + 3];
        let base = it as i64 + 1 - win.len() as i64;
        src.extract_win(base, win);
        let my = (src.f.len() - 1 - it) as u64;
        Some((pe, entry(win, my, below, &mut ent[..pe]) as usize))
    };

    if e == 0 {
        let Some((pe, zl)) = l else {
            // X = 1
            out.fill(0);
            return (0, false);
        };
        // |ln X| = 2^j L
        let (jw, jb) = split_sh(j);
        ent[pe] = shl_buf(&mut ent[..pe], jb);
        let t = if ent[pe] != 0 { pe } else { pe - 1 };
        out.copy_from_slice(&ent[t + 1 - o..t + 1]);
        return ((t + jw) as i64 - (zl + pe) as i64, below);
    }
    // e < 0 is at most -2, so |e| ln 2 covers 2^j L < ln 2.
    let t = &mut sq[..f + 2];
    match l {
        Some((pe, zl)) => shifted(&ent[..pe], j as i64 + 64 * (f as i64 - (zl + pe) as i64), t),
        None => t.fill(0),
    }
    ln2_combine(e, true, t, ys, ln2, out)
}

// |c ln 2 ± T| into out, + when add, for T at f = t.len() - 2 fraction limbs; r holds f + 3. ln 2
// at f + 1 limbs keeps |c| < 2^71 times its truncation within the last limb. Returns (k, neg).
fn ln2_combine(
    c: i128,
    add: bool,
    t: &mut [u64],
    r: &mut [u64],
    ln2: fn(&mut [u64]),
    out: &mut [u64],
) -> (i64, bool) {
    let f = t.len() - 2;
    if c == 0 {
        let (top, o) = (buf_len(t), out.len());
        out.copy_from_slice(&t[top - o..top]);
        return (top as i64 - 1 - f as i64, !add);
    }
    let r = &mut r[..f + 3];
    ln2(&mut r[..f + 1]);
    let ca = c.unsigned_abs();
    if ca == 1 {
        (r[f + 1], r[f + 2]) = (0, 0);
    } else {
        let carry = mul_prim2(&mut r[..f + 1], ca);
        (r[f + 1], r[f + 2]) = (carry as u64, (carry >> 64) as u64);
    }
    let rr = &mut r[1..];
    let (res, neg): (&[u64], bool) = if (c > 0) == add {
        add_buf(rr, t);
        (rr, !add)
    } else if cmp_buf(rr, t) != Ordering::Less {
        sub_buf(rr, t);
        (rr, c < 0)
    } else {
        sub_buf(t, rr);
        (t, !add)
    };
    let (top, o) = (buf_len(res), out.len());
    out.copy_from_slice(&res[top - o..top]);
    (top as i64 - 1 - f as i64, neg)
}

// Whether the AGM takes X at o limbs on one thread: agm_wins from the cutoff
// `ln.static_agm_limbs`, measured on one thread. ln_static's whole rule, as static code is
// one thread's.
#[cfg(all(test, feature = "std"))]
pub(crate) fn ln_agm_serial(x: &[u64], m: i64, o: usize, (sqrt_a, cut): (f64, usize)) -> bool {
    o >= cut && LnNorm::new(x, m).is_some_and(|n| agm_wins(o, n.lead(), n.cancels(), sqrt_a, cut))
}

/// `ln_dyn`'s two algorithms, in `ln_pick.net`'s logits' order.
#[cfg(feature = "std")]
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LnAlg {
    Series,
    Agm,
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub const LN_WAYS: [LnAlg; 2] = [LnAlg::Series, LnAlg::Agm];

/// Dynamic `ln_dyn`'s pick network's inputs (`ln_pick.net`), in groups.
#[cfg(feature = "std")]
pub const LN_NET_INPUTS: [&str; 10] = [
    "log2_o",        // size
    "octave_o",      // transform position
    "log2_lead",     // shape
    "lead_frac",     // shape
    "cancels",       // shape
    "series_rounds", // algorithm work
    "log2_agm_g",    // algorithm work
    "series_par",    // pool
    "theta_par",     // pool
    "log2_threads",  // pool
];

#[cfg(feature = "std")]
pub const LN_NET_GROUPS: [(&str, usize); 5] = [
    ("size", 1),
    ("transform position", 1),
    ("shape", 3),
    ("algorithm work", 2),
    ("pool", 3),
];

#[cfg(feature = "std")]
const LN_NET_IN: usize = crate::tuning::dims::ln_pick::NET_IN;
#[cfg(feature = "std")]
const LN_NET_HIDDEN: usize = crate::tuning::dims::ln_pick::NET_HIDDEN;
#[cfg(feature = "std")]
const LN_NET_OUT: usize = crate::tuning::dims::ln_pick::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(LN_NET_IN == LN_NET_INPUTS.len());

/// Everything `ln_dyn`'s dispatcher reads, once per call (invariant 6).
#[cfg(feature = "std")]
#[doc(hidden)]
#[derive(Debug, Clone, Copy)]
pub struct LnPickKnobs<'a> {
    pub sqrt_a: f64,
    pub chunk_min_bits: u64,
    pub chunk_par_work: usize,
    pub agm_terms: usize,
    pub agm_par_terms: usize,
    pub theta_par_limbs: usize,
    pub fft_calm: usize,
    pub ntt_calm: usize,
    pub net: &'a [f32],
}

#[cfg(feature = "std")]
impl LnPickKnobs<'static> {
    pub fn read() -> Self {
        let ntt = crate::utils::NttKnobs::read();
        LnPickKnobs {
            sqrt_a: k::ln::dyn_sqrt_a(),
            chunk_min_bits: k::ln::dyn_chunk_min_bits(),
            chunk_par_work: k::ln::dyn_chunk_par_work(),
            agm_terms: k::ln::dyn_agm_terms(),
            agm_par_terms: k::ln::dyn_agm_par_terms(),
            theta_par_limbs: k::theta::dyn_par_limbs(),
            fft_calm: crate::utils::fft_calm_points(),
            ntt_calm: ntt.calm(),
            net: k::ln_pick::net(),
        }
    }
}

// Single source of truth for theta-AGM frame sizing (shared by `agm_frame` and `ln_net_*`).
#[inline]
fn ln_agm_f(o: usize, lead: u64, cancels: bool) -> usize {
    o.saturating_add(1).saturating_add(if cancels {
        lead.saturating_add(2).div_ceil(64) as usize
    } else {
        0
    })
}

#[inline]
fn ln_agm_lg(f: usize, terms: usize) -> (u64, usize) {
    let n1 = (terms as u64).saturating_add(1);
    let l = (64u64
        .saturating_mul((f as u64).saturating_add(1))
        .saturating_add(3))
    .div_ceil(n1.saturating_mul(n1).saturating_mul(4))
    .max(2);
    let g = f.saturating_add(2).saturating_add(l.div_ceil(64) as usize);
    (l, g)
}

/// Whether `ln_dyn` at `(o, lead, cancels)` can reach rayon's pool (series chunk parallelism,
/// parallel theta, or underlying FFT/NTT pool floors). Only then is `pool_width()` queried.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn ln_net_pool(o: usize, lead: u64, cancels: bool, kn: &LnPickKnobs) -> bool {
    let f = ln_agm_f(o, lead, cancels);
    let g = ln_agm_lg(f, kn.agm_terms)
        .1
        .max(ln_agm_lg(f, kn.agm_par_terms).1);
    let w = o.saturating_add(4);
    16usize.saturating_mul(w) >= kn.chunk_par_work
        || g.saturating_add(1) >= kn.theta_par_limbs
        || 4usize.saturating_mul(g) >= kn.fft_calm
        || 2usize.saturating_mul(g) > kn.ntt_calm
}

/// Whether `theta_dyn` runs its parallel plan (and therefore uses `ln.dyn_agm_par_terms`)
/// for an AGM frame at `(o, lead, cancels)` on `threads`.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn ln_agm_uses_par_terms(
    o: usize,
    lead: u64,
    cancels: bool,
    kn: &LnPickKnobs,
    threads: usize,
) -> bool {
    if threads <= 1 {
        return false;
    }
    let f = ln_agm_f(o, lead, cancels);
    ln_agm_lg(f, kn.agm_par_terms).1.saturating_add(1) >= kn.theta_par_limbs
}

/// Eligible algorithms in `LN_WAYS` order (`[Series, Agm]`): exact powers of two (`lead == None`)
/// and tail-only inputs (`lead >= P / 3`) stay on Series so AGM never widens unboundedly.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn ln_ways(o: usize, lead: Option<u64>) -> [bool; 2] {
    let p_third = 64u64.saturating_mul(o as u64) / 3;
    [true, lead.is_some_and(|l| l < p_third)]
}

/// Input feature vector for `ln_pick.net` (`LN_NET_INPUTS`). `threads` is queried only when
/// `ln_net_pool(o, lead, cancels, kn)` is true.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn ln_net_inputs(
    o: usize,
    lead: u64,
    cancels: bool,
    kn: &LnPickKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; LN_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let o = o.max(1);
    let p_bits = 64u64.saturating_mul(o as u64);
    let p_third = (p_bits / 3).max(1);
    let j0 = (kn.sqrt_a * fmath::log2(p_bits as f64)).max(0.0) as u64;
    let eff_lead = lead.max(j0).max(kn.chunk_min_bits).max(1);
    let end_bits = if cancels {
        p_bits.saturating_add(lead).div_ceil(3)
    } else {
        p_bits.div_ceil(3)
    }
    .max(1);
    let series_rounds = if eff_lead >= end_bits {
        0.0
    } else {
        plog2(end_bits / eff_lead)
    };
    let pool = ln_net_pool(o, lead, cancels, kn);
    let thr = if pool { threads().max(1) } else { 1 };
    let f = ln_agm_f(o, lead, cancels);
    let par_theta =
        thr > 1 && ln_agm_lg(f, kn.agm_par_terms).1.saturating_add(1) >= kn.theta_par_limbs;
    let agm_g = ln_agm_lg(
        f,
        if par_theta {
            kn.agm_par_terms
        } else {
            kn.agm_terms
        },
    )
    .1;
    let est_chunks = (series_rounds.ceil() as usize).max(2);
    let series_par = thr > 1
        && series_rounds >= 1.0
        && est_chunks.saturating_mul(o.saturating_add(2)) >= kn.chunk_par_work;
    let log_t = if pool { plog2(thr as u64) } else { 0.0 };
    [
        plog2(o as u64),
        octave(o as u64),
        plog2(lead.saturating_add(1)),
        (lead as f32 / p_third as f32).min(1.0),
        cancels as u8 as f32,
        series_rounds,
        plog2(agm_g as u64),
        series_par as u8 as f32,
        par_theta as u8 as f32,
        log_t,
    ]
}

/// `ln_pick.net`'s pick for `(o, lead, cancels)` at explicit knobs and thread query.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_ln_pick_at(
    o: usize,
    lead: Option<u64>,
    cancels: bool,
    kn: &LnPickKnobs,
    threads: impl FnOnce() -> usize,
) -> LnAlg {
    let can = ln_ways(o, lead);
    if !can[1] {
        return LnAlg::Series;
    }
    let x = ln_net_inputs(o, lead.unwrap(), cancels, kn, threads);
    LN_WAYS[crate::utils::net::pick::<LN_NET_IN, LN_NET_HIDDEN, LN_NET_OUT, 2>(kn.net, &x, can)]
}

/// Pure dispatcher predicate for `ln_dyn` at explicit knobs and thread query (invariant 6).
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_ln_dispatch_at(
    x: &[u64],
    m: i64,
    o: usize,
    kn: &LnPickKnobs,
    threads: impl FnOnce() -> usize,
) -> LnAlg {
    let Some(nx) = LnNorm::new(x, m) else {
        return LnAlg::Series;
    };
    dyn_ln_pick_at(o, nx.lead(), nx.cancels(), kn, threads)
}

/// `ln_dyn`'s choice at the live knobs.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_ln_dispatch(x: &[u64], m: i64, o: usize) -> LnAlg {
    dyn_ln_dispatch_at(x, m, o, &LnPickKnobs::read(), crate::utils::pool_width)
}

/// `(lead, cancels)` of `LnNorm::new(x, m)` for tuner candidate verification.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ln_norm_lead_cancels(x: &[u64], m: i64) -> Option<(Option<u64>, bool)> {
    LnNorm::new(x, m).map(|n| (n.lead(), n.cancels()))
}

#[cfg(feature = "std")]
fn ln_agm_dyn_terms_norm(
    terms: usize,
    nx: &LnNorm,
    lead: Option<u64>,
    out: &mut [u64],
) -> (i64, bool) {
    macro_rules! at {
        ($($n:literal)*) => {
            match terms {
                $($n => ln_agm_dyn_norm::<$n>(nx, lead, out),)*
                _ => unreachable!("a theta term count past 16"),
            }
        };
    }
    at!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16)
}

/// Runtime-dispatched `ln_agm_dyn_at::<T>` over `0..=16`, for tuner probes.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ln_agm_dyn_terms(
    terms: usize,
    x: &[u64],
    m: i64,
    out: &mut [u64],
) -> Result<(i64, bool), LnError> {
    let nx = LnNorm::new(x, m).ok_or(LnError::Zero)?;
    if out.is_empty() {
        return Ok((0, false));
    }
    Ok(ln_agm_dyn_terms_norm(terms, &nx, nx.lead(), out))
}

// The theta–AGM logarithm where `ln_pick.net` picks it on the current rayon pool, else the series.
#[cfg(feature = "std")]
pub fn ln_dyn(x: &[u64], m: i64, out: &mut [u64]) -> Result<(i64, bool), LnError> {
    let o = out.len();
    let nx = LnNorm::new(x, m).ok_or(LnError::Zero)?;
    if o == 0 {
        return Ok((0, false));
    }
    let kn = LnPickKnobs::read();
    let top = nx.top();
    let lead = top.map(|(_, l)| l);
    let cancels = nx.cancels();
    let mut thr = 1usize;
    let alg = dyn_ln_pick_at(o, lead, cancels, &kn, || {
        thr = crate::utils::pool_width();
        thr
    });
    if alg == LnAlg::Agm {
        // T over the counts' valid range, 0..=THETA_MAX_TERMS: ln.dyn_agm_par_terms when theta
        // actually runs its parallel plan on a pool, else ln.dyn_agm_terms.
        let par_theta = ln_agm_uses_par_terms(o, lead.unwrap(), cancels, &kn, thr);
        #[cfg(not(feature = "tune"))]
        return Ok(match par_theta {
            true => knob_generic!(k::ln::dyn_agm_par_terms(); [];
                T => ln_agm_dyn_norm::<T>(&nx, lead, out)),
            false => knob_generic!(k::ln::dyn_agm_terms(); [];
                T => ln_agm_dyn_norm::<T>(&nx, lead, out)),
        });
        #[cfg(feature = "tune")]
        {
            let terms = if par_theta {
                kn.agm_par_terms
            } else {
                kn.agm_terms
            };
            return Ok(ln_agm_dyn_terms_norm(terms, &nx, lead, out));
        }
    }
    Ok(ln_dyn_at_norm(&nx, top, out, kn.sqrt_a))
}

#[cfg(feature = "std")]
fn ln_dyn_at_norm(
    nx: &LnNorm,
    top: Option<(usize, u64)>,
    out: &mut [u64],
    sqrt_a: f64,
) -> (i64, bool) {
    let o = out.len();
    let sizes = if ln_use_exp_red(o, sqrt_a, top) {
        [o + 4, o + 3, o + 2]
    } else {
        // ln_sqrt's widest frame.
        let (t, fl) = ln_sqrt(o, sqrt_a, true, 0);
        [
            (o + 4).max(fl + 1),
            (o + 3).max(fl + 2),
            o + 2 + t.div_ceil(64) as usize,
        ]
    };
    let mut scratch = DynScratch::acquire_for(sizes.into_iter().sum());
    let bufs = scratch.get_splits_init(sizes);
    ln_reduced_norm(
        nx,
        top,
        out,
        bufs,
        sqrt_a,
        ln2_dyn,
        sqrt_approx_dyn,
        ln_dyn_entry,
        exp_dyn_entry,
        hi_mul_dyn,
    )
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ln_dyn_at(x: &[u64], m: i64, out: &mut [u64], sqrt_a: f64) -> Result<(i64, bool), LnError> {
    let nx = LnNorm::new(x, m).ok_or(LnError::Zero)?;
    if out.is_empty() {
        return Ok((0, false));
    }
    Ok(ln_dyn_at_norm(&nx, nx.top(), out, sqrt_a))
}

// The series needs N >= o + 4; the AGM runs where agm_wins picks it and N holds its frame.
pub fn ln_static<const N: usize>(
    x: &[u64],
    m: i64,
    out: &mut [u64],
) -> Result<(i64, bool), LnError> {
    capacity::<N>(out.len() + 4)?;
    let nx = LnNorm::new(x, m).ok_or(LnError::Zero)?;
    let o = out.len();
    if o == 0 {
        return Ok((0, false));
    }
    let top = nx.top();
    let lead = top.map(|(_, l)| l);
    let (sqrt_a, cut) = (k::ln::static_sqrt_a(), k::ln::static_agm_limbs());
    if o >= cut && agm_wins(o, lead, nx.cancels(), sqrt_a, cut) {
        // T over ln.static_agm_terms' valid range: the plans that fit THETA_STATIC_SLOTS.
        let r = knob_generic!(k::ln::static_agm_terms(); [0 1 2 3 4 5 6 7 8 9];
            T => ln_agm_static_norm::<N, T>(&nx, lead, out));
        if let Ok(r) = r {
            return Ok(r);
        }
    }
    Ok(ln_static_at_norm::<N>(&nx, top, out, sqrt_a))
}

#[inline(never)]
fn exp_static_entry_for_ln<const N: usize>(x: &[u64], m: u64, out: &mut [u64]) -> u64 {
    exp_static_entry::<N>(x, m, out).expect("ln_static checks N >= o + 4")
}

#[inline(never)]
fn ln_static_entry_for_ln<const N: usize>(x: &[u64], m: u64, neg: bool, out: &mut [u64]) -> u64 {
    ln_static_entry::<N>(x, m, neg, out).expect("ln_static checks N >= o + 4")
}

#[inline(never)]
fn ln_static_at_norm<const N: usize>(
    nx: &LnNorm,
    top: Option<(usize, u64)>,
    out: &mut [u64],
    sqrt_a: f64,
) -> (i64, bool) {
    let o = out.len();
    let sizes = if ln_use_exp_red(o, sqrt_a, top) {
        [o + 4, o + 3, o + 2]
    } else {
        let (t, fl) = ln_sqrt(o, sqrt_a, true, 0);
        [
            (o + 4).max(fl + 1).min(N),
            (o + 3).max(fl + 2).min(N),
            (o + 2 + t.div_ceil(64) as usize).min(N),
        ]
    };
    let mut scratch = StaticScratch::<N, 3>::new();
    let bufs = scratch.get_splits_uninit(sizes).map(init_zero);
    ln_reduced_norm(
        nx,
        top,
        out,
        bufs,
        sqrt_a,
        |l2| ln2_static_unguarded::<N>(l2).expect("ln_static checks N"),
        sqrt_approx_static::<N>,
        ln_static_entry_for_ln::<N>,
        exp_static_entry_for_ln::<N>,
        hi_mul_static::<N>,
    )
}

#[doc(hidden)]
pub fn ln_static_at<const N: usize>(
    x: &[u64],
    m: i64,
    out: &mut [u64],
    sqrt_a: f64,
) -> Result<(i64, bool), LnError> {
    capacity::<N>(out.len() + 4)?;
    let nx = LnNorm::new(x, m).ok_or(LnError::Zero)?;
    if out.is_empty() {
        return Ok((0, false));
    }
    Ok(ln_static_at_norm::<N>(&nx, nx.top(), out, sqrt_a))
}

pub(crate) mod theta_plan {
    // Compile-time plans for theta's powers q^(n²), n = 1..=2T + 1 (trans.rs). Value 0 is q, and op v
    // makes value v = a b from two earlier values, a square when a == b. PARALLEL takes the shortest
    // dependency path (earliest finish, squares 2 and products 3), and SERIAL the least work, each op
    // weighted by the window of the first term it feeds: a greedy plan, or PARALLEL where that's less.
    // Either plan also reads by levels, a level's ops being those whose operands are all of earlier
    // levels: what one batch of products can hold (`level`, `by_level`).

    pub(crate) const THETA_MAX_TERMS: usize = 16;
    pub(crate) const MAX_VALUES: usize = 64;
    const MAX_K: usize = 2 * THETA_MAX_TERMS + 1;
    const MAX_EXP: usize = MAX_K * MAX_K;
    const NONE: u8 = u8::MAX;
    const SQR: u64 = 2;
    const MUL: u64 = 3;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct ThetaOp {
        pub a: u8,
        pub b: u8,
        // n when the value is q^(n²), else 0.
        pub term: u8,
    }

    #[derive(Clone, Copy, Debug)]
    pub(crate) struct ThetaPlan {
        pub op: [ThetaOp; MAX_VALUES],
        pub exp: [u16; MAX_VALUES],
        pub values: usize,
        // Slots for running the ops in order: a slot frees after its value's last reader, or once
        // it's summed if nothing reads it. slots is that order's live peak.
        pub slot: [u8; MAX_VALUES],
        pub slots: usize,
        // The most ops sharing a start time, which caps useful workers.
        pub width: usize,
        // Each value's level: 0 for q, else one past the later of its operands'. `by_level` is the
        // values in level order, the ops of a level by their operands, so that two that read one
        // value sit together.
        pub level: [u8; MAX_VALUES],
        pub by_level: [u8; MAX_VALUES],
    }

    pub(crate) struct ThetaPlans<const T: usize>;

    impl<const T: usize> ThetaPlans<T> {
        const BOTH: (ThetaPlan, ThetaPlan) = plans(T);
        pub(crate) const SERIAL: ThetaPlan = Self::BOTH.0;
        pub(crate) const PARALLEL: ThetaPlan = Self::BOTH.1;
    }

    const fn plans(t: usize) -> (ThetaPlan, ThetaPlan) {
        let (g, p) = (
            levels(color(serial_plan(t))),
            levels(color(parallel_plan(t))),
        );
        (if work(&p, t) < work(&g, t) { p } else { g }, p)
    }

    // W(n) = 4(T + 1)² - (n² - [n odd]), term n's window in units of 1 / 4(T + 1)² of the frame. It
    // falls with n, so a value is as wide as the first term it feeds.
    const fn window(t: usize, n: usize) -> u64 {
        4 * (t as u64 + 1) * (t as u64 + 1) - (n * n - (n & 1)) as u64
    }

    // Squares 2, products 3, each times its value's width.
    const fn work(p: &ThetaPlan, t: usize) -> u64 {
        let mut first = [u8::MAX; MAX_VALUES];
        let mut v = p.values;
        while v > 0 {
            v -= 1;
            let o = p.op[v];
            if o.term != 0 && o.term < first[v] {
                first[v] = o.term;
            }
            if v > 0 {
                if first[v] < first[o.a as usize] {
                    first[o.a as usize] = first[v];
                }
                if first[v] < first[o.b as usize] {
                    first[o.b as usize] = first[v];
                }
            }
        }
        let mut sum = 0;
        v = 1;
        while v < p.values {
            let o = p.op[v];
            sum += op_cost((o.a as usize, o.b as usize)) * window(t, first[v] as usize);
            v += 1;
        }
        sum
    }

    const fn op_cost((a, b): (usize, usize)) -> u64 {
        if a == b {
            SQR
        } else {
            MUL
        }
    }

    struct Builder {
        p: ThetaPlan,
        // The value with each exponent, and the exponents present in ascending order.
        at: [u8; MAX_EXP + 1],
        sorted: [u16; MAX_VALUES],
    }

    impl Builder {
        const fn new(t: usize) -> Self {
            assert!(
                t <= THETA_MAX_TERMS,
                "theta's terms are capped at THETA_MAX_TERMS"
            );
            let mut b = Builder {
                p: ThetaPlan {
                    op: [ThetaOp {
                        a: 0,
                        b: 0,
                        term: 0,
                    }; MAX_VALUES],
                    exp: [0; MAX_VALUES],
                    values: 1,
                    slot: [0; MAX_VALUES],
                    slots: 0,
                    width: 1,
                    level: [0; MAX_VALUES],
                    by_level: [0; MAX_VALUES],
                },
                at: [NONE; MAX_EXP + 1],
                sorted: [0; MAX_VALUES],
            };
            b.p.op[0].term = 1;
            b.p.exp[0] = 1;
            b.at[1] = 0;
            b.sorted[0] = 1;
            b
        }

        const fn has(&self, e: usize) -> bool {
            e <= MAX_EXP && self.at[e] != NONE
        }

        // Value e = a + b.
        const fn push(&mut self, e: usize, a: usize, b: usize) {
            let v = self.p.values;
            assert!(
                v < MAX_VALUES,
                "a theta plan holds at most MAX_VALUES values"
            );
            let mut n = 1;
            while n * n < e {
                n += 1;
            }
            let term = if n * n == e { n as u8 } else { 0 };
            self.p.op[v] = ThetaOp {
                a: self.at[a],
                b: self.at[b],
                term,
            };
            self.p.exp[v] = e as u16;
            self.at[e] = v as u8;
            let mut i = v;
            while i > 0 && self.sorted[i - 1] as usize > e {
                self.sorted[i] = self.sorted[i - 1];
                i -= 1;
            }
            self.sorted[i] = e as u16;
            self.p.values = v + 1;
        }

        // e from one op on present values: a square when e / 2 is present, else the smallest a.
        // (0, 0) when there's none.
        const fn make1(&self, e: usize) -> (usize, usize) {
            if e % 2 == 0 && self.has(e / 2) {
                return (e / 2, e / 2);
            }
            let mut i = 0;
            while i < self.p.values {
                let a = self.sorted[i] as usize;
                if a > e - a {
                    break;
                }
                if self.has(e - a) {
                    return (a, e - a);
                }
                i += 1;
            }
            (0, 0)
        }
    }

    // Targets in order, each by its cheapest one op, else one helper h (from present values) and
    // e = h + (e - h). An op made for term n is as wide as n's window, since later terms are narrower.
    const fn serial_plan(t: usize) -> ThetaPlan {
        let mut b = Builder::new(t);
        let k = 2 * t + 1;
        // The target each helper exponent was last tried for.
        let mut seen = [0u8; MAX_EXP + 1];
        let mut n = 2;
        while n <= k {
            let e = n * n;
            let one = b.make1(e);
            if one.0 != 0 {
                b.push(e, one.0, one.1);
                n += 1;
                continue;
            }
            // One op never costs more than 3 W, two at least 4 W, so helpers only matter here.
            let w = window(t, n);
            let (mut best, mut bh, mut hop) = (u64::MAX, 0, (0, 0));
            let vals = b.p.values;
            let mut i = 0;
            while i < vals {
                let mut j = i;
                while j < vals {
                    let h = b.sorted[i] as usize + b.sorted[j] as usize;
                    if h < e && !b.has(h) && seen[h] != n as u8 {
                        seen[h] = n as u8;
                        let r = e - h;
                        if b.has(r) || r == h {
                            let o = b.make1(h);
                            let cost = w * (op_cost(o) + op_cost((h, r)));
                            if cost < best {
                                (best, bh, hop) = (cost, h, o);
                            }
                        }
                    }
                    j += 1;
                }
                i += 1;
            }
            assert!(best != u64::MAX, "no one- or two-op step for a theta term");
            b.push(bh, hop.0, hop.1);
            let r = e - bh;
            let (lo, hi) = if bh <= r { (bh, r) } else { (r, bh) };
            b.push(e, lo, hi);
            n += 1;
        }
        b.p
    }

    // The user's earliest-finish schedule: finish[m] = min over a + b = m of max(finish[a], finish[b])
    // + (2 for a square, else 3), keeping the first minimum, then only what the targets need, in
    // order of start time and exponent.
    const fn parallel_plan(t: usize) -> ThetaPlan {
        let mut b = Builder::new(t);
        let k = 2 * t + 1;
        let top = k * k;
        let mut fin = [0u16; MAX_EXP + 1];
        let mut par = [0u16; MAX_EXP + 1];
        let mut m = 2;
        while m <= top {
            let (mut best, mut ba) = (u16::MAX, 0);
            let mut a = 1;
            while a <= m / 2 {
                let (fa, fb) = (fin[a], fin[m - a]);
                let c = (if fa > fb { fa } else { fb }) + if a == m - a { 2 } else { 3 };
                if c < best {
                    (best, ba) = (c, a);
                }
                a += 1;
            }
            (fin[m], par[m]) = (best, ba as u16);
            m += 1;
        }
        let mut need = [false; MAX_EXP + 1];
        let mut n = 1;
        while n <= k {
            need[n * n] = true;
            n += 1;
        }
        let mut start = [0u16; MAX_EXP + 1];
        m = top;
        while m >= 2 {
            if need[m] {
                let a = par[m] as usize;
                (need[a], need[m - a]) = (true, true);
                let (fa, fb) = (fin[a], fin[m - a]);
                start[m] = if fa > fb { fa } else { fb };
            }
            m -= 1;
        }
        // Stable insertion by start, so ties keep exponent order.
        let mut order = [0u16; MAX_VALUES];
        let mut cnt = 0;
        m = 2;
        while m <= top {
            if need[m] {
                assert!(
                    cnt + 1 < MAX_VALUES,
                    "a theta plan holds at most MAX_VALUES values"
                );
                let mut i = cnt;
                while i > 0 && start[order[i - 1] as usize] > start[m] {
                    order[i] = order[i - 1];
                    i -= 1;
                }
                order[i] = m as u16;
                cnt += 1;
            }
            m += 1;
        }
        let (mut i, mut run) = (0, 0);
        while i < cnt {
            let m = order[i] as usize;
            let a = par[m] as usize;
            b.push(m, a, m - a);
            run = if i > 0 && start[order[i - 1] as usize] == start[m] {
                run + 1
            } else {
                1
            };
            if run > b.p.width {
                b.p.width = run;
            }
            i += 1;
        }
        b.p
    }

    // Where a value sorts in by_level: its level, then its operands.
    const fn level_key(p: &ThetaPlan, v: usize) -> u32 {
        ((p.level[v] as u32) << 16) | ((p.op[v].a as u32) << 8) | p.op[v].b as u32
    }

    // Each value's level, and the values in level order (ThetaPlan::by_level): a stable insertion by
    // level, then by the operands.
    const fn levels(mut p: ThetaPlan) -> ThetaPlan {
        let mut v = 1;
        while v < p.values {
            let (a, b) = (p.level[p.op[v].a as usize], p.level[p.op[v].b as usize]);
            p.level[v] = 1 + if a > b { a } else { b };
            v += 1;
        }
        v = 1;
        while v < p.values {
            let mut i = v;
            while i > 1 && level_key(&p, p.by_level[i - 1] as usize) > level_key(&p, v) {
                p.by_level[i] = p.by_level[i - 1];
                i -= 1;
            }
            p.by_level[i] = v as u8;
            v += 1;
        }
        p
    }

    // In-order slots: each value takes a free slot (its operands still hold theirs), then frees the
    // operands it read last, and itself if nothing reads it.
    const fn color(mut p: ThetaPlan) -> ThetaPlan {
        let mut last = [NONE; MAX_VALUES];
        let mut v = 1;
        while v < p.values {
            last[p.op[v].a as usize] = v as u8;
            last[p.op[v].b as usize] = v as u8;
            v += 1;
        }
        let (mut free, mut nfree, mut slots) = ([0u8; MAX_VALUES], 0, 0);
        v = 0;
        while v < p.values {
            let s = if nfree > 0 {
                nfree -= 1;
                free[nfree]
            } else {
                slots += 1;
                (slots - 1) as u8
            };
            p.slot[v] = s;
            if v > 0 {
                let (a, b) = (p.op[v].a as usize, p.op[v].b as usize);
                if last[a] == v as u8 {
                    free[nfree] = p.slot[a];
                    nfree += 1;
                }
                if b != a && last[b] == v as u8 {
                    free[nfree] = p.slot[b];
                    nfree += 1;
                }
            }
            if last[v] == NONE {
                free[nfree] = s;
                nfree += 1;
            }
            v += 1;
        }
        p.slots = slots;
        p
    }
}

// θ2(q⁴) = 2 Σ_{k>=0} q^((2k+1)²) and θ3(q⁴) = 1 + 2 Σ_{k>=1} q^((2k)²), for
// ln(1/q) = π / (4 AGM(θ2², θ3²)) (docs/ln_agm.md). The powers q^(n²) follow a compile-time
// plan of squares and products (`theta_plan` above), each value as wide as the terms it feeds.

// For q = u 2^-l, u in [1/2, 1): odd terms go to θ2 2^(64 z) with g2 limbs below 2^-64z (t = z),
// even ones to θ3 - 1 with g3 limbs below 1 (t = 0), each with a guard limb.
struct ThetaSchedule {
    l: u64,
    z: usize,
    g2: usize,
    g3: usize,
}

impl ThetaSchedule {
    fn new(x: &[u64], shift: u64, w2: usize, w3: usize) -> Self {
        assert!(x.last().is_some_and(|&l| l != 0));
        assert!(w2 > 0 && w3 > 0, "theta's outputs must be non-empty");
        let l = shift
            .checked_sub(bits(x))
            .filter(|&l| l >= 2)
            .expect("theta needs q = x 2^-shift < 1/4");
        ThetaSchedule {
            l,
            z: ((l - 2) / 64) as usize,
            g2: w2 + 1,
            g3: w3,
        }
    }

    // Term n's frame (t, g).
    fn frame(&self, n: u64) -> (usize, usize) {
        if n % 2 == 1 {
            (self.z, self.g2)
        } else {
            (0, self.g3)
        }
    }

    // Term n's window, from its top limb in the frame to a guard limb past it, or None when it's
    // below the frame.
    fn ell(&self, n: u64) -> Option<usize> {
        let (t, g) = self.frame(n);
        let zn = (self.l as u128 * (n as u128 * n as u128) - 1 - 64 * t as u128) / 64;
        (zn < g as u128).then(|| g - zn as usize + 1)
    }

    // acc += floor(2 q^(n²) 2^(64 (t + g))), for q^(n²) = m 2^(-64 m.len() - e) 2^(-l n²).
    fn place(&self, n: u64, m: &[u64], e: u64, acc: &mut [u64], tmp: &mut [u64]) {
        let (t, g) = self.frame(n);
        let sh = 64 * m.len() as u128 + e as u128 + self.l as u128 * (n as u128 * n as u128)
            - 1
            - 64 * (t + g) as u128;
        debug_assert!(sh >= 64);
        let tmp = &mut tmp[..m.len()];
        shifted(m, -(sh as i64), tmp);
        // θ3 - 1 < 2^-7 and θ2 2^(64 z) <= 1.
        let carry = add_buf(acc, &tmp[..buf_len(tmp)]);
        debug_assert!(!carry);
    }
}

// Which plan theta runs and how: the gate's (Auto), or forced for tests. Parallel runs the
// shortest-path plan, threaded or in order; both give the same bits. Levels runs a plan a level
// a batch (dynamic only: Theta::levels), whose products are the batch's windows and can be a
// unit off the ops' own in a last limb. Auto takes the levels where it would run its plan in
// order and the frame is past the batch dispatcher's floor. Static theta runs in order whatever
// the mode, Auto on the least-work plan.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThetaMode {
    Auto,
    Serial,
    Parallel { threads: bool },
    Levels { parallel: bool },
}

// Pure-`core` plan choice for both dynamic (`theta_plan`) and static (`theta_static_at`) theta:
// returns `(plan, is_parallel)`, asserting `fits` when a parallel plan is explicitly forced.
fn select_theta_plan<const T: usize>(
    mode: ThetaMode,
    par_auto: bool,
    fits: bool,
) -> (&'static ThetaPlan, bool) {
    let par = match mode {
        ThetaMode::Auto => fits && par_auto,
        ThetaMode::Serial | ThetaMode::Levels { parallel: false } => false,
        ThetaMode::Parallel { .. } | ThetaMode::Levels { parallel: true } => {
            assert!(fits, "theta's parallel plan doesn't fit its slots");
            true
        }
    };
    let p = if par {
        const { &ThetaPlans::<T>::PARALLEL }
    } else {
        const { &ThetaPlans::<T>::SERIAL }
    };
    (p, par)
}

// Dynamic theta's plan of T for g-limb frames, and its workers when threaded (at least 2 when
// forced): under `Auto`, takes `PARALLEL` from cutoff limbs only when it fits, has `width > 1`,
// and `cpus() > 1`; on 1 thread (or width-1 plans), falls back to the least-work `SERIAL` plan.
// `Parallel { threads: false }` keeps `PARALLEL` so bit-identity tests remain exact. `cpus` is
// queried only when a thread count is actually needed.
#[cfg(feature = "std")]
pub(crate) fn theta_plan<const T: usize>(
    mode: ThetaMode,
    g: usize,
    cutoff: usize,
    fits: bool,
    cpus: impl FnOnce() -> usize,
) -> (&'static ThetaPlan, Option<usize>) {
    if mode == ThetaMode::Auto {
        let par_p = const { &ThetaPlans::<T>::PARALLEL };
        if fits && g >= cutoff && par_p.width > 1 {
            let w = cpus().min(par_p.width);
            if w > 1 {
                return (par_p, Some(w));
            }
        }
        return (const { &ThetaPlans::<T>::SERIAL }, None);
    }
    let (p, _) = select_theta_plan::<T>(mode, false, fits);
    let workers = match mode {
        ThetaMode::Parallel { threads: true } => Some(cpus().min(p.width).max(2)),
        ThetaMode::Parallel { threads: false } | ThetaMode::Levels { .. } | ThetaMode::Serial => {
            None
        }
        ThetaMode::Auto => unreachable!(),
    };
    (p, workers)
}

type Acc<'a> = [&'a mut [u64]; 3];

// A plan with its schedule and input. Values are normalized mantissas,
// m 2^(-64 m.len()) in [1/2, 1), each with a bit exponent beside it.
struct Theta<'a> {
    s: ThetaSchedule,
    p: &'a ThetaPlan,
    x: &'a [u64],
    // Each value's width: its own term's window, widened to the widest op reading it, or 0 when
    // nothing it feeds lands in the frame (and then it never runs). q's is the widest.
    w: [usize; MAX_VALUES],
}

impl<'a> Theta<'a> {
    fn new(s: ThetaSchedule, p: &'a ThetaPlan, x: &'a [u64]) -> Self {
        let mut w = [0; MAX_VALUES];
        for v in (0..p.values).rev() {
            let o = p.op[v];
            if o.term != 0 {
                w[v] = w[v].max(s.ell(o.term as u64).unwrap_or(0));
            }
            if v > 0 && w[v] > 0 {
                for i in [o.a, o.b] {
                    w[i as usize] = w[i as usize].max(w[v]);
                }
            }
        }
        Theta { s, p, x, w }
    }

    // Normalizes mantissa `m` so its top bit is set, returning the combined bit exponent.
    fn normalize(m: &mut [u64], ea: u64, eb: u64) -> u64 {
        let z = m[m.len() - 1].leading_zeros();
        debug_assert!(z < 64);
        shl_buf(m, z as u8);
        ea + eb + z as u64
    }

    fn slot_lens(&self, lens: &mut [usize]) {
        for v in 0..self.p.values {
            let s = self.p.slot[v] as usize;
            lens[s] = lens[s].max(self.w[v]);
        }
    }

    // Value v into out[..w[v]] from its operands (as stored, with their exponents), by the top
    // w[v] limbs of each. Returns its exponent.
    fn value<B: TransBackend>(
        &self,
        v: usize,
        (a, ea): (&[u64], u64),
        (b, eb): (&[u64], u64),
        out: &mut [u64],
    ) -> u64 {
        let w = self.w[v];
        let out = &mut out[..w];
        if v == 0 {
            shifted(self.x, 64 * w as i64 - bits(self.x) as i64, out);
            return 0;
        }
        let o = self.p.op[v];
        let (a, b) = (&a[a.len() - w..], &b[b.len() - w..]);
        out[w - 1] = if o.a == o.b {
            B::hi_sqr(a, &mut out[..w - 1])
        } else {
            B::hi_mul(a, b, &mut out[..w - 1])
        };
        Self::normalize(out, ea, eb)
    }

    // Value v's term, if it is one, into θ2 (odd n) or θ3.
    fn place(&self, v: usize, m: &[u64], e: u64, [acc2, acc3, tmp]: &mut Acc) {
        let n = self.p.op[v].term as u64;
        if n != 0 {
            let acc = if n % 2 == 1 { acc2 } else { acc3 };
            self.s.place(n, &m[..self.w[v]], e, acc, tmp);
        }
    }

    fn out(&self, th2: &mut [u64], th3: &mut [u64], [acc2, acc3, _]: &Acc) -> usize {
        let w3 = th3.len();
        th3[..w3 - 1].copy_from_slice(&acc3[1..self.s.g3]);
        th3[w3 - 1] = 1;
        th2.copy_from_slice(&acc2[1..self.s.g2]);
        self.s.z
    }

    // The ops in order, each value in its plan slot.
    fn serial<B: TransBackend>(&self, slots: &mut [&mut [u64]], acc: &mut Acc) {
        let (p, w) = (self.p, &self.w);
        let mut e = [0u64; MAX_VALUES];
        for v in (0..p.values).filter(|&v| w[v] > 0) {
            let (o, d) = (p.op[v], p.slot[v] as usize);
            let out = core::mem::take(&mut slots[d]);
            if v == 0 {
                self.value::<B>(0, (&[], 0), (&[], 0), out);
            } else {
                let (a, b) = (o.a as usize, o.b as usize);
                let sa = &slots[p.slot[a] as usize][..w[a]];
                let sb = &slots[p.slot[b] as usize][..w[b]];
                e[v] = self.value::<B>(v, (sa, e[a]), (sb, e[b]), out);
            }
            slots[d] = out;
            self.place(v, &slots[d][..w[v]], e[v], acc);
        }
    }

    fn finish_serial<B: TransBackend>(
        &self,
        slots: &mut [&mut [u64]],
        acc: &mut Acc,
        th2: &mut [u64],
        th3: &mut [u64],
    ) -> usize {
        self.serial::<B>(slots, acc);
        self.out(th2, th3, acc)
    }
}

// The most ops of a level that one batch takes (Theta::levels).
#[cfg(feature = "std")]
const LEVEL_OPS: usize = 4;

impl Theta<'_> {
    // The ops a level at a time (ThetaPlan::by_level), each value in a buffer of its own
    // (vals[v], w[v] limbs). A level's ops read values of earlier levels alone, so those that
    // read a value in common can be one batch of products, which shares that value's transform
    // wherever the dispatcher finds it pays. An op that shares nothing is made as `value` makes
    // it, and so is a group under the dispatcher's floor; any other group of two to LEVEL_OPS is
    // a batch of that many outputs, no wider than it needs (the dispatcher's entry walks its
    // forms' grid).
    #[cfg(feature = "std")]
    fn levels(&self, vals: &mut [&mut [u64]], acc: &mut Acc) {
        let (p, w) = (self.p, &self.w);
        let mut e = [0u64; MAX_VALUES];
        self.value::<Dyn>(0, (&[], 0), (&[], 0), vals[0]);
        self.place(0, &vals[0][..w[0]], 0, acc);
        let shares = |x: usize, y: usize| {
            let (x, y) = (p.op[x], p.op[y]);
            x.a == y.a || x.a == y.b || x.b == y.a || x.b == y.b
        };
        // by_level[0] is q, which is no op.
        let order = &p.by_level[1..p.values];
        let mut at = 0;
        while at < order.len() {
            // This level's ops that feed a term in the frame.
            let level = p.level[order[at] as usize];
            let (mut ops, mut n) = ([0usize; MAX_VALUES], 0);
            while at < order.len() && p.level[order[at] as usize] == level {
                let v = order[at] as usize;
                at += 1;
                if w[v] > 0 {
                    (ops[n], n) = (v, n + 1);
                }
            }
            // Its groups: an op and those that share an operand with it, directly or through
            // another, up to LEVEL_OPS.
            let mut taken = [false; MAX_VALUES];
            for i in 0..n {
                if core::mem::replace(&mut taken[i], true) {
                    continue;
                }
                let (mut group, mut len, mut grew) = ([ops[i]; LEVEL_OPS], 1, true);
                while grew && len < LEVEL_OPS {
                    grew = false;
                    for j in i + 1..n {
                        if !taken[j]
                            && len < LEVEL_OPS
                            && group[..len].iter().any(|&g| shares(g, ops[j]))
                        {
                            (group[len], len, taken[j], grew) = (ops[j], len + 1, true, true);
                        }
                    }
                }
                // A group under the batch dispatcher's floor, by the widest window it makes and
                // the guard limbs a cut input keeps under it, is its ops alone, like a lone op:
                // the dispatcher would make the same products after its entry's work.
                let widest = group[..len].iter().map(|&v| w[v]).max().unwrap_or(0);
                let alone =
                    len == 1 || batch_floored(widest + HI_MUL_GUARD_LIMBS, len, 2 * len + 1);
                match (alone, len) {
                    (true, _) => {
                        for &v in &group[..len] {
                            let (a, b) = (p.op[v].a as usize, p.op[v].b as usize);
                            let out = core::mem::take(&mut vals[v]);
                            e[v] = self.value::<Dyn>(
                                v,
                                (&vals[a][..w[a]], e[a]),
                                (&vals[b][..w[b]], e[b]),
                                out,
                            );
                            vals[v] = out;
                        }
                    }
                    (_, 2) => self.level_batch::<4, 2>(&group[..2], vals, &mut e),
                    (_, 3) => self.level_batch::<6, 3>(&group[..3], vals, &mut e),
                    _ => self.level_batch::<8, 4>(&group[..4], vals, &mut e),
                }
                for &v in &group[..len] {
                    self.place(v, &vals[v][..w[v]], e[v], acc);
                }
            }
        }
    }

    // O ops of one level as one batch over the values they read (I = 2 O holds them): each output
    // a window of its value's width, each input whole, which the batch cuts once to what its
    // widest reader needs. A value is then shifted to its top bit, as `value` leaves it.
    #[cfg(feature = "std")]
    fn level_batch<const I: usize, const O: usize>(
        &self,
        ops: &[usize],
        vals: &mut [&mut [u64]],
        e: &mut [u64; MAX_VALUES],
    ) {
        let (p, w) = (self.p, &self.w);
        debug_assert!(ops.len() == O && I >= 2 * O);
        // The values the ops read, each once, and each op as a form over them.
        let (mut ins, mut used) = ([0usize; I], 0);
        let mut forms = [Form::<I>::zero(); O];
        for (form, &v) in forms.iter_mut().zip(ops) {
            let [ia, ib] = [p.op[v].a as usize, p.op[v].b as usize].map(|x| {
                ins[..used].iter().position(|&i| i == x).unwrap_or_else(|| {
                    (ins[used], used) = (x, used + 1);
                    used - 1
                })
            });
            form.set(ia, ib, Coef::ONE);
        }
        let mut outs: [&mut [u64]; O] =
            core::array::from_fn(|k| core::mem::take(&mut vals[ops[k]]));
        let inputs: [&[u64]; I] = core::array::from_fn(|i| match i < used {
            true => &vals[ins[i]][..w[ins[i]]],
            false => &[][..],
        });
        let mut k = 0;
        let windows = outs.each_mut().map(|out| {
            k += 1;
            &mut out[..w[ops[k - 1]]]
        });
        batch_mul_dyn(inputs, &forms, windows);
        for (out, &v) in outs.into_iter().zip(ops) {
            let (o, m) = (p.op[v], &mut out[..w[v]]);
            e[v] = Self::normalize(m, e[o.a as usize], e[o.b as usize]);
            vals[v] = out;
        }
    }
}

// The dataflow's equal slots. SAFETY: each running op owns its output slot exclusively (`get`),
// starts only after its operands completed under the scheduler's lock, reads operands exclusively
// via shared `get_ref`, and a slot frees only after its last reader completes under that lock.
#[cfg(feature = "std")]
struct SlotPool<'a> {
    base: *mut u64,
    len: usize,
    slots: usize,
    _buf: core::marker::PhantomData<&'a mut [u64]>,
}

#[cfg(feature = "std")]
unsafe impl Sync for SlotPool<'_> {}

#[cfg(feature = "std")]
impl<'a> SlotPool<'a> {
    fn new(buf: &'a mut [u64], len: usize, slots: usize) -> Self {
        assert_eq!(slots.checked_mul(len), Some(buf.len()));
        SlotPool {
            base: buf.as_mut_ptr(),
            len,
            slots,
            _buf: core::marker::PhantomData,
        }
    }

    // SAFETY: caller has exclusive access to slot `i` (`i < self.slots`); no concurrent `get`
    // or `get_ref` on slot `i` exists for the lifetime of the returned slice.
    #[allow(clippy::mut_from_ref)]
    unsafe fn get(&self, i: u8) -> &mut [u64] {
        debug_assert!((i as usize) < self.slots);
        core::slice::from_raw_parts_mut(self.base.add(i as usize * self.len), self.len)
    }

    // SAFETY: slot `i` (`i < self.slots`) is complete and read-only; no concurrent `get` on
    // slot `i` exists for the lifetime of the returned slice.
    unsafe fn get_ref(&self, i: u8) -> &[u64] {
        debug_assert!((i as usize) < self.slots);
        core::slice::from_raw_parts(self.base.add(i as usize * self.len), self.len)
    }
}

// An op ready to run: value v into slot out, from its operands' slots and exponents.
#[cfg(feature = "std")]
#[derive(Clone, Copy)]
struct Job {
    v: u8,
    out: u8,
    a: (u8, u64),
    b: (u8, u64),
}

#[cfg(feature = "std")]
impl Job {
    fn run(self, t: &Theta, pool: &SlotPool<'_>) -> u64 {
        if self.v == 0 {
            // SAFETY: v == 0 has no operands; `self.out` is exclusively owned by this job.
            let out = unsafe { pool.get(self.out) };
            return t.value::<Dyn>(0, (&[], 0), (&[], 0), out);
        }
        let w = |v: u8| t.w[v as usize];
        let o = t.p.op[self.v as usize];
        // SAFETY: both operands completed before this job was dispatched and stay read-only until
        // it completes (`get_ref` allows squares `o.a == o.b` and concurrent sibling reads);
        // `self.out` is disjoint from both operands and exclusively owned by this job.
        unsafe {
            let a = &pool.get_ref(self.a.0)[..w(o.a)];
            let b = &pool.get_ref(self.b.0)[..w(o.b)];
            t.value::<Dyn>(
                self.v as usize,
                (a, self.a.1),
                (b, self.b.1),
                pool.get(self.out),
            )
        }
    }
}

// Ops dispatch in plan order once their operands are done and a slot is free: with none running,
// the live values are the in-order ones, so a pool of the plan's slots never stalls. [head, next)
// is dispatched, not yet taken; a value's readers include its own sum.
#[cfg(feature = "std")]
struct Flow<'a> {
    next: usize,
    head: usize,
    left: usize,
    done: [bool; MAX_VALUES],
    readers: [u8; MAX_VALUES],
    slot: [u8; MAX_VALUES],
    exp: [u64; MAX_VALUES],
    free: [u8; MAX_VALUES],
    nfree: usize,
    acc: Acc<'a>,
}

#[cfg(feature = "std")]
impl<'a> Flow<'a> {
    fn new(t: &Theta, slots: usize, acc: Acc<'a>) -> Self {
        assert!(slots <= MAX_VALUES);
        let mut f = Flow {
            next: 0,
            head: 0,
            left: 0,
            done: [false; MAX_VALUES],
            readers: [0; MAX_VALUES],
            slot: [0; MAX_VALUES],
            exp: [0; MAX_VALUES],
            free: core::array::from_fn(|i| i as u8),
            nfree: slots,
            acc,
        };
        for v in (0..t.p.values).filter(|&v| t.w[v] > 0) {
            f.left += 1;
            f.readers[v] += 1;
            let o = t.p.op[v];
            if v > 0 {
                f.readers[o.a as usize] += 1;
                if o.b != o.a {
                    f.readers[o.b as usize] += 1;
                }
            }
        }
        f
    }

    fn dispatch(&mut self, t: &Theta) {
        while self.next < t.p.values {
            let v = self.next;
            let o = t.p.op[v];
            if t.w[v] > 0 {
                if v > 0 && !(self.done[o.a as usize] && self.done[o.b as usize]) || self.nfree == 0
                {
                    return;
                }
                self.nfree -= 1;
                self.slot[v] = self.free[self.nfree];
            }
            self.next += 1;
        }
    }

    fn pop(&mut self, t: &Theta) -> Option<Job> {
        while self.head < self.next && t.w[self.head] == 0 {
            self.head += 1;
        }
        if self.head == self.next {
            return None;
        }
        let v = self.head;
        self.head += 1;
        let (a, b) = if v == 0 {
            ((0, 0), (0, 0))
        } else {
            let (ia, ib) = (t.p.op[v].a as usize, t.p.op[v].b as usize);
            ((self.slot[ia], self.exp[ia]), (self.slot[ib], self.exp[ib]))
        };
        Some(Job {
            v: v as u8,
            out: self.slot[v],
            a,
            b,
        })
    }

    fn release(&mut self, v: usize) {
        self.readers[v] -= 1;
        if self.readers[v] == 0 {
            self.free[self.nfree] = self.slot[v];
            self.nfree += 1;
        }
    }

    // Job's value is in its slot with exponent e: sum its term, release it and its operands,
    // and dispatch what that allows.
    fn complete(&mut self, t: &Theta, pool: &SlotPool<'_>, j: Job, e: u64) {
        let v = j.v as usize;
        (self.exp[v], self.done[v]) = (e, true);
        self.left -= 1;
        // SAFETY: v is complete and nothing writes its slot until its readers finish; this
        // shared borrow ends before `release(v)` can return the slot to `free`.
        {
            let m = unsafe { &pool.get_ref(j.out)[..t.w[v]] };
            t.place(v, m, e, &mut self.acc);
        }
        if v > 0 {
            let o = t.p.op[v];
            self.release(o.a as usize);
            if o.b != o.a {
                self.release(o.b as usize);
            }
        }
        self.release(v);
        self.dispatch(t);
    }
}

#[cfg(feature = "std")]
fn lock<'m, T>(m: &'m Mutex<T>) -> std::sync::MutexGuard<'m, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

// The dataflow on rayon: each finished op dispatches and spawns its successors in one scope.
#[cfg(feature = "std")]
fn theta_flow_dyn(t: &Theta, pool: &SlotPool<'_>, flow: &Mutex<Flow>) {
    fn spawn<'s, 'p>(
        sc: &rayon::Scope<'s>,
        t: &'s Theta,
        pool: &'s SlotPool<'p>,
        flow: &'s Mutex<Flow>,
    ) {
        let mut f = lock(flow);
        while let Some(j) = f.pop(t) {
            sc.spawn(move |sc| {
                let e = section(|| j.run(t, pool));
                lock(flow).complete(t, pool, j, e);
                spawn(sc, t, pool, flow);
            });
        }
    }
    lock(flow).dispatch(t);
    rayon::scope(|sc| spawn(sc, t, pool, flow));
    debug_assert_eq!(lock(flow).left, 0, "all active theta ops must complete");
}

// Test-only driver for `SlotPool` + `Flow` + `Job::run` over `std::thread::scope` (zero rayon /
// crossbeam-epoch dependency) so Miri can verify Stacked Borrows, Strict Provenance, and Tree
// Borrows with genuine multi-threading and zero leak suppression.
#[cfg(all(test, feature = "std"))]
pub(crate) fn theta_dyn_flow_scoped<const T: usize>(
    x: &[u64],
    shift: u64,
    th2: &mut [u64],
    th3: &mut [u64],
    workers: usize,
) -> usize {
    fn spawn_std<'s, 't, 'p, 'f>(
        sc: &'s std::thread::Scope<'s, '_>,
        t: &'s Theta<'t>,
        pool: &'s SlotPool<'p>,
        flow: &'s Mutex<Flow<'f>>,
    ) {
        let mut f = lock(flow);
        while let Some(j) = f.pop(t) {
            sc.spawn(move || {
                let e = j.run(t, pool);
                lock(flow).complete(t, pool, j, e);
                spawn_std(sc, t, pool, flow);
            });
        }
    }

    let s = ThetaSchedule::new(x, shift, th2.len(), th3.len());
    let (g2, g3) = (s.g2, s.g3);
    let p = const { &ThetaPlans::<T>::PARALLEL };
    let t = Theta::new(s, p, x);
    let wq = t.w[0];
    let pool_slots = (p.slots + workers.max(1) - 1).min(p.values);
    let sizes = [g2, g3, wq, pool_slots * wq];
    let mut scratch = DynScratch::acquire_for(sizes.into_iter().sum());
    let [a2, a3, tmp, slot_buf] = scratch.get_splits_init(sizes);
    a2.fill(0);
    a3.fill(0);
    let mut acc: Acc = [a2, a3, tmp];
    {
        let pool = SlotPool::new(slot_buf, wq, pool_slots);
        let flow = Mutex::new(Flow::new(&t, pool_slots, acc.each_mut().map(|a| &mut **a)));
        lock(&flow).dispatch(&t);
        std::thread::scope(|sc| spawn_std(sc, &t, &pool, &flow));
        debug_assert_eq!(lock(&flow).left, 0, "all active theta ops must complete");
    }
    t.out(th2, th3, &acc)
}

// Test-only barrier-synchronized harness for `SlotPool` aliasing, provenance, protector, and
// slot-reuse invariants under Miri (Stacked Borrows, Strict Provenance, and Tree Borrows).
#[cfg(all(test, feature = "std"))]
pub(crate) fn verify_slot_pool_concurrent_aliasing_and_reuse(buf: &mut [u64], len: usize) {
    use std::sync::Barrier;

    assert_eq!(buf.len(), 3 * len);
    assert!(len >= 2);
    {
        let pool = SlotPool::new(buf, len, 3);
        // Phase 1: exclusive write to slot 0.
        {
            // SAFETY: exclusive ownership of slot 0 before spawning readers.
            let s0 = unsafe { pool.get(0) };
            for (i, v) in s0.iter_mut().enumerate() {
                *v = 0x1000 + i as u64;
            }
        }

        // Phase 2: 3 threads simultaneously hold `get_ref(0)` (including duplicate `get_ref(0)`
        // on one thread for `o.a == o.b` squares) while writing disjoint slots 1 and 2 via `get`.
        let b_enter = Barrier::new(3);
        let b_hold = Barrier::new(3);
        let b_phase3_ready = Barrier::new(3);
        let b_phase3_hold = Barrier::new(3);
        std::thread::scope(|sc| {
            let p = &pool;
            let (be, bh, bp3, bp3h) = (&b_enter, &b_hold, &b_phase3_ready, &b_phase3_hold);

            // Thread 1: read slot 0 in Phase 2, then reuse slot 0 for exclusive write in Phase 3.
            sc.spawn(move || {
                {
                    // SAFETY: slot 0 is read-only throughout Phase 2.
                    let r0 = unsafe { p.get_ref(0) };
                    be.wait();
                    for (i, &v) in r0.iter().enumerate() {
                        assert_eq!(v, 0x1000 + i as u64);
                    }
                    bh.wait();
                }
                bp3.wait();
                // SAFETY: all Phase 2 readers of slot 0 dropped before `bp3`; Phase 3 readers only
                // touch slots 1 and 2.
                let w0 = unsafe { p.get(0) };
                for (i, v) in w0.iter_mut().enumerate() {
                    *v = 0x9000 + i as u64;
                }
                bp3h.wait();
            });

            // Thread 2: duplicate `get_ref(0)` (square case) + exclusive `get(1)` in Phase 2,
            // then read slot 1 in Phase 3.
            sc.spawn(move || {
                {
                    // SAFETY: slot 0 is read-only; slot 1 is exclusive to Thread 2 in Phase 2.
                    let (ra, rb, w1) = unsafe { (p.get_ref(0), p.get_ref(0), p.get(1)) };
                    be.wait();
                    for i in 0..len {
                        w1[i] = ra[i].wrapping_add(rb[i]);
                    }
                    bh.wait();
                }
                bp3.wait();
                // SAFETY: slot 1 is read-only throughout Phase 3.
                let r1 = unsafe { p.get_ref(1) };
                for (i, &v) in r1.iter().enumerate() {
                    assert_eq!(v, 2 * (0x1000 + i as u64));
                }
                bp3h.wait();
            });

            // Thread 3: `get_ref(0)` + exclusive `get(2)` in Phase 2, then read slot 2 in Phase 3.
            sc.spawn(move || {
                {
                    // SAFETY: slot 0 is read-only; slot 2 is exclusive to Thread 3 in Phase 2.
                    let (r0, w2) = unsafe { (p.get_ref(0), p.get(2)) };
                    be.wait();
                    for i in 0..len {
                        w2[i] = r0[i] ^ 0x55AA;
                    }
                    bh.wait();
                }
                bp3.wait();
                // SAFETY: slot 2 is read-only throughout Phase 3.
                let r2 = unsafe { p.get_ref(2) };
                for (i, &v) in r2.iter().enumerate() {
                    assert_eq!(v, (0x1000 + i as u64) ^ 0x55AA);
                }
                bp3h.wait();
            });
        });
    }
    // Phase 4: `pool` is dropped; verify `buf` directly (checks `&mut [u64]` protector survived).
    for i in 0..len {
        assert_eq!(buf[i], 0x9000 + i as u64);
        assert_eq!(buf[len + i], 2 * (0x1000 + i as u64));
        assert_eq!(buf[2 * len + i], (0x1000 + i as u64) ^ 0x55AA);
    }
}

// θ2(q⁴) and θ3(q⁴) for q = x 2^-shift < 1/4 (x trimmed, nonzero), θ3 over k = 1..T and θ2 over
// k = 0..T: th3 = θ3 2^(64 (th3.len() - 1)), th2 = θ2 2^(64 (th2.len() + z)), each at most a unit
// low. Returns z = (l - 2) / 64, l = shift - bits(x).
#[cfg(feature = "std")]
pub fn theta_dyn<const T: usize>(x: &[u64], shift: u64, th2: &mut [u64], th3: &mut [u64]) -> usize {
    theta_dyn_at::<T>(x, shift, th2, th3, ThetaMode::Auto)
}

#[cfg(feature = "std")]
fn theta_dyn_core<const T: usize>(
    x: &[u64],
    shift: u64,
    th2: &mut [u64],
    th3: &mut [u64],
    mode: ThetaMode,
    levels_limbs: usize,
) -> usize {
    let s = ThetaSchedule::new(x, shift, th2.len(), th3.len());
    let (g2, g3) = (s.g2, s.g3);
    let (p, workers) = theta_plan::<T>(
        mode,
        g2.max(g3),
        k::theta::dyn_par_limbs(),
        true,
        pool_width,
    );
    let t = Theta::new(s, p, x);
    let wq = t.w[0];
    // A level a batch: where the plan would run in order on a frame reaching `theta.dyn_levels_limbs`
    // and past the batch dispatcher's floor, or forced.
    let by_levels = match mode {
        ThetaMode::Levels { .. } => true,
        ThetaMode::Auto => workers.is_none() && wq >= levels_limbs && !batch_floored(wq, 2, 5),
        _ => false,
    };
    // θ2, θ3 and a temp, then the pool's slots of q's width, a buffer a value for the levels, or
    // the plan's slots at their widest.
    let mut lens = [0; MAX_VALUES];
    let (slots, pool_slots) = match workers {
        Some(k) => {
            let nslots = (p.slots + k - 1).min(p.values);
            lens[0] = nslots * wq;
            (1, nslots)
        }
        None if by_levels => {
            lens[..p.values].copy_from_slice(&t.w[..p.values]);
            (p.values, 0)
        }
        None => {
            t.slot_lens(&mut lens);
            (p.slots, 0)
        }
    };
    let sizes = [g2, g3, wq]
        .into_iter()
        .chain(lens[..slots].iter().copied());
    let mut scratch = DynScratch::acquire_for(sizes.clone().sum());
    let mut bufs: Vec<&mut [u64]> = scratch.get_split_vec_init(sizes);
    let (acc, rest) = bufs.split_at_mut(3);
    let acc: &mut Acc = acc.try_into().expect("three buffers");
    acc[0].fill(0);
    acc[1].fill(0);
    match workers {
        Some(_) => {
            let pool = SlotPool::new(rest[0], wq, pool_slots);
            let flow = Mutex::new(Flow::new(&t, pool_slots, acc.each_mut().map(|a| &mut **a)));
            theta_flow_dyn(&t, &pool, &flow);
            t.out(th2, th3, acc)
        }
        None if by_levels => {
            t.levels(rest, acc);
            t.out(th2, th3, acc)
        }
        None => t.finish_serial::<Dyn>(rest, acc, th2, th3),
    }
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn theta_dyn_at<const T: usize>(
    x: &[u64],
    shift: u64,
    th2: &mut [u64],
    th3: &mut [u64],
    mode: ThetaMode,
) -> usize {
    theta_dyn_core::<T>(x, shift, th2, th3, mode, k::theta::dyn_levels_limbs())
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn theta_dyn_levels_for_test<const T: usize>(
    x: &[u64],
    shift: u64,
    th2: &mut [u64],
    th3: &mut [u64],
    mode: ThetaMode,
    levels_limbs: usize,
) -> usize {
    theta_dyn_core::<T>(x, shift, th2, th3, mode, levels_limbs)
}

// Needs N >= max(th2.len() + 2, th3.len() + 1), checked before any input, and T's least-work plan
// to fit THETA_STATIC_SLOTS (a compile-time check). On the thread it is called on, as all static
// code: the least-work plan, in order.
pub fn theta_static<const N: usize, const T: usize>(
    x: &[u64],
    shift: u64,
    th2: &mut [u64],
    th3: &mut [u64],
) -> Result<usize, CapacityError> {
    theta_static_at::<N, T>(x, shift, th2, th3, ThetaMode::Auto)
}

#[doc(hidden)]
pub fn theta_static_at<const N: usize, const T: usize>(
    x: &[u64],
    shift: u64,
    th2: &mut [u64],
    th3: &mut [u64],
    mode: ThetaMode,
) -> Result<usize, CapacityError> {
    const {
        assert!(
            ThetaPlans::<T>::SERIAL.slots <= THETA_STATIC_SLOTS,
            "theta's least-work plan for T needs more than THETA_STATIC_SLOTS slots"
        )
    };
    capacity::<N>((th2.len() + 2).max(th3.len() + 1))?;
    let fits = const { ThetaPlans::<T>::PARALLEL.slots <= THETA_STATIC_SLOTS };
    let s = ThetaSchedule::new(x, shift, th2.len(), th3.len());
    // A forced shortest-path plan runs in order too, to the same bits.
    let (p, _) = select_theta_plan::<T>(mode, false, fits);
    let t = Theta::new(s, p, x);
    let mut lens = [0; THETA_STATIC_SLOTS];
    t.slot_lens(&mut lens);
    let (mut arena, mut accs) = (
        StaticScratch::<N, THETA_STATIC_SLOTS>::new(),
        StaticScratch::<N, 3>::new(),
    );
    let mut acc: Acc = accs
        .get_splits_uninit([t.s.g2, t.s.g3, t.w[0]])
        .map(init_zero);
    let mut slots = arena.get_splits_uninit(lens).map(init_zero);
    Ok(t.finish_serial::<Static<N>>(&mut slots, &mut acc, th2, th3))
}

// AGM(m + D, m - D) = m (1 - Σ g_i u^i) with u = (D / m)² and g_i = N_i 2^-e_i, the inverse of
// K's series Σ (C(2i, i) / 4^i)² u^i, since AGM(1 + ε, 1 - ε) = π / (2 K(ε)). Every g_i is
// positive and they fall, so the next term bounds the rest. N_20 passes u64.
#[doc(hidden)]
pub const AGM_TAIL: [(u64, u32); 19] = [
    (1, 2),
    (5, 6),
    (11, 8),
    (469, 14),
    (1379, 16),
    (17223, 20),
    (56001, 22),
    (11998869, 30),
    (41064827, 32),
    (571915951, 36),
    (2018982161, 38),
    (115338112823, 44),
    (415720532641, 46),
    (6041874952949, 50),
    (22103950817043, 52),
    (20825721430968213, 62),
    (77047750289886219, 64),
    (1145470055108455527, 68),
    (4274935497276922857, 70),
];

// Bits the tail's quotient ε keeps past those its correction C needs.
const AGM_TAIL_GUARD: i64 = 24;

// The fewest terms I whose remainder m Σ_(i>I) g_i u^i is at most half a unit, for m < 2^bm and
// u < 2^(-2t): under 2^(bm + 1) g_(I+1) u^(I+1), as u < 1/4 needs t >= 1. None past the table.
fn agm_tail_terms(bm: u64, t: u64) -> Option<usize> {
    if t == 0 {
        return None;
    }
    (0..=AGM_TAIL.len()).find(|&i| {
        let (n, e) = AGM_TAIL[i.min(AGM_TAIL.len() - 1)];
        2 * t * (i as u64 + 1) + e as u64 >= bm + 2 + bit_len(n)
    })
}

// ε's limbs, for a correction C < 2^cb.
fn agm_ratio_limbs(cb: i64) -> usize {
    ((cb + AGM_TAIL_GUARD).max(1) as u64).div_ceil(64) as usize
}

// Whether the tail can finish from (a, b) in at most cap terms with ε in at most ratio_max limbs,
// by bounds the tail's exact m = (a + b) / 2 and D = |a - b| / 2 meet: bits(m) in [top - 1, top]
// and bits(D) <= diff - 1, from the top limb where a and b differ.
fn agm_tail_ready(a: &[u64], b: &[u64], cap: usize, ratio_max: usize) -> bool {
    let top = bits(&a[..buf_len(a)]).max(bits(&b[..buf_len(b)]));
    let diff = (0..a.len())
        .rev()
        .find(|&i| a[i] != b[i])
        .map_or(0, |i| 64 * i as u64 + bit_len(a[i].abs_diff(b[i])));
    // |a - b| <= 1 leaves D = 0.
    if diff <= 1 {
        return true;
    }
    match agm_tail_terms(top, top.saturating_sub(diff + 1)) {
        Some(0) => true,
        Some(i) if i <= cap => agm_ratio_limbs(2 * diff as i64 - top as i64 - 1) <= ratio_max,
        _ => false,
    }
}

// x += floor(n 2^sh), which fits x.
fn add_shifted(x: &mut [u64], n: u64, sh: i64) {
    let c = if sh < 0 {
        add_prim(x, n.checked_shr(sh.unsigned_abs() as u32).unwrap_or(0))
    } else {
        let (w, v) = split_sh(sh as u64);
        let wide = (n as u128) << v;
        let parts = [wide as u64, (wide >> 64) as u64];
        add_buf(&mut x[w..], &parts[..buf_len(&parts)])
    };
    debug_assert!(!c);
}

// acc += floor((p * n) >> sh), accurate to within 1 unit (exact when sh < 64).
fn add_mul_shr_prim(acc: &mut [u64], p: &[u64], n: u64, sh: u64) {
    let pl = p.len();
    if pl == 0 || n == 0 {
        return;
    }
    let (sl, sb) = split_sh(sh);
    if sl > pl {
        return;
    }
    let mut mul_c: u64 = if sl > 0 {
        ((p[sl - 1] as u128 * n as u128) >> 64) as u64
    } else {
        0
    };
    let m = pl - sl;
    let mut prev = if sl < pl {
        let t = p[sl] as u128 * n as u128 + mul_c as u128;
        mul_c = (t >> 64) as u64;
        t as u64
    } else {
        let v = mul_c;
        mul_c = 0;
        v
    };
    let mut add_c: u64 = 0;
    for k in 0..=m {
        let next = if k < m {
            if sl + k + 1 < pl {
                let t = p[sl + k + 1] as u128 * n as u128 + mul_c as u128;
                mul_c = (t >> 64) as u64;
                t as u64
            } else {
                let v = mul_c;
                mul_c = 0;
                v
            }
        } else {
            0
        };
        let limb = if sb == 0 {
            prev
        } else {
            (prev >> sb) | (next << (64 - sb))
        };
        prev = next;
        if limb != 0 || add_c != 0 {
            let (s1, c1) = acc[k].overflowing_add(limb);
            let (s2, c2) = s1.overflowing_add(add_c);
            acc[k] = s2;
            add_c = (c1 | c2) as u64;
        }
    }
    if add_c != 0 {
        let carry = add_prim(&mut acc[m + 1..], add_c);
        debug_assert!(!carry);
    }
}

// AGM(a, b) into out, from a in out and b in g (both nonzero), as m - C with
// C = m u H(u) = D ε H(u), ε = D / m and H = Σ g_i u^(i - 1) in [1/4, 0.26). Returns its terms.
// Each value is a floor at a frame one guard past what C needs, which shrinks by 2t bits a level
// (u < 2^-2t): ε at f1 = 64 we fraction bits past 2^-t, u at f1, Horner's h_i at f1 - 2t (i - 1),
// so only ε's division and the last product D (ε H) run at C's width. When `terms >= 6` and
// `ps_bufs` (`u^2, u^3` scratch, supplied by `agm_dyn` only) is `Some`, evaluates W = u H_2(u)
// via Paterson–Stockmeyer (B = 3) in `ceil((terms - 1) / 3)` giant steps. out is within 2 units.
fn agm_tail<B: TransBackend>(
    out: &mut [u64],
    [g, d, e, u, h]: [&mut [u64]; 5],
    ps_bufs: Option<[&mut [u64]; 2]>,
) -> usize {
    let l = out.len();
    // D = |a - b| / 2 and m = lo + D = (a + b) / 2, floored alike (a ± b share a parity).
    let (b, d) = (&g[..l], &mut d[..l]);
    d.copy_from_slice(out);
    let out_lo = sub_buf(d, b);
    if out_lo {
        twos_comp(d);
    }
    shr_buf(d, 1);
    if !out_lo {
        out.copy_from_slice(b);
    }
    let c = add_buf(out, d);
    debug_assert!(!c, "m < B^l");
    let (ml, dl) = (buf_len(out), buf_len(d));
    if dl == 0 {
        return 0;
    }
    let (bm, bd) = (bits(&out[..ml]), bits(&d[..dl]));
    let t = bm - bd - 1;
    let terms = agm_tail_terms(bm, t).expect("agm_tail_ready bounds the terms");
    if terms == 0 {
        return 0;
    }
    let dv = &d[..dl];
    // ε 2^(64 we + t) < B^we, at least 64 we - 2 bits.
    let we = agm_ratio_limbs(2 * bd as i64 - bm as i64);
    let e = &mut e[..we];
    B::ratio(dv, &out[..ml], -(t as i64), e);
    let f1 = 64 * we as u64;
    // ε from the limbs u and ε W read: each one below costs under a unit.
    let ke = ((2 * t).saturating_sub(1) / 64).min(we as u64 - 1) as usize;
    let ev = &e[ke..buf_len(e)];
    let (mut cur, mut nxt) = (g, h);
    // W = u h_2 at f1 in cur[..cl], for I >= 2.
    let mut cl = 0;
    if terms >= 2 {
        // U = u 2^f1 < 2^(f1 - 2t).
        sqr_shr::<B>(ev, f1 + 2 * t - 128 * ke as u64, &mut u[..we]);
        let ul = buf_len(&u[..we]);
        if terms >= 6 {
            if let Some([u2, u3]) = ps_bufs {
                // Paterson–Stockmeyer (B = 3): W = Σ_{b=0}^{K-1} Q_b(u) * (u^3)^b where
                // Q_b(u) = g_{3b+2} u + g_{3b+3} u^2 + g_{3b+4} u^3, evaluated at shrinking
                // frames f_b = f1 - 6 t b.
                let ku2 = ((2 * t).saturating_sub(4) / 64) as usize;
                let u2l = if 4 * t >= f1 || ku2 >= ul {
                    0
                } else {
                    sqr_shr::<B>(&u[ku2..ul], f1 - 128 * ku2 as u64, &mut u2[..we])
                };
                let ku3 = ((4 * t).saturating_sub(4) / 64) as usize;
                let ku2_3 = ku2;
                let u3l = if 6 * t >= f1 || ku3 >= ul || ku2_3 >= u2l {
                    0
                } else {
                    mul_shr::<B>(
                        &u[ku3..ul],
                        &u2[ku2_3..u2l],
                        f1 - 64 * (ku3 + ku2_3) as u64,
                        &mut u3[..we],
                    )
                };
                let pows: [&[u64]; 3] = [&u[..ul], &u2[..u2l], &u3[..u3l]];
                let add_block = |acc: &mut [u64], b: usize| {
                    let base_sh = 6 * t * b as u64;
                    for (r, &p) in pows.iter().enumerate() {
                        let i = 3 * b + 2 + r;
                        if i <= terms {
                            let (ni, ei) = AGM_TAIL[i - 1];
                            add_mul_shr_prim(acc, p, ni, base_sh + ei as u64);
                        }
                    }
                };
                let num_blocks = (terms - 1).div_ceil(3);
                let top_b = num_blocks - 1;
                let top_ol = (f1 - 6 * t * top_b as u64).div_ceil(64) as usize;
                cur[..top_ol].fill(0);
                add_block(&mut cur[..top_ol], top_b);
                cl = buf_len(&cur[..top_ol]);
                for b in (0..top_b).rev() {
                    let fb = f1 - 6 * t * b as u64;
                    let ol = fb.div_ceil(64) as usize;
                    let ku = ((6 * t * b as u64) / 64) as usize;
                    if ku >= u3l || cl == 0 {
                        nxt[..ol].fill(0);
                    } else {
                        let sh = f1 - 6 * t - 64 * ku as u64;
                        mul_shr::<B>(&u3[ku..u3l], &cur[..cl], sh, &mut nxt[..ol]);
                    }
                    add_block(&mut nxt[..ol], b);
                    cl = buf_len(&nxt[..ol]);
                    core::mem::swap(&mut cur, &mut nxt);
                }
            } else {
                // Static / no-extra-scratch fallback: plain Horner.
                cl = agm_tail_horner::<B>(terms, t, f1, &u[..ul], &mut cur, &mut nxt);
            }
        } else {
            cl = agm_tail_horner::<B>(terms, t, f1, &u[..ul], &mut cur, &mut nxt);
        }
    }
    // V = ε H 2^(64 we + t) = ε / 4 + ε W, in u.
    let v = &mut u[..we];
    mul_shr::<B>(ev, &cur[..cl], f1 - 64 * ke as u64, v);
    shr_buf(e, 2);
    let c = add_buf(v, e);
    debug_assert!(!c);
    let vl = buf_len(v);
    // Y = C 2^64 from D's limbs at and above C's (the dropped ones cost under 2^-10 units).
    let kd = (t.saturating_sub(9) / 64) as usize;
    let y = &mut cur[..l + 2];
    mul_shr::<B>(&dv[kd..], &v[..vl], f1 + t - 64 - 64 * kd as u64, y);
    let y = &y[1..];
    let b = sub_buf(out, &y[..buf_len(y)]);
    debug_assert!(!b, "C < m");
    terms
}

fn agm_tail_horner<'a, B: TransBackend>(
    terms: usize,
    t: u64,
    f1: u64,
    u: &[u64],
    cur: &mut &'a mut [u64],
    nxt: &mut &'a mut [u64],
) -> usize {
    let ul = u.len();
    // h_I = g_I, then h_i = g_i + u h_(i+1) at f_i = f1 - 2t (i - 1), ending at W.
    let level = |i: usize| f1 - 2 * t * (i as u64 - 1);
    let place = |x: &mut [u64], i: usize| {
        let (n, ei) = AGM_TAIL[i - 1];
        add_shifted(x, n, level(i) as i64 - ei as i64);
    };
    let top = level(terms).div_ceil(64) as usize;
    cur[..top].fill(0);
    place(&mut cur[..top], terms);
    let mut cl = buf_len(&cur[..top]);
    for i in (1..terms).rev() {
        // u's limbs below level i's frame cost under a unit there.
        let ku = ((2 * t * (i as u64 - 1)) / 64) as usize;
        let ol = level(i).div_ceil(64) as usize;
        let sh = f1 - 2 * t - 64 * ku as u64;
        mul_shr::<B>(&u[ku..ul], &cur[..cl], sh, &mut nxt[..ol]);
        if i > 1 {
            place(&mut nxt[..ol], i);
        }
        cl = buf_len(&nxt[..ol]);
        core::mem::swap(cur, nxt);
    }
    cl
}

// In-place `a = (a + b) >> 1` with exact carry shifted into the top bit, via fused `avg_asm`.
#[inline(always)]
fn avg_in_place(a: &mut [u64], b: &[u64]) {
    debug_assert_eq!(a.len(), b.len());
    if !a.is_empty() {
        let ap = a.as_mut_ptr();
        // SAFETY: `a` and `b` are disjoint slices of equal length >= 1; deriving both `out` and
        // `a` from `ap` keeps a single `SharedReadWrite` provenance for alias-safe `avg_asm`.
        unsafe { avg_asm(ap, ap, b.as_ptr(), a.len()) };
    }
}

// The limit of a and b's AGM at out's scale (zero-extended), within a few units: means until the
// closed-form tail needs at most cap terms (or ε would pass ratio_max limbs), then the tail. Each
// mean is within a unit, but a unit in b_k < a_k costs about a_k / b_k units of the result. After
// the first root, the working frame narrows as a_k / b_k shrinks (keeping >= 128 bits of margin
// below step 1's sensitivity). Once a_k / b_k < 4 (on frames >= 6 limbs), carried squares keep
// A_k = (a_k B)^2 and B_k = (b_k B)^2 in idle [e, u] buffers with 1 guard limb on (a_k, b_k),
// replacing each hi_mul(a_k, b_k) with a single hi_sqr(a_{k+1}). Returns (roots, tail terms).
fn agm_core<B: TransBackend>(
    a: &[u64],
    b: &[u64],
    cap: usize,
    out: &mut [u64],
    bufs: [&mut [u64]; 5],
    ps_bufs: Option<[&mut [u64]; 2]>,
    ratio_max: usize,
) -> (usize, usize) {
    let l = out.len();
    assert!(
        a.len() <= l && b.len() <= l,
        "the AGM's inputs must fit its output"
    );
    let [g, prod, e, u, h] = bufs.map(|x| &mut x[..l + 2]);
    out[..a.len()].copy_from_slice(a);
    out[a.len()..].fill(0);
    g[..b.len()].copy_from_slice(b);
    g[b.len()..].fill(0);
    // AGM(x, 0) = 0, which halving would take 64 l steps to reach.
    if buf_len(out) == 0 || buf_len(&g[..l]) == 0 {
        out.fill(0);
        return (0, 0);
    }
    // Halving log2(a / b), then doubling the gap.
    let most = 2 * bit_len(64 * l as u64) as usize + 16;
    let mut roots = 0;
    let mut drop = 0usize;
    let mut earned_bits = 0u64;
    let mut carried_la = 0usize;

    while !agm_tail_ready(&out[drop..l], &g[drop..l], cap, ratio_max) {
        debug_assert!(roots < most, "the AGM takes O(log P) steps");
        let (mut la, mut lg) = (buf_len(&out[drop..l]), buf_len(&g[drop..l]));
        // Narrow frame using sensitivity drop ALREADY earned by earlier steps (1..roots-1),
        // keeping >= 128 bits of margin below step 1's sensitivity before truncating (a_k, b_k).
        let target_drop = (earned_bits.saturating_sub(128) / 64) as usize;
        if target_drop > drop {
            let delta = (target_drop - drop)
                .min(lg.saturating_sub(3))
                .min(l.saturating_sub(drop + 4));
            if delta > 0 {
                drop += delta;
                (la, lg) = (buf_len(&out[drop..l]), buf_len(&g[drop..l]));
            }
        }
        let (ba, bg) = (bits(&out[drop..drop + la]), bits(&g[drop..drop + lg]));
        let d_bits = ba.abs_diff(bg);
        let cur_la = la.max(lg);
        // Once a_k / b_k < 4 (|bits(a) - bits(b)| <= 1) on >= 6 limbs, switch to carried squares
        // with 1 guard limb (a_k * B in h[..w], b_k * B in g[..w], A_k in e[..h0], B_k in u[..h0]).
        if d_bits <= 1 && cur_la >= 6 {
            let w = cur_la + 1;
            let h0 = w + 1;
            let sq_drop = cur_la;
            let sh_bits = 64 * sq_drop as u64;
            let sqrt_carried = |prod: &mut [u64], g: &mut [u64]| {
                let hl = buf_len(&prod[..h0]);
                let t = sq_drop + hl;
                let sl = t.div_ceil(2);
                // sqrt_approx requires x.len() > sl; zero-pad low limbs when hl <= sl (exact,
                // since padding by `pad` cancels in `2 * sl - (hl + pad)`).
                let x_len = if hl <= sl {
                    let pad = sl + 1 - hl;
                    debug_assert!(sl + 1 <= h0);
                    prod.copy_within(0..hl, pad);
                    prod[..pad].fill(0);
                    sl + 1
                } else {
                    hl
                };
                B::sqrt(&mut prod[..x_len], &mut g[..sl]);
                if t % 2 == 1 {
                    shr_buf(&mut g[..sl], 32);
                }
                g[sl..w].fill(0);
            };
            // Transition step: m = (a + b) / 2, d = |a - b| / 2 (both exact with 1 guard limb),
            // A_1 = m^2, B_1 = m^2 - d^2 = a * b. Symmetric in (a, b).
            h[0] = 0;
            h[1..w].copy_from_slice(&out[drop..drop + cur_la]);
            e[0] = 0;
            e[1..w].copy_from_slice(&g[drop..drop + cur_la]);
            g[..w].copy_from_slice(&h[..w]);
            if sub_buf(&mut g[..w], &e[..w]) {
                twos_comp(&mut g[..w]);
            }
            shr_buf(&mut g[..w], 1);
            avg_in_place(&mut h[..w], &e[..w]);
            let mh = buf_len(&h[..w]);
            sqr_shr::<B>(&h[..mh], sh_bits, &mut prod[..h0]);
            let dl = buf_len(&g[..w]);
            if dl == 0 {
                u[..h0].fill(0);
            } else {
                sqr_shr::<B>(&g[..dl], sh_bits, &mut u[..h0]);
            }
            e[..h0].copy_from_slice(&prod[..h0]);
            let borrow = sub_buf(&mut prod[..h0], &u[..h0]);
            debug_assert!(!borrow, "m >= d => m^2 >= d^2");
            u[..h0].copy_from_slice(&prod[..h0]);
            sqrt_carried(prod, g);
            roots += 1;

            // Steady-state carried-squares loop: 1 hi_sqr(a_{k+1}) per iteration.
            while !agm_tail_ready(&h[1..w], &g[1..w], cap, ratio_max) {
                debug_assert!(roots < most, "the AGM takes O(log P) steps");
                roots += 1;
                avg_in_place(&mut h[..w], &g[..w]);
                let mh = buf_len(&h[..w]);
                sqr_shr::<B>(&h[..mh], sh_bits, &mut prod[..h0]);
                // avg = (A_k + B_k) / 2 in u[..h0]
                avg_in_place(&mut u[..h0], &e[..h0]);
                // A_{k+1} = M_k in e[..h0], B_{k+1} = 2 M_k - avg in prod[..h0] and u[..h0]
                e[..h0].copy_from_slice(&prod[..h0]);
                let m_carry = shl_buf(&mut prod[..h0], 1);
                let borrow = sub_buf(&mut prod[..h0], &u[..h0]);
                debug_assert_eq!(m_carry, borrow as u64);
                u[..h0].copy_from_slice(&prod[..h0]);
                sqrt_carried(prod, g);
            }
            carried_la = cur_la;
            break;
        }

        // Record step j >= 1's sensitivity drop for the NEXT pair (a_{j+1}, b_{j+1}) produced below.
        if roots >= 1 && d_bits >= 3 {
            earned_bits = earned_bits.saturating_add((d_bits - 3) / 2);
        }
        roots += 1;
        let cur_l = l - drop;
        let (a_s, g_s) = (&mut out[drop..l], &mut g[drop..l]);
        // The larger operand first, so swapped inputs make the same products.
        let (x, y) = (&a_s[..la], &g_s[..lg]);
        let (x, y) = if cmp_buf(x, y) == Ordering::Less {
            (y, x)
        } else {
            (x, y)
        };
        let t0 = la + lg;
        let h0 = t0.min(t0.div_ceil(2) + 2);
        prod[h0 - 1] = B::hi_mul(x, y, &mut prod[..h0 - 1]);
        let hl = buf_len(&prod[..h0]);
        let t = t0 - h0 + hl;
        avg_in_place(a_s, g_s);
        // x B^(2 sl - hl): the dropped limbs, and for an odd t one more, whose 2^32 the shift
        // removes exactly, as ⌊⌊√(p B)⌋ / 2^32⌋ = ⌊√p⌋.
        let sl = t.div_ceil(2);
        B::sqrt(&mut prod[..hl], &mut g_s[..sl]);
        if t % 2 == 1 {
            shr_buf(&mut g_s[..sl], 32);
        }
        g_s[sl..cur_l].fill(0);
    }

    let cur_l = l - drop;
    if carried_la > 0 {
        out[drop..drop + carried_la].copy_from_slice(&h[1..=carried_la]);
        out[drop + carried_la..l].fill(0);
        g.copy_within(1..=carried_la, 0);
        g[carried_la..cur_l].fill(0);
    } else if drop > 0 {
        g.copy_within(drop..l, 0);
    }
    if drop > 0 {
        out[..drop].fill(0);
    }
    (
        roots,
        agm_tail::<B>(&mut out[drop..l], [g, prod, e, u, h], ps_bufs),
    )
}

// AGM(a, b) at out's scale: the tail from agm.dyn_tail_terms terms.
#[cfg(feature = "std")]
pub fn agm_dyn(a: &[u64], b: &[u64], out: &mut [u64]) {
    agm_dyn_at(a, b, k::agm::dyn_tail_terms(), out);
}

// agm_dyn with the tail from at most max_terms terms (any cap past AGM_TAIL's 19 acts as 19),
// returning (roots, tail terms).
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn agm_dyn_at(a: &[u64], b: &[u64], max_terms: usize, out: &mut [u64]) -> (usize, usize) {
    let l = out.len();
    if max_terms >= 6 {
        let mut scratch = DynScratch::acquire_for(7 * (l + 2));
        let [g, prod, e, u, h, u2, u3] = scratch.get_splits_init([l + 2; 7]);
        agm_core::<Dyn>(
            a,
            b,
            max_terms,
            out,
            [g, prod, e, u, h],
            Some([u2, u3]),
            usize::MAX,
        )
    } else {
        let mut scratch = DynScratch::acquire_for(5 * (l + 2));
        let bufs = scratch.get_splits_init([l + 2; 5]);
        agm_core::<Dyn>(a, b, max_terms, out, bufs, None, usize::MAX)
    }
}

// Needs N >= out.len() + 2, checked before any input.
pub fn agm_static<const N: usize>(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
) -> Result<(), CapacityError> {
    agm_static_at::<N>(a, b, k::agm::static_tail_terms(), out).map(|_| ())
}

// agm_static's agm_dyn_at. The tail waits a step while its quotient wouldn't fit N, which only
// frames of a few limbs reach.
#[doc(hidden)]
pub fn agm_static_at<const N: usize>(
    a: &[u64],
    b: &[u64],
    max_terms: usize,
    out: &mut [u64],
) -> Result<(usize, usize), CapacityError> {
    capacity::<N>(out.len() + 2)?;
    let l = out.len();
    let mut bufs = StaticScratch::<N, 5>::new();
    Ok(agm_core::<Static<N>>(
        a,
        b,
        max_terms,
        out,
        bufs.get_splits_uninit([l + 2; 5]).map(init_zero),
        None,
        // ratio_to_fraction_static's out.len() + 2 <= N.
        N - 2,
    ))
}

// The theta–AGM logarithm (docs/ln_agm.md), with q = X 2^-shift, so no reciprocal:
// ln X = c ln 2 - π / (4 AGM(θ2(q⁴)², θ3(q⁴)²)), c = shift + 64b for X = x 2^(64b).

// Whether the AGM beats the series at P = 64 o bits. Per M(P) the series costs about
// log2(P / max(λ, j0))², λ = δ's lead and j0 = A log2 P, and the AGM about
// κ (1 + w / P) log2(P + w), w = λ when it widens. κ ties them at the cutoff for a generic X,
// on one thread; below it the AGM never wins.
pub(crate) fn agm_wins(
    o: usize,
    lead: Option<u64>,
    cancels: bool,
    sqrt_a: f64,
    cutoff: usize,
) -> bool {
    let cutoff = cutoff.max(1);
    let Some(lead) = lead.filter(|_| o >= cutoff) else {
        return false;
    };
    let series = |p: f64, lam: f64| {
        let j0 = (sqrt_a * fmath::log2(p)).max(1.0);
        let rounds = fmath::log2(p / lam.max(j0)).max(0.0);
        rounds * rounds
    };
    let ps = 64.0 * cutoff as f64;
    let (p, lam) = (64.0 * o as f64, lead as f64);
    let w = if cancels { lam } else { 0.0 };
    // As ratios, so the cutoff compares equal terms.
    series(p, lam) / ((1.0 + w / p) * fmath::log2(p + w)) >= series(ps, 0.0) / fmath::log2(ps)
}

// (f, k, (l, g)): T's and ln X's f fraction limbs (more past the cancellation for X in [1/2, 2)),
// each buffer's k limbs, q's lead l from θ3's tail at p = 64 (f + 1) bits, and the AGM's g
// fraction limbs, l bits past p for b1 ~ 2q. No (l, g) for X = 2^e.
fn agm_frame(
    lead: Option<u64>,
    cancels: bool,
    o: usize,
    terms: usize,
) -> (usize, usize, Option<(u64, usize)>) {
    let Some(lead) = lead else {
        return (o + 1, o + 4, None);
    };
    let f = ln_agm_f(o, lead, cancels);
    let (l, g) = ln_agm_lg(f, terms);
    (f, g + 2, Some((l, g)))
}

// The AGM's first step from θ2 and θ3, both times 2^(64 g) (θ3 in g + 1 limbs, and scratch
// here): b1 = θ2 θ3 into g limbs and a1 = (θ2² + θ3²) / 2 into g + 1.
type AgmFirst = fn(&[u64], &mut [u64], &mut [u64], &mut [u64]);

// The step by two high products: θ2 θ3, and (θ2 + θ3)² / 2 less it (via a high square).
fn agm_first_by<B: TransBackend>(th2: &[u64], th3: &mut [u64], b1: &mut [u64], s: &mut [u64]) {
    let g = b1.len();
    mul_shr::<B>(th2, th3, 64 * g as u64, b1);
    add_buf(th3, th2);
    sqr_shr::<B>(th3, 64 * g as u64, s);
    shr_buf(s, 1);
    sub_buf(s, b1);
}

// θ2 θ3 and θ2² + θ3² as one batch reads them.
#[cfg(feature = "std")]
pub(crate) const AGM_FIRST: [Form<2>; 2] = [
    Form::zero().with::<0, 1>(Coef::ONE),
    Form::zero().with::<0, 0>(Coef::ONE).with::<1, 1>(Coef::ONE),
];

#[cfg(feature = "std")]
fn agm_first_dyn_at(th2: &[u64], th3: &mut [u64], b1: &mut [u64], s: &mut [u64], cutoff: usize) {
    let g = b1.len();
    if th2.is_empty() || th3.len() < cutoff || batch_floored(th3.len(), 3, 4) {
        return agm_first_by::<Dyn>(th2, th3, b1, s);
    }
    let full = batch_out_lens(&[th2, &*th3], &AGM_FIRST);
    let sizes = full.map(|n| n - g);
    let mut guard = DynScratch::acquire_for(sizes[0] + sizes[1]);
    let [w0, w1] = guard.get_splits_init(sizes);
    batch_mul_dyn([th2, &*th3], &AGM_FIRST, [&mut *w0, &mut *w1]);
    // θ2 θ3 < 1: the window's limb past b1 is zero.
    shr_window(full[0], 64 * g as u64, w0, b1);
    // θ2² + θ3² < 4: its half is in s's g + 1 limbs.
    shr_buf(w1, 1);
    s.copy_from_slice(&w1[..g + 1]);
    debug_assert!(w1[g + 1..].iter().all(|&l| l == 0), "θ2² + θ3² < 4");
}

// The dynamic step. From `ln.dyn_agm_first_batch` (and past the batch dispatcher's floor) its two
// outputs are one batch of the two inputs, four transforms where the two products take six, each a
// window from limb g up: θ2 θ3, and θ2² + θ3², whose half is a1 with no θ2 + θ3 to form and
// nothing to take off. Each is within a unit under its value. Under the cutoff/floor, one high
// product and one high square (`agm_first_by`).
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn agm_first_dyn(th2: &[u64], th3: &mut [u64], b1: &mut [u64], s: &mut [u64]) {
    agm_first_dyn_at(th2, th3, b1, s, k::ln::dyn_agm_first_batch());
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn agm_first_dyn_cutoff_for_test(
    th2: &[u64],
    th3: &mut [u64],
    b1: &mut [u64],
    s: &mut [u64],
    cutoff: usize,
) {
    agm_first_dyn_at(th2, th3, b1, s, cutoff);
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn agm_first_static_for_test<const N: usize>(
    th2: &[u64],
    th3: &mut [u64],
    b1: &mut [u64],
    s: &mut [u64],
) {
    agm_first_by::<Static<N>>(th2, th3, b1, s);
}

// ln X = c ln 2 - T into out, each buffer k limbs.
fn ln_agm_core(
    nx: &LnNorm,
    (f, frame): (usize, Option<(u64, usize)>),
    out: &mut [u64],
    [a, b, c, d]: [&mut [u64]; 4],
    theta: fn(&[u64], u64, &mut [u64], &mut [u64]) -> usize,
    (first, agm): (AgmFirst, fn(&[u64], &[u64], &mut [u64])),
    (pi, ln2, ratio): (fn(&mut [u64]), fn(&mut [u64]), Ratio),
) -> (i64, bool) {
    let x = nx.x;
    let cl = match frame {
        // X = 1
        None if nx.e == 0 => {
            out.fill(0);
            return (0, false);
        }
        None => {
            c[..f + 2].fill(0);
            nx.e
        }
        Some((l, g)) => {
            // θ2 and θ3, both times 2^(64 g).
            let z = ((l - 2) / 64) as usize;
            let (th2, th3) = (&mut a[..g - z], &mut b[..g + 1]);
            let zt = theta(x, bits(x) + l, th2, th3);
            debug_assert_eq!(zt, z);
            let th2 = &th2[..buf_len(th2)];
            // The AGM's first step is free of a root: b1 = θ2 θ3 and a1 = (θ2² + θ3²) / 2.
            let (b1, s) = (&mut c[..g], &mut d[..g + 1]);
            first(th2, th3, b1, s);
            // M = AGM(a1, b1), which stops on its own gap.
            let mm = &mut a[..g];
            agm(&s[..g], b1, mm);
            // T = π / (4M), its integer part on top.
            let pb = &mut b[..f + 2];
            pi(pb);
            let t = &mut c[..f + 2];
            t[f + 1] = 0;
            ratio(
                pb,
                &mm[..buf_len(mm)],
                64 * (f as i64 + 2 - g as i64) + 2,
                &mut t[..f + 1],
            );
            nx.e + 1 + l as i128
        }
    };
    ln2_combine(cl, false, &mut c[..f + 2], d, ln2, out)
}

#[cfg(feature = "std")]
fn ln_agm_dyn_norm<const T: usize>(nx: &LnNorm, lead: Option<u64>, out: &mut [u64]) -> (i64, bool) {
    let (f, k, frame) = agm_frame(lead, nx.cancels(), out.len(), T);
    let mut scratch = DynScratch::acquire_for(4 * k);
    ln_agm_core(
        nx,
        (f, frame),
        out,
        scratch.get_splits_init([k; 4]),
        theta_dyn::<T>,
        (agm_first_dyn, agm_dyn),
        (pi_dyn, ln2_dyn, ratio_to_fraction_dyn),
    )
}

// ln_dyn through the theta–AGM logarithm with T theta terms.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ln_agm_dyn_at<const T: usize>(
    x: &[u64],
    m: i64,
    out: &mut [u64],
) -> Result<(i64, bool), LnError> {
    let nx = LnNorm::new(x, m).ok_or(LnError::Zero)?;
    if out.is_empty() {
        return Ok((0, false));
    }
    Ok(ln_agm_dyn_norm::<T>(&nx, nx.lead(), out))
}

#[inline(never)]
fn ln_agm_static_norm<const N: usize, const T: usize>(
    nx: &LnNorm,
    lead: Option<u64>,
    out: &mut [u64],
) -> Result<(i64, bool), CapacityError> {
    let (f, k, frame) = agm_frame(lead, nx.cancels(), out.len(), T);
    capacity::<N>(k)?;
    let mut bufs = StaticScratch::<N, 4>::new();
    Ok(ln_agm_core(
        nx,
        (f, frame),
        out,
        bufs.get_splits_uninit([k; 4]).map(init_zero),
        |x, s, a, b| theta_static::<N, T>(x, s, a, b).expect("ln_agm checks N"),
        (agm_first_by::<Static<N>>, |a, b, o| {
            agm_static::<N>(a, b, o).expect("ln_agm checks N")
        }),
        (
            |o| pi_static::<N>(o).expect("ln_agm checks N"),
            |o| ln2_static_unguarded::<N>(o).expect("ln_agm checks N"),
            ratio_to_fraction_static::<N>,
        ),
    ))
}

// N is checked once X sets the frame, before out is touched.
#[doc(hidden)]
#[inline(never)]
pub fn ln_agm_static_at<const N: usize, const T: usize>(
    x: &[u64],
    m: i64,
    out: &mut [u64],
) -> Result<(i64, bool), LnError> {
    let nx = LnNorm::new(x, m).ok_or(LnError::Zero)?;
    if out.is_empty() {
        return Ok((0, false));
    }
    Ok(ln_agm_static_norm::<N, T>(&nx, nx.lead(), out)?)
}
