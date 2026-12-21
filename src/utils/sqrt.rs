use crate::tuning::k;
#[cfg(feature = "std")]
use crate::utils::div::{div_carry_dyn, div_dyn, div_rem_carry_dyn, div_rem_dyn, RcpCarry};
#[cfg(feature = "std")]
use crate::utils::mul::{bnm1_size, sqr_dyn, sqr_mod_bnm1_dyn};
#[cfg(feature = "std")]
use crate::utils::utils::{canon_mod_bnm1, fold_mod_bnm1, inc_buf, sub_mod_bnm1};
#[cfg(feature = "std")]
use crate::utils::DynScratch;
use crate::utils::{
    div::{div_3_2_limb, div_rem_static, div_static, reciprocal_2_1, reciprocal_3_2_from_2_1},
    init_zero,
    mul::sqr_static,
    rows_dispatch,
    utils::{
        add_buf, add_mul, add_prim, buf_len, cmp_buf, combine_u64, dec_buf, shl_buf, shr_buf,
        sub_buf, sub_prim,
    },
    Rows, StaticScratch,
};

// x -= q_sqr; if that went negative, moves the remainder from s to s - 1 (rem + 2s - 1) and returns
// true, for the caller to decrement s.
#[inline]
pub fn correct_sqrt(x: &mut [u64], s: &[u64], q_sqr: &[u64]) -> bool {
    let negative = sub_buf(x, q_sqr);
    if negative {
        add_buf(x, s);
        add_buf(x, s);
        dec_buf(x);
    }
    negative
}

/// Computes `floor(sqrt(x * B^(2 * s.len() - x.len())))`, where `B = 2^64`, leaving the remainder in
/// `x`. `x` must be normalized, with `s.len() < x.len() <= 2 * s.len()`.
pub fn binom_sqrt_core(x: &mut [u64], s: &mut [u64]) {
    if s.is_empty() {
        return;
    }
    debug_assert!(x.len() > s.len());
    debug_assert!(2 * s.len() >= x.len());
    debug_assert!(x.last().copied().unwrap() >= (1 << 62));

    let (x_len, s_len) = (x.len(), s.len());
    let top = combine_u64(x[x_len - 2], x[x_len - 1]);
    let s_hi = top.isqrt();
    let rem = top - s_hi * s_hi;
    if s_len == 1 {
        s[0] = s_hi as u64;
        x[0] = rem as u64;
        x[1] = (rem >> 64) as u64;
        return;
    }

    // The second root limb from the next two x limbs (the lower one zero if x has only three).
    let s_hi_u64 = s_hi as u64;
    let v1 = reciprocal_2_1(s_hi_u64);
    let a1 = x[x_len - 3];
    let (mut s_lo, u) = if rem == 2 * s_hi {
        (u64::MAX, 2 * s_hi + a1 as u128)
    } else {
        let half = (rem << 63) | (a1 as u128 >> 1);
        let (q, r) = div_2_1_limb(half, s_hi_u64, v1);
        (q, ((r as u128) << 1) | (a1 & 1) as u128)
    };
    let a0 = if x_len > 3 { x[x_len - 4] } else { 0 };
    let s_lo_sqr = s_lo as u128 * s_lo as u128;
    let low = combine_u64(a0, u as u64);
    let (mut low, borrow) = low.overflowing_sub(s_lo_sqr);
    let (mut high, negative) = ((u >> 64) as u64).overflowing_sub(borrow as u64);
    if negative {
        s_lo -= 1;
        // Move remainder from (s_hi, s_lo_old) to (s_hi, s_lo_new): rem += 2 * new_root + 1.
        let root = combine_u64(s_lo, s_hi_u64);
        let correction = (root << 1) | 1;
        let (next, carry) = low.overflowing_add(correction);
        low = next;
        high = high
            .wrapping_add((root >> 127) as u64)
            .wrapping_add(carry as u64);
    }
    s[s_len - 2] = s_lo;
    s[s_len - 1] = s_hi_u64;
    let x_start = x_len.saturating_sub(4);
    x[x_len - 1] = 0;
    x[x_start] = low as u64;
    x[x_start + 1] = (low >> 64) as u64;
    x[x_start + 2] = high;
    if s_len == 2 {
        return;
    }

    // The same for every root limb, as s's top two limbs don't change.
    let v = reciprocal_3_2_from_2_1(s_hi_u64, s_lo, v1);
    binom_sqrt_loop(x, s, x_start, s_hi_u64, s_lo, v);
}

// Möller & Granlund algorithm 4: `(u / d, u % d)` for normalized `d >= 2^63`,
// `v = reciprocal_2_1(d)`, and `(u >> 64) < d`.
#[inline(always)]
fn div_2_1_limb(u: u128, d: u64, v: u64) -> (u64, u64) {
    let u1 = (u >> 64) as u64;
    let u0 = u as u64;
    debug_assert!(d >> 63 == 1 && u1 < d);
    let qq0 = (v as u128 * u1 as u128).wrapping_add(u);
    let mut q = ((qq0 >> 64) as u64).wrapping_add(1);
    let q0 = qq0 as u64;
    let mut r = u0.wrapping_sub(q.wrapping_mul(d));
    if r > q0 {
        q = q.wrapping_sub(1);
        r = r.wrapping_add(d);
    }
    if r >= d {
        q = q.wrapping_add(1);
        r = r.wrapping_sub(d);
    }
    debug_assert!(r < d);
    debug_assert_eq!(q as u128 * d as u128 + r as u128, u);
    (q, r)
}

// Compares `rem` (length `root.len() + 1`) >= `root` (whose top limb is `s_hi`).
#[inline(always)]
fn rem_ge_root(rem: &[u64], root: &[u64], s_hi: u64) -> bool {
    let m = root.len();
    debug_assert_eq!(rem.len(), m + 1);
    debug_assert_eq!(root[m - 1], s_hi);
    if rem[m] != 0 {
        return true;
    }
    let top = rem[m - 1];
    if top != s_hi {
        return top > s_hi;
    }
    rem[..m - 1]
        .iter()
        .rev()
        .cmp(root[..m - 1].iter().rev())
        .is_ge()
}

// One even-quotient division step for `binom_sqrt_core` when `c != 2`: computes
// `t_even = floor(rem / root) & !1`, updates `rem <- rem - t_even * root` (which fits in
// `rem`'s `root.len() + 1` limbs since `0 <= rem' < 2 * root < 2 * B^n`), and returns
// `t_even >> 1`. Forcing `t` even before `K::sub` eliminates the ~50% odd-`t` `add_buf` pass.
#[inline(always)]
fn binom_knuth_step<K: Rows>(rem: &mut [u64], root: &[u64], d1: u64, d0: u64, v: u64) -> u64 {
    let n = root.len();
    debug_assert!(n >= 2);
    debug_assert_eq!(rem.len(), n + 1);
    let (n2, n1, n0) = (rem[n], rem[n - 1], rem[n - 2]);
    debug_assert!(n2 < d1 || (n2 == d1 && n1 <= d0));

    if n == 2 {
        debug_assert!(n2 < d1 || n1 < d0);
        let (t, mut r1, mut r0) = div_3_2_limb(n2, n1, n0, d1, d0, v);
        let mut r2 = 0u64;
        if t & 1 != 0 {
            let (s0, c0) = r0.overflowing_add(d0);
            let (s1, c1) = r1.overflowing_add(d1);
            let (s1, c2) = s1.overflowing_add(c0 as u64);
            r0 = s0;
            r1 = s1;
            r2 = (c1 | c2) as u64;
        }
        rem[0] = r0;
        rem[1] = r1;
        rem[2] = r2;
        return t >> 1;
    }

    if n2 == d1 && n1 == d0 {
        // Exact quotient is `B - 1` (odd), so `t_even = B - 2 = u64::MAX - 1`.
        let (win, of) = rem.split_at_mut(n);
        let borrow = unsafe { K::sub(u64::MAX - 1, root, win) };
        debug_assert!(n2 >= borrow && n2 - borrow <= 1);
        of[0] = n2 - borrow;
        return u64::MAX >> 1;
    }

    let (mut t, mut r1, mut r0) = div_3_2_limb(n2, n1, n0, d1, d0, v);
    let mut r2 = 0u64;
    if t & 1 != 0 {
        t -= 1;
        let (s0, c0) = r0.overflowing_add(d0);
        let (s1, c1) = r1.overflowing_add(d1);
        let (s1, c2) = s1.overflowing_add(c0 as u64);
        r0 = s0;
        r1 = s1;
        r2 = (c1 | c2) as u64;
    }
    let cy = {
        let lo = &mut rem[..n - 2];
        unsafe { K::sub(t, &root[..n - 2], lo) }
    };
    let (r0, b0) = r0.overflowing_sub(cy);
    let (r1, b1) = r1.overflowing_sub(b0 as u64);
    let (r2, b2) = r2.overflowing_sub(b1 as u64);
    rem[n - 2] = r0;
    rem[n - 1] = r1;
    rem[n] = r2;
    if b2 {
        // Rare (~1/B^2): `div_3_2_limb` overestimated an odd `t_true` by 1, so `t = t_true + 1`
        // was even and subtracting `t * root` borrowed; step down by 2 to `t_true - 1`.
        debug_assert!(t >= 2);
        t -= 2;
        add_buf(rem, root);
        add_buf(rem, root);
    }
    t >> 1
}

rows_dispatch!(
    fn binom_sqrt_loop(
        x: &mut [u64],
        s: &mut [u64],
        x_start: usize,
        s_hi: u64,
        s_lo: u64,
        v: u64,
    ) = binom_sqrt_loop_rows
);

#[inline(always)]
fn binom_sqrt_loop_rows<K: Rows>(
    x: &mut [u64],
    s: &mut [u64],
    mut x_start: usize,
    s_hi: u64,
    s_lo: u64,
    v: u64,
) {
    let (x_len, s_len) = (x.len(), s.len());
    let mut x_end = x_start + 3;
    let mut j = s_len - 2;
    while j > 0 {
        let mut c = 0u64;
        while rem_ge_root(&x[x_start..x_end], &s[j..], s_hi) {
            sub_buf(&mut x[x_start..x_end], &s[j..]);
            c += 1;
        }
        x_end -= 1;
        if x_start < 2 {
            let shift = (2 * j - x_start).min(x_len - x_end);
            x.copy_within(..x_end, shift);
            x[..shift].fill(0);
            x_start += shift;
            x_end += shift;
        }
        j -= 1;
        x_start -= 2;
        let (rem, root) = (&mut x[x_start + 1..x_end], &s[j + 1..]);
        let q = if c == 2 {
            debug_assert!(rem[1..].iter().all(|&limb| limb == 0));
            add_buf(rem, root);
            add_buf(rem, root);
            u64::MAX
        } else {
            (c << 63) | binom_knuth_step::<K>(rem, root, s_hi, s_lo, v)
        };
        s[j] = q;
        let q_sqr = q as u128 * q as u128;
        let rem_full = &mut x[x_start..x_end];
        let low = combine_u64(rem_full[0], rem_full[1]);
        let (diff, borrow) = low.overflowing_sub(q_sqr);
        rem_full[0] = diff as u64;
        rem_full[1] = (diff >> 64) as u64;
        if borrow {
            if rem_full[2] != 0 {
                rem_full[2] -= 1;
            } else {
                rem_full[2] = u64::MAX;
                if dec_buf(&mut rem_full[3..]) {
                    add_buf(rem_full, &s[j..]);
                    add_buf(rem_full, &s[j..]);
                    dec_buf(rem_full);
                    s[j] -= 1;
                }
            }
        }
    }
}

fn sqrt_denormalization(x: &mut [u64], s: &mut [u64], sh: u8) {
    if sh == 0 {
        return;
    }
    debug_assert!(x[s.len() + 1..].iter().all(|&limb| limb == 0));
    let rem = &mut x[..s.len() + 1];
    let d = s[0] & ((1u64 << (sh / 2)) - 1);
    if d != 0 {
        // `sh <= 62`, so `d < 2^31`, `2 * d < 2^32`, `d * d < 2^62`, and `rem + 2*d*s < B^(s.len() + 1)`.
        let overflow = add_mul(rem, s, 2 * d);
        debug_assert_eq!(overflow, 0);
        let borrow = sub_prim(rem, d * d);
        debug_assert!(!borrow);
    }
    shr_buf(rem, sh);
    shr_buf(s, sh / 2);
}

/// [`binom_sqrt_core`] on an `x` that needn't be normalized.
pub fn binom_sqrt(x: &mut [u64], s: &mut [u64]) {
    normalized(x, s, SqrtOutput::RootRem, binom_sqrt_core);
}

pub fn reduce_sqrt_rem(sqrt_r: &mut [u64], s_hi: &[u64]) -> (bool, bool) {
    if cmp_buf(sqrt_r, s_hi).is_lt() {
        return (false, false);
    }
    sub_buf(sqrt_r, s_hi);
    (true, cmp_buf(sqrt_r, s_hi).is_eq())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SqrtOutput {
    RootRem,
    Root,
    ApproxRoot,
    // RootRem for a recursive stage, leaving x above the remainder unspecified.
    Stage,
}

// The sqrt knobs one call reads (docs/tuning_system.md, invariants 6 and 7): read once at the top
// level and passed down the recursion, so every stage of a call sees the same values.
#[derive(Clone, Copy, Debug)]
struct SqrtKnobs {
    // Root width from which the top level runs Zimmermann rather than the binomial root.
    top: usize,
    // Root width below which a recursive stage is the binomial root (the recursion's leaf).
    leaf: usize,
}

impl SqrtKnobs {
    fn read<const DYN: bool>(output: SqrtOutput) -> Self {
        let top = if DYN {
            match output {
                SqrtOutput::RootRem | SqrtOutput::Stage => k::sqrt::dyn_rem(),
                SqrtOutput::Root => k::sqrt::dyn_only(),
                SqrtOutput::ApproxRoot => k::sqrt::dyn_approx(),
            }
        } else {
            match output {
                SqrtOutput::RootRem | SqrtOutput::Stage => k::sqrt::static_rem(),
                SqrtOutput::Root => k::sqrt::static_only(),
                SqrtOutput::ApproxRoot => k::sqrt::static_approx(),
            }
        };
        Self {
            top,
            leaf: k::sqrt::leaf(),
        }
    }
}

/// The algorithm for a root of `root_len` limbs: the binomial root below `cutoff`, Zimmermann from
/// it. At the top level `cutoff` is the entry's knob (`sqrt.dyn_rem`, …), in a recursive stage the
/// leaf (`sqrt.leaf`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SqrtAlg {
    Binomial,
    Zimmermann,
}

pub(crate) fn sqrt_alg(root_len: usize, cutoff: usize) -> SqrtAlg {
    if root_len < cutoff {
        SqrtAlg::Binomial
    } else {
        SqrtAlg::Zimmermann
    }
}

// Pure-`core` allocation, kernel, and wrapped-remainder backend for Zimmermann roots. Static roots
// implement this with `StaticBackend<N>` without naming `std`, `DynScratch`, or `RcpCarry`.
trait SqrtBackend: Sized {
    fn knobs(output: SqrtOutput) -> SqrtKnobs;

    #[inline(always)]
    fn check_capacity(&self, _x_len: usize, _s_len: usize) {}

    fn div(&mut self, n: &mut [u64], d: &[u64], q: &mut [u64], remainder: bool) -> u64;
    fn sqr(&mut self, value: &[u64], out: &mut [u64]) -> u64;
    fn with_square_scratch(square_len: usize, f: impl FnOnce(&mut [u64]));

    // Runs `body(self, x, s, wrapped)` for one stage: when `wrapped` is true, folds X mod B^m - 1
    // before `body` overwrites `x` (so `body` skips the division remainder and low square) and
    // finishes the wrapped remainder/sign correction afterwards. CPS keeps both `MaybeUninit`
    // splits of one `DynScratch` live across the child stage (BUG-SQRT-01).
    #[inline(always)]
    fn with_stage(
        &mut self,
        _output: SqrtOutput,
        x: &mut [u64],
        s: &mut [u64],
        body: impl FnOnce(&mut Self, &mut [u64], &mut [u64], bool),
    ) {
        body(self, x, s, false);
    }

    // Enters Zimmermann after `sqrt_output` has ruled out `SqrtAlg::Binomial`. `DynBackend`
    // overrides this to acquire reciprocal-carry scratch only on the Zimmermann path.
    #[inline(always)]
    fn run_zimmermann(
        &mut self,
        x: &mut [u64],
        s: &mut [u64],
        output: SqrtOutput,
        knobs: SqrtKnobs,
    ) {
        zimmermann_sqrt_entry(self, x, s, output, knobs);
    }
}

struct StaticBackend<const N: usize>;

impl<const N: usize> SqrtBackend for StaticBackend<N> {
    #[inline(always)]
    fn knobs(output: SqrtOutput) -> SqrtKnobs {
        SqrtKnobs::read::<false>(output)
    }

    #[inline(always)]
    fn check_capacity(&self, x_len: usize, s_len: usize) {
        debug_assert!(
            x_len <= N && s_len <= N,
            "Zimmermann sqrt operands exceed static capacity"
        );
    }

    #[inline]
    fn div(&mut self, n: &mut [u64], d: &[u64], q: &mut [u64], remainder: bool) -> u64 {
        if remainder {
            div_rem_static::<N>(n, d, q)
        } else {
            div_static::<N>(n, d, q)
        }
    }

    #[inline]
    fn sqr(&mut self, value: &[u64], out: &mut [u64]) -> u64 {
        sqr_static::<N>(value, out)
    }

    // Isolated into its own cold leaf frame (OPT-SQRT-07) so recursive stages of
    // `zimmermann_sqrt_entry<StaticBackend<N>>`, which are never padded, never reserve an N-limb
    // `StaticScratch` on every stack frame.
    #[inline(never)]
    fn with_square_scratch(square_len: usize, f: impl FnOnce(&mut [u64])) {
        let mut scratch = StaticScratch::<N>::new();
        f(init_zero(scratch.get_uninit(square_len)));
    }
}

// A dynamic root: from `stage_from` (`sqrt.dyn_wrapped_rem`) for `RootRem`/`Stage` and
// `top_only_from` for top-level `Root` (kept separate so Wave 4A OPT-SQRT-02 can tune `Root`
// independently), a stage reads R = X - s^2 from one square mod B^m - 1. R lies in
// [-(2s - 1), 2s], narrower than B^m - 1 for m > s_len, so the division can skip its own. X is
// folded first, as the child overwrites it, and multiplying by B^p rotates it.
#[cfg(feature = "std")]
struct DynBackend<'a> {
    top_only_from: usize,
    stage_from: usize,
    carry: Option<RcpCarry<'a>>,
}

#[cfg(feature = "std")]
impl DynBackend<'_> {
    #[inline(always)]
    fn new(top_only_from: usize, stage_from: usize) -> Self {
        Self {
            top_only_from,
            stage_from,
            carry: None,
        }
    }

    // Folds X = x * B^(2 * s_len - x.len()) mod B^m - 1 directly at offset `p = 2 * s_len - x.len()`
    // into `x_hat`, avoiding a separate `rotate_right(p)`.
    fn fold(output: SqrtOutput, x: &[u64], s_len: usize, x_hat: &mut [u64]) {
        debug_assert!(output != SqrtOutput::ApproxRoot);
        let m = x_hat.len();
        let p = 2 * s_len - x.len();
        debug_assert!(p < m && p + x.len() < 2 * m);
        if p == 0 {
            fold_mod_bnm1(x, x_hat);
            return;
        }
        let split = m - p;
        if x.len() <= split {
            x_hat[..p].fill(0);
            x_hat[p..p + x.len()].copy_from_slice(x);
            x_hat[p + x.len()..].fill(0);
            return;
        }
        let (x_lo, x_hi) = x.split_at(split);
        let hi_len = x_hi.len();
        x_hat[p..m].copy_from_slice(x_lo);
        if hi_len <= p {
            x_hat[..hi_len].copy_from_slice(x_hi);
            x_hat[hi_len..p].fill(0);
        } else {
            x_hat[..p].copy_from_slice(&x_hi[..p]);
            if add_buf(&mut x_hat[p..m], &x_hi[p..]) {
                inc_buf(x_hat);
            }
        }
        canon_mod_bnm1(x_hat);
    }

    // Finishes R = X - s^2 mod B^m - 1 into `x[..=s.len()]` (or only decrements `s` for
    // `SqrtOutput::Root`), decrementing `s` if R came out negative.
    fn finish_wrap(
        output: SqrtOutput,
        x_hat: &mut [u64],
        s_sqr: &mut [u64],
        x: &mut [u64],
        s: &mut [u64],
    ) {
        let s_len = s.len();
        sqr_mod_bnm1_dyn(s, s_sqr);
        sub_mod_bnm1(x_hat, s_sqr);
        // R's window is below B^m / 4, so the top bit gives its sign. R < 0 means s is one too big:
        // R + 2s - 1 = w + 1 - B^m + 2s - 1, which is w + 2s at these limbs.
        let negative = x_hat[x_hat.len() - 1] >> 63 != 0;
        debug_assert!(
            x_hat[s_len + 1..]
                .iter()
                .all(|&limb| limb == if negative { u64::MAX } else { 0 }),
            "wrapped remainder outside its window"
        );
        if output == SqrtOutput::Root {
            if negative {
                dec_buf(s);
            }
        } else {
            let rem = &mut x[..s_len + 1];
            rem.copy_from_slice(&x_hat[..s_len + 1]);
            if negative {
                add_buf(rem, s);
                add_buf(rem, s);
                dec_buf(s);
            }
            debug_assert!(rem[s_len] <= 1, "wrapped remainder above 2s");
        }
    }
}

#[cfg(feature = "std")]
impl SqrtBackend for DynBackend<'_> {
    #[inline(always)]
    fn knobs(output: SqrtOutput) -> SqrtKnobs {
        SqrtKnobs::read::<true>(output)
    }

    #[inline]
    fn div(&mut self, n: &mut [u64], d: &[u64], q: &mut [u64], remainder: bool) -> u64 {
        match (self.carry.as_mut(), remainder) {
            (Some(carry), true) => div_rem_carry_dyn(n, d, q, carry),
            (Some(carry), false) => div_carry_dyn(n, d, q, carry),
            (None, true) => div_rem_dyn(n, d, q),
            (None, false) => div_dyn(n, d, q),
        }
    }

    #[inline]
    fn sqr(&mut self, value: &[u64], out: &mut [u64]) -> u64 {
        sqr_dyn(value, out)
    }

    #[inline]
    fn with_square_scratch(square_len: usize, f: impl FnOnce(&mut [u64])) {
        let mut guard = DynScratch::acquire_for(square_len);
        f(guard.get_init(square_len));
    }

    fn with_stage(
        &mut self,
        output: SqrtOutput,
        x: &mut [u64],
        s: &mut [u64],
        body: impl FnOnce(&mut Self, &mut [u64], &mut [u64], bool),
    ) {
        let s_len = s.len();
        let cutoff = match output {
            SqrtOutput::RootRem | SqrtOutput::Stage => self.stage_from,
            SqrtOutput::Root => self.top_only_from,
            SqrtOutput::ApproxRoot => usize::MAX,
        };
        if s_len < cutoff {
            body(self, x, s, false);
            return;
        }
        let m = bnm1_size(s_len + 1);
        if m > bigbits_ntt::SpectrumPlan::MAX_LEN64 {
            body(self, x, s, false);
            return;
        }
        let mut scratch = DynScratch::acquire_for(2 * m);
        let [x_hat, s_sqr] = scratch.get_splits_init([m, m]);
        Self::fold(output, x, s_len, x_hat);

        body(self, x, s, true);

        Self::finish_wrap(output, x_hat, s_sqr, x, s);
    }

    fn run_zimmermann(
        &mut self,
        x: &mut [u64],
        s: &mut [u64],
        output: SqrtOutput,
        knobs: SqrtKnobs,
    ) {
        // Stages divide bottom up, each by the whole root of the stage below, so one reciprocal
        // climbs the recursion. The widest worth keeping is the top stage's child's, about 1/8 of
        // the root. Acquired here so Binomial calls never touch carry scratch.
        if self.carry.is_none() && s.len() >= k::sqrt::dyn_rcp_carry() {
            let carry_len = s.len() / 8 + 8;
            let mut carry_scratch = DynScratch::acquire_for(carry_len);
            let mut carried = DynBackend {
                top_only_from: self.top_only_from,
                stage_from: self.stage_from,
                carry: Some(RcpCarry::new(carry_scratch.get_init(carry_len))),
            };
            zimmermann_sqrt_entry(&mut carried, x, s, output, knobs);
        } else {
            zimmermann_sqrt_entry(self, x, s, output, knobs);
        }
    }
}

// A recursive stage: the exact root and remainder of a full x, which never asks for square scratch.
fn zimmermann_sqrt_core<B: SqrtBackend>(
    backend: &mut B,
    x: &mut [u64],
    s: &mut [u64],
    knobs: SqrtKnobs,
) {
    debug_assert_eq!(x.len(), 2 * s.len());
    if sqrt_alg(s.len(), knobs.leaf) == SqrtAlg::Binomial {
        binom_sqrt_core(x, s);
        return;
    }
    zimmermann_sqrt_entry(backend, x, s, SqrtOutput::Stage, knobs);
}

// The sole entry into the recursive stack. One stage: s_hi from the child, then s_lo from dividing
// by 2 s_hi. Only the outer stage may skip remainder work, accept an approximate root or read a
// padded x (X = x B^p); it gets its square buffer for a padded x from `B::with_square_scratch`,
// lazily.
fn zimmermann_sqrt_entry<B: SqrtBackend>(
    backend: &mut B,
    x: &mut [u64],
    s: &mut [u64],
    output: SqrtOutput,
    knobs: SqrtKnobs,
) {
    let (x_len, s_len) = (x.len(), s.len());
    let p = 2 * s_len - x_len;
    let lo = ((s_len - 1) / 2).max(s_len - x_len / 2);
    let hi = s_len - lo;
    let x_lo = x_len - 2 * hi;

    // Where the stage takes the wrapped remainder, X's residue is folded before the child
    // overwrites X and finished after this stage's division.
    backend.with_stage(output, x, s, |backend, x, s, wrapped| {
        let (s_lo, s_hi) = s.split_at_mut(lo);
        zimmermann_sqrt_core(backend, &mut x[x_lo..], s_hi, knobs);
        let (reduced, saturated) = reduce_sqrt_rem(&mut x[x_lo..x_lo + hi + 1], s_hi);
        debug_assert_eq!(x[x_lo + hi], 0, "reduced sqrt remainder exceeded hi limbs");

        // `x_lo = 2 * lo - p`. When `p > lo` (`x_lo < lo`), materialize the `p - lo` virtual low
        // zeros into the numerator window; otherwise (`p <= lo`, including unpadded `p == 0`), the
        // numerator `r_hi' * B^lo + X_mid` already lies contiguously in `x[x_lo - lo..x_lo + hi]`.
        let numerator = if p > lo {
            x.copy_within(..hi + x_lo, lo - x_lo);
            x[..lo - x_lo].fill(0);
            &mut x[..s_len]
        } else {
            &mut x[x_lo - lo..x_lo + hi]
        };

        // floor(N / 2 s_hi), with the remainder if a later step reads it.
        let remainder = !wrapped && output != SqrtOutput::ApproxRoot;
        if saturated {
            if remainder {
                numerator[lo..].fill(0);
                add_buf(numerator, s_hi);
                add_buf(numerator, s_hi);
            }
            s_lo.fill(u64::MAX);
        } else {
            let n_len = buf_len(numerator);
            let overflow = backend.div(&mut numerator[..n_len], s_hi, s_lo, remainder);
            debug_assert_eq!(overflow, 0, "Zimmermann quotient exceeded low half");
            if shr_buf(s_lo, 1) != 0 && remainder {
                add_buf(numerator, s_hi);
            }
            if reduced {
                s_lo[lo - 1] |= 1 << 63;
            }
        }

        if !wrapped
            && output != SqrtOutput::ApproxRoot
            && (output != SqrtOutput::Root || numerator[lo..].iter().all(|&limb| limb == 0))
        {
            if p > lo {
                x.copy_within(..hi + 1, lo);
                x[..lo].fill(0);
            } else if p != 0 {
                x.copy_within(..s_len + 1 - p, p);
                x[..p].fill(0);
            }
            if saturated {
                // `s_lo = B^lo - 1`, so `s_lo^2 = B^(2*lo) - 2*B^lo + 1 < B^s_len <= rem`.
                // Subtract in place in O(lo) with no square scratch or `sqr` call.
                let rem = &mut x[..s_len + 1];
                let b1 = dec_buf(&mut rem[2 * lo..]);
                let c2 = add_prim(&mut rem[lo..], 2);
                let b3 = dec_buf(rem);
                debug_assert!(!b1 && !c2 && !b3, "saturated remainder out of range");
            } else {
                let mut finish = |rem: &mut [u64], s_lo_sqr: &mut [u64]| {
                    let overflow = backend.sqr(&s[..lo], s_lo_sqr);
                    debug_assert_eq!(overflow, 0, "Zimmermann low square exceeded its buffer");
                    let too_big = if output == SqrtOutput::Root {
                        cmp_buf(rem, s_lo_sqr).is_lt()
                    } else {
                        correct_sqrt(rem, s, s_lo_sqr)
                    };
                    if too_big {
                        dec_buf(s);
                    }
                };
                if x_len >= s_len + 2 * lo + 1 {
                    let (rem, s_lo_sqr) = x[..s_len + 2 * lo + 1].split_at_mut(s_len + 1);
                    finish(rem, s_lo_sqr);
                } else {
                    B::with_square_scratch(2 * lo, |s_lo_sqr| {
                        finish(&mut x[..s_len + 1], s_lo_sqr)
                    });
                }
            }
        }
    });
    if output == SqrtOutput::RootRem {
        x[s_len + 1..].fill(0);
    }
}

// Every top level: a one-limb x (X = x B, whose remainder wouldn't fit x), or root between x's
// normalization and its undoing.
fn normalized(
    x: &mut [u64],
    s: &mut [u64],
    output: SqrtOutput,
    root: impl FnOnce(&mut [u64], &mut [u64]),
) {
    if x.len() == 1 && s.len() == 1 && output != SqrtOutput::RootRem {
        s[0] = ((x[0] as u128) << 64).isqrt() as u64;
        return;
    }
    debug_assert!(x.len() > s.len());
    debug_assert!(2 * s.len() >= x.len());
    let sh = x[x.len() - 1].leading_zeros() as u8 & !1_u8;
    shl_buf(x, sh);
    root(x, s);
    if output == SqrtOutput::RootRem {
        sqrt_denormalization(x, s, sh);
    } else {
        shr_buf(s, sh / 2);
    }
}

fn sqrt_output<B: SqrtBackend>(backend: &mut B, x: &mut [u64], s: &mut [u64], output: SqrtOutput) {
    backend.check_capacity(x.len(), s.len());
    let knobs = B::knobs(output);
    if sqrt_alg(s.len(), knobs.top) == SqrtAlg::Binomial {
        normalized(x, s, output, binom_sqrt_core);
        return;
    }
    normalized(x, s, output, |x, s| {
        backend.run_zimmermann(x, s, output, knobs);
    });
}

#[cfg(feature = "std")]
fn sqrt_dyn_output(
    x: &mut [u64],
    s: &mut [u64],
    output: SqrtOutput,
    top_only_from: usize,
    stage_from: usize,
) {
    sqrt_output(
        &mut DynBackend::new(top_only_from, stage_from),
        x,
        s,
        output,
    );
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn sqrt_only_dyn_at_top_wrap(
    x: &mut [u64],
    s: &mut [u64],
    top_only_from: usize,
    stage_from: usize,
) {
    sqrt_dyn_output(x, s, SqrtOutput::Root, top_only_from, stage_from);
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn sqrt_zimmermann_classic_at_leaf(x: &mut [u64], s: &mut [u64], leaf: usize) {
    let knobs = SqrtKnobs { top: leaf, leaf };
    let mut backend = DynBackend::new(usize::MAX, usize::MAX);
    normalized(x, s, SqrtOutput::RootRem, |x, s| {
        backend.run_zimmermann(x, s, SqrtOutput::RootRem, knobs);
    });
}

/// Computes the exact root and remainder of `X = x * B^(2 * s.len() - x.len())`, where `B = 2^64`:
/// `floor(sqrt(X))` in `s`, the remainder in `x`. Requires trimmed nonzero `x` and
/// `s.len() < x.len() <= 2 * s.len()`.
#[cfg(feature = "std")]
pub fn sqrt_dyn(x: &mut [u64], s: &mut [u64]) {
    sqrt_dyn_at(x, s, k::sqrt::dyn_wrapped_rem());
}

/// [`sqrt_dyn`] with the wrapped remainder from `wrapped_cutoff` root limbs (`usize::MAX`: none), for
/// tests and tuning. The output is the same.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn sqrt_dyn_at(x: &mut [u64], s: &mut [u64], wrapped_cutoff: usize) {
    sqrt_dyn_output(x, s, SqrtOutput::RootRem, usize::MAX, wrapped_cutoff);
}

/// [`sqrt_dyn`]'s root only, with `x` left unspecified. Also takes `x.len() == s.len() == 1`
/// (`X = x * B`).
#[cfg(feature = "std")]
pub fn sqrt_only_dyn(x: &mut [u64], s: &mut [u64]) {
    sqrt_only_dyn_at(x, s, k::sqrt::dyn_wrapped_rem());
}

/// [`sqrt_only_dyn`] with an explicit wrapped-remainder cutoff, as [`sqrt_dyn_at`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn sqrt_only_dyn_at(x: &mut [u64], s: &mut [u64], wrapped_cutoff: usize) {
    sqrt_dyn_output(x, s, SqrtOutput::Root, usize::MAX, wrapped_cutoff);
}

/// [`sqrt_only_dyn`], except that `s` is `floor(sqrt(X))` or `floor(sqrt(X)) + 1`. A numeric error
/// bound, not a guarantee of identical high limbs.
#[cfg(feature = "std")]
pub fn sqrt_approx_dyn(x: &mut [u64], s: &mut [u64]) {
    sqrt_approx_dyn_at(x, s, k::sqrt::dyn_wrapped_rem());
}

/// [`sqrt_approx_dyn`] with an explicit wrapped-remainder cutoff, as [`sqrt_dyn_at`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn sqrt_approx_dyn_at(x: &mut [u64], s: &mut [u64], wrapped_cutoff: usize) {
    sqrt_dyn_output(x, s, SqrtOutput::ApproxRoot, usize::MAX, wrapped_cutoff);
}

/// [`sqrt_dyn`] without the heap, for operands of at most `N` limbs.
pub fn sqrt_static<const N: usize>(x: &mut [u64], s: &mut [u64]) {
    sqrt_output(&mut StaticBackend::<N>, x, s, SqrtOutput::RootRem);
}

/// [`sqrt_only_dyn`] without the heap, for operands of at most `N` limbs.
pub fn sqrt_only_static<const N: usize>(x: &mut [u64], s: &mut [u64]) {
    sqrt_output(&mut StaticBackend::<N>, x, s, SqrtOutput::Root);
}

/// [`sqrt_approx_dyn`] without the heap, for operands of at most `N` limbs.
pub fn sqrt_approx_static<const N: usize>(x: &mut [u64], s: &mut [u64]) {
    sqrt_output(&mut StaticBackend::<N>, x, s, SqrtOutput::ApproxRoot);
}

#[cfg(feature = "std")]
pub use self::{
    sqrt_approx_dyn as zimmerman_sqrt_approx_dyn, sqrt_dyn as zimmerman_sqrt_dyn,
    sqrt_only_dyn as zimmerman_sqrt_only_dyn,
};
pub use self::{
    sqrt_approx_static as zimmerman_sqrt_approx_static,
    sqrt_only_static as zimmerman_sqrt_only_static, sqrt_static as zimmerman_sqrt_static,
};
