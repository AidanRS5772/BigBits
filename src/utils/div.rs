#[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
use core::arch::asm;
use core::mem::MaybeUninit;

use crate::tuning::k;
#[cfg(feature = "std")]
use crate::utils::DynScratch;
use crate::utils::{
    assume_init_mut, init_copy, init_fill, init_zero, mul::*, rows_dispatch, split_uninit_off,
    utils::*, Rows, StaticScratch,
};

// Reinterprets an initialized `&mut [u64]` as `&mut [MaybeUninit<u64>]`.
// SAFETY: caller must never write uninitialized bytes through the returned slice.
#[cfg(feature = "std")]
#[inline(always)]
unsafe fn as_uninit_mut(buf: &mut [u64]) -> &mut [MaybeUninit<u64>] {
    core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<MaybeUninit<u64>>(), buf.len())
}

#[cfg(feature = "std")]
#[inline(always)]
fn split_init_off<'a>(rest: &mut &'a mut [u64], n: usize) -> &'a mut [u64] {
    let (head, tail) = core::mem::take(rest).split_at_mut(n);
    *rest = tail;
    head
}

// Copies the top `out.len()` limbs of `src << sh` directly into uninitialized storage in a single
// pass, zero-padding low limbs when `src` is shorter, and returns the initialized slice.
#[inline]
fn init_shl_top_copy<'a>(src: &[u64], out: &'a mut [MaybeUninit<u64>], sh: u8) -> &'a mut [u64] {
    assert!(sh < 64, "shift left must be less than 64");
    let copy_len = src.len().min(out.len());
    let src_start = src.len() - copy_len;
    let out_start = out.len() - copy_len;

    let (pad, body) = out.split_at_mut(out_start);
    init_zero(pad);
    if sh == 0 || copy_len == 0 {
        init_copy(body, &src[src_start..]);
    } else {
        let (l, r) = (sh as u32, 64 - sh as u32);
        let src_body = &src[src_start..];
        let seed = if src_start != 0 {
            src[src_start - 1]
        } else {
            0
        };
        body[0].write((src_body[0] << l) | (seed >> r));
        for ((dst, &cur), &prev) in body[1..].iter_mut().zip(&src_body[1..]).zip(src_body) {
            dst.write((cur << l) | (prev >> r));
        }
    }
    // SAFETY: `pad` was initialized by `init_zero` and every limb of `body` was written above.
    unsafe { assume_init_mut(out) }
}

// Copies `src << sh` directly into equal-length uninitialized `out` in a single pass,
// returning `(initialized_out, overflow_limb)`.
#[inline]
fn init_shl_copy<'a>(src: &[u64], out: &'a mut [MaybeUninit<u64>], sh: u8) -> (&'a mut [u64], u64) {
    assert_eq!(src.len(), out.len());
    assert!(sh < 64, "shift left must be less than 64");
    if sh == 0 || src.is_empty() {
        return (init_copy(out, src), 0);
    }
    let (l, r) = (sh as u32, 64 - sh as u32);
    out[0].write(src[0] << l);
    for ((dst, &cur), &prev) in out[1..].iter_mut().zip(&src[1..]).zip(src) {
        dst.write((cur << l) | (prev >> r));
    }
    let top = src[src.len() - 1] >> r;
    // SAFETY: `out[0]` and every limb of `out[1..]` were written above.
    (unsafe { assume_init_mut(out) }, top)
}

// Copies the top `out.len()` limbs of `src << sh` into `out`; reads one limb below
// the copied window for the shifted-in bits and zero-pads when `src` is shorter.
#[cfg(all(test, feature = "std"))]
pub(crate) fn shl_top_copy(src: &[u64], out: &mut [u64], sh: u8) {
    // SAFETY: `MaybeUninit<u64>` has identical layout to `u64`, and `init_shl_top_copy`
    // initializes every limb of `out`.
    let uninit = unsafe {
        core::slice::from_raw_parts_mut(out.as_mut_ptr().cast::<MaybeUninit<u64>>(), out.len())
    };
    init_shl_top_copy(src, uninit, sh);
}

/// Algorithm selected by dispatch or supplied to a prepared division driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DivAlg {
    Knuth,
    BZ,
    NR,
}

/// Algorithm selected by dispatch or supplied to a prepared reciprocal driver.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum RcpAlg {
    Knuth,
    NR,
}

// A static division entry's knobs (section `div`), read once per call and passed to its pure
// predicate (invariants 6 and 7): the mandatory Knuth width, BZ's leaf, and the BZ-vs-NR cutoff
// rule, whose three values differ between div_static and div_rem_static. (The dynamic entries
// pick by a network past their tables instead: dyn_div_alg.)
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct DivCutoffs {
    pub(crate) knuth: usize,
    pub(crate) bz_leaf: usize,
    pub(crate) karatsuba_transform: usize,
    pub(crate) karatsuba_bz_nr: f64,
    pub(crate) transform_bz_nr: f64,
}

impl DivCutoffs {
    pub(crate) fn static_div() -> Self {
        DivCutoffs {
            knuth: k::div::knuth(),
            bz_leaf: k::div::bz(),
            karatsuba_transform: k::div::static_div_karatsuba_ntt_nr_bz(),
            karatsuba_bz_nr: k::div::static_div_karatsuba_nr_bz(),
            transform_bz_nr: k::div::static_div_ntt_nr_bz(),
        }
    }
    pub(crate) fn static_div_rem() -> Self {
        DivCutoffs {
            knuth: k::div::knuth(),
            bz_leaf: k::div::bz(),
            karatsuba_transform: k::div::static_div_rem_karatsuba_ntt_nr_bz(),
            karatsuba_bz_nr: k::div::static_div_rem_karatsuba_nr_bz(),
            transform_bz_nr: k::div::static_div_rem_ntt_nr_bz(),
        }
    }
}

// By the logical quotient width q_len + 1 and the effective divisor width.
pub(crate) fn div_alg_dispatch(r: &DivisionRequest, c: DivCutoffs) -> DivAlg {
    let (q, d) = (r.q_len + 1, r.d_len);
    if q == 1 || d <= c.knuth {
        return DivAlg::Knuth;
    }
    let bz = if q.max(d) < c.karatsuba_transform {
        (q as f64) * c.karatsuba_bz_nr > d as f64
    } else {
        let (log_q, log_d) = (fmath::log2(q as f64), fmath::log2(d as f64));
        log_q * c.transform_bz_nr > log_d * log_d
    };
    if !bz && nr_split(d + q - 1, q).is_some() {
        DivAlg::NR
    } else if d <= c.bz_leaf {
        // BZ would only run Knuth leaves at these widths.
        DivAlg::Knuth
    } else {
        DivAlg::BZ
    }
}

/// Dynamic Burnikel-Ziegler's top-block pick network's inputs (`bz_top_pick.net`), in groups.
#[cfg(feature = "std")]
pub const BZ_TOP_NET_INPUTS: [&str; 6] = [
    "log2_d",
    "log2_top",
    "fill",
    "depth",        // shape
    "octave_d",     // tiers
    "log2_threads", // pool
];
#[cfg(feature = "std")]
pub const BZ_TOP_NET_GROUPS: [(&str, usize); 3] = [("shape", 4), ("tiers", 1), ("pool", 1)];
#[cfg(feature = "std")]
const BZ_TOP_NET_IN: usize = crate::tuning::dims::bz_top_pick::NET_IN;
#[cfg(feature = "std")]
const BZ_TOP_NET_HIDDEN: usize = crate::tuning::dims::bz_top_pick::NET_HIDDEN;
#[cfg(feature = "std")]
const BZ_TOP_NET_OUT: usize = crate::tuning::dims::bz_top_pick::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(BZ_TOP_NET_INPUTS.len() == BZ_TOP_NET_IN);

#[cfg(feature = "std")]
#[inline]
fn bz_depth(n: usize, bz_leaf: usize) -> u32 {
    let leaf = bz_leaf.max(2);
    if n <= leaf {
        0
    } else {
        usize::BITS - ((n - 1) / leaf).leading_zeros()
    }
}

/// Everything dynamic BZ's top-block dispatcher reads, once per call (invariant 6).
#[cfg(feature = "std")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct BzTopKnobs<'a> {
    pub bz_leaf: usize,
    pub fft_calm: usize,
    pub ntt_calm: usize,
    pub gpu_from: Option<usize>,
    pub net: &'a [f32],
}

#[cfg(feature = "std")]
impl BzTopKnobs<'static> {
    pub fn read() -> Self {
        let ntt = crate::utils::NttKnobs::read();
        BzTopKnobs {
            bz_leaf: k::div::bz(),
            fft_calm: crate::utils::fft_calm_points(),
            ntt_calm: ntt.calm(),
            gpu_from: ntt.gpu_product_from(),
            net: k::bz_top_pick::net(),
        }
    }
}

/// Whether dynamic BZ's padded 2/1 top block over a `d`-limb divisor can reach rayon's pool or
/// GPU offload through its internal `div_3_2` `mul_dyn(ceil(d/2), floor(d/2))` calls (`2 * d` FFT
/// points, `d` NTT coefficients). Only then is `pool_width()` queried.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bz_top_net_pool(d: usize, kn: &BzTopKnobs) -> bool {
    let lo = d / 2;
    let hi = d - lo;
    let fft_pts = mul_fft_points(hi, lo);
    let ntt_coefs = mul_ntt_coefs(hi, lo);
    fft_pts >= kn.fft_calm
        || ntt_coefs > kn.ntt_calm
        || kn.gpu_from.is_some_and(|from| ntt_coefs >= from)
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bz_top_net_inputs(
    d: usize,
    top: usize,
    kn: &BzTopKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; BZ_TOP_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let depth = bz_depth(d, kn.bz_leaf);
    let log_t = if bz_top_net_pool(d, kn) {
        plog2(threads() as u64)
    } else {
        0.0
    };
    [
        plog2(d.max(1) as u64),
        plog2(top.max(1) as u64),
        top as f32 / d.max(1) as f32,
        depth as f32,
        octave(d.max(1) as u64),
        log_t,
    ]
}

/// Whether dynamic BZ runs its top block of `top` quotient limbs over a `d`-limb divisor as a
/// padded 2/1 block (`true`) or Knuth (`false`), at explicit knobs (invariant 6). Never pads at
/// or below `kn.bz_leaf`.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bz_top_pick_at(
    d: usize,
    top: usize,
    kn: &BzTopKnobs,
    threads: impl FnOnce() -> usize,
) -> bool {
    if d <= kn.bz_leaf || top == 0 {
        return false;
    }
    let x = bz_top_net_inputs(d, top, kn, threads);
    crate::utils::net::pick::<BZ_TOP_NET_IN, BZ_TOP_NET_HIDDEN, BZ_TOP_NET_OUT, 2>(
        kn.net,
        &x,
        [true, true],
    ) == 1
}

/// Tune builds: forces bz_div_core_dyn's top block, for the tuner to time each mode whatever the
/// network would choose (0: the network, 1: padded where the divisor is past the leaf, 2: Knuth).
/// Like a knob, never changed while a division runs.
#[cfg(feature = "tune")]
pub(crate) static BZ_TOP_FORCE: core::sync::atomic::AtomicU8 = core::sync::atomic::AtomicU8::new(0);

// bz_div_core_dyn's top block of `top` quotient limbs: padded where `bz_top_pick.net` picks it
// over Knuth.
#[cfg(feature = "std")]
fn dyn_bz_top_padded(dlen: usize, top: usize) -> bool {
    let kn = BzTopKnobs::read();
    if dlen <= kn.bz_leaf {
        return false;
    }
    #[cfg(feature = "tune")]
    match BZ_TOP_FORCE.load(core::sync::atomic::Ordering::Relaxed) {
        1 => return true,
        2 => return false,
        _ => {}
    }
    bz_top_pick_at(dlen, top, &kn, crate::utils::pool_width)
}

// div_dyn's and div_rem_dyn's choice for a request (`rem`: with the remainder), by the logical
// quotient width q_len + 1 and the effective divisor width.
#[cfg(feature = "std")]
pub(crate) fn dyn_div_alg(r: &DivisionRequest, rem: bool) -> DivAlg {
    dyn_div_live(r.q_len + 1, r.d_len, rem)
}

/// The picks of `div_small.dyn_small` and `div_small.dyn_rem_small`, in order: the last hands the
/// division to the network (`div_pick.net`).
#[cfg(feature = "std")]
#[doc(hidden)]
pub const DIV_SMALL_PICKS: [Option<DivAlg>; 4] = [
    Some(DivAlg::Knuth),
    Some(DivAlg::BZ),
    Some(DivAlg::NR),
    None,
];

/// A small-division table's pick for a logical quotient width q over a divisor of d limbs
/// (change points over (d, q)), at an explicit table and BZ leaf (invariant 6): None where it
/// hands the division to the network, or names an algorithm that can't take the shape (NR
/// needs nr_split's room, BZ a divisor past its leaf), so any valid table is correct.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_div_small(
    table: &crate::tuning::table::Table2,
    q: usize,
    d: usize,
    bz_leaf: usize,
) -> Option<DivAlg> {
    let alg = DIV_SMALL_PICKS.get(table.pick(d, q)).copied().flatten()?;
    dyn_div_can(alg, q, d, bz_leaf).then_some(alg)
}

/// Whether `alg` can take a division of logical quotient width q by d limbs: Knuth always, NR
/// with nr_split's room, BZ at a divisor past its leaf.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_div_can(alg: DivAlg, q: usize, d: usize, bz_leaf: usize) -> bool {
    match alg {
        DivAlg::Knuth => true,
        DivAlg::NR => q > 1 && nr_split(d + q - 1, q).is_some(),
        DivAlg::BZ => q > 1 && d > bz_leaf,
    }
}

/// Whether the dynamic quotient dispatch has a choice at the shape, without reading an equation:
/// NR needs `nr_split`'s room (a quotient of 8 limbs or more), and BZ a divisor past its leaf.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_div_has_choice(q: usize, d: usize, bz_leaf: usize) -> bool {
    q > 1 && (nr_split(d + q - 1, q).is_some() || d > bz_leaf)
}

/// The ways the division's pick network picks among, in its logits' order (and the tables').
#[cfg(feature = "std")]
#[doc(hidden)]
pub const DIV_WAYS: [DivAlg; 3] = [DivAlg::Knuth, DivAlg::BZ, DivAlg::NR];

/// The division's pick network's inputs (`div_pick.net`, docs/nn_dispatch.md, "Division"), in
/// groups: sizes as `plog2`, the remainder 0 or 1, BZ's blocks and NR's products as the drivers
/// lay them out, where the quotient and the divisor sit in their octaves, and the pool thread
/// count (gated by `div_net_pool`, so small divisions never start rayon).
#[cfg(feature = "std")]
pub const DIV_NET_INPUTS: [&str; 13] = [
    "q",
    "d",
    "n",     // size
    "ratio", // ratio
    "rem",   // remainder
    "blocks",
    "top",
    "depth", // bz
    "nr_mid",
    "nr_hi", // nr
    "q_octave",
    "d_octave",     // transform position
    "log2_threads", // pool
];
#[cfg(feature = "std")]
pub const DIV_NET_GROUPS: [(&str, usize); 7] = [
    ("size", 3),
    ("ratio", 1),
    ("remainder", 1),
    ("bz", 3),
    ("nr", 2),
    ("transform position", 2),
    ("pool", 1),
];
#[cfg(feature = "std")]
const DIV_NET_IN: usize = crate::tuning::dims::div_pick::NET_IN;
#[cfg(feature = "std")]
const DIV_NET_HIDDEN: usize = crate::tuning::dims::div_pick::NET_HIDDEN;
#[cfg(feature = "std")]
const DIV_NET_OUT: usize = crate::tuning::dims::div_pick::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(DIV_NET_INPUTS.len() == DIV_NET_IN);

/// What the division's pick reads besides the shape: the network and the knobs its inputs are
/// placed against. Read once per call.
#[cfg(feature = "std")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug)]
pub struct DivKnobs {
    pub net: &'static [f32],
    /// div.bz: BZ's leaf, at or under which a 2/1 block is Knuth.
    pub bz_leaf: usize,
    /// mul.mid_floor and mul_floors.dyn_partial_mul: where NR's middle and high products leave schoolbook.
    pub mid_floor: usize,
    pub partial_mul: usize,
    pub fft_calm: usize,
    pub ntt_calm: usize,
    pub gpu_from: Option<usize>,
    pub gpu_spec_from: Option<usize>,
}

#[cfg(feature = "std")]
impl DivKnobs {
    pub fn read() -> Self {
        Self::read_with_leaf(k::div::bz())
    }

    #[inline]
    fn read_with_leaf(bz_leaf: usize) -> Self {
        let ntt = crate::utils::NttKnobs::read();
        DivKnobs {
            net: k::div_pick::net(),
            bz_leaf,
            mid_floor: k::mul::mid_floor(),
            partial_mul: k::mul_floors::dyn_partial_mul(),
            fft_calm: crate::utils::fft_calm_points(),
            ntt_calm: ntt.calm(),
            gpu_from: ntt.gpu_product_from(),
            gpu_spec_from: ntt.gpu_spec_from(),
        }
    }
}

// Cyclic NTT modulus `m` that `div_rem_prepared` (`nr_rem_finish_bnm1` via `bnm1_rem_modulus`)
// can hand to `ntt_spec_uses_gpu(m)`, or 0 when outside cyclic NTT range / `m >= d + q_low`.
#[cfg(feature = "std")]
#[inline]
pub(crate) fn div_rem_bnm1_spec_len(q: usize, d: usize) -> usize {
    let w = d.saturating_add(1);
    let q_low = q.min(w);
    if d == 0 || q_low == 0 || w > bigbits_ntt::SpectrumPlan::MAX_LEN64 {
        return 0;
    }
    let m = bnm1_size(w);
    if m <= bigbits_ntt::SpectrumPlan::MAX_LEN64 && m < d.saturating_add(q_low) {
        m
    } else {
        0
    }
}

/// Whether a dynamic division of logical quotient width `q` by `d` limbs can reach rayon's pool
/// or GPU offload through its internal products (BZ `div_2_1` blocks, NR middle/shared-spectrum
/// quotient refinement, exact correction, or cyclic remainder multiply). Only then is
/// `pool_width()` queried, so small divisions never start rayon.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn div_net_pool(q: usize, d: usize, kn: &DivKnobs) -> bool {
    if q <= 1 || d == 0 {
        return false;
    }
    let bz_can = d > kn.bz_leaf;
    let n_len = d.saturating_add(q).saturating_sub(1);
    let nr = nr_split(n_len, q);
    if !bz_can && nr.is_none() {
        return false;
    }
    // BZ's largest internal product is `div_2_1`'s `ceil(d/2) x floor(d/2)`.
    let (mut fft_pts, mut ntt_coefs, mut gpu_prod) = if bz_can {
        let lo = d / 2;
        let hi = d - lo;
        let ntt = mul_ntt_coefs(hi, lo);
        (mul_fft_points(hi, lo), ntt, ntt)
    } else {
        (0, 0, 0)
    };
    let mut mid_spec = 0usize;
    if let Some((h, _)) = nr {
        // NR exact correction / remainder multiply: up to `q x d`.
        let mul_fft = mul_fft_points(q, d);
        let mul_ntt = mul_ntt_coefs(q, d);
        // NR quotient middle product: short operand `h + 1` (`mid_fft_points` / `mid_ntt_len`).
        let mid_s = h.saturating_add(1);
        let mid_fft = mid_fft_points(mid_s);
        let mid_ntt = mid_ntt_len(mid_s);
        // NR shared-spectrum / guarded high product: `n_eff` (`min(2h+1, h+2+HI_MUL_GUARD_LIMBS)`) x `x_norm` (`h+3`).
        let w1 = h.saturating_add(2);
        let x_len = h.saturating_add(3);
        let n_eff_len = 2usize
            .saturating_mul(h)
            .saturating_add(1)
            .min(w1.saturating_add(HI_MUL_GUARD_LIMBS));
        let quo_plan = nr_quo_shared_plan_len(n_eff_len, x_len);
        let quo_fft = nr_quo_shared_fft_points(quo_plan);

        fft_pts = fft_pts.max(mul_fft).max(mid_fft).max(quo_fft);
        ntt_coefs = ntt_coefs.max(mul_ntt).max(mid_ntt).max(quo_plan);
        gpu_prod = gpu_prod.max(mul_ntt).max(quo_plan);
        mid_spec = mid_ntt;
    }
    fft_pts >= kn.fft_calm
        || ntt_coefs > kn.ntt_calm
        || kn.gpu_from.is_some_and(|from| gpu_prod >= from)
        || (nr.is_some()
            && kn
                .gpu_spec_from
                .is_some_and(|from| mid_spec >= from || div_rem_bnm1_spec_len(q, d) >= from))
}

/// The network's inputs for a division of logical quotient width q by d limbs (DIV_NET_INPUTS):
/// BZ's whole 2/1 blocks, its top block's share of the divisor and the levels from d to the leaf
/// (`bz_div_core_dyn`'s layout); NR's reciprocal precision h + 2 (h = q / 2 + 1) against where
/// its middle and high products leave schoolbook (`mid_floor`, `hi_alg`); and pool-gated
/// `log2_threads` (`threads` is called only when `div_net_pool(q, d, kn)` is true).
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn div_net_inputs(
    q: usize,
    d: usize,
    rem: bool,
    kn: &DivKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; DIV_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let (q, d) = (q.max(1), d.max(1));
    let (lq, ld) = (plog2(q as u64), plog2(d as u64));
    let (blocks, top) = ((q - 1) / d, (q - 1) % d + 1);
    let depth = bz_depth(d, kn.bz_leaf);
    let p = plog2((q / 2 + 3) as u64);
    let log_t = if div_net_pool(q, d, kn) {
        plog2(threads() as u64)
    } else {
        0.0
    };
    [
        lq,
        ld,
        plog2((q - 1).saturating_add(d) as u64),
        lq - ld,
        rem as u8 as f32,
        plog2(blocks as u64 + 1),
        top as f32 / d as f32,
        depth as f32,
        p - plog2(kn.mid_floor.max(1) as u64),
        p - plog2(kn.partial_mul.max(1) as u64),
        octave(q as u64),
        octave(d as u64),
        log_t,
    ]
}

/// The ways that can take a division of logical quotient width q by d limbs, in DIV_WAYS' order.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_div_ways(q: usize, d: usize, bz_leaf: usize) -> [bool; 3] {
    if q <= 1 {
        return [true, false, false];
    }
    [true, d > bz_leaf, nr_split(d + q - 1, q).is_some()]
}

#[cfg(feature = "std")]
#[inline(always)]
fn dyn_div_pick_can(
    q: usize,
    d: usize,
    rem: bool,
    kn: &DivKnobs,
    can: [bool; 3],
    threads: impl FnOnce() -> usize,
) -> DivAlg {
    DIV_WAYS[crate::utils::net::pick::<DIV_NET_IN, DIV_NET_HIDDEN, DIV_NET_OUT, 3>(
        kn.net,
        &div_net_inputs(q, d, rem, kn, threads),
        can,
    )]
}

/// The network's pick for a division of logical quotient width q by d limbs (`rem`: with the
/// remainder) at explicit knobs (invariant 6): the greatest logit among the algorithms that can
/// take the shape, so any finite weights are correct.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_div_pick_at(
    q: usize,
    d: usize,
    rem: bool,
    kn: &DivKnobs,
    threads: impl FnOnce() -> usize,
) -> DivAlg {
    dyn_div_pick_can(q, d, rem, kn, dyn_div_ways(q, d, kn.bz_leaf), threads)
}

#[cfg(feature = "std")]
const _: () = {
    let mut i = 0;
    while i < DIV_WAYS.len() {
        let same = matches!(
            (DIV_SMALL_PICKS[i], DIV_WAYS[i]),
            (Some(DivAlg::Knuth), DivAlg::Knuth)
                | (Some(DivAlg::BZ), DivAlg::BZ)
                | (Some(DivAlg::NR), DivAlg::NR)
        );
        assert!(same);
        i += 1;
    }
};

/// The live dispatch's choice for a division of logical quotient width q by d limbs (`rem`: with
/// the remainder), as `div_dyn` and `div_rem_dyn` make it: for the tuner's record of it.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_div_live(q: usize, d: usize, rem: bool) -> DivAlg {
    if q <= 1 {
        return DivAlg::Knuth;
    }
    // Compute algorithm eligibility once and reuse across the fast guard, small table, and net.
    let leaf = k::div::bz();
    let can_bz = d > leaf;
    let can_nr = nr_split(d + q - 1, q).is_some();
    if !(can_bz || can_nr) {
        return DivAlg::Knuth;
    }
    let can = [true, can_bz, can_nr];
    let table = if rem {
        k::div_small::dyn_rem_small()
    } else {
        k::div_small::dyn_small()
    };
    let idx = table.pick(d, q);
    if let Some(alg) = DIV_SMALL_PICKS.get(idx).copied().flatten() {
        if can[idx] {
            return alg;
        }
    }
    let kn = DivKnobs::read_with_leaf(leaf);
    dyn_div_pick_can(q, d, rem, &kn, can, crate::utils::pool_width)
}

pub(crate) fn rcp_alg_dispatch(precision: usize, knuth_nr_cutoff: usize) -> RcpAlg {
    debug_assert!(precision != 0);
    if precision <= knuth_nr_cutoff {
        RcpAlg::Knuth
    } else {
        RcpAlg::NR
    }
}
/// Divides trimmed `n` by trimmed nonzero `d` using pooled dynamic scratch.
///
/// `q` must contain at least [`div_quotient_len`] limbs. With an exact-sized
/// output the additional structural quotient limb is returned; a longer
/// output absorbs it and the function returns zero.
#[cfg(feature = "std")]
pub fn div_dyn(n: &[u64], d: &[u64], q: &mut [u64]) -> u64 {
    let Some(r) = division_preflight(n, d, q) else {
        return 0;
    };
    div_prepared_dyn(n, d, q, r, dyn_div_alg(&r, false))
}

/// Dynamic division with the same quotient contract as [`div_dyn`], leaving
/// the exact remainder in `n`.
#[cfg(feature = "std")]
pub fn div_rem_dyn(n: &mut [u64], d: &[u64], q: &mut [u64]) -> u64 {
    let Some(r) = division_preflight(n, d, q) else {
        return 0;
    };
    div_rem_prepared_dyn(n, d, q, r, dyn_div_alg(&r, true))
}

/// Static-scratch division with the same quotient contract as [`div_dyn`].
pub fn div_static<const N: usize>(n: &[u64], d: &[u64], q: &mut [u64]) -> u64 {
    let Some(r) = division_preflight(n, d, q) else {
        return 0;
    };
    div_prepared_static::<N>(n, d, q, r, div_alg_dispatch(&r, DivCutoffs::static_div()))
}

/// Static-scratch division with the same quotient and remainder contract as
/// [`div_rem_dyn`].
pub fn div_rem_static<const N: usize>(n: &mut [u64], d: &[u64], q: &mut [u64]) -> u64 {
    let Some(r) = division_preflight(n, d, q) else {
        return 0;
    };
    div_rem_prepared_static::<N>(
        n,
        d,
        q,
        r,
        div_alg_dispatch(&r, DivCutoffs::static_div_rem()),
    )
}

/// Computes the highest `q.len()` limbs of the quotient body and returns the
/// structural overflow limb. If the complete body fits, this delegates to
/// [`div_dyn`] and follows its overflow-absorption behavior.
#[cfg(feature = "std")]
pub fn hi_div_dyn(n: &[u64], d: &[u64], q: &mut [u64]) -> u64 {
    let requested = q.len();
    let Some(r) = division_request(n, d, q, Some(requested)) else {
        return 0;
    };
    div_prepared_dyn(n, d, q, r, dyn_div_alg(&r, false))
}

/// Static-scratch counterpart of [`hi_div_dyn`].
pub fn hi_div_static<const N: usize>(n: &[u64], d: &[u64], q: &mut [u64]) -> u64 {
    let requested = q.len();
    let Some(r) = division_request(n, d, q, Some(requested)) else {
        return 0;
    };
    div_prepared_static::<N>(n, d, q, r, div_alg_dispatch(&r, DivCutoffs::static_div()))
}

#[cfg(feature = "std")]
pub fn rcp_dyn(d: &[u64], rcp: &mut [u64]) {
    if !reciprocal_preflight(d, rcp) {
        return;
    }
    let algorithm = rcp_alg_dispatch(rcp.len(), k::div::dyn_rcp_knuth_nr());
    rcp_prepared_dyn(d, rcp, algorithm);
}
pub fn rcp_static<const N: usize>(d: &[u64], rcp: &mut [u64]) {
    if !reciprocal_preflight(d, rcp) {
        return;
    }
    let algorithm = rcp_alg_dispatch(rcp.len(), k::div::static_rcp_knuth_nr());
    rcp_prepared_static::<N>(d, rcp, algorithm);
}
/// The reciprocal a dynamic NR division leaves for the next division by a longer prefix of the same
/// divisor, as a Zimmermann root's stages are: each divisor is the previous stage's whole root. Its
/// limbs x[..=p] are the normalized reciprocal at precision p (p = 0: none yet).
#[cfg(feature = "std")]
#[doc(hidden)]
pub struct RcpCarry<'a> {
    x: &'a mut [u64],
    p: usize,
}

#[cfg(feature = "std")]
impl<'a> RcpCarry<'a> {
    pub fn new(x: &'a mut [u64]) -> Self {
        Self { x, p: 0 }
    }

    // A reciprocal wider than the buffer is the top stage's, which nothing reads. One whose quotient
    // failed its band isn't trusted, so the next division starts over.
    fn keep(&mut self, x: &[u64], good: bool) {
        if !good {
            self.p = 0;
        } else if let Some(slot) = self.x.get_mut(..x.len()) {
            slot.copy_from_slice(x);
            self.p = x.len() - 1;
        }
    }
}

/// [`div_dyn`], reading and leaving `carry`.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn div_carry_dyn(n: &[u64], d: &[u64], q: &mut [u64], carry: &mut RcpCarry) -> u64 {
    let Some(r) = division_preflight(n, d, q) else {
        return 0;
    };
    div_prepared(
        &mut DynBackend::new(Some(carry)),
        n,
        d,
        q,
        r,
        dyn_div_alg(&r, false),
    )
}

/// [`div_rem_dyn`], reading and leaving `carry`.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn div_rem_carry_dyn(n: &mut [u64], d: &[u64], q: &mut [u64], carry: &mut RcpCarry) -> u64 {
    let Some(r) = division_preflight(n, d, q) else {
        return 0;
    };
    div_rem_prepared(
        &mut DynBackend::new(Some(carry)),
        n,
        d,
        q,
        r,
        dyn_div_alg(&r, true),
    )
}

/// Minimum quotient-buffer width for trimmed little-endian operands.
///
/// A quotient can have one additional structural top limb. Standard division
/// returns that limb when the output has exactly this length and absorbs it
/// when the output is longer.
pub fn div_quotient_len(n_len: usize, d_len: usize) -> usize {
    assert!(d_len != 0, "Division by zero error");
    n_len.saturating_sub(d_len)
}
#[inline]
fn absorb_div_overflow(out_tail: &mut [u64], overflow: u64) -> u64 {
    if let Some((slot, tail)) = out_tail.split_first_mut() {
        *slot = overflow;
        tail.fill(0);
        0
    } else {
        overflow
    }
}
#[derive(Clone, Copy, Debug)]
pub struct DivisionRequest {
    /// First numerator limb that can affect the requested quotient window.
    n_start: usize,
    /// First nonzero divisor limb.
    d_start: usize,
    /// Divisor width after its low zero limbs.
    d_len: usize,
    /// Quotient body length.
    q_len: usize,
    /// Shift that bit-normalizes the divisor.
    normalization_shift: u8,
}

fn division_request(
    n: &[u64],
    d: &[u64],
    q: &mut [u64],
    requested_body_len: Option<usize>,
) -> Option<DivisionRequest> {
    assert!(
        d.last().is_some_and(|&top| top != 0),
        "division requires a trimmed nonzero divisor"
    );
    assert!(
        n.last().is_none_or(|&top| top != 0),
        "division requires a trimmed numerator"
    );
    let full_body_len = div_quotient_len(n.len(), d.len());
    let requested_body_len = requested_body_len.map_or(full_body_len, |len| len.min(full_body_len));
    debug_assert!(
        q.len() >= requested_body_len,
        "out is not large enough for division"
    );
    let _ = &q[requested_body_len..];

    if n.len() < d.len() {
        q.fill(0);
        return None;
    }
    if requested_body_len == 0 && n.len() == d.len() && cmp_buf(n, d).is_lt() {
        q.fill(0);
        return None;
    }

    q[requested_body_len..].fill(0);
    let quotient_skip = full_body_len - requested_body_len;
    let d_start = d.iter().position(|&limb| limb != 0).unwrap();
    let d_len = d.len() - d_start;

    Some(DivisionRequest {
        n_start: quotient_skip + d_start,
        d_start,
        d_len,
        q_len: requested_body_len,
        normalization_shift: d[d.len() - 1].leading_zeros() as u8,
    })
}
/// Validates and windows the operands of a standard division. `q` must hold at
/// least `div_quotient_len(n.len(), d.len())` limbs.
pub fn division_preflight(n: &[u64], d: &[u64], q: &mut [u64]) -> Option<DivisionRequest> {
    division_request(n, d, q, None)
}
/// Validates a reciprocal request; an empty output requests no work.
pub fn reciprocal_preflight(d: &[u64], rcp: &[u64]) -> bool {
    if rcp.is_empty() {
        return false;
    }
    assert!(
        d.last().is_some_and(|&top| top != 0),
        "reciprocal requires a trimmed nonzero divisor"
    );
    true
}
// The divisor's high window that can affect the requested precision (one limb past it), without
// its low zero limbs.
fn reciprocal_divisor_window(d: &[u64], precision: usize) -> &[u64] {
    debug_assert!(precision != 0);
    let window = &d[d.len() - d.len().min(precision.saturating_add(1))..];
    let first_nonzero = window.iter().position(|&limb| limb != 0).unwrap();
    &window[first_nonzero..]
}
#[inline]
fn debug_assert_rigid_division_shape(n: &[u64], d: &[u64], q: &[u64]) {
    debug_assert!(!d.is_empty());
    debug_assert!(n.len() >= d.len());
    debug_assert_eq!(q.len(), n.len() - d.len());
}
#[inline]
fn debug_assert_full_division_shape(n: &[u64], d: &[u64], q: &[u64]) {
    debug_assert!(!d.is_empty());
    debug_assert!(n.len() >= d.len());
    debug_assert_eq!(q.len(), n.len() - d.len() + 1);
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum RemainderMode {
    Discard,
    Restore,
}

// Pure-`core` allocation and kernel backend for prepared division, reciprocal, and NR drivers.
// StaticScratch guards stay scoped inside `with_scratch` so static stack frames never grow.
trait DivBackend {
    // Some(N) for static scratch capacity N; None for dynamic pooled scratch.
    const CAP: Option<usize>;

    // Full product returning the overflow limb (required by BUG-DIV-03 / nr_exact_correction).
    fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> u64;
    fn lo_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]);
    fn mul_mod_bnm1(&self, a: &[u64], b: &[u64], out: &mut [u64]);
    fn bnm1_rem_modulus(&self, d_len: usize, q_low_len: usize, q_len: usize) -> Option<usize>;
    fn mid_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> (u64, u64);
    fn hi_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> u64;

    fn bz_div_core(
        &self,
        n: &mut [u64],
        n_top: u64,
        d: &[u64],
        out: &mut [u64],
        shift: u8,
        mode: RemainderMode,
    ) -> u64;

    fn with_scratch<const K: usize, const EXTRA: usize, const M: usize, R>(
        lens: [usize; M],
        f: impl FnOnce([&mut [MaybeUninit<u64>]; M]) -> R,
    ) -> R;

    fn with_scratch_init<const K: usize, const EXTRA: usize, const M: usize, R>(
        lens: [usize; M],
        f: impl FnOnce([&mut [u64]; M]) -> R,
    ) -> R;

    fn with_scratch_mixed<const K: usize, const EXTRA: usize, const MU: usize, const MI: usize, R>(
        uninit_lens: [usize; MU],
        init_lens: [usize; MI],
        f: impl FnOnce([&mut [MaybeUninit<u64>]; MU], [&mut [u64]; MI]) -> R,
    ) -> R;

    fn resume_rcp(
        &self,
        _d_work: &[u64],
        _x: &mut [MaybeUninit<u64>],
        _rcp_err: &mut [u64],
        _rcp_cor: &mut [u64],
        _sizes: &[usize],
    ) -> bool {
        false
    }

    fn nr_rcp_fallback(
        &self,
        _d_work: &[u64],
        _x: &mut [MaybeUninit<u64>],
        _rcp_err: &mut [u64],
    ) -> bool {
        false
    }

    fn keep_rcp(&mut self, _x_norm: &[u64], _good: bool) {}

    // Paired NR refinement hooks (overridable on DynBackend for spectrum reuse across mid/hi).
    // On `true`, every limb of `rcp_lo` has been initialized.
    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn nr_refine_rcp(
        &self,
        d: &[u64],
        rcp_lo: &mut [MaybeUninit<u64>],
        rcp_hi: &mut [u64],
        err: &mut [u64],
        cor: &mut [u64],
        p: usize,
        trunc: bool,
    ) -> bool {
        nr_refine_rcp_zero_lo(
            d,
            rcp_lo,
            rcp_hi,
            err,
            cor,
            p,
            trunc,
            &mut |a, b, o| self.mid_mul(a, b, o),
            &mut |a, b, o| self.hi_mul(a, b, o),
        )
    }

    // Karp-Markstein refinement from x_norm, the reciprocal of d 2^sh (x = x_norm << sh is d's):
    // the guarded high product hq (its top h + 1 limbs anchored at digit l - 1), the band
    // err = d q_hi - n, and q from the correction x_norm err. The band uses normalized windows
    // d_top and n_top so dropped lower-column carries stay below the guard. Failed on a rejected
    // band or a wrapped quotient; otherwise the top guard limb says whether exact correction runs.
    #[allow(clippy::too_many_arguments)]
    fn nr_refine_quo(
        &self,
        n: &[u64],
        d_top: &[u64],
        n_top: &[u64],
        _sh: u8,
        x: &[u64],
        x_norm: &[u64],
        hq: &mut [u64],
        err: &mut [u64],
        corr: &mut [u64],
        q: &mut [u64],
        h: usize,
        l: usize,
    ) -> NrEstimate {
        nr_refine_quo_default(self, n, d_top, n_top, x, x_norm, hq, err, corr, q, h, l)
    }
}

#[inline]
fn nr_quo_finish_estimate(
    x_norm: &[u64],
    hq: &[u64],
    c: &mut [u64],
    q: &mut [u64],
    l: usize,
    neg: bool,
) -> NrEstimate {
    let k = c.len() - 1;
    // x_norm's limbs below k aren't subtracted, so a |c| under that error comes out positive:
    // the sign has to come from c. c is narrower than q, so a wrong-signed c wouldn't wrap.
    let neg = neg && {
        sub_buf(&mut c[1..], end_ref(x_norm, k));
        c[k] >> 63 != 0
    };
    if neg {
        twos_comp(c);
    }

    q[..l - 1].fill(0);
    q[l - 1] = hq[2];
    q[l..].copy_from_slice(&hq[3..]);
    // The estimate is y - c: floor(y + |c|) drops c's fraction, floor(y - c) = y - ceil(c)
    // borrows it. A c with no fraction reads guard 0 below, so correction restores the extra 1.
    let wrapped = if neg {
        add_buf(q, &c[GUARD..])
    } else {
        sub_buf(q, &c[GUARD..]) || dec_buf(q)
    };
    if wrapped {
        return NrEstimate::Failed;
    }

    // Truncated products can be off by a few ulps at the second guard limb, so only the top
    // guard limb proves the floor: an estimate within B^-1 of an integer boundary is ambiguous.
    let guard = c[GUARD - 1];
    if guard == 0 || guard == u64::MAX {
        NrEstimate::NeedsCorrection
    } else {
        NrEstimate::Exact
    }
}

#[allow(clippy::too_many_arguments)]
fn nr_refine_quo_default<B: DivBackend + ?Sized>(
    backend: &B,
    n: &[u64],
    d_top: &[u64],
    n_top: &[u64],
    x: &[u64],
    x_norm: &[u64],
    hq: &mut [u64],
    err: &mut [u64],
    corr: &mut [u64],
    q: &mut [u64],
    h: usize,
    l: usize,
) -> NrEstimate {
    let hq = &mut hq[..h + 3];
    hq[h + 2] = backend.hi_mul(n, x, &mut hq[..h + 2]);
    let y = end_ref(hq, h + 1);
    let Some((neg, e_len)) = nr_err_band(d_top, y, n_top, err, h, h + 3, &mut |a, b, o| {
        backend.mid_mul(a, b, o)
    }) else {
        return NrEstimate::Failed;
    };

    // corr[i] is quotient digit i - GUARD; the window top tracks err's top so
    // k floats with e_len while the digit alignment stays fixed.
    let k = e_len + l - h + 1;
    let c = &mut corr[..k + 1];
    c[k] = backend.hi_mul(x_norm, &err[..e_len], &mut c[..k]);
    nr_quo_finish_estimate(x_norm, hq, c, q, l, neg)
}

struct StaticBackend<const N: usize>;

impl<const N: usize> DivBackend for StaticBackend<N> {
    const CAP: Option<usize> = Some(N);

    #[inline]
    fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
        mul_static::<N>(a, b, out)
    }

    #[inline]
    fn lo_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        lo_mul_static::<N>(a, b, out);
    }

    #[inline]
    fn mul_mod_bnm1(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        mul_mod_bnm1_static::<N>(a, b, out);
    }

    #[inline]
    fn bnm1_rem_modulus(&self, d_len: usize, q_low_len: usize, q_len: usize) -> Option<usize> {
        let min_len = d_len.min(q_low_len);
        if min_len < k::mul_floors::bnm1_floor() {
            return None;
        }
        let m = bnm1_size(d_len + 1);
        let q_fold_len = if q_len > m { m } else { 0 };
        if m > N
            || m > crate::utils::FFT_BNM1_16BIT_CUTOFF
            || m >= d_len + q_low_len
            || 2 * m + q_fold_len > 2 * N
        {
            return None;
        }
        matches!(
            static_dispatch(d_len.max(q_low_len), min_len),
            StaticDispatch::FFT | StaticDispatch::NTT
        )
        .then_some(m)
    }

    #[inline]
    fn mid_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> (u64, u64) {
        mid_mul_static::<N>(a, b, out)
    }

    #[inline]
    fn hi_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
        hi_mul_static::<N>(a, b, out)
    }

    #[inline]
    fn bz_div_core(
        &self,
        n: &mut [u64],
        n_top: u64,
        d: &[u64],
        out: &mut [u64],
        shift: u8,
        mode: RemainderMode,
    ) -> u64 {
        bz_div_core_static::<N>(n, n_top, d, out, shift, mode)
    }

    #[inline(never)]
    fn with_scratch<const K: usize, const EXTRA: usize, const M: usize, R>(
        lens: [usize; M],
        f: impl FnOnce([&mut [MaybeUninit<u64>]; M]) -> R,
    ) -> R {
        let mut scratch = StaticScratch::<N, K, EXTRA>::new();
        f(scratch.get_splits_uninit(lens))
    }

    #[inline(never)]
    fn with_scratch_init<const K: usize, const EXTRA: usize, const M: usize, R>(
        lens: [usize; M],
        f: impl FnOnce([&mut [u64]; M]) -> R,
    ) -> R {
        let mut scratch = StaticScratch::<N, K, EXTRA>::new();
        f(scratch.get_splits_uninit(lens).map(init_zero))
    }

    #[inline(never)]
    fn with_scratch_mixed<
        const K: usize,
        const EXTRA: usize,
        const MU: usize,
        const MI: usize,
        R,
    >(
        uninit_lens: [usize; MU],
        init_lens: [usize; MI],
        f: impl FnOnce([&mut [MaybeUninit<u64>]; MU], [&mut [u64]; MI]) -> R,
    ) -> R {
        let total = uninit_lens
            .iter()
            .chain(init_lens.iter())
            .copied()
            .try_fold(0usize, usize::checked_add)
            .expect("scratch split size overflow");
        let mut scratch = StaticScratch::<N, K, EXTRA>::new();
        let mut rest = scratch.get_uninit(total);
        let uninits = uninit_lens.map(|n| split_uninit_off(&mut rest, n));
        let inits = init_lens.map(|n| init_zero(split_uninit_off(&mut rest, n)));
        f(uninits, inits)
    }
}

#[cfg(feature = "std")]
struct DynBackend<'a, 'b> {
    carry: Option<&'a mut RcpCarry<'b>>,
}

#[cfg(feature = "std")]
impl<'a, 'b> DynBackend<'a, 'b> {
    #[inline(always)]
    fn new(carry: Option<&'a mut RcpCarry<'b>>) -> Self {
        Self { carry }
    }
}

#[cfg(feature = "std")]
impl DivBackend for DynBackend<'_, '_> {
    const CAP: Option<usize> = None;

    #[inline]
    fn mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
        mul_dyn(a, b, out)
    }

    #[inline]
    fn lo_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        lo_mul_dyn(a, b, out);
    }

    #[inline]
    fn mul_mod_bnm1(&self, a: &[u64], b: &[u64], out: &mut [u64]) {
        mul_mod_bnm1_dyn(a, b, out);
    }

    #[inline]
    fn bnm1_rem_modulus(&self, d_len: usize, q_low_len: usize, _q_len: usize) -> Option<usize> {
        let min_len = d_len.min(q_low_len);
        if min_len < k::mul_floors::bnm1_floor() {
            return None;
        }
        let m = bnm1_size(d_len + 1);
        if m > bigbits_ntt::SpectrumPlan::MAX_LEN64 || m >= d_len + q_low_len {
            return None;
        }
        matches!(
            dyn_dispatch(d_len.max(q_low_len), min_len),
            MulDynDispatch::FFT | MulDynDispatch::NTT
        )
        .then_some(m)
    }

    #[inline]
    fn mid_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> (u64, u64) {
        mid_mul_dyn(a, b, out)
    }

    #[inline]
    fn hi_mul(&self, a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
        hi_mul_dyn(a, b, out)
    }

    #[inline]
    fn bz_div_core(
        &self,
        n: &mut [u64],
        n_top: u64,
        d: &[u64],
        out: &mut [u64],
        shift: u8,
        mode: RemainderMode,
    ) -> u64 {
        bz_div_core_dyn(n, n_top, d, out, shift, mode)
    }

    #[inline]
    fn with_scratch<const K: usize, const EXTRA: usize, const M: usize, R>(
        lens: [usize; M],
        f: impl FnOnce([&mut [MaybeUninit<u64>]; M]) -> R,
    ) -> R {
        let total = lens.iter().copied().fold(0usize, usize::saturating_add);
        let mut scratch = DynScratch::acquire_for(total);
        // SAFETY: `get_splits_init` initializes every limb (and keeps `init_len` warm in the
        // pool); callers only write initialized `u64` limbs through the returned slices.
        f(scratch
            .get_splits_init(lens)
            .map(|s| unsafe { as_uninit_mut(s) }))
    }

    #[inline]
    fn with_scratch_init<const K: usize, const EXTRA: usize, const M: usize, R>(
        lens: [usize; M],
        f: impl FnOnce([&mut [u64]; M]) -> R,
    ) -> R {
        let total = lens.iter().copied().fold(0usize, usize::saturating_add);
        let mut scratch = DynScratch::acquire_for(total);
        f(scratch.get_splits_init(lens))
    }

    #[inline]
    fn with_scratch_mixed<
        const K: usize,
        const EXTRA: usize,
        const MU: usize,
        const MI: usize,
        R,
    >(
        uninit_lens: [usize; MU],
        init_lens: [usize; MI],
        f: impl FnOnce([&mut [MaybeUninit<u64>]; MU], [&mut [u64]; MI]) -> R,
    ) -> R {
        let total = uninit_lens
            .iter()
            .chain(init_lens.iter())
            .copied()
            .try_fold(0usize, usize::checked_add)
            .expect("scratch split size overflow");
        let mut scratch = DynScratch::acquire_for(total);
        let mut rest = scratch.get_init(total);
        // SAFETY: `get_init` initialized every limb; callers never write `MaybeUninit::uninit()`.
        let uninits = uninit_lens.map(|n| unsafe { as_uninit_mut(split_init_off(&mut rest, n)) });
        let inits = init_lens.map(|n| split_init_off(&mut rest, n));
        f(uninits, inits)
    }

    fn resume_rcp(
        &self,
        d_work: &[u64],
        x: &mut [MaybeUninit<u64>],
        rcp_err: &mut [u64],
        rcp_cor: &mut [u64],
        sizes: &[usize],
    ) -> bool {
        self.carry
            .as_deref()
            .is_some_and(|c| nr_rcp_resume_uninit(self, c, d_work, x, rcp_err, rcp_cor, sizes))
    }

    fn nr_rcp_fallback(
        &self,
        d_work: &[u64],
        x: &mut [MaybeUninit<u64>],
        rcp_err: &mut [u64],
    ) -> bool {
        // Exact normalized quotient plus Newton division's upward bias.
        let x = init_zero(x);
        knuth_rcp_normalized(d_work, x, &mut rcp_err[..d_work.len()], 1);
        inc_buf(x);
        true
    }

    fn keep_rcp(&mut self, x_norm: &[u64], good: bool) {
        if let Some(c) = self.carry.as_deref_mut() {
            c.keep(x_norm, good);
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[inline]
    fn nr_refine_rcp(
        &self,
        d: &[u64],
        rcp_lo: &mut [MaybeUninit<u64>],
        rcp_hi: &mut [u64],
        err: &mut [u64],
        cor: &mut [u64],
        p: usize,
        trunc: bool,
    ) -> bool {
        let skip = trunc as usize;
        debug_assert_eq!(rcp_hi.len(), p + 1);
        debug_assert_eq!(rcp_lo.len() + rcp_hi.len() + skip, 2 * p + 1);
        let cap = (2 * p + 1).min(err.len() - 1);
        let Some((top, (neg, e_len))) = nr_rcp_shared_dyn(d, rcp_hi, err, cor, |err, carry| {
            let (neg, e_len) = nr_err_band_tail(d, rcp_hi, &[], err, p, cap, carry)?;
            Some((e_len, e_len - 1, (neg, e_len)))
        }) else {
            return false;
        };
        let c = &mut cor[..e_len];
        c[e_len - 1] = top;
        apply_rcp_correction_zero_lo(rcp_lo, rcp_hi, c, e_len - p - 1, skip, neg);
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn nr_refine_quo(
        &self,
        n: &[u64],
        d_top: &[u64],
        n_top: &[u64],
        sh: u8,
        x: &[u64],
        x_norm: &[u64],
        hq: &mut [u64],
        err: &mut [u64],
        corr: &mut [u64],
        q: &mut [u64],
        h: usize,
        l: usize,
    ) -> NrEstimate {
        // CRITICAL GUARD (OPT-DIV-04): `n_top` is an exact top window of `n << sh` without
        // truncating high bits ONLY when `n[n.len() - 1].leading_zeros() >= sh as u32`.
        // Fall back to separate `(n, x)` when `< sh` or below transform-guarded `hi_mul` floor.
        if n[n.len() - 1].leading_zeros() < sh as u32 || h + 2 <= k::mul_floors::dyn_partial_mul() {
            return nr_refine_quo_default(self, n, d_top, n_top, x, x_norm, hq, err, corr, q, h, l);
        }
        let hq = &mut hq[..h + 3];
        let Some((hq_top, corr_top, (neg, k))) = nr_quo_shared_dyn(
            n_top,
            x_norm,
            &mut hq[..h + 2],
            err,
            corr,
            |hq_lo, hq_top, err| {
                let mut y_guard = DynScratch::acquire_for(h + 1);
                let y = y_guard.get_init(h + 1);
                y[..h].copy_from_slice(&hq_lo[2..]);
                y[h] = hq_top;
                let (neg, e_len) = nr_err_band(d_top, y, n_top, err, h, h + 3, &mut |a, b, o| {
                    self.mid_mul(a, b, o)
                })?;
                let k = e_len + l - h + 1;
                Some((e_len, k, (neg, k)))
            },
        ) else {
            return NrEstimate::Failed;
        };
        hq[h + 2] = hq_top;
        let c = &mut corr[..k + 1];
        c[k] = corr_top;
        nr_quo_finish_estimate(x_norm, hq, c, q, l, neg)
    }
}

// An NR attempt writes the q_len + 1 limb quotient: into q when it has room for the structural
// top limb, else into a temporary from B::with_scratch (body copied back, top limb returned).
// None means NR failed with n intact, and the driver retries with BZ.
fn nr_first<B: DivBackend>(
    q: &mut [u64],
    q_len: usize,
    mut attempt: impl FnMut(&mut [u64]) -> bool,
) -> Option<u64> {
    let full = q_len + 1;
    if q.len() >= full {
        return attempt(&mut q[..full]).then(|| {
            q[full..].fill(0);
            0
        });
    }
    // The full quotient fits static capacity N too: q_len + 1 <= n.len() <= N.
    B::with_scratch_init::<1, 0, 1, _>([full], |[t]| {
        attempt(t).then(|| {
            q.copy_from_slice(&t[..q_len]);
            t[q_len]
        })
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_classical_div<B: DivBackend>(
    backend: &B,
    n: &mut [u64],
    n_top: u64,
    d: &[u64],
    q: &mut [u64],
    q_tail: &mut [u64],
    shift: u8,
    algorithm: DivAlg,
    mode: RemainderMode,
) -> u64 {
    let overflow = match algorithm {
        DivAlg::Knuth => knuth_div_rem_core(n, n_top, d, q, shift, mode),
        _ => backend.bz_div_core(n, n_top, d, q, shift, mode),
    };
    absorb_div_overflow(q_tail, overflow)
}

fn div_prepared<B: DivBackend>(
    backend: &mut B,
    n: &[u64],
    d: &[u64],
    q: &mut [u64],
    request: DivisionRequest,
    mut algorithm: DivAlg,
) -> u64 {
    let (n, d) = (&n[request.n_start..], &d[request.d_start..]);
    if let Some(cap) = B::CAP {
        assert!(
            n.len() <= cap && d.len() <= cap && q[..request.q_len].len() <= cap,
            "prepared division operands exceed static capacity"
        );
    }
    if algorithm == DivAlg::NR {
        let attempt = |q: &mut [u64]| {
            debug_assert_full_division_shape(n, d, q);
            match nr_quo_est(backend, n, d, q) {
                NrEstimate::Exact => true,
                NrEstimate::Failed => false,
                NrEstimate::NeedsCorrection => {
                    B::with_scratch_mixed::<2, 0, 1, 1, _>([n.len()], [n.len()], |[num], [prod]| {
                        let num = init_copy(num, n);
                        nr_exact_correction(num, d, q, prod, &mut |a, b, o| backend.mul(a, b, o))
                    })
                }
            }
        };
        if let Some(overflow) = nr_first::<B>(q, request.q_len, attempt) {
            return overflow;
        }
        algorithm = DivAlg::BZ;
    }
    let (q, q_tail) = q.split_at_mut(request.q_len);
    debug_assert_rigid_division_shape(n, d, q);
    if d.len() == 1 {
        return absorb_div_overflow(q_tail, div_prim_into(n, d[0], q).0);
    }
    if d.len() == 2 {
        return absorb_div_overflow(q_tail, div_prim2_into(n, combine_u64(d[0], d[1]), q).0);
    }
    let shift = request.normalization_shift;
    if shift == 0 {
        B::with_scratch::<1, 0, 1, _>([n.len()], |[n_work]| {
            let n_work = init_copy(n_work, n);
            finish_classical_div(
                backend,
                n_work,
                0,
                d,
                q,
                q_tail,
                0,
                algorithm,
                RemainderMode::Discard,
            )
        })
    } else {
        B::with_scratch::<2, 0, 2, _>([n.len(), d.len()], |[n_work, d_work]| {
            let (n_work, n_top) = init_shl_copy(n, n_work, shift);
            let d = init_shl_top_copy(d, d_work, shift);
            finish_classical_div(
                backend,
                n_work,
                n_top,
                d,
                q,
                q_tail,
                shift,
                algorithm,
                RemainderMode::Discard,
            )
        })
    }
}

fn div_rem_prepared<B: DivBackend>(
    backend: &mut B,
    n: &mut [u64],
    d: &[u64],
    q: &mut [u64],
    request: DivisionRequest,
    mut algorithm: DivAlg,
) -> u64 {
    let (n, d) = (&mut n[request.n_start..], &d[request.d_start..]);
    if let Some(cap) = B::CAP {
        assert!(
            n.len() <= cap && d.len() <= cap && q[..request.q_len].len() <= cap,
            "prepared division operands exceed static capacity"
        );
    }
    if algorithm == DivAlg::NR {
        let attempt = |q: &mut [u64]| {
            debug_assert_full_division_shape(n, d, q);
            if nr_quo_est(backend, n, d, q) == NrEstimate::Failed {
                return false;
            }
            // Even a proven quotient needs the windowed product for the remainder.
            // Use cyclic `mul_mod_bnm1` at transform sizes when both `d` and `q_low` are wide,
            // full `mul` for thin `q_low << d` past schoolbook, and `lo_mul` (shrunk `w`-limb
            // scratch) below transform cutoffs.
            let w = d.len() + 1;
            let q_low_len = q.len().min(w);
            if let Some(m) = backend.bnm1_rem_modulus(d.len(), q_low_len, q.len()) {
                let q_fold_len = if q.len() > m { m } else { 0 };
                B::with_scratch_init::<2, 0, 3, _>([m, m, q_fold_len], |[rem, prod, q_fold]| {
                    let Some(rem) =
                        nr_rem_finish_bnm1(n, d, q, rem, prod, q_fold, &mut |a, b, o| {
                            backend.mul_mod_bnm1(a, b, o);
                        })
                    else {
                        return false;
                    };
                    n[..w].copy_from_slice(rem);
                    n[w..].fill(0);
                    true
                })
            } else if !school_at(
                k::mul::kara(),
                d.len().max(q_low_len),
                d.len().min(q_low_len),
            ) && q_low_len <= (w * 7) / 10
            {
                let prod_len = d.len() + q_low_len - 1;
                B::with_scratch_mixed::<2, 0, 1, 1, _>([w], [prod_len], |[rem], [prod]| {
                    let Some(rem) = nr_rem_finish(n, d, q, rem, prod, &mut |a, b, o| {
                        backend.mul(a, b, o);
                    }) else {
                        return false;
                    };
                    n[..w].copy_from_slice(rem);
                    n[w..].fill(0);
                    true
                })
            } else {
                B::with_scratch_mixed::<2, 0, 1, 1, _>([w], [w], |[rem], [prod]| {
                    let Some(rem) = nr_rem_finish(n, d, q, rem, prod, &mut |a, b, o| {
                        backend.lo_mul(a, b, o);
                    }) else {
                        return false;
                    };
                    n[..w].copy_from_slice(rem);
                    n[w..].fill(0);
                    true
                })
            }
        };
        if let Some(overflow) = nr_first::<B>(q, request.q_len, attempt) {
            return overflow;
        }
        algorithm = DivAlg::BZ;
    }
    let (q, q_tail) = q.split_at_mut(request.q_len);
    debug_assert_rigid_division_shape(n, d, q);
    if d.len() == 1 {
        let (overflow, rem) = div_prim_into(n, d[0], q);
        n[0] = rem;
        n[1..].fill(0);
        return absorb_div_overflow(q_tail, overflow);
    }
    if d.len() == 2 {
        let (overflow, rem) = div_prim2_into(n, combine_u64(d[0], d[1]), q);
        n[0] = rem as u64;
        n[1] = (rem >> 64) as u64;
        n[2..].fill(0);
        return absorb_div_overflow(q_tail, overflow);
    }
    let shift = request.normalization_shift;
    if shift == 0 {
        finish_classical_div(
            backend,
            n,
            0,
            d,
            q,
            q_tail,
            0,
            algorithm,
            RemainderMode::Restore,
        )
    } else {
        B::with_scratch::<1, 0, 1, _>([d.len()], |[d_work]| {
            let d = init_shl_top_copy(d, d_work, shift);
            let n_top = shl_buf(n, shift);
            finish_classical_div(
                backend,
                n,
                n_top,
                d,
                q,
                q_tail,
                shift,
                algorithm,
                RemainderMode::Restore,
            )
        })
    }
}

fn rcp_prepared<B: DivBackend>(backend: &B, d: &[u64], rcp: &mut [u64], algorithm: RcpAlg) {
    if let Some(cap) = B::CAP {
        assert!(d.len() <= cap, "reciprocal divisor exceeds static capacity");
        assert!(
            rcp.len() <= cap,
            "reciprocal output exceeds static capacity"
        );
    }
    let d = reciprocal_divisor_window(d, rcp.len());
    if algorithm == RcpAlg::NR && nr_rcp_attempt(backend, d, rcp) {
        return;
    }
    if d.len() == 1 {
        rcp_prim(d[0], rcp);
        return;
    }

    let sh = d[d.len() - 1].leading_zeros() as u8;
    if sh == 0 {
        B::with_scratch::<1, 0, 1, _>([d.len()], |[win]| {
            knuth_rcp_normalized_uninit(d, rcp, win, 1);
        });
    } else {
        B::with_scratch::<2, 0, 2, _>([d.len(), d.len()], |[d_work, win]| {
            let d_work = init_shl_top_copy(d, d_work, sh);
            knuth_rcp_normalized_uninit(d_work, rcp, win, 1u64 << sh);
        });
    }
}

/// Executes the request returned by preflight for these operands and output.
/// Failed NR attempts retry through BZ without modifying the input numerator.
#[cfg(feature = "std")]
pub fn div_prepared_dyn(
    n: &[u64],
    d: &[u64],
    q: &mut [u64],
    request: DivisionRequest,
    algorithm: DivAlg,
) -> u64 {
    div_prepared(&mut DynBackend::new(None), n, d, q, request, algorithm)
}

/// Executes a prepared request with the selected algorithm. A failed NR
/// attempt retries through BZ with the original prepared operands.
#[cfg(feature = "std")]
pub fn div_rem_prepared_dyn(
    n: &mut [u64],
    d: &[u64],
    q: &mut [u64],
    request: DivisionRequest,
    algorithm: DivAlg,
) -> u64 {
    div_rem_prepared(&mut DynBackend::new(None), n, d, q, request, algorithm)
}

/// Executes a prepared request with the selected algorithm. A failed NR
/// attempt retries through BZ with the original prepared operands.
pub fn div_prepared_static<const N: usize>(
    n: &[u64],
    d: &[u64],
    q: &mut [u64],
    request: DivisionRequest,
    algorithm: DivAlg,
) -> u64 {
    div_prepared(&mut StaticBackend::<N>, n, d, q, request, algorithm)
}

/// Executes a prepared request with the selected algorithm. A failed NR
/// attempt retries through BZ with the original prepared operands.
pub fn div_rem_prepared_static<const N: usize>(
    n: &mut [u64],
    d: &[u64],
    q: &mut [u64],
    request: DivisionRequest,
    algorithm: DivAlg,
) -> u64 {
    div_rem_prepared(&mut StaticBackend::<N>, n, d, q, request, algorithm)
}

/// Executes a nonempty reciprocal request after [`reciprocal_preflight`]; Knuth is
/// both the classical path and NR's retry.
#[cfg(feature = "std")]
pub fn rcp_prepared_dyn(d: &[u64], rcp: &mut [u64], algorithm: RcpAlg) {
    rcp_prepared(&DynBackend::new(None), d, rcp, algorithm);
}

/// Static counterpart of [`rcp_prepared_dyn`]; `d` and `rcp` must each fit N limbs.
pub fn rcp_prepared_static<const N: usize>(d: &[u64], rcp: &mut [u64], algorithm: RcpAlg) {
    rcp_prepared(&StaticBackend::<N>, d, rcp, algorithm);
}
// Algorithm 3's 11-bit first estimates, floor((2^19 - 3 2^8) / d9) for d's top 9 bits d9.
static RECIPROCAL_TABLE: [u16; 256] = {
    let mut table = [0u16; 256];
    let mut i = 0;
    while i < 256 {
        table[i] = (((1u64 << 19) - 3 * (1 << 8)) / (i as u64 + 256)) as u16;
        i += 1;
    }
    table
};

// floor((B^2 - 1) / d) - B for a normalized d, without a division: Möller and Granlund's
// algorithm 3 (the table, Newton steps to 22, 35 and 64 bits, a final correction), mod B where
// the paper is.
pub fn reciprocal_2_1(d: u64) -> u64 {
    debug_assert!(d >> 63 == 1);
    let d0 = d & 1;
    let d40 = (d >> 24) + 1;
    let d63 = (d >> 1) + d0;
    let v0 = RECIPROCAL_TABLE[(d >> 55) as usize - 256] as u64;
    let v1 = (v0 << 11)
        .wrapping_sub(v0.wrapping_mul(v0).wrapping_mul(d40) >> 40)
        .wrapping_sub(1);
    let e1 = (1u64 << 60).wrapping_sub(v1.wrapping_mul(d40));
    let v2 = (v1 << 13).wrapping_add(v1.wrapping_mul(e1) >> 47);
    let e2 = ((v2 >> 1) & d0.wrapping_neg()).wrapping_sub(v2.wrapping_mul(d63));
    let v3 = (v2 << 31).wrapping_add(((v2 as u128 * e2 as u128) >> 65) as u64);
    let t = v3 as u128 * d as u128 + d as u128;
    v3.wrapping_sub((t >> 64) as u64).wrapping_sub(d)
}
// floor((B^3 - 1) / (d1 B + d0)) - B from d1's 2/1 reciprocal v1 = reciprocal_2_1(d1):
// lowered by up to 2 for d0 and up to 2 more for v d0 (algorithm 6), as masks: branches
// mispredict when the divisor changes between calls.
#[inline(always)]
pub(crate) fn reciprocal_3_2_from_2_1(d1: u64, d0: u64, v1: u64) -> u64 {
    debug_assert!(d1 >> 63 == 1 && v1 == reciprocal_2_1(d1));
    // d1 v + d0 carried: v -= 1, and once more (p -= d1) if p >= d1; then p -= d1.
    let (p, c1) = d1.wrapping_mul(v1).overflowing_add(d0);
    let ge1 = c1 & (p >= d1);
    let v = v1.wrapping_sub(c1 as u64 + ge1 as u64);
    let p = p
        .wrapping_sub(d1 & (ge1 as u64).wrapping_neg())
        .wrapping_sub(d1 & (c1 as u64).wrapping_neg());
    // p + hi(v d0) carried: v -= 1, and once more if (p lo(v d0)) >= (d1 d0).
    let (t1, t0) = mul_u64(v, d0);
    let (p, c2) = p.overflowing_add(t1);
    let ge2 = c2 & ((p > d1) | ((p == d1) & (t0 >= d0)));
    v.wrapping_sub(c2 as u64 + ge2 as u64)
}
// floor((B^3 - 1) / (d1 B + d0)) - B for a normalized d1 d0.
pub fn reciprocal_3_2(d1: u64, d0: u64) -> u64 {
    reciprocal_3_2_from_2_1(d1, d0, reciprocal_2_1(d1))
}
// (u2 u1 u0) / (d1 d0) for (u2 u1) < (d1 d0), with v = reciprocal_3_2(d1, d0): the quotient limb
// and the remainder's two limbs (algorithm 5). One asm block: each Knuth limb waits on the last
// one's step.
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
pub(crate) fn div_3_2_limb(u2: u64, u1: u64, u0: u64, d1: u64, d0: u64, v: u64) -> (u64, u64, u64) {
    let (q, r1, r0): (u64, u64, u64);
    unsafe {
        asm!(
            // q q0 = v u2 + (u2 u1), in rdx rax.
            "mov rax, {v}",
            "mul {r1}",
            "add rax, {r0}",
            "adc rdx, {r1}",
            // r0 u0 = (u1 - q d1) u0 - d - q d0, the remainder for q + 1
            "sub {u0}, {d0}",
            "sbb {r0}, {d1}",
            "mov {q}, rdx",
            "mov {t}, {d1}",
            "imul {t}, rdx",
            "sub {r0}, {t}",
            "mov {t}, rax",
            "mov rax, {d0}",
            "mul rdx",
            "sub {u0}, rax",
            "sbb {r0}, rdx",
            // r1 rax = r0 u0 + d, kept when r0 >= q0; otherwise r0 u0 and q + 1 (q + CF).
            "mov {r1}, {r0}",
            "mov rax, {u0}",
            "add rax, {d0}",
            "adc {r1}, {d1}",
            "cmp {r0}, {t}",
            "cmovb {r1}, {r0}",
            "cmovb rax, {u0}",
            "adc {q}, 0",
            "mov {r0}, rax",
            // r1 r0 >= d (rare): q += 1, r1 r0 -= d
            "cmp {r0}, {d0}",
            "mov {t}, {r1}",
            "sbb {t}, {d1}",
            "jb 2f",
            "sub {r0}, {d0}",
            "sbb {r1}, {d1}",
            "add {q}, 1",
            "2:",
            r1 = inout(reg) u2 => r1,
            r0 = inout(reg) u1 => r0,
            u0 = inout(reg) u0 => _,
            v = in(reg) v,
            d1 = in(reg) d1,
            d0 = in(reg) d0,
            q = out(reg) q,
            t = out(reg) _,
            out("rax") _,
            out("rdx") _,
            options(pure, nomem, nostack),
        );
    }
    (q, r1, r0)
}
#[cfg(all(not(miri), target_arch = "aarch64"))]
#[inline(always)]
pub(crate) fn div_3_2_limb(u2: u64, u1: u64, u0: u64, d1: u64, d0: u64, v: u64) -> (u64, u64, u64) {
    let (q, r1, r0): (u64, u64, u64);
    unsafe {
        asm!(
            // q q0 = v u2 + (u2 u1)
            "mul {q0}, {v}, {r1}",
            "umulh {q}, {v}, {r1}",
            "adds {q0}, {q0}, {r0}",
            "adc {q}, {q}, {r1}",
            // r0 u0 = (u1 - q d1) u0 - d - q d0, the remainder for q + 1
            "msub {r0}, {q}, {d1}, {r0}",
            "subs {u0}, {u0}, {d0}",
            "sbc {r0}, {r0}, {d1}",
            "mul {t0}, {q}, {d0}",
            "umulh {t1}, {q}, {d0}",
            "subs {u0}, {u0}, {t0}",
            "sbc {r0}, {r0}, {t1}",
            // t1 t0 = r0 u0 + d, kept when r0 >= q0; otherwise r0 u0 and q + 1.
            "adds {t0}, {u0}, {d0}",
            "adc {t1}, {r0}, {d1}",
            "cmp {r0}, {q0}",
            "csel {r1}, {r0}, {t1}, lo",
            "csel {r0}, {u0}, {t0}, lo",
            "cinc {q}, {q}, lo",
            // r1 r0 >= d (rare): q += 1, r1 r0 -= d
            "cmp {r0}, {d0}",
            "sbcs xzr, {r1}, {d1}",
            "b.lo 2f",
            "subs {r0}, {r0}, {d0}",
            "sbc {r1}, {r1}, {d1}",
            "add {q}, {q}, #1",
            "2:",
            r1 = inout(reg) u2 => r1,
            r0 = inout(reg) u1 => r0,
            u0 = inout(reg) u0 => _,
            v = in(reg) v,
            d1 = in(reg) d1,
            d0 = in(reg) d0,
            q = out(reg) q,
            q0 = out(reg) _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    (q, r1, r0)
}
#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline(always)]
pub(crate) fn div_3_2_limb_portable(
    u2: u64,
    u1: u64,
    u0: u64,
    d1: u64,
    d0: u64,
    v: u64,
) -> (u64, u64, u64) {
    debug_assert!(d1 >> 63 == 1 && (u2 < d1 || (u2 == d1 && u1 < d0)));
    // Möller & Granlund algorithm 5: q q0 = v * u2 + (u2, u1).
    let qq0 = (v as u128 * u2 as u128).wrapping_add(((u2 as u128) << 64) | u1 as u128);
    let mut q = (qq0 >> 64) as u64;
    let q0 = qq0 as u64;

    // rem = ((u1 - q * d1) * B + u0) - d - q * d0 mod B^2 (remainder for q + 1).
    let d = ((d1 as u128) << 64) | d0 as u128;
    let u10 = ((u1 as u128) << 64) | u0 as u128;
    let mut rem = u10.wrapping_sub(((q as u128) + 1).wrapping_mul(d));

    // Keep rem and q + 1 when hi(rem) < q0, else add d back and keep q.
    if ((rem >> 64) as u64) < q0 {
        q = q.wrapping_add(1);
    } else {
        rem = rem.wrapping_add(d);
    }

    // Rare correction when rem >= d.
    if rem >= d {
        rem -= d;
        q = q.wrapping_add(1);
    }

    (q, (rem >> 64) as u64, rem as u64)
}
#[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline(always)]
pub(crate) fn div_3_2_limb(u2: u64, u1: u64, u0: u64, d1: u64, d0: u64, v: u64) -> (u64, u64, u64) {
    div_3_2_limb_portable(u2, u1, u0, d1, d0, v)
}

// BMI2 (`mulx`) counterpart of `div_3_2_limb` on x86-64: eliminates fixed-`rax` moves and `mul`
// flag clobbers, and runs `q * d0` concurrently with `(u1, u0) - d`.
// SAFETY: caller must ensure the CPU supports BMI2 (`mulx`).
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
unsafe fn div_3_2_limb_bmi2(
    u2: u64,
    u1: u64,
    u0: u64,
    d1: u64,
    d0: u64,
    v: u64,
) -> (u64, u64, u64) {
    let (q, r1, r0): (u64, u64, u64);
    asm!(
        // q:q0 = v * u2 + (u2, u1); rdx holds u2 across `mulx`.
        "mulx {q}, {q0}, {v}",
        "add {q0}, {r0}",
        "adc {q}, rdx",
        // r0:u0 = (u1 - q*d1):u0 - d - q*d0 (remainder for q + 1).
        "mov rdx, {q}",
        "mulx {t}, {r1}, {d0}",
        "sub {u0}, {d0}",
        "sbb {r0}, {d1}",
        "imul rdx, {d1}",
        "sub {r0}, rdx",
        "sub {u0}, {r1}",
        "sbb {r0}, {t}",
        // r1:t = r0:u0 + d, kept when r0 >= q0; otherwise r0:u0 and q + 1 (q + CF).
        "mov {r1}, {r0}",
        "mov {t}, {u0}",
        "add {t}, {d0}",
        "adc {r1}, {d1}",
        "cmp {r0}, {q0}",
        "cmovb {r1}, {r0}",
        "cmovb {t}, {u0}",
        "adc {q}, 0",
        "mov {r0}, {t}",
        // r1:r0 >= d (rare): q += 1, r1:r0 -= d.
        "cmp {r0}, {d0}",
        "mov {t}, {r1}",
        "sbb {t}, {d1}",
        "jb 2f",
        "sub {r0}, {d0}",
        "sbb {r1}, {d1}",
        "add {q}, 1",
        "2:",
        inout("rdx") u2 => _,
        r0 = inout(reg) u1 => r0,
        u0 = inout(reg) u0 => _,
        v = in(reg) v,
        d1 = in(reg) d1,
        d0 = in(reg) d0,
        r1 = out(reg) r1,
        q = out(reg) q,
        q0 = out(reg) _,
        t = out(reg) _,
        options(pure, nomem, nostack),
    );
    (q, r1, r0)
}

#[inline(always)]
fn div_3_2_limb_for<K: Rows>(
    u2: u64,
    u1: u64,
    u0: u64,
    d1: u64,
    d0: u64,
    v: u64,
) -> (u64, u64, u64) {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    if K::PREFER_COMP {
        // SAFETY: `K::PREFER_COMP` is true only for `Adx`, invoked under `bmi2,adx`.
        return unsafe { div_3_2_limb_bmi2(u2, u1, u0, d1, d0, v) };
    }
    div_3_2_limb(u2, u1, u0, d1, d0, v)
}
// One quotient limb of (of win) / d for a normalized d with (of win) < B d, leaving the remainder
// in win and of zero: a 3/2 step on the top three limbs against d1 d0 (v = reciprocal_3_2), and
// a multiply-subtract on the d.len() - 2 below, whose borrow comes off the step's remainder. The
// step's limb is at most one too big (rare add-back). Top limbs equal to d1 d0 give B - 1.
rows_dispatch!(
    pub fn knuth_est(win: &mut [u64], of: &mut u64, d: &[u64], d1: u64, d0: u64, v: u64) -> u64
    = knuth_est_rows
);

#[inline(always)]
fn knuth_est_rows<K: Rows>(
    win: &mut [u64],
    of: &mut u64,
    d: &[u64],
    d1: u64,
    d0: u64,
    v: u64,
) -> u64 {
    let n = d.len();
    debug_assert_eq!(win.len(), n);
    let (lo, top) = win.split_at_mut(n - 2);
    let (q, r1, r0) = knuth_step_regs::<K, false>(lo, *of, top[1], top[0], d, d1, d0, v);
    top[0] = r0;
    top[1] = r1;
    *of = 0;
    q
}

// One Knuth step with logical (uncomplemented) top limbs `(n2, n1, n0)` in registers and low
// `d.len() - 2` window slice `lo` (complemented iff `COMP`, so `!x + q d = !(x - q d)` uses `K::add`
// when `K::PREFER_COMP` is true). Returns `(q, r1, r0)` with uncomplemented remainder top limbs.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn knuth_step_regs<K: Rows, const COMP: bool>(
    lo: &mut [u64],
    n2: u64,
    n1: u64,
    n0: u64,
    d: &[u64],
    d1: u64,
    d0: u64,
    v: u64,
) -> (u64, u64, u64) {
    debug_assert_eq!(lo.len() + 2, d.len());
    debug_assert!(n2 < d1 || (n2 == d1 && n1 <= d0));
    if n2 == d1 && n1 == d0 {
        let cy = if !lo.is_empty() {
            unsafe {
                if COMP {
                    K::add(u64::MAX, &d[..lo.len()], lo)
                } else {
                    K::sub(u64::MAX, &d[..lo.len()], lo)
                }
            }
        } else {
            0
        };
        // (d1 B^2 + d0 B + n0) - (B - 1)(d1 B + d0) - cy = d1 B + d0 + n0 - cy (always in [0, B^2)).
        let (t0, c0) = d0.overflowing_add(n0);
        let (nr0, b0) = t0.overflowing_sub(cy);
        let nr1 = d1.wrapping_add(c0 as u64).wrapping_sub(b0 as u64);
        return (u64::MAX, nr1, nr0);
    }

    let (mut q, r1, r0) = div_3_2_limb_for::<K>(n2, n1, n0, d1, d0, v);
    let cy = if q != 0 && !lo.is_empty() {
        unsafe {
            if COMP {
                K::add(q, &d[..lo.len()], lo)
            } else {
                K::sub(q, &d[..lo.len()], lo)
            }
        }
    } else {
        0
    };
    let (mut r0, b0) = r0.overflowing_sub(cy);
    let (mut r1, b1) = r1.overflowing_sub(b0 as u64);
    if b1 {
        // Add d back: on !x the low limbs take !x - d = !(x + d), whose borrow is x + d's carry.
        q -= 1;
        let c = if !lo.is_empty() {
            if COMP {
                sub_buf(lo, &d[..lo.len()])
            } else {
                add_buf(lo, &d[..lo.len()])
            }
        } else {
            false
        };
        let (t, c1) = r0.overflowing_add(d0);
        let (t, c2) = t.overflowing_add(c as u64);
        r0 = t;
        r1 = r1.wrapping_add(d1).wrapping_add((c1 | c2) as u64);
    }
    (q, r1, r0)
}
/// Knuth division by a normalized multi-limb `d` with the numerator's overflow
/// limb `of`. `out` needs at least `n.len() - d.len()` limbs; the possible
/// additional quotient limb is returned or absorbed into a longer output.
pub fn div_buf_of(n: &mut [u64], of: &mut u64, d: &[u64], out: &mut [u64]) -> u64 {
    let q_len = n.len() - d.len();
    debug_assert!(out.len() >= q_len, "out is not large enough for division");
    let (out_body, out_tail) = out.split_at_mut(q_len);
    let v = reciprocal_3_2(d[d.len() - 1], d[d.len() - 2]);
    let overflow = knuth_loop(n, Some(of), d, out_body, v, true);
    absorb_div_overflow(out_tail, overflow)
}

/// Divide by normalized `d`, assuming the high divisor-width window of `n` is below `d`.
/// `out` must have exactly `n.len() - d.len()` limbs, and `d.len() >= 2`.
pub fn div_buf_body(n: &mut [u64], d: &[u64], out: &mut [u64]) {
    if n.len() > d.len() {
        let v = reciprocal_3_2(d[d.len() - 1], d[d.len() - 2]);
        knuth_loop(n, None, d, out, v, true);
    }
}

// Knuth's quotient limbs: `(of n[q_len..])` first when `of` is given, then one per limb below.
// Keeps `(r1, r0)` in locals across steps, complements only when `K::PREFER_COMP && q_len > 2`,
// and restores `n[..d.len()]` with `n[d.len()..]` zeroed only when `restore` is true.
rows_dispatch!(
    fn knuth_loop(
        n: &mut [u64],
        of: Option<&mut u64>,
        d: &[u64],
        out: &mut [u64],
        v: u64,
        restore: bool,
    ) -> u64
    = knuth_loop_rows
);

#[inline(always)]
fn knuth_loop_body<K: Rows, const COMP: bool>(
    n: &mut [u64],
    of: Option<&mut u64>,
    d: &[u64],
    out: &mut [u64],
    v: u64,
    restore: bool,
) -> u64 {
    let (dn, q_len) = (d.len(), n.len() - d.len());
    debug_assert_eq!(out.len(), q_len);
    let (d1, d0) = (d[dn - 1], d[dn - 2]);
    let flip = |x: u64| if COMP { !x } else { x };
    let n_len = n.len();
    let mut r1 = n[n_len - 1];
    let mut r0 = n[n_len - 2];
    if COMP {
        n[..n_len - 2].iter_mut().for_each(|x| *x = !*x);
    }
    let top = of.map_or(0, |of_ref| {
        let (q, nr1, nr0) = knuth_step_regs::<K, COMP>(
            &mut n[q_len..q_len + dn - 2],
            *of_ref,
            r1,
            r0,
            d,
            d1,
            d0,
            v,
        );
        r1 = nr1;
        r0 = nr0;
        *of_ref = 0;
        q
    });
    for i in (0..q_len).rev() {
        let n0 = flip(n[i + dn - 2]);
        let (q, nr1, nr0) =
            knuth_step_regs::<K, COMP>(&mut n[i..i + dn - 2], r1, r0, n0, d, d1, d0, v);
        out[i] = q;
        r1 = nr1;
        r0 = nr0;
    }
    if restore {
        if COMP {
            n[..dn - 2].iter_mut().for_each(|x| *x = !*x);
        }
        n[dn - 2] = r0;
        n[dn - 1] = r1;
        n[dn..].fill(0);
    }
    top
}

#[inline(always)]
fn knuth_loop_rows<K: Rows>(
    n: &mut [u64],
    of: Option<&mut u64>,
    d: &[u64],
    out: &mut [u64],
    v: u64,
    restore: bool,
) -> u64 {
    let q_len = n.len() - d.len();
    if K::PREFER_COMP && q_len > 2 {
        knuth_loop_body::<K, true>(n, of, d, out, v, restore)
    } else {
        knuth_loop_body::<K, false>(n, of, d, out, v, restore)
    }
}

fn knuth_div_rem_core(
    n: &mut [u64],
    mut overflow: u64,
    d: &[u64],
    q: &mut [u64],
    normalization_shift: u8,
    remainder_mode: RemainderMode,
) -> u64 {
    debug_assert_rigid_division_shape(n, d, q);
    debug_assert!(d.len() >= 2);
    debug_assert_eq!(d[d.len() - 1].leading_zeros(), 0);

    let v = reciprocal_3_2(d[d.len() - 1], d[d.len() - 2]);
    let restore = remainder_mode == RemainderMode::Restore;
    let quotient_overflow = knuth_loop(n, Some(&mut overflow), d, q, v, restore);
    debug_assert_eq!(
        overflow, 0,
        "Knuth division left an overflow remainder limb"
    );
    if restore {
        debug_assert!(n[d.len()..].iter().all(|&limb| limb == 0));
        shr_buf(&mut n[..d.len()], normalization_shift);
    }
    quotient_overflow
}
// Divides `(top_rem * B^buf.len() + buf) / d` in place for `d > 1`, `top_rem < d`, and nonempty
// `buf`, returning the remainder.
#[inline(always)]
fn div_prim_norm(buf: &mut [u64], d: u64, top_rem: u64) -> u64 {
    debug_assert!(!buf.is_empty() && d > 1 && top_rem < d);
    let s = d.leading_zeros();
    let dn = d << s;
    let v = reciprocal_2_1(dn);
    // Two shifts so s = 0 gives 0 rather than a shift by 64.
    let r = (top_rem << s) | ((buf[buf.len() - 1] >> 1) >> (63 - s));
    unsafe { div_prim_asm(buf, dn, v, s, r) >> s }
}
// n / d for a one-limb d: the low n.len() - 1 quotient limbs into q, returning the top one and
// the remainder. div_prim's loop runs over q (n's low limbs) from the top limb's remainder.
fn div_prim_into(n: &[u64], d: u64, q: &mut [u64]) -> (u64, u64) {
    debug_assert_eq!(q.len() + 1, n.len());
    let top = n[n.len() - 1];
    let (overflow, r) = (top / d, top % d);
    q.copy_from_slice(&n[..q.len()]);
    if q.is_empty() || d == 1 {
        return (overflow, r);
    }
    (overflow, div_prim_norm(q, d, r))
}

// n / d for a two-limb d (> u64::MAX): the low n.len() - 2 quotient limbs into q, returning the
// top quotient limb and the 128-bit remainder. Mirrors `div_prim_into` via `div_prim2_asm`.
fn div_prim2_into(n: &[u64], d: u128, q: &mut [u64]) -> (u64, u128) {
    debug_assert!(d > u64::MAX as u128);
    debug_assert_eq!(q.len() + 2, n.len());
    let (n_lo, n_hi) = (n[q.len()], n[q.len() + 1]);
    let top = combine_u64(n_lo, n_hi);
    q.copy_from_slice(&n[..q.len()]);
    if q.is_empty() && top < d {
        return (0, top);
    }

    let s = d.leading_zeros();
    let dn = d << s;
    let (d1, d0) = ((dn >> 64) as u64, dn as u64);
    let v = reciprocal_3_2(d1, d0);

    // Divide top * 2^s by dn = d * 2^s via a single 3/2 step (avoiding `__udivmodti4`).
    // Since d >= B and top < B^2, top * 2^s < B * dn, so (u2, u1) < (d1, d0) always holds.
    let (overflow, r1, rem0) = if top < d {
        let top_s = top << s;
        (0, (top_s >> 64) as u64, top_s as u64)
    } else {
        let ns = 63 - s;
        let u2 = (n_hi >> 1) >> ns;
        let u1 = (n_hi << s) | ((n_lo >> 1) >> ns);
        let u0 = n_lo << s;
        div_3_2_limb(u2, u1, u0, d1, d0, v)
    };
    if q.is_empty() {
        return (overflow, combine_u64(rem0, r1) >> s);
    }
    let r0 = rem0 | ((q[q.len() - 1] >> 1) >> (63 - s));
    let rem = unsafe { div_prim2_asm(q, d1, d0, v, s, r1, r0) >> s };
    (overflow, rem)
}
pub fn div_3_2(
    n: &mut [u64],
    d: &[u64],
    d_lo_len: usize,
    q: &mut [u64],
    scratch: &mut [u64],
    mul_alg: &mut dyn FnMut(&mut [u64], &[u64], &mut [u64]),
) {
    let q_len = q.len();
    let (d_lo, d_hi) = d.split_at(d_lo_len);
    if cmp_buf(&n[d.len()..], d_hi) == core::cmp::Ordering::Less {
        div_2_1(&mut n[d_lo_len..], d_hi, q, scratch, mul_alg);
    } else {
        q.fill(u64::MAX);
        sub_buf(&mut n[d.len()..], d_hi);
        add_buf(&mut n[d_lo_len..], d_hi);
    }

    // The product takes the quotient piece at its significant width. A block on a padded
    // numerator has a quotient with zero top limbs, and of the product algorithms only the FFT
    // trims its operands itself: schoolbook and Karatsuba would multiply the zeros through. A
    // zero piece has no product to subtract at all.
    let q_sig = buf_len(q);
    debug_assert!(q_sig <= q_len);
    if q_sig == 0 {
        return;
    }
    let m = &mut scratch[..q_sig + d_lo_len];
    *m.last_mut().unwrap() = 0;
    mul_alg(&mut q[..q_sig], d_lo, m);
    if sub_buf(n, m) {
        dec_buf(q);
        if !add_buf(n, d) {
            dec_buf(q);
            add_buf(n, d);
        }
    }
}
pub fn div_2_1(
    n: &mut [u64],
    d: &[u64],
    q: &mut [u64],
    scratch: &mut [u64],
    mul_alg: &mut dyn FnMut(&mut [u64], &[u64], &mut [u64]),
) {
    let dlen = d.len();
    let lo = dlen / 2;
    let hi = dlen - lo;
    // Fast filter for padded top blocks (`body < dlen / 2`) or sparse numerators where `q_hi == 0`.
    if n[2 * dlen - 1] == 0 && cmp_buf(&n[lo..], d).is_lt() {
        let (q_lo, q_hi) = q.split_at_mut(lo);
        q_hi.fill(0);
        if n[dlen + lo - 1] == 0 && cmp_buf(&n[..dlen + lo], d).is_lt() {
            q_lo.fill(0);
            return;
        }
        if dlen <= k::div::bz() {
            div_buf_body(&mut n[..dlen + lo], d, q_lo);
        } else {
            div_3_2(&mut n[..dlen + lo], d, hi, q_lo, scratch, mul_alg);
        }
        return;
    }

    if dlen <= k::div::bz() {
        // The 2/1 invariant already proves the structural top quotient limb is
        // zero, so do not pay for estimating it in every recursive base case.
        debug_assert!(cmp_buf(&n[dlen..], d).is_lt());
        div_buf_body(n, d, q);
        return;
    }

    let (q_lo, q_hi) = q.split_at_mut(lo);

    div_3_2(&mut n[lo..], d, lo, q_hi, scratch, mul_alg);
    div_3_2(&mut n[..dlen + lo], d, hi, q_lo, scratch, mul_alg);
}
pub fn bz_top_block_knuth_work(dlen: usize, qlen: usize) -> f64 {
    (dlen as f64) * (qlen as f64)
}
// A 2/1 block's work for static BZ's top block, in the form of the tier mul_static runs d x d
// on (its own dispatch: static code reads no dynamic equation).
pub fn bz_2_1_cost(d: usize) -> f64 {
    let df = d as f64;
    match static_dispatch(d, d) {
        StaticDispatch::Prim | StaticDispatch::Prim2 | StaticDispatch::School => df * df,
        StaticDispatch::Karatsuba | StaticDispatch::Toom3 => {
            k::div::bz_2_1_school_to_karatsuba() * fmath::powf(df, 1.5849625007)
        }
        StaticDispatch::FFT | StaticDispatch::NTT => {
            let log = fmath::log2(df);
            k::div::bz_2_1_karatsuba_to_fft() * df * log * log
        }
    }
}
pub fn use_bz_for_top_block(dlen: usize, qlen: usize) -> bool {
    use_bz_for_top_block_at(dlen, qlen, k::div::bz(), k::div::bz_top_padded_cost_scale())
}
// The rule at an explicit leaf and scale (invariant 6).
pub fn use_bz_for_top_block_at(dlen: usize, qlen: usize, leaf: usize, scale: f64) -> bool {
    dlen > leaf && qlen != 0 && scale * bz_2_1_cost(dlen) <= bz_top_block_knuth_work(dlen, qlen)
}
// Burnikel-Ziegler on a normalized-divisor request: the top block (Knuth, or with top_n of
// 2 d.len() limbs, BZ's 2/1 on the block padded to full size), then the 2/1 blocks below.
// scratch holds 2 d.len() limbs with top_n, else d.len().
#[allow(clippy::too_many_arguments)]
fn bz_div_core(
    n: &mut [u64],
    mut last_n: u64,
    d: &[u64],
    out: &mut [u64],
    shift: u8,
    mode: RemainderMode,
    top_n: Option<&mut [MaybeUninit<u64>]>,
    scratch: &mut [u64],
    mut mul: impl FnMut(&mut [u64], &[u64], &mut [u64]),
) -> u64 {
    debug_assert_rigid_division_shape(n, d, out);
    let dlen = d.len();
    debug_assert!(dlen >= 2);
    debug_assert_eq!(d[dlen - 1].leading_zeros(), 0);
    let blocks = (n.len() - dlen) / dlen;
    let init_idx = dlen * blocks;
    let init_len = n.len() - init_idx;
    let overflow = if let Some(top_n) = top_n {
        let body = init_len - dlen;
        let (q_tmp, div_scratch) = scratch[..2 * dlen].split_at_mut(dlen);
        {
            let (lo, hi) = top_n.split_at_mut(init_len);
            init_copy(lo, &n[init_idx..]);
            let (mid, pad) = hi.split_at_mut(1);
            mid[0].write(last_n);
            init_zero(pad);
        }
        // SAFETY: `top_n` was completely initialized across `..init_len`, `init_len`, and `init_len + 1..`.
        let top_n = unsafe { assume_init_mut(top_n) };
        div_2_1(top_n, d, q_tmp, div_scratch, &mut mul);
        out[init_idx..init_idx + body].copy_from_slice(&q_tmp[..body]);
        n[init_idx..init_idx + dlen].copy_from_slice(&top_n[..dlen]);
        n[init_idx + dlen..].fill(0);
        q_tmp[body]
    } else {
        div_buf_of(&mut n[init_idx..], &mut last_n, d, &mut out[init_idx..])
    };
    for i in (0..blocks).rev() {
        let idx = dlen * i;
        div_2_1(
            &mut n[idx..idx + 2 * dlen],
            d,
            &mut out[idx..idx + dlen],
            &mut scratch[..dlen],
            &mut mul,
        );
    }
    if mode == RemainderMode::Restore {
        debug_assert!(n[dlen..].iter().all(|&limb| limb == 0));
        shr_buf(&mut n[..dlen], shift);
    }
    overflow
}

#[cfg(feature = "std")]
fn bz_div_core_dyn(
    n: &mut [u64],
    n_top: u64,
    d: &[u64],
    out: &mut [u64],
    shift: u8,
    mode: RemainderMode,
) -> u64 {
    let dlen = d.len();
    let top = dyn_bz_top_padded(dlen, (n.len() - dlen) % dlen + 1);
    let (top_len, s_len) = if top { (2 * dlen, 2 * dlen) } else { (0, dlen) };
    let mut scratch = DynScratch::acquire_for(top_len + s_len);
    let [top_n, s] = scratch.get_splits_init([top_len, s_len]);
    let mul = |a: &mut [u64], b: &[u64], o: &mut [u64]| {
        mul_dyn(a, b, o);
    };
    // SAFETY: `top_n` was initialized by `get_splits_init` and `bz_div_core` only writes `u64`s.
    let top_n = top.then(|| unsafe { as_uninit_mut(top_n) });
    bz_div_core(n, n_top, d, out, shift, mode, top_n, s, mul)
}

// bz_div_core_dyn on stack scratch, in the smallest frame this shape needs: d.len() limbs of 2/1
// scratch, or 4 d.len() with the padded top block (which only fits 2 N for a divisor of at most
// N / 2 limbs).
fn bz_div_core_static<const N: usize>(
    n: &mut [u64],
    n_top: u64,
    d: &[u64],
    out: &mut [u64],
    shift: u8,
    mode: RemainderMode,
) -> u64 {
    let dlen = d.len();
    let top = use_bz_for_top_block(dlen, (n.len() - dlen) % dlen + 1);
    match (top, dlen <= N / 2) {
        (false, _) => bz_div_core_on::<N, 1>(n, n_top, d, out, shift, mode, false),
        (true, true) => bz_div_core_on::<N, 2>(n, n_top, d, out, shift, mode, true),
        (true, false) => bz_div_core_on::<N, 4>(n, n_top, d, out, shift, mode, true),
    }
}

// Its own frame for each K, so a call holds only the guard it picked.
#[inline(never)]
fn bz_div_core_on<const N: usize, const K: usize>(
    n: &mut [u64],
    n_top: u64,
    d: &[u64],
    out: &mut [u64],
    shift: u8,
    mode: RemainderMode,
    top: bool,
) -> u64 {
    let dlen = d.len();
    let mul = |a: &mut [u64], b: &[u64], o: &mut [u64]| {
        mul_static::<N>(a, b, o);
    };
    let mut scratch = StaticScratch::<N, K>::new();
    let [top_n, s] = scratch.get_splits_uninit(if top { [2 * dlen, 2 * dlen] } else { [0, dlen] });
    let s = init_zero(s);
    bz_div_core(n, n_top, d, out, shift, mode, top.then_some(top_n), s, mul)
}

pub fn nr_rcp_schedule(p_target: usize, sizes: &mut [usize; 64]) -> usize {
    let mut steps = 0;
    let mut q = p_target;
    while q > 1 {
        sizes[steps] = q;
        steps += 1;
        q = (q >> 1) + (q & 1);
    }
    steps
}

struct NrRcpPlan {
    sizes: [usize; 64],
    steps: usize,
    pen_p: usize,
    d_len: usize,
}

impl NrRcpPlan {
    #[inline]
    fn sizes(&self) -> &[usize] {
        &self.sizes[..self.steps]
    }
}

#[inline]
fn nr_rcp_plan(p_target: usize) -> NrRcpPlan {
    let mut plan = NrRcpPlan {
        sizes: [0usize; 64],
        steps: 0,
        pen_p: 1,
        d_len: 3,
    };
    plan.steps = nr_rcp_schedule(p_target, &mut plan.sizes);
    // The widest refinement reads 2p + 1 divisor limbs and may extend its band one past that.
    if plan.steps >= 2 {
        plan.pen_p = plan.sizes[1];
        plan.d_len = 2 * plan.pen_p + 1;
    }
    plan
}
// Extends the signed error band `d y - num` above its `p + 1`-limb middle product `e[..p + 1]`
// (whose carry pair is `(acc0, acc1)`), stopping at 0 or all-ones; None past `cap`.
fn nr_err_band_tail(
    d: &[u64],
    y: &[u64],
    num: &[u64],
    e: &mut [u64],
    p: usize,
    cap: usize,
    (mut acc0, mut acc1): (u64, u64),
) -> Option<(bool, usize)> {
    let sub_num_limb = |val: u64, idx: usize, borrow: &mut u64| {
        let (v, b1) = val.overflowing_sub(num.get(idx).copied().unwrap_or(0));
        let (v, b2) = v.overflowing_sub(*borrow);
        *borrow = (b1 | b2) as u64;
        v
    };
    debug_assert_eq!(d.len(), 2 * p + 1);
    debug_assert_eq!(y.len(), p + 1);
    let mut e_idx = p + 1;
    let mut acc2 = 0;
    let mut borrow = 0;
    if !num.is_empty() {
        borrow = sub_buf(&mut e[..e_idx], &num[..e_idx]) as u64;
    }
    let mut val = mul_elem(d, y, p + e_idx, &mut acc0, &mut acc1, &mut acc2);
    if !num.is_empty() {
        val = sub_num_limb(val, e_idx, &mut borrow);
    }
    while val != 0 && val != u64::MAX {
        e[e_idx] = val;
        e_idx += 1;
        if e_idx > cap {
            return None;
        }
        val = mul_elem(d, y, p + e_idx, &mut acc0, &mut acc1, &mut acc2);
        if !num.is_empty() {
            val = sub_num_limb(val, e_idx, &mut borrow);
        }
    }
    Some((val == u64::MAX, e_idx))
}

// The signed error band d y - num around the cancellation point (num[i] aligned with e[i]; an
// empty num is the reciprocal's B^k), extended up while its limbs are neither 0 nor all ones.
// None past cap.
fn nr_err_band(
    d: &[u64],
    y: &[u64],
    num: &[u64],
    e: &mut [u64],
    p: usize,
    cap: usize,
    mid: &mut dyn FnMut(&[u64], &[u64], &mut [u64]) -> (u64, u64),
) -> Option<(bool, usize)> {
    let carry = mid(d, y, &mut e[..p + 1]);
    nr_err_band_tail(d, y, num, e, p, cap, carry)
}
// Knuth long division of seed B^k by a bit-normalized d, through a rotating d.len()-limb ring.
pub fn knuth_rcp_normalized(d: &[u64], rcp: &mut [u64], win: &mut [u64], seed: u64) {
    debug_assert!(d.len() >= 2);
    debug_assert_eq!(win.len(), d.len());

    win.fill(u64::MAX);
    let v = reciprocal_3_2(d[d.len() - 1], d[d.len() - 2]);
    knuth_rcp_loop(d, rcp, win, seed, v);
}

fn knuth_rcp_normalized_uninit(
    d: &[u64],
    rcp: &mut [u64],
    win: &mut [MaybeUninit<u64>],
    seed: u64,
) {
    debug_assert!(d.len() >= 2);
    debug_assert_eq!(win.len(), d.len());

    let win = init_fill(win, u64::MAX);
    let v = reciprocal_3_2(d[d.len() - 1], d[d.len() - 2]);
    knuth_rcp_loop(d, rcp, win, seed, v);
}
rows_dispatch!(
    fn knuth_rcp_loop(d: &[u64], rcp: &mut [u64], win: &mut [u64], seed: u64, v: u64)
    = knuth_rcp_rows
);

// Complemented ring-buffer Knuth reciprocal loop (`win` starts filled with `!0 = u64::MAX`):
// logical limb `j` lives at `(head + j) % n`, so each limb shift is an O(1) cursor step instead
// of an O(n) `copy_within`, and multiply-add chains across at most two physical slices via `K::add_c`.
#[inline(always)]
fn knuth_rcp_rows<K: Rows>(d: &[u64], rcp: &mut [u64], win: &mut [u64], seed: u64, v: u64) {
    let n = d.len();
    debug_assert!(n >= 2);
    debug_assert_eq!(win.len(), n);
    let d1 = d[n - 1];
    let d0 = d[n - 2];
    let m = n - 2;
    let mut of = !seed;
    let mut head = 0usize;
    for q_slot in rcp.iter_mut().rev() {
        let top1 = if head == 0 { n - 1 } else { head - 1 };
        let top0 = if top1 == 0 { n - 1 } else { top1 - 1 };
        let (n2, n1, n0) = (!of, !win[top1], !win[top0]);
        debug_assert!(n2 < d1 || (n2 == d1 && n1 <= d0));
        if n2 == d1 && n1 == d0 {
            let first = n - head;
            let cy1 = unsafe { K::add_c(u64::MAX, &d[..first], &mut win[head..], 0) };
            let borrow = if head != 0 {
                unsafe { K::add_c(u64::MAX, &d[first..], &mut win[..head], cy1) }
            } else {
                cy1
            };
            debug_assert_eq!(borrow, n2);
            *q_slot = u64::MAX;
            of = win[top1];
            win[top1] = u64::MAX;
            head = top1;
            continue;
        }

        let (mut q, r1, r0) = div_3_2_limb_for::<K>(n2, n1, n0, d1, d0, v);
        let first_len = (n - head).min(m);
        let second_len = m - first_len;
        let cy = if q != 0 && m != 0 {
            let cy1 = unsafe { K::add_c(q, &d[..first_len], &mut win[head..head + first_len], 0) };
            if second_len != 0 {
                unsafe { K::add_c(q, &d[first_len..m], &mut win[..second_len], cy1) }
            } else {
                cy1
            }
        } else {
            0
        };
        let (mut r0, b0) = r0.overflowing_sub(cy);
        let (mut r1, b1) = r1.overflowing_sub(b0 as u64);
        if b1 {
            // Add d back: on !x the low limbs take !x - d = !(x + d), whose borrow is x + d's carry.
            q -= 1;
            let c = if m != 0 {
                let b_lo = sub_buf(&mut win[head..head + first_len], &d[..first_len]);
                if second_len != 0 {
                    let b_mid = if b_lo {
                        dec_buf(&mut win[..second_len])
                    } else {
                        false
                    };
                    b_mid | sub_buf(&mut win[..second_len], &d[first_len..m])
                } else {
                    b_lo
                }
            } else {
                false
            };
            let (t, c1) = r0.overflowing_add(d0);
            let (t, c2) = t.overflowing_add(c as u64);
            r0 = t;
            r1 = r1.wrapping_add(d1).wrapping_add((c1 | c2) as u64);
        }
        *q_slot = q;
        win[top0] = !r0;
        win[top1] = u64::MAX;
        of = !r1;
        head = top1;
    }
}
#[inline(always)]
fn end_ref(buf: &[u64], idx: usize) -> &[u64] {
    &buf[buf.len().saturating_sub(idx)..]
}

// Applies `rcp +=/-= c[skip..]` where `rcp_lo` is logically zero (uninitialized storage) and
// `rcp_hi` holds the current precision-`p` reciprocal. Initializes every limb of `rcp_lo` without
// reading it, avoiding upfront `x.fill(0)` on both static and dynamic NR paths.
#[inline]
fn apply_rcp_correction_zero_lo(
    rcp_lo: &mut [MaybeUninit<u64>],
    rcp_hi: &mut [u64],
    c: &mut [u64],
    extra: usize,
    skip: usize,
    neg: bool,
) {
    let new_lo = rcp_lo.len();
    if neg {
        sub_buf(&mut c[extra..], rcp_hi);
        twos_comp(c);
        let (c_lo, c_hi) = c[skip..].split_at(new_lo);
        init_copy(rcp_lo, c_lo);
        add_buf(rcp_hi, c_hi);
    } else {
        let (c_lo, c_hi) = c[skip..].split_at(new_lo);
        let borrow = if let Some(k) = c_lo.iter().position(|&v| v != 0) {
            init_zero(&mut rcp_lo[..k]);
            rcp_lo[k].write(c_lo[k].wrapping_neg());
            for (dst, &src) in rcp_lo[k + 1..].iter_mut().zip(&c_lo[k + 1..]) {
                dst.write(!src);
            }
            true
        } else {
            init_zero(rcp_lo);
            false
        };
        sub_buf(rcp_hi, c_hi);
        if borrow {
            dec_buf(rcp_hi);
        }
    }
}

// Internal `ZERO_LO = true` counterpart of `nr_refine_rcp`: `rcp_lo` holds uninitialized low limbs
// (logically zero) and `rcp_hi` holds the current precision-`p` reciprocal. Initializes all limbs
// of `rcp_lo` when returning `true`.
#[allow(clippy::too_many_arguments)]
fn nr_refine_rcp_zero_lo(
    d: &[u64],
    rcp_lo: &mut [MaybeUninit<u64>],
    rcp_hi: &mut [u64],
    err: &mut [u64],
    cor: &mut [u64],
    p: usize,
    trunc: bool,
    mid: &mut dyn FnMut(&[u64], &[u64], &mut [u64]) -> (u64, u64),
    short: &mut dyn FnMut(&[u64], &[u64], &mut [u64]) -> u64,
) -> bool {
    let skip = trunc as usize;
    debug_assert_eq!(rcp_hi.len(), p + 1);
    debug_assert_eq!(rcp_lo.len() + rcp_hi.len() + skip, 2 * p + 1);

    let cap = (2 * p + 1).min(err.len() - 1);
    let Some((neg, e_len)) = nr_err_band(d, rcp_hi, &[], err, p, cap, mid) else {
        return false;
    };

    let extra = e_len - p - 1;
    let c = &mut cor[..e_len];
    c[e_len - 1] = short(rcp_hi, &err[..e_len], &mut c[..e_len - 1]);
    apply_rcp_correction_zero_lo(rcp_lo, rcp_hi, c, extra, skip, neg);
    true
}

// Refines rcp from precision p to 2p, or 2p - 1 when trunc drops the correction's low limb.
pub fn nr_refine_rcp(
    d: &[u64],
    rcp: &mut [u64],
    err: &mut [u64],
    cor: &mut [u64],
    p: usize,
    trunc: bool,
    mid: &mut dyn FnMut(&[u64], &[u64], &mut [u64]) -> (u64, u64),
    short: &mut dyn FnMut(&[u64], &[u64], &mut [u64]) -> u64,
) -> bool {
    let skip = trunc as usize;
    debug_assert!(rcp.len() + skip == 2 * p + 1);

    let x = end_ref(rcp, p + 1);
    let cap = (2 * p + 1).min(err.len() - 1);
    let Some((neg, e_len)) = nr_err_band(d, x, &[], err, p, cap, mid) else {
        return false;
    };

    let extra = e_len - p - 1;
    let c = &mut cor[..e_len];
    c[e_len - 1] = short(x, &err[..e_len], &mut c[..e_len - 1]);
    if neg {
        sub_buf(&mut c[extra..], x);
        twos_comp(c);
        add_buf(rcp, &c[skip..]);
    } else {
        sub_buf(rcp, &c[skip..]);
    }

    true
}
// Knuth seed, then the ceiling-halving refine chain over a normalized divisor window.
// When returning `true`, every limb of `rcp` has been initialized; `false` when a band bails.
fn nr_rcp_chain<B: DivBackend>(
    backend: &B,
    d_work: &[u64],
    rcp: &mut [MaybeUninit<u64>],
    err: &mut [u64],
    cor: &mut [u64],
    seed_n: &mut [MaybeUninit<u64>],
    sizes: &[usize],
) -> bool {
    // Precision-1 seed: floor(B^(seed_r + 2) / top 3 limbs of d) + 1.
    let seed_r = rcp.len().min(2);
    let seed_n = init_zero(&mut seed_n[..seed_r + 2]);
    let mut seed_of = 1;
    let mut seed_q = [0u64; 2];
    div_buf_of(
        seed_n,
        &mut seed_of,
        end_ref(d_work, 3),
        &mut seed_q[..seed_r],
    );
    inc_buf(&mut seed_q[..seed_r]);
    let seed_start = rcp.len() - seed_r;
    init_copy(&mut rcp[seed_start..], &seed_q[..seed_r]);
    // SAFETY: `rcp[rcp.len() - seed_r..]` was just initialized (`seed_r == 2 == p + 1` whenever
    // `sizes` is nonempty, and `seed_r == rcp.len()` when `sizes` is empty).
    unsafe { nr_rcp_steps(backend, d_work, rcp, err, cor, 1, sizes) }
}
// The chain from an initialized precision-p reciprocal at `rcp[rcp.len() - (p + 1)..]`.
// SAFETY: `rcp[rcp.len() - (p + 1)..]` must be initialized on entry; on `true`, every limb of
// `rcp` is initialized (since `sizes` ends at `rcp.len() - 1`).
unsafe fn nr_rcp_steps<B: DivBackend>(
    backend: &B,
    d_work: &[u64],
    rcp: &mut [MaybeUninit<u64>],
    err: &mut [u64],
    cor: &mut [u64],
    mut p: usize,
    sizes: &[usize],
) -> bool {
    let total = rcp.len();
    for &q in sizes.iter().rev() {
        let win = &mut rcp[total - (q + 1)..];
        let (rcp_lo, rcp_hi_uninit) = win.split_at_mut(q - p);
        // SAFETY: by loop invariant, the top `p + 1` limbs of `rcp` are initialized.
        let rcp_hi = unsafe { assume_init_mut(rcp_hi_uninit) };
        if !backend.nr_refine_rcp(
            end_ref(d_work, 2 * p + 1),
            rcp_lo,
            rcp_hi,
            err,
            cor,
            p,
            q & 1 == 1,
        ) {
            return false;
        }
        p = q;
    }
    true
}
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum NrEstimate {
    Exact,
    NeedsCorrection,
    Failed,
}

const GUARD: usize = 3;
const NR_DIV_MAX_CORRECTIONS: usize = 32;

fn nr_exact_correction(
    n: &mut [u64],
    d: &[u64],
    q: &mut [u64],
    prod: &mut [u64],
    mul: &mut dyn FnMut(&[u64], &[u64], &mut [u64]) -> u64,
) -> bool {
    debug_assert_full_division_shape(n, d, q);
    debug_assert_eq!(prod.len(), n.len());
    let prod_of = mul(d, q, prod);
    let borrowed = sub_buf(n, prod);
    let mut high_borrow = prod_of as u128 + borrowed as u128;
    if high_borrow != 0 {
        if high_borrow > NR_DIV_MAX_CORRECTIONS as u128 {
            return false;
        }
        let mut corrections = 0;
        loop {
            if corrections == NR_DIV_MAX_CORRECTIONS || dec_buf(q) {
                return false;
            }
            if add_buf(n, d) {
                high_borrow -= 1;
                if high_borrow == 0 {
                    break;
                }
            }
            corrections += 1;
        }
        return true;
    }
    let mut corrections = 0;
    while cmp_buf(n, d).is_ge() {
        if corrections == NR_DIV_MAX_CORRECTIONS || inc_buf(q) {
            return false;
        }
        sub_buf(n, d);
        corrections += 1;
    }
    true
}
// NR's split of a q_len-limb quotient into h limbs from the reciprocal and l below, if the shape
// leaves room for the guard limbs and the quotient's error band.
fn nr_split(n_len: usize, q_len: usize) -> Option<(usize, usize)> {
    let h = q_len / 2 + 1;
    let fits = h
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .is_some_and(|min_n| n_len >= min_n);
    (q_len >= 2 * GUARD + 2 && fits).then(|| (h, q_len - h))
}

// Resumes the chain from a carried reciprocal, at the widest step it reaches. A good one's first
// band is p + 1 limbs, so anything wider rejects it and the caller starts the chain over. A zero
// reciprocal is the one bad seed its band can't see (d 0 has no error limbs); the quotient's band
// rejects that, and the driver retries through BZ.
// When returning `true`, every limb of `x` has been initialized.
#[cfg(feature = "std")]
fn nr_rcp_resume_uninit<B: DivBackend>(
    backend: &B,
    c: &RcpCarry,
    d_work: &[u64],
    x: &mut [MaybeUninit<u64>],
    err: &mut [u64],
    cor: &mut [u64],
    sizes: &[usize],
) -> bool {
    let Some(i) = sizes.iter().position(|&p| p <= c.p) else {
        return false;
    };
    let p = sizes[i];
    let total = x.len();
    init_copy(&mut x[total - (p + 1)..], end_ref(&c.x[..=c.p], p + 1));
    i == 0 || {
        let first = sizes[i - 1];
        let win = &mut x[total - (first + 1)..];
        let (rcp_lo, rcp_hi_uninit) = win.split_at_mut(first - p);
        // SAFETY: `x[total - (p + 1)..]` was just initialized by `init_copy`.
        let rcp_hi = unsafe { assume_init_mut(rcp_hi_uninit) };
        backend.nr_refine_rcp(
            end_ref(d_work, 2 * p + 1),
            rcp_lo,
            rcp_hi,
            &mut err[..p + 2],
            cor,
            p,
            first & 1 == 1,
        ) && unsafe { nr_rcp_steps(backend, d_work, x, err, cor, first, &sizes[..i - 1]) }
    }
}

#[cfg(all(test, feature = "std"))]
fn nr_rcp_resume<B: DivBackend>(
    backend: &B,
    c: &RcpCarry,
    d_work: &[u64],
    x: &mut [u64],
    err: &mut [u64],
    cor: &mut [u64],
    sizes: &[usize],
) -> bool {
    // SAFETY: `x` is initialized `&mut [u64]` and `nr_rcp_resume_uninit` never writes uninit.
    let done = nr_rcp_resume_uninit(
        backend,
        c,
        d_work,
        unsafe { as_uninit_mut(x) },
        err,
        cor,
        sizes,
    );
    if !done {
        x.fill(0);
    }
    done
}

// Newton division's estimate: a half-precision reciprocal and one quotient refinement put q within
// one of the true quotient.
fn nr_quo_est<B: DivBackend>(backend: &mut B, n: &[u64], d: &[u64], q: &mut [u64]) -> NrEstimate {
    let Some((h, l)) = nr_split(n.len(), q.len()) else {
        return NrEstimate::Failed;
    };
    let top_len = 2 * h + 1;
    if let Some(cap) = B::CAP {
        // n.len() <= N by the prepared capacity check and 2h + 1 <= n.len(), so every window fits.
        debug_assert!(top_len <= cap);
    }
    let sh = d[d.len() - 1].leading_zeros() as u8;
    let x_len = h + 3;
    let plan = nr_rcp_plan(x_len - 1);
    let d_len = plan.d_len;
    debug_assert!(d_len <= top_len);
    let x_shifted_alloc = if sh == 0 { 0 } else { x_len };
    let d_top_alloc = if sh == 0 && d.len() >= top_len {
        0
    } else {
        top_len
    };
    let n_top_alloc = if sh == 0 { 0 } else { top_len };
    let uninit_sizes = [x_len, x_shifted_alloc, 4, d_top_alloc, n_top_alloc];
    let init_sizes = [h + 3, h + 4, l + 5, d_len + 1, d_len + 1];
    // With l <= h, d_len <= h + 4 and 2h + 1 <= N these come to 11h + 34 limbs at most.
    B::with_scratch_mixed::<6, 64, 5, 5, _>(
        uninit_sizes,
        init_sizes,
        |[x, x_shifted_buf, seed_n, d_top_buf, n_top_buf], [hq, err, corr, rcp_err, rcp_cor]| {
            let d_top: &[u64] = if d_top_alloc == 0 {
                &d[d.len() - top_len..]
            } else {
                init_shl_top_copy(d, d_top_buf, sh)
            };
            let d_work = &d_top[top_len - d_len..];
            let ok = backend.resume_rcp(d_work, x, rcp_err, rcp_cor, plan.sizes())
                || nr_rcp_chain(backend, d_work, x, rcp_err, rcp_cor, seed_n, plan.sizes())
                || backend.nr_rcp_fallback(d_work, x, rcp_err);
            if !ok {
                return NrEstimate::Failed;
            }
            // SAFETY: whichever branch succeeded initialized every limb of `x`.
            let x = unsafe { assume_init_mut(x) };
            let n_top: &[u64] = if n_top_alloc == 0 {
                &n[n.len() - top_len..]
            } else {
                init_shl_top_copy(n, n_top_buf, sh)
            };
            let x_unnorm: &[u64] = if sh == 0 {
                x
            } else {
                let (xs, of) = init_shl_copy(x, x_shifted_buf, sh);
                if of != 0 {
                    backend.keep_rcp(x, false);
                    return NrEstimate::Failed;
                }
                xs
            };
            let estimate =
                backend.nr_refine_quo(n, d_top, n_top, sh, x_unnorm, x, hq, err, corr, q, h, l);
            backend.keep_rcp(x, estimate != NrEstimate::Failed);
            estimate
        },
    )
}

#[cfg(all(test, feature = "std"))]
fn nr_quo_est_dyn(n: &[u64], d: &[u64], q: &mut [u64], carry: Option<&mut RcpCarry>) -> NrEstimate {
    nr_quo_est(&mut DynBackend::new(carry), n, d, q)
}

#[cfg(all(test, feature = "std"))]
fn nr_quo_est_static<const N: usize>(n: &[u64], d: &[u64], q: &mut [u64]) -> NrEstimate {
    nr_quo_est(&mut StaticBackend::<N>, n, d, q)
}

// Finishes a div_rem from the +-1 estimate: r = n - d q lies in (-d, 2d), so only the low
// d.len() + 1 limbs of the product matter, and the fix is a compare and one add or subtract. The
// remainder is built in rem, so a failure leaves n intact.
fn nr_rem_finish<'a>(
    n: &[u64],
    d: &[u64],
    q: &mut [u64],
    rem: &'a mut [MaybeUninit<u64>],
    prod: &mut [u64],
    mul: &mut dyn FnMut(&[u64], &[u64], &mut [u64]),
) -> Option<&'a mut [u64]> {
    let d_len = d.len();
    let w = d_len + 1;
    debug_assert!(n.len() >= w);
    debug_assert_eq!(rem.len(), w);
    let rem = init_copy(rem, &n[..w]);

    let q_low = &q[..q.len().min(w)];
    debug_assert!(prod.len() >= w);
    mul(d, q_low, prod);
    sub_buf(rem, &prod[..w]);

    let mut corrections = 0;
    while rem[w - 1] == u64::MAX {
        // Negative window: q is one too big; the add wraps back into [0, d).
        if corrections == NR_DIV_MAX_CORRECTIONS || dec_buf(q) {
            return None;
        }
        add_buf(rem, d);
        corrections += 1;
    }
    while rem[w - 1] != 0 || cmp_buf(&rem[..d_len], d).is_ge() {
        // Window holds r + d: q is one too small.
        if corrections == NR_DIV_MAX_CORRECTIONS || inc_buf(q) {
            return None;
        }
        sub_buf(rem, d);
        corrections += 1;
    }
    Some(rem)
}

// Cyclic `mod (B^m - 1)` counterpart of `nr_rem_finish` for transform-sized `(d, q)`:
// `m >= w = d.len() + 1`, so `r = n - d * q ∈ (-d, 2d)` fits uniquely in `[0, B^m - 1)` with
// negative residues at `(B^m - 1) + r` (`rem[m - 1] == u64::MAX`). Canonicalizes `B^m - 1 -> 0`.
fn nr_rem_finish_bnm1<'a>(
    n: &[u64],
    d: &[u64],
    q: &mut [u64],
    rem: &'a mut [u64],
    prod: &mut [u64],
    q_fold: &mut [u64],
    mul_bnm1: &mut dyn FnMut(&[u64], &[u64], &mut [u64]),
) -> Option<&'a mut [u64]> {
    let d_len = d.len();
    let w = d_len + 1;
    let m = rem.len();
    debug_assert!(m >= w && prod.len() == m && n.len() >= w);

    fold_mod_bnm1(n, rem);
    let q_mod: &[u64] = if q.len() <= m {
        q
    } else {
        debug_assert_eq!(q_fold.len(), m);
        fold_mod_bnm1(q, q_fold);
        q_fold
    };
    mul_bnm1(d, q_mod, prod);
    if sub_buf(rem, prod) {
        dec_buf(rem);
    }
    canon_mod_bnm1(rem);

    let mut corrections = 0;
    while rem[m - 1] == u64::MAX {
        // Negative residue `(B^m - 1) + r`: q is one too big; add d mod (B^m - 1).
        if corrections == NR_DIV_MAX_CORRECTIONS || dec_buf(q) {
            return None;
        }
        if add_buf(rem, d) {
            inc_buf(rem);
        }
        canon_mod_bnm1(rem);
        corrections += 1;
    }
    while rem[d_len..].iter().any(|&limb| limb != 0) || cmp_buf(&rem[..d_len], d).is_ge() {
        // Residue holds r + d: q is one too small.
        if corrections == NR_DIV_MAX_CORRECTIONS || inc_buf(q) {
            return None;
        }
        sub_buf(rem, d);
        corrections += 1;
    }
    Some(&mut rem[..w])
}
// floor(B^R / d) for a one-limb d, R = rcp.len(): div_prim's loop over R zero limbs from remainder
// 1. d = 1 saturates to B^R - 1.
fn rcp_prim(d: u64, rcp: &mut [u64]) {
    if d == 0 {
        panic!("Division by zero error");
    }
    if d == 1 {
        rcp.fill(u64::MAX);
        return;
    }
    if rcp.is_empty() {
        return;
    }
    rcp.fill(0);
    div_prim_norm(rcp, d, 1);
}
// Two low guard limbs past the requested precision absorb the truncated Newton products' error,
// in place of a verification product and correction pass.
const NR_RCP_GUARD_LIMBS: usize = 2;

#[inline(never)]
fn nr_rcp_attempt<B: DivBackend>(backend: &B, d: &[u64], rcp: &mut [u64]) -> bool {
    let work_len = rcp.len() + NR_RCP_GUARD_LIMBS;
    let sh = d[d.len() - 1].leading_zeros() as u8;
    let plan = nr_rcp_plan(work_len - 1);
    let err_len = match B::CAP {
        Some(cap) => {
            // Work and the last divisor window reach up to N + 3 limbs, d's low zero padding past
            // N. The bands are hi_mul_static's operands, so they stay within N: they stop a couple
            // of limbs past p + 1, and the cap only rejects bands that never occur, unless N is
            // tiny, when Knuth retries.
            debug_assert!(d.len() <= cap);
            let len = (plan.d_len + 1).min(cap);
            if plan.pen_p + 2 > len {
                return false;
            }
            len
        }
        None => plan.d_len + 1,
    };
    let d_work_alloc = if sh == 0 && d.len() >= plan.d_len {
        0
    } else {
        plan.d_len
    };
    let uninit_sizes = [work_len, work_len.min(2) + 2, d_work_alloc];
    let init_sizes = [err_len, err_len];
    B::with_scratch_mixed::<4, 16, 3, 2, _>(
        uninit_sizes,
        init_sizes,
        |[work, seed_n, d_work_buf], [err, cor]| {
            let d_work: &[u64] = if d_work_alloc == 0 {
                &d[d.len() - plan.d_len..]
            } else {
                init_shl_top_copy(d, d_work_buf, sh)
            };
            if !nr_rcp_chain(backend, d_work, work, err, cor, seed_n, plan.sizes()) {
                return false;
            }
            // SAFETY: `nr_rcp_chain` returning `true` initialized every limb of `work`.
            let work = unsafe { assume_init_mut(work) };
            if sh == 0 {
                rcp.copy_from_slice(&work[NR_RCP_GUARD_LIMBS..]);
            } else {
                let (l, r) = (sh as u32, 64 - sh as u32);
                if (work[work_len - 1] >> r) != 0 {
                    return false;
                }
                for ((dst, &cur), &prev) in rcp
                    .iter_mut()
                    .zip(&work[NR_RCP_GUARD_LIMBS..])
                    .zip(&work[NR_RCP_GUARD_LIMBS - 1..])
                {
                    *dst = (cur << l) | (prev >> r);
                }
            }
            true
        },
    )
}

#[cfg(all(test, feature = "std"))]
fn nr_rcp_attempt_dyn(d: &[u64], rcp: &mut [u64]) -> bool {
    nr_rcp_attempt(&DynBackend::new(None), d, rcp)
}

#[cfg(all(test, feature = "std"))]
fn nr_rcp_attempt_static<const N: usize>(d: &[u64], rcp: &mut [u64]) -> bool {
    nr_rcp_attempt(&StaticBackend::<N>, d, rcp)
}

// Divides buf in place by a normalized d with v = reciprocal_2_1(d) (Möller and Granlund,
// algorithm 4), returning the remainder << s; r starts as the bits buf << s pushes out of its top
// limb. Each step divides r B + u0 (u0 the next limb of buf << s): q1 q0 = v r + (r + 1) B + u0,
// rem = u0 - q1 d mod B, one fix when rem > q0 and a rare one when rem >= d. Only rem carries, and
// q1 d = (r + 1) d + c d + h d (h = hi(v r), c its carry) leaves only h d after the multiply.
#[cfg(all(not(miri), target_arch = "x86_64", not(target_feature = "bmi2")))]
#[inline(always)]
unsafe fn div_prim_asm_base(buf: &mut [u64], d: u64, v: u64, s: u32, mut r: u64) -> u64 {
    let len = buf.len();
    if s == 0 {
        asm!(
            "2:",
            "mov {u0}, [{p}]",
            // q1 q0 = v r + (r + 1) B + u0, with v r in rdx rax, and r = u0 - (r + 1) d beside it.
            "mov rax, {v}",
            "mul {r}",
            "mov {t}, {r}",
            "imul {t}, {d}",
            "lea {q}, [{r} + 1]",
            "mov {r}, {u0}",
            "sub {r}, {d}",
            "sub {r}, {t}",
            "mov {t}, {q}",
            "add rax, {u0}",
            "mov {u0}, 0",
            "cmovc {u0}, {d}",
            "adc {t}, rdx",
            // rem = r - c d - h d = u0 - q1 d
            "sub {r}, {u0}",
            "mov {u0}, rdx",
            "imul {u0}, {d}",
            "sub {r}, {u0}",
            // rem > q0: q1 -= 1, rem += d
            "lea {u0}, [{r} + {d}]",
            "cmp rax, {r}",
            "cmovb {r}, {u0}",
            "sbb {t}, 0",
            // rem >= d: q1 += 1, rem -= d
            "cmp {r}, {d}",
            "jae 5f",
            "4:",
            "mov [{p}], {t}",
            "lea {p}, [{p} - 8]",
            "sub {n}, 1",
            "jnc 2b",
            "jmp 6f",
            "5:",
            "sub {r}, {d}",
            "add {t}, 1",
            "jmp 4b",
            "6:",
            p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
            n = inout(reg) len - 1 => _,
            r = inout(reg) r,
            v = in(reg) v,
            d = in(reg) d,
            u0 = out(reg) _,
            t = out(reg) _,
            q = out(reg) _,
            out("rax") _,
            out("rdx") _,
            options(nostack),
        );
        return r;
    }
    asm!(
        "2:",
        // u0 = (cur << s) | (nxt >> (64 - s)), with nxt = 0 below buf[0].
        "xor {nxt:e}, {nxt:e}",
        "test {n}, {n}",
        "jz 3f",
        "mov {nxt}, [{p} - 8]",
        "3:",
        "mov {u0}, {cur}",
        "shld {u0}, {nxt}, cl",
        // q1 q0 = v r + (r + 1) B + u0, with v r in rdx rax, and r = u0 - (r + 1) d beside it.
        "mov rax, {v}",
        "mul {r}",
        "mov {t}, {r}",
        "imul {t}, {d}",
        "lea {q}, [{r} + 1]",
        "mov {r}, {u0}",
        "sub {r}, {d}",
        "sub {r}, {t}",
        // q1 in t: in q itself the loop runs 7% slower.
        "mov {t}, {q}",
        "add rax, {u0}",
        "mov {u0}, 0",
        "cmovc {u0}, {d}",
        "adc {t}, rdx",
        // rem = r - c d - h d = u0 - q1 d
        "sub {r}, {u0}",
        "mov {u0}, rdx",
        "imul {u0}, {d}",
        "sub {r}, {u0}",
        // rem > q0: q1 -= 1, rem += d
        "lea {u0}, [{r} + {d}]",
        "cmp rax, {r}",
        "cmovb {r}, {u0}",
        "sbb {t}, 0",
        // rem >= d: q1 += 1, rem -= d
        "cmp {r}, {d}",
        "jae 5f",
        "4:",
        "mov [{p}], {t}",
        "mov {cur}, {nxt}",
        "lea {p}, [{p} - 8]",
        "sub {n}, 1",
        "jnc 2b",
        "jmp 6f",
        "5:",
        "sub {r}, {d}",
        "add {t}, 1",
        "jmp 4b",
        "6:",
        in("rcx") s as u64,
        p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
        n = inout(reg) len - 1 => _,
        cur = inout(reg) buf[len - 1] => _,
        r = inout(reg) r,
        v = in(reg) v,
        d = in(reg) d,
        nxt = out(reg) _,
        u0 = out(reg) _,
        t = out(reg) _,
        q = out(reg) _,
        out("rax") _,
        out("rdx") _,
        options(nostack),
    );
    r
}

// BMI2 (`mulx`) counterpart of `div_prim_asm_base`, keeping `r` in `rdx` across iterations and
// specializing the unshifted `s == 0` loop.
// SAFETY: caller must ensure the CPU supports BMI2 (`mulx`).
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
unsafe fn div_prim_asm_bmi2(buf: &mut [u64], d: u64, v: u64, s: u32, mut r: u64) -> u64 {
    let len = buf.len();
    macro_rules! bmi2_div_prim_body {
        () => {
            concat!(
                // r lives in rdx. q1:q0 = v*r + (r + 1)*B + u0.
                "mulx {h}, {q0}, {v}\n",
                "mov {t}, rdx\n",
                "imul {t}, {d}\n",
                "lea {q1}, [rdx + 1]\n",
                "mov rdx, {u0}\n",
                "sub rdx, {d}\n",
                "sub rdx, {t}\n",
                "add {q0}, {u0}\n",
                "mov {u0}, 0\n",
                "cmovc {u0}, {d}\n",
                "adc {q1}, {h}\n",
                // rem = u0 - (r + 1)*d - c*d - h*d = u0 - q1*d
                "sub rdx, {u0}\n",
                "imul {h}, {d}\n",
                "sub rdx, {h}\n",
                // rem > q0: q1 -= 1, rem += d
                "lea {u0}, [rdx + {d}]\n",
                "cmp {q0}, rdx\n",
                "cmovb rdx, {u0}\n",
                "sbb {q1}, 0\n",
                // rem >= d (rare): q1 += 1, rem -= d
                "cmp rdx, {d}\n",
                "jae 5f\n",
                "4:\n",
                "mov [{p}], {q1}\n",
                "lea {p}, [{p} - 8]\n",
                "sub {n}, 1\n",
                "jnc 2b\n",
                "jmp 6f\n",
                "5:\n",
                "sub rdx, {d}\n",
                "add {q1}, 1\n",
                "jmp 4b\n",
                "6:",
            )
        };
    }
    if s == 0 {
        asm!(
            "2:",
            "mov {u0}, [{p}]",
            bmi2_div_prim_body!(),
            inout("rdx") r,
            p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
            n = inout(reg) len - 1 => _,
            v = in(reg) v,
            d = in(reg) d,
            u0 = out(reg) _,
            t = out(reg) _,
            h = out(reg) _,
            q0 = out(reg) _,
            q1 = out(reg) _,
            options(nostack),
        );
        return r;
    }
    asm!(
        "2:",
        "xor {t:e}, {t:e}",
        "test {n}, {n}",
        "jz 3f",
        "mov {t}, [{p} - 8]",
        "3:",
        "mov {u0}, {cur}",
        "shld {u0}, {t}, cl",
        "mov {cur}, {t}",
        bmi2_div_prim_body!(),
        in("rcx") s as u64,
        inout("rdx") r,
        p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
        n = inout(reg) len - 1 => _,
        cur = inout(reg) buf[len - 1] => _,
        v = in(reg) v,
        d = in(reg) d,
        u0 = out(reg) _,
        t = out(reg) _,
        h = out(reg) _,
        q0 = out(reg) _,
        q1 = out(reg) _,
        options(nostack),
    );
    r
}

// Pure-`core` cached BMI2 feature probe for `div_prim_asm` and `div_prim2_asm` (`mulx` needs
// BMI2 alone, not ADX, so Haswell and Rosetta 2 with `ROSETTA_ADVERTISE_AVX=1` both use it).
#[cfg(all(not(miri), target_arch = "x86_64", not(target_feature = "bmi2")))]
#[inline(always)]
fn div_bmi2_available() -> bool {
    use core::sync::atomic::{AtomicU8, Ordering};
    static CACHED: AtomicU8 = AtomicU8::new(0);
    #[cold]
    #[inline(never)]
    #[allow(unused_unsafe)]
    fn probe() -> u8 {
        let bit = if cfg!(target_env = "sgx") {
            0
        } else {
            // SAFETY: x86-64 CPUs support CPUID leaf 0 and leaf 7.0 when max_leaf >= 7.
            unsafe {
                let max_leaf = core::arch::x86_64::__cpuid(0).eax;
                if max_leaf >= 7 && (core::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 8)) != 0 {
                    1
                } else {
                    0
                }
            }
        };
        let state = 2 | bit;
        CACHED.store(state, Ordering::Relaxed);
        state
    }
    let state = CACHED.load(Ordering::Relaxed);
    let state = if state != 0 { state } else { probe() };
    (state & 1) != 0
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
pub(crate) unsafe fn div_prim_asm(buf: &mut [u64], d: u64, v: u64, s: u32, r: u64) -> u64 {
    #[cfg(target_feature = "bmi2")]
    {
        div_prim_asm_bmi2(buf, d, v, s, r)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        #[target_feature(enable = "bmi2")]
        unsafe fn bmi2(buf: &mut [u64], d: u64, v: u64, s: u32, r: u64) -> u64 {
            div_prim_asm_bmi2(buf, d, v, s, r)
        }
        if div_bmi2_available() {
            return bmi2(buf, d, v, s, r);
        }
        div_prim_asm_base(buf, d, v, s, r)
    }
}
#[cfg(all(not(miri), target_arch = "aarch64"))]
#[inline(always)]
pub(crate) unsafe fn div_prim_asm(buf: &mut [u64], d: u64, v: u64, s: u32, mut r: u64) -> u64 {
    let len = buf.len();
    macro_rules! aarch64_div_prim_body {
        () => {
            concat!(
                // q1 q0 = v r + (r + 1) B + u0, with h the high limb of v r, and r = u0 - (r + 1) d
                // beside the multiply.
                "mul {q0}, {v}, {r}\n",
                "umulh {h}, {v}, {r}\n",
                "add {q1}, {r}, #1\n",
                "msub {r}, {r}, {d}, {u0}\n",
                "sub {r}, {r}, {d}\n",
                "adds {q0}, {q0}, {u0}\n",
                "csel {t}, {d}, xzr, cs\n",
                "adc {q1}, {q1}, {h}\n",
                // rem = r - c d - h d = u0 - q1 d, with h d its own mul: M1 forwards a late accumulator
                // only from another multiply-add, so msub would multiply after r (11.6 cycles a limb
                // against 9.9).
                "mul {u0}, {h}, {d}\n",
                "sub {r}, {r}, {t}\n",
                "sub {r}, {r}, {u0}\n",
                // rem > q0: q1 -= 1, rem += d (C is clear when q0 < rem)
                "add {t}, {r}, {d}\n",
                "cmp {q0}, {r}\n",
                "csel {r}, {t}, {r}, lo\n",
                "sbc {q1}, {q1}, xzr\n",
                // rem >= d: q1 += 1, rem -= d
                "cmp {r}, {d}\n",
                "b.hs 5f\n",
                "4:\n",
                "str {q1}, [{p}], #-8\n",
                "subs {n}, {n}, #1\n",
                "b.hs 2b\n",
                "b 6f\n",
                "5:\n",
                "sub {r}, {r}, {d}\n",
                "add {q1}, {q1}, #1\n",
                "b 4b\n",
                "6:",
            )
        };
    }
    if s == 0 {
        asm!(
            "2:",
            "ldr {u0}, [{p}]",
            aarch64_div_prim_body!(),
            p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
            n = inout(reg) len - 1 => _,
            r = inout(reg) r,
            v = in(reg) v,
            d = in(reg) d,
            u0 = out(reg) _,
            t = out(reg) _,
            h = out(reg) _,
            q0 = out(reg) _,
            q1 = out(reg) _,
            options(nostack),
        );
        return r;
    }
    asm!(
        "2:",
        // u0 = (cur << s) | (nxt >> (64 - s)), with nxt = 0 below buf[0]. nxt shifts by 1, then
        // 63 - s, as a register shift by 64 is one by 0.
        "mov {nxt}, xzr",
        "cbz {n}, 3f",
        "ldr {nxt}, [{p}, #-8]",
        "3:",
        "lsl {u0}, {cur}, {s}",
        "lsr {t}, {nxt}, #1",
        "lsr {t}, {t}, {ns}",
        "orr {u0}, {u0}, {t}",
        "mov {cur}, {nxt}",
        aarch64_div_prim_body!(),
        s = in(reg) s as u64,
        ns = in(reg) 63 - s as u64,
        p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
        n = inout(reg) len - 1 => _,
        cur = inout(reg) buf[len - 1] => _,
        r = inout(reg) r,
        v = in(reg) v,
        d = in(reg) d,
        nxt = out(reg) _,
        u0 = out(reg) _,
        t = out(reg) _,
        h = out(reg) _,
        q0 = out(reg) _,
        q1 = out(reg) _,
        options(nostack),
    );
    r
}
#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline(always)]
pub(crate) fn div_prim_asm_portable(buf: &mut [u64], d: u64, v: u64, s: u32, mut r: u64) -> u64 {
    let len = buf.len();
    debug_assert!(len > 0 && s < 64 && d >> 63 == 1 && r < d);
    let ns = 63 - s;
    let mut cur = buf[len - 1];
    for i in (0..len).rev() {
        let nxt = if i > 0 { buf[i - 1] } else { 0 };
        let u0 = (cur << s) | ((nxt >> 1) >> ns);
        // Möller & Granlund algorithm 4: q1 q0 = v * r + (r + 1) * B + u0.
        let qq0 = (v as u128 * r as u128).wrapping_add(((r as u128) << 64) | u0 as u128);
        let mut q1 = ((qq0 >> 64) as u64).wrapping_add(1);
        let q0 = qq0 as u64;
        let mut rem = u0.wrapping_sub(q1.wrapping_mul(d));
        if rem > q0 {
            q1 = q1.wrapping_sub(1);
            rem = rem.wrapping_add(d);
        }
        if rem >= d {
            q1 = q1.wrapping_add(1);
            rem = rem.wrapping_sub(d);
        }
        buf[i] = q1;
        r = rem;
        cur = nxt;
    }
    r
}
#[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline(always)]
pub(crate) unsafe fn div_prim_asm(buf: &mut [u64], d: u64, v: u64, s: u32, r: u64) -> u64 {
    div_prim_asm_portable(buf, d, v, s, r)
}
pub fn div_prim(buf: &mut [u64], prim: u64) -> u64 {
    if prim == 0 {
        panic!("Division by zero error")
    }
    if prim == 1 || buf.is_empty() {
        return 0;
    }
    div_prim_norm(buf, prim, 0)
}
// div_prim's loop for a normalized two-limb d1 B + d0 with v = reciprocal_3_2 (algorithm 5),
// returning the remainder << s; r1 r0 starts as the top two limbs of buf << s. Each step folds in
// u0: q q0 = v r1 + (r1 r0), r1 r0 = (r0 - q d1) u0 - d - q d0 is the remainder for q + 1, d is
// added back when r1 >= q0, and r1 r0 >= d (rare) branches out of line. x86 forms both remainder
// candidates from copies taken before the products (adding d back afterwards puts copies on the
// chain), which needs a fourteenth register: v and d0 wait in xmm registers. aarch64 splits q into
// h + r1 + c (h = hi(v r1), c the carry into it), so r1 d and c d come off the chain while v r1
// multiplies and only h d waits on h: 12.2 cycles a limb on M1 against 13.2 for q d after q.
#[cfg(all(not(miri), target_arch = "x86_64", not(target_feature = "bmi2")))]
#[inline(always)]
unsafe fn div_prim2_asm_base(
    buf: &mut [u64],
    d1: u64,
    d0: u64,
    v: u64,
    s: u32,
    mut r1: u64,
    mut r0: u64,
) -> u128 {
    let len = buf.len();
    if s == 0 {
        asm!(
            "2:",
            "mov {u0}, [{p}]",
            // q q0 = v r1 + (r1 r0), in rdx rax.
            "movq rax, {v}",
            "mul {r1}",
            "add rax, {r0}",
            "adc rdx, {r1}",
            // C = (r0 - q d1) u0 - q d0 in r1 c0; A = C - d in r0 u0.
            "mov {r1}, {r0}",
            "mov {c0}, {u0}",
            "sub {u0}, {d0}",
            "sbb {r0}, {d1}",
            "mov {q}, rdx",
            "mov {t}, rax",
            "mov rax, {d0}",
            "mul rdx",
            "mov {x}, {d1}",
            "imul {x}, {q}",
            "sub {r0}, {x}",
            "sub {r1}, {x}",
            "sub {u0}, rax",
            "sbb {r0}, rdx",
            "sub {c0}, rax",
            "sbb {r1}, rdx",
            // A and q + 1 (q + CF) when A's top limb is below q0, else C and q.
            "cmp {r0}, {t}",
            "cmovb {r1}, {r0}",
            "cmovae {u0}, {c0}",
            "adc {q}, 0",
            "mov {r0}, {u0}",
            // r1 r0 >= d, which needs r1 >= d1: q += 1, r1 r0 -= d
            "cmp {r1}, {d1}",
            "jae 7f",
            "4:",
            "mov [{p}], {q}",
            "lea {p}, [{p} - 8]",
            "sub {n}, 1",
            "jnc 2b",
            "jmp 6f",
            "7:",
            "ja 5f",
            "cmp {r0}, {d0}",
            "jb 4b",
            "5:",
            "sub {r0}, {d0}",
            "sbb {r1}, {d1}",
            "add {q}, 1",
            "jmp 4b",
            "6:",
            p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
            n = inout(reg) len - 1 => _,
            r1 = inout(reg) r1,
            r0 = inout(reg) r0,
            v = in(xmm_reg) v,
            d0 = in(reg) d0,
            d1 = in(reg) d1,
            u0 = out(reg) _,
            t = out(reg) _,
            q = out(reg) _,
            c0 = out(reg) _,
            x = out(reg) _,
            out("rax") _,
            out("rdx") _,
            options(nostack),
        );
        return ((r1 as u128) << 64) | r0 as u128;
    }
    asm!(
        "2:",
        // u0 = (cur << s) | (nxt >> (64 - s)), caching `cur` in an xmm register to stay at 13 GPRs.
        "xor {t:e}, {t:e}",
        "test {n}, {n}",
        "jz 3f",
        "mov {t}, [{p} - 8]",
        "3:",
        "movq {u0}, {cur}",
        "shld {u0}, {t}, cl",
        "movq {cur}, {t}",
        // q q0 = v r1 + (r1 r0), in rdx rax.
        "movq rax, {v}",
        "mul {r1}",
        "add rax, {r0}",
        "adc rdx, {r1}",
        // C = (r0 - q d1) u0 - q d0 in r1 c0, the remainder for q, and A = C - d in r0 u0, the
        // remainder for q + 1.
        "mov {r1}, {r0}",
        "mov {c0}, {u0}",
        "movq {x}, {d0}",
        "sub {u0}, {x}",
        "sbb {r0}, {d1}",
        "mov {q}, rdx",
        "mov {t}, rax",
        "mov rax, {x}",
        "mul rdx",
        "mov {x}, {d1}",
        "imul {x}, {q}",
        "sub {r0}, {x}",
        "sub {r1}, {x}",
        "sub {u0}, rax",
        "sbb {r0}, rdx",
        "sub {c0}, rax",
        "sbb {r1}, rdx",
        // A and q + 1 (q + CF) when A's top limb is below q0, else C and q.
        "cmp {r0}, {t}",
        "cmovb {r1}, {r0}",
        "cmovae {u0}, {c0}",
        "adc {q}, 0",
        "mov {r0}, {u0}",
        // r1 r0 >= d, which needs r1 >= d1: q += 1, r1 r0 -= d
        "cmp {r1}, {d1}",
        "jae 7f",
        "4:",
        "mov [{p}], {q}",
        "lea {p}, [{p} - 8]",
        "sub {n}, 1",
        "jnc 2b",
        "jmp 6f",
        "7:",
        "movq {x}, {d0}",
        "ja 5f",
        "cmp {r0}, {x}",
        "jb 4b",
        "5:",
        "sub {r0}, {x}",
        "sbb {r1}, {d1}",
        "add {q}, 1",
        "jmp 4b",
        "6:",
        in("rcx") s as u64,
        p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
        n = inout(reg) len - 1 => _,
        cur = inout(xmm_reg) buf[len - 1] => _,
        r1 = inout(reg) r1,
        r0 = inout(reg) r0,
        v = in(xmm_reg) v,
        d0 = in(xmm_reg) d0,
        d1 = in(reg) d1,
        u0 = out(reg) _,
        t = out(reg) _,
        q = out(reg) _,
        c0 = out(reg) _,
        x = out(reg) _,
        out("rax") _,
        out("rdx") _,
        options(nostack),
    );
    ((r1 as u128) << 64) | r0 as u128
}

// BMI2 (`mulx`) counterpart of `div_prim2_asm_base`: eliminates fixed-`rax` pressure so `s == 0`
// keeps both `v` and `d0` in GPRs (zero XMMs) and `s != 0` caches `cur` directly in a GPR.
// SAFETY: caller must ensure the CPU supports BMI2 (`mulx`).
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
unsafe fn div_prim2_asm_bmi2(
    buf: &mut [u64],
    d1: u64,
    d0: u64,
    v: u64,
    s: u32,
    mut r1: u64,
    mut r0: u64,
) -> u128 {
    let len = buf.len();
    if s == 0 {
        asm!(
            "2:",
            "mov {u0}, [{p}]",
            // q:t = v * r1 + (r1, r0)
            "mov rdx, {r1}",
            "mulx {q}, {t}, {v}",
            "add {t}, {r0}",
            "adc {q}, {r1}",
            // C = (r0 - q*d1):u0 - q*d0 in r1:c0; A = C - d in r0:u0.
            "mov {r1}, {r0}",
            "mov {c0}, {u0}",
            "mov rdx, {q}",
            "mulx {x}, rdx, {d0}",
            "sub {u0}, {d0}",
            "sbb {r0}, {d1}",
            "sub {u0}, rdx",
            "sbb {r0}, {x}",
            "sub {c0}, rdx",
            "sbb {r1}, {x}",
            "mov {x}, {d1}",
            "imul {x}, {q}",
            "sub {r0}, {x}",
            "sub {r1}, {x}",
            // A and q + 1 if A_hi < q0, else C and q.
            "cmp {r0}, {t}",
            "cmovb {r1}, {r0}",
            "cmovae {u0}, {c0}",
            "adc {q}, 0",
            "mov {r0}, {u0}",
            // Rare: r1:r0 >= d -> q += 1, r1:r0 -= d.
            "cmp {r1}, {d1}",
            "jae 7f",
            "4:",
            "mov [{p}], {q}",
            "lea {p}, [{p} - 8]",
            "sub {n}, 1",
            "jnc 2b",
            "jmp 6f",
            "7:",
            "ja 5f",
            "cmp {r0}, {d0}",
            "jb 4b",
            "5:",
            "sub {r0}, {d0}",
            "sbb {r1}, {d1}",
            "add {q}, 1",
            "jmp 4b",
            "6:",
            p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
            n = inout(reg) len - 1 => _,
            r1 = inout(reg) r1,
            r0 = inout(reg) r0,
            v = in(reg) v,
            d0 = in(reg) d0,
            d1 = in(reg) d1,
            u0 = out(reg) _,
            t = out(reg) _,
            q = out(reg) _,
            c0 = out(reg) _,
            x = out(reg) _,
            out("rdx") _,
            options(nostack),
        );
        return ((r1 as u128) << 64) | r0 as u128;
    }
    asm!(
        "2:",
        "xor {t:e}, {t:e}",
        "test {n}, {n}",
        "jz 3f",
        "mov {t}, [{p} - 8]",
        "3:",
        "mov {u0}, {cur}",
        "shld {u0}, {t}, cl",
        "mov {cur}, {t}",
        // q:t = v * r1 + (r1, r0)
        "mov rdx, {r1}",
        "movq {x}, {v}",
        "mulx {q}, {t}, {x}",
        "add {t}, {r0}",
        "adc {q}, {r1}",
        // C = (r0 - q*d1):u0 - q*d0 in r1:c0; A = C - d in r0:u0.
        "mov {r1}, {r0}",
        "mov {c0}, {u0}",
        "movq {x}, {d0}",
        "sub {u0}, {x}",
        "sbb {r0}, {d1}",
        "mov rdx, {q}",
        "mulx {x}, rdx, {x}",
        "sub {u0}, rdx",
        "sbb {r0}, {x}",
        "sub {c0}, rdx",
        "sbb {r1}, {x}",
        "mov {x}, {d1}",
        "imul {x}, {q}",
        "sub {r0}, {x}",
        "sub {r1}, {x}",
        // A and q + 1 if A_hi < q0, else C and q.
        "cmp {r0}, {t}",
        "cmovb {r1}, {r0}",
        "cmovae {u0}, {c0}",
        "adc {q}, 0",
        "mov {r0}, {u0}",
        // Rare: r1:r0 >= d -> q += 1, r1:r0 -= d.
        "cmp {r1}, {d1}",
        "jae 7f",
        "4:",
        "mov [{p}], {q}",
        "lea {p}, [{p} - 8]",
        "sub {n}, 1",
        "jnc 2b",
        "jmp 6f",
        "7:",
        "movq {x}, {d0}",
        "ja 5f",
        "cmp {r0}, {x}",
        "jb 4b",
        "5:",
        "sub {r0}, {x}",
        "sbb {r1}, {d1}",
        "add {q}, 1",
        "jmp 4b",
        "6:",
        in("rcx") s as u64,
        p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
        n = inout(reg) len - 1 => _,
        cur = inout(reg) buf[len - 1] => _,
        r1 = inout(reg) r1,
        r0 = inout(reg) r0,
        v = in(xmm_reg) v,
        d0 = in(xmm_reg) d0,
        d1 = in(reg) d1,
        u0 = out(reg) _,
        t = out(reg) _,
        q = out(reg) _,
        c0 = out(reg) _,
        x = out(reg) _,
        out("rdx") _,
        options(nostack),
    );
    ((r1 as u128) << 64) | r0 as u128
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
pub(crate) unsafe fn div_prim2_asm(
    buf: &mut [u64],
    d1: u64,
    d0: u64,
    v: u64,
    s: u32,
    r1: u64,
    r0: u64,
) -> u128 {
    #[cfg(target_feature = "bmi2")]
    {
        div_prim2_asm_bmi2(buf, d1, d0, v, s, r1, r0)
    }
    #[cfg(not(target_feature = "bmi2"))]
    {
        #[target_feature(enable = "bmi2")]
        unsafe fn bmi2(
            buf: &mut [u64],
            d1: u64,
            d0: u64,
            v: u64,
            s: u32,
            r1: u64,
            r0: u64,
        ) -> u128 {
            div_prim2_asm_bmi2(buf, d1, d0, v, s, r1, r0)
        }
        if div_bmi2_available() {
            return bmi2(buf, d1, d0, v, s, r1, r0);
        }
        div_prim2_asm_base(buf, d1, d0, v, s, r1, r0)
    }
}
#[cfg(all(not(miri), target_arch = "aarch64"))]
#[inline(always)]
pub(crate) unsafe fn div_prim2_asm(
    buf: &mut [u64],
    d1: u64,
    d0: u64,
    v: u64,
    s: u32,
    mut r1: u64,
    mut r0: u64,
) -> u128 {
    let len = buf.len();
    macro_rules! aarch64_div_prim2_body {
        () => {
            concat!(
                // h q0 = v r1, and r1 d's low two limbs in a1 a0 beside it. madd would wait for a1
                // before multiplying, as M1 forwards a late accumulator only from another multiply-add.
                "mul {q0}, {v}, {r1}\n",
                "umulh {h}, {v}, {r1}\n",
                "mul {a0}, {r1}, {d0}\n",
                "umulh {a1}, {r1}, {d0}\n",
                "mul {a2}, {r1}, {d1}\n",
                "add {a1}, {a1}, {a2}\n",
                // q0 += r0 with carry c, q = h + r1 + c, and c d in c1 t.
                "adds {q0}, {q0}, {r0}\n",
                "adc {q}, {h}, {r1}\n",
                "csel {t}, {d0}, xzr, cs\n",
                "csel {c1}, {d1}, xzr, cs\n",
                // r0 u0 = (r0 u0) - d - r1 d - c d
                "subs {u0}, {u0}, {d0}\n",
                "sbc {r0}, {r0}, {d1}\n",
                "subs {u0}, {u0}, {a0}\n",
                "sbc {r0}, {r0}, {a1}\n",
                "subs {u0}, {u0}, {t}\n",
                "sbc {r0}, {r0}, {c1}\n",
                // r0 u0 -= h d, the remainder for q + 1, and c1 t = r0 u0 + d, the one for q.
                "mul {a0}, {h}, {d0}\n",
                "umulh {a1}, {h}, {d0}\n",
                "mul {a2}, {h}, {d1}\n",
                "add {a1}, {a1}, {a2}\n",
                "subs {u0}, {u0}, {a0}\n",
                "sbc {r0}, {r0}, {a1}\n",
                "adds {t}, {u0}, {d0}\n",
                "adc {c1}, {r0}, {d1}\n",
                // r0 u0 and q + 1 when r0 < q0, else c1 t and q.
                "cmp {r0}, {q0}\n",
                "csel {r1}, {r0}, {c1}, lo\n",
                "csel {r0}, {u0}, {t}, lo\n",
                "cinc {q}, {q}, lo\n",
                // r1 r0 >= d, which needs r1 >= d1: q += 1, r1 r0 -= d
                "cmp {r1}, {d1}\n",
                "b.hs 5f\n",
                "4:\n",
                "str {q}, [{p}], #-8\n",
                "subs {n}, {n}, #1\n",
                "b.hs 2b\n",
                "b 6f\n",
                "5:\n",
                "b.hi 7f\n",
                "cmp {r0}, {d0}\n",
                "b.lo 4b\n",
                "7:\n",
                "subs {r0}, {r0}, {d0}\n",
                "sbc {r1}, {r1}, {d1}\n",
                "add {q}, {q}, #1\n",
                "b 4b\n",
                "6:",
            )
        };
    }
    if s == 0 {
        asm!(
            "2:",
            "ldr {u0}, [{p}]",
            aarch64_div_prim2_body!(),
            p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
            n = inout(reg) len - 1 => _,
            r1 = inout(reg) r1,
            r0 = inout(reg) r0,
            v = in(reg) v,
            d1 = in(reg) d1,
            d0 = in(reg) d0,
            u0 = out(reg) _,
            t = out(reg) _,
            q = out(reg) _,
            q0 = out(reg) _,
            h = out(reg) _,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            c1 = out(reg) _,
            options(nostack),
        );
        return ((r1 as u128) << 64) | r0 as u128;
    }
    asm!(
        "2:",
        // u0 = (cur << s) | (nxt >> (64 - s)), caching `cur` across iterations (1 load per limb).
        "mov {a0}, xzr",
        "cbz {n}, 3f",
        "ldr {a0}, [{p}, #-8]",
        "3:",
        "lsl {u0}, {cur}, {s}",
        "lsr {t}, {a0}, #1",
        "lsr {t}, {t}, {ns}",
        "orr {u0}, {u0}, {t}",
        "mov {cur}, {a0}",
        aarch64_div_prim2_body!(),
        s = in(reg) s as u64,
        ns = in(reg) 63 - s as u64,
        p = inout(reg) buf.as_mut_ptr().add(len - 1) => _,
        n = inout(reg) len - 1 => _,
        cur = inout(reg) buf[len - 1] => _,
        r1 = inout(reg) r1,
        r0 = inout(reg) r0,
        v = in(reg) v,
        d1 = in(reg) d1,
        d0 = in(reg) d0,
        u0 = out(reg) _,
        t = out(reg) _,
        q = out(reg) _,
        q0 = out(reg) _,
        h = out(reg) _,
        a0 = out(reg) _,
        a1 = out(reg) _,
        a2 = out(reg) _,
        c1 = out(reg) _,
        options(nostack),
    );
    ((r1 as u128) << 64) | r0 as u128
}
#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline(always)]
pub(crate) fn div_prim2_asm_portable(
    buf: &mut [u64],
    d1: u64,
    d0: u64,
    v: u64,
    s: u32,
    mut r1: u64,
    mut r0: u64,
) -> u128 {
    let len = buf.len();
    debug_assert!(len > 0 && s < 64 && d1 >> 63 == 1 && (r1 < d1 || (r1 == d1 && r0 < d0)));
    let ns = 63 - s;
    let mut cur = buf[len - 1];
    for i in (0..len).rev() {
        let nxt = if i > 0 { buf[i - 1] } else { 0 };
        let u0 = (cur << s) | ((nxt >> 1) >> ns);
        let q;
        (q, r1, r0) = div_3_2_limb_portable(r1, r0, u0, d1, d0, v);
        buf[i] = q;
        cur = nxt;
    }
    ((r1 as u128) << 64) | r0 as u128
}
#[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
#[inline(always)]
pub(crate) unsafe fn div_prim2_asm(
    buf: &mut [u64],
    d1: u64,
    d0: u64,
    v: u64,
    s: u32,
    r1: u64,
    r0: u64,
) -> u128 {
    div_prim2_asm_portable(buf, d1, d0, v, s, r1, r0)
}
// Divides buf in place by a two-limb prim and returns the remainder; the quotient has
// buf.len() - 1 limbs, so buf's top limb ends up zero. A one-limb prim goes to div_prim.
pub fn div_prim2(buf: &mut [u64], prim: u128) -> u128 {
    if prim <= u64::MAX as u128 {
        return div_prim(buf, prim as u64) as u128;
    }
    let len = buf.len();
    if len < 2 {
        let r = buf.first().map_or(0, |&x| x as u128);
        buf.fill(0);
        return r;
    }

    // Normalize prim and take its reciprocal v = floor((B^3 - 1) / d) - B.
    let s = prim.leading_zeros();
    let d = prim << s;
    let (d1, d0) = ((d >> 64) as u64, d as u64);
    let v = reciprocal_3_2(d1, d0);

    // The top two limbs of buf << s start the remainder (two shifts each, so s = 0 shifts
    // the limb below out entirely rather than by 0).
    let (top, next) = (buf[len - 1], buf[len - 2]);
    let r1 = (top >> 1) >> (63 - s);
    let r0 = (top << s) | ((next >> 1) >> (63 - s));
    buf[len - 1] = 0;
    unsafe { div_prim2_asm(&mut buf[..len - 1], d1, d0, v, s, r1, r0) >> s }
}

#[cfg(all(test, feature = "std"))]
#[path = "../tests/test_div_nr.rs"]
mod test_div_nr;
