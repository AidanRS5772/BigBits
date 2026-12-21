use super::exact_fraction;
use crate::utils::consts::{
    ln2_build, ln2_dyn, ln2_ends, ln2_static, ln2_static_sum, ln2_static_unguarded, pi_build,
    pi_dyn, pi_end, pi_static, pi_static_sum, Ln2Nodes, LN2_LIMBS, PI_LIMBS,
};
use crate::utils::mul::mul_dyn;
use crate::utils::series::*;
use crate::utils::utils::{add_buf, add_prim, cmp_buf, sub_buf, trim_lz};
use crate::utils::CapacityError;
use std::marker::PhantomData;

// Small leaves give deep trees, so most work runs through merges, and the
// low parallel cutoff runs most of the splits of a large tree in parallel.
const C: SplitCutoffs = SplitCutoffs {
    leaf_limbs: 2,
    leaf_terms: 1,
    par_limbs: 64,
    par_work: 0,
};

// Serial cutoffs with leaves of at most leaf_terms terms, or below leaf_limbs.
fn leaves(leaf_limbs: u64, leaf_terms: u64) -> SplitCutoffs {
    SplitCutoffs {
        leaf_limbs,
        leaf_terms,
        par_limbs: u64::MAX,
        par_work: 0,
    }
}

// Dynamic nodes are exact, unreduced fractions, so any split of [a, b), serial
// or parallel, must match one leaf summing the whole range bit for bit.

struct BbpLin;
impl BBPSeries for BbpLin {
    no_tail!(1);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        4 * n + 3
    }
}

struct BbpQuad;
impl BBPSeries for BbpQuad {
    no_tail!(1);
    fn p(n: u64) -> u64 {
        3 * n + 2
    }
    fn q(n: u64) -> u64 {
        n * (4 * n + 3)
    }
}

struct EngelFact;
impl EngelSeries for EngelFact {
    no_tail!(2);
    fn p(n: u64) -> u64 {
        n % 3
    }
    fn q(n: u64) -> u64 {
        n
    }
}

struct Hyp;
impl HyperSeries for Hyp {
    no_tail!(0);
    fn p(n: u64) -> u64 {
        n + 1
    }
    fn q(n: u64) -> u64 {
        2 * n + 2
    }
    fn r(n: u64) -> u64 {
        2 * n + 1
    }
}

fn check_bbp<S: BBPSeries>(shift: u64, a: u64, b: u64) {
    let ctx = Shift(shift);
    let want = DynNodeBBP::<S>::leaf(&ctx, a, b, true);
    for _ in 0..3 {
        let got = bin_split_tree_at::<DynNodeBBP<S>>(&ctx, a, b, true, C);
        assert_eq!((got.a, got.b), (want.a, want.b));
        assert!(got.p == want.p && got.q == want.q, "BBP [{a}, {b}) differs");
    }
}

#[test]
fn test_bbp_tree_matches_single_leaf() {
    for b in [2, 17, 300, 2500, 9000] {
        check_bbp::<BbpLin>(4, 1, b);
    }
    check_bbp::<BbpQuad>(4, 1, 6000);
    check_bbp::<BbpLin>(70, 5, 3000);
}

// A tree started off the pool, as a test thread starts it, splits in parallel only with
// `par_work` of limbs times terms at the node (the split has to wake the pool); on a pool worker
// the limb gate alone decides. Either way the gate changes when halves are built, never what
// they are: every setting gives the single leaf's fraction, started here and from a worker.
#[test]
fn test_split_work_gate_keeps_trees_exact() {
    let ctx = Shift(4);
    let want = DynNodeBBP::<BbpLin>::leaf(&ctx, 1, 3000, true);
    for par_work in [0, 1, 1 << 12, 1 << 20, u64::MAX] {
        let cut = SplitCutoffs { par_work, ..C };
        let got = bin_split_tree_at::<DynNodeBBP<BbpLin>>(&ctx, 1, 3000, true, cut);
        assert!(
            got.p == want.p && got.q == want.q,
            "off the pool, par_work {par_work}"
        );
        let (l, _) = rayon::join(
            || bin_split_tree_at::<DynNodeBBP<BbpLin>>(&ctx, 1, 3000, true, cut),
            || (),
        );
        assert!(
            l.p == want.p && l.q == want.q,
            "on a worker, par_work {par_work}"
        );
    }
}

#[test]
fn test_engel_tree_matches_single_leaf() {
    for b in [3, 40, 2500, 9000] {
        let ctx = Shift(1);
        let want = DynNodeEngel::<EngelFact>::leaf(&ctx, 2, b, true);
        for _ in 0..3 {
            let got = bin_split_tree_at::<DynNodeEngel<EngelFact>>(&ctx, 2, b, true, C);
            assert!(got.p == want.p && got.q == want.q, "Engel [2, {b}) differs");
        }
    }
}

fn check_hyper(x: &[u64], shift: u64, b: u64) {
    let ctx = DynHyperCtx::new(x, shift);
    for last in [true, false] {
        let want = DynNodeHyper::<Hyp>::leaf(&ctx, 0, b, last);
        for _ in 0..3 {
            let got = bin_split_tree_at::<DynNodeHyper<Hyp>>(&ctx, 0, b, last, C);
            assert!(
                got.p == want.p && got.q == want.q && got.r == want.r,
                "Hyper x={x:?} [0, {b}) last={last} differs"
            );
        }
    }
}

#[test]
fn test_hyper_tree_matches_single_leaf() {
    for b in [2, 50, 2500, 6000] {
        check_hyper(&[1], 8, b);
    }
    check_hyper(&[0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112, 3000);
    check_hyper(&[12345], 20, 3000);
}

// floor(ln(2) * 2^(64 * 32)), little-endian.
const LN2_32: [u64; 32] = [
    0x5f50b5185064c18b,
    0x078f735d1b2db31b,
    0xae313cdb6c606cb1,
    0x955d5179b1e17b9d,
    0x0c480a5417350d2c,
    0x074db6015cfe7aa3,
    0x6a9c7f8a5e148e82,
    0x25669b333564a337,
    0x4c1a1e0bd1d6095d,
    0xcccc4e659393514c,
    0xc943e732b479cd33,
    0x17460775db8990e5,
    0x7d2e23de1400b396,
    0xee569d6dfc1efa15,
    0x610d30f88fe551a2,
    0x07f4ca11fb5bfb90,
    0xda2d97c50f3fd5c6,
    0x655fa1872f20e3a2,
    0xf5dfa6bd38303248,
    0x72ce87b19d6548ca,
    0x256fa0ec7657f74b,
    0xb9ea9bc3b136603b,
    0x1acbda11317c387e,
    0x3e96ca16224ae8c5,
    0x27573b291169b825,
    0xed2eae35c1382144,
    0x559552fb4afa1b10,
    0xe7b876206debac98,
    0x8a0d175b8baafa2b,
    0x40f343267298b62d,
    0xc9e3b39803f2f6af,
    0xb17217f7d1cf79ab,
];

#[test]
fn test_ln2_dyn_concurrent_requests() {
    use rayon::prelude::*;
    // floor(ln(2) * B^m) is the top m limbs of floor(ln(2) * B^M) for m <= M.
    // Requests up to LN2_LIMBS come from the table and longer ones from the series
    // built past it, which some of these extend concurrently.
    let mut full = vec![0; LN2_LIMBS + 100];
    ln2_dyn(&mut full);
    assert_eq!(&full[full.len() - 32..], &LN2_32[..]);
    let lens: Vec<usize> = (0..64).map(|i| 1 + (i * 37) % (LN2_LIMBS + 200)).collect();
    lens.par_iter().for_each(|&l| {
        let mut out = vec![0; l];
        ln2_dyn(&mut out);
        let m = l.min(full.len());
        assert_eq!(&out[l - m..], &full[full.len() - m..], "ln2 at {l} limbs");
    });
    let mut big = vec![0; LN2_LIMBS + 200];
    ln2_dyn(&mut big);
    assert_eq!(&big[big.len() - full.len()..], &full[..]);
}

// ln2.bin is the series built one limb past it, less that limb (examples/gen_ln2.rs),
// and both caches serve any request up to its length from it, whatever N is.
#[test]
fn test_ln2_static_table() {
    let mut full = vec![0; LN2_LIMBS + 1];
    ln2_dyn(&mut full);
    let full = &full[1..];
    assert_eq!(&full[LN2_LIMBS - 32..], &LN2_32[..]);
    for l in [0, 1, 31, 32, 33, 500, LN2_LIMBS - 1, LN2_LIMBS] {
        let (mut out, mut dyn_out) = (vec![0; l], vec![0; l]);
        ln2_static::<8>(&mut out).unwrap();
        ln2_dyn(&mut dyn_out);
        assert_eq!(&out[..], &full[LN2_LIMBS - l..], "ln2 at {l} limbs");
        assert_eq!(dyn_out, out, "ln2_dyn at {l} limbs");
    }
}

// Past the table the static cache sums the series itself, and its guard limb
// absorbs the static nodes' truncation, so it matches ln2_dyn exactly.
#[test]
fn test_ln2_static_past_table() {
    fn check<const N: usize>(l: usize) {
        let (mut want, mut out) = (vec![0; l], vec![0; l]);
        ln2_dyn(&mut want);
        ln2_static::<N>(&mut out).unwrap();
        assert_eq!(out, want, "ln2 at {l} limbs, N = {N}");
    }
    check::<{ LN2_LIMBS + 4 }>(LN2_LIMBS + 1);
    check::<{ LN2_LIMBS + 16 }>(LN2_LIMBS + 1);
    check::<{ LN2_LIMBS + 16 }>(LN2_LIMBS + 7);
}

#[test]
fn test_ln2_static_past_table_small_n() {
    let err = ln2_static::<{ LN2_LIMBS + 3 }>(&mut [0; LN2_LIMBS + 1]);
    assert_eq!(
        err,
        Err(CapacityError {
            min_n: LN2_LIMBS + 4
        })
    );
}

// The top 32 limbs of floor(pi * B^1023), from Machin's formula.
const PI_32: [u64; 32] = [
    0xb4cc5c341141e8ce,
    0x55ca396a2aab10b6,
    0x5748986263e81440,
    0xe65525f3aa55ab94,
    0x78af2fda55605c60,
    0xd71577c1bd314b27,
    0x6c9e0e8bb01e8a3e,
    0x8e79dcb0603a180e,
    0xca417918b8db38ef,
    0xc5d1b023286085f0,
    0x9c30d5392af26013,
    0x7b54a41dc25a59b5,
    0x718bcd5882154aee,
    0x0d95748f728eb658,
    0xa458fea3f4933d7e,
    0x636920d871574e69,
    0x0801f2e2858efc16,
    0x24a19947b3916cf7,
    0xba7c9045f12c7f99,
    0xb8e1afed6a267e96,
    0x2ffd72dbd01adfb7,
    0xd1310ba698dfb5ac,
    0x9216d5d98979fb1b,
    0x3f84d5b5b5470917,
    0xc0ac29b7c97c50dd,
    0xbe5466cf34e90c6c,
    0x452821e638d01377,
    0x082efa98ec4e6c89,
    0xa4093822299f31d0,
    0x13198a2e03707344,
    0x243f6a8885a308d3,
    0x0000000000000003,
];

#[test]
fn test_pi_dyn_concurrent_requests() {
    use rayon::prelude::*;
    // floor(pi * B^(m - 1)) is the top m limbs of floor(pi * B^(M - 1)) for m <= M.
    // Requests up to PI_LIMBS come from the table and longer ones from the series
    // built past it, which some of these extend concurrently.
    let mut full = vec![0; PI_LIMBS + 100];
    pi_dyn(&mut full);
    assert_eq!(&full[full.len() - 32..], &PI_32[..]);
    let lens: Vec<usize> = (0..64).map(|i| 1 + (i * 37) % (PI_LIMBS + 200)).collect();
    lens.par_iter().for_each(|&l| {
        let mut out = vec![0; l];
        pi_dyn(&mut out);
        let m = l.min(full.len());
        assert_eq!(&out[l - m..], &full[full.len() - m..], "pi at {l} limbs");
    });
    let mut big = vec![0; PI_LIMBS + 200];
    pi_dyn(&mut big);
    assert_eq!(&big[big.len() - full.len()..], &full[..]);
}

// pi.bin is the series built one limb past it, less that limb (examples/gen_pi.rs), and
// both caches serve any request up to its length from it, whatever N is.
#[test]
fn test_pi_static_table() {
    let mut full = vec![0; PI_LIMBS + 1];
    pi_dyn(&mut full);
    let full = &full[1..];
    assert_eq!(&full[PI_LIMBS - 32..], &PI_32[..]);
    for l in [0, 1, 31, 32, 33, 500, PI_LIMBS - 1, PI_LIMBS] {
        let (mut out, mut dyn_out) = (vec![0; l], vec![0; l]);
        pi_static::<8>(&mut out).unwrap();
        pi_dyn(&mut dyn_out);
        assert_eq!(&out[..], &full[PI_LIMBS - l..], "pi at {l} limbs");
        assert_eq!(dyn_out, out, "pi_dyn at {l} limbs");
    }
}

// The static series at every length up to the N - 3 bound match pi_dyn (here pi.bin)
// exactly: the guard limb absorbs the static nodes' truncation and the finish's rounding.
// test_pi_static_past_table runs it past the table against the dynamic series.
#[test]
fn test_pi_static_sum_matches_dyn() {
    fn check<const N: usize>() {
        for l in 1..=N - 3 {
            let (mut want, mut out) = (vec![0; l], vec![0; l]);
            pi_dyn(&mut want);
            pi_static_sum::<N>(&mut out).unwrap();
            assert_eq!(out, want, "pi at {l} limbs, N = {N}");
        }
    }
    check::<4>();
    check::<5>();
    check::<8>();
    check::<16>();
    check::<33>();
    check::<64>();
    check::<300>();
}

#[test]
fn test_pi_static_past_table() {
    fn check<const N: usize>(l: usize) {
        let (mut want, mut out) = (vec![0; l], vec![0; l]);
        pi_dyn(&mut want);
        pi_static::<N>(&mut out).unwrap();
        assert_eq!(out, want, "pi at {l} limbs, N = {N}");
    }
    check::<{ PI_LIMBS + 4 }>(PI_LIMBS + 1);
    check::<{ PI_LIMBS + 16 }>(PI_LIMBS + 1);
    check::<{ PI_LIMBS + 16 }>(PI_LIMBS + 13);
}

// Too small an N is a CapacityError, returned before out is touched.
#[test]
fn test_pi_static_small_n() {
    let mut out = [7; PI_LIMBS + 1];
    let err = pi_static::<{ PI_LIMBS + 3 }>(&mut out);
    assert_eq!(
        err,
        Err(CapacityError {
            min_n: PI_LIMBS + 4
        })
    );
    assert!(out.iter().all(|&l| l == 7));
    assert_eq!(
        pi_static_sum::<4>(&mut [0; 2]),
        Err(CapacityError { min_n: 5 })
    );
}

// Static finalize up to its out.len() + 2 <= N bound, against the exact quotient
// of the same P and Q (so no node truncation): a reciprocal of len + 2 limbs and
// a high product stay within one of it. The last two cases put the high
// product's overflow limb past len + 1 limbs, where it has no slot.
#[test]
fn test_ratio_to_fraction_static_up_to_bound() {
    fn check<const N: usize>(seed: u64) {
        let mut seed = seed;
        let mut rand = |len: usize, top: u64| {
            seed += 1;
            let mut x = crate::tests::rand_vec(len, seed);
            x[len - 1] = top;
            x
        };
        for len in N - 4..=N - 2 {
            let cases = [
                (rand(N, 1 << 62), rand(N, 1 << 63 | 3), 0),
                (rand(N - 2, u64::MAX), rand(N, 3), -64),
                (rand(N, u64::MAX / 3), rand(N, u64::MAX), 7),
                (rand(N, 1 << 61 | 9), rand(N - 1, 1 << 63 | 1), 63),
                (rand(N, 1), rand(N - 1, u64::MAX), 1),
            ];
            for (i, (p, q, shift)) in cases.into_iter().enumerate() {
                let want = exact_fraction(&p, &q, shift, len);
                let mut got = vec![0; len];
                ratio_to_fraction_static::<N>(&p, &q, shift, &mut got);
                let (lo, hi) = if got.iter().rev().le(want.iter().rev()) {
                    (&got, &want)
                } else {
                    (&want, &got)
                };
                let mut lo = lo.clone();
                add_prim(&mut lo, 1);
                assert!(
                    got == want || &lo == hi,
                    "N = {N}, len = {len}, case {i} is off by more than one"
                );
            }
        }
    }
    check::<16>(30_000);
    check::<64>(30_100);
    check::<419>(30_200);
    check::<2048>(30_300);
}

#[test]
#[should_panic(expected = "out.len() + 2 <= N")]
fn test_ratio_to_fraction_static_past_bound() {
    ratio_to_fraction_static::<16>(&[1], &[2], 0, &mut [0; 15]);
}

// Static nodes keep only their top 64 N bits, so their finalize can differ from
// the exact dynamic one only in rounding: by at most one in the lowest limb.
fn check_static<D, S>(dyn_ctx: &D::Ctx, static_ctx: &S::Ctx, a: u64, b: u64)
where
    D: Node + Send,
    S: Node + Send,
    D::Ctx: Sync,
    S::Ctx: Sync,
{
    check_static_at::<D, S>(dyn_ctx, static_ctx, a, b, 13, true, C);
}

// check_static with the static tree split at cut into len limbs.
fn check_static_at<D, S>(
    dyn_ctx: &D::Ctx,
    static_ctx: &S::Ctx,
    a: u64,
    b: u64,
    len: usize,
    last: bool,
    cut: SplitCutoffs,
) where
    D: Node + Send,
    S: Node + Send,
    D::Ctx: Sync,
    S::Ctx: Sync,
{
    let (mut want, mut got) = (vec![0u64; len], vec![0u64; len]);
    let want_neg = bin_split_tree_at::<D>(dyn_ctx, a, b, last, C).finalize(dyn_ctx, 0, &mut want);
    let got_neg =
        bin_split_tree_at::<S>(static_ctx, a, b, last, cut).finalize(static_ctx, 0, &mut got);
    let what = format!("static [{a}, {b}) at {cut:?}, {len} limbs");
    assert_eq!(got_neg, want_neg, "{what} has the wrong sign");
    // Limbs are little-endian, so order them from the top.
    let (lo, hi) = if got.iter().rev().le(want.iter().rev()) {
        (&got, &want)
    } else {
        (&want, &got)
    };
    let mut lo = lo.clone();
    add_prim(&mut lo, 1);
    assert!(got == want || &lo == hi, "{what} is off by more than one");
}

#[test]
fn test_static_nodes_match_dyn() {
    let ctx = Shift(4);
    for b in [2, 17, 300, 2500] {
        check_static::<DynNodeBBP<BbpLin>, StaticNodeBBP<16, BbpLin>>(&ctx, &ctx, 1, b);
        check_static::<DynNodeBBP<BbpLin>, StaticNodeBBP<64, BbpLin>>(&ctx, &ctx, 1, b);
    }
    check_static::<DynNodeBBP<BbpQuad>, StaticNodeBBP<16, BbpQuad>>(&ctx, &ctx, 1, 1000);
    let ctx = Shift(1);
    for b in [3, 40, 2500] {
        check_static::<DynNodeEngel<EngelFact>, StaticNodeEngel<16, EngelFact>>(&ctx, &ctx, 2, b);
        check_static::<DynNodeEngel<EngelFact>, StaticNodeEngel<64, EngelFact>>(&ctx, &ctx, 2, b);
    }
    for (x, shift) in [
        (vec![1u64], 8u64),
        (vec![12345], 20),
        (vec![0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112),
    ] {
        for b in [2, 50, 2500] {
            let d = DynHyperCtx::new(&x, shift);
            let s16 = StaticHyperCtx::<16>::new(&x, shift);
            let s64 = StaticHyperCtx::<64>::new(&x, shift);
            check_static::<DynNodeHyper<Hyp>, StaticNodeHyper<16, Hyp>>(&d, &s16, 0, b);
            check_static::<DynNodeHyper<Hyp>, StaticNodeHyper<64, Hyp>>(&d, &s64, 0, b);
        }
    }
}

// Signed series: term n's sign by pattern K, and PART 0 is the whole signed
// series, 1 only its positive terms and 2 only its negative ones, unsigned.
fn negative<const K: u8>(n: u64) -> bool {
    match K {
        0 => n % 2 == 1,
        1 => true,
        2 => (n / 5) % 2 == 1,
        _ => n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 63 == 1,
    }
}

fn part<const K: u8, const PART: u8>(n: u64, p: u64) -> u64 {
    match PART {
        0 => p,
        1 if !negative::<K>(n) => p,
        2 if negative::<K>(n) => p,
        _ => 0,
    }
}

// Magnitudes that vary enough, with small q's and shifts, for partial sums to
// change sign mid-leaf and mid-merge.
fn mag(n: u64) -> u64 {
    n.wrapping_mul(7919) % 1000 + 1
}

struct SBbp<const K: u8, const PART: u8>;
impl<const K: u8, const PART: u8> BBPSeries for SBbp<K, PART> {
    no_tail!(1);
    const SIGNED: bool = PART == 0;
    fn p(n: u64) -> u64 {
        part::<K, PART>(n, mag(n))
    }
    fn q(n: u64) -> u64 {
        1 + n % 2
    }
    fn neg(n: u64) -> bool {
        PART == 0 && negative::<K>(n)
    }
}

struct SEngel<const K: u8, const PART: u8>;
impl<const K: u8, const PART: u8> EngelSeries for SEngel<K, PART> {
    no_tail!(1);
    const SIGNED: bool = PART == 0;
    fn p(n: u64) -> u64 {
        part::<K, PART>(n, mag(n) - 1)
    }
    fn q(n: u64) -> u64 {
        if n < 200 {
            1
        } else {
            n
        }
    }
    fn neg(n: u64) -> bool {
        PART == 0 && negative::<K>(n)
    }
}

struct SHyp<const K: u8, const PART: u8>;
impl<const K: u8, const PART: u8> HyperSeries for SHyp<K, PART> {
    no_tail!(1);
    const SIGNED: bool = PART == 0;
    fn p(n: u64) -> u64 {
        part::<K, PART>(n, mag(n))
    }
    fn q(n: u64) -> u64 {
        n + 2
    }
    fn r(n: u64) -> u64 {
        n + 3
    }
    fn neg(n: u64) -> bool {
        PART == 0 && negative::<K>(n)
    }
}

// pos - neg in sign-magnitude form.
fn signed_diff(pos: &[u64], neg: &[u64]) -> (Vec<u64>, bool) {
    let flip = cmp_buf(pos, neg) == std::cmp::Ordering::Less;
    let (big, small) = if flip { (neg, pos) } else { (pos, neg) };
    let mut d = big.to_vec();
    d.resize(d.len().max(small.len()), 0);
    sub_buf(&mut d, small);
    trim_lz(&mut d);
    (d, flip)
}

fn assert_signed(p: &[u64], neg: bool, want: (Vec<u64>, bool), what: &str) {
    assert_eq!(p, &want.0[..], "{what}: magnitude");
    assert!(want.0.is_empty() || neg == want.1, "{what}: sign");
}

fn check_signed_bbp<const K: u8>(shift: u64, a: u64, b: u64) {
    let ctx = Shift(shift);
    let pos = bin_split_tree_at::<DynNodeBBP<SBbp<K, 1>>>(&ctx, a, b, true, C);
    let neg = bin_split_tree_at::<DynNodeBBP<SBbp<K, 2>>>(&ctx, a, b, true, C);
    let want = signed_diff(&pos.p, &neg.p);
    let tree = bin_split_tree_at::<DynNodeBBP<SBbp<K, 0>>>(&ctx, a, b, true, C);
    let leaf = DynNodeBBP::<SBbp<K, 0>>::leaf(&ctx, a, b, true);
    for (got, how) in [(&tree, "tree"), (&leaf, "leaf")] {
        let what = format!("BBP K={K} shift={shift} [{a}, {b}) {how}");
        assert_signed(&got.p, got.neg, want.clone(), &what);
        assert_eq!(got.q, pos.q, "{what}: Q");
    }
}

fn check_signed_engel<const K: u8>(shift: u64, a: u64, b: u64) {
    let ctx = Shift(shift);
    let pos = bin_split_tree_at::<DynNodeEngel<SEngel<K, 1>>>(&ctx, a, b, true, C);
    let neg = bin_split_tree_at::<DynNodeEngel<SEngel<K, 2>>>(&ctx, a, b, true, C);
    let want = signed_diff(&pos.p, &neg.p);
    let tree = bin_split_tree_at::<DynNodeEngel<SEngel<K, 0>>>(&ctx, a, b, true, C);
    let leaf = DynNodeEngel::<SEngel<K, 0>>::leaf(&ctx, a, b, true);
    for (got, how) in [(&tree, "tree"), (&leaf, "leaf")] {
        let what = format!("Engel K={K} shift={shift} [{a}, {b}) {how}");
        assert_signed(&got.p, got.neg, want.clone(), &what);
        assert_eq!(got.q, pos.q, "{what}: Q");
    }
}

fn check_signed_hyper<const K: u8>(x: &[u64], shift: u64, b: u64) {
    let ctx = DynHyperCtx::new(x, shift);
    for last in [true, false] {
        let pos = bin_split_tree_at::<DynNodeHyper<SHyp<K, 1>>>(&ctx, 0, b, last, C);
        let neg = bin_split_tree_at::<DynNodeHyper<SHyp<K, 2>>>(&ctx, 0, b, last, C);
        let want = signed_diff(&pos.p, &neg.p);
        let tree = bin_split_tree_at::<DynNodeHyper<SHyp<K, 0>>>(&ctx, 0, b, last, C);
        let leaf = DynNodeHyper::<SHyp<K, 0>>::leaf(&ctx, 0, b, last);
        for (got, how) in [(&tree, "tree"), (&leaf, "leaf")] {
            let what = format!("Hyper K={K} x={x:?} [0, {b}) last={last} {how}");
            assert_signed(&got.p, got.neg, want.clone(), &what);
            assert_eq!((&got.q, &got.r), (&pos.q, &pos.r), "{what}: Q, R");
        }
    }
}

// A merge is the batch dispatcher's past its floor, P's two products fused in one output, and
// its own products and sum under it (`merge_floored`). On each side of the floor, found with its
// predicate, one merge of two leaves gives the single leaf's exact fraction: every part, and P's
// sign where the series is signed. `longest` and `floored` read a merge's parts as it does.
fn merges_at_the_floor<N: Node>(
    ctx: &N::Ctx,
    a: u64,
    last: bool,
    (terms, transforms): (usize, usize),
    longest: impl Fn(&N, &N) -> usize,
    same: impl Fn(&N, &N) -> bool,
    what: &str,
) {
    use crate::utils::mul::batch_floored;
    let halves = |b: u64| {
        let m = a + (b - a) / 2;
        (N::leaf(ctx, a, m, false), N::leaf(ctx, m, b, last))
    };
    let floored = |b: u64| {
        let (l, r) = halves(b);
        batch_floored(longest(&l, &r), terms, transforms)
    };
    // The first range past the floor, by doubling and bisection: the parts grow with the terms.
    let (mut lo, mut hi) = (a + 2, a + 4);
    while floored(hi) {
        (lo, hi) = (hi, a + 2 * (hi - a));
        assert!(hi - a < 1 << 16, "{what}: no merge past the batch's floor");
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if floored(mid) {
            lo = mid
        } else {
            hi = mid
        }
    }
    for b in [lo, hi, hi + 1, hi + (hi - a) / 2, a + 3 * (hi - a)] {
        let (l, r) = halves(b);
        let got = N::merge(ctx, l, r);
        assert!(
            same(&got, &N::leaf(ctx, a, b, last)),
            "{what} [{a}, {b}), floored: {}",
            floored(b)
        );
    }
}

#[test]
fn test_dyn_merges_are_exact_on_each_side_of_the_batch_floor() {
    let len = |parts: &[&Vec<u64>]| parts.iter().map(|x| x.len()).max().unwrap();
    // Shifts with bits and of whole limbs, the second far past the products it shifts.
    for shift in [4u64, 64, 77] {
        let ctx = Shift(shift);
        merges_at_the_floor::<DynNodeBBP<BbpQuad>>(
            &ctx,
            1,
            true,
            (3, 6),
            |l, r| len(&[&l.p, &l.q, &r.p, &r.q]),
            |x, y| x.p == y.p && x.q == y.q,
            &format!("BBP shift {shift}"),
        );
        merges_at_the_floor::<DynNodeBBP<SBbp<1, 0>>>(
            &ctx,
            1,
            true,
            (3, 6),
            |l, r| len(&[&l.p, &l.q, &r.p, &r.q]),
            |x, y| x.p == y.p && x.q == y.q && (x.p.is_empty() || x.neg == y.neg),
            &format!("signed BBP shift {shift}"),
        );
        merges_at_the_floor::<DynNodeEngel<SEngel<0, 0>>>(
            &ctx,
            1,
            true,
            (2, 5),
            |l, r| len(&[&l.p, &l.q, &r.q]),
            |x, y| x.p == y.p && x.q == y.q && (x.p.is_empty() || x.neg == y.neg),
            &format!("signed Engel shift {shift}"),
        );
    }
    for (x, shift) in [
        (vec![1u64], 9u64),
        (vec![12345], 20),
        (vec![0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112),
    ] {
        let ctx = DynHyperCtx::new(&x, shift);
        for last in [true, false] {
            let what = format!("Hyper x={x:?} shift {shift} last={last}");
            let counts = if last { (3, 7) } else { (4, 9) };
            merges_at_the_floor::<DynNodeHyper<SHyp<1, 0>>>(
                &ctx,
                0,
                last,
                counts,
                |l, r| {
                    let lr = l.r.as_ref().unwrap();
                    let mut parts = vec![&l.p, &l.q, lr, &r.p, &r.q];
                    parts.extend(r.r.as_ref());
                    len(&parts)
                },
                |x, y| x.p == y.p && x.q == y.q && x.r == y.r && (x.p.is_empty() || x.neg == y.neg),
                &what,
            );
        }
    }
}

#[test]
fn test_signed_bbp_matches_unsigned_parts() {
    for b in [2, 3, 17, 300, 2500] {
        for shift in [0, 3, 70] {
            check_signed_bbp::<0>(shift, 1, b);
            check_signed_bbp::<1>(shift, 1, b);
            check_signed_bbp::<2>(shift, 1, b);
            check_signed_bbp::<3>(shift, 1, b);
        }
    }
}

#[test]
fn test_signed_engel_matches_unsigned_parts() {
    for b in [3, 4, 40, 2500] {
        for shift in [0, 1, 70] {
            check_signed_engel::<0>(shift, 2, b);
            check_signed_engel::<1>(shift, 2, b);
            check_signed_engel::<2>(shift, 2, b);
            check_signed_engel::<3>(shift, 2, b);
        }
    }
}

#[test]
fn test_signed_hyper_matches_unsigned_parts() {
    let xs: [&[u64]; 3] = [&[1], &[12345], &[0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff]];
    for x in xs {
        for b in [2, 50, 2500] {
            for shift in [0, 3] {
                check_signed_hyper::<0>(x, shift, b);
                check_signed_hyper::<1>(x, shift, b);
                check_signed_hyper::<2>(x, shift, b);
                check_signed_hyper::<3>(x, shift, b);
            }
        }
    }
}

// A series' terms with term n's sign by pattern K.
struct Signed<S, const K: u8>(PhantomData<S>);
impl<S: BBPSeries, const K: u8> BBPSeries for Signed<S, K> {
    no_tail!(S::START);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        S::p(n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn neg(n: u64) -> bool {
        negative::<K>(n)
    }
}
impl<S: EngelSeries, const K: u8> EngelSeries for Signed<S, K> {
    no_tail!(S::START);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        S::p(n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn neg(n: u64) -> bool {
        negative::<K>(n)
    }
}
impl<S: HyperSeries, const K: u8> HyperSeries for Signed<S, K> {
    no_tail!(S::START);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        S::p(n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn r(n: u64) -> u64 {
        S::r(n)
    }
    fn neg(n: u64) -> bool {
        negative::<K>(n)
    }
}

// These signed sums cancel only mildly, so static nodes keep their precision.
#[test]
fn test_static_signed_nodes_match_dyn() {
    type L0 = Signed<BbpLin, 0>;
    type L3 = Signed<BbpLin, 3>;
    let ctx = Shift(4);
    for b in [2, 17, 300, 2500] {
        check_static::<DynNodeBBP<L0>, StaticNodeBBP<16, L0>>(&ctx, &ctx, 1, b);
        check_static::<DynNodeBBP<L3>, StaticNodeBBP<64, L3>>(&ctx, &ctx, 1, b);
    }
    type Q0 = Signed<BbpQuad, 0>;
    check_static::<DynNodeBBP<Q0>, StaticNodeBBP<16, Q0>>(&ctx, &ctx, 1, 1000);
    type E0 = Signed<EngelFact, 0>;
    type E3 = Signed<EngelFact, 3>;
    let ctx = Shift(1);
    for b in [3, 40, 2500] {
        check_static::<DynNodeEngel<E0>, StaticNodeEngel<16, E0>>(&ctx, &ctx, 2, b);
        check_static::<DynNodeEngel<E3>, StaticNodeEngel<64, E3>>(&ctx, &ctx, 2, b);
    }
    type H0 = Signed<Hyp, 0>;
    type H3 = Signed<Hyp, 3>;
    for (x, shift) in [
        (vec![1u64], 8u64),
        (vec![12345], 20),
        (vec![0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112),
    ] {
        for b in [2, 50, 2500] {
            let d = DynHyperCtx::new(&x, shift);
            let s16 = StaticHyperCtx::<16>::new(&x, shift);
            let s64 = StaticHyperCtx::<64>::new(&x, shift);
            check_static::<DynNodeHyper<H0>, StaticNodeHyper<16, H0>>(&d, &s16, 0, b);
            check_static::<DynNodeHyper<H3>, StaticNodeHyper<64, H3>>(&d, &s64, 0, b);
        }
    }
}

// The ln(2) series with the largest terms, sum 1 / ((4n + 1) 16^n).
struct Ln2Like;
impl BBPSeries for Ln2Like {
    no_tail!(0);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        4 * n + 1
    }
}

// Single-term leaves, leaves of up to two terms, the default cutoffs, and
// u64::MAX limbs, which makes [a, b) a single leaf so all splitting happens
// inside it.
fn check_static_cutoffs<D, S>(dyn_ctx: &D::Ctx, static_ctx: &S::Ctx, a: u64, b: u64, len: usize)
where
    D: Node + Send,
    S: Node + Send,
    D::Ctx: Sync,
    S::Ctx: Sync,
{
    for cut in [
        leaves(0, 1),
        leaves(0, 2),
        SplitCutoffs::of::<S>(),
        leaves(u64::MAX, 1),
    ] {
        check_static_at::<D, S>(dyn_ctx, static_ctx, a, b, len, true, cut);
    }
}

fn static_any_cutoff_at<const N: usize>() {
    let len = N - 2;
    type L3 = Signed<BbpLin, 3>;
    let ctx = Shift(4);
    for (a, b) in [(1, 2), (1, 300), (1, 2500), (900, 1400)] {
        check_static_cutoffs::<DynNodeBBP<BbpLin>, StaticNodeBBP<N, BbpLin>>(&ctx, &ctx, a, b, len);
        check_static_cutoffs::<DynNodeBBP<Ln2Like>, StaticNodeBBP<N, Ln2Like>>(
            &ctx, &ctx, a, b, len,
        );
        check_static_cutoffs::<DynNodeBBP<L3>, StaticNodeBBP<N, L3>>(&ctx, &ctx, a, b, len);
    }
    check_static_cutoffs::<DynNodeBBP<BbpQuad>, StaticNodeBBP<N, BbpQuad>>(
        &ctx, &ctx, 1, 1000, len,
    );
    type E3 = Signed<EngelFact, 3>;
    let ctx = Shift(1);
    for (a, b) in [(2, 3), (2, 300), (2, 2500), (900, 1400)] {
        check_static_cutoffs::<DynNodeEngel<EngelFact>, StaticNodeEngel<N, EngelFact>>(
            &ctx, &ctx, a, b, len,
        );
        check_static_cutoffs::<DynNodeEngel<E3>, StaticNodeEngel<N, E3>>(&ctx, &ctx, a, b, len);
    }
    type H3 = Signed<Hyp, 3>;
    for (x, shift) in [
        (vec![1u64], 8u64),
        (vec![12345], 20),
        (vec![0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112),
    ] {
        let d = DynHyperCtx::new(&x, shift);
        let s = StaticHyperCtx::<N>::new(&x, shift);
        for b in [2, 50, 2500] {
            check_static_cutoffs::<DynNodeHyper<Hyp>, StaticNodeHyper<N, Hyp>>(&d, &s, 0, b, len);
            check_static_cutoffs::<DynNodeHyper<H3>, StaticNodeHyper<N, H3>>(&d, &s, 0, b, len);
        }
    }
}

// Static leaves too big for N limbs split themselves, so every cutoff is valid
// at every N, up to finalize's N - 2 bound.
#[test]
fn test_static_nodes_any_cutoff() {
    static_any_cutoff_at::<4>();
    static_any_cutoff_at::<8>();
    static_any_cutoff_at::<16>();
    static_any_cutoff_at::<64>();
}

// Leaves that overflowed their N limbs before static leaves could split, each
// built as one leaf as the old term cutoffs did.
#[test]
fn test_static_large_leaf_regressions() {
    let one = leaves(u64::MAX, 1);
    let ctx = Shift(4);
    type D = DynNodeBBP<Ln2Like>;
    check_static_at::<D, StaticNodeBBP<8, Ln2Like>>(&ctx, &ctx, 1, 53, 5, true, one);
    check_static_at::<D, StaticNodeBBP<64, Ln2Like>>(&ctx, &ctx, 149, 501, 61, true, one);
    let ctx = Shift(1);
    check_static_at::<DynNodeEngel<EngelFact>, StaticNodeEngel<8, EngelFact>>(
        &ctx, &ctx, 2, 300, 5, true, one,
    );
    let (d, s) = (DynHyperCtx::new(&[1], 1), StaticHyperCtx::<8>::new(&[1], 1));
    check_static_at::<DynNodeHyper<Hyp>, StaticNodeHyper<8, Hyp>>(&d, &s, 0, 300, 5, true, one);
}

// A fit bound that undercounts would overflow exactly at the size limit, so
// build a single leaf of every size from one term to well past it.
fn sweep_leaves<D, S>(
    dyn_ctx: &D::Ctx,
    static_ctx: &S::Ctx,
    a: u64,
    max_t: u64,
    len: usize,
    last: bool,
) where
    D: Node + Send,
    S: Node + Send,
    D::Ctx: Sync,
    S::Ctx: Sync,
{
    for t in 1..=max_t {
        let one = leaves(u64::MAX, 1);
        check_static_at::<D, S>(dyn_ctx, static_ctx, a, a + t, len, last, one);
    }
}

fn static_leaf_sweep_at<const N: usize>() {
    // Every term below costs at least 2 bits of Q, so 32N + 8 terms never fit.
    let (len, max_t) = (N - 2, 32 * N as u64 + 8);
    type L3 = Signed<BbpLin, 3>;
    type Q0 = Signed<BbpQuad, 0>;
    let ctx = Shift(4);
    for a in [1, 1000] {
        sweep_leaves::<DynNodeBBP<Ln2Like>, StaticNodeBBP<N, Ln2Like>>(
            &ctx, &ctx, a, max_t, len, true,
        );
        sweep_leaves::<DynNodeBBP<L3>, StaticNodeBBP<N, L3>>(&ctx, &ctx, a, max_t, len, true);
        sweep_leaves::<DynNodeBBP<Q0>, StaticNodeBBP<N, Q0>>(&ctx, &ctx, a, max_t, len, true);
    }
    type E3 = Signed<EngelFact, 3>;
    let ctx = Shift(1);
    for a in [2, 1000] {
        sweep_leaves::<DynNodeEngel<E3>, StaticNodeEngel<N, E3>>(&ctx, &ctx, a, max_t, len, true);
    }
    type H3 = Signed<Hyp, 3>;
    for (x, shift) in [(vec![1u64], 8u64), (vec![12345], 20)] {
        let d = DynHyperCtx::new(&x, shift);
        let s = StaticHyperCtx::<N>::new(&x, shift);
        // Only Hyper leaves depend on last: they keep R for a later merge.
        for last in [true, false] {
            sweep_leaves::<DynNodeHyper<H3>, StaticNodeHyper<N, H3>>(&d, &s, 0, max_t, len, last);
        }
    }
}

#[test]
fn test_static_leaf_size_sweep() {
    static_leaf_sweep_at::<4>();
    static_leaf_sweep_at::<5>();
    static_leaf_sweep_at::<8>();
    static_leaf_sweep_at::<16>();
}

// A single BBP term whose shift is past N limbs used to overflow its leaf, which folded
// 2^shift into Q. Each term here shrinks by more than N limbs, so the sum's top limbs are
// zero, and finalize skips them.
#[test]
fn test_static_bbp_shift_past_n() {
    fn check<const N: usize>(shift: u64, b: u64) {
        let ctx = Shift(shift);
        let zeros = (shift / 64) as usize;
        for cut in [leaves(u64::MAX, 1), C] {
            let (mut want, mut got) = (vec![0; N - 2], vec![0; N - 2]);
            bin_split_tree_at::<DynNodeBBP<Ln2Like>>(&ctx, 1, b, true, C)
                .finalize(&ctx, zeros, &mut want);
            let s = bin_split_tree_at::<StaticNodeBBP<N, Ln2Like>>(&ctx, 1, b, true, cut);
            s.finalize(&ctx, zeros, &mut got);
            assert!(
                want.iter().any(|&l| l != 0),
                "shift {shift}: zeros skip the whole sum"
            );
            let (lo, hi) = if got.iter().rev().le(want.iter().rev()) {
                (&got, &want)
            } else {
                (&want, &got)
            };
            let mut lo = lo.clone();
            add_prim(&mut lo, 1);
            assert!(got == want || &lo == hi, "N = {N}, shift {shift}, {cut:?}");
        }
    }
    check::<4>(64 * 4 + 10, 2);
    check::<4>(64 * 4 + 10, 6);
    check::<8>(64 * 9 + 33, 40);
    check::<16>(64 * 20, 300);
}

// Static parts keep their top 64 N bits once they drop any, so a node's P / Q stays
// within a few bits of rounding of 2^-64N relative to the exact ratio. Both sides divide
// exactly at N + 4 limbs, so only the node's own error shows.
trait StaticRatio: Node {
    fn ratio_of(&self, ctx: &Self::Ctx) -> (&[u64], &[u64], i64);
}
impl<const N: usize, S: WideBBPSeries> StaticRatio for StaticNodeBBP<N, S> {
    fn ratio_of(&self, ctx: &Shift) -> (&[u64], &[u64], i64) {
        self.ratio(ctx)
    }
}
impl<const N: usize, S: WideEngelSeries> StaticRatio for StaticNodeEngel<N, S> {
    fn ratio_of(&self, ctx: &Shift) -> (&[u64], &[u64], i64) {
        self.ratio(ctx)
    }
}
impl<const N: usize, S: WideHyperSeries> StaticRatio for StaticNodeHyper<N, S> {
    fn ratio_of(&self, ctx: &StaticHyperCtx<N>) -> (&[u64], &[u64], i64) {
        self.ratio(ctx)
    }
}

// Bits a static node loses below 64 N, the most observed being 10.
const STATIC_BITS_SLACK: i64 = 16;

fn check_bits<D, S>(dyn_ctx: &D::Ctx, static_ctx: &S::Ctx, a: u64, b: u64, n: usize)
where
    D: Node + Send,
    S: StaticRatio + Send,
    D::Ctx: Sync,
    S::Ctx: Sync,
{
    let bits = |x: &[u64]| {
        let x = &x[..x.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1)];
        x.last()
            .map_or(0, |&t| 64 * x.len() as i64 - t.leading_zeros() as i64)
    };
    let l = n + 4;
    let mut want = vec![0; l];
    bin_split_tree_at::<D>(dyn_ctx, a, b, true, C).finalize(dyn_ctx, 0, &mut want);
    for cut in [
        C,
        leaves(0, 2),
        SplitCutoffs::of::<S>(),
        leaves(u64::MAX, 1),
    ] {
        let node = bin_split_tree_at::<S>(static_ctx, a, b, true, cut);
        let (p, q, shift) = node.ratio_of(static_ctx);
        let mut got = vec![0; l];
        ratio_to_fraction_dyn(p, q, shift, &mut got);
        let (mut err, small) = if cmp_buf(&got, &want) == std::cmp::Ordering::Less {
            (want.clone(), &got)
        } else {
            (got.clone(), &want)
        };
        sub_buf(&mut err, small);
        if err.iter().any(|&l| l != 0) {
            let lost = 64 * n as i64 - (bits(&want) - bits(&err));
            assert!(
                lost <= STATIC_BITS_SLACK,
                "static [{a}, {b}) at {cut:?}, N = {n}: lost {lost} bits"
            );
        }
    }
}

fn static_bits_at<const N: usize>() {
    let ctx = Shift(4);
    type L3 = Signed<BbpLin, 3>;
    for (a, b) in [(1, 300), (1, 2500)] {
        check_bits::<DynNodeBBP<BbpLin>, StaticNodeBBP<N, BbpLin>>(&ctx, &ctx, a, b, N);
        check_bits::<DynNodeBBP<L3>, StaticNodeBBP<N, L3>>(&ctx, &ctx, a, b, N);
    }
    check_bits::<DynNodeBBP<Ln2Like>, StaticNodeBBP<N, Ln2Like>>(&ctx, &ctx, 900, 1400, N);
    check_bits::<DynNodeBBP<BbpQuad>, StaticNodeBBP<N, BbpQuad>>(&ctx, &ctx, 1, 1000, N);
    let ctx = Shift(1);
    check_bits::<DynNodeEngel<EngelFact>, StaticNodeEngel<N, EngelFact>>(&ctx, &ctx, 2, 2500, N);
    check_bits::<DynNodeEngel<EngelFact>, StaticNodeEngel<N, EngelFact>>(&ctx, &ctx, 900, 1400, N);
    type H3 = Signed<Hyp, 3>;
    for (x, shift) in [
        (vec![1u64], 8u64),
        (vec![12345], 20),
        (vec![0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112),
    ] {
        let d = DynHyperCtx::new(&x, shift);
        let s = StaticHyperCtx::<N>::new(&x, shift);
        check_bits::<DynNodeHyper<Hyp>, StaticNodeHyper<N, Hyp>>(&d, &s, 0, 2500, N);
        check_bits::<DynNodeHyper<H3>, StaticNodeHyper<N, H3>>(&d, &s, 0, 2500, N);
    }
}

#[test]
fn test_static_nodes_keep_bits() {
    static_bits_at::<4>();
    static_bits_at::<8>();
    static_bits_at::<16>();
    static_bits_at::<64>();
}

// ln(3/2) = sum_{n >= 1} (-1)^(n + 1) / (n 2^n).
struct Ln3Over2;
impl BBPSeries for Ln3Over2 {
    no_tail!(1);
    const SIGNED: bool = true;
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n
    }
    fn neg(n: u64) -> bool {
        n % 2 == 0
    }
}

// -ln(3/2), the same terms with every sign flipped.
struct NegLn3Over2;
impl BBPSeries for NegLn3Over2 {
    no_tail!(1);
    const SIGNED: bool = true;
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n
    }
    fn neg(n: u64) -> bool {
        n % 2 == 1
    }
}

// e^(-1/2) / 2 = sum_{n >= 0} (-1)^n / (n! 2^(n + 1)).
struct ExpHalf;
impl HyperSeries for ExpHalf {
    no_tail!(0);
    const SIGNED: bool = true;
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n.max(1)
    }
    fn r(_: u64) -> u64 {
        1
    }
    fn neg(n: u64) -> bool {
        n % 2 == 1
    }
}

// Top limbs of floor(S * 2^256), from Python's decimal module.
const LN3_2_TOP: [u64; 4] = [
    0x67cc8fb2fe612fca,
    0xda35d9bd01488606,
    0x7d20ffb34547d7c2,
    0xb38ad78ec59e3b60,
];
const EXP_HALF_TOP: [u64; 4] = [
    0x4da2cbf1be5827f9,
    0xeb3ad1aa9866ebb3,
    0xf1a3dfc56874055d,
    0xe72574ac3080a18c,
];

fn top4(out: &[u64]) -> Vec<u64> {
    out.iter().rev().take(4).copied().collect()
}

// The sum over [a, b) through a deep tree into out, returning its sign.
fn split_sum<N>(ctx: &N::Ctx, a: u64, b: u64, out: &mut [u64]) -> bool
where
    N: Node + Send,
    N::Ctx: Sync,
{
    bin_split_tree_at::<N>(ctx, a, b, true, C).finalize(ctx, 0, out)
}

#[test]
fn test_signed_series_values() {
    let mut out = vec![0u64; 8];
    let ctx = Shift(1);
    assert!(!split_sum::<DynNodeBBP<Ln3Over2>>(&ctx, 1, 600, &mut out));
    assert_eq!(top4(&out), LN3_2_TOP);
    assert!(!split_sum::<StaticNodeBBP<16, Ln3Over2>>(
        &ctx, 1, 600, &mut out
    ));
    assert_eq!(top4(&out), LN3_2_TOP);
    assert!(split_sum::<DynNodeBBP<NegLn3Over2>>(&ctx, 1, 600, &mut out));
    assert_eq!(top4(&out), LN3_2_TOP);
    assert!(split_sum::<StaticNodeBBP<16, NegLn3Over2>>(
        &ctx, 1, 600, &mut out
    ));
    assert_eq!(top4(&out), LN3_2_TOP);

    let ctx = DynHyperCtx::new(&[1], 1);
    assert!(!split_sum::<DynNodeHyper<ExpHalf>>(&ctx, 0, 200, &mut out));
    assert_eq!(top4(&out), EXP_HALF_TOP);
    // With x = 2^64 and 65 bits of shift per term, each term gains x / 2^65 = 1/2,
    // just as with x = 1 and one bit, so S is e^(-1/2) / 2 again.
    let ctx = DynHyperCtx::new(&[0, 1], 65);
    assert!(!split_sum::<DynNodeHyper<ExpHalf>>(&ctx, 0, 200, &mut out));
    assert_eq!(top4(&out), EXP_HALF_TOP);
    let ctx = StaticHyperCtx::<16>::new(&[0, 1], 65);
    assert!(!split_sum::<StaticNodeHyper<16, ExpHalf>>(
        &ctx, 0, 200, &mut out
    ));
    assert_eq!(top4(&out), EXP_HALF_TOP);
}

// Node::limbs only shapes the tree, but an estimate far from the real size
// would silently move every cutoff.
fn check_estimate(what: &str, est: u64, parts: &[usize]) {
    let real = *parts.iter().max().unwrap() as u64;
    assert!(
        est <= 2 * real && real <= 2 * est,
        "{what}: estimated {est} limbs, built {real}"
    );
}

#[test]
fn test_leaf_limb_estimates() {
    for (shift, a, b) in [(4, 1, 2000), (4, 5000, 6000), (70, 5, 500)] {
        let ctx = Shift(shift);
        let n = DynNodeBBP::<Ln2Like>::leaf(&ctx, a, b, true);
        let est = DynNodeBBP::<Ln2Like>::limbs(&ctx, a, b);
        check_estimate(
            &format!("BBP shift {shift} [{a}, {b})"),
            est,
            &[n.p.len(), n.q.len()],
        );
    }
    let ctx = Shift(4);
    let n = DynNodeBBP::<BbpQuad>::leaf(&ctx, 1, 1000, true);
    let est = DynNodeBBP::<BbpQuad>::limbs(&ctx, 1, 1000);
    check_estimate("BBP quadratic q", est, &[n.p.len(), n.q.len()]);

    for (shift, a, b) in [(0, 2, 2000), (1, 1000, 3000), (70, 2, 500)] {
        let ctx = Shift(shift);
        let n = DynNodeEngel::<EngelFact>::leaf(&ctx, a, b, true);
        let est = DynNodeEngel::<EngelFact>::limbs(&ctx, a, b);
        check_estimate(
            &format!("Engel shift {shift} [{a}, {b})"),
            est,
            &[n.p.len(), n.q.len()],
        );
    }

    let x8: Vec<u64> = (1..=8u64)
        .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
        .collect();
    let xs: [(&[u64], u64, u64); 4] = [
        (&[1], 8, 2000),
        (&[12345], 20, 2000),
        (&[0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112, 500),
        (&x8, 520, 100),
    ];
    for (x, shift, b) in xs {
        let ctx = DynHyperCtx::new(x, shift);
        let n = DynNodeHyper::<Hyp>::leaf(&ctx, 0, b, false);
        let est = DynNodeHyper::<Hyp>::limbs(&ctx, 0, b);
        let r = n.r.as_ref().map_or(0, |r| r.len());
        let what = format!("Hyper {}-limb x shift {shift} [0, {b})", x.len());
        check_estimate(&what, est, &[n.p.len(), n.q.len(), r]);
    }

    let ctx = DynHyperCtx::new(&[1], 15);
    let n = DynNodeHyper::<Chud>::leaf(&ctx, 1, 400, false);
    let est = DynNodeHyper::<Chud>::limbs(&ctx, 1, 400);
    let r = n.r.as_ref().map_or(0, |r| r.len());
    check_estimate("wide Chudnovsky [1, 400)", est, &[n.p.len(), n.q.len(), r]);
}

fn prod(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut v = vec![0; a.len() + b.len()];
    mul_dyn(a, b, &mut v);
    trim_lz(&mut v);
    v
}

fn shl(x: &[u64], k: u64) -> Vec<u64> {
    let (w, v) = ((k / 64) as usize, (k % 64) as u32);
    let mut out = vec![0; w + x.len() + 1];
    for (i, &l) in x.iter().enumerate() {
        out[w + i] |= l << v;
        if v != 0 {
            out[w + i + 1] |= l >> (64 - v);
        }
    }
    trim_lz(&mut out);
    out
}

// A dyn node's P, Q, term count and sign.
trait DynParts: Node {
    fn parts(&self) -> (&[u64], &[u64], u64, bool);
}
impl<S: WideBBPSeries> DynParts for DynNodeBBP<S> {
    fn parts(&self) -> (&[u64], &[u64], u64, bool) {
        (&self.p, &self.q, self.b - self.a, self.neg)
    }
}
impl<S: WideEngelSeries> DynParts for DynNodeEngel<S> {
    fn parts(&self) -> (&[u64], &[u64], u64, bool) {
        (&self.p, &self.q, self.b - self.a, self.neg)
    }
}
impl<S: WideHyperSeries> DynParts for DynNodeHyper<S> {
    fn parts(&self) -> (&[u64], &[u64], u64, bool) {
        (&self.p, &self.q, self.b - self.a, self.neg)
    }
}

// Whether two dyn nodes' sums S = P / (Q 2^(shift t)) are equal, exactly, with no
// division: P1 Q2 2^(s2 t2) = P2 Q1 2^(s1 t1), and their signs agree.
fn same_sum<A: DynParts, B: DynParts>(x: &A, x_shift: u64, y: &B, y_shift: u64) -> bool {
    let ((p1, q1, t1, n1), (p2, q2, t2, n2)) = (x.parts(), y.parts());
    let (a, b) = (x_shift * t1, y_shift * t2);
    let m = a.min(b);
    let equal = shl(&prod(p1, q2), b - m) == shl(&prod(p2, q1), a - m);
    equal && (p1.is_empty() || n1 == n2)
}

// Wide twins sum the same S as a narrow series, with terms from M on scaled by a 70-bit
// K in p and q (and r), which leaves each term as it was. Leaves below M run narrow,
// leaves past it wide, and leaves across it wide.
const K: u128 = (1 << 69) + 0x9e37;
fn k_at<const M: u64>(n: u128) -> u128 {
    if n < M as u128 {
        1
    } else {
        K
    }
}

struct Twin<S, const M: u64>(PhantomData<S>);
impl<S: BBPSeries, const M: u64> WideBBPSeries for Twin<S, M> {
    no_tail!(S::START);
    const SIGNED: bool = S::SIGNED;
    fn p(n: u128) -> u128 {
        S::p(n as u64) as u128 * k_at::<M>(n)
    }
    fn q(n: u128) -> u128 {
        S::q(n as u64) as u128 * k_at::<M>(n)
    }
    fn neg(n: u128) -> bool {
        S::neg(n as u64)
    }
}
impl<S: HyperSeries, const M: u64> WideHyperSeries for Twin<S, M> {
    no_tail!(S::START);
    const SIGNED: bool = S::SIGNED;
    fn p(n: u128) -> u128 {
        S::p(n as u64) as u128 * k_at::<M>(n)
    }
    fn q(n: u128) -> u128 {
        S::q(n as u64) as u128 * k_at::<M>(n)
    }
    fn r(n: u128) -> u128 {
        S::r(n as u64) as u128 * k_at::<M>(n)
    }
    fn neg(n: u128) -> bool {
        S::neg(n as u64)
    }
}

// An Engel series' q(n) 2^58 at shift k sums what q(n) does at shift k + 58. With
// q(n) = n it goes wide from n = 64.
struct Shifted58<S>(PhantomData<S>);
impl<S: EngelSeries> WideEngelSeries for Shifted58<S> {
    no_tail!(S::START);
    const SIGNED: bool = S::SIGNED;
    fn p(n: u128) -> u128 {
        S::p(n as u64) as u128
    }
    fn q(n: u128) -> u128 {
        (S::q(n as u64) as u128) << 58
    }
    fn neg(n: u128) -> bool {
        S::neg(n as u64)
    }
}

// A wide twin's sum equals its narrow series' exactly at every cutoff, whichever of its
// leaves run narrow or wide.
fn check_twin<N, W>(
    n_ctx: &N::Ctx,
    n_shift: u64,
    w_ctx: &W::Ctx,
    w_shift: u64,
    a: u64,
    b: u64,
    last: bool,
) where
    N: DynParts + Send,
    W: DynParts + Send,
    N::Ctx: Sync,
    W::Ctx: Sync,
{
    let narrow = bin_split_tree_at::<N>(n_ctx, a, b, last, C);
    for cut in [
        C,
        leaves(0, 2),
        SplitCutoffs::of::<W>(),
        leaves(u64::MAX, 1),
    ] {
        let wide = bin_split_tree_at::<W>(w_ctx, a, b, last, cut);
        assert!(
            same_sum(&wide, w_shift, &narrow, n_shift),
            "wide twin {} [{a}, {b}) last={last} at {cut:?}",
            std::any::type_name::<W>()
        );
    }
}

#[test]
fn test_wide_twins_match_narrow() {
    type L3 = Signed<BbpLin, 3>;
    let ctx = Shift(4);
    for b in [2, 300, 2500] {
        check_twin::<DynNodeBBP<BbpLin>, DynNodeBBP<Twin<BbpLin, 0>>>(&ctx, 4, &ctx, 4, 1, b, true);
        check_twin::<DynNodeBBP<BbpLin>, DynNodeBBP<Twin<BbpLin, 150>>>(
            &ctx, 4, &ctx, 4, 1, b, true,
        );
        check_twin::<DynNodeBBP<L3>, DynNodeBBP<Twin<L3, 150>>>(&ctx, 4, &ctx, 4, 1, b, true);
    }
    check_twin::<DynNodeBBP<BbpQuad>, DynNodeBBP<Twin<BbpQuad, 400>>>(
        &ctx, 4, &ctx, 4, 1, 1000, true,
    );

    // From a = 64 every term is wide.
    type E3 = Signed<EngelFact, 3>;
    for (k, a, b) in [(1, 2, 300), (1, 2, 2500), (1, 64, 600), (70, 2, 500)] {
        let (nc, wc) = (Shift(k + 58), Shift(k));
        type W<S> = DynNodeEngel<Shifted58<S>>;
        check_twin::<DynNodeEngel<EngelFact>, W<EngelFact>>(&nc, k + 58, &wc, k, a, b, true);
        check_twin::<DynNodeEngel<E3>, W<E3>>(&nc, k + 58, &wc, k, a, b, true);
    }

    type H3 = Signed<Hyp, 3>;
    for (x, shift) in [
        (vec![1u64], 8u64),
        (vec![12345], 20),
        (vec![0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112),
    ] {
        let d = DynHyperCtx::new(&x, shift);
        for last in [true, false] {
            for b in [50, 2500] {
                type T<S, const M: u64> = DynNodeHyper<Twin<S, M>>;
                check_twin::<DynNodeHyper<Hyp>, T<Hyp, 0>>(&d, shift, &d, shift, 0, b, last);
                check_twin::<DynNodeHyper<Hyp>, T<Hyp, 100>>(&d, shift, &d, shift, 0, b, last);
                check_twin::<DynNodeHyper<H3>, T<H3, 100>>(&d, shift, &d, shift, 0, b, last);
            }
        }
    }
}

// Static wide twins match their narrow series' dyn sum within 1 ulp up to finalize's
// N - 2 bound, and keep all but a few bits of 64N.
fn static_wide_at<const N: usize>() {
    let len = N - 2;
    type L3 = Signed<BbpLin, 3>;
    let ctx = Shift(4);
    check_static_cutoffs::<DynNodeBBP<BbpLin>, StaticNodeBBP<N, Twin<BbpLin, 150>>>(
        &ctx, &ctx, 1, 2500, len,
    );
    check_static_cutoffs::<DynNodeBBP<L3>, StaticNodeBBP<N, Twin<L3, 150>>>(
        &ctx, &ctx, 1, 2500, len,
    );
    check_bits::<DynNodeBBP<BbpLin>, StaticNodeBBP<N, Twin<BbpLin, 150>>>(&ctx, &ctx, 1, 2500, N);

    type E3 = Signed<EngelFact, 3>;
    let (nc, wc) = (Shift(59), Shift(1));
    type W<const N: usize, S> = StaticNodeEngel<N, Shifted58<S>>;
    for a in [2, 64] {
        check_static_cutoffs::<DynNodeEngel<EngelFact>, W<N, EngelFact>>(&nc, &wc, a, 2500, len);
        check_static_cutoffs::<DynNodeEngel<E3>, W<N, E3>>(&nc, &wc, a, 2500, len);
        check_bits::<DynNodeEngel<EngelFact>, W<N, EngelFact>>(&nc, &wc, a, 2500, N);
    }

    type H3 = Signed<Hyp, 3>;
    for (x, shift) in [
        (vec![1u64], 8u64),
        (vec![12345], 20),
        (vec![0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff], 112),
    ] {
        let d = DynHyperCtx::new(&x, shift);
        let s = StaticHyperCtx::<N>::new(&x, shift);
        type T<const N: usize, S> = StaticNodeHyper<N, Twin<S, 100>>;
        check_static_cutoffs::<DynNodeHyper<Hyp>, T<N, Hyp>>(&d, &s, 0, 2500, len);
        check_static_cutoffs::<DynNodeHyper<H3>, T<N, H3>>(&d, &s, 0, 2500, len);
        check_bits::<DynNodeHyper<Hyp>, T<N, Hyp>>(&d, &s, 0, 2500, N);
    }
}

#[test]
fn test_static_wide_twins() {
    static_wide_at::<4>();
    static_wide_at::<8>();
    static_wide_at::<16>();
    static_wide_at::<64>();
}

// Chudnovsky's series for 1/π from n = 1, with 640320³ / 24 = 2^15 10005³ / 3: term n is
// (-1)^n (13591409 + 545140134 n) prod_{j <= n} (6j - 5)(2j - 1)(6j - 1) / (j³ 640320³ / 24).
// Its p passes 2^64 at about n = 146 and its q at n = 381, so leaves go from narrow to
// wide.
struct Chud;
impl WideHyperSeries for Chud {
    no_tail!(1);
    const SIGNED: bool = true;
    fn p(n: u128) -> u128 {
        Self::r(n) * (13591409 + 545140134 * n)
    }
    fn q(n: u128) -> u128 {
        n.pow(3) * 333_833_583_375
    }
    fn r(n: u128) -> u128 {
        (6 * n - 5) * (2 * n - 1) * (6 * n - 1)
    }
    fn neg(n: u128) -> bool {
        n % 2 == 1
    }
}

// Chud's sum over [1, b) as (P, Q, sign) with S = P / (Q 2^(15 (b - 1))), term by term with
// plain bignum products: P_n = P_(n-1) q(n) 2^15 ± a(n) R_n, R_n = R_(n-1) r(n) and
// Q_n = Q_(n-1) q(n). None of it runs through a leaf kernel.
fn chud_naive(b: u64) -> (Vec<u64>, Vec<u64>, bool) {
    let mul = |x: &[u64], m: u128| {
        let mut v = vec![0; x.len() + 2];
        mul_dyn(x, &[m as u64, (m >> 64) as u64], &mut v);
        trim_lz(&mut v);
        v
    };
    let add = |x: &[u64], y: &[u64]| {
        let (long, short) = if x.len() >= y.len() { (x, y) } else { (y, x) };
        let mut v = long.to_vec();
        v.push(0);
        add_buf(&mut v, short);
        trim_lz(&mut v);
        v
    };
    let (mut p, mut neg, mut q, mut r) = (vec![], false, vec![1u64], vec![1u64]);
    for n in 1..b as u128 {
        p = mul(&p, Chud::q(n) << 15);
        q = mul(&q, Chud::q(n));
        r = mul(&r, Chud::r(n));
        let t = mul(&r, 13591409 + 545140134 * n);
        (p, neg) = if p.is_empty() || neg == Chud::neg(n) {
            (add(&p, &t), Chud::neg(n))
        } else if neg {
            signed_diff(&t, &p)
        } else {
            signed_diff(&p, &t)
        };
    }
    (p, q, neg)
}

#[test]
fn test_chudnovsky_wide() {
    let d = DynHyperCtx::new(&[1], 15);
    let (p, q, neg) = chud_naive(500);
    for last in [true, false] {
        let leaf = DynNodeHyper::<Chud>::leaf(&d, 1, 500, last);
        let (lp, lq, _, ln) = leaf.parts();
        assert!(
            prod(lp, &q) == prod(&p, lq) && ln == neg,
            "Chudnovsky [1, 500) single leaf against the naive sum"
        );
        for cut in [C, leaves(0, 2), SplitCutoffs::of::<DynNodeHyper<Chud>>()] {
            let tree = bin_split_tree_at::<DynNodeHyper<Chud>>(&d, 1, 500, last, cut);
            assert!(
                same_sum(&tree, 15, &leaf, 15),
                "Chudnovsky [1, 500) last={last} at {cut:?}"
            );
        }
    }
    let s16 = StaticHyperCtx::<16>::new(&[1], 15);
    check_static_cutoffs::<DynNodeHyper<Chud>, StaticNodeHyper<16, Chud>>(&d, &s16, 1, 500, 14);
    check_bits::<DynNodeHyper<Chud>, StaticNodeHyper<16, Chud>>(&d, &s16, 1, 500, 16);
    let s64 = StaticHyperCtx::<64>::new(&[1], 15);
    check_static_cutoffs::<DynNodeHyper<Chud>, StaticNodeHyper<64, Chud>>(&d, &s64, 1, 500, 62);
    check_bits::<DynNodeHyper<Chud>, StaticNodeHyper<64, Chud>>(&d, &s64, 1, 500, 64);
    let s400 = StaticHyperCtx::<400>::new(&[1], 15);
    check_static_cutoffs::<DynNodeHyper<Chud>, StaticNodeHyper<400, Chud>>(&d, &s400, 1, 500, 398);
}

// The constants' term counts come from their series' tail bounds, a limb past the output,
// within a few terms of the closed forms for each series' convergence rate.
#[test]
fn test_const_term_counts() {
    for len in 1..=4096 {
        let bits = 64.0 * (len as f64 + 1.0);
        let [n1, n2, n3] = ln2_ends(len);
        let est = [
            (bits / 676.0f64.log2()).ceil() as u64,
            (bits / (4801.0f64 * 4801.0).log2()).ceil() as u64,
            (bits / (8749.0f64 * 8749.0).log2()).ceil() as u64,
        ];
        for (k, (&got, &want)) in [n1, n2, n3].iter().zip(&est).enumerate() {
            assert!(
                got.abs_diff(want) <= 8,
                "ln2 series {k} at {len} limbs: end {got}, expected ~{want}"
            );
        }
        let old = 6 + 6400 * len as u64 / 4711;
        let new = pi_end(len);
        assert!(
            new.abs_diff(old) <= 8,
            "pi at {len} limbs: end {new}, was {old}"
        );
    }
}

// Below the tables, the series paths (dynamic, extending one cache as it grows, and static)
// give exactly the tables' limbs.
#[test]
fn test_const_series_match_tables() {
    let (mut ln2_nodes, mut pi_node) = (Ln2Nodes::default(), None);
    for l in [
        1,
        2,
        3,
        5,
        17,
        64,
        100,
        257,
        500,
        1000,
        LN2_LIMBS.min(PI_LIMBS) - 1,
    ] {
        let mut want = vec![0; l];
        ln2_dyn(&mut want);
        let mut buf = Vec::new();
        ln2_build(&mut ln2_nodes, &mut buf, l + 1);
        assert_eq!(&buf[1..], &want[..], "ln2 dyn series at {l} limbs");
        let mut fresh = Vec::new();
        ln2_build(&mut Ln2Nodes::default(), &mut fresh, l + 1);
        assert_eq!(&fresh[1..], &want[..], "ln2 fresh series at {l} limbs");
        let mut out = vec![0; l];
        ln2_static_sum::<1030>(&mut out, 1).unwrap();
        assert_eq!(out, want, "ln2 static series at {l} limbs");

        pi_dyn(&mut want);
        let mut buf = Vec::new();
        pi_build(&mut pi_node, &mut buf, l + 1);
        assert_eq!(&buf[1..], &want[..], "pi dyn series at {l} limbs");
    }
}

// The bin_split section's random-knob check (test_tuning.rs): trees under the live cutoffs
// (leaves, parallel splits and merges on the global pool). Dynamic nodes are exact fractions, so
// any tree equals one leaf bit for bit; static trees finalize within one unit of the dynamic one.
#[cfg(feature = "tune")]
pub(super) fn random_knob_check(rng: &mut rand::rngs::StdRng) {
    use rand::Rng;
    let (b, b2, b3) = (
        rng.gen_range(2..2500),
        rng.gen_range(3..2500),
        rng.gen_range(2..1500),
    );
    let ctx = Shift(4);
    let want = DynNodeBBP::<BbpLin>::leaf(&ctx, 1, b, true);
    let got = bin_split::<DynNodeBBP<BbpLin>>(&ctx, 1, b);
    assert!(got.p == want.p && got.q == want.q, "BBP [1, {b}) differs");
    let ctx1 = Shift(1);
    let want = DynNodeEngel::<EngelFact>::leaf(&ctx1, 2, b2, true);
    let got = bin_split::<DynNodeEngel<EngelFact>>(&ctx1, 2, b2);
    assert!(
        got.p == want.p && got.q == want.q,
        "Engel [2, {b2}) differs"
    );
    let x = [0x9e37_79b9_7f4a_7c15, 0xff_ffff_ffff];
    let hctx = DynHyperCtx::new(&x, 112);
    for last in [true, false] {
        let want = DynNodeHyper::<Hyp>::leaf(&hctx, 0, b3, last);
        let got = bin_split_tree::<DynNodeHyper<Hyp>>(&hctx, 0, b3, last);
        assert!(
            got.p == want.p && got.q == want.q && got.r == want.r,
            "Hyper [0, {b3}) differs"
        );
    }
    check_static_at::<DynNodeBBP<BbpLin>, StaticNodeBBP<16, BbpLin>>(
        &ctx,
        &ctx,
        1,
        b,
        13,
        true,
        SplitCutoffs::of::<StaticNodeBBP<16, BbpLin>>(),
    );
    check_static_at::<DynNodeEngel<EngelFact>, StaticNodeEngel<64, EngelFact>>(
        &ctx1,
        &ctx1,
        2,
        b2,
        40,
        true,
        SplitCutoffs::of::<StaticNodeEngel<64, EngelFact>>(),
    );
    let s64 = StaticHyperCtx::<64>::new(&x, 112);
    check_static_at::<DynNodeHyper<Hyp>, StaticNodeHyper<64, Hyp>>(
        &hctx,
        &s64,
        0,
        b3,
        40,
        true,
        SplitCutoffs::of::<StaticNodeHyper<64, Hyp>>(),
    );
}

// The consts section's random-knob check (test_tuning.rs): ln 2 and pi built from scratch and by
// extending a cached node under the live parallel gates, dyn and static, against the 1024-limb
// tables (which ln2_dyn and pi_dyn copy below them).
#[cfg(feature = "tune")]
pub(super) fn consts_random_knob_check(rng: &mut rand::rngs::StdRng) {
    use rand::Rng;
    let top = LN2_LIMBS.min(PI_LIMBS) - 1;
    let (l1, l2) = (rng.gen_range(1..=top / 2), rng.gen_range(top / 2..=top));
    let mut want = vec![0; l2];
    ln2_dyn(&mut want);
    let mut nodes = Ln2Nodes::default();
    let mut buf = Vec::new();
    ln2_build(&mut nodes, &mut buf, l1 + 1);
    assert_eq!(&buf[1..], &want[l2 - l1..], "ln2 series at {l1} limbs");
    buf.clear(); // ln2_build adds its shares into buf
    ln2_build(&mut nodes, &mut buf, l2 + 1);
    assert_eq!(
        &buf[1..],
        &want[..],
        "ln2 series extended from {l1} to {l2} limbs"
    );
    let mut out = vec![0; l2];
    ln2_static_sum::<1030>(&mut out, 1).unwrap();
    assert_eq!(out, want, "ln2 static series at {l2} limbs");
    pi_dyn(&mut want);
    let mut node = None;
    buf.clear();
    pi_build(&mut node, &mut buf, l1 + 1);
    assert_eq!(&buf[1..], &want[l2 - l1..], "pi series at {l1} limbs");
    buf.clear();
    pi_build(&mut node, &mut buf, l2 + 1);
    assert_eq!(
        &buf[1..],
        &want[..],
        "pi series extended from {l1} to {l2} limbs"
    );
    pi_static_sum::<1030>(&mut out).unwrap();
    assert_eq!(out, want, "pi static series at {l2} limbs");
}

// ─── BUG-SERIES-01..05 regression tests ─────────────────────────────────────

// BUG-SERIES-01: Signed Engel series whose right child cancels to `p_len == 0` with a large `r.ep`,
// then merges with a left child at small `ep`.
struct EngelCancelBigEp;
impl WideEngelSeries for EngelCancelBigEp {
    no_tail!(0);
    const SIGNED: bool = true;
    fn p(n: u128) -> u128 {
        match n {
            0 => 0,
            1 => 1,
            2 => 1u128 << 64,
            9 => 7,
            _ => 0,
        }
    }
    fn q(_: u128) -> u128 {
        1
    }
    fn neg(n: u128) -> bool {
        n == 2
    }
}

fn assert_within_one_ulp(got: &[u64], want: &[u64], what: &str) {
    let (lo, hi) = if got.iter().rev().le(want.iter().rev()) {
        (got, want)
    } else {
        (want, got)
    };
    let mut lo1 = lo.to_vec();
    add_prim(&mut lo1, 1);
    assert!(
        lo == hi || lo1 == hi,
        "{what}: off by more than 1 ulp\n got {got:x?}\nwant {want:x?}"
    );
}

#[test]
fn test_bug_series_01_static_engel_merge_zero_r_large_ep() {
    let ctx = Shift(64);
    // Right child [1, 9): term 1 is +2^-64, term 2 is -(2^64)*2^-128 = -2^-64, terms 3..9 are 0.
    // Merging [1, 2) and [2, 9) cancels exactly to p_len == 0 while retaining r.ep > 192.
    let l = StaticNodeEngel::<3, EngelCancelBigEp>::leaf(&ctx, 0, 1, false);
    let r1 = StaticNodeEngel::<3, EngelCancelBigEp>::leaf(&ctx, 1, 2, false);
    let r2 = StaticNodeEngel::<3, EngelCancelBigEp>::leaf(&ctx, 2, 9, false);
    let r = StaticNodeEngel::<3, EngelCancelBigEp>::merge(&ctx, r1, r2);
    let m09 = StaticNodeEngel::<3, EngelCancelBigEp>::merge(&ctx, l, r);
    assert!(m09.ratio(&ctx).0.is_empty());
    let mut out = [u64::MAX; 1];
    let neg = m09.finalize(&ctx, 0, &mut out);
    assert!(!neg);
    assert_eq!(out, [0]);

    // Merge with nonzero term 9 (= 7 * 2^(-10*64)) and check exact node ratio and finalized output.
    let tail = StaticNodeEngel::<3, EngelCancelBigEp>::leaf(&ctx, 9, 10, true);
    let full = StaticNodeEngel::<3, EngelCancelBigEp>::merge(&ctx, m09, tail);
    assert_eq!(full.ratio(&ctx), (&[7u64][..], &[1u64][..], 640));
    let mut got = [0u64; 1];
    let got_neg = full.finalize(&ctx, 9, &mut got);
    let dyn_full =
        bin_split_tree_at::<DynNodeEngel<EngelCancelBigEp>>(&ctx, 0, 10, true, leaves(0, 1));
    let mut want = [0u64; 1];
    let want_neg = dyn_full.finalize(&ctx, 9, &mut want);
    assert_eq!(got_neg, want_neg);
    assert_eq!(want, [7]);
    assert_within_one_ulp(&got, &want, "BUG-SERIES-01 manual merge");

    // Also run the full tree through bin_split_tree_at with single-term leaves.
    let tree =
        bin_split_tree_at::<StaticNodeEngel<3, EngelCancelBigEp>>(&ctx, 0, 10, true, leaves(0, 1));
    assert_eq!(tree.ratio(&ctx), (&[7u64][..], &[1u64][..], 640));
    let mut tree_out = [0u64; 1];
    let tree_neg = tree.finalize(&ctx, 9, &mut tree_out);
    assert!(!tree_neg);
    assert_within_one_ulp(&tree_out, &want, "BUG-SERIES-01 tree");
}

// BUG-SERIES-02: `ratio_to_fraction_dyn` and `ratio_to_fraction_static` truncation wrap when
// S is within B^-(len+1) of 1 and discarded low limbs of q are nonzero.
#[test]
fn test_bug_series_02_ratio_to_fraction_truncation_wrap() {
    // Exact counterexample: len = 1, shift = 0, q = [u64::MAX, 0, 0, 1], p = [u64::MAX - 1, 0, 0, 1].
    let q = [u64::MAX, 0, 0, 1];
    let p = [u64::MAX - 1, 0, 0, 1];
    let mut out = [0u64; 1];
    ratio_to_fraction_dyn(&p, &q, 0, &mut out);
    assert_eq!(out, [u64::MAX]);
    assert_eq!(out, exact_fraction(&p, &q, 0, 1)[..]);

    // Multi-limb len = 2, 4, 8 with nonzero discarded low q limb.
    for len in [2usize, 4, 8] {
        let keep = len + 2;
        let mut q = vec![0u64; keep + 1];
        q[0] = u64::MAX;
        q[keep] = 1;
        let mut p = q.clone();
        p[0] -= 1;
        let mut out = vec![0u64; len];
        ratio_to_fraction_dyn(&p, &q, 0, &mut out);
        assert_eq!(out, vec![u64::MAX; len], "dyn len={len}");
        assert_eq!(out, exact_fraction(&p, &q, 0, len));
    }

    // All-ones q_trunc carry-into-keep case.
    for len in [1usize, 2, 4, 8] {
        let keep = len + 2;
        let mut q = vec![u64::MAX; keep + 1];
        q[0] = 1;
        let mut p = vec![u64::MAX; keep + 1];
        p[0] = 0;
        let mut out = vec![0u64; len];
        ratio_to_fraction_dyn(&p, &q, 0, &mut out);
        assert_eq!(out, vec![u64::MAX; len], "dyn all-ones carry len={len}");
        assert_eq!(out, exact_fraction(&p, &q, 0, len));
    }

    // shift > 0 cases: P = Q * 2^shift - 1 < Q * 2^shift.
    for len in [1usize, 2, 4] {
        let keep = len + 2;
        let mut q = vec![0u64; keep + 1];
        q[0] = 1;
        q[keep] = 1;
        for shift in [1i64, 7, 63, 64, 65] {
            let mut p = shl(&q, shift as u64);
            // Subtract 1 from p.
            let mut borrow = true;
            for l in &mut p {
                if borrow {
                    let (v, b) = l.overflowing_sub(1);
                    *l = v;
                    borrow = b;
                }
            }
            trim_lz(&mut p);
            let mut out = vec![0u64; len];
            ratio_to_fraction_dyn(&p, &q, shift, &mut out);
            assert_eq!(out, vec![u64::MAX; len], "dyn shift={shift} len={len}");
            assert_eq!(out, exact_fraction(&p, &q, shift, len));
        }
    }

    // S = 1 - B^-(len + 1) control (both with kq == 0 and with kq > 0 zero/nonzero low limbs).
    for len in [1usize, 2, 4] {
        let mut q0 = vec![0u64; len + 2];
        q0[len + 1] = 1;
        let p0 = vec![u64::MAX; len + 1];
        let mut out = vec![0u64; len];
        ratio_to_fraction_dyn(&p0, &q0, 0, &mut out);
        assert_eq!(
            out,
            exact_fraction(&p0, &q0, 0, len),
            "control kq=0 len={len}"
        );

        // Same ratio scaled by B^2 (kq > 0, discarded q limbs all zero).
        let mut q1 = vec![0u64; len + 4];
        q1[len + 3] = 1;
        let mut p1 = vec![0u64; len + 3];
        p1[2..].fill(u64::MAX);
        ratio_to_fraction_dyn(&p1, &q1, 0, &mut out);
        assert_eq!(
            out,
            exact_fraction(&p1, &q1, 0, len),
            "control kq>0 zero low len={len}"
        );

        // Slightly below: add 1 to lowest discarded limb of q.
        q1[0] = 1;
        ratio_to_fraction_dyn(&p1, &q1, 0, &mut out);
        assert_eq!(
            out,
            exact_fraction(&p1, &q1, 0, len),
            "control kq>0 nonzero low len={len}"
        );
    }

    // Analogous static truncation-wrap cases in `ratio_to_fraction_static`.
    let q_s1 = [1u64, 0, 0, 0, 2];
    let p_s1 = [0u64, 0, 0, 0, 2];
    let mut out_s = [0u64; 1];
    ratio_to_fraction_static::<8>(&p_s1, &q_s1, 0, &mut out_s);
    assert_eq!(out_s, [u64::MAX]);

    let q_s2 = [u64::MAX, 1, 0, 0, 1];
    let p_s2 = [u64::MAX - 1, 1, 0, 0, 1];
    ratio_to_fraction_static::<8>(&p_s2, &q_s2, 0, &mut out_s);
    assert_eq!(out_s, [u64::MAX]);

    // All-ones q_trunc carry in static finalize.
    let q_s3 = [1u64, u64::MAX, u64::MAX, u64::MAX, u64::MAX];
    let p_s3 = [0u64, u64::MAX, u64::MAX, u64::MAX, u64::MAX];
    ratio_to_fraction_static::<8>(&p_s3, &q_s3, 0, &mut out_s);
    assert_eq!(out_s, [u64::MAX]);

    // shift > 0 in static finalize.
    let q_s4 = [1u64, 0, 0, 0, 1 << 63];
    let p_s4 = [0u64, 0, 0, 0, 0, 1];
    ratio_to_fraction_static::<8>(&p_s4, &q_s4, 1, &mut out_s);
    assert_eq!(out_s, [u64::MAX]);

    // Negative effective shift (e < 0 path) in ratio_to_fraction_dyn, both exact and truncated-to-zero.
    let mut out_neg = [u64::MAX; 2];
    ratio_to_fraction_dyn(&[0x1234_5678, 0x9abc_def0, 1], &[1], 200, &mut out_neg);
    assert_eq!(
        out_neg[..],
        exact_fraction(&[0x1234_5678, 0x9abc_def0, 1], &[1], 200, 2)[..]
    );
    ratio_to_fraction_dyn(&[1, 1], &[1], 500, &mut out_neg);
    assert_eq!(out_neg, [0, 0]);

    // Large static finalize (exercising NR reciprocal path when len + 2 >= static_rcp_knuth_nr).
    #[cfg(not(miri))]
    {
        const BIG_N: usize = 128;
        let len = 64usize;
        let keep = len + 3;
        // Case A: power-of-two kept prefix with nonzero discarded low limb.
        let mut q = vec![0u64; keep + 2];
        q[0] = 1;
        q[keep + 1] = 2;
        let mut p = q.clone();
        p[0] = 0;
        let mut out = vec![0u64; len];
        ratio_to_fraction_static::<BIG_N>(&p, &q, 0, &mut out);
        assert_within_one_ulp(&out, &vec![u64::MAX; len], "static NR wrap guard pow2");

        // Case B: non-power-of-two kept prefix with max discarded low limb.
        let mut q2 = vec![0u64; keep + 2];
        q2[0] = u64::MAX;
        q2[2] = 1;
        q2[keep + 1] = 1;
        let mut p2 = q2.clone();
        p2[0] -= 1;
        ratio_to_fraction_static::<BIG_N>(&p2, &q2, 0, &mut out);
        assert_within_one_ulp(&out, &vec![u64::MAX; len], "static NR wrap guard general");

        // Case C: all-ones kept prefix carry into keep + 1.
        let mut q3 = vec![u64::MAX; keep + 1];
        q3[0] = 1;
        let mut p3 = vec![u64::MAX; keep + 1];
        p3[0] = 0;
        ratio_to_fraction_static::<BIG_N>(&p3, &q3, 0, &mut out);
        assert_within_one_ulp(&out, &vec![u64::MAX; len], "static NR wrap guard all-ones");
    }
}

// BUG-SERIES-03: Hyper zero-r leaf panic in hi_mul_shifted and p-scaling correctness.
struct HyperZeroRAt<const ZERO_AT: u64, const SIGNED: bool>;
impl<const ZERO_AT: u64, const SIGNED: bool> HyperSeries for HyperZeroRAt<ZERO_AT, SIGNED> {
    no_tail!(0);
    const SIGNED: bool = SIGNED;
    fn p(n: u64) -> u64 {
        3 * n + 5
    }
    fn q(n: u64) -> u64 {
        2 * n + 3
    }
    fn r(n: u64) -> u64 {
        if n == ZERO_AT {
            0
        } else {
            n + 2
        }
    }
    fn neg(n: u64) -> bool {
        SIGNED && n % 2 == 1
    }
}

struct WideHyperZeroRAt<const ZERO_AT: u64, const SIGNED: bool = false>;
impl<const ZERO_AT: u64, const SIGNED: bool> WideHyperSeries for WideHyperZeroRAt<ZERO_AT, SIGNED> {
    no_tail!(0);
    const SIGNED: bool = SIGNED;
    fn p(n: u128) -> u128 {
        (1u128 << 65) + 3 * n + 5
    }
    fn q(n: u128) -> u128 {
        (1u128 << 65) + 2 * n + 3
    }
    fn r(n: u128) -> u128 {
        if n == ZERO_AT as u128 {
            0
        } else {
            (1u128 << 64) + n + 2
        }
    }
    fn neg(n: u128) -> bool {
        SIGNED && n % 2 == 1
    }
}

// Independent rational oracle for HyperSeries over [a, b): returns exact (P, Q, neg) with
// S = (-1)^neg * P / (Q * 2^(shift * (b - a))), computing term by term with plain bignum arithmetic.
fn hyper_naive_oracle<S: WideHyperSeries>(
    x: &[u64],
    shift: u64,
    a: u64,
    b: u64,
) -> (Vec<u64>, Vec<u64>, bool) {
    let mul_u128 = |v: &[u64], m: u128| {
        if v.is_empty() || m == 0 {
            return vec![];
        }
        let ml = if m >> 64 == 0 {
            vec![m as u64]
        } else {
            vec![m as u64, (m >> 64) as u64]
        };
        prod(v, &ml)
    };
    let add_v = |u: &[u64], v: &[u64]| {
        let mut out = vec![0; u.len().max(v.len()) + 1];
        out[..u.len()].copy_from_slice(u);
        add_buf(&mut out, v);
        trim_lz(&mut out);
        out
    };
    let (mut p, mut neg, mut q, mut t) = (vec![], false, vec![1u64], vec![1u64]);
    for n in a as u128..b as u128 {
        p = shl(&mul_u128(&p, S::q(n)), shift);
        q = mul_u128(&q, S::q(n));
        t = prod(&t, x);
        let term = mul_u128(&t, S::p(n));
        let t_neg = S::SIGNED && S::neg(n);
        if !term.is_empty() {
            (p, neg) = if p.is_empty() || neg == t_neg {
                (add_v(&p, &term), t_neg)
            } else if neg {
                signed_diff(&term, &p)
            } else {
                signed_diff(&p, &term)
            };
        }
        t = mul_u128(&t, S::r(n));
    }
    let is_neg = neg && !p.is_empty();
    (p, q, is_neg)
}

#[test]
fn test_bug_series_03_hyper_zero_r_leaves_and_merges() {
    // 2-term static Hyper leaf with x != 1, r(0) == 0, both last = true and last = false.
    let x = [0x1234_5678_9abc_def1u64];
    let shift = 68u64;
    let dctx = DynHyperCtx::new(&x, shift);
    let sctx = StaticHyperCtx::<8>::new(&x, shift);
    let (op, oq, oneg) = hyper_naive_oracle::<HyperZeroRAt<0, false>>(&x, shift, 0, 2);
    let want = exact_fraction(&op, &oq, (shift * 2) as i64, 4);

    for last in [true, false] {
        let dn = DynNodeHyper::<HyperZeroRAt<0, false>>::leaf(&dctx, 0, 2, last);
        assert!(
            dn.r.as_ref().map_or(true, |r| r.is_empty()),
            "dyn r must be trimmed empty"
        );
        assert_eq!(prod(&dn.p, &oq), prod(&op, &dn.q));
        let sn = StaticNodeHyper::<8, HyperZeroRAt<0, false>>::leaf(&sctx, 0, 2, last);
        let mut got = [0u64; 4];
        let gneg = sn.finalize(&sctx, 0, &mut got);
        assert_eq!(gneg, oneg);
        assert_within_one_ulp(&got, &want, &format!("2-term last={last}"));
    }

    // Multi-term leaves and trees (x = 1, 1-limb x, 2-limb x; narrow, wide, signed) where
    // r(n) == 0 at start or mid-leaf, forcing both single-leaf and deep merges.
    for x in [vec![1u64], vec![5], vec![0x9e37_79b9_7f4a_7c15, 3]] {
        let shift = 64 * x.len() as u64 + 6;
        let dctx = DynHyperCtx::new(&x, shift);
        let sctx = StaticHyperCtx::<12>::new(&x, shift);
        for b in [2u64, 5, 11] {
            for cut in [
                leaves(0, 1),
                leaves(0, 2),
                leaves(0, 4),
                leaves(u64::MAX, 1),
            ] {
                for last in [true, false] {
                    let (op, oq, oneg) =
                        hyper_naive_oracle::<HyperZeroRAt<0, false>>(&x, shift, 0, b);
                    let want = exact_fraction(&op, &oq, (shift * b) as i64, 6);
                    let dn = bin_split_tree_at::<DynNodeHyper<HyperZeroRAt<0, false>>>(
                        &dctx, 0, b, last, cut,
                    );
                    assert!(dn.r.as_ref().map_or(true, |r| r.is_empty()));
                    assert_eq!(prod(&dn.p, &oq), prod(&op, &dn.q));
                    let sn = bin_split_tree_at::<StaticNodeHyper<12, HyperZeroRAt<0, false>>>(
                        &sctx, 0, b, last, cut,
                    );
                    let mut got = [0u64; 6];
                    let gneg = sn.finalize(&sctx, 0, &mut got);
                    assert_eq!(gneg, oneg);
                    assert_within_one_ulp(
                        &got,
                        &want,
                        &format!("r(0)=0 b={b} last={last} x={x:?}"),
                    );

                    // Mid-leaf r(2) == 0, signed.
                    let (op, oq, oneg) =
                        hyper_naive_oracle::<HyperZeroRAt<2, true>>(&x, shift, 0, b);
                    let want = exact_fraction(&op, &oq, (shift * b) as i64, 6);
                    let dn = bin_split_tree_at::<DynNodeHyper<HyperZeroRAt<2, true>>>(
                        &dctx, 0, b, last, cut,
                    );
                    if b > 2 {
                        assert!(dn.r.as_ref().map_or(true, |r| r.is_empty()));
                    }
                    assert_eq!(prod(&dn.p, &oq), prod(&op, &dn.q));
                    let sn = bin_split_tree_at::<StaticNodeHyper<12, HyperZeroRAt<2, true>>>(
                        &sctx, 0, b, last, cut,
                    );
                    let mut got = [0u64; 6];
                    let gneg = sn.finalize(&sctx, 0, &mut got);
                    assert_eq!(gneg, oneg);
                    assert_within_one_ulp(&got, &want, &format!("r(2)=0 signed b={b} last={last}"));

                    // Wide Hyper with r(1) == 0 (unsigned) and r(2) == 0 (signed, mid-leaf).
                    let (op, oq, oneg) = hyper_naive_oracle::<WideHyperZeroRAt<1>>(&x, shift, 0, b);
                    let want = exact_fraction(&op, &oq, (shift * b) as i64, 6);
                    let dn = bin_split_tree_at::<DynNodeHyper<WideHyperZeroRAt<1>>>(
                        &dctx, 0, b, last, cut,
                    );
                    if b > 1 {
                        assert!(dn.r.as_ref().map_or(true, |r| r.is_empty()));
                    }
                    assert_eq!(prod(&dn.p, &oq), prod(&op, &dn.q));
                    let sn = bin_split_tree_at::<StaticNodeHyper<12, WideHyperZeroRAt<1>>>(
                        &sctx, 0, b, last, cut,
                    );
                    let mut got = [0u64; 6];
                    let gneg = sn.finalize(&sctx, 0, &mut got);
                    assert_eq!(gneg, oneg);
                    assert_within_one_ulp(&got, &want, &format!("wide r(1)=0 b={b} last={last}"));

                    let (op, oq, oneg) =
                        hyper_naive_oracle::<WideHyperZeroRAt<2, true>>(&x, shift, 0, b);
                    let want = exact_fraction(&op, &oq, (shift * b) as i64, 6);
                    let dn = bin_split_tree_at::<DynNodeHyper<WideHyperZeroRAt<2, true>>>(
                        &dctx, 0, b, last, cut,
                    );
                    if b > 2 {
                        assert!(dn.r.as_ref().map_or(true, |r| r.is_empty()));
                    }
                    assert_eq!(prod(&dn.p, &oq), prod(&op, &dn.q));
                    let sn = bin_split_tree_at::<StaticNodeHyper<12, WideHyperZeroRAt<2, true>>>(
                        &sctx, 0, b, last, cut,
                    );
                    let mut got = [0u64; 6];
                    let gneg = sn.finalize(&sctx, 0, &mut got);
                    assert_eq!(gneg, oneg);
                    assert_within_one_ulp(
                        &got,
                        &want,
                        &format!("wide signed r(2)=0 b={b} last={last}"),
                    );
                }
            }
        }
    }
}

// BUG-SERIES-04: Large shift overflow in StaticNodeBBP::leaf, est_limbs, and adjacent exponents.
#[test]
fn test_bug_series_04_large_shift_no_overflow() {
    for shift in [1u64 << 63, u64::MAX - 10] {
        let ctx = Shift(shift);
        // Exercise `est_limbs` (`Node::limbs`) and `StaticNodeBBP::leaf` directly so every preset
        // hits the saturating overflow guards regardless of `static_bbp_leaf_limbs`.
        assert_eq!(StaticNodeBBP::<4, BbpLin>::limbs(&ctx, 1, 4), 4);
        let direct_leaf = StaticNodeBBP::<4, BbpLin>::leaf(&ctx, 1, 4, true);
        let mut direct_out = [0u64; 2];
        let zeros = (shift / 64) as usize;
        let rem_shift = (shift % 64) as i64;
        assert!(!direct_leaf.finalize(&ctx, zeros, &mut direct_out));
        let want = exact_fraction(&[1], &[7], rem_shift, 2);
        assert_within_one_ulp(
            &direct_out,
            &want,
            &format!("BBP direct leaf shift={shift}"),
        );

        // BBP: term 1 is 1 / (4*1 + 3) * 2^-shift = (1/7) * 2^-shift; later terms are negligible.
        let node = bin_split::<StaticNodeBBP<4, BbpLin>>(&ctx, 1, 4);
        let mut out0 = [u64::MAX; 2];
        assert!(!node.finalize(&ctx, 0, &mut out0));
        assert_eq!(out0, [0, 0]);

        let mut out = [0u64; 2];
        assert!(!node.finalize(&ctx, zeros, &mut out));
        assert_within_one_ulp(&out, &want, &format!("BBP shift={shift}"));

        // Also check Engel and Hyper with huge shifts.
        // EngelFact term 4: p(4)=1, q(4)=4 -> (1/4) * 2^-shift.
        let enode = bin_split::<StaticNodeEngel<4, EngelFact>>(&ctx, 4, 7);
        let mut eout = [0u64; 2];
        assert!(!enode.finalize(&ctx, zeros, &mut eout));
        let ewant = exact_fraction(&[1], &[4], rem_shift, 2);
        assert_within_one_ulp(&eout, &ewant, &format!("Engel shift={shift}"));

        let hctx = StaticHyperCtx::<4>::new(&[1], shift);
        let hnode = bin_split::<StaticNodeHyper<4, Hyp>>(&hctx, 0, 3);
        let mut hout = [0u64; 2];
        assert!(!hnode.finalize(&hctx, zeros, &mut hout));
        // Hyp term 0: p(0)=1, q(0)=2 -> (1/2) * 2^-shift.
        let hwant = exact_fraction(&[1], &[2], rem_shift, 2);
        assert_within_one_ulp(&hout, &hwant, &format!("Hyper shift={shift}"));
    }
}

// BUG-SERIES-05: `bin_split_tree_at` `(a + b) / 2` midpoint overflow for a, b >= 2^63.
struct HighIndexSeries;
impl BBPSeries for HighIndexSeries {
    no_tail!(0);
    fn p(n: u64) -> u64 {
        (n & 0xf) + 1
    }
    fn q(n: u64) -> u64 {
        (n & 0x1f) + 3
    }
}
impl EngelSeries for HighIndexSeries {
    no_tail!(0);
    fn p(n: u64) -> u64 {
        (n & 0xf) + 1
    }
    fn q(n: u64) -> u64 {
        (n & 0x1f) + 3
    }
}
impl HyperSeries for HighIndexSeries {
    no_tail!(0);
    fn p(n: u64) -> u64 {
        (n & 0xf) + 1
    }
    fn q(n: u64) -> u64 {
        (n & 0x1f) + 5
    }
    fn r(n: u64) -> u64 {
        (n & 0xf) + 2
    }
}

#[test]
fn test_bug_series_05_bin_split_midpoint_overflow() {
    let split_all = leaves(0, 1);
    for (a, b) in [(1u64 << 63, (1u64 << 63) + 16), (u64::MAX - 16, u64::MAX)] {
        let ctx = Shift(4);
        let want = DynNodeBBP::<HighIndexSeries>::leaf(&ctx, a, b, true);
        let got = bin_split_tree_at::<DynNodeBBP<HighIndexSeries>>(&ctx, a, b, true, split_all);
        assert_eq!(
            (got.a, got.b, &got.p, &got.q),
            (want.a, want.b, &want.p, &want.q)
        );

        let mut want_f = [0u64; 4];
        let mut got_f = [0u64; 4];
        want.finalize(&ctx, 0, &mut want_f);
        bin_split_tree_at::<StaticNodeBBP<8, HighIndexSeries>>(&ctx, a, b, true, split_all)
            .finalize(&ctx, 0, &mut got_f);
        assert_within_one_ulp(&got_f, &want_f, "BUG-SERIES-05 static BBP");

        let ewant = DynNodeEngel::<HighIndexSeries>::leaf(&ctx, a, b, true);
        let egot = bin_split_tree_at::<DynNodeEngel<HighIndexSeries>>(&ctx, a, b, true, split_all);
        assert_eq!(
            (egot.a, egot.b, egot.p, egot.q),
            (ewant.a, ewant.b, ewant.p, ewant.q)
        );

        let hctx = DynHyperCtx::new(&[5], 8);
        let hwant = DynNodeHyper::<HighIndexSeries>::leaf(&hctx, a, b, true);
        let hgot = bin_split_tree_at::<DynNodeHyper<HighIndexSeries>>(&hctx, a, b, true, split_all);
        assert_eq!(
            (hgot.a, hgot.b, hgot.p, hgot.q),
            (hwant.a, hwant.b, hwant.p, hwant.q)
        );
    }
}

#[test]
fn test_adversarial_ratio_static_nr_and_boundaries() {
    #[cfg(not(miri))]
    {
        use rand::{rngs::StdRng, Rng, SeedableRng};

        // 1. Adversarial NR reciprocal (len + 2 >= static_rcp_knuth_nr = 36), BOTH kq == 0 and kq > 0.
        const BIG_N: usize = 256;
        let mut rng = StdRng::seed_from_u64(0x5eed_cafe_beef_0001);
        for len in [34usize, 36, 48, 64, 96, 128] {
            let keep = len + 3;
            let mut out = vec![0u64; len];
            let want_max = vec![u64::MAX; len];

            // Structured divisors across kq == 0 (q_len <= keep) and kq > 0 (q_len > keep).
            for q_len in [len, len + 1, len + 2, keep, keep + 1, keep + 4] {
                for pattern in 0..8 {
                    let mut q = vec![0u64; q_len];
                    match pattern {
                        0 => {
                            q[0] = 1;
                            q[q_len - 1] = 1;
                        }
                        1 => {
                            q[0] = 1;
                            q[q_len - 1] = 1 << 63;
                        }
                        2 => {
                            q.fill(u64::MAX);
                        }
                        3 => {
                            q.fill(u64::MAX);
                            q[0] = 1;
                        }
                        4 => {
                            q[0] = u64::MAX;
                            q[q_len - 1] = 1;
                        }
                        5 => {
                            q[q_len - 1] = 2;
                            q[0] = 1;
                        }
                        6 => {
                            q[q_len - 1] = (1 << 63) + 1;
                            q[0] = 1;
                        }
                        _ => {
                            q[q_len - 1] = 3;
                            q[q_len - 2] = u64::MAX;
                            q[0] = 1;
                        }
                    }
                    // p = q - 1, shift = 0 (S = 1 - 1/q < 1)
                    let mut p = q.clone();
                    let mut borrow = true;
                    for l in &mut p {
                        if borrow {
                            let (v, b) = l.overflowing_sub(1);
                            *l = v;
                            borrow = b;
                        }
                    }
                    trim_lz(&mut p);
                    ratio_to_fraction_static::<BIG_N>(&p, &q, 0, &mut out);
                    let want = if q_len >= len + 2 {
                        want_max.clone()
                    } else {
                        exact_fraction(&p, &q, 0, len)
                    };
                    assert_within_one_ulp(
                        &out,
                        &want,
                        &format!("NR struct len={len} q_len={q_len} pat={pattern}"),
                    );
                }
            }

            // Randomized divisors with kq == 0 and kq > 0, shift = 0, 1, 7, 63, 64.
            for trial in 0..80 {
                let q_len = rng.gen_range(len.max(2)..=keep + 6);
                let mut q: Vec<u64> = (0..q_len).map(|_| rng.gen()).collect();
                if q[q_len - 1] == 0 {
                    q[q_len - 1] = 1;
                }
                if trial % 4 == 0 {
                    q[q_len - 1] = rng.gen_range(1..=7);
                } else if trial % 4 == 1 {
                    q[q_len - 1] |= 1 << 63;
                }
                let shift = [0i64, 1, 7, 63, 64][trial % 5];
                let mut p = shl(&q, shift as u64);
                if p.len() > BIG_N {
                    continue;
                }
                let mut borrow = true;
                for l in &mut p {
                    if borrow {
                        let (v, b) = l.overflowing_sub(1);
                        *l = v;
                        borrow = b;
                    }
                }
                trim_lz(&mut p);
                ratio_to_fraction_static::<BIG_N>(&p, &q, shift, &mut out);
                let want = if q_len >= len + 2 {
                    want_max.clone()
                } else {
                    exact_fraction(&p, &q, shift, len)
                };
                assert_within_one_ulp(
                    &out,
                    &want,
                    &format!("NR rand len={len} q_len={q_len} shift={shift} trial={trial}"),
                );
            }
        }

        // 5. Targeted NR reciprocal overshoot attacks:
        //    For q = B^R + B^(R/2) (sh = 63, even R >= static_rcp_knuth_nr), exact
        //    B^(2R)/q = (B^R - B^(R/2) + 1) - B^(-R/2) has R/2 limbs of 0xffff_ffff_ffff_ffff
        //    below rcp[0]; `rcp_static` returns B^R - B^(R/2) + 1 (1 ulp above floor), so
        //    `ratio_to_fraction_static`'s `dec_buf(x)` on NR is needed to prove `x <= floor(...)`.
        for len in [34usize, 36, 48, 64, 96] {
            let r = len + 2;
            let mut out = vec![0u64; len];
            let want_max = vec![u64::MAX; len];
            for k in 1..64u32 {
                let mut q = vec![0u64; r + 1];
                q[0] = 1;
                q[r] = 1u64 << k;
                let mut p = vec![0u64; r + 1];
                p[r] = 1u64 << k; // p = q - 1
                ratio_to_fraction_static::<BIG_N>(&p, &q, 0, &mut out);
                assert_within_one_ulp(
                    &out,
                    &want_max,
                    &format!("NR overshoot attack len={len} k={k}"),
                );
            }
            // d = B^R + B^(R/2) with p = q * B^(h+1) - 1, shift = 64*(h+1)
            {
                let h = r / 2;
                let mut q = vec![0u64; r + 1];
                q[h] = 1;
                q[r] = 1;
                let sh_limbs = h + 1;
                if q.len() + sh_limbs <= BIG_N {
                    let mut p = shl(&q, (64 * sh_limbs) as u64);
                    let mut borrow = true;
                    for l in &mut p {
                        if borrow {
                            let (v, b) = l.overflowing_sub(1);
                            *l = v;
                            borrow = b;
                        }
                    }
                    trim_lz(&mut p);
                    ratio_to_fraction_static::<BIG_N>(&p, &q, (64 * sh_limbs) as i64, &mut out);
                    assert_within_one_ulp(
                        &out,
                        &want_max,
                        &format!("NR sh=63 overshoot attack len={len}"),
                    );
                }
            }
            // d = B^(R+1) - B^2 + 1 with p = d * B - 1, shift = 64
            {
                let mut q = vec![u64::MAX; r + 1];
                q[0] = 1;
                q[1] = 0;
                let mut p = shl(&q, 64);
                let mut borrow = true;
                for l in &mut p {
                    if borrow {
                        let (v, b) = l.overflowing_sub(1);
                        *l = v;
                        borrow = b;
                    }
                }
                trim_lz(&mut p);
                ratio_to_fraction_static::<BIG_N>(&p, &q, 64, &mut out);
                assert_within_one_ulp(
                    &out,
                    &want_max,
                    &format!("NR exact guard-carry attack len={len}"),
                );
            }
            for k in [32u32, 48, 60, 62, 63] {
                for delta in [1u64, 2, 3, 7, 15, 255] {
                    let mut q = vec![0u64; r + 1];
                    q[0] = delta;
                    q[r] = 1u64 << k;
                    let mut p = q.clone();
                    p[0] -= 1;
                    ratio_to_fraction_static::<BIG_N>(&p, &q, 0, &mut out);
                    assert_within_one_ulp(
                        &out,
                        &want_max,
                        &format!("NR overshoot delta len={len} k={k} delta={delta}"),
                    );
                }
            }
        }
    }

    // 2. Boundary: q.len() == N, len = N - 4 (keep = N - 1, kq = 1), all-ones carry -> keep + 1 == N.
    {
        const N: usize = 8;
        let mut q = [u64::MAX; N];
        q[0] = 1;
        let mut p = [u64::MAX; N];
        p[0] = 0;
        let mut out = [0u64; 4];
        ratio_to_fraction_static::<N>(&p, &q, 0, &mut out);
        assert_within_one_ulp(&out, &[u64::MAX; 4], "q.len()==N carry to N");
    }

    // 3. Boundary: bits == 64 * full (core == 0) and bits == 64 * full - 1 (core == 1, v == 63).
    {
        let mut out = [u64::MAX; 1];
        ratio_to_fraction_static::<8>(&[1], &[1], 128, &mut out);
        assert_eq!(out, [0], "bits == 64 * full (core == 0)");
        ratio_to_fraction_static::<8>(&[u64::MAX], &[1], 127, &mut out);
        assert_within_one_ulp(&out, &[1], "bits == 64 * full - 1");
    }

    // 4. Negative shift in ratio_to_fraction_static & ratio_to_fraction_dyn with S < 1.
    {
        let mut out_d = [0u64; 2];
        let mut out_s = [0u64; 2];
        let q = [1u64, 0, 0, 0, 1];
        let p = [1u64];
        for shift in [-256i64, -255, -192, -64, -1] {
            ratio_to_fraction_dyn(&p, &q, shift, &mut out_d);
            ratio_to_fraction_static::<8>(&p, &q, shift, &mut out_s);
            let want = exact_fraction(&p, &q, shift, 2);
            assert_eq!(out_d[..], want[..], "dyn neg shift={shift}");
            assert_within_one_ulp(&out_s, &want, &format!("static neg shift={shift}"));
        }
    }
}

#[cfg(not(miri))]
#[test]
fn test_adversarial_ln_dyn_at_near_one() {
    use crate::utils::trans::ln_dyn_at;
    // CLAUDE.md known issue: ln_dyn_at (series path) for X = 1 + delta with multi-bit delta far below 1
    // at >= 150 output limbs previously tripped ratio_to_fraction_dyn's "finalize expects S < 1".
    for len in [150usize, 200, 300] {
        for delta_limbs in [1usize, 2, 5, 20] {
            let mut x = vec![0u64; len];
            x[len - 1] = 1; // integer part = 1
            for i in 0..delta_limbs {
                let idx = len - 2 - i;
                x[idx] = 0x1234_5678_9abc_def1u64.wrapping_mul((i + 1) as u64);
            }
            // Also test very small multi-bit delta far below 1 (e.g. near bottom of x)
            let mut x2 = vec![0u64; len];
            x2[len - 1] = 1;
            x2[0] = 0xdead_beef_cafe_babe;
            x2[1] = 0x0123_4567_89ab_cdef;
            x2[len / 2] = 0x0000_0000_0000_0003;

            let mut out = vec![0u64; len];
            let _ = ln_dyn_at(&x, 0, &mut out, 1.0).unwrap();
            let _ = ln_dyn_at(&x2, 0, &mut out, 1.0).unwrap();
        }
    }
}

#[test]
fn test_adversarial_hyper_zero_r_horner_rect_and_batch_merge() {
    // 1. Hyper with r(n) == 0 AND p(n) == 0 on Horner (x=1 and x!=1) and Rect (dyn + static).
    struct HyperZeroRP;
    impl HyperSeries for HyperZeroRP {
        no_tail!(0);
        const SIGNED: bool = true;
        fn p(n: u64) -> u64 {
            match n {
                0 => 0,
                1 => 3,
                2 => 0,
                3 => 5,
                _ => 1,
            }
        }
        fn q(n: u64) -> u64 {
            n + 5
        }
        fn r(n: u64) -> u64 {
            match n {
                2 => 0,
                _ => n + 2,
            }
        }
        fn neg(n: u64) -> bool {
            n % 2 == 1
        }
    }

    // Check x = 1 and 2-limb x across Horner, Rect, BinSplit (dyn + static).
    for x in [vec![1u64], vec![5], vec![0x9e37_79b9_7f4a_7c15, 3]] {
        let shift = 64 * x.len() as u64 + 6;
        let dctx = DynHyperCtx::new(&x, shift);
        let sctx = StaticHyperCtx::<16>::new(&x, shift);
        let (op, oq, oneg) = hyper_naive_oracle::<HyperZeroRP>(&x, shift, 0, 8);
        let want = exact_fraction(&op, &oq, (shift * 8) as i64, 6);

        let mut out = [0u64; 6];
        let dn = series_eval_at::<DynNodeHyper<HyperZeroRP>>(
            &dctx,
            0,
            8,
            0,
            &mut out,
            SeriesAlg::Horner,
        );
        assert_eq!(dn, oneg);
        assert_within_one_ulp(&out, &want, &format!("horner dyn zero r+p x={x:?}"));

        let sn = series_eval_at::<StaticNodeHyper<16, HyperZeroRP>>(
            &sctx,
            0,
            8,
            0,
            &mut out,
            SeriesAlg::Horner,
        );
        assert_eq!(sn, oneg);
        assert_within_one_ulp(&out, &want, &format!("horner static zero r+p x={x:?}"));

        if x.len() >= 2 {
            for m in [1, 2, 4, 8] {
                let rn = rect_dyn_m::<HyperZeroRP>(&dctx, 0, 8, 0, &mut out, m);
                assert_eq!(rn, oneg);
                assert_within_one_ulp(&out, &want, &format!("rect dyn zero r+p m={m}"));
                let srn = rect_static_m::<16, HyperZeroRP>(&sctx, 0, 8, 0, &mut out, m);
                assert_eq!(srn, oneg);
                assert_within_one_ulp(&out, &want, &format!("rect static zero r+p m={m}"));
            }
        }
    }

    // 2. DynNodeHyper::merge PAST the batch floor (>= 150 limbs) with empty lr / rr.
    #[cfg(not(miri))]
    {
        let x_big = vec![0x9e37_79b9_7f4a_7c15u64; 4];
        let shift_big = 64 * 4 + 8;
        let dctx_big = DynHyperCtx::new(&x_big, shift_big);
        // 80 terms with 264-bit shift -> P, Q ~ 330 limbs (well past batch floor 129).
        let l = DynNodeHyper::<HyperZeroRAt<0, false>>::leaf(&dctx_big, 0, 40, false);
        let r = DynNodeHyper::<HyperZeroRAt<0, false>>::leaf(&dctx_big, 40, 80, false);
        assert!(l.r.as_ref().unwrap().is_empty());
        let merged = DynNodeHyper::<HyperZeroRAt<0, false>>::merge(&dctx_big, l, r);
        let want = DynNodeHyper::<HyperZeroRAt<0, false>>::leaf(&dctx_big, 0, 80, false);
        assert_eq!((merged.p, merged.q, merged.r), (want.p, want.q, want.r));

        // Also last = true past batch floor.
        let l2 = DynNodeHyper::<HyperZeroRAt<0, false>>::leaf(&dctx_big, 0, 40, false);
        let r2 = DynNodeHyper::<HyperZeroRAt<0, false>>::leaf(&dctx_big, 40, 80, true);
        let merged2 = DynNodeHyper::<HyperZeroRAt<0, false>>::merge(&dctx_big, l2, r2);
        let want2 = DynNodeHyper::<HyperZeroRAt<0, false>>::leaf(&dctx_big, 0, 80, true);
        assert_eq!(
            (merged2.p, merged2.q, merged2.r),
            (want2.p, want2.q, want2.r)
        );
    }
}

#[test]
fn test_adversarial_bug_series_01_04_05_extra() {
    // BUG-SERIES-01 extra: signed cancellation to p_len == 0 in BBP, Engel (l, r, both), and Hyper.
    {
        struct CancelAll;
        impl WideBBPSeries for CancelAll {
            no_tail!(0);
            const SIGNED: bool = true;
            fn p(n: u128) -> u128 {
                match n {
                    0 | 2 => 1,
                    1 | 3 => 1u128 << 64,
                    4 => 9,
                    _ => 0,
                }
            }
            fn q(_: u128) -> u128 {
                1
            }
            fn neg(n: u128) -> bool {
                n == 1 || n == 3
            }
        }
        impl WideEngelSeries for CancelAll {
            no_tail!(0);
            const SIGNED: bool = true;
            fn p(n: u128) -> u128 {
                <Self as WideBBPSeries>::p(n)
            }
            fn q(_: u128) -> u128 {
                1
            }
            fn neg(n: u128) -> bool {
                <Self as WideBBPSeries>::neg(n)
            }
        }
        impl WideHyperSeries for CancelAll {
            no_tail!(0);
            const SIGNED: bool = true;
            fn p(n: u128) -> u128 {
                <Self as WideBBPSeries>::p(n)
            }
            fn q(_: u128) -> u128 {
                1
            }
            fn r(_: u128) -> u128 {
                1
            }
            fn neg(n: u128) -> bool {
                <Self as WideBBPSeries>::neg(n)
            }
        }
        let ctx = Shift(64);
        let hctx = StaticHyperCtx::<4>::new(&[1], 64);
        let cut = leaves(0, 1);
        // [0, 2) cancels to 0, [2, 4) cancels to 0, [0, 4) merges two cancelled children, then + term 4 (= 9 * 2^(-5*64)).
        let bn = bin_split_tree_at::<StaticNodeBBP<4, CancelAll>>(&ctx, 0, 5, true, cut);
        let en = bin_split_tree_at::<StaticNodeEngel<4, CancelAll>>(&ctx, 0, 5, true, cut);
        let hn = bin_split_tree_at::<StaticNodeHyper<4, CancelAll>>(&hctx, 0, 5, true, cut);
        assert_eq!(bn.ratio(&ctx), (&[9u64][..], &[1u64][..], 320));
        assert_eq!(en.ratio(&ctx), (&[9u64][..], &[1u64][..], 320));
        assert_eq!(hn.ratio(&hctx), (&[9u64][..], &[1u64][..], 320));

        // Pure cancelled [0, 4) has empty p and clean ep == 0 (ratio shift == 4 * 64 = 256).
        let bn0 = bin_split_tree_at::<StaticNodeBBP<4, CancelAll>>(&ctx, 0, 4, true, cut);
        let en0 = bin_split_tree_at::<StaticNodeEngel<4, CancelAll>>(&ctx, 0, 4, true, cut);
        let hn0 = bin_split_tree_at::<StaticNodeHyper<4, CancelAll>>(&hctx, 0, 4, true, cut);
        assert_eq!(bn0.ratio(&ctx), (&[][..], &[1u64][..], 256));
        assert_eq!(en0.ratio(&ctx), (&[][..], &[1u64][..], 256));
        assert_eq!(hn0.ratio(&hctx), (&[][..], &[1u64][..], 256));
    }

    // BUG-SERIES-04: shift = u64::MAX (exact max!) and Hyper with x != 1 (1-limb and 2-limb).
    for shift in [1u64 << 63, u64::MAX - 10, u64::MAX] {
        let ctx = Shift(shift);
        let zeros = (shift / 64) as usize;
        let rem = (shift % 64) as i64;

        let bnode = bin_split::<StaticNodeBBP<4, BbpLin>>(&ctx, 1, 5);
        let mut out = [0u64; 2];
        assert!(!bnode.finalize(&ctx, zeros, &mut out));
        assert_within_one_ulp(
            &out,
            &exact_fraction(&[1], &[7], rem, 2),
            &format!("BBP u64::MAX shift={shift}"),
        );

        let enode = bin_split::<StaticNodeEngel<4, EngelFact>>(&ctx, 4, 8);
        assert!(!enode.finalize(&ctx, zeros, &mut out));
        assert_within_one_ulp(
            &out,
            &exact_fraction(&[1], &[4], rem, 2),
            &format!("Engel u64::MAX shift={shift}"),
        );

        // Hyper with x != 1 (1-limb and 2-limb)!
        let hctx1 = StaticHyperCtx::<4>::new(&[3], shift);
        let hnode1 = bin_split::<StaticNodeHyper<4, Hyp>>(&hctx1, 0, 4);
        // Term 0: 3 * p(0) / q(0) * 2^-shift = (3/2) * 2^-shift -> wait: 3/2 * 2^-rem might >= 1 if rem == 0!
        // For shift = 1 << 63, rem = 0, so (3/2) * 2^-shift = 1.5 * 2^(-64*zeros), so zeros - 1 has S < 1!
        let z1 = if rem == 0 { zeros - 1 } else { zeros };
        let r1 = if rem == 0 { 64 } else { rem };
        assert!(!hnode1.finalize(&hctx1, z1, &mut out));
        assert_within_one_ulp(
            &out,
            &exact_fraction(&[3], &[2], r1, 2),
            &format!("Hyper x=3 shift={shift}"),
        );

        let x2 = [0x1234_5678u64, 5u64];
        let hctx2 = StaticHyperCtx::<4>::new(&x2, shift);
        let hnode2 = bin_split::<StaticNodeHyper<4, Hyp>>(&hctx2, 0, 4);
        let z2 = zeros - 2;
        let r2 = rem + 128;
        assert!(!hnode2.finalize(&hctx2, z2, &mut out));
        assert_within_one_ulp(
            &out,
            &exact_fraction(&x2, &[2], r2, 2),
            &format!("Hyper x2 shift={shift}"),
        );
    }

    // BUG-SERIES-04: Engel & Hyper leaf right at the (i64::MAX / 2) boundary!
    for shift in [
        (i64::MAX / 2) as u64 - 1,
        (i64::MAX / 2) as u64,
        (i64::MAX / 2) as u64 + 1,
    ] {
        let ctx = Shift(shift);
        let zeros = (shift / 64) as usize;
        let rem = (shift % 64) as i64;
        let enode = StaticNodeEngel::<4, EngelFact>::leaf(&ctx, 4, 7, true);
        let mut out = [0u64; 2];
        assert!(!enode.finalize(&ctx, zeros, &mut out));
        assert_within_one_ulp(
            &out,
            &exact_fraction(&[1], &[4], rem, 2),
            &format!("Engel boundary shift={shift}"),
        );

        let hctx = StaticHyperCtx::<4>::new(&[3], shift);
        let hnode = StaticNodeHyper::<4, Hyp>::leaf(&hctx, 0, 3, true);
        let z1 = if rem == 0 { zeros - 1 } else { zeros };
        let r1 = if rem == 0 { 64 } else { rem };
        assert!(!hnode.finalize(&hctx, z1, &mut out));
        assert_within_one_ulp(
            &out,
            &exact_fraction(&[3], &[2], r1, 2),
            &format!("Hyper boundary shift={shift}"),
        );
    }

    // BUG-SERIES-05: series_eval_range (including Shape::new, Horner, Rect) at a = u64::MAX - 16, b = u64::MAX!
    {
        let (a, b) = (u64::MAX - 16, u64::MAX);
        let ctx = Shift(4);
        let mut want = [0u64; 4];
        let mut got = [0u64; 4];
        let want_neg =
            bin_split_tree_at::<DynNodeBBP<HighIndexSeries>>(&ctx, a, b, true, leaves(0, 1))
                .finalize(&ctx, 0, &mut want);
        #[cfg(not(miri))]
        {
            let got_neg = series_eval_range::<DynNodeBBP<HighIndexSeries>>(&ctx, a, b, 0, &mut got);
            assert_eq!(got_neg, want_neg);
            assert_within_one_ulp(&got, &want, "series_eval_range BBP near u64::MAX");
        }
        let got_neg2 =
            series_eval_range::<StaticNodeBBP<8, HighIndexSeries>>(&ctx, a, b, 0, &mut got);
        assert_eq!(got_neg2, want_neg);
        assert_within_one_ulp(&got, &want, "series_eval_range static BBP near u64::MAX");

        // Test Engel with q(0) = 0 panic trap if Shape::new wraps (u64::MAX as f64) -> 2^64 -> 0u64!
        struct HighIndexNoZero;
        impl EngelSeries for HighIndexNoZero {
            no_tail!(0);
            fn p(_: u64) -> u64 {
                1
            }
            fn q(n: u64) -> u64 {
                assert!(n >= u64::MAX - 16, "q called with out-of-range index {n}!");
                (n & 0x1f) + 3
            }
        }
        let mut eout = [0u64; 4];
        let _ = DynNodeEngel::<HighIndexNoZero>::shape(&ctx, a, b, 4, 0);
        #[cfg(not(miri))]
        {
            let _ = series_eval_range::<DynNodeEngel<HighIndexNoZero>>(&ctx, a, b, 0, &mut eout);
        }
        let _ = series_eval_range::<StaticNodeEngel<8, HighIndexNoZero>>(&ctx, a, b, 0, &mut eout);
    }
}

// ─── bin_split_extend preconditions ─────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Eq)]
struct ExtendRangeNode {
    a: u64,
    b: u64,
    merges: usize,
}

struct ExtendRangeCtx {
    panic_at: Option<u64>,
}

impl Node for ExtendRangeNode {
    type Ctx = ExtendRangeCtx;

    fn leaf_limbs() -> u64 {
        u64::MAX
    }

    fn limbs(_: &Self::Ctx, _: u64, _: u64) -> u64 {
        1
    }

    fn range(&self) -> (u64, u64) {
        (self.a, self.b)
    }

    fn merge(_: &Self::Ctx, l: Self, r: Self) -> Self {
        assert_eq!(l.b, r.a);
        ExtendRangeNode {
            a: l.a,
            b: r.b,
            merges: l.merges + r.merges + 1,
        }
    }

    fn leaf(ctx: &Self::Ctx, a: u64, b: u64, _: bool) -> Self {
        if ctx.panic_at == Some(b) {
            panic!("simulated leaf panic at {b}");
        }
        ExtendRangeNode { a, b, merges: 0 }
    }

    fn finalize(&self, _: &Self::Ctx, _: usize, _: &mut [u64]) -> bool {
        false
    }
}

#[test]
fn test_bin_split_extend_valid_and_inner_panic_preserves_old() {
    use std::panic::{catch_unwind, AssertUnwindSafe};

    let ctx = ExtendRangeCtx { panic_at: Some(20) };
    let mut node: Option<ExtendRangeNode> = None;
    let r1 = bin_split_extend(&ctx, &mut node, 0, 5);
    assert_eq!(r1.range(), (0, 5));

    let r2 = bin_split_extend(&ctx, &mut node, 0, 10);
    assert_eq!(r2.range(), (0, 10));
    assert_eq!(r2.merges, 1);

    // If `bin_split_tree` panics while building the extension, `old` stays intact.
    let res = catch_unwind(AssertUnwindSafe(|| {
        bin_split_extend(&ctx, &mut node, 0, 20);
    }));
    assert!(res.is_err());
    assert_eq!(node.as_ref().map(|n| n.range()), Some((0, 10)));

    // Extending to a non-panicking end still merges onto the preserved `[0, 10)`.
    let r3 = bin_split_extend(&ctx, &mut node, 0, 15);
    assert_eq!(r3.range(), (0, 15));
    assert_eq!(r3.merges, 2);
}

#[test]
#[should_panic(expected = "start < end")]
fn test_bin_split_extend_equal_start_end_panics() {
    let ctx = ExtendRangeCtx { panic_at: None };
    let mut node: Option<ExtendRangeNode> = None;
    bin_split_extend(&ctx, &mut node, 5, 5);
}

#[test]
#[should_panic(expected = "start < end")]
fn test_bin_split_extend_inverted_start_end_panics() {
    let ctx = ExtendRangeCtx { panic_at: None };
    let mut node: Option<ExtendRangeNode> = None;
    bin_split_extend(&ctx, &mut node, 6, 5);
}

#[test]
#[should_panic(expected = "cached end")]
fn test_bin_split_extend_equal_cached_end_panics() {
    let ctx = ExtendRangeCtx { panic_at: None };
    let mut node = Some(ExtendRangeNode {
        a: 0,
        b: 5,
        merges: 0,
    });
    bin_split_extend(&ctx, &mut node, 0, 5);
}

#[test]
#[should_panic(expected = "cached end")]
fn test_bin_split_extend_shrinking_end_panics() {
    let ctx = ExtendRangeCtx { panic_at: None };
    let mut node = Some(ExtendRangeNode {
        a: 0,
        b: 8,
        merges: 0,
    });
    bin_split_extend(&ctx, &mut node, 0, 4);
}

#[test]
#[should_panic(expected = "cached start")]
fn test_bin_split_extend_mismatched_start_panics() {
    let ctx = ExtendRangeCtx { panic_at: None };
    let mut node = Some(ExtendRangeNode {
        a: 0,
        b: 5,
        merges: 0,
    });
    bin_split_extend(&ctx, &mut node, 1, 10);
}

// Miri-targeted test exercising `MaybeUninit<u64>` storage in `StaticPQ<N>`, `StaticR<N>`, and
// `StaticHyperCtx<N>` across all three static node families (leaf, merge, clone, Debug, cancel,
// small-in-large N, tight N dropping bits, x==1 and x!=1, last=true/false, and r(n)==0).
#[test]
fn test_opt_series_05_static_pq_uninit_miri() {
    #[derive(Debug, Clone)]
    struct SgBbpSmall;
    impl BBPSeries for SgBbpSmall {
        no_tail!(0);
        const SIGNED: bool = true;
        fn p(n: u64) -> u64 {
            (n % 5) + 1
        }
        fn q(n: u64) -> u64 {
            4 * n + 3
        }
        fn neg(n: u64) -> bool {
            n & 1 == 1
        }
    }
    #[derive(Debug, Clone)]
    struct SgEngelSmall;
    impl EngelSeries for SgEngelSmall {
        no_tail!(0);
        const SIGNED: bool = true;
        fn p(n: u64) -> u64 {
            match n {
                0 => 1,
                1 => 2,
                _ => (n % 3) + 1,
            }
        }
        fn q(n: u64) -> u64 {
            n + 2
        }
        fn neg(n: u64) -> bool {
            n & 1 == 1
        }
    }
    #[derive(Debug, Clone)]
    struct SgHypSmall;
    impl HyperSeries for SgHypSmall {
        no_tail!(0);
        const SIGNED: bool = true;
        fn p(n: u64) -> u64 {
            (n % 4) + 1
        }
        fn q(n: u64) -> u64 {
            2 * n + 3
        }
        fn r(n: u64) -> u64 {
            if n == 5 {
                0
            } else {
                2 * n + 1
            }
        }
        fn neg(n: u64) -> bool {
            n & 1 == 1
        }
    }

    let cut = leaves(0, 2);
    // 1. Small-in-large N = 64 (leaves/merges use ~2..8 limbs out of 64; tail stays uninit).
    {
        let ctx = Shift(4);
        let b = bin_split_tree_at::<StaticNodeBBP<64, SgBbpSmall>>(&ctx, 0, 9, true, cut);
        let b2 = b.clone();
        assert!(!format!("{b2:?}").is_empty());
        let mut out_s = [0u64; 4];
        let mut out_d = [0u64; 4];
        let ns = b2.finalize(&ctx, 0, &mut out_s);
        let bd = bin_split_tree_at::<DynNodeBBP<SgBbpSmall>>(&ctx, 0, 9, true, cut);
        let nd = bd.finalize(&ctx, 0, &mut out_d);
        assert_eq!(ns, nd);
        assert_within_one_ulp(&out_s, &out_d, "miri static BBP N=64");

        let e = bin_split_tree_at::<StaticNodeEngel<64, SgEngelSmall>>(&ctx, 0, 9, true, cut);
        let e2 = e.clone();
        assert!(!format!("{e2:?}").is_empty());
        let ns = e2.finalize(&ctx, 0, &mut out_s);
        let ed = bin_split_tree_at::<DynNodeEngel<SgEngelSmall>>(&ctx, 0, 9, true, cut);
        let nd = ed.finalize(&ctx, 0, &mut out_d);
        assert_eq!(ns, nd);
        assert_within_one_ulp(&out_s, &out_d, "miri static Engel N=64");

        for x in [&[1u64][..], &[0x9e37_79b9_7f4a_7c15, 7]] {
            let sh = if x.len() == 1 { 4 } else { 76 };
            let sctx = StaticHyperCtx::<64>::new(x, sh);
            let sctx2 = sctx.clone();
            assert!(!format!("{sctx2:?}").is_empty());
            let dctx = DynHyperCtx::new(x, sh);
            for last in [true, false] {
                let h =
                    bin_split_tree_at::<StaticNodeHyper<64, SgHypSmall>>(&sctx2, 0, 8, last, cut);
                let h2 = h.clone();
                assert!(!format!("{h2:?}").is_empty());
                let ns = h2.finalize(&sctx2, 0, &mut out_s);
                let hd = bin_split_tree_at::<DynNodeHyper<SgHypSmall>>(&dctx, 0, 8, last, cut);
                let nd = hd.finalize(&dctx, 0, &mut out_d);
                assert_eq!(ns, nd);
                assert_within_one_ulp(&out_s, &out_d, "miri static Hyper N=64");
            }
        }
    }

    // 2. Tight N = 4 (forces truncation, hi_mul_from, shr_bits_uninit, shl_bits, and dropping!).
    {
        let ctx = Shift(17);
        let b = bin_split_tree_at::<StaticNodeBBP<4, SgBbpSmall>>(&ctx, 0, 12, true, cut);
        let e = bin_split_tree_at::<StaticNodeEngel<4, SgEngelSmall>>(&ctx, 0, 12, true, cut);
        let sctx1 = StaticHyperCtx::<4>::new(&[1], 17);
        let sctx2 = StaticHyperCtx::<4>::new(&[0x1234_5678_9abc_def1, 3], 83);
        let h1 = bin_split_tree_at::<StaticNodeHyper<4, SgHypSmall>>(&sctx1, 0, 12, true, cut);
        let h2 = bin_split_tree_at::<StaticNodeHyper<4, SgHypSmall>>(&sctx2, 0, 10, true, cut);
        let mut out_s = [0u64; 2];
        let mut out_d = [0u64; 2];

        let ns = b.finalize(&ctx, 0, &mut out_s);
        let nd = bin_split_tree_at::<DynNodeBBP<SgBbpSmall>>(&ctx, 0, 12, true, cut)
            .finalize(&ctx, 0, &mut out_d);
        assert_eq!(ns, nd);
        assert_within_one_ulp(&out_s, &out_d, "miri tight BBP N=4");

        let ns = e.finalize(&ctx, 0, &mut out_s);
        let nd = bin_split_tree_at::<DynNodeEngel<SgEngelSmall>>(&ctx, 0, 12, true, cut)
            .finalize(&ctx, 0, &mut out_d);
        assert_eq!(ns, nd);
        assert_within_one_ulp(&out_s, &out_d, "miri tight Engel N=4");

        let dctx1 = DynHyperCtx::new(&[1], 17);
        let ns = h1.finalize(&sctx1, 0, &mut out_s);
        let nd = bin_split_tree_at::<DynNodeHyper<SgHypSmall>>(&dctx1, 0, 12, true, cut)
            .finalize(&dctx1, 0, &mut out_d);
        assert_eq!(ns, nd);
        assert_within_one_ulp(&out_s, &out_d, "miri tight Hyper x=1 N=4");

        let dctx2 = DynHyperCtx::new(&[0x1234_5678_9abc_def1, 3], 83);
        let ns = h2.finalize(&sctx2, 0, &mut out_s);
        let nd = bin_split_tree_at::<DynNodeHyper<SgHypSmall>>(&dctx2, 0, 10, true, cut)
            .finalize(&dctx2, 0, &mut out_d);
        assert_eq!(ns, nd);
        assert_within_one_ulp(&out_s, &out_d, "miri tight Hyper x=2L N=4");
    }
}

#[test]
fn test_opt_series_06_floored_merge_and_need_r() {
    // 1. Sparse-p signed & unsigned series exercising `dyn_merge_own` when `lp.is_empty()`
    //    and `DynScratch`-backed `u` in floored `DynNode{BBP,Hyper}::merge`.
    struct SparseSg<const SIGNED: bool>;
    impl<const SIGNED: bool> BBPSeries for SparseSg<SIGNED> {
        no_tail!(0);
        const SIGNED: bool = SIGNED;
        fn p(n: u64) -> u64 {
            if n % 7 == 5 {
                (n % 5) + 1
            } else {
                0
            }
        }
        fn q(n: u64) -> u64 {
            4 * n + 3
        }
        fn neg(n: u64) -> bool {
            SIGNED && (n & 1 == 1)
        }
    }
    impl<const SIGNED: bool> EngelSeries for SparseSg<SIGNED> {
        no_tail!(0);
        const SIGNED: bool = SIGNED;
        fn p(n: u64) -> u64 {
            <Self as BBPSeries>::p(n)
        }
        fn q(n: u64) -> u64 {
            n + 2
        }
        fn neg(n: u64) -> bool {
            <Self as BBPSeries>::neg(n)
        }
    }
    impl<const SIGNED: bool> HyperSeries for SparseSg<SIGNED> {
        no_tail!(0);
        const SIGNED: bool = SIGNED;
        fn p(n: u64) -> u64 {
            <Self as BBPSeries>::p(n)
        }
        fn q(n: u64) -> u64 {
            2 * n + 3
        }
        fn r(n: u64) -> u64 {
            if n == 19 {
                0
            } else {
                2 * n + 1
            }
        }
        fn neg(n: u64) -> bool {
            <Self as BBPSeries>::neg(n)
        }
    }

    let cut = leaves(0, 2);
    let ctx = Shift(4);
    for (a, b) in [(0, 4), (0, 24), (3, 31)] {
        let wb = DynNodeBBP::<SparseSg<false>>::leaf(&ctx, a, b, true);
        let gb = bin_split_tree_at::<DynNodeBBP<SparseSg<false>>>(&ctx, a, b, true, cut);
        assert_eq!((gb.p, gb.q), (wb.p, wb.q));

        let wbs = DynNodeBBP::<SparseSg<true>>::leaf(&ctx, a, b, true);
        let gbs = bin_split_tree_at::<DynNodeBBP<SparseSg<true>>>(&ctx, a, b, true, cut);
        assert!(gbs.p == wbs.p && gbs.q == wbs.q && (gbs.p.is_empty() || gbs.neg == wbs.neg));

        let wes = DynNodeEngel::<SparseSg<true>>::leaf(&ctx, a, b, true);
        let ges = bin_split_tree_at::<DynNodeEngel<SparseSg<true>>>(&ctx, a, b, true, cut);
        assert!(ges.p == wes.p && ges.q == wes.q && (ges.p.is_empty() || ges.neg == wes.neg));

        for x in [&[1u64][..], &[0x9e37_79b9_7f4a_7c15, 5]] {
            let sh = if x.len() == 1 { 4 } else { 76 };
            let hctx = DynHyperCtx::new(x, sh);
            for last in [true, false] {
                let wh = DynNodeHyper::<SparseSg<true>>::leaf(&hctx, a, b, last);
                let gh = bin_split_tree_at::<DynNodeHyper<SparseSg<true>>>(&hctx, a, b, last, cut);
                assert!(
                    gh.p == wh.p
                        && gh.q == wh.q
                        && gh.r == wh.r
                        && (gh.p.is_empty() || gh.neg == wh.neg),
                    "SparseSg Hyper [{a},{b}) x={x:x?} last={last}"
                );
            }
        }
    }

    // 2. Verify `need_r = !last` skips final r(b - 1) update cleanly on 1-term and multi-term
    //    narrow & wide Hyper leaves (dyn + static, x == 1 and x != 1), including r(b - 2) == 0.
    struct ZeroAt<const Z: u64, const WIDE: bool>;
    impl<const Z: u64, const WIDE: bool> WideHyperSeries for ZeroAt<Z, WIDE> {
        no_tail!(0);
        fn p(n: u128) -> u128 {
            if WIDE {
                (1u128 << 65) + n + 1
            } else {
                n + 1
            }
        }
        fn q(n: u128) -> u128 {
            if WIDE {
                (1u128 << 66) + 2 * n + 3
            } else {
                2 * n + 3
            }
        }
        fn r(n: u128) -> u128 {
            if n == Z as u128 {
                0
            } else if WIDE {
                (1u128 << 65) + 2 * n + 1
            } else {
                2 * n + 1
            }
        }
    }
    fn check_zero_at<const Z: u64, const WIDE: bool>() {
        for x in [&[1u64][..], &[0x1234_5678, 3]] {
            let sh = if x.len() == 1 { 4 } else { 76 };
            let dctx = DynHyperCtx::new(x, sh);
            let sctx = StaticHyperCtx::<32>::new(x, sh);
            for b in [1u64, 2, 5, 8] {
                let d_last = DynNodeHyper::<ZeroAt<Z, WIDE>>::leaf(&dctx, 0, b, true);
                let d_mid = DynNodeHyper::<ZeroAt<Z, WIDE>>::leaf(&dctx, 0, b, false);
                assert_eq!((d_last.p, d_last.q, d_last.r), (d_mid.p, d_mid.q, None));
                let s_last = StaticNodeHyper::<32, ZeroAt<Z, WIDE>>::leaf(&sctx, 0, b, true);
                let s_mid = StaticNodeHyper::<32, ZeroAt<Z, WIDE>>::leaf(&sctx, 0, b, false);
                assert_eq!(s_last.ratio(&sctx), s_mid.ratio(&sctx));
            }
        }
    }
    check_zero_at::<0, false>();
    check_zero_at::<3, false>();
    check_zero_at::<7, false>();
    check_zero_at::<3, true>();
    check_zero_at::<7, true>();
}

// ─── OPT-CONSTS-01: 3-Hyper Machin-like ln 2 independent oracle tests ────────

fn fnv1a_limbs(limbs: &[u64]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &w in limbs {
        for b in w.to_le_bytes() {
            h = (h ^ b as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

// Independent Python oracle checkpoints for floor(ln(2) * 2^(64 * L)), generated via the
// unrelated Machin identity 14*atanh(1/31) + 10*atanh(1/49) + 6*atanh(1/161) and cross-checked
// against 2*atanh(1/3) and ln2.bin: (len, fnv1a_digest, lo_limb, hi_limb).
const LN2_ORACLE: [(usize, u64, u64, u64); 10] = [
    (
        1,
        0x19ba_c1e1_e169_5f7a,
        0xb172_17f7_d1cf_79ab,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        16,
        0xfe8f_5d75_ba28_6e26,
        0xda2d_97c5_0f3f_d5c6,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        64,
        0x686f_ee62_a4b3_a2e1,
        0x175e_b4af_c8da_add8,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        512,
        0x5645_b28a_f250_8914,
        0xe35d_ff88_651f_bb15,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        1024,
        0xd36f_828e_32f8_61f3,
        0x5239_eb60_1136_ca47,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        1025,
        0x55a3_31df_9827_505e,
        0x65ca_d7f6_37d4_3a58,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        1040,
        0x8694_be5f_1e6e_9a8a,
        0xaf83_1155_5e27_3aa2,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        1280,
        0xb8fb_4a5b_3eaf_5ffa,
        0xd121_e2fc_5fa5_bdb3,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        2048,
        0x3c05_885f_e310_4d94,
        0x0d69_672e_1fc5_8fb5,
        0xb172_17f7_d1cf_79ab,
    ),
    (
        4096,
        0x043d_e6bb_8e5c_88e3,
        0xa7c6_8c29_cf14_4bfe,
        0xb172_17f7_d1cf_79ab,
    ),
];

#[cfg(not(miri))]
#[test]
fn test_ln2_machin_matches_independent_oracle_to_4096_limbs() {
    let mut table = vec![0u64; LN2_LIMBS];
    ln2_dyn(&mut table);
    assert_eq!(fnv1a_limbs(&table), LN2_ORACLE[4].1, "ln2.bin oracle hash");

    // 1. Cold & incrementally extended `ln2_build` + `ln2_dyn` across all 10 checkpoints up to 4096 limbs.
    let mut inc_nodes = Ln2Nodes::default();
    let mut inc_buf = Vec::new();
    let mut full_4096 = vec![0u64; 4096];
    ln2_dyn(&mut full_4096);
    assert_eq!(
        fnv1a_limbs(&full_4096),
        LN2_ORACLE[9].1,
        "ln2_dyn 4096 oracle hash"
    );
    assert_eq!(&full_4096[4096 - LN2_LIMBS..], &table[..]);

    for &(len, want_hash, want_lo, want_hi) in &LN2_ORACLE {
        // `ln2_dyn`
        let mut dyn_out = vec![0u64; len];
        ln2_dyn(&mut dyn_out);
        assert_eq!(fnv1a_limbs(&dyn_out), want_hash, "ln2_dyn len={len}");
        assert_eq!(dyn_out[0], want_lo, "ln2_dyn lo len={len}");
        assert_eq!(dyn_out[len - 1], want_hi, "ln2_dyn hi len={len}");

        // Incrementally extended `ln2_build`
        ln2_build(&mut inc_nodes, &mut inc_buf, len + 1);
        assert_eq!(&inc_buf[1..], &dyn_out[..], "ln2_build inc len={len}");

        // Cold `ln2_build` (for representative sizes including past-table)
        if matches!(len, 1 | 16 | 64 | 512 | 1024 | 1025 | 1040 | 1280 | 2048) {
            let mut cold_buf = Vec::new();
            ln2_build(&mut Ln2Nodes::default(), &mut cold_buf, len + 1);
            assert_eq!(&cold_buf[1..], &dyn_out[..], "ln2_build cold len={len}");
        }
    }

    // 2. Static `ln2_static`, `ln2_static_sum`, and `ln2_static_unguarded` at small, table, and
    //    multi-thousand-limb past-table sizes (1, 16, 64, 512, 1024, 1025, 1040, 1280, 2048).
    std::thread::Builder::new()
        .stack_size(32 * 1024 * 1024)
        .spawn(move || {
            for &(len, want_hash, _, _) in &LN2_ORACLE[..9] {
                let want = &full_4096[4096 - len..];
                let mut sum_out = vec![0u64; len];
                ln2_static_sum::<2056>(&mut sum_out, 1).unwrap();
                assert_eq!(sum_out, want, "ln2_static_sum len={len}");
                assert_eq!(fnv1a_limbs(&sum_out), want_hash);

                let mut st_out = vec![0u64; len];
                ln2_static::<2056>(&mut st_out).unwrap();
                assert_eq!(st_out, want, "ln2_static len={len}");

                let mut ung_out = vec![0u64; len];
                ln2_static_unguarded::<2056>(&mut ung_out).unwrap();
                if len <= LN2_LIMBS {
                    assert_eq!(ung_out, want, "ln2_static_unguarded table len={len}");
                } else {
                    // Past table: unguarded sums C0 + S1 - S2 + S3 with no guard limb (<= 3 ULPs).
                    let (mut hi, lo) = if ung_out.iter().rev().le(want.iter().rev()) {
                        (want.to_vec(), &ung_out[..])
                    } else {
                        (ung_out.clone(), want)
                    };
                    let borrow = sub_buf(&mut hi, lo);
                    assert!(
                        !borrow && hi[0] <= 3 && hi[1..].iter().all(|&l| l == 0),
                        "ln2_static_unguarded len={len} out of 3-ulp bound: diff={hi:#x?}"
                    );
                }
            }

            // Also verify tight-N 4096-limb static build (`N = 4100`, `out.len() = 4096`, `len = 4097`, `len + 2 = 4099 <= 4100`).
            let mut st_4096 = vec![0u64; 4096];
            ln2_static::<4100>(&mut st_4096).unwrap();
            assert_eq!(st_4096, full_4096, "ln2_static 4096 limbs");
        })
        .unwrap()
        .join()
        .unwrap();
}

// Fast Miri-safe static ln2 & pi test exercising tight N, table hits, unguarded sums, and errors.
#[test]
fn test_ln2_static_miri() {
    let mut table16 = [0u64; 16];
    ln2_static::<4>(&mut table16).unwrap();
    assert_eq!(fnv1a_limbs(&table16), LN2_ORACLE[1].1);
    let mut table16_ung = [0u64; 16];
    ln2_static_unguarded::<4>(&mut table16_ung).unwrap();
    assert_eq!(table16_ung, table16);

    for l in 1..=4usize {
        let mut out = vec![0xdead_beef_u64; l];
        ln2_static_sum::<8>(&mut out, 1).unwrap();
        assert_eq!(&out[..], &table16[16 - l..], "ln2_static_sum len={l}");

        let mut ung = vec![0xdead_beef_u64; l];
        ln2_static_sum::<8>(&mut ung, 0).unwrap();
        let want = &table16[16 - l..];
        let (mut hi, lo) = if ung.iter().rev().le(want.iter().rev()) {
            (want.to_vec(), &ung[..])
        } else {
            (ung.clone(), want)
        };
        let borrow = sub_buf(&mut hi, lo);
        assert!(!borrow && hi[0] <= 3 && hi[1..].iter().all(|&x| x == 0));
    }

    // Tight capacity: N = 5, len = 3 (out = 2, guard = 1) succeeds; out = 3 fails cleanly.
    let mut tight = [0u64; 2];
    ln2_static_sum::<5>(&mut tight, 1).unwrap();
    assert_eq!(&tight[..], &table16[14..]);
    let mut untouched = [0xaaaa_u64; 3];
    assert_eq!(
        ln2_static_sum::<5>(&mut untouched, 1),
        Err(CapacityError { min_n: 6 })
    );
    assert!(untouched.iter().all(|&x| x == 0xaaaa));
}
