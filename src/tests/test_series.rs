use super::exact_fraction;
use crate::utils::consts::{Ln2S, Pi};
use crate::utils::mul::mul_work;
use crate::utils::series::*;
use crate::utils::trans::{ATanh, Exp};
use crate::utils::utils::{add_buf, buf_len, cmp_buf, sub_buf};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use std::cmp::Ordering;

const ALGS: [SeriesAlg; 3] = [SeriesAlg::Horner, SeriesAlg::Rect, SeriesAlg::BinSplit];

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

fn mag(n: u64) -> u64 {
    n.wrapping_mul(7919) % 1000 + 1
}

fn negative(n: u64) -> bool {
    n.wrapping_mul(0x9e37_79b9_7f4a_7c15) >> 63 == 1
}

// Signed series whose partial sums change sign, with |S| < 1 from k >= 3.
struct SgBbp;
impl BBPSeries for SgBbp {
    no_tail!(1);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        mag(n)
    }
    fn q(n: u64) -> u64 {
        mag(n) + 1 + n % 2
    }
    fn neg(n: u64) -> bool {
        negative(n)
    }
}

struct SgEngel;
impl EngelSeries for SgEngel {
    no_tail!(1);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        mag(n) % 7
    }
    fn q(n: u64) -> u64 {
        n + 1
    }
    fn neg(n: u64) -> bool {
        n % 2 == 1
    }
}

// r(n) <= q(n), as Horner needs.
struct SgHyp;
impl HyperSeries for SgHyp {
    no_tail!(0);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        mag(n) % 5
    }
    fn q(n: u64) -> u64 {
        n + 3
    }
    fn r(n: u64) -> u64 {
        n + 2
    }
    fn neg(n: u64) -> bool {
        negative(n)
    }
}

// Wide denominators are supported by Horner; r(n) > q(n) still is not.
struct WideQ;
impl WideBBPSeries for WideQ {
    no_tail!(1);
    fn p(_: u128) -> u128 {
        1
    }
    fn q(n: u128) -> u128 {
        (1 << 70) + n
    }
}

struct RBig;
impl HyperSeries for RBig {
    no_tail!(0);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n + 1
    }
    fn r(n: u64) -> u64 {
        n + 2
    }
}

// The exact sum's out from a dynamic node's exact P and Q, and its sign.
type Want = (Vec<u64>, bool);

fn finalize_shift(k: u64, a: u64, b: u64, zeros: usize) -> i64 {
    (k * (b - a)) as i64 - 64 * zeros as i64
}

fn want_bbp<S: WideBBPSeries>(k: u64, a: u64, b: u64, zeros: usize, len: usize) -> Want {
    let n = bin_split::<DynNodeBBP<S>>(&Shift(k), a, b);
    let neg = S::SIGNED && n.neg && !n.p.is_empty();
    (
        exact_fraction(&n.p, &n.q, finalize_shift(k, a, b, zeros), len),
        neg,
    )
}

fn want_engel<S: WideEngelSeries>(k: u64, a: u64, b: u64, zeros: usize, len: usize) -> Want {
    let n = bin_split::<DynNodeEngel<S>>(&Shift(k), a, b);
    let neg = S::SIGNED && n.neg && !n.p.is_empty();
    (
        exact_fraction(&n.p, &n.q, finalize_shift(k, a, b, zeros), len),
        neg,
    )
}

fn want_hyper<S: WideHyperSeries>(
    ctx: &DynHyperCtx,
    a: u64,
    b: u64,
    zeros: usize,
    len: usize,
) -> Want {
    let n = bin_split::<DynNodeHyper<S>>(ctx, a, b);
    let neg = S::SIGNED && n.neg && !n.p.is_empty();
    let shift = finalize_shift(ctx.shift, a, b, zeros);
    (exact_fraction(&n.p, &n.q, shift, len), neg)
}

// Whether x <= 1.
fn tiny(x: &[u64]) -> bool {
    buf_len(x) <= 1 && x.first().map_or(true, |&l| l <= 1)
}

// got is within one unit of want's last limb, with want's sign unless want is that small.
fn assert_close(got: &[u64], got_neg: bool, (want, want_neg): &Want, what: &str) {
    let (mut hi, lo) = match cmp_buf(got, want) {
        Ordering::Less => (want.clone(), got),
        _ => (got.to_vec(), &want[..]),
    };
    sub_buf(&mut hi, lo);
    assert!(
        tiny(&hi),
        "{what}: off by more than one\n got {got:x?}\nwant {want:x?}"
    );
    assert!(tiny(want) || got_neg == *want_neg, "{what}: sign");
}

fn elig(horner: bool, rect: bool) -> Eligible {
    Eligible { horner, rect }
}

// Every eligible algorithm, forced, and series_eval's own pick against want. Returns the
// eligibility.
fn check_algs<N>(
    ctx: &N::Ctx,
    (a, b): (u64, u64),
    zeros: usize,
    want: &Want,
    what: &str,
) -> Eligible
where
    N: SeriesNode,
    N::Ctx: Sync,
{
    let len = want.0.len();
    let ok = N::eligible(ctx, a, b, len, zeros);
    for alg in ALGS.into_iter().filter(|&alg| ok.allows(alg)) {
        let mut out = vec![0; len];
        let neg = series_eval_at::<N>(ctx, a, b, zeros, &mut out, alg);
        assert_close(&out, neg, want, &format!("{what} {alg:?}"));
    }
    let mut out = vec![0; len];
    let neg = series_eval_range::<N>(ctx, a, b, zeros, &mut out);
    assert_close(&out, neg, want, &format!("{what} series_eval"));
    ok
}

// x of exactly bits bits.
fn rand_x(bits: u64, rng: &mut StdRng) -> Vec<u64> {
    let len = bits.div_ceil(64) as usize;
    let mut x: Vec<u64> = (0..len).map(|_| rng.gen()).collect();
    let top = bits - 64 * (len as u64 - 1);
    x[len - 1] = (x[len - 1] >> (64 - top)) | 1 << (top - 1);
    x
}

// S < 2^(1 - k) for these BBP and Engel shapes, so (k - 1) / 64 limbs are zero.
fn shift_shapes() -> impl Iterator<Item = (u64, usize, u64, usize)> {
    [1, 3, 8, 63, 64, 65, 130, 200].into_iter().flat_map(|k| {
        [1, 2, 3, 5, 8].into_iter().flat_map(move |len| {
            [1, 2, 7, 40, 300].into_iter().flat_map(move |t| {
                let z = ((k - 1) / 64) as usize;
                [(k, len, t, 0), (k, len, t, z)]
            })
        })
    })
}

#[test]
fn test_horner_bbp_matches_exact() {
    for (k, len, t, zeros) in shift_shapes() {
        let what = format!("k {k} len {len} t {t} zeros {zeros}");
        let want = want_bbp::<BbpLin>(k, 1, 1 + t, zeros, len);
        let ok = check_algs::<DynNodeBBP<BbpLin>>(&Shift(k), (1, 1 + t), zeros, &want, &what);
        assert_eq!(ok, elig(true, false), "{what}");
        let want = want_bbp::<BbpQuad>(k, 1, 1 + t, zeros, len);
        check_algs::<DynNodeBBP<BbpQuad>>(&Shift(k), (1, 1 + t), zeros, &want, &what);
        let want = want_bbp::<ATanh>(k, 1, 1 + t, zeros, len);
        check_algs::<DynNodeBBP<ATanh>>(&Shift(k), (1, 1 + t), zeros, &want, &what);
    }
}

#[test]
fn test_horner_engel_matches_exact() {
    for (k, len, t, zeros) in shift_shapes() {
        let what = format!("k {k} len {len} t {t} zeros {zeros}");
        let want = want_engel::<Exp>(k, 1, 1 + t, zeros, len);
        let ok = check_algs::<DynNodeEngel<Exp>>(&Shift(k), (1, 1 + t), zeros, &want, &what);
        assert_eq!(ok, elig(true, false), "{what}");
        let want = want_engel::<EngelFact>(k, 2, 2 + t, zeros, len);
        check_algs::<DynNodeEngel<EngelFact>>(&Shift(k), (2, 2 + t), zeros, &want, &what);
    }
}

#[test]
fn test_horner_hyper_x1_matches_exact() {
    for (k, len, t, zeros) in shift_shapes() {
        let what = format!("k {k} len {len} t {t} zeros {zeros}");
        let ctx = DynHyperCtx::new_shift(k);
        let want = want_hyper::<Hyp>(&ctx, 0, t, zeros, len);
        let ok = check_algs::<DynNodeHyper<Hyp>>(&ctx, (0, t), zeros, &want, &what);
        assert_eq!(ok, elig(true, false), "{what}");
        let want = want_hyper::<ATanh>(&ctx, 1, 1 + t, zeros, len);
        check_algs::<DynNodeHyper<ATanh>>(&ctx, (1, 1 + t), zeros, &want, &what);
    }
}

// x of 1 to 4 limbs, with y = x 2^-k below 2^-extra, so S < 2^(1 - extra).
fn x_shapes(rng: &mut StdRng) -> Vec<(Vec<u64>, u64, usize, u64, usize)> {
    let mut shapes = Vec::new();
    for bits in [1, 2, 40, 64, 65, 128, 190, 256] {
        for extra in [1, 5, 64, 130] {
            for len in [1, 2, 5] {
                for t in [1, 2, 7, 30] {
                    let x = rand_x(bits, rng);
                    let z = ((extra - 1) / 64) as usize;
                    shapes.push((x.clone(), bits + extra, len, t, 0));
                    shapes.push((x, bits + extra, len, t, z));
                }
            }
        }
    }
    shapes
}

#[test]
fn test_horner_and_rect_hyper_x_match_exact() {
    let mut rng = StdRng::seed_from_u64(11);
    for (x, k, len, t, zeros) in x_shapes(&mut rng) {
        let what = format!("x {} limbs k {k} len {len} t {t} zeros {zeros}", x.len());
        let ctx = DynHyperCtx::new(&x, k);
        let want = want_hyper::<Exp>(&ctx, 1, 1 + t, zeros, len);
        let ok = check_algs::<DynNodeHyper<Exp>>(&ctx, (1, 1 + t), zeros, &want, &what);
        assert_eq!(ok, elig(true, x.len() >= 2), "{what}");
        let want = want_hyper::<ATanh>(&ctx, 1, 1 + t, zeros, len);
        check_algs::<DynNodeHyper<ATanh>>(&ctx, (1, 1 + t), zeros, &want, &what);
    }
}

// Every block length from 1 to t, including blocks that don't divide t.
#[test]
fn test_rect_every_block_length() {
    let mut rng = StdRng::seed_from_u64(12);
    for (bits, extra, len, t) in [
        (128, 1, 3, 20),
        (190, 5, 2, 13),
        (256, 64, 5, 9),
        (65, 3, 1, 25),
    ] {
        let x = rand_x(bits, &mut rng);
        let ctx = DynHyperCtx::new(&x, bits + extra);
        let want = want_hyper::<Exp>(&ctx, 1, 1 + t, 0, len);
        let swant = want_hyper::<SgHyp>(&ctx, 0, t, 0, len);
        for m in 1..=t as usize {
            let what = format!("x {bits} bits extra {extra} len {len} t {t} m {m}");
            let mut out = vec![0; len];
            let neg = rect_dyn_m::<Exp>(&ctx, 1, 1 + t, 0, &mut out, m);
            assert_close(&out, neg, &want, &what);
            let neg = rect_dyn_m::<SgHyp>(&ctx, 0, t, 0, &mut out, m);
            assert_close(&out, neg, &swant, &format!("{what} signed"));
        }
    }
}

// The ladder of block lengths a dynamic rect's network picks among: round(sqrt 2^i) for i from 0
// to 20 (sqrt 2 rounds to 1 again, so 20 rungs), and for every
// range the rungs under its terms and the first at or past them, which runs at the terms (one
// block). Every length a range allows is one it can run, in order, the last the range itself
// while the ladder reaches it.
#[test]
fn test_rect_ladder() {
    let mut want: Vec<usize> = (0..=20)
        .map(|i| 2f64.sqrt().powi(i).round() as usize)
        .collect();
    want.dedup();
    assert_eq!(RECT_LADDER.to_vec(), want);
    assert_eq!(
        (rect_rungs(1), rect_rungs(2), rect_rungs(3), rect_rungs(5)),
        (1, 2, 3, 5)
    );
    assert_eq!(
        (rect_rungs(1024), rect_rungs(1025), rect_rungs(u64::MAX)),
        (20, 20, 20)
    );
    for terms in (1..=1100).chain([5000, u64::MAX]) {
        let n = rect_rungs(terms);
        let lens: Vec<usize> = (0..n).map(|i| rect_rung_len(i, terms)).collect();
        assert!(
            lens.windows(2).all(|w| w[0] < w[1]),
            "terms {terms}: {lens:?}"
        );
        assert!(
            lens.iter().all(|&m| m >= 1 && m as u64 <= terms),
            "terms {terms}: {lens:?}"
        );
        assert_eq!(lens[n - 1] as u64, terms.min(1024), "terms {terms}");
    }
}

// Rect at frames where its dynamic powers come from rounds on the batch (past the dispatcher's
// floor, found with its predicate), against the exact sum: block lengths whose rounds are of two,
// three and four powers and whose last is of each size, and a block that doesn't divide t. An x
// of the frame's length (every power a window), a third of it (the first rounds' outputs exact,
// the later ones windows), zero low limbs and zero limbs inside (the limbs a round's operands
// leave out), all ones (the transforms' worst digits) and a lone top bit (powers of one limb).
#[test]
fn test_rect_rounds_match_exact() {
    use crate::utils::mul::batch_floored;
    let mut rng = StdRng::seed_from_u64(2026);
    let Some(floor) = (2..=300).find(|&l| !batch_floored(l, 2, 5) && !batch_floored(l, 4, 9))
    else {
        return;
    };
    let len = floor + 11;
    let p = len + 3;
    let rand = |n: usize, rng: &mut StdRng| -> Vec<u64> {
        let mut x: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        x[n - 1] |= 1 << 63;
        x
    };
    let mut holes = rand(p / 2, &mut rng);
    holes[..p / 6].fill(0);
    holes[p / 4] = 0;
    let mut bit = vec![0; p / 3];
    bit[p / 3 - 1] = 1 << 63;
    let xs = [
        rand(p, &mut rng),
        rand(p / 3 + 1, &mut rng),
        rand(p + 7, &mut rng),
        holes,
        vec![u64::MAX; p / 2 + 1],
        bit,
    ];
    for (i, x) in xs.iter().enumerate() {
        let bits = 64 * x.len() as u64;
        for (extra, t) in [(64, 18), (3, 13)] {
            let ctx = DynHyperCtx::new(x, bits + extra);
            let want = want_hyper::<Exp>(&ctx, 1, 1 + t, 0, len);
            let swant = want_hyper::<SgHyp>(&ctx, 0, t, 0, len);
            for m in [2, 3, 4, 5, 7, 8, 9, 11, 12, 13, 16, 17, 18]
                .into_iter()
                .filter(|&m| m as u64 <= t)
            {
                let what = format!(
                    "x {i} of {} limbs, extra {extra}, len {len}, t {t}, m {m}",
                    x.len()
                );
                let mut out = vec![0; len];
                let neg = rect_dyn_m::<Exp>(&ctx, 1, 1 + t, 0, &mut out, m);
                assert_close(&out, neg, &want, &what);
                let neg = rect_dyn_m::<SgHyp>(&ctx, 0, t, 0, &mut out, m);
                assert_close(&out, neg, &swant, &format!("{what} signed"));
            }
        }
    }
}

#[test]
fn test_horner_signed_matches_exact() {
    let mut rng = StdRng::seed_from_u64(13);
    for k in [3, 8, 64, 100] {
        for len in [1, 2, 4] {
            for t in [1, 2, 9, 50] {
                let what = format!("k {k} len {len} t {t}");
                let want = want_bbp::<SgBbp>(k, 1, 1 + t, 0, len);
                check_algs::<DynNodeBBP<SgBbp>>(&Shift(k), (1, 1 + t), 0, &want, &what);
                let want = want_engel::<SgEngel>(k, 1, 1 + t, 0, len);
                check_algs::<DynNodeEngel<SgEngel>>(&Shift(k), (1, 1 + t), 0, &want, &what);
                let ctx = DynHyperCtx::new_shift(k);
                let want = want_hyper::<SgHyp>(&ctx, 0, t, 0, len);
                check_algs::<DynNodeHyper<SgHyp>>(&ctx, (0, t), 0, &want, &what);
                for bits in [30, 128] {
                    let x = rand_x(bits, &mut rng);
                    let ctx = DynHyperCtx::new(&x, bits + k);
                    let want = want_hyper::<SgHyp>(&ctx, 0, t, 0, len);
                    let what = format!("{what} x {bits} bits");
                    check_algs::<DynNodeHyper<SgHyp>>(&ctx, (0, t), 0, &want, &what);
                }
            }
        }
    }
}

// The typed entry, by its own pick and every eligible algorithm forced, against want, the
// exact sum of the range its tail bound gives.
fn check_typed<C: Series>(ctx: &C, want: &Want, what: &str) {
    let (len, zeros) = (want.0.len(), ctx.zeros());
    let (a, b) = ctx.range(64 * (len + zeros) as u64);
    let ok = C::Dyn::eligible(&ctx.dyn_ctx(), a, b, len, zeros);
    let mut out = vec![0; len];
    let (neg, z) = series_eval_dyn(ctx, &mut out);
    assert_eq!(z, zeros, "{what}");
    assert_close(&out, neg, want, &format!("{what} series_eval_dyn"));
    for alg in ALGS.into_iter().filter(|&alg| ok.allows(alg)) {
        let (neg, _) = series_eval_dyn_at(ctx, &mut out, alg);
        assert_close(&out, neg, want, &format!("{what} {alg:?}"));
    }
}

// exp's and ln's own series shapes in a w-limb frame, through the contexts trans.rs builds.
#[test]
fn test_series_eval_exp_ln_shapes() {
    let mut rng = StdRng::seed_from_u64(14);
    for w in [1, 2, 4, 8, 16, 40] {
        let bits = 64 * w as u64;
        // exp's top bit, an Engel series at its exact shift.
        for k in [1, 2, 25, 64, 65, 100] {
            let ctx = Engel::<Exp>::new(k);
            let (zeros, (a, b)) = (ctx.zeros(), ctx.range(bits));
            if zeros >= w {
                continue;
            }
            let what = format!("exp top w {w} k {k}");
            let want = want_engel::<Exp>(k, a, b, zeros, w - zeros);
            check_algs::<DynNodeEngel<Exp>>(&Shift(k), (a, b), zeros, &want, &what);
            check_typed(&ctx, &want, &what);
        }
        // exp's chunks: width bits at offset t, a Hyper series in x 2^-(t + width).
        for (t, width) in [(1, 16), (17, 32), (49, 64), (113, 128), (241, 256)] {
            let x = odd_x(width, &mut rng);
            let ctx = Hyper::<Exp>::new(&x, t + width).unwrap();
            let (zeros, (a, b)) = (ctx.zeros(), ctx.range(bits));
            if zeros >= w {
                continue;
            }
            let dctx = DynHyperCtx::new(&x, t + width);
            let what = format!("exp chunk w {w} t {t} width {width}");
            let want = want_hyper::<Exp>(&dctx, a, b, zeros, w - zeros);
            check_algs::<DynNodeHyper<Exp>>(&dctx, (a, b), zeros, &want, &what);
            check_typed(&ctx, &want, &what);
        }
        // ln's chunks: BBP ATanh at shift 2k when the chunk is a single bit, otherwise Hyper
        // in A^2 for an odd A of a_bits bits.
        for lead in [1, 3, 20, 40, 70] {
            let ctx = Bbp::<ATanh>::new(2 * lead);
            let (zeros, (a, b)) = (ctx.zeros(), ctx.range(bits));
            if zeros < w {
                let what = format!("ln top w {w} lead {lead}");
                let want = want_bbp::<ATanh>(2 * lead, a, b, zeros, w - zeros);
                check_algs::<DynNodeBBP<ATanh>>(&Shift(2 * lead), (a, b), zeros, &want, &what);
                check_typed(&ctx, &want, &what);
            }
            for a_bits in [2, 40, 130] {
                let k = 2 * (lead + a_bits);
                let a2 = super::mul_ref(&odd_x(a_bits, &mut rng), &odd_x(a_bits, &mut rng));
                let ctx = Hyper::<ATanh>::new(&a2, k).unwrap();
                let (zeros, (a, b)) = (ctx.zeros(), ctx.range(bits));
                if zeros >= w {
                    continue;
                }
                let dctx = DynHyperCtx::new(&a2, k);
                let what = format!("ln chunk w {w} lead {lead} A {a_bits} bits");
                let want = want_hyper::<ATanh>(&dctx, a, b, zeros, w - zeros);
                check_algs::<DynNodeHyper<ATanh>>(&dctx, (a, b), zeros, &want, &what);
                check_typed(&ctx, &want, &what);
            }
        }
    }
}

#[test]
fn test_series_eligibility_edges() {
    // Wide denominators now allow Horner; r(n) > q(n) still requires bin_split.
    let want = {
        let n = bin_split::<DynNodeBBP<WideQ>>(&Shift(3), 1, 20);
        (
            exact_fraction(&n.p, &n.q, finalize_shift(3, 1, 20, 0), 3),
            false,
        )
    };
    let ok = check_algs::<DynNodeBBP<WideQ>>(&Shift(3), (1, 20), 0, &want, "wide q");
    assert_eq!(ok, elig(true, false));
    let ctx = DynHyperCtx::new_shift(4);
    let want = want_hyper::<RBig>(&ctx, 0, 20, 0, 3);
    assert_eq!(
        check_algs::<DynNodeHyper<RBig>>(&ctx, (0, 20), 0, &want, "r > q"),
        elig(false, false)
    );

    // Only Hyper kinds have a rect kernel.
    assert!(!DynNodeBBP::<BbpLin>::RECT && !StaticNodeEngel::<8, Exp>::RECT);
    assert!(DynNodeHyper::<Exp>::RECT && StaticNodeHyper::<8, Exp>::RECT);

    // k below bits(x) leaves no shift for x'.
    let x = [u64::MAX, 7];
    let ok = DynNodeHyper::<Exp>::eligible(&DynHyperCtx::new(&x, 66), 1, 10, 2, 0);
    assert_eq!(ok, elig(false, false));
    let ok = DynNodeHyper::<Exp>::eligible(&DynHyperCtx::new(&x, 67), 1, 10, 2, 0);
    assert_eq!(ok, elig(true, true));

    // A static accumulator needs out.len() + 3 limbs.
    assert_eq!(
        StaticNodeEngel::<8, Exp>::eligible(&Shift(5), 1, 10, 5, 0),
        elig(true, false)
    );
    assert_eq!(
        StaticNodeEngel::<8, Exp>::eligible(&Shift(5), 1, 10, 6, 0),
        elig(false, false)
    );
    let ctx = StaticHyperCtx::<8>::new(&x, 70);
    assert_eq!(
        StaticNodeHyper::<8, Exp>::eligible(&ctx, 1, 10, 6, 0),
        elig(false, false)
    );
}

#[test]
#[should_panic(expected = "can't sum this range")]
fn test_series_eval_at_rejects_ineligible() {
    let mut out = [0; 2];
    series_eval_at::<DynNodeHyper<RBig>>(
        &DynHyperCtx::new_shift(3),
        1,
        20,
        0,
        &mut out,
        SeriesAlg::Horner,
    );
}

fn static_suite<const N: usize>() {
    let mut rng = StdRng::seed_from_u64(15 + N as u64);
    let lens = [1, N / 2, N - 3]
        .into_iter()
        .filter(|&l| l >= 1 && l + 3 <= N);
    for len in lens {
        for (k, t) in [(1, 30), (8, 200), (65, 5), (130, 40)] {
            let what = format!("N {N} len {len} k {k} t {t}");
            let zeros = ((k - 1) / 64) as usize;
            let want = want_bbp::<BbpQuad>(k, 1, 1 + t, zeros, len);
            let ok =
                check_algs::<StaticNodeBBP<N, BbpQuad>>(&Shift(k), (1, 1 + t), zeros, &want, &what);
            assert_eq!(ok, elig(true, false), "{what}");
            let want = want_engel::<Exp>(k, 1, 1 + t, zeros, len);
            check_algs::<StaticNodeEngel<N, Exp>>(&Shift(k), (1, 1 + t), zeros, &want, &what);
            let want = want_engel::<SgEngel>(k.max(3), 1, 1 + t, 0, len);
            check_algs::<StaticNodeEngel<N, SgEngel>>(
                &Shift(k.max(3)),
                (1, 1 + t),
                0,
                &want,
                &what,
            );
            let (dctx, sctx) = (DynHyperCtx::new_shift(k), StaticHyperCtx::<N>::new(&[1], k));
            let want = want_hyper::<Hyp>(&dctx, 0, t, zeros, len);
            check_algs::<StaticNodeHyper<N, Hyp>>(&sctx, (0, t), zeros, &want, &what);
        }
        for bits in [40, 64, 128, 190]
            .into_iter()
            .filter(|&b| b <= 64 * N as u64)
        {
            for t in [1, 9, 40] {
                let x = rand_x(bits, &mut rng);
                let k = bits + 3;
                let (dctx, sctx) = (DynHyperCtx::new(&x, k), StaticHyperCtx::<N>::new(&x, k));
                let what = format!("N {N} len {len} x {bits} bits t {t}");
                let want = want_hyper::<Exp>(&dctx, 1, 1 + t, 0, len);
                let ok = check_algs::<StaticNodeHyper<N, Exp>>(&sctx, (1, 1 + t), 0, &want, &what);
                assert_eq!(ok, elig(true, x.len() >= 2), "{what}");
                let want = want_hyper::<SgHyp>(&dctx, 0, t, 0, len);
                check_algs::<StaticNodeHyper<N, SgHyp>>(&sctx, (0, t), 0, &want, &what);
            }
        }
    }
}

#[test]
fn test_static_series_match_exact() {
    static_suite::<4>();
    static_suite::<8>();
    static_suite::<16>();
    static_suite::<64>();
}

// Includes u64/u128 boundaries, mixed widths, zero terms, and two-limb carries.
struct WideTerms<const SIGNED: bool>;
fn wide_coeffs(n: u128) -> (u128, u128, u128) {
    let m = u64::MAX as u128;
    match n % 8 {
        0 => (0, u128::MAX, 1),
        1 => (m, m, m),
        2 => (m + 1, m + 1, m + 1),
        3 => (m + 2, m + 20, m + 8),
        4 => (u128::MAX - 1, u128::MAX, u128::MAX),
        5 => ((1 << 127) + 3, u128::MAX, (1 << 127) + 5),
        6 => (1, (1 << 70) + 1, 1),
        _ => ((1 << 90) + 9, (1 << 90) + 17, 1),
    }
}

macro_rules! wide_terms {
    ($trait:ident $(, $r:ident)?) => {
        impl<const SIGNED: bool> $trait for WideTerms<SIGNED> {
            const SIGNED: bool = SIGNED;
            no_tail!(0);
            fn p(n: u128) -> u128 { wide_coeffs(n).0 }
            fn q(n: u128) -> u128 { wide_coeffs(n).1 }
            $(fn $r(n: u128) -> u128 { wide_coeffs(n).2 })?
            fn neg(n: u128) -> bool { SIGNED && negative(n as u64) }
        }
    };
}
wide_terms!(WideBBPSeries);
wide_terms!(WideEngelSeries);
wide_terms!(WideHyperSeries, r);

fn wide_dynamic_suite<const SIGNED: bool>() {
    let mut rng = StdRng::seed_from_u64(91);
    for k in [3, 63, 64, 65, 130, 200] {
        for len in [1, 2, 5] {
            for (a, t) in [(1, 1), (2, 1), (4, 1), (0, 9), (3, 40)] {
                for zeros in [0, ((k - 1) / 64) as usize] {
                    let b = a + t;
                    let what =
                        format!("wide signed {SIGNED} k {k} len {len} [{a},{b}) zeros {zeros}");
                    let want = want_bbp::<WideTerms<SIGNED>>(k, a, b, zeros, len);
                    assert_eq!(
                        check_algs::<DynNodeBBP<WideTerms<SIGNED>>>(
                            &Shift(k),
                            (a, b),
                            zeros,
                            &want,
                            &what
                        ),
                        elig(true, false)
                    );
                    let want = want_engel::<WideTerms<SIGNED>>(k, a, b, zeros, len);
                    assert_eq!(
                        check_algs::<DynNodeEngel<WideTerms<SIGNED>>>(
                            &Shift(k),
                            (a, b),
                            zeros,
                            &want,
                            &what
                        ),
                        elig(true, false)
                    );
                    for x in [vec![1], rand_x(64, &mut rng), rand_x(128, &mut rng)] {
                        let bits = 64 * (x.len() as u64 - 1)
                            + (64 - x.last().unwrap().leading_zeros()) as u64;
                        let shift = if x == [1] { k } else { k + bits };
                        let ctx = DynHyperCtx::new(&x, shift);
                        let want = want_hyper::<WideTerms<SIGNED>>(&ctx, a, b, zeros, len);
                        let narrow = a == 1 && t == 1;
                        assert_eq!(
                            check_algs::<DynNodeHyper<WideTerms<SIGNED>>>(
                                &ctx,
                                (a, b),
                                zeros,
                                &want,
                                &what
                            ),
                            elig(true, narrow && x.len() >= 2)
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_wide_horner_matches_exact() {
    wide_dynamic_suite::<false>();
    wide_dynamic_suite::<true>();
}

fn wide_static_suite<const N: usize>() {
    let mut rng = StdRng::seed_from_u64(92 + N as u64);
    for len in [1, N - 4, N - 3] {
        let ok = elig(len + 4 <= N, false);
        for (k, a, b) in [(3, 0, 9), (65, 2, 19), (200, 4, 44)] {
            let zeros = ((k - 1) / 64) as usize;
            let what = format!("wide static N {N} len {len} k {k}");
            let want = want_bbp::<WideTerms<true>>(k, a, b, zeros, len);
            assert_eq!(
                check_algs::<StaticNodeBBP<N, WideTerms<true>>>(
                    &Shift(k),
                    (a, b),
                    zeros,
                    &want,
                    &what
                ),
                ok
            );
            let want = want_engel::<WideTerms<true>>(k, a, b, zeros, len);
            assert_eq!(
                check_algs::<StaticNodeEngel<N, WideTerms<true>>>(
                    &Shift(k),
                    (a, b),
                    zeros,
                    &want,
                    &what
                ),
                ok
            );
            for x in [vec![1], rand_x(128, &mut rng)] {
                let shift = k + if x.len() == 1 { 0 } else { 128 };
                let ctx = StaticHyperCtx::<N>::new(&x, shift);
                let want =
                    want_hyper::<WideTerms<true>>(&DynHyperCtx::new(&x, shift), a, b, zeros, len);
                assert_eq!(
                    check_algs::<StaticNodeHyper<N, WideTerms<true>>>(
                        &ctx,
                        (a, b),
                        zeros,
                        &want,
                        &what
                    ),
                    ok
                );
            }
        }
    }
}

#[test]
fn test_wide_horner_static_capacity() {
    wide_static_suite::<5>();
    wide_static_suite::<8>();
    wide_static_suite::<16>();
    wide_static_suite::<64>();

    // A range of a wide trait whose values fit u64 keeps narrow capacity and rect.
    let ctx = StaticHyperCtx::<8>::new(&[7, 3], 70);
    assert_eq!(
        StaticNodeHyper::<8, WideTerms<false>>::eligible(&ctx, 1, 2, 5, 0),
        elig(true, true)
    );
    assert_eq!(
        StaticNodeHyper::<8, WideTerms<false>>::eligible(&ctx, 1, 3, 5, 0),
        elig(false, false)
    );
    assert_eq!(
        StaticNodeHyper::<8, WideTerms<false>>::eligible(&ctx, 1, 3, 4, 0),
        elig(true, false)
    );
}

// A full u128 numerator with a narrow denominator exercises div_prim2's fallback and
// negative frame offsets that still leave significant bits of the numerator.
struct WideNumerator;
impl WideBBPSeries for WideNumerator {
    no_tail!(7);
    fn p(_: u128) -> u128 {
        u128::MAX
    }
    fn q(_: u128) -> u128 {
        1
    }
}
impl WideEngelSeries for WideNumerator {
    no_tail!(7);
    fn p(_: u128) -> u128 {
        u128::MAX
    }
    fn q(_: u128) -> u128 {
        1
    }
}
impl WideHyperSeries for WideNumerator {
    no_tail!(7);
    fn p(_: u128) -> u128 {
        u128::MAX
    }
    fn q(_: u128) -> u128 {
        1
    }
    fn r(_: u128) -> u128 {
        1
    }
}

#[test]
fn test_wide_horner_numerator_offsets() {
    for k in [129, 130, 191, 192, 193, 255, 256, 257] {
        for len in [1, 2, 4] {
            let zeros = ((k - 129) / 64) as usize;
            let what = format!("wide numerator k {k} len {len} zeros {zeros}");
            let want = want_bbp::<WideNumerator>(k, 7, 12, zeros, len);
            check_algs::<DynNodeBBP<WideNumerator>>(&Shift(k), (7, 12), zeros, &want, &what);
            check_algs::<StaticNodeBBP<8, WideNumerator>>(&Shift(k), (7, 12), zeros, &want, &what);
            let want = want_engel::<WideNumerator>(k, 7, 12, zeros, len);
            check_algs::<DynNodeEngel<WideNumerator>>(&Shift(k), (7, 12), zeros, &want, &what);
            check_algs::<StaticNodeEngel<8, WideNumerator>>(
                &Shift(k),
                (7, 12),
                zeros,
                &want,
                &what,
            );
            let ctx = DynHyperCtx::new(&[7, 3], k + 66);
            let want = want_hyper::<WideNumerator>(&ctx, 7, 12, zeros, len);
            check_algs::<DynNodeHyper<WideNumerator>>(&ctx, (7, 12), zeros, &want, &what);
            check_algs::<StaticNodeHyper<8, WideNumerator>>(
                &StaticHyperCtx::new(&[7, 3], k + 66),
                (7, 12),
                zeros,
                &want,
                &what,
            );
        }
    }
}

struct ZeroR;
impl WideHyperSeries for ZeroR {
    no_tail!(0);
    fn p(n: u128) -> u128 {
        u128::MAX - n
    }
    fn q(_: u128) -> u128 {
        u128::MAX
    }
    fn r(_: u128) -> u128 {
        0
    }
}

#[test]
fn test_wide_horner_zero_multiplier() {
    for x in [vec![1], vec![7, 3]] {
        let k = if x.len() == 1 { 3 } else { 69 };
        let dctx = DynHyperCtx::new(&x, k);
        let sctx = StaticHyperCtx::<8>::new(&x, k);
        let want = want_hyper::<ZeroR>(&dctx, 0, 20, 0, 4);
        let mut out = [u64::MAX; 4];
        let neg =
            series_eval_at::<DynNodeHyper<ZeroR>>(&dctx, 0, 20, 0, &mut out, SeriesAlg::Horner);
        assert_close(&out, neg, &want, "wide zero r dyn");
        // Force Horner independently of static binary splitting's zero-product merges.
        let neg = series_eval_at::<StaticNodeHyper<8, ZeroR>>(
            &sctx,
            0,
            20,
            0,
            &mut out,
            SeriesAlg::Horner,
        );
        assert_close(&out, neg, &want, "wide zero r static");
    }
}

struct Cancel;
impl WideBBPSeries for Cancel {
    no_tail!(0);
    const SIGNED: bool = true;
    fn p(_: u128) -> u128 {
        u128::MAX
    }
    fn q(_: u128) -> u128 {
        u128::MAX
    }
    fn neg(n: u128) -> bool {
        n % 2 == 0
    }
}
impl WideEngelSeries for Cancel {
    no_tail!(0);
    const SIGNED: bool = true;
    fn p(n: u128) -> u128 {
        if n % 2 == 0 {
            1
        } else {
            u128::MAX
        }
    }
    fn q(_: u128) -> u128 {
        u128::MAX
    }
    fn neg(n: u128) -> bool {
        n % 2 == 0
    }
}
impl WideHyperSeries for Cancel {
    no_tail!(0);
    const SIGNED: bool = true;
    fn p(_: u128) -> u128 {
        u128::MAX
    }
    fn q(_: u128) -> u128 {
        u128::MAX
    }
    fn r(_: u128) -> u128 {
        u128::MAX
    }
    fn neg(n: u128) -> bool {
        n % 2 == 0
    }
}

#[test]
fn test_wide_horner_exact_cancellation() {
    // Each pair cancels exactly even though its individual terms are large.
    // Use separate outputs so every kernel also has to overwrite a nonzero buffer.
    macro_rules! check_zero {
        ($node:ty, $ctx:expr) => {{
            let mut got = [u64::MAX; 4];
            let neg = series_eval_at::<$node>(&$ctx, 0, 2, 0, &mut got, SeriesAlg::Horner);
            assert_eq!(got, [0; 4]);
            assert!(!neg);
        }};
    }
    check_zero!(DynNodeBBP<Cancel>, Shift(0));
    check_zero!(StaticNodeBBP<8, Cancel>, Shift(0));
    check_zero!(DynNodeEngel<Cancel>, Shift(0));
    check_zero!(StaticNodeEngel<8, Cancel>, Shift(0));
    check_zero!(DynNodeHyper<Cancel>, DynHyperCtx::new_shift(0));
    check_zero!(StaticNodeHyper<8, Cancel>, StaticHyperCtx::new(&[1], 0));
}

// Larger product backends and the block sizes used by cutoff tuning must preserve the
// same error bound as the small, exhaustive tests above.
#[test]
fn test_series_large_precision_and_blocks() {
    let mut rng = StdRng::seed_from_u64(1831);
    for len in [63, 129, 257, 513, 1024] {
        let t = 4 * len as u64 + 3;
        let want = want_bbp::<BbpQuad>(8, 3, 3 + t, 0, len);
        check_algs::<DynNodeBBP<BbpQuad>>(&Shift(8), (3, 3 + t), 0, &want, "large BBP");
        let want = want_engel::<Exp>(1, 1, 1 + t / 4, 0, len);
        check_algs::<DynNodeEngel<Exp>>(&Shift(1), (1, 1 + t / 4), 0, &want, "large Engel");
        let x = rand_x(128, &mut rng);
        let ctx = DynHyperCtx::new(&x, 131);
        let want = want_hyper::<Exp>(&ctx, 1, 258, 0, len);
        check_algs::<DynNodeHyper<Exp>>(&ctx, (1, 258), 0, &want, "large Hyper");
    }
    let x = rand_x(128, &mut rng);
    let dctx = DynHyperCtx::new(&x, 258);
    let sctx = StaticHyperCtx::<132>::new(&x, 258);
    let want = want_hyper::<SgHyp>(&dctx, 3, 102, 2, 129);
    for m in 1..=16 {
        let mut out = vec![0; 129];
        let sign = rect_static_m::<132, SgHyp>(&sctx, 3, 102, 2, &mut out, m);
        assert_close(&out, sign, &want, &format!("static m={m}"));
        let sign = rect_dyn_m::<SgHyp>(&dctx, 3, 102, 2, &mut out, m);
        assert_close(&out, sign, &want, &format!("dynamic m={m}"));
    }
}

#[test]
fn test_series_large_static_capacity() {
    let want = want_bbp::<WideTerms<true>>(8, 3, 131, 0, 128);
    let ctx = Shift(8);
    check_algs::<StaticNodeBBP<132, WideTerms<true>>>(&ctx, (3, 131), 0, &want, "wide fits");
    let ok = check_algs::<StaticNodeBBP<131, WideTerms<true>>>(
        &ctx,
        (3, 131),
        0,
        &want,
        "wide capacity fallback",
    );
    assert!(!ok.horner);
    let want = want_bbp::<BbpQuad>(8, 3, 513, 0, 129);
    check_algs::<StaticNodeBBP<132, BbpQuad>>(&ctx, (3, 513), 0, &want, "tight narrow");
    check_algs::<StaticNodeBBP<512, BbpQuad>>(&ctx, (3, 513), 0, &want, "oversized narrow");
}

// Horner divides once per group of terms whose ∏q(n) fits 64 or 128 bits. q(n) = 2^SH + 2n + 1
// puts group boundaries at every size: dozens of terms (SH = 1, up to GROUP_MAX), several,
// two (SH = 31, 42, 63), one (SH = 64, 100). BIG_P's 2^60 p(n) ends groups by the weight
// bound p Q < 2^128 instead, and r(n) <= q(n) differs from q(n) by n mod 3.
struct Grp<const SH: u32, const BIG_P: bool, const SIGNED: bool>;
fn grp_coeffs<const SH: u32, const BIG_P: bool>(n: u128) -> (u128, u128, u128) {
    let q = (1 << SH) + 2 * n + 1;
    let p = if BIG_P { (1 << 60) + n } else { n % 5 };
    (p, q, q - n % 3)
}
macro_rules! grp_terms {
    ($trait:ident $(, $r:ident)?) => {
        impl<const SH: u32, const BIG_P: bool, const SIGNED: bool> $trait
            for Grp<SH, BIG_P, SIGNED>
        {
            const SIGNED: bool = SIGNED;
            no_tail!(0);
            fn p(n: u128) -> u128 { grp_coeffs::<SH, BIG_P>(n).0 }
            fn q(n: u128) -> u128 { grp_coeffs::<SH, BIG_P>(n).1 }
            $(fn $r(n: u128) -> u128 { grp_coeffs::<SH, BIG_P>(n).2 })?
            fn neg(n: u128) -> bool { SIGNED && negative(n as u64) }
        }
    };
}
grp_terms!(WideBBPSeries);
grp_terms!(WideEngelSeries);
grp_terms!(WideHyperSeries, r);

// q(n) = n^2 + 1 grows from 2 bits to 17 over the range, so group sizes shrink as n falls.
struct Growing;
impl HyperSeries for Growing {
    no_tail!(1);
    fn p(n: u64) -> u64 {
        n % 7 + 1
    }
    fn q(n: u64) -> u64 {
        n * n + 1
    }
    fn r(n: u64) -> u64 {
        n * n + 1 - n % 2
    }
}
impl BBPSeries for Growing {
    no_tail!(1);
    fn p(n: u64) -> u64 {
        n % 7 + 1
    }
    fn q(n: u64) -> u64 {
        n * n + 1
    }
}
impl EngelSeries for Growing {
    no_tail!(1);
    fn p(n: u64) -> u64 {
        n % 7 + 1
    }
    fn q(n: u64) -> u64 {
        n * n + 1
    }
}

// Dynamic and static (N from len + 3, the narrow bound and its 64-bit group budget, to roomy
// N with the 128-bit budget) BBP, Engel and Hyper, with x = 1, one limb and two limbs.
fn group_suite<T, const N: usize>(rng: &mut StdRng, (k, zeros): (u64, usize), what: &str)
where
    T: WideBBPSeries + WideEngelSeries + WideHyperSeries,
{
    for len in [1, 2, 5].into_iter().filter(|&l| l + 3 <= N) {
        for (a, t) in [(1, 1), (0, 7), (3, 40), (1, 300)] {
            let b = a + t;
            let what = format!("{what} N {N} k {k} len {len} [{a},{b}) zeros {zeros}");
            let want = want_bbp::<T>(k, a, b, zeros, len);
            check_algs::<DynNodeBBP<T>>(&Shift(k), (a, b), zeros, &want, &what);
            check_algs::<StaticNodeBBP<N, T>>(&Shift(k), (a, b), zeros, &want, &what);
            let want = want_engel::<T>(k, a, b, zeros, len);
            check_algs::<DynNodeEngel<T>>(&Shift(k), (a, b), zeros, &want, &what);
            check_algs::<StaticNodeEngel<N, T>>(&Shift(k), (a, b), zeros, &want, &what);
            for bits in [0, 40, 128] {
                let x = if bits == 0 {
                    vec![1]
                } else {
                    rand_x(bits, rng)
                };
                let shift = k + bits;
                let dctx = DynHyperCtx::new(&x, shift);
                let sctx = StaticHyperCtx::<N>::new(&x, shift);
                let want = want_hyper::<T>(&dctx, a, b, zeros, len);
                let what = format!("{what} x {bits} bits");
                check_algs::<DynNodeHyper<T>>(&dctx, (a, b), zeros, &want, &what);
                check_algs::<StaticNodeHyper<N, T>>(&sctx, (a, b), zeros, &want, &what);
            }
        }
    }
}

fn group_shapes<const SH: u32, const BIG_P: bool, const SIGNED: bool>(rng: &mut StdRng) {
    // S < 2^(-64 zeros): p(n) / q(n) 2^-k stays below it for these k.
    let shapes: &[(u64, usize)] = if BIG_P {
        &[(66, 0), (200, 2)]
    } else {
        &[(3, 0), (64, 0), (130, 2)]
    };
    let what = format!("SH {SH} big p {BIG_P} signed {SIGNED}");
    for &shape in shapes {
        group_suite::<Grp<SH, BIG_P, SIGNED>, 4>(rng, shape, &what);
        group_suite::<Grp<SH, BIG_P, SIGNED>, 8>(rng, shape, &what);
        group_suite::<Grp<SH, BIG_P, SIGNED>, 9>(rng, shape, &what);
        group_suite::<Grp<SH, BIG_P, SIGNED>, 64>(rng, shape, &what);
    }
}

#[test]
fn test_horner_group_boundaries() {
    let mut rng = StdRng::seed_from_u64(2001);
    group_shapes::<1, false, false>(&mut rng);
    group_shapes::<1, false, true>(&mut rng);
    group_shapes::<31, false, false>(&mut rng);
    group_shapes::<42, false, true>(&mut rng);
    group_shapes::<63, false, false>(&mut rng);
    group_shapes::<64, false, true>(&mut rng);
    group_shapes::<100, false, false>(&mut rng);
    group_shapes::<1, true, false>(&mut rng);
    group_shapes::<20, true, true>(&mut rng);
    group_shapes::<64, true, false>(&mut rng);
}

#[test]
fn test_horner_growing_groups() {
    let mut rng = StdRng::seed_from_u64(2002);
    for (k, zeros) in [(3, 0), (64, 0), (130, 2)] {
        for len in [1, 3, 8] {
            let (a, b) = (1, 1 + 700);
            let what = format!("growing k {k} len {len} zeros {zeros}");
            let want = want_bbp::<Growing>(k, a, b, zeros, len);
            check_algs::<DynNodeBBP<Growing>>(&Shift(k), (a, b), zeros, &want, &what);
            check_algs::<StaticNodeBBP<12, Growing>>(&Shift(k), (a, b), zeros, &want, &what);
            let want = want_engel::<Growing>(k, a, b, zeros, len);
            check_algs::<DynNodeEngel<Growing>>(&Shift(k), (a, b), zeros, &want, &what);
            for bits in [0, 64, 190] {
                let x = if bits == 0 {
                    vec![1]
                } else {
                    rand_x(bits, &mut rng)
                };
                let ctx = DynHyperCtx::new(&x, k + bits);
                let want = want_hyper::<Growing>(&ctx, a, b, zeros, len);
                let what = format!("{what} x {bits} bits");
                check_algs::<DynNodeHyper<Growing>>(&ctx, (a, b), zeros, &want, &what);
                let sctx = StaticHyperCtx::<12>::new(&x, k + bits);
                check_algs::<StaticNodeHyper<12, Growing>>(&sctx, (a, b), zeros, &want, &what);
            }
        }
    }
}

// Rect skips its powers' zero low limbs. x with zero low limbs, or zero limbs inside, gives
// powers whose zero counts differ from the plain padding, at every block length.
#[test]
fn test_rect_zero_limb_powers() {
    let mut rng = StdRng::seed_from_u64(2003);
    let top = |rng: &mut StdRng| rng.gen::<u64>() | 1 << 63;
    let xs = [
        vec![0, 0, top(&mut rng)],
        vec![0, top(&mut rng)],
        vec![5, 0, 0, top(&mut rng)],
        vec![0, rng.gen(), 0, top(&mut rng)],
        vec![0, 0, 0, 0, 0, 1 << 63],
    ];
    for x in xs {
        let bits = 64 * x.len() as u64;
        for (extra, len, t) in [(1, 3, 20), (5, 2, 13), (64, 5, 9), (3, 12, 30)] {
            let dctx = DynHyperCtx::new(&x, bits + extra);
            let sctx = StaticHyperCtx::<16>::new(&x, bits + extra);
            let want = want_hyper::<Exp>(&dctx, 1, 1 + t, 0, len);
            let swant = want_hyper::<SgHyp>(&dctx, 0, t, 0, len);
            for m in 1..=t as usize {
                let what = format!("x {x:x?} extra {extra} len {len} t {t} m {m}");
                let mut out = vec![0; len];
                let neg = rect_dyn_m::<Exp>(&dctx, 1, 1 + t, 0, &mut out, m);
                assert_close(&out, neg, &want, &what);
                let neg = rect_dyn_m::<SgHyp>(&dctx, 0, t, 0, &mut out, m);
                assert_close(&out, neg, &swant, &format!("{what} signed"));
                if m <= 16 && len + 3 <= 16 {
                    let neg = rect_static_m::<16, Exp>(&sctx, 1, 1 + t, 0, &mut out, m);
                    assert_close(&out, neg, &want, &format!("{what} static"));
                    let neg = rect_static_m::<16, SgHyp>(&sctx, 0, t, 0, &mut out, m);
                    assert_close(&out, neg, &swant, &format!("{what} static signed"));
                }
            }
        }
    }
}

#[test]
fn test_mul_work_continuous() {
    // Each tier's scale comes from the crossover that selects it, so the work never jumps
    // where the multiplier switches algorithms: neighbors differ by about their sizes.
    // mul_work follows mul_static's tiers alone since 2026-11-11 (dynamic nodes price their
    // products by MulEq).
    {
        let stat = true;
        let near = |a: (usize, usize), b: (usize, usize), grow: f64| {
            let r = mul_work(b.0, b.1) / mul_work(a.0, a.1);
            assert!(
                (0.85..=grow * 1.1).contains(&r),
                "mul_work {a:?} -> {b:?} (static {stat}): {r}"
            );
        };
        for l in [4, 40, 64, 100, 130, 200, 400, 1000, 3000, 10000] {
            for s in 3..l {
                near((l, s), (l, s + 1), (s + 1) as f64 / s as f64);
            }
        }
        for s in [3, 16, 52, 63, 64, 100, 200, 1000] {
            for l in s..8 * s + 64 {
                near((l, s), (l + 1, s), (l + 1) as f64 / l as f64);
            }
        }
    }
}

fn check_costs(costs: Costs, ok: Eligible, max_m: u64, what: &str) {
    for ns in ALGS.iter().filter_map(|&alg| costs.of(alg)) {
        assert!(ns.is_finite() && ns > 0.0, "{what}: {costs:?}");
    }
    assert_eq!(costs.horner.is_some(), ok.horner, "{what}");
    assert_eq!(costs.rect.is_some(), ok.rect, "{what}");
    assert!(ok.allows(costs.pick()), "{what}: picked {:?}", costs.pick());
    if let Some((m, _)) = costs.rect {
        assert!(
            m >= 1 && m as u64 <= max_m,
            "{what}: block length {m} of {max_m}"
        );
    }
}

fn check_node_costs<N: SeriesNode>(ctx: &N::Ctx, max_m: u64, what: &str) {
    let ranges = [(0, 1), (1, 2), (1, 17), (3, 300), (5, 3000)];
    for (a, b) in ranges {
        for len in [1, 2, 5, 64, 1000] {
            for zeros in [0, 3, 50] {
                let ok = N::eligible(ctx, a, b, len, zeros);
                let what = format!("{what} [{a}, {b}) len {len} zeros {zeros}");
                // A static node's model; a dynamic node has none (its pick and rect's length are
                // networks').
                let costs = (!N::TABLED).then(|| N::costs(ctx, a, b, len, zeros, None));
                if let Some(costs) = costs {
                    check_costs(costs, ok, max_m.min(b - a), &what);
                }
                // horner_first skips the model, only for ranges Horner can sum, and only for a
                // node with no table (a dynamic node reads the small-series table there).
                let first = N::horner_first(ctx, a, b, len, zeros);
                assert!((!first || ok.horner) && !(first && N::TABLED), "{what}");
                // Past it a dynamic node's network picks among what can sum the range, on the
                // pool the call is on; a static node takes its model's least prediction.
                let (alg, m) = N::decide(ctx, a, b, len, zeros);
                assert!(ok.allows(alg), "{what}: decided {alg:?}");
                assert!(
                    alg != SeriesAlg::Rect || m.is_some_and(|m| m >= 1 && m as u64 <= b - a),
                    "{what}: rect at {m:?}"
                );
                if N::TABLED {
                    let s = N::shape(ctx, a, b, len, zeros);
                    let (net, len_net) = (
                        crate::tuning::k::series::pick_net(),
                        crate::tuning::k::rect_len::net(),
                    );
                    assert_eq!(
                        (alg, m),
                        s.decide_at(ok, net, len_net, rayon::current_num_threads()),
                        "{what}"
                    );
                } else {
                    assert_eq!(alg, costs.unwrap().pick(), "{what}");
                }
                // The small-series table is read ahead of both, and only ever names an
                // algorithm that can sum the range.
                let small = N::small(ctx, a, b, len, zeros);
                assert!(
                    small.map_or(true, |(alg, m)| ok.allows(alg)
                        && (alg == SeriesAlg::Rect) == m.is_some()),
                    "{what}: {small:?}"
                );
                let want = small.map_or(if first { SeriesAlg::Horner } else { alg }, |s| s.0);
                assert_eq!(N::dispatch(ctx, a, b, len, zeros), want, "{what}");
                if ok.rect && !N::TABLED {
                    for m in [1, max_m.min(b - a)] {
                        let at = N::costs(ctx, a, b, len, zeros, Some(m as usize));
                        assert_eq!(at.rect.unwrap().0, m as usize, "{what}");
                        check_costs(at, ok, max_m.min(b - a), &what);
                    }
                }
            }
        }
    }
}

// The small-series table's layout: a frame's bucket and the frames it holds, a range's class,
// and a lookup at an explicit table (a pick, the equations past the extent or the buckets, and
// nothing for a class the table's last row doesn't reach).
#[test]
fn test_small_series_table_layout() {
    use crate::tuning::resolve::row_index;
    use crate::tuning::table::Table2;
    // Buckets by octaves to 65535 limbs: every frame is in exactly the bucket whose span holds
    // it, and a class's `SMALL_ROWS` keys hold them all.
    assert_eq!(small_frame(0), None);
    assert_eq!(small_frame(65536), None);
    let mut last = 0;
    for len in 1..65536 {
        let b = small_frame(len).unwrap();
        let (lo, hi) = small_frame_span(b);
        assert!(
            lo <= len && len <= hi && b < SMALL_ROWS && (b == last || b == last + 1),
            "frame {len}: bucket {b} holds {lo}-{hi}"
        );
        last = b;
    }
    assert_eq!(
        (
            small_frame(1),
            small_frame(3),
            small_frame(5),
            small_frame(6),
            small_frame(11),
            small_frame(12),
            small_frame(255)
        ),
        (
            Some(0),
            Some(1),
            Some(2),
            Some(2),
            Some(3),
            Some(3),
            Some(7)
        )
    );
    assert_eq!(
        (
            small_frame(256),
            small_frame(511),
            small_frame(512),
            small_frame(65535)
        ),
        (Some(8), Some(8), Some(9), Some(SMALL_ROWS - 1))
    );
    assert_eq!(
        (
            small_frame_span(5),
            small_frame_span(8),
            small_frame_span(15)
        ),
        ((32, 63), (256, 511), (32768, 65535))
    );
    // A class is the kind alone: the family and x's width, whatever q's and r's sizes; none
    // past 64 bits, which the table doesn't hold.
    assert_eq!(small_class(0, 1, 0), Some(0));
    assert_eq!(small_class(0, 8, 0), small_class(0, 64, 0));
    assert_eq!(
        small_class(2, 8, 1),
        small_class(2, 40, 5),
        "neither q's size nor an r past 1 is in the class"
    );
    assert_ne!(small_class(1, 8, 0), small_class(2, 8, 1));
    assert_eq!(small_class(1, 65, 0), None);
    assert_eq!(small_class(2, 8, 70), None);
    let kinds: Vec<usize> = [
        0u64, 2, 16, 17, 64, 65, 128, 129, 256, 1024, 1025, 2048, 2049,
    ]
    .iter()
    .map(|&b| small_kind_hyper(b))
    .collect();
    // No x, an x to a limb, of 2 limbs, of 3 to 16, of 17 to 32, and of more.
    assert_eq!(kinds, [2, 3, 3, 3, 3, 4, 4, 5, 5, 5, 6, 6, 7]);
    assert!(SMALL_KINDS == 8 && small_class(SMALL_KINDS - 1, 64, 64) == Some(SMALL_KINDS - 1));
    // A table by hand: class 3 at frames of 4-7 limbs runs Horner to 9 terms, binary splitting
    // from 10 and leaves 200 and more to the equations; at 8 limbs and up, rect from 3 terms.
    let key =
        |class: usize, frame: usize| (class * SMALL_ROWS + small_frame(frame).unwrap()) as u32;
    let t: &'static [u32] = Box::leak(Box::new([
        key(3, 4),
        1,
        0,
        key(3, 4),
        10,
        2,
        key(3, 4),
        200,
        3,
        key(3, 8),
        1,
        3,
        key(3, 8),
        3,
        1,
    ]));
    let table = Table2 {
        t,
        rows: Box::leak(row_index(t).into_boxed_slice()),
    };
    assert_eq!(small_pick(&table, 3, 4, 1), Some(SeriesAlg::Horner));
    assert_eq!(small_pick(&table, 3, 5, 9), Some(SeriesAlg::Horner));
    assert_eq!(small_pick(&table, 3, 5, 10), Some(SeriesAlg::BinSplit));
    assert_eq!(small_pick(&table, 3, 4, 199), Some(SeriesAlg::BinSplit));
    assert_eq!(small_pick(&table, 3, 7, 200), None, "past the extent");
    assert_eq!(small_pick(&table, 3, 8, 2), None);
    assert_eq!(small_pick(&table, 3, 15, 1 << 40), Some(SeriesAlg::Rect));
    assert_eq!(
        small_pick(&table, 3, 200, 5),
        Some(SeriesAlg::Rect),
        "a frame past the last row reads it"
    );
    assert_eq!(
        small_pick(&table, 3, 65536, 5),
        None,
        "a frame past the buckets"
    );
    assert_eq!(
        small_pick(&table, 2, 4, 5),
        Some(SeriesAlg::Horner),
        "below the first row: its first pick"
    );
    // The default table hands everything to the equations.
    let none = Table2 {
        t: &[0, 0, 3],
        rows: &[0],
    };
    assert!((0..SMALL_KINDS).all(|c| [1, 30, 255, 4000]
        .iter()
        .all(|&f| small_pick(&none, c, f, 7).is_none())));
    // The live table through a node: its class, and a pick the range's own eligibility allows.
    type N = DynNodeHyper<Exp>;
    let ctx = DynHyperCtx::new(&[0x1234_5678], 80);
    assert_eq!(
        N::small_class(&ctx, 1, 20),
        small_class(small_kind_hyper(29), 4, 1)
    );
    assert_eq!(
        <DynNodeBBP<ATanh> as SeriesNode>::small_class(&Shift(9), 1, 20),
        small_class(0, 5, 0)
    );
    assert_eq!(
        <StaticNodeHyper<16, Exp> as SeriesNode>::small_class(
            &StaticHyperCtx::<16>::new(&[5], 80),
            1,
            20
        ),
        None
    );
    if let Some((alg, m)) = N::small(&ctx, 1, 20, 3, 0) {
        assert!(
            N::eligible(&ctx, 1, 20, 3, 0).allows(alg) && (alg == SeriesAlg::Rect) == m.is_some()
        );
        assert_eq!(N::dispatch(&ctx, 1, 20, 3, 0), alg);
    }
}

// A shape's two ratios and its network inputs; a dynamic node's decision at explicit weights
// (the pick is always an algorithm that can sum the range); and that rect at the block length
// the decision gives sums the range.
#[test]
fn test_shape_inputs_and_the_networks_pick() {
    type N = DynNodeHyper<Exp>;
    // An x of 40 limbs a bit below its shift, 300 terms into a 50-limb frame: an argument
    // nothing has reduced.
    let mut x = super::rand_vec(40, 0x5e71e5);
    x[39] |= 1 << 63;
    x[0] |= 1;
    let ctx = DynHyperCtx::new(&x, 64 * 40 + 1);
    let (a, b, len) = (1, 301, 50);
    let ok = N::eligible(&ctx, a, b, len, 0);
    assert!(ok.horner && ok.rect);
    let s = N::shape(&ctx, a, b, len, 0);
    // rho: x's 2560 bits over the frame's 3200 a term of 300. beta: the tree's P, 300 terms of
    // the shift's 2561 bits and q's, over the frame.
    assert!(
        (s.rho() - 240.0).abs() < 1e-9 && s.x_limbs() == 40,
        "{}",
        s.rho()
    );
    assert!((240.0..250.0).contains(&s.beta()), "{}", s.beta());
    let (none, horner) = (
        Eligible {
            horner: false,
            rect: false,
        },
        Eligible {
            horner: true,
            rect: false,
        },
    );
    // An x of one limb has no rho to speak of, and a narrow tree no beta.
    let narrow = N::shape(&DynHyperCtx::new(&[5], 3000), 1, 4, 200, 0);
    assert!(
        narrow.rho() < 0.01 && narrow.beta() < 1.0,
        "{} {}",
        narrow.rho(),
        narrow.beta()
    );

    // A network's inputs: named, grouped in order, and the shape's own numbers.
    assert_eq!(
        Shape::INPUT_GROUPS.iter().map(|g| g.1).sum::<usize>(),
        Shape::INPUTS.len()
    );
    let at = |name: &str| Shape::INPUTS.iter().position(|&n| n == name).unwrap();
    let (one, eight) = (s.inputs(1), s.inputs(8));
    assert_eq!(
        (one[at("bbp")], one[at("engel")], one[at("hyper")]),
        (0.0, 0.0, 1.0)
    );
    // 300 terms, 50 limbs, an x of 40: sizes as plog2(v + 1).
    assert_eq!(one[at("terms")], 8.0 + 45.0 / 256.0);
    assert_eq!(one[at("len")], 5.0 + 19.0 / 32.0);
    assert_eq!(one[at("x_limbs")], 5.0 + 9.0 / 32.0);
    assert_eq!(one[at("len_octave")], 18.0 / 32.0);
    // The thread count is the last, and the only one a pool changes.
    assert_eq!((one[at("threads")], eight[at("threads")]), (0.0, 3.0));
    assert_eq!(one[..25], eight[..25]);

    // decide_at: a network's pick among what can sum the range. At weights made by hand, a
    // bias alone picks its algorithm where that can run and never where it can't, at any
    // thread count; rect comes with a block length within the range, and nothing else with one.
    let biased = |(i, h, o): (u16, u16, u16), k: usize| {
        let weights = crate::tuning::schema_types::net_len(i, h, o);
        let mut w = vec![0f32; weights];
        w[weights - o as usize + k] = 1.0;
        w
    };
    let bias = |k: usize| biased(crate::tuning::schema::SERIES_NET, k);
    let len_net = crate::tuning::k::rect_len::net();
    for (k, alg) in ALGS.into_iter().enumerate() {
        for threads in [1, 8] {
            let (got, m) = s.decide_at(ok, &bias(k), len_net, threads);
            assert_eq!((got, m.is_some()), (alg, alg == SeriesAlg::Rect), "{alg:?}");
            assert_eq!(
                s.decide_at(none, &bias(k), len_net, threads),
                (SeriesAlg::BinSplit, None)
            );
            let got = s.decide_at(horner, &bias(k), len_net, threads).0;
            assert_eq!(
                got,
                if alg == SeriesAlg::Rect {
                    SeriesAlg::Horner
                } else {
                    alg
                },
                "rect can't run: the first that can"
            );
        }
    }
    // Weights that overflow every logit still pick an algorithm that can run.
    let weights = bias(0).len();
    assert!(none.allows(s.decide_at(none, &vec![f32::MAX; weights], len_net, 8).0));

    // rect_len_at: the length network's rung among those 300 terms allow (16 under 300, and the
    // 17th, 362, which runs at 300: one block). A bias alone picks its rung where the range
    // allows it, and the first (length 1) where it doesn't; decide_at's length is rect_len_at's
    // from the same inputs.
    assert_eq!(rect_rungs(300), 17);
    for (k, &rung) in RECT_LADDER.iter().enumerate() {
        let w = biased(crate::tuning::schema::RECT_LEN_NET, k);
        for threads in [1, 8] {
            let want = if k < 17 { rung.min(300) } else { 1 };
            assert_eq!(s.rect_len_at(&w, threads), want, "rung {k}");
            assert_eq!(
                s.decide_at(ok, &bias(1), &w, threads),
                (SeriesAlg::Rect, Some(want)),
                "rung {k}"
            );
        }
    }
    let (ri, rh, ro) = crate::tuning::schema::RECT_LEN_NET;
    let wild = vec![f32::MAX; crate::tuning::schema_types::net_len(ri, rh, ro)];
    assert!((1..=300).contains(&s.rect_len_at(&wild, 8)));
    let m = s
        .decide_at(ok, &bias(1), len_net, 1)
        .1
        .expect("rect's block length");
    assert_eq!(m, s.rect_len_at(len_net, 1));
    // The live dispatch is `decide_at` under the live networks on this pool, past the table.
    let live = s.decide_at(
        ok,
        crate::tuning::k::series::pick_net(),
        len_net,
        rayon::current_num_threads(),
    );
    assert_eq!(N::decide(&ctx, a, b, len, 0), live);
    if live.0 == SeriesAlg::Rect {
        assert_eq!(
            live.1,
            Some(s.rect_len_at(len_net, rayon::current_num_threads()))
        );
    }
    if N::small(&ctx, a, b, len, 0).is_none() {
        assert_eq!(N::dispatch(&ctx, a, b, len, 0), live.0);
    }
    // Rect at that block length against binary splitting, within a unit of the last limb.
    let (mut by_rect, mut by_tree) = (vec![0u64; len], vec![0u64; len]);
    N::rect(&ctx, a, b, 0, &mut by_rect, Some(m));
    series_eval_at::<N>(&ctx, a, b, 0, &mut by_tree, SeriesAlg::BinSplit);
    let (hi, lo) = if cmp_buf(&by_rect, &by_tree) == Ordering::Less {
        (&by_tree, &by_rect)
    } else {
        (&by_rect, &by_tree)
    };
    let mut d = hi.clone();
    sub_buf(&mut d, lo);
    assert!(
        buf_len(&d) <= 1 && d[0] <= 1,
        "rect at m = {m} is {} units off",
        d[0]
    );
}

fn static_costs<const N: usize>(x: &[u64]) {
    // len up to N - 3 and N - 4, the narrow and wide Horner bounds, and past them.
    for k in [0, 1, 8, 130] {
        check_node_costs::<StaticNodeBBP<N, BbpLin>>(&Shift(k), 16, "static bbp");
        check_node_costs::<StaticNodeBBP<N, WideQ>>(&Shift(k), 16, "static wide bbp");
        check_node_costs::<StaticNodeEngel<N, Exp>>(&Shift(k), 16, "static engel");
    }
    let ctx = StaticHyperCtx::<N>::new(&[1], 5);
    check_node_costs::<StaticNodeHyper<N, Hyp>>(&ctx, 16, "static hyper x = 1");
    let ctx = StaticHyperCtx::<N>::new(x, 64 * x.len() as u64 + 3);
    check_node_costs::<StaticNodeHyper<N, Exp>>(&ctx, 16, "static hyper x");
}

#[test]
fn test_series_costs_edges() {
    let mut rng = StdRng::seed_from_u64(91);
    for k in [0, 1, 8, 130] {
        check_node_costs::<DynNodeBBP<BbpLin>>(&Shift(k), u64::MAX, "bbp");
        check_node_costs::<DynNodeBBP<SgBbp>>(&Shift(k), u64::MAX, "signed bbp");
        check_node_costs::<DynNodeBBP<WideQ>>(&Shift(k), u64::MAX, "wide bbp");
        check_node_costs::<DynNodeEngel<Exp>>(&Shift(k), u64::MAX, "engel");
        let ctx = DynHyperCtx::new_shift(k);
        check_node_costs::<DynNodeHyper<Hyp>>(&ctx, u64::MAX, "hyper x = 1");
        check_node_costs::<DynNodeHyper<RBig>>(&ctx, u64::MAX, "hyper r > q");
        check_node_costs::<DynNodeHyper<WideTerms<true>>>(&ctx, u64::MAX, "wide hyper");
    }
    for xl in [1, 2, 3, 256] {
        let x = rand_x(64 * xl as u64, &mut rng);
        for k in [64 * xl as u64, 64 * xl as u64 + 7, 64 * xl as u64 + 4000] {
            let ctx = DynHyperCtx::new(&x, k);
            check_node_costs::<DynNodeHyper<Exp>>(&ctx, u64::MAX, "hyper x");
        }
        // k below bits(x): bin_split only.
        let ctx = DynHyperCtx::new(&x, 64 * xl as u64 - 1);
        check_node_costs::<DynNodeHyper<Exp>>(&ctx, u64::MAX, "hyper k < bits(x)");
    }
    let x = rand_x(128, &mut rng);
    static_costs::<4>(&x[..1]);
    static_costs::<8>(&x);
    static_costs::<67>(&x);
    static_costs::<68>(&x);
}

// Rect's powers x'^1..x'^m at a frame of p limbs, from each kernel: the chain (`rect_powers`)
// on the dynamic high product and on the static one, and the rounds on the batch
// (`rect_powers_dyn`, which is the chain under the batch dispatcher's floor). Each power against x^k from schoolbook products at the frame:
// never above it and at most k units under it (a step loses under a unit, and a power from a
// round the sum of its two operands' losses and a unit), exact while it is short of the frame,
// with zs its zero low limbs. x short enough that every power stays short, a third of the
// frame, the frame's length, and longer than the frame (its top limbs are x'); all ones and a
// lone top bit; block lengths whose last round is one, three and four powers; frames on each
// side of the floor, found with its predicate.
#[test]
fn test_rect_powers_match_exact_powers() {
    use super::rand_vec;
    use crate::utils::mul::{batch_floored, hi_mul_dyn, hi_mul_static, mul_buf};
    use crate::utils::series::{rect_powers, rect_powers_dyn};
    use crate::utils::utils::trim_lz;
    let exact = |x: &[u64], k: usize, p: usize| {
        let mut pow = x.to_vec();
        for _ in 1..k {
            let mut next = vec![0; pow.len() + x.len()];
            mul_buf(&pow, x, &mut next);
            pow = next;
        }
        // x^k B^(p - x.len() k): its top p limbs, or all of it above the limbs it leaves zero.
        let mut at = vec![0; p];
        match pow.len() >= p {
            true => at.copy_from_slice(&pow[pow.len() - p..]),
            false => at[p - pow.len()..].copy_from_slice(&pow),
        }
        at
    };
    let check = |xn: &[u64], p: usize, m: usize, what: &str| {
        let base = &xn[xn.len() - xn.len().min(p)..];
        for kernel in ["chain", "static chain", "rounds"] {
            let (mut rows, mut zs, mut tmp) =
                (vec![vec![0xAAu64; p]; m], vec![0u64; m], vec![0xAA; p]);
            let mut pw: Vec<&mut [u64]> = rows.iter_mut().map(|r| &mut r[..]).collect();
            match kernel {
                "rounds" => rect_powers_dyn(xn, &mut pw, &mut zs, &mut tmp),
                "chain" => rect_powers(xn, &mut pw, &mut zs, &mut tmp, hi_mul_dyn),
                _ => rect_powers(xn, &mut pw, &mut zs, &mut tmp, hi_mul_static::<640>),
            }
            for k in 1..=m {
                let (got, want) = (&rows[k - 1], exact(base, k, p));
                let what = format!("{what}, power {k}, {kernel}");
                assert_eq!(
                    zs[k - 1] as usize,
                    got.iter().position(|&l| l != 0).unwrap_or(0),
                    "{what}: zeros"
                );
                let mut under = want.clone();
                assert!(!sub_buf(&mut under, got), "{what}: above x^{k}");
                trim_lz(&mut under);
                assert!(
                    under.len() <= 1 && under.first().map_or(0, |&u| u) <= k as u64,
                    "{what}: {under:?} under"
                );
                if base.len() * k <= p {
                    assert!(
                        under.is_empty(),
                        "{what}: a power short of the frame is exact"
                    );
                }
            }
        }
    };
    let past = (2..=300).find(|&l| !batch_floored(l, 2, 5));
    let mut frames = vec![20, 61];
    frames.extend(past.into_iter().flat_map(|l| [l + 5, 2 * l]));
    let mut seed = 99_000;
    for &p in &frames {
        for m in [1, 2, 7, 8, 9] {
            for c in [1, 3, p / 3 + 1, p, p + 4] {
                seed += 1;
                let mut xn = rand_vec(c, seed);
                xn[c - 1] |= 1 << 63;
                check(&xn, p, m, &format!("frame {p}, x of {c}, m {m}"));
            }
            check(
                &vec![u64::MAX; p / 2 + 1],
                p,
                m,
                &format!("frame {p}, all ones, m {m}"),
            );
            let mut bit = vec![0; p / 4 + 1];
            *bit.last_mut().unwrap() = 1 << 63;
            check(&bit, p, m, &format!("frame {p}, a lone top bit, m {m}"));
        }
    }
}

// Typed contexts: term counts and zeros from each series' tail bound.

// floor(|S| 2^(64 len)) for S = a - b, from two Wants at len limbs.
fn signed_diff((a, an): &Want, (b, bn): &Want) -> Vec<u64> {
    let mut d = vec![0; a.len() + 1];
    if an == bn {
        let (hi, lo) = match cmp_buf(a, b) {
            Ordering::Less => (b, a),
            _ => (a, b),
        };
        d[..hi.len()].copy_from_slice(hi);
        sub_buf(&mut d, lo);
    } else {
        d[..a.len()].copy_from_slice(a);
        add_buf(&mut d, b);
    }
    d
}

fn bit_count(x: &[u64]) -> u64 {
    let x = &x[..buf_len(x)];
    x.last()
        .map_or(0, |&t| 64 * x.len() as u64 - t.leading_zeros() as u64)
}

// |R_n| < 2^-b for the tail R_n = S[START, end) - S[START, n), each floored at len limbs, with
// end far enough past n that its own tail doesn't matter: d + 2 < 2^(64 len - b).
fn assert_tail(full: &Want, part: &Want, b: u64, len: usize, what: &str) {
    let mut d = signed_diff(full, part);
    d.push(0);
    add_buf(&mut d, &[2]);
    assert!(
        bit_count(&d) <= 64 * len as u64 - b,
        "{what}: tail is not below 2^-{b}"
    );
}

fn tail_len(b: u64) -> usize {
    ((b + 128) / 64) as usize + 1
}

fn zero_want(len: usize) -> Want {
    (vec![0; len], false)
}

// Each in-crate tail bound against the exact tail.
#[test]
fn test_tail_bounds_hold() {
    let mut rng = StdRng::seed_from_u64(93);
    for s in [1, 2, 5, 13, 64, 100] {
        for n in [1, 2, 3, 5, 10, 30] {
            // e^y - 1 at y = 2^-s (Engel) and y = x 2^-k just below 2^-s (Hyper).
            let what = format!("exp s {s} n {n}");
            let ctx = Engel::<Exp>::new(s);
            let b = ctx.tail_bits(n);
            let len = tail_len(b);
            let end = ctx.range(64 * len as u64 + 64).1.max(n + 1) + 20;
            let full = want_engel::<Exp>(s, 1, end, 0, len);
            let part = if n > 1 {
                want_engel::<Exp>(s, 1, n, 0, len)
            } else {
                zero_want(len)
            };
            assert_tail(&full, &part, b, len, &what);

            let x = rand_x(70, &mut rng);
            let ctx = Hyper::<Exp>::new(&x, 70 + s).unwrap();
            let b = ctx.tail_bits(n);
            let len = tail_len(b);
            let end = ctx.range(64 * len as u64 + 64).1.max(n + 1) + 20;
            let dctx = DynHyperCtx::new(&x, 70 + s);
            let full = want_hyper::<Exp>(&dctx, 1, end, 0, len);
            let part = if n > 1 {
                want_hyper::<Exp>(&dctx, 1, n, 0, len)
            } else {
                zero_want(len)
            };
            assert_tail(&full, &part, b, len, &format!("{what} hyper"));

            // ATanh at y = 2^-s (BBP) and y = x 2^-k (Hyper).
            let what = format!("atanh s {s} n {n}");
            let ctx = Bbp::<ATanh>::new(s);
            let b = ctx.tail_bits(n);
            let len = tail_len(b);
            let end = ctx.range(64 * len as u64 + 64).1.max(n + 1) + 20;
            let full = want_bbp::<ATanh>(s, 1, end, 0, len);
            let part = if n > 1 {
                want_bbp::<ATanh>(s, 1, n, 0, len)
            } else {
                zero_want(len)
            };
            assert_tail(&full, &part, b, len, &what);

            let ctx = Hyper::<ATanh>::new(&x, 70 + s).unwrap();
            let b = ctx.tail_bits(n);
            let len = tail_len(b);
            let end = ctx.range(64 * len as u64 + 64).1.max(n + 1) + 20;
            let full = want_hyper::<ATanh>(&dctx, 1, end, 0, len);
            let part = if n > 1 {
                want_hyper::<ATanh>(&dctx, 1, n, 0, len)
            } else {
                zero_want(len)
            };
            assert_tail(&full, &part, b, len, &format!("{what} hyper"));
        }
    }
    // ln(2)'s four series, summed from 0 at shift 6.
    fn ln2<const A: u64, const B: u64>(n: u64) {
        let ctx = Bbp::<Ln2S<A, B>>::new(6);
        let b = ctx.tail_bits(n);
        let len = tail_len(b);
        let end = ctx.range(64 * len as u64 + 64).1.max(n + 1) + 20;
        let full = want_bbp::<Ln2S<A, B>>(6, 0, end, 0, len);
        let part = if n > 0 {
            want_bbp::<Ln2S<A, B>>(6, 0, n, 0, len)
        } else {
            zero_want(len)
        };
        assert_tail(&full, &part, b, len, &format!("ln2 {A}n + {B} n {n}"));
    }
    for n in [0, 1, 2, 3, 7, 31, 32, 100] {
        ln2::<6, 1>(n);
        ln2::<6, 5>(n);
        ln2::<2, 1>(n);
        ln2::<1, 1>(n);
    }
    // Chudnovsky's series at shift 15, signed.
    let ctx = Hyper::<Pi>::new(&[1], 15).unwrap();
    let dctx = DynHyperCtx::new_shift(15);
    for n in [1, 2, 3, 10, 11, 50] {
        let b = ctx.tail_bits(n);
        let len = tail_len(b);
        let end = ctx.range(64 * len as u64 + 64).1.max(n + 1) + 5;
        let full = want_hyper::<Pi>(&dctx, 1, end, 0, len);
        let part = if n > 1 {
            want_hyper::<Pi>(&dctx, 1, n, 0, len)
        } else {
            zero_want(len)
        };
        assert_tail(&full, &part, b, len, &format!("pi n {n}"));
    }
}

#[test]
fn test_typed_ctx_zeros_and_errors() {
    for t in [1, 2, 63, 64, 65, 128, 129, 1000] {
        let zeros = ((t - 1) / 64) as usize;
        assert_eq!(Engel::<Exp>::new(t).zeros(), zeros, "exp t {t}");
        let x = [5];
        assert_eq!(
            Hyper::<Exp>::new(&x, t + 3).unwrap().zeros(),
            zeros,
            "exp hyper t {t}"
        );
    }
    let err = |x: &[u64], shift| Hyper::<Exp>::new(x, shift).err();
    assert_eq!(err(&[], 5), Some(HyperCtxError::NotTrimmed));
    assert_eq!(err(&[0], 5), Some(HyperCtxError::NotTrimmed));
    assert_eq!(err(&[3, 0], 5), Some(HyperCtxError::NotTrimmed));
    assert_eq!(
        err(&[3], 2),
        Some(HyperCtxError::ShiftTooSmall { min_shift: 3 })
    );
    assert_eq!(
        err(&[4], 2),
        Some(HyperCtxError::ShiftTooSmall { min_shift: 3 })
    );
    assert_eq!(
        err(&[1], 0),
        Some(HyperCtxError::ShiftTooSmall { min_shift: 1 })
    );
    assert_eq!(
        err(&[0, 1], 64),
        Some(HyperCtxError::ShiftTooSmall { min_shift: 65 })
    );
    assert_eq!(
        err(&[1, 1], 65),
        Some(HyperCtxError::ShiftTooSmall { min_shift: 66 })
    );
    for (x, shift) in [
        (&[4][..], 3),
        (&[1], 1),
        (&[0, 1], 65),
        (&[1, 1], 66),
        (&[3], 3),
    ] {
        assert_eq!(err(x, shift), None, "x {x:?} shift {shift}");
    }
}

#[test]
#[should_panic(expected = "doesn't reach")]
fn test_typed_range_caps_a_weak_bound() {
    Bbp::<BbpLin>::new(3).range(64);
}

// An x below 2^width with its top and bottom bits set, as exp's and ln's chunks are.
fn odd_x(width: u64, rng: &mut StdRng) -> Vec<u64> {
    let mut x = rand_x(width, rng);
    x[0] |= 1;
    x
}

// got is within units of want's last limb.
fn assert_within(got: &[u64], want: &[u64], units: u64, what: &str) {
    let (mut hi, lo) = match cmp_buf(got, want) {
        Ordering::Less => (want.to_vec(), got),
        _ => (got.to_vec(), want),
    };
    sub_buf(&mut hi, lo);
    assert!(
        buf_len(&hi) <= 1 && hi.first().map_or(true, |&l| l <= units),
        "{what}: off by more than {units}\n got {got:x?}\nwant {want:x?}"
    );
}

// The default entries against a long exact sum: within a unit for the sum, under one more for
// its tail.
#[test]
fn test_typed_entries_match_exact_sum() {
    fn check<const N: usize, C: Series>(ctx: &C, want: impl Fn(usize, usize) -> Want, what: &str) {
        for len in [1, 2, 3, 5, 9, 30] {
            let what = format!("{what} len {len}");
            let (mut got, zeros) = (vec![0; len], ctx.zeros());
            let w = want(len, zeros);
            let (neg, z) = series_eval_dyn(ctx, &mut got);
            assert_eq!(z, zeros, "{what}");
            assert!(neg == w.1 || got.iter().all(|&l| l == 0), "{what}: sign");
            assert_within(&got, &w.0, 2, &format!("{what} dyn"));
            let (a, b) = ctx.range(64 * (len + zeros) as u64);
            let ok = C::Dyn::eligible(&ctx.dyn_ctx(), a, b, len, zeros);
            for alg in ALGS.into_iter().filter(|&alg| ok.allows(alg)) {
                series_eval_dyn_at(ctx, &mut got, alg);
                assert_within(&got, &w.0, 2, &format!("{what} dyn {alg:?}"));
            }
            if len + 2 <= N {
                let mut sgot = vec![0; len];
                let r = series_eval_static::<N, C>(ctx, &mut sgot);
                assert_eq!(r.map(|r| r.1), Ok(zeros), "{what}");
                assert_within(&sgot, &w.0, 2, &format!("{what} static"));
                assert_within(&sgot, &got, 2, &format!("{what} static vs dyn"));
            }
        }
    }
    // The exact sum far past where the bound stops, at len + zeros limbs.
    fn far<C: Series>(ctx: &C, len: usize, zeros: usize) -> u64 {
        ctx.range(64 * (len + zeros) as u64 + 256).1 + 10
    }
    let mut rng = StdRng::seed_from_u64(96);
    for k in [1, 3, 64, 65, 200] {
        let c = Engel::<Exp>::new(k);
        let want = |len, z| want_engel::<Exp>(k, 1, far(&c, len, z), z, len);
        check::<34, _>(&c, want, &format!("exp k {k}"));
        let c = Bbp::<ATanh>::new(k);
        let want = |len, z| want_bbp::<ATanh>(k, 1, far(&c, len, z), z, len);
        check::<34, _>(&c, want, &format!("atanh k {k}"));
        for xb in [1, 64, 130] {
            let x = odd_x(xb, &mut rng);
            let d = DynHyperCtx::new(&x, xb + k);
            let c = Hyper::<Exp>::new(&x, xb + k).unwrap();
            let want = |len, z| want_hyper::<Exp>(&d, 1, far(&c, len, z), z, len);
            check::<34, _>(&c, want, &format!("exp k {k} x {xb} bits"));
            let c = Hyper::<ATanh>::new(&x, xb + k).unwrap();
            let want = |len, z| want_hyper::<ATanh>(&d, 1, far(&c, len, z), z, len);
            check::<34, _>(&c, want, &format!("atanh k {k} x {xb} bits"));
        }
    }
    let c = Hyper::<Pi>::new(&[1], 15).unwrap();
    let d = DynHyperCtx::new_shift(15);
    let want = |len, z| want_hyper::<Pi>(&d, 1, far(&c, len, z), z, len);
    check::<34, _>(&c, want, "pi");
}

#[test]
fn test_typed_static_capacity() {
    let mut out = [u64::MAX; 7];
    let r = series_eval_static::<8, _>(&Engel::<Exp>::new(5), &mut out);
    assert_eq!(r, Err(crate::utils::CapacityError { min_n: 9 }));
    assert_eq!(out, [u64::MAX; 7], "a capacity error leaves out alone");
    let x = [3; 9];
    let r = series_eval_static::<8, _>(&Hyper::<Exp>::new(&x, 600).unwrap(), &mut out[..2]);
    assert_eq!(r, Err(crate::utils::CapacityError { min_n: 9 }));
    let r = series_eval_static::<8, _>(&Hyper::<Exp>::new(&x, 600).unwrap(), &mut out);
    assert_eq!(r, Err(crate::utils::CapacityError { min_n: 9 }));
    assert_eq!(out, [u64::MAX; 7]);
    let r = series_eval_static::<8, _>(&Hyper::<Exp>::new(&x[..8], 600).unwrap(), &mut out[..6]);
    assert!(r.is_ok());
    assert_eq!(
        series_eval_dyn(&Engel::<Exp>::new(130), &mut []),
        (false, 2)
    );
    assert_eq!(
        series_eval_static::<4, _>(&Engel::<Exp>::new(130), &mut []),
        Ok((false, 2))
    );
}

// Small, Miri-fast smoke test covering every migrated DynScratch and StaticScratch path in
// `src/utils/series.rs`: BBP/Engel/Hyper Horner (x = 1 and x != 1), Rect (dyn and static,
// including power chains), and BinSplit (dyn and static, including `hi_mul_shifted` via
// normalized high products with leading zeros). Uses explicit algorithm / serial cutoffs on
// dynamic nodes so rayon's pool (`crossbeam-epoch`) is never spawned under Miri.
#[test]
fn test_series_scratch_paths_small_miri() {
    let serial = SplitCutoffs {
        leaf_limbs: 0,
        leaf_terms: 2,
        par_limbs: u64::MAX,
        par_work: u64::MAX,
    };
    let eval_dyn_binsplit = |p: &[u64], q: &[u64], sh: i64, len: usize| {
        let mut out = vec![0u64; len];
        ratio_to_fraction_dyn(p, q, sh, &mut out);
        out
    };

    // BBP Horner & BinSplit (dyn + static).
    let b_tree = bin_split_tree_at::<DynNodeBBP<BbpLin>>(&Shift(4), 1, 9, true, serial);
    let want_b = (eval_dyn_binsplit(&b_tree.p, &b_tree.q, 4 * 8, 3), false);
    let mut out = [0u64; 3];
    let neg = series_eval_at::<DynNodeBBP<BbpLin>>(&Shift(4), 1, 9, 0, &mut out, SeriesAlg::Horner);
    assert_close(&out, neg, &want_b, "miri bbp horner dyn");
    check_algs::<StaticNodeBBP<8, BbpLin>>(&Shift(4), (1, 9), 0, &want_b, "miri bbp static");

    // Engel Horner & BinSplit (dyn + static).
    let e_tree = bin_split_tree_at::<DynNodeEngel<Exp>>(&Shift(3), 1, 9, true, serial);
    let want_e = (eval_dyn_binsplit(&e_tree.p, &e_tree.q, 3 * 8, 3), false);
    let neg = series_eval_at::<DynNodeEngel<Exp>>(&Shift(3), 1, 9, 0, &mut out, SeriesAlg::Horner);
    assert_close(&out, neg, &want_e, "miri engel horner dyn");
    check_algs::<StaticNodeEngel<8, Exp>>(&Shift(3), (1, 9), 0, &want_e, "miri engel static");

    // Hyper x == 1 Horner & BinSplit (dyn + static).
    let dctx1 = DynHyperCtx::new_shift(4);
    let sctx1 = StaticHyperCtx::<8>::new(&[1], 4);
    let h1_tree = bin_split_tree_at::<DynNodeHyper<Hyp>>(&dctx1, 0, 8, true, serial);
    let want_h1 = (eval_dyn_binsplit(&h1_tree.p, &h1_tree.q, 4 * 8, 3), false);
    let neg = series_eval_at::<DynNodeHyper<Hyp>>(&dctx1, 0, 8, 0, &mut out, SeriesAlg::Horner);
    assert_close(&out, neg, &want_h1, "miri hyper x=1 horner dyn");
    check_algs::<StaticNodeHyper<8, Hyp>>(&sctx1, (0, 8), 0, &want_h1, "miri hyper x=1 static");

    // Hyper x != 1 (2 limbs) Horner, Rect (dyn + static at m = 1..=3), and BinSplit (dyn + static).
    let x = [0x9e37_79b9_7f4a_7c15u64, 0x0000_0000_0000_0007u64];
    let shift = 72u64;
    let dctx = DynHyperCtx::new(&x, shift);
    let sctx = StaticHyperCtx::<8>::new(&x, shift);
    let hx_tree = bin_split_tree_at::<DynNodeHyper<Exp>>(&dctx, 1, 7, true, serial);
    let want_hx = (
        eval_dyn_binsplit(&hx_tree.p, &hx_tree.q, (shift * 6) as i64, 3),
        false,
    );
    let neg = series_eval_at::<DynNodeHyper<Exp>>(&dctx, 1, 7, 0, &mut out, SeriesAlg::Horner);
    assert_close(&out, neg, &want_hx, "miri hyper x!=1 horner dyn");
    check_algs::<StaticNodeHyper<8, Exp>>(&sctx, (1, 7), 0, &want_hx, "miri hyper x!=1 static");
    for m in 1..=3 {
        let neg = rect_dyn_m::<Exp>(&dctx, 1, 7, 0, &mut out, m);
        assert_close(&out, neg, &want_hx, &format!("miri rect_dyn_m m={m}"));
        let neg = rect_static_m::<8, Exp>(&sctx, 1, 7, 0, &mut out, m);
        assert_close(&out, neg, &want_hx, &format!("miri rect_static_m m={m}"));
    }

    // Force `hi_mul_norm` -> `hi_mul_from` -> `hi_mul_shifted` in 2 terms at N = 2:
    // q(0) = q(1) = [1, 1] (65 bits, 63 leading zeros), so bits(a)+bits(b)=130 > 128,
    // e = 1, d = 0, and n - d = 4 > N + 1 = 3.
    struct HiMulShiftBbp;
    impl WideBBPSeries for HiMulShiftBbp {
        no_tail!(0);
        fn p(_: u128) -> u128 {
            1
        }
        fn q(_: u128) -> u128 {
            (1u128 << 64) + 1
        }
    }
    let ctx_s = Shift(1);
    let l = StaticNodeBBP::<2, HiMulShiftBbp>::leaf(&ctx_s, 0, 1, false);
    let r = StaticNodeBBP::<2, HiMulShiftBbp>::leaf(&ctx_s, 1, 2, true);
    let merged = StaticNodeBBP::<2, HiMulShiftBbp>::merge(&ctx_s, l, r);
    let dyn_m = bin_split_tree_at::<DynNodeBBP<HiMulShiftBbp>>(&ctx_s, 0, 2, true, serial);
    let mut want_m = [0u64; 2];
    let mut got_m = [0u64; 2];
    dyn_m.finalize(&ctx_s, 1, &mut want_m);
    let (mp, mq, msh) = merged.ratio(&ctx_s);
    ratio_to_fraction_dyn(mp, mq, msh - 64, &mut got_m);
    assert_close(
        &got_m,
        false,
        &(want_m.to_vec(), false),
        "miri hi_mul_shifted",
    );

    // Directly exercise `rect_round` (`DynScratch::acquire_for` + `get_splits_uninit`) under
    // Miri on small frames covering BOTH `full[k] <= p` (exact into row) and `full[k] > p`
    // (windowed through scratch) across all three round shapes (O = 2, 3, 4).
    use crate::utils::mul::hi_mul_dyn;
    let xn = [0x9e37_79b9_7f4a_7c15u64, 0xfedc_ba98_7654_3211u64];
    let p = 5usize;
    let m = 11usize;
    let mut chain_store = vec![vec![0u64; p]; m];
    let mut chain_pw: Vec<&mut [u64]> = chain_store.iter_mut().map(|v| v.as_mut_slice()).collect();
    let mut chain_zs = vec![0u64; m];
    let mut chain_tmp = vec![0u64; p];
    rect_powers(
        &xn,
        &mut chain_pw,
        &mut chain_zs,
        &mut chain_tmp,
        hi_mul_dyn,
    );

    let mut round_store = vec![vec![0u64; p]; m];
    let mut round_pw: Vec<&mut [u64]> = round_store.iter_mut().map(|v| v.as_mut_slice()).collect();
    let mut round_zs = vec![0u64; m];
    // Seed x'^1 and x'^2 from chain (x'^1 has 2 nonzero limbs, x'^2 has 4 <= p = 5).
    round_pw[0].copy_from_slice(&chain_pw[0]);
    round_pw[1].copy_from_slice(&chain_pw[1]);
    round_zs[0] = chain_zs[0];
    round_zs[1] = chain_zs[1];
    // j = 2, O = 2: makes x'^3 (full = 6 > p) and x'^4 (full = 8 > p), exercising window path.
    rect_round::<3, 2>(&mut round_pw, &mut round_zs, 2);
    // j = 4, O = 3: makes x'^5, x'^6, x'^7.
    rect_round::<4, 3>(&mut round_pw, &mut round_zs, 4);
    // j = 7, O = 4: makes x'^8..x'^11.
    rect_round::<5, 4>(&mut round_pw, &mut round_zs, 7);
    for k in 0..m {
        // Guard limbs make round powers agree with chain powers within a few ulps at limb 0.
        assert_eq!(
            round_pw[k][1..],
            chain_pw[k][1..],
            "miri rect_round power {} top limbs",
            k + 1
        );
        assert_eq!(
            round_zs[k],
            round_pw[k].iter().position(|&l| l != 0).unwrap_or(0) as u64,
            "miri rect_round zs {}",
            k + 1
        );
    }
    // Also exercise the `full[k] <= p` exact-in-row branch inside `rect_round`:
    // xn1 has 1 nonzero limb, p = 5: x'^2 has 2 limbs, so at j = 2, O = 2:
    // x'^2 * x'^1 has full = 3 <= 5 and x'^2 * x'^2 has full = 4 <= 5 (both exact in row),
    // then at j = 4, O = 2: x'^4 * x'^1 has full = 5 <= 5 and x'^4 * x'^2 has full = 6 > 5 (mixed!).
    let xn1 = [0xfedc_ba98_7654_3211u64];
    let mut c1_store = vec![vec![0u64; p]; 6];
    let mut c1_pw: Vec<&mut [u64]> = c1_store.iter_mut().map(|v| v.as_mut_slice()).collect();
    let mut c1_zs = vec![0u64; 6];
    let mut c1_tmp = vec![0u64; p];
    rect_powers(&xn1, &mut c1_pw, &mut c1_zs, &mut c1_tmp, hi_mul_dyn);
    let mut r1_store = vec![vec![0u64; p]; 6];
    let mut r1_pw: Vec<&mut [u64]> = r1_store.iter_mut().map(|v| v.as_mut_slice()).collect();
    let mut r1_zs = vec![0u64; 6];
    r1_pw[0].copy_from_slice(&c1_pw[0]);
    r1_pw[1].copy_from_slice(&c1_pw[1]);
    r1_zs[0] = c1_zs[0];
    r1_zs[1] = c1_zs[1];
    rect_round::<3, 2>(&mut r1_pw, &mut r1_zs, 2);
    rect_round::<3, 2>(&mut r1_pw, &mut r1_zs, 4);
    for k in 0..5 {
        assert_eq!(r1_pw[k], c1_pw[k], "miri rect_round exact power {}", k + 1);
        assert_eq!(r1_zs[k], c1_zs[k], "miri rect_round exact zs {}", k + 1);
    }
    assert_eq!(
        r1_pw[5][1..],
        c1_pw[5][1..],
        "miri rect_round mixed power 6"
    );
}

#[test]
fn test_opt_series_01_eligible_fast_paths_avoid_scans() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static CALLS: AtomicUsize = AtomicUsize::new(0);

    struct CountWide;
    impl WideBBPSeries for CountWide {
        no_tail!(0);
        fn p(_: u128) -> u128 {
            CALLS.fetch_add(1, Ordering::Relaxed);
            1
        }
        fn q(n: u128) -> u128 {
            CALLS.fetch_add(1, Ordering::Relaxed);
            (1u128 << 70) + n
        }
    }
    impl WideEngelSeries for CountWide {
        no_tail!(0);
        fn p(n: u128) -> u128 {
            <Self as WideBBPSeries>::p(n)
        }
        fn q(n: u128) -> u128 {
            <Self as WideBBPSeries>::q(n)
        }
    }
    impl WideHyperSeries for CountWide {
        no_tail!(0);
        fn p(n: u128) -> u128 {
            <Self as WideBBPSeries>::p(n)
        }
        fn q(n: u128) -> u128 {
            <Self as WideBBPSeries>::q(n)
        }
        fn r(_: u128) -> u128 {
            CALLS.fetch_add(1, Ordering::Relaxed);
            1
        }
    }

    let ctx = Shift(4);
    let hctx = StaticHyperCtx::<8>::new(&[1], 4);

    // N >= len + 4: StaticNode{BBP,Engel}::eligible returns horner=true with zero scans.
    CALLS.store(0, Ordering::Relaxed);
    assert_eq!(
        StaticNodeBBP::<8, CountWide>::eligible(&ctx, 0, 500, 4, 0),
        elig(true, false)
    );
    assert_eq!(
        StaticNodeEngel::<8, CountWide>::eligible(&ctx, 0, 500, 4, 0),
        elig(true, false)
    );
    assert_eq!(CALLS.load(Ordering::Relaxed), 0);

    // N < len + 3: all three StaticNode*::eligible return horner=false with zero scans.
    CALLS.store(0, Ordering::Relaxed);
    assert_eq!(
        StaticNodeBBP::<8, CountWide>::eligible(&ctx, 0, 500, 6, 0),
        elig(false, false)
    );
    assert_eq!(
        StaticNodeEngel::<8, CountWide>::eligible(&ctx, 0, 500, 6, 0),
        elig(false, false)
    );
    assert_eq!(
        StaticNodeHyper::<8, CountWide>::eligible(&hctx, 0, 500, 6, 0),
        elig(false, false)
    );
    assert_eq!(CALLS.load(Ordering::Relaxed), 0);

    // N == len + 3: must scan and reject wide coefficients.
    CALLS.store(0, Ordering::Relaxed);
    assert_eq!(
        StaticNodeBBP::<8, CountWide>::eligible(&ctx, 0, 500, 5, 0),
        elig(false, false)
    );
    assert!(CALLS.load(Ordering::Relaxed) > 0);
}

#[test]
fn test_opt_series_02_shape_bit_exact_log2_and_eval_counts() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    // 1. Bit-exact IEEE-754 log2 bit-packing vs float division across u128 domain.
    let log2_div = |v: u128| {
        if v <= 1 {
            return 0.0f64;
        }
        let b = 127 - v.leading_zeros();
        let f = (v << (127 - b) >> 75) as f64 / (1u64 << 52) as f64 - 1.0;
        b as f64 + f + 0.344 * f * (1.0 - f)
    };
    let log2_pack = |v: u128| {
        if v <= 1 {
            return 0.0f64;
        }
        let lz = v.leading_zeros();
        let b = 127 - lz;
        let f =
            f64::from_bits(0x3FF0_0000_0000_0000 | (((v << lz) >> 75) as u64 & ((1 << 52) - 1)))
                - 1.0;
        b as f64 + f + 0.344 * f * (1.0 - f)
    };
    let mut rng = StdRng::seed_from_u64(0x502);
    for v in [
        0u128,
        1,
        2,
        3,
        4,
        (1 << 52) - 1,
        1 << 52,
        (1 << 53) - 1,
        u64::MAX as u128,
        1 << 64,
        (1 << 64) + 1,
        (1 << 127) - 1,
        1 << 127,
        u128::MAX - 1,
        u128::MAX,
    ]
    .into_iter()
    .chain((0..2000).map(|_| rng.gen::<u128>()))
    {
        assert_eq!(log2_pack(v).to_bits(), log2_div(v).to_bits(), "v = {v:#x}");
    }

    // 2. Verify no duplicate q(mid)/r(mid) evaluations in CoreShape and Shape.
    static P_CALLS: AtomicUsize = AtomicUsize::new(0);
    static Q_CALLS: AtomicUsize = AtomicUsize::new(0);
    static R_CALLS: AtomicUsize = AtomicUsize::new(0);
    struct CountShape;
    impl WideBBPSeries for CountShape {
        no_tail!(1);
        fn p(n: u128) -> u128 {
            P_CALLS.fetch_add(1, Ordering::Relaxed);
            n + 1
        }
        fn q(n: u128) -> u128 {
            Q_CALLS.fetch_add(1, Ordering::Relaxed);
            4 * n + 3
        }
    }
    impl WideHyperSeries for CountShape {
        no_tail!(1);
        fn p(n: u128) -> u128 {
            <Self as WideBBPSeries>::p(n)
        }
        fn q(n: u128) -> u128 {
            <Self as WideBBPSeries>::q(n)
        }
        fn r(n: u128) -> u128 {
            R_CALLS.fetch_add(1, Ordering::Relaxed);
            2 * n + 1
        }
    }
    let reset = || {
        P_CALLS.store(0, Ordering::Relaxed);
        Q_CALLS.store(0, Ordering::Relaxed);
        R_CALLS.store(0, Ordering::Relaxed);
    };
    reset();
    let _ = StaticNodeBBP::<64, CountShape>::core_shape(&Shift(4), 1, 501, 16, 0);
    assert_eq!(
        (
            P_CALLS.load(Ordering::Relaxed),
            Q_CALLS.load(Ordering::Relaxed),
            R_CALLS.load(Ordering::Relaxed)
        ),
        (1, 1, 0)
    );
    reset();
    let _ = DynNodeBBP::<CountShape>::shape(&Shift(4), 1, 501, 16, 0);
    assert_eq!(
        (
            P_CALLS.load(Ordering::Relaxed),
            Q_CALLS.load(Ordering::Relaxed),
            R_CALLS.load(Ordering::Relaxed)
        ),
        (1, 4, 0) // mid, lo, hi, a
    );
    reset();
    let hctx = DynHyperCtx::new(&[3, 5], 132);
    let _ = DynNodeHyper::<CountShape>::shape(&hctx, 1, 501, 16, 0);
    assert_eq!(
        (
            P_CALLS.load(Ordering::Relaxed),
            Q_CALLS.load(Ordering::Relaxed),
            R_CALLS.load(Ordering::Relaxed)
        ),
        (1, 4, 3) // r: mid, lo, hi (never duplicate mid)
    );
}

#[test]
fn test_opt_series_03_mul_frac_and_fused_horner_hyper() {
    // Exercises 1-limb and 2-limb mul_frac fast paths (including len == 1, 2, 8, 32) and
    // fused horner_hyper (r > 1, 1-limb x, unsigned/signed, d < 0 / 0 <= d < 64 / d >= 64,
    // and fallback when r*x0 or w*x0 overflows u128).
    struct BigRHyp;
    impl WideHyperSeries for BigRHyp {
        no_tail!(0);
        const SIGNED: bool = true;
        fn p(n: u128) -> u128 {
            match n % 4 {
                0 => 1,
                1 => (1u128 << 63) + n,
                2 => (1u128 << 80) + 7,
                _ => n + 5,
            }
        }
        fn q(n: u128) -> u128 {
            match n % 4 {
                0 => 3,
                1 => (1u128 << 63) + 10 + n,
                2 => (1u128 << 82) + 19,
                _ => (1u128 << 40) + 3 * n + 7,
            }
        }
        fn r(n: u128) -> u128 {
            match n % 4 {
                0 => 2,
                1 => (1u128 << 63) + 1 + n,
                2 => (1u128 << 81) + 11,
                _ => (1u128 << 39) + 2 * n + 3,
            }
        }
        fn neg(n: u128) -> bool {
            n & 1 == 1
        }
    }

    let xs: &[&[u64]] = &[
        &[3],
        &[1u64 << 63],
        &[u64::MAX],
        &[0x9e37_79b9_7f4a_7c15],
        &[1, 1],
        &[u64::MAX, u64::MAX],
        &[0x9e37_79b9_7f4a_7c15, 0x8000_0000_0000_0001],
    ];
    for &x in xs {
        let xb = 64 * (x.len() as u64 - 1) + (64 - x.last().unwrap().leading_zeros()) as u64;
        for extra in [1u64, 4, 32, 64, 129] {
            let k = xb + extra;
            let dctx = DynHyperCtx::new(x, k);
            let sctx = StaticHyperCtx::<40>::new(x, k);
            for len in [1usize, 2, 5, 16] {
                for t in [1u64, 2, 8, 35] {
                    let what = format!("x={x:x?} extra={extra} len={len} t={t}");
                    let want_h = want_hyper::<Hyp>(&dctx, 0, t, 0, len);
                    check_algs::<DynNodeHyper<Hyp>>(&dctx, (0, t), 0, &want_h, &what);
                    check_algs::<StaticNodeHyper<40, Hyp>>(&sctx, (0, t), 0, &want_h, &what);

                    let want_sg = want_hyper::<SgHyp>(&dctx, 0, t, 0, len);
                    check_algs::<DynNodeHyper<SgHyp>>(&dctx, (0, t), 0, &want_sg, &what);
                    check_algs::<StaticNodeHyper<40, SgHyp>>(&sctx, (0, t), 0, &want_sg, &what);

                    let want_big = want_hyper::<BigRHyp>(&dctx, 0, t, 0, len);
                    let mut out = vec![0u64; len];
                    let neg = series_eval_at::<DynNodeHyper<BigRHyp>>(
                        &dctx,
                        0,
                        t,
                        0,
                        &mut out,
                        SeriesAlg::Horner,
                    );
                    assert_close(&out, neg, &want_big, &format!("BigRHyp dyn {what}"));
                    let neg_s = series_eval_at::<StaticNodeHyper<40, BigRHyp>>(
                        &sctx,
                        0,
                        t,
                        0,
                        &mut out,
                        SeriesAlg::Horner,
                    );
                    assert_close(&out, neg_s, &want_big, &format!("BigRHyp static {what}"));
                }
            }
        }
    }
}

#[test]
fn test_opt_series_07p1_rect_round_8_and_16() {
    use crate::utils::mul::batch_floored;
    let mut rng = StdRng::seed_from_u64(0x5071);
    let Some(floor) = (2..=300).find(|&l| !batch_floored(l, 8, 17) && !batch_floored(l, 16, 33))
    else {
        return;
    };
    let len = floor + 13;
    let p = len + 3;
    let mut x: Vec<u64> = (0..p / 2 + 1).map(|_| rng.gen()).collect();
    x[0] |= 1;
    *x.last_mut().unwrap() |= 1 << 63;
    let bits = 64 * x.len() as u64;
    let ctx = DynHyperCtx::new(&x, bits + 4);
    let t = 68u64;
    let want_exp = want_hyper::<Exp>(&ctx, 1, 1 + t, 0, len);
    let want_sg = want_hyper::<SgHyp>(&ctx, 0, t, 0, len);
    for m in [16usize, 17, 23, 32, 33, 45, 64] {
        let mut out = vec![0u64; len];
        let neg = rect_dyn_m::<Exp>(&ctx, 1, 1 + t, 0, &mut out, m);
        assert_close(
            &out,
            neg,
            &want_exp,
            &format!("rect_round O=8/16 Exp m={m}"),
        );
        let neg = rect_dyn_m::<SgHyp>(&ctx, 0, t, 0, &mut out, m);
        assert_close(
            &out,
            neg,
            &want_sg,
            &format!("rect_round O=8/16 SgHyp m={m}"),
        );
    }
}

#[test]
fn test_opt_series_07p2_short_x_rect_gate() {
    use super::rand_vec;
    use crate::utils::mul::hi_mul_dyn;
    use crate::utils::series::{rect_powers, rect_powers_dyn};

    let mut seed = 0x5072_0000u64;
    for p in [64usize, 128, 256, 512, 1000, 1024] {
        let x1_lens = [1usize, 2, 8, p / 4, p / 3 - 1, p / 3, p / 2];
        for &xl in &x1_lens {
            seed += 1;
            let mut xn = rand_vec(xl, seed);
            xn[0] |= 1;
            xn[xl - 1] |= 1 << 63;

            let gated = p <= 1003 && xl < p / 3;
            // Compute the reference chain once at max m = 64: `rect_powers` is prefix-independent of m.
            let mut chain_rows = vec![vec![0xAAu64; p]; 64];
            let mut chain_zs = vec![0u64; 64];
            let mut chain_tmp = vec![0xAAu64; p];
            {
                let mut pw: Vec<&mut [u64]> = chain_rows.iter_mut().map(|r| &mut r[..]).collect();
                rect_powers(&xn, &mut pw, &mut chain_zs, &mut chain_tmp, hi_mul_dyn);
            }
            for k in 0..64 {
                assert_eq!(
                    chain_zs[k] as usize,
                    chain_rows[k].iter().position(|&l| l != 0).unwrap_or(0),
                    "chain zs mismatch p={p} xl={xl} k={k}"
                );
            }

            for m in [4usize, 8, 16, 32, 64] {
                let mut rows = vec![vec![0x55u64; p]; m];
                let mut zs = vec![0u64; m];
                let mut tmp = vec![0x55u64; p];
                {
                    let mut pw: Vec<&mut [u64]> = rows.iter_mut().map(|r| &mut r[..]).collect();
                    rect_powers_dyn(&xn, &mut pw, &mut zs, &mut tmp);
                }
                for k in 0..m {
                    assert_eq!(
                        zs[k] as usize,
                        rows[k].iter().position(|&l| l != 0).unwrap_or(0),
                        "dyn zs mismatch p={p} xl={xl} m={m} k={k}"
                    );
                    if gated {
                        assert_eq!(
                            rows[k], chain_rows[k],
                            "short-x gate must match rect_step bit-for-bit: p={p} xl={xl} m={m} k={k}"
                        );
                        assert_eq!(zs[k], chain_zs[k]);
                    } else if xl * (k + 1) <= p {
                        assert_eq!(
                            rows[k], chain_rows[k],
                            "exact power mismatch: p={p} xl={xl} m={m} k={k}"
                        );
                    } else {
                        // Guard limbs keep round powers within (k + 1) ULPs of chain at limb 0.
                        assert_within(
                            &rows[k],
                            &chain_rows[k],
                            (k + 2) as u64,
                            &format!("rect_powers_dyn vs chain p={p} xl={xl} m={m} k={k}"),
                        );
                    }
                }
            }

            // Also verify zero-padded xn (`xn.len() >= p / 3` while `x1.len() = xl < p / 3`)
            // triggers the short-x gate based on `x1.len()`, not `xn.len()`.
            if gated {
                let pad = p / 2 - xl;
                let mut padded = vec![0u64; pad];
                padded.extend_from_slice(&xn);
                let m = 16usize;
                let mut rows = vec![vec![0x33u64; p]; m];
                let mut zs = vec![0u64; m];
                let mut tmp = vec![0x33u64; p];
                {
                    let mut pw: Vec<&mut [u64]> = rows.iter_mut().map(|r| &mut r[..]).collect();
                    rect_powers_dyn(&padded, &mut pw, &mut zs, &mut tmp);
                }
                for k in 0..m {
                    assert_eq!(
                        rows[k], chain_rows[k],
                        "zero-padded short-x must still use chain: p={p} xl={xl} k={k}"
                    );
                    assert_eq!(zs[k], chain_zs[k]);
                }
            }

            // End-to-end `rect_dyn_m` against reference series evaluation at `len = p - 3`.
            let len = p - 3;
            let ctx = DynHyperCtx::new(&xn, 64 * xl as u64 + 8);
            let t = 64u64;
            let mut ref_out = vec![0u64; len];
            let (ref_neg, tol) = if p <= 256 || xl <= 8 {
                let w = want_hyper::<Exp>(&ctx, 1, 1 + t, 0, len);
                ref_out = w.0;
                (w.1, 1u64)
            } else {
                let neg = series_eval_at::<DynNodeHyper<Exp>>(
                    &ctx,
                    1,
                    1 + t,
                    0,
                    &mut ref_out,
                    SeriesAlg::Horner,
                );
                (neg, 2u64)
            };
            for m in [4usize, 8, 16, 32, 64] {
                let mut out = vec![0u64; len];
                let neg = rect_dyn_m::<Exp>(&ctx, 1, 1 + t, 0, &mut out, m);
                assert_eq!(neg, ref_neg, "sign mismatch p={p} xl={xl} m={m}");
                assert_within(
                    &out,
                    &ref_out,
                    tol,
                    &format!("rect_dyn_m Exp p={p} xl={xl} m={m}"),
                );
            }
        }
    }

    // Explicit `len = 1000` (`p = 1003`) boundary check: short x stays bit-identical to chain.
    let p = 1003usize;
    let xl = 62usize;
    let mut xn = rand_vec(xl, 0x5072_1003);
    xn[0] |= 1;
    xn[xl - 1] |= 1 << 63;
    let (mut dyn_rows, mut dyn_zs, mut dyn_tmp) =
        (vec![vec![0u64; p]; 16], vec![0u64; 16], vec![0u64; p]);
    let (mut ch_rows, mut ch_zs, mut ch_tmp) =
        (vec![vec![0u64; p]; 16], vec![0u64; 16], vec![0u64; p]);
    {
        let mut pw: Vec<&mut [u64]> = dyn_rows.iter_mut().map(|r| &mut r[..]).collect();
        rect_powers_dyn(&xn, &mut pw, &mut dyn_zs, &mut dyn_tmp);
    }
    {
        let mut pw: Vec<&mut [u64]> = ch_rows.iter_mut().map(|r| &mut r[..]).collect();
        rect_powers(&xn, &mut pw, &mut ch_zs, &mut ch_tmp, hi_mul_dyn);
    }
    assert_eq!(dyn_rows, ch_rows);
    assert_eq!(dyn_zs, ch_zs);
}

#[test]
fn test_opt_series_09_horner_bbp_single_eval_per_term() {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static P_CNT: AtomicUsize = AtomicUsize::new(0);
    static Q_CNT: AtomicUsize = AtomicUsize::new(0);

    // Covers GROUP_MAX-capped groups (SH=1), mid-sized groups (SH=16), and 1-term groups (SH=100).
    struct CountBbp<const SH: u32>;
    impl<const SH: u32> WideBBPSeries for CountBbp<SH> {
        no_tail!(1);
        fn p(n: u128) -> u128 {
            P_CNT.fetch_add(1, Ordering::Relaxed);
            (n % 7) + 1
        }
        fn q(n: u128) -> u128 {
            Q_CNT.fetch_add(1, Ordering::Relaxed);
            (1u128 << SH) + 2 * n + 1
        }
    }

    fn check<const SH: u32>(t: u64) {
        let mut out = [0u64; 6];
        let want = want_bbp::<CountBbp<SH>>(4, 1, 1 + t, 0, 6);
        P_CNT.store(0, Ordering::Relaxed);
        Q_CNT.store(0, Ordering::Relaxed);
        let neg = series_eval_at::<DynNodeBBP<CountBbp<SH>>>(
            &Shift(4),
            1,
            1 + t,
            0,
            &mut out,
            SeriesAlg::Horner,
        );
        assert_close(&out, neg, &want, &format!("horner_bbp SH={SH} t={t}"));
        assert_eq!(
            (P_CNT.load(Ordering::Relaxed), Q_CNT.load(Ordering::Relaxed)),
            (t as usize, t as usize),
            "expected exactly 1 S::p and 1 S::q call per term for SH={SH} t={t}"
        );
    }
    for t in [1, 2, 17, 32, 33, 64, 100] {
        check::<1>(t);
        check::<16>(t);
        check::<70>(t);
    }
}

#[test]
fn test_bug_tuning_04_series_and_rect_calm_pool_gating() {
    use std::cell::Cell;

    // Builds an MLP whose logit `out_hi` exceeds `out_lo` iff the last input (`threads`) > 0.1.
    let threads_probe = |(i, h, o): (u16, u16, u16), out_lo: usize, out_hi: usize| {
        let (i, h, o) = (i as usize, h as usize, o as usize);
        let mut w = vec![0f32; crate::tuning::schema_types::net_len(i as u16, h as u16, o as u16)];
        w[(i - 1) * h] = 1.0; // w1[threads][0] = 1.0 -> hidden[0] = ReLU(threads_in)
        w[i * h + h + out_hi] = 10.0; // w2[0][out_hi] = 10.0
        w[i * h + h + h * o + out_lo] = 1.0; // b2[out_lo] = 1.0
        w
    };
    let biased = |(i, h, o): (u16, u16, u16), k: usize| {
        let len = crate::tuning::schema_types::net_len(i, h, o);
        let mut w = vec![0f32; len];
        w[len - o as usize + k] = 1.0;
        w
    };

    let series_probe = threads_probe(crate::tuning::schema::SERIES_NET, 0, 2); // 1t -> Horner, 8t -> BinSplit
    let pick_rect = biased(crate::tuning::schema::SERIES_NET, 1); // always picks Rect
    let len_probe = threads_probe(crate::tuning::schema::RECT_LEN_NET, 0, 3); // 1t -> rung 0 (m=1), 8t -> rung 3 (m=4)

    // Regime 1: `len < 128 && p < 128` (including exact boundary `len = 127`).
    // Neither `series.pick_net` nor `rect_len.net` may query `pool_width()`, and both clamp
    // `threads` to `1` (`plog2(1) = 0.0`).
    let x2 = [0x9e37_79b9_7f4a_7c15u64, 0x8000_0000_0000_0001u64];
    let ctx_small = DynHyperCtx::new(&x2, 132);
    for len in [16usize, 64, 127] {
        let (a, b) = (1, 9); // 8 terms -> tree p ~ 18 < 128
        let ok = DynNodeHyper::<Exp>::eligible(&ctx_small, a, b, len, 0);
        assert!(ok.horner && ok.rect);
        let s = DynNodeHyper::<Exp>::shape(&ctx_small, a, b, len, 0);
        assert!(
            !s.series_net_pool() && !s.rect_net_pool(),
            "len={len} p={} should be off-pool",
            s.dials()[12]
        );
        let got = s.decide_with(ok, &series_probe, &len_probe, || {
            panic!("small series (len={len}) must not query pool_width")
        });
        assert_eq!(got, (SeriesAlg::Horner, None));
        assert_eq!(
            s.decide_at(ok, &series_probe, &len_probe, 8),
            (SeriesAlg::Horner, None),
            "small series must clamp threads to 1"
        );
        let m_rect = s.rect_len_with(&len_probe, || {
            panic!("small rect (len={len}) must not query pool_width")
        });
        assert_eq!(m_rect, RECT_LADDER[0]);
        assert_eq!(s.rect_len_at(&len_probe, 8), RECT_LADDER[0]);
        assert_eq!(
            s.decide_at(ok, &pick_rect, &len_probe, 8),
            (SeriesAlg::Rect, Some(RECT_LADDER[0]))
        );
    }

    // Regime 2: `len < 128 && p >= 128` (including exact boundary `len = 127, p >= 128`).
    // `series.pick_net` queries `threads` (tree can use pool), while `rect_len.net` does NOT
    // query `threads` and clamps its `threads` input to `0.0` (both standalone and via `decide_with`).
    let x40 = super::rand_vec(40, 0x5074);
    let mut x40 = x40;
    x40[39] |= 1 << 63;
    let ctx_wide_tree = DynHyperCtx::new(&x40, 64 * 40 + 4);
    for len in [50usize, 127] {
        let (a, b) = (1, 17); // 16 terms * 40 limbs -> tree p >= 640 >= 128
        let ok = DynNodeHyper::<Exp>::eligible(&ctx_wide_tree, a, b, len, 0);
        assert!(ok.horner && ok.rect);
        let s = DynNodeHyper::<Exp>::shape(&ctx_wide_tree, a, b, len, 0);
        assert!(
            s.series_net_pool() && !s.rect_net_pool(),
            "len={len} p={} must be series-pool / rect-calm",
            s.dials()[12]
        );
        let calls = Cell::new(0usize);
        let got8 = s.decide_with(ok, &series_probe, &len_probe, || {
            calls.set(calls.get() + 1);
            8
        });
        assert_eq!(calls.get(), 1);
        assert_eq!(got8, (SeriesAlg::BinSplit, None));
        assert_eq!(
            s.decide_at(ok, &series_probe, &len_probe, 1),
            (SeriesAlg::Horner, None)
        );
        let m_calm = s.rect_len_with(&len_probe, || {
            panic!("len < 128 rect must not query pool_width even when tree >= 128")
        });
        assert_eq!(m_calm, RECT_LADDER[0]);
        assert_eq!(s.rect_len_at(&len_probe, 8), RECT_LADDER[0]);
        // Even when `decide_with` queried `threads = 8` for `series.pick_net`, `rect_len.net`
        // must still receive `0.0` because `len < 128`!
        assert_eq!(
            s.decide_at(ok, &pick_rect, &len_probe, 8),
            (SeriesAlg::Rect, Some(RECT_LADDER[0]))
        );
    }

    // Regime 3: `len >= 128` (exact boundary `len = 128`, plus `len = 256`).
    // Both `series.pick_net` and `rect_len.net` query `threads` and observe `plog2(threads)`.
    for len in [128usize, 256] {
        let (a, b) = (1, 9);
        let ok = DynNodeHyper::<Exp>::eligible(&ctx_small, a, b, len, 0);
        let s = DynNodeHyper::<Exp>::shape(&ctx_small, a, b, len, 0);
        assert!(s.series_net_pool() && s.rect_net_pool(), "len={len}");

        let calls = Cell::new(0usize);
        let got8 = s.decide_with(ok, &series_probe, &len_probe, || {
            calls.set(calls.get() + 1);
            8
        });
        assert_eq!(calls.get(), 1);
        assert_eq!(got8, (SeriesAlg::BinSplit, None));
        assert_eq!(
            s.decide_at(ok, &series_probe, &len_probe, 1),
            (SeriesAlg::Horner, None)
        );

        let rcalls = Cell::new(0usize);
        let m8 = s.rect_len_with(&len_probe, || {
            rcalls.set(rcalls.get() + 1);
            8
        });
        assert_eq!(rcalls.get(), 1);
        assert_eq!(m8, RECT_LADDER[3]);
        assert_eq!(s.rect_len_at(&len_probe, 1), RECT_LADDER[0]);
        assert_eq!(
            s.decide_at(ok, &pick_rect, &len_probe, 8),
            (SeriesAlg::Rect, Some(RECT_LADDER[3]))
        );
    }

    // Exact tree boundary (`len = 16`, `p = 127` vs `p = 128`) on BBP (`shift = 64`, `q = 1`).
    struct UnitQ;
    impl BBPSeries for UnitQ {
        no_tail!(1);
        fn p(_: u64) -> u64 {
            1
        }
        fn q(_: u64) -> u64 {
            1
        }
    }
    let s127 = DynNodeBBP::<UnitQ>::shape(&Shift(64), 1, 1 + 125, 16, 0);
    let s128 = DynNodeBBP::<UnitQ>::shape(&Shift(64), 1, 1 + 126, 16, 0);
    assert_eq!(s127.dials()[12] as usize, 127);
    assert_eq!(s128.dials()[12] as usize, 128);
    assert!(!s127.series_net_pool() && !s127.rect_net_pool());
    assert!(s128.series_net_pool() && !s128.rect_net_pool());
}

#[cfg(feature = "tune")]
#[test]
fn test_cln_tuning_03_council_threads_input_and_series_alignment() {
    use crate::tuning::tuner::council::Stack;
    use crate::tuning::tuner::measure::Level;
    use crate::tuning::tuner::sections::{
        batch_net::BatchStack, bnm1_net::Bnm1Stack, bz_top_net::BzTopStack, div_net::DivStack,
        ln_net::LnStack, mid_net::MidStack, mul_net::MulStack, rect_len::RectStack,
        series_net::SeriesStack,
    };
    use crate::utils::net::plog2;

    fn check_stack<S: Stack>(stack: &S) {
        let cands = stack.candidates(Level::Quick, false);
        assert!(!cands.is_empty(), "{}: no candidates", S::TAG);
        match S::THREADS {
            None => {
                // Static stacks have no thread input; `adjust_inputs` must leave `x` unchanged.
                let c = &cands[0];
                let mut x = c.x.clone();
                S::adjust_inputs(c, &mut x, 8);
                assert_eq!(x, c.x, "{}: static adjust_inputs mutated x", S::TAG);
            }
            Some(at) => {
                if let Some(calm) = cands.iter().find(|c| !c.pool) {
                    assert_eq!(
                        S::threads_input(calm, 8),
                        0.0,
                        "{}: calm candidate must report 0.0 threads_input",
                        S::TAG
                    );
                    let mut x = calm.x.clone();
                    S::adjust_inputs(calm, &mut x, 8);
                    assert_eq!(
                        x[at],
                        0.0,
                        "{}: calm candidate adjust_inputs(8) must zero threads slot",
                        S::TAG
                    );
                }
                if let Some(pooled) = cands.iter().find(|c| c.pool) {
                    assert_eq!(
                        S::threads_input(pooled, 8),
                        plog2(8),
                        "{}: pooled candidate must report plog2(8)",
                        S::TAG
                    );
                    assert_eq!(
                        S::threads_input(pooled, 1),
                        0.0,
                        "{}: pooled candidate on 1 thread must report 0.0",
                        S::TAG
                    );
                    let mut x8 = pooled.x.clone();
                    S::adjust_inputs(pooled, &mut x8, 8);
                    assert_eq!(x8[at], plog2(8), "{}: pooled adjust_inputs(8)", S::TAG);
                    let mut x1 = pooled.x.clone();
                    S::adjust_inputs(pooled, &mut x1, 1);
                    assert_eq!(x1[at], 0.0, "{}: pooled adjust_inputs(1)", S::TAG);
                }
            }
        }
    }

    check_stack(&BatchStack::<false>);
    check_stack(&BatchStack::<true>);
    check_stack(&Bnm1Stack);
    check_stack(&BzTopStack);
    check_stack(&DivStack);
    check_stack(&LnStack);
    check_stack(&MidStack::<false>);
    check_stack(&MidStack::<true>);
    check_stack(&MulStack::<false>);
    check_stack(&MulStack::<true>);
    check_stack(&RectStack);
    check_stack(&SeriesStack);

    // Explicitly verify `SeriesStack` and `RectStack` contain both calm (`!pool`) and pooled
    // (`pool`) candidates, and that `SeriesStack::pool` matches `len.max(tree) >= 128` while
    // `RectStack::pool` matches `len >= 128`.
    let series_cands = SeriesStack.candidates(Level::Quick, false);
    assert!(
        series_cands.iter().any(|c| !c.pool) && series_cands.iter().any(|c| c.pool),
        "SeriesStack must span both sides of SERIES_NET_POOL_FROM"
    );
    let len_idx = Shape::INPUTS.iter().position(|&n| n == "len").unwrap();
    let p_idx = Shape::INPUTS.iter().position(|&n| n == "p_limbs").unwrap();
    let t_idx = SeriesStack::THREADS.unwrap();
    let th = plog2(SERIES_NET_POOL_FROM as u64 + 1);
    for c in &series_cands {
        let want_pool = c.x[len_idx] >= th || c.x[p_idx] >= th;
        assert_eq!(c.pool, want_pool, "SeriesStack pool mismatch on {}", c.name);
        let mut x = c.x.clone();
        SeriesStack::adjust_inputs(c, &mut x, 8);
        assert_eq!(x[t_idx], if want_pool { plog2(8) } else { 0.0 });
    }

    let rect_cands = RectStack.candidates(Level::Quick, false);
    assert!(
        rect_cands.iter().any(|c| !c.pool) && rect_cands.iter().any(|c| c.pool),
        "RectStack must span both sides of SERIES_NET_POOL_FROM"
    );
    let r_len_idx = Shape::RECT_INPUTS.iter().position(|&n| n == "len").unwrap();
    let r_t_idx = RectStack::THREADS.unwrap();
    for c in &rect_cands {
        let want_pool = c.x[r_len_idx] >= th;
        assert_eq!(c.pool, want_pool, "RectStack pool mismatch on {}", c.name);
        let mut x = c.x.clone();
        RectStack::adjust_inputs(c, &mut x, 8);
        assert_eq!(x[r_t_idx], if want_pool { plog2(8) } else { 0.0 });
    }
}

// The series section's random-knob check (test_tuning.rs): series_eval_range's own pick under the
// live cost model and Horner cutoffs, and every forced algorithm, against the exact sum, for BBP,
// Engel and Hyper ranges (x of 1 to 256 bits), dynamic and static.
#[cfg(feature = "tune")]
pub(super) fn random_knob_check(rng: &mut StdRng) {
    for _ in 0..4 {
        let k = [1u64, 3, 8, 63, 65, 130][rng.gen_range(0..6)];
        let (len, t) = (rng.gen_range(1..=40), rng.gen_range(1..=300));
        let z = ((k - 1) / 64) as usize;
        let what = format!("random-knob k {k} len {len} t {t}");
        let want = want_bbp::<BbpQuad>(k, 1, 1 + t, z, len);
        check_algs::<DynNodeBBP<BbpQuad>>(&Shift(k), (1, 1 + t), z, &want, &what);
        let want = want_engel::<Exp>(k, 1, 1 + t, z, len);
        check_algs::<DynNodeEngel<Exp>>(&Shift(k), (1, 1 + t), z, &want, &what);
        let bits = [1u64, 40, 64, 130, 256][rng.gen_range(0..5)];
        let x = rand_x(bits, rng);
        let ctx = DynHyperCtx::new(&x, bits + k);
        let want = want_hyper::<Exp>(&ctx, 1, 1 + t, 0, len);
        check_algs::<DynNodeHyper<Exp>>(&ctx, (1, 1 + t), 0, &want, &format!("{what} x {bits}"));
        if len + 4 <= 64 {
            let want = want_bbp::<BbpQuad>(k, 1, 1 + t, z, len);
            check_algs::<StaticNodeBBP<64, BbpQuad>>(&Shift(k), (1, 1 + t), z, &want, &what);
            let sctx = StaticHyperCtx::<64>::new(&x, bits + k);
            let want = want_hyper::<Exp>(&ctx, 1, 1 + t, 0, len);
            check_algs::<StaticNodeHyper<64, Exp>>(&sctx, (1, 1 + t), 0, &want, &what);
        }
    }
}
