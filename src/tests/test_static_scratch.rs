//! StaticScratch (utils/mod.rs): the guard itself, the bounds its users size their guards by, and
//! the static entries' independence from whatever their scratch held.

#[cfg(debug_assertions)]
use super::SCRATCH_POISON_LOCK;
use super::{rand_nonzero_vec, structured_vec};
use crate::tuning::resolved;
use crate::utils::consts::consts::{ln2_static_sum, pi_static_sum};
use crate::utils::div::*;
use crate::utils::mul::*;
use crate::utils::series::*;
use crate::utils::sqrt::*;
#[cfg(debug_assertions)]
use crate::utils::static_scratch_poison;
use crate::utils::trans::*;
use crate::utils::{StaticScratch, FFT_ONE, NTT_ONE};
use bigbits_fft::{limb::SpectrumPlan as FftSpectrumPlan, Product as FftProduct};
use bigbits_ntt::{Bound, Product, SpectrumPlan, Tuning};
use rand::rngs::StdRng;
use rand::SeedableRng;

// ─── the guard ──────────────────────────────────────────────────────────────

#[test]
fn test_static_scratch_layout() {
    assert_eq!(StaticScratch::<7>::LEN, 7);
    assert_eq!(StaticScratch::<7, 3>::LEN, 21);
    assert_eq!(StaticScratch::<7, 2, 5>::LEN, 19);
    assert_eq!(StaticScratch::<0, 4, 3>::LEN, 3);
    assert_eq!(StaticScratch::<7, 0, 0>::LEN, 0);
    assert_eq!(StaticScratch::<7, 3, 5, 2>::LEN, 47);
    assert_eq!(StaticScratch::<7, 3, 0, 0>::LEN, 0);
    // The guard is exactly its limbs: C K N + E of them, contiguous, with a limb's alignment.
    assert_eq!(size_of::<StaticScratch<7, 3, 5, 2>>(), 8 * 47);
    assert_eq!(size_of::<StaticScratch<7, 2, 5>>(), 8 * 19);
    assert_eq!(size_of::<StaticScratch<7>>(), 8 * 7);
    assert_eq!(align_of::<StaticScratch<7, 2, 5>>(), align_of::<u64>());
}

#[test]
fn test_static_scratch_buffers_are_disjoint_and_in_order() {
    let mut g = StaticScratch::<5, 2, 3>::new();
    let base = unsafe { g.get(13) }.as_ptr() as usize;
    assert_eq!(base, &g as *const _ as usize, "the guard is the storage");
    assert!(unsafe { g.get(0) }.is_empty());

    let [a, b, c] = unsafe { g.get_splits([4, 0, 9]) };
    assert_eq!((a.len(), b.len(), c.len()), (4, 0, 9));
    assert_eq!(a.as_ptr() as usize, base);
    assert_eq!(c.as_ptr() as usize, base + 8 * 4);
    a.fill(1);
    c.fill(2);
    assert!(a.iter().all(|&l| l == 1) && c.iter().all(|&l| l == 2));

    // The tail is past the rows, which never reach it.
    let rows = unsafe { g.rows() };
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(r.len(), 5);
        assert_eq!(r.as_ptr() as usize, base + 8 * 5 * i);
    }
    let [r0, r1] = rows;
    r0.fill(3);
    r1.fill(4);
    assert!(r0.iter().all(|&l| l == 3) && r1.iter().all(|&l| l == 4));

    // With copies of the rows (a count that is a product of two parameters) the limbs are still
    // one block: the copies after one another, then the tail.
    fn copies<const I: usize>() {
        let mut g = StaticScratch::<5, I, 3, 2>::new();
        let base = &g as *const _ as usize;
        let [low, high, tail] = unsafe { g.get_splits([5 * I, 5 * I, 3]) };
        assert_eq!(low.as_ptr() as usize, base);
        assert_eq!(high.as_ptr() as usize, base + 8 * 5 * I);
        assert_eq!(tail.as_ptr() as usize, base + 8 * 10 * I);
        low.fill(1);
        high.fill(2);
        tail.fill(3);
        assert!(
            low.iter().all(|&l| l == 1)
                && high.iter().all(|&l| l == 2)
                && tail.iter().all(|&l| l == 3)
        );
        // One buffer across both copies, which neither holds alone.
        assert_eq!(unsafe { g.get(7 * I) }.len(), 7 * I);
    }
    copies::<1>();
    copies::<4>();
}

#[test]
#[should_panic(expected = "exceeds its 13 limbs")]
fn test_static_scratch_rejects_request_past_capacity() {
    let mut g = StaticScratch::<5, 2, 3>::new();
    let _ = unsafe { g.get(14) };
}

#[test]
#[should_panic(expected = "exceeds its 13 limbs")]
fn test_static_scratch_rejects_splits_past_capacity() {
    let mut g = StaticScratch::<5, 2, 3>::new();
    let _ = unsafe { g.get_splits([7, 7]) };
}

#[test]
#[should_panic(expected = "scratch split size overflow")]
fn test_static_scratch_splits_reject_size_overflow() {
    let mut g = StaticScratch::<5, 2, 3>::new();
    let _ = unsafe { g.get_splits([usize::MAX, 1]) };
}

// Debug builds fill every request, so a read of unwritten scratch sees the pattern, never a stale
// zero, and a second request doesn't see the first one's limbs.
#[cfg(debug_assertions)]
#[test]
fn test_static_scratch_debug_poison() {
    let _lock = SCRATCH_POISON_LOCK
        .lock()
        .unwrap_or_else(|e| e.into_inner());
    let default = static_scratch_poison(0x1111_2222_3333_4444);
    assert!(default != 0 && default != u64::MAX);

    let mut g = StaticScratch::<4, 1, 2>::new();
    let s = unsafe { g.get(6) };
    assert!(s.iter().all(|&l| l == 0x1111_2222_3333_4444));
    s.fill(0);
    assert_eq!(
        static_scratch_poison(!0x1111_2222_3333_4444),
        0x1111_2222_3333_4444
    );
    let [a, b] = unsafe { g.get_splits([2, 3]) };
    assert!(a
        .iter()
        .chain(b.iter())
        .all(|&l| l == !0x1111_2222_3333_4444));
    assert!(unsafe { g.rows() }[0]
        .iter()
        .all(|&l| l == !0x1111_2222_3333_4444));

    static_scratch_poison(default);
}

// ─── guard sizes ────────────────────────────────────────────────────────────

// The tunings a guard must hold a plan under: the pool's primes, and the 60-bit ones forced.
fn ntt_tiers() -> [Tuning; 2] {
    [NTT_ONE.with_wide(None), NTT_ONE.with_wide(Some(0))]
}

// The static NTT's guard is sized by the crate's lines (`Product::TABLE_SLOPE` and the rest), a
// line in la + lb, which is at most N + 1 for a product that fits N limbs. So every product and
// square that fits N has its tables and the scratch ntt_static sets aside for it (the crate's
// line, which the plan's own scratch is within) inside the guard, on either tier, down to the
// smallest N: no product is turned away to schoolbook. The balanced split and the most lopsided
// one at each length, and every length to N.
#[test]
fn test_static_ntt_guards_hold_every_product() {
    fn run<const N: usize>() {
        let cap = NttScratch::<N>::LEN;
        for out_len in 1..=N {
            let full = out_len + 1;
            for (la, lb) in [(full / 2, full - full / 2), (1, full - 1)] {
                for t in ntt_tiers() {
                    let (tables, lens_work) = Product::lens(la, lb, &t).unwrap();
                    let aside = Product::SCRATCH_TURN_SLOPE / 2 * full + Product::SCRATCH_TURN_EXTRA;
                    let work = Product::new(la, lb, &t).unwrap().scratch_len();
                    assert_eq!(lens_work, work, "N = {N}, {la} by {lb}: Product::lens matches scratch_len");
                    assert!(
                        work <= aside,
                        "N = {N}, {la} by {lb}: {work} limbs past {aside}"
                    );
                    assert!(
                        tables + work <= cap && tables + aside <= cap,
                        "N = {N}, {la} by {lb}: {tables} + {aside} limbs against {cap}"
                    );
                }
            }
        }
    }
    run::<1>();
    run::<2>();
    run::<3>();
    run::<7>();
    run::<13>();
    run::<14>();
    run::<23>();
    run::<64>();
    run::<407>();
    run::<2043>();
    run::<4200>();
    run::<16600>();
}

// A static caller sizes its plan's tables and spectrum in one pass (`SpectrumPlan::lens32`),
// matching `table_len32` and the built plan's `spectrum_len`.
#[test]
fn test_ntt_spectrum_words_are_the_plans() {
    let lens = (1..=4100).chain((1..=400).map(|i| 4100 + i * i * 7));
    for len in lens {
        for bound in [
            Bound::Terms(1),
            Bound::Terms(len as u64),
            Bound::Signed(128),
            NTT_BATCH_WIDEST,
        ] {
            let Ok((tables, words)) = SpectrumPlan::lens32(len, bound) else {
                assert!(
                    SpectrumPlan::cpu32(len, bound, &NTT_ONE).is_err(),
                    "len = {len}, {bound:?}"
                );
                continue;
            };
            let plan = SpectrumPlan::cpu32(len, bound, &NTT_ONE).unwrap();
            assert_eq!(tables, SpectrumPlan::table_len32(len, bound).unwrap(), "len = {len}, {bound:?}");
            assert_eq!(words, plan.spectrum_len(), "len = {len}, {bound:?}");
        }
    }
}

// The static batch's guards hold every span a sound shape has (it is within N), at every N and
// under the narrowest and the widest bound a sound batch asks: the plan's tables in one, a
// spectrum in each of the others.
#[test]
fn test_static_batch_guards_hold_every_span() {
    fn run<const N: usize>() {
        let (tables, spectrum) = (NttBatchTables::<N>::LEN, NttBatchSpectrum::<N>::LEN);
        for span in 1..=N {
            for bound in [Bound::Signed(128), NTT_BATCH_WIDEST] {
                let (need_t, need_s) = SpectrumPlan::lens32(span, bound).unwrap();
                assert!(
                    need_t <= tables,
                    "N = {N}, span = {span}, {bound:?}: {need_t} words of tables"
                );
                assert!(
                    need_s <= spectrum,
                    "N = {N}, span = {span}, {bound:?}: a spectrum of {need_s}"
                );
            }
        }
    }
    run::<1>();
    run::<2>();
    run::<3>();
    run::<4>();
    run::<7>();
    run::<13>();
    run::<14>();
    run::<23>();
    run::<64>();
    run::<127>();
    run::<407>();
    run::<2043>();
    run::<4200>();
    run::<16600>();
}

// Middle products: Newton's shapes (a short operand to N / 2 + 2 limbs, under a long one of N + 3)
// fit at every N, by the lines the guard is sized with; and from an N where the lines' constant
// part is small beside it, a short operand near N doesn't (its plan has five primes or more at
// 2 N points each, in the tables and again in two spectra).
#[test]
fn test_static_ntt_guards_hold_newtons_middle_products() {
    fn run<const N: usize>(past: bool) {
        for s in 3..=N / 2 + 2 {
            assert!(
                static_mid_ntt_lens::<N>(s).is_some(),
                "N = {N}, short = {s}"
            );
        }
        if past {
            assert!(
                static_mid_ntt_lens::<N>(N - 2).is_none(),
                "N = {N}: a short operand of N - 2 limbs"
            );
        }
    }
    run::<4>(false);
    run::<23>(false);
    run::<64>(false);
    run::<407>(true);
    run::<2043>(true);
    run::<4200>(true);
    run::<16600>(true);
}

// karatsuba_entry_static's guard holds what find_karatsuba_scratch asks for a product that fits N
// limbs, at the live table (karatsuba_mul panics where it runs short: it has no fallback), and
// karatsuba_sqr_entry_static's what a square that fits N asks.
#[test]
fn test_static_karatsuba_guards_hold_every_product() {
    for n in [8usize, 24, 64, 200, 513, 1024] {
        let mut most = 0;
        for s in 1..=n {
            for l in s..=n + 1 - s.min(n) {
                if l + s - 1 <= n {
                    most = most.max(find_karatsuba_scratch(l, s));
                }
            }
        }
        assert!(most <= 2 * n, "N = {n}: a product asks for {most} limbs");
    }
    for n in [8usize, 24, 64, 200, 513, 1024, 4200, 16600, 1 << 20] {
        let need = karatsuba_sqr_level_scratch((n + 1) / 2);
        assert!(need <= n + 192, "N = {n}: a square asks for {need} limbs");
    }
}

// The static FFT's guards hold every plan in reach: products (`FftScratch`), middle products
// (`FftMidScratch`), cyclic squares (`FftCyclicScratch`), and linear batches (`FftBatchTables`,
// `FftBatchSpectrum`), at every N from 1 up to 16600.
#[test]
fn test_static_fft_guards_hold_every_plan() {
    fn run<const N: usize>() {
        // Products & squares: la + lb <= N + 1.
        let cap = FftScratch::<N>::LEN;
        for out_len in 1..=N {
            let full = out_len + 1;
            for (la, lb) in [(full / 2, full - full / 2), (1, full - 1)] {
                if let Ok(plan) = FftProduct::new(la, lb, &FFT_ONE) {
                    let tables = FftProduct::table_len(la, lb, &FFT_ONE).unwrap();
                    let scratch = plan.scratch_len();
                    assert!(
                        tables + scratch <= cap,
                        "FftScratch<{N}> {la}x{lb}: {tables} + {scratch} > {cap}"
                    );
                }
            }
        }

        // Middle products: Newton's shapes s <= N / 2 + 2 fit FftMidScratch<N>.
        for s in 3..=(N / 2 + 2).min(crate::utils::FFT_MID_16BIT_CUTOFF) {
            let w = FftSpectrumPlan::term_weight(2 * s - 1, s);
            if FftSpectrumPlan::table_len(2 * s, w).is_ok() {
                assert!(
                    static_mid_fft_lens::<N>(s).is_some(),
                    "FftMidScratch<{N}> short={s} did not fit"
                );
            }
        }

        // Cyclic squares: every valid cyclic m <= N fits FftCyclicScratch<N>.
        let cyc_cap = FftCyclicScratch::<N>::LEN;
        for m in 1..=N.min(crate::utils::FFT_BNM1_16BIT_CUTOFF) {
            let w = FftSpectrumPlan::term_weight(m, m);
            if let Ok(tables) = FftSpectrumPlan::cyclic_table_len(m, w) {
                let spec = FftSpectrumPlan::cyclic(m, w, &FFT_ONE).unwrap().spectrum_len();
                assert!(
                    tables + spec <= cyc_cap,
                    "FftCyclicScratch<{N}> m={m}: {tables} + {spec} > {cyc_cap}"
                );
            }
        }

        // Linear batch tables and spectra for every span <= N.
        let (bt, bs) = (FftBatchTables::<N>::LEN, FftBatchSpectrum::<N>::LEN);
        for span in 1..=N {
            for w in [1u64, FftSpectrumPlan::term_weight(span / 2 + 1, span / 2 + 1)] {
                if let Ok(need_t) = FftSpectrumPlan::table_len(span, w) {
                    let need_s = FftSpectrumPlan::new(span, w, &FFT_ONE).unwrap().spectrum_len();
                    assert!(need_t <= bt, "FftBatchTables<{N}> span={span} w={w}: {need_t} > {bt}");
                    assert!(need_s <= bs, "FftBatchSpectrum<{N}> span={span} w={w}: {need_s} > {bs}");
                }
            }
        }
    }
    run::<1>();
    run::<2>();
    run::<3>();
    run::<7>();
    run::<13>();
    run::<23>();
    run::<64>();
    run::<407>();
    run::<2043>();
    run::<4200>();
    run::<16600>();
}

// toom_3_entry_static's guard (2 N) holds what find_toom_3_scratch asks for a product that fits N
// limbs, and toom_3_sqr_entry_static's what find_toom_3_sqr_scratch asks for a square that does.
#[test]
fn test_static_toom_3_guard_holds_every_product() {
    for n in [8usize, 24, 64, 200, 513, 1024] {
        let mut most = 0;
        for s in 1..=(n + 1) / 2 {
            for l in s..=n + 1 - s {
                most = most.max(find_toom_3_scratch(l, s));
            }
        }
        assert!(most <= 2 * n, "N = {n}: a product asks for {most} limbs");
    }
    for n in [8usize, 24, 64, 200, 513, 1024, 4200, 16600] {
        let most = (1..=(n + 1) / 2).map(find_toom_3_sqr_scratch).max().unwrap();
        assert!(most <= 2 * n, "N = {n}: a square asks for {most} limbs");
    }
}

// ─── the entries the guards changed ─────────────────────────────────────────

// The static Karatsuba entries on products whose scratch passes N (which took static-only
// variants before the guard could hold 2 N), against schoolbook.
#[test]
fn test_karatsuba_static_scratch_past_n() {
    fn run<const N: usize>(l: usize, s: usize, seed: u64) {
        assert!(l + s - 1 <= N);
        let mut rng = StdRng::seed_from_u64(seed);
        for (a, b) in [
            (rand_nonzero_vec(l, seed), rand_nonzero_vec(s, seed + 1)),
            (structured_vec(l, &mut rng), structured_vec(s, &mut rng)),
            (vec![u64::MAX; l], vec![u64::MAX; s]),
        ] {
            let mut want = vec![0; l + s - 1];
            let want_c = mul_buf(&a, &b, &mut want);
            let mut got = vec![0; l + s - 1];
            let c = karatsuba_entry_static::<N>(&a, &b, &mut got);
            assert_eq!(
                (got, c),
                (want, want_c),
                "karatsuba_entry_static::<{N}> {l}x{s}"
            );
        }
        if l == s {
            let a = rand_nonzero_vec(l, seed + 2);
            let mut want = vec![0; 2 * l - 1];
            let want_c = sqr_buf(&a, &mut want);
            let mut got = vec![0; 2 * l - 1];
            let c = karatsuba_sqr_entry_static::<N>(&a, &mut got);
            assert_eq!(
                (got, c),
                (want, want_c),
                "karatsuba_sqr_entry_static::<{N}> {l}"
            );
        }
    }
    // Near-square (the most scratch a level asks), l = 3 s (the most overall), and chunking.
    run::<599>(300, 300, 100);
    run::<600>(300, 300, 110);
    run::<600>(450, 151, 120);
    run::<600>(480, 121, 130);
    run::<1024>(512, 512, 140);
    run::<1024>(768, 257, 150);
}

// The static NTT entries at products that just fit an N that is no transform's size (the chunked
// emulation's case before the guards held the transforms whole), against schoolbook, with
// operands that stress carries. Every prime's transform is then longer than the product.
#[test]
fn test_ntt_static_transform_past_n() {
    fn run<const N: usize>(l: usize, s: usize, seed: u64) {
        assert!(l + s - 1 <= N);
        // Five primes or more, each at more points than the product has limbs.
        let points = Product::table_len(l, s, &NTT_ONE).unwrap();
        assert!(
            points > 5 * (l + s),
            "N = {N}: {points} points for {} limbs",
            l + s
        );
        let mut rng = StdRng::seed_from_u64(seed);
        for (a, b) in [
            (rand_nonzero_vec(l, seed), rand_nonzero_vec(s, seed + 1)),
            (structured_vec(l, &mut rng), structured_vec(s, &mut rng)),
            (vec![u64::MAX; l], vec![u64::MAX; s]),
        ] {
            let mut want = vec![0; l + s - 1];
            let want_c = mul_buf(&a, &b, &mut want);
            let mut got = vec![0; l + s - 1];
            let c = ntt_entry_static::<N>(&a, &b, &mut got);
            assert_eq!(
                (&got, c),
                (&want, want_c),
                "ntt_entry_static::<{N}> {l}x{s}"
            );
            // A wider output takes the top limb.
            let mut wide = vec![7; l + s + 2];
            assert_eq!(ntt_entry_static::<N>(&a, &b, &mut wide), 0);
            assert_eq!(&wide[..l + s - 1], &want[..]);
            assert_eq!(&wide[l + s - 1..], &[want_c, 0, 0]);
        }
        if l == s {
            let a = structured_vec(l, &mut rng);
            let mut want = vec![0; 2 * l - 1];
            let want_c = sqr_buf(&a, &mut want);
            let mut got = vec![0; 2 * l - 1];
            let c = ntt_sqr_entry_static::<N>(&a, &mut got);
            assert_eq!((got, c), (want, want_c), "ntt_sqr_entry_static::<{N}> {l}");
        }
    }
    run::<23>(12, 12, 200);
    run::<23>(20, 4, 210);
    run::<407>(204, 204, 220);
    run::<407>(300, 108, 230);
    run::<2043>(1022, 1022, 240);
}

// ntt_mid_mul_static is ntt_mid_mul_dyn, to the bit, wherever its plan fits the guard, and
// schoolbook past it and below three limbs. Either way mid_mul_static stays a middle product.
// `sure` is the way a shape is certain to take; with none the guard's own predicate says (a plan's
// real lengths are the target's).
#[test]
fn test_ntt_mid_mul_static_range_and_fallback() {
    fn run<const N: usize>(s: usize, sure: Option<bool>, seed: u64) {
        let ntt = static_mid_ntt_lens::<N>(s).is_some();
        if let Some(sure) = sure {
            assert_eq!(ntt, sure, "N = {N}, short = {s}");
        }
        let mut rng = StdRng::seed_from_u64(seed);
        for (long, short) in [
            (
                rand_nonzero_vec(2 * s - 1, seed),
                rand_nonzero_vec(s, seed + 1),
            ),
            (
                structured_vec(2 * s - 1, &mut rng),
                structured_vec(s, &mut rng),
            ),
            (vec![u64::MAX; 2 * s - 1], vec![u64::MAX; s]),
        ] {
            let mut want = vec![0; s];
            let want_c = if ntt {
                ntt_mid_mul_dyn(&long, &short, &mut want)
            } else {
                mid_mul_buf(&long, &short, &mut want)
            };
            let mut got = vec![0; s];
            let c = ntt_mid_mul_static::<N>(&long, &short, &mut got);
            assert_eq!(
                (got, c),
                (want, want_c),
                "ntt_mid_mul_static::<{N}> short = {s}"
            );
        }
    }
    // A long operand within N, and the few limbs past it Newton's windows reach (nonzero ones too:
    // the direct transform holds them).
    run::<407>(204, Some(true), 300);
    run::<407>(205, Some(true), 310);
    run::<2043>(1023, Some(true), 320);
    // Between: whichever the plan's lengths say. Then past the range, and too short for the
    // coefficients below the band.
    run::<407>(300, None, 330);
    run::<407>(405, Some(false), 340);
    run::<64>(2, Some(false), 350);
}

// Static BZ takes one of three frames by shape: no padded top block, one under a divisor of at
// most N / 2 limbs, and one past that (which had no room while its scratch stopped at 2 N). The
// shapes come from the top block's own predicate, so each frame runs under any preset; quotient
// and remainder against forced Knuth.
#[test]
fn test_static_bz_frames() {
    const N: usize = 2048;
    fn check(n: &[u64], d: &[u64]) {
        let ql = div_quotient_len(n.len(), d.len());
        let (mut want_r, mut want_q) = (n.to_vec(), vec![0; ql + 1]);
        let rq = division_preflight(&want_r, d, &mut want_q).unwrap();
        let want_c = div_rem_prepared_static::<N>(&mut want_r, d, &mut want_q, rq, DivAlg::Knuth);

        let (mut r, mut q) = (n.to_vec(), vec![0; ql + 1]);
        let rq = division_preflight(&r, d, &mut q).unwrap();
        let c = div_rem_prepared_static::<N>(&mut r, d, &mut q, rq, DivAlg::BZ);
        let what = format!("{}/{}", n.len(), d.len());
        assert_eq!((&q, &r, c), (&want_q, &want_r, want_c), "div_rem BZ {what}");

        let mut q = vec![0; ql + 1];
        let rq = division_preflight(n, d, &mut q).unwrap();
        let c = div_prepared_static::<N>(n, d, &mut q, rq, DivAlg::BZ);
        assert_eq!((&q, c), (&want_q, want_c), "div BZ {what}");
    }
    // The frame bz_div_core_static picks for an nl / dl division of operands with no zero limbs.
    let frame =
        |nl: usize, dl: usize| match (use_bz_for_top_block(dl, (nl - dl) % dl + 1), dl <= N / 2) {
            (false, _) => 0,
            (true, true) => 1,
            (true, false) => 2,
        };
    let shapes = (3..N).flat_map(|dl| [N, N - 1, N - dl / 2].map(move |nl| (nl, dl)));
    let mut rng = StdRng::seed_from_u64(400);
    for want in 0..3 {
        let picks: Vec<_> = shapes
            .clone()
            .filter(|&(nl, dl)| nl > dl + 8 && frame(nl, dl) == want)
            .collect();
        assert!(!picks.is_empty(), "no shape takes frame {want} at N = {N}");
        // The smallest, the largest and one between.
        for &(nl, dl) in [picks[0], picks[picks.len() / 2], picks[picks.len() - 1]].iter() {
            check(
                &rand_nonzero_vec(nl, 410 + nl as u64),
                &rand_nonzero_vec(dl, 420 + dl as u64),
            );
            check(&vec![u64::MAX; nl], &vec![u64::MAX; dl]);
            // Structured operands may shorten the effective divisor: any frame, same answer.
            check(&structured_vec(nl, &mut rng), &structured_vec(dl, &mut rng));
        }
    }
}

// ─── independence from the scratch's contents ───────────────────────────────

// Debug builds fill each request with a pattern. An output that changes with the pattern read
// scratch it hadn't written: zero-reliant code shows up here whatever the operands, and so does a
// read whose effect an approximate result's error bound would have hidden.
#[cfg(debug_assertions)]
mod poison {
    use super::*;

    // One with the top bit clear and one with it set, a small one, and all ones. Never 0.
    const PATTERNS: [u64; 4] = [0x5CA7_C4ED_5CA7_C4ED, !0x5CA7_C4ED_5CA7_C4ED, 1, u64::MAX];

    fn same_under_every_fill<T: PartialEq + std::fmt::Debug>(what: &str, mut f: impl FnMut() -> T) {
        struct Restore(u64);
        impl Drop for Restore {
            fn drop(&mut self) {
                static_scratch_poison(self.0);
            }
        }
        let _lock = SCRATCH_POISON_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let _restore = Restore(static_scratch_poison(PATTERNS[0]));
        let first = f();
        for &p in &PATTERNS[1..] {
            static_scratch_poison(p);
            assert_eq!(
                f(),
                first,
                "{what}: the output changes with the scratch's fill {p:#x}"
            );
        }
    }

    // Operands of n limbs: random, structured (zero runs, powers of two), all ones, a power of two.
    fn operands(n: usize, seed: u64) -> Vec<Vec<u64>> {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut pow2 = vec![0; n];
        pow2[n - 1] = 1 << 63;
        vec![
            rand_nonzero_vec(n, seed),
            structured_vec(n, &mut rng),
            structured_vec(n, &mut rng),
            vec![u64::MAX; n],
            pow2,
        ]
    }

    // Each of a's operands with each of b's, by index, so every kind meets a different one.
    fn pairs(l: usize, s: usize, seed: u64) -> Vec<(Vec<u64>, Vec<u64>)> {
        let (a, mut b) = (operands(l, seed), operands(s, seed + 1000));
        b.rotate_left(1);
        a.into_iter().zip(b).collect()
    }

    #[test]
    fn test_static_products_ignore_scratch_contents() {
        fn run<const N: usize>(l: usize, s: usize, seed: u64) {
            for (a, b) in pairs(l, s, seed) {
                let what = format!("N = {N}, {l}x{s}");
                let entries: [(&str, fn(&[u64], &[u64], &mut [u64]) -> u64); 4] = [
                    ("mul_static", mul_static::<N>),
                    ("karatsuba_entry_static", karatsuba_entry_static::<N>),
                    ("toom_3_entry_static", toom_3_entry_static::<N>),
                    ("ntt_entry_static", ntt_entry_static::<N>),
                ];
                for (name, mul) in entries {
                    same_under_every_fill(&format!("{name} {what}"), || {
                        let mut out = vec![0; l + s - 1];
                        let c = mul(&a, &b, &mut out);
                        (out, c)
                    });
                }
                if l == s {
                    let sqrs: [(&str, fn(&[u64], &mut [u64]) -> u64); 4] = [
                        ("sqr_static", sqr_static::<N>),
                        (
                            "karatsuba_sqr_entry_static",
                            karatsuba_sqr_entry_static::<N>,
                        ),
                        ("toom_3_sqr_entry_static", toom_3_sqr_entry_static::<N>),
                        ("ntt_sqr_entry_static", ntt_sqr_entry_static::<N>),
                    ];
                    for (name, sqr) in sqrs {
                        same_under_every_fill(&format!("{name} {what}"), || {
                            let mut out = vec![0; 2 * l - 1];
                            let c = sqr(&a, &mut out);
                            (out, c)
                        });
                    }
                }
            }
        }
        run::<600>(300, 300, 1);
        run::<600>(450, 151, 2);
        run::<407>(204, 204, 3);
        run::<407>(350, 58, 4);
        run::<256>(100, 100, 5);
        run::<23>(12, 12, 6);
    }

    #[test]
    fn test_static_high_and_middle_products_ignore_scratch_contents() {
        fn hi<const N: usize>(l: usize, s: usize, o: usize, seed: u64) {
            for (a, b) in pairs(l, s, seed) {
                let what = format!("N = {N}, {l}x{s} into {o}");
                same_under_every_fill(&format!("hi_mul_static {what}"), || {
                    let mut out = vec![0; o];
                    let c = hi_mul_static::<N>(&a, &b, &mut out);
                    (out, c)
                });
                same_under_every_fill(&format!("hi_mul_guarded_static {what}"), || {
                    let mut out = vec![0; o];
                    let c = hi_mul_guarded_static::<N>(&a, &b, &mut out);
                    (out, c)
                });
                if l == s {
                    same_under_every_fill(&format!("hi_sqr_static {what}"), || {
                        let mut out = vec![0; o];
                        let c = hi_sqr_static::<N>(&a, &mut out);
                        (out, c)
                    });
                    same_under_every_fill(&format!("hi_sqr_guarded_static {what}"), || {
                        let mut out = vec![0; o];
                        let c = hi_sqr_guarded_static::<N>(&a, &mut out);
                        (out, c)
                    });
                }
            }
        }
        // One N-limb product, and windows too wide for it (the split sub-products), to out = N.
        hi::<256>(256, 256, 100, 10);
        hi::<256>(256, 256, 126, 11);
        hi::<256>(256, 256, 200, 12);
        hi::<256>(256, 256, 255, 13);
        hi::<256>(256, 256, 256, 14);
        hi::<256>(256, 90, 200, 15);
        hi::<257>(257, 257, 257, 16);

        fn mid<const N: usize>(s: usize, seed: u64) {
            for (long, short) in pairs(2 * s - 1, s, seed) {
                let what = format!("N = {N}, short = {s}");
                same_under_every_fill(&format!("ntt_mid_mul_static {what}"), || {
                    let mut out = vec![0; s];
                    let c = ntt_mid_mul_static::<N>(&long, &short, &mut out);
                    (out, c)
                });
                same_under_every_fill(&format!("mid_mul_static {what}"), || {
                    let mut out = vec![0; s];
                    let c = mid_mul_static::<N>(&long, &short, &mut out);
                    (out, c)
                });
            }
        }
        mid::<407>(204, 20);
        mid::<407>(205, 21);
        mid::<407>(300, 22);
        mid::<256>(40, 23);
    }

    // The static batch on each of its ways: the dispatcher sent to the NTT batch from any span
    // and term by term, and the engine alone. Every prime's transform is at least the span, so a
    // spectrum and the tables run in limbs past a row of N in each guard.
    #[test]
    fn test_static_batches_ignore_scratch_contents() {
        fn run<const N: usize>(lens: [usize; 4], seed: u64) {
            let z = Form::<4>::zero;
            let forms = [
                z().with::<0, 1>(Coef::ONE),
                z().with::<2, 3>(Coef::NEG_ONE),
                z().with::<0, 2>(Coef { sh: 7, neg: false })
                    .with::<1, 3>(Coef::NEG_ONE),
            ];
            let kinds: [Vec<Vec<u64>>; 4] =
                std::array::from_fn(|i| operands(lens[i], seed + i as u64));
            for round in 0..kinds[0].len() {
                // A different kind of operand for each input.
                let ins: [&[u64]; 4] =
                    std::array::from_fn(|i| &kinds[i][(round + i) % kinds[i].len()][..]);
                let what = format!("N = {N}, {lens:?}, round {round}");
                let route = ntt_batch_mul_static_at::<N, 4, 3>(
                    ins,
                    &forms,
                    [&mut [0; N], &mut [0; N], &mut [0; N]],
                    BatchSplit::Solved,
                    None,
                );
                assert_eq!(
                    route.unwrap().map(|(_, route)| route),
                    [BatchRoute::Ntt; 3],
                    "{what}"
                );
                let make_static_net = |prefer: [f32; 3]| -> Vec<f32> {
                    let (i, h, o) = crate::tuning::schema::BATCH_STATIC_NET;
                    let (i, h, o) = (i as usize, h as usize, o as usize);
                    let mut w = vec![0.0f32; crate::utils::net::len(i, h, o)];
                    let b = i * h + h + h * o;
                    w[b..b + 3].copy_from_slice(&prefer);
                    w
                };
                let net_fft = make_static_net([0.0, 2.0, 1.0]);
                let net_ntt = make_static_net([0.0, 1.0, 2.0]);
                let net_terms = make_static_net([2.0, 0.0, 0.0]);
                for (name, kn) in [
                    ("the FFT batch", BatchStaticKnobs { terms_to: 0, net: &net_fft }),
                    ("the NTT batch", BatchStaticKnobs { terms_to: 0, net: &net_ntt }),
                    ("term by term", BatchStaticKnobs { terms_to: usize::MAX, net: &net_terms }),
                ] {
                    same_under_every_fill(&format!("batch_mul_static, {name}, {what}"), || {
                        let mut outs = [vec![0; N], vec![0; N], vec![0; N]];
                        let [x, y, w] = &mut outs;
                        let done =
                            batch_mul_static_at::<N, 4, 3>(ins, &forms, [x, y, w], &kn)
                                .unwrap();
                        (outs, done)
                    });
                }
                same_under_every_fill(&format!("ntt_batch_mul_static {what}"), || {
                    let mut outs = [vec![0; N], vec![0; N], vec![0; N]];
                    let [x, y, w] = &mut outs;
                    let signs = ntt_batch_mul_static::<N, 4, 3>(ins, &forms, [x, y, w]).unwrap();
                    (outs, signs)
                });
            }
        }
        // An N that is a transform's size, and N = 23 and 407, which are none's.
        run::<600>([300, 290, 150, 140], 30);
        run::<256>([100, 60, 90, 80], 31);
        run::<23>([11, 11, 10, 10], 32);
        run::<407>([203, 203, 203, 202], 33);
    }

    #[test]
    fn test_static_powers_ignore_scratch_contents() {
        for (i, buf) in operands(5, 30).into_iter().enumerate() {
            for pow in [0usize, 1, 2, 7, 12, 13] {
                let (_, len) = powi_sz(&buf, pow);
                same_under_every_fill(
                    &format!("powi_static_entry operand {i}, power {pow}"),
                    || {
                        let mut out = vec![0x33; len];
                        powi_static_entry::<96>(&buf, pow, &mut out);
                        out
                    },
                );
            }
        }
    }

    #[test]
    fn test_static_divisions_ignore_scratch_contents() {
        fn run<const N: usize>(nl: usize, dl: usize, seed: u64) {
            let ql = div_quotient_len(nl, dl);
            for (n, d) in pairs(nl, dl, seed) {
                let what = format!("N = {N}, {nl}/{dl}");
                same_under_every_fill(&format!("div_static {what}"), || {
                    let mut q = vec![0; ql + 1];
                    let c = div_static::<N>(&n, &d, &mut q);
                    (q, c)
                });
                same_under_every_fill(&format!("div_rem_static {what}"), || {
                    let (mut r, mut q) = (n.clone(), vec![0; ql + 1]);
                    let c = div_rem_static::<N>(&mut r, &d, &mut q);
                    (r, q, c)
                });
                if ql >= 4 {
                    same_under_every_fill(&format!("hi_div_static {what}"), || {
                        let mut q = vec![0; ql / 2];
                        let c = hi_div_static::<N>(&n, &d, &mut q);
                        (q, c)
                    });
                }
                for alg in [DivAlg::Knuth, DivAlg::BZ, DivAlg::NR] {
                    same_under_every_fill(&format!("div_prepared_static {alg:?} {what}"), || {
                        let mut q = vec![0; ql + 1];
                        let c = division_preflight(&n, &d, &mut q)
                            .map(|r| div_prepared_static::<N>(&n, &d, &mut q, r, alg));
                        (q, c)
                    });
                    same_under_every_fill(
                        &format!("div_rem_prepared_static {alg:?} {what}"),
                        || {
                            let (mut r, mut q) = (n.clone(), vec![0; ql + 1]);
                            let c = division_preflight(&r, &d, &mut q).map(|rq| {
                                div_rem_prepared_static::<N>(&mut r, &d, &mut q, rq, alg)
                            });
                            (r, q, c)
                        },
                    );
                }
            }
        }
        run::<512>(400, 200, 40);
        run::<512>(500, 37, 41);
        run::<512>(512, 255, 42);
        run::<512>(512, 300, 43);
        run::<512>(300, 150, 44);
        run::<512>(256, 200, 45);
        run::<64>(64, 30, 46);

        fn rcp<const N: usize>(dl: usize, rl: usize, seed: u64) {
            for (i, d) in operands(dl, seed).into_iter().enumerate() {
                let what = format!("N = {N}, a {rl}-limb reciprocal of {dl} limbs (operand {i})");
                same_under_every_fill(&format!("rcp_static {what}"), || {
                    let mut r = vec![0; rl];
                    rcp_static::<N>(&d, &mut r);
                    r
                });
                for alg in [RcpAlg::Knuth, RcpAlg::NR] {
                    same_under_every_fill(&format!("rcp_prepared_static {alg:?} {what}"), || {
                        let mut r = vec![0; rl];
                        if reciprocal_preflight(&d, &r) {
                            rcp_prepared_static::<N>(&d, &mut r, alg);
                        }
                        r
                    });
                }
            }
        }
        rcp::<512>(100, 200, 50);
        rcp::<512>(300, 510, 51);
        rcp::<512>(512, 512, 52);
        rcp::<512>(1, 40, 53);
        rcp::<12>(12, 12, 54);
    }

    #[test]
    fn test_static_roots_ignore_scratch_contents() {
        fn run<const N: usize>(xl: usize, sl: usize, seed: u64) {
            for (i, x) in operands(xl, seed).into_iter().enumerate() {
                let roots: [(&str, fn(&mut [u64], &mut [u64])); 3] = [
                    ("sqrt_static", sqrt_static::<N>),
                    ("sqrt_only_static", sqrt_only_static::<N>),
                    ("sqrt_approx_static", sqrt_approx_static::<N>),
                ];
                for (name, root) in roots {
                    let what = format!("{name}::<{N}> {xl} limbs to {sl} (operand {i})");
                    same_under_every_fill(&what, || {
                        let (mut x, mut s) = (x.clone(), vec![0; sl]);
                        root(&mut x, &mut s);
                        // Only the exact root leaves x specified.
                        (s, (name == "sqrt_static").then_some(x))
                    });
                }
            }
        }
        run::<256>(200, 100, 60);
        run::<256>(199, 100, 61);
        run::<256>(256, 128, 62);
        run::<256>(129, 128, 63);
        run::<64>(20, 10, 64);
    }

    #[test]
    fn test_static_series_and_constants_ignore_scratch_contents() {
        const N: usize = 64;
        let x = rand_nonzero_vec(3, 70);
        for len in [1usize, 5, 20, 40, N - 2] {
            let engel = Engel::<Exp>::new(5);
            same_under_every_fill(&format!("series_eval_static Engel, {len} limbs"), || {
                let mut out = vec![0; len];
                let r = series_eval_static::<N, _>(&engel, &mut out);
                (out, r)
            });
            let hyper = Hyper::<Exp>::new(&x, 600).unwrap();
            same_under_every_fill(&format!("series_eval_static Hyper, {len} limbs"), || {
                let mut out = vec![0; len];
                let r = series_eval_static::<N, _>(&hyper, &mut out);
                (out, r)
            });
            same_under_every_fill(&format!("binary splitting, Hyper, {len} limbs"), || {
                let mut out = vec![0; len];
                let r = series_eval_static_at::<N, _>(&hyper, &mut out, SeriesAlg::BinSplit);
                (out, r)
            });
            let atanh = Bbp::<ATanh>::new(70);
            same_under_every_fill(&format!("series_eval_static Bbp, {len} limbs"), || {
                let mut out = vec![0; len];
                let r = series_eval_static::<N, _>(&atanh, &mut out);
                (out, r)
            });
        }
        // Horner and rect where both are eligible: the accumulator fits N.
        for len in [5usize, 20, 40] {
            let hyper = Hyper::<Exp>::new(&x, 600).unwrap();
            for alg in [SeriesAlg::Horner, SeriesAlg::Rect] {
                same_under_every_fill(&format!("{alg:?}, Hyper, {len} limbs"), || {
                    let mut out = vec![0; len];
                    let r = series_eval_static_at::<N, _>(&hyper, &mut out, alg);
                    (out, r)
                });
            }
        }
        for len in [1usize, 20, N - 3] {
            same_under_every_fill(&format!("ln2_static_sum, {len} limbs"), || {
                let mut out = vec![0; len];
                let r = ln2_static_sum::<N>(&mut out, 1);
                (out, r)
            });
            same_under_every_fill(&format!("pi_static_sum, {len} limbs"), || {
                let mut out = vec![0; len];
                let r = pi_static_sum::<N>(&mut out);
                (out, r)
            });
        }
    }

    #[test]
    fn test_static_exp_and_ln_ignore_scratch_contents() {
        const N: usize = 96;
        for (o, seed) in [(1usize, 80u64), (20, 81), (60, 82), (N - 4, 83)] {
            for (i, x) in operands(o.min(30) + 2, seed).into_iter().enumerate() {
                for m in [-(x.len() as i64), -1] {
                    same_under_every_fill(
                        &format!("exp_static {o} limbs, m = {m} (operand {i})"),
                        || {
                            let mut out = vec![0; o];
                            let r = exp_static::<N>(&x, m, &mut out);
                            (out, r)
                        },
                    );
                }
                for m in [-(x.len() as i64), -(x.len() as i64) + 1, 3] {
                    same_under_every_fill(
                        &format!("ln_static {o} limbs, m = {m} (operand {i})"),
                        || {
                            let mut out = vec![0; o];
                            let r = ln_static::<N>(&x, m, &mut out);
                            (out, r)
                        },
                    );
                    let what = format!("ln_agm_static_at {o} limbs, m = {m} (operand {i})");
                    same_under_every_fill(&what, || {
                        let mut out = vec![0; o];
                        let r = ln_agm_static_at::<N, { resolved::ln::STATIC_AGM_TERMS }>(
                            &x, m, &mut out,
                        );
                        (out, r)
                    });
                }
            }
        }
    }

    #[test]
    fn test_static_theta_and_agm_ignore_scratch_contents() {
        const N: usize = 96;
        for (i, x) in operands(3, 90).into_iter().enumerate() {
            for l in [2u64, 70, 130] {
                for (w2, w3) in [(N - 2, N - 1), (40, 41), (1, 1)] {
                    for mode in [
                        ThetaMode::Auto,
                        ThetaMode::Serial,
                        ThetaMode::Parallel { threads: false },
                        ThetaMode::Parallel { threads: true },
                    ] {
                        let what =
                            format!("theta_static_at {mode:?}, l = {l}, {w2}/{w3} (operand {i})");
                        same_under_every_fill(&what, || {
                            let (mut th2, mut th3) = (vec![0; w2], vec![0; w3]);
                            let r =
                                theta_static_at::<N, 3>(&x, bits(&x) + l, &mut th2, &mut th3, mode);
                            (th2, th3, r)
                        });
                    }
                }
            }
        }
        for l in [4usize, 30, N - 2] {
            for (a, b) in pairs(l, l, 95 + l as u64) {
                same_under_every_fill(&format!("agm_static, {l} limbs"), || {
                    let mut out = vec![0; l];
                    let r = agm_static::<N>(&a, &b, &mut out);
                    (out, r)
                });
            }
        }
    }
}
