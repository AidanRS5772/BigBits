//! StaticScratch (utils/mod.rs): the guard itself, the bounds its users size their guards by, and
//! the static entries' independence from whatever their scratch held.

#[cfg(debug_assertions)]
use super::SCRATCH_POISON_LOCK;
use super::{rand_nonzero_vec, structured_vec};
#[cfg(debug_assertions)]
use crate::tuning::resolved;
#[cfg(debug_assertions)]
use crate::utils::consts::{ln2_static_sum, pi_static_sum};
use crate::utils::div::*;
use crate::utils::mul::*;
#[cfg(debug_assertions)]
use crate::utils::series::*;
#[cfg(debug_assertions)]
use crate::utils::sqrt::*;
#[cfg(debug_assertions)]
use crate::utils::trans::*;
#[cfg(debug_assertions)]
use crate::utils::utils::bits;
#[cfg(debug_assertions)]
use crate::utils::{assume_init_ref, init_zero, static_scratch_poison};
use crate::utils::{init_fill, StaticScratch, FFT_ONE, NTT_ONE};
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
    let base = g.get_uninit(13).as_ptr() as usize;
    assert_eq!(base, &g as *const _ as usize, "the guard is the storage");
    assert!(g.get_uninit(0).is_empty());

    let [a, b, c] = g.get_splits_uninit([4, 0, 9]);
    assert_eq!((a.len(), b.len(), c.len()), (4, 0, 9));
    assert_eq!(a.as_ptr() as usize, base);
    assert_eq!(c.as_ptr() as usize, base + 8 * 4);
    let a = init_fill(a, 1);
    let c = init_fill(c, 2);
    assert!(a.iter().all(|&l| l == 1) && c.iter().all(|&l| l == 2));

    // The tail is past the rows, which never reach it.
    let rows = g.rows_uninit();
    for (i, r) in rows.iter().enumerate() {
        assert_eq!(r.len(), 5);
        assert_eq!(r.as_ptr() as usize, base + 8 * 5 * i);
    }
    let [r0, r1] = rows;
    let r0 = init_fill(r0, 3);
    let r1 = init_fill(r1, 4);
    assert!(r0.iter().all(|&l| l == 3) && r1.iter().all(|&l| l == 4));

    // With copies of the rows (a count that is a product of two parameters) the limbs are still
    // one block: the copies after one another, then the tail.
    fn copies<const I: usize>() {
        let mut g = StaticScratch::<5, I, 3, 2>::new();
        let base = &g as *const _ as usize;
        let [low, high, tail] = g.get_splits_uninit([5 * I, 5 * I, 3]);
        assert_eq!(low.as_ptr() as usize, base);
        assert_eq!(high.as_ptr() as usize, base + 8 * 5 * I);
        assert_eq!(tail.as_ptr() as usize, base + 8 * 10 * I);
        let low = init_fill(low, 1);
        let high = init_fill(high, 2);
        let tail = init_fill(tail, 3);
        assert!(
            low.iter().all(|&l| l == 1)
                && high.iter().all(|&l| l == 2)
                && tail.iter().all(|&l| l == 3)
        );
        // One buffer across both copies, which neither holds alone.
        assert_eq!(g.get_uninit(7 * I).len(), 7 * I);
    }
    copies::<1>();
    copies::<4>();
}

#[test]
#[should_panic(expected = "exceeds its 13 limbs")]
fn test_static_scratch_rejects_request_past_capacity() {
    let mut g = StaticScratch::<5, 2, 3>::new();
    let _ = g.get_uninit(14);
}

#[test]
#[should_panic(expected = "exceeds its 13 limbs")]
fn test_static_scratch_rejects_splits_past_capacity() {
    let mut g = StaticScratch::<5, 2, 3>::new();
    let _ = g.get_splits_uninit([7, 7]);
}

#[test]
#[should_panic(expected = "scratch split size overflow")]
fn test_static_scratch_splits_reject_size_overflow() {
    let mut g = StaticScratch::<5, 2, 3>::new();
    let _ = g.get_splits_uninit([usize::MAX, 1]);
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
    let s = g.get_uninit(6);
    // SAFETY: `get_uninit` fills with poison under `debug_assertions`.
    assert!(unsafe { assume_init_ref(s) }
        .iter()
        .all(|&l| l == 0x1111_2222_3333_4444));
    init_zero(s);
    assert_eq!(
        static_scratch_poison(!0x1111_2222_3333_4444),
        0x1111_2222_3333_4444
    );
    let [a, b] = g.get_splits_uninit([2, 3]);
    // SAFETY: `get_splits_uninit` fills with poison under `debug_assertions`.
    assert!(unsafe { assume_init_ref(a) }
        .iter()
        .chain(unsafe { assume_init_ref(b) }.iter())
        .all(|&l| l == !0x1111_2222_3333_4444));
    // SAFETY: `rows_uninit` fills with poison under `debug_assertions`.
    assert!(unsafe { assume_init_ref(g.rows_uninit()[0]) }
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
                    let aside =
                        Product::SCRATCH_TURN_SLOPE / 2 * full + Product::SCRATCH_TURN_EXTRA;
                    let work = Product::new(la, lb, &t).unwrap().scratch_len();
                    assert_eq!(
                        lens_work, work,
                        "N = {N}, {la} by {lb}: Product::lens matches scratch_len"
                    );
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
            assert_eq!(
                tables,
                SpectrumPlan::table_len32(len, bound).unwrap(),
                "len = {len}, {bound:?}"
            );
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
                let spec = FftSpectrumPlan::cyclic(m, w, &FFT_ONE)
                    .unwrap()
                    .spectrum_len();
                assert!(
                    tables + spec <= cyc_cap,
                    "FftCyclicScratch<{N}> m={m}: {tables} + {spec} > {cyc_cap}"
                );
            }
        }

        // Linear batch tables and spectra for every span <= N.
        let (bt, bs) = (FftBatchTables::<N>::LEN, FftBatchSpectrum::<N>::LEN);
        for span in 1..=N {
            for w in [
                1u64,
                FftSpectrumPlan::term_weight(span / 2 + 1, span / 2 + 1),
            ] {
                if let Ok(need_t) = FftSpectrumPlan::table_len(span, w) {
                    let need_s = FftSpectrumPlan::new(span, w, &FFT_ONE)
                        .unwrap()
                        .spectrum_len();
                    assert!(
                        need_t <= bt,
                        "FftBatchTables<{N}> span={span} w={w}: {need_t} > {bt}"
                    );
                    assert!(
                        need_s <= bs,
                        "FftBatchSpectrum<{N}> span={span} w={w}: {need_s} > {bs}"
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
        let most = (1..=(n + 1) / 2)
            .map(find_toom_3_sqr_scratch)
            .max()
            .unwrap();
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
                    (
                        "the FFT batch",
                        BatchStaticKnobs {
                            terms_to: 0,
                            net: &net_fft,
                        },
                    ),
                    (
                        "the NTT batch",
                        BatchStaticKnobs {
                            terms_to: 0,
                            net: &net_ntt,
                        },
                    ),
                    (
                        "term by term",
                        BatchStaticKnobs {
                            terms_to: usize::MAX,
                            net: &net_terms,
                        },
                    ),
                ] {
                    same_under_every_fill(&format!("batch_mul_static, {name}, {what}"), || {
                        let mut outs = [vec![0; N], vec![0; N], vec![0; N]];
                        let [x, y, w] = &mut outs;
                        let done =
                            batch_mul_static_at::<N, 4, 3>(ins, &forms, [x, y, w], &kn).unwrap();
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

// ─── sound MaybeUninit scratch, DynScratch pool & net::pick (Miri-clean) ────

mod sound_scratch_and_net {
    #[cfg(debug_assertions)]
    use super::SCRATCH_POISON_LOCK;
    #[cfg(debug_assertions)]
    use crate::utils::static_scratch_poison;
    use crate::utils::{
        assume_init_mut, assume_init_ref, init_copy, init_fill, init_zero, net, split_uninit_off,
        DynScratch, StaticScratch,
    };
    use core::mem::MaybeUninit;

    #[cfg(debug_assertions)]
    struct RestorePoison(u64);
    #[cfg(debug_assertions)]
    impl Drop for RestorePoison {
        fn drop(&mut self) {
            static_scratch_poison(self.0);
        }
    }

    #[test]
    fn test_static_scratch_uninit_layout_and_disjoint_splits() {
        let mut g = StaticScratch::<5, 2, 3>::new();
        let base = &g as *const _ as usize;
        assert!(g.get_uninit(0).is_empty());
        assert_eq!(g.get_uninit(13).as_ptr() as usize, base);

        let [a, b, c] = g.get_splits_uninit([4, 0, 9]);
        assert_eq!((a.len(), b.len(), c.len()), (4, 0, 9));
        assert_eq!(a.as_ptr() as usize, base);
        assert_eq!(c.as_ptr() as usize, base + 8 * 4);
        let a = init_fill(a, 0xAAAA);
        let b = init_zero(b);
        let c = init_copy(c, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        assert_eq!(a, &[0xAAAA; 4]);
        assert!(b.is_empty());
        assert_eq!(c, &[1, 2, 3, 4, 5, 6, 7, 8, 9]);

        let rows = g.rows_uninit();
        for (i, r) in rows.iter().enumerate() {
            assert_eq!(r.len(), 5);
            assert_eq!(r.as_ptr() as usize, base + 8 * 5 * i);
        }
        let [r0, r1] = rows;
        let r0 = init_fill(r0, 11);
        let r1 = init_fill(r1, 22);
        assert_eq!(r0, &[11; 5]);
        assert_eq!(r1, &[22; 5]);

        // Multi-copy (`C = 2`) layout stays contiguous across `body` and `tail`.
        fn copies<const I: usize>() {
            let mut g = StaticScratch::<5, I, 3, 2>::new();
            let base = &g as *const _ as usize;
            let [low, high, tail] = g.get_splits_uninit([5 * I, 5 * I, 3]);
            assert_eq!(low.as_ptr() as usize, base);
            assert_eq!(high.as_ptr() as usize, base + 8 * 5 * I);
            assert_eq!(tail.as_ptr() as usize, base + 8 * 10 * I);
            assert!(init_fill(low, 1).iter().all(|&v| v == 1));
            assert!(init_fill(high, 2).iter().all(|&v| v == 2));
            assert!(init_fill(tail, 3).iter().all(|&v| v == 3));
            assert_eq!(g.get_uninit(7 * I).len(), 7 * I);
        }
        copies::<1>();
        copies::<4>();

        // Zero-sized scratch, empty split list (M = 0), and zero-body / nonzero-tail scratch.
        let mut z = StaticScratch::<0, 0, 0, 0>::new();
        assert!(z.get_uninit(0).is_empty());
        let [z0, z1] = z.get_splits_uninit([0, 0]);
        assert!(z0.is_empty() && z1.is_empty());
        let []: [&mut [MaybeUninit<u64>]; 0] = z.get_splits_uninit([]);

        let mut tail_only = StaticScratch::<7, 0, 3>::new();
        assert_eq!(init_fill(tail_only.get_uninit(3), 99), &[99, 99, 99]);
    }

    #[test]
    #[should_panic(expected = "exceeds its 13 limbs")]
    fn test_static_scratch_uninit_rejects_past_capacity() {
        let mut g = StaticScratch::<5, 2, 3>::new();
        let _ = g.get_uninit(14);
    }

    #[test]
    #[should_panic(expected = "exceeds its 13 limbs")]
    fn test_static_scratch_splits_uninit_rejects_past_capacity() {
        let mut g = StaticScratch::<5, 2, 3>::new();
        let _ = g.get_splits_uninit([7, 7]);
    }

    #[test]
    #[should_panic(expected = "scratch split size overflow")]
    fn test_static_scratch_splits_uninit_rejects_overflow() {
        let mut g = StaticScratch::<5, 2, 3>::new();
        let _ = g.get_splits_uninit([usize::MAX, 1]);
    }

    #[test]
    fn test_uninit_helpers_init_zero_fill_copy_split_and_assume() {
        let mut g = StaticScratch::<16>::new();

        // Empty slices work for all helpers.
        assert!(init_zero(g.get_uninit(0)).is_empty());
        assert!(init_fill(g.get_uninit(0), 42).is_empty());
        assert!(init_copy(g.get_uninit(0), &[]).is_empty());

        // `init_fill` then `init_zero` over the same storage.
        let s = g.get_uninit(6);
        assert_eq!(init_fill(s, u64::MAX), &[u64::MAX; 6]);
        assert_eq!(init_zero(s), &[0; 6]);

        // `init_copy` returns a borrow tied to `dst`, not `src`.
        let copied = {
            let local = [10u64, 20, 30, 40];
            init_copy(g.get_uninit(4), &local)
        };
        assert_eq!(copied, &[10, 20, 30, 40]);

        // `split_uninit_off` yields disjoint non-overlapping slices that can be mutated together.
        let mut rest = g.get_uninit(9);
        let p0 = split_uninit_off(&mut rest, 3);
        let p1 = split_uninit_off(&mut rest, 0);
        let p2 = split_uninit_off(&mut rest, 2);
        let p3 = split_uninit_off(&mut rest, 4);
        assert!(rest.is_empty());

        let i0 = init_copy(p0, &[1, 2, 3]);
        let i1 = init_zero(p1);
        let i2 = init_fill(p2, 77);
        for (idx, slot) in p3.iter_mut().enumerate() {
            slot.write(100 + idx as u64);
        }
        // SAFETY: every element of `p3` was just initialized via `MaybeUninit::write`.
        let r3 = unsafe { assume_init_ref(p3) };
        assert_eq!(r3, &[100, 101, 102, 103]);
        // SAFETY: every element of `p3` is initialized.
        let m3 = unsafe { assume_init_mut(p3) };
        m3[2] = 999;

        assert_eq!(i0, &[1, 2, 3]);
        assert!(i1.is_empty());
        assert_eq!(i2, &[77, 77]);
        assert_eq!(m3, &[100, 101, 999, 103]);
    }

    #[test]
    #[should_panic(expected = "init_copy length mismatch")]
    fn test_init_copy_length_mismatch_panics() {
        let mut g = StaticScratch::<4>::new();
        let _ = init_copy(g.get_uninit(3), &[1, 2]);
    }

    #[test]
    #[should_panic(expected = "split_uninit_off request of 4 limbs exceeds remaining 3 limbs")]
    fn test_split_uninit_off_past_len_panics() {
        let mut g = StaticScratch::<4>::new();
        let mut rest = g.get_uninit(3);
        let _ = split_uninit_off(&mut rest, 4);
    }

    #[test]
    fn test_split_uninit_off_preserves_rest_on_panic() {
        let mut g = StaticScratch::<4>::new();
        let mut rest = g.get_uninit(3);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _ = split_uninit_off(&mut rest, 4);
        }));
        assert!(res.is_err());
        assert_eq!(
            rest.len(),
            3,
            "rest must stay intact after out-of-bounds panic"
        );
        assert_eq!(init_fill(rest, 55), &[55, 55, 55]);
    }

    #[cfg(debug_assertions)]
    #[test]
    fn test_static_scratch_uninit_debug_poison() {
        let _lock = SCRATCH_POISON_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let p1 = 0x1234_5678_9ABC_DEF0u64;
        let p2 = !p1;
        let _restore = RestorePoison(static_scratch_poison(p1));

        let mut g = StaticScratch::<4, 2, 2>::new();
        let s = g.get_uninit(10);
        // SAFETY: `get_uninit` fills with poison under `debug_assertions`.
        assert_eq!(unsafe { assume_init_ref(s) }, &[p1; 10]);
        init_zero(s);

        static_scratch_poison(p2);
        let [a, b] = g.get_splits_uninit([3, 5]);
        // SAFETY: `get_splits_uninit` fills with poison under `debug_assertions`.
        assert_eq!(unsafe { assume_init_ref(a) }, &[p2; 3]);
        assert_eq!(unsafe { assume_init_ref(b) }, &[p2; 5]);

        let [r0, r1] = g.rows_uninit();
        // SAFETY: `rows_uninit` fills with poison under `debug_assertions`.
        assert_eq!(unsafe { assume_init_ref(r0) }, &[p2; 4]);
        assert_eq!(unsafe { assume_init_ref(r1) }, &[p2; 4]);
    }

    #[test]
    fn test_dyn_scratch_acquire_get_uninit_and_drop_reuse() {
        std::thread::spawn(|| {
            // Zero-length requests do not allocate or pollute the pool.
            {
                let mut s = DynScratch::acquire();
                assert!(s.get_uninit(0).is_empty());
            }

            // First allocation of 64 limbs is returned to the pool on Drop and reused on next acquire.
            let p64 = {
                let mut s = DynScratch::acquire();
                let buf = s.get_uninit(64);
                let ptr = buf.as_ptr() as usize;
                init_fill(buf, 0xBEEF);
                ptr
            };

            let mut s = DynScratch::acquire();
            let buf = s.get_uninit(32);
            assert_eq!(buf.as_ptr() as usize, p64, "pooled buffer should be reused");
            assert_eq!(init_fill(buf, 0xCAFE), &[0xCAFE; 32]);

            // Disjoint splits from the same reused buffer.
            let [a, b, c] = s.get_splits_uninit([10, 0, 22]);
            assert_eq!(a.as_ptr() as usize, p64);
            assert_eq!(c.as_ptr() as usize, p64 + 8 * 10);
            let a = init_fill(a, 1);
            let b = init_zero(b);
            let c = init_fill(c, 2);
            assert_eq!(a, &[1; 10]);
            assert!(b.is_empty());
            assert_eq!(c, &[2; 22]);

            // Dynamic-count uninit splits.
            let mut vec_splits = s.get_split_vec_uninit([5, 7, 0, 4].into_iter());
            assert_eq!(vec_splits.len(), 4);
            assert_eq!(vec_splits[0].as_ptr() as usize, p64);
            assert_eq!(vec_splits[1].as_ptr() as usize, p64 + 8 * 5);
            assert_eq!(vec_splits[3].as_ptr() as usize, p64 + 8 * 12);
            assert_eq!(init_fill(vec_splits[0], 3), &[3; 5]);
            assert_eq!(init_fill(vec_splits[1], 4), &[4; 7]);
            assert!(init_zero(vec_splits[2]).is_empty());
            assert_eq!(init_fill(vec_splits[3], 5), &[5; 4]);

            // Growing past current capacity via `get_uninit`, `get_splits_uninit`, and
            // `get_split_vec_uninit` reallocates cleanly without touching stale bytes.
            let big = init_fill(s.get_uninit(128), 0x5555);
            assert_eq!(big, &[0x5555; 128]);
            let [g0, g1] = s.get_splits_uninit([4, 6]);
            assert_eq!(init_copy(g0, &[10, 20, 30, 40]), &[10, 20, 30, 40]);
            assert_eq!(init_zero(g1), &[0; 6]);
            let mut gv = s.get_split_vec_uninit([3, 5].into_iter());
            assert_eq!(init_zero(gv[0]), &[0; 3]);
            assert_eq!(init_zero(gv[1]), &[0; 5]);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_dyn_scratch_acquire_for_and_best_fit_swap() {
        std::thread::spawn(|| {
            // Seed the thread's pool with three distinct capacities: 16, 256, 64.
            let (p16, p256, p64) = {
                let mut s16 = DynScratch::acquire_for(16);
                let mut s256 = DynScratch::acquire_for(256);
                let mut s64 = DynScratch::acquire_for(64);
                let p16 = s16.get_uninit(16).as_ptr() as usize;
                let p256 = s256.get_uninit(256).as_ptr() as usize;
                let p64 = s64.get_uninit(64).as_ptr() as usize;
                assert!(p16 != p256 && p256 != p64 && p16 != p64);
                // Drop in order s16, s256, s64 -> pool holds [16, 256, 64].
                drop(s16);
                drop(s256);
                drop(s64);
                (p16, p256, p64)
            };

            // `acquire_for(40)` picks best-fit (64, smallest >= 40), not 256 or 16.
            let mut a = DynScratch::acquire_for(40);
            assert_eq!(a.get_uninit(40).as_ptr() as usize, p64);

            // Pool now holds [16, 256]. `acquire_for(10)` picks best-fit (16).
            let mut b = DynScratch::acquire_for(10);
            assert_eq!(b.get_uninit(10).as_ptr() as usize, p16);

            // Pool now holds [256]. Growing `b` to 200 swaps `p16` back into the pool and takes `p256`.
            let b_big = b.get_uninit(200);
            assert_eq!(b_big.as_ptr() as usize, p256);
            init_fill(b_big, 7);

            // Confirm `p16` was swapped back into the pool rather than discarded.
            let mut c = DynScratch::acquire_for(16);
            assert_eq!(c.get_uninit(16).as_ptr() as usize, p16);

            // Pool is now empty; `acquire_for(128)` allocates fresh.
            let mut d = DynScratch::acquire_for(128);
            assert_eq!(init_fill(d.get_uninit(128), 9), &[9; 128]);

            // Drop `c` (cap 16) back to pool, then ask `acquire_for(512)` (no pooled buffer fits):
            // reuses/reserves cleanly to >= 512.
            drop(c);
            let mut e = DynScratch::acquire_for(512);
            assert_eq!(init_zero(e.get_uninit(512)), &[0; 512]);

            // Pool is now empty; acquire a 0-cap `DynScratch`, then drop `a` (`p64`) into the pool.
            // Growing the 0-cap scratch to 40 must swap_remove `p64` without leaving a 0-cap Vec in pool.
            let mut empty = DynScratch::acquire();
            assert!(empty.get_uninit(0).is_empty());
            drop(a);
            assert_eq!(empty.get_uninit(40).as_ptr() as usize, p64);
            // Pool should be empty again; dropping `empty` returns `p64` to the pool.
            drop(empty);
            drop(b);
            drop(d);
            drop(e);
            let mut f = DynScratch::acquire_for(40);
            assert_eq!(f.get_uninit(40).as_ptr() as usize, p64);
        })
        .join()
        .unwrap();
    }

    #[cfg(debug_assertions)]
    #[test]
    fn test_dyn_scratch_uninit_debug_poison() {
        let _lock = SCRATCH_POISON_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let p1 = 0x0102_0304_0506_0708u64;
        let p2 = !p1;
        let _restore = RestorePoison(static_scratch_poison(p1));

        let mut s = DynScratch::acquire_for(16);
        let b = s.get_uninit(16);
        // SAFETY: `DynScratch::get_uninit` fills with poison under `debug_assertions`.
        assert_eq!(unsafe { assume_init_ref(b) }, &[p1; 16]);
        init_zero(b);

        static_scratch_poison(p2);
        let [x, y] = s.get_splits_uninit([6, 10]);
        // SAFETY: `get_splits_uninit` fills with poison under `debug_assertions`.
        assert_eq!(unsafe { assume_init_ref(x) }, &[p2; 6]);
        assert_eq!(unsafe { assume_init_ref(y) }, &[p2; 10]);
    }

    #[test]
    #[should_panic(expected = "scratch split size overflow")]
    fn test_dyn_scratch_splits_uninit_rejects_overflow() {
        let mut s = DynScratch::acquire();
        let _ = s.get_splits_uninit([usize::MAX, 1]);
    }

    #[test]
    fn test_dyn_scratch_drop_during_tls_teardown_no_panic() {
        use std::cell::RefCell;

        struct HoldScratch {
            guard: Option<DynScratch>,
            touch_on_drop: bool,
        }

        impl Drop for HoldScratch {
            fn drop(&mut self) {
                drop(self.guard.take());
                if self.touch_on_drop {
                    let mut a = DynScratch::acquire();
                    let _ = init_zero(a.get_uninit(8));
                    let mut b = DynScratch::acquire_for(12);
                    let _ = init_fill(b.get_uninit(12), 5);
                }
            }
        }

        thread_local! {
            static BEFORE_POOL: RefCell<Option<HoldScratch>> = const { RefCell::new(None) };
            static AFTER_POOL: RefCell<Option<HoldScratch>> = const { RefCell::new(None) };
        }

        std::thread::spawn(|| {
            // Register BEFORE_POOL first so its destructor runs in reverse TLS order (after SCRATCH_POOL
            // on platforms using LIFO TLS destruction), and AFTER_POOL after SCRATCH_POOL so one of
            // the two runs after SCRATCH_POOL teardown regardless of platform TLS order.
            BEFORE_POOL.with(|slot| {
                *slot.borrow_mut() = Some(HoldScratch {
                    guard: None,
                    touch_on_drop: true,
                });
            });
            let mut g1 = DynScratch::acquire_for(32);
            let _ = init_zero(g1.get_uninit(32));
            let mut g2 = DynScratch::acquire_for(32);
            let _ = init_zero(g2.get_uninit(32));
            BEFORE_POOL.with(|slot| {
                slot.borrow_mut().as_mut().unwrap().guard = Some(g1);
            });
            AFTER_POOL.with(|slot| {
                *slot.borrow_mut() = Some(HoldScratch {
                    guard: Some(g2),
                    touch_on_drop: true,
                });
            });
        })
        .join()
        .expect("DynScratch must not panic during thread-local teardown");
    }

    // Builds flat weights for a 1-4-4 network whose output logits equal `b2` exactly.
    fn bias_net(b2: [f32; 4]) -> Vec<f32> {
        let mut w = vec![0.0f32; net::len(1, 4, 4)];
        let off = 1 * 4 + 4 + 4 * 4;
        w[off..off + 4].copy_from_slice(&b2);
        w
    }

    #[test]
    fn test_net_pick_k_eq_1() {
        for val in [
            -10.0f32,
            0.0,
            42.5,
            f32::NEG_INFINITY,
            f32::INFINITY,
            f32::NAN,
        ] {
            let w = bias_net([val, 100.0, 200.0, 300.0]);
            assert_eq!(net::pick::<1, 4, 4, 1>(&w, &[1.0], [true]), 0);
        }
    }

    #[test]
    #[should_panic(expected = "no algorithm is allowed")]
    fn test_net_pick_all_false_panics() {
        let w = bias_net([1.0, 2.0, 3.0, 4.0]);
        let _ = net::pick::<1, 4, 4, 3>(&w, &[1.0], [false, false, false]);
    }

    #[test]
    #[should_panic(expected = "no algorithm is allowed")]
    fn test_net_pick_k1_false_panics() {
        let w = bias_net([1.0, 2.0, 3.0, 4.0]);
        let _ = net::pick::<1, 4, 4, 1>(&w, &[1.0], [false]);
    }

    #[test]
    fn test_net_pick_nan_and_inf_handling() {
        // Leading allowed NaN must lose to any non-NaN allowed logit (even very negative or -inf).
        let w = bias_net([f32::NAN, -1e30, 0.0, 0.0]);
        assert_eq!(net::pick::<1, 4, 4, 2>(&w, &[1.0], [true, true]), 1);

        let w = bias_net([f32::NAN, f32::NEG_INFINITY, f32::NAN, 0.0]);
        assert_eq!(net::pick::<1, 4, 4, 3>(&w, &[1.0], [true, true, true]), 1);

        // Multiple leading NaNs followed by finite; disallowed larger finite is ignored.
        let w = bias_net([f32::NAN, f32::NAN, -5.0, 100.0]);
        assert_eq!(
            net::pick::<1, 4, 4, 4>(&w, &[1.0], [true, true, true, false]),
            2
        );

        // Non-leading NaN never beats a finite or -inf logit.
        let w = bias_net([f32::NEG_INFINITY, f32::NAN, 10.0, 0.0]);
        assert_eq!(net::pick::<1, 4, 4, 2>(&w, &[1.0], [true, true]), 0);

        // All allowed entries NaN: deterministically picks the first allowed index.
        let w = bias_net([99.0, f32::NAN, f32::NAN, 50.0]);
        assert_eq!(
            net::pick::<1, 4, 4, 4>(&w, &[1.0], [false, true, true, false]),
            1
        );

        // -inf only allowed: picks the first allowed -inf.
        let w = bias_net([10.0, f32::NEG_INFINITY, f32::NEG_INFINITY, 0.0]);
        assert_eq!(
            net::pick::<1, 4, 4, 4>(&w, &[1.0], [false, true, true, false]),
            1
        );

        // -inf vs finite vs +inf (and tie between +infs keeps first index).
        let w = bias_net([f32::NEG_INFINITY, 1.0, f32::INFINITY, f32::INFINITY]);
        assert_eq!(
            net::pick::<1, 4, 4, 4>(&w, &[1.0], [true, true, true, true]),
            2
        );
        // Disallowed +inf leaves finite max.
        let w = bias_net([f32::NEG_INFINITY, -100.0, f32::INFINITY, 0.5]);
        assert_eq!(
            net::pick::<1, 4, 4, 4>(&w, &[1.0], [true, true, false, true]),
            3
        );
    }

    #[test]
    fn test_net_logits_and_pick_nontrivial_relu() {
        // I = 5 exercises both the 4-unrolled main loop and the 1-input tail in `net::layer`.
        const I: usize = 5;
        const H: usize = 4;
        const O: usize = 4;
        let w1: [[f32; H]; I] = [
            [1.0, -2.0, 0.5, 0.25],
            [-0.5, 1.0, 1.5, -1.0],
            [2.0, 0.5, -1.0, 0.75],
            [-1.25, 0.25, 0.5, 1.0],
            [0.5, -0.75, 2.0, -0.5],
        ];
        let b1: [f32; H] = [0.25, -0.5, 0.125, 0.0];
        let w2: [[f32; O]; H] = [
            [1.0, -1.0, 0.5, 0.0],
            [0.5, 2.0, -0.5, 1.0],
            [-0.25, 0.75, 1.5, -1.0],
            [0.25, 0.0, -1.0, 2.0],
        ];
        let b2: [f32; O] = [-0.1, 0.2, 0.3, -0.4];
        let x: [f32; I] = [1.5, -0.5, 2.0, 0.75, -1.0];

        let mut flat = Vec::with_capacity(net::len(I, H, O));
        for row in &w1 {
            flat.extend_from_slice(row);
        }
        flat.extend_from_slice(&b1);
        for row in &w2 {
            flat.extend_from_slice(row);
        }
        flat.extend_from_slice(&b2);

        let mut hidden = b1;
        for i in 0..I {
            for h in 0..H {
                hidden[h] += w1[i][h] * x[i];
            }
        }
        for v in &mut hidden {
            *v = v.max(0.0);
        }
        let mut want = b2;
        for h in 0..H {
            for o in 0..O {
                want[o] += w2[h][o] * hidden[h];
            }
        }

        let got = net::logits::<I, H, O>(&flat, &x);
        for o in 0..O {
            assert!(
                (got[o] - want[o]).abs() <= 1e-5,
                "logit[{o}]: got {} want {}",
                got[o],
                want[o]
            );
        }
        let expected_best = (0..O).max_by(|&a, &b| want[a].total_cmp(&want[b])).unwrap();
        assert_eq!(net::pick::<I, H, O, O>(&flat, &x, [true; O]), expected_best);

        // Sanity-check `octave` and `plog2` on boundary values under Miri as well.
        assert_eq!(net::octave(0), 0.0);
        assert_eq!(net::octave(1), 0.0);
        assert_eq!(net::plog2(0), 0.0);
        assert_eq!(net::plog2(1), 0.0);
        assert_eq!(net::plog2(8), 3.0);
        assert!((net::plog2(u64::MAX) - 64.0).abs() < 1e-4);
    }

    #[test]
    fn test_maybe_uninit_raw_write_assume_init() {
        // Ensures `assume_init_mut`/`assume_init_ref` work on raw `MaybeUninit<u64>` buffers too.
        let mut raw = [MaybeUninit::<u64>::uninit(); 4];
        for (i, slot) in raw.iter_mut().enumerate() {
            slot.write((i as u64 + 1) * 11);
        }
        // SAFETY: all 4 elements were written above.
        assert_eq!(unsafe { assume_init_ref(&raw) }, &[11, 22, 33, 44]);
        // SAFETY: all 4 elements were written above.
        let slice = unsafe { assume_init_mut(&mut raw) };
        slice[1] = 222;
        assert_eq!(slice, &[11, 222, 33, 44]);
    }

    #[test]
    fn test_dyn_scratch_acquire_for_zero_and_largest_replacement() {
        std::thread::spawn(|| {
            // Seed pool with [256, 16] (16 last in Vec).
            let (p256, p16) = {
                let mut s256 = DynScratch::acquire_for(256);
                let mut s16 = DynScratch::acquire_for(16);
                let p256 = s256.get_uninit(256).as_ptr() as usize;
                let p16 = s16.get_uninit(16).as_ptr() as usize;
                drop(s256);
                drop(s16);
                (p256, p16)
            };

            // `acquire_for(0)` must NOT steal a pooled buffer; `acquire_for(16)` still gets `p16`.
            let mut z = DynScratch::acquire_for(0);
            assert!(z.get_uninit(0).is_empty());
            let mut small = DynScratch::acquire_for(16);
            assert_eq!(small.get_uninit(16).as_ptr() as usize, p16);

            // If `z` later grows via `get_uninit(200)`, it still grabs the pooled `p256`.
            assert_eq!(z.get_uninit(200).as_ptr() as usize, p256);
            drop(z);
            drop(small);
            // Pool now holds [p256, p16] again.

            // On miss (`512 > 256`), `acquire_for(512)` must replace the largest under-sized
            // buffer (`p256`) rather than popping `p16` from the tail.
            let mut big = DynScratch::acquire_for(512);
            assert_eq!(init_fill(big.get_uninit(512), 0xAB), &[0xAB; 512]);
            let mut check_small = DynScratch::acquire_for(16);
            assert_eq!(
                check_small.get_uninit(16).as_ptr() as usize,
                p16,
                "small pooled buffer must be preserved when a miss upgrades the largest buffer"
            );

            // Growing an empty non-zero-capacity buffer incrementally (`reserve_empty` doubling).
            let mut growing = DynScratch::acquire_for(16);
            for len in [16usize, 17, 32, 33, 65, 200] {
                let buf = growing.get_uninit(len);
                assert_eq!(init_fill(buf, len as u64).len(), len);
            }
            drop(growing);
            drop(check_small);
            drop(big);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_dyn_scratch_reserve_empty_overflow_panics_cleanly() {
        std::thread::spawn(|| {
            let mut s = DynScratch::acquire_for(16);
            assert_eq!(init_zero(s.get_uninit(16)), &[0; 16]);
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = s.get_uninit(usize::MAX);
            }));
            assert!(res.is_err());
            // Guard remains usable and drops cleanly after a capacity-overflow panic.
            assert_eq!(init_fill(s.get_uninit(8), 42), &[42; 8]);
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_rows_default_add_c_and_set_c_match_u128_oracle() {
        use crate::utils::Rows;

        struct DefaultRows;
        impl Rows for DefaultRows {
            unsafe fn sub(_s: u64, _l: &[u64], _out: &mut [u64]) -> u64 {
                unreachable!("only default add_c/set_c are exercised here")
            }
        }

        const GUARD: u64 = 0xA55A_5AA5_A55A_5AA5;
        const DIRTY: u64 = 0xDEAD_BEEF_CAFE_BABE;

        fn oracle_add_c(s: u64, l: &[u64], out: &mut [u64], mut c: u64) -> u64 {
            for (o, &x) in out.iter_mut().zip(l) {
                let t = *o as u128 + s as u128 * x as u128 + c as u128;
                *o = t as u64;
                c = (t >> 64) as u64;
            }
            c
        }

        fn oracle_set_c(s: u64, l: &[u64], out: &mut [u64], mut c: u64) -> u64 {
            for (o, &x) in out.iter_mut().zip(l) {
                let t = s as u128 * x as u128 + c as u128;
                *o = t as u64;
                c = (t >> 64) as u64;
            }
            c
        }

        let scalars = [
            0u64,
            1,
            2,
            (1u64 << 63) - 1,
            1u64 << 63,
            u64::MAX - 1,
            u64::MAX,
        ];
        let carries = [0u64, 1, u64::MAX];

        for len in [0usize, 1, 2, 7, 8, 9] {
            let patterns: [Vec<u64>; 4] = [
                vec![0; len],
                vec![u64::MAX; len],
                (0..len).map(|i| 1u64 << (i % 64)).collect(),
                (0..len)
                    .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5555_AAAA_3333_CCCC)
                    .collect(),
            ];
            for l in &patterns {
                for &s in &scalars {
                    for &c in &carries {
                        // add_c with initial values and oversized output + trailing guard limbs.
                        let init: Vec<u64> = (0..len)
                            .map(|i| {
                                if s == u64::MAX && c == u64::MAX {
                                    u64::MAX
                                } else {
                                    DIRTY.wrapping_add(i as u64 * 17)
                                }
                            })
                            .collect();
                        let mut got = Vec::with_capacity(len + 2);
                        got.extend_from_slice(&init);
                        got.extend_from_slice(&[GUARD, GUARD]);
                        let mut want = init;
                        // SAFETY: `got.len() == len + 2 >= l.len()`.
                        let gc = unsafe { DefaultRows::add_c(s, l, &mut got, c) };
                        let wc = oracle_add_c(s, l, &mut want, c);
                        assert_eq!(gc, wc, "add_c carry len={len} s={s:#x} c={c:#x}");
                        assert_eq!(
                            &got[..len],
                            &want[..],
                            "add_c limbs len={len} s={s:#x} c={c:#x}"
                        );
                        assert_eq!(&got[len..], &[GUARD, GUARD], "add_c guard corrupted");

                        // set_c must overwrite dirty output without reading it and leave guards intact.
                        let mut got_set = vec![DIRTY; len];
                        got_set.extend_from_slice(&[GUARD, GUARD]);
                        let mut want_set = vec![0u64; len];
                        // SAFETY: `got_set.len() == len + 2 >= l.len()`.
                        let gc = unsafe { DefaultRows::set_c(s, l, &mut got_set, c) };
                        let wc = oracle_set_c(s, l, &mut want_set, c);
                        assert_eq!(gc, wc, "set_c carry len={len} s={s:#x} c={c:#x}");
                        assert_eq!(
                            &got_set[..len],
                            &want_set[..],
                            "set_c limbs len={len} s={s:#x} c={c:#x}"
                        );
                        assert_eq!(&got_set[len..], &[GUARD, GUARD], "set_c guard corrupted");
                    }

                    // Exact-length `out.len() == l.len()` (including empty slices) and `add`/`set`.
                    let mut got_exact = vec![DIRTY; len];
                    let mut want_exact = got_exact.clone();
                    // SAFETY: `got_exact.len() == l.len()`.
                    let gc = unsafe { DefaultRows::add(s, l, &mut got_exact) };
                    let wc = oracle_add_c(s, l, &mut want_exact, 0);
                    assert_eq!(gc, wc, "exact add carry len={len} s={s:#x}");
                    assert_eq!(got_exact, want_exact, "exact add limbs len={len} s={s:#x}");

                    let mut got_exact_set = vec![DIRTY; len];
                    let mut want_exact_set = vec![0u64; len];
                    // SAFETY: `got_exact_set.len() == l.len()`.
                    let gc = unsafe { DefaultRows::set(s, l, &mut got_exact_set) };
                    let wc = oracle_set_c(s, l, &mut want_exact_set, 0);
                    assert_eq!(gc, wc, "exact set carry len={len} s={s:#x}");
                    assert_eq!(
                        got_exact_set, want_exact_set,
                        "exact set limbs len={len} s={s:#x}"
                    );
                }
            }
        }
        // Empty slices with non-zero carry must return `c` untouched without dereferencing.
        let mut empty = [];
        // SAFETY: `empty.len() == 0 >= [].len()`.
        assert_eq!(
            unsafe { DefaultRows::add_c(u64::MAX, &[], &mut empty, 7) },
            7
        );
        assert_eq!(
            unsafe { DefaultRows::set_c(u64::MAX, &[], &mut empty, 9) },
            9
        );
    }

    #[test]
    fn test_ntt_knobs_calm_and_gpu_from_boundaries() {
        use crate::utils::{NttKnobs, GPU_ENABLED, NTT_NEVER};
        use bigbits_ntt::{SpectrumPlan, Tuning};

        let preset32 = Tuning::min_preset_pool_from().unwrap_or(usize::MAX);
        let preset64 = Tuning::min_preset_pool_from64().unwrap_or(usize::MAX);
        let opt = |v: u64| -> Option<usize> {
            (v < NTT_NEVER && v <= usize::MAX as u64).then_some(v as usize)
        };
        let oracle_calm = |kn: &NttKnobs| -> usize {
            let t32 = if kn.threads > 1 {
                opt(kn.pool_from as u64).unwrap_or(usize::MAX)
            } else {
                usize::MAX
            };
            let from32 = preset32.min(t32);
            let mp32 = ((from32 as u128) * 8 / 27) as usize;
            let c32 = mp32.saturating_sub(SpectrumPlan::TABLE_EXTRA32 + 1)
                / (SpectrumPlan::TABLE_SLOPE32 / 2);
            if kn.threads != 0 {
                if let Some(w) = opt(kn.wide) {
                    let t64 = if kn.threads > 1 {
                        opt(kn.pool_from64).unwrap_or(usize::MAX)
                    } else {
                        usize::MAX
                    };
                    let from64 = preset64.min(t64);
                    let mp64 = ((from64 as u128) * 2 / 3) as usize;
                    let c64 = mp64.saturating_sub(SpectrumPlan::TABLE_EXTRA64 + 1)
                        / (SpectrumPlan::TABLE_SLOPE64 / 2);
                    return c32.min(c64.max(w.saturating_sub(1)));
                }
            }
            c32
        };

        let make = |threads, pool_from, pool_from64, wide, dev_p, dev_s| NttKnobs {
            threads,
            pool_from,
            pool_from64,
            split_from: 4096,
            cut_light: (4096, 4),
            load_top_from: 512,
            chunk_from: 16384,
            wide,
            trip: NTT_NEVER,
            device_from: dev_p,
            device_group: 128,
            device_wide: NTT_NEVER,
            device_native64: 0,
            device_spec_from: dev_s,
        };

        let never_usize = usize::try_from(NTT_NEVER).unwrap_or(usize::MAX);
        for threads in [0usize, 1, 2, 8] {
            for pool_from in [
                0usize,
                1,
                26,
                27,
                28,
                1000,
                65536,
                never_usize.saturating_sub(1),
                never_usize,
                usize::MAX,
            ] {
                for pool_from64 in [0u64, 1, 2, 3, 4, 1000, NTT_NEVER - 1, NTT_NEVER, u64::MAX] {
                    for wide in [0u64, 1, 500, NTT_NEVER - 1, NTT_NEVER] {
                        let kn = make(threads, pool_from, pool_from64, wide, NTT_NEVER, NTT_NEVER);
                        assert_eq!(
                            kn.calm(),
                            oracle_calm(&kn),
                            "calm mismatch for threads={threads} pool_from={pool_from} pool_from64={pool_from64} wide={wide}"
                        );
                    }
                }
            }
        }

        // Sweep full `mod 27` (30-bit) and `mod 3` (60-bit) residue periods above `TABLE_EXTRA + 1`
        // and strictly below `preset32` / `preset64`, plus the exact preset clamp boundaries, so
        // the `((from % den) * num) / den` remainder term in `tier_calm` is actively exercised.
        let slope32 = SpectrumPlan::TABLE_SLOPE32 / 2;
        let base32 = ((SpectrumPlan::TABLE_EXTRA32 + 1 + 4 * slope32) * 27 / 8) + 27;
        let span32 = (27 * slope32).min(preset32.saturating_sub(base32));
        let mut lo32 = usize::MAX;
        let mut hi32 = 0usize;
        for p in (base32..base32 + span32).chain([
            preset32.saturating_sub(1),
            preset32,
            preset32.saturating_add(1),
        ]) {
            let kn = make(2, p, NTT_NEVER, NTT_NEVER, NTT_NEVER, NTT_NEVER);
            let got = kn.calm();
            assert_eq!(got, oracle_calm(&kn), "calm32 residue mismatch at p={p}");
            lo32 = lo32.min(got);
            hi32 = hi32.max(got);
        }
        assert!(
            hi32 > lo32 && lo32 > 0,
            "calm32 sweep did not cross non-zero quotient steps (lo32={lo32}, hi32={hi32})"
        );

        let slope64 = SpectrumPlan::TABLE_SLOPE64 / 2;
        let base64 = ((SpectrumPlan::TABLE_EXTRA64 + 1 + 4 * slope64) * 3 / 2) + 3;
        let span64 = (3 * slope64).min(preset64.saturating_sub(base64));
        let mut lo64 = usize::MAX;
        let mut hi64 = 0usize;
        for p64 in (base64..base64 + span64).chain([
            preset64.saturating_sub(1),
            preset64,
            preset64.saturating_add(1),
        ]) {
            let kn = make(2, never_usize, p64 as u64, 0, NTT_NEVER, NTT_NEVER);
            let got = kn.calm();
            assert_eq!(
                got,
                oracle_calm(&kn),
                "calm64 residue mismatch at p64={p64}"
            );
            lo64 = lo64.min(got);
            hi64 = hi64.max(got);
        }
        assert!(
            hi64 > lo64 && lo64 > 0,
            "calm64 sweep did not cross non-zero quotient steps (lo64={lo64}, hi64={hi64})"
        );

        // `gpu_product_from` / `gpu_spec_from` share `gpu_from` semantics.
        for threads in [0usize, 1, 8] {
            for (dev_p, dev_s) in [
                (0u64, 4096u64),
                (16_384, NTT_NEVER - 1),
                (NTT_NEVER, NTT_NEVER + 1),
                (u64::MAX, 128),
            ] {
                let kn = make(threads, 49152, 25920, NTT_NEVER, dev_p, dev_s);
                let expect_p = if GPU_ENABLED && threads != 0 {
                    opt(dev_p)
                } else {
                    None
                };
                let expect_s = if GPU_ENABLED && threads != 0 {
                    opt(dev_s)
                } else {
                    None
                };
                assert_eq!(kn.gpu_product_from(), expect_p);
                assert_eq!(kn.gpu_spec_from(), expect_s);
            }
        }
    }

    #[test]
    fn test_dyn_scratch_get_init_highwater_lifecycle() {
        std::thread::spawn(|| {
            // Zero-length `get_init(0)` on an empty guard does not allocate.
            {
                let mut empty = DynScratch::acquire();
                assert!(empty.get_init(0).is_empty());
            }

            // Grow within capacity: `init_len` grows monotonically; shrinking does not memset,
            // and growing from `init_len` -> `n` initializes only `[init_len..n]`.
            let mut s = DynScratch::acquire_for(64);
            let p64 = {
                let b = s.get_init(32);
                assert_eq!(b.len(), 32);
                // Read every element first so Miri checks initialization even before writing.
                let _sum: u64 = b.iter().fold(0, |acc, &v| acc.wrapping_add(v));
                b.fill(0x1111_2222_3333_4444);
                b.as_ptr() as usize
            };

            // Shrink to 16: warm hit must stay on same allocation and skip zeroing in release.
            {
                let b = s.get_init(16);
                assert_eq!(b.as_ptr() as usize, p64);
                #[cfg(not(debug_assertions))]
                assert_eq!(b, &[0x1111_2222_3333_4444; 16]);
                let _sum: u64 = b.iter().fold(0, |acc, &v| acc.wrapping_add(v));
            }

            // Grow from 32 -> 48 (still within capacity 64): only `[32..48]` needs zeroing.
            {
                let b = s.get_init(48);
                assert_eq!(b.as_ptr() as usize, p64);
                #[cfg(not(debug_assertions))]
                {
                    assert_eq!(&b[..32], &[0x1111_2222_3333_4444; 32]);
                    assert_eq!(&b[32..48], &[0; 16]);
                }
                let _sum: u64 = b.iter().fold(0, |acc, &v| acc.wrapping_add(v));
                b.fill(0xABCD_EF01_2345_6789);
            }

            // Drop to pool and re-acquire: `init_len` (48) survives across pool push/pop.
            drop(s);
            let mut s2 = DynScratch::acquire_for(48);
            {
                let b = s2.get_init(48);
                assert_eq!(b.as_ptr() as usize, p64);
                #[cfg(not(debug_assertions))]
                assert_eq!(b, &[0xABCD_EF01_2345_6789; 48]);
                let _sum: u64 = b.iter().fold(0, |acc, &v| acc.wrapping_add(v));
            }

            // `get_uninit(0)` cannot de-initialize any element, so `init_len` stays intact.
            assert!(s2.get_uninit(0).is_empty());
            {
                let b = s2.get_init(48);
                assert_eq!(b.as_ptr() as usize, p64);
                #[cfg(not(debug_assertions))]
                assert_eq!(b, &[0xABCD_EF01_2345_6789; 48]);
            }

            // Calling `get_uninit(n > 0)` and explicitly writing `MaybeUninit::uninit()` must
            // invalidate `init_len`, so a subsequent `get_init` re-initializes soundly (no UB).
            {
                let u = s2.get_uninit(20);
                u[5] = MaybeUninit::uninit();
                u[19] = MaybeUninit::uninit();
            }
            {
                let b = s2.get_init(48);
                assert_eq!(b.as_ptr() as usize, p64);
                // Reading every limb proves Miri sees all 48 limbs as initialized.
                let _sum: u64 = b.iter().fold(0, |acc, &v| acc.wrapping_add(v));
                #[cfg(not(debug_assertions))]
                assert_eq!(b[5], 0);
                b.fill(0x5555);
            }

            // Grow past capacity: `reserve_empty` resets `init_len = 0` and zeroes `[0..256]`.
            {
                let b = s2.get_init(256);
                let _sum: u64 = b.iter().fold(0, |acc, &v| acc.wrapping_add(v));
                #[cfg(not(debug_assertions))]
                assert_eq!(b, &[0; 256]);
                b.fill(0x7777);
            }

            // Disjoint `get_splits_init` and `get_split_vec_init` on warm reused allocation.
            {
                let [a, b, c, d] = s2.get_splits_init([10, 0, 22, 16]);
                assert_eq!(a.len(), 10);
                assert!(b.is_empty());
                assert_eq!(c.len(), 22);
                assert_eq!(d.len(), 16);
                assert_eq!(c.as_ptr() as usize, a.as_ptr() as usize + 8 * 10);
                assert_eq!(d.as_ptr() as usize, a.as_ptr() as usize + 8 * 32);
                a.fill(1);
                c.fill(2);
                d.fill(3);
                assert_eq!(a, &[1; 10]);
                assert_eq!(c, &[2; 22]);
                assert_eq!(d, &[3; 16]);
            }
            {
                let mut vs = s2.get_split_vec_init([5, 0, 7, 12].into_iter());
                assert_eq!(vs.len(), 4);
                assert_eq!(vs[0].len(), 5);
                assert!(vs[1].is_empty());
                assert_eq!(vs[2].len(), 7);
                assert_eq!(vs[3].len(), 12);
                vs[0].fill(11);
                vs[2].fill(22);
                vs[3].fill(33);
                assert_eq!(vs[0], &[11; 5]);
                assert_eq!(vs[2], &[22; 7]);
                assert_eq!(vs[3], &[33; 12]);
            }

            // Pool swap in `get_init`: allocate a 16-limb guard while pool is empty, then drop `s2`
            // (cap >= 256, init_len 256) into the pool so growing `small` to 200 swaps them.
            let mut small = DynScratch::acquire_for(16);
            let p16 = {
                let b = small.get_init(16);
                b.fill(0x1616);
                b.as_ptr() as usize
            };
            drop(s2); // pushes cap >= 256 (init_len 256)
                      // Growing `small` to 200 swaps the 16-limb PoolBuf back into pool and grabs the 256 one.
            let big = small.get_init(200);
            assert_ne!(big.as_ptr() as usize, p16);
            #[cfg(not(debug_assertions))]
            {
                assert_eq!(&big[..5], &[11; 5]);
                assert_eq!(&big[5..12], &[22; 7]);
                assert_eq!(&big[12..24], &[33; 12]);
                assert_eq!(&big[48..200], &[0x7777; 152]);
            }
            let _sum: u64 = big.iter().fold(0, |acc, &v| acc.wrapping_add(v));
            // Re-acquiring 16 gets `p16` back with its `init_len` intact!
            let mut small2 = DynScratch::acquire_for(16);
            let b16 = small2.get_init(16);
            assert_eq!(b16.as_ptr() as usize, p16);
            #[cfg(not(debug_assertions))]
            assert_eq!(b16, &[0x1616; 16]);

            // Capacity overflow panic safety: `init_len` must stay `<= capacity` after unwind.
            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = small2.get_init(usize::MAX);
            }));
            assert!(res.is_err());
            assert!(small2.get_init(0).is_empty());
            let after = small2.get_init(8);
            let _sum: u64 = after.iter().fold(0, |acc, &v| acc.wrapping_add(v));
            after.fill(99);
            assert_eq!(after, &[99; 8]);

            drop(small2);
            drop(small);
        })
        .join()
        .unwrap();
    }

    #[cfg(debug_assertions)]
    #[test]
    fn test_dyn_scratch_get_init_debug_poison() {
        let _lock = SCRATCH_POISON_LOCK
            .lock()
            .unwrap_or_else(|e| e.into_inner());
        let p1 = 0x1357_2468_9ACE_BDF0u64;
        let p2 = !p1;
        let _restore = RestorePoison(static_scratch_poison(p1));

        let mut s = DynScratch::acquire_for(16);
        let b = s.get_init(16);
        assert_eq!(b, &[p1; 16]);
        b.fill(0);

        static_scratch_poison(p2);
        let [x, y] = s.get_splits_init([6, 10]);
        assert_eq!(x, &[p2; 6]);
        assert_eq!(y, &[p2; 10]);

        let vs = s.get_split_vec_init([4, 0, 5].into_iter());
        assert_eq!(vs[0], &[p2; 4]);
        assert!(vs[1].is_empty());
        assert_eq!(vs[2], &[p2; 5]);
    }

    #[test]
    #[should_panic(expected = "scratch split size overflow")]
    fn test_dyn_scratch_splits_init_rejects_overflow() {
        let mut s = DynScratch::acquire();
        let _ = s.get_splits_init([usize::MAX, 1]);
    }

    #[test]
    fn test_net_all_12_networks_parity_and_decisions() {
        use crate::tuning::{dims, resolved};
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        fn scalar_logits<const I: usize, const H: usize, const O: usize>(
            w: &[f32],
            x: &[f32; I],
        ) -> [f32; O] {
            let (w1, rest) = w.split_at(I * H);
            let (b1, rest) = rest.split_at(H);
            let (w2, b2) = rest.split_at(H * O);
            let mut hid = [0.0f32; H];
            for h in 0..H {
                let mut acc = b1[h];
                for i in 0..I {
                    acc += w1[i * H + h] * x[i];
                }
                hid[h] = acc.max(0.0);
            }
            let mut out = [0.0f32; O];
            for o in 0..O {
                let mut acc = b2[o];
                for h in 0..H {
                    acc += w2[h * O + o] * hid[h];
                }
                out[o] = acc;
            }
            out
        }

        // The sum of every term's magnitude, which a sum's rounding error is relative to.
        fn magnitude<const I: usize, const H: usize, const O: usize>(
            w: &[f32],
            x: &[f32; I],
        ) -> [f32; O] {
            let w: Vec<f32> = w.iter().map(|v| v.abs()).collect();
            scalar_logits::<I, H, O>(&w, &x.map(f32::abs))
        }

        fn argmax_k<const O: usize>(z: &[f32; O], k: usize) -> usize {
            let mut best = 0;
            for j in 1..k {
                if (z[best].is_nan() && !z[j].is_nan()) || z[j] > z[best] {
                    best = j;
                }
            }
            best
        }

        #[cfg(miri)]
        const SAMPLES: usize = 4;
        #[cfg(not(miri))]
        const SAMPLES: usize = 256;

        fn check_net<const I: usize, const H: usize, const O: usize, const K: usize>(
            name: &str,
            w: &[f32],
            seed: u64,
        ) {
            let mut rng = StdRng::seed_from_u64(seed);
            for s in 0..SAMPLES {
                let x: [f32; I] = core::array::from_fn(|j| match (s + j) % 4 {
                    0 => net::plog2(rng.gen_range(1u64..(1u64 << 22))),
                    1 => net::octave(rng.gen_range(1u64..(1u64 << 22))),
                    2 => rng.gen_range(0.0f32..1.0f32),
                    _ => {
                        if rng.gen::<bool>() {
                            1.0
                        } else {
                            0.0
                        }
                    }
                });
                let want = scalar_logits::<I, H, O>(w, &x);
                let got = net::logits::<I, H, O>(w, &x);
                let mag = magnitude::<I, H, O>(w, &x);
                for o in 0..O {
                    // Each of the I + H + 2 sums and products rounds once on either side.
                    let tol = (I + H + 2) as f32 * f32::EPSILON * mag[o];
                    assert!(
                        (got[o] - want[o]).abs() <= tol,
                        "{name} sample {s} logit[{o}]: got {} want {} (tol {tol})",
                        got[o],
                        want[o]
                    );
                }
                let want_pick = argmax_k(&want, K);
                let got_pick = net::pick::<I, H, O, K>(w, &x, [true; K]);
                assert_eq!(
                    got_pick, want_pick,
                    "{name} sample {s}: decision mismatch got {got_pick} want {want_pick}, got={got:?} want={want:?}"
                );
            }
        }

        check_net::<
            { dims::mul_pick::NET_IN },
            { dims::mul_pick::NET_HIDDEN },
            { dims::mul_pick::NET_OUT },
            5,
        >("mul_pick", resolved::mul_pick::NET, 1);
        check_net::<
            { dims::mul_static_pick::NET_IN },
            { dims::mul_static_pick::NET_HIDDEN },
            { dims::mul_static_pick::NET_OUT },
            5,
        >("mul_static_pick", resolved::mul_static_pick::NET, 2);
        check_net::<
            { dims::mid_pick::NET_IN },
            { dims::mid_pick::NET_HIDDEN },
            { dims::mid_pick::NET_OUT },
            3,
        >("mid_pick", resolved::mid_pick::NET, 3);
        check_net::<
            { dims::mid_static_pick::NET_IN },
            { dims::mid_static_pick::NET_HIDDEN },
            { dims::mid_static_pick::NET_OUT },
            3,
        >("mid_static_pick", resolved::mid_static_pick::NET, 4);
        check_net::<
            { dims::bnm1_pick::NET_IN },
            { dims::bnm1_pick::NET_HIDDEN },
            { dims::bnm1_pick::NET_OUT },
            3,
        >("bnm1_pick", resolved::bnm1_pick::NET, 5);
        check_net::<
            { dims::series::PICK_NET_IN },
            { dims::series::PICK_NET_HIDDEN },
            { dims::series::PICK_NET_OUT },
            3,
        >("series.pick_net", resolved::series::PICK_NET, 6);
        check_net::<
            { dims::batch_pick::NET_IN },
            { dims::batch_pick::NET_HIDDEN },
            { dims::batch_pick::NET_OUT },
            4,
        >("batch_pick", resolved::batch_pick::NET, 7);
        check_net::<
            { dims::batch_static_pick::NET_IN },
            { dims::batch_static_pick::NET_HIDDEN },
            { dims::batch_static_pick::NET_OUT },
            3,
        >("batch_static_pick", resolved::batch_static_pick::NET, 8);
        check_net::<
            { dims::bz_top_pick::NET_IN },
            { dims::bz_top_pick::NET_HIDDEN },
            { dims::bz_top_pick::NET_OUT },
            2,
        >("bz_top_pick", resolved::bz_top_pick::NET, 9);
        check_net::<
            { dims::div_pick::NET_IN },
            { dims::div_pick::NET_HIDDEN },
            { dims::div_pick::NET_OUT },
            3,
        >("div_pick", resolved::div_pick::NET, 10);
        check_net::<
            { dims::rect_len::NET_IN },
            { dims::rect_len::NET_HIDDEN },
            { dims::rect_len::NET_OUT },
            20,
        >("rect_len", resolved::rect_len::NET, 11);
        check_net::<
            { dims::ln_pick::NET_IN },
            { dims::ln_pick::NET_HIDDEN },
            { dims::ln_pick::NET_OUT },
            2,
        >("ln_pick", resolved::ln_pick::NET, 12);
    }

    #[test]
    fn test_net_edge_shapes_and_nan_relu() {
        use rand::rngs::StdRng;
        use rand::{Rng, SeedableRng};

        fn check_shape<const I: usize, const H: usize, const O: usize>(seed: u64) {
            let mut rng = StdRng::seed_from_u64(seed);
            let w: Vec<f32> = (0..net::len(I, H, O))
                .map(|_| rng.gen_range(-1.5f32..1.5f32))
                .collect();
            let x: [f32; I] = core::array::from_fn(|_| rng.gen_range(-4.0f32..4.0f32));
            let (w1, rest) = w.split_at(I * H);
            let (b1, rest) = rest.split_at(H);
            let (w2, b2) = rest.split_at(H * O);
            let mut hid = [0.0f32; H];
            for h in 0..H {
                let mut acc = b1[h];
                for i in 0..I {
                    acc += w1[i * H + h] * x[i];
                }
                hid[h] = acc.max(0.0);
            }
            let mut want = [0.0f32; O];
            for o in 0..O {
                let mut acc = b2[o];
                for h in 0..H {
                    acc += w2[h * O + o] * hid[h];
                }
                want[o] = acc;
            }
            let got = net::logits::<I, H, O>(&w, &x);
            for o in 0..O {
                let tol = 1e-4 * (1.0 + want[o].abs());
                assert!(
                    (got[o] - want[o]).abs() <= tol,
                    "shape {I}-{H}-{O} logit[{o}]: got {} want {}",
                    got[o],
                    want[o]
                );
            }
        }

        check_shape::<5, 4, 4>(101);
        check_shape::<7, 8, 8>(102); // odd I in O == 8 path
        check_shape::<6, 8, 8>(103); // even I in O == 8 path
        check_shape::<5, 16, 12>(104); // 12 <= O <= 32, O % 8 == 4
        check_shape::<4, 24, 20>(105); // H = 24, O = 20
        check_shape::<3, 12, 8>(106); // H % 8 != 0, O == 8
        check_shape::<3, 40, 40>(107); // H > 32, O > 32 fallback
        check_shape::<2, 40, 8>(108); // H > 32 (multiple of 8), O == 8
        check_shape::<2, 16, 68>(109); // O > 64 (multiple of 4)
        check_shape::<0, 4, 4>(110); // I == 0 edge case
        check_shape::<0, 8, 8>(111);
        check_shape::<0, 32, 4>(112);
        check_shape::<0, 32, 20>(113);

        // NaN hidden pre-activation must become 0.0 under ReLU (`v.max(0.0)`), not propagate NaN.
        fn check_nan_relu<const H: usize, const O: usize>() {
            let mut w = vec![0.0f32; net::len(2, H, O)];
            // Set b1[0] = NaN, b1[1] = 2.0; w2[0][*] = 1.0, w2[1][0] = 3.0; b2[0] = 0.5.
            let b1_off = 2 * H;
            let w2_off = b1_off + H;
            let b2_off = w2_off + H * O;
            w[b1_off] = f32::NAN;
            w[b1_off + 1] = 2.0;
            for o in 0..O {
                w[w2_off + o] = 1.0;
            }
            w[w2_off + O] = 3.0;
            w[b2_off] = 0.5;
            let z = net::logits::<2, H, O>(&w, &[0.0, 0.0]);
            assert!(
                !z[0].is_nan(),
                "NaN hidden unit leaked through ReLU for H={H}, O={O}: {z:?}"
            );
            assert!((z[0] - 6.5).abs() <= 1e-5, "H={H}, O={O}: got {}", z[0]);
            for o in 1..O {
                assert_eq!(z[o], 0.0, "H={H}, O={O} logit[{o}]");
            }
        }
        check_nan_relu::<4, 4>();
        check_nan_relu::<8, 8>();
        check_nan_relu::<24, 4>();
        check_nan_relu::<32, 8>();
        check_nan_relu::<32, 20>();
        check_nan_relu::<40, 40>();
    }

    #[test]
    fn test_section_flags_nested_and_unwind_safety() {
        use crate::utils::{in_section, section};

        std::thread::spawn(|| {
            assert!(!in_section());
            // Nested sections take fast path and preserve outer section on inner unwind.
            section(|| {
                assert!(in_section());
                let res = std::panic::catch_unwind(|| {
                    section(|| {
                        assert!(in_section());
                        panic!("inner section unwind");
                    });
                });
                assert!(res.is_err());
                assert!(
                    in_section(),
                    "outer section flag must remain set after inner section panic"
                );
            });
            assert!(
                !in_section(),
                "outer section flag must clear on normal exit"
            );

            // Unwind out of outermost section must clear `FLAG_SECTION`.
            let res = std::panic::catch_unwind(|| {
                section(|| {
                    assert!(in_section());
                    panic!("outer section unwind");
                });
            });
            assert!(res.is_err());
            assert!(
                !in_section(),
                "outer section flag must clear on panic unwind"
            );

            // On a non-member rayon worker thread, `in_section()` is true both outside and
            // inside `section()`, and remains true after inner section exit/unwind.
            #[cfg(not(miri))]
            {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(2)
                    .build()
                    .unwrap();
                pool.install(|| {
                    assert!(in_section());
                    section(|| assert!(in_section()));
                    assert!(in_section());
                    let r = std::panic::catch_unwind(|| {
                        section(|| panic!("worker section unwind"));
                    });
                    assert!(r.is_err());
                    assert!(in_section());
                });
            }
        })
        .join()
        .unwrap();
    }

    #[test]
    fn test_ntt_and_fft_fast_paths_match_full_knobs() {
        #[cfg(not(miri))]
        use crate::utils::ntt_spec_uses_gpu;
        use crate::utils::{
            fft_calm_points, fft_tuning, ntt_calm, ntt_off_pool, ntt_tuning, ntt_tuning_static,
            FftKnobs, NttKnobs, FFT_ONE, NTT_NEVER, NTT_ONE,
        };

        let ntt = NttKnobs::read();
        let n_calm = ntt.calm();
        assert_eq!(ntt_calm(), n_calm);
        assert_eq!(ntt_tuning_static(), ntt_off_pool(&ntt.at(1)));
        // Calm boundary: `<= calm` stays on 1 thread (when no GPU offload at that size).
        if ntt.gpu_product_from().is_none_or(|f| f > n_calm) {
            assert_eq!(ntt_tuning(0), ntt.at(1));
            assert_eq!(ntt_tuning(n_calm), ntt.at(1));
        }
        // Above calm: uses pool width (only run outside Miri to avoid spawning rayon under Miri).
        #[cfg(not(miri))]
        {
            let w = crate::utils::pool_width();
            assert_eq!(ntt_tuning(n_calm.saturating_add(1)), ntt.at(w));
            assert_eq!(
                ntt_spec_uses_gpu(0),
                ntt.gpu_spec_from() == Some(0) && w == ntt.threads
            );
            assert_eq!(
                ntt_spec_uses_gpu(usize::MAX),
                ntt.gpu_spec_from().is_some() && w == ntt.threads
            );
        }

        // Untuned `NttKnobs { threads: 0, .. }` always falls back to crate presets and disables GPU.
        let untuned_ntt = NttKnobs {
            threads: 0,
            pool_from: 1,
            pool_from64: 1,
            split_from: 1,
            cut_light: (1, 1),
            load_top_from: 1,
            chunk_from: 1,
            wide: 1,
            trip: 1,
            device_from: 0,
            device_group: 64,
            device_wide: 0,
            device_native64: 1,
            device_spec_from: 0,
        };
        assert_eq!(untuned_ntt.at(1), NTT_ONE);
        assert_eq!(untuned_ntt.at(4), bigbits_ntt::Tuning::preset(4));
        assert_eq!(untuned_ntt.gpu_product_from(), None);
        assert_eq!(untuned_ntt.gpu_spec_from(), None);
        // Untuned `calm()` ignores tuned `pool_from`/`wide` fields.
        let untuned_ntt_default = NttKnobs {
            threads: 0,
            pool_from: usize::MAX,
            pool_from64: NTT_NEVER,
            wide: NTT_NEVER,
            ..untuned_ntt
        };
        assert_eq!(untuned_ntt.calm(), untuned_ntt_default.calm());

        let fft = FftKnobs::read();
        let f_calm = fft.calm_points();
        assert_eq!(fft_calm_points(), f_calm);
        if f_calm > 0 {
            assert_eq!(fft_tuning(0), FFT_ONE);
            assert_eq!(fft_tuning(f_calm - 1), FFT_ONE);
        }
        #[cfg(not(miri))]
        {
            let w = crate::utils::pool_width();
            assert_eq!(fft_tuning(f_calm), fft.at(w));
            assert_eq!(fft_tuning(usize::MAX), fft.at(w));
        }
        let untuned_fft = FftKnobs {
            enabled: false,
            par_fft_grain: 1,
            par_fft_from: 1,
            par_pair_from: 1,
            par_chunk_from: 1,
            par_linear_from: 1,
        };
        assert_eq!(untuned_fft.at(1), FFT_ONE);
        assert_eq!(untuned_fft.at(4), bigbits_fft::Tuning::preset(4));
    }

    #[test]
    fn test_rows_default_set4_and_add4_match_u128_oracle() {
        use crate::utils::Rows;

        struct DefaultRows;
        impl Rows for DefaultRows {
            unsafe fn sub(_s: u64, _l: &[u64], _out: &mut [u64]) -> u64 {
                unreachable!("only default set4/add4 are exercised here")
            }
        }

        // Exact multi-precision oracle: computes `init + a * b (+ base_out if add)` into `n + 4` limbs.
        fn oracle_row4(
            a: &[u64],
            b: [u64; 4],
            base_out: Option<&[u64]>,
            init: [u64; 4],
        ) -> (Vec<u64>, [u64; 4]) {
            let n = a.len();
            let mut acc = vec![0u64; n + 4];
            if let Some(bo) = base_out {
                acc[..n].copy_from_slice(&bo[..n]);
            }
            // Add `init` into `acc[0..4]`.
            let mut c = 0u128;
            for k in 0..4 {
                let s = acc[k] as u128 + init[k] as u128 + c;
                acc[k] = s as u64;
                c = s >> 64;
            }
            let mut pos = 4;
            while c != 0 {
                let s = acc[pos] as u128 + c;
                acc[pos] = s as u64;
                c = s >> 64;
                pos += 1;
            }
            // Add `a * b[k] * B^k` for k = 0..4.
            for (k, &bk) in b.iter().enumerate() {
                let mut carry = 0u128;
                for (j, &aj) in a.iter().enumerate() {
                    let s = acc[j + k] as u128 + (aj as u128) * (bk as u128) + carry;
                    acc[j + k] = s as u64;
                    carry = s >> 64;
                }
                let mut p = n + k;
                while carry != 0 {
                    let s = acc[p] as u128 + carry;
                    acc[p] = s as u64;
                    carry = s >> 64;
                    p += 1;
                }
            }
            let tail = [acc[n], acc[n + 1], acc[n + 2], acc[n + 3]];
            acc.truncate(n);
            (acc, tail)
        }

        const GUARD: u64 = 0xA55A_5AA5_A55A_5AA5;
        const DIRTY: u64 = 0xDEAD_BEEF_CAFE_BABE;

        let b_cases = [
            [0u64, 0, 0, 0],
            [1, 0, 0, 0],
            [0, 0, 0, 1],
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX],
            [0xFFFF_FFFF_FFFF_FFFE, 1 << 63, 0, u64::MAX],
            [
                0x0123_4567_89AB_CDEF,
                0xFEDC_BA98_7654_3210,
                0x5555_AAAA_3333_CCCC,
                0x9E37_79B9_7F4A_7C15,
            ],
        ];
        let init_cases = [
            [0u64, 0, 0, 0],
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX],
            [1, u64::MAX, 0, 1 << 63],
        ];

        for len in [0usize, 1, 2, 3, 4, 7, 8, 9] {
            let a_cases: [Vec<u64>; 4] = [
                vec![0; len],
                vec![u64::MAX; len],
                (0..len).map(|i| 1u64 << (i % 64)).collect(),
                (0..len)
                    .map(|i| (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA5A5_5A5A_1234_5678)
                    .collect(),
            ];
            for a in &a_cases {
                for &b in &b_cases {
                    for &init in &init_cases {
                        // Write-only `set4` must ignore DIRTY destination limbs and preserve guards.
                        let mut got_set = vec![DIRTY; len];
                        got_set.extend_from_slice(&[GUARD, GUARD]);
                        let (want_set, want_tail) = oracle_row4(a, b, None, init);
                        // SAFETY: `got_set.len() == len + 2 >= a.len()`.
                        let got_tail = unsafe { DefaultRows::set4(a, b, &mut got_set, init) };
                        assert_eq!(
                            got_tail, want_tail,
                            "set4 tail len={len} b={b:?} init={init:?}"
                        );
                        assert_eq!(
                            &got_set[..len],
                            &want_set[..],
                            "set4 limbs len={len} b={b:?} init={init:?}"
                        );
                        assert_eq!(&got_set[len..], &[GUARD, GUARD], "set4 guard corrupted");

                        // `add4` accumulates onto existing `out[..len]` and preserves guards.
                        let base: Vec<u64> = (0..len)
                            .map(|i| {
                                if b == [u64::MAX; 4] && init == [u64::MAX; 4] {
                                    u64::MAX
                                } else {
                                    DIRTY.wrapping_add(i as u64 * 29)
                                }
                            })
                            .collect();
                        let mut got_add = base.clone();
                        got_add.extend_from_slice(&[GUARD, GUARD]);
                        let (want_add, want_add_tail) = oracle_row4(a, b, Some(&base), init);
                        // SAFETY: `got_add.len() == len + 2 >= a.len()`.
                        let got_add_tail = unsafe { DefaultRows::add4(a, b, &mut got_add, init) };
                        assert_eq!(
                            got_add_tail, want_add_tail,
                            "add4 tail len={len} b={b:?} init={init:?}"
                        );
                        assert_eq!(
                            &got_add[..len],
                            &want_add[..],
                            "add4 limbs len={len} b={b:?} init={init:?}"
                        );
                        assert_eq!(&got_add[len..], &[GUARD, GUARD], "add4 guard corrupted");
                    }
                }
            }
        }

        // Empty slice with non-zero init returns `init` untouched without dereferencing `out`.
        let mut empty = [];
        let init = [11, 22, 33, 44];
        // SAFETY: `empty.len() == 0 >= [].len()`.
        assert_eq!(
            unsafe { DefaultRows::set4(&[], [u64::MAX; 4], &mut empty, init) },
            init
        );
        assert_eq!(
            unsafe { DefaultRows::add4(&[], [u64::MAX; 4], &mut empty, init) },
            init
        );
    }

    #[cfg(all(target_arch = "x86_64", not(miri)))]
    #[test]
    fn test_raw_cpu_features_init_bit_and_mask() {
        use crate::utils::{cpu_features, raw_cpu_features, x86_features_on_cpu};
        let raw = raw_cpu_features();
        assert_ne!(raw & (1u32 << 31), 0, "INIT sentinel bit must be set");
        assert_eq!(raw & !(1u32 << 31), cpu_features());
        assert_eq!(cpu_features(), x86_features_on_cpu());
    }

    #[cfg(all(target_arch = "x86_64", miri))]
    #[test]
    fn test_x86_features_disabled_under_miri() {
        use crate::utils::{
            adx_available, avx2_available, avx2_fma_available, cpu_features, raw_cpu_features,
            x86_features_on_cpu,
        };
        assert_eq!(x86_features_on_cpu(), 0);
        assert_eq!(raw_cpu_features(), 0);
        assert_eq!(cpu_features(), 0);
        assert!(!adx_available());
        assert!(!avx2_available());
        assert!(!avx2_fma_available());
    }
}
