//! Tests of private NR outcomes and transactional remainder finishing.
use super::*;
use crate::tests::rand_nonzero_vec;
use crate::tests::test_div::{assert_rcp_precision, exact_rcp_reference};

// At N = 3 an error band has no room to grow past p + 1, so NR declines without
// touching the output and the prepared driver retries through Knuth.
#[test]
fn test_nr_reciprocal_tiny_capacity_retries_knuth() {
    let d = rand_nonzero_vec(3, 20_300);
    let mut actual = [u64::MAX; 3];
    let window = reciprocal_divisor_window(&d, actual.len());
    assert!(!nr_rcp_attempt_static::<3>(window, &mut actual));
    assert_eq!(actual, [u64::MAX; 3]);

    let mut expected = [0; 3];
    rcp_prepared_static::<3>(&d, &mut expected, RcpAlg::Knuth);
    rcp_prepared_static::<3>(&d, &mut actual, RcpAlg::NR);
    assert_eq!(actual, expected);
}

// Static NR used to give up once its two guard limbs or its last divisor window
// passed N (R >= N - 3 or N - 2, by parity), leaving Knuth's O(R * D) path. Every
// R <= N must now complete through NR, both with the school middle product and
// with the NTT one, whose window then has up to 3 zero limbs past N.
#[test]
fn test_nr_reciprocal_static_completes_up_to_capacity() {
    fn run<const N: usize>(rs: &[usize], tops: &[u64], d_lens: &[usize], seed: u64) {
        for &r in rs {
            for (t, &top) in tops.iter().enumerate() {
                for &d_len in d_lens {
                    let mut d = rand_nonzero_vec(d_len, seed + (r * 31 + t * 7 + d_len) as u64);
                    *d.last_mut().unwrap() = top;
                    let window = reciprocal_divisor_window(&d, r);
                    let mut actual = vec![0; r];
                    let what = format!("N={N} R={r} top={top:#x} d_len={d_len}");
                    assert!(
                        nr_rcp_attempt_static::<N>(window, &mut actual),
                        "{what}: static NR declined"
                    );
                    let mut dyn_actual = vec![0; r];
                    assert!(
                        nr_rcp_attempt_dyn(window, &mut dyn_actual),
                        "{what}: dyn NR declined"
                    );
                    let exact = exact_rcp_reference(&d, r);
                    assert_rcp_precision(&what, &actual, &exact);
                    assert_rcp_precision(&what, &dyn_actual, &exact);
                }
            }
        }
    }
    let tops = [u64::MAX, 1 << 63 | 5, 3, 1];
    for n in [16usize, 64] {
        let rs: Vec<usize> = (n - 4..=n).collect();
        let d_lens = [n - 4, n];
        match n {
            16 => run::<16>(&rs, &tops, &d_lens, 20_400),
            _ => run::<64>(&rs, &tops, &d_lens, 20_500),
        }
    }
    // The NTT middle product starts at a 200-limb short operand: p + 1 >= 200.
    run::<419>(&[415, 416, 417, 418, 419], &tops, &[419], 20_600);
    run::<2048>(&[2045, 2047, 2048], &tops[1..3], &[2048], 20_700);
    // 2043 was no size of the first NTT's, whose padded convolution's transforms passed N there.
    run::<2043>(&[2042, 2043], &tops[1..3], &[2043], 20_800);
}

#[test]
fn test_nr_guard_outcomes_and_finishing() {
    const N: usize = 64;
    let mut d = rand_nonzero_vec(20, 20_100);
    d[19] |= 1 << 63;
    let mut k = rand_nonzero_vec(16, 20_101);
    k[15] |= 1 << 63;
    let mut multiple = vec![0; 36];
    mul_dyn(&d, &k, &mut multiple);
    let mut interior = multiple.clone();
    let mut half = d.clone();
    shr_buf(&mut half, 1);
    assert!(!add_buf(&mut interior, &half));

    for (n, outcome) in [
        (&multiple, NrEstimate::NeedsCorrection),
        (&interior, NrEstimate::Exact),
    ] {
        let mut q = vec![u64::MAX; 17];
        assert_eq!(nr_quo_est_dyn(n, &d, &mut q, None), outcome);
        assert_eq!(nr_quo_est_static::<N>(n, &d, &mut q), outcome);
        for divide in [div_prepared_dyn, div_prepared_static::<N>] {
            let request = division_preflight(n, &d, &mut q).unwrap();
            assert_eq!(divide(n, &d, &mut q, request, DivAlg::NR), 0);
            assert_eq!(&q[..16], k);
            assert_eq!(q[16], 0);
        }
        for divide in [div_rem_prepared_dyn, div_rem_prepared_static::<N>] {
            let mut rem = n.clone();
            let request = division_preflight(&rem, &d, &mut q).unwrap();
            assert_eq!(divide(&mut rem, &d, &mut q, request, DivAlg::NR), 0);
            assert_eq!(&q[..16], k);
            let expected = if outcome == NrEstimate::Exact {
                half.clone()
            } else {
                vec![0; 20]
            };
            assert_eq!(&rem[..20], expected);
            assert!(rem[20..].iter().all(|&v| v == 0));
        }
    }
}

#[test]
fn test_nr_failed_attempt_preserves_numerator_for_retry() {
    // Unsupported shape and a supported near-power shape rejected by estimation.
    for (n, d) in [
        (vec![u64::MAX; 9], vec![7, 3]),
        (vec![u64::MAX; 27], {
            let mut d = vec![0; 20];
            d[0] = 1;
            d[19] = 1;
            d
        }),
    ] {
        let len = n.len() - d.len() + 1;
        let mut q = vec![0xabab_abab_abab_abab; len];
        assert_eq!(nr_quo_est_dyn(&n, &d, &mut q, None), NrEstimate::Failed);
        assert_eq!(nr_quo_est_static::<64>(&n, &d, &mut q), NrEstimate::Failed);
        // The driver retries through BZ, which needs n intact.
        let mut expected_rem = n.clone();
        let mut expected_q = vec![0; len];
        let request = division_preflight(&n, &d, &mut expected_q).unwrap();
        div_rem_prepared_dyn(
            &mut expected_rem,
            &d,
            &mut expected_q,
            request,
            DivAlg::Knuth,
        );
        for spare in [false, true] {
            for divide in [div_rem_prepared_dyn, div_rem_prepared_static::<64>] {
                let mut rem = n.clone();
                let body = len - 1;
                let mut actual = vec![u64::MAX; body + if spare { 3 } else { 0 }];
                let request = division_preflight(&rem, &d, &mut actual).unwrap();
                let overflow = divide(&mut rem, &d, &mut actual, request, DivAlg::NR);
                assert_eq!(&actual[..body], &expected_q[..body]);
                if spare {
                    assert_eq!(overflow, 0);
                    assert_eq!(actual[body], expected_q[body]);
                    assert_eq!(&actual[body + 1..], &[0, 0]);
                } else {
                    assert_eq!(overflow, expected_q[body]);
                }
                assert_eq!(rem, expected_rem);
            }
        }
    }
}

#[test]
fn test_nr_correction_rejects_distant_estimate_without_committing() {
    let d = [3, 5, 7, 1 << 63];
    let mut n = [0u64; 12];
    n[11] = 1;
    let original = n;
    let mut exact = [0u64; 9];
    let request = division_preflight(&n, &d, &mut exact).unwrap();
    div_prepared_dyn(&n, &d, &mut exact, request, DivAlg::Knuth);
    for excessive in [false, true] {
        let mut q = exact;
        if excessive {
            add_prim(&mut q, 100);
        } else {
            sub_prim(&mut q, 100);
        }
        let mut candidate = n;
        let mut full_product = [0; 12];
        assert!(!nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut full_product,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
        let mut q = exact;
        if excessive {
            add_prim(&mut q, 100);
        } else {
            sub_prim(&mut q, 100);
        }
        let mut rem = [MaybeUninit::uninit(); 5];
        let mut product = [0; 8];
        assert!(
            nr_rem_finish(&n, &d, &mut q, &mut rem, &mut product, &mut |a, b, o| {
                mul_dyn(a, b, o);
            })
            .is_none()
        );
        assert_eq!(n, original);
    }
}

// Regression for BUG-DIV-03: when an overestimated quotient `q` makes `d * q >= B^(n.len())`,
// `mul_dyn`/`mul_static` returns a nonzero overflow limb `prod_of`. `nr_exact_correction` must
// treat `prod_of != 0` as part of the negative overshoot (even when `sub_buf(n, prod)` does not
// borrow!) and either decrement `q` cleanly or return `false` for BZ fallback.
#[test]
fn test_nr_exact_correction_handles_product_overflow_limb() {
    // Case 1 & 2: `prod_of == 1` with `borrowed == false`, recoverable in 1 or 2 decrements.
    let d = [3, 5, 7, 1 << 63];
    let n = [u64::MAX; 12];
    let mut expected_rem = n;
    let mut exact_q = [0u64; 9];
    let req = division_preflight(&n, &d, &mut exact_q).unwrap();
    assert_eq!(
        div_rem_prepared_dyn(&mut expected_rem, &d, &mut exact_q, req, DivAlg::Knuth),
        0
    );

    for delta in [1u64, 2] {
        for use_static in [false, true] {
            let mut q = exact_q;
            assert!(!add_prim(&mut q, delta));
            let mut check_prod = [0u64; 12];
            assert_eq!(
                mul_dyn(&d, &q, &mut check_prod),
                1,
                "overestimate by {delta} must overflow into prod_of == 1"
            );
            let mut check_sub = n;
            assert!(
                !sub_buf(&mut check_sub, &check_prod),
                "overestimate by {delta} must exercise prod_of == 1 with borrowed == false"
            );

            let mut candidate = n;
            let mut prod = [0u64; 12];
            let ok = if use_static {
                nr_exact_correction(&mut candidate, &d, &mut q, &mut prod, &mut |a, b, o| {
                    mul_static::<16>(a, b, o)
                })
            } else {
                nr_exact_correction(&mut candidate, &d, &mut q, &mut prod, &mut |a, b, o| {
                    mul_dyn(a, b, o)
                })
            };
            assert!(ok, "delta={delta} static={use_static}: should recover");
            assert_eq!(q, exact_q, "delta={delta} static={use_static}: quotient");
            assert_eq!(
                candidate, expected_rem,
                "delta={delta} static={use_static}: remainder"
            );
        }
    }

    // Case 3: `prod_of == 1` AND `borrowed == true` (`high_borrow == 2`), recoverable in 2 decrements.
    // The buggy code ignored `prod_of` and stopped after the first `add_buf` carry, returning q = 2.
    {
        let d = [0, 0, 0, (1 << 63) + 100];
        let n = [0, 0, 0, (1 << 63) + 200];
        let mut q = [3u64];
        let mut check_prod = [0u64; 4];
        assert_eq!(mul_dyn(&d, &q, &mut check_prod), 1);
        assert!(sub_buf(&mut n.clone(), &check_prod));

        let mut candidate = n;
        let mut prod = [0u64; 4];
        assert!(nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut prod,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
        assert_eq!(q, [1]);
        assert_eq!(candidate, [0, 0, 0, 100]);
    }

    // Case 4: `prod_of == 2` with `borrowed == false` (`high_borrow == 2`), recoverable in 3 decrements.
    {
        let d = [0, 0, 0, 1 << 63];
        let n = [0, 0, 0, (1 << 63) + 1];
        let mut q = [4u64];
        let mut check_prod = [0u64; 4];
        assert_eq!(mul_dyn(&d, &q, &mut check_prod), 2);
        assert!(!sub_buf(&mut n.clone(), &check_prod));

        let mut candidate = n;
        let mut prod = [0u64; 4];
        assert!(nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut prod,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
        assert_eq!(q, [1]);
        assert_eq!(candidate, [0, 0, 0, 1]);
    }

    // Case 5: Exact boundary at `NR_DIV_MAX_CORRECTIONS` (32 succeeds, 33 fails).
    {
        let d = [u64::MAX; 4];
        let n = [0, 0, 0, 1];
        let mut q32 = [NR_DIV_MAX_CORRECTIONS as u64];
        let mut candidate = n;
        let mut prod = [0u64; 4];
        assert!(nr_exact_correction(
            &mut candidate,
            &d,
            &mut q32,
            &mut prod,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
        assert_eq!(q32, [0]);
        assert_eq!(candidate, n);

        let mut q33 = [NR_DIV_MAX_CORRECTIONS as u64 + 1];
        let mut candidate = n;
        let mut prod = [0u64; 4];
        assert!(!nr_exact_correction(
            &mut candidate,
            &d,
            &mut q33,
            &mut prod,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
    }

    // Case 6: Large unrecoverable overestimate with `prod_of != 0` returns `false` cleanly.
    {
        let mut q = exact_q;
        assert!(!add_prim(&mut q, 100));
        let mut candidate = n;
        let mut prod = [0u64; 12];
        assert!(!nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut prod,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
    }

    // Case 7: Single-limb divisor `d.len() == 1` with `prod_of == 1` and `borrowed == false`.
    {
        let d = [2u64];
        let n = [u64::MAX, u64::MAX];
        let mut q = [0u64, 1 << 63]; // exact_q + 1 -> 2 * q = B^2 (prod_of = 1, prod = 0)
        let mut candidate = n;
        let mut prod = [0u64; 2];
        assert!(nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut prod,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
        assert_eq!(q, [u64::MAX, (1 << 63) - 1]);
        assert_eq!(candidate, [1, 0]);
    }

    // Case 8: `prod_of == 1` + `borrowed == true` with all-zero low limbs in `d`, where an
    // intermediate `add_buf` does NOT carry (3 decrements needed to clear `high_borrow == 2`).
    {
        let d = [0, 0, 0, 1 << 63];
        let n = [1, 0, 0, 1];
        let mut q = [3u64];
        let mut check_prod = [0u64; 4];
        assert_eq!(mul_dyn(&d, &q, &mut check_prod), 1);
        assert!(sub_buf(&mut n.clone(), &check_prod));

        let mut candidate = n;
        let mut prod = [0u64; 4];
        assert!(nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut prod,
            &mut |a, b, o| mul_dyn(a, b, o)
        ));
        assert_eq!(q, [0]);
        assert_eq!(candidate, n);
    }

    // Case 9: `dec_buf(q)` underflow when `q == [0]` and `mul` reports `prod_of != 0`.
    {
        let d = [u64::MAX];
        let mut candidate = [0u64];
        let mut q = [0u64];
        let mut prod = [0u64];
        assert!(!nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut prod,
            &mut |_a, _b, o| {
                o[0] = 0;
                1
            }
        ));
    }

    // Case 10: Adversarial `prod_of == u64::MAX` alongside `borrowed == true` must not overflow
    // `high_borrow` and must bail out immediately without touching `q`.
    {
        let d = [u64::MAX];
        let mut candidate = [0u64];
        let mut q = [7u64];
        let mut prod = [0u64];
        assert!(!nr_exact_correction(
            &mut candidate,
            &d,
            &mut q,
            &mut prod,
            &mut |_a, _b, o| {
                o[0] = u64::MAX; // sub_buf([0], [u64::MAX]) borrows -> borrowed = true
                u64::MAX
            }
        ));
        assert_eq!(q, [7]);
    }
}

// NR's error band is a middle product, which drops the carries from the columns below
// it. With an odd quotient width, the band's base lines up with the estimate's top
// guard limb, and a divisor with a small top limb scaled that dropped carry up to
// several units there. An exact division then came out one short while its guard
// limb, just under all-ones, passed as proof of the floor.
#[test]
fn test_nr_exact_division_small_top_divisor() {
    fn off_limb(q: &[u64], want: &[u64]) -> Option<usize> {
        (0..q.len().max(want.len())).find(|&i| q.get(i) != want.get(i))
    }
    fn run<const N: usize>(
        q_lens: &[usize],
        d_scale: usize,
        tops: &[u64],
        seeds: u64,
        static_too: bool,
    ) {
        for &q_len in q_lens {
            for &top in tops {
                for s in 0..seeds {
                    let seed = 30_000 + (q_len as u64) * 97 + top % 1000 * 13 + s;
                    let mut d = rand_nonzero_vec(d_scale * q_len, seed);
                    *d.last_mut().unwrap() = top;
                    let mut want = rand_nonzero_vec(q_len, seed + 1);
                    // A small top limb keeps n at q_len + d.len() - 1 limbs, so the
                    // quotient width is q_len, which is odd.
                    *want.last_mut().unwrap() = 1 << 40;
                    let mut n = vec![0; q_len + d.len()];
                    mul_dyn(&want, &d, &mut n);
                    trim_lz(&mut n);
                    assert_eq!(n.len() - d.len() + 1, q_len);
                    let what = format!("q_len={q_len} d_len={} top={top:#x} seed={seed}", d.len());

                    let mut q = vec![0; q_len];
                    let req = division_preflight(&n, &d, &mut q).unwrap();
                    div_prepared_dyn(&n, &d, &mut q, req, DivAlg::NR);
                    trim_lz(&mut q);
                    assert!(
                        q == want,
                        "dyn NR {what} off from limb {:?}",
                        off_limb(&q, &want)
                    );
                    if static_too {
                        let mut q = vec![0; q_len];
                        let req = division_preflight(&n, &d, &mut q).unwrap();
                        div_prepared_static::<N>(&n, &d, &mut q, req, DivAlg::NR);
                        trim_lz(&mut q);
                        assert!(
                            q == want,
                            "static NR {what} off from limb {:?}",
                            off_limb(&q, &want)
                        );
                    }
                }
            }
        }
    }
    // Below 200 limbs static NR takes the school middle product, which adds back the
    // column below the band and loses under an ulp; the dyn FFT and NTT ones and the
    // static NTT one (from h + 1 = 200) drop every lower column.
    let tops = [1, 0xb, 0xff, 1 << 20];
    run::<512>(&[9, 21, 63, 101], 3, &tops, 6, true);
    run::<1024>(&[201, 255], 3, &tops, 4, true);
    run::<2048>(&[401], 3, &tops, 3, true);
    run::<1>(&[739], 4, &tops, 3, false);
}

// ─── carried reciprocals ────────────────────────────────────────────────────

fn carry_d(len: usize, seed: u64) -> Vec<u64> {
    let mut d = rand_nonzero_vec(len, seed);
    d[len - 1] |= 1 << 63;
    d
}

// The chain's buffers for target precision t: its sizes, step count and divisor window.
fn chain_shape(d: &[u64], t: usize) -> ([usize; 64], usize, Vec<u64>) {
    let mut sizes = [0; 64];
    let steps = nr_rcp_schedule(t, &mut sizes);
    let mut d_work = vec![0; 2 * if steps >= 2 { sizes[1] } else { 1 } + 1];
    shl_top_copy(d, &mut d_work, 0);
    (sizes, steps, d_work)
}

// The reciprocal a chain from the one-limb seed gives at precision t.
fn chain_rcp(d: &[u64], t: usize) -> Vec<u64> {
    let (sizes, steps, d_work) = chain_shape(d, t);
    let mut x = vec![MaybeUninit::uninit(); t + 1];
    let (mut err, mut cor) = (
        vec![0x5CA7_C4ED_5CA7_C4EDu64; d_work.len() + 1],
        vec![0x5CA7_C4ED_5CA7_C4EDu64; d_work.len() + 1],
    );
    let mut seed_n = [MaybeUninit::uninit(); 4];
    let backend = DynBackend::new(None);
    assert!(nr_rcp_chain(
        &backend,
        &d_work,
        &mut x,
        &mut err,
        &mut cor,
        &mut seed_n,
        &sizes[..steps],
    ));
    // SAFETY: `nr_rcp_chain` returning `true` initialized every limb of `x`.
    unsafe { assume_init_mut(&mut x) }.to_vec()
}

// nr_rcp_resume from `seed`, with the result in x, which starts zeroed as the driver's does.
fn resume_rcp(seed: &[u64], d: &[u64], t: usize, x: &mut Vec<u64>) -> bool {
    let (sizes, steps, d_work) = chain_shape(d, t);
    let mut buf = vec![0; seed.len()];
    let mut carry = RcpCarry::new(&mut buf);
    if seed.len() > 1 {
        carry.keep(seed, true);
    }
    *x = vec![0; t + 1];
    let (mut err, mut cor) = (
        vec![0x5CA7_C4ED_5CA7_C4EDu64; d_work.len() + 1],
        vec![0x5CA7_C4ED_5CA7_C4EDu64; d_work.len() + 1],
    );
    let backend = DynBackend::new(None);
    nr_rcp_resume(
        &backend,
        &carry,
        &d_work,
        x,
        &mut err,
        &mut cor,
        &sizes[..steps],
    )
}

// The distance |a - b| fits the low limb: both have the precision their last limb allows.
fn assert_rcp_close(what: &str, a: &[u64], b: &[u64]) {
    let mut diff = a.to_vec();
    if sub_buf(&mut diff, b) {
        twos_comp(&mut diff);
    }
    assert!(
        diff[1..].iter().all(|&limb| limb == 0),
        "{what}: resumed reciprocal off by {:x?}",
        &diff[..diff.len().min(4)]
    );
}

// Every way a chain can resume: one step (a seed reaching the second-to-last precision, by the 1 or
// 2 limbs the stages' schedules leave), several steps (a stage that didn't divide, or kept nothing),
// and none (a seed past the target). Each lands as close as a chain from the one-limb seed.
#[test]
fn test_nr_rcp_resume_reaches_chain_precision() {
    for t in [9usize, 24, 65, 133, 264, 524, 1044, 2084] {
        let d = carry_d(2 * t + 8, 20_900 + t as u64);
        let chain = chain_rcp(&d, t);
        let (sizes, steps, _) = chain_shape(&d, t);
        let mut seeds = vec![sizes[1] + 1, sizes[1] + 2, t, t + 3];
        seeds.extend(sizes[2..steps].iter().map(|&p| p + 1));
        for have in seeds {
            let what = format!("t={t} seed p={have}");
            let mut x = vec![];
            assert!(
                resume_rcp(&chain_rcp(&d, have), &d, t, &mut x),
                "{what}: rejected"
            );
            assert_rcp_close(&what, &x, &chain);
        }
    }
}

// With no limb to spare, a seed's last-limb error can spill into a second band limb. Stages always
// have a spare limb, so this only costs a resume from further back a restart: either it's rejected
// and x is clear, or it lands as close as the chain.
#[test]
fn test_nr_rcp_resume_seed_without_a_spare_limb() {
    for t in [65usize, 264, 524, 1044] {
        let d = carry_d(2 * t + 8, 20_930 + t as u64);
        let chain = chain_rcp(&d, t);
        let (sizes, _, _) = chain_shape(&d, t);
        let mut x = vec![];
        if resume_rcp(&chain_rcp(&d, sizes[1]), &d, t, &mut x) {
            assert_rcp_close(&format!("t={t}"), &x, &chain);
        } else {
            assert!(x.iter().all(|&limb| limb == 0), "t={t}: x not cleared");
        }
    }
}

// No seed yet, or one below every step, leaves the chain to the caller with x untouched.
#[test]
fn test_nr_rcp_resume_without_a_usable_seed() {
    let d = carry_d(70, 20_950);
    let mut x = vec![];
    assert!(!resume_rcp(&[0], &d, 30, &mut x));
    assert!(x.iter().all(|&limb| limb == 0));
}

// A seed that isn't this divisor's fails its first band, however it's wrong, and resume leaves x
// zeroed for the chain that follows. (A zero seed is the one its band can't see: see below.)
#[test]
fn test_nr_rcp_resume_rejects_bad_seeds() {
    for t in [24usize, 133, 524] {
        let d = carry_d(2 * t + 8, 21_000 + t as u64);
        let (sizes, _, _) = chain_shape(&d, t);
        let p = sizes[1];
        let good = chain_rcp(&d, p);
        let mut bad: Vec<(String, Vec<u64>)> = vec![(
            "another divisor's".to_string(),
            chain_rcp(&carry_d(2 * t + 8, 21_100 + t as u64), p),
        )];
        for limb in [p, p / 2, 2, 1, 0] {
            let mut seed = good.clone();
            seed[limb] ^= 1 << 63;
            bad.push((format!("limb {limb} flipped"), seed));
        }
        for (name, seed) in bad {
            let mut x = vec![];
            assert!(
                !resume_rcp(&seed, &d, t, &mut x),
                "t={t} {name}: seed accepted"
            );
            assert!(
                x.iter().all(|&limb| limb == 0),
                "t={t} {name}: x not cleared"
            );
        }
    }
}

// What a chain of divisions by growing prefixes of one divisor (a root's stages) must give: exact
// quotients and remainders, whatever the carry holds.
fn assert_carried_division(what: &str, n: &[u64], d: &[u64], carry: &mut RcpCarry) {
    let mut want = vec![0; n.len() - d.len()];
    let mut want_rem = n.to_vec();
    let request = division_preflight(n, d, &mut want).unwrap();
    let want_top = div_rem_prepared_dyn(&mut want_rem, d, &mut want, request, DivAlg::Knuth);

    let mut q = vec![u64::MAX; want.len()];
    let top = div_carry_dyn(n, d, &mut q, carry);
    assert_eq!((top, &q), (want_top, &want), "{what}: quotient");

    let mut rem = n.to_vec();
    let top = div_rem_carry_dyn(&mut rem, d, &mut q, carry);
    assert_eq!((top, &q), (want_top, &want), "{what}: div_rem quotient");
    assert_eq!(rem, want_rem, "{what}: remainder");
}

// The stages' own shape: each divisor is the last one's limbs with more below them.
#[test]
fn test_nr_carry_across_growing_prefixes() {
    let root = carry_d(1600, 21_200);
    let mut buf = vec![0; 400];
    let mut carry = RcpCarry::new(&mut buf);
    let mut kept = 0;
    for w in [100usize, 200, 400, 800, 1600] {
        let d = &root[root.len() - w..];
        let mut n = rand_nonzero_vec(2 * w - 1, 21_300 + w as u64);
        n[2 * w - 2] = d[w - 1] - 1;
        assert_carried_division(&format!("w={w}"), &n, d, &mut carry);
        // Each NR division leaves a wider reciprocal, until one passes the buffer.
        assert!(carry.p >= kept, "w={w}: lost the reciprocal");
        kept = carry.p;
    }
    assert!(kept > 0, "no stage kept a reciprocal");
}

// A stage's final -1 can borrow through its zero low limbs into the limbs a lower stage divided by,
// and a long enough run reaches the limbs the reciprocal read. The divisor's bits differ from then
// on, but its value is a unit lower, far below the reciprocal's precision, so the seed still holds.
#[test]
fn test_nr_carry_across_a_borrowed_prefix() {
    let t = 133;
    let mut prefix = carry_d(300, 21_400);
    // The seed reads the top 135 limbs; the zeros run 35 limbs into them.
    prefix[..200].fill(0);
    let seed = chain_rcp(&prefix, t);

    let mut d = vec![0; 300];
    d.extend_from_slice(&prefix);
    assert!(!dec_buf(&mut d));
    assert_ne!(&d[300..], &prefix[..]);
    let target = 2 * t - 1;
    let mut x = vec![];
    assert!(resume_rcp(&seed, &d, target, &mut x), "seed rejected");
    assert_rcp_close("borrowed", &x, &chain_rcp(&d, target));

    let mut buf = vec![0; 200];
    let mut carry = RcpCarry::new(&mut buf);
    carry.keep(&seed, true);
    let mut n = rand_nonzero_vec(1199, 21_402);
    n[1198] = d[599] - 1;
    assert_carried_division("the prefix less one", &n, &d, &mut carry);
}

// A carry from another divisor costs a restart, not a wrong result, and the restart's reciprocal
// replaces it.
#[test]
fn test_nr_carry_from_another_divisor() {
    let (other, d) = (carry_d(400, 21_500), carry_d(800, 21_501));
    let mut buf = vec![0; 500];
    let mut carry = RcpCarry::new(&mut buf);
    carry.keep(&chain_rcp(&other, 133), true);
    let mut n = rand_nonzero_vec(1599, 21_502);
    n[1598] = d[799] - 1;
    assert_carried_division("foreign seed", &n, &d, &mut carry);
    let want = chain_rcp(&d, carry.p);
    assert_rcp_close("restarted", &carry.x[..=carry.p], &want);
}

// A zero reciprocal passes its own band, since d 0 has no error limbs to read. The quotient's band
// catches it, the driver retries through BZ, and the carry forgets it for the next stage.
#[test]
fn test_nr_carry_zero_seed() {
    let d = carry_d(800, 21_600);
    let mut buf = vec![0; 300];
    let mut carry = RcpCarry::new(&mut buf);
    carry.keep(&vec![0; 134], true);
    let mut n = rand_nonzero_vec(1599, 21_601);
    n[1598] = d[799] - 1;

    let mut want = vec![0; 799];
    let request = division_preflight(&n, &d, &mut want).unwrap();
    let want_top = div_prepared_dyn(&n, &d, &mut want, request, DivAlg::Knuth);
    let mut q = vec![u64::MAX; 799];
    let top = div_carry_dyn(&n, &d, &mut q, &mut carry);
    assert_eq!((top, &q), (want_top, &want));
    assert_eq!(carry.p, 0, "the carry kept a failed reciprocal");
}

// Both carried entries read and leave the carry: the wrong one wouldn't change a single output.
#[test]
fn test_nr_carry_entries_use_the_carry() {
    let d = carry_d(1000, 21_700);
    let mut n = rand_nonzero_vec(1999, 21_701);
    n[1998] = d[999] - 1;
    let mut q = vec![0; 999];

    let mut buf = vec![0; 600];
    let mut carry = RcpCarry::new(&mut buf);
    div_carry_dyn(&n, &d, &mut q, &mut carry);
    assert!(carry.p > 0, "div_carry_dyn left no reciprocal");

    let mut buf = vec![0; 600];
    let mut carry = RcpCarry::new(&mut buf);
    let mut rem = n.clone();
    div_rem_carry_dyn(&mut rem, &d, &mut q, &mut carry);
    assert!(carry.p > 0, "div_rem_carry_dyn left no reciprocal");

    // Each reads it, too: a zero seed is only there to be read, and failing clears it.
    for rem in [false, true] {
        let mut buf = vec![0; 600];
        let mut carry = RcpCarry::new(&mut buf);
        carry.keep(&vec![0; 134], true);
        if rem {
            div_rem_carry_dyn(&mut n.clone(), &d, &mut q, &mut carry);
        } else {
            div_carry_dyn(&n, &d, &mut q, &mut carry);
        }
        assert_eq!(carry.p, 0, "seed ignored (remainder: {rem})");
    }
}

// keep: a reciprocal past the buffer leaves the last one, and a failed one clears it.
#[test]
fn test_nr_carry_keep() {
    let mut buf = vec![0; 4];
    let mut carry = RcpCarry::new(&mut buf);
    carry.keep(&[1, 2, 3], true);
    assert_eq!(carry.p, 2);
    carry.keep(&[4, 5, 6, 7, 8], true);
    assert_eq!((carry.p, &carry.x[..=carry.p]), (2, &[1, 2, 3][..]));
    carry.keep(&[9, 9, 9], false);
    assert_eq!(carry.p, 0);
}

// OPT-DIV-06 parity: verify `knuth_loop_body::<Base, true>` (complemented / ADX path) and
// `knuth_loop_body::<Base, false>` (uncomplemented / Base path) produce identical quotients and
// remainders across `q_len = 0..64`, `d_len = 2..17`, `restore = true/false`, `of = None/Some`,
// sparse `q == 0` runs, `q == u64::MAX` (`n2 == d1 && n1 == d0`), and `b1` add-backs.
#[test]
fn test_knuth_loop_comp_and_non_comp_parity() {
    use crate::utils::Base;
    for d_len in [2usize, 3, 4, 7, 17] {
        for q_len in [0usize, 1, 2, 3, 5, 16, 40] {
            for pat in 0..5u64 {
                let mut d = rand_nonzero_vec(d_len, 95_000 + (d_len as u64) * 53 + pat);
                d[d_len - 1] |= 1 << 63;
                let n_len = d_len + q_len;
                let mut n = rand_nonzero_vec(n_len, 96_000 + (q_len as u64) * 31 + pat);
                let mut init_of = 0u64;
                match pat {
                    0 => {
                        // Sparse q == 0 runs in the middle of the quotient.
                        n.fill(0);
                        n[0] = 7;
                        n[n_len - 1] = d[d_len - 1] - 1;
                    }
                    1 => {
                        // Force `n2 == d1 && n1 == d0` (`q == u64::MAX`) with `d = MAX` when d_len >= 3.
                        d.fill(u64::MAX);
                        n.fill(u64::MAX);
                        init_of = if d_len >= 3 {
                            d[d_len - 1]
                        } else {
                            d[d_len - 1] - 1
                        };
                        if n_len >= 2 {
                            n[n_len - 1] = d[d_len - 2];
                            n[n_len - 2] = 1;
                        }
                    }
                    2 => {
                        // Force `n2 == d1 && n1 == d0` with `d1 = 1<<63, d0 = 0`, low limbs MAX.
                        d.fill(u64::MAX);
                        d[d_len - 1] = 1 << 63;
                        d[d_len - 2] = 0;
                        n.fill(0);
                        init_of = if d_len >= 3 { 1 << 63 } else { (1 << 63) - 1 };
                    }
                    3 => {
                        // Force `b1` add-back (large low limbs in `d`, small low limbs in `n`).
                        d.fill(u64::MAX);
                        d[d_len - 1] = 1 << 63;
                        d[d_len - 2] = 1;
                        n.fill(0);
                        n[n_len - 1] = (1 << 63) - 1;
                        if n_len >= 2 {
                            n[n_len - 2] = u64::MAX;
                        }
                    }
                    _ => {
                        init_of = d[d_len - 1] / 2;
                    }
                }
                let v = reciprocal_3_2(d[d_len - 1], d[d_len - 2]);
                let use_of = pat != 0 && (pat != 3 || q_len == 0);
                for restore in [true, false] {
                    let (mut n_f, mut n_t) = (n.clone(), n.clone());
                    let (mut q_f, mut q_t) =
                        (vec![0xDEAD_BEEFu64; q_len], vec![0xDEAD_BEEFu64; q_len]);
                    let (mut of_f, mut of_t) = (init_of, init_of);
                    let top_f = knuth_loop_body::<Base, false>(
                        &mut n_f,
                        use_of.then_some(&mut of_f),
                        &d,
                        &mut q_f,
                        v,
                        restore,
                    );
                    let top_t = knuth_loop_body::<Base, true>(
                        &mut n_t,
                        use_of.then_some(&mut of_t),
                        &d,
                        &mut q_t,
                        v,
                        restore,
                    );
                    assert_eq!(
                        (top_f, &q_f),
                        (top_t, &q_t),
                        "quotient mismatch d={d_len} q={q_len} pat={pat} restore={restore}"
                    );
                    if use_of {
                        assert_eq!((of_f, of_t), (0, 0));
                    }
                    if restore {
                        assert_eq!(n_f, n_t, "remainder mismatch d={d_len} q={q_len} pat={pat}");
                        assert!(n_f[d_len..].iter().all(|&x| x == 0));
                    }
                }
            }
        }
    }
}

// OPT-DIV-08: closed-form `bz_depth` is bit-identical to the ceiling-halving `while` loop across
// all `(n, leaf)` pairs including boundaries and `usize::MAX`.
#[test]
fn test_bz_depth_closed_form_matches_loop() {
    fn loop_depth(mut n: usize, bz_leaf: usize) -> u32 {
        let leaf = bz_leaf.max(2);
        let mut depth = 0u32;
        while n > leaf {
            n = n.div_ceil(2);
            depth += 1;
        }
        depth
    }
    for leaf in [0usize, 1, 2, 3, 4, 5, 7, 16, 64, 140, 255] {
        for n in (0usize..=2048).chain([
            10_000,
            65_536,
            (1usize << 31) - 1,
            1usize << 31,
            (1usize << 31) + 1,
            usize::MAX / 2,
            usize::MAX - 1,
            usize::MAX,
        ]) {
            assert_eq!(bz_depth(n, leaf), loop_depth(n, leaf), "n={n} leaf={leaf}");
        }
    }
}

// OPT-DIV-08: `nr_refine_rcp_zero_lo` matches `nr_refine_rcp` bit-for-bit on uninitialized
// `rcp_lo` storage across both `neg` / `!neg`, `trunc` / `!trunc`, and all-zero `c_lo` cases
// (also exercised directly under Miri to prove zero uninitialized reads).
#[test]
fn test_nr_rcp_zero_lo_miri_and_parity() {
    for t in [1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32] {
        for pat in 0..3u64 {
            let mut d = rand_nonzero_vec((2 * t + 4).max(6), 98_000 + (t as u64) * 19 + pat);
            match pat {
                0 => {
                    *d.last_mut().unwrap() |= 1 << 63;
                }
                1 => {
                    d.fill(0);
                    *d.last_mut().unwrap() = 1 << 63;
                }
                _ => {
                    d.fill(u64::MAX);
                }
            }
            let (sizes, steps, d_work) = chain_shape(&d, t);
            let mut x_uninit = vec![MaybeUninit::uninit(); t + 1];
            let mut err = vec![0x5CA7_C4ED_5CA7_C4EDu64; d_work.len() + 1];
            let mut cor = vec![0x5CA7_C4ED_5CA7_C4EDu64; d_work.len() + 1];
            let mut seed_n = [MaybeUninit::uninit(); 4];
            let backend = StaticBackend::<64>;
            assert!(nr_rcp_chain(
                &backend,
                &d_work,
                &mut x_uninit,
                &mut err,
                &mut cor,
                &mut seed_n,
                &sizes[..steps],
            ));
            let got = unsafe { assume_init_mut(&mut x_uninit) };
            // Verify against reference chain using public `nr_refine_rcp` with zeroed `x`.
            let mut want = vec![0u64; t + 1];
            let seed_r = want.len().min(2);
            let mut sn = vec![0u64; seed_r + 2];
            let mut seed_of = 1u64;
            let sstart = want.len() - seed_r;
            div_buf_of(
                &mut sn,
                &mut seed_of,
                end_ref(&d_work, 3),
                &mut want[sstart..],
            );
            inc_buf(&mut want[sstart..]);
            let mut p = 1usize;
            for &q in sizes[..steps].iter().rev() {
                let wstart = want.len() - (q + 1);
                assert!(nr_refine_rcp(
                    end_ref(&d_work, 2 * p + 1),
                    &mut want[wstart..],
                    &mut err,
                    &mut cor,
                    p,
                    q & 1 == 1,
                    &mut |a, b, o| mid_mul_static::<64>(a, b, o),
                    &mut |a, b, o| hi_mul_static::<64>(a, b, o),
                ));
                p = q;
            }
            assert_eq!(got, &want[..], "t={t} pat={pat}");
        }
    }
}

// OPT-DIV-01: direct unit tests of `nr_rem_finish_bnm1` across exact-multiple (`B^m - 1 -> 0`
// canonicalization), ±1 / ±2 quotient perturbation, `q.len() > m` (folded `q`), and distant
// bad estimates, plus end-to-end `div_rem` checks across schoolbook `lo_mul`, Karatsuba `lo_mul`,
// thin `q_low << d`, and transform-size cyclic `mul_mod_bnm1` (both dynamic and static).
#[test]
fn test_nr_rem_finish_lo_mul_and_bnm1_exact_and_structured() {
    // 1. Direct `nr_rem_finish_bnm1` boundary matrix (including exact multiple r = 0 with q = exact + 1 -> B^m - 1 -> 0).
    for &(d_len, q_body, m_extra) in &[(4usize, 10usize, 0usize), (4, 16, 2), (16, 16, 4)] {
        let mut d = rand_nonzero_vec(d_len, 99_000 + d_len as u64);
        d[d_len - 1] |= 1 << 63;
        let q_exact = rand_nonzero_vec(q_body, 99_100 + q_body as u64);
        let mut d_minus_1 = d.clone();
        assert!(!dec_buf(&mut d_minus_1));

        for (r_label, r_want) in [
            ("zero", vec![0u64; d_len]),
            ("one", {
                let mut v = vec![0u64; d_len];
                v[0] = 1;
                v
            }),
            ("d-1", d_minus_1.clone()),
        ] {
            let mut n = vec![0u64; d_len + q_body];
            mul_dyn(&d, &q_exact, &mut n);
            assert!(!add_buf(&mut n, &r_want));
            trim_lz(&mut n);
            let q_full_len = n.len() - d_len + 1;
            let mut q_ref = vec![0u64; q_full_len];
            q_ref[..q_body].copy_from_slice(&q_exact);

            let m = d_len + 1 + m_extra;
            for delta in [-1i64, 0, 1] {
                let mut q = q_ref.clone();
                if delta > 0 {
                    assert!(!add_prim(&mut q, delta as u64));
                } else if delta < 0 {
                    assert!(!sub_prim(&mut q, (-delta) as u64));
                }
                let mut rem = vec![0xDEAD_BEEFu64; m];
                let mut prod = vec![0xDEAD_BEEFu64; m];
                let mut q_fold = vec![0xDEAD_BEEFu64; if q.len() > m { m } else { 0 }];
                let got_rem = nr_rem_finish_bnm1(
                    &n,
                    &d,
                    &mut q,
                    &mut rem,
                    &mut prod,
                    &mut q_fold,
                    &mut |a, b, o| mul_mod_bnm1_dyn(a, b, o),
                )
                .expect("±1 estimate must recover");
                assert_eq!(
                    q, q_ref,
                    "d={d_len} q={q_body} m={m} {r_label} delta={delta}: q"
                );
                assert_eq!(
                    &got_rem[..d_len],
                    &r_want[..],
                    "d={d_len} q={q_body} m={m} {r_label} delta={delta}: rem"
                );
                assert_eq!(got_rem[d_len], 0);
            }

            // Distant estimate must fail cleanly.
            for excessive in [false, true] {
                let mut q = q_ref.clone();
                if excessive {
                    add_prim(&mut q, 100);
                } else {
                    sub_prim(&mut q, 100);
                }
                let mut rem = vec![0u64; m];
                let mut prod = vec![0u64; m];
                let mut q_fold = vec![0u64; if q.len() > m { m } else { 0 }];
                assert!(nr_rem_finish_bnm1(
                    &n,
                    &d,
                    &mut q,
                    &mut rem,
                    &mut prod,
                    &mut q_fold,
                    &mut |a, b, o| mul_mod_bnm1_dyn(a, b, o),
                )
                .is_none());
            }
        }
    }

    // 2. End-to-end `div_rem` across schoolbook `lo_mul`, Karatsuba `lo_mul`, thin `q_low << d`,
    // and transform-size cyclic `mul_mod_bnm1` (exact multiples, r = 1, r = d - 1, and random).
    let shapes: &[(usize, usize, bool)] = &[
        (32, 32, true),      // schoolbook lo_mul (dyn + static)
        (120, 120, true),    // Karatsuba Mulders lo_mul (dyn + static)
        (600, 80, true),     // thin q_low << d past kara (dyn + static)
        (1024, 1024, true),  // transform cyclic mul_mod_bnm1 (dyn + static)
        (1024, 1400, true),  // transform cyclic with q.len() > m (folded q, dyn + static)
        (2048, 2048, false), // larger FFT cyclic mul_mod_bnm1 (dyn)
    ];
    for &(d_len, q_body, check_static) in shapes {
        for pat in 0..3u64 {
            let mut d = rand_nonzero_vec(d_len, 99_200 + (d_len as u64) * 17 + pat);
            if pat == 0 {
                d[d_len - 1] |= 1 << 63;
            } else if pat == 1 {
                d[d_len - 1] = 1; // sh = 63
            } else {
                d.fill(u64::MAX);
                d[0] = 1;
            }
            let q_want = rand_nonzero_vec(q_body, 99_300 + (q_body as u64) * 13 + pat);
            let mut r_want = vec![0u64; d_len];
            match pat {
                0 => {} // exact multiple (r == 0)
                1 => r_want[0] = 1,
                _ => {
                    r_want.copy_from_slice(&d);
                    assert!(!dec_buf(&mut r_want)); // r == d - 1
                }
            }
            let mut n = vec![0u64; d_len + q_body];
            mul_dyn(&d, &q_want, &mut n);
            assert!(!add_buf(&mut n, &r_want));
            trim_lz(&mut n);
            let body = div_quotient_len(n.len(), d_len);
            let mut want_q = vec![0u64; body + 1];
            want_q[..q_body].copy_from_slice(&q_want);

            // Forced NR dyn
            let mut rem_d = n.clone();
            let mut q_d = vec![0xDEAD_BEEFu64; body + 1];
            let req = division_preflight(&rem_d, &d, &mut q_d).unwrap();
            assert_eq!(
                div_rem_prepared_dyn(&mut rem_d, &d, &mut q_d, req, DivAlg::NR),
                0
            );
            assert_eq!(
                q_d, want_q,
                "dyn NR div_rem q d={d_len} q={q_body} pat={pat}"
            );
            assert_eq!(
                &rem_d[..d_len],
                &r_want[..],
                "dyn NR div_rem r d={d_len} q={q_body} pat={pat}"
            );
            assert!(rem_d[d_len..].iter().all(|&x| x == 0));

            if check_static {
                let mut rem_s = n.clone();
                let mut q_s = vec![0xDEAD_BEEFu64; body + 1];
                let req = division_preflight(&rem_s, &d, &mut q_s).unwrap();
                assert_eq!(
                    div_rem_prepared_static::<4096>(&mut rem_s, &d, &mut q_s, req, DivAlg::NR),
                    0
                );
                assert_eq!(
                    q_s, want_q,
                    "static NR div_rem q d={d_len} q={q_body} pat={pat}"
                );
                assert_eq!(
                    &rem_s[..d_len],
                    &r_want[..],
                    "static NR div_rem r d={d_len} q={q_body} pat={pat}"
                );
                assert!(rem_s[d_len..].iter().all(|&x| x == 0));
            }
        }
    }
}

// OPT-DIV-04 adversarial regression test: explicitly exercises BOTH sides of the critical
// `n[n.len() - 1].leading_zeros() >= sh as u32` guard in `DynBackend::nr_refine_quo` at
// transform sizes (FFT/NTT), plus `nr_rcp_shared_dyn` in `rcp_prepared_dyn`.
// Without the guard, `n[last].leading_zeros() < sh` truncates the top bits of `n << sh` in
// `n_top`, producing wrong quotients!
#[test]
fn test_nr_shared_spectrum_leading_zeros_guard_adversarial() {
    // Choose `q_body` large enough that `h + 2 > dyn_partial_mul` AND `dyn_dispatch` picks FFT.
    let partial_floor = k::mul_floors::dyn_partial_mul();
    let d_len = (2 * partial_floor + 64).max(1024);
    let q_body = d_len;

    // (sh, n_lz, expect_shared_guard_open)
    let cases: &[(u32, u32, bool)] = &[
        // Guard rejects shared path (`n_lz < sh`): must fall back to separate `(n, x)` cleanly.
        (1, 0, false),
        (20, 0, false),
        (20, 19, false),
        (63, 0, false),
        (63, 62, false),
        // Guard accepts shared path (`n_lz >= sh`): must hit `nr_quo_shared_dyn` cleanly.
        (0, 0, true),
        (1, 1, true),
        (1, 63, true),
        (20, 20, true),
        (20, 40, true),
        (63, 63, true),
    ];

    for &(sh, n_lz, expect_shared) in cases {
        let mut d = rand_nonzero_vec(d_len, 100_000 + sh as u64 * 97 + n_lz as u64);
        d[d_len - 1] = (1u64 << (63 - sh)) | (d[d_len - 1] & ((1u64 << (63 - sh)) - 1));
        assert_eq!(d[d_len - 1].leading_zeros(), sh);

        let mut n = rand_nonzero_vec(d_len + q_body, 101_000 + sh as u64 * 53 + n_lz as u64);
        let n_top_limb =
            (1u64 << (63 - n_lz)) | (n[d_len + q_body - 1] & ((1u64 << (63 - n_lz)) - 1));
        n[d_len + q_body - 1] = n_top_limb;
        assert_eq!(n[n.len() - 1].leading_zeros(), n_lz);
        assert_eq!(n_lz >= sh, expect_shared);

        let what =
            format!("d_len={d_len} q_body={q_body} sh={sh} n_lz={n_lz} shared={expect_shared}");

        // Reference via BZ
        let mut want_rem = n.clone();
        let mut want_q = vec![0u64; q_body + 1];
        let req = division_preflight(&want_rem, &d, &mut want_q).unwrap();
        assert_eq!(
            div_rem_prepared_dyn(&mut want_rem, &d, &mut want_q, req, DivAlg::BZ),
            0
        );

        // Forced NR div (quotient-only)
        let mut got_q = vec![0xDEAD_BEEFu64; q_body + 1];
        let req = division_preflight(&n, &d, &mut got_q).unwrap();
        assert_eq!(div_prepared_dyn(&n, &d, &mut got_q, req, DivAlg::NR), 0);
        assert_eq!(got_q, want_q, "NR div {what}");

        // Forced NR div_rem
        let mut got_rem = n.clone();
        let mut got_qr = vec![0xDEAD_BEEFu64; q_body + 1];
        let req = division_preflight(&got_rem, &d, &mut got_qr).unwrap();
        assert_eq!(
            div_rem_prepared_dyn(&mut got_rem, &d, &mut got_qr, req, DivAlg::NR),
            0
        );
        assert_eq!(got_qr, want_q, "NR div_rem q {what}");
        assert_eq!(got_rem, want_rem, "NR div_rem rem {what}");
    }

    // Exercise `nr_rcp_shared_dyn` at transform size (`R = 2048`) for both normalized and shifted divisors.
    for sh in [0u32, 23, 63] {
        let r = 2048usize;
        let mut d = rand_nonzero_vec(r + 1, 102_000 + sh as u64);
        d[r] = (1u64 << (63 - sh)) | (d[r] & ((1u64 << (63 - sh)) - 1));
        let mut got = vec![0xDEAD_BEEFu64; r];
        rcp_prepared_dyn(&d, &mut got, RcpAlg::NR);
        let exact = exact_rcp_reference(&d, r);
        assert_rcp_precision(&format!("nr_rcp_shared_dyn r={r} sh={sh}"), &got, &exact);
    }
}

// OPT-DIV-09/10 x86-64 BMI2 (`mulx`) runtime verification: whenever CPUID reports BMI2 (bit 8 of
// leaf 7.0 EBX — e.g. native Haswell+ OR Rosetta 2 with `ROSETTA_ADVERTISE_AVX=1`, even without
// ADX!), directly executes `div_3_2_limb_bmi2`, `div_prim_asm_bmi2` (`s == 0` and `s != 0`), and
// `div_prim2_asm_bmi2` (`s == 0` and `s != 0`) and checks bit-exact parity against portable refs.
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[test]
fn test_x86_bmi2_div_kernels_parity() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    #[allow(unused_unsafe)]
    let has_bmi2 = unsafe {
        let max_leaf = core::arch::x86_64::__cpuid(0).eax;
        max_leaf >= 7 && (core::arch::x86_64::__cpuid_count(7, 0).ebx & (1 << 8)) != 0
    };
    #[cfg(not(target_feature = "bmi2"))]
    assert_eq!(div_bmi2_available(), has_bmi2);
    if !has_bmi2 {
        return;
    }

    #[target_feature(enable = "bmi2")]
    unsafe fn run_div_3_2(u2: u64, u1: u64, u0: u64, d1: u64, d0: u64, v: u64) -> (u64, u64, u64) {
        div_3_2_limb_bmi2(u2, u1, u0, d1, d0, v)
    }
    #[target_feature(enable = "bmi2")]
    unsafe fn run_div_prim(buf: &mut [u64], d: u64, v: u64, s: u32, r: u64) -> u64 {
        div_prim_asm_bmi2(buf, d, v, s, r)
    }
    #[target_feature(enable = "bmi2")]
    unsafe fn run_div_prim2(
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

    let mut rng = StdRng::seed_from_u64(0xB12_D109);
    let edges = [0u64, 1, 2, (1 << 63) - 1, 1 << 63, u64::MAX - 1, u64::MAX];

    // 1. div_3_2_limb_bmi2: edges + random + exact/rare rem >= d triggers.
    for case in 0..5_000usize {
        let d1 = if case < 49 {
            edges[case / 7]
        } else {
            rng.gen()
        } | (1 << 63);
        let d0 = if case < 49 {
            edges[case % 7]
        } else {
            rng.gen()
        };
        let d = ((d1 as u128) << 64) | d0 as u128;
        let top = match case % 4 {
            0 => 0,
            1 => d - 1,
            2 => d / 2,
            _ => rng.gen::<u128>() % d,
        };
        let u0 = edges.get(case % 10).copied().unwrap_or_else(|| rng.gen());
        let (u2, u1) = ((top >> 64) as u64, top as u64);
        let v = reciprocal_3_2(d1, d0);
        let got = unsafe { run_div_3_2(u2, u1, u0, d1, d0, v) };
        let want = div_3_2_limb_portable(u2, u1, u0, d1, d0, v);
        assert_eq!(got, want, "div_3_2_limb_bmi2 case={case}");
    }

    // 2. div_prim_asm_bmi2: s = 0..64, len = 1..65.
    for s in 0..64u32 {
        let d_raw = (1u64 << (63 - s)) | (rng.gen::<u64>() & ((1u64 << (63 - s)) - 1));
        let dn = d_raw << s;
        let v = reciprocal_2_1(dn);
        for len in [1usize, 2, 3, 4, 7, 16, 65] {
            for pat in 0..3u64 {
                let mut a: Vec<u64> = match pat {
                    0 => vec![u64::MAX; len],
                    1 => (0..len)
                        .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                        .collect(),
                    _ => (0..len).map(|_| rng.gen()).collect(),
                };
                let mut b = a.clone();
                let r_init = match pat {
                    0 => dn - 1,
                    1 => 0,
                    _ => rng.gen::<u64>() % dn,
                };
                let got_r = unsafe { run_div_prim(&mut a, dn, v, s, r_init) };
                let want_r = div_prim_asm_portable(&mut b, dn, v, s, r_init);
                assert_eq!(
                    (got_r, &a),
                    (want_r, &b),
                    "div_prim_asm_bmi2 s={s} len={len} pat={pat}"
                );
            }
        }
    }

    // 3. div_prim2_asm_bmi2: s = 0..64, len = 1..65 (including full 128-bit r1 != 0 and dn - 1).
    for s in 0..64u32 {
        let d_raw = (1u128 << (127 - s)) | (rng.gen::<u128>() & ((1u128 << (127 - s)) - 1));
        let dn = d_raw << s;
        let (d1, d0) = ((dn >> 64) as u64, dn as u64);
        let v = reciprocal_3_2(d1, d0);
        for len in [1usize, 2, 3, 4, 7, 16, 65] {
            for pat in 0..3u64 {
                let mut a: Vec<u64> = match pat {
                    0 => vec![u64::MAX; len],
                    1 => (0..len)
                        .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                        .collect(),
                    _ => (0..len).map(|_| rng.gen()).collect(),
                };
                let mut b = a.clone();
                let r_init = match pat {
                    0 => dn - 1,
                    1 => {
                        if d0 != 0 {
                            (d1 as u128) << 64
                        } else {
                            0
                        }
                    }
                    _ => rng.gen::<u128>() % dn,
                };
                let (r1, r0) = ((r_init >> 64) as u64, r_init as u64);
                let got_r = unsafe { run_div_prim2(&mut a, d1, d0, v, s, r1, r0) };
                let want_r = div_prim2_asm_portable(&mut b, d1, d0, v, s, r1, r0);
                assert_eq!(
                    (got_r, &a),
                    (want_r, &b),
                    "div_prim2_asm_bmi2 s={s} len={len} pat={pat}"
                );
            }
        }
    }
}
