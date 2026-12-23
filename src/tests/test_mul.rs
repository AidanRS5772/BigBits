use super::{mul_ref, rand_nonzero_vec, to_u128};
use crate::tuning::{k, resolved};
use crate::utils::mul::*;
use crate::utils::utils::trim_lz;
use crate::utils::{
    fft_product_allowed, FFT_BNM1_16BIT_CUTOFF, FFT_MID_16BIT_CUTOFF, FFT_ONE, FFT_VERIFICATION,
    NTT_ONE,
};
use bigbits_fft::{Product as FftProduct, Tuning as FftTuning, Verification as FftVerification};
use bigbits_ntt::Tuning;

// mul.karatsuba is f64; derive a usize version for size calculations
const KARA_CUTOFF: usize = resolved::mul::KARATSUBA as usize + 1;

// ─── boundary finders ────────────────────────────────────────────────────────

// The boundary finders read the live boundary (`mul.kara`), whatever a preset makes it.
// The largest s that is schoolbook at l = 4s (chunking's side of the boundary), and that l.
fn flat_branch() -> (usize, usize) {
    let s = (3..400)
        .rev()
        .find(|&s| is_school(4 * s, s))
        .expect("no schoolbook shape at l = 4s");
    (4 * s, s)
}

// A shape with s above half where schoolbook gives way to Karatsuba: (l, last school s, first
// Karatsuba s).
fn curved_boundary() -> (usize, usize, usize) {
    (8..400)
        .find_map(|l| {
            let half = (l + 1) / 2;
            let s = (half + 1..l).find(|&s| is_school(l, s) && !is_school(l, s + 1))?;
            Some((l, s, s + 1))
        })
        .expect("no schoolbook-to-Karatsuba change above half")
}

// ─── helpers ─────────────────────────────────────────────────────────────────

const fn max_usize(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

fn norm(mut v: Vec<u64>, c: u64) -> Vec<u64> {
    if c > 0 {
        v.push(c);
    }
    v
}

/// Like mul_ref but returns (buf, carry) separately instead of appending carry.
fn mul_ref_parts(a: &[u64], b: &[u64]) -> (Vec<u64>, u64) {
    if a.is_empty() || b.is_empty() {
        return (vec![0], 0);
    }
    let mut out = vec![0u64; a.len() + b.len() - 1];
    let c = mul_buf(a, b, &mut out);
    (out, c)
}

fn mul_ref_oversized(a: &[u64], b: &[u64], out_len: usize) -> Vec<u64> {
    let raw_len = a.len() + b.len() - 1;
    let (mut out, carry) = mul_ref_parts(a, b);
    out.resize(out_len, 0);
    if out_len > raw_len {
        out[raw_len] = carry;
    }
    out
}

fn sqr_ref_parts(a: &[u64]) -> (Vec<u64>, u64) {
    mul_ref_parts(a, a)
}

fn mid_mul_ref(long: &[u64], short: &[u64]) -> Vec<u64> {
    let n = short.len();
    let full = mul_ref(long, short);
    if full.len() < 2 * n {
        let mut padded = full;
        padded.resize(2 * n, 0);
        padded[n - 1..2 * n - 1].to_vec()
    } else {
        full[n - 1..2 * n - 1].to_vec()
    }
}

fn mid_mul_school_carry(long: &[u64], short: &[u64]) -> (u64, u64) {
    let mut out = vec![0u64; short.len()];
    mid_mul_buf(long, short, &mut out)
}

/// Reference for hi_mul: compute the full product (untrimmed), extract the
/// same columns that hi_mul_buf targets.
fn hi_mul_ref(a: &[u64], b: &[u64], out_len: usize) -> Vec<u64> {
    let full_len = a.len() + b.len() - 1;
    let mut full = vec![0u64; full_len];
    let _c = mul_buf(a, b, &mut full);
    // hi_mul_buf computes columns d..d+out_len where:
    let d = full_len.saturating_sub(out_len);
    full[d..d + out_len].to_vec()
}

fn hi_sqr_ref(a: &[u64], out_len: usize) -> Vec<u64> {
    let full_len = 2 * a.len() - 1;
    let mut full = vec![0u64; full_len];
    let _c = mul_buf(a, a, &mut full);
    let d = full_len.saturating_sub(out_len);
    full[d..d + out_len].to_vec()
}

/// Build a human-readable diff report showing where two buffers diverge.
fn diff_report(
    got: &[u64],
    got_carry: u64,
    expected: &[u64],
    exp_carry: u64,
    msg: &str,
) -> Option<String> {
    let carry_match = got_carry == exp_carry;
    let len_match = got.len() == expected.len();
    let min_len = got.len().min(expected.len());

    // Collect differing limb indices
    let mut diffs: Vec<usize> = Vec::new();
    for i in 0..min_len {
        if got[i] != expected[i] {
            diffs.push(i);
        }
    }

    if carry_match && len_match && diffs.is_empty() {
        return None; // Everything matches
    }

    let mut report = format!("\n  MISMATCH: {msg}\n");

    // Carry line
    if carry_match {
        report += &format!("  carry: MATCH ({got_carry:#x})\n");
    } else {
        report += &format!("  carry: DIFFERS  got={got_carry:#x}  expected={exp_carry:#x}\n");
    }

    // Length line
    if !len_match {
        report += &format!(
            "  length: DIFFERS  got={}  expected={}\n",
            got.len(),
            expected.len()
        );
    }

    if diffs.is_empty() {
        return Some(report);
    }

    report += &format!(
        "  buffer: first diff at limb {}, {}/{} limbs differ\n",
        diffs[0],
        diffs.len(),
        min_len
    );

    // Show up to 5 differing limbs with context
    for (shown, &i) in diffs.iter().enumerate() {
        if shown >= 5 {
            report += &format!("  ... and {} more differing limbs\n", diffs.len() - 5);
            break;
        }
        let g = got[i];
        let e = expected[i];
        let diff = (g as i128) - (e as i128);
        report += &format!("    limb[{i}]: got={g:#018x}  expected={e:#018x}  diff={diff}\n");
    }

    Some(report)
}

/// Assert two results match exactly, showing carry separately and a
/// readable diff on failure.
fn assert_eq_result(got: &[u64], got_carry: u64, expected: &[u64], exp_carry: u64, msg: &str) {
    if let Some(report) = diff_report(got, got_carry, expected, exp_carry, msg) {
        panic!("{report}");
    }
}

/// Assert two trimmed buffers match (for cases where carry is already folded in).
fn assert_eq_buf(got: &[u64], expected: &[u64], msg: &str) {
    let mut g = got.to_vec();
    let mut e = expected.to_vec();
    trim_lz(&mut g);
    trim_lz(&mut e);
    assert_eq_result(&g, 0, &e, 0, msg);
}

fn limb_delta(got: u64, expected: u64) -> i128 {
    let diff = got.wrapping_sub(expected);
    if diff <= i64::MAX as u64 {
        diff as i128
    } else {
        -((0u64.wrapping_sub(diff)) as i128)
    }
}

/// For approximate algorithms that skip lower columns/input limbs:
/// - Limb 0 can differ by any amount (missing carry low word)
/// - Limb 1 can differ by a bounded carry count
/// - Limb 2+ can differ only by carry cascade
fn assert_approx_buf(got: &[u64], expected: &[u64], msg: &str) {
    assert_eq!(got.len(), expected.len(), "{msg}: length mismatch");
    let mut bad: Vec<(usize, i128)> = Vec::new();
    if got.len() > 1 {
        let diff = limb_delta(got[1], expected[1]);
        let tolerance = got.len().max(expected.len()) as i128 + 2;
        if diff.abs() > tolerance {
            bad.push((1, diff));
        }
    }
    for i in 2..got.len() {
        let diff = limb_delta(got[i], expected[i]);
        if diff.abs() > 1 {
            bad.push((i, diff));
        }
    }
    if bad.is_empty() {
        return;
    }
    let mut report = format!("\n  APPROX MISMATCH: {msg}\n");
    report += &format!(
        "  {} limbs exceed ±1 tolerance (checking limb[2..{}]):\n",
        bad.len(),
        got.len()
    );
    for &(i, diff) in bad.iter().take(5) {
        report += &format!(
            "    limb[{i}]: got={:#018x}  expected={:#018x}  diff={diff}\n",
            got[i], expected[i]
        );
    }
    if bad.len() > 5 {
        report += &format!("    ... and {} more\n", bad.len() - 5);
    }
    panic!("{report}");
}

fn assert_approx_mid_result(
    got: &[u64],
    got_carry: (u64, u64),
    expected: &[u64],
    expected_carry: (u64, u64),
    msg: &str,
) {
    assert_eq!(
        got_carry, expected_carry,
        "{msg}: carry mismatch; got=({:#018x}, {:#018x}), expected=({:#018x}, {:#018x})",
        got_carry.0, got_carry.1, expected_carry.0, expected_carry.1
    );
    assert_approx_buf(got, expected, msg);
}

fn assert_eq_mid_result(
    got: &[u64],
    got_carry: (u64, u64),
    expected: &[u64],
    exp_carry: (u64, u64),
    msg: &str,
) {
    if let Some(report) = diff_report(got, got_carry.0, expected, exp_carry.0, msg) {
        panic!("{report}");
    }
    assert_eq!(
        got_carry.1, exp_carry.1,
        "{msg}: high carry mismatch; got={:#018x}, expected={:#018x}",
        got_carry.1, exp_carry.1
    );
}

// ─── Section 0: Exposed FFT/NTT Helper Paths ────────────────────────────────

// All `bigbits-fft` entries (product, square, middle product, cyclic square — both dynamic and
// static `no_std`), plus `ntt_sqr_mod_bnm1_dyn`, across dense, all-ones, structured, and
// worst-case operands, and under both serial (`FFT_ONE`) and pooled tunings.
#[test]
fn test_fft_entries_exact_dyn_and_static() {
    use crate::utils::utils::fold_mod_bnm1;
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xfa11);
    let pooled = FftTuning::preset(4)
        .with_par_fft_grain(64)
        .with_par_fft_from(Some(64))
        .with_par_pair_from(Some(32))
        .with_par_chunk_from(Some(64))
        .with_par_linear_from(Some(64));

    for l in [1usize, 4, 15, 32, 63, 128, 255, 512, 768] {
        let mut operands = vec![
            rand_nonzero_vec(l, (l * 17 + 1) as u64),
            vec![u64::MAX; l],
            super::structured_vec(l, &mut rng),
        ];
        for kind in 0..super::FFT_WORST_KINDS {
            operands.push(super::fft_worst_operand(kind, l, &mut rng));
        }
        for x in &operands {
            let mut want_sq = mul_ref(x, x);
            want_sq.resize(2 * l, 0);

            for (label, t) in [("serial", &FFT_ONE), ("pooled", &pooled)] {
                let mut out = vec![0u64; 2 * l - 1];
                let top = fft_sqr_entry_dyn_at(x, &mut out, t);
                out.push(top);
                assert_eq!(out, want_sq, "fft_sqr_entry_dyn l={l} ({label})");

                let mut out_s = vec![0u64; 2 * l - 1];
                let top_s = fft_sqr_entry_static_at::<2048>(x, &mut out_s, t);
                out_s.push(top_s);
                assert_eq!(out_s, want_sq, "fft_sqr_entry_static l={l} ({label})");
            }

            let y = rand_nonzero_vec(l, (l * 19 + 2) as u64);
            let mut want_mul = mul_ref(x, &y);
            want_mul.resize(2 * l, 0);
            for (label, t) in [("serial", &FFT_ONE), ("pooled", &pooled)] {
                let mut out = vec![0u64; 2 * l - 1];
                let top = fft_entry_dyn_at(x, &y, &mut out, t);
                out.push(top);
                assert_eq!(out, want_mul, "fft_entry_dyn l={l} ({label})");

                let mut out_s = vec![0u64; 2 * l - 1];
                let top_s = fft_entry_static_at::<2048>(x, &y, &mut out_s, t);
                out_s.push(top_s);
                assert_eq!(out_s, want_mul, "fft_entry_static l={l} ({label})");
            }

            let m = bnm1_size(l);
            let mut full = mul_ref(x, x);
            full.resize(2 * m, 0);
            let mut want_cyc = vec![0u64; m];
            fold_mod_bnm1(&full, &mut want_cyc);
            let mut got_cyc = vec![0xdead_beef; m];
            fft_sqr_mod_bnm1_dyn(x, &mut got_cyc);
            assert_eq!(got_cyc, want_cyc, "fft_sqr_mod_bnm1_dyn l={l} m={m}");
            let mut got_cyc_s = vec![0xdead_beef; m];
            fft_sqr_mod_bnm1_static::<2048>(x, &mut got_cyc_s);
            assert_eq!(got_cyc_s, want_cyc, "fft_sqr_mod_bnm1_static l={l} m={m}");
            if bnm1_ntt_can(m) {
                let mut got_ntt = vec![0xdead_beef; m];
                ntt_sqr_mod_bnm1_dyn(x, &mut got_ntt);
                assert_eq!(got_ntt, want_cyc, "ntt_sqr_mod_bnm1_dyn l={l} m={m}");
            }

            if l >= 6 {
                let sn = l / 2;
                let long = &x[..2 * sn - 1];
                let short = &x[l - sn..];
                let mut want_mid = vec![0u64; sn];
                let want_carry = mid_mul_buf(long, short, &mut want_mid);
                let mut got_mid = vec![0u64; sn];
                let carry = fft_mid_mul_dyn(long, short, &mut got_mid);
                assert!(
                    mid_values_agree(&got_mid, carry, &want_mid, want_carry),
                    "fft_mid_mul_dyn short={sn}"
                );
                let mut got_mid_s = vec![0u64; sn];
                let carry_s = fft_mid_mul_static::<2048>(long, short, &mut got_mid_s);
                assert!(
                    mid_values_agree(&got_mid_s, carry_s, &want_mid, want_carry),
                    "fft_mid_mul_static short={sn}"
                );
            }
        }
    }
}

// Toom-3 dynamic and static entries across small, medium, unbalanced, all-ones, and structured
// operands, at multiple explicit leaf cutoffs.
#[test]
fn test_toom3_entries_exact_dyn_and_static() {
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(0x7003);
    for leaf in [5usize, 12, 32] {
        for &(l, s) in &[
            (5, 5),
            (6, 5),
            (15, 15),
            (37, 25),
            (100, 100),
            (140, 80),
            (260, 200),
        ] {
            for kind in 0..3 {
                let (a, b) = match kind {
                    0 => (
                        rand_nonzero_vec(l, (l * 31 + s) as u64),
                        rand_nonzero_vec(s, (s * 29 + l) as u64),
                    ),
                    1 => (vec![u64::MAX; l], vec![u64::MAX; s]),
                    _ => (
                        super::structured_vec(l, &mut rng),
                        super::structured_vec(s, &mut rng),
                    ),
                };
                let want = mul_ref_parts(&a, &b);
                let mut out_d = vec![0u64; l + s - 1];
                let c_d = toom_3_entry_dyn_at(&a, &b, &mut out_d, leaf);
                assert_eq_result(
                    &out_d,
                    c_d,
                    &want.0,
                    want.1,
                    &format!("toom3 dyn {l}x{s} leaf={leaf}"),
                );

                let mut out_s = vec![0u64; l + s - 1];
                let c_s = toom_3_entry_static_at::<1024>(&a, &b, &mut out_s, leaf);
                assert_eq_result(
                    &out_s,
                    c_s,
                    &want.0,
                    want.1,
                    &format!("toom3 static {l}x{s} leaf={leaf}"),
                );

                let want_sq = sqr_ref_parts(&a);
                let mut sq_d = vec![0u64; 2 * l - 1];
                let cs_d = toom_3_sqr_entry_dyn_at(&a, &mut sq_d, leaf);
                assert_eq_result(
                    &sq_d,
                    cs_d,
                    &want_sq.0,
                    want_sq.1,
                    &format!("toom3 sqr dyn {l} leaf={leaf}"),
                );

                let mut sq_s = vec![0u64; 2 * l - 1];
                let cs_s = toom_3_sqr_entry_static_at::<1024>(&a, &mut sq_s, leaf);
                assert_eq_result(
                    &sq_s,
                    cs_s,
                    &want_sq.0,
                    want_sq.1,
                    &format!("toom3 sqr static {l} leaf={leaf}"),
                );
            }
        }
    }
}

// GPU NTT entries match CPU/schoolbook oracles (silently falling back to CPU when no adapter is
// present).
#[cfg(feature = "gpu")]
#[test]
fn test_ntt_gpu_entries_match_cpu() {
    use crate::utils::utils::fold_mod_bnm1;
    let gpu = NTT_ONE
        .with_device_from(Some(0))
        .with_device_group(64)
        .with_device_native64(1);
    for l in [16usize, 128, 512] {
        let a = rand_nonzero_vec(l, (l * 7 + 1) as u64);
        let b = rand_nonzero_vec(l, (l * 11 + 3) as u64);
        let want_mul = mul_ref_parts(&a, &b);
        let mut out = vec![0u64; 2 * l - 1];
        let c = ntt_entry_dyn_at(&a, &b, &mut out, &gpu);
        assert_eq_result(
            &out,
            c,
            &want_mul.0,
            want_mul.1,
            &format!("gpu ntt mul {l}"),
        );

        let want_sq = sqr_ref_parts(&a);
        let mut out = vec![0u64; 2 * l - 1];
        let c = ntt_sqr_entry_dyn_at(&a, &mut out, &gpu);
        assert_eq_result(&out, c, &want_sq.0, want_sq.1, &format!("gpu ntt sqr {l}"));

        let long = rand_nonzero_vec(2 * l - 1, (l * 13 + 5) as u64);
        let mut want_mid = vec![0u64; l];
        let want_mc = ntt_mid_mul_dyn_at(&long, &b, &mut want_mid, &NTT_ONE);
        let mut got_mid = vec![0u64; l];
        let got_mc = ntt_mid_mul_dyn_at(&long, &b, &mut got_mid, &gpu);
        assert!(
            mid_values_agree(&got_mid, got_mc, &want_mid, want_mc),
            "gpu ntt mid {l}"
        );

        let m = bigbits_ntt::Convolution::cyclic_len32(l).unwrap();
        let mut full = mul_ref(&a, &a);
        full.resize(2 * m, 0);
        let mut want_cyc = vec![0u64; m];
        fold_mod_bnm1(&full, &mut want_cyc);
        let mut got_cyc = vec![0u64; m];
        ntt_sqr_mod_bnm1_dyn_at(&a, &mut got_cyc, &gpu);
        assert_eq!(got_cyc, want_cyc, "gpu ntt cyclic l={l} m={m}");

        let z = Form::<2>::zero;
        let forms = [
            z().with::<0, 0>(Coef::ONE)
                .with::<0, 1>(Coef { sh: 17, neg: true }),
            z().with::<1, 1>(Coef::ONE),
        ];
        let lens = batch_out_lens(&[&a[..], &b], &forms);
        let mut cpu_outs = lens.map(|n| vec![0u64; n]);
        let [c0, c1] = &mut cpu_outs;
        let cpu_signs = ntt_batch_mul_dyn_at(
            [&a[..], &b],
            &forms,
            [c0, c1],
            BatchSplit::Solved,
            Some(&NTT_ONE),
        )
        .map(|(neg, _)| neg);
        let mut gpu_outs = lens.map(|n| vec![0u64; n]);
        let [g0, g1] = &mut gpu_outs;
        let gpu_signs = ntt_batch_mul_dyn_at(
            [&a[..], &b],
            &forms,
            [g0, g1],
            BatchSplit::Solved,
            Some(&gpu),
        )
        .map(|(neg, _)| neg);
        assert_eq!(
            (gpu_outs, gpu_signs),
            (cpu_outs, cpu_signs),
            "gpu ntt batch {l}"
        );
    }
}

#[test]
fn test_empty_input_public_paths() {
    let mut empty_out = [];
    assert_eq!(mul_dyn(&[], &[3], &mut empty_out), 0);
    assert_eq!(mul_static::<1>(&[], &[3], &mut empty_out), 0);
    assert_eq!(mul_vec(&[], &[3]), (Vec::new(), 0));
    assert_eq!(mul_arr::<1>(&[], &[3]), ([0], 0));
    assert_eq!(hi_mul_dyn(&[], &[3], &mut empty_out), 0);
    assert_eq!(hi_mul_dyn(&[], &[], &mut empty_out), 0);
    assert_eq!(hi_mul_static::<1>(&[], &[], &mut empty_out), 0);

    assert_eq!(sqr_dyn(&[], &mut empty_out), 0);
    assert_eq!(sqr_static::<1>(&[], &mut empty_out), 0);
    assert_eq!(sqr_vec(&[]), (Vec::new(), 0));
    assert_eq!(sqr_arr::<1>(&[]), ([0], 0));
    assert_eq!(hi_sqr_dyn(&[], &mut empty_out), 0);
    assert_eq!(hi_sqr_static::<1>(&[], &mut empty_out), 0);

    assert_eq!(powi_sz(&[], 3), (0, 0));
    powi_dyn_entry(&[], 3, &mut empty_out);
    powi_static_entry::<1>(&[], 3, &mut empty_out);

    let mut untouched = [123u64, 456];
    assert_eq!(hi_sqr_buf(&[], &mut untouched), 0);
    assert_eq!(untouched, [123, 456]);
}

#[test]
fn test_static_entry_signatures_match_dynamic_entries() {
    let _: fn(&[u64], &[u64], &mut [u64]) -> u64 = mul_dyn;
    let _: fn(&[u64], &[u64], &mut [u64]) -> u64 = mul_static::<8>;

    let _: fn(&[u64], &mut [u64]) -> u64 = sqr_dyn;
    let _: fn(&[u64], &mut [u64]) -> u64 = sqr_static::<8>;

    let _: fn(&[u64], usize, &mut [u64]) = powi_dyn_entry;
    let _: fn(&[u64], usize, &mut [u64]) = powi_static_entry::<8>;
}

// ─── Section 1: mul_prim ────────────────────────────────────────────────────

#[test]
fn test_base_rows_asm_carry_borrow_and_tails() {
    use crate::utils::{Base, Rows};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x726f_7773);
    for len in (0..68).chain([255, 256, 257, 258, 1023, 1024, 1025, 1026]) {
        for pattern in 0..24 {
            let source: Vec<u64> = (0..len)
                .map(|i| match pattern {
                    0..=2 => u64::MAX,
                    3 => 0,
                    4 => {
                        if i % 2 == 0 {
                            u64::MAX
                        } else {
                            0
                        }
                    }
                    _ => rng.gen(),
                })
                .collect();
            let initial: Vec<u64> = (0..len)
                .map(|_| match pattern {
                    0 | 3 => 0,
                    1 | 2 => u64::MAX,
                    _ => rng.gen(),
                })
                .collect();
            let s = match pattern {
                0 | 1 | 4 => u64::MAX,
                2 => 1,
                3 => 0,
                _ => rng.gen(),
            };
            for op in 0..3 {
                // An offset output with two extra limbs: rows must touch only source.len().
                let mut got = vec![0xa55a_a55a_a55a_a55a; len + 4];
                got[1..len + 1].copy_from_slice(&initial);
                let mut want = got.clone();
                let mut carry = 0;
                for (o, &x) in want[1..len + 1].iter_mut().zip(&source) {
                    let product = s as u128 * x as u128 + carry as u128;
                    if op == 2 {
                        let (r, b) = o.overflowing_sub(product as u64);
                        *o = r;
                        carry = (product >> 64) as u64 + b as u64;
                    } else {
                        let sum = product + if op == 0 { *o as u128 } else { 0 };
                        *o = sum as u64;
                        carry = (sum >> 64) as u64;
                    }
                }
                let top = unsafe {
                    match op {
                        0 => Base::add(s, &source, &mut got[1..len + 3]),
                        1 => Base::set(s, &source, &mut got[1..len + 3]),
                        _ => Base::sub(s, &source, &mut got[1..len + 3]),
                    }
                };
                assert_eq!(
                    (got, top),
                    (want, carry),
                    "len={len} pattern={pattern} op={op} s={s:#x}"
                );
            }
        }
    }
}

// Rows::diag (a square's last pass: out = 2 out + bit + Σ x[k]² B^(2k)) for Base and, where the
// CPU has it, Adx, against plain u128 arithmetic. out is either the off-diagonal half a square
// makes of x or an arbitrary value, where the total stays under B^(2n); each x and out pattern
// carries through every limb (all ones, top bits set) or not at all (zeros), with bit 0 and 1,
// at every remainder of the four-limb passes. Guard limbs past out must be left alone.
#[test]
fn test_rows_diag_carries_tails_and_guards() {
    use crate::utils::{Base, Rows};
    use rand::{rngs::StdRng, Rng, SeedableRng};
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "bmi2,adx")]
    unsafe fn adx_diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        unsafe { <crate::utils::Adx as Rows>::diag(x, out, bit) }
    }
    let mut rng = StdRng::seed_from_u64(0x6469_6167);
    let mut checked = 0;
    for n in (1..=41).chain([63, 64, 65, 66, 67, 68, 129]) {
        let m = 2 * n - 1;
        for xp in 0..6 {
            let x: Vec<u64> = (0..n)
                .map(|i| match xp {
                    0 => u64::MAX,
                    1 => 0,
                    2 => 1 << (i % 64),
                    3 => [u64::MAX, 0][i % 2],
                    4 => 1 << 63,
                    _ => rng.gen(),
                })
                .collect();
            // The off-diagonal half: Σ_{i<j} x_i x_j B^(i+j), which fits 2n - 1 limbs.
            let mut half = vec![0u64; m + 1];
            for i in 0..n {
                let mut carry = 0u128;
                for j in i + 1..n {
                    let t = half[i + j] as u128 + x[i] as u128 * x[j] as u128 + carry;
                    half[i + j] = t as u64;
                    carry = t >> 64;
                }
                let mut k = i + n;
                while carry != 0 {
                    let t = half[k] as u128 + carry;
                    half[k] = t as u64;
                    carry = t >> 64;
                    k += 1;
                }
            }
            assert_eq!(half[m], 0);
            for op in 0..5 {
                let initial: Vec<u64> = (0..m)
                    .map(|i| match op {
                        0 => half[i],
                        1 => u64::MAX,
                        2 => 1 << 63,
                        3 => [u64::MAX, 1 << 63, 0][i % 3],
                        _ => rng.gen(),
                    })
                    .collect();
                for bit in 0..2 {
                    // 2 out + bit + Σ x² in 2n + 1 limbs.
                    let mut r = vec![0u64; m + 2];
                    let mut b = bit;
                    for j in 0..m {
                        r[j] = initial[j] << 1 | b;
                        b = initial[j] >> 63;
                    }
                    r[m] = b;
                    for (k, &v) in x.iter().enumerate() {
                        let sq = v as u128 * v as u128;
                        let mut carry = 0u128;
                        for (j, part) in [sq as u64, (sq >> 64) as u64].into_iter().enumerate() {
                            let t = r[2 * k + j] as u128 + part as u128 + carry;
                            r[2 * k + j] = t as u64;
                            carry = t >> 64;
                        }
                        let mut j = 2 * k + 2;
                        while carry != 0 {
                            let t = r[j] as u128 + carry;
                            r[j] = t as u64;
                            carry = t >> 64;
                            j += 1;
                        }
                    }
                    if r[m + 1] != 0 {
                        // Past B^(2n): out of diag's contract (no square's pass gets there).
                        assert_ne!(op, 0);
                        continue;
                    }
                    let want: Vec<u64> = [0xa55a_a55a_a55a_a55a]
                        .into_iter()
                        .chain(r[..m].iter().copied())
                        .chain([0xa55a_a55a_a55a_a55a; 2])
                        .collect();
                    let mut kinds: Vec<(&str, u64, Vec<u64>)> = Vec::new();
                    let mut got = want.clone();
                    got[1..m + 1].copy_from_slice(&initial);
                    let top = unsafe { Base::diag(&x, &mut got[1..m + 1], bit) };
                    kinds.push(("Base", top, got));
                    #[cfg(target_arch = "x86_64")]
                    if crate::utils::adx_available() {
                        let mut got = want.clone();
                        got[1..m + 1].copy_from_slice(&initial);
                        let top = unsafe { adx_diag(&x, &mut got[1..m + 1], bit) };
                        kinds.push(("Adx", top, got));
                    }
                    for (kind, top, got) in kinds {
                        assert_eq!(
                            (&got, top),
                            (&want, r[m]),
                            "{kind} n={n} x pattern={xp} out pattern={op} bit={bit}"
                        );
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 2000, "{checked} cases checked");
}

#[test]
fn test_mul_prim_by_zero() {
    let mut v = vec![42u64, 7];
    let c = mul_prim(&mut v, 0);
    assert_eq!(v, vec![0, 0]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_prim_empty() {
    let mut v = [];
    assert_eq!(mul_prim(&mut v, 123), 0);
}

#[test]
fn test_mul_prim_by_one() {
    let mut v = vec![u64::MAX, 1];
    let c = mul_prim(&mut v, 1);
    assert_eq!(v, vec![u64::MAX, 1]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_prim_overflow_carry() {
    let mut v = vec![u64::MAX];
    let c = mul_prim(&mut v, 2);
    assert_eq!(v, vec![u64::MAX - 1]);
    assert_eq!(c, 1);
}

#[test]
fn test_mul_prim_two_limbs() {
    let mut v = vec![1u64, 1];
    let c = mul_prim(&mut v, 2);
    assert_eq!(v, vec![2, 2]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_prim_max_times_max() {
    let mut v = vec![u64::MAX];
    let c = mul_prim(&mut v, u64::MAX);
    assert_eq!(v, vec![1]);
    assert_eq!(c, u64::MAX - 1);
}

#[test]
fn test_mul_prim_multi_limb_carry() {
    let mut v = vec![u64::MAX, u64::MAX];
    let c = mul_prim(&mut v, 2);
    assert_eq!(v, vec![u64::MAX - 1, u64::MAX]);
    assert_eq!(c, 1);
}

#[test]
fn test_mul_prim_correctness_single_limb() {
    for &(a, p) in &[(1u64, 5u64), (7, 11), (u64::MAX, 3), (0xDEAD_BEEF, 0xCAFE)] {
        let expected = (a as u128) * (p as u128);
        let mut v = vec![a];
        let c = mul_prim(&mut v, p);
        let got = v[0] as u128 | ((c as u128) << 64);
        assert_eq!(got, expected, "mul_prim({a:#x}, {p:#x}) mismatch");
    }
}

// Every tail and unroll shape of both asm loops, on each side of
// base.prim_adx, against a u128 loop. Limbs and multipliers lean toward
// u64::MAX so every carry chain runs at its limit.
#[test]
fn test_mul_add_prim_asm_loops() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x6d75_6c70);
    let limb = |rng: &mut StdRng| match rng.gen_range(0..4) {
        0 => u64::MAX,
        1 => 0,
        _ => rng.gen(),
    };
    for len in (0..k::base::prim_adx() + 40).chain([100, 255, 256, 257, 1000]) {
        for case in 0..200 {
            let v: Vec<u64> = (0..len)
                .map(|i| match case {
                    0..=2 => u64::MAX,
                    3 => {
                        if i % 2 == 0 {
                            u64::MAX
                        } else {
                            0
                        }
                    }
                    _ => limb(&mut rng),
                })
                .collect();
            let (s, add) = match case {
                0 | 3 => (u64::MAX, u64::MAX),
                1 => (0, u64::MAX),
                2 => (1, u64::MAX),
                _ => (limb(&mut rng), limb(&mut rng)),
            };
            let mut want = v.clone();
            let mut c = add;
            for e in &mut want {
                let t = *e as u128 * s as u128 + c as u128;
                *e = t as u64;
                c = (t >> 64) as u64;
            }
            let mut got = vec![0xa55a_a55a_a55a_a55a; len + 2];
            got[1..len + 1].copy_from_slice(&v);
            let top = mul_add_prim(&mut got[1..len + 1], s, add);
            assert_eq!(
                (&got[1..len + 1], top),
                (want.as_slice(), c),
                "len {len}, s {s:#x}, add {add:#x}"
            );
            assert_eq!(got[0], 0xa55a_a55a_a55a_a55a);
            assert_eq!(got[len + 1], got[0]);
        }
    }
}

// ─── Section 2: mul_prim2 ───────────────────────────────────────────────────

// mul_prim2's asm loop (its four-limb blocks and every len % 4 tail) against a
// u128 loop. Limbs and multiplier halves lean toward u64::MAX and 0, which drive
// both carry chains and the folds into the high limbs (p1 = 0 takes mul_prim's
// path).
#[test]
fn test_mul_prim2_asm_loops() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x6d75_6c32);
    let limb = |rng: &mut StdRng| match rng.gen_range(0..4) {
        0 => u64::MAX,
        1 => 0,
        _ => rng.gen(),
    };
    let lens = (0..64).chain([100, 255, 256, 257, 258, 1000, 1025]);
    for len in lens {
        for case in 0..100 {
            let v: Vec<u64> = (0..len)
                .map(|i| match case {
                    0..=2 => u64::MAX,
                    3 => {
                        if i % 2 == 0 {
                            u64::MAX
                        } else {
                            0
                        }
                    }
                    _ => limb(&mut rng),
                })
                .collect();
            let (p0, p1) = match case {
                0 | 3 => (u64::MAX, u64::MAX),
                1 => (0, u64::MAX),
                2 => (u64::MAX, 0),
                _ => (limb(&mut rng), limb(&mut rng)),
            };
            let mut want = v.clone();
            let (mut c0, mut c1) = (0u64, 0u64);
            for e in &mut want {
                // c1:c0 + e * p0 + (e * p1) B, keeping the low limb.
                let lo = *e as u128 * p0 as u128 + c0 as u128;
                let hi = *e as u128 * p1 as u128 + c1 as u128 + (lo >> 64);
                *e = lo as u64;
                (c0, c1) = (hi as u64, (hi >> 64) as u64);
            }
            let mut got = vec![0xa55a_a55a_a55a_a55a; len + 2];
            got[1..len + 1].copy_from_slice(&v);
            let top = mul_prim2(&mut got[1..len + 1], (p1 as u128) << 64 | p0 as u128);
            let want_top = (c1 as u128) << 64 | c0 as u128;
            assert_eq!(
                (&got[1..len + 1], top),
                (want.as_slice(), want_top),
                "len {len}, p {p1:#x}:{p0:#x}"
            );
            assert_eq!(got[0], 0xa55a_a55a_a55a_a55a);
            assert_eq!(got[len + 1], got[0]);
        }
    }
}

#[test]
fn test_mul_prim2_by_one() {
    let mut v = vec![5u64];
    let c = mul_prim2(&mut v, 1);
    assert_eq!(v, vec![5]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_prim2_empty() {
    let mut v = [];
    assert_eq!(mul_prim2(&mut v, 123), 0);
}

#[test]
fn test_mul_prim2_by_small() {
    let mut v = vec![3u64];
    let c = mul_prim2(&mut v, 5);
    assert_eq!(v, vec![15]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_prim2_overflow_into_high64() {
    let mut v = vec![1u64];
    let c = mul_prim2(&mut v, 1u128 << 64);
    assert_eq!(v, vec![0]);
    assert_eq!(c, 1);
}

#[test]
fn test_mul_prim2_two_limbs() {
    let mut v = vec![1u64, 0];
    let c = mul_prim2(&mut v, 5);
    assert_eq!(v, vec![5, 0]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_prim2_by_zero() {
    let mut v = vec![u64::MAX, u64::MAX];
    let c = mul_prim2(&mut v, 0);
    assert_eq!(v, vec![0, 0]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_prim2_max_times_max() {
    let mut v = vec![u64::MAX];
    let c = mul_prim2(&mut v, u128::MAX);
    // u64::MAX * u128::MAX = u64::MAX * (2^128 - 1)
    let expected = (u64::MAX as u128).wrapping_mul(u128::MAX);
    let got_lo = v[0] as u128;
    // carry is top 128 bits, but mul_prim2 returns u128
    let got = got_lo | ((c as u128) << 64);
    assert_eq!(got, expected, "mul_prim2 max*max mismatch");
}

#[test]
fn test_mul_prim2_multi_limb_carry() {
    let mut v = vec![u64::MAX, u64::MAX];
    let large = ((u64::MAX as u128) << 32) | 0xFFFF_FFFF;
    let c = mul_prim2(&mut v, large);
    // Verify via reference: treat v as 2-limb number, multiply by large
    let a_val = u64::MAX as u128 | ((u64::MAX as u128) << 64);
    let _expected_full = a_val.wrapping_mul(large);
    // Just check the result is non-zero and carry is produced
    assert!(c > 0, "expected carry for large mul_prim2");
}

#[test]
fn test_mul_prim2_correctness_random() {
    for seed in 0u64..20 {
        let v_orig = rand_nonzero_vec(2, seed);
        let prim_val = rand_nonzero_vec(2, seed + 1000);
        let prim = prim_val[0] as u128 | ((prim_val[1] as u128) << 64);

        let mut v = v_orig.clone();
        let c = mul_prim2(&mut v, prim);

        // Reference: full multiplication via mul_ref
        let ref_result = mul_ref(&v_orig, &prim_val);
        let mut got = v.to_vec();
        let c_lo = c as u64;
        let c_hi = (c >> 64) as u64;
        if c_lo > 0 || c_hi > 0 {
            got.push(c_lo);
            if c_hi > 0 {
                got.push(c_hi);
            }
        }
        assert_eq_buf(&got, &ref_result, &format!("mul_prim2 random seed={seed}"));
    }
}

// ─── Section 3: mul_buf ─────────────────────────────────────────────────────

#[test]
fn test_mul_buf_empty_a() {
    let mut out = vec![0u64];
    let c = mul_buf(&[], &[3], &mut out);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_buf_basic() {
    let mut out = vec![0u64];
    let c = mul_buf(&[5], &[4], &mut out);
    assert_eq!(out, vec![20]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_buf_overflow() {
    let mut out = vec![0u64];
    let c = mul_buf(&[u64::MAX], &[u64::MAX], &mut out);
    assert_eq!(out, vec![1]);
    assert_eq!(c, u64::MAX - 1);
}

#[test]
fn test_mul_buf_multi_limb() {
    let mut out = vec![0u64; 3];
    let c = mul_buf(&[1, 1], &[1, 1], &mut out);
    assert_eq!(out, vec![1, 2, 1]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_buf_empty_b() {
    let mut out = vec![0u64];
    let c = mul_buf(&[3], &[], &mut out);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_buf_zero_values() {
    let mut out = vec![0u64; 3];
    let c = mul_buf(&[0, 0], &[0, 0], &mut out);
    assert_eq!(out, vec![0, 0, 0]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_buf_leading_zeros() {
    // [5, 0] * [3, 0] should produce [15, 0, 0] with carry 0
    let mut out = vec![0u64; 3];
    let c = mul_buf(&[5, 0], &[3, 0], &mut out);
    assert_eq!(out, vec![15, 0, 0]);
    assert_eq!(c, 0);
}

#[test]
fn test_mul_buf_commutativity() {
    for seed in 0u64..20 {
        let a_len = (seed % 5 + 1) as usize;
        let b_len = (seed % 4 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 500);

        let mut out_ab = vec![0u64; a_len + b_len - 1];
        let c_ab = mul_buf(&a, &b, &mut out_ab);

        let mut out_ba = vec![0u64; a_len + b_len - 1];
        let c_ba = mul_buf(&b, &a, &mut out_ba);

        assert_eq_result(
            &out_ab,
            c_ab,
            &out_ba,
            c_ba,
            &format!("mul_buf commutativity seed={seed}"),
        );
    }
}

#[test]
fn test_mul_buf_random_sweep() {
    for seed in 0u64..60 {
        let a_len = (seed % 8 + 1) as usize;
        let b_len = (seed / 8 % 8 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 2000);

        let mut out = vec![0u64; a_len + b_len - 1];
        let c = mul_buf(&a, &b, &mut out);

        // For sizes that fit in u128, cross-check
        if a_len <= 1 && b_len <= 1 {
            let expected = (a[0] as u128) * (b[0] as u128);
            let got_val = to_u128(&norm(out.clone(), c));
            assert_eq!(got_val, expected, "mul_buf u128 check failed seed={seed}");
        }

        // Always check against reference
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("mul_buf random seed={seed}"),
        );
    }
}

// ─── Section 4: Algorithm Entry Points (direct, no dispatch) ────────────────

// --- 4a: Karatsuba multiplication (karatsuba_entry_dyn) ---

#[test]
fn test_karatsuba_entry_small() {
    // Test karatsuba_entry_dyn directly at small balanced sizes
    for seed in 0u64..10 {
        let n = KARA_CUTOFF + 1 + (seed as usize % 20);
        let a = rand_nonzero_vec(n, seed);
        let b = rand_nonzero_vec(n, seed + 100);
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_entry_dyn(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba_entry balanced n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_karatsuba_entry_unbalanced() {
    // Test karatsuba_entry_dyn with unbalanced inputs (chunking path)
    for seed in 0u64..10 {
        let l = 60 + (seed as usize % 40);
        let s = KARA_CUTOFF + 1 + (seed as usize % 10);
        let long = rand_nonzero_vec(l, seed);
        let short = rand_nonzero_vec(s, seed + 200);
        let mut out = vec![0u64; l + s - 1];
        let c = karatsuba_entry_dyn(&long, &short, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba_entry unbal l={l} s={s} seed={seed}"),
        );
    }
}

#[test]
fn test_karatsuba_split_boundary_shapes() {
    // karatsuba_core takes a Karatsuba level only where the level's cross term fits out[half..]
    // of an exactly sized output: from s = half + 2, for half = l / 2. At s = half + 1 the long
    // side is cut at s, and up to half at half (karatsuba_split). Every s around that boundary on
    // both parities of l, as the product itself and as what the halving of a longer one lands
    // on, into an exact output and into wider ones (which hold the limb the exact one returns).
    // All-ones operands carry both sums and take the middle term to its most; structured ones
    // leave sub-products with zero top limbs. This buffer arithmetic has panicked and has been
    // silently wrong before (docs/fixed_bugs.md), on shapes random sweeps do not single out.
    // Short lengths from the live boundary (the first s that is Karatsuba at l = 4s), whatever a
    // preset makes it.
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(90_000);
    let s0 = flat_branch().1 + 1;
    let mut trials = 0usize;
    for base in [
        2 * s0,
        2 * s0 + 1,
        2 * s0 + 6,
        2 * s0 + 7,
        2 * s0 + 40,
        2 * s0 + 41,
    ] {
        for s in base / 2 - 2..=base / 2 + 3 {
            for (doublings, odd) in [(0usize, 0usize), (1, 0), (1, 1), (2, 3), (3, 0), (3, 5)] {
                let l = (base << doublings) + odd;
                if is_school(l, s) {
                    continue;
                }
                let ones = (vec![u64::MAX; l], vec![u64::MAX; s]);
                let structured = (0..3).map(|_| {
                    (
                        super::structured_vec(l, &mut rng),
                        super::structured_vec(s, &mut rng),
                    )
                });
                for (long, short) in std::iter::once(ones).chain(structured) {
                    let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
                    for extra in [0usize, 1, 3] {
                        trials += 1;
                        let mut out = vec![0xdead_beef_u64; l + s - 1 + extra];
                        let c = karatsuba_entry_dyn(&long, &short, &mut out);
                        let mut want = exp_buf.clone();
                        let mut want_carry = exp_carry;
                        if extra > 0 {
                            want.push(exp_carry);
                            want.resize(l + s - 1 + extra, 0);
                            want_carry = 0;
                        }
                        assert_eq_result(
                            &out,
                            c,
                            &want,
                            want_carry,
                            &format!("karatsuba boundary l={l} s={s} extra={extra}"),
                        );
                    }
                }
            }
        }
    }
    assert!(
        trials > 500,
        "sweep should exercise many shapes, got {trials}"
    );
}

#[test]
fn test_karatsuba_entry_unbalanced_random_sweep() {
    // Broad, non-engineered sweep over unbalanced (l, s) shapes and seeds, as
    // a differential fuzz check against the reference multiply.
    let mut seed = 500_000u64;
    for l in (KARA_CUTOFF..300).step_by(7) {
        for s in (2..l).step_by(11) {
            seed += 1;
            let long = rand_nonzero_vec(l, seed);
            let short = rand_nonzero_vec(s, seed + 1_000_000);
            let mut out = vec![0u64; l + s - 1];
            let c = karatsuba_entry_dyn(&long, &short, &mut out);
            let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("karatsuba random unbalanced l={l} s={s} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_karatsuba_entry_sweep() {
    // Sweep across a range of sizes
    for seed in 0u64..30 {
        let n = KARA_CUTOFF + 1 + (seed as usize % (3 * KARA_CUTOFF));
        let a = rand_nonzero_vec(n, seed);
        let b = rand_nonzero_vec(n, seed + 300);
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_entry_dyn(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba_entry sweep n={n} seed={seed}"),
        );
    }
}

// --- 4b: FFT multiplication (fft_entry) ---

#[test]
fn test_fft_entry_small() {
    // Test fft_entry directly at small sizes
    for seed in 0u64..5 {
        let n = 30 + (seed as usize * 20);
        let a = rand_nonzero_vec(n, seed);
        let b = rand_nonzero_vec(n, seed + 400);
        let mut out = vec![0u64; 2 * n - 1];
        let c = fft_entry(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("fft_entry small n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_fft_entry_medium() {
    for seed in 0u64..3 {
        let n = 200 + (seed as usize * 300);
        let a = rand_nonzero_vec(n, seed);
        let b = rand_nonzero_vec(n, seed + 500);
        let mut out = vec![0u64; 2 * n - 1];
        let c = fft_entry(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("fft_entry medium n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_fft_entry_unbalanced() {
    for seed in 0u64..3 {
        let l = 500 + (seed as usize * 200);
        let s = 50 + (seed as usize * 30);
        let long = rand_nonzero_vec(l, seed);
        let short = rand_nonzero_vec(s, seed + 600);
        let mut out = vec![0u64; l + s - 1];
        let c = fft_entry(&long, &short, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("fft_entry unbal l={l} s={s} seed={seed}"),
        );
    }
}

#[test]
fn test_fft_entry_zero_and_trailing_zero_operands() {
    let a = rand_nonzero_vec(300, 9600);
    let zero = vec![0u64; 256];
    let mut out = vec![u64::MAX; a.len() + zero.len() - 1];
    let c = fft_entry(&a, &zero, &mut out);
    assert_eq!(c, 0);
    assert!(out.iter().all(|&limb| limb == 0));

    let mut long = rand_nonzero_vec(300, 9601);
    let mut short = rand_nonzero_vec(260, 9602);
    long.resize(320, 0);
    short.resize(280, 0);

    let mut out = vec![u64::MAX; long.len() + short.len() - 1];
    let c = fft_entry(&long, &short, &mut out);
    let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
    assert_eq_result(
        &out,
        c,
        &exp_buf,
        exp_carry,
        "fft_entry trailing zero operands",
    );
}

#[test]
fn test_mul_dyn_fft_zero_operand() {
    let zero = vec![0u64; 256];
    let nonzero = rand_nonzero_vec(256, 9603);
    let mut out = vec![u64::MAX; zero.len() + nonzero.len() - 1];

    let c = mul_dyn(&zero, &nonzero, &mut out);

    assert_eq!(c, 0);
    assert!(out.iter().all(|&limb| limb == 0));
}

// --- 4c: NTT multiplication (ntt_entry_dyn) ---

#[test]
fn test_ntt_entry_small() {
    // Test NTT at small sizes — avoids the huge memory allocations
    for seed in 0u64..5 {
        let n = 10 + (seed as usize * 5);
        let a = rand_nonzero_vec(n, seed);
        let b = rand_nonzero_vec(n, seed + 700);
        let mut out = vec![0u64; 2 * n - 1];
        let c = ntt_entry_dyn(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("ntt_entry small n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_ntt_single_limb_and_oversized_outputs() {
    let a = [u64::MAX];

    let mut exact = [0u64; 1];
    let carry = ntt_entry_dyn(&a, &a, &mut exact);
    assert_eq!(exact, [1]);
    assert_eq!(carry, u64::MAX - 1);

    let mut oversized = [9u64; 4];
    let carry = ntt_entry_dyn(&a, &a, &mut oversized);
    assert_eq!(oversized, [1, u64::MAX - 1, 0, 0]);
    assert_eq!(carry, 0);

    let mut static_out = [9u64; 4];
    let carry = ntt_entry_static::<4>(&a, &a, &mut static_out);
    assert_eq!(static_out, oversized);
    assert_eq!(carry, 0);

    let mut sqr_exact = [0u64; 1];
    let carry = ntt_sqr_entry_dyn(&a, &mut sqr_exact);
    assert_eq!(sqr_exact, [1]);
    assert_eq!(carry, u64::MAX - 1);

    let mut sqr_oversized = [9u64; 4];
    let carry = ntt_sqr_entry_dyn(&a, &mut sqr_oversized);
    assert_eq!(sqr_oversized, [1, u64::MAX - 1, 0, 0]);
    assert_eq!(carry, 0);

    let mut sqr_static = [9u64; 4];
    let carry = ntt_sqr_entry_static::<4>(&a, &mut sqr_static);
    assert_eq!(sqr_static, sqr_oversized);
    assert_eq!(carry, 0);
}

#[test]
fn test_ntt_entry_medium() {
    // Test NTT at moderate sizes
    for seed in 0u64..3 {
        let n = 50 + (seed as usize * 25);
        let a = rand_nonzero_vec(n, seed);
        let b = rand_nonzero_vec(n, seed + 800);
        let mut out = vec![0u64; 2 * n - 1];
        let c = ntt_entry_dyn(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("ntt_entry medium n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_ntt_entry_unbalanced() {
    for seed in 0u64..3 {
        let l = 80 + (seed as usize * 20);
        let s = 20 + (seed as usize * 10);
        let long = rand_nonzero_vec(l, seed);
        let short = rand_nonzero_vec(s, seed + 900);
        let mut out = vec![0u64; l + s - 1];
        let c = ntt_entry_dyn(&long, &short, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("ntt_entry unbal l={l} s={s} seed={seed}"),
        );
    }
}

// ─── Section 5: mul_dyn / mul_vec Dispatch Sanity ───────────────────────────
// Tests dispatch at reasonable sizes spanning school → karatsuba boundaries.
// Does NOT test at FFT/NTT cutoff sizes — those are tested directly above.

#[test]
fn test_mul_dyn_prim_dispatch() {
    for long_sz in [1, 5, 20, 50] {
        for seed in 0u64..5 {
            let long = rand_nonzero_vec(long_sz, seed);
            let short = rand_nonzero_vec(1, seed + 1000);

            let mut out = vec![0u64; long_sz];
            let c = mul_dyn(&long, &short, &mut out);
            let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("prim dispatch l={long_sz} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_mul_dyn_prim2_dispatch() {
    for long_sz in [2, 5, 20, 50] {
        for seed in 0u64..5 {
            let long = rand_nonzero_vec(long_sz, seed);
            let short = rand_nonzero_vec(2, seed + 1100);

            let mut out = vec![0u64; long_sz + 1];
            let c = mul_dyn(&long, &short, &mut out);
            let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("prim2 dispatch l={long_sz} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_mul_dyn_school_boundary() {
    let (l, s) = flat_branch();
    assert!(is_school(l, s), "expected school at flat branch");
    for seed in 0u64..5 {
        let long = rand_nonzero_vec(l, seed);
        let short = rand_nonzero_vec(s, seed + 1200);
        let mut out = vec![0u64; l + s - 1];
        let c = mul_dyn(&long, &short, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("school dispatch seed={seed}"),
        );
    }
}

#[test]
fn test_mul_dyn_karatsuba_boundary() {
    let (l, _s_school, s_kara) = curved_boundary();
    assert!(
        !is_school(l, s_kara),
        "expected karatsuba at curved boundary+1"
    );
    for seed in 0u64..5 {
        let long = rand_nonzero_vec(l, seed);
        let short = rand_nonzero_vec(s_kara, seed + 1300);
        let mut out = vec![0u64; l + s_kara - 1];
        let c = mul_dyn(&long, &short, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba dispatch seed={seed}"),
        );
    }
}

#[test]
fn test_mul_dyn_fft_dispatch() {
    // The first square size past Karatsuba at the live ratios, whatever a preset makes them.
    let n = (64usize..20_000)
        .find(|&n| matches!(dyn_dispatch(n, n), MulDynDispatch::FFT))
        .expect("some square size dispatches to the FFT");
    let a = rand_nonzero_vec(n, 1400);
    let b = rand_nonzero_vec(n, 1500);
    let mut out = vec![0u64; 2 * n - 1];
    let c = mul_dyn(&a, &b, &mut out);
    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "mul_dyn FFT dispatch");
}

#[test]
fn test_mul_dyn_oversized_output_absorbs_carry() {
    let cases = [
        (vec![u64::MAX; 4], vec![u64::MAX]),
        (rand_nonzero_vec(9, 9550), rand_nonzero_vec(7, 9551)),
        (rand_nonzero_vec(90, 9552), rand_nonzero_vec(45, 9553)),
        (rand_nonzero_vec(300, 9554), rand_nonzero_vec(300, 9555)),
    ];

    for (idx, (a, b)) in cases.into_iter().enumerate() {
        let raw_len = a.len() + b.len() - 1;
        let out_len = raw_len + 3;
        let mut out = vec![u64::MAX; out_len];
        let carry = mul_dyn(&a, &b, &mut out);
        let expected = mul_ref_oversized(&a, &b, out_len);

        assert_eq_result(
            &out,
            carry,
            &expected,
            0,
            &format!("mul_dyn oversized output case={idx}"),
        );
    }
}

#[test]
fn test_mul_static_oversized_output_absorbs_carry() {
    let a = rand_nonzero_vec(50, 9560);
    let b = rand_nonzero_vec(50, 9561);
    let raw_len = a.len() + b.len() - 1;
    let out_len = raw_len + 2;
    let mut out = vec![u64::MAX; out_len];

    let carry = mul_static::<128>(&a, &b, &mut out);
    let expected = mul_ref_oversized(&a, &b, out_len);

    assert_eq_result(&out, carry, &expected, 0, "mul_static oversized output");
}

#[test]
fn test_mul_vec_random_sweep_small() {
    // Sizes that stay in school/karatsuba range
    for seed in 0u64..60 {
        let a_len = (seed % 30 + 1) as usize;
        let b_len = (seed / 2 % 15 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 1500);
        let (got_buf, got_carry) = mul_vec(&a, &b);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &got_buf,
            got_carry,
            &exp_buf,
            exp_carry,
            &format!("mul_vec small a={a_len} b={b_len} seed={seed}"),
        );
    }
}

#[test]
fn test_mul_vec_random_sweep_medium() {
    // Sizes spanning karatsuba range (up to ~200 limbs)
    for seed in 0u64..20 {
        let n = 30 + (seed as usize % 170);
        let a = rand_nonzero_vec(n, seed);
        let b = rand_nonzero_vec(n, seed + 1600);
        let (got_buf, got_carry) = mul_vec(&a, &b);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &got_buf,
            got_carry,
            &exp_buf,
            exp_carry,
            &format!("mul_vec medium n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_mul_commutativity() {
    for seed in 0u64..40 {
        let a_len = (seed % 20 + 1) as usize;
        let b_len = (seed / 3 % 15 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 1700);
        let (ab_buf, ab_carry) = mul_vec(&a, &b);
        let (ba_buf, ba_carry) = mul_vec(&b, &a);
        assert_eq_result(
            &ab_buf,
            ab_carry,
            &ba_buf,
            ba_carry,
            &format!("commutativity a={a_len} b={b_len} seed={seed}"),
        );
    }
}

#[test]
fn test_mul_identity() {
    for seed in 0u64..20 {
        let n = (seed % 50 + 1) as usize;
        let a = rand_nonzero_vec(n, seed);
        let (got_buf, got_carry) = mul_vec(&a, &[1]);
        assert_eq_result(
            &got_buf,
            got_carry,
            &a,
            0,
            &format!("identity n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_mul_zero_input() {
    for seed in 0u64..10 {
        let n = (seed % 20 + 1) as usize;
        let a = rand_nonzero_vec(n, seed);
        let (v, c) = mul_vec(&a, &[0]);
        assert!(
            c == 0 && v.iter().all(|&x| x == 0),
            "mul by zero should be zero, seed={seed}"
        );
    }
}

// ─── Section 6: mul_static / mul_arr ────────────────────────────────────────

#[test]
fn test_mul_static_basic() {
    let a = &[5u64, 1];
    let b = &[3u64, 2];
    let out_sz = a.len() + b.len() - 1;
    let mut out = [0u64; 4];
    let c = mul_static::<4>(a, b, &mut out);
    let (exp_buf, exp_carry) = mul_ref_parts(a, b);
    assert_eq_result(&out[..out_sz], c, &exp_buf, exp_carry, "mul_static basic");
}

#[test]
#[should_panic(expected = "out is not large enough for multiplication")]
fn test_mul_static_rejects_short_output() {
    let mut out = [0u64; 2];
    mul_static::<2>(&[1, 1, 1], &[1, 1], &mut out);
}

#[test]
fn test_mul_arr_basic() {
    let a = &[5u64, 1];
    let b = &[3u64, 2];
    let out_sz = a.len() + b.len() - 1;
    let (arr, c) = mul_arr::<3>(a, b);
    let (exp_buf, exp_carry) = mul_ref_parts(a, b);
    assert_eq_result(&arr[..out_sz], c, &exp_buf, exp_carry, "mul_arr basic");
}

#[test]
#[should_panic(expected = "out is not large enough for multiplication")]
fn test_mul_arr_rejects_insufficient_capacity() {
    mul_arr::<2>(&[1, 1, 1], &[1, 1]);
}

#[test]
fn test_mul_static_matches_dyn() {
    for seed in 0u64..15 {
        let a_len = (seed % 5 + 1) as usize;
        let b_len = (seed / 5 % 3 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 3000);

        let out_sz = a_len + b_len - 1;
        if out_sz > 64 {
            continue;
        }

        let mut out_dyn = vec![0u64; out_sz];
        let c_dyn = mul_dyn(&a, &b, &mut out_dyn);

        let mut out_st = vec![0u64; out_sz];
        let c_st = mul_static::<64>(&a, &b, &mut out_st);

        assert_eq_result(
            &out_dyn,
            c_dyn,
            &out_st,
            c_st,
            &format!("static vs dyn seed={seed}"),
        );
    }
}

#[test]
fn test_mul_arr_random_sweep() {
    for seed in 0u64..15 {
        let a_len = (seed % 4 + 1) as usize;
        let b_len = (seed / 4 % 3 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 3100);

        let out_sz = a_len + b_len - 1;
        if out_sz > 16 {
            continue;
        }

        let (arr, c) = mul_arr::<16>(&a, &b);
        // mul_arr may absorb carry into extra array positions, so compare
        // full normalized results
        let got = norm(arr.to_vec(), c);
        let expected = mul_ref(&a, &b);
        assert_eq_buf(&got, &expected, &format!("mul_arr sweep seed={seed}"));
    }
}

// ─── Section 7: Squaring Algorithm Entry Points (direct, no dispatch) ───────

// --- 7a: sqr_buf (schoolbook squaring) ---

#[test]
fn test_sqr_buf_single_limb() {
    for &val in &[1u64, 2, u64::MAX, 0xDEAD_BEEF] {
        let mut out = vec![0u64; 1];
        let c = sqr_buf(&[val], &mut out);
        let expected = (val as u128) * (val as u128);
        let got = out[0] as u128 | ((c as u128) << 64);
        assert_eq!(got, expected, "sqr_buf single limb {val:#x}");
    }
}

#[test]
fn test_sqr_buf_empty() {
    let mut out = [123u64, 456];
    assert_eq!(sqr_buf(&[], &mut out), 0);
    assert_eq!(out, [123, 456]);
}

#[test]
fn test_sqr_buf_matches_mul_buf() {
    for seed in 0u64..20 {
        let n = (seed % 10 + 1) as usize;
        let a = rand_nonzero_vec(n, seed);

        let mut sqr_out = vec![0u64; 2 * n - 1];
        let c_sqr = sqr_buf(&a, &mut sqr_out);

        let mut mul_out = vec![0u64; 2 * n - 1];
        let c_mul = mul_buf(&a, &a, &mut mul_out);

        assert_eq_result(
            &sqr_out,
            c_sqr,
            &mul_out,
            c_mul,
            &format!("sqr_buf vs mul_buf n={n} seed={seed}"),
        );
    }
}

// --- 7b: karatsuba_sqr_entry_static ---

#[test]
fn test_karatsuba_sqr_entry_small() {
    for seed in 0u64..10 {
        let n = k::mul::karatsuba_sqr() + 1 + (seed as usize % 20);
        let a = rand_nonzero_vec(n, seed);
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_sqr_entry_static::<128>(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba_sqr small n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_karatsuba_sqr_entry_sweep() {
    for seed in 0u64..15 {
        let n = k::mul::karatsuba_sqr() + 1 + (seed as usize % (3 * k::mul::karatsuba_sqr()));
        if 2 * n - 1 > 1024 {
            continue;
        } // skip sizes that exceed static N
        let a = rand_nonzero_vec(n, seed);
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_sqr_entry_static::<1024>(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba_sqr sweep n={n} seed={seed}"),
        );
    }
}

// --- 7c: fft_sqr_entry ---

#[test]
fn test_fft_sqr_entry_small() {
    for seed in 0u64..5 {
        let n = 30 + (seed as usize * 15);
        let a = rand_nonzero_vec(n, seed);
        let mut out = vec![0u64; 2 * n - 1];
        let c = fft_sqr_entry(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("fft_sqr_entry small n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_fft_sqr_entry_medium() {
    for seed in 0u64..3 {
        let n = 200 + (seed as usize * 200);
        let a = rand_nonzero_vec(n, seed);
        let mut out = vec![0u64; 2 * n - 1];
        let c = fft_sqr_entry(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("fft_sqr_entry medium n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_fft_sqr_entry_zero_and_trailing_zero_operand() {
    let zero = vec![0u64; 300];
    let mut out = vec![u64::MAX; 2 * zero.len() - 1];
    let c = fft_sqr_entry(&zero, &mut out);
    assert_eq!(c, 0);
    assert!(out.iter().all(|&limb| limb == 0));

    let mut a = rand_nonzero_vec(300, 9604);
    a.resize(320, 0);
    let mut out = vec![u64::MAX; 2 * a.len() - 1];
    let c = fft_sqr_entry(&a, &mut out);
    let (exp_buf, exp_carry) = sqr_ref_parts(&a);
    assert_eq_result(
        &out,
        c,
        &exp_buf,
        exp_carry,
        "fft_sqr_entry trailing zero operand",
    );
}

// --- 7d: ntt_sqr_entry_dyn ---

#[test]
fn test_ntt_sqr_entry_small() {
    for seed in 0u64..5 {
        let n = 10 + (seed as usize * 5);
        let a = rand_nonzero_vec(n, seed);
        let mut out = vec![0u64; 2 * n - 1];
        let c = ntt_sqr_entry_dyn(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("ntt_sqr_entry small n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_ntt_sqr_entry_medium() {
    for seed in 0u64..3 {
        let n = 50 + (seed as usize * 75);
        let a = rand_nonzero_vec(n, seed);
        let mut out = vec![0u64; 2 * n - 1];
        let c = ntt_sqr_entry_dyn(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("ntt_sqr_entry medium n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_ntt_sqr_dyn_twiddle_cache_order() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("failed to build single-thread Rayon pool");

    pool.install(|| {
        for &(n, seed) in &[(39, 10_300), (10, 10_301)] {
            let a = rand_nonzero_vec(n, seed);
            let mut out = vec![0u64; 2 * n - 1];
            let c = ntt_sqr_entry_dyn(&a, &mut out);
            let (exp_buf, exp_carry) = sqr_ref_parts(&a);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("ntt sqr twiddle cache order n={n} seed={seed}"),
            );
        }
    });
}

// ─── Section 8: sqr_dyn / sqr_vec Dispatch Sanity ───────────────────────────
// Dyn sqr dispatch: School → FFT → NTT (no karatsuba in dyn path).
// karatsuba_sqr_entry_dyn takes one Karatsuba level at any length from 4, with
// leaves dispatched at mul.karatsuba_sqr, so it is exact on both sides of it.
#[test]
fn test_karatsuba_sqr_entry_dyn() {
    let k = k::mul::karatsuba_sqr();
    for (i, &n) in [
        4,
        5,
        6,
        7,
        8,
        9,
        15,
        16,
        k - 1,
        k,
        k + 1,
        2 * k + 1,
        2 * k + 2,
        4 * k + 3,
    ]
    .iter()
    .enumerate()
    {
        for seed in 0u64..3 {
            let a = rand_nonzero_vec(n, 100 * i as u64 + seed);
            let mut out = vec![0u64; 2 * n - 1];
            let c = karatsuba_sqr_entry_dyn(&a, &mut out);
            let (exp_buf, exp_carry) = sqr_ref_parts(&a);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("karatsuba_sqr_entry_dyn n={n} seed={seed}"),
            );
        }
    }
}

// karatsuba_sqr_core splits at n / 2 (karatsuba_split(n, n)): the high half is the longer at an
// odd n, the cross term fits out[split..] of an exact output from n = 4, and nothing zeroes out
// first, so z0 and z2 must cover it. Both entries at every length to 40 (at the ceiling split
// before 2026-12-07 the cross term did not fit at 3 and 5), around the live cutoff (the top
// level's halves straddle it) and twice it (its cross square does), on all-ones operands (the
// sum carries, the middle term at its most), halves of zeros and ones, and structured ones, into
// an exact output and wider ones that start as garbage (which hold the limb the exact one
// returns).
#[test]
fn test_karatsuba_sqr_split_shapes() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(91_000);
    let k = k::mul::karatsuba_sqr();
    let mut sizes: Vec<usize> = (4..=40)
        .chain(k - 2..=k + 3)
        .chain(2 * k - 4..=2 * k + 5)
        .chain([4 * k + 1, 4 * k + 2])
        .collect();
    sizes.sort_unstable();
    sizes.dedup();
    let mut trials = 0usize;
    for n in sizes.into_iter().filter(|&n| n >= 4 && 2 * n + 3 <= 1024) {
        let (lo, hi) = (n / 2, n - n / 2);
        let mut operands = vec![
            vec![u64::MAX; n],
            [vec![0; lo], vec![u64::MAX; hi]].concat(),
            [vec![u64::MAX; lo], vec![0; hi - 1], vec![1]].concat(),
        ];
        operands.extend((0..3).map(|_| super::structured_vec(n, &mut rng)));
        for a in &operands {
            let (exp_buf, exp_carry) = sqr_ref_parts(a);
            for extra in [0usize, 1, 3] {
                let (mut want, mut want_carry) = (exp_buf.clone(), exp_carry);
                if extra > 0 {
                    want.push(exp_carry);
                    want.resize(2 * n - 1 + extra, 0);
                    want_carry = 0;
                }
                let mut out = vec![0xdead_beef_u64; 2 * n - 1 + extra];
                let c = karatsuba_sqr_entry_dyn(a, &mut out);
                assert_eq_result(
                    &out,
                    c,
                    &want,
                    want_carry,
                    &format!("karatsuba_sqr_entry_dyn n={n} extra={extra}"),
                );
                out.fill(0xdead_beef);
                let c = karatsuba_sqr_entry_static::<1024>(a, &mut out);
                assert_eq_result(
                    &out,
                    c,
                    &want,
                    want_carry,
                    &format!("karatsuba_sqr_entry_static n={n} extra={extra}"),
                );
                trials += 1;
            }
        }
    }
    assert!(
        trials > 600,
        "sweep should exercise many shapes, got {trials}"
    );
}

// Dyn sqr dispatch: School → Karatsuba → FFT → NTT.
// Static sqr dispatch: School → Karatsuba → NTT.

#[test]
fn test_sqr_dyn_school_boundary() {
    for seed in 0u64..5 {
        let n = k::mul::karatsuba_sqr() + (seed as usize % 2);
        let a = rand_nonzero_vec(n, seed);
        let (got_buf, got_carry) = sqr_vec(&a);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &got_buf,
            got_carry,
            &exp_buf,
            exp_carry,
            &format!("sqr school boundary n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_sqr_dyn_above_school_boundary() {
    // Inside the dyn Karatsuba / Toom-3 tiers.
    let lo = k::mul::karatsuba_sqr() + 1;
    for seed in 0u64..5 {
        let n = lo + (seed as usize * 37) % 240;
        let a = rand_nonzero_vec(n, seed);
        let (got_buf, got_carry) = sqr_vec(&a);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &got_buf,
            got_carry,
            &exp_buf,
            exp_carry,
            &format!("sqr karatsuba/toom3 boundary n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_sqr_dyn_fft_boundary() {
    for &n in &[200usize, 340, 341, 600] {
        for seed in 0u64..3 {
            let a = rand_nonzero_vec(n, seed);
            let (got_buf, got_carry) = sqr_vec(&a);
            let (exp_buf, exp_carry) = sqr_ref_parts(&a);
            assert_eq_result(
                &got_buf,
                got_carry,
                &exp_buf,
                exp_carry,
                &format!("sqr fft boundary n={n} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_sqr_vec_random_sweep_small() {
    for seed in 0u64..40 {
        let n = (seed % 30 + 1) as usize;
        let a = rand_nonzero_vec(n, seed);
        let (got_buf, got_carry) = sqr_vec(&a);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &got_buf,
            got_carry,
            &exp_buf,
            exp_carry,
            &format!("sqr_vec small n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_sqr_vec_random_sweep_medium() {
    // Stays within school/karatsuba/toom3/FFT range
    for seed in 0u64..20 {
        let n = 25 + (seed as usize * 29) % 450;
        let a = rand_nonzero_vec(n, seed);
        let (got_buf, got_carry) = sqr_vec(&a);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &got_buf,
            got_carry,
            &exp_buf,
            exp_carry,
            &format!("sqr_vec medium n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_sqr_equals_mul() {
    // Across school, karatsuba, toom-3, and FFT dispatch boundaries
    for &n in &[
        1,
        5,
        k::mul::karatsuba_sqr() - 1,
        k::mul::karatsuba_sqr(),
        k::mul::karatsuba_sqr() + 1,
        240,
        340,
        500,
    ] {
        if n == 0 {
            continue;
        }
        for seed in 0u64..3 {
            let a = rand_nonzero_vec(n, seed);
            let (sqr_buf, sqr_carry) = sqr_vec(&a);
            let (mul_buf, mul_carry) = mul_vec(&a, &a);
            assert_eq_result(
                &sqr_buf,
                sqr_carry,
                &mul_buf,
                mul_carry,
                &format!("sqr==mul n={n} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_sqr_static_basic() {
    let a = &[3u64, 2];
    let out_sz = 2 * a.len() - 1;
    let mut out = [0u64; 4];
    let c = sqr_static::<4>(a, &mut out);
    let (exp_buf, exp_carry) = sqr_ref_parts(a);
    assert_eq_result(&out[..out_sz], c, &exp_buf, exp_carry, "sqr_static basic");
}

#[test]
#[should_panic(expected = "multiplication exceeds static capacity")]
fn test_sqr_static_rejects_insufficient_static_capacity() {
    let mut out = [0u64; 3];
    sqr_static::<1>(&[1, 1], &mut out);
}

#[test]
#[should_panic(expected = "out is not large enough for multiplication")]
fn test_sqr_static_rejects_short_output() {
    let mut out = [0u64; 1];
    sqr_static::<8>(&[1, 1], &mut out);
}

#[test]
#[should_panic(expected = "out is not large enough for multiplication")]
fn test_sqr_dyn_rejects_short_output() {
    sqr_dyn(&[1, 1], &mut [0]);
}

#[test]
fn test_sqr_static_matches_dyn() {
    for seed in 0u64..15 {
        let n = (seed % 10 + 1) as usize;
        let a = rand_nonzero_vec(n, seed);

        let out_sz = 2 * n - 1;
        if out_sz > 64 {
            continue;
        }

        let mut out_dyn = vec![0u64; out_sz];
        let c_dyn = sqr_dyn(&a, &mut out_dyn);

        let mut out_st = vec![0u64; out_sz];
        let c_st = sqr_static::<64>(&a, &mut out_st);

        assert_eq_result(
            &out_dyn,
            c_dyn,
            &out_st,
            c_st,
            &format!("sqr static vs dyn seed={seed}"),
        );
    }
}

#[test]
fn test_sqr_static_karatsuba_dispatch() {
    let n = k::mul::karatsuba_sqr() + 1;
    let a = rand_nonzero_vec(n, 5900);
    let mut out = vec![0u64; 2 * n - 1];
    let c = sqr_static::<256>(&a, &mut out);
    let (exp_buf, exp_carry) = sqr_ref_parts(&a);
    assert_eq_result(
        &out,
        c,
        &exp_buf,
        exp_carry,
        "sqr_static karatsuba dispatch",
    );
}

// ─── Section 10: High Multiply ──────────────────────────────────────────────

#[test]
fn test_hi_mul_buf_exact_when_full() {
    // When out.len() == a.len() + b.len() - 1, result should be exact
    for seed in 0u64..10 {
        let a_len = (seed % 5 + 1) as usize;
        let b_len = (seed / 5 % 3 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6000);
        let out_len = a_len + b_len - 1;

        let mut out_hi = vec![0u64; out_len];
        let c_hi = hi_mul_buf(&a, &b, &mut out_hi);

        let mut out_full = vec![0u64; out_len];
        let c_full = mul_buf(&a, &b, &mut out_full);

        assert_eq_result(
            &out_hi,
            c_hi,
            &out_full,
            c_full,
            &format!("hi_mul_buf exact seed={seed}"),
        );
    }
}

#[test]
fn test_hi_mul_buf_accuracy_small() {
    for seed in 0u64..30 {
        let a_len = (seed % 8 + 3) as usize;
        let b_len = (seed / 8 % 5 + 3) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6100);
        let out_len = (a_len + b_len - 1).min(a_len.max(b_len));

        let mut out = vec![0u64; out_len];
        let _c = hi_mul_buf(&a, &b, &mut out);

        // Reference: full product, extract same columns
        let ref_top = hi_mul_ref(&a, &b, out_len);

        // hi_mul_buf drops carries from lower columns:
        // first limb can differ significantly, subsequent limbs differ by at most ±1.
        assert_approx_buf(
            &out,
            &ref_top,
            &format!("hi_mul_buf accuracy seed={seed} a_len={a_len} b_len={b_len}"),
        );
    }
}

#[test]
fn test_hi_mul_buf_accuracy_at_cutoff() {
    let out_len = k::mul_floors::dyn_partial_mul();
    for seed in 0u64..10 {
        let a_len = out_len + 3;
        let b_len = out_len + 2;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6200);

        let mut out = vec![0u64; out_len];
        let _c = hi_mul_buf(&a, &b, &mut out);

        let ref_top = hi_mul_ref(&a, &b, out_len);

        // Approximate: first limb can differ significantly,
        // subsequent limbs can differ by at most ±1.
        assert_approx_buf(&out, &ref_top, &format!("hi_mul_buf at cutoff seed={seed}"));
    }
}

#[test]
fn test_hi_mul_dyn_exact_fit() {
    // When full product fits in out, delegates to mul_dyn → exact
    for seed in 0u64..10 {
        let a_len = (seed % 4 + 1) as usize;
        let b_len = (seed / 4 % 3 + 1) as usize;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6300);
        let full_len = a_len + b_len - 1;
        let out_len = full_len + 2; // larger than needed

        let mut out = vec![0u64; out_len];
        let c = hi_mul_dyn(&a, &b, &mut out);
        // Carry may be absorbed into extra buffer space
        let mut got = out;
        trim_lz(&mut got);
        if c > 0 {
            got.push(c);
        }
        let expected = mul_ref(&a, &b);
        assert_eq_buf(
            &got,
            &expected,
            &format!("hi_mul_dyn exact fit seed={seed}"),
        );
    }
}

#[test]
fn test_hi_mul_dyn_below_cutoff() {
    // out.len() <= mul_floors.dyn_partial_mul → hi_mul_buf path
    let out_len = k::mul_floors::dyn_partial_mul();
    for seed in 0u64..10 {
        let a_len = out_len + 5;
        let b_len = out_len + 3;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6400);

        let mut out_dyn = vec![0u64; out_len];
        let c_dyn = hi_mul_dyn(&a, &b, &mut out_dyn);

        let mut out_buf = vec![0u64; out_len];
        let c_buf = hi_mul_buf(&a, &b, &mut out_buf);

        assert_eq_result(
            &out_dyn,
            c_dyn,
            &out_buf,
            c_buf,
            &format!("hi_mul_dyn below cutoff seed={seed}"),
        );
    }
}

#[test]
fn test_hi_mul_dyn_above_cutoff() {
    // out.len() > mul_floors.dyn_partial_mul → truncation path
    // hi_mul_dyn truncates inputs to out_len before multiplying. The only
    // omitted effect should be carry into the lowest returned limbs.
    let out_len = k::mul_floors::dyn_partial_mul() + 10;
    for seed in 0u64..10 {
        let a_len = out_len + 20;
        let b_len = out_len + 15;
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6500);

        let mut out = vec![0u64; out_len];
        let _c = hi_mul_dyn(&a, &b, &mut out);

        let ref_top = hi_mul_ref(&a, &b, out_len);
        assert_approx_buf(
            &out,
            &ref_top,
            &format!("hi_mul_dyn above cutoff seed={seed}"),
        );
    }
}

#[test]
fn test_hi_mul_dyn_random_sweep() {
    for seed in 0u64..30 {
        let a_len = (seed % 15 + 3) as usize;
        let b_len = (seed / 3 % 10 + 3) as usize;
        let out_len = a_len.min(b_len);
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6600);

        let mut out = vec![0u64; out_len];
        let _c = hi_mul_dyn(&a, &b, &mut out);
        // Just verify it doesn't panic
    }
}

#[test]
fn test_hi_mul_static_matches_dyn() {
    for seed in 0u64..15 {
        let a_len = (seed % 6 + 2) as usize;
        let b_len = (seed / 6 % 4 + 2) as usize;
        let out_len = a_len.min(b_len);
        let a = rand_nonzero_vec(a_len, seed);
        let b = rand_nonzero_vec(b_len, seed + 6700);

        if out_len > 32 {
            continue;
        }

        let mut out_dyn = vec![0u64; out_len];
        let c_dyn = hi_mul_dyn(&a, &b, &mut out_dyn);

        let mut out_st = vec![0u64; out_len];
        let c_st = hi_mul_static::<32>(&a, &b, &mut out_st);

        assert_eq_result(
            &out_dyn,
            c_dyn,
            &out_st,
            c_st,
            &format!("hi_mul static vs dyn seed={seed}"),
        );
    }
}

#[test]
fn test_hi_mul_static_full_product_arm() {
    let a = rand_nonzero_vec(4, 6750);
    let b = rand_nonzero_vec(3, 6760);
    let out_len = a.len() + b.len() - 1;
    let mut out = vec![0u64; out_len];
    let c = hi_mul_static::<16>(&a, &b, &mut out);
    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "hi_mul_static full product");
}

// ─── Section 10b: High Square ───────────────────────────────────────────────

#[test]
fn test_hi_sqr_buf_accuracy_small() {
    for seed in 0u64..30 {
        let n = (seed % 12 + 3) as usize;
        let a = rand_nonzero_vec(n, seed + 6800);
        let out_len = n;

        let mut out = vec![0u64; out_len];
        let _c = hi_sqr_buf(&a, &mut out);

        let expected = hi_sqr_ref(&a, out_len);
        assert_approx_buf(&out, &expected, &format!("hi_sqr_buf n={n} seed={seed}"));
    }
}

#[test]
fn test_hi_sqr_buf_accuracy_at_cutoff() {
    let out_len = k::mul_floors::dyn_partial_sqr();
    for seed in 0u64..10 {
        let n = out_len + 3;
        let a = rand_nonzero_vec(n, seed + 6900);

        let mut out = vec![0u64; out_len];
        let _c = hi_sqr_buf(&a, &mut out);

        let expected = hi_sqr_ref(&a, out_len);
        assert_approx_buf(
            &out,
            &expected,
            &format!("hi_sqr_buf cutoff n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_hi_sqr_dyn_exact_when_out_is_larger_than_full_product() {
    for seed in 0u64..10 {
        let n = (seed % 5 + 2) as usize;
        let a = rand_nonzero_vec(n, seed + 7000);
        let full_len = 2 * n - 1;
        let mut out = vec![0u64; full_len + 1];

        let c = hi_sqr_dyn(&a, &mut out);
        let mut got = out;
        trim_lz(&mut got);
        if c > 0 {
            got.push(c);
        }
        let expected = mul_ref(&a, &a);
        assert_eq_buf(&got, &expected, &format!("hi_sqr_dyn exact seed={seed}"));
    }
}

#[test]
fn test_hi_sqr_dyn_below_and_above_cutoff() {
    for seed in 0u64..10 {
        let n = k::mul_floors::dyn_partial_sqr() + 20 + seed as usize;
        let a = rand_nonzero_vec(n, seed + 7100);

        let mut below_dyn = vec![0u64; k::mul_floors::dyn_partial_sqr()];
        let c_below_dyn = hi_sqr_dyn(&a, &mut below_dyn);
        let mut below_buf = vec![0u64; k::mul_floors::dyn_partial_sqr()];
        let c_below_buf = hi_sqr_buf(&a, &mut below_buf);
        assert_eq_result(
            &below_dyn,
            c_below_dyn,
            &below_buf,
            c_below_buf,
            &format!("hi_sqr_dyn below cutoff seed={seed}"),
        );

        let out_len = k::mul_floors::dyn_partial_sqr() + 10;
        let mut above = vec![0u64; out_len];
        let _c = hi_sqr_dyn(&a, &mut above);
        let ref_top = hi_sqr_ref(&a, out_len);
        assert_approx_buf(
            &above,
            &ref_top,
            &format!("hi_sqr_dyn above cutoff seed={seed}"),
        );
    }
}

#[test]
fn test_hi_sqr_static_matches_dyn() {
    for seed in 0u64..15 {
        let n = (seed % 8 + 3) as usize;
        let a = rand_nonzero_vec(n, seed + 7200);
        let out_len = n;

        let mut out_dyn = vec![0u64; out_len];
        let c_dyn = hi_sqr_dyn(&a, &mut out_dyn);

        let mut out_static = vec![0u64; out_len];
        let c_static = hi_sqr_static::<32>(&a, &mut out_static);

        assert_eq_result(
            &out_dyn,
            c_dyn,
            &out_static,
            c_static,
            &format!("hi_sqr_static seed={seed}"),
        );
    }
}

#[test]
fn test_hi_sqr_static_full_product_arm() {
    let a = rand_nonzero_vec(4, 7250);
    let out_len = 2 * a.len() - 1;
    let mut out = vec![0u64; out_len];
    let c = hi_sqr_static::<16>(&a, &mut out);
    let (exp_buf, exp_carry) = sqr_ref_parts(&a);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "hi_sqr_static full product");
}

#[test]
fn test_hi_sqr_buf_full_product_regression() {
    let a = [1u64, 1];
    let mut out = vec![0u64; 2 * a.len() - 1];
    let c = hi_sqr_buf(&a, &mut out);
    let (expected, expected_carry) = sqr_ref_parts(&a);
    assert_eq_result(&out, c, &expected, expected_carry, "hi_sqr full product");
}

// ─── Section 11: Middle Multiply ────────────────────────────────────────────
// mid_mul_buf (schoolbook, approximate) is tested directly.
// mid_mul_dyn dispatch: school (<mul.fft_mid) → FFT → NTT.
// Static and dynamic variants can use different approximate paths at a given size.

#[test]
fn test_mid_mul_buf_basic() {
    // n=2: long=[a,b,c] (3 limbs), short=[d,e] (2 limbs), out=[f,g] (2 limbs)
    // Full product of [1,2,3] * [4,5] = [4, 13, 22, 15] → middle = [13, 22]
    let long = vec![1u64, 2, 3];
    let short = vec![4u64, 5];
    let mut out = vec![0u64; 2];
    let c = mid_mul_buf(&long, &short, &mut out);
    assert_eq!(out, vec![13, 22], "mid_mul_buf basic");
    assert_eq!(c, (0, 0));
}

#[test]
fn test_mid_mul_buf_single() {
    let long = vec![7u64];
    let short = vec![3u64];
    let mut out = vec![0u64; 1];
    let c = mid_mul_buf(&long, &short, &mut out);
    assert_eq!(out, vec![21], "mid_mul_buf single");
    assert_eq!(c, (0, 0));
}

#[test]
fn test_mid_mul_buf_matches_full_product() {
    // mid_mul_buf is approximate: drops carries from lower columns.
    for seed in 0u64..20 {
        let n = (seed % 13 + 3) as usize;
        let long = rand_nonzero_vec(2 * n - 1, seed);
        let short = rand_nonzero_vec(n, seed + 7000);

        let mut out = vec![0u64; n];
        let c = mid_mul_buf(&long, &short, &mut out);

        let expected = mid_mul_ref(&long, &short);
        let expected_carry = mid_mul_school_carry(&long, &short);
        assert_approx_mid_result(
            &out,
            c,
            &expected,
            expected_carry,
            &format!("mid_mul_buf n={n} seed={seed}"),
        );
    }
}

// --- mid_mul_dyn dispatch ---

#[test]
#[should_panic(expected = "long must be exactly 2*short-1 limbs")]
fn test_mid_mul_dyn_rejects_noncanonical_long() {
    let mut out = [0u64; 3];
    mid_mul_dyn(&[1; 4], &[1; 3], &mut out);
}

#[test]
fn test_mid_mul_dyn_school_path() {
    // Below mul.mid_floor -> school path (delegates to mid_mul_buf)
    let n = k::mul::mid_floor().saturating_sub(1).max(3);
    for seed in 0u64..10 {
        let long = rand_nonzero_vec(2 * n - 1, seed);
        let short = rand_nonzero_vec(n, seed + 7100);

        let mut out = vec![0u64; n];
        let c = mid_mul_dyn(&long, &short, &mut out);

        let expected = mid_mul_ref(&long, &short);
        let expected_carry = mid_mul_school_carry(&long, &short);
        assert_approx_mid_result(
            &out,
            c,
            &expected,
            expected_carry,
            &format!("mid_mul_dyn school n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_mid_mul_dyn_school_to_fft() {
    let f = k::mul::mid_floor();
    for &n in &[f.saturating_sub(1), f, 125, 200] {
        if n < 2 {
            continue;
        }
        for seed in 0u64..3 {
            let long = rand_nonzero_vec(2 * n - 1, seed);
            let short = rand_nonzero_vec(n, seed + 7400);

            let mut out = vec![0u64; n];
            let c = mid_mul_dyn(&long, &short, &mut out);

            let expected = mid_mul_ref(&long, &short);
            let expected_carry = mid_mul_school_carry(&long, &short);
            assert_approx_mid_result(
                &out,
                c,
                &expected,
                expected_carry,
                &format!("mid_mul_dyn kara/fft boundary n={n} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_mid_mul_dyn_fft_path() {
    // FFT path: mid_pick picks FFT well below FFT_MID_16BIT_CUTOFF
    for &(n, seed_base) in &[(140usize, 7500u64), (170, 7600), (177, 7700), (260, 7800)] {
        for seed in 0u64..3 {
            let long = rand_nonzero_vec(2 * n - 1, seed);
            let short = rand_nonzero_vec(n, seed_base + seed);

            let mut out = vec![0u64; n];
            let c = mid_mul_dyn(&long, &short, &mut out);

            let expected = mid_mul_ref(&long, &short);
            let expected_carry = mid_mul_school_carry(&long, &short);
            assert_approx_mid_result(
                &out,
                c,
                &expected,
                expected_carry,
                &format!("mid_mul_dyn fft path n={n} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_mid_mul_dyn_ntt_sparse_shift() {
    let n = FFT_MID_16BIT_CUTOFF + 1;
    let mut long = vec![0u64; 2 * n - 1];
    long[n - 1] = 1;
    let short = rand_nonzero_vec(n, 7700);

    let mut out = vec![0u64; n];
    let c = mid_mul_dyn(&long, &short, &mut out);

    assert_eq_mid_result(&out, c, &short, (0, 0), "mid_mul_dyn NTT sparse shift");
}

#[test]
fn test_mid_mul_dyn_random_sweep() {
    for seed in 0u64..30 {
        let n = (seed % 33 + 2) as usize;
        let long = rand_nonzero_vec(2 * n - 1, seed);
        let short = rand_nonzero_vec(n, seed + 7800);

        let mut out = vec![0u64; n];
        let c = mid_mul_dyn(&long, &short, &mut out);

        let expected = mid_mul_ref(&long, &short);
        let expected_carry = mid_mul_school_carry(&long, &short);
        assert_approx_mid_result(
            &out,
            c,
            &expected,
            expected_carry,
            &format!("mid_mul_dyn sweep n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_mid_mul_static_matches_dyn() {
    for seed in 0u64..15 {
        let n = (seed % 18 + 2) as usize;
        let long = rand_nonzero_vec(2 * n - 1, seed);
        let short = rand_nonzero_vec(n, seed + 7900);

        let mut out_dyn = vec![0u64; n];
        let c_dyn = mid_mul_dyn(&long, &short, &mut out_dyn);

        let mut out_st = vec![0u64; n];
        let c_st = mid_mul_static::<64>(&long, &short, &mut out_st);

        assert_eq_mid_result(
            &out_dyn,
            c_dyn,
            &out_st,
            c_st,
            &format!("mid_mul static vs dyn n={n} seed={seed}"),
        );

        let expected = mid_mul_ref(&long, &short);
        let expected_carry = mid_mul_school_carry(&long, &short);
        assert_approx_mid_result(
            &out_dyn,
            c_dyn,
            &expected,
            expected_carry,
            &format!("mid_mul static/dyn reference n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_ntt_mid_mul_static_direct_matches_dyn() {
    for seed in 0u64..5 {
        let n = 130 + seed as usize * 7;
        let long = rand_nonzero_vec(2 * n - 1, seed + 8000);
        let short = rand_nonzero_vec(n, seed + 8100);

        let mut out_dyn = vec![0u64; n];
        let c_dyn = ntt_mid_mul_dyn(&long, &short, &mut out_dyn);

        let mut out_st = vec![0u64; n];
        let c_st = ntt_mid_mul_static::<512>(&long, &short, &mut out_st);

        assert_eq_mid_result(
            &out_st,
            c_st,
            &out_dyn,
            c_dyn,
            &format!("ntt_mid_mul_static direct n={n} seed={seed}"),
        );

        let expected = mid_mul_ref(&long, &short);
        let expected_carry = mid_mul_school_carry(&long, &short);
        assert_approx_mid_result(
            &out_dyn,
            c_dyn,
            &expected,
            expected_carry,
            &format!("ntt_mid_mul_static direct reference n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_ntt_mid_mul_static_split_matches_dyn() {
    let n = 49usize;
    for seed in 0u64..5 {
        let long = rand_nonzero_vec(2 * n - 1, seed + 8200);
        let short = rand_nonzero_vec(n, seed + 8300);

        let mut out_dyn = vec![0u64; n];
        let c_dyn = ntt_mid_mul_dyn(&long, &short, &mut out_dyn);

        let mut out_st = vec![0u64; n];
        let c_st = ntt_mid_mul_static::<98>(&long, &short, &mut out_st);

        assert_eq_mid_result(
            &out_st,
            c_st,
            &out_dyn,
            c_dyn,
            &format!("ntt_mid_mul_static split n={n} seed={seed}"),
        );

        let expected = mid_mul_ref(&long, &short);
        let expected_carry = mid_mul_school_carry(&long, &short);
        assert_approx_mid_result(
            &out_dyn,
            c_dyn,
            &expected,
            expected_carry,
            &format!("ntt_mid_mul_static split reference n={n} seed={seed}"),
        );
    }
}

// A long operand that passes N by low zero limbs (a reciprocal's padded divisor
// window) runs the convolution on its nonzero part and must match the dynamic
// product of the materialized operand exactly.
#[test]
fn test_ntt_mid_mul_static_zero_padded_long_matches_dyn() {
    fn run<const N: usize>(z: usize, seed: u64) {
        let n = (N + 1 + z) / 2;
        assert_eq!(2 * n - 1, N + z);
        let mut long = vec![0u64; z];
        long.extend(rand_nonzero_vec(N, seed));
        let short = rand_nonzero_vec(n, seed + 1);

        let mut out_dyn = vec![0u64; n];
        let c_dyn = ntt_mid_mul_dyn(&long, &short, &mut out_dyn);
        let mut out_st = vec![0u64; n];
        let c_st = ntt_mid_mul_static::<N>(&long, &short, &mut out_st);
        let what = format!("padded ntt_mid_mul_static N={N} z={z}");
        assert_eq_mid_result(&out_st, c_st, &out_dyn, c_dyn, &what);

        let mut out_school = vec![0u64; n];
        let c_school = mid_mul_buf(&long, &short, &mut out_school);
        assert_approx_mid_result(&out_st, c_st, &out_school, c_school, &what);
        // mid_mul_static routes via mid_static_pick_at: verify it matches whichever engine it picks.
        let mut out_fft = vec![0u64; n];
        let c_fft = fft_mid_mul_static::<N>(&long, &short, &mut out_fft);
        let (want, want_c) = match static_mid_dispatch::<N>(n) {
            MidPick::School => (&out_school, c_school),
            MidPick::Fft => (&out_fft, c_fft),
            MidPick::Ntt => (&out_st, c_st),
        };
        let mut out_entry = vec![0u64; n];
        assert_eq!(mid_mul_static::<N>(&long, &short, &mut out_entry), want_c);
        assert_eq!(&out_entry, want, "{what}: mid_mul_static entry");
    }
    for seed in [8500, 8510] {
        run::<408>(1, seed);
        run::<407>(2, seed);
        run::<406>(3, seed);
        // N = 2043 was no size of the first NTT's, whose transforms passed N there.
        run::<2043>(2, seed);
        run::<2044>(3, seed);
    }
}

// The NTT middle products read the two convolution coefficients below the band.
// A transform 2n - 1 long wraps the product's top columns onto them, and on the first NTT,
// when only some of its three primes picked that length, the CRT combined residues that
// disagree: limb 1 came out about 2^60 off. These n make 2n - 1 = 81, 125, 243, 375,
// 405, 625, 1125 and 1215, each a size of some but not all of those primes. The plan is of
// 2n + 1 coefficients now, on every prime (`mid_ntt_len`).
#[test]
fn test_ntt_mid_mul_exact_size_transform() {
    fn check(long: &[u64], short: &[u64], got: &[u64], c: (u64, u64), what: &str) {
        let expected = mid_mul_ref(long, short);
        let carry = mid_mul_school_carry(long, short);
        assert_approx_mid_result(got, c, &expected, carry, what);
    }
    fn run<const N: usize>(n: usize) {
        for seed in 0u64..3 {
            let long = rand_nonzero_vec(2 * n - 1, 9100 + seed);
            let short = rand_nonzero_vec(n, 9200 + seed);
            let mut out = vec![0u64; n];
            let c = ntt_mid_mul_dyn(&long, &short, &mut out);
            check(
                &long,
                &short,
                &out,
                c,
                &format!("ntt_mid_mul_dyn n={n} seed={seed}"),
            );
            let c = ntt_mid_mul_static::<N>(&long, &short, &mut out);
            check(
                &long,
                &short,
                &out,
                c,
                &format!("ntt_mid_mul_static N={N} n={n} seed={seed}"),
            );
        }
    }
    // long = T B^z past N, whose transforms pass N too.
    fn run_padded<const N: usize>(z: usize) {
        let n = (N + 1 + z) / 2;
        for seed in 0u64..3 {
            let mut long = vec![0u64; z];
            long.extend(rand_nonzero_vec(N, 9300 + seed));
            let short = rand_nonzero_vec(n, 9400 + seed);
            let mut out = vec![0u64; n];
            let c = ntt_mid_mul_static::<N>(&long, &short, &mut out);
            check(
                &long,
                &short,
                &out,
                c,
                &format!("padded ntt_mid_mul_static N={N} z={z} seed={seed}"),
            );
        }
    }
    for n in [41, 63, 122, 188, 203, 313] {
        run::<640>(n);
    }
    for n in [563, 608] {
        run::<1280>(n);
    }
    run_padded::<373>(2);
    run_padded::<1213>(2);
}

#[test]
fn test_ntt_mid_mul_dyn_matches_full_product_approximately() {
    for &n in &[125usize, 155, 672] {
        for seed in 0u64..3 {
            let long = rand_nonzero_vec(2 * n - 1, seed + 8350);
            let short = rand_nonzero_vec(n, seed + 8360);

            let mut out = vec![0u64; n];
            let c = ntt_mid_mul_dyn(&long, &short, &mut out);

            let expected = mid_mul_ref(&long, &short);
            let expected_carry = mid_mul_school_carry(&long, &short);
            assert_approx_mid_result(
                &out,
                c,
                &expected,
                expected_carry,
                &format!("ntt_mid_mul_dyn approx n={n} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_mid_mul_static_cutoff_approximately_matches_ntt() {
    for seed in 0u64..5 {
        let n = 125 + seed as usize;
        let long = rand_nonzero_vec(2 * n - 1, seed + 8400);
        let short = rand_nonzero_vec(n, seed + 8500);

        let mut out_dyn = vec![0u64; n];
        let c_dyn = ntt_mid_mul_dyn(&long, &short, &mut out_dyn);

        let mut out_st = vec![0u64; n];
        let c_st = mid_mul_static::<256>(&long, &short, &mut out_st);

        assert_approx_mid_result(
            &out_st,
            c_st,
            &out_dyn,
            c_dyn,
            &format!("mid_mul_static cutoff approx n={n} seed={seed}"),
        );

        let expected = mid_mul_ref(&long, &short);
        let expected_carry = mid_mul_school_carry(&long, &short);
        assert_approx_mid_result(
            &out_dyn,
            c_dyn,
            &expected,
            expected_carry,
            &format!("mid_mul_static cutoff reference n={n} seed={seed}"),
        );
    }
}

// ─── Section 12: Power Functions (powi_*) ───────────────────────────────────

#[test]
#[should_panic(expected = "power exceeds output capacity")]
fn test_powi_static_entry_rejects_insufficient_capacity() {
    let big_base = rand_nonzero_vec(3, 99);
    let mut out = [0; 2];
    powi_static_entry::<2>(&big_base, 5, &mut out);
}

#[test]
fn test_powi_sz_basic() {
    // powi_sz should return (min, max) limb counts
    let base = &[u64::MAX]; // ~64 bits
    let (min, max) = powi_sz(base, 4); // ~256 bits → 4 limbs
    assert!(min >= 3 && min <= 5, "powi_sz min={min} unexpected");
    assert!(max >= min, "powi_sz max={max} < min={min}");

    // pow=1 should return roughly the base length
    let (min1, max1) = powi_sz(base, 1);
    assert_eq!(min1, 1);
    assert!(max1 >= 1);
}

#[test]
fn test_powi_identity_base_paths() {
    let mut dyn_out = [0u64; 1];
    powi_dyn_entry(&[1], 7, &mut dyn_out);
    assert_eq!(dyn_out, [1]);

    let mut static_out = [0u64; 1];
    powi_static_entry::<1>(&[1], 9, &mut static_out);
    assert_eq!(static_out, [1]);
}

#[test]
fn test_powi_zero_entry_paths() {
    let mut dyn_out = [0u64; 2];
    powi_dyn_entry(&[3], 0, &mut dyn_out);
    assert_eq!(dyn_out, [1, 0]);

    let mut static_out = [0u64; 2];
    powi_static_entry::<2>(&[3], 0, &mut static_out);
    assert_eq!(static_out, [1, 0]);
}

#[test]
fn test_powi_zero_value_and_poisoned_output_paths() {
    assert_eq!(powi_sz(&[0, 0], 7), (0, 0));

    let mut dyn_zero = [9u64; 4];
    powi_dyn_entry(&[0, 0], 7, &mut dyn_zero);
    assert_eq!(dyn_zero, [0; 4]);

    let mut static_zero = [9u64; 4];
    powi_static_entry::<4>(&[0, 0], 7, &mut static_zero);
    assert_eq!(static_zero, [0; 4]);

    let mut dyn_out = [9u64; 4];
    powi_dyn_entry(&[3, 0], 1, &mut dyn_out);
    assert_eq!(dyn_out, [3, 0, 0, 0]);

    let mut static_out = [9u64; 4];
    powi_static_entry::<4>(&[3, 0], 1, &mut static_out);
    assert_eq!(static_out, [3, 0, 0, 0]);

    let mut dyn_identity = [9u64; 4];
    powi_dyn_entry(&[3], 0, &mut dyn_identity);
    assert_eq!(dyn_identity, [1, 0, 0, 0]);

    assert_eq!(
        powi_sz(&[2], usize::MAX),
        (usize::MAX.div_ceil(64), usize::MAX.div_ceil(64))
    );
}

#[test]
fn test_powi_non_identity() {
    let mut pow_one = [0];
    powi_dyn_entry(&[3], 1, &mut pow_one);
    assert_eq!(pow_one, [3]);

    let mut pow_two = [0];
    powi_dyn_entry(&[3], 2, &mut pow_two);
    assert_eq!(pow_two, [9]);
}

#[test]
fn test_powi_dyn_entry_zero() {
    let mut out = [0];
    powi_dyn_entry(&[3], 0, &mut out);
    assert_eq!(out, [1]);
}

#[test]
fn test_powi_dyn_entry_small_exponents_exhaustive() {
    // Exercises reverse_pow's bit construction and the src/dst parity
    // bookkeeping across every exponent shape (bit lengths and popcounts) up
    // to 20, against a plain repeated-multiplication oracle.
    fn to_limbs(v: u128) -> Vec<u64> {
        if v == 0 {
            return vec![0];
        }
        let mut out = vec![v as u64, (v >> 64) as u64];
        trim_lz(&mut out);
        out
    }

    for &(base, max_pow) in &[(2u64, 20usize), (3, 20), (5, 20), (200, 14)] {
        let mut expected: u128 = 1;
        for pow in 0..=max_pow {
            let (_, capacity) = powi_sz(&[base], pow);
            let mut actual = vec![0; capacity];
            powi_dyn_entry(&[base], pow, &mut actual);
            trim_lz(&mut actual);
            assert_eq!(actual, to_limbs(expected), "base={base} pow={pow}");
            expected *= base as u128;
        }
    }
}

// ─── Section 13: sqr_arr + Static NTT Sqr ──────────────────────────────────

#[test]
fn test_sqr_arr_basic() {
    let a = &[3u64, 2];
    let (arr, c) = sqr_arr::<4>(a);
    let (exp_buf, exp_carry) = sqr_ref_parts(a);
    let out_sz = 2 * a.len() - 1;
    assert_eq_result(&arr[..out_sz], c, &exp_buf, exp_carry, "sqr_arr basic");
}

#[test]
#[should_panic(expected = "multiplication exceeds static capacity")]
fn test_sqr_arr_rejects_insufficient_capacity() {
    sqr_arr::<1>(&[1, 1]);
}

#[test]
fn test_sqr_static_nn_dispatch() {
    for &n in &[240usize, 1000, 3885] {
        let a = rand_nonzero_vec(n, 8050 + n as u64);
        let out_sz = 2 * n - 1;
        let mut out = vec![0u64; out_sz];
        let c = sqr_static::<8192>(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(&out, c, &exp_buf, exp_carry, &format!("sqr_static n={n}"));
    }
}

// ─── Section 14: Static NTT Mul, Transforms Past N ──────────────────────────

#[test]
fn test_mul_static_ntt_split() {
    // mul_static::<128> with balanced ~50-limb inputs should hit the NTT path,
    // whose transforms are each longer than the product.
    for seed in 0u64..3 {
        let n = 50 + seed as usize * 5;
        let a = rand_nonzero_vec(n, seed + 8100);
        let b = rand_nonzero_vec(n, seed + 8200);
        let out_sz = 2 * n - 1;
        if out_sz <= 128 {
            let mut out = vec![0u64; out_sz];
            let c = mul_static::<128>(&a, &b, &mut out);
            let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("mul_static NTT n={n} seed={seed}"),
            );
        }
    }

    // A product that just fits an N that is no transform's size is covered by
    // test_ntt_static_split_regression.
}

#[test]
fn test_mul_static_transform_dispatch() {
    // The smallest balanced size `mul_static_pick` sends to FFT (or NTT).
    let n = (2..)
        .find(|&n| {
            matches!(
                static_dispatch(n, n),
                StaticDispatch::FFT | StaticDispatch::NTT
            )
        })
        .unwrap();
    assert!(
        2 * n - 1 <= 8192,
        "static transform dispatch starts past this test's N"
    );

    let a = rand_nonzero_vec(n, 8300);
    let b = rand_nonzero_vec(n, 8400);
    let out_sz = 2 * n - 1;
    let mut out = vec![0u64; out_sz];
    let c = mul_static::<8192>(&a, &b, &mut out);

    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(
        &out,
        c,
        &exp_buf,
        exp_carry,
        "mul_static transform dispatch",
    );
}

#[test]
fn test_ntt_static_split_regression() {
    // N = 24 is a transform's size, with a product a limb under it.
    let n = 12usize;
    let a = rand_nonzero_vec(n, 8450);
    let b = rand_nonzero_vec(n, 8460);
    let mut out = vec![0u64; 2 * n - 1];
    let c = ntt_entry_static::<24>(&a, &b, &mut out);
    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt static direct");

    // N = 23 is none: every transform of a product that fills it is longer than
    // N, balanced and unbalanced. (The static NTT emulated such a transform in
    // chunks until its scratch could hold it whole.)
    let a = rand_nonzero_vec(12, 8470);
    let b = rand_nonzero_vec(12, 8480);
    let mut out = vec![0u64; 23];
    let c = ntt_entry_static::<23>(&a, &b, &mut out);
    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt static split balanced");

    let a = rand_nonzero_vec(15, 8490);
    let b = rand_nonzero_vec(8, 8500);
    let mut out = vec![0u64; 22];
    let c = ntt_entry_static::<23>(&a, &b, &mut out);
    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt static split unbalanced");

    let buf = rand_nonzero_vec(12, 8510);
    let mut out = vec![0u64; 23];
    let c = ntt_sqr_entry_static::<23>(&buf, &mut out);
    let (exp_buf, exp_carry) = sqr_ref_parts(&buf);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt static split sqr");
}

// ─── Section 15: NTT Products at Mixed-Radix Lengths ─────────────────────────

// The transforms are the bigbits-ntt crate's, which has its own tests of every radix. These keep
// products at the lengths the first NTT took a radix-3 step at the top for (27 and 36 points),
// which the crate's sizes sit close around.
#[test]
fn test_ntt_radix3_coverage() {
    for &n in &[14, 18] {
        for seed in 0u64..3 {
            let a = rand_nonzero_vec(n, seed + 8500);
            let b = rand_nonzero_vec(n, seed + 8600);
            let mut out = vec![0u64; 2 * n - 1];
            let c = ntt_entry_dyn(&a, &b, &mut out);
            let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("ntt radix-3 coverage n={n} seed={seed}"),
            );
        }
    }
}

#[test]
fn test_ntt_radix5_coverage() {
    // And those it took a radix-5 step for (25 and 75 points).
    for &n in &[13, 38] {
        for seed in 0u64..3 {
            let a = rand_nonzero_vec(n, seed + 10_500);
            let b = rand_nonzero_vec(n, seed + 10_600);
            let mut out = vec![0u64; 2 * n - 1];
            let c = ntt_entry_dyn(&a, &b, &mut out);
            let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
            assert_eq_result(
                &out,
                c,
                &exp_buf,
                exp_carry,
                &format!("ntt radix-5 coverage n={n} seed={seed}"),
            );
        }
    }
}

// Every call on the pool: the tuning's floors at 0, a transform split from its first block and
// a light pass cut wherever it can be. No size reaches the crate's own floors in a test's time.
fn ntt_pooled() -> Tuning {
    let cut = bigbits_ntt::Cut { least: 1, count: 1 };
    NTT_ONE
        .with_pool_from(Some(0))
        .with_pool_from64(Some(0))
        .with_split_from(Some(0))
        .with_cut_light(cut)
}

// The tunings the NTT entries are held to: one thread and the pool, on the 30-bit primes and with
// the 60-bit ones forced (`wide` at 0), which no product a test can time takes by itself; and the
// 60-bit primes in turn on the pool, where their scratch is shorter.
fn ntt_tunings() -> [(&'static str, Tuning); 5] {
    [
        ("one thread", NTT_ONE),
        ("the pool", ntt_pooled()),
        ("60-bit", NTT_ONE.with_wide(Some(0))),
        (
            "60-bit on the pool",
            ntt_pooled().with_wide(Some(0)).with_turn64(None),
        ),
        (
            "60-bit in turn on the pool",
            ntt_pooled().with_wide(Some(0)).with_turn64(Some(0)),
        ),
    ]
}

#[test]
fn test_ntt_entry_dyn_parallel_branch() {
    let n = 300usize;
    let a = rand_nonzero_vec(n, 10_700);
    let b = rand_nonzero_vec(n, 10_800);
    let mut out = vec![0u64; 2 * n - 1];
    let c = ntt_entry_dyn_at(&a, &b, &mut out, &ntt_pooled());
    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt dyn parallel branch");
}

#[test]
fn test_ntt_sqr_entry_dyn_parallel_branch() {
    let n = 300usize;
    let a = rand_nonzero_vec(n, 10_900);
    let mut out = vec![0u64; 2 * n - 1];
    let c = ntt_sqr_entry_dyn_at(&a, &mut out, &ntt_pooled());
    let (exp_buf, exp_carry) = sqr_ref_parts(&a);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt sqr dyn parallel branch");
}

#[test]
fn test_ntt_entry_static_sequential_branch() {
    let n = 20usize;
    let a = rand_nonzero_vec(n, 11_000);
    let b = rand_nonzero_vec(n, 11_100);
    let mut out = vec![0u64; 2 * n - 1];
    let c = ntt_entry_static_at::<128>(&a, &b, &mut out, &NTT_ONE);
    let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt static sequential");
}

#[test]
fn test_ntt_sqr_entry_static_sequential_branch() {
    let n = 20usize;
    let a = rand_nonzero_vec(n, 11_200);
    let mut out = vec![0u64; 2 * n - 1];
    let c = ntt_sqr_entry_static_at::<128>(&a, &mut out, &NTT_ONE);
    let (exp_buf, exp_carry) = sqr_ref_parts(&a);
    assert_eq_result(&out, c, &exp_buf, exp_carry, "ntt sqr static sequential");
}

// Operands that random limbs never give: all ones (the largest coefficients a product has), a
// lone bit, a zero half at either end, zeros between two limbs, and a run of ones in zeros.
fn ntt_structured(len: usize, seed: u64) -> Vec<(&'static str, Vec<u64>)> {
    let mut low = rand_nonzero_vec(len, seed);
    low[..len / 2].fill(0);
    let mut high = rand_nonzero_vec(len, seed + 1);
    high[len / 2..len - 1].fill(0);
    let mut ends = vec![0u64; len];
    (ends[0], ends[len - 1]) = (u64::MAX, 1);
    let mut bit = vec![0u64; len];
    bit[len - 1] = 1 << 63;
    let mut run = vec![0u64; len];
    run[len / 3..len / 3 + len.div_ceil(4)].fill(u64::MAX);
    run[len - 1] |= 1;
    vec![
        ("random", rand_nonzero_vec(len, seed + 2)),
        ("all ones", vec![u64::MAX; len]),
        ("a top bit", bit),
        ("a zero low half", low),
        ("a zero middle", high),
        ("two ends", ends),
        ("a run of ones", run),
    ]
}

// The NTT product and square entries against schoolbook on structured operands, under every
// tuning: an exactly sized output with its top limb returned, and a wider one, which holds the
// top limb and is zero past it whatever it held. The static entries at the N a product just
// fits (its guard's tightest case), a limb more, and a far larger one.
#[test]
fn test_ntt_entries_structured_operands_on_both_tiers() {
    fn fixed<const N: usize>(a: &[u64], b: &[u64], t: &Tuning, want: &(Vec<u64>, u64), what: &str) {
        let full = a.len() + b.len();
        assert!(full - 1 <= N);
        let mut out = vec![0x5a5a; full - 1];
        let c = ntt_entry_static_at::<N>(a, b, &mut out, t);
        assert_eq_result(&out, c, &want.0, want.1, &format!("{what}, static N = {N}"));
        let mut wide = vec![0x5a5a; full + 2];
        assert_eq!(
            ntt_entry_static_at::<N>(a, b, &mut wide, t),
            0,
            "{what}, static N = {N}, wide"
        );
        assert_eq!(
            &wide[..full - 1],
            &want.0[..],
            "{what}, static N = {N}, wide"
        );
        assert_eq!(
            &wide[full - 1..],
            &[want.1, 0, 0],
            "{what}, static N = {N}, wide"
        );
        if a == b {
            let mut out = vec![0x5a5a; full - 1];
            let c = ntt_sqr_entry_static_at::<N>(a, &mut out, t);
            assert_eq_result(
                &out,
                c,
                &want.0,
                want.1,
                &format!("{what}, static square N = {N}"),
            );
        }
    }
    fn run<const EXACT: usize, const PAST: usize>(la: usize, lb: usize, seed: u64) {
        assert_eq!((EXACT, PAST), (la + lb - 1, la + lb));
        let (xs, ys) = (ntt_structured(la, seed), ntt_structured(lb, seed + 10));
        for (i, (kind_a, a)) in xs.iter().enumerate() {
            // Each kind against itself (a square where the lengths agree) and against the next.
            for (kind_b, b) in [&ys[i], &ys[(i + 1) % ys.len()]] {
                let b = if la == lb && kind_a == kind_b { a } else { b };
                let want = mul_ref_parts(a, b);
                for (name, t) in ntt_tunings() {
                    let what = format!("{la}x{lb} {kind_a} by {kind_b}, {name}");
                    let mut out = vec![0x5a5a; la + lb - 1];
                    let c = ntt_entry_dyn_at(a, b, &mut out, &t);
                    assert_eq_result(&out, c, &want.0, want.1, &what);
                    let mut wide = vec![0x5a5a; la + lb + 2];
                    assert_eq!(ntt_entry_dyn_at(a, b, &mut wide, &t), 0, "{what}, wide");
                    assert_eq!(&wide[..la + lb - 1], &want.0[..], "{what}, wide");
                    assert_eq!(&wide[la + lb - 1..], &[want.1, 0, 0], "{what}, wide");
                    if a == b {
                        let mut out = vec![0x5a5a; 2 * la - 1];
                        let c = ntt_sqr_entry_dyn_at(a, &mut out, &t);
                        assert_eq_result(&out, c, &want.0, want.1, &format!("{what}, square"));
                        let mut wide = vec![0x5a5a; 2 * la + 1];
                        assert_eq!(
                            ntt_sqr_entry_dyn_at(a, &mut wide, &t),
                            0,
                            "{what}, wide square"
                        );
                        assert_eq!(&wide[..2 * la - 1], &want.0[..], "{what}, wide square");
                        assert_eq!(&wide[2 * la - 1..], &[want.1, 0], "{what}, wide square");
                    }
                    fixed::<EXACT>(a, b, &t, &want, &what);
                    fixed::<PAST>(a, b, &t, &want, &what);
                    fixed::<4200>(a, b, &t, &want, &what);
                }
            }
        }
    }
    run::<1, 2>(1, 1, 12_000);
    run::<3, 4>(2, 2, 12_100);
    run::<7, 8>(7, 1, 12_200);
    run::<11, 12>(7, 5, 12_300);
    run::<31, 32>(16, 16, 12_400);
    run::<63, 64>(33, 31, 12_500);
    run::<64, 65>(64, 1, 12_600);
    run::<136, 137>(100, 37, 12_700);
    run::<255, 256>(128, 128, 12_800);
    run::<511, 512>(255, 257, 12_900);
    run::<1199, 1200>(600, 600, 13_000);
}

// a - b as limbs, where a is the larger.
fn limbs_gap(a: &[u64], b: &[u64]) -> Option<Vec<u64>> {
    let mut borrow = false;
    let gap: Vec<u64> = a
        .iter()
        .zip(b)
        .map(|(&x, &y)| {
            let (d, b1) = x.overflowing_sub(y);
            let (d, b2) = d.overflowing_sub(borrow as u64);
            borrow = b1 | b2;
            d
        })
        .collect();
    (!borrow).then_some(gap)
}

// The NTT middle products on structured operands under every tuning. The band's coefficients are
// exact on either tier and on the pool, so every tuning gives the same bits, and the static one
// the dynamic one's wherever its guard holds the plan (schoolbook where it doesn't). Against the
// schoolbook middle product the comparison is by value, carry limbs and all, within the suite's
// bound for a middle product (n + 2 units of limb 1): on all ones the NTT's sits n - 2 of them
// above schoolbook's, as it did on the first NTT, where random operands agree in the carry.
#[test]
fn test_ntt_mid_mul_structured_operands_on_both_tiers() {
    fn close(got: &(Vec<u64>, (u64, u64)), want: &(Vec<u64>, (u64, u64)), what: &str) {
        let value = |r: &(Vec<u64>, (u64, u64))| [&r.0[..], &[r.1 .0, r.1 .1]].concat();
        let (got, want) = (value(got), value(want));
        let gap = limbs_gap(&got, &want)
            .or_else(|| limbs_gap(&want, &got))
            .unwrap();
        let bound = got.len() as u64;
        assert!(
            gap[2..].iter().all(|&l| l == 0) && gap[1] <= bound,
            "{what}: off schoolbook by {:x?}",
            &gap[..4.min(gap.len())]
        );
    }
    fn run<const N: usize>(n: usize, seed: u64) {
        let (longs, shorts) = (
            ntt_structured(2 * n - 1, seed),
            ntt_structured(n, seed + 10),
        );
        for (i, (kind_l, long)) in longs.iter().enumerate() {
            for (kind_s, short) in [&shorts[i], &shorts[(i + 1) % shorts.len()]] {
                let mut school = (vec![0; n], (0, 0));
                school.1 = mid_mul_buf(long, short, &mut school.0);
                let mut first: Option<(Vec<u64>, (u64, u64))> = None;
                for (name, t) in ntt_tunings() {
                    let what = format!("mid {n} {kind_l} by {kind_s}, {name}");
                    let mut got = (vec![0x5a5a; n], (0, 0));
                    got.1 = ntt_mid_mul_dyn_at(long, short, &mut got.0, &t);
                    close(&got, &school, &what);
                    assert_eq!(
                        &got,
                        first.get_or_insert_with(|| got.clone()),
                        "{what}: differs from one thread's"
                    );
                    let mut fixed = (vec![0x5a5a; n], (0, 0));
                    fixed.1 = ntt_mid_mul_static_at::<N>(long, short, &mut fixed.0, &t);
                    match static_mid_ntt_lens::<N>(n) {
                        Some(_) => {
                            assert_eq!(fixed, got, "{what}: static N = {N} differs from dynamic")
                        }
                        None => assert_eq!(
                            fixed, school,
                            "{what}: static N = {N} is schoolbook past its guard"
                        ),
                    }
                }
            }
        }
    }
    run::<8>(3, 14_000);
    run::<8>(4, 14_100);
    run::<16>(7, 14_200);
    run::<64>(33, 14_300);
    run::<128>(64, 14_400);
    run::<407>(205, 14_500);
    run::<640>(313, 14_600);
    run::<640>(600, 14_700);
}

// ─── Section 16: Karatsuba Static Entry Points ──────────────────────────────

#[test]
fn test_karatsuba_static_entries() {
    // karatsuba_entry_static
    for seed in 0u64..5 {
        let n = KARA_CUTOFF + 5 + seed as usize;
        let a = rand_nonzero_vec(n, seed + 8700);
        let b = rand_nonzero_vec(n, seed + 8800);
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_entry_static::<128>(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba_entry_static n={n} seed={seed}"),
        );
    }

    // karatsuba_sqr_entry_static
    for seed in 0u64..5 {
        let n = k::mul::karatsuba_sqr() + 3 + seed as usize;
        let a = rand_nonzero_vec(n, seed + 8900);
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_sqr_entry_static::<128>(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            &format!("karatsuba_sqr_entry_static n={n} seed={seed}"),
        );
    }
}

#[test]
fn test_karatsuba_static_fallback_scratch() {
    // Leaves (half + 1 limbs) past the live boundary recurse, so the scratch exceeds N while the
    // top level's cross term (2 half + 1) still fits it: the shape that took a separate cross
    // buffer until the static entries' scratch could pass N. The size comes from the boundary and N
    // from the sizes below, so any preset's table works.
    fn mul_at<const N: usize>(n: usize) {
        let (a, b) = (rand_nonzero_vec(n, 8950), rand_nonzero_vec(n, 8960));
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_entry_static::<N>(&a, &b, &mut out);
        let (exp_buf, exp_carry) = mul_ref_parts(&a, &b);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            "karatsuba static fallback scratch",
        );
    }
    fn sqr_at<const N: usize>(n: usize) {
        let a = rand_nonzero_vec(n, 8970);
        let mut out = vec![0u64; 2 * n - 1];
        let c = karatsuba_sqr_entry_static::<N>(&a, &mut out);
        let (exp_buf, exp_carry) = sqr_ref_parts(&a);
        assert_eq_result(
            &out,
            c,
            &exp_buf,
            exp_carry,
            "karatsuba sqr static fallback scratch",
        );
    }
    // The N of `SIZES` with 2 half + 1 <= N < scratch, and n <= N.
    const SIZES: [usize; 8] = [64, 96, 128, 192, 256, 384, 512, 768];
    let pick = |n: usize, scratch: usize| {
        let half = (n + 1) / 2;
        SIZES
            .into_iter()
            .find(|&cap| 2 * half + 1 <= cap && n <= cap && cap < scratch)
    };
    macro_rules! at {
        ($f:ident, $cap:expr, $n:expr) => {
            match $cap {
                64 => $f::<64>($n),
                96 => $f::<96>($n),
                128 => $f::<128>($n),
                192 => $f::<192>($n),
                256 => $f::<256>($n),
                384 => $f::<384>($n),
                512 => $f::<512>($n),
                _ => $f::<768>($n),
            }
        };
    }
    // The first sizes whose leaves are Karatsuba too and that some N separates.
    let (n, cap) = (8..700usize)
        .filter(|&n| !is_school((n + 1) / 2 + 1, (n + 1) / 2 + 1))
        .find_map(|n| Some((n, pick(n, find_karatsuba_scratch(n, n))?)))
        .expect("no product shape whose scratch passes an N that holds its cross term");
    at!(mul_at, cap, n);
    let (n, cap) = (2 * k::mul::karatsuba_sqr() + 8..1400)
        .find_map(|n| Some((n, pick(n, find_karatsuba_sqr_scratch_sz(n))?)))
        .expect("no square size whose scratch passes an N that holds its cross term");
    at!(sqr_at, cap, n);
}

// karatsuba_mul has no scratch-short fallback (2026-12-07): a scratch short of the need panics, so
// what is left here is a static guard of exactly the need on an unbalanced shape. The two cases
// a limb or two short (127 x 64 at N = 64, 197 x 64 at N = 81) went with the fallback.
#[test]
fn test_karatsuba_static_unbalanced_scratch_exact() {
    fn check<const N: usize>(l: usize, s: usize, seed: u64, label: &str) {
        assert!(s <= l / 2 + 1, "case must cut the long side alone");
        assert!(!is_school(l, s), "case must not use schoolbook");

        let long = rand_nonzero_vec(l, seed);
        let short = rand_nonzero_vec(s, seed + 1);
        let mut out = vec![0u64; l + s - 1];
        let carry = karatsuba_entry_static::<N>(&long, &short, &mut out);
        let (expected, expected_carry) = mul_ref_parts(&long, &short);
        assert_eq_result(&out, carry, &expected, expected_carry, label);
    }

    // The shapes sit just past the default boundary's unbalanced limit (s = 64), and the scratch
    // sizes below follow from that boundary. Under a preset with another `mul.kara` the N values
    // would no longer sit at the capacity edge, so the test runs only at the default.
    use crate::tuning::schema_types::DefaultValue;
    let DefaultValue::Table(default) = crate::tuning::knob("mul.kara").unwrap().default else {
        panic!()
    };
    if crate::tuning::get("mul.kara") != Some(crate::tuning::Value::Table(default.to_vec())) {
        return;
    }

    // karatsuba_entry_static::<N> has 2 N limbs of scratch, under what find_karatsuba_scratch asks
    // (168 here) and capped there. Exactly the need: no level runs short.
    assert_eq!(karatsuba_need(134, 64), 132);
    check::<66>(134, 64, 12_000, "static unbalanced, scratch exact");
}

// The most scratch any operands take in karatsuba_mul under the live `mul.kara`: every product a
// level can make (each of the cross product's sums carried or not), with no memo.
fn karatsuba_need(a: usize, b: usize) -> usize {
    let (l, s) = (a.max(b), a.min(b));
    if s <= 2 || is_school(l, s) {
        return 0;
    }
    let (split, cross) = karatsuba_split(l, s);
    let kids = if s > split {
        let (a1, b1) = (l - split, s - split);
        let b_long = split.max(b1);
        vec![
            (split, split),
            (a1, b1),
            (a1, b_long),
            (a1 + 1, b_long),
            (a1, b_long + 1),
            (a1 + 1, b_long + 1),
        ]
    } else {
        vec![(split, s), (l - split, s)]
    };
    cross
        + kids
            .into_iter()
            .map(|(x, y)| karatsuba_need(x, y))
            .max()
            .unwrap()
}

// find_karatsuba_scratch covers what any operands take under the live `mul.kara`, at every shape
// to 260 limbs in both orders. Until 2026-12-05 a schoolbook stand-in reserved nothing, which fell
// 55 limbs short at 107 x 55 on the default table, where 54 x 54 is Karatsuba and 55 x 54 is not.
#[test]
fn test_karatsuba_scratch_covers_need() {
    let mut kara = 0;
    for l in 3..=260 {
        for s in 1..=l {
            let need = karatsuba_need(l, s);
            assert!(
                find_karatsuba_scratch(l, s) >= need,
                "{l} x {s}: {need} needed"
            );
            assert!(
                find_karatsuba_scratch(s, l) >= need,
                "{s} x {l}: {need} needed"
            );
            kara += (need > 0) as usize;
        }
    }
    assert!(kara > 1000, "only {kara} Karatsuba shapes to 260 limbs");
}

// karatsuba_level_scratch covers what any operands take under every valid `mul.kara`: the need with
// every product of s >= 4 Karatsuba (a table can only make one schoolbook, which asks nothing), at
// every shape to 700 limbs and at shapes scattered to 2^22, within two limbs a level of it (a few
// more at the smallest shapes).
// karatsuba_mul has no scratch-short fallback, and a sizing read through the live table ran short
// on one of random_knobs' tables (rcp_static at N = 1024, 2026-12-08).
#[test]
fn test_karatsuba_scratch_covers_every_table() {
    use rand::{Rng, SeedableRng};
    use std::collections::HashMap;
    fn worst(a: usize, b: usize, memo: &mut HashMap<(usize, usize), usize>) -> usize {
        let (l, s) = (a.max(b), a.min(b));
        if s <= 3 {
            return 0;
        }
        if let Some(&n) = memo.get(&(l, s)) {
            return n;
        }
        let (split, cross) = karatsuba_split(l, s);
        let kids = if s > split {
            let (a1, b1) = (l - split, s - split);
            let b_long = split.max(b1);
            vec![
                (split, split),
                (a1, b1),
                (a1, b_long),
                (a1 + 1, b_long),
                (a1, b_long + 1),
                (a1 + 1, b_long + 1),
            ]
        } else {
            vec![(split, s), (l - split, s)]
        };
        let n = cross
            + kids
                .into_iter()
                .map(|(x, y)| worst(x, y, memo))
                .max()
                .unwrap();
        memo.insert((l, s), n);
        n
    }
    let mut rng = rand::rngs::StdRng::seed_from_u64(22_500);
    let mut shapes: Vec<(usize, usize)> = (4..=700)
        .flat_map(|l| (4..=l).map(move |s| (l, s)))
        .collect();
    shapes.extend((0..3000).map(|_| {
        let top = 1usize << rng.gen_range(3..23);
        let l = rng.gen_range(4..top);
        (l, rng.gen_range(4..=l))
    }));
    let mut memo = HashMap::new();
    for (l, s) in shapes {
        let (need, got) = (worst(l, s, &mut memo), karatsuba_level_scratch(l, s));
        let slack = 2 * (usize::BITS - l.leading_zeros()) as usize + 4;
        assert!(
            got >= need && got <= need + slack,
            "{l} x {s}: {got} limbs for a need of {need}"
        );
    }
}

// ─── Section 17b: Karatsuba Overflow Offset ─────────────────────────────────

// karatsuba_core subtracts z2's overflow limb (the product limb at z2.len()) from
// the cross term. It used to subtract it at buf_len(z2), which is lower whenever
// z2's top limb is zero, silently corrupting the product. Random operands almost
// never give a sub-product a zero top limb, so these engineer one.
#[test]
fn test_karatsuba_core_overflow_offset_zero_top() {
    for n in 19..=80 {
        for (ta, tb) in [
            (1u64 << 58, 1u64 << 58),
            (1 << 58, 3 << 50),
            (1 << 63, 1 << 63),
        ] {
            let mut a = vec![0u64; n];
            let mut b = vec![0u64; n];
            a[n - 1] = ta;
            b[n - 1] = tb;
            let (expected, exp_carry) = mul_ref_parts(&a, &b);
            let label = format!("n={n} tops=({ta:#x}, {tb:#x})");

            let mut out = vec![0u64; 2 * n - 1];
            let carry = mul_dyn(&a, &b, &mut out);
            assert_eq_result(
                &out,
                carry,
                &expected,
                exp_carry,
                &format!("mul_dyn {label}"),
            );

            let mut out = vec![0u64; 2 * n - 1];
            let carry = mul_static::<256>(&a, &b, &mut out);
            assert_eq_result(
                &out,
                carry,
                &expected,
                exp_carry,
                &format!("mul_static {label}"),
            );
        }
    }
}

// A real 151x151 pair (a series numerator and an rcp_dyn output, as multiplied by
// hi_mul_dyn inside ratio_to_fraction_dyn) whose recursion hits the overflow offset
// bug three levels down.
#[test]
fn test_karatsuba_structured_operands() {
    #[rustfmt::skip]
    const A: [u64; 151] = [
        0xf9c5d2359f895e80, 0xbfeb85e0df2f2382, 0x9f4cb777f133a92e, 0x31d989cce1c8b3b7,
        0xd9b99ece02d1085b, 0xaa750735a1cb4108, 0xdf3ff2571219c2ba, 0x01b0e20c1b7c45ba,
        0xd65f9516521ebc55, 0x3bb14d1fa8e36dd9, 0xfa2f86013b35da40, 0xa1e995576b69239f,
        0x115214722498fe63, 0x550db0b554e957d7, 0x659f9bde6a265ad6, 0xc47309814cc228e4,
        0xac2c9e3e4b0b4d81, 0xbc32d3f28b845c84, 0xfff239cc48fd553e, 0xbb419656e73e9bae,
        0xddca6ab6038bdae1, 0x1de29b87e62d337d, 0x7c3035c1b475854f, 0xf5b238c98ed6ff7d,
        0x787d70ec71b7ec31, 0x98e09206bd12be8a, 0xd7edf7c10f46e238, 0x491ef9019b09b7da,
        0x46eb8f34a3436c92, 0xe08e506a63c9524f, 0x74b5fc11929871c8, 0x7e96bb509ccb1d69,
        0x2fab0ca1c5dc6460, 0x75f4337e0752ad6b, 0x0518bcd027ab160d, 0x486b57201f452b99,
        0x6aabf3007db74683, 0x9c95aea6cc250fa0, 0xe45c25995b1c0374, 0x98b4323ffba007b1,
        0x9b765bf1663afc44, 0x23a482f91769925e, 0x545456701793739e, 0x27214ec58e63e466,
        0x2c3e097568ff58ca, 0xedfaa2c0fb3cc1f3, 0x0f30676e4c83857a, 0xd270c2936cc97281,
        0x1ed88a6221111e2a, 0x95fab255a940e8d2, 0x7da7d27a44f5be26, 0x42b5d17a8c33c9d8,
        0xd508cccc22c0e9fc, 0xf0c5599da2b03c39, 0xf35ee5ac1d773697, 0x9b46d18e4d1aebe1,
        0x85a05eba7266c39f, 0x605a2aab967e4eda, 0xdfae0b9e39b4b506, 0x440cfd5bf008eea7,
        0x735e9d853d85d9ee, 0xc1aaecf5118baebc, 0xa8cb32ebc0398409, 0x88b48e5912b42d62,
        0x12fd1814221c0439, 0xf544e792c616300a, 0x2950aff9ed6dc579, 0xa87ad8e9e455ec21,
        0x43d238a64f959966, 0x18b3b38e68903893, 0xacf14e507018793d, 0xb3ad17f642ea2ecd,
        0x8473fb9fcad98ef9, 0x3165d6af85d8eb2c, 0x859a7556eebba172, 0x5d95dcb06c1a0406,
        0xc92299a8e6acb18f, 0x3ec744010db33159, 0x260bae334257256b, 0x7371ddaf9267b72a,
        0x3ec1f7e990ef2ef6, 0x9b52aa9c0f51e592, 0x711c9da397fce966, 0xa656faad4d0467c5,
        0xc61d191f8a2c2f54, 0x898b4750c2e0522a, 0x63f3d20abedfe4ff, 0x76dbc21f29bd3959,
        0x9365fcb2e12c5336, 0xd5b5f77079dbefd3, 0x6bc8df5c4c5fe036, 0xac0e567a7503e736,
        0x0bfee1d101951892, 0xc0bfcf0c75c3b0c4, 0xd4428aa5e6a229df, 0x6c5fb9bf20e5cf5a,
        0x1069b83f8f710a06, 0x2cd82f077108c12b, 0xdf88164987a6b66d, 0x315e5c9967a73487,
        0x044ec9cc284ebb9a, 0xd278602e941ba44b, 0x23f802ea36e1144b, 0x214304817611b6fe,
        0x1e50e0092435b491, 0x0bb28ed4a5a3cc56, 0x67ec5619376e9ce4, 0x1d3edef9814fac71,
        0x9efc4c69235bc96c, 0x5069db30f0d0849e, 0x18b64dbe53ee24fe, 0x6c2730889accbeb4,
        0xba418f3b10406a0e, 0xcbe7ac78817af727, 0x821f2e4b92e37289, 0x47d765feb8088836,
        0x3d44428b7f3f7d3e, 0xe16d57cbcffeae77, 0x2ad54bc989a47de6, 0xfb6f40139f2afa24,
        0xb40255232c0db6ec, 0x6a5cacda5eae3d17, 0x958544d93870bec3, 0xd16bc09cc1481f26,
        0xf6bca7a55c38f04a, 0xd999688476ae442d, 0x3e384ccb2308b60c, 0x4ed5c27742d4f5c5,
        0x2b901375ab253996, 0x68c974727cb1ea85, 0x57133d2bf3a6632b, 0xe949e04c722fe1f4,
        0x85e7f2c8f7e88880, 0x9439703bff81efc0, 0xbab577cd728c67b7, 0x489bc3fb6815cd77,
        0x781e1321403e2c74, 0x40be3a10f20cfa92, 0x87e7eb41b466b101, 0xe3c1ddc044255816,
        0x993ea4b8ca78daaa, 0x61a38935eb96a3ee, 0x2ebdc7ef91e6d161, 0x40c08ef85260b34f,
        0x5db52d4e874341cb, 0x60c17539218dda7a, 0xcefcb85d142746c9, 0x7b08274021d72f86,
        0xef6169a5e475bfb1, 0xa3df4c061bccfd88, 0x00000000034fc67c,
    ];
    #[rustfmt::skip]
    const B: [u64; 151] = [
        0xc13958ce99bca870, 0x2cfd935e7f5ac8d4, 0x6730e958a4d8f2a3, 0x9ebb0e51099548cd,
        0xfc2896cb1be28a52, 0x516927fa56818f90, 0x32a2dc13423c2c0f, 0x9e7e5e614eb32554,
        0x00b2408373ee6594, 0xdecaf7264f60e7d5, 0xf2abf67fb9c0186b, 0x2bd8e61e2fab237b,
        0x8afecc7731316c3b, 0x2a2a3276810b4437, 0x01a63b0a38ff8f0e, 0xeea81b11e219c7a9,
        0x4255a67d595901c3, 0xc58f53e7f490aacf, 0x4cac68b401199bcd, 0x5f87b7a0218aa7b7,
        0xde74aeb992efad18, 0xcd6222650f8e53d9, 0x0ea600b78598424f, 0x9b5832809c972f58,
        0x5f79238dd2e0e88d, 0xa7324ce2ed372d88, 0x7c2d18d4c6990ae0, 0xeb57ce690c3723fb,
        0x3a165a49cdf71a66, 0x7ef867edbed99cea, 0x2a09b75734afb991, 0x9f24013d66eee9fe,
        0x8f898358266f4886, 0xaf2f14ee4ad00d7f, 0x4c78c5d8f08a9980, 0x047df4bba903fd00,
        0x70040869f1634763, 0x38679328d958f8bb, 0xf56d2cc02a34fd64, 0x0425b09dba74f910,
        0xb81708f09f9d0a49, 0xff84cf16a80c841d, 0xf1d5ed09e01cad5d, 0x710b0511653a8b99,
        0x2195adcd1b7d24c6, 0x4d154daac20bcc69, 0x6f1fa723ce8f3dfe, 0x0d4b2fa73c45507b,
        0xafa5d16979a48025, 0xd96e91209e0a232f, 0x399ad46c28d36eb1, 0x50b746ebfda6a5c2,
        0xbab391caa777d73f, 0xe7ca3c2e3d8b981c, 0x6c0232522627d062, 0x812331d0c31410cc,
        0x5059154c38383a38, 0x3631e09a9ef6d170, 0x6897f224334a2da1, 0x4741bffdab215caf,
        0x56d2ec0895966274, 0xaf2a283047d9ad1c, 0x77b98e70c7520e24, 0xa05cbb596d667657,
        0x5333083ccaf46fca, 0x0457411b2d8a702f, 0xd9f2d4929bcdbe56, 0xc5f3a38728ccdf5c,
        0x70726ddfd0aed392, 0x9d003fd58bc1b607, 0xe50053107f23fb82, 0x9875a9b476fa233b,
        0x878c632d4fa0abb5, 0xdaa6a43538b513af, 0x5c4f52a897b2215f, 0x719a1fa0621a5ef2,
        0x6b70bda27de5c177, 0x068f97ba15fa45ba, 0xecd672879878e84e, 0x6e91fa32c4a57d2d,
        0xf571df5171940435, 0x4464cec71536a5c1, 0x841507c477c45a55, 0x9082a40168eca465,
        0x5df27a19d5c4cfb2, 0xfce5661a46f8c7a6, 0x2a408ed16ef40600, 0xe7cb76b3020241b5,
        0x45804af18d239e72, 0xe660a82aeedcec47, 0x6ec265cc72fbb062, 0x8e0a56c474983c6f,
        0x5f6b4dd3f1808527, 0x1bc801c5610928de, 0xbdfd60fe6be557e3, 0x9de13b3e9feefd39,
        0x0e2321596354550c, 0x42965623a57c135d, 0x7cecb000041b9eb9, 0xc1a9aca0fd553bbe,
        0x4db1aee969ab76d7, 0x625795a56abe56d9, 0xe1b06e0013553470, 0x432d03f0a6ee7fb7,
        0xb3b550c20c60e8cf, 0xc8dabba553e659fb, 0x17b7de6ebbc213de, 0x1f603cf826bc961e,
        0xfd3e64cc07beeb0b, 0x670c3c0354c9c3b5, 0xb09a1d0015df3021, 0xf9a3ee905a97316c,
        0x9201749be20b957b, 0x5fb4be3848951190, 0x0952856252772629, 0x5e1159e9dff95f7e,
        0x48cff3014144195d, 0x3ad86f8a7af53600, 0x5610b013528f934f, 0xf601c274a493e190,
        0x092486f2ddd6123d, 0xc89dd152eaaa3839, 0x5f40dc97fff11227, 0x0da6ae1885eb560c,
        0x86f8c3c53b434aeb, 0x6c11ecbd61c5f4fc, 0x4712d93997ce0505, 0xac550bfe87283dbb,
        0xdcc8c0569bffe0a6, 0x764fad5cf81d96e9, 0xeda12dcdd3384cbd, 0x5f28e7dd7246efc2,
        0x4d964240eaf2804a, 0xe3ab2f1a5b67d2d3, 0xaa39d26270f7efc2, 0x234f2a8d22f9cd16,
        0x571c1665e0a2e370, 0xfe7aa9c5fb50b5e3, 0x158504cd156ac531, 0xf16cf0847a707789,
        0x804978df420ec974, 0xa6433cb48bed045c, 0xa97e806f2d369846, 0x704712c8d46d7cb3,
        0x4a86f33c2aa4901f, 0x2c918b54a2dc4b8b, 0xd25a41d53035661d, 0x8fb1ecd762de6b4a,
        0xac65b15cfb097eb8, 0x795888ab562e6f7b, 0x00001c628765ab75,
    ];

    let (expected, exp_carry) = mul_ref_parts(&A, &B);
    let mut out = vec![0u64; A.len() + B.len() - 1];
    let carry = mul_dyn(&A, &B, &mut out);
    assert_eq_result(
        &out,
        carry,
        &expected,
        exp_carry,
        "mul_dyn structured 151x151",
    );
    let mut out = vec![0u64; A.len() + B.len() - 1];
    let carry = karatsuba_entry_dyn(&A, &B, &mut out);
    assert_eq_result(
        &out,
        carry,
        &expected,
        exp_carry,
        "karatsuba_entry_dyn structured 151x151",
    );
}

// ─── Section 17c: Toom-3 ────────────────────────────────────────────────────

// The Toom-3 entries against schoolbook, into an exact output and into wider ones that start as
// garbage. The static entry's scratch is exactly what find_toom_3_scratch asks and is filled with
// a pattern in a debug build, so a sizing that runs short panics and a limb read before it is
// written shows.
fn check_toom_3(a: &[u64], b: &[u64], label: &str) {
    let n = a.len() + b.len() - 1;
    assert!(
        n + 3 <= 1300,
        "check_toom_3 runs the static entry at N = 1300"
    );
    let (want, want_c) = mul_ref_parts(a, b);
    for extra in [0usize, 1, 3] {
        let (mut expect, mut expect_c) = (want.clone(), want_c);
        if extra > 0 {
            expect.push(want_c);
            expect.resize(n + extra, 0);
            expect_c = 0;
        }
        let mut out = vec![0xdead_beef_u64; n + extra];
        let c = toom_3_entry_dyn(a, b, &mut out);
        assert_eq_result(
            &out,
            c,
            &expect,
            expect_c,
            &format!("toom_3 dyn {label} extra={extra}"),
        );
        let mut out = vec![0xdead_beef_u64; n + extra];
        let c = toom_3_entry_static::<1300>(a, b, &mut out);
        assert_eq_result(
            &out,
            c,
            &expect,
            expect_c,
            &format!("toom_3 static {label} extra={extra}"),
        );
    }
}

// Every Toom shape from the cut to 24 limbs past it (one Toom level over Karatsuba), and the
// balanced and near-balanced ones around three times it (where the level's products take a Toom
// level of their own); a third of them structured and both orders.
#[test]
fn test_toom_3_sweep_near_cut() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(91_000);
    let c = k::mul::toom3_leaf();
    let shapes = (c..=c + 24)
        .flat_map(|l| (c..=l).map(move |s| (l, s)))
        .chain((3 * c - 4..=3 * c + 4).flat_map(|l| [(l, l), (l, l - 1), (l, l - 3)]));
    for (l, s) in shapes {
        assert!(is_toom_3(l, s), "{l}x{s} must take a Toom level");
        if (l + s) % 3 == 0 {
            let (a, b) = (
                super::structured_vec(l, &mut rng),
                super::structured_vec(s, &mut rng),
            );
            check_toom_3(&a, &b, &format!("structured {l}x{s}"));
            check_toom_3(&b, &a, &format!("structured {s}x{l}"));
        } else {
            let seed = (l * 1000 + s) as u64;
            let (a, b) = (
                rand_nonzero_vec(l, seed),
                rand_nonzero_vec(s, seed + 500_000),
            );
            check_toom_3(&a, &b, &format!("random {l}x{s}"));
        }
    }
}

// The shapes where a Toom level changes variant (s at l / 2, l / 2 + 1, 2k, 2k + 1), on each
// length of a's last piece (k - 2, k - 1, k), with operands built piece by piece: every value at -1
// of either sign, sums that carry and sums that do not (so each evaluated product takes each of its
// shapes), the most each evaluation's top limb can hold, zero pieces and a power of two atop each
// piece. t = 1 puts a unit of c3 into the limb an exact output returns. At k from a third of the
// cut, the shapes that reach it; at k at the cut, every shape, its products Toom levels too.
#[test]
fn test_toom_3_variant_boundaries_worst_operands() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(92_000);
    const M: u64 = u64::MAX;
    // Pieces of k limbs from the bottom, each limb its piece's value; the top limb nonzero.
    fn pieces(len: usize, k: usize, p: [u64; 3]) -> Vec<u64> {
        let mut v: Vec<u64> = (0..len).map(|i| p[(i / k).min(2)]).collect();
        v[len - 1] |= 1;
        v
    }
    fn piece_tops(len: usize, k: usize) -> Vec<u64> {
        let mut v = vec![0; len];
        for i in [k - 1, 2 * k - 1, len - 1] {
            if i < len {
                v[i] = 1 << 63;
            }
        }
        v
    }
    let mut shapes = 0;
    let c = k::mul::toom3_leaf();
    for k in [c.div_ceil(3), c.div_ceil(2), c] {
        for l in [3 * k - 2, 3 * k - 1, 3 * k] {
            assert_eq!(l.div_ceil(3), k);
            let half = l / 2;
            for s in [
                k,
                half,
                half + 1,
                2 * k - 1,
                2 * k,
                2 * k + 1,
                2 * k + 2,
                l - 1,
                l,
            ] {
                if s > l || !is_toom_3(l, s) {
                    continue;
                }
                shapes += 1;
                let kinds = |n: usize, rng: &mut StdRng| {
                    vec![
                        pieces(n, k, [M, M, M]),
                        pieces(n, k, [0, M, 0]),
                        pieces(n, k, [M, 0, M]),
                        pieces(n, k, [0, 0, 0]),
                        piece_tops(n, k),
                        super::structured_vec(n, rng),
                    ]
                };
                let (aa, bb) = (kinds(l, &mut rng), kinds(s, &mut rng));
                for (i, a) in aa.iter().enumerate() {
                    for (j, b) in bb.iter().enumerate() {
                        check_toom_3(a, b, &format!("k={k} {l}x{s} kinds ({i}, {j})"));
                    }
                }
            }
        }
    }
    assert!(shapes > 30, "only {shapes} shapes");
}

// The entries at the GUESS cut, on each variant at the top level, against schoolbook.
#[test]
fn test_toom_3_entries_at_guess_cut() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(93_000);
    for (l, s) in [
        (200, 200),
        (301, 299),
        (450, 220),
        (500, 300),
        (700, 200),
        (700, 690),
    ] {
        assert!(is_toom_3(l, s), "{l}x{s} must take a Toom level");
        let operands = [
            (
                rand_nonzero_vec(l, l as u64),
                rand_nonzero_vec(s, s as u64 + 1),
            ),
            (vec![u64::MAX; l], vec![u64::MAX; s]),
            (
                super::structured_vec(l, &mut rng),
                super::structured_vec(s, &mut rng),
            ),
        ];
        for (a, b) in operands {
            let (want, want_c) = mul_ref_parts(&a, &b);
            let mut out = vec![0xdead_beef_u64; l + s - 1];
            let c = toom_3_entry_dyn(&a, &b, &mut out);
            assert_eq_result(&out, c, &want, want_c, &format!("toom_3_entry_dyn {l}x{s}"));
            let mut out = vec![0xdead_beef_u64; l + s - 1];
            let c = toom_3_entry_static::<1400>(&a, &b, &mut out);
            assert_eq_result(
                &out,
                c,
                &want,
                want_c,
                &format!("toom_3_entry_static {l}x{s}"),
            );
        }
    }
}

// The Toom-3 square's entries against schoolbook, as check_toom_3 holds the product's.
fn check_toom_3_sqr(a: &[u64], label: &str) {
    let n = 2 * a.len() - 1;
    assert!(
        n + 3 <= 1300,
        "check_toom_3_sqr runs the static entry at N = 1300"
    );
    let (want, want_c) = sqr_ref_parts(a);
    for extra in [0usize, 1, 3] {
        let (mut expect, mut expect_c) = (want.clone(), want_c);
        if extra > 0 {
            expect.push(want_c);
            expect.resize(n + extra, 0);
            expect_c = 0;
        }
        let mut out = vec![0xdead_beef_u64; n + extra];
        let c = toom_3_sqr_entry_dyn(a, &mut out);
        assert_eq_result(
            &out,
            c,
            &expect,
            expect_c,
            &format!("toom_3_sqr dyn {label} extra={extra}"),
        );
        let mut out = vec![0xdead_beef_u64; n + extra];
        let c = toom_3_sqr_entry_static::<1300>(a, &mut out);
        assert_eq_result(
            &out,
            c,
            &expect,
            expect_c,
            &format!("toom_3_sqr static {label} extra={extra}"),
        );
    }
}

// Every length from the cut to 40 past it (one Toom level over the Karatsuba square, each length of
// a2), and around three times it (where each of the five squares takes a Toom level or not by a
// limb): random, structured and all-ones operands.
#[test]
fn test_toom_3_sqr_sweep_near_cut() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(94_000);
    let c = k::mul::toom3_sqr_leaf();
    for n in (c..=c + 40).chain(3 * c - 6..=3 * c + 6) {
        assert!(is_toom_3_sqr(n), "{n} must take a Toom level");
        check_toom_3_sqr(
            &rand_nonzero_vec(n, n as u64 + 95_000),
            &format!("random {n}"),
        );
        check_toom_3_sqr(
            &super::structured_vec(n, &mut rng),
            &format!("structured {n}"),
        );
        check_toom_3_sqr(&vec![u64::MAX; n], &format!("all-ones {n}"));
    }
}

// Each length of a2 (k - 2, k - 1, k) at k a third of the cut (one Toom level) and at the cut (its
// squares Toom levels too), with x built piece by piece: t = a0 + a2 that carries and that does
// not, t under a1 and over it (a(-1)'s sign, which squares away), a1 zero (p1 = pm1), a2 of a
// single unit (vinf 1), the most each evaluation's top limb holds (a(2)'s 6 with all ones), and a
// power of two atop each piece.
#[test]
fn test_toom_3_sqr_worst_operands() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(96_000);
    const M: u64 = u64::MAX;
    fn pieces(len: usize, k: usize, p: [u64; 3]) -> Vec<u64> {
        let mut v: Vec<u64> = (0..len).map(|i| p[(i / k).min(2)]).collect();
        v[len - 1] |= 1;
        v
    }
    let c = k::mul::toom3_sqr_leaf();
    let mut lengths = 0;
    for k in [c.div_ceil(3), c] {
        for n in [3 * k - 2, 3 * k - 1, 3 * k] {
            if !is_toom_3_sqr(n) {
                continue;
            }
            assert_eq!(n.div_ceil(3), k);
            lengths += 1;
            let mut tops = vec![0; n];
            for i in [k - 1, 2 * k - 1, n - 1] {
                tops[i] = 1 << 63;
            }
            let kinds = [
                pieces(n, k, [M, M, M]),
                pieces(n, k, [0, M, 0]),
                pieces(n, k, [M, 0, M]),
                pieces(n, k, [M, M, 0]),
                pieces(n, k, [0, 0, 0]),
                tops,
                super::structured_vec(n, &mut rng),
            ];
            for (i, a) in kinds.iter().enumerate() {
                check_toom_3_sqr(a, &format!("k={k} n={n} kind {i}"));
            }
        }
    }
    assert!(lengths >= 4, "only {lengths} lengths");
}

// The square's entries agree with the product's on the same operand at the cut and past it.
#[test]
fn test_toom_3_sqr_equals_toom_3_mul() {
    for n in [k::mul::toom3_sqr_leaf(), 301, 450, 640] {
        let a = rand_nonzero_vec(n, n as u64 + 97_000);
        let mut sq = vec![0; 2 * n - 1];
        let c_sq = toom_3_sqr_entry_dyn(&a, &mut sq);
        let mut pr = vec![0; 2 * n - 1];
        let c_pr = toom_3_entry_dyn(&a, &a, &mut pr);
        assert_eq_result(
            &sq,
            c_sq,
            &pr,
            c_pr,
            &format!("toom_3 square against product {n}"),
        );
    }
}

// ─── Section 18: hi_mul_static Above Cutoff ─────────────────────────────────

#[test]
fn test_hi_mul_static_split_matches_dyn() {
    const N: usize = 1 + max_usize(
        resolved::mul_floors::DYN_PARTIAL_MUL,
        resolved::mul_floors::STATIC_PARTIAL_MUL,
    );
    for seed in 0u64..5 {
        let a = rand_nonzero_vec(N, seed + 9_700);
        let b = rand_nonzero_vec(N, seed + 9_800);

        let mut out_dyn = vec![0u64; N];
        let c_dyn = hi_mul_dyn(&a, &b, &mut out_dyn);

        let mut out_static = vec![0u64; N];
        let c_static = hi_mul_static::<N>(&a, &b, &mut out_static);

        assert_eq_result(
            &out_static,
            c_static,
            &out_dyn,
            c_dyn,
            &format!("hi_mul_static split seed={seed}"),
        );

        let expected = hi_mul_ref(&a, &b, N);
        assert_approx_buf(
            &out_static,
            &expected,
            &format!("hi_mul_static split vs exact seed={seed}"),
        );
    }
}

#[test]
fn test_hi_sqr_static_split_matches_dyn() {
    const N: usize = 1 + max_usize(
        resolved::mul_floors::DYN_PARTIAL_SQR,
        resolved::mul_floors::STATIC_PARTIAL_SQR,
    );
    for seed in 0u64..5 {
        let a = rand_nonzero_vec(N, seed + 9_900);

        let mut out_dyn = vec![0u64; N];
        let c_dyn = hi_sqr_dyn(&a, &mut out_dyn);

        let mut out_static = vec![0u64; N];
        let c_static = hi_sqr_static::<N>(&a, &mut out_static);

        assert_eq_result(
            &out_static,
            c_static,
            &out_dyn,
            c_dyn,
            &format!("hi_sqr_static split seed={seed}"),
        );

        let expected = hi_sqr_ref(&a, N);
        assert_approx_buf(
            &out_static,
            &expected,
            &format!("hi_sqr_static split vs exact seed={seed}"),
        );
    }
}

// ─── Section 19: Scratch Size + Cost/Dispatch Helpers ────────────────────────

#[test]
fn test_find_scratch_sizes() {
    // find_karatsuba_scratch: various dispatch arms
    // Prim/Prim2/School: should return 0
    assert_eq!(find_karatsuba_scratch(5, 1), 0); // Prim
    assert_eq!(find_karatsuba_scratch(5, 2), 0); // Prim2
    assert_eq!(find_karatsuba_scratch(10, 5), 0); // School

    // Chunking and Recurse, at the live boundary: should return > 0
    let (_, s) = flat_branch();
    let chunk_sz = find_karatsuba_scratch(4 * (s + 1), s + 1);
    assert!(chunk_sz > 0, "chunking scratch should be > 0");

    let (l, _, s_kara) = curved_boundary();
    let recurse_sz = find_karatsuba_scratch(l, s_kara);
    assert!(recurse_sz > 0, "recurse scratch should be > 0");

    // find_karatsuba_sqr_scratch_sz
    assert_eq!(find_karatsuba_sqr_scratch_sz(5), 0);
    let mut saw_zero = false;
    let mut saw_pos = false;
    for n in 6..=400 {
        let got = find_karatsuba_sqr_scratch_sz(n);
        let expect_zero = match crate::tuning::table::pick1(k::mul::sqr_small(), n as u64) {
            0 => true,
            3 => n <= k::mul::karatsuba_sqr(),
            _ => false,
        };
        if expect_zero {
            assert_eq!(got, 0, "sqr scratch should be 0 when schoolbook at n={n}");
            saw_zero = true;
        } else {
            assert!(got > 0, "sqr scratch should be > 0 when recursive at n={n}");
            saw_pos = true;
        }
    }
    assert!(saw_zero && saw_pos);
}

#[test]
fn test_dispatch_cost_helpers() {
    const LOG_2_3: f64 = 1.584962501;
    let std_chunking = |l: usize, s: usize| (l as f64) * (s as f64).powf(LOG_2_3 - 1.0);
    let std_kara = |l: usize, s: usize| (l as f64).powf(LOG_2_3) - ((l - s) as f64).powf(LOG_2_3);

    // fft_cost, chunking_karatsuba_cost, karatsuba_cost should return positive values
    assert!(fft_cost(50, 30) > 0.0);
    assert!(fft_cost(1000, 500) > 0.0);
    assert!(chunking_karatsuba_cost(100, 30) > 0.0);
    assert!(karatsuba_cost(100, 60) > 0.0);

    // Within the quick power's own error (16 bits), which Karatsuba's difference of two is
    // measured against.
    for (l, s) in [(100, 30), (100, 60), (5000, 4999), (70_000, 3), (64, 64)] {
        let (own, std) = (chunking_karatsuba_cost(l, s), std_chunking(l, s));
        assert!(
            (own - std).abs() <= 2e-5 * std,
            "chunking {l} x {s}: {own} for {std}"
        );
        let (own, std) = (karatsuba_cost(l, s), std_kara(l, s));
        let scale = (l as f64).powf(LOG_2_3);
        assert!(
            (own - std).abs() <= 6e-5 * scale,
            "{l} x {s}: {own} for {std}"
        );
    }
    // And the difference itself keeps its size where the two powers are a few limbs apart (the
    // quick power is a smooth polynomial: its error moves slowly with its argument), across a
    // power of two as well.
    for l in (40..70_000)
        .step_by(7)
        .chain(4090..4102)
        .chain((1 << 20) - 3..(1 << 20) + 4)
    {
        for s in 1..=3 {
            let (own, std) = (karatsuba_cost(l, s), std_kara(l, s));
            assert!(
                (own - std).abs() <= 0.005 * std,
                "{l} x {s}: {own} for {std}"
            );
        }
    }
}

// Multiplication-stack neural-network dispatchers (`mul_pick`, `mul_static_pick`, `mid_pick`,
// `mid_static_pick`, `bnm1_pick`): verify pre-NN floors, input features, calm pool avoidance,
// forced biases across all ways (including Toom-3, FFT, NTT, and GPU preference), and bootstrap
// defaults.
// Networks that name schoolbook, Karatsuba or Toom-3 whatever the size, as a tuned one may past the
// sizes it was timed at: from STATIC_TRANSFORMS_FROM up the static dispatchers take a transform.
#[test]
fn test_static_dispatch_takes_a_transform_at_large_sizes() {
    use crate::utils::net::len;
    let from = STATIC_TRANSFORMS_FROM;
    let always = |(i, h, o): (u16, u16, u16), way: usize| -> Vec<f32> {
        let (i, h, o) = (i as usize, h as usize, o as usize);
        let mut w = vec![0.0f32; len(i, h, o)];
        w[i * h + h + h * o + way] = 1.0;
        w
    };
    let transform = |d| matches!(d, StaticDispatch::FFT | StaticDispatch::NTT);
    for way in 0..3 {
        let net = always(crate::tuning::schema::MUL_STATIC_NET, way);
        let kn = MulStaticPickKnobs {
            net: &net,
            ..MulStaticPickKnobs::read()
        };
        assert!(!transform(static_mul_pick_at(
            from - 1,
            from - 1,
            false,
            &kn
        )));
        for s in [from, 5000, 15_810, 20_000, 1 << 20] {
            for l in [s, s + 1, 3 * s, 40 * s] {
                let d = static_mul_pick_at(l, s, false, &kn);
                assert!(transform(d), "way {way}: {l}x{s} took {d:?}");
            }
            let d = static_mul_pick_at(s, s, true, &kn);
            assert!(transform(d), "way {way}: square of {s} took {d:?}");
        }
    }
    let net = always(crate::tuning::schema::MID_STATIC_NET, 0);
    let kn = MidStaticPickKnobs {
        floor: 64,
        net: &net,
    };
    assert_eq!(mid_static_pick_at::<65536>(from - 1, &kn), MidPick::School);
    for s in [from, 4096, 5000, FFT_MID_16BIT_CUTOFF + 1, 20_000] {
        assert_ne!(mid_static_pick_at::<65536>(s, &kn), MidPick::School, "{s}");
    }
    // Schoolbook still takes what an N too small for either transform leaves.
    assert_eq!(mid_static_pick_at::<64>(from, &kn), MidPick::School);
}

#[test]
fn test_mul_stack_pick_networks() {
    use crate::utils::net::{len, octave, plog2};
    let bias_net = |i: usize, h: usize, o: usize, biases: &[f32]| -> Vec<f32> {
        let mut w = vec![0.0f32; len(i, h, o)];
        let b = i * h + h + h * o;
        w[b..b + biases.len()].copy_from_slice(biases);
        w
    };

    // 1. Dynamic mul_pick: pre-NN table, calm pool avoidance, forced 5-way logits, GPU boost, bootstrap.
    let kn = MulPickKnobs::read();
    assert_eq!(dyn_dispatch_at(500, 1, &kn), MulDynDispatch::Prim);
    assert_eq!(dyn_dispatch_at(500, 2, &kn), MulDynDispatch::Prim2);
    assert_eq!(dyn_dispatch_at(8, 8, &kn), MulDynDispatch::School);

    let calm_kn = MulPickKnobs {
        fft_calm: 50_000,
        ntt_calm: 50_000,
        gpu_from: None,
        ..kn
    };
    let x = mul_net_inputs(200, 150, false, &calm_kn, || {
        panic!("small product must not wake pool")
    });
    assert_eq!(x[0], plog2(200));
    assert_eq!(x[1], plog2(150));
    assert_eq!(x[2], plog2(350));
    assert_eq!(x[3], 150.0 / 200.0);
    assert_eq!(x[4], 0.0);
    assert_eq!(x[5], 1.0);
    assert_eq!(x[6], 0.0);
    assert_eq!(x[7], octave(200));
    assert_eq!(x[8], octave(350));
    assert_eq!(x[9..13], [0.0; 4]);
    assert_eq!(x[14], 0.0);

    // Forced 5-way preferences (School=0, Kara=1, Toom3=2, FFT=3, NTT=4).
    let (mi, mh, mo) = crate::tuning::schema::MUL_NET;
    let prefer_toom = bias_net(
        mi as usize,
        mh as usize,
        mo as usize,
        &[0.0, 1.0, 5.0, 2.0, 1.5],
    );
    let prefer_fft = bias_net(
        mi as usize,
        mh as usize,
        mo as usize,
        &[0.0, 1.0, 2.0, 5.0, 3.0],
    );
    let prefer_ntt = bias_net(
        mi as usize,
        mh as usize,
        mo as usize,
        &[0.0, 1.0, 2.0, 3.0, 5.0],
    );
    assert_eq!(
        dyn_dispatch_at(
            240,
            240,
            &MulPickKnobs {
                net: &prefer_toom,
                ..kn
            }
        ),
        MulDynDispatch::Toom3
    );
    assert_eq!(
        dyn_dispatch_at(
            240,
            240,
            &MulPickKnobs {
                net: &prefer_fft,
                ..kn
            }
        ),
        MulDynDispatch::FFT
    );
    assert_eq!(
        dyn_dispatch_at(
            240,
            240,
            &MulPickKnobs {
                net: &prefer_ntt,
                ..kn
            }
        ),
        MulDynDispatch::NTT
    );
    // Past FFT limit, FFT is masked out -> prefer_fft falls through to NTT.
    let past_fft = if matches!(FFT_VERIFICATION, FftVerification::Exact) {
        FftProduct::MAX_CHECKED_SQUARE_LIMBS + 1
    } else {
        FftProduct::MAX_VERIFIABLE_SQUARE_LIMBS + 1
    };
    assert!(!fft_product_allowed(past_fft, past_fft));
    assert_eq!(
        dyn_dispatch_at(
            past_fft,
            past_fft,
            &MulPickKnobs {
                net: &prefer_fft,
                ..kn
            }
        ),
        MulDynDispatch::NTT
    );
    // GPU input wiring: gpu_from sets gpu_can (x[6]) and wakes threads; a GPU-preferring net
    // flips 5000x5000 from FFT to NTT only when gpu_from triggers at matching thread count.
    let mut gpu_pref = vec![0.0f32; len(mi as usize, mh as usize, mo as usize)];
    // Hidden unit 0 copies x[6] (gpu_can); output logits: FFT bias +1.0, NTT weight +4.0 on h[0].
    gpu_pref[6 * mh as usize] = 1.0;
    let w2 = mi as usize * mh as usize + mh as usize;
    gpu_pref[w2 + 4] = 4.0;
    let b2 = w2 + mh as usize * mo as usize;
    gpu_pref[b2 + 3] = 1.0;
    let gpu_kn = MulPickKnobs {
        gpu_from: Some(4096),
        ntt_threads: 4,
        net: &gpu_pref,
        ..kn
    };
    let gx = mul_net_inputs(5000, 5000, false, &gpu_kn, || 4);
    assert_eq!(gx[6], 1.0);
    assert_eq!(gx[14], plog2(4));
    assert_eq!(
        dyn_mul_pick_at(5000, 5000, false, &gpu_kn, || 4),
        MulDynDispatch::NTT
    );
    assert_eq!(
        dyn_mul_pick_at(
            5000,
            5000,
            false,
            &MulPickKnobs {
                gpu_from: None,
                ..gpu_kn
            },
            || 4
        ),
        MulDynDispatch::FFT
    );

    // Trained CPU default networks (independent of any local preset): sub-quadratic small,
    // FFT at 1000x1000, NTT past FFT reach, and schoolbook -> FFT for squares.
    let default_net = |path: &str| match crate::tuning::knob(path).unwrap().default {
        crate::tuning::schema_types::DefaultValue::Net(w) => w,
        _ => panic!("{path} is not a net"),
    };
    let def_dyn = MulPickKnobs {
        net: default_net("mul_pick.net"),
        ..kn
    };
    // Trained CPU default networks: Schoolbook when tiny, never NTT at 80x80 (SIMD strips or
    // FFT can beat Karatsuba/Toom-3 directly on M1), FFT at 1000x1000, NTT past FFT reach.
    assert_eq!(dyn_dispatch_at(20, 20, &def_dyn), MulDynDispatch::School);
    assert_ne!(dyn_dispatch_at(80, 80, &def_dyn), MulDynDispatch::NTT);
    assert_eq!(dyn_dispatch_at(1000, 1000, &def_dyn), MulDynDispatch::FFT);
    assert_eq!(
        dyn_dispatch_at(past_fft, past_fft, &def_dyn),
        MulDynDispatch::NTT
    );
    assert_eq!(dyn_dispatch(past_fft, past_fft), MulDynDispatch::NTT);
    assert_eq!(dyn_sqr_dispatch_at(20, &def_dyn), MulDynDispatch::School);
    assert_eq!(dyn_sqr_dispatch_at(1000, &def_dyn), MulDynDispatch::FFT);

    // 2. Static mul_static_pick (pure core): forced 5-way logits and trained default sanity.
    let skn = MulStaticPickKnobs::read();
    let (si, sh, so) = crate::tuning::schema::MUL_STATIC_NET;
    let st_prefer_kara = bias_net(
        si as usize,
        sh as usize,
        so as usize,
        &[0.0, 5.0, 1.0, 2.0, 1.5],
    );
    let st_prefer_toom = bias_net(
        si as usize,
        sh as usize,
        so as usize,
        &[0.0, 1.0, 5.0, 2.0, 1.5],
    );
    let st_prefer_fft = bias_net(
        si as usize,
        sh as usize,
        so as usize,
        &[0.0, 1.0, 2.0, 5.0, 3.0],
    );
    let st_prefer_ntt = bias_net(
        si as usize,
        sh as usize,
        so as usize,
        &[0.0, 1.0, 2.0, 3.0, 5.0],
    );
    assert_eq!(
        static_dispatch_at(
            240,
            240,
            &MulStaticPickKnobs {
                net: &st_prefer_kara,
                ..skn
            }
        ),
        StaticDispatch::Karatsuba
    );
    assert_eq!(
        static_dispatch_at(
            240,
            240,
            &MulStaticPickKnobs {
                net: &st_prefer_toom,
                ..skn
            }
        ),
        StaticDispatch::Toom3
    );
    assert_eq!(
        static_dispatch_at(
            240,
            240,
            &MulStaticPickKnobs {
                net: &st_prefer_fft,
                ..skn
            }
        ),
        StaticDispatch::FFT
    );
    assert_eq!(
        static_dispatch_at(
            240,
            240,
            &MulStaticPickKnobs {
                net: &st_prefer_ntt,
                ..skn
            }
        ),
        StaticDispatch::NTT
    );
    assert_eq!(
        static_dispatch_at(
            past_fft,
            past_fft,
            &MulStaticPickKnobs {
                net: &st_prefer_fft,
                ..skn
            }
        ),
        StaticDispatch::NTT
    );
    let def_static = MulStaticPickKnobs {
        net: default_net("mul_static_pick.net"),
        ..skn
    };
    assert_eq!(
        static_dispatch_at(20, 20, &def_static),
        StaticDispatch::School
    );
    assert_ne!(static_dispatch_at(80, 80, &def_static), StaticDispatch::NTT);
    assert_eq!(
        static_dispatch_at(1000, 1000, &def_static),
        StaticDispatch::FFT
    );
    assert_eq!(
        static_dispatch_at(past_fft, past_fft, &def_static),
        StaticDispatch::NTT
    );
    assert_eq!(static_dispatch(past_fft, past_fft), StaticDispatch::NTT);
    assert_eq!(
        static_sqr_dispatch_at(20, &def_static),
        StaticDispatch::School
    );
    assert_eq!(
        static_sqr_dispatch_at(1000, &def_static),
        StaticDispatch::FFT
    );

    // 3. Dynamic & static mid_pick: floor, School, FFT, NTT.
    assert_eq!(dyn_mid_dispatch(40), MidPick::School);
    assert_eq!(dyn_mid_dispatch(200), MidPick::Fft);
    assert_eq!(dyn_mid_dispatch(FFT_MID_16BIT_CUTOFF + 1), MidPick::Ntt);
    assert_eq!(static_mid_dispatch::<2048>(40), MidPick::School);
    assert_eq!(static_mid_dispatch::<2048>(200), MidPick::Fft);
    let (msi, msh, mso) = crate::tuning::schema::MID_STATIC_NET;
    let mid_pref_ntt = bias_net(msi as usize, msh as usize, mso as usize, &[0.0, 1.0, 5.0]);
    assert_eq!(
        mid_static_pick_at::<2048>(
            200,
            &MidStaticPickKnobs {
                floor: 64,
                net: &mid_pref_ntt
            }
        ),
        MidPick::Ntt
    );

    // 4. Dynamic bnm1_pick: floor, SqrFold, CyclicFft, CyclicNtt.
    let below_bnm1 = k::mul_floors::bnm1_floor().saturating_sub(1).max(1);
    assert_eq!(
        bnm1_pick(below_bnm1, bnm1_size(below_bnm1)),
        Bnm1Pick::SqrFold
    );
    assert_eq!(
        bnm1_pick_at(
            1000,
            bnm1_size(1000),
            &Bnm1PickKnobs {
                floor: 64,
                net: default_net("bnm1_pick.net"),
                ..Bnm1PickKnobs::read()
            },
            || 1
        ),
        Bnm1Pick::CyclicFft
    );
    let past_bnm1 = bnm1_size(FFT_BNM1_16BIT_CUTOFF + 1);
    assert_eq!(
        bnm1_pick(FFT_BNM1_16BIT_CUTOFF, past_bnm1),
        Bnm1Pick::CyclicNtt
    );
}

// ─── Section 9: bigbits-fft soundness, verification & NTT fallback ──────────

// Whether two middle products agree by value, apart from their lowest two limbs. Comparing limbs
// would flag a tiny difference that carries across a run of ones.
fn mid_values_agree(a: &[u64], ac: (u64, u64), b: &[u64], bc: (u64, u64)) -> bool {
    let wide = |x: &[u64], c: (u64, u64)| {
        let mut v = x.to_vec();
        v.extend([c.0, c.1]);
        v
    };
    let (a, b) = (wide(a, ac), wide(b, bc));
    let significant = |x: &[u64], y: &[u64]| {
        let mut d = x.to_vec();
        crate::utils::utils::sub_buf(&mut d, y);
        d.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1)
    };
    significant(&a, &b).min(significant(&b, &a)) <= 2
}

// Past bigbits-fft's guaranteed / checked / verifiable reach, `fft_entry*`, `fft_sqr_entry*`,
// `fft_mid_mul*`, and `fft_sqr_mod_bnm1*` reroute transparently to the NTT (incrementing
// `fft_reroutes()`) and produce exact results on both random and worst-case operands.
#[test]
fn test_fft_unproven_and_past_limit_reroute_to_ntt_exact() {
    use super::verify::{verify_mul, verify_sqr};
    use crate::utils::utils::fold_mod_bnm1;
    use rand::SeedableRng;
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xf1f1);

    // Worst-case operands past the checked square limit (15,809): in Exact mode `Product::new`
    // refuses immediately and reroutes to NTT; in `fft-verify-*` mode `Product` verifies and
    // succeeds or reroutes cleanly on `Unproven`. Either way, exact.
    let n_past_checked = FftProduct::MAX_CHECKED_SQUARE_LIMBS + 100;
    let before = fft_reroutes();
    let a = super::fft_worst_operand(0, n_past_checked, &mut rng);
    let mut got = vec![0u64; 2 * n_past_checked];
    let (body, top) = got.split_at_mut(2 * n_past_checked - 1);
    top[0] = fft_sqr_entry(&a, body);
    assert!(verify_sqr(&a, &got), "fft_sqr_entry past checked limit");
    if matches!(FFT_VERIFICATION, FftVerification::Exact) {
        assert!(
            fft_reroutes() > before,
            "Exact build must reroute past checked limit"
        );
    }

    // Worst-case operands inside the checked zone (above guaranteed 4,096) where structured
    // digits trigger `Unproven` or pass the formal check — both dyn and static exact.
    let n_checked = FftProduct::MAX_SQUARE_LIMBS + 1024;
    let a = super::fft_worst_operand(0, n_checked, &mut rng);
    let b = super::fft_worst_operand(1, n_checked, &mut rng);
    let mut prod_d = vec![0u64; 2 * n_checked];
    let (body, top) = prod_d.split_at_mut(2 * n_checked - 1);
    top[0] = fft_entry(&a, &b, body);
    assert!(verify_mul(&a, &b, &prod_d), "fft_entry_dyn in checked zone");

    // Static `no_std` FFT in the checked zone on a large stack thread.
    let a_cl = a.clone();
    let b_cl = b.clone();
    let prod_s = std::thread::Builder::new()
        .stack_size(64 << 20)
        .spawn(move || {
            let mut out = vec![0u64; 2 * a_cl.len()];
            let (body, top) = out.split_at_mut(2 * a_cl.len() - 1);
            top[0] = fft_entry_static::<16384>(&a_cl, &b_cl, body);
            out
        })
        .unwrap()
        .join()
        .unwrap();
    assert_eq!(
        prod_s, prod_d,
        "fft_entry_static matches dyn in checked zone"
    );

    // Middle product past `FFT_MID_16BIT_CUTOFF` always reroutes to NTT and agrees.
    let before = fft_reroutes();
    let n_mid = FFT_MID_16BIT_CUTOFF + 5;
    let long = super::fft_worst_operand(2, 2 * n_mid - 1, &mut rng);
    let short = super::fft_worst_operand(2, n_mid, &mut rng);
    let (mut got, mut exact) = (vec![0u64; n_mid], vec![0u64; n_mid]);
    let carry = fft_mid_mul(&long, &short, &mut got);
    let exact_carry = ntt_mid_mul_dyn(&long, &short, &mut exact);
    assert!(mid_values_agree(&got, carry, &exact, exact_carry));
    assert!(
        fft_reroutes() > before,
        "mid past checked limit must reroute"
    );

    // Cyclic square past `FFT_BNM1_16BIT_CUTOFF` always reroutes and agrees.
    let before = fft_reroutes();
    let m_past = bnm1_size(FFT_BNM1_16BIT_CUTOFF + 1);
    let cyc_a = super::fft_worst_operand(2, FFT_BNM1_16BIT_CUTOFF, &mut rng);
    let mut full = vec![0u64; 2 * cyc_a.len()];
    let (body, top) = full.split_at_mut(2 * cyc_a.len() - 1);
    top[0] = ntt_sqr_entry_dyn(&cyc_a, body);
    let mut exact = vec![0u64; m_past];
    fold_mod_bnm1(&full, &mut exact);
    let mut got = vec![0u64; m_past];
    fft_sqr_mod_bnm1(&cyc_a, &mut got);
    assert_eq!(got, exact, "cyclic square past checked limit");
    assert!(
        fft_reroutes() > before,
        "cyclic past checked limit must reroute"
    );
}

// The dynamic dispatchers on a worst-case and a random operand around bigbits-fft's guaranteed
// and checked boundaries (and mid/cyclic cutoffs): exact every time.
#[test]
fn test_dyn_dispatch_exact_around_fft_limits() {
    use super::fft_worst_operand as worst;
    use super::verify::{verify_mul, verify_sqr};
    use crate::utils::utils::fold_mod_bnm1;
    use rand::{Rng, SeedableRng};
    let mut rng = rand::rngs::StdRng::seed_from_u64(0xd15b);
    let operand = |kind: usize, len: usize, rng: &mut rand::rngs::StdRng| match kind {
        5 => rand_nonzero_vec(len, rng.gen()),
        k => worst(k, len, rng),
    };
    let both: &[usize] = &[0, 5];
    for (n, kinds) in [
        (FftProduct::MAX_SQUARE_LIMBS, both),
        (FftProduct::MAX_SQUARE_LIMBS + 1, both),
        (FftProduct::MAX_CHECKED_SQUARE_LIMBS, both),
        (FftProduct::MAX_CHECKED_SQUARE_LIMBS + 1, both),
    ] {
        for &kind in kinds {
            let a = operand(kind, n, &mut rng);
            let mut got = vec![0u64; 2 * n];
            sqr_dyn(&a, &mut got);
            assert!(verify_sqr(&a, &got), "sqr_dyn n={n} kind {kind}");
        }
    }
    for ((l, s), kinds) in [
        (
            (FftProduct::MAX_SQUARE_LIMBS, FftProduct::MAX_SQUARE_LIMBS),
            both,
        ),
        (
            (
                FftProduct::MAX_CHECKED_SQUARE_LIMBS,
                FftProduct::MAX_CHECKED_SQUARE_LIMBS,
            ),
            both,
        ),
        (
            (
                FftProduct::MAX_CHECKED_SQUARE_LIMBS + 1,
                FftProduct::MAX_CHECKED_SQUARE_LIMBS + 1,
            ),
            both,
        ),
    ] {
        for &kind in kinds {
            let (a, b) = (operand(kind, l, &mut rng), operand(kind, s, &mut rng));
            let mut got = vec![0u64; l + s];
            mul_dyn(&a, &b, &mut got);
            assert!(verify_mul(&a, &b, &got), "mul_dyn {l} x {s} kind {kind}");
        }
    }
    for n in [FFT_MID_16BIT_CUTOFF, FFT_MID_16BIT_CUTOFF + 1] {
        for kind in [2, 5] {
            let (long, short) = (
                operand(kind, 2 * n - 1, &mut rng),
                operand(kind, n, &mut rng),
            );
            let (mut got, mut exact) = (vec![0u64; n], vec![0u64; n]);
            let carry = mid_mul_dyn(&long, &short, &mut got);
            let exact_carry = ntt_mid_mul_dyn(&long, &short, &mut exact);
            assert!(
                mid_values_agree(&got, carry, &exact, exact_carry),
                "mid_mul_dyn n={n} kind {kind}"
            );
        }
    }
    // The cyclic square at its limit and the next modulus (NTT cyclic past FFT_BNM1_16BIT_CUTOFF).
    let m = FFT_BNM1_16BIT_CUTOFF;
    for (len, m) in [(m - 1, m), (m, bnm1_size(m + 1))] {
        for kind in [2, 5] {
            let a = operand(kind, len, &mut rng);
            let mut sq = vec![0u64; 2 * len];
            sq[2 * len - 1] = ntt_sqr_entry_dyn(&a, &mut sq[..2 * len - 1]);
            let mut exact = vec![0u64; m];
            fold_mod_bnm1(&sq, &mut exact);
            let mut got = vec![0u64; m];
            sqr_mod_bnm1_dyn(&a, &mut got);
            assert!(got == exact, "sqr_mod_bnm1_dyn len={len} m={m} kind {kind}");
        }
    }
}

#[test]
fn test_karatsuba_mul_prim_dispatch_ignores_stale_out_tail() {
    // karatsuba_mul's Prim/Prim2 dispatch used to call mul_prim/mul_prim2 on
    // the FULL out slice, even when out is wider than the standard
    // long.len()+short.len()-1 convention (a legitimate case once
    // karatsuba_core's Recurse-boundary sizing fix can hand nested Prim/Prim2
    // sub-calls a scratch-backed buffer wider than that) — silently
    // multiplying whatever garbage sat beyond long.len() as if it were part
    // of the multiplicand. Poison out's tail explicitly and confirm the
    // dispatch ignores it, for both arms, calling karatsuba_entry_dyn
    // directly with an over-sized out (bypassing karatsuba_core entirely).
    let long = rand_nonzero_vec(20, 1);
    let poison = 0xDEADBEEFDEADBEEFu64;
    let extra = 5;

    for short in [vec![7u64], vec![7u64, 9u64]] {
        let standard_len = long.len() + short.len() - 1;
        let mut out = vec![poison; standard_len + extra];
        let carry = karatsuba_entry_dyn(&long, &short, &mut out);

        let (exp_buf, exp_carry) = mul_ref_parts(&long, &short);
        assert_eq!(
            carry,
            0,
            "short.len()={}: overflow should fold into out, not the return",
            short.len()
        );
        assert_eq!(
            &out[..standard_len],
            &exp_buf[..],
            "short.len()={}: product mismatch",
            short.len()
        );
        assert_eq!(
            out[standard_len],
            exp_carry,
            "short.len()={}: overflow limb wrong (likely poisoned)",
            short.len()
        );
        assert!(
            out[standard_len + 1..].iter().all(|&x| x == 0),
            "short.len()={}: tail beyond the legitimate overflow limb must be zero, got {:?}",
            short.len(),
            &out[standard_len + 1..]
        );
    }
}

// ─── Section 10: NTT Re-entrancy Under Rayon ────────────────────────────────

// A thread waiting on an NTT's pooled work can run another caller's NTT, so nothing an NTT
// holds (the crate's twiddle cache, the pooled scratch) may stay borrowed across a transform.
#[test]
fn test_ntt_entry_dyn_nested_in_rayon() {
    use rayon::prelude::*;
    let n = 40_000;
    let cases: Vec<_> = (0..24u64)
        .map(|s| {
            (
                rand_nonzero_vec(n + s as usize, s),
                rand_nonzero_vec(n, s + 100),
            )
        })
        .collect();
    let expect: Vec<_> = cases
        .iter()
        .map(|(a, b)| {
            let mut out = vec![0u64; a.len() + b.len()];
            ntt_entry_dyn(a, b, &mut out);
            out
        })
        .collect();
    for _ in 0..4 {
        let got: Vec<_> = cases
            .par_iter()
            .map(|(a, b)| {
                let mut out = vec![0u64; a.len() + b.len()];
                ntt_entry_dyn(a, b, &mut out);
                out
            })
            .collect();
        assert_eq!(got, expect);
    }
}

// Random tests almost never give a Karatsuba sub-product a zero top limb. Biasing
// limbs toward zeros and powers of two does: this found 571 bad products in 6000 trials
// with the old overflow offset in karatsuba_core.
#[test]
fn test_mul_structured_operand_fuzz() {
    use rand::{rngs::StdRng, Rng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(424242);
    let (mut trials, mut bad) = (0, 0);
    for _ in 0..2000 {
        let l = rng.gen_range(3..320usize);
        let s = rng.gen_range(3..=l);
        let a = super::structured_vec(l, &mut rng);
        let b = super::structured_vec(s, &mut rng);
        let (expected, exp_carry) = mul_ref_parts(&a, &b);
        let mut out = vec![0xdead_beef_u64; l + s - 1];
        let c1 = mul_dyn(&a, &b, &mut out);
        let ok1 = out == expected && c1 == exp_carry;
        let mut out = vec![0u64; l + s - 1];
        let c2 = mul_static::<1024>(&a, &b, &mut out);
        let ok2 = out == expected && c2 == exp_carry;
        trials += 1;
        if !(ok1 && ok2) {
            bad += 1;
            if bad < 5 {
                println!("structured product wrong: l={l} s={s} dyn={ok1} static={ok2}");
            }
        }
    }
    assert_eq!(bad, 0, "{bad}/{trials} structured products wrong");
}

// Numeric error of a high product (out plus returned top limb) against the
// exact top window of the full product, as an unsigned limb buffer.
fn hi_window_error(a: &[u64], b: &[u64], out: &[u64], of: u64) -> Vec<u64> {
    let (full, full_of) = mul_ref_parts(a, b);
    let d = full.len().saturating_sub(out.len());
    let mut exact = full[d..].to_vec();
    exact.push(full_of);
    let mut got = out.to_vec();
    got.push(of);
    let mut err = if crate::utils::utils::cmp_buf(&got, &exact).is_lt() {
        crate::utils::utils::sub_buf(&mut exact, &got);
        exact
    } else {
        crate::utils::utils::sub_buf(&mut got, &exact);
        got
    };
    trim_lz(&mut err);
    err
}

fn assert_hi_window_ulps(a: &[u64], b: &[u64], out: &[u64], of: u64, msg: &str) {
    let err = hi_window_error(a, b, out, of);
    assert!(
        err.len() <= 1 && err.first().map_or(true, |&e| e <= 2),
        "{msg}: high product off by more than 2 ulps; err={err:?}"
    );
}

// Truncating operands to exactly out.len() limbs used to leave the whole low
// output limb wrong (~B ulps), which rcp_dyn's Newton chain squared into
// multi-limb reciprocal errors from R = 727.
#[test]
fn test_hi_mul_truncation_error_is_a_few_ulps() {
    let shapes = [
        (92usize, 92usize, 91usize),
        (183, 183, 182),
        (365, 367, 366),
        (729, 729, 728),
        (400, 120, 150),
        (200, 50, 100),
    ];
    for (idx, &(a_len, b_len, out_len)) in shapes.iter().enumerate() {
        for seed in 0..3u64 {
            let mut a = rand_nonzero_vec(a_len, 20_000 + 31 * idx as u64 + seed);
            let b = rand_nonzero_vec(b_len, 21_000 + 37 * idx as u64 + seed);
            if seed == 2 {
                // Saturated low limbs maximize the dropped carry.
                a.iter_mut().take(4).for_each(|l| *l = u64::MAX);
            }
            let mut out = vec![0u64; out_len];
            let of = hi_mul_dyn(&a, &b, &mut out);
            assert_hi_window_ulps(
                &a,
                &b,
                &out,
                of,
                &format!("hi_mul_dyn {a_len}x{b_len}->{out_len}"),
            );

            let of = hi_mul_static::<1024>(&a, &b, &mut out);
            assert_hi_window_ulps(
                &a,
                &b,
                &out,
                of,
                &format!("hi_mul_static {a_len}x{b_len}->{out_len}"),
            );

            let mut out = vec![0u64; out_len];
            let of = hi_sqr_dyn(&a, &mut out);
            assert_hi_window_ulps(&a, &a, &out, of, &format!("hi_sqr_dyn {a_len}->{out_len}"));

            let of = hi_sqr_static::<1024>(&a, &mut out);
            assert_hi_window_ulps(
                &a,
                &a,
                &out,
                of,
                &format!("hi_sqr_static {a_len}->{out_len}"),
            );
        }
    }
}

// The static guard shrinks as out_len approaches N so the split paths' low
// buffers still fit. Operands are at most N limbs, so from out_len = N - 1 the
// clamped guard keeps them whole and the window must be exact. out_len == N
// with two N-limb operands used to index past N in the split path (even N),
// and N - 1 used to get no guard at all (a whole wrong low limb).
#[test]
fn test_hi_mul_static_near_capacity() {
    fn check<const N: usize>() {
        for out_len in N - 4..=N {
            let half = N / 2 + 7;
            let shapes = [
                (N, N),
                (N, N - 1),
                (N - 1, N),
                (N - 1, N - 1),
                (N, half),
                (half, N),
                (N, 3),
            ];
            for (idx, &(a_len, b_len)) in shapes.iter().enumerate() {
                let seed = (N * 100 + out_len * 10 + idx) as u64;
                let mut a = rand_nonzero_vec(a_len, 22_000 + seed);
                let b = rand_nonzero_vec(b_len, 23_000 + seed);
                if seed % 2 == 1 {
                    a.iter_mut()
                        .filter(|l| **l & 1 == 0)
                        .for_each(|l| *l = u64::MAX);
                }
                let exact = out_len + 1 >= N;
                let msg = format!("N={N} out={out_len} a={a_len} b={b_len}");

                let mut out = vec![0u64; out_len];
                let of = hi_mul_static::<N>(&a, &b, &mut out);
                if exact {
                    assert!(
                        hi_window_error(&a, &b, &out, of).is_empty(),
                        "hi_mul_static {msg}: not exact"
                    );
                } else {
                    assert_hi_window_ulps(&a, &b, &out, of, &format!("hi_mul_static {msg}"));
                }

                if b_len == N {
                    let of = hi_sqr_static::<N>(&a, &mut out);
                    if exact {
                        assert!(
                            hi_window_error(&a, &a, &out, of).is_empty(),
                            "hi_sqr_static {msg}: not exact"
                        );
                    } else {
                        assert_hi_window_ulps(&a, &a, &out, of, &format!("hi_sqr_static {msg}"));
                    }
                }
            }
        }
    }
    check::<96>();
    check::<97>();
    check::<160>();
    check::<161>();
    check::<512>();
}

// hi_mul_*/hi_sqr_* compute their unguarded core product and add the guard
// limbs' terms separately (hi_guarded_window). The result must equal, bit for
// bit, the top window of the exact product of the guarded operands, for dyn and
// static alike, including operands narrower than the window and saturated or
// zero-heavy limbs that stress the carry chains.
#[test]
fn test_hi_mul_guard_terms_match_exact_window() {
    fn guarded_ref(a: &[u64], b: &[u64], k: usize) -> (Vec<u64>, u64) {
        let ta = &a[a.len().saturating_sub(k + 2)..];
        let tb = &b[b.len().saturating_sub(k + 2)..];
        let mut full = vec![0u64; ta.len() + tb.len()];
        mul_buf(ta, tb, &mut full);
        let l = full.len();
        (full[l - 1 - k..l - 1].to_vec(), full[l - 1])
    }
    for seed in 0..200u64 {
        // Past every partial cutoff, so all four entries take their guarded window.
        let k =
            1 + max_usize(
                max_usize(
                    k::mul_floors::dyn_partial_mul(),
                    k::mul_floors::static_partial_mul(),
                ),
                max_usize(
                    k::mul_floors::dyn_partial_sqr(),
                    k::mul_floors::static_partial_sqr(),
                ),
            ) + (seed as usize * 37) % 500;
        let a_len = [k - 50, k, k + 1, k + 2, k + 3, k + 40][(seed % 6) as usize];
        let b_len = [k + 2, k + 1, k + 7, k, k + 300, 3][(seed / 6 % 6) as usize];
        if a_len + b_len - 1 <= k {
            continue;
        }
        let mut a = rand_nonzero_vec(a_len, 30_000 + seed);
        let mut b = rand_nonzero_vec(b_len, 31_000 + seed);
        if seed % 3 == 0 {
            a.iter_mut()
                .filter(|l| **l & 3 == 0)
                .for_each(|l| *l = u64::MAX);
        }
        if seed % 5 == 0 {
            b.iter_mut().filter(|l| **l & 3 == 0).for_each(|l| *l = 0);
        }
        let msg = format!("seed={seed} k={k} a={a_len} b={b_len}");

        let expected = guarded_ref(&a, &b, k);
        let mut out = vec![0u64; k];
        let of = hi_mul_dyn(&a, &b, &mut out);
        assert_eq!((&out, of), (&expected.0, expected.1), "hi_mul_dyn {msg}");
        let of = hi_mul_static::<2048>(&a, &b, &mut out);
        assert_eq!((&out, of), (&expected.0, expected.1), "hi_mul_static {msg}");

        if 2 * a_len - 1 > k {
            let expected = guarded_ref(&a, &a, k);
            let of = hi_sqr_dyn(&a, &mut out);
            assert_eq!((&out, of), (&expected.0, expected.1), "hi_sqr_dyn {msg}");
            let of = hi_sqr_static::<2048>(&a, &mut out);
            assert_eq!((&out, of), (&expected.0, expected.1), "hi_sqr_static {msg}");
        }
    }
}

// ─── square mod B^m − 1 ─────────────────────────────────────────────────────

fn sqr_mod_bnm1_ref(a: &[u64], m: usize) -> Vec<u64> {
    let mut out = vec![0; m];
    crate::utils::utils::fold_mod_bnm1(&mul_ref(a, a), &mut out);
    out
}

#[test]
fn test_bnm1_size_is_a_cyclic_size() {
    let mut last = 0;
    for t in (1..=5000).chain(14_300..=14_400) {
        let m = bnm1_size(t);
        assert!(m >= t, "bnm1_size({t}) = {m}");
        if m <= FFT_BNM1_16BIT_CUTOFF {
            assert!(
                bnm1_fft_can(m),
                "bnm1_size({t}) = {m} is not an FFT cyclic size"
            );
        } else {
            assert!(
                bnm1_ntt_can(m),
                "bnm1_size({t}) = {m} is not an NTT cyclic size"
            );
        }
        assert_eq!(bnm1_size(m), m, "bnm1_size is not idempotent at {m}");
        assert!(m >= last, "bnm1_size not monotone at {t}");
        last = m;
    }
}

// Every a.len() <= m against the schoolbook square folded, through the dispatcher and the forced
// cyclic FFT (exercised below its cutoff too), for random, all-ones (a = B^m - 1 is zero, and
// otherwise every coefficient is maximal), power-of-two and structured operands.
#[test]
fn test_sqr_mod_bnm1_matches_folded_square() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0xb_7000);
    for t in [
        1usize, 2, 3, 5, 7, 12, 30, 64, 100, 171, 300, 341, 342, 500, 700,
    ] {
        let m = bnm1_size(t);
        let mut lens = vec![1, m / 2, m.saturating_sub(1), m];
        lens.retain(|&l| l >= 1);
        lens.dedup();
        for len in lens {
            let mut pow2 = vec![0; len];
            pow2[len - 1] = 1 << (len % 64);
            let cases = [
                rand_nonzero_vec(len, 0xb_8000 + (t * 10 + len) as u64),
                vec![u64::MAX; len],
                pow2,
                super::structured_vec(len, &mut rng),
            ];
            for a in cases {
                let expected = sqr_mod_bnm1_ref(&a, m);
                let mut out = vec![0xdead_beef; m];
                sqr_mod_bnm1_dyn(&a, &mut out);
                assert_eq!(out, expected, "sqr_mod_bnm1_dyn m={m} len={len}");
                let mut out = vec![0xdead_beef; m];
                fft_sqr_mod_bnm1(&a, &mut out);
                assert_eq!(out, expected, "fft_sqr_mod_bnm1 m={m} len={len}");
            }
        }
    }
}

// An m whose 4m is not an FFT size takes the folded sqr_dyn, as does a zero operand.
#[test]
fn test_sqr_mod_bnm1_non_fft_modulus_and_zero() {
    let m = (1..1000)
        .find(|&m| m > k::mul_floors::bnm1_floor() && bnm1_size(m) != m)
        .unwrap();
    for len in [1, m / 2, m] {
        let a = rand_nonzero_vec(len, 0xb_9000 + len as u64);
        let mut out = vec![0xdead_beef; m];
        sqr_mod_bnm1_dyn(&a, &mut out);
        assert_eq!(out, sqr_mod_bnm1_ref(&a, m), "m={m} len={len}");
    }
    let mut out = vec![7; 5];
    sqr_mod_bnm1_dyn(&[0, 0], &mut out);
    assert_eq!(out, vec![0; 5]);
}

// Large moduli against the full NTT square (exact modular arithmetic) folded, at and just past
// the cyclic FFT's dispatch limit (in modulus limbs): all-ones operands of m limbs make every
// cyclic coefficient maximal, and m - 1 is the Zimmermann stages' shape. Which way the network
// picks there follows the pool's width and the tune, so the test holds what does not: which ways
// may run on each side of the limit, and that each of them is exact.
#[test]
fn test_sqr_mod_bnm1_large_against_full_square() {
    let bound = FFT_BNM1_16BIT_CUTOFF;
    assert_eq!(
        bnm1_size(bound),
        bound,
        "the bound must be a cyclic FFT size"
    );
    let past = bnm1_size(bound + 1);
    assert!(bnm1_ways(bound)[1], "the cyclic FFT reaches its bound");
    assert_eq!(
        bnm1_ways(past),
        [true, false, true],
        "past it the FFT may not run and the NTT may"
    );
    assert_ne!(bnm1_pick(bound, past), Bnm1Pick::CyclicFft);
    for (len, m) in [
        (4096usize, bnm1_size(4097)),
        (bound - 1, bound),
        (bound, bound),
        (bound, past),
    ] {
        let [_, fft_can, ntt_can] = bnm1_ways(m);
        for (kind, a) in [
            ("ones", vec![u64::MAX; len]),
            ("random", rand_nonzero_vec(len, 0xb_a000 + len as u64)),
        ] {
            let mut full = vec![0; 2 * len];
            let of = ntt_sqr_entry_dyn(&a, &mut full[..2 * len - 1]);
            full[2 * len - 1] = of;
            let mut expected = vec![0; m];
            crate::utils::utils::fold_mod_bnm1(&full, &mut expected);
            let ways: [(&str, bool, fn(&[u64], &mut [u64])); 3] = [
                ("dispatched", true, sqr_mod_bnm1_dyn),
                ("fft", fft_can, fft_sqr_mod_bnm1_dyn),
                ("ntt", ntt_can, ntt_sqr_mod_bnm1_dyn),
            ];
            for (way, can, square) in ways {
                if !can {
                    continue;
                }
                let mut out = vec![0xdead_beef; m];
                square(&a, &mut out);
                let first_bad = out.iter().zip(&expected).position(|(a, b)| a != b);
                assert_eq!(first_bad, None, "{way} {kind} len={len} m={m}");
            }
        }
    }
}

// The ntt section's random-knob check (test_tuning.rs): the NTT entries every caller reaches,
// against schoolbook, under the tuning the live knobs give this pool (`utils::ntt_tuning`, inside
// the plain entries) and under the one they give a pool they were tuned at, which is the only
// one the pool's fields are read on: a random `ntt.threads` is rarely this pool's width.
#[cfg(feature = "tune")]
pub(super) fn fft_random_knob_check(rng: &mut rand::rngs::StdRng) {
    use crate::utils::{FftKnobs, FFT_NEVER};
    use rand::Rng;
    let live = FftKnobs::read();
    let width = rayon::current_num_threads().max(2);
    let tuned = FftKnobs {
        enabled: true,
        ..live
    }
    .at(width);
    let expect_from = (live.par_fft_from < FFT_NEVER).then_some(live.par_fft_from);
    assert_eq!(
        tuned.par_fft_from(),
        expect_from,
        "fft.par_fft_from matches crate tuning"
    );
    for (l, s) in [
        (1usize, 1usize),
        (rng.gen_range(2..=40), 3),
        (rng.gen_range(40..=300), rng.gen_range(1..=300)),
    ] {
        let (a, b) = (
            rand_nonzero_vec(l, rng.gen()),
            rand_nonzero_vec(s, rng.gen()),
        );
        let want = mul_ref_parts(&a, &b);
        let mut out = vec![0; l + s - 1];
        let c = fft_entry_dyn(&a, &b, &mut out);
        assert_eq_result(&out, c, &want.0, want.1, &format!("fft_entry_dyn {l}x{s}"));
        let c = fft_entry_dyn_at(&a, &b, &mut out, &tuned);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("fft_entry_dyn {l}x{s}, tuned"),
        );
        let c = fft_entry_static::<1024>(&a, &b, &mut out);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("fft_entry_static {l}x{s}"),
        );
        let want = sqr_ref_parts(&a);
        let mut out = vec![0; 2 * l - 1];
        let c = fft_sqr_entry_dyn(&a, &mut out);
        assert_eq_result(&out, c, &want.0, want.1, &format!("fft_sqr_entry_dyn {l}"));
        let c = fft_sqr_entry_static::<1024>(&a, &mut out);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("fft_sqr_entry_static {l}"),
        );
    }
    let n = rng.gen_range(4..=120);
    let (long, short) = (
        rand_nonzero_vec(2 * n - 1, rng.gen()),
        rand_nonzero_vec(n, rng.gen()),
    );
    let (want, want_carry) = (
        mid_mul_ref(&long, &short),
        mid_mul_school_carry(&long, &short),
    );
    let mut out = vec![0; n];
    let c = fft_mid_mul_dyn_at(&long, &short, &mut out, &tuned);
    assert_approx_mid_result(&out, c, &want, want_carry, &format!("fft_mid_mul_dyn {n}"));
    let m = bnm1_size(rng.gen_range(1..=200));
    let a = rand_nonzero_vec(rng.gen_range(1..=m), rng.gen());
    let mut out = vec![0; m];
    fft_sqr_mod_bnm1_dyn_at(&a, &mut out, &tuned);
    assert_eq!(out, sqr_mod_bnm1_ref(&a, m), "fft_sqr_mod_bnm1_dyn m={m}");
}

#[cfg(feature = "tune")]
pub(super) fn ntt_random_knob_check(rng: &mut rand::rngs::StdRng) {
    use crate::utils::{NttKnobs, NTT_NEVER};
    use rand::Rng;
    let live = NttKnobs::read();
    let width = rayon::current_num_threads().max(2);
    let tuned = NttKnobs {
        threads: width,
        ..live
    }
    .at(width);
    let expect_from = ((live.pool_from as u64) < NTT_NEVER).then_some(live.pool_from);
    assert_eq!(
        tuned.pool_from(),
        expect_from,
        "the section's floor is the crate's, unclamped"
    );
    for (l, s) in [
        (1usize, 1usize),
        (rng.gen_range(2..=40), 3),
        (rng.gen_range(40..=400), rng.gen_range(1..=400)),
        (700, 650),
    ] {
        let (a, b) = (
            rand_nonzero_vec(l, rng.gen()),
            rand_nonzero_vec(s, rng.gen()),
        );
        let want = mul_ref_parts(&a, &b);
        let mut out = vec![0; l + s - 1];
        let c = ntt_entry_dyn(&a, &b, &mut out);
        assert_eq_result(&out, c, &want.0, want.1, &format!("ntt_entry_dyn {l}x{s}"));
        let c = ntt_entry_dyn_at(&a, &b, &mut out, &tuned);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("ntt_entry_dyn {l}x{s}, tuned"),
        );
        let c = ntt_entry_static::<1400>(&a, &b, &mut out);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("ntt_entry_static {l}x{s}"),
        );
        let c = ntt_entry_static_at::<1400>(&a, &b, &mut out, &tuned);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("ntt_entry_static {l}x{s}, tuned"),
        );
        let want = sqr_ref_parts(&a);
        let mut out = vec![0; 2 * l - 1];
        let c = ntt_sqr_entry_dyn(&a, &mut out);
        assert_eq_result(&out, c, &want.0, want.1, &format!("ntt_sqr_entry_dyn {l}"));
        let c = ntt_sqr_entry_dyn_at(&a, &mut out, &tuned);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("ntt_sqr_entry_dyn {l}, tuned"),
        );
        let c = ntt_sqr_entry_static_at::<1400>(&a, &mut out, &tuned);
        assert_eq_result(
            &out,
            c,
            &want.0,
            want.1,
            &format!("ntt_sqr_entry_static {l}, tuned"),
        );
    }
    for n in [3usize, rng.gen_range(4..=60), rng.gen_range(60..=500)] {
        let (long, short) = (
            rand_nonzero_vec(2 * n - 1, rng.gen()),
            rand_nonzero_vec(n, rng.gen()),
        );
        let (want, want_carry) = (
            mid_mul_ref(&long, &short),
            mid_mul_school_carry(&long, &short),
        );
        let mut out = vec![0; n];
        let c = ntt_mid_mul_dyn(&long, &short, &mut out);
        assert_approx_mid_result(&out, c, &want, want_carry, &format!("ntt_mid_mul_dyn {n}"));
        let mut again = vec![0; n];
        for (what, got) in [
            (
                "dyn, tuned",
                ntt_mid_mul_dyn_at(&long, &short, &mut again, &tuned),
            ),
            (
                "static",
                ntt_mid_mul_static::<1024>(&long, &short, &mut again),
            ),
            (
                "static, tuned",
                ntt_mid_mul_static_at::<1024>(&long, &short, &mut again, &tuned),
            ),
        ] {
            assert_eq!((&again, got), (&out, c), "ntt_mid_mul {n}, {what}");
        }
    }
    for l in [5usize, rng.gen_range(6..=80), rng.gen_range(80..=300)] {
        let (a, b) = (
            rand_nonzero_vec(l, rng.gen()),
            rand_nonzero_vec(l + l / 3, rng.gen()),
        );
        let z = Form::<2>::zero;
        let forms = [
            z().with::<0, 0>(Coef::ONE)
                .with::<0, 1>(Coef { sh: 67, neg: true }),
            z().with::<1, 1>(Coef::ONE),
        ];
        let lens = batch_out_lens(&[&a[..], &b], &forms);
        let run = |t: Option<&Tuning>, fixed: bool| {
            let mut outs = lens.map(|len| vec![0u64; len]);
            let [x, y] = &mut outs;
            let signs = match fixed {
                false => ntt_batch_mul_dyn_at([&a[..], &b], &forms, [x, y], BatchSplit::Solved, t)
                    .map(|(neg, _)| neg),
                true => ntt_batch_mul_static_at::<1024, 2, 2>(
                    [&a[..], &b],
                    &forms,
                    [x, y],
                    BatchSplit::Solved,
                    t,
                )
                .unwrap()
                .map(|(neg, _)| neg),
            };
            (outs, signs)
        };
        // The first output is a^2 - 2^67 a b, the second b^2: against schoolbook.
        let (got, signs) = run(None, false);
        let mut ab = mul_ref(&a, &b);
        ab.resize(a.len() + b.len(), 0);
        let mut shifted = vec![0u64; lens[0] + 1];
        shifted[1..1 + ab.len()].copy_from_slice(&ab);
        for limb in (1..shifted.len()).rev() {
            shifted[limb] = shifted[limb] << 3 | shifted[limb - 1] >> 61;
        }
        let mut aa = mul_ref(&a, &a);
        aa.resize(shifted.len(), 0);
        let (gap, neg) = match limbs_gap(&aa, &shifted) {
            Some(gap) => (gap, false),
            None => (limbs_gap(&shifted, &aa).unwrap(), true),
        };
        assert_eq!(
            (trimmed_limbs(&got[0]), signs[0]),
            (trimmed_limbs(&gap), neg),
            "ntt batch {l}: a^2 - 2^67 a b"
        );
        assert_eq!(
            (trimmed_limbs(&got[1]), signs[1]),
            (trimmed_limbs(&mul_ref(&b, &b)), false),
            "ntt batch {l}: b^2"
        );
        for (what, other) in [
            ("dyn, tuned", run(Some(&tuned), false)),
            ("static", run(None, true)),
            ("static, tuned", run(Some(&tuned), true)),
        ] {
            assert_eq!(other, (got.clone(), signs), "ntt batch {l}, {what}");
        }
    }
}

// A buffer without its high zero limbs.
#[cfg(feature = "tune")]
fn trimmed_limbs(x: &[u64]) -> Vec<u64> {
    let mut v = x.to_vec();
    trim_lz(&mut v);
    v
}

// The mul section's random-knob check (test_tuning.rs): every product dispatcher under the live
// knobs. Products and squares (dyn and static, so Karatsuba, FFT and NTT at whatever sizes the
// knobs send them) must be exact; high and middle products within their documented error; squares
// mod B^m - 1 exact.
#[cfg(feature = "tune")]
pub(super) fn random_knob_check(rng: &mut rand::rngs::StdRng) {
    use rand::Rng;
    for _ in 0..3 {
        let l = rng.gen_range(1..=420);
        let s = rng.gen_range(1..=l);
        let (a, b) = (
            rand_nonzero_vec(l, rng.gen()),
            rand_nonzero_vec(s, rng.gen()),
        );
        let want = mul_ref_oversized(&a, &b, l + s);
        let mut out = vec![0; l + s];
        out[l + s - 1] = mul_dyn(&a, &b, &mut out[..l + s - 1]);
        assert_eq!(out, want, "mul_dyn {l}x{s}");
        out.fill(0);
        out[l + s - 1] = mul_static::<1024>(&a, &b, &mut out[..l + s - 1]);
        assert_eq!(out, want, "mul_static {l}x{s}");
        let want = mul_ref_oversized(&a, &a, 2 * l);
        let mut out = vec![0; 2 * l];
        out[2 * l - 1] = sqr_dyn(&a, &mut out[..2 * l - 1]);
        assert_eq!(out, want, "sqr_dyn {l}");
        out.fill(0);
        out[2 * l - 1] = sqr_static::<1024>(&a, &mut out[..2 * l - 1]);
        assert_eq!(out, want, "sqr_static {l}");

        let w = rng.gen_range(1..=l + s - 1);
        let want = hi_mul_ref(&a, &b, w);
        let mut hi = vec![0; w];
        hi_mul_dyn(&a, &b, &mut hi);
        assert_approx_buf(&hi, &want, &format!("hi_mul_dyn {l}x{s} window {w}"));
        hi.fill(0);
        hi_mul_static::<1024>(&a, &b, &mut hi);
        assert_approx_buf(&hi, &want, &format!("hi_mul_static {l}x{s} window {w}"));
        let w = rng.gen_range(1..=2 * l - 1);
        let want = hi_sqr_ref(&a, w);
        let mut hi = vec![0; w];
        hi_sqr_dyn(&a, &mut hi);
        assert_approx_buf(&hi, &want, &format!("hi_sqr_dyn {l} window {w}"));
        hi.fill(0);
        hi_sqr_static::<1024>(&a, &mut hi);
        assert_approx_buf(&hi, &want, &format!("hi_sqr_static {l} window {w}"));
    }
    let n = rng.gen_range(2..=260);
    let (long, short) = (
        rand_nonzero_vec(2 * n - 1, rng.gen()),
        rand_nonzero_vec(n, rng.gen()),
    );
    let (want, want_carry) = (
        mid_mul_ref(&long, &short),
        mid_mul_school_carry(&long, &short),
    );
    let mut out = vec![0; n];
    let c = mid_mul_dyn(&long, &short, &mut out);
    assert_approx_mid_result(&out, c, &want, want_carry, &format!("mid_mul_dyn {n}"));
    out.fill(0);
    let c = mid_mul_static::<1024>(&long, &short, &mut out);
    assert_approx_mid_result(&out, c, &want, want_carry, &format!("mid_mul_static {n}"));
    let m = bnm1_size(rng.gen_range(1..=500));
    let a = rand_nonzero_vec(rng.gen_range(1..=m), rng.gen());
    let mut out = vec![0; m];
    sqr_mod_bnm1_dyn(&a, &mut out);
    assert_eq!(
        out,
        sqr_mod_bnm1_ref(&a, m),
        "sqr_mod_bnm1_dyn m {m} a {}",
        a.len()
    );
}

// Independent 32-bit-digit schoolbook oracle (zero shared code with BigBits).
fn independent_mul_oracle(a: &[u64], b: &[u64]) -> Vec<u64> {
    let to_u32 = |s: &[u64]| -> Vec<u32> {
        s.iter()
            .flat_map(|&x| [x as u32, (x >> 32) as u32])
            .collect()
    };
    let (a32, b32) = (to_u32(a), to_u32(b));
    let mut c32 = vec![0u32; a32.len() + b32.len()];
    for (i, &av) in a32.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &bv) in b32.iter().enumerate() {
            let sum = c32[i + j] as u64 + av as u64 * bv as u64 + carry;
            c32[i + j] = sum as u32;
            carry = sum >> 32;
        }
        c32[i + b32.len()] = carry as u32;
    }
    c32.chunks_exact(2)
        .map(|p| p[0] as u64 | ((p[1] as u64) << 32))
        .collect()
}

fn independent_mul_parts(a: &[u64], b: &[u64]) -> (Vec<u64>, u64) {
    if a.is_empty() || b.is_empty() {
        return (vec![0], 0);
    }
    let full = independent_mul_oracle(a, b);
    let len = a.len() + b.len() - 1;
    (full[..len].to_vec(), full[len])
}

fn independent_add_term(dst: &mut Vec<u64>, pos: usize, val: u128) {
    if dst.len() < pos + 2 {
        dst.resize(pos + 2, 0);
    }
    let mut c = val;
    let mut i = pos;
    while c != 0 {
        if i == dst.len() {
            dst.push(0);
        }
        let s = dst[i] as u128 + (c & (u64::MAX as u128));
        dst[i] = s as u64;
        c = (c >> 64) + (s >> 64);
        i += 1;
    }
}

fn independent_cmp(a: &[u64], b: &[u64]) -> core::cmp::Ordering {
    for i in (0..a.len().max(b.len())).rev() {
        let av = *a.get(i).unwrap_or(&0);
        let bv = *b.get(i).unwrap_or(&0);
        if av != bv {
            return av.cmp(&bv);
        }
    }
    core::cmp::Ordering::Equal
}

// Returns a - b assuming a >= b.
fn independent_sub_nonneg(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    let mut borrow = 0i128;
    for i in 0..n {
        let diff = *a.get(i).unwrap_or(&0) as i128 - *b.get(i).unwrap_or(&0) as i128 - borrow;
        if diff < 0 {
            out.push((diff + (1i128 << 64)) as u64);
            borrow = 1;
        } else {
            out.push(diff as u64);
            borrow = 0;
        }
    }
    assert_eq!(borrow, 0, "underflow in independent_sub_nonneg");
    out
}

// Exact (band, true_mid) for a (2n-1) x n middle product using zero BigBits code.
fn independent_mid_bounds(long: &[u64], short: &[u64]) -> (Vec<u64>, Vec<u64>) {
    let n = short.len();
    let full = independent_mul_oracle(long, short);
    let mut band = vec![0u64; n + 2];
    let mut upper = vec![0u64; n + 2];
    for (i, &lv) in long.iter().enumerate() {
        for (j, &sv) in short.iter().enumerate() {
            let col = i + j;
            if col >= n - 1 && col <= 2 * n - 2 {
                independent_add_term(&mut band, col - (n - 1), lv as u128 * sv as u128);
            } else if col >= 2 * n - 1 {
                independent_add_term(&mut upper, col - (n - 1), lv as u128 * sv as u128);
            }
        }
    }
    let true_mid = independent_sub_nonneg(&full[n - 1..], &upper);
    (band, true_mid)
}

// Exact schoolbook middle product: floor(C[n-2] / B) + sum_{t=0}^{n-1} C[n-1+t] * B^t.
fn independent_mid_exact_school(long: &[u64], short: &[u64]) -> (Vec<u64>, (u64, u64)) {
    let n = short.len();
    let mut acc = vec![0u64; n + 2];
    if n >= 2 {
        let mut prev_col = vec![0u64; 3];
        for (i, &lv) in long.iter().enumerate() {
            if i <= n - 2 {
                let j = (n - 2) - i;
                if j < n {
                    independent_add_term(&mut prev_col, 0, lv as u128 * short[j] as u128);
                }
            }
        }
        for (k, &limb) in prev_col.iter().enumerate().skip(1) {
            if limb != 0 {
                independent_add_term(&mut acc, k - 1, limb as u128);
            }
        }
    }
    for (i, &lv) in long.iter().enumerate() {
        for (j, &sv) in short.iter().enumerate() {
            let col = i + j;
            if col >= n - 1 && col <= 2 * n - 2 {
                independent_add_term(&mut acc, col - (n - 1), lv as u128 * sv as u128);
            }
        }
    }
    assert!(
        acc[n + 2..].iter().all(|&x| x == 0),
        "mid school oracle overflowed n + 2 limbs"
    );
    (acc[..n].to_vec(), (acc[n], acc[n + 1]))
}

// Independent-oracle check for section `base` under live random knobs (never calls mul_ref).
#[cfg(feature = "tune")]
pub(super) fn base_random_knob_check(rng: &mut rand::rngs::StdRng) {
    use rand::Rng;

    // 1. Linear row primitives gated by `base.prim_adx` and `base.limb_adx`.
    for &len in &[1usize, 2, 3, 4, 8, 15, 16, 17, 32, 65] {
        let src = super::structured_vec(len, rng);
        let prim: u64 = rng.gen();
        let add_in: u64 = rng.gen();
        let mut got = src.clone();
        let c = mul_add_prim(&mut got, prim, add_in);
        let mut want = vec![0u64; len + 1];
        let mut carry = add_in as u128;
        for i in 0..len {
            let s = src[i] as u128 * prim as u128 + carry;
            want[i] = s as u64;
            carry = s >> 64;
        }
        want[len] = carry as u64;
        assert_eq_result(
            &got,
            c,
            &want[..len],
            want[len],
            &format!("base mul_add_prim {len}"),
        );

        let prim2: u128 = rng.gen();
        let mut got2 = src.clone();
        let top2 = mul_prim2(&mut got2, prim2);
        let want2 = independent_mul_oracle(&src, &[prim2 as u64, (prim2 >> 64) as u64]);
        assert_eq!(got2, want2[..len], "base mul_prim2 {len} limbs");
        assert_eq!(
            top2,
            want2[len] as u128 | ((want2[len + 1] as u128) << 64),
            "base mul_prim2 {len} top"
        );

        let init = super::structured_vec(len + 2, rng);
        let mut got_add = init.clone();
        let c_add = crate::utils::utils::add_mul(&mut got_add, &src, prim);
        let mut want_add = init.clone();
        let mut carry = 0u128;
        for i in 0..len {
            let s = want_add[i] as u128 + src[i] as u128 * prim as u128 + carry;
            want_add[i] = s as u64;
            carry = s >> 64;
        }
        for i in len..want_add.len() {
            let s = want_add[i] as u128 + carry;
            want_add[i] = s as u64;
            carry = s >> 64;
        }
        assert_eq_result(
            &got_add,
            c_add,
            &want_add,
            carry as u64,
            &format!("base add_mul_limb {len}"),
        );

        // `sub_mul_limb` needs x >= s * d; construct x = s * d + rem so it never underflows,
        // and also test exact cancellation (rem = 0).
        let rem = if len % 2 == 0 {
            vec![0u64; len + 1]
        } else {
            super::structured_vec(len + 1, rng)
        };
        let mut x = vec![0u64; len + 2];
        let mut carry = 0u128;
        for i in 0..len {
            let s = src[i] as u128 * prim as u128 + rem[i] as u128 + carry;
            x[i] = s as u64;
            carry = s >> 64;
        }
        let s = rem[len] as u128 + carry;
        x[len] = s as u64;
        x[len + 1] = (s >> 64) as u64;
        let borrow = crate::utils::utils::sub_mul(&mut x, &src, prim);
        assert_eq!(borrow, 0, "base sub_mul_limb {len} borrow");
        assert_eq!(&x[..len + 1], &rem[..], "base sub_mul_limb {len} limbs");
        assert_eq!(x[len + 1], 0, "base sub_mul_limb {len} top");
    }

    // 2. Full products (`mul_buf` + thin copy-free `mul_dyn`) across tiny, 4-row, and SIMD engine
    //    switch boundaries (`96 -> 97` for fma48 -> avx2_28, `112 -> 113` for avx2_28 -> scalar).
    let rand_l = rng.gen_range(1..=120);
    let rand_s = rng.gen_range(1..=rand_l);
    for &(l, s) in &[
        (1, 1),
        (2, 2),
        (3, 3),
        (4, 4),
        (17, 1),
        (17, 2),
        (17, 3),
        (17, 4),
        (17, 5),
        (32, 16),
        (65, 33),
        (96, 96),
        (97, 96),
        (97, 97),
        (112, 112),
        (113, 112),
        (113, 113),
        (rand_l, rand_s),
    ] {
        let a = super::structured_vec(l, rng);
        let b = super::structured_vec(s, rng);
        let (want, want_top) = independent_mul_parts(&a, &b);
        assert_exact_and_wide(
            l + s - 1,
            3,
            &want,
            want_top,
            &format!("base mul_buf {l}x{s}"),
            |o| mul_buf(&a, &b, o),
        );
        if s <= 2 {
            assert_exact_and_wide(
                l + s - 1,
                3,
                &want,
                want_top,
                &format!("base mul_dyn thin {l}x{s}"),
                |o| mul_dyn(&a, &b, o),
            );
        }
    }

    // 3. Squares (`sqr_buf`) across tiny fixed, doubled-row, and SIMD switch boundaries.
    for &n in &[1usize, 2, 3, 4, 8, 16, 33, 64, 96, 97, 112, 113] {
        let a = super::structured_vec(n, rng);
        let (want, want_top) = independent_mul_parts(&a, &a);
        assert_exact_and_wide(
            2 * n - 1,
            3,
            &want,
            want_top,
            &format!("base sqr_buf {n}"),
            |o| sqr_buf(&a, o),
        );
    }

    // 4. Middle products (`mid_mul_buf`) across cols / rows / fma48 / avx2_28 switches.
    for &n in &[2usize, 4, 8, 16, 32, 64, 96, 97, 112, 113] {
        let long = super::structured_vec(2 * n - 1, rng);
        let short = super::structured_vec(n, rng);
        let mut out = vec![0x5A5A_5A5A_5A5A_5A5Au64; n];
        let (of0, of1) = mid_mul_buf(&long, &short, &mut out);
        let mut got = out;
        got.push(of0);
        got.push(of1);
        let (band, true_mid) = independent_mid_bounds(&long, &short);
        assert!(
            independent_cmp(&got, &band) != core::cmp::Ordering::Less,
            "base mid_mul_buf n={n}: got < band"
        );
        assert!(
            independent_cmp(&got, &true_mid) != core::cmp::Ordering::Greater,
            "base mid_mul_buf n={n}: got > true_mid"
        );
        let gap = independent_sub_nonneg(&true_mid, &got);
        assert!(
            independent_cmp(&gap, &[n as u64]) != core::cmp::Ordering::Greater,
            "base mid_mul_buf n={n}: gap > n: {gap:?}"
        );
    }

    // 5. High products (`hi_mul_buf`), including two-sided truncation (`a.len() > w+1 && b.len() > w+1`)
    //    and engine switch boundaries (`w = 95, 96, 97, 111, 112, 113`).
    for &(l, s, w) in &[
        (8, 8, 8),
        (16, 16, 16),
        (48, 32, 24),
        (80, 70, 32),
        (96, 96, 95),
        (98, 98, 95),
        (96, 96, 96),
        (98, 98, 96),
        (97, 97, 97),
        (112, 112, 112),
        (113, 113, 113),
        (12, 12, 23), // d == 0 exact fallback
    ] {
        let a = super::structured_vec(l, rng);
        let b = super::structured_vec(s, rng);
        let mut out = vec![0x9999_9999_9999_9999u64; w];
        let top = hi_mul_buf(&a, &b, &mut out);
        let full = independent_mul_oracle(&a, &b);
        let d = (l + s - 1).saturating_sub(w);
        let mut got = out;
        got.push(top);
        let want = &full[d..];
        assert!(
            independent_cmp(&got, want) != core::cmp::Ordering::Greater,
            "base hi_mul_buf {l}x{s} w={w}: got > exact"
        );
        let gap = independent_sub_nonneg(want, &got);
        let max_ulps = if d == 0 { 0u64 } else { 1u64 };
        assert!(
            independent_cmp(&gap, &[max_ulps]) != core::cmp::Ordering::Greater,
            "base hi_mul_buf {l}x{s} w={w}: gap > {max_ulps}: {gap:?}"
        );

        // Also check `hi_sqr_buf` on square shapes (`l == s`) across all strip/row/col boundaries.
        if l == s && w < 2 * l {
            let mut out_sq = vec![0x9999_9999_9999_9999u64; w];
            let top_sq = hi_sqr_buf(&a, &mut out_sq);
            let full_sq = independent_mul_oracle(&a, &a);
            let d_sq = (2 * l - 1).saturating_sub(w);
            let mut got_sq = out_sq;
            got_sq.push(top_sq);
            let want_sq = &full_sq[d_sq..];
            assert!(
                independent_cmp(&got_sq, want_sq) != core::cmp::Ordering::Greater,
                "base hi_sqr_buf {l} w={w}: got > exact"
            );
            let gap_sq = independent_sub_nonneg(want_sq, &got_sq);
            let max_sq = if d_sq == 0 { 0u64 } else { 1u64 };
            assert!(
                independent_cmp(&gap_sq, &[max_sq]) != core::cmp::Ordering::Greater,
                "base hi_sqr_buf {l} w={w}: gap > {max_sq}: {gap_sq:?}"
            );
        }
    }
}

#[test]
fn test_mul_elem_col_dot_product_exhaustive() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x7a4d_2e1b_9c3f_8051);
    for len in (1..=33).chain([47, 48, 49, 63, 64, 65, 96, 128, 129]) {
        let cases = [
            (vec![u64::MAX; len], vec![u64::MAX; len]),
            (vec![0u64; len], vec![u64::MAX; len]),
            (
                super::structured_vec(len, &mut rng),
                super::structured_vec(len, &mut rng),
            ),
            (
                rand_nonzero_vec(len, len as u64 * 61 + 1),
                rand_nonzero_vec(len, len as u64 * 73 + 2),
            ),
        ];
        for (a, b) in cases {
            for init in [
                (0u64, 0u64, 0u64),
                (u64::MAX, u64::MAX, 0u64),
                (u64::MAX, u64::MAX, 7u64),
                (1u64 << 63, (1u64 << 63) - 1, 3u64),
            ] {
                let (mut a0, mut a1, mut a2) = init;
                let lo = mul_elem(&a, &b, len - 1, &mut a0, &mut a1, &mut a2);
                let mut want = vec![init.0, init.1, init.2];
                for k in 0..len {
                    independent_add_term(&mut want, 0, a[k] as u128 * b[len - 1 - k] as u128);
                }
                assert_eq!(
                    (lo, a0, a1, a2),
                    (want[0], want[1], want[2], 0),
                    "mul_elem len={len} init={init:x?}"
                );
            }
        }
    }
}

#[test]
fn test_mid_mul_buf_rows_matches_cols_bit_identically() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x517c_c1b7_2722_0a95);
    for n in (1..=48).chain([63, 64, 65, 96]) {
        let mut cases = Vec::new();
        cases.push((vec![u64::MAX; 2 * n - 1], vec![u64::MAX; n]));
        cases.push((vec![1u64 << 63; 2 * n - 1], vec![u64::MAX; n]));
        cases.push((vec![0u64; 2 * n - 1], vec![u64::MAX; n]));
        cases.push((
            super::structured_vec(2 * n - 1, &mut rng),
            super::structured_vec(n, &mut rng),
        ));
        cases.push((
            rand_nonzero_vec(2 * n - 1, n as u64 * 97 + 3),
            rand_nonzero_vec(n, n as u64 * 131 + 4),
        ));
        for (long, short) in cases {
            let mut out_cols = vec![0xA5A5_A5A5_A5A5_A5A5u64; n];
            let mut out_rows = vec![0x5A5A_5A5A_5A5A_5A5Au64; n];
            let c_cols = mid_mul_buf_cols(&long, &short, &mut out_cols);
            let c_rows = mid_mul_buf_by_rows(&long, &short, &mut out_rows);
            assert_eq!(out_rows, out_cols, "mid_mul_buf_rows != cols at n={n}");
            assert_eq!(c_rows, c_cols, "mid_mul_buf_rows carry != cols at n={n}");
            let (want, want_c) = independent_mid_exact_school(&long, &short);
            assert_eq!(
                out_rows, want,
                "mid_mul_buf_rows != independent oracle at n={n}"
            );
            assert_eq!(
                c_rows, want_c,
                "mid_mul_buf_rows carry != independent oracle at n={n}"
            );
        }
    }
}

fn assert_exact_and_wide(
    len: usize,
    extra: usize,
    want: &[u64],
    want_top: u64,
    label: &str,
    run: impl Fn(&mut [u64]) -> u64,
) {
    let mut out = vec![0xDEAD_BEEF_CAFE_BABEu64; len];
    let top = run(&mut out);
    assert_eq_result(&out, top, want, want_top, label);
    let mut wide = vec![0xDEAD_BEEF_CAFE_BABEu64; len + extra];
    let top = run(&mut wide);
    assert_eq!(top, 0, "{label} wide top");
    assert_eq!(&wide[..len], want, "{label} wide limbs");
    assert_eq!(wide[len], want_top, "{label} wide overflow");
    assert!(wide[len + 1..].iter().all(|&x| x == 0), "{label} wide tail");
}

#[test]
fn test_copy_free_thin_products_s1_s2() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x9e37_79b9_7f4a_7c15);
    let shorts: &[&[u64]] = &[
        &[0],
        &[1],
        &[u64::MAX],
        &[0x9e37_79b9_7f4a_7c15],
        &[0, 0],
        &[0, 1],
        &[1, 0],
        &[u64::MAX, 0],
        &[0, u64::MAX],
        &[u64::MAX, u64::MAX],
        &[0xfeed_face_dead_beef, 0xcafe_babe_0123_4567],
    ];
    for &l in &[1usize, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 32, 64, 129] {
        let longs = [
            vec![u64::MAX; l],
            super::structured_vec(l, &mut rng),
            rand_nonzero_vec(l, l as u64 * 53 + 2),
        ];
        for long in &longs {
            for &short in shorts {
                let s = short.len();
                let n = l + s - 1;
                let (want, want_top) = independent_mul_parts(long, short);
                for &(a, b) in &[(long.as_slice(), short), (short, long.as_slice())] {
                    assert_exact_and_wide(
                        n,
                        4,
                        &want,
                        want_top,
                        &format!("mul_dyn {l}x{s}"),
                        |o| mul_dyn(a, b, o),
                    );
                    assert_exact_and_wide(
                        n,
                        4,
                        &want,
                        want_top,
                        &format!("mul_static {l}x{s}"),
                        |o| mul_static::<256>(a, b, o),
                    );
                    let mut kout = vec![0xDEAD_BEEF_CAFE_BABEu64; n + 3];
                    assert_eq!(karatsuba_entry_dyn(a, b, &mut kout), 0);
                    assert_eq!((&kout[..n], kout[n]), (&want[..], want_top));
                    assert!(kout[n + 1..].iter().all(|&x| x == 0));
                }
            }
        }
    }
}

#[test]
fn test_four_row_mul_and_doubled_sqr_exhaustive() {
    use rand::{rngs::StdRng, SeedableRng};
    let mut rng = StdRng::seed_from_u64(0x1122_3344_5566_7788);

    for n in 1..=4 {
        let cases = [
            (vec![u64::MAX; n], vec![u64::MAX; n]),
            (vec![1u64 << 63; n], vec![u64::MAX; n]),
            (vec![0u64; n], vec![u64::MAX; n]),
            (
                super::structured_vec(n, &mut rng),
                super::structured_vec(n, &mut rng),
            ),
            (
                rand_nonzero_vec(n, n as u64 * 17),
                rand_nonzero_vec(n, n as u64 * 31),
            ),
        ];
        for (a, b) in cases {
            let (want, want_top) = independent_mul_parts(&a, &b);
            assert_exact_and_wide(
                2 * n - 1,
                4,
                &want,
                want_top,
                &format!("fixed {n}x{n}"),
                |o| mul_buf(&a, &b, o),
            );
            let (want_sq, want_sq_top) = independent_mul_parts(&a, &a);
            assert_exact_and_wide(
                2 * n - 1,
                4,
                &want_sq,
                want_sq_top,
                &format!("fixed sqr {n}"),
                |o| sqr_buf(&a, o),
            );
        }
    }

    for s in (4..=20).chain([24, 32]) {
        for l in [s, s + 1, s + 3, s + 4, s + 11] {
            let cases = [
                (vec![u64::MAX; l], vec![u64::MAX; s]),
                (
                    super::structured_vec(l, &mut rng),
                    super::structured_vec(s, &mut rng),
                ),
                (
                    rand_nonzero_vec(l, (l * 97 + s) as u64),
                    rand_nonzero_vec(s, (s * 131 + l) as u64),
                ),
            ];
            for (a, b) in cases {
                let (want, want_top) = independent_mul_parts(&a, &b);
                assert_exact_and_wide(
                    l + s - 1,
                    3,
                    &want,
                    want_top,
                    &format!("four_row {l}x{s}"),
                    |o| mul_buf_by_four_rows(&a, &b, o),
                );
            }
        }
    }

    for n in 1..=64 {
        let cases = [
            vec![0u64; n],
            vec![1u64; n],
            vec![u64::MAX; n],
            vec![1u64 << 63; n],
            vec![(1u64 << 63) - 1; n],
            super::structured_vec(n, &mut rng),
            rand_nonzero_vec(n, n as u64 * 193 + 7),
        ];
        for a in cases {
            let (want, want_top) = independent_mul_parts(&a, &a);
            assert_exact_and_wide(
                2 * n - 1,
                4,
                &want,
                want_top,
                &format!("sqr_doubled n={n}"),
                |o| sqr_buf_doubled(&a, o),
            );
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn test_simd_output_strips_exhaustive() {
    use rand::{rngs::StdRng, SeedableRng};

    fn check_engine(
        name: &str,
        max_s: usize,
        mul_fn: impl Fn(&[u64], &[u64], &mut [u64]) -> u64,
        sqr_fn: impl Fn(&[u64], &mut [u64]) -> u64,
        mid_fn: impl Fn(&[u64], &[u64], &mut [u64]) -> (u64, u64),
        hi_fn: impl Fn(&[u64], &[u64], &mut [u64]) -> u64,
        hi_sqr_fn: impl Fn(&[u64], &mut [u64]) -> u64,
    ) {
        let mut rng = StdRng::seed_from_u64(0xCAFE_F00D_1234_5678);

        // 1. Full products: small 1..=28, residues mod 6/7, panel edges, headroom cap, multi-panel.
        let mut mul_shapes: Vec<(usize, usize)> = Vec::new();
        for n in 1..=28 {
            mul_shapes.push((n, n));
        }
        for &(l, s) in &[
            (29, 13),
            (31, 17),
            (35, 21),
            (48, 12),
            (48, 48),
            (64, 64),
            (95, 95),
            (96, 96),
            (97, 96),
            (97, 97),
            (98, 97),
            (111, 111),
            (112, 112),
            (113, 112),
            (192, 96),
            (193, 96),
            (193, 37),
            (256, 32),
            (max_s, max_s),
            (max_s + 1, 1),
            (max_s + 1, 6),
            (max_s + 1, 7),
            (max_s + 1, max_s),
            (max_s + 7, 13),
            (2 * max_s, 1),
            (2 * max_s, max_s),
            (2 * max_s + 1, max_s),
            (2 * max_s + 7, max_s),
            (3 * max_s, max_s),
            (3 * max_s + 5, 55),
        ] {
            if s <= max_s {
                mul_shapes.push((l, s));
            }
        }
        for (l, s) in mul_shapes {
            let cases = [
                (vec![u64::MAX; l], vec![u64::MAX; s]),
                (
                    super::structured_vec(l, &mut rng),
                    super::structured_vec(s, &mut rng),
                ),
                (
                    rand_nonzero_vec(l, (l * 131 + s) as u64),
                    rand_nonzero_vec(s, (s * 197 + l) as u64),
                ),
            ];
            for (a, b) in cases {
                let want = independent_mul_oracle(&a, &b);
                let len = l + s - 1;
                assert_exact_and_wide(
                    len,
                    5,
                    &want[..len],
                    want[len],
                    &format!("{name} mul {l}x{s}"),
                    |o| mul_fn(&a, &b, o),
                );
            }
        }

        // 2. Squares: 1..=28 plus boundaries up to max_s.
        let mut sqr_sizes: Vec<usize> = (1..=28).collect();
        for &n in &[32, 35, 36, 48, 63, 64, 65, 95, 96, 97, 98, max_s - 1, max_s] {
            if n <= max_s {
                sqr_sizes.push(n);
            }
        }
        for n in sqr_sizes {
            let cases = [
                vec![0u64; n],
                vec![u64::MAX; n],
                vec![1u64 << 63; n],
                super::structured_vec(n, &mut rng),
                rand_nonzero_vec(n, n as u64 * 251 + 9),
            ];
            for a in cases {
                let want = independent_mul_oracle(&a, &a);
                let len = 2 * n - 1;
                assert_exact_and_wide(
                    len,
                    4,
                    &want[..len],
                    want[len],
                    &format!("{name} sqr {n}"),
                    |o| sqr_fn(&a, o),
                );
            }
        }

        // 3. Middle products: strict band <= got <= true_mid and true_mid - got <= 1 unit of out[0].
        let mut mid_sizes: Vec<usize> = (2..=28).collect();
        for &n in &[32, 48, 63, 64, 65, 95, 96, 97, 98, max_s - 1, max_s] {
            if n <= max_s {
                mid_sizes.push(n);
            }
        }
        for n in mid_sizes {
            let cases = [
                (vec![u64::MAX; 2 * n - 1], vec![u64::MAX; n]),
                (vec![1u64 << 63; 2 * n - 1], vec![u64::MAX; n]),
                (vec![0u64; 2 * n - 1], vec![u64::MAX; n]),
                (
                    super::structured_vec(2 * n - 1, &mut rng),
                    super::structured_vec(n, &mut rng),
                ),
                (
                    rand_nonzero_vec(2 * n - 1, n as u64 * 311),
                    rand_nonzero_vec(n, n as u64 * 353),
                ),
            ];
            for (long, short) in cases {
                let mut out = vec![0x5A5A_5A5A_5A5A_5A5Au64; n];
                let (of0, of1) = mid_fn(&long, &short, &mut out);
                let mut got = out.clone();
                got.push(of0);
                got.push(of1);

                let (band, true_mid) = independent_mid_bounds(&long, &short);
                assert!(
                    independent_cmp(&got, &band) != core::cmp::Ordering::Less,
                    "{name} mid n={n}: got < band"
                );
                assert!(
                    independent_cmp(&got, &true_mid) != core::cmp::Ordering::Greater,
                    "{name} mid n={n}: got > true_mid"
                );
                let gap = independent_sub_nonneg(&true_mid, &got);
                assert!(
                    independent_cmp(&gap, &[1]) != core::cmp::Ordering::Greater,
                    "{name} mid n={n}: true_mid - got > 1 unit: {gap:?}"
                );
            }
        }

        // 4. High products: 0 <= full[d..] - got <= 1 unit of out[0].
        let hi_shapes = [
            (8, 8, 8),
            (12, 8, 10),
            (16, 16, 16),
            (24, 24, 24),
            (25, 19, 17),
            (32, 32, 32),
            (48, 24, 30),
            (64, 64, 64),
            (95, 95, 95),
            (96, 96, 96),
            (96, 48, 32),
            (97, 97, 97),
            (140, 48, 64),
            (max_s, max_s, max_s),
            (max_s + 20, max_s, max_s),
            (20, 12, 1),
            (20, 12, 30), // d = 1
            (20, 12, 29), // d = 2
        ];
        for (l, s, w) in hi_shapes {
            if s > max_s || w > max_s || w >= l + s - 1 {
                continue;
            }
            let d = (l + s - 1) - w;
            let cases = [
                (vec![u64::MAX; l], vec![u64::MAX; s]),
                (
                    super::structured_vec(l, &mut rng),
                    super::structured_vec(s, &mut rng),
                ),
                (
                    rand_nonzero_vec(l, (l * 401 + s + w) as u64),
                    rand_nonzero_vec(s, (s * 439 + w) as u64),
                ),
            ];
            for (a, b) in cases {
                let mut out = vec![0x9999_9999_9999_9999u64; w];
                let top = hi_fn(&a, &b, &mut out);
                let full = independent_mul_oracle(&a, &b);
                let mut got = out.clone();
                got.push(top);
                let want = &full[d..];
                assert!(
                    independent_cmp(&got, want) != core::cmp::Ordering::Greater,
                    "{name} hi {l}x{s} w={w} d={d}: got > exact"
                );
                let gap = independent_sub_nonneg(want, &got);
                assert!(
                    independent_cmp(&gap, &[1]) != core::cmp::Ordering::Greater,
                    "{name} hi {l}x{s} w={w} d={d}: gap > 1: {gap:?}"
                );
            }
        }

        // 5. High squares: 0 <= full[d..] - got <= 1 unit of out[0] across residues mod 6/7.
        for &(n, w) in &[
            (8, 8),
            (10, 18), // d = 1
            (10, 17), // d = 2
            (12, 1),
            (16, 16),
            (20, 17),
            (24, 24),
            (32, 32),
            (48, 30),
            (64, 64),
            (95, 95),
            (96, 96),
            (97, 97),
            (112, 112),
            (max_s, max_s),
            (max_s, max_s - 2),
        ] {
            if n > max_s || w > max_s || w >= 2 * n - 1 {
                continue;
            }
            let d = (2 * n - 1) - w;
            let cases = [
                vec![0u64; n],
                vec![u64::MAX; n],
                vec![1u64 << 63; n],
                super::structured_vec(n, &mut rng),
                rand_nonzero_vec(n, (n * 503 + w) as u64),
            ];
            for a in cases {
                let mut out = vec![0x9999_9999_9999_9999u64; w];
                let top = hi_sqr_fn(&a, &mut out);
                let full = independent_mul_oracle(&a, &a);
                let mut got = out;
                got.push(top);
                let want = &full[d..];
                assert!(
                    independent_cmp(&got, want) != core::cmp::Ordering::Greater,
                    "{name} hi_sqr {n} w={w} d={d}: got > exact"
                );
                let gap = independent_sub_nonneg(want, &got);
                assert!(
                    independent_cmp(&gap, &[1]) != core::cmp::Ordering::Greater,
                    "{name} hi_sqr {n} w={w} d={d}: gap > 1: {gap:?}"
                );
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    check_engine(
        "neon28",
        crate::utils::mul::strips::STRIP28_MAX_S,
        crate::utils::mul::strips::mul_neon_strips,
        crate::utils::mul::strips::sqr_neon_strips,
        crate::utils::mul::strips::mid_neon_strips,
        crate::utils::mul::strips::hi_neon_strips,
        crate::utils::mul::strips::hi_sqr_neon_strips,
    );

    #[cfg(target_arch = "x86_64")]
    {
        if crate::utils::avx2_available() {
            check_engine(
                "avx2_28",
                crate::utils::mul::strips::STRIP28_MAX_S,
                |a, b, o| unsafe { crate::utils::mul::strips::mul_avx2_strips(a, b, o) },
                |x, o| unsafe { crate::utils::mul::strips::sqr_avx2_strips(x, o) },
                |l, s, o| unsafe { crate::utils::mul::strips::mid_avx2_strips(l, s, o) },
                |a, b, o| unsafe { crate::utils::mul::strips::hi_avx2_strips(a, b, o) },
                |x, o| unsafe { crate::utils::mul::strips::hi_sqr_avx2_strips(x, o) },
            );
        }
        if crate::utils::avx2_fma_available() {
            unsafe fn get_mxcsr() -> u32 {
                let mut m = 0u32;
                core::arch::asm!("stmxcsr [{p}]", p = in(reg) &mut m, options(nostack, preserves_flags));
                m
            }
            unsafe fn set_mxcsr(m: u32) {
                core::arch::asm!("ldmxcsr [{p}]", p = in(reg) &m, options(nostack, preserves_flags));
            }
            struct MxcsrGuard(u32);
            impl Drop for MxcsrGuard {
                fn drop(&mut self) {
                    unsafe { set_mxcsr(self.0) };
                }
            }
            // Test all four IEEE 754 FP rounding modes (MXCSR bits 14:13) plus FTZ (bit 15) and
            // DAZ (bit 6), verifying fma48's biased-integer splitting stays exact even under
            // non-default FPU environments.
            const FTZ_DAZ: u32 = (1 << 15) | (1 << 6);
            let orig = unsafe { get_mxcsr() };
            let _guard = MxcsrGuard(orig);
            for (bits, label) in [
                (0u32 << 13, "fma48_nearest"),
                (1u32 << 13, "fma48_down"),
                (2u32 << 13, "fma48_up"),
                (3u32 << 13, "fma48_zero"),
                ((0u32 << 13) | FTZ_DAZ, "fma48_nearest_ftz_daz"),
                ((1u32 << 13) | FTZ_DAZ, "fma48_down_ftz_daz"),
            ] {
                unsafe { set_mxcsr((orig & !((3u32 << 13) | FTZ_DAZ)) | bits) };
                check_engine(
                    label,
                    crate::utils::mul::strips::STRIP48_MAX_S,
                    |a, b, o| unsafe { crate::utils::mul::strips::mul_fma48_strips(a, b, o) },
                    |x, o| unsafe { crate::utils::mul::strips::sqr_fma48_strips(x, o) },
                    |l, s, o| unsafe { crate::utils::mul::strips::mid_fma48_strips(l, s, o) },
                    |a, b, o| unsafe { crate::utils::mul::strips::hi_fma48_strips(a, b, o) },
                    |x, o| unsafe { crate::utils::mul::strips::hi_sqr_fma48_strips(x, o) },
                );
            }
        }
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
#[test]
fn test_hi_mul_strips_two_sided_truncation_bound() {
    // Adversarial operands for `hi_mul_buf`'s two-sided truncation (`a.len() > w + 2` and
    // `b.len() > w + 2`, or `w + 1` before the guard fix): with `HI_MUL_GUARD_LIMBS = 2` kept on
    // both operands (and `skip = d.saturating_sub(bl + 1)` inside `hi_*_strips`), total dropped
    // weight is `< 2/B + 2^-9 < 1`, guaranteeing `<= 1` ulp across all engines.
    fn probe_engine(name: &str, max_s: usize, hi_fn: impl Fn(&[u64], &[u64], &mut [u64]) -> u64) {
        for &w in &[16usize, 32, 64, 94, 95, 96, 110, 111, 112] {
            // 1. Two-sided truncation mirroring `hi_mul_buf` (`a.len() = b.len() = w + 3`,
            //    trimmed to `w + HI_MUL_GUARD_LIMBS = w + 2`).
            if w + 2 <= max_s {
                for extra in [0usize, 1] {
                    let len = w + 2 + extra;
                    let mut a = vec![u64::MAX; len];
                    let mut b = vec![u64::MAX; len];
                    a[2] = u64::MAX - 3;
                    b[len - 2] = u64::MAX - 1;

                    let full = independent_mul_oracle(&a, &b);
                    let d = (a.len() + b.len() - 1) - w;
                    let want = &full[d..];

                    let a_eff = &a[a.len().saturating_sub(w + 2)..];
                    let b_eff = &b[b.len().saturating_sub(w + 2)..];
                    let mut out = vec![0u64; w];
                    let top = hi_fn(a_eff, b_eff, &mut out);
                    let mut got = out;
                    got.push(top);
                    assert!(
                        independent_cmp(&got, want) != core::cmp::Ordering::Greater,
                        "{name} two-sided trunc w={w} extra={extra}: got > exact"
                    );
                    let gap = independent_sub_nonneg(want, &got);
                    assert!(
                        independent_cmp(&gap, &[1]) != core::cmp::Ordering::Greater,
                        "{name} two-sided trunc w={w} extra={extra}: gap > 1 ulp: {gap:?}"
                    );
                }
            }

            // 2. Single-sided `skip = d.saturating_sub(bl + 1)` directly inside `hi_*_strips`,
            //    including max-`w` (`w == max_s`, `a.len() = max_s + 5`, `b.len() = max_s`) to
            //    also exercise `HI_DIG` buffer bounds at the maximum `a_eff.len() = w + 2`.
            if w <= max_s {
                let bl = (w + 1).min(max_s);
                for al in [w + 2, w + 3, w + 5] {
                    let mut a1 = vec![u64::MAX; al];
                    let mut b1 = vec![u64::MAX; bl];
                    a1[2] = u64::MAX - 2;
                    b1[bl - 2] = u64::MAX - 1;
                    let full1 = independent_mul_oracle(&a1, &b1);
                    let d1 = (a1.len() + b1.len() - 1) - w;
                    let want1 = &full1[d1..];
                    let mut out1 = vec![0u64; w];
                    let top1 = hi_fn(&a1, &b1, &mut out1);
                    let mut got1 = out1;
                    got1.push(top1);
                    assert!(
                        independent_cmp(&got1, want1) != core::cmp::Ordering::Greater,
                        "{name} direct skip {al}x{bl} w={w}: got > exact"
                    );
                    let gap1 = independent_sub_nonneg(want1, &got1);
                    assert!(
                        independent_cmp(&gap1, &[1]) != core::cmp::Ordering::Greater,
                        "{name} direct skip {al}x{bl} w={w}: gap > 1 ulp: {gap1:?}"
                    );
                }
            }
        }
    }

    #[cfg(target_arch = "aarch64")]
    probe_engine(
        "neon28",
        crate::utils::mul::strips::STRIP28_MAX_S,
        crate::utils::mul::strips::hi_neon_strips,
    );

    #[cfg(target_arch = "x86_64")]
    {
        if crate::utils::avx2_available() {
            probe_engine(
                "avx2_28",
                crate::utils::mul::strips::STRIP28_MAX_S,
                |a, b, o| unsafe { crate::utils::mul::strips::hi_avx2_strips(a, b, o) },
            );
        }
        if crate::utils::avx2_fma_available() {
            probe_engine(
                "fma48",
                crate::utils::mul::strips::STRIP48_MAX_S,
                |a, b, o| unsafe { crate::utils::mul::strips::hi_fma48_strips(a, b, o) },
            );
        }
    }
}

// ─── BUG-MUL-04: mul_static capacity debug_assert ───────────────────────────

#[test]
#[should_panic(expected = "multiplication exceeds static capacity")]
fn test_mul_static_rejects_insufficient_static_capacity() {
    let mut out = [0u64; 4];
    mul_static::<2>(&[1, 1, 1], &[1, 1], &mut out);
}

// ─── BUG-MUL-05: release-safe API bounds (mul_elem, mid_mul_*, mul/sqr entries) ──

#[test]
fn test_mul_elem_empty_slices_and_oob_column_safe() {
    for &(a, b) in &[
        (&[][..], &[1u64, 2][..]),
        (&[1u64, 2][..], &[][..]),
        (&[][..], &[][..]),
    ] {
        for &col in &[0usize, 1, 5, usize::MAX] {
            let (mut a0, mut a1, mut a2) = (0u64, 0u64, 0u64);
            assert_eq!(mul_elem(a, b, col, &mut a0, &mut a1, &mut a2), 0);
            assert_eq!((a0, a1, a2), (0, 0, 0));

            let (mut a0, mut a1, mut a2) = (0x1111, 0x2222, 0x3333);
            assert_eq!(mul_elem(a, b, col, &mut a0, &mut a1, &mut a2), 0x1111);
            assert_eq!((a0, a1, a2), (0x2222, 0x3333, 0));
        }
    }

    // Column strictly past the product's range drains accumulators without out-of-bounds reads.
    for &col in &[3usize, 100, usize::MAX] {
        let (mut a0, mut a1, mut a2) = (7, 8, 9);
        assert_eq!(
            mul_elem(
                &[0xDEAD, 0xBEEF],
                &[0xCAFE, 0xBABE],
                col,
                &mut a0,
                &mut a1,
                &mut a2
            ),
            7
        );
        assert_eq!((a0, a1, a2), (8, 9, 0));
    }
}

#[test]
#[should_panic(expected = "short must not be empty")]
fn test_mid_mul_buf_rejects_empty_short() {
    let mut out = [];
    mid_mul_buf(&[], &[], &mut out);
}

#[test]
#[should_panic(expected = "size of out must be the same size as short")]
fn test_mid_mul_buf_rejects_short_out() {
    // s = 32 hits row accumulation where a missing release assert would overflow `out`.
    let long = [1u64; 63];
    let short = [2u64; 32];
    let mut out = [0u64; 4];
    mid_mul_buf(&long, &short, &mut out);
}

#[test]
#[should_panic(expected = "size of out must be the same size as short")]
fn test_mid_mul_buf_rejects_long_out() {
    let long = [1u64; 5];
    let short = [2u64; 3];
    let mut out = [0u64; 4];
    mid_mul_buf(&long, &short, &mut out);
}

#[test]
#[should_panic(expected = "long must be exactly 2*short-1 limbs")]
fn test_mid_mul_buf_rejects_short_long() {
    let long = [1u64; 4];
    let short = [2u64; 3];
    let mut out = [0u64; 3];
    mid_mul_buf(&long, &short, &mut out);
}

#[test]
#[should_panic(expected = "long must be exactly 2*short-1 limbs")]
fn test_mid_mul_buf_rejects_long_long() {
    let long = [1u64; 6];
    let short = [2u64; 3];
    let mut out = [0u64; 3];
    mid_mul_buf(&long, &short, &mut out);
}

#[test]
fn test_mid_mul_entries_reject_invalid_shapes_in_release() {
    fn must_panic(label: &str, f: impl FnOnce() + std::panic::UnwindSafe) {
        assert!(
            std::panic::catch_unwind(f).is_err(),
            "{label} must panic in both debug and release builds"
        );
    }

    // Invalid (long_len, short_len, out_len) tuples covering empty short, wrong long, and short/long out.
    let bad_shapes = [
        (0usize, 0usize, 0usize),
        (1, 0, 0),
        (4, 3, 3),
        (6, 3, 3),
        (5, 3, 2),
        (5, 3, 4),
        (63, 32, 4),
    ];
    for (ll, sl, ol) in bad_shapes {
        let long = vec![1u64; ll];
        let short = vec![2u64; sl];
        let tag = format!("({ll},{sl},{ol})");
        must_panic(&format!("mid_mul_buf {tag}"), || {
            let mut out = vec![0u64; ol];
            mid_mul_buf(&long, &short, &mut out);
        });
        must_panic(&format!("mid_mul_buf_by_rows {tag}"), || {
            let mut out = vec![0u64; ol];
            mid_mul_buf_by_rows(&long, &short, &mut out);
        });
        must_panic(&format!("mid_mul_buf_cols {tag}"), || {
            let mut out = vec![0u64; ol];
            mid_mul_buf_cols(&long, &short, &mut out);
        });
        must_panic(&format!("mid_mul_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            mid_mul_dyn(&long, &short, &mut out);
        });
        must_panic(&format!("mid_mul_static {tag}"), || {
            let mut out = vec![0u64; ol];
            mid_mul_static::<64>(&long, &short, &mut out);
        });
        must_panic(&format!("fft_mid_mul_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            fft_mid_mul_dyn(&long, &short, &mut out);
        });
        must_panic(&format!("fft_mid_mul_static {tag}"), || {
            let mut out = vec![0u64; ol];
            fft_mid_mul_static::<64>(&long, &short, &mut out);
        });
        must_panic(&format!("ntt_mid_mul_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            ntt_mid_mul_dyn(&long, &short, &mut out);
        });
        must_panic(&format!("ntt_mid_mul_static {tag}"), || {
            let mut out = vec![0u64; ol];
            ntt_mid_mul_static::<64>(&long, &short, &mut out);
        });
    }

    for (ll, sl) in [(0usize, 0usize), (1, 0), (4, 3), (6, 3)] {
        let long = vec![1u64; ll];
        let short = vec![2u64; sl];
        must_panic(&format!("middle_correction ({ll},{sl})"), || {
            middle_correction(&long, &short);
        });
    }
}

#[test]
fn test_mul_entries_reject_short_out_in_release() {
    fn must_panic(label: &str, f: impl FnOnce() + std::panic::UnwindSafe) {
        assert!(
            std::panic::catch_unwind(f).is_err(),
            "{label} must panic on short output in release"
        );
    }

    // Empty operands must return 0 safely without touching `out`.
    let mut empty = [];
    assert_eq!(mul_add_prim(&mut empty, 5, 7), 7);
    assert_eq!(karatsuba_entry_dyn(&[], &[1, 2], &mut empty), 0);
    assert_eq!(karatsuba_entry_static::<8>(&[], &[1, 2], &mut empty), 0);
    assert_eq!(toom_3_entry_dyn(&[], &[1, 2], &mut empty), 0);
    assert_eq!(toom_3_entry_static::<8>(&[], &[1, 2], &mut empty), 0);
    assert_eq!(karatsuba_sqr_entry_dyn(&[], &mut empty), 0);
    assert_eq!(karatsuba_sqr_entry_static::<8>(&[], &mut empty), 0);
    assert_eq!(toom_3_sqr_entry_dyn(&[], &mut empty), 0);
    assert_eq!(toom_3_sqr_entry_static::<8>(&[], &mut empty), 0);
    assert_eq!(karatsuba_core(&[], &[], 0, &mut empty, &mut [], &mut []), 0);

    // Guarded high-product/square entries reject degenerate out >= full_len in release,
    // including the split (`full_len > N`) static paths; exact-fit `full_len == out.len() + 1`
    // in `hi_sqr_guarded_static` split path must match `sqr_buf` without underflowing `x0`.
    {
        let a3 = [0x1234_5678_9ABC_DEF0u64, 0xFEDC_BA98_7654_3210, 0x7];
        let mut exact_s = [0u64; 5];
        let c_s = hi_sqr_guarded_static::<5>(&a3, &mut exact_s);
        let mut exact_d = [0u64; 5];
        let c_d = hi_sqr_guarded_dyn(&a3, &mut exact_d);
        let (want, want_c) = sqr_ref_parts(&a3);
        assert_eq_result(&exact_s, c_s, &want, want_c, "hi_sqr_guarded_static exact");
        assert_eq!((exact_s, c_s), (exact_d, c_d));

        must_panic("hi_mul_guarded_dyn oversized out", || {
            let mut out = [0u64; 4];
            hi_mul_guarded_dyn(&[1, 2], &[3, 4], &mut out);
        });
        must_panic("hi_mul_guarded_static split oversized out", || {
            let mut out = [0u64; 5];
            hi_mul_guarded_static::<4>(&[], &[1, 2, 3, 4, 5], &mut out);
        });
        must_panic("hi_sqr_guarded_dyn oversized out", || {
            let mut out = [0u64; 4];
            hi_sqr_guarded_dyn(&[1, 2], &mut out);
        });
        must_panic("hi_sqr_guarded_static split oversized out", || {
            let mut out = [0u64; 6];
            hi_sqr_guarded_static::<4>(&[1, 2, 3], &mut out);
        });
        must_panic("powi_dyn_entry pow=0 empty out", || {
            let mut out = [];
            powi_dyn_entry(&[3], 0, &mut out);
        });
        must_panic("powi_static_entry pow=0 empty out", || {
            let mut out = [];
            powi_static_entry::<4>(&[3], 0, &mut out);
        });
    }

    // Thin s=1, s=2 and general products into under-sized outputs must panic rather than UB.
    for &(al, bl, ol) in &[(4usize, 1usize, 3usize), (4, 2, 4), (6, 6, 10)] {
        let a = vec![3u64; al];
        let b = vec![5u64; bl];
        let tag = format!("({al},{bl},{ol})");
        must_panic(&format!("mul_buf {tag}"), || {
            let mut out = vec![0u64; ol];
            mul_buf(&a, &b, &mut out);
        });
        must_panic(&format!("mul_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            mul_dyn(&a, &b, &mut out);
        });
        must_panic(&format!("mul_static {tag}"), || {
            let mut out = vec![0u64; ol];
            mul_static::<16>(&a, &b, &mut out);
        });
        must_panic(&format!("karatsuba_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            karatsuba_entry_dyn(&a, &b, &mut out);
        });
        must_panic(&format!("karatsuba_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            karatsuba_entry_static::<16>(&a, &b, &mut out);
        });
        must_panic(&format!("toom_3_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            toom_3_entry_dyn(&a, &b, &mut out);
        });
        must_panic(&format!("toom_3_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            toom_3_entry_static::<16>(&a, &b, &mut out);
        });
        must_panic(&format!("fft_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            fft_entry_dyn(&a, &b, &mut out);
        });
        must_panic(&format!("fft_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            fft_entry_static::<16>(&a, &b, &mut out);
        });
        must_panic(&format!("ntt_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            ntt_entry_dyn(&a, &b, &mut out);
        });
        must_panic(&format!("ntt_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            ntt_entry_static::<16>(&a, &b, &mut out);
        });
    }

    // Squaring entries into under-sized outputs must panic in release.
    for &(n, ol) in &[(2usize, 2usize), (6, 10)] {
        let x = vec![7u64; n];
        let tag = format!("({n},{ol})");
        must_panic(&format!("sqr_buf {tag}"), || {
            let mut out = vec![0u64; ol];
            sqr_buf(&x, &mut out);
        });
        must_panic(&format!("sqr_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            sqr_dyn(&x, &mut out);
        });
        must_panic(&format!("sqr_static {tag}"), || {
            let mut out = vec![0u64; ol];
            sqr_static::<16>(&x, &mut out);
        });
        must_panic(&format!("karatsuba_sqr_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            karatsuba_sqr_entry_dyn(&x, &mut out);
        });
        must_panic(&format!("karatsuba_sqr_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            karatsuba_sqr_entry_static::<16>(&x, &mut out);
        });
        must_panic(&format!("toom_3_sqr_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            toom_3_sqr_entry_dyn(&x, &mut out);
        });
        must_panic(&format!("toom_3_sqr_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            toom_3_sqr_entry_static::<16>(&x, &mut out);
        });
        must_panic(&format!("fft_sqr_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            fft_sqr_entry_dyn(&x, &mut out);
        });
        must_panic(&format!("fft_sqr_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            fft_sqr_entry_static::<16>(&x, &mut out);
        });
        must_panic(&format!("ntt_sqr_entry_dyn {tag}"), || {
            let mut out = vec![0u64; ol];
            ntt_sqr_entry_dyn(&x, &mut out);
        });
        must_panic(&format!("ntt_sqr_entry_static {tag}"), || {
            let mut out = vec![0u64; ol];
            ntt_sqr_entry_static::<16>(&x, &mut out);
        });
    }
}

// ─── BUG-MUL-01: powi_sz exact limb boundaries ──────────────────────────────

#[test]
fn test_powi_sz_exact_limb_boundaries() {
    // 2^32 squared = 2^64 requires 2 limbs (`[0, 1]`), not 1.
    assert_eq!(powi_sz(&[1u64 << 32], 2), (2, 2));
    let mut out_d = [0u64; 2];
    let mut out_s = [0u64; 2];
    powi_dyn_entry(&[1u64 << 32], 2, &mut out_d);
    powi_static_entry::<2>(&[1u64 << 32], 2, &mut out_s);
    assert_eq!(out_d, [0, 1]);
    assert_eq!(out_s, [0, 1]);

    // 1^pow = 1 always requires 1 limb, never 0.
    assert_eq!(powi_sz(&[1], 1), (1, 1));
    assert_eq!(powi_sz(&[1], 3), (1, 1));
    assert_eq!(powi_sz(&[1], 1000), (1, 1));
    let mut one_d = [0u64; 1];
    let mut one_s = [0u64; 1];
    powi_dyn_entry(&[1], 3, &mut one_d);
    powi_static_entry::<1>(&[1], 3, &mut one_s);
    assert_eq!(one_d, [1]);
    assert_eq!(one_s, [1]);

    // Exact 2^64 boundaries via smaller power-of-two bases.
    assert_eq!(powi_sz(&[1u64 << 16], 4), (2, 2));
    assert_eq!(powi_sz(&[1u64 << 8], 8), (2, 2));
    assert_eq!(powi_sz(&[1u64 << 1], 64), (2, 2));

    // Boundary powers 2^(64k) = ([0, 1])^k have exactly k + 1 limbs.
    for k in 1..=5usize {
        let (min, max) = powi_sz(&[0, 1], k);
        assert_eq!(min, k + 1, "2^(64*{k}) min limbs");
        assert!(max >= min, "2^(64*{k}) max >= min");
        let mut out_d = vec![0u64; max];
        let mut out_s = vec![0u64; max];
        powi_dyn_entry(&[0, 1], k, &mut out_d);
        powi_static_entry::<16>(&[0, 1], k, &mut out_s);
        let mut want = vec![0u64; k + 1];
        want[k] = 1;
        assert_eq!(&out_d[..crate::utils::utils::buf_len(&out_d)], &want[..]);
        assert_eq!(&out_s[..crate::utils::utils::buf_len(&out_s)], &want[..]);
    }
    assert_eq!(powi_sz(&[0, 1], 64), (65, 65));
    assert_eq!(powi_sz(&[0, 1], 65), (66, 66));
    assert_eq!(powi_sz(&[1, 1], 65), (66, 67)); // 2^64 + 1 (non-power-of-two)

    // (B - 1)^65 = (2^64 - 1)^65 has 65 limbs (= max), while (2^63)^65 has exact 64 limbs
    // and (2^63 + 1)^65 (non-power-of-two) has range (64, 65) with actual length 64 (= min).
    assert_eq!(powi_sz(&[u64::MAX], 65), (64, 65));
    assert_eq!(powi_sz(&[1u64 << 63], 65), (64, 64));
    assert_eq!(powi_sz(&[(1u64 << 63) + 1], 65), (64, 65));
    let mut b_minus_1_d = vec![0u64; 65];
    let mut b_minus_1_s = vec![0u64; 65];
    powi_dyn_entry(&[u64::MAX], 65, &mut b_minus_1_d);
    powi_static_entry::<65>(&[u64::MAX], 65, &mut b_minus_1_s);
    assert_eq!(b_minus_1_d, b_minus_1_s);
    assert_eq!(crate::utils::utils::buf_len(&b_minus_1_d), 65);

    let mut half_b_d = vec![0u64; 65];
    let mut half_b_s = vec![0u64; 65];
    powi_dyn_entry(&[(1u64 << 63) + 1], 65, &mut half_b_d);
    powi_static_entry::<65>(&[(1u64 << 63) + 1], 65, &mut half_b_s);
    assert_eq!(half_b_d, half_b_s);
    assert_eq!(crate::utils::utils::buf_len(&half_b_d), 64);

    // Edge cases: pow == 0 -> (1, 1), zero base with pow > 0 -> (0, 0), untrimmed powers of two,
    // `powi_static_entry` with `out.len() > N`, and huge `pow` saturating safely.
    assert_eq!(powi_sz(&[], 0), (1, 1));
    assert_eq!(powi_sz(&[0, 0], 0), (1, 1));
    assert_eq!(powi_sz(&[123], 0), (1, 1));
    assert_eq!(powi_sz(&[], 5), (0, 0));
    assert_eq!(powi_sz(&[0, 0], 5), (0, 0));
    assert_eq!(powi_sz(&[0, 1, 0], 2), (3, 3));
    assert_eq!(powi_sz(&[0, 0, 1u64 << 63, 0], 2), (6, 6));
    assert_eq!(powi_sz(&[0, 0, 1u64 << 63, 0], 64), (192, 192));
    let mut wide_out = [9u64; 8];
    powi_static_entry::<4>(&[1, 1], 3, &mut wide_out);
    assert_eq!(wide_out, [1, 3, 3, 1, 0, 0, 0, 0]);
    let (sat_min, sat_max) = powi_sz(&[u64::MAX, u64::MAX], usize::MAX);
    assert!(sat_min <= sat_max);
    assert_eq!(sat_max, usize::MAX);
}

// ─── BUG-MUL-03: aligned *_net_pool engine-argument boundaries ───────────────

#[test]
fn test_mul_mid_bnm1_net_pool_aligned_boundaries() {
    use crate::utils::mul::{
        bnm1_fft_points, mid_fft_points, mid_ntt_len, mul_fft_points, mul_ntt_coefs,
    };

    // `mul_net_pool`: exact match with `fft_tuning(mul_fft_points(l, s))` and
    // `ntt_tuning(mul_ntt_coefs(l, s))` (where `mul_ntt_coefs(l, s) == l + s`).
    let mul_kn = MulPickKnobs {
        fft_calm: 16_384,
        ntt_calm: 30_000,
        ntt_threads: 8,
        gpu_from: Some(25_000),
        ..MulPickKnobs::read()
    };
    assert_eq!(mul_fft_points(4096, 4095), 16_382);
    assert_eq!(mul_fft_points(4096, 4096), 16_384);
    assert!(!mul_net_pool(4096, 4095, &mul_kn));
    assert!(mul_net_pool(4096, 4096, &mul_kn));

    // `mul_net_pool` NTT threshold: `mul_ntt_coefs(l, s) = l + s > ntt_calm`.
    let mul_ntt_only = MulPickKnobs {
        fft_calm: usize::MAX,
        ntt_calm: 1000,
        gpu_from: None,
        ..mul_kn
    };
    assert_eq!(mul_ntt_coefs(500, 500), 1000);
    assert_eq!(mul_ntt_coefs(501, 500), 1001);
    assert!(!mul_net_pool(500, 500, &mul_ntt_only)); // l + s = 1000 == ntt_calm
    assert!(mul_net_pool(501, 500, &mul_ntt_only)); // l + s = 1001 > ntt_calm

    // `mul_net_pool` GPU pool-wakeup threshold: `l + s >= gpu_from` (matching `ntt_tuning(l + s)`),
    // while `mul_net_inputs`'s `gpu_can` stays on `l + s - 1 >= gpu_from` (`bigbits-ntt::on_device`).
    let mul_gpu_only = MulPickKnobs {
        fft_calm: usize::MAX,
        ntt_calm: usize::MAX,
        gpu_from: Some(1000),
        ..mul_kn
    };
    let gpu_i = MUL_NET_INPUTS.iter().position(|&n| n == "gpu_can").unwrap();
    assert!(!mul_net_pool(500, 499, &mul_gpu_only)); // l + s = 999 < 1000
    assert!(mul_net_pool(500, 500, &mul_gpu_only)); // l + s = 1000 >= 1000 (wakes `ntt_tuning`)
    assert_eq!(
        mul_net_inputs(500, 500, false, &mul_gpu_only, || 8)[gpu_i],
        0.0
    ); // l + s - 1 = 999
    assert_eq!(
        mul_net_inputs(501, 500, false, &mul_gpu_only, || 8)[gpu_i],
        1.0
    ); // l + s - 1 = 1000
       // Below pool threshold, `mul_net_inputs` never queries `threads`.
    let x = mul_net_inputs(100, 100, false, &mul_kn, || {
        panic!("mul_net_inputs must not query threads when mul_net_pool is false")
    });
    assert_eq!(x[MUL_NET_INPUTS.len() - 1], 0.0);

    // `mid_net_pool`: exact match with `fft_mid_mul_dyn` (`mid_fft_points(s) = 4 * s >= fft_calm`)
    // and `ntt_mid_mul_dyn` (`mid_ntt_len(s) = 2 * s + 1 > ntt_calm || >= gpu_spec_from`).
    let mid_fft_only = MidPickKnobs {
        fft_calm: 16_384,
        ntt_calm: usize::MAX,
        ntt_threads: 8,
        gpu_spec_from: None,
        ..MidPickKnobs::read()
    };
    assert_eq!(mid_fft_points(4095), 16_380);
    assert_eq!(mid_fft_points(4096), 16_384);
    assert!(!mid_net_pool(4095, &mid_fft_only)); // 4 * 4095 = 16380 < 16384
    assert!(mid_net_pool(4096, &mid_fft_only)); // 4 * 4096 = 16384 >= 16384
    let mid_ntt_only = MidPickKnobs {
        fft_calm: usize::MAX,
        ntt_calm: 1001,
        gpu_spec_from: None,
        ..mid_fft_only
    };
    assert_eq!(mid_ntt_len(500), 1001);
    assert_eq!(mid_ntt_len(501), 1003);
    assert!(!mid_net_pool(500, &mid_ntt_only)); // 2*500 + 1 = 1001 == ntt_calm
    assert!(mid_net_pool(501, &mid_ntt_only)); // 2*501 + 1 = 1003 > ntt_calm
    let mid_gpu_only = MidPickKnobs {
        fft_calm: usize::MAX,
        ntt_calm: usize::MAX,
        gpu_spec_from: Some(1001),
        ..mid_fft_only
    };
    assert!(!mid_net_pool(499, &mid_gpu_only)); // 999 < 1001
    assert!(mid_net_pool(500, &mid_gpu_only)); // 1001 >= 1001
    let mx = mid_net_inputs(100, &mid_fft_only, || {
        panic!("mid_net_inputs must not query threads when mid_net_pool is false")
    });
    assert_eq!(mx[MID_NET_INPUTS.len() - 1], 0.0);

    // `bnm1_net_pool`: exact union of `CyclicFft` (`2 * m`), `SqrFold` (`sqr_dyn(a_len)` ->
    // `4 * a_len` FFT pts, `2 * a_len` NTT coefs), and `CyclicNtt` (when `ntt_can`: `m` NTT coefs
    // and `m >= gpu_spec_from`).
    let bnm1_fft_only = Bnm1PickKnobs {
        fft_calm: 16_384,
        ntt_calm: usize::MAX,
        ntt_threads: 8,
        gpu_spec_from: None,
        ..Bnm1PickKnobs::read()
    };
    // Low fill (`a_len = 100`, `4 * a_len = 400 < 2 * m`): `CyclicFft`'s `2 * m` governs.
    assert_eq!(bnm1_fft_points(8191), 16_382);
    assert_eq!(bnm1_fft_points(8192), 16_384);
    assert!(!bnm1_net_pool(100, 8191, true, &bnm1_fft_only)); // max(16382, 400) < 16384
    assert!(bnm1_net_pool(100, 8192, true, &bnm1_fft_only)); // max(16384, 400) >= 16384
                                                             // High fill (`a_len > m / 2`): `SqrFold`'s `sqr_dyn(a_len)` (`4 * a_len`) governs.
    assert!(!bnm1_net_pool(4095, 6144, true, &bnm1_fft_only)); // max(12288, 16380) < 16384
    assert!(bnm1_net_pool(4096, 6144, true, &bnm1_fft_only)); // max(12288, 16384) >= 16384

    // Shape-aware NTT: `max(2 * a_len, m)` when `ntt_can`, `2 * a_len` when `!ntt_can`.
    let bnm1_ntt_only = Bnm1PickKnobs {
        fft_calm: usize::MAX,
        ntt_calm: 1000,
        gpu_spec_from: None,
        ..bnm1_fft_only
    };
    assert!(!bnm1_net_pool(500, 1000, true, &bnm1_ntt_only)); // max(1000, 1000) == 1000
    assert!(bnm1_net_pool(501, 1000, true, &bnm1_ntt_only)); // SqrFold: 2 * 501 = 1002 > 1000
    assert!(bnm1_net_pool(100, 1001, true, &bnm1_ntt_only)); // CyclicNtt: m = 1001 > 1000
    assert!(!bnm1_net_pool(100, 1001, false, &bnm1_ntt_only)); // !ntt_can: only 2 * 100 = 200 <= 1000

    let bnm1_gpu_only = Bnm1PickKnobs {
        fft_calm: usize::MAX,
        ntt_calm: usize::MAX,
        gpu_spec_from: Some(1024),
        ..bnm1_fft_only
    };
    assert!(!bnm1_net_pool(100, 1024, false, &bnm1_gpu_only)); // !ntt_can
    assert!(!bnm1_net_pool(100, 1023, true, &bnm1_gpu_only)); // m < 1024
    assert!(bnm1_net_pool(100, 1024, true, &bnm1_gpu_only)); // ntt_can && m >= 1024
    let bx = bnm1_net_inputs(100, 128, &bnm1_fft_only, || {
        panic!("bnm1_net_inputs must not query threads when bnm1_net_pool is false")
    });
    assert_eq!(bx[BNM1_NET_INPUTS.len() - 1], 0.0);
}

// ─── Sound MaybeUninit scratch coverage (fast enough for release Miri) ──────

#[test]
fn test_sound_scratch_small_mul_sqr_hi_mid_powi_miri() {
    // Exercises every refactored `MaybeUninit<u64>` scratch path in `mul.rs` on small inputs
    // so Miri with `-C debug-assertions=off` verifies zero uninitialized `&mut [u64]` exists.
    let a9 = [
        0xFFFF_FFFF_FFFF_FFFFu64,
        0x0123_4567_89AB_CDEF,
        0,
        0x8000_0000_0000_0001,
        0xFEDC_BA98_7654_3210,
        0xFFFF_FFFF_0000_0000,
        1,
        0x5555_5555_5555_5555,
        0xAAAA_AAAA_AAAA_AAAA,
    ];
    let b9 = [
        0x9876_5432_10FE_DCBAu64,
        0xFFFF_FFFF_FFFF_FFFF,
        0x0000_0001_0000_0000,
        0x7FFF_FFFF_FFFF_FFFF,
        0,
        0x1111_2222_3333_4444,
        0xDEAD_BEEF_CAFE_BABE,
        0xFFFF_FFFF_FFFF_FFFE,
        0x3333_3333_3333_3333,
    ];
    let b6 = &b9[..6];
    let b4 = &b9[..4];
    let a10 = [
        a9[0],
        a9[1],
        a9[2],
        a9[3],
        a9[4],
        a9[5],
        a9[6],
        a9[7],
        a9[8],
        0x9999_8888_7777_6666,
    ];
    let b5 = &b9[..5];

    // 1. Direct mul_dyn / mul_static / karatsuba_entry_* / karatsuba_core (balanced + split_mul)
    // and Toom-3 (Toom-(3,3) on 9x9, Toom-(3,2) on 9x6, 2-way split_mul on 10x5).
    for (a, b) in [
        (&a9[..], &b9[..]),
        (&a9[..], b6),
        (&a9[..], b4),
        (&a10[..], b5),
    ] {
        let len = a.len() + b.len() - 1;
        let (want, want_c) = mul_ref_parts(a, b);
        for (name, got_c, got) in [
            {
                let mut o = vec![0u64; len];
                let c = mul_dyn(a, b, &mut o);
                ("mul_dyn", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = mul_static::<32>(a, b, &mut o);
                ("mul_static", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = karatsuba_entry_dyn(a, b, &mut o);
                ("kara_dyn", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = karatsuba_entry_static::<32>(a, b, &mut o);
                ("kara_static", c, o)
            },
            {
                // Forces Toom-(3,3) on 9x9, Toom-(3,2) on 9x6, and 2-way split_mul on 10x5.
                let mut o = vec![0u64; len];
                let c = toom_3_entry_dyn_at(a, b, &mut o, 5);
                ("toom3_dyn", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = toom_3_entry_static_at::<32>(a, b, &mut o, 5);
                ("toom3_static", c, o)
            },
        ] {
            assert_eq_result(&got, got_c, &want, want_c, name);
        }
        // Public `karatsuba_core` wrapper (takes `&mut [u64]`).
        let (split, cross_len) = karatsuba_split(a.len(), b.len());
        let mut o = vec![0u64; len];
        let mut cross = vec![0u64; cross_len];
        let mut scratch = vec![0u64; find_karatsuba_scratch(a.len(), b.len())];
        let c = karatsuba_core(a, b, split, &mut o, &mut cross, &mut scratch);
        assert_eq_result(&o, c, &want, want_c, "karatsuba_core");
    }

    // 1b. Force `karatsuba_core_uninit` (both balanced and unbalanced `split_mul`) past
    // `mul.kara`'s schoolbook ceiling under any preset so Miri actually exercises
    // `karatsuba_core_uninit`.
    {
        let n_bal = (65..=160)
            .find(|&k| !is_school(k, k))
            .expect("mul.kara must enter Karatsuba for squares by 160 limbs");
        let n_unbal = (65..=160)
            .find(|&k| !is_school(2 * k + 5, k))
            .expect("mul.kara must enter Karatsuba for 2:1 unbalanced by 160 limbs");
        let gen = |len: usize, mul: u64, xor: u64| -> Vec<u64> {
            (0..len)
                .map(|i| (i as u64).wrapping_mul(mul) ^ xor)
                .collect()
        };
        let a_bal = gen(n_bal, 0x9E37_79B9_7F4A_7C15, 0xFFFF_0000_0000_0001);
        let b_bal = gen(n_bal, 0xBF58_476D_1CE4_E5B9, 0x8000_0000_FFFF_FFFF);
        let a_unbal = gen(
            2 * n_unbal + 5,
            0x94D0_49BB_1331_11EB,
            0xAAAA_5555_AAAA_5555,
        );
        let b_unbal = gen(n_unbal, 0xBF58_476D_1CE4_E5B9, 0x8000_0000_FFFF_FFFF);
        for (a, b, tag) in [
            (&a_bal[..], &b_bal[..], "kara_balanced"),
            (&a_unbal[..], &b_unbal[..], "kara_unbalanced"),
        ] {
            assert!(
                !is_school(a.len(), b.len()),
                "{tag} ({}x{}) must enter karatsuba_core_uninit",
                a.len(),
                b.len()
            );
            let len = a.len() + b.len() - 1;
            let mut want = vec![0u64; len];
            let want_c = mul_buf(a, b, &mut want);
            let mut od = vec![0u64; len];
            let cd = karatsuba_entry_dyn(a, b, &mut od);
            let mut os = vec![0u64; len];
            let cs = karatsuba_entry_static::<512>(a, b, &mut os);
            assert_eq_result(&od, cd, &want, want_c, tag);
            assert_eq_result(&os, cs, &want, want_c, tag);
        }
    }

    // 1c. Degenerate / carry-extreme operands for Toom-(3,3), Toom-(3,2), and Toom-3 square
    // (`trim_top` shortening, all-zero middle, `b0 < b1` vs `b0 > b1` vs `b0 == b1`, max carry).
    {
        let zero_mid = [1u64, 0, 0, 0, 0, 0, 0, 0, 1];
        let all_max = [u64::MAX; 9];
        let b_lo_lt_hi = [0u64, 0, 0, 1, 2, 3]; // b0 < b1 in Toom-(3,2)
        let b_lo_eq_hi = [7u64, 8, 9, 7, 8, 9]; // b0 == b1 -> bsm1 == 0
        let b_lo_gt_hi = [u64::MAX, u64::MAX, u64::MAX, 1, 0, 0]; // b0 > b1
        for (a, b, tag) in [
            (&zero_mid[..], &zero_mid[..], "toom33_zero_mid"),
            (&all_max[..], &all_max[..], "toom33_all_max"),
            (&zero_mid[..], &b_lo_lt_hi[..], "toom32_b0_lt_b1"),
            (&all_max[..], &b_lo_eq_hi[..], "toom32_b0_eq_b1"),
            (&all_max[..], &b_lo_gt_hi[..], "toom32_b0_gt_b1"),
        ] {
            let len = a.len() + b.len() - 1;
            let (want, want_c) = mul_ref_parts(a, b);
            let mut od = vec![0u64; len];
            let cd = toom_3_entry_dyn_at(a, b, &mut od, 5);
            let mut os = vec![0u64; len];
            let cs = toom_3_entry_static_at::<32>(a, b, &mut os, 5);
            assert_eq_result(&od, cd, &want, want_c, tag);
            assert_eq_result(&os, cs, &want, want_c, tag);
        }
        for (x, tag) in [
            (&zero_mid[..], "toom3_sqr_zero_mid"),
            (&all_max[..], "toom3_sqr_all_max"),
            (&[0u64; 9][..], "toom3_sqr_all_zero"),
        ] {
            let len = 2 * x.len() - 1;
            let (want, want_c) = sqr_ref_parts(x);
            let mut od = vec![0u64; len];
            let cd = toom_3_sqr_entry_dyn_at(x, &mut od, 5);
            let mut os = vec![0u64; len];
            let cs = toom_3_sqr_entry_static_at::<32>(x, &mut os, 5);
            assert_eq_result(&od, cd, &want, want_c, tag);
            assert_eq_result(&os, cs, &want, want_c, tag);
        }
    }

    // 2. Squares: sqr_dyn / sqr_static / karatsuba_sqr_entry_* / toom_3_sqr_entry_*.
    {
        let len = 2 * a9.len() - 1;
        let (want, want_c) = sqr_ref_parts(&a9);
        for (name, got_c, got) in [
            {
                let mut o = vec![0u64; len];
                let c = sqr_dyn(&a9, &mut o);
                ("sqr_dyn", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = sqr_static::<32>(&a9, &mut o);
                ("sqr_static", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = karatsuba_sqr_entry_dyn(&a9, &mut o);
                ("kara_sqr_dyn", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = karatsuba_sqr_entry_static::<32>(&a9, &mut o);
                ("kara_sqr_static", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = toom_3_sqr_entry_dyn_at(&a9, &mut o, 5);
                ("toom3_sqr_dyn", c, o)
            },
            {
                let mut o = vec![0u64; len];
                let c = toom_3_sqr_entry_static_at::<32>(&a9, &mut o, 5);
                ("toom3_sqr_static", c, o)
            },
        ] {
            assert_eq_result(&got, got_c, &want, want_c, name);
        }
    }

    // 3. Guarded high products & squares (both inline full_len <= N and split full_len > N static paths).
    {
        let mut out_d = [0u64; 5];
        let c_d = hi_mul_guarded_dyn(&a9, &b9, &mut out_d);
        let mut out_s_inline = [0u64; 5];
        let c_si = hi_mul_guarded_static::<32>(&a9, &b9, &mut out_s_inline);
        let mut out_s_split = [0u64; 5];
        let c_ss = hi_mul_guarded_static::<10>(&a9, &b9, &mut out_s_split);
        assert_eq!((out_d, c_d), (out_s_inline, c_si));
        assert_eq!((out_d, c_d), (out_s_split, c_ss));

        let mut sd = [0u64; 5];
        let c_sd = hi_sqr_guarded_dyn(&a9, &mut sd);
        let mut ssi = [0u64; 5];
        let c_ssi = hi_sqr_guarded_static::<32>(&a9, &mut ssi);
        let mut sss = [0u64; 5];
        let c_sss = hi_sqr_guarded_static::<10>(&a9, &mut sss);
        assert_eq!((sd, c_sd), (ssi, c_ssi));
        assert_eq!((sd, c_sd), (sss, c_sss));
    }

    // 4. Middle products (row, col, dyn, static).
    {
        let long = &a9[..7];
        let short = &b9[..4];
        let mut o_buf = [0u64; 4];
        let mut o_row = [0u64; 4];
        let mut o_col = [0u64; 4];
        let mut o_dyn = [0u64; 4];
        let mut o_sta = [0u64; 4];
        let c_buf = mid_mul_buf(long, short, &mut o_buf);
        let c_row = mid_mul_buf_by_rows(long, short, &mut o_row);
        let c_col = mid_mul_buf_cols(long, short, &mut o_col);
        let c_dyn = mid_mul_dyn(long, short, &mut o_dyn);
        let c_sta = mid_mul_static::<16>(long, short, &mut o_sta);
        assert_eq!((o_buf, c_buf), (o_row, c_row));
        assert_eq!((o_buf, c_buf), (o_col, c_col));
        assert_eq!((o_buf, c_buf), (o_dyn, c_dyn));
        assert_eq!((o_buf, c_buf), (o_sta, c_sta));
    }

    // 5. powi_dyn_entry, powi_static_entry, and sqr_mod_bnm1_dyn (SqrFold path).
    {
        let base = &[0xDEAD_BEEF_CAFE_BABEu64, 0x1234];
        let (_, max) = powi_sz(base, 5);
        let mut pd = vec![0u64; max];
        let mut ps = vec![0u64; max];
        powi_dyn_entry(base, 5, &mut pd);
        powi_static_entry::<16>(base, 5, &mut ps);
        assert_eq!(pd, ps);

        let mut mod_fold = [0u64; 10];
        sqr_mod_bnm1_dyn(&a9, &mut mod_fold);
        let mut full_sq = [0u64; 18];
        sqr_buf(&a9, &mut full_sq);
        let mut mod_want = [0u64; 10];
        crate::utils::utils::fold_mod_bnm1(&full_sq, &mut mod_want);
        assert_eq!(mod_fold, mod_want);
    }

    // 6. Small FFT & NTT products / squares / cyclic squares (tests external-crate scratch init).
    // `bigbits-fft` (NEON `fcmla` asm) and `bigbits-ntt` (NEON `sqrdmulh` intrinsic) use
    // aarch64 ops Miri does not support, so run this block outside Miri.
    #[cfg(not(miri))]
    {
        let (want, want_c) = mul_ref_parts(&a9, &b9);
        let mut f_d = [0u64; 17];
        let mut f_s = [0u64; 17];
        let mut n_d = [0u64; 17];
        let mut n_s = [0u64; 17];
        let cf_d = fft_entry_dyn_at(&a9, &b9, &mut f_d, &FFT_ONE);
        let cf_s = fft_entry_static_at::<32>(&a9, &b9, &mut f_s, &FFT_ONE);
        let cn_d = ntt_entry_dyn_at(&a9, &b9, &mut n_d, &NTT_ONE);
        let cn_s = ntt_entry_static_at::<32>(&a9, &b9, &mut n_s, &NTT_ONE);
        assert_eq_result(&f_d, cf_d, &want, want_c, "fft_entry_dyn_at");
        assert_eq_result(&f_s, cf_s, &want, want_c, "fft_entry_static_at");
        assert_eq_result(&n_d, cn_d, &want, want_c, "ntt_entry_dyn_at");
        assert_eq_result(&n_s, cn_s, &want, want_c, "ntt_entry_static_at");

        let mut mod_d = [0u64; 16];
        let mut mod_s = [0u64; 16];
        let mut mod_ntt = [0u64; 16];
        fft_sqr_mod_bnm1_dyn_at(&a9, &mut mod_d, &FFT_ONE);
        fft_sqr_mod_bnm1_static_at::<32>(&a9, &mut mod_s, &FFT_ONE);
        ntt_sqr_mod_bnm1_dyn_at(&a9, &mut mod_ntt, &NTT_ONE);
        assert_eq!(mod_d, mod_s);
        assert_eq!(mod_d, mod_ntt);
    }
}

#[test]
fn test_mid_mul_buf_four_rows_bit_identical() {
    use rand::{rngs::StdRng, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0x4D1D_4004_F00D);
    let sizes: Vec<usize> = (4..=36).chain([48, 64, 96]).collect();
    for n in sizes {
        let cases = [
            (vec![0u64; 2 * n - 1], vec![0u64; n]),
            (vec![u64::MAX; 2 * n - 1], vec![u64::MAX; n]),
            (
                (0..2 * n - 1)
                    .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                    .collect(),
                (0..n)
                    .map(|i| if i % 2 == 0 { u64::MAX } else { 0 })
                    .collect(),
            ),
            (
                super::structured_vec(2 * n - 1, &mut rng),
                super::structured_vec(n, &mut rng),
            ),
            (
                rand_nonzero_vec(2 * n - 1, n as u64 * 17 + 3),
                rand_nonzero_vec(n, n as u64 * 31 + 5),
            ),
        ];
        for (long, short) in cases {
            let mut out_cols = vec![0xDEAD_BEEF; n];
            let mut out_rows = vec![0xCAFE_BABE; n];
            let mut out_4row = vec![0x5CA7_C4ED; n];
            let top_cols = mid_mul_buf_cols(&long, &short, &mut out_cols);
            let top_rows = mid_mul_buf_by_rows(&long, &short, &mut out_rows);
            let top_4row = mid_mul_buf_by_four_rows(&long, &short, &mut out_4row);
            assert_eq!(
                (out_4row.as_slice(), top_4row),
                (out_cols.as_slice(), top_cols),
                "mid_mul_buf_by_four_rows vs cols mismatch at n = {n}"
            );
            assert_eq!(
                (out_4row.as_slice(), top_4row),
                (out_rows.as_slice(), top_rows),
                "mid_mul_buf_by_four_rows vs rows mismatch at n = {n}"
            );
        }
    }
}

#[test]
fn test_kara_toom_trim_poison_and_hi_sqr_guarded_miri() {
    use crate::utils::utils::{buf_len, cmp_buf};

    const POISON: u64 = 0xDEAD_BEEF_CAFE_BABE;
    const TAIL_SENTINEL: u64 = 0x1122_3344_5566_7788;

    // 1. Sparse, zero-half, zero-third, and exact-canceling Toom-3 / Karatsuba operands
    // with poisoned outputs (exact and oversized) and low leaf cutoffs so recursion exercises
    // both `toom_33`, `toom_32`, `split_mul`, `karatsuba_core_balanced`, `karatsuba_sqr_core`,
    // and `toom_3_sqr_core` under Miri and debug scratch poisoning.
    let shapes: &[(usize, usize)] = &[
        (6, 6),
        (9, 6),
        (10, 4),
        (12, 7),
        (13, 13),
        (15, 9),
        (16, 11),
        (18, 6),
        (21, 14),
    ];
    for &(l, s) in shapes {
        let k = l.div_ceil(3);
        let half = l / 2;
        let a_cases: [Vec<u64>; 6] = [
            // All zero
            vec![0u64; l],
            // Only low limb nonzero
            {
                let mut v = vec![0u64; l];
                v[0] = 0xFFFF_FFFF_FFFF_FFFB;
                v
            },
            // Only high limb nonzero
            {
                let mut v = vec![0u64; l];
                v[l - 1] = 1;
                v
            },
            // Zero low half / zero high half
            {
                let mut v = vec![0u64; l];
                for x in &mut v[..half] {
                    *x = u64::MAX;
                }
                v
            },
            // a0 + a2 == a1 => a(-1) == 0 (exact Toom-3 evaluation cancellation!)
            {
                let mut v = vec![0u64; l];
                let lo = 0x0123_4567_89AB_CDEFu64;
                let hi = 0x1111_2222_3333_4444u64;
                v[0] = lo;
                if 2 * k < l {
                    v[2 * k] = hi;
                }
                if k < l {
                    v[k] = lo.wrapping_add(if 2 * k < l { hi } else { 0 });
                }
                v
            },
            // Sparse mixed limbs with interior zeros
            (0..l)
                .map(|i| if i % 4 == 0 { u64::MAX - i as u64 } else { 0 })
                .collect(),
        ];
        let b_cases: [Vec<u64>; 4] = [
            vec![0u64; s],
            {
                let mut v = vec![0u64; s];
                v[0] = 7;
                if s > 1 {
                    v[s - 1] = 0x8000_0000_0000_0001;
                }
                v
            },
            // b0 == b1 => b(-1) == 0 in toom_32!
            {
                let mut v = vec![0u64; s];
                if k < s {
                    for i in 0..(s - k).min(k) {
                        let val = 0xAAAA_5555_0000_0001u64.wrapping_add(i as u64);
                        v[i] = val;
                        v[k + i] = val;
                    }
                } else {
                    v[0] = u64::MAX;
                }
                v
            },
            (0..s)
                .map(|i| if i % 3 == 1 { u64::MAX } else { 0 })
                .collect(),
        ];

        for a in &a_cases {
            for b in &b_cases {
                let exact_len = l + s - 1;
                let mut want = vec![0u64; exact_len];
                let want_of = mul_buf(a, b, &mut want);

                // Exact-length poisoned outputs
                let mut out_kd = vec![POISON; exact_len];
                let of_kd = karatsuba_entry_dyn(a, b, &mut out_kd);
                assert_eq!((out_kd.as_slice(), of_kd), (want.as_slice(), want_of));

                let mut out_ks = vec![POISON; exact_len];
                let of_ks = karatsuba_entry_static::<64>(a, b, &mut out_ks);
                assert_eq!((out_ks.as_slice(), of_ks), (want.as_slice(), want_of));

                let mut out_td = vec![POISON; exact_len];
                let of_td = toom_3_entry_dyn_at(a, b, &mut out_td, TOOM_3_MIN_LEAF);
                assert_eq!((out_td.as_slice(), of_td), (want.as_slice(), want_of));

                let mut out_ts = vec![POISON; exact_len];
                let of_ts = toom_3_entry_static_at::<64>(a, b, &mut out_ts, TOOM_3_MIN_LEAF);
                assert_eq!((out_ts.as_slice(), of_ts), (want.as_slice(), want_of));

                // Oversized output (+3 limbs), all poisoned: product fits in l + s limbs
                // (of == 0) and extra tail limbs must be zeroed (matching absorb_top contract).
                let mut wide = vec![POISON; l + s + 3];
                wide[l + s..].fill(TAIL_SENTINEL);
                let of_w = toom_3_entry_dyn_at(a, b, &mut wide, TOOM_3_MIN_LEAF);
                assert_eq!(of_w, 0);
                assert_eq!(&wide[..exact_len], want.as_slice());
                assert_eq!(wide[exact_len], want_of);
                assert_eq!(&wide[l + s..], &[0; 3]);
            }
        }
    }

    // 2. Squaring (Karatsuba + Toom-3 dyn/static) with sparse/zero/canceling inputs
    for &n in &[6usize, 9, 12, 15, 19] {
        let k = n.div_ceil(3);
        let cases: [Vec<u64>; 5] = [
            vec![0u64; n],
            {
                let mut v = vec![0u64; n];
                v[0] = u64::MAX;
                v
            },
            {
                let mut v = vec![0u64; n];
                v[n - 1] = u64::MAX;
                v
            },
            {
                let mut v = vec![0u64; n];
                v[0] = 0x5555_5555_5555_5555;
                if 2 * k < n {
                    v[2 * k] = 0x3333_3333_3333_3333;
                }
                v[k] = v[0].wrapping_add(if 2 * k < n { v[2 * k] } else { 0 });
                v
            },
            (0..n)
                .map(|i| if i % 3 == 0 { u64::MAX } else { 0 })
                .collect(),
        ];
        for x in &cases {
            let exact_len = 2 * n - 1;
            let mut want = vec![0u64; exact_len];
            let want_of = sqr_buf(x, &mut want);

            let mut out_kd = vec![POISON; exact_len];
            let of_kd = karatsuba_sqr_entry_dyn(x, &mut out_kd);
            assert_eq!((out_kd.as_slice(), of_kd), (want.as_slice(), want_of));

            let mut out_ks = vec![POISON; exact_len];
            let of_ks = karatsuba_sqr_entry_static::<64>(x, &mut out_ks);
            assert_eq!((out_ks.as_slice(), of_ks), (want.as_slice(), want_of));

            let mut out_td = vec![POISON; exact_len];
            let of_td = toom_3_sqr_entry_dyn_at(x, &mut out_td, TOOM_3_MIN_LEAF);
            assert_eq!((out_td.as_slice(), of_td), (want.as_slice(), want_of));

            let mut out_ts = vec![POISON; exact_len];
            let of_ts = toom_3_sqr_entry_static_at::<64>(x, &mut out_ts, TOOM_3_MIN_LEAF);
            assert_eq!((out_ts.as_slice(), of_ts), (want.as_slice(), want_of));
        }
    }

    // 3. `hi_sqr_guarded_dyn` and `hi_sqr_guarded_static` across guard lengths 0, 1, 2
    // and both MSB = 0 and MSB = 1 on guard limbs (plus exact split fallback when 2*(g+t) > N).
    for &(n, out_len) in &[
        (3usize, 3usize), // g = 0
        (4, 3),           // g = 1
        (5, 3),           // g = 2
        (6, 4),           // g = 2
        (8, 5),           // g = 2
        (10, 6),          // g = 2
        (10, 10),         // g = 0 (out_len == n)
        (12, 9),          // g = 2, forces split path on N = 16
    ] {
        let inputs: [Vec<u64>; 6] = [
            vec![0u64; n],
            vec![u64::MAX; n], // MSB = 1 on all guard limbs + max carry
            (0..n).map(|i| 1u64 << (i % 64)).collect(),
            (0..n)
                .map(|i| 0x7FFF_FFFF_FFFF_FFFFu64.wrapping_sub(i as u64 * 13))
                .collect(), // MSB = 0 on guard limbs
            (0..n)
                .map(|i| 0x8000_0000_0000_0000u64 | (i as u64 * 0x1010_1010_1010_1011))
                .collect(), // MSB = 1, low bits varied
            {
                // Low guard MSB = 1, high guard MSB = 0 (carry between guard limbs)
                let mut v = vec![0xFFFF_FFFF_FFFF_FFFEu64; n];
                let core_start = n.saturating_sub(out_len);
                if core_start >= 1 {
                    v[core_start - 1] = 0x7FFF_FFFF_FFFF_FFFF;
                }
                v
            },
        ];
        for x in &inputs {
            // Exact reference via guarded truncation matching `hi_guard_split`
            let mut want = vec![0u64; out_len];
            let full_len = 2 * n;
            let mut full = vec![0u64; full_len];
            sqr_buf(x, &mut full);

            let mut out_d = vec![POISON; out_len];
            let top_d = hi_sqr_guarded_dyn(x, &mut out_d);

            // Also compare directly against `hi_mul_guarded_dyn(x, x, ...)` (must be BIT-IDENTICAL!)
            let mut out_mul_d = vec![POISON; out_len];
            let top_mul_d = hi_mul_guarded_dyn(x, x, &mut out_mul_d);
            assert_eq!(
                (out_d.as_slice(), top_d),
                (out_mul_d.as_slice(), top_mul_d),
                "hi_sqr_guarded_dyn must be bit-identical to hi_mul_guarded_dyn(x, x) at n={n}, out={out_len}"
            );

            // Static single-product path (N = 32 fits all these)
            let mut out_s32 = vec![POISON; out_len];
            let top_s32 = hi_sqr_guarded_static::<32>(x, &mut out_s32);
            assert_eq!(
                (out_s32.as_slice(), top_s32),
                (out_mul_d.as_slice(), top_mul_d),
                "hi_sqr_guarded_static::<32> mismatch at n={n}, out={out_len}"
            );

            // Static split path (N = 16: for n=12, out=9, full_len > 16)
            let mut out_s16 = vec![POISON; out_len];
            let top_s16 = hi_sqr_guarded_static::<16>(x, &mut out_s16);
            let mut out_mul_s16 = vec![POISON; out_len];
            let top_mul_s16 = hi_mul_guarded_static::<16>(x, x, &mut out_mul_s16);
            // Both guarded windows must stay within 1 ulp of exact high square
            want.copy_from_slice(&full[full_len - 1 - out_len..full_len - 1]);
            let want_top = full[full_len - 1];
            let check_ulp = |got: &[u64], got_top: u64, label: &str| {
                let mut diff = vec![0u64; out_len + 1];
                let mut ref_w = want.clone();
                ref_w.push(want_top);
                let mut got_w = got.to_vec();
                got_w.push(got_top);
                assert!(
                    cmp_buf(&ref_w, &got_w) != core::cmp::Ordering::Less,
                    "{label} exceeded exact at n={n}, out={out_len}"
                );
                sub_into(&mut diff, &ref_w, &got_w);
                assert!(
                    buf_len(&diff) <= 1 && diff[0] <= 1,
                    "{label} > 1 ulp error at n={n}, out={out_len}: diff={diff:?}"
                );
            };
            check_ulp(&out_d, top_d, "hi_sqr_guarded_dyn");
            check_ulp(&out_s16, top_s16, "hi_sqr_guarded_static::<16>");
            check_ulp(&out_mul_s16, top_mul_s16, "hi_mul_guarded_static::<16>");
        }
    }
}

#[test]
fn test_kara_toom_trim_large_sparse() {
    const POISON: u64 = 0xDEAD_BEEF_CAFE_BABE;
    // Larger shapes exercising real production cutoffs (schoolbook + Karatsuba + Toom-3)
    for &(l, s) in &[(120usize, 120usize), (150, 95), (200, 70), (240, 240)] {
        let mut a = vec![0u64; l];
        let mut b = vec![0u64; s];
        for i in (0..l).step_by(7) {
            a[i] = 0xF0F0_0F0F_AAAA_5555u64.wrapping_mul(i as u64 + 1);
        }
        // Leave top third of b zero to stress trimming at every level
        for i in (0..s / 2).step_by(5) {
            b[i] = 0xFFFF_FFFF_FFFF_FFFFu64 ^ (i as u64);
        }
        let exact_len = l + s - 1;
        let mut want = vec![0u64; exact_len];
        let want_of = mul_buf(&a, &b, &mut want);

        for (label, got, of) in [
            ("kara_dyn", {
                let mut o = vec![POISON; exact_len];
                let c = karatsuba_entry_dyn(&a, &b, &mut o);
                (o, c)
            }),
            ("toom_dyn", {
                let mut o = vec![POISON; exact_len];
                let c = toom_3_entry_dyn(&a, &b, &mut o);
                (o, c)
            }),
            ("toom_static", {
                let mut o = vec![POISON; exact_len];
                let c = toom_3_entry_static::<512>(&a, &b, &mut o);
                (o, c)
            }),
        ]
        .into_iter()
        .map(|(l, (o, c))| (l, o, c))
        {
            assert_eq!(
                (got.as_slice(), of),
                (want.as_slice(), want_of),
                "{label} mismatch at ({l}, {s})"
            );
        }

        // Sparse squaring
        let mut want_sq = vec![0u64; 2 * l - 1];
        let want_sq_of = sqr_buf(&a, &mut want_sq);
        let mut got_sq = vec![POISON; 2 * l - 1];
        let got_sq_of = toom_3_sqr_entry_dyn(&a, &mut got_sq);
        assert_eq!(
            (got_sq.as_slice(), got_sq_of),
            (want_sq.as_slice(), want_sq_of),
            "toom_3_sqr_entry_dyn mismatch at l={l}"
        );
    }
}

#[test]
fn test_find_toom_3_scratch_at_and_fft_plan_reuse() {
    // 1. `find_toom_3_scratch_at` is bounded by `find_toom_3_scratch`, shrinks when leaf is large,
    // and suffices across balanced, unbalanced, and sparse/trimmed operands at every tested leaf.
    for &(l, s) in &[
        (60usize, 60usize),
        (150, 150),
        (240, 150),
        (300, 110),
        (420, 420),
    ] {
        let general = find_toom_3_scratch(l, s);
        for &leaf in &[TOOM_3_MIN_LEAF, 16, 64, 140, 300] {
            let at = find_toom_3_scratch_at(l, s, leaf);
            assert!(
                at <= general,
                "find_toom_3_scratch_at({l}, {s}, {leaf}) = {at} > {general}"
            );
            // Run `toom_3_entry_dyn_at` and `toom_3_entry_static_at` with both dense and sparse operands
            let a_dense = rand_nonzero_vec(l, (l * 13 + leaf) as u64);
            let b_dense = rand_nonzero_vec(s, (s * 29 + leaf) as u64);
            let mut want = vec![0u64; l + s - 1];
            let want_of = mul_buf(&a_dense, &b_dense, &mut want);
            let mut got = vec![0xDEAD_BEEF; l + s - 1];
            let got_of = toom_3_entry_dyn_at(&a_dense, &b_dense, &mut got, leaf);
            assert_eq!((got.as_slice(), got_of), (want.as_slice(), want_of));

            if l + s - 1 <= 512 {
                let mut got_s = vec![0xCAFE_BABE; l + s - 1];
                let got_s_of = toom_3_entry_static_at::<512>(&a_dense, &b_dense, &mut got_s, leaf);
                assert_eq!((got_s.as_slice(), got_s_of), (want.as_slice(), want_of));
            }
        }
        // Higher leaf must not exceed general bound; at 420x420 with leaf=140, should be strictly tighter.
        assert!(find_toom_3_scratch_at(420, 420, 140) < find_toom_3_scratch(420, 420));
    }

    // 2. `find_toom_3_sqr_scratch_at` bounded by `find_toom_3_sqr_scratch` and works on dyn + static.
    for &n in &[40usize, 120, 260] {
        let general = find_toom_3_sqr_scratch(n);
        let x = rand_nonzero_vec(n, n as u64 * 41 + 7);
        let mut want = vec![0u64; 2 * n - 1];
        let want_of = sqr_buf(&x, &mut want);
        for &leaf in &[TOOM_3_MIN_LEAF, 32, 120, 300] {
            let at = find_toom_3_sqr_scratch_at(n, leaf);
            assert!(at <= general);
            let mut got = vec![0xDEAD_BEEF; 2 * n - 1];
            let got_of = toom_3_sqr_entry_dyn_at(&x, &mut got, leaf);
            assert_eq!((got.as_slice(), got_of), (want.as_slice(), want_of));
            if 2 * n - 1 <= 512 {
                let mut got_s = vec![0xCAFE_BABE; 2 * n - 1];
                let got_s_of = toom_3_sqr_entry_static_at::<512>(&x, &mut got_s, leaf);
                assert_eq!((got_s.as_slice(), got_s_of), (want.as_slice(), want_of));
            }
        }
    }

    // 3. `mul_dyn` / `sqr_dyn` FFT plan reuse with both normalized and leading-zero-padded operands
    // well above `fft_calm` (pooled == true).
    for &n in &[1024usize, 1536] {
        let a = rand_nonzero_vec(n, n as u64 + 101);
        let b = rand_nonzero_vec(n, n as u64 + 202);
        let mut want = vec![0u64; 2 * n - 1];
        let want_of = fft_entry_dyn(&a, &b, &mut want);
        let mut got = vec![0xDEAD_BEEF; 2 * n - 1];
        let got_of = mul_dyn(&a, &b, &mut got);
        assert_eq!((got.as_slice(), got_of), (want.as_slice(), want_of));

        // Leading-zero-padded inputs (orig_la != buf_len(a)) must NOT reuse mismatched plan.
        let mut a_pad = a.clone();
        a_pad.extend_from_slice(&[0; 37]);
        let mut b_pad = b.clone();
        b_pad.extend_from_slice(&[0; 19]);
        let mut got_pad = vec![0xDEAD_BEEF; a_pad.len() + b_pad.len() - 1];
        let got_pad_of = mul_dyn(&a_pad, &b_pad, &mut got_pad);
        assert_eq!(got_pad_of, 0);
        assert_eq!(&got_pad[..2 * n - 1], want.as_slice());
        assert_eq!(got_pad[2 * n - 1], want_of);
        assert!(got_pad[2 * n..].iter().all(|&x| x == 0));

        // Squaring normalized + leading-zero-padded
        let mut want_sq = vec![0u64; 2 * n - 1];
        let want_sq_of = sqr_dyn(&a, &mut want_sq);
        let mut got_sq_pad = vec![0xDEAD_BEEF; 2 * a_pad.len() - 1];
        let got_sq_pad_of = sqr_dyn(&a_pad, &mut got_sq_pad);
        assert_eq!(got_sq_pad_of, 0);
        assert_eq!(&got_sq_pad[..2 * n - 1], want_sq.as_slice());
        assert_eq!(got_sq_pad[2 * n - 1], want_sq_of);
        assert!(got_sq_pad[2 * n..].iter().all(|&x| x == 0));
    }
}

#[test]
fn test_lo_mul_buf_dyn_static() {
    use rand::{rngs::StdRng, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0x10_10_400D);
    // Edge cases: w = 0, empty operands, zero operands
    lo_mul_buf(&[1, 2], &[3, 4], &mut []);
    lo_mul_dyn(&[1, 2], &[3, 4], &mut []);
    lo_mul_static::<8>(&[1, 2], &[3, 4], &mut []);
    let mut z = [0xDEAD_BEEFu64; 4];
    lo_mul_buf(&[], &[1, 2], &mut z);
    assert_eq!(z, [0; 4]);
    z.fill(0xDEAD_BEEF);
    lo_mul_dyn(&[0, 0, 0], &[1, 2], &mut z);
    assert_eq!(z, [0; 4]);
    z.fill(0xDEAD_BEEF);
    lo_mul_static::<8>(&[1, 2], &[0, 0], &mut z);
    assert_eq!(z, [0; 4]);

    let shapes: &[(usize, usize, usize)] = &[
        (1, 1, 1),
        (1, 1, 2),
        (2, 2, 2),
        (2, 2, 3),
        (2, 2, 5),
        (5, 3, 4),
        (8, 8, 8),
        (15, 16, 16),
        (32, 32, 33),
        (64, 48, 65),
        (120, 120, 121),
        (180, 180, 181),
        (260, 260, 261),
        (600, 600, 601),
    ];
    for &(la, lb, w) in shapes {
        let cases = [
            (vec![u64::MAX; la], vec![u64::MAX; lb]),
            (
                super::structured_vec(la, &mut rng),
                super::structured_vec(lb, &mut rng),
            ),
            (
                rand_nonzero_vec(la, (la * 17 + w) as u64),
                rand_nonzero_vec(lb, (lb * 31 + w) as u64),
            ),
        ];
        for (a, b) in cases {
            let full_len = (la + lb).max(w);
            let mut full = vec![0u64; full_len];
            mul_dyn(&a, &b, &mut full);
            let want = &full[..w];

            if la <= 120 {
                let mut got_buf = vec![0xDEAD_BEEF; w];
                lo_mul_buf(&a, &b, &mut got_buf);
                assert_eq!(
                    got_buf.as_slice(),
                    want,
                    "lo_mul_buf mismatch ({la}, {lb}, w={w})"
                );
            }

            let mut got_dyn = vec![0xCAFE_BABE; w];
            lo_mul_dyn(&a, &b, &mut got_dyn);
            assert_eq!(
                got_dyn.as_slice(),
                want,
                "lo_mul_dyn mismatch ({la}, {lb}, w={w})"
            );

            if w <= 256 {
                let mut got_st = vec![0x5CA7_C4ED; w];
                lo_mul_static::<256>(&a, &b, &mut got_st);
                assert_eq!(
                    got_st.as_slice(),
                    want,
                    "lo_mul_static::<256> mismatch ({la}, {lb}, w={w})"
                );
            }
            // Exercise `w <= N` with `la + lb - 1 > N` split path (N = 128 at la=lb=120, w=121)
            if w <= 128 {
                let mut got_st = vec![0x5CA7_C4ED; w];
                lo_mul_static::<128>(&a, &b, &mut got_st);
                assert_eq!(
                    got_st.as_slice(),
                    want,
                    "lo_mul_static::<128> mismatch ({la}, {lb}, w={w})"
                );
            }
            // Exercise `w > N` fallback path (N = 32)
            if la <= 64 {
                let mut got_fb = vec![0x1234_5678; w];
                lo_mul_static::<32>(&a, &b, &mut got_fb);
                assert_eq!(
                    got_fb.as_slice(),
                    want,
                    "lo_mul_static::<32> fallback mismatch ({la}, {lb}, w={w})"
                );
            }
        }
    }
}

#[test]
fn test_mul_mod_bnm1_dyn_static() {
    use crate::utils::utils::fold_mod_bnm1;
    use rand::{rngs::StdRng, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0xB111_B111_0001);
    // m = 1, empty, zero, and canonical B^m - 1 -> 0
    for &m in &[1usize, 2, 5, 16, 17, 64] {
        let max_v = vec![u64::MAX; m];
        let one = vec![1u64];
        let x = rand_nonzero_vec(m, m as u64 * 13 + 7);
        // (B^m - 1) * x ≡ 0 mod (B^m - 1)
        let mut out_d = vec![0xDEAD_BEEF; m];
        let mut out_s = vec![0xCAFE_BABE; m];
        mul_mod_bnm1_dyn(&max_v, &x, &mut out_d);
        mul_mod_bnm1_static::<128>(&max_v, &x, &mut out_s);
        assert_eq!(out_d, vec![0; m], "canonical zero failed dyn m={m}");
        assert_eq!(out_s, vec![0; m], "canonical zero failed static m={m}");

        // (B^m - 1) * 1 ≡ 0 mod (B^m - 1) (fits in m limbs: a.len() + b.len() <= m+1)
        out_d.fill(0xDEAD_BEEF);
        out_s.fill(0xCAFE_BABE);
        mul_mod_bnm1_dyn(&max_v, &one, &mut out_d);
        mul_mod_bnm1_static::<128>(&max_v, &one, &mut out_s);
        assert_eq!(out_d, vec![0; m]);
        assert_eq!(out_s, vec![0; m]);

        // Empty / zero operands
        out_d.fill(0xDEAD_BEEF);
        mul_mod_bnm1_dyn(&[], &x, &mut out_d);
        assert_eq!(out_d, vec![0; m]);
        out_s.fill(0xCAFE_BABE);
        mul_mod_bnm1_static::<128>(&[0; 3], &x, &mut out_s);
        assert_eq!(out_s, vec![0; m]);
    }

    // Small, non-smooth, smooth cyclic FFT, and smooth cyclic NTT sizes
    let smooth_fft = bnm1_size(500);
    let smooth_large = bnm1_size(1200);
    let cases: &[(usize, usize, usize)] = &[
        (1, 1, 1),
        (2, 2, 3),
        (5, 3, 5),
        (17, 17, 17), // non-smooth
        (60, 60, 64),
        (120, 110, 128), // fits N=256 and wide on N=128
        (250, 200, 257), // non-smooth prime m
        (smooth_fft, smooth_fft - 1, smooth_fft),
        (smooth_fft, 12, smooth_fft), // thin short operand
        (smooth_large, smooth_large, smooth_large),
    ];
    for &(la, lb, m) in cases {
        for (a, b) in [
            (vec![u64::MAX; la], vec![u64::MAX; lb]),
            (
                super::structured_vec(la, &mut rng),
                super::structured_vec(lb, &mut rng),
            ),
            (
                rand_nonzero_vec(la, (la * 19 + m) as u64),
                rand_nonzero_vec(lb, (lb * 37 + m) as u64),
            ),
        ] {
            let mut full = vec![0u64; la + lb];
            mul_dyn(&a, &b, &mut full);
            let mut want = vec![0u64; m];
            fold_mod_bnm1(&full, &mut want);

            let mut got_d = vec![0xDEAD_BEEF; m];
            mul_mod_bnm1_dyn(&a, &b, &mut got_d);
            assert_eq!(got_d, want, "mul_mod_bnm1_dyn mismatch ({la},{lb},m={m})");

            if m == smooth_fft || m == smooth_large {
                let mut got_fft = vec![0xDEAD_BEEF; m];
                fft_mul_mod_bnm1_dyn(&a, &b, &mut got_fft);
                assert_eq!(got_fft, want, "fft_mul_mod_bnm1_dyn mismatch m={m}");

                let mut got_ntt = vec![0xDEAD_BEEF; m];
                ntt_mul_mod_bnm1_dyn(&a, &b, &mut got_ntt);
                assert_eq!(got_ntt, want, "ntt_mul_mod_bnm1_dyn mismatch m={m}");
            }

            if m <= 600 {
                let mut got_s = vec![0xCAFE_BABE; m];
                mul_mod_bnm1_static::<600>(&a, &b, &mut got_s);
                assert_eq!(
                    got_s, want,
                    "mul_mod_bnm1_static::<600> mismatch ({la},{lb},m={m})"
                );
            }
            if m <= 128 {
                let mut got_s128 = vec![0x5CA7_C4ED; m];
                mul_mod_bnm1_static::<128>(&a, &b, &mut got_s128);
                assert_eq!(
                    got_s128, want,
                    "mul_mod_bnm1_static::<128> mismatch ({la},{lb},m={m})"
                );
            }
        }
    }
}

#[test]
fn test_nr_shared_spectrum_providers() {
    use crate::utils::utils::{buf_len, cmp_buf};
    use rand::{rngs::StdRng, SeedableRng};

    let mut rng = StdRng::seed_from_u64(0x0D10_0404_5EC0);

    let check_hi_exact_or_1ulp =
        |a: &[u64], b: &[u64], got: &[u64], got_top: u64, exact_only: bool, label: &str| {
            let w = got.len();
            let mut full = vec![0u64; a.len() + b.len()];
            mul_dyn(a, b, &mut full);
            let n = full.len();
            let mut ref_w = full[n - 1 - w..n].to_vec();
            let mut got_w = got.to_vec();
            got_w.push(got_top);
            if exact_only {
                assert_eq!(got_w, ref_w, "{label} not exact");
            } else {
                assert!(
                    cmp_buf(&ref_w, &got_w) != core::cmp::Ordering::Less,
                    "{label} exceeded exact"
                );
                let mut diff = vec![0u64; w + 1];
                sub_into(&mut diff, &ref_w, &got_w);
                assert!(
                    buf_len(&diff) <= 1 && diff[0] <= 1,
                    "{label} > 1 ulp: diff={diff:?}"
                );
            }
            let _ = &mut ref_w;
        };

    // 1. `nr_rcp_shared_dyn`, `nr_rcp_shared_fft`, `nr_rcp_shared_ntt`
    for &s in &[4usize, 16, 64, 256, 600] {
        let d_cases = [
            (vec![u64::MAX; 2 * s - 1], vec![u64::MAX; s]),
            (
                super::structured_vec(2 * s - 1, &mut rng),
                super::structured_vec(s, &mut rng),
            ),
            (
                rand_nonzero_vec(2 * s - 1, s as u64 * 11 + 1),
                rand_nonzero_vec(s, s as u64 * 23 + 3),
            ),
        ];
        for (d, x) in d_cases {
            let mut ref_err = vec![0u64; s];
            let ref_carry = mid_mul_dyn(&d, &x, &mut ref_err);

            // Test e_len = s, s + 1, s + 2 (fallback on FFT, still exact on NTT!), and e_len = 0
            for &extra in &[0usize, 1, 2] {
                let e_len = s + extra;
                let out_len = e_len - 1;
                let ext_limbs: Vec<u64> = (0..extra)
                    .map(|i| 0xABCD_0001u64.wrapping_mul(i as u64 + 7))
                    .collect();

                // a) Live dispatcher `nr_rcp_shared_dyn`
                let mut err = vec![0xDEAD_BEEF; e_len + 2];
                let mut cor = vec![0xCAFE_BABE; out_len + 1];
                let (top, tag) = nr_rcp_shared_dyn(&d, &x, &mut err, &mut cor, |e, carry| {
                    assert_eq!(&e[..s], ref_err.as_slice());
                    assert_eq!(carry, ref_carry);
                    e[s..e_len].copy_from_slice(&ext_limbs);
                    Some((e_len, out_len, 42u32))
                })
                .expect("should not bail");
                assert_eq!(tag, 42u32);
                check_hi_exact_or_1ulp(
                    &x,
                    &err[..e_len],
                    &cor[..out_len],
                    top,
                    false,
                    &format!("nr_rcp_shared_dyn s={s} extra={extra}"),
                );

                // b) Explicit FFT shared path (must match `fft_mid_mul_dyn` bit-identically and be
                // 0-ulp exact on `cor` when extra <= 1)
                if s >= 16 {
                    let mut ref_err_f = vec![0u64; s];
                    let ref_carry_f = fft_mid_mul_dyn_at(&d, &x, &mut ref_err_f, &FFT_ONE);
                    let mut err_f = vec![0xDEAD_BEEF; e_len + 2];
                    let mut cor_f = vec![0xCAFE_BABE; out_len + 1];
                    let (top_f, _) =
                        nr_rcp_shared_fft(&d, &x, &mut err_f, &mut cor_f, &FFT_ONE, |e, carry| {
                            assert_eq!(&e[..s], ref_err_f.as_slice());
                            assert_eq!(carry, ref_carry_f);
                            e[s..e_len].copy_from_slice(&ext_limbs);
                            Some((e_len, out_len, ()))
                        })
                        .ok()
                        .flatten()
                        .expect("FFT shared should succeed");
                    check_hi_exact_or_1ulp(
                        &x,
                        &err_f[..e_len],
                        &cor_f[..out_len],
                        top_f,
                        extra <= 1,
                        &format!("nr_rcp_shared_fft s={s} extra={extra}"),
                    );

                    // c) Explicit NTT shared path (must match `ntt_mid_mul_dyn` bit-identically
                    // and be 0-ulp exact on `cor` for extra <= 2!)
                    let mut ref_err_n = vec![0u64; s];
                    let ref_carry_n = ntt_mid_mul_dyn_at(&d, &x, &mut ref_err_n, &NTT_ONE);
                    let mut err_n = vec![0xDEAD_BEEF; e_len + 2];
                    let mut cor_n = vec![0xCAFE_BABE; out_len + 1];
                    let (top_n, _) =
                        nr_rcp_shared_ntt(&d, &x, &mut err_n, &mut cor_n, &NTT_ONE, |e, carry| {
                            assert_eq!(&e[..s], ref_err_n.as_slice());
                            assert_eq!(carry, ref_carry_n);
                            e[s..e_len].copy_from_slice(&ext_limbs);
                            Some((e_len, out_len, ()))
                        })
                        .expect("NTT shared should succeed");
                    check_hi_exact_or_1ulp(
                        &x,
                        &err_n[..e_len],
                        &cor_n[..out_len],
                        top_n,
                        true,
                        &format!("nr_rcp_shared_ntt s={s} extra={extra}"),
                    );
                }
            }

            // Bailout path (`finish_band` returns `None`)
            let mut err_b = vec![0u64; s + 2];
            let mut cor_b = vec![0u64; s + 2];
            let res: Option<(u64, ())> =
                nr_rcp_shared_dyn(&d, &x, &mut err_b, &mut cor_b, |_, _| None);
            assert!(res.is_none());
        }
    }

    // 2. `nr_quo_shared_dyn`, `nr_quo_shared_fft`, `nr_quo_shared_ntt` (including nested `mid_mul_dyn`!)
    for &h in &[8usize, 64, 256, 600] {
        let n_top = super::structured_vec(2 * h + 1, &mut rng);
        let d_top = super::structured_vec(2 * h + 1, &mut rng);
        let x_norm = rand_nonzero_vec(h + 3, h as u64 * 41 + 9);
        let l = h - 1;
        let e_len = h + 1;
        let corr_lo_len = e_len + l - h + 1;

        // Reference via separate `hi_mul_dyn` + `mid_mul_dyn` + `hi_mul_dyn`
        let mut ref_hq = vec![0u64; h + 2];
        let ref_hq_top = hi_mul_dyn(&n_top, &x_norm, &mut ref_hq);
        let mut ref_err = vec![0u64; h + 4];
        let _ = mid_mul_dyn(&d_top, &ref_hq[1..], &mut ref_err[..h + 1]);
        let mut ref_corr = vec![0u64; corr_lo_len];
        let ref_corr_top = hi_mul_dyn(&x_norm, &ref_err[..e_len], &mut ref_corr);

        // a) Live `nr_quo_shared_dyn` with nested `mid_mul_dyn` inside `mid_step`
        let mut hq = vec![0xDEAD_BEEF; h + 2];
        let mut err = vec![0xDEAD_BEEF; h + 4];
        let mut corr = vec![0xCAFE_BABE; corr_lo_len + 1];
        let (hq_top, corr_top, _) = nr_quo_shared_dyn(
            &n_top,
            &x_norm,
            &mut hq,
            &mut err,
            &mut corr,
            |hq_lo, _ht, e| {
                // Nested `mid_mul_dyn` while `sx_guard` is live in `nr_quo_shared_dyn`!
                let _ = mid_mul_dyn(&d_top, &hq_lo[1..], &mut e[..h + 1]);
                Some((e_len, corr_lo_len, ()))
            },
        )
        .expect("nr_quo_shared_dyn should succeed");
        check_hi_exact_or_1ulp(
            &n_top,
            &x_norm,
            &hq,
            hq_top,
            false,
            &format!("nr_quo_shared_dyn hq h={h}"),
        );
        check_hi_exact_or_1ulp(
            &x_norm,
            &err[..e_len],
            &corr[..corr_lo_len],
            corr_top,
            false,
            &format!("nr_quo_shared_dyn corr h={h}"),
        );
        let _ = (ref_hq_top, ref_corr_top);

        // b) Explicit FFT and NTT shared paths
        if h >= 64 {
            let n_eff = &n_top[n_top.len().saturating_sub(h + 4)..];
            let mut hq_f = vec![0xDEAD_BEEF; h + 2];
            let mut err_f = vec![0xDEAD_BEEF; h + 4];
            let mut corr_f = vec![0xCAFE_BABE; corr_lo_len + 1];
            let (hq_tf, corr_tf, _) = nr_quo_shared_fft(
                n_eff,
                &x_norm,
                &mut hq_f,
                &mut err_f,
                &mut corr_f,
                &FFT_ONE,
                |hq_lo, _, e| {
                    let _ = mid_mul_dyn(&d_top, &hq_lo[1..], &mut e[..h + 1]);
                    Some((e_len, corr_lo_len, ()))
                },
            )
            .ok()
            .flatten()
            .expect("nr_quo_shared_fft should succeed");
            check_hi_exact_or_1ulp(
                n_eff,
                &x_norm,
                &hq_f,
                hq_tf,
                true,
                &format!("nr_quo_shared_fft hq h={h}"),
            );
            check_hi_exact_or_1ulp(
                &x_norm,
                &err_f[..e_len],
                &corr_f[..corr_lo_len],
                corr_tf,
                true,
                &format!("nr_quo_shared_fft corr h={h}"),
            );

            let mut hq_n = vec![0xDEAD_BEEF; h + 2];
            let mut err_n = vec![0xDEAD_BEEF; h + 4];
            let mut corr_n = vec![0xCAFE_BABE; corr_lo_len + 1];
            let (hq_tn, corr_tn, _) = nr_quo_shared_ntt(
                n_eff,
                &x_norm,
                &mut hq_n,
                &mut err_n,
                &mut corr_n,
                &NTT_ONE,
                |hq_lo, _, e| {
                    let _ = mid_mul_dyn(&d_top, &hq_lo[1..], &mut e[..h + 1]);
                    Some((e_len, corr_lo_len, ()))
                },
            )
            .expect("nr_quo_shared_ntt should succeed");
            assert_eq!((hq_n.as_slice(), hq_tn), (hq_f.as_slice(), hq_tf));
            assert_eq!(
                (&corr_n[..corr_lo_len], corr_tn),
                (&corr_f[..corr_lo_len], corr_tf)
            );
        }

        // Bailout path
        let mut hq_b = vec![0u64; h + 2];
        let mut err_b = vec![0u64; h + 4];
        let mut corr_b = vec![0u64; corr_lo_len + 1];
        let res: Option<(u64, u64, ())> = nr_quo_shared_dyn(
            &n_top,
            &x_norm,
            &mut hq_b,
            &mut err_b,
            &mut corr_b,
            |_, _, _| None,
        );
        assert!(res.is_none());
    }
}
