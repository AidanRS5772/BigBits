use super::rand_vec;
use crate::tuning::{k, resolved};
use crate::utils::consts::ln2_dyn;
use crate::utils::div::div_prim;
use crate::utils::mul::{mul_buf, mul_prim};
use crate::utils::trans::{
    agm_wins, dyn_ln_dispatch_at, dyn_ln_pick_at, exp_dyn, exp_dyn_at, exp_dyn_entry, exp_static,
    exp_static_at, exp_static_entry, ln_agm_dyn_at, ln_agm_serial, ln_agm_static_at,
    ln_agm_uses_par_terms, ln_dyn, ln_dyn_at, ln_dyn_entry, ln_net_inputs, ln_net_pool,
    ln_norm_lead_cancels, ln_static, ln_static_at, ln_static_entry, ln_ways, ExpError, LnAlg,
    LnError, LnPickKnobs, LN_NET_INPUTS, LOG2_PI,
};
use crate::utils::utils::{buf_len, cmp_buf, shl_buf, shr_buf, split_sh, sub_buf, trim_lz};
use crate::utils::CapacityError;
use std::cell::Cell;
use std::cmp::Ordering;

#[test]
fn test_log2_pi_accuracy() {
    // Miri intentionally perturbs `f64::log2` by up to a few ULPs.
    let tol = if cfg!(miri) { 4e-15 } else { 4e-16 };
    assert!((LOG2_PI - core::f64::consts::PI.log2()).abs() <= tol);
}

// e^x - 1 as a p-limb fraction by summing x^n / n! directly, with no binary splitting.
fn exp_oracle(x: &[u64], m: usize, p: usize) -> Vec<u64> {
    let mut xf = vec![0; p];
    for (i, &l) in x.iter().enumerate() {
        if let Some(j) = (p + i).checked_sub(m + x.len()) {
            xf[j] = l;
        }
    }
    let (mut sum, mut t, mut n) = (vec![0; p], xf.clone(), 1);
    let mut prod = vec![0; 2 * p];
    while t.iter().any(|&l| l != 0) {
        let carry = crate::utils::utils::add_buf(&mut sum, &t);
        assert!(!carry);
        // schoolbook, so the oracle shares no fast multiplication path with exp_dyn_entry
        prod[2 * p - 1] = mul_buf(&t, &xf, &mut prod[..2 * p - 1]);
        t.copy_from_slice(&prod[p..]);
        n += 1;
        div_prim(&mut t, n);
    }
    sum
}

fn check(x: &[u64], m: usize, l: usize, exp: impl Fn(&[u64], u64, &mut [u64]) -> u64) {
    // Trimming x's top zero limbs moves them into m, keeping x's value.
    let mut x = x.to_vec();
    let m = m + x.len();
    trim_lz(&mut x);
    let m = m - x.len();
    if x.is_empty() {
        return;
    }
    let mut got = vec![0; l];
    let z = exp(&x, m as u64, &mut got) as usize;
    let what = format!("x.len()={} m={m} l={l} z={z}", x.len());
    assert_ne!(got[l - 1], 0, "{what}: out's top limb must be nonzero");

    // e^x - 1 at p limbs: its top z limbs must be zero, and the l below them are out.
    let p = l + z + 3;
    let want = exp_oracle(&x, m, p);
    assert!(
        want[p - z..].iter().all(|&d| d == 0),
        "{what}: omitted limbs aren't zero"
    );
    assert_within_ulp(&got, &want[p - z - l..p - z], &what);
}

fn assert_within_ulp(got: &[u64], want: &[u64], what: &str) {
    let (hi, lo) = match cmp_buf(got, want) {
        Ordering::Less => (want, got),
        _ => (got, want),
    };
    let mut diff = hi.to_vec();
    sub_buf(&mut diff, lo);
    trim_lz(&mut diff);
    assert!(
        diff.len() <= 1 && diff.first().map_or(true, |&d| d <= 1),
        "{what}: diff={diff:?}"
    );
}

// e^X for X = 2^(64m) x, x's last limb worth 1, as (o, k): e^X = 2^(64k) o, with o an
// l-limb number in [1, 2^64) whose top limb is its integer part. Squares e^(X / 2^j)
// j times, so it shares neither ln(2) nor division with exp_dyn.
fn exp_full_oracle(x: &[u64], m: i64, l: usize) -> (Vec<u64>, u64) {
    let mut x = x.to_vec();
    let m = m as i128 - x.len() as i128;
    trim_lz(&mut x);
    // x's top limb is worth 2^(64m), so X < 2^(64m + bits) and y = X / 2^j < 2^-8.
    let m = m + x.len() as i128;
    let bits = 64 - x[x.len() - 1].leading_zeros() as i128;
    let j = (64 * m + bits + 8).max(0);
    // y = x 2^-fb, padded out to whole limbs for exp_oracle.
    let fb = j - 64 * (m - x.len() as i128 + 1);
    let pad = (64 - fb % 64) % 64;
    let mut y = x;
    y.push(0);
    shl_buf(&mut y, pad as u8);
    trim_lz(&mut y);
    let ym = ((fb + pad) / 64) as usize - y.len();

    let w = l + 4;
    let mut a = exp_oracle(&y, ym, w);
    a.push(1);
    // e^X = a 2^e throughout; every square keeps a's top w + 1 limbs.
    let mut e = -64 * w as i128;
    let mut prod = vec![0; 2 * w + 2];
    for _ in 0..j {
        prod[2 * w + 1] = mul_buf(&a, &a, &mut prod[..2 * w + 1]);
        let drop = buf_len(&prod) - w - 1;
        a.copy_from_slice(&prod[drop..drop + w + 1]);
        e = 2 * e + 64 * drop as i128;
    }
    let top = e + 64 * (w + 1) as i128 - 1 - a[w].leading_zeros() as i128;
    let k = top.div_euclid(64);
    let (sl, sb) = split_sh((64 * (k - l as i128 + 1) - e) as u64);
    let mut o = a[sl..].to_vec();
    shr_buf(&mut o, sb);
    assert!(o[l..].iter().all(|&d| d == 0));
    o.truncate(l);
    (o, k as u64)
}

type ExpFn<'a> = &'a dyn Fn(&[u64], i64, &mut [u64]) -> Result<u64, ExpError>;

// exp against exp_full_oracle within 1 ulp. Within an ulp of a power of 2^64 the
// two can pick neighboring exponents; the finer result then drops its low limb and
// both compare at the coarser scale.
fn check_full(x: &[u64], m: i64, l: usize, exp: ExpFn) {
    let what = format!("x.len()={} m={m} l={l}", x.len());
    let mut got = vec![0; l];
    let k = exp(x, m, &mut got).unwrap_or_else(|e| panic!("{what}: {e}"));
    assert_ne!(got[l - 1], 0, "{what}: out's top limb must be nonzero");
    let (want, kw) = exp_full_oracle(x, m, l);
    let what = format!("{what} k={k} kw={kw}");
    let coarse = |v: &[u64]| [&v[1..], &[0]].concat();
    match k.cmp(&kw) {
        Ordering::Equal => assert_within_ulp(&got, &want, &what),
        Ordering::Less if k + 1 == kw => assert_within_ulp(&coarse(&got), &want, &what),
        Ordering::Greater if kw + 1 == k => assert_within_ulp(&got, &coarse(&want), &what),
        _ => panic!("{what}: exponents too far apart"),
    }
}

fn one(l: usize) -> Vec<u64> {
    let mut v = vec![0; l];
    v[l - 1] = 1;
    v
}

fn exp_random(exp: ExpFn, ls: &[usize], mut seed: u64) {
    for &l in ls {
        for m in -3..=1 {
            for xl in [1, l, l + 2] {
                seed += 1;
                let mut x = rand_vec(xl, seed);
                if m == 1 {
                    // 2^64 <= X < 22 * 2^64 < 2^69 ln(2), so n / 64 fits i64
                    x[xl - 1] = x[xl - 1] % 21 + 1;
                }
                check_full(&x, m, l, exp);
            }
        }
    }
}

// X = c ln(2) leaves r near 0 or ln(2); when 64 divides c, e^X is near 2^c, where
// either neighboring exponent is right.
fn exp_near_ln2_multiples(exp: ExpFn, ls: &[usize]) {
    for &l in ls {
        for c in [1, 5, 63, 64, 65, 192, 64_000, 64_001] {
            let mut x = vec![0; l + 6];
            ln2_dyn(&mut x[..l + 5]);
            let top = mul_prim(&mut x[..l + 5], c);
            x[l + 5] = top;
            check_full(&x, 0, l, exp);
        }
    }
}

// Top zero limbs move into m; X = 0 and X below out's precision give exactly 1.
fn exp_zero_limbs_and_tiny(exp: ExpFn, ls: &[usize]) {
    let x = rand_vec(3, 7500);
    for &l in ls {
        let (mut a, mut b) = (vec![0; l], vec![0; l]);
        let ka = exp(&[x[0], x[1], 0, 0], 0, &mut a);
        let kb = exp(&x[..2], -2, &mut b);
        assert_eq!((ka, &a), (kb, &b));
        let ka = exp(&[x[0], x[1], x[2] % 22, 0], 2, &mut a);
        let kb = exp(&[x[0], x[1], x[2] % 22], 1, &mut b);
        assert_eq!((ka, &a), (kb, &b));

        for (x, m) in [
            (&[][..], 0),
            (&[0, 0], 5),
            (&[7], i64::MIN),
            (&[3, 0, 0], i64::MIN + 1),
            (&[u64::MAX], -(l as i64) - 3),
        ] {
            let mut out = vec![u64::MAX; l];
            assert_eq!(exp(x, m, &mut out), Ok(0), "x={x:?} m={m}");
            assert_eq!(out, one(l), "x={x:?} m={m}");
        }
    }
}

// n / 64 must fit i64: n < 2^69, i.e. X < 2^69 ln(2) ~ 22.18 * 2^64.
fn exp_overflow(exp: ExpFn, ls: &[usize]) {
    for &l in ls {
        let mut out = vec![0; l];
        for (x, m) in [
            (&[1][..], 2),
            (&[1], i64::MAX),
            (&[0, 23], 1),
            (&[u64::MAX, u64::MAX, 22], 1),
            (&[5, 1], 2),
        ] {
            assert_eq!(
                exp(x, m, &mut out),
                Err(ExpError::Overflow),
                "x={x:?} m={m}"
            );
        }
        // 2^69 times ln(2) truncated to two limbs, just under the bound: n = 2^69 - 1.
        let mut ln2 = [0; 2];
        ln2_dyn(&mut ln2);
        let x = [ln2[0] << 5, ln2[1] << 5 | ln2[0] >> 59, ln2[1] >> 59];
        assert_eq!(exp(&x, 1, &mut out), Ok(i64::MAX as u64));
        assert!(out[l - 1] >= 1 << 63);
        check_full(&x, 1, l, exp);
        check_full(&[0, 22], 1, l, exp);
    }
}

#[test]
fn test_exp_dyn_random() {
    exp_random(&exp_dyn, &[1, 2, 3, 8, 20], 7000);
}

#[test]
fn test_exp_dyn_large() {
    for (l, m) in [(64, 0), (64, 1), (150, -1), (150, 0)] {
        let mut x = rand_vec(l, l as u64 + 100);
        if m == 1 {
            x[l - 1] = x[l - 1] % 21 + 1;
        }
        check_full(&x, m, l, &exp_dyn);
    }
}

#[test]
fn test_exp_dyn_near_ln2_multiples() {
    exp_near_ln2_multiples(&exp_dyn, &[1, 2, 5, 12]);
}

#[test]
fn test_exp_dyn_zero_limbs_and_tiny() {
    exp_zero_limbs_and_tiny(&exp_dyn, &[1, 4]);
}

// m scales x's top limb: m = -1 is a full-precision X in [0, 1), and m = -(x.len()) puts X a
// limb below an output of x's length, where e^X is 1 to every limb. The tuner's exp workloads
// passed the second until 2026-11-11 and so timed nothing; they take `EXP_FRACTION` (-1) now.
#[test]
fn test_exp_scale_is_the_top_limbs() {
    for n in [2usize, 5, 40, 150] {
        let mut x = rand_vec(n, 0x51ed_270b + n as u64);
        x[n - 1] |= 1 << 63;
        let mut out = vec![0; n];
        assert_eq!(exp_dyn(&x, -(n as i64), &mut out).unwrap(), 0);
        assert!(
            out[n - 1] == 1 && out[..n - 1].iter().all(|&l| l == 0),
            "X sits below the frame at n = {n}"
        );
        // X >= 1/2, and e^X >= 1 + X: the first fraction limb is at least x's top limb, or the
        // integer part has passed 1.
        assert_eq!(exp_dyn(&x, -1, &mut out).unwrap(), 0);
        assert!(
            out[n - 1] == 2 || (out[n - 1] == 1 && out[n - 2] >= x[n - 1]),
            "a full-precision X at n = {n}"
        );
    }
}

#[test]
fn test_exp_dyn_overflow() {
    exp_overflow(&exp_dyn, &[1, 3]);
}

// X in [2^-(t + 1), 2^-t) for every t from 0 past the square count, which r's t leading
// zeros cut down to none.
fn exp_lead_sweep(exp: ExpFn, ls: &[usize], bits: u64) {
    for &l in ls {
        for t in 0..=bits + 2 {
            let mut x = rand_vec(l + 2, 9500 + t);
            x[l + 1] = x[l + 1] >> (t % 64) | 1 << (63 - t % 64);
            check_full(&x, -1 - (t / 64) as i64, l, exp);
        }
    }
}

// Every square count must give the same answer within 1 ulp; 0 takes none. From 61 squares
// their frame has a second extra limb, and from 125 a third.
#[test]
fn test_exp_dyn_sqr_counts() {
    for bits in [0, 1, 8, 24, 60, 61, 130] {
        let exp: ExpFn = &|x, m, out| exp_dyn_at(x, m, out, bits);
        let ls = [1, 4, 16];
        exp_random(exp, &ls, 9000);
        exp_near_ln2_multiples(exp, &ls);
        exp_zero_limbs_and_tiny(exp, &ls);
        exp_overflow(exp, &ls);
        exp_lead_sweep(exp, &ls, bits);
    }
}

// On two threads a 150-limb core sums its chunks in parallel, so exp takes no squares; on
// one it sums them serially, after the squares. Both must be right. The choice itself only
// changes the time: in 64 tries at n mod 64 = 63 the two never differed by a bit.
#[test]
fn test_exp_dyn_sqr_threads() {
    let l = 150;
    for threads in [1, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for seed in [9900, 9901] {
            let x = rand_vec(l + 1, seed);
            check_full(&x, 0, l, &|x, m, out| {
                pool.install(|| exp_dyn_at(x, m, out, 24))
            });
        }
    }
}

#[test]
fn test_exp_dyn_entry_random() {
    let mut seed = 0;
    for l in 1..=40 {
        for m in 0..3 {
            for xl in [1, 2, l / 2 + 1, l, l + 3] {
                seed += 1;
                let mut x = rand_vec(xl, seed);
                if m == 0 {
                    // keep x < 1/2 < ln(2)
                    *x.last_mut().unwrap() >>= 1 + seed % 5;
                }
                check(&x, m, l, exp_dyn_entry);
            }
        }
    }
}

#[test]
fn test_exp_dyn_entry_single_bit_and_sparse() {
    for l in [1, 2, 5, 17] {
        for m in 0..3 {
            for b in [1u64, 2, 63] {
                let mut x = vec![0; 4];
                x[3] = 1 << (63 - b);
                check(&x, m, l, exp_dyn_entry);
                // set bits far apart, so most chunks are zero
                x[0] = 1;
                x[1] = 1 << 40;
                check(&x, m, l, exp_dyn_entry);
            }
        }
    }
}

#[test]
fn test_exp_dyn_entry_near_ln2() {
    for l in [1, 2, 3, 8, 30] {
        for xl in [1, l, l + 2] {
            let mut x = vec![0; xl];
            ln2_dyn(&mut x);
            check(&x, 0, l, exp_dyn_entry);
        }
    }
}

// Tiny x, as argument reduction can produce: out must keep every limb significant
// however many leading zero limbs e^x - 1 has.
#[test]
fn test_exp_dyn_entry_large_m() {
    let mut seed = 1000;
    for l in 1..=8 {
        for m in [0, 1, 2, 5, l, l + 1, 2 * l, 40] {
            for xl in [1, 2, l + 2] {
                seed += 1;
                let mut x = rand_vec(xl, seed);
                if m == 0 {
                    // keep x < 1/2 < ln(2)
                    *x.last_mut().unwrap() >>= 1;
                }
                check(&x, m, l, exp_dyn_entry);
            }
            // Top bit at a limb boundary (64 divides t0), the only case with an extra zero limb.
            let mut x = rand_vec(l + 1, seed);
            *x.last_mut().unwrap() |= 1 << 63;
            check(&x, m.max(1), l, exp_dyn_entry);
            // x just under 2^-t0, the top of e^x - 1's range.
            check(&vec![u64::MAX; l + 1], m.max(1), l, exp_dyn_entry);
            check(&[1 << 63], m.max(1), l, exp_dyn_entry);
        }
    }
}

#[test]
fn test_exp_dyn_entry_large() {
    for (l, m) in [(64, 0), (150, 1), (300, 0)] {
        let mut x = rand_vec(l, l as u64);
        if m == 0 {
            *x.last_mut().unwrap() >>= 2;
        }
        check(&x, m, l, exp_dyn_entry);
    }
}

// Parallel chunks combine in the same order as the serial loop, so the two paths must
// agree bit for bit. A one-thread pool always takes the serial path.
#[test]
fn test_exp_dyn_entry_parallel_matches_serial() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let check_par_matches_serial = |x: &[u64], m: u64, l: usize| {
        let (mut par, mut ser) = (vec![0; l], vec![0; l]);
        let zp = exp_dyn_entry(x, m, &mut par);
        let zs = pool.install(|| exp_dyn_entry(x, m, &mut ser));
        let what = format!("x.len()={} m={m} l={l}", x.len());
        assert_eq!(zp, zs, "{what}: z");
        if k::exp::dyn_chunk_min_bits() == k::exp::dyn_chunk_par_min_bits() {
            assert_eq!(par, ser, "{what}: out");
        } else {
            assert_within_ulp(&par, &ser, &what);
        }
    };
    let mut seed = 2000;
    for l in (1..=64).chain([150, 300, 1000]) {
        for m in [0, 1, l as u64, 40] {
            seed += 1;
            let mut x = rand_vec(l, seed);
            if m == 0 {
                *x.last_mut().unwrap() >>= 1;
            }
            check_par_matches_serial(&x, m, l);
            // Sparse: most chunks are zero, so few run.
            let mut sparse = vec![0; l + 2];
            sparse[l + 1] = 1 << 40;
            sparse[0] = 1;
            check_par_matches_serial(&sparse, m, l);
        }
    }
    // A single-bit x has no chunks, only the first series.
    check_par_matches_serial(&[1 << 62], 0, 8);
}

// exp_static_entry against the oracle at N, from one limb to the most N allows,
// over the shapes the dynamic tests use.
fn static_entry_at<const N: usize>() {
    let exp = |x: &[u64], m, out: &mut [u64]| exp_static_entry::<N>(x, m, out).unwrap();
    let mut seed = 5000;
    let mut ls = vec![1, N / 2, N - 3];
    ls.retain(|&l| l + 3 <= N);
    ls.sort();
    ls.dedup();
    for &l in &ls {
        for m in [0, 1, 3, l + 1, 40] {
            for xl in [1, l, l + 3] {
                seed += 1;
                let mut x = rand_vec(xl, seed);
                if m == 0 {
                    *x.last_mut().unwrap() >>= 1;
                }
                check(&x, m, l, exp);
            }
            let mut sparse = vec![0; l + 2];
            sparse[0] = 1;
            sparse[l / 2] = 1 << 40;
            sparse[l + 1] = 1 << 61;
            check(&sparse, m, l, exp);
            check(&[1 << 60], m, l, exp);
            if m > 0 {
                let mut x = rand_vec(l + 1, seed);
                *x.last_mut().unwrap() |= 1 << 63;
                check(&x, m, l, exp);
                check(&vec![u64::MAX; l + 1], m, l, exp);
            }
        }
        for xl in [1, l, l + 2] {
            let mut x = vec![0; xl];
            ln2_dyn(&mut x);
            check(&x, 0, l, exp);
        }
    }
}

#[test]
fn test_exp_static_entry() {
    static_entry_at::<4>();
    static_entry_at::<5>();
    static_entry_at::<6>();
    static_entry_at::<8>();
    static_entry_at::<16>();
    static_entry_at::<64>();
}

// Wide enough for several chunks, which exp_static_entry sums in turn.
#[test]
fn test_exp_static_entry_several_chunks() {
    for (m, seed) in [(0, 6000), (1, 6001)] {
        let mut x = rand_vec(297, seed);
        if m == 0 {
            *x.last_mut().unwrap() >>= 1;
        }
        check(&x, m, 297, |x, m, out| {
            exp_static_entry::<300>(x, m, out).unwrap()
        });
    }
}

// Too small an N is the caller's to handle, so it's an error, not a panic.
#[test]
fn test_exp_static_entry_small_n() {
    let mut out = [u64::MAX; 6];
    let err = exp_static_entry::<8>(&[1 << 62], 0, &mut out);
    assert_eq!(err, Err(CapacityError { min_n: 9 }));
    assert_eq!(out, [u64::MAX; 6], "a capacity error leaves out alone");
}

// exp_static through the exp_dyn cases at N, from one limb to the most N allows.
fn exp_static_cases<const N: usize>() {
    let mut ls = vec![1, 3, N / 2, N - 3];
    ls.retain(|&l| l + 3 <= N);
    ls.sort();
    ls.dedup();
    exp_random(&exp_static::<N>, &ls, 8000 + N as u64);
    exp_near_ln2_multiples(&exp_static::<N>, &ls);
    exp_zero_limbs_and_tiny(&exp_static::<N>, &ls);
    exp_overflow(&exp_static::<N>, &ls);
}

#[test]
fn test_exp_static() {
    exp_static_cases::<4>();
    exp_static_cases::<5>();
    exp_static_cases::<6>();
    exp_static_cases::<7>();
    exp_static_cases::<9>();
    exp_static_cases::<16>();
    exp_static_cases::<64>();
}

// Wide enough that r has several chunks, which exp_static_entry sums in turn.
#[test]
fn test_exp_static_several_chunks() {
    for (m, seed) in [(0, 8500), (1, 8501)] {
        let mut x = rand_vec(300, seed);
        if m == 1 {
            x[299] = x[299] % 21 + 1;
        }
        check_full(&x, m, 297, &exp_static::<300>);
    }
}

#[test]
fn test_exp_static_small_n() {
    let small = Err(ExpError::Capacity(CapacityError { min_n: 9 }));
    let mut out = [u64::MAX; 6];
    assert_eq!(exp_static::<8>(&[1], 0, &mut out), small);
    // N is checked before any input, even one that needs no work.
    assert_eq!(exp_static::<8>(&[], 0, &mut out), small);
    assert_eq!(exp_static::<8>(&[1], 5, &mut out), small);
    assert_eq!(out, [u64::MAX; 6], "a capacity error leaves out alone");
}

// exp_static takes the squares once N has room for them (to l = N - 4 up to 60 squares,
// N - 5 up to 124 and N - 6 past that), where it agrees with exp_dyn_at; at N - 3 it takes
// none.
#[test]
fn test_exp_static_sqr_counts() {
    for bits in [8, 24, 61, 130] {
        let exp: ExpFn = &|x, m, out| exp_static_at::<40>(x, m, out, bits);
        let ls = [1, 4, 34, 35, 36, 37];
        exp_random(exp, &ls, 9700);
        exp_near_ln2_multiples(exp, &ls);
        exp_lead_sweep(exp, &ls, bits);
        for &l in &ls {
            let x = rand_vec(l + 1, 9800 + l as u64);
            let (mut got, mut want) = (vec![0; l], vec![0; l]);
            let k = exp(&x, 0, &mut got).unwrap();
            assert_eq!(exp_dyn_at(&x, 0, &mut want, bits), Ok(k));
            assert_within_ulp(&got, &want, &format!("bits={bits} l={l}"));
        }
    }
}

// From 1023 output limbs, ln(2)'s 1025 limbs pass its table and are summed, which
// needs one more limb of N. At exactly the bound, exp_static matches exp_dyn.
#[test]
fn test_exp_static_past_ln2_table() {
    fn check<const N: usize>(o: usize) {
        let mut x = rand_vec(o, o as u64);
        x[o - 1] >>= 1;
        let (mut got, mut want) = (vec![0; o], vec![0; o]);
        let k = exp_static::<N>(&x, 0, &mut got).unwrap();
        assert_eq!(exp_dyn(&x, 0, &mut want), Ok(k));
        assert_within_ulp(&got, &want, &format!("o={o} N={N}"));
    }
    check::<1025>(1022);
    check::<1027>(1023);
    let small = Err(ExpError::Capacity(CapacityError { min_n: 1027 }));
    assert_eq!(exp_static::<1026>(&[1], 0, &mut [0; 1023]), small);
}

// floor(a B^p / b) for a < b, one bit at a time, so the ln oracles share no division
// with ln_dyn.
fn frac_div(a: &[u64], b: &[u64], p: usize) -> Vec<u64> {
    let n = b.len() + 1;
    let (mut r, mut q) = (vec![0; n], vec![0; p]);
    r[..a.len()].copy_from_slice(a);
    let b = [b, &[0]].concat();
    for i in (0..64 * p).rev() {
        shl_buf(&mut r, 1);
        if cmp_buf(&r, &b) != Ordering::Less {
            sub_buf(&mut r, &b);
            q[i / 64] |= 1 << (i % 64);
        }
    }
    q
}

// 2 atanh(z) for z = a / b < 1/2 as a p-limb fraction, summing z^(2n + 1) / (2n + 1)
// directly with schoolbook products.
fn atanh2_oracle(a: &[u64], b: &[u64], p: usize) -> Vec<u64> {
    let z = frac_div(a, b, p);
    let mut prod = vec![0; 2 * p];
    prod[2 * p - 1] = mul_buf(&z, &z, &mut prod[..2 * p - 1]);
    let z2 = prod[p..].to_vec();
    let (mut sum, mut t, mut n) = (vec![0; p + 1], z, 0);
    while t.iter().any(|&l| l != 0) {
        let mut term = t.clone();
        div_prim(&mut term, 2 * n + 1);
        crate::utils::utils::add_buf(&mut sum, &term);
        prod[2 * p - 1] = mul_buf(&t, &z2, &mut prod[..2 * p - 1]);
        t.copy_from_slice(&prod[p..]);
        n += 1;
    }
    shl_buf(&mut sum, 1);
    sum.truncate(p);
    sum
}

// |ln(1 ± δ)| for δ = x 2^-64(m + x.len()) as a p-limb fraction: 2 atanh(δ / (2 ± δ)).
fn ln_oracle(x: &[u64], m: usize, neg: bool, p: usize) -> Vec<u64> {
    let mut d = vec![0; p];
    for (i, &l) in x.iter().enumerate() {
        if let Some(j) = (p + i).checked_sub(m + x.len()) {
            d[j] = l;
        }
    }
    let mut den = [&d[..], &[0]].concat();
    let two = [vec![0; p], vec![2]].concat();
    if neg {
        let mut t = two;
        sub_buf(&mut t, &den);
        den = t;
    } else {
        crate::utils::utils::add_buf(&mut den, &two);
    }
    atanh2_oracle(&d, &den, p)
}

type LnEntryFn<'a> = &'a dyn Fn(&[u64], u64, bool, &mut [u64]) -> u64;

fn check_ln_entry(x: &[u64], m: usize, neg: bool, l: usize, ln: LnEntryFn) {
    let mut x = x.to_vec();
    let m = m + x.len();
    trim_lz(&mut x);
    let m = m - x.len();
    if x.is_empty() {
        return;
    }
    let mut got = vec![0; l];
    let z = ln(&x, m as u64, neg, &mut got) as usize;
    let what = format!("x.len()={} m={m} neg={neg} l={l} z={z}", x.len());
    assert_ne!(got[l - 1], 0, "{what}: out's top limb must be nonzero");
    let p = l + z + 3;
    let want = ln_oracle(&x, m, neg, p);
    assert!(
        want[p - z..].iter().all(|&d| d == 0),
        "{what}: omitted limbs aren't zero"
    );
    assert_within_ulp(&got, &want[p - z - l..p - z], &what);
}

#[test]
fn test_ln_dyn_entry_random() {
    let ln: LnEntryFn = &|x, m, neg, out| ln_dyn_entry(x, m, neg, out);
    let mut seed = 9000;
    for l in (1..=20).chain([27, 40]) {
        for m in 0..3 {
            for xl in [1, 2, l / 2 + 1, l, l + 3] {
                for neg in [false, true] {
                    seed += 1;
                    let mut x = rand_vec(xl, seed);
                    if neg && m == 0 {
                        // keep δ < 1/2
                        *x.last_mut().unwrap() >>= 1;
                    }
                    check_ln_entry(&x, m, neg, l, ln);
                }
            }
        }
    }
}

// ln 2 = 2 atanh(1/3) at p limbs, cached as the oracles ask for the same p again and again.
fn ln2_oracle(p: usize) -> Vec<u64> {
    thread_local! {
        static LN2: std::cell::RefCell<std::collections::HashMap<usize, Vec<u64>>> =
            Default::default();
    }
    LN2.with(|c| {
        c.borrow_mut()
            .entry(p)
            .or_insert_with(|| atanh2_oracle(&[1], &[3], p))
            .clone()
    })
}

// |ln X| for X = 2^(64m) x, x's last limb worth 1, as (o, k, neg): |ln X| = 2^(64k) o, with
// o an l-limb number in [1, 2^64) whose top limb is its integer part (all zero for X = 1).
// Sums e ln 2 + ln u for u = X 2^-e in [1, 2), each 2 atanh at P fraction limbs, with
// ln 2 = 2 atanh(1/3), growing P until 3 guard limbs sit below o however much they cancel.
fn ln_full_oracle(x: &[u64], m: i64, l: usize) -> (Vec<u64>, i64, bool) {
    let mut x = x.to_vec();
    let base = m as i128 - x.len() as i128 + 1;
    trim_lz(&mut x);
    let bl = 64 * x.len() as i128 - x[x.len() - 1].leading_zeros() as i128;
    let e = 64 * base + bl - 1;
    // Enough limbs to keep u - 1's top l + 6, so only X = 1 sums to 0.
    let mut y = x.clone();
    *y.last_mut().unwrap() &= !(1 << ((bl - 1) % 64));
    trim_lz(&mut y);
    let ybits = y
        .last()
        .map_or(0, |&t| 64 * y.len() as i128 - t.leading_zeros() as i128);
    let mut p = l + 7 + ((bl - 1 - ybits) / 64) as usize;
    loop {
        // u B^p and its neighbors u B^p -+ B^p
        let mut u = vec![0; p + 1];
        let sh = 64 * p as i128 - bl + 1;
        let (sl, sb) = split_sh(sh.unsigned_abs() as u64);
        if sh >= 0 {
            u[sl..sl + x.len()].copy_from_slice(&x);
            shl_buf(&mut u[sl..], sb);
        } else {
            let t = &x[sl..];
            let n = t.len().min(p + 1);
            u[..n].copy_from_slice(&t[..n]);
            shr_buf(&mut u, sb);
            if let Some(&hi) = t.get(n) {
                u[n - 1] |= hi << (64 - sb);
            }
        }
        let mut a = u.clone();
        a[p] = 0;
        let mut b = u;
        b[p] = 2;
        let lnu = atanh2_oracle(&a, &b, p);
        let ln2 = ln2_oracle(p);
        let ea = e.unsigned_abs();
        let mut s = vec![0; p + 3];
        s[p + 2] = mul_buf(&ln2, &[ea as u64, (ea >> 64) as u64], &mut s[..p + 2]);
        if e >= 0 {
            crate::utils::utils::add_buf(&mut s, &lnu);
        } else {
            sub_buf(&mut s, &lnu);
        }
        if y.is_empty() && e == 0 {
            return (vec![0; l], 0, false);
        }
        // They cancelled to below P, or to fewer than 3 guard limbs below o.
        let t = s.iter().rposition(|&d| d != 0).unwrap_or(0);
        if t < l + 2 {
            p += (l + 3 - t).max(p);
            continue;
        }
        return (s[t + 1 - l..t + 1].to_vec(), t as i64 - p as i64, e < 0);
    }
}

type LnFn<'a> = &'a dyn Fn(&[u64], i64, &mut [u64]) -> Result<(i64, bool), LnError>;

// ln against ln_full_oracle within 1 ulp, allowing either exponent next to a power of 2^64
// as check_full does.
fn check_ln_full(x: &[u64], m: i64, l: usize, ln: LnFn) {
    let what = format!("x.len()={} m={m} l={l}", x.len());
    let mut got = vec![0; l];
    let (k, neg) = ln(x, m, &mut got).unwrap_or_else(|e| panic!("{what}: {e}"));
    let (want, kw, nw) = ln_full_oracle(x, m, l);
    assert_ln_close((&got, k, neg), (&want, kw, nw), &what);
}

// Two (o, k, neg) results of an l-limb ln within 1 ulp, allowing either exponent next to a power
// of 2^64.
fn assert_ln_close(
    (got, k, neg): (&[u64], i64, bool),
    (want, kw, nw): (&[u64], i64, bool),
    what: &str,
) {
    let l = got.len();
    let what = format!("{what} k={k} kw={kw} neg={neg}");
    if want.iter().all(|&d| d == 0) {
        assert_eq!((k, neg, got), (0, false, want), "{what}: ln 1 = 0");
        return;
    }
    assert_eq!(neg, nw, "{what}: sign");
    assert_ne!(got[l - 1], 0, "{what}: out's top limb must be nonzero");
    let coarse = |v: &[u64]| [&v[1..], &[0]].concat();
    match k.cmp(&kw) {
        Ordering::Equal => assert_within_ulp(got, want, &what),
        Ordering::Less if k + 1 == kw => assert_within_ulp(&coarse(got), want, &what),
        Ordering::Greater if kw + 1 == k => assert_within_ulp(got, &coarse(want), &what),
        _ => panic!("{what}: exponents too far apart"),
    }
}

fn ln_random(ln: LnFn, ls: &[usize], mut seed: u64) {
    for &l in ls {
        for m in -3..=2 {
            for xl in [1, l, l + 2] {
                seed += 1;
                check_ln_full(&rand_vec(xl, seed), m, l, ln);
            }
        }
    }
}

#[test]
fn test_ln_dyn_random() {
    ln_random(&|x, m, out| ln_dyn(x, m, out), &[1, 2, 3, 8, 20], 9500);
}

// X = 2^e exactly (ln X = e ln 2), X = 1, X within 2^-64t of 1 from either side, X in
// [1/2, 1) (no -ln 2 + ln 2X cancellation), and m far from 0.
fn ln_special(ln: LnFn, ls: &[usize]) {
    for &l in ls {
        for m in [-3, -1, 0, 1, 4] {
            for b in [0, 1, 62, 63] {
                check_ln_full(&[1 << b], m, l, ln);
                check_ln_full(&[0, 0, 1 << b], m, l, ln);
            }
        }
        for t in [1, 2, l, l + 1, 2 * l + 3] {
            let mut x = vec![0; t + 1];
            (x[0], x[t]) = (1, 1);
            check_ln_full(&x, 0, l, ln);
            check_ln_full(&vec![u64::MAX; t], -1, l, ln);
            // the top bit of 1 - X on a limb boundary
            let mut x = vec![u64::MAX; t + 1];
            x[t - 1] = 1 << 63;
            check_ln_full(&x, -1, l, ln);
        }
        for seed in 0..4 {
            let mut x = rand_vec(l + 1, 9700 + seed);
            x[l] |= 1 << 63;
            check_ln_full(&x, -1, l, ln);
            check_ln_full(&rand_vec(l, 9800 + seed), 1 << 60, l, ln);
            check_ln_full(&rand_vec(l, 9900 + seed), -(1 << 60), l, ln);
        }
    }
}

fn ln_zero(ln: LnFn, l: usize) {
    let mut out = vec![u64::MAX; l];
    assert_eq!(ln(&[], 0, &mut out), Err(LnError::Zero));
    assert_eq!(ln(&[0, 0], 5, &mut out), Err(LnError::Zero));
    assert_eq!(ln(&[1], 0, &mut out), Ok((0, false)));
    assert_eq!(out, vec![0; l]);
    assert_eq!(ln(&[0, 1], 1, &mut out), Ok((0, false)));
}

#[test]
fn test_ln_dyn_special() {
    ln_special(&|x, m, out| ln_dyn(x, m, out), &[1, 2, 5]);
    ln_zero(&|x, m, out| ln_dyn(x, m, out), 3);
}

#[test]
fn test_ln_dyn_large() {
    for (l, m) in [(40, 0), (40, -1), (64, 3)] {
        check_ln_full(&rand_vec(l + 1, l as u64 + 300), m, l, &|x, m, out| {
            ln_dyn(x, m, out)
        });
    }
}

// Every sqrt count must give the same answer within 1 ulp; 0 takes none.
#[test]
fn test_ln_dyn_sqrt_counts() {
    for a in [0.0, 0.5, 1.0, 2.0, 3.0] {
        let ln: LnFn = &|x, m, out| ln_dyn_at(x, m, out, a);
        for l in [1, 4, 16] {
            for (m, seed) in [(0, 1), (-1, 2), (2, 3)] {
                check_ln_full(&rand_vec(l + 1, 10_000 + seed), m, l, ln);
            }
            // u just above 1 and just below 2
            let mut x = vec![0; l + 2];
            (x[l], x[l + 1]) = (1 << 40, 1);
            check_ln_full(&x, 0, l, ln);
            check_ln_full(&vec![u64::MAX; l + 2], 0, l, ln);
        }
    }
}

#[test]
fn test_ln_dyn_entry_single_bit_and_sparse() {
    let ln: LnEntryFn = &|x, m, neg, out| ln_dyn_entry(x, m, neg, out);
    for l in [1, 2, 5, 17] {
        for m in 0..3 {
            for b in [1u64, 2, 63] {
                for neg in [false, true] {
                    let mut x = vec![0; 4];
                    x[3] = 1 << (63 - b);
                    check_ln_entry(&x, m, neg, l, ln);
                    // set bits far apart, so the residual skips long runs
                    (x[0], x[1]) = (1, 1 << 40);
                    check_ln_entry(&x, m, neg, l, ln);
                }
            }
        }
    }
}

// δ near 1 for ln(1 + δ), and δ = 1/2 or just under for ln(1 - δ).
#[test]
fn test_ln_dyn_entry_extremes() {
    let ln: LnEntryFn = &|x, m, neg, out| ln_dyn_entry(x, m, neg, out);
    for l in [1, 2, 3, 8, 30] {
        for xl in [1, l, l + 2] {
            check_ln_entry(&vec![u64::MAX; xl], 0, false, l, ln);
            let mut half = vec![0; xl];
            half[xl - 1] = 1 << 63;
            check_ln_entry(&half, 0, true, l, ln);
            check_ln_entry(&vec![u64::MAX >> 1; xl], 0, true, l, ln);
        }
    }
}

// Tiny δ, as argument reduction can produce: out keeps every limb significant however
// many leading zero limbs L has, including when 2 a S and then every chunk drop below the
// frame and only the tail is left.
#[test]
fn test_ln_dyn_entry_large_m() {
    let ln: LnEntryFn = &|x, m, neg, out| ln_dyn_entry(x, m, neg, out);
    let mut seed = 11_000;
    for l in 1..=8 {
        for m in [0, 1, 2, 5, l, l + 1, 2 * l, 40] {
            for neg in [false, true] {
                for xl in [1, 2, l + 2] {
                    seed += 1;
                    let mut x = rand_vec(xl, seed);
                    if m == 0 {
                        *x.last_mut().unwrap() >>= 1;
                    }
                    check_ln_entry(&x, m, neg, l, ln);
                }
                // L's top bit next to a limb boundary, the only case with an extra limb.
                let mut x = rand_vec(l + 1, seed);
                *x.last_mut().unwrap() |= 1 << 63;
                check_ln_entry(&x, m.max(1), neg, l, ln);
                check_ln_entry(&vec![u64::MAX; l + 1], m.max(1), neg, l, ln);
                check_ln_entry(&[1 << 63], m.max(1), neg, l, ln);
                check_ln_entry(&[1 << 62], m.max(1), neg, l, ln);
            }
        }
    }
}

// A chain step's two products by one chunk (`pair_shr_dyn`): each is floor(a b 2^-sh), never
// above the exact one and at most a few units under it (one as the batch's windows give it, a
// few through mul_shr's high products). On each side of the batch dispatcher's floor, found with
// its predicate: chunks of a limb up to the residuals' own length, shifts of whole limbs and
// with bits, and all-ones operands.
#[test]
fn test_ln_pair_is_two_floored_products() {
    use crate::utils::mul::batch_floored;
    use crate::utils::trans::pair_shr_dyn;
    // floor(a b 2^-sh), exactly.
    let exact = |a: &[u64], b: &[u64], sh: u64| {
        let mut p = vec![0; a.len() + b.len()];
        mul_buf(a, b, &mut p);
        let (limbs, bits) = split_sh(sh);
        let mut p = p.split_off(limbs.min(p.len()));
        shr_buf(&mut p, bits);
        trim_lz(&mut p);
        p
    };
    let check = |a: &[u64], b: [&[u64]; 2], sh: [u64; 2], what: &str| {
        let want = [exact(a, b[0], sh[0]), exact(a, b[1], sh[1])];
        // Each output holds the product's limbs from its shift's whole limbs up.
        let kept = |i: usize| {
            (a.len() + b[i].len())
                .saturating_sub(split_sh(sh[i]).0)
                .max(1)
        };
        let (mut o0, mut o1) = (vec![u64::MAX; kept(0)], vec![u64::MAX; kept(1)]);
        let lens = pair_shr_dyn(a, b, sh, [&mut o0, &mut o1]);
        for (i, (got, want)) in [o0, o1].iter().zip(&want).enumerate() {
            assert_eq!(lens[i], buf_len(got), "{what}: length {i}");
            let mut under = want.clone();
            under.resize(got.len().max(want.len()), 0);
            let borrow = sub_buf(&mut under, got);
            assert!(!borrow, "{what}: product {i} is above the exact one");
            assert!(
                buf_len(&under) <= 1 && under.first().map_or(0, |&u| u) <= 4,
                "{what}: product {i} is {under:?} under"
            );
        }
    };
    // The first length past the floor, where the pair is one batch (none under a huge floor).
    let past = (2..=4096).find(|&l| !batch_floored(l, 2, 5));
    let mut sizes = vec![3, 40];
    if let Some(l) = past {
        sizes.extend([l - 1, l, l + 37, 3 * l]);
    }
    let mut seed = 77_000;
    for &l in &sizes {
        for la in [1, 2, 9, l / 3 + 1, l] {
            for (i, sh) in [
                0,
                1,
                64 * la as u64,
                64 * la as u64 + 63,
                128 * la as u64 + 13,
            ]
            .into_iter()
            .enumerate()
            {
                seed += 3;
                let (a, n, d) = (
                    rand_vec(la, seed),
                    rand_vec(l, seed + 1),
                    rand_vec(l - l / 5, seed + 2),
                );
                let what = format!("l {l}, chunk {la}, shift {sh}");
                // The chain's own pair: the same chunk at two shifts, a zone apart.
                check(&a, [&d, &n], [sh, sh + 64 * (i as u64 % 2)], &what);
            }
        }
        let (ones, a) = (vec![u64::MAX; l], vec![u64::MAX; l / 2 + 1]);
        check(
            &a,
            [&ones, &ones[..l - 1]],
            [64 * a.len() as u64 - 1, 7],
            &format!("all ones, l {l}"),
        );
        // OPT-TRANS-08: `a == [1]` slice-shift fast path must be bit-identical to exact shift.
        let (n1, d1) = (rand_vec(l, seed + 10), rand_vec(l - l / 5, seed + 11));
        for sh in [
            0u64,
            1,
            63,
            64,
            65,
            64 * l as u64 - 1,
            64 * l as u64,
            64 * l as u64 + 7,
        ] {
            let want = [exact(&[1], &d1, sh), exact(&[1], &n1, sh + 13)];
            let (mut o0, mut o1) = (vec![u64::MAX; l + 1], vec![u64::MAX; l + 1]);
            let lens = pair_shr_dyn(&[1], [&d1, &n1], [sh, sh + 13], [&mut o0, &mut o1]);
            assert_eq!(&o0[..lens[0]], &want[0][..], "a=[1] l={l} sh={sh} o0");
            assert_eq!(&o1[..lens[1]], &want[1][..], "a=[1] l={l} sh={sh} o1");
            assert!(o0[lens[0]..].iter().all(|&x| x == 0));
            assert!(o1[lens[1]..].iter().all(|&x| x == 0));
        }
    }
}

#[test]
fn test_ln_dyn_entry_large() {
    let ln: LnEntryFn = &|x, m, neg, out| ln_dyn_entry(x, m, neg, out);
    for (l, m, neg) in [(64, 0, false), (100, 1, true), (150, 0, false)] {
        let mut x = rand_vec(l, l as u64);
        *x.last_mut().unwrap() >>= 2;
        check_ln_entry(&x, m, neg, l, ln);
    }
}

// The parallel series combine like the serial ones, so the paths agree bit for bit. A
// one-thread pool always takes the serial path.
#[test]
fn test_ln_dyn_entry_parallel_matches_serial() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let check = |x: &[u64], m: u64, neg: bool, l: usize| {
        let (mut par, mut ser) = (vec![0; l], vec![0; l]);
        let zp = ln_dyn_entry(x, m, neg, &mut par);
        let zs = pool.install(|| ln_dyn_entry(x, m, neg, &mut ser));
        let what = format!("x.len()={} m={m} neg={neg} l={l}", x.len());
        assert_eq!(zp, zs, "{what}: z");
        assert_eq!(par, ser, "{what}: out");
    };
    let mut seed = 12_000;
    for l in (1..=64).step_by(7).chain([150, 300, 1000]) {
        for m in [0, 1, 40] {
            for neg in [false, true] {
                seed += 1;
                let mut x = rand_vec(l, seed);
                *x.last_mut().unwrap() >>= 1;
                check(&x, m, neg, l);
            }
        }
    }
}

// ln_static_entry against the oracle at N, from one limb to the most N allows.
fn ln_static_entry_at<const N: usize>() {
    let ln: LnEntryFn = &|x, m, neg, out| ln_static_entry::<N>(x, m, neg, out).unwrap();
    let mut seed = 13_000 + N as u64;
    let mut ls = vec![1, N / 2, N - 3];
    ls.retain(|&l| l + 3 <= N);
    ls.sort();
    ls.dedup();
    for &l in &ls {
        for m in [0, 1, 3, l + 1, 40] {
            for neg in [false, true] {
                for xl in [1, l, l + 3] {
                    seed += 1;
                    let mut x = rand_vec(xl, seed);
                    if m == 0 {
                        *x.last_mut().unwrap() >>= 1;
                    }
                    check_ln_entry(&x, m, neg, l, ln);
                }
                let mut sparse = vec![0; l + 2];
                (sparse[0], sparse[l / 2], sparse[l + 1]) = (1, 1 << 40, 1 << 61);
                check_ln_entry(&sparse, m, neg, l, ln);
                check_ln_entry(&[1 << 60], m, neg, l, ln);
                if m > 0 {
                    let mut x = rand_vec(l + 1, seed);
                    *x.last_mut().unwrap() |= 1 << 63;
                    check_ln_entry(&x, m, neg, l, ln);
                    check_ln_entry(&vec![u64::MAX; l + 1], m, neg, l, ln);
                }
            }
        }
        check_ln_entry(&vec![u64::MAX; l + 2], 0, false, l, ln);
        check_ln_entry(&[1 << 63], 0, true, l, ln);
    }
}

#[test]
fn test_ln_static_entry() {
    ln_static_entry_at::<4>();
    ln_static_entry_at::<5>();
    ln_static_entry_at::<6>();
    ln_static_entry_at::<8>();
    ln_static_entry_at::<16>();
    ln_static_entry_at::<64>();
}

// Wide enough for a chain of several chunks, which ln_static_entry sums in turn and which must
// match the dynamic entry.
#[test]
fn test_ln_static_entry_several_chunks() {
    for (m, neg, seed) in [(0, false, 14_000), (0, true, 14_001), (1, false, 14_002)] {
        let mut x = rand_vec(297, seed);
        *x.last_mut().unwrap() >>= 1;
        if m == 1 {
            // The oracle converges fast once δ is below 2^-64.
            let ln: LnEntryFn = &|x, m, neg, out| ln_static_entry::<300>(x, m, neg, out).unwrap();
            check_ln_entry(&x, m, neg, 297, ln);
        }
        let (mut got, mut want) = (vec![0; 297], vec![0; 297]);
        let z = ln_static_entry::<300>(&x, m as u64, neg, &mut got).unwrap();
        assert_eq!(z, ln_dyn_entry(&x, m as u64, neg, &mut want));
        assert_within_ulp(&got, &want, &format!("m={m} neg={neg}"));
    }
}

#[test]
fn test_ln_static_entry_small_n() {
    let mut out = [u64::MAX; 6];
    let err = ln_static_entry::<8>(&[1 << 62], 0, false, &mut out);
    assert_eq!(err, Err(CapacityError { min_n: 9 }));
    assert_eq!(out, [u64::MAX; 6], "a capacity error leaves out alone");
}

// ln_static through the ln_dyn cases at N, from one limb to the most N allows. Only the
// wider N leave the square roots room.
fn ln_static_cases<const N: usize>() {
    let mut ls = vec![1, 3, N / 2, N - 4];
    ls.retain(|&l| l + 4 <= N);
    ls.sort();
    ls.dedup();
    ln_random(
        &|x, m, out| ln_static::<N>(x, m, out),
        &ls,
        15_000 + N as u64,
    );
    // The oracle's cancellation near 1 grows with l, so wide l stop at the random cases.
    ls.retain(|&l| l <= 12);
    ln_special(&|x, m, out| ln_static::<N>(x, m, out), &ls);
    ln_zero(&|x, m, out| ln_static::<N>(x, m, out), N - 4);
}

#[test]
fn test_ln_static() {
    ln_static_cases::<5>();
    ln_static_cases::<6>();
    ln_static_cases::<7>();
    ln_static_cases::<9>();
    ln_static_cases::<16>();
    ln_static_cases::<64>();
}

#[test]
fn test_ln_static_sqrt_counts() {
    for a in [0.0, 1.0, 3.0] {
        let ln: LnFn = &|x, m, out| ln_static_at::<40>(x, m, out, a);
        for l in [1, 4, 16] {
            for (m, seed) in [(0, 1), (-1, 2), (2, 3)] {
                check_ln_full(&rand_vec(l + 1, 16_000 + seed), m, l, ln);
            }
        }
    }
}

#[test]
fn test_ln_static_small_n() {
    let small = Err(LnError::Capacity(CapacityError { min_n: 10 }));
    let mut out = [u64::MAX; 6];
    assert_eq!(ln_static::<9>(&[3], 0, &mut out), small);
    // N is checked before any input, even one that needs no work.
    assert_eq!(ln_static::<9>(&[], 0, &mut out), small);
    assert_eq!(ln_static::<9>(&[1], 0, &mut out), small);
    assert_eq!(out, [u64::MAX; 6], "a capacity error leaves out alone");
}

// Past 1022 output limbs, ln(2)'s o + 2 limbs pass its table and are summed. At exactly the
// bound, ln_static matches ln_dyn.
#[test]
fn test_ln_static_past_ln2_table() {
    fn check<const N: usize>(o: usize) {
        let x = rand_vec(o, o as u64);
        let (mut got, mut want) = (vec![0; o], vec![0; o]);
        let k = ln_static::<N>(&x, 3, &mut got).unwrap();
        assert_eq!(ln_dyn(&x, 3, &mut want), Ok(k));
        assert_within_ulp(&got, &want, &format!("o={o} N={N}"));
    }
    check::<1026>(1022);
    check::<1027>(1023);
}

// The theta–AGM logarithm, forced at every size through the ln_dyn cases, at T from 0 (one θ2
// term, Brent–Salamin's pair) through the default to 16, where q's lead is its floor of 2 at small
// sizes and theta stops at its frame.
// The AGM's first step from θ2 and θ3 (`agm_first_dyn`): b1 = θ2 θ3 and a1 = (θ2² + θ3²) / 2
// at the frame's g limbs, against both from schoolbook products. Past the batch dispatcher's
// floor, found with its predicate, the two are one batch of two windows, each never above its
// value and within a unit under it; under the floor they are two high products, a few units
// either side (a1 is a difference of two of them). θ3 is 1 and a fraction under 2^-7, θ2 under
// 1/2 below z zero limbs, as theta gives them; with θ3 = 1 exactly, an all-ones θ2 and a θ2 of
// one limb.
#[test]
fn test_agm_first_step_is_two_floored_outputs() {
    use crate::utils::mul::batch_floored;
    use crate::utils::trans::agm_first_dyn;
    // exact - got as (magnitude, got is above).
    let gap = |exact: &[u64], got: &[u64]| {
        let (hi, lo, above) = match cmp_buf(exact, got) {
            Ordering::Less => (got, exact, true),
            _ => (exact, got, false),
        };
        let mut d = hi.to_vec();
        sub_buf(&mut d, lo);
        trim_lz(&mut d);
        assert!(d.len() <= 1, "off by {d:?}");
        (d.first().copied().unwrap_or(0), above)
    };
    let check = |th2: &[u64], th3: &[u64], what: &str| {
        let g = th3.len() - 1;
        let th2 = &th2[..buf_len(th2)];
        // θ2 θ3 and (θ2² + θ3²) / 2, each floored at limb g.
        let mut p = vec![0; th2.len() + g + 1];
        mul_buf(th2, th3, &mut p);
        let mut b1 = p.split_off(g.min(p.len()));
        trim_lz(&mut b1);
        let (mut q2, mut q3) = (vec![0; 2 * g + 3], vec![0; 2 * g + 2]);
        if !th2.is_empty() {
            mul_buf(th2, th2, &mut q2[..2 * th2.len()]);
        }
        mul_buf(th3, th3, &mut q3);
        crate::utils::utils::add_buf(&mut q2, &q3);
        let mut a1 = q2.split_off(g);
        shr_buf(&mut a1, 1);
        trim_lz(&mut a1);
        let (mut got_b, mut got_a, mut scratch) =
            (vec![u64::MAX; g], vec![u64::MAX; g + 1], th3.to_vec());
        agm_first_dyn(th2, &mut scratch, &mut got_b, &mut got_a);
        let batched =
            !th2.is_empty() && g + 1 >= k::ln::dyn_agm_first_batch() && !batch_floored(g + 1, 3, 4);
        for (name, exact, got) in [("b1", &b1, &got_b), ("a1", &a1, &got_a)] {
            let (by, above) = gap(exact, &got[..buf_len(got)]);
            match batched {
                true => assert!(
                    !above && by <= 1,
                    "{what}: {name} is {by} off, above: {above}"
                ),
                false => assert!(by <= 4, "{what}: {name} is {by} off"),
            }
        }
    };
    let past = (2..=4096).find(|&l| !batch_floored(l, 3, 4));
    let mut sizes = vec![2, 9, 40];
    if let Some(l) = past {
        sizes.extend([l - 2, l - 1, l, l + 50, 2 * l + 1]);
    }
    let cut = k::ln::dyn_agm_first_batch();
    if cut >= 4 && cut <= 1024 {
        sizes.extend([cut - 2, cut - 1, cut, cut + 20]);
    }
    sizes.sort_unstable();
    sizes.dedup();
    let mut seed = 88_000;
    for &g in &sizes {
        for z in [0, 1, g / 3] {
            seed += 2;
            let mut th2 = rand_vec(g - z, seed);
            *th2.last_mut().unwrap() >>= 1;
            let mut th3 = rand_vec(g + 1, seed + 1);
            (th3[g], th3[g - 1]) = (1, th3[g - 1] >> 7);
            let what = format!("g {g}, z {z}");
            check(&th2, &th3, &what);
            // θ3 = 1 exactly, and θ2 all ones under its top bit.
            let mut one = vec![0; g + 1];
            one[g] = 1;
            check(&th2, &one, &format!("{what}, θ3 = 1"));
            let mut ones = vec![u64::MAX; g - z];
            *ones.last_mut().unwrap() >>= 1;
            check(&ones, &th3, &format!("{what}, θ2 all ones"));
            check(&th2[..1], &th3, &format!("{what}, θ2 of a limb"));
        }
    }
}

#[test]
fn test_ln_agm_dyn_random() {
    let lns: [(u64, LnFn); 5] = [
        (0, &|x, m, out| ln_agm_dyn_at::<0>(x, m, out)),
        (1, &|x, m, out| ln_agm_dyn_at::<1>(x, m, out)),
        ({ resolved::ln::DYN_AGM_TERMS } as u64, &|x, m, out| {
            ln_agm_dyn_at::<{ resolved::ln::DYN_AGM_TERMS }>(x, m, out)
        }),
        (8, &|x, m, out| ln_agm_dyn_at::<8>(x, m, out)),
        (16, &|x, m, out| ln_agm_dyn_at::<16>(x, m, out)),
    ];
    for (t, ln) in lns {
        ln_random(ln, &[1, 2, 3, 8, 20], 20_000 + 100 * t);
    }
}

// X = 2^e (no AGM), X = 1, X within 2^-64t of 1 from either side (where c ln 2 - T cancels and the
// frame widens), X in [1/2, 1), and m = ±2^60 (|c| near 2^66).
#[test]
fn test_ln_agm_dyn_special() {
    let lns: [LnFn; 3] = [
        &|x, m, out| ln_agm_dyn_at::<0>(x, m, out),
        &|x, m, out| ln_agm_dyn_at::<{ resolved::ln::DYN_AGM_TERMS }>(x, m, out),
        &|x, m, out| ln_agm_dyn_at::<16>(x, m, out),
    ];
    for ln in lns {
        ln_special(ln, &[1, 2, 5]);
        ln_zero(ln, 3);
        let mut out = [7; 2];
        assert_eq!(ln(&[0, 0], 1, &mut out), Err(LnError::Zero));
        assert_eq!(ln(&[5], 1, &mut []), Ok((0, false)));
    }
}

#[test]
fn test_ln_agm_dyn_large() {
    let ln: LnFn = &|x, m, out| ln_agm_dyn_at::<{ resolved::ln::DYN_AGM_TERMS }>(x, m, out);
    for (l, m) in [(40, 0), (40, -1), (64, 3)] {
        check_ln_full(&rand_vec(l + 1, l as u64 + 21_000), m, l, ln);
    }
}

// ln against the series' ln_dyn_at, within 1 ulp.
fn check_ln_vs_series(x: &[u64], m: i64, l: usize, ln: LnFn) {
    let what = format!("x.len()={} m={m} l={l}", x.len());
    let (mut got, mut want) = (vec![0; l], vec![0; l]);
    let (k, neg) = ln(x, m, &mut got).unwrap();
    let (kw, nw) = ln_dyn_at(x, m, &mut want, k::ln::dyn_sqrt_a()).unwrap();
    assert_ln_close((&got, k, neg), (&want, kw, nw), &what);
}

// Random X and X near 1 from both sides at l limbs, by a 64t-bit cancellation.
fn ln_vs_series_cases(ln: LnFn, l: usize, seed: u64) {
    for (i, m) in [0, -1, 3, -5].into_iter().enumerate() {
        check_ln_vs_series(&rand_vec(l + 1, seed + i as u64), m, l, ln);
    }
    for t in [1, 3, l / 2] {
        // 1 + 2^-64t (1 + ...) and 1 - 2^-64t (1 + ...)
        let mut x = rand_vec(l + t + 1, seed + 10 + t as u64);
        x[l + 1..].fill(0);
        x[l + t] = 1;
        check_ln_vs_series(&x, 0, l, ln);
        let mut x = rand_vec(l + t, seed + 20 + t as u64);
        x[l..].fill(u64::MAX);
        check_ln_vs_series(&x, -1, l, ln);
    }
}

// Past the guarded high products and the FFT square tiers.
#[test]
fn test_ln_agm_dyn_matches_series() {
    let ln: LnFn = &|x, m, out| ln_agm_dyn_at::<{ resolved::ln::DYN_AGM_TERMS }>(x, m, out);
    for (l, seed) in [(200, 22_000), (700, 23_000)] {
        ln_vs_series_cases(ln, l, seed);
    }
}

// ln_agm_static_at::<N>, or where N is short of the frame X needs, a CapacityError that leaves out
// alone and the dynamic AGM in its place, counted in fell.
fn agm_static_or_dyn<const N: usize>(
    fell: &Cell<usize>,
) -> impl Fn(&[u64], i64, &mut [u64]) -> Result<(i64, bool), LnError> + '_ {
    move |x, m, out| {
        let before = out.to_vec();
        match ln_agm_static_at::<N, { resolved::ln::STATIC_AGM_TERMS }>(x, m, out) {
            Err(LnError::Capacity(e)) => {
                assert!(e.min_n > N, "N = {N} >= min_n = {}", e.min_n);
                assert_eq!(out, &before[..], "a capacity error leaves out alone");
                fell.set(fell.get() + 1);
                ln_agm_dyn_at::<{ resolved::ln::STATIC_AGM_TERMS }>(x, m, out)
            }
            r => r,
        }
    }
}

// A frame is about l + 6 limbs without cancellation, so N - 7 leaves random X room.
fn ln_agm_static_cases<const N: usize>() {
    let fell = Cell::new(0);
    let f = agm_static_or_dyn::<N>(&fell);
    let mut ls = vec![1, 3, N / 2, N - 7];
    ls.retain(|&l| l >= 1 && l + 7 <= N);
    ls.dedup();
    ln_random(&f, &ls, 24_000 + N as u64);
    assert_eq!(fell.get(), 0, "random X fit N = {N}");
    ls.retain(|&l| l <= 12);
    ln_special(&f, &ls);
    ln_zero(&f, ls[0]);
}

#[test]
fn test_ln_agm_static() {
    ln_agm_static_cases::<8>();
    ln_agm_static_cases::<16>();
    ln_agm_static_cases::<40>();
    ln_agm_static_cases::<64>();
}

#[test]
fn test_ln_agm_static_large() {
    let fell = Cell::new(0);
    ln_vs_series_cases(&agm_static_or_dyn::<300>(&fell), 280, 25_000);
    assert!(fell.get() < 5, "the static AGM ran");
}

// o = 4 without cancellation: f = 5, p = 384, l = ⌈387 / 64⌉ = 7 and g = 8, so N >= g + 2 = 10.
#[test]
fn test_ln_agm_static_capacity() {
    let x = rand_vec(5, 26_000);
    let mut out = [7; 4];
    assert_eq!(
        ln_agm_static_at::<9, 3>(&x, 2, &mut out),
        Err(LnError::Capacity(CapacityError { min_n: 10 }))
    );
    assert_eq!(out, [7; 4]);
    let k = ln_agm_static_at::<10, 3>(&x, 2, &mut out).unwrap();
    let mut want = [0; 4];
    let kw = ln_agm_dyn_at::<3>(&x, 2, &mut want).unwrap();
    assert_ln_close((&out, k.0, k.1), (&want, kw.0, kw.1), "N = 10");
    // X = 0 is an error before any capacity, X = 2^e needs only ln 2's frame.
    assert_eq!(
        ln_agm_static_at::<4, 3>(&[], 0, &mut out),
        Err(LnError::Zero)
    );
    assert!(ln_agm_static_at::<8, 3>(&[1 << 5], 2, &mut out).is_ok());
}

#[test]
fn test_agm_wins_shape() {
    let (a, c) = (0.25, 1024);
    // One thread's rule, the series unsped.
    // Never below the cutoff, whatever δ.
    for o in [1, 100, 1023] {
        for lead in [0, 1, 5, 100] {
            assert!(!agm_wins(o, Some(lead), false, a, c), "o={o} lead={lead}");
        }
    }
    // A generic X (λ below the square roots' reach, no cancellation) from the cutoff on.
    for (o, sa) in [
        (1024, a),
        (1025, a),
        (4096, a),
        (1 << 20, a),
        (1024, 0.0),
        (5000, 0.0),
    ] {
        for lead in [0, 1] {
            assert!(
                agm_wins(o, Some(lead), false, sa, c),
                "o={o} lead={lead} A={sa}"
            );
        }
    }
    // X = 2^e needs no series, and from P / 3 the series is only its tail.
    assert!(!agm_wins(1 << 20, None, false, a, c));
    for o in [1024, 1 << 16, 1 << 24] {
        let third = 64 * o as u64 / 3;
        assert!(!agm_wins(o, Some(third), false, a, c) && !agm_wins(o, Some(third), true, a, c));
    }
    // Once the series wins at some λ it wins at every larger one, and cancellation only adds to
    // the AGM.
    let leads: Vec<u64> = (0..64).chain((6..40).map(|i| 1 << i)).collect();
    for o in [1024, 2048, 1 << 14, 1 << 20, 1 << 26] {
        for cancels in [false, true] {
            let wins: Vec<bool> = leads
                .iter()
                .map(|&l| agm_wins(o, Some(l), cancels, a, c))
                .collect();
            assert!(
                wins.windows(2).all(|w| w[0] || !w[1]),
                "o={o} cancels={cancels}"
            );
        }
        for &l in &leads {
            assert!(!agm_wins(o, Some(l), true, a, c) || agm_wins(o, Some(l), false, a, c));
        }
    }
    // The AGM's edge grows only like log P: at 4096 limbs it takes leads up to 8 bits.
    assert!(agm_wins(4096, Some(8), false, a, c) && !agm_wins(4096, Some(9), false, a, c));
}

// Build a `ln_pick.net` weight slice whose output logits are biased to pick way `win` (0 or 1).
fn biased_ln_net(win: usize) -> Vec<f32> {
    let (i, h, o) = crate::tuning::schema::LN_NET;
    let mut w = vec![0.0f32; crate::tuning::schema_types::net_len(i, h, o)];
    let (i, h, o) = (i as usize, h as usize, o as usize);
    let b2 = i * h + h + h * o;
    w[b2 + win] = 1.0;
    w
}

// `ln_pick.net` eligibility, calm thread guard, theta parallel-term gate, and `ln_static`'s
// single-thread `ln_agm_serial` rule.
#[test]
fn test_ln_pick_dispatch_and_invariants() {
    let a = k::ln::static_sqrt_a();
    let (o, x) = (200, rand_vec(201, 27_090));
    for cut in [64, 200, 201] {
        assert_eq!(
            ln_agm_serial(&x, 2, o, (a, cut)),
            o >= cut,
            "cut {cut}, static rule"
        );
    }

    // Hard eligibility: exact powers of two and `lead >= P / 3` stay on Series whatever the net.
    let series_net = biased_ln_net(0);
    let agm_net = biased_ln_net(1);
    let kn_series = LnPickKnobs {
        net: &series_net,
        ..LnPickKnobs::read()
    };
    let kn_agm = LnPickKnobs {
        net: &agm_net,
        ..LnPickKnobs::read()
    };
    for o in [1, 32, 1024] {
        let third = 64 * o as u64 / 3;
        assert_eq!(ln_ways(o, None), [true, false]);
        assert_eq!(ln_ways(o, Some(third)), [true, false]);
        assert_eq!(ln_ways(o, Some(0)), [true, true]);
        assert_eq!(ln_ways(o, Some(third - 1)), [true, true]);
        assert_eq!(dyn_ln_pick_at(o, None, false, &kn_agm, || 4), LnAlg::Series);
        assert_eq!(
            dyn_ln_pick_at(o, Some(third), true, &kn_agm, || 4),
            LnAlg::Series
        );
        assert_eq!(
            dyn_ln_pick_at(o, Some(0), false, &kn_series, || 4),
            LnAlg::Series
        );
        assert_eq!(dyn_ln_pick_at(o, Some(0), false, &kn_agm, || 4), LnAlg::Agm);
    }

    // Exact power of two through `dyn_ln_dispatch_at` stays on Series even under an AGM-biased net.
    assert_eq!(
        dyn_ln_dispatch_at(&[1], 2, 128, &kn_agm, || 4),
        LnAlg::Series
    );
    assert_eq!(ln_norm_lead_cancels(&[1], 2), Some((None, false)));
    // X = 1 + 2^-100: cancels = true, lead = 100.
    let mut near = vec![0u64; 4];
    near[3] = 1;
    near[1] = 1u64 << 27;
    assert_eq!(ln_norm_lead_cancels(&near, 0), Some((Some(100), true)));
    assert_eq!(ln_norm_lead_cancels(&near, 2), Some((Some(100), false)));

    // Calm guard: below every pool floor, `threads` is never queried.
    let kn_calm = LnPickKnobs {
        chunk_par_work: 100_000,
        theta_par_limbs: 100_000,
        fft_calm: 100_000,
        ntt_calm: 100_000,
        ..kn_agm
    };
    assert!(!ln_net_pool(4, 0, false, &kn_calm));
    let queried = Cell::new(false);
    let _ = dyn_ln_pick_at(4, Some(0), false, &kn_calm, || {
        queried.set(true);
        8
    });
    assert!(!queried.get(), "calm shape must not query pool_width");
    // Above `theta_par_limbs`, `ln_net_pool` opens and queries `threads`.
    let kn_par = LnPickKnobs {
        theta_par_limbs: 16,
        ..kn_calm
    };
    assert!(ln_net_pool(64, 0, false, &kn_par));
    let _ = dyn_ln_pick_at(64, Some(0), false, &kn_par, || {
        queried.set(true);
        8
    });
    assert!(queried.get(), "pool-eligible shape should query pool_width");

    // `ln_agm_uses_par_terms` tracks `threads > 1` and `theta_par_limbs`.
    assert!(!ln_agm_uses_par_terms(64, 0, false, &kn_par, 1));
    assert!(ln_agm_uses_par_terms(64, 0, false, &kn_par, 2));
    assert!(!ln_agm_uses_par_terms(64, 0, false, &kn_calm, 8));

    // Input vector width matches `LN_NET_INPUTS` and `LN_NET.0`.
    let feats = ln_net_inputs(64, 0, false, &kn_par, || 4);
    assert_eq!(feats.len(), LN_NET_INPUTS.len());
    assert!(feats.iter().all(|f| f.is_finite()));
}

// `ln_dyn` agrees across 1 and 2 threads (within 1 ulp) and matches forced Series and AGM.
#[test]
fn test_ln_dyn_dispatch_by_threads() {
    let o = k::theta::dyn_par_limbs().clamp(64, 512) + 8;
    let x = rand_vec(o + 1, 27_100);
    // ln_static's rule reads no thread count: the AGM from its cutoff.
    let so = k::ln::static_agm_limbs() + 8;
    let sx = rand_vec(so + 1, 27_101);
    assert!(ln_agm_serial(
        &sx,
        2,
        so,
        (k::ln::static_sqrt_a(), k::ln::static_agm_limbs())
    ));
    let run = |threads: usize| {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        pool.install(|| {
            assert_eq!(rayon::current_num_threads(), threads);
            let mut out = vec![0; o];
            let (k, neg) = ln_dyn(&x, 2, &mut out).unwrap();
            (out, k, neg)
        })
    };
    let (one, two) = (run(1), run(2));
    assert_ln_close(
        (&one.0, one.1, one.2),
        (&two.0, two.1, two.2),
        "1 thread vs 2",
    );
    check_ln_vs_series(&x, 2, o, &|x, m, out| ln_dyn(x, m, out));
    check_ln_vs_agm(&x, 2, o, &|x, m, out| ln_dyn(x, m, out));
}

// ln against the forced theta–AGM logarithm, within 1 ulp.
fn check_ln_vs_agm(x: &[u64], m: i64, l: usize, ln: LnFn) {
    let what = format!("x.len()={} m={m} l={l}", x.len());
    let (mut got, mut want) = (vec![0; l], vec![0; l]);
    let (k, neg) = ln(x, m, &mut got).unwrap();
    let (kw, nw) = ln_agm_dyn_at::<{ resolved::ln::DYN_AGM_TERMS }>(x, m, &mut want).unwrap();
    assert_ln_close((&got, k, neg), (&want, kw, nw), &what);
}

// Above `ln.static_agm_limbs`, `ln_static` takes the AGM for a generic X (checked against the
// series) and the series for X = 1 + δ with δ's lead at 100 bits (checked against the AGM);
// `ln_dyn` matches both to within 1 ulp.
#[test]
fn test_ln_dispatch_past_agm_cutoff() {
    let o = k::ln::static_agm_limbs() + 8;
    let x = rand_vec(o + 1, 27_000);
    let mut near = rand_vec(o + 1, 27_001);
    (near[o], near[o - 1]) = (1, near[o - 1] >> 36);
    assert!(agm_wins(
        o,
        Some(0),
        false,
        k::ln::static_sqrt_a(),
        k::ln::static_agm_limbs()
    ));
    assert!(!agm_wins(
        o,
        Some(100),
        true,
        k::ln::static_sqrt_a(),
        k::ln::static_agm_limbs()
    ));
    let ln: LnFn = &|x, m, out| ln_dyn(x, m, out);
    check_ln_vs_series(&x, 2, o, ln);
    check_ln_vs_agm(&near, 0, o, ln);
    // Past π's and ln 2's tables, whose static sums need large stacks.
    std::thread::Builder::new()
        .stack_size(1 << 28)
        .spawn(move || {
            let ln: LnFn = &|x, m, out| ln_static::<1100>(x, m, out);
            check_ln_vs_series(&x, 2, o, ln);
            check_ln_vs_agm(&near, 0, o, ln);
        })
        .unwrap()
        .join()
        .unwrap();
}

// The exp, ln, agm and theta sections' random-knob check (test_tuning.rs): exp and ln, dyn and
// static, under the live knobs (chunk widths and gates, square counts, square-root scale, the
// series-vs-AGM choice) against the full oracles, and the theta-AGM logarithm directly, so theta's
// and the AGM's knobs run whatever ln's choice.
#[cfg(feature = "tune")]
pub(super) fn random_knob_check(rng: &mut rand::rngs::StdRng) {
    use rand::Rng;
    let l = rng.gen_range(1..=24);
    let xl = [1, l, l + 2][rng.gen_range(0..3)];
    let m = rng.gen_range(-3..=1i64);
    let mut x = rand_vec(xl, rng.gen());
    if m == 1 {
        x[xl - 1] = x[xl - 1] % 21 + 1; // keeps n / 64 within i64
    }
    check_full(&x, m, l, &|x, m, out| exp_dyn(x, m, out));
    check_full(&x, m, l, &|x, m, out| exp_static::<64>(x, m, out));
    let m = rng.gen_range(-3..=2i64);
    let y = rand_vec(xl, rng.gen());
    check_ln_full(&y, m, l, &|x, m, out| ln_dyn(x, m, out));
    check_ln_full(&y, m, l, &|x, m, out| ln_static::<64>(x, m, out));
    check_ln_full(&y, m, l, &|x, m, out| ln_agm_dyn_at::<3>(x, m, out));
    let static_agm = |x: &[u64], m, out: &mut [u64]| match ln_agm_static_at::<200, 3>(x, m, out) {
        Err(LnError::Capacity(_)) => ln_dyn(x, m, out),
        r => r,
    };
    check_ln_full(&y, m, l, &static_agm);
}

// Exp's tail bound is m s and a lower bound on log2 m! made with fmath's quick log2: it is
// never over log2 m! (the quick log2 errs under, and Stirling's form has half a bit to spare),
// under it by less than two bits and what the 16 bits lose, (m + 1/2) 1.6e-5, and it never
// falls, so the term count's search finds the fewest terms its bound allows. Under
// EXP_LOG2_FACTS terms tail_bits reads the bound from a table made at compile time, which
// must be the function as it runs here: held each side of the table's end.
#[test]
fn test_exp_tail_bound_is_under_the_factorial() {
    use crate::utils::series::EngelSeries;
    use crate::utils::trans::{exp_log2_fact, Exp, EXP_LOG2_FACTS};
    assert!(
        EXP_LOG2_FACTS < 3000,
        "the loop below crosses the table's end"
    );
    let (mut log2_fact, mut last) = (0.0f64, 0);
    for m in 1..300_000u64 {
        log2_fact += (m as f64).log2();
        let bound = exp_log2_fact(std::hint::black_box(m));
        let gap = log2_fact - bound as f64;
        assert!(
            gap >= 0.0 && gap < 2.0 + (m as f64 + 0.5) * 1.6e-5,
            "m = {m}: {bound} for {log2_fact}"
        );
        assert!(bound >= last, "the bound falls at m = {m}");
        last = bound;
        if m < 3000 || m % 997 == 0 {
            for s in [0, 1, 16, 64, 1000] {
                assert_eq!(
                    <Exp as EngelSeries>::tail_bits(m + 1, s),
                    m * s as u64 + bound,
                    "m = {m}, s = {s}"
                );
            }
        }
    }
    // No term past the first: the series' own bound, 2^(1 - s).
    assert_eq!(<Exp as EngelSeries>::tail_bits(1, 16), 15);
    assert_eq!(<Exp as EngelSeries>::tail_bits(0, 16), 15);
}

// Fast Miri-friendly smoke tests for migrated `StaticScratch`/`DynScratch` uninit paths in
// `exp_static`, `exp_dyn`, `ln_static`, `ln_dyn`, and `ln_agm_*` (including with
// `debug_assertions=off`).
#[test]
fn test_exp_miri_small() {
    let x = [0x9e37_79b9_7f4a_7c15u64, 0x31b5_4a32_d192_ed03];
    // `exp_static_entry` & `exp_dyn_entry` directly (chunk_bits + init_copy + split_uninit_off).
    check(&x, 0, 2, |x, m, out| {
        exp_static_entry::<8>(x, m, out).unwrap()
    });
    check(&x, 0, 2, exp_dyn_entry);
    check(&[1 << 62], 1, 2, |x, m, out| {
        exp_static_entry::<8>(x, m, out).unwrap()
    });

    // `exp_static_at` with squaring off (0) and on (8), plus `exp_static` and `exp_dyn`.
    check_full(&x, 0, 2, &|x, m, out| exp_static_at::<8>(x, m, out, 0));
    check_full(&x, 0, 2, &|x, m, out| exp_static_at::<8>(x, m, out, 8));
    check_full(&x, -1, 2, &exp_static::<8>);
    check_full(&x, 0, 2, &exp_dyn);
    check_full(&x, -1, 2, &|x, m, out| exp_dyn_at(x, m, out, 8));
}

#[test]
fn test_ln_miri_small() {
    let x = [0x9e37_79b9_7f4a_7c15u64, 0x31b5_4a32_d192_ed03];
    // `ln_static_entry` & `ln_dyn_entry` directly.
    check_ln_entry(&x, 0, false, 2, &|x, m, neg, out| {
        ln_static_entry::<8>(x, m, neg, out).unwrap()
    });
    check_ln_entry(&x, 0, true, 2, &|x, m, neg, out| {
        ln_static_entry::<8>(x, m, neg, out).unwrap()
    });
    check_ln_entry(&x, 0, false, 2, &ln_dyn_entry);

    // `ln_static_at` (with and without sqrts), `ln_static`, `ln_dyn`, and `ln_agm_*`.
    check_ln_full(&x, 0, 2, &|x, m, out| ln_static_at::<10>(x, m, out, 0.0));
    check_ln_full(&x, 0, 2, &|x, m, out| ln_static_at::<10>(x, m, out, 1.0));
    check_ln_full(&x, -1, 2, &ln_static::<10>);
    check_ln_full(&x, 0, 2, &ln_dyn);
    check_ln_full(&x, 0, 2, &|x, m, out| ln_agm_static_at::<12, 1>(x, m, out));
    check_ln_full(&x, 0, 2, &|x, m, out| ln_agm_dyn_at::<1>(x, m, out));
}

// Exercises tightened static scratch bounds at exact `N == min_n` boundaries and extreme
// `sqr_bits`, `sqrt_a`, `m`, and empty-output (`o == 0`) inputs (both native and Miri).
#[test]
fn test_trans_static_tight_bounds_miri() {
    let x = [0x9e37_79b9_7f4a_7c15u64, 0x31b5_4a32_d192_ed03];

    // `exp_static_at` at `o == N - 3` across `sqr_bits` boundaries, plus `o == 0`.
    let sqr_vals: &[u64] = if cfg!(miri) {
        &[0, 1, 61]
    } else {
        &[0, 1, 24, 60, 61, 130, 200]
    };
    for &sqr_bits in sqr_vals {
        check_full(&x, 0, 1, &|x, m, out| {
            exp_static_at::<4>(x, m, out, sqr_bits)
        });
        check_full(&x, -1, 2, &|x, m, out| {
            exp_static_at::<5>(x, m, out, sqr_bits)
        });
        if !cfg!(miri) || sqr_bits == 1 {
            check_full(&x, -1, 2, &|x, m, out| {
                exp_static_at::<6>(x, m, out, sqr_bits)
            });
        }
        let _ = exp_static_at::<3>(&x, 0, &mut [], sqr_bits).unwrap();
        let _ = exp_static_at::<4>(&x, 0, &mut [], sqr_bits).unwrap();
    }
    let _ = exp_static_entry::<3>(&[1], 0, &mut []).unwrap();

    // `ln_static_entry` at `o == N - 3` (`N = 4, 5`) with very large `m` and `extra == 1`
    // (`[1]` -> `sd == 63`, `v == o + 2`, `v + 1 == N`).
    let m_vals: &[u64] = if cfg!(miri) {
        &[0, 1000]
    } else {
        &[0, 1, 10, 100, 1000, 10_000]
    };
    for &m in m_vals {
        for neg in [false, true] {
            let mut out1 = [0u64; 1];
            let z1 = ln_static_entry::<4>(&x, m, neg, &mut out1).unwrap();
            let mut want1 = [0u64; 1];
            let wz1 = ln_dyn_entry(&x, m, neg, &mut want1);
            assert_eq!(z1, wz1, "ln_static_entry<4> m={m} neg={neg}");
            assert_within_ulp(
                &out1,
                &want1,
                &format!("ln_static_entry<4> m={m} neg={neg}"),
            );

            let mut out2 = [0u64; 2];
            let z2 = ln_static_entry::<5>(&x, m, neg, &mut out2).unwrap();
            let mut want2 = [0u64; 2];
            let wz2 = ln_dyn_entry(&x, m, neg, &mut want2);
            assert_eq!(z2, wz2, "ln_static_entry<5> m={m} neg={neg}");
            assert_within_ulp(
                &out2,
                &want2,
                &format!("ln_static_entry<5> m={m} neg={neg}"),
            );
        }
    }
    // `extra == 1` at exact `N == o + 3`: `v = 3`, `q_side = v + 1 = 4 = N`.
    let mut out_ex = [0u64; 1];
    let z_ex = ln_static_entry::<4>(&[1], 0, false, &mut out_ex).unwrap();
    let mut want_ex = [0u64; 1];
    assert_eq!(z_ex, ln_dyn_entry(&[1], 0, false, &mut want_ex));
    assert_within_ulp(&out_ex, &want_ex, "ln_static_entry<4> extra=1");
    let _ = ln_static_entry::<4>(&[1], 0, false, &mut []).unwrap();

    // `ln_static_at` at `o == N - 4` (`N = 5..=9`) across `sqrt_a`, both `e == 0`
    // (near 1 above and below) and `e != 0`, plus `o == 0` (`N = 4`).
    let near_above = [1u64, 1u64]; // 1 + 2^-64 (`e == 0`, `lead == 63`)
    let near_below = [u64::MAX - 1]; // 1 - 2^-63 (`below == true`, `e == 0`)
    let above_two = [3u64]; // `e == 1 != 0`
    if cfg!(miri) {
        // Under Miri, hit every tight-bounds branch without running 60+ sqrt iterations per case.
        for &(val, m) in &[
            (&near_above[..], 0i64),
            (&near_below[..], -1),
            (&above_two[..], 0),
        ] {
            check_ln_full(val, m, 1, &|x, m, out| ln_static_at::<5>(x, m, out, 0.0));
            check_ln_full(val, m, 1, &|x, m, out| ln_static_at::<7>(x, m, out, 1.0));
        }
        // `lead == 63`, `sqrt_a == 11.0` -> `j = 66 - 63 = 3` sqrts at `fl == 7`, `N == 9`.
        check_ln_full(&near_above, 0, 1, &|x, m, out| {
            ln_static_at::<8>(x, m, out, 11.0)
        });
        check_ln_full(&near_above, 0, 1, &|x, m, out| {
            ln_static_at::<9>(x, m, out, 11.0)
        });
        assert_eq!(
            ln_static_at::<4>(&above_two, 0, &mut [], 11.0).unwrap(),
            (0, false)
        );
    } else {
        for sqrt_a in [0.0f64, 0.25, 1.0, 5.0, 10.0, 11.0] {
            for &(val, m) in &[
                (&near_above[..], 0i64),
                (&near_below[..], -1),
                (&above_two[..], 0),
            ] {
                check_ln_full(val, m, 1, &|x, m, out| ln_static_at::<5>(x, m, out, sqrt_a));
                check_ln_full(val, m, 1, &|x, m, out| ln_static_at::<7>(x, m, out, sqrt_a));
                check_ln_full(val, m, 1, &|x, m, out| ln_static_at::<8>(x, m, out, sqrt_a));
                check_ln_full(val, m, 1, &|x, m, out| ln_static_at::<9>(x, m, out, sqrt_a));
            }
            assert_eq!(
                ln_static_at::<4>(&above_two, 0, &mut [], sqrt_a).unwrap(),
                (0, false)
            );
        }
    }
}

// `exp_dyn_entry` sparse fallback: when `chunks().count() * v >= par_work` enters the parallel
// check, yet all-zero middle chunks drop `parts.len()` below `par_work` (0, 1, or 2 nonzero
// chunks), the fallback path must match a 1-thread serial run bit-for-bit and agree with
// `exp_static_entry`.
#[test]
fn test_exp_dyn_entry_sparse_fallback_matches_serial() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let o = 400usize;
    let check_sparse = |x: &[u64], what: &str| {
        let (mut par, mut ser, mut st) = (vec![0u64; o], vec![0u64; o], vec![0u64; o]);
        let zp = exp_dyn_entry(x, 0, &mut par);
        let zs = pool.install(|| exp_dyn_entry(x, 0, &mut ser));
        assert_eq!(zp, zs, "{what}: z");
        assert_eq!(par, ser, "{what}: sparse fallback vs direct serial");
        let zst = exp_static_entry::<404>(x, 0, &mut st).unwrap();
        assert_eq!(zp, zst, "{what}: z vs static");
        assert_within_ulp(&par, &st, what);
    };

    // Only top bit and lowest bit set -> `parts.len() == 1` while `chunks().count() >= 5`.
    let mut one_part = vec![0u64; o];
    one_part[o - 1] = 1 << 62;
    one_part[0] = 1;
    check_sparse(&one_part, "sparse 1 part");

    // Top bit plus 2 widely spaced nonzero chunks (`parts.len() == 2`, `2 * 401 = 802 < 1280`).
    let mut two_parts = vec![0u64; o];
    two_parts[o - 1] = 1 << 62;
    two_parts[o - 5] = 0x5;
    two_parts[0] = 0x3;
    check_sparse(&two_parts, "sparse 2 parts");

    // Dense random input at the same size (`parts.len() >= 4`, full parallel path).
    let mut dense = rand_vec(o, 0x50a5_e001);
    dense[o - 1] >>= 1;
    check_sparse(&dense, "dense parallel");
}

// `ln_max_chunks` stays tight enough for small/medium serial `ln_dyn_entry` calls to take the
// zero-`Vec` `!may_par` path, returns `usize::MAX` for `neg && δ >= 2/3`, and all 3 `ln_dyn_entry`
// paths (`!may_par`, `may_par && !chunks_par`, `may_par && chunks_par`) agree bit-for-bit across
// multi-thread and 1-thread pools.
#[test]
fn test_ln_dyn_entry_may_par_and_max_chunks() {
    use crate::utils::trans::ln_max_chunks;

    // Tightness: small/medium precision (`o = 5..=25`) stays well below default `par_work = 512`.
    let x_half = [1u64 << 63];
    for o in [5usize, 10, 20, 25] {
        let v = o + 1;
        let end = (64 * v as u64).div_ceil(3) + 2;
        for neg in [false, true] {
            let mc = ln_max_chunks(&x_half, 0, neg, end, 2);
            assert!(
                mc.saturating_mul(v) < 512,
                "o={o} neg={neg}: ln_max_chunks={mc} * v={v} should stay below 512"
            );
        }
    }
    // Out-of-contract `neg && δ >= 2/3` conservatively returns `usize::MAX`.
    assert_eq!(ln_max_chunks(&[u64::MAX], 0, true, 100, 2), usize::MAX);
    assert_eq!(
        ln_max_chunks(&[(u64::MAX / 3) * 2], 0, true, 100, 2),
        usize::MAX
    );
    // Just below `2/3` gets a finite exponential bound.
    assert!(ln_max_chunks(&[(u64::MAX / 3) * 2 - 1], 0, true, 100, 2) < 20);

    // 3-path bit-identity: `!may_par` (o = 5, 15), `may_par && !chunks_par` (o = 60 sparse / 1-thread),
    // and `may_par && chunks_par` (o = 150 dense), plus near-1 `neg = true` up to `δ = 0.63`.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    let check_eq = |x: &[u64], m: u64, neg: bool, o: usize, what: &str| {
        let (mut par, mut ser) = (vec![0u64; o], vec![0u64; o]);
        let zp = ln_dyn_entry(x, m, neg, &mut par);
        let zs = pool.install(|| ln_dyn_entry(x, m, neg, &mut ser));
        assert_eq!(zp, zs, "{what}: z");
        assert_eq!(par, ser, "{what}: out");
    };
    for o in [5usize, 15, 60, 150] {
        let mut dense = rand_vec(o, 0x1a00 + o as u64);
        dense[o - 1] >>= 1;
        for neg in [false, true] {
            check_eq(&dense, 0, neg, o, &format!("dense o={o} neg={neg}"));
            check_eq(&x_half, 0, neg, o, &format!("half o={o} neg={neg}"));
            check_eq(&[1u64 << 62], 1, neg, o, &format!("m=1 o={o} neg={neg}"));
        }
        // `δ ≈ 0.63` (`|ln(1 - δ)| < 1`, `sd == 0`, `z ≈ 0.46 < 1/2`).
        check_eq(
            &[0xa147_ae14_7ae1_47ae],
            0,
            true,
            o,
            &format!("delta 0.63 o={o}"),
        );
    }
}

#[test]
fn test_ln_static_empty_out_capacity_precedence() {
    let cap4 = Err(LnError::Capacity(CapacityError { min_n: 4 }));
    assert_eq!(ln_static::<3>(&[0], 0, &mut []), cap4);
    assert_eq!(ln_static::<3>(&[1], 0, &mut []), cap4);
    assert_eq!(ln_static::<4>(&[0], 0, &mut []), Err(LnError::Zero));
    assert_eq!(ln_static::<4>(&[1], 0, &mut []), Ok((0, false)));

    assert_eq!(ln_static_at::<3>(&[0], 0, &mut [], 0.25), cap4);
    assert_eq!(ln_static_at::<3>(&[1], 0, &mut [], 0.25), cap4);
    assert_eq!(
        ln_static_at::<4>(&[0], 0, &mut [], 0.25),
        Err(LnError::Zero)
    );
    assert_eq!(ln_static_at::<4>(&[1], 0, &mut [], 0.25), Ok((0, false)));
}

// Edge tests for `OPT-TRANS-01`: `exp_reduced` fast paths around `LN2_TOP_LIMB` (`-1`, `==`, `+1`)
// for both `exp_dyn` and `exp_static`, including exact `ln2` neighbors, all-zeros/all-ones lower
// limbs, leading zero limbs (`me == -1` via `m >= 0`), and `me < -1`.
#[test]
fn test_exp_ln2_top_limb_boundaries() {
    use crate::utils::trans::LN2_TOP_LIMB;
    let mut top = [0u64; 1];
    ln2_dyn(&mut top);
    assert_eq!(top[0], LN2_TOP_LIMB);

    for l in [1usize, 2, 4, 16] {
        let mut ln2_full = vec![0u64; l + 3];
        ln2_dyn(&mut ln2_full);
        let mut ln2_plus1 = ln2_full.clone();
        assert!(!crate::utils::utils::inc_buf(&mut ln2_plus1));
        let mut ln2_minus1 = ln2_full.clone();
        assert!(!crate::utils::utils::dec_buf(&mut ln2_minus1));

        let cases: Vec<(Vec<u64>, i64, &str)> = vec![
            (vec![LN2_TOP_LIMB - 1], -1, "top-1 single"),
            (
                vec![u64::MAX, u64::MAX, LN2_TOP_LIMB - 1],
                -1,
                "top-1 max low",
            ),
            (vec![0, 0, LN2_TOP_LIMB - 1], -1, "top-1 zero low"),
            (vec![LN2_TOP_LIMB], -1, "top== single"),
            (vec![0, 0, LN2_TOP_LIMB], -1, "top== zero low"),
            (vec![u64::MAX, u64::MAX, LN2_TOP_LIMB], -1, "top== max low"),
            (ln2_minus1, -1, "ln2 - 1 ulp"),
            (ln2_full, -1, "ln2 exact"),
            (ln2_plus1, -1, "ln2 + 1 ulp"),
            (vec![LN2_TOP_LIMB + 1], -1, "top+1 single"),
            (vec![0, 0, LN2_TOP_LIMB + 1], -1, "top+1 zero low"),
            (
                vec![u64::MAX, u64::MAX, LN2_TOP_LIMB + 1],
                -1,
                "top+1 max low",
            ),
            (vec![u64::MAX; l + 2], -1, "just below 1"),
            // Leading zero limbs shifting m=0/m=1 down to me=-1:
            (vec![u64::MAX, LN2_TOP_LIMB - 1, 0], 0, "top-1 with lz"),
            (vec![0, LN2_TOP_LIMB + 1, 0, 0], 1, "top+1 with 2 lz"),
            (vec![u64::MAX, LN2_TOP_LIMB, 0], 0, "top== with lz"),
            // me < -1 fast path:
            (vec![u64::MAX, u64::MAX], -2, "me=-2 max"),
            (vec![1], -3, "me=-3 tiny"),
        ];

        for (x, m, label) in &cases {
            check_full(x, *m, l, &exp_dyn);
            check_full(x, *m, l, &exp_static::<64>);
            // Also verify with sqr_bits == 0 and sqr_bits == 24
            check_full(x, *m, l, &|x, m, o| exp_dyn_at(x, m, o, 0));
            check_full(x, *m, l, &|x, m, o| exp_static_at::<64>(x, m, o, 0));
            let (mut gd, mut gs) = (vec![0u64; l], vec![0u64; l]);
            let kd = exp_dyn(x, *m, &mut gd).unwrap();
            let ks = exp_static::<64>(x, *m, &mut gs).unwrap();
            assert_eq!(kd, ks, "{label} l={l}: k");
            assert_within_ulp(&gd, &gs, &format!("{label} l={l}"));
        }
    }
}

// Adversarial boundary tests for `OPT-TRANS-07` (`chunk_quotient`):
// verifies `2^(wd - 1) <= A <= z * 2^k` and `z * 2^k - A < 1 + 2^-60` across `wd` boundaries
// (`1, 2, 63, 64, 65, 128, 129`), `d_hi == u64::MAX`, `d_128 == u128::MAX` overflow, `num_hi >> 64 == d1`,
// and both `limbs <= cap` and `limbs > cap`.
#[test]
fn test_chunk_quotient_boundaries() {
    use crate::utils::trans::chunk_quotient_dyn_for_test;
    use crate::utils::utils::bits;

    let window = |x: &[u64], lo: i64| -> u64 {
        let get = |i: i64| {
            usize::try_from(i)
                .ok()
                .and_then(|i| x.get(i))
                .map_or(0, |&l| l as u128)
        };
        let l = lo.div_euclid(64);
        ((get(l + 1) << 64 | get(l)) >> lo.rem_euclid(64)) as u64
    };

    let check_cq = |n: &[u64], d: &[u64], zb: u64, wd: u64, cap: usize, label: &str| {
        let (bn, bd) = (bits(n), bits(d));
        let ge = (1..=n.len().max(d.len()) as i64 + 1)
            .map(|j| (window(n, bn as i64 - 64 * j), window(d, bd as i64 - 64 * j)))
            .find(|(a, b)| a != b)
            .map_or(true, |(a, b)| a > b);
        let s = bd + zb + !ge as u64 - bn;
        let k = s + wd - 1;
        let a = chunk_quotient_dyn_for_test(n, d, zb, k, wd, cap);
        let al = buf_len(&a);
        assert_eq!(bits(&a[..al]), wd, "{label} wd={wd}: bits(A) != wd");

        // Compare `A * d` vs `n * 2^(k - zb)` (shift left on whichever side has negative shift).
        let sh = k as i64 - zb as i64;
        let mut lhs = vec![0u64; al + d.len()];
        lhs[al + d.len() - 1] = mul_buf(&a[..al], d, &mut lhs[..al + d.len() - 1]);
        let mut rhs = n.to_vec();
        if sh >= 0 {
            let (sl, sb) = split_sh(sh as u64);
            let mut shifted_rhs = vec![0u64; sl + rhs.len() + 1];
            shifted_rhs[sl..sl + rhs.len()].copy_from_slice(&rhs);
            shl_buf(&mut shifted_rhs[sl..], sb);
            rhs = shifted_rhs;
        } else {
            let (sl, sb) = split_sh((-sh) as u64);
            let mut shifted_lhs = vec![0u64; sl + lhs.len() + 1];
            shifted_lhs[sl..sl + lhs.len()].copy_from_slice(&lhs);
            shl_buf(&mut shifted_lhs[sl..], sb);
            lhs = shifted_lhs;
        }
        assert_ne!(
            cmp_buf(&lhs, &rhs),
            Ordering::Greater,
            "{label} wd={wd}: A > z * 2^k (violates ln_chain invariant!)"
        );

        // Verify tightness: `(rhs - lhs) < 2 * d_scaled` (and for wd <= 64, `(rhs - lhs) < (1 + 2^-60) * d_scaled`).
        let w = lhs.len().max(rhs.len());
        lhs.resize(w, 0);
        rhs.resize(w, 0);
        assert!(!sub_buf(&mut rhs, &lhs));
        let mut d_scaled = if sh >= 0 {
            d.to_vec()
        } else {
            let (sl, sb) = split_sh((-sh) as u64);
            let mut ds = vec![0u64; sl + d.len() + 1];
            ds[sl..sl + d.len()].copy_from_slice(d);
            shl_buf(&mut ds[sl..], sb);
            ds
        };
        if wd <= 64 && wd >= 2 {
            // Check `rem * 2^60 < (2^60 + 1) * d_scaled`, i.e. `z * 2^k - A < 1 + 2^-60`.
            let mut rem_hi = vec![0u64; rhs.len() + 1];
            rem_hi[..rhs.len()].copy_from_slice(&rhs);
            shl_buf(&mut rem_hi, 60);
            let mut bound = vec![0u64; d_scaled.len() + 2];
            bound[..d_scaled.len()].copy_from_slice(&d_scaled);
            shl_buf(&mut bound, 60);
            crate::utils::utils::add_buf(&mut bound, &d_scaled);
            assert_eq!(
                cmp_buf(&rem_hi, &bound),
                Ordering::Less,
                "{label} wd={wd}: gap too wide for ln_max_chunks"
            );
        } else if cap >= 2 * wd.div_ceil(64) as usize + 6 {
            d_scaled.push(0);
            shl_buf(&mut d_scaled, 1);
            assert_eq!(
                cmp_buf(&rhs, &d_scaled),
                Ordering::Less,
                "{label} wd={wd}: gap >= 2 units"
            );
        }
    };

    let cases: Vec<(Vec<u64>, Vec<u64>, u64, &str)> = vec![
        // d_hi == u64::MAX, bd = 64, 65, 128, 129, 192
        (vec![u64::MAX - 1], vec![u64::MAX], 64, "d=u64::MAX bd=64"),
        (
            vec![u64::MAX, u64::MAX],
            vec![1, u64::MAX],
            64,
            "d_hi=u64::MAX bd=128",
        ),
        (
            vec![u64::MAX, u64::MAX - 1, u64::MAX],
            vec![1, u64::MAX, u64::MAX],
            64,
            "d_128=u128::MAX ov bd=192",
        ),
        (
            vec![0, u64::MAX, 1],
            vec![1, u64::MAX, 1],
            128,
            "d_128=u128::MAX ov bd=129",
        ),
        // num_hi >> 64 == d1 (n barely under d, ge == false, e == wd)
        (
            vec![0, u64::MAX - 1, 1 << 63],
            vec![1, u64::MAX, 1 << 63],
            64,
            "num_hi_hi==d1 d1=2^63",
        ),
        (
            vec![0, 0, u64::MAX],
            vec![1, 1, u64::MAX],
            64,
            "num_hi_hi==d1 d1=MAX",
        ),
        // Knuth 2-step adjustment case: d1 = 2^63, d0 = u64::MAX, n barely under d
        (
            vec![u64::MAX, u64::MAX - 1, 1 << 63],
            vec![u64::MAX, u64::MAX, 1 << 63],
            64,
            "knuth 2-step",
        ),
        // n barely above d (ge == true, e == wd - 1)
        (
            vec![1, 0, 1 << 63],
            vec![0, 0, 1 << 63],
            64,
            "n barely above d",
        ),
        (
            vec![1, 1 << 63, 1 << 63],
            vec![0, 1 << 63, 1 << 63],
            0,
            "zb=0 barely above",
        ),
        // Tiny 1-bit / 2-bit operands
        (vec![1], vec![1], 64, "1/1"),
        (vec![3], vec![5], 64, "3/5"),
        // Larger multi-limb operands for wd > 64
        (rand_vec(8, 0x7001), rand_vec(8, 0x7002), 64, "rand 8x8"),
        (rand_vec(12, 0x7003), rand_vec(6, 0x7004), 512, "rand 12x6"),
        (rand_vec(6, 0x7005), rand_vec(12, 0x7006), 0, "rand 6x12"),
    ];

    for (n, d, zb, label) in &cases {
        for wd in [1u64, 2, 3, 7, 32, 62, 63, 64, 65, 127, 128, 129] {
            check_cq(n, d, *zb, wd, 16, label);
            // Also test tight `cap` (triggers `limbs > cap` fallback for wd > 64)
            if wd >= 65 {
                check_cq(n, d, *zb, wd, 4, &format!("{label} tight_cap"));
            }
        }
    }
}

// Explicit tests for `OPT-TRANS-10`: `ln2_combine` fast paths for `c == 0`, `c == +1`, `c == -1`.
#[test]
fn test_ln2_combine_c_zero_and_unit() {
    // `ln_dyn` / `ln_static` with `e == +1` (X in [2, 4)) directly invokes `ln2_combine(1, true, ...)`.
    for o in [1usize, 2, 4, 16] {
        for top in [2u64, 3] {
            let mut x = rand_vec(o + 1, 0x10_c100 + o as u64 + top);
            x[o] = top;
            check_ln_full(&x, 0, o, &ln_dyn);
            check_ln_full(&x, 0, o, &ln_static::<64>);
            check_ln_full(&x, 0, o, &|x, m, out| ln_dyn_at(x, m, out, 0.0));
        }
        // Exact X = 2 (e == 1, L == None)
        check_ln_full(&[2], 0, o, &ln_dyn);
        check_ln_full(&[2], 0, o, &ln_static::<64>);
    }

    // `ln_agm_dyn_at::<T>` / `ln_agm_static_at::<N, T>` with `cl = nx.e + 1 + l` hitting
    // exact `cl == 0`, `cl == +1`, and `cl == -1` (verified against `ln_full_oracle`).
    for o in [1usize, 2, 4, 16] {
        let f = o + 1;
        // T = 3 => (T + 1)^2 * 4 = 64
        let l = (64u64 * (f as u64 + 1) + 3).div_ceil(64).max(2);
        for cl in [-1i128, 0, 1] {
            let target_e = cl - 1 - l as i128;
            let me = target_e.div_euclid(64) as i64;
            let bit = target_e.rem_euclid(64) as u32;
            let mut x = rand_vec(o + 1, 0x10_c000 + o as u64 * 10 + (cl + 2) as u64);
            x[o] = (x[o] >> (63 - bit)) | (1u64 << bit);
            check_ln_full(&x, me, o, &|x, m, out| ln_agm_dyn_at::<3>(x, m, out));
            check_ln_full(&x, me, o, &|x, m, out| ln_agm_static_at::<64, 3>(x, m, out));
            // Also exact power of two at e = -1 (via m = -1, top bit 63) / e = +1 / e = -2
            let pow2 = [1u64 << bit];
            check_ln_full(&pow2, me, o, &|x, m, out| ln_agm_dyn_at::<3>(x, m, out));
            check_ln_full(&pow2, me, o, &|x, m, out| {
                ln_agm_static_at::<64, 3>(x, m, out)
            });
        }
    }
}

// Exhaustive bit-identity tests for `OPT-TRANS-16` (`Delta::extract_win` vs reference `Delta::limb`)
// across `!below` (`sh = 0..=64`), `below` (`sh = 0`, `l0` at every position including all-zeros),
// `base <= l0` and `base > l0`, negative and past-end `base`, and multiple window lengths.
#[test]
fn test_delta_extract_win_bit_identical() {
    use crate::utils::trans::delta_extract_win_compare_for_test;

    let f_rand = rand_vec(12, 0xD317_A001);
    let f_low_zeros = {
        let mut v = rand_vec(12, 0xD317_A002);
        v[0..5].fill(0);
        v
    };
    let f_top_only = {
        let mut v = vec![0u64; 12];
        v[11] = 0x8000_0000_0000_0001;
        v
    };
    let f_all_zeros = vec![0u64; 8];
    let f_single = vec![0x1234_5678_9abc_def1u64];

    // `!below`: test EVERY shift `0..=64` across negative, zero, interior, and past-end `base`.
    for (name, f) in [
        ("rand12", &f_rand[..]),
        ("low_zeros", &f_low_zeros[..]),
        ("single", &f_single[..]),
        ("all_zeros", &f_all_zeros[..]),
    ] {
        for sh in 0..=64u32 {
            for base in [-20i64, -3, -1, 0, 1, 5, 11, 12, 15] {
                for wlen in [0usize, 1, 2, 5, 16] {
                    let (got, want) = delta_extract_win_compare_for_test(f, sh, false, base, wlen);
                    assert_eq!(got, want, "!below {name} sh={sh} base={base} wlen={wlen}");
                }
            }
        }
    }

    // `below` (`sh == 0` as guaranteed by `LnNorm`): test every `l0` position (`base < l0`,
    // `base == l0`, `base > l0`, `l0` inside/outside `win`, and all-zeros `l0 == f.len()`).
    for (name, f) in [
        ("rand12_l0=0", &f_rand[..]),
        ("low_zeros_l0=5", &f_low_zeros[..]),
        ("top_only_l0=11", &f_top_only[..]),
        ("all_zeros_l0=len", &f_all_zeros[..]),
        ("single_l0=0", &f_single[..]),
    ] {
        for base in [-20i64, -4, -1, 0, 1, 4, 5, 6, 10, 11, 12, 15] {
            for wlen in [0usize, 1, 2, 5, 12, 20] {
                let (got, want) = delta_extract_win_compare_for_test(f, 0, true, base, wlen);
                assert_eq!(got, want, "below {name} base={base} wlen={wlen}");
            }
        }
    }
}

// Exhaustive oracle and parity tests for `OPT-TRANS-02` (`exp.small_taylor_max` node-free
// small-`o` Taylor loop) across `o ∈ 1..=16`, `j == 0` (`sqr_bits = 0` with both `lead >= 4` and
// `lead < 4`), `sqr_bits ∈ {0, 1, 8, 24, 60, 61, 130, 256}`, negative/zero/positive `m`, tiny,
// near-ln2-multiple, and large `X`, comparing Taylor (`small_taylor_max = 16`) vs `exp_entry`
// (`small_taylor_max = 0`) and `exp_full_oracle` on both `exp_dyn` and `exp_static`.
#[test]
fn test_exp_small_taylor_oracle_and_parity() {
    use crate::utils::trans::{exp_dyn_taylor_for_test, exp_static_taylor_for_test};

    let mut seed = 0x02_7401u64;
    for o in 1usize..=16 {
        let sqrs: &[u64] = if o <= 4 || o == 8 || o == 16 {
            &[0, 1, 8, 24, 60, 61, 130, 256]
        } else {
            &[0, 24, 61]
        };
        for &sqr_bits in sqrs {
            let dyn_on: ExpFn = &|x, m, out| exp_dyn_taylor_for_test(x, m, out, sqr_bits, 16);
            let dyn_off: ExpFn = &|x, m, out| exp_dyn_taylor_for_test(x, m, out, sqr_bits, 0);
            let st_on: ExpFn =
                &|x, m, out| exp_static_taylor_for_test::<64>(x, m, out, sqr_bits, 16);
            let st_off: ExpFn =
                &|x, m, out| exp_static_taylor_for_test::<64>(x, m, out, sqr_bits, 0);

            for m in [-3i64, -2, -1, 0, 1] {
                seed += 1;
                let mut x = rand_vec(o + 1, seed);
                if m == 1 {
                    x[o] = x[o] % 21 + 1;
                }
                if m == -1 && sqr_bits == 0 {
                    // Exercise both `lead >= 4` (Taylor runs with j == 0) and `lead < 4` (fallback).
                    let mut x_small = x.clone();
                    x_small[o] = (x_small[o] >> 6) | (1u64 << 57);
                    check_full(&x_small, -1, o, dyn_on);
                    check_full(&x_small, -1, o, st_on);
                    let (mut a, mut b) = (vec![0u64; o], vec![0u64; o]);
                    assert_eq!(
                        dyn_on(&x_small, -1, &mut a).unwrap(),
                        dyn_off(&x_small, -1, &mut b).unwrap()
                    );
                    assert_within_ulp(&a, &b, &format!("j=0 small o={o}"));
                }
                check_full(&x, m, o, dyn_on);
                check_full(&x, m, o, st_on);
                let (mut gd_on, mut gd_off, mut gs_on, mut gs_off) =
                    (vec![0u64; o], vec![0u64; o], vec![0u64; o], vec![0u64; o]);
                let kd_on = dyn_on(&x, m, &mut gd_on).unwrap();
                let kd_off = dyn_off(&x, m, &mut gd_off).unwrap();
                let ks_on = st_on(&x, m, &mut gs_on).unwrap();
                let ks_off = st_off(&x, m, &mut gs_off).unwrap();
                assert_eq!(
                    kd_on, ks_on,
                    "dyn vs static Taylor k o={o} m={m} sqr={sqr_bits}"
                );
                assert_within_ulp(
                    &gd_on,
                    &gs_on,
                    &format!("dyn vs static Taylor o={o} m={m} sqr={sqr_bits}"),
                );
                if kd_on == kd_off {
                    assert_within_ulp(
                        &gd_on,
                        &gd_off,
                        &format!("dyn Taylor vs entry o={o} m={m} sqr={sqr_bits}"),
                    );
                }
                if ks_on == ks_off {
                    assert_within_ulp(
                        &gs_on,
                        &gs_off,
                        &format!("static Taylor vs entry o={o} m={m} sqr={sqr_bits}"),
                    );
                }
            }

            // Near ln 2 multiples (r close to 0 or ln 2) and tiny X (below precision / deep lead).
            for c in [1u64, 64, 65] {
                let mut x = vec![0u64; o + 4];
                ln2_dyn(&mut x[..o + 3]);
                let top = mul_prim(&mut x[..o + 3], c);
                x[o + 3] = top;
                check_full(&x, 0, o, dyn_on);
                check_full(&x, 0, o, st_on);
            }
            for t in [4u64, 24, 63, 64, 65, 128] {
                let mut x = rand_vec(o + 1, seed + t);
                x[o] = (x[o] >> (t % 64)) | (1u64 << (63 - t % 64));
                let m = -1 - (t / 64) as i64;
                check_full(&x, m, o, dyn_on);
                check_full(&x, m, o, st_on);
            }
        }
    }

    // Tight static capacity (`N == o + 3`) forces `j = 0`; Taylor still handles `lead >= 4` cleanly.
    let x_lead = [0x1234_5678_9abc_def1u64, 0x00ff_1234_5678_9abc];
    check_full(&x_lead, -1, 1, &|x, m, out| {
        exp_static_taylor_for_test::<4>(x, m, out, 24, 16)
    });
    check_full(&x_lead, -1, 2, &|x, m, out| {
        exp_static_taylor_for_test::<5>(x, m, out, 24, 16)
    });
    // Oversized `small_taylor_max` (clamped defensively to 16) works safely at `o = 17`.
    let x17 = rand_vec(18, 0x02_0017);
    check_full(&x17, -1, 17, &|x, m, out| {
        exp_dyn_taylor_for_test(x, m, out, 24, 100)
    });
}

// Tests for `OPT-TRANS-05` (`exp.dyn_chunk_par_min_bits` serial/parallel split + calm-pool gate):
// verifies bit-exactness when `ser_min == par_min`, oracle agreement across `par_min ∈ 1..=256`,
// pool-width invariance across 2 and 4 threads, and calm-pool guarantee (`v * 64 < par_work` never
// queries `threads()`).
#[test]
fn test_exp_dyn_chunk_par_min_bits_and_calm() {
    use crate::utils::trans::exp_dyn_entry_knobs_for_test;

    // 1. Calm-pool invariant: when `v * 64 < par_work`, `threads` closure is NEVER queried.
    for o in [1usize, 4, 8, 18] {
        let mut x = rand_vec(o + 1, 0x05_c000 + o as u64);
        x[o] >>= 1;
        let mut out = vec![0u64; o];
        let queried = Cell::new(false);
        let v_upper = o + 2;
        let par_work = v_upper * 64 + 1;
        let _ = exp_dyn_entry_knobs_for_test(&x, 0, &mut out, 16, 4, par_work, || {
            queried.set(true);
            4
        });
        assert!(
            !queried.get(),
            "o={o} par_work={par_work}: calm exp_dyn_entry must not query pool_width"
        );
    }

    // 2. When `ser_min == par_min`, serial (`threads = 1`) and parallel (`threads = 4`) agree
    // bit-for-bit across every `par_min` value and match `exp_oracle`.
    for o in [20usize, 150] {
        let mut x = rand_vec(o, 0x05_0100 + o as u64);
        x[o - 1] >>= 1;
        for &min in &[1u64, 2, 4, 8, 16, 32, 64, 128, 256] {
            let (mut ser, mut par) = (vec![0u64; o], vec![0u64; o]);
            let zs = exp_dyn_entry_knobs_for_test(&x, 0, &mut ser, min, min, 64, || 1);
            let zp = exp_dyn_entry_knobs_for_test(&x, 0, &mut par, min, min, 64, || 4);
            assert_eq!(zs, zp, "o={o} min={min}: z");
            assert_eq!(ser, par, "o={o} min={min}: bit-exact serial vs parallel");
            if o <= 20 {
                check(&x, 0, o, |x, m, out| {
                    exp_dyn_entry_knobs_for_test(x, m, out, 16, min, 64, || 4)
                });
            }
        }
    }

    // 3. When `ser_min != par_min`: parallel path uses `par_min` consistently across 2-thread and
    // 4-thread pools (bit-identical) and agrees with serial within 1 ULP; when `count * v < par_work`
    // despite `v * 64 >= par_work`, falls back cleanly to `ser_min` (bit-identical to serial).
    let pool2 = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let pool4 = rayon::ThreadPoolBuilder::new()
        .num_threads(4)
        .build()
        .unwrap();
    let o = 150usize;
    let mut x = rand_vec(o, 0x05_0200);
    x[o - 1] >>= 1;
    let mut ser_ref = vec![0u64; o];
    let z_ref = exp_dyn_entry_knobs_for_test(&x, 0, &mut ser_ref, 16, 16, 1280, || 1);
    for &par_min in &[1u64, 4, 8, 32, 64, 256] {
        let (mut p2, mut p4) = (vec![0u64; o], vec![0u64; o]);
        let z2 =
            pool2.install(|| exp_dyn_entry_knobs_for_test(&x, 0, &mut p2, 16, par_min, 512, || 2));
        let z4 =
            pool4.install(|| exp_dyn_entry_knobs_for_test(&x, 0, &mut p4, 16, par_min, 512, || 4));
        assert_eq!((z2, &p2), (z4, &p4), "par_min={par_min}: 2t vs 4t");
        assert_eq!(z2, z_ref, "par_min={par_min}: z vs serial");
        assert_within_ulp(&p2, &ser_ref, &format!("par_min={par_min} vs serial"));

        // `v * 64 >= par_work` (151 * 64 = 9664 >= 5000) but `count * v < 5000` -> falls back
        // to `ser_min = 16`, matching `ser_ref` bit-for-bit!
        let mut fb = vec![0u64; o];
        let z_fb = exp_dyn_entry_knobs_for_test(&x, 0, &mut fb, 16, par_min, 5000, || 4);
        assert_eq!(
            (z_fb, &fb),
            (z_ref, &ser_ref),
            "par_min={par_min}: fallback to ser_min must match serial bit-for-bit"
        );
    }
}

// Thorough accuracy, boundary, and tight-static-capacity tests for `OPT-TRANS-09`
// (`u' * exp(z) = 1 ± delta'` argument reduction in `ln_reduced_norm`):
// covers `o ∈ {1, 4, 15, 16, 32, 64, 128, 256, 512}`, near-1 (`1 ± 2^-k` for `k = 1..=30`),
// near-2 (`2 - 2^-k`), near-0.5 (`0.5`, `0.5 ± 2^-k`), large/negative `m`, `ln_dyn`,
// `ln_dyn_at`, and `ln_static` at exact tight capacity `N == o + 4`.
#[test]
fn test_ln_exp_reduction_accuracy_and_boundaries() {
    // 1. Exact oracle checks at o ∈ {1, 4, 15, 16, 17, 32, 64} across random & extreme inputs.
    for &o in &[1usize, 4, 15, 16, 17, 32, 64] {
        for (i, m) in [-3i64, -2, -1, 0, 1, 2].into_iter().enumerate() {
            let x = rand_vec(o + 2, 0x09_0000 + o as u64 * 16 + i as u64);
            check_ln_full(&x, m, o, &|x, m, out| ln_dyn_at(x, m, out, 0.25));
            check_ln_full(&x, m, o, &ln_dyn);
            check_ln_full(&x, m, o, &|x, m, out| ln_static::<80>(x, m, out));
        }
    }

    // 2. Near-1 (`1 ± 2^-k` for k = 1..=30, straddling lead = 20), near-2 (`2 - 2^-k`),
    // and near-0.5 (`0.5`, `0.5 ± 2^-k`) at o = 16 (and tight static N = 20 == o + 4).
    let o = 16usize;
    let check_all = |x: &[u64], m: i64, label: &str| {
        let (want, kw, nw) = ln_full_oracle(x, m, o);
        for (name, res) in [
            ("ln_dyn_at(0.25)", {
                let mut g = vec![0u64; o];
                let (k, n) = ln_dyn_at(x, m, &mut g, 0.25).unwrap();
                (g, k, n)
            }),
            ("ln_dyn_at(0.0)", {
                let mut g = vec![0u64; o];
                let (k, n) = ln_dyn_at(x, m, &mut g, 0.0).unwrap();
                (g, k, n)
            }),
            ("ln_static<20>", {
                let mut g = vec![0u64; o];
                let (k, n) = ln_static::<20>(x, m, &mut g).unwrap();
                (g, k, n)
            }),
            ("ln_static_at<20>(0.25)", {
                let mut g = vec![0u64; o];
                let (k, n) = ln_static_at::<20>(x, m, &mut g, 0.25).unwrap();
                (g, k, n)
            }),
        ] {
            assert_ln_close(
                (&res.0, res.1, res.2),
                (&want, kw, nw),
                &format!("{label} {name}"),
            );
        }
    };

    // 1 + 2^-k and 1 - 2^-k for k = 1..=30 (both exact and with random lower limbs).
    for k in 1u32..=30 {
        let mut x_above = vec![0u64; o + 2];
        x_above[o + 1] = 1;
        x_above[o] = 1u64 << (64 - k);
        check_all(&x_above, 0, &format!("1 + 2^-{k} exact"));
        x_above[0] = 0xdead_beef_cafe_babe;
        x_above[o - 1] = 0x1234_5678_9abc_def1;
        check_all(&x_above, 0, &format!("1 + 2^-{k} perturbed"));

        let mut x_below = vec![0u64; o + 1];
        x_below[o] = u64::MAX - (1u64 << (64 - k)) + 1;
        check_all(&x_below, -1, &format!("1 - 2^-{k} exact"));
        let mut x_below_p = vec![u64::MAX; o + 1];
        x_below_p[o] = u64::MAX - (1u64 << (64 - k));
        check_all(&x_below_p, -1, &format!("1 - 2^-{k} perturbed"));
    }

    // Near-2 (`2 - 2^-k`): exercises Sub-case 1 (`!u_hi < 1 << 44`) and Sub-case 2 boundary.
    for k in [1usize, 10, 18, 19, 20, 21, 30, 64, 128] {
        let mut x = vec![u64::MAX; o + 3];
        x[o + 2] = 1;
        if k < 64 {
            x[o + 1] = u64::MAX - (1u64 << (64 - k));
        } else if k == 64 {
            x[o + 1] = u64::MAX;
            x[o] = u64::MAX - 1;
        } else {
            x[o + 1] = u64::MAX;
            x[o] = u64::MAX;
            x[o - 1] = u64::MAX - 1;
        }
        check_all(&x, 0, &format!("2 - 2^-{k} m=0"));
        check_all(&x, 2, &format!("2 - 2^-{k} m=2"));
        check_all(&x, -2, &format!("2 - 2^-{k} m=-2"));
    }

    // Near-0.5: exact 0.5, 0.5 + 2^-k, and 0.5 - 2^-k (`e = -2`, `c_ln2 = -1`).
    check_all(&[1u64 << 63], -1, "0.5 exact");
    for k in [2u32, 20, 50, 62] {
        let mut xp = vec![0u64; o + 1];
        xp[o] = (1u64 << 63) | (1u64 << (64 - k));
        check_all(&xp, -1, &format!("0.5 + 2^-{k}"));
        let mut xm = vec![u64::MAX; o + 1];
        xm[o] = (1u64 << 63) - (1u64 << (64 - k));
        check_all(&xm, -1, &format!("0.5 - 2^-{k}"));
    }

    // Extreme exponents m = ±2^60.
    let xe = rand_vec(o + 1, 0x09_eeee);
    check_all(&xe, 1 << 60, "m=+2^60");
    check_all(&xe, -(1 << 60), "m=-2^60");

    // 3. Large sizes o ∈ {64, 128, 256, 512}: series (`ln_dyn_at(0.25)`) and static (`ln_static`
    // at tight N == o + 4) match `ln_agm_dyn_at::<5>` within 1 ULP.
    for &lo in &[64usize, 128, 256, 512] {
        for (tag, m, set_top) in [
            ("approx_1.5", 0i64, 1u64),
            ("below_0.75", -1i64, 0xc000_0000_0000_0000u64),
            ("generic_big", 3i64, 17u64),
            ("generic_small", -3i64, 17u64),
        ] {
            let mut x = rand_vec(lo + 1, 0x09_1000 + lo as u64 + set_top);
            x[lo] = set_top;
            if tag == "approx_1.5" {
                x[lo - 1] = (x[lo - 1] & 0x1fff_ffff_ffff_ffff) | 0x8000_0000_0000_0000;
            }
            let (mut want, mut got_dyn) = (vec![0u64; lo], vec![0u64; lo]);
            let (kw, nw) = ln_agm_dyn_at::<5>(&x, m, &mut want).unwrap();
            let (kd, nd) = ln_dyn_at(&x, m, &mut got_dyn, 0.25).unwrap();
            assert_ln_close(
                (&got_dyn, kd, nd),
                (&want, kw, nw),
                &format!("ln_dyn_at(0.25) vs AGM o={lo} {tag}"),
            );
            if lo == 64 {
                let mut got_st = vec![0u64; lo];
                let (ks, ns) = ln_static::<68>(&x, m, &mut got_st).unwrap();
                assert_ln_close(
                    (&got_st, ks, ns),
                    (&want, kw, nw),
                    &format!("ln_static<68> vs AGM o={lo} {tag}"),
                );
            } else if lo == 256 {
                let mut got_st = vec![0u64; lo];
                let (ks, ns) = ln_static::<260>(&x, m, &mut got_st).unwrap();
                assert_ln_close(
                    (&got_st, ks, ns),
                    (&want, kw, nw),
                    &format!("ln_static<260> vs AGM o={lo} {tag}"),
                );
            }
        }
    }

    // 4. Tight capacity error contract (`N == o + 3` returns `CapacityError { min_n: o + 4 }`).
    let mut out16 = [0xAAu64; 16];
    let x16 = rand_vec(17, 0x09_cafe);
    assert_eq!(
        ln_static::<19>(&x16, 0, &mut out16),
        Err(LnError::Capacity(CapacityError { min_n: 20 }))
    );
    assert!(out16.iter().all(|&l| l == 0xAA));
}
