// utils::utils::fmath, the float functions static code calls in place of std's: each is held to std's
// value, to the bits where fmath says so and within its stated bound elsewhere (log2, ln, exp2
// and powf to their 16 bits, and log2 to the side it errs on).

use crate::utils::utils::fmath;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

// Finite floats of every size and sign: random bits, and random fractions at random exponents.
fn spread(seed: u64, count: usize) -> Vec<f64> {
    let mut rng = StdRng::seed_from_u64(seed);
    let mut v = Vec::with_capacity(2 * count);
    while v.len() < 2 * count {
        let x = f64::from_bits(rng.r#gen::<u64>());
        if x.is_finite() {
            v.push(x);
        }
        let e = rng.gen_range(-60..60);
        v.push((rng.r#gen::<f64>() * 2.0 - 1.0) * 2f64.powi(e));
    }
    v
}

// The values where rounding turns: wholes, halves, their neighbours, the limits of the whole
// floats, and the specials.
fn edges() -> Vec<f64> {
    let mut v = vec![
        0.0,
        -0.0,
        f64::MIN_POSITIVE,
        f64::MAX,
        f64::MIN,
        f64::EPSILON,
        5e-324,
    ];
    for k in 0..40 {
        let w = k as f64;
        for d in [0.0, 0.25, 0.5, 0.75] {
            for x in [w + d, -(w + d)] {
                v.extend([
                    x,
                    f64::from_bits(x.to_bits() + 1),
                    f64::from_bits(x.to_bits().wrapping_sub(1)),
                ]);
            }
        }
    }
    for e in [51, 52, 53, 54, 62, 63, 64, 100] {
        let p = 2f64.powi(e);
        for x in [
            p,
            p - 1.0,
            p + 1.0,
            p - 0.5,
            p + 2.0,
            f64::from_bits(p.to_bits() - 1),
        ] {
            v.extend([x, -x]);
        }
    }
    v.into_iter().filter(|x| x.is_finite()).collect()
}

fn same(a: f64, b: f64) -> bool {
    // A zero's sign is not kept (fmath says so).
    a == b || (a.is_nan() && b.is_nan())
}

#[test]
fn test_fmath_rounding_is_stds() {
    let mut xs = edges();
    xs.extend(spread(1, 200_000));
    xs.extend([f64::INFINITY, f64::NEG_INFINITY, f64::NAN]);
    for x in xs {
        assert!(same(fmath::trunc(x), x.trunc()), "trunc({x:e})");
        assert!(same(fmath::floor(x), x.floor()), "floor({x:e})");
        assert!(same(fmath::ceil(x), x.ceil()), "ceil({x:e})");
        assert!(same(fmath::round(x), x.round()), "round({x:e})");
    }
}

#[test]
fn test_fmath_sqrt_is_correctly_rounded() {
    let mut xs: Vec<f64> = edges()
        .into_iter()
        .chain(spread(2, 200_000))
        .map(f64::abs)
        .collect();
    // Squares and their neighbours, where the root is a tie's distance from a float.
    let mut rng = StdRng::seed_from_u64(3);
    for _ in 0..50_000 {
        let r = (rng.r#gen::<u64>() >> rng.gen_range(11..60)) as f64;
        let sq = r * r;
        xs.extend([
            sq,
            f64::from_bits(sq.to_bits() + 1),
            f64::from_bits(sq.to_bits().saturating_sub(1)),
        ]);
    }
    // Subnormals and the largest.
    for k in 0..2000u64 {
        xs.push(f64::from_bits(1 + k * 0x000f_ffff_ffff));
        xs.push(f64::from_bits(f64::MAX.to_bits() - k));
    }
    for x in xs {
        assert_eq!(fmath::sqrt(x).to_bits(), x.sqrt().to_bits(), "sqrt({x:e})");
    }
    assert!(fmath::sqrt(-1.0).is_nan() && fmath::sqrt(f64::NAN).is_nan());
    assert_eq!(fmath::sqrt(f64::INFINITY), f64::INFINITY);
    assert_eq!(fmath::sqrt(-0.0).to_bits(), (-0.0f64).to_bits());
}

#[test]
fn test_fmath_sqrt_specials_and_portable_parity() {
    let non_nan_cases = [
        0.0f64,
        -0.0,
        f64::from_bits(1),
        f64::from_bits(2),
        f64::from_bits((1u64 << 52) - 1),
        f64::MIN_POSITIVE,
        f64::from_bits(f64::MIN_POSITIVE.to_bits() + 1),
        0.25,
        0.5,
        1.0,
        2.0,
        3.0,
        4.0,
        9.0,
        f64::from_bits(1.0f64.to_bits() - 1),
        f64::from_bits(1.0f64.to_bits() + 1),
        1e-100,
        1e100,
        f64::MAX,
        f64::from_bits(f64::MAX.to_bits() - 1),
        f64::INFINITY,
    ];
    for x in non_nan_cases {
        let want = x.sqrt().to_bits();
        assert_eq!(fmath::sqrt(x).to_bits(), want, "sqrt({x:e})");
        assert_eq!(
            fmath::sqrt_portable(x).to_bits(),
            want,
            "sqrt_portable({x:e})"
        );
    }
    let nan_cases = [
        -f64::from_bits(1),
        f64::from_bits(0x8000_0000_0000_0001),
        -f64::MIN_POSITIVE,
        -1.0,
        -f64::MAX,
        f64::NEG_INFINITY,
        f64::NAN,
        -f64::NAN,
        f64::from_bits(0x7ff8_0000_0000_0001),
        f64::from_bits(0x7ff0_0000_0000_0001),
        f64::from_bits(0xfff0_0000_0000_0001),
    ];
    for x in nan_cases {
        assert!(fmath::sqrt(x).is_nan(), "sqrt({x:e}) should be NaN");
        assert!(
            fmath::sqrt_portable(x).is_nan(),
            "sqrt_portable({x:e}) should be NaN"
        );
    }
}

#[test]
fn test_fmath_log2_is_exact_at_powers_of_two() {
    for k in -1074..=1023 {
        let x = if k < -1022 {
            f64::from_bits(1 << (k + 1074))
        } else {
            2f64.powi(k)
        };
        assert_eq!(fmath::log2(x), k as f64, "log2(2^{k})");
    }
    assert_eq!(fmath::ln(1.0), 0.0);
}

#[test]
fn test_fmath_logs_hold_their_bound() {
    let mut xs: Vec<f64> = spread(4, 300_000)
        .into_iter()
        .map(f64::abs)
        .filter(|&x| x > 0.0)
        .collect();
    // What the cost models pass: sizes in limbs and bits, and values a few ulps from 1, where a
    // logarithm keeps its precision only if the reduction does.
    xs.extend((1..200_000u64).map(|n| n as f64));
    xs.extend((0..64).map(|k| (1u64 << k) as f64 * 64.0 + 1.0));
    for k in 1..2000u64 {
        xs.push(f64::from_bits(1f64.to_bits() + k * k));
        xs.push(f64::from_bits(1f64.to_bits() - k * k));
    }
    xs.extend([
        f64::MIN_POSITIVE,
        5e-324,
        f64::MAX,
        core::f64::consts::SQRT_2,
        core::f64::consts::FRAC_1_SQRT_2,
    ]);
    for x in xs {
        // A polynomial lowered until it is nowhere over log2: under by at most 1.6e-5 (16 bits),
        // over by rounding alone.
        let over = |want: f64| 4e-15 * (1.0 + want.abs());
        let (got, want) = (fmath::log2(x), x.log2());
        assert!(
            got <= want + over(want) && want - got <= 1.7e-5,
            "log2({x:e}): {got:e} for {want:e}"
        );
        let (got, want) = (fmath::ln(x), x.ln());
        assert!(
            got <= want + over(want) && want - got <= 1.2e-5,
            "ln({x:e}): {got:e} for {want:e}"
        );
    }
    // Never falling, over the sizes the models and the term counts pass.
    let mut last = f64::NEG_INFINITY;
    for n in 1..3_000_000u64 {
        let l = fmath::log2(n as f64);
        assert!(l >= last, "log2 falls at {n}");
        last = l;
    }
    // No step from one power of two's span to the next: an ulp of the argument either side of
    // one moves the logarithm by rounding alone.
    for k in [-1022, -40, -1, 0, 1, 2, 10, 52, 700] {
        let end = 2f64.powi(k);
        let (under, over) = (
            f64::from_bits(end.to_bits() - 1),
            f64::from_bits(end.to_bits() + 1),
        );
        let (a, b, c) = (fmath::log2(under), fmath::log2(end), fmath::log2(over));
        assert!(
            a <= b && b <= c && c - a <= 1e-12,
            "2^{k}: {a:e} {b:e} {c:e}"
        );
    }
    let logs: [(fn(f64) -> f64, fn(f64) -> f64); 2] =
        [(fmath::ln, f64::ln), (fmath::log2, f64::log2)];
    for (f, g) in logs {
        assert_eq!(f(0.0), g(0.0));
        assert_eq!(f(f64::INFINITY), g(f64::INFINITY));
        assert!(f(-1.0).is_nan() && f(f64::NAN).is_nan());
    }
}

#[test]
fn test_fmath_powers_hold_their_bound() {
    let mut rng = StdRng::seed_from_u64(5);
    for _ in 0..300_000 {
        let t = (rng.r#gen::<f64>() * 2.0 - 1.0) * 2f64.powi(rng.gen_range(-30..10));
        let (got, want) = (fmath::exp2(t), t.exp2());
        assert!(
            (got / want - 1.0).abs() <= 1e-5,
            "exp2({t:e}): {got:e} for {want:e}"
        );
    }
    for k in -1022..=1023 {
        assert_eq!(fmath::exp2(k as f64), 2f64.powi(k), "exp2({k})");
    }
    // Just under a whole number, where t less its floor rounds to 1, and just over one: no step.
    for k in [-700, -1, 0, 1, 53, 900] {
        for t in [k as f64 - 1e-18, k as f64 - 1e-9, k as f64 + 1e-9] {
            let (got, want) = (fmath::exp2(t), t.exp2());
            assert!(
                (got / want - 1.0).abs() <= 1e-5,
                "exp2({t:e}): {got:e} for {want:e}"
            );
        }
    }
    assert_eq!(fmath::exp2(1024.0), f64::INFINITY);
    assert_eq!(fmath::exp2(-1080.0), 0.0);
    assert!(fmath::exp2(f64::NAN).is_nan());
    // The models' powers: a size to an exponent near log2 3, its excess over 1, or 2 less it.
    for _ in 0..300_000 {
        let x = match rng.gen_range(0..3) {
            0 => rng.gen_range(1..1u64 << 24) as f64,
            1 => rng.r#gen::<f64>() * 2f64.powi(rng.gen_range(-20..40)),
            _ => rng.gen_range(1.0..100.0),
        };
        let y = [
            1.584962501,
            1.5849625007,
            0.584962501,
            2.0 - 1.584962501,
            rng.gen_range(-3.0..3.0),
        ][rng.gen_range(0..5)];
        if x == 0.0 {
            continue;
        }
        // 2^(y log2 x): the logarithm's 1.6e-5 in the exponent, y times, and exp2's own 1e-5.
        let (got, want) = (fmath::powf(x, y), x.powf(y));
        assert!(
            (got / want - 1.0).abs() <= 1.2e-5 * y.abs() + 1e-5,
            "powf({x:e}, {y}): {got:e} for {want:e}"
        );
    }
    assert_eq!(fmath::powf(0.0, 1.584962501), 0.0);
    assert_eq!(fmath::powf(0.0, -1.0), f64::INFINITY);
    assert_eq!(fmath::powf(7.0, 0.0), 1.0);
    assert_eq!(fmath::powf(1.0, 123.5), 1.0);
    assert!(fmath::powf(-2.0, 0.5).is_nan());
}

#[test]
fn test_fmath_powf_special_cases() {
    // Regression for BUG-UTILS-02: powf(±0.0, NaN) must return NaN, not +inf.
    assert!(fmath::powf(0.0, f64::NAN).is_nan());
    assert!(fmath::powf(-0.0, f64::NAN).is_nan());

    // IEEE 754 exceptions preserved: x^0 = 1 and 1^y = 1 even with NaN/inf/negative bases.
    for x in [
        0.0,
        -0.0,
        1.0,
        2.5,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert_eq!(fmath::powf(x, 0.0), 1.0, "powf({x}, 0.0)");
        assert_eq!(fmath::powf(x, -0.0), 1.0, "powf({x}, -0.0)");
    }
    for y in [
        0.0,
        -0.0,
        1.0,
        -1.0,
        2.5,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert_eq!(fmath::powf(1.0, y), 1.0, "powf(1.0, {y})");
    }

    // NaN propagation everywhere else.
    for x in [
        0.0,
        -0.0,
        0.5,
        2.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert!(fmath::powf(x, f64::NAN).is_nan(), "powf({x}, NaN)");
    }
    for y in [
        0.5,
        -0.5,
        2.0,
        -2.0,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NAN,
    ] {
        assert!(fmath::powf(f64::NAN, y).is_nan(), "powf(NaN, {y})");
    }

    // Zero bases with finite and infinite non-zero exponents.
    for z in [0.0, -0.0] {
        assert_eq!(fmath::powf(z, 2.0), 0.0);
        assert_eq!(fmath::powf(z, 0.5), 0.0);
        assert_eq!(fmath::powf(z, f64::INFINITY), 0.0);
        assert_eq!(fmath::powf(z, -2.0), f64::INFINITY);
        assert_eq!(fmath::powf(z, -0.5), f64::INFINITY);
        assert_eq!(fmath::powf(z, f64::NEG_INFINITY), f64::INFINITY);
    }

    // Positive finite and +inf bases with infinite exponents.
    assert_eq!(fmath::powf(f64::INFINITY, 2.0), f64::INFINITY);
    assert_eq!(fmath::powf(f64::INFINITY, -2.0), 0.0);
    assert_eq!(fmath::powf(f64::INFINITY, f64::INFINITY), f64::INFINITY);
    assert_eq!(fmath::powf(f64::INFINITY, f64::NEG_INFINITY), 0.0);
    assert_eq!(fmath::powf(2.0, f64::INFINITY), f64::INFINITY);
    assert_eq!(fmath::powf(2.0, f64::NEG_INFINITY), 0.0);
    assert_eq!(fmath::powf(0.5, f64::INFINITY), 0.0);
    assert_eq!(fmath::powf(0.5, f64::NEG_INFINITY), f64::INFINITY);

    // Negative bases return NaN for all non-zero exponents (cost-model domain is x >= 0).
    for x in [-0.5, -1.0, -2.0, f64::NEG_INFINITY] {
        for y in [0.5, -0.5, 2.0, -3.0, f64::INFINITY, f64::NEG_INFINITY] {
            assert!(fmath::powf(x, y).is_nan(), "powf({x}, {y})");
        }
    }

    // 1 ULP on either side of 1.0 with infinite exponents (log2 must stay strictly nonzero).
    let below_one = f64::from_bits(1.0f64.to_bits() - 1);
    let above_one = f64::from_bits(1.0f64.to_bits() + 1);
    assert_eq!(fmath::powf(below_one, f64::INFINITY), 0.0);
    assert_eq!(fmath::powf(below_one, f64::NEG_INFINITY), f64::INFINITY);
    assert_eq!(fmath::powf(above_one, f64::INFINITY), f64::INFINITY);
    assert_eq!(fmath::powf(above_one, f64::NEG_INFINITY), 0.0);

    // Subnormal bases, overflow/underflow limits, and signed/payload NaNs.
    let subnormal = f64::from_bits(1);
    assert_eq!(fmath::powf(subnormal, f64::INFINITY), 0.0);
    assert_eq!(fmath::powf(subnormal, f64::NEG_INFINITY), f64::INFINITY);
    assert_eq!(fmath::powf(subnormal, -1.0), f64::INFINITY);
    assert!(fmath::powf(subnormal, f64::NAN).is_nan());
    assert_eq!(fmath::powf(f64::MAX, 2.0), f64::INFINITY);
    assert_eq!(fmath::powf(f64::MAX, -2.0), 0.0);
    assert_eq!(fmath::powf(f64::MIN_POSITIVE, 2.0), 0.0);
    assert_eq!(fmath::powf(f64::MIN_POSITIVE, -2.0), f64::INFINITY);
    for nan in [-f64::NAN, f64::from_bits(0x7ff8_0000_0000_0001)] {
        assert!(fmath::powf(0.0, nan).is_nan());
        assert!(fmath::powf(-0.0, nan).is_nan());
        assert_eq!(fmath::powf(1.0, nan), 1.0);
        assert_eq!(fmath::powf(nan, 0.0), 1.0);
        assert_eq!(fmath::powf(nan, -0.0), 1.0);
    }
}
