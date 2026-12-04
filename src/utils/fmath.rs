//! The float functions `core` has none of on stable Rust (`ln`, `log2`, `powf`, `sqrt`, `ceil`,
//! `floor`, `round`), written on `core` alone. Static code calls these and never `std`'s, so it
//! is the same code, picking the same algorithms, in a build without `std`; the few float bounds
//! both families read (exp's tail, ln's root count, the AGM's gate) call them too.
//!
//! What a caller may count on:
//! - `trunc`, `floor`, `ceil`, `round`: `std`'s value at every input (a zero's sign aside).
//! - `sqrt`: correctly rounded, so `std`'s bits.
//! - `log2`, `ln`, `powf`: **quick, good to 16 bits, and no table** (the user's word,
//!   2026-12-03: an error of 2^-16, even 2^-8, is acceptable where a search or a price reads
//!   them). The exponent comes off the bits and a short polynomial does the rest. `log2` is
//!   exact at a power of two, under the true value by at most 1.6e-5 and over it by rounding
//!   alone, so a tail bound made with it is still a bound. They price algorithms against each
//!   other, place gates and count a series' terms, where an answer a little off is still a
//!   correct one.

use core::f64::consts::LN_2;

/// log2 π.
pub const LOG2_PI: f64 = 1.651_496_129_472_318_8;

/// Whose `powf` a cost form is read with (`mul::karatsuba_cost`): a static model's is `Own`,
/// this module's, so it picks the same in a build without `std`; a fitted equation of the
/// dynamic family may keep `Std`, the one its constants were fitted with.
pub trait Pow {
    fn powf(x: f64, y: f64) -> f64;
}

/// This module's `powf`.
pub struct Own;

impl Pow for Own {
    #[inline(always)]
    fn powf(x: f64, y: f64) -> f64 {
        powf(x, y)
    }
}

/// `std`'s `powf`: dynamic code only.
#[cfg(feature = "std")]
pub struct Std;

#[cfg(feature = "std")]
impl Pow for Std {
    #[inline(always)]
    fn powf(x: f64, y: f64) -> f64 {
        x.powf(y)
    }
}

// 2^52: from here up every float is whole.
const WHOLE: f64 = 4_503_599_627_370_496.0;

// 2^k, for k from -1022 to 1023.
#[inline(always)]
const fn pow2(k: i32) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

/// x's whole part, toward zero. Whole already past 2^52, where it is returned as it is, like a
/// NaN or an infinity.
#[inline]
pub const fn trunc(x: f64) -> f64 {
    if x > -WHOLE && x < WHOLE {
        x as i64 as f64
    } else {
        x
    }
}

/// The greatest whole number at most x.
#[inline]
pub const fn floor(x: f64) -> f64 {
    let t = trunc(x);
    if t > x {
        t - 1.0
    } else {
        t
    }
}

/// The least whole number at least x.
#[inline]
pub const fn ceil(x: f64) -> f64 {
    let t = trunc(x);
    if t < x {
        t + 1.0
    } else {
        t
    }
}

/// The nearest whole number, a half away from zero.
#[inline]
pub const fn round(x: f64) -> f64 {
    let t = trunc(x);
    // Exact: x and t are within one of each other.
    let d = x - t;
    if d >= 0.5 {
        t + 1.0
    } else if d <= -0.5 {
        t - 1.0
    } else {
        t
    }
}

// log2(1 + f) over [0, 1) is f + f (1 - f) g(f), which is exact at both ends whatever stands
// for g. These five are g's quartic through its Chebyshev points, lowered until it is nowhere
// over g: so the whole is nowhere over log2, and under it by at most 1.6e-5 (2^-15.9).
// scripts/fmath_fit.py makes these and EXP2_H, and prints what each degree is worth.
const LOG2_G: [f64; 5] =
    [0.4426161125721608, -0.2765695030488455, 0.18410082887414905, -0.09720183373340174, 0.02569126267845146];

// The bit patterns of the normal positive floats, counted from the least (2^52 as bits).
const NORMALS: u64 = 0x7FE << 52;

// log2 of the normal positive float with these bits.
#[inline(always)]
const fn log2_normal(bits: u64) -> f64 {
    let e = (bits >> 52) as i32 - 1023;
    // The mantissa as a float in [1, 2), less 1: exact.
    let f = f64::from_bits(bits & ((1 << 52) - 1) | 1023 << 52) - 1.0;
    let f2 = f * f;
    let g = (LOG2_G[0] + LOG2_G[1] * f) + f2 * ((LOG2_G[2] + LOG2_G[3] * f) + LOG2_G[4] * f2);
    e as f64 + (f + f * (1.0 - f) * g)
}

// log2 of anything else: a subnormal by way of the normal range, and the edges.
#[cold]
const fn log2_rare(x: f64) -> f64 {
    if x > 0.0 && x < f64::INFINITY {
        log2_normal((x * pow2(54)).to_bits()) - 54.0
    } else if x == 0.0 {
        f64::NEG_INFINITY
    } else if x == f64::INFINITY {
        x
    } else {
        f64::NAN
    }
}

/// The base-2 logarithm, quickly: the exponent off the bits, and a polynomial in the mantissa's
/// fraction. A power of two's is its exponent, exactly. Under the true value by at most 1.6e-5
/// (16 bits) and over it by rounding alone, never falling, with no step from one power of two's
/// span to the next.
#[inline]
pub const fn log2(x: f64) -> f64 {
    let bits = x.to_bits();
    // One test: a zero or a subnormal wraps to the top, where a negative, an infinity and a
    // NaN are already.
    if bits.wrapping_sub(1 << 52) >= NORMALS {
        return log2_rare(x);
    }
    log2_normal(bits)
}

/// The natural logarithm, as `log2`'s: at most 1.2e-5 under.
#[inline]
pub const fn ln(x: f64) -> f64 {
    log2(x) * LN_2
}

// 2^f over [0, 1] is 1 + f - f (1 - f) h(f), exact at both ends: h's quadratic through its
// Chebyshev points, which leaves 2^f within 9.4e-6 of its value.
const EXP2_H: [f64; 3] = [0.3069087869981521, 0.06562509518928807, 0.013697663659296882];

/// 2^t, `powf`'s second half and nothing else's: t = n + f with n whole and f in [0, 1), 2^f
/// by a polynomial, scaled by 2^n. Exact at a whole t; within 1e-5 of its value elsewhere, with
/// no step at a whole t.
pub(crate) const fn exp2(t: f64) -> f64 {
    if t != t {
        return t;
    }
    if t >= 1024.0 {
        return f64::INFINITY;
    }
    if t < -1075.0 {
        return 0.0;
    }
    let n = floor(t);
    // Exact, but for a t so little under a whole number that it rounds to 1, where the
    // polynomial gives 2: right.
    let f = t - n;
    let p = 1.0 + f - f * (1.0 - f) * (EXP2_H[0] + f * (EXP2_H[1] + f * EXP2_H[2]));
    // In two steps: neither factor leaves the normal range for an n a finite result has.
    let n = n as i32;
    p * pow2(n / 2) * pow2(n - n / 2)
}

/// x^y for x >= 0, as 2^(y log2 x): within 1.2e-5 |y| + 1e-5 of its value. Karatsuba's cost
/// forms are why it is here (n^log2 3). 1 at y = 0 and at x = 1; a negative x is a NaN (the
/// cost models have none).
pub fn powf(x: f64, y: f64) -> f64 {
    if y == 0.0 || x == 1.0 {
        return 1.0;
    }
    if x == 0.0 {
        return if y > 0.0 { 0.0 } else { f64::INFINITY };
    }
    if !(x > 0.0) {
        return f64::NAN;
    }
    exp2(y * log2(x))
}

// A finite x > 0 as m 2^e with m in [1, 2).
#[inline]
const fn split(x: f64) -> (f64, i32) {
    let mut bits = x.to_bits();
    let mut e = -1023;
    if bits >> 52 == 0 {
        // A subnormal, brought into the normal range by 2^54.
        bits = (x * pow2(54)).to_bits();
        e -= 54;
    }
    let m = f64::from_bits(bits & ((1 << 52) - 1) | 1023 << 52);
    (m, e + (bits >> 52) as i32)
}

/// The square root, correctly rounded: x = m 4^h with m a whole number under 2^54, whose root's
/// first 54 bits are the integer root of m 2^54, and the bit under them with whether anything
/// is left rounds to nearest, ties to even.
pub fn sqrt(x: f64) -> f64 {
    if !(x > 0.0) {
        // A zero of either sign is its own root.
        return if x == 0.0 { x } else { f64::NAN };
    }
    if x == f64::INFINITY {
        return x;
    }
    let (m, e) = split(x);
    // m 2^52 is whole, in [2^52, 2^53), and x is it times 2^(e - 52).
    let (mut m, mut e) = ((m * WHOLE) as u64, e - 52);
    if e & 1 != 0 {
        m <<= 1;
        e -= 1;
    }
    let n = (m as u128) << 54;
    // In [2^53, 2^54): a bit past the 53 a float holds.
    let r = n.isqrt() as u64;
    let inexact = (r as u128 * r as u128 != n) as u64;
    let (half, top) = (r & 1, r >> 1);
    let q = top + (half & (inexact | top & 1));
    // sqrt(m) is r 2^-27, so q 2^-26.
    q as f64 * pow2(e / 2 - 26)
}
