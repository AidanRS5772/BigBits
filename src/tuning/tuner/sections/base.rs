//! Section `base`: schoolbook basecase crossovers (x86 ADX linear cutoffs, scalar basecases,
//! x86 FMA vs AVX2 strip choice, and output-strip SIMD thresholds mapped to `BASE_NEVER` if unused).

use crate::tuning::resolve::Value;
use crate::tuning::schema::BASE_NEVER;
use crate::tuning::tuner::measure::{pad, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{cutoff_sweep, int, keep, with_knob};
use crate::utils::mul::{hi_mul_buf, mid_mul_buf, mul_buf, sqr_buf};
use std::hint::black_box;

#[cfg(target_arch = "x86_64")]
use crate::tuning::tuner::sweep::param_sweep;
#[cfg(target_arch = "x86_64")]
use crate::utils::mul::mul_add_prim;
#[cfg(target_arch = "x86_64")]
use crate::utils::utils::add_mul_limb;

fn sweep_pair(
    level: Level,
    knob: &'static str,
    sizes: &[usize],
    upper: usize,
    vals: [&Value; 2],
    pin: Option<(&'static str, &Value)>,
    mk: impl Fn(usize, usize) -> Probe<'static>,
) -> Tuned {
    cutoff_sweep(level, knob, sizes, None, upper, &|n, p| {
        vals.map(|v| {
            let pr = with_knob(knob, v, mk(n, p));
            match pin {
                Some((k, pv)) => with_knob(k, pv, pr),
                None => pr,
            }
        })
    })
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    let (never, max_on, zero, one, on) = (
        Value::Int(BASE_NEVER as u64),
        Value::Int(1 << 20),
        Value::Int(0),
        Value::Int(1),
        Value::Int(4),
    );
    let mul_probe = |n: usize, sa: u64, sb: u64, p: usize| {
        let (a, b) = (pad(n, n as u64 * sa + 1, p), pad(n, n as u64 * sb + 2, p));
        let mut dst = vec![0u64; 2 * n - 1];
        Probe::new("mul_buf", move || {
            black_box(mul_buf(black_box(&a), black_box(&b), black_box(&mut dst)));
        })
    };
    let sqr_probe = |n: usize, s: u64, p: usize| {
        let a = pad(n, n as u64 * s + 1, p);
        let mut dst = vec![0u64; 2 * n - 1];
        Probe::new("sqr_buf", move || {
            black_box(sqr_buf(black_box(&a), black_box(&mut dst)));
        })
    };
    let mid_probe = |n: usize, sa: u64, sb: u64, p: usize| {
        let (long, short) = (
            pad(2 * n - 1, n as u64 * sa + 1, p),
            pad(n, n as u64 * sb + 2, p),
        );
        let mut dst = vec![0u64; n];
        Probe::new("mid_mul_buf", move || {
            black_box(mid_mul_buf(
                black_box(&long),
                black_box(&short),
                black_box(&mut dst),
            ));
        })
    };

    let keep_above = |out: &mut Vec<Tuned>, mut t: Tuned, top: usize| {
        if int(&t.value) as usize > top {
            t.value = Value::Int(BASE_NEVER as u64);
        }
        keep("base", out, t);
    };
    let keep_below = |out: &mut Vec<Tuned>, mut t: Tuned, min_use: usize| {
        if (int(&t.value) as usize) < min_use {
            t.value = Value::Int(0);
        }
        keep("base", out, t);
    };

    #[cfg(target_arch = "x86_64")]
    if crate::utils::adx_available() {
        let (plain, adx) = (Value::Int(1 << 40), Value::Int(0));
        let sizes: Vec<usize> = (1..=96).collect();
        keep(
            "base",
            &mut out,
            sweep_pair(
                level,
                "base.prim_adx",
                &sizes,
                1,
                [&plain, &adx],
                None,
                |n, p| {
                    let mut a = pad(n, n as u64 * 3 + 1, p);
                    Probe::new("mul_add_prim", move || {
                        black_box(mul_add_prim(
                            black_box(&mut a),
                            black_box(0x9e37_79b9_7f4a_7c15),
                            0,
                        ));
                    })
                },
            ),
        );
        keep(
            "base",
            &mut out,
            sweep_pair(
                level,
                "base.limb_adx",
                &sizes,
                1,
                [&plain, &adx],
                None,
                |n, p| {
                    let (mut x, s) = (pad(n, n as u64 * 5 + 2, p), pad(n, n as u64 * 7 + 3, p));
                    Probe::new("add_mul_limb", move || {
                        black_box(add_mul_limb(
                            black_box(&mut x),
                            black_box(&s),
                            black_box(0x9e37_79b9_7f4a_7c15),
                        ));
                    })
                },
            ),
        );
    }

    let mid_sizes: Vec<usize> = (4..=48).step_by(2).collect();
    keep_above(
        &mut out,
        sweep_pair(
            level,
            "base.mid_row_min",
            &mid_sizes,
            1,
            [&never, &one],
            Some(("base.simd_mid_min", &never)),
            |n, p| mid_probe(n, 11, 13, p),
        ),
        *mid_sizes.last().unwrap(),
    );

    let four_sizes: Vec<usize> = (4..=40).step_by(2).collect();
    keep_below(
        &mut out,
        sweep_pair(
            level,
            "base.four_row_max",
            &four_sizes,
            0,
            [&max_on, &zero],
            Some(("base.simd_mul_min", &never)),
            |n, p| mul_probe(n, 17, 19, p),
        ),
        4,
    );

    let sqr_sizes: Vec<usize> = (4..=56).step_by(2).collect();
    keep_below(
        &mut out,
        sweep_pair(
            level,
            "base.sqr_doubled_max",
            &sqr_sizes,
            0,
            [&max_on, &zero],
            Some(("base.simd_sqr_min", &never)),
            |n, p| sqr_probe(n, 23, p),
        ),
        4,
    );

    #[cfg(target_arch = "x86_64")]
    if crate::utils::avx2_fma_available() {
        let fma = param_sweep(
            level,
            "base.x86_fma_strips",
            &[24, 32, 48, 64, 80, 96],
            &[Value::Bool(false), Value::Bool(true)],
            &|n, c, p| {
                with_knob(
                    "base.simd_mul_min",
                    &on,
                    with_knob("base.x86_fma_strips", c, mul_probe(n, 29, 31, p)),
                )
            },
        );
        keep("base", &mut out, fma);
    }

    #[cfg(target_arch = "aarch64")]
    let has_simd = true;
    #[cfg(target_arch = "x86_64")]
    let has_simd = crate::utils::avx2_available();
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    let has_simd = false;

    if has_simd {
        let strip_sizes = [
            8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 48, 56, 64, 80, 96,
        ];
        let top = *strip_sizes.last().unwrap();
        let sweep_simd =
            |out: &mut Vec<Tuned>, knob, mk: &dyn Fn(usize, usize) -> Probe<'static>| {
                keep_above(
                    out,
                    sweep_pair(level, knob, &strip_sizes, 1, [&never, &on], None, mk),
                    top,
                );
            };
        sweep_simd(&mut out, "base.simd_mul_min", &|n, p| {
            mul_probe(n, 37, 41, p)
        });
        sweep_simd(&mut out, "base.simd_sqr_min", &|n, p| sqr_probe(n, 43, p));
        sweep_simd(&mut out, "base.simd_mid_min", &|n, p| {
            mid_probe(n, 47, 53, p)
        });
        sweep_simd(&mut out, "base.simd_hi_min", &|n, p| {
            let (a, b) = (pad(n, n as u64 * 59 + 1, p), pad(n, n as u64 * 61 + 2, p));
            let mut dst = vec![0u64; n];
            Probe::new("hi_mul_buf", move || {
                black_box(hi_mul_buf(
                    black_box(&a),
                    black_box(&b),
                    black_box(&mut dst),
                ));
            })
        });
    }

    out
}
