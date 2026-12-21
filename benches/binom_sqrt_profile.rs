//! Allocation-free timed loops for profiling binomial and Zimmermann square roots.
//! Example: cargo bench --profile prof --bench binom_sqrt_profile --
//! --limbs 16 --shape full --pattern random --mode binom --seconds 3

use big_bits::tuning::resolved::sqrt::{
    DYN_APPROX as DYN_SQRT_APPROX_ZIMMERMAN_CUTOFF, DYN_ONLY as DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF,
    DYN_REM as DYN_SQRT_REM_ZIMMERMAN_CUTOFF, STATIC_APPROX as STATIC_SQRT_APPROX_ZIMMERMAN_CUTOFF,
    STATIC_ONLY as STATIC_SQRT_ONLY_ZIMMERMAN_CUTOFF,
    STATIC_REM as STATIC_SQRT_REM_ZIMMERMAN_CUTOFF,
};
use big_bits::utils::sqrt::{
    binom_sqrt, binom_sqrt_core, sqrt_approx_dyn, sqrt_approx_static, sqrt_dyn, sqrt_dyn_at,
    sqrt_only_dyn, sqrt_only_static, sqrt_static,
};
use std::{
    env,
    hint::black_box,
    time::{Duration, Instant},
};

type Sqrt = fn(&mut [u64], &mut [u64]);

fn copy_only(x: &mut [u64], s: &mut [u64]) {
    black_box((x, s));
}

fn sqrt_dyn_classic(x: &mut [u64], s: &mut [u64]) {
    sqrt_dyn_at(x, s, usize::MAX);
}

fn static_entry<const N: usize>(mode: &str) -> Sqrt {
    match mode {
        "zimmer-static" => sqrt_static::<N>,
        "zimmer-static-only" => sqrt_only_static::<N>,
        "zimmer-static-approx" => sqrt_approx_static::<N>,
        _ => unreachable!(),
    }
}

fn resolve_static(mode: &str, cap: usize) -> Sqrt {
    match cap {
        32 => static_entry::<32>(mode),
        64 => static_entry::<64>(mode),
        128 => static_entry::<128>(mode),
        256 => static_entry::<256>(mode),
        512 => static_entry::<512>(mode),
        1024 => static_entry::<1024>(mode),
        2048 => static_entry::<2048>(mode),
        4096 => static_entry::<4096>(mode),
        8192 => static_entry::<8192>(mode),
        _ => panic!("static profiling supports capacities in {{32,64,128,256,512,1024,2048,4096,8192}}, got {cap}"),
    }
}

fn run_one(
    root_len: usize,
    shape: &str,
    pattern: &str,
    mode: &str,
    static_n: Option<usize>,
    seconds: f64,
    warmup_ms: u64,
) {
    assert!(root_len > 0 && seconds.is_finite() && seconds > 0.0);
    let x_len = match shape {
        "full" => 2 * root_len,
        "padded" => root_len + 1,
        "near-full" => (2 * root_len).saturating_sub(1).max(root_len + 1),
        "padded-3q" => (3 * root_len / 2).max(root_len + 1),
        _ => panic!("shape must be full, padded, near-full, or padded-3q"),
    };
    let entry: Sqrt = match mode {
        "binom" => binom_sqrt,
        "core" => binom_sqrt_core,
        "only" => sqrt_only_dyn,
        "approx" => sqrt_approx_dyn,
        "zimmer" => sqrt_dyn,
        "zimmer-classic" => sqrt_dyn_classic,
        "zimmer-only" => sqrt_only_dyn,
        "zimmer-approx" => sqrt_approx_dyn,
        "zimmer-static" | "zimmer-static-only" | "zimmer-static-approx" => {
            let cap = static_n.unwrap_or_else(|| (2 * root_len).next_power_of_two().max(64));
            assert!(
                cap >= x_len && cap >= root_len,
                "static capacity {cap} too small for x_len={x_len}, root_len={root_len}"
            );
            resolve_static(mode, cap)
        }
        "copy" => copy_only,
        _ => panic!("unknown sqrt profiling mode {mode}"),
    };
    let cutoff = match mode {
        "only" | "zimmer-only" => Some(DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF),
        "approx" | "zimmer-approx" => Some(DYN_SQRT_APPROX_ZIMMERMAN_CUTOFF),
        "zimmer" | "zimmer-classic" => Some(DYN_SQRT_REM_ZIMMERMAN_CUTOFF),
        "zimmer-static" => Some(STATIC_SQRT_REM_ZIMMERMAN_CUTOFF),
        "zimmer-static-only" => Some(STATIC_SQRT_ONLY_ZIMMERMAN_CUTOFF),
        "zimmer-static-approx" => Some(STATIC_SQRT_APPROX_ZIMMERMAN_CUTOFF),
        _ => None,
    };
    if let Some(cutoff) = cutoff {
        if mode.starts_with("zimmer") {
            assert!(
                root_len >= cutoff,
                "mode {mode} requires root_len >= {cutoff}, got {root_len}"
            );
        } else {
            assert!(
                root_len < cutoff,
                "mode {mode} requires root_len < {cutoff}, got {root_len}"
            );
        }
    }
    assert!(
        mode != "core" || (pattern != "shifted" && pattern != "shifted2"),
        "core requires normalized input"
    );

    // Many deterministic inputs avoid training the predictor on one operand.
    let mut state =
        0x5351_5254_5052_4f46u64 ^ (root_len as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    let inputs: Vec<Vec<u64>> = (0..256)
        .map(|_| {
            let mut x: Vec<u64> = (0..x_len)
                .map(|_| {
                    state ^= state << 13;
                    state ^= state >> 7;
                    state ^= state << 17;
                    state
                })
                .collect();
            match pattern {
                "random" => x[x_len - 1] |= 1 << 63,
                "shifted" => x[x_len - 1] = 1,
                "shifted2" => x[x_len - 1] = (x[x_len - 1] >> 2) | (1 << 60),
                "ones" => x.fill(u64::MAX),
                "power" => {
                    x.fill(0);
                    x[x_len - 1] = 1 << 62;
                }
                _ => panic!("pattern must be random, shifted, shifted2, ones, or power"),
            }
            x
        })
        .collect();
    let mut work = vec![0; x_len];
    let mut root = vec![0; root_len];
    let mut run = |duration: Duration| {
        let start = Instant::now();
        let mut operations = 0u64;
        loop {
            for input in &inputs {
                work.copy_from_slice(black_box(input));
                entry(black_box(&mut work), black_box(&mut root));
                black_box(&root);
            }
            operations += inputs.len() as u64;
            if start.elapsed() >= duration {
                break;
            }
        }
        (operations, start.elapsed())
    };
    if warmup_ms > 0 {
        run(Duration::from_millis(warmup_ms));
    }
    let (operations, elapsed) = run(Duration::from_secs_f64(seconds));
    println!(
        "RESULT limbs={root_len} x_len={x_len} shape={shape} pattern={pattern} mode={mode} operations={operations} seconds={:.6} ns_per_op={:.3} checksum={:016x}",
        elapsed.as_secs_f64(),
        elapsed.as_nanos() as f64 / operations as f64,
        black_box(root.iter().chain(&work).fold(0u64, |v, &limb| v.rotate_left(7) ^ limb)),
    );
}

fn main() {
    let mut limbs_arg = String::from("16");
    let mut shape = String::from("full");
    let mut pattern = String::from("random");
    let mut mode = String::from("binom");
    let mut static_n: Option<usize> = None;
    let mut seconds = 3.0f64;
    let mut warmup_ms = 100u64;
    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--limbs" => limbs_arg = args.next().expect("--limbs value"),
            "--shape" => shape = args.next().expect("--shape value"),
            "--pattern" => pattern = args.next().expect("--pattern value"),
            "--mode" => mode = args.next().expect("--mode value"),
            "--static-n" => {
                static_n = Some(args.next().expect("--static-n value").parse().unwrap())
            }
            "--seconds" => seconds = args.next().expect("--seconds value").parse().unwrap(),
            "--warmup-ms" => warmup_ms = args.next().expect("--warmup-ms value").parse().unwrap(),
            _ => panic!("unknown option {arg}"),
        }
    }
    let root_lens: Vec<usize> = limbs_arg
        .split(',')
        .map(|s| s.parse().expect("invalid limb count"))
        .collect();
    assert!(!root_lens.is_empty());
    for root_len in root_lens {
        run_one(
            root_len, &shape, &pattern, &mode, static_n, seconds, warmup_ms,
        );
    }
}
