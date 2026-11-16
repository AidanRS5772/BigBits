//! Measures what `find_fft_size` and the 16-bit FFT's dispatch limits rest on (see
//! docs/fft_precision.md):
//! - `sizes [seconds]`: rustfft's ns per point for each size class b 2^a, at sizes near 2^10 to
//!   2^24, for choosing the size policy. Run it on each architecture: rustfft's NEON and AVX paths
//!   charge differently for odd factors.
//! - `entry <mul|sqr|mid|cyclic> <limbs> <fft|ntt|both> [rounds]`: one entry at one size, the raw
//!   FFT against the NTT, with the FFT's rounding and whether its result is right. limbs is the
//!   operands' length (mid: short; cyclic: the modulus m). Run each size in a fresh process: past
//!   a few million limbs a process holds gigabytes of plans, twiddles and pooled scratch, so with
//!   `both` the second side can run under memory pressure the first caused. To compare sizes near
//!   the limit, run `fft` and `ntt` separately and read each one's peak with `/usr/bin/time -l`.
//! - `batch <form> <limbs> [rounds]`: one batch (fft_batch_mul) of inputs of `limbs` limbs: the raw
//!   shared-transform FFT, the checked entry, and the same forms term by term (batch_mul_terms_dyn:
//!   mul_dyn and sqr_dyn, each product once), which is what a caller without the batch would run.
//!   `transforms` is rustfft's time for the batch's transforms alone (one an input, one an output),
//!   so the rest of `fft` is the batch's own passes. Forms: sqr (a^2), mul (a b), triple
//!   (a^2, a b, b^2), csqr ((a + i b)^2), complex ((a + i b)(c + i d)), norm (a^2 + b^2 + c^2 + d^2),
//!   cross (every square and cross product of four inputs, ten terms over three outputs).
//!
//! Build after `cargo build --release` (substitute the rlibs' actual hashes):
//! rustc --edition=2021 -O -C lto=thin -C panic=abort -C codegen-units=1 \
//!   benches/probes/fft_sizes.rs \
//!   --extern big_bits=target/release/deps/libbig_bits-HASH.rlib \
//!   --extern rustfft=target/release/deps/librustfft-HASH.rlib \
//!   -L dependency=target/release/deps -o target/fft_sizes
use big_bits::utils::mul::{
    batch_mul_terms_dyn, batch_out_lens, fft_batch_mul, fft_batch_mul_raw, fft_batch_shape,
    fft_batch_sound, find_fft_size, fft_entry_raw, fft_mid_mul_raw, fft_sqr_entry_raw,
    fft_sqr_mod_bnm1_raw,
    ntt_entry_dyn, ntt_mid_mul_dyn, ntt_sqr_entry_dyn, Coef, FftRounding, Form,
};
use big_bits::utils::utils::{fold_mod_bnm1, sub_buf};
use rustfft::{num_complex::Complex, FftPlanner};
use std::time::Instant;

fn lcg(seed: &mut u64) -> u64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    *seed ^ (*seed >> 29)
}

fn operand(len: usize, seed: &mut u64) -> Vec<u64> {
    let mut v: Vec<u64> = (0..len).map(|_| lcg(seed)).collect();
    v[len - 1] |= 1 << 63;
    v
}

fn fastest(rounds: usize, mut f: impl FnMut()) -> f64 {
    let mut best = f64::MAX;
    for _ in 0..rounds {
        let t = Instant::now();
        f();
        best = best.min(t.elapsed().as_secs_f64());
    }
    best
}

fn point_cost(planner: &mut FftPlanner<f64>, n: usize, seconds: f64) -> f64 {
    let fft = planner.plan_fft_forward(n);
    let source: Vec<_> = (0..n)
        .map(|i| {
            Complex::new(
                ((i * 2654435761) % 65536) as f64 - 32768.0,
                ((i * 40503) % 65536) as f64 - 32768.0,
            )
        })
        .collect();
    let mut x = source.clone();
    let mut scratch = vec![Complex::new(0.0, 0.0); fft.get_inplace_scratch_len()];
    let start = Instant::now();
    let (mut best, mut rounds) = (f64::MAX, 0);
    while rounds < 3 || start.elapsed().as_secs_f64() < seconds {
        x.copy_from_slice(&source);
        let t = Instant::now();
        fft.process_with_scratch(&mut x, &mut scratch);
        best = best.min(t.elapsed().as_secs_f64());
        rounds += 1;
    }
    std::hint::black_box(&x);
    best * 1e9 / n as f64
}

fn sizes(seconds: f64) {
    const ODD: [usize; 14] = [1, 3, 5, 7, 9, 15, 21, 25, 27, 35, 45, 63, 125, 243];
    let mut planner = FftPlanner::new();
    print!("{:>6}", "odd");
    for e in (10..=24).step_by(2) {
        print!(" {:>7}", format!("~2^{e}"));
    }
    println!();
    for odd in ODD {
        print!("{odd:>6}");
        for e in (10..=24).step_by(2) {
            let mut n = odd * 4;
            while n < 1 << e {
                n *= 2;
            }
            print!(" {:>7.2}", point_cost(&mut planner, n, seconds));
        }
        println!();
    }
}

// Whether two values, as integers of the same length, differ by more than their two low limbs.
fn differ(a: &[u64], b: &[u64]) -> bool {
    let sub = |x: &[u64], y: &[u64]| {
        let mut d = x.to_vec();
        sub_buf(&mut d, y);
        d.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1)
    };
    sub(a, b).min(sub(b, a)) > 2
}

fn entry(op: &str, limbs: usize, side: &str, rounds: usize) {
    let mut seed = 1;
    let (a, b) = match op {
        "mid" => (operand(2 * limbs - 1, &mut seed), operand(limbs, &mut seed)),
        _ => (operand(limbs, &mut seed), operand(limbs, &mut seed)),
    };
    let width = match op {
        "mid" | "cyclic" => limbs,
        _ => 2 * limbs - 1,
    };
    let (mut fft_out, mut ntt_out) = (vec![0; width + 2], vec![0; width + 2]);
    let mut rounding = FftRounding::default();
    let (mut fft_time, mut ntt_time) = (0.0, 0.0);
    if side != "ntt" {
        fft_time = fastest(rounds, || {
            let out = &mut fft_out;
            rounding = match op {
                "mul" => {
                    let (top, r) = fft_entry_raw(&a, &b, &mut out[..width]);
                    out[width] = top;
                    r
                }
                "sqr" => {
                    let (top, r) = fft_sqr_entry_raw(&a, &mut out[..width]);
                    out[width] = top;
                    r
                }
                "mid" => {
                    let (of, r) = fft_mid_mul_raw(&a, &b, &mut out[..width]);
                    (out[width], out[width + 1]) = of;
                    r
                }
                "cyclic" => fft_sqr_mod_bnm1_raw(&a, &mut out[..width]),
                _ => panic!("op is mul, sqr, mid or cyclic"),
            };
        });
    }
    if side != "fft" {
        ntt_time = fastest(rounds, || {
            let out = &mut ntt_out;
            match op {
                "mul" => out[width] = ntt_entry_dyn(&a, &b, &mut out[..width]),
                "sqr" => out[width] = ntt_sqr_entry_dyn(&a, &mut out[..width]),
                "mid" => (out[width], out[width + 1]) = ntt_mid_mul_dyn(&a, &b, &mut out[..width]),
                "cyclic" => {
                    let mut full = vec![0; 2 * limbs];
                    full[2 * limbs - 1] = ntt_sqr_entry_dyn(&a, &mut full[..2 * limbs - 1]);
                    fold_mod_bnm1(&full, &mut out[..width]);
                }
                _ => panic!("op is mul, sqr, mid or cyclic"),
            }
        });
    }
    let n = if op == "cyclic" { 4 * limbs } else { find_fft_size(8 * limbs) };
    let wrong = side == "both" && differ(&fft_out, &ntt_out);
    println!(
        "{op} limbs={limbs} n={n} fft={:.1}ms ntt={:.1}ms err={:.4}{}",
        fft_time * 1e3,
        ntt_time * 1e3,
        rounding.err,
        if wrong { " WRONG" } else { "" }
    );
}

fn batch_forms(name: &str) -> [Form<4>; 3] {
    let p = |sh: u64| Coef { sh, neg: false };
    let m = |sh: u64| Coef { sh, neg: true };
    let z = Form::<4>::zero;
    match name {
        "sqr" => [z().with::<0, 0>(p(0)), z(), z()],
        "mul" => [z().with::<0, 1>(p(0)), z(), z()],
        "triple" => [
            z().with::<0, 0>(p(0)),
            z().with::<0, 1>(p(0)),
            z().with::<1, 1>(p(0)),
        ],
        "csqr" => [
            z().with::<0, 0>(p(0)).with::<1, 1>(m(0)),
            z().with::<0, 1>(p(1)),
            z(),
        ],
        "complex" => [
            z().with::<0, 2>(p(0)).with::<1, 3>(m(0)),
            z().with::<0, 3>(p(0)).with::<1, 2>(p(0)),
            z(),
        ],
        "norm" => [
            z().with::<0, 0>(p(0)).with::<1, 1>(p(0)).with::<2, 2>(p(0)).with::<3, 3>(p(0)),
            z(),
            z(),
        ],
        "cross" => [
            z().with::<0, 0>(p(0)).with::<1, 1>(m(0)).with::<2, 2>(p(0)).with::<3, 3>(m(0)),
            z().with::<0, 1>(p(0)).with::<2, 3>(m(0)).with::<0, 2>(p(0)),
            z().with::<0, 3>(p(0)).with::<1, 2>(m(0)).with::<1, 3>(p(0)),
        ],
        _ => panic!("form is sqr, mul, triple, csqr, complex, norm or cross"),
    }
}

fn batch(name: &str, limbs: usize, rounds: usize) {
    let mut seed = 1;
    let ins: [Vec<u64>; 4] = std::array::from_fn(|_| operand(limbs, &mut seed));
    let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
    let forms = batch_forms(name);
    let lens = batch_out_lens(&inputs, &forms);
    let time = |entry: &mut dyn FnMut([&[u64]; 4], &[Form<4>; 3], [&mut [u64]; 3])| {
        let mut bufs: [Vec<u64>; 3] = std::array::from_fn(|k| vec![0; lens[k]]);
        let seconds = fastest(rounds, || {
            let mut left = bufs.iter_mut();
            entry(inputs, &forms, std::array::from_fn(|_| left.next().unwrap().as_mut_slice()));
        });
        (seconds, bufs)
    };
    let mut rounding = [FftRounding::default(); 3];
    let (fft, fft_out) = time(&mut |i, f, o| rounding = fft_batch_mul_raw(i, f, o).1);
    let (checked, checked_out) = time(&mut |i, f, o| {
        fft_batch_mul(i, f, o);
    });
    let (terms, terms_out) = time(&mut |i, f, o| {
        batch_mul_terms_dyn(i, f, o);
    });
    // The transforms the batch runs: one for each input a term reads, one for each form with a term.
    let n = find_fft_size(fft_batch_shape(&inputs, &forms).digits as usize);
    let mut read = [false; 4];
    let mut count = 0;
    for form in &forms {
        count += form.terms().next().is_some() as usize;
        form.terms().for_each(|(a, b, _)| (read[a], read[b]) = (true, true));
    }
    count += read.iter().filter(|&&r| r).count();
    let mut planner = FftPlanner::new();
    let transforms = count as f64 * point_cost(&mut planner, n / 2, 0.05) * (n / 2) as f64 * 1e-9;
    let err = rounding.iter().fold(0f64, |m, r| m.max(r.err));
    println!(
        "batch form={name} limbs={limbs} n={n} sound={} fft={:.5}ms checked={:.5}ms terms={:.5}ms \
         fft/terms={:.3} transforms={count}x={:.5}ms ({:.0}% of fft) err={err:.4}{}",
        fft_batch_sound(&inputs, &forms),
        fft * 1e3,
        checked * 1e3,
        terms * 1e3,
        fft / terms,
        transforms * 1e3,
        100.0 * transforms / fft,
        if fft_out != terms_out || checked_out != terms_out { " WRONG" } else { "" }
    );
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(String::as_str) {
        Some("sizes") => sizes(args.get(2).map_or(0.04, |s| s.parse().unwrap())),
        Some("batch") => batch(
            &args[2],
            args[3].parse().unwrap(),
            args.get(4).map_or(5, |s| s.parse().unwrap()),
        ),
        Some("entry") => entry(
            &args[2],
            args[3].parse().unwrap(),
            &args[4],
            args.get(5).map_or(3, |s| s.parse().unwrap()),
        ),
        _ => panic!(
            "fft_sizes sizes [seconds] | entry <op> <limbs> <fft|ntt|both> [rounds] | \
             batch <form> <limbs> [rounds]"
        ),
    }
}
