//! Compares `bigbits-fft` and `bigbits-ntt` entries at chosen limb sizes:
//! - `entry <mul|sqr|mid|cyclic> <limbs> <fft|ntt|both> [rounds]`: one entry at one size,
//!   comparing `bigbits-fft` against `bigbits-ntt` (and verifying agreement when `both`).
//! - `batch <form> <limbs> [rounds]`: one batch (`fft_batch_mul`, `ntt_batch_mul_dyn`,
//!   `batch_mul_terms_dyn`) of inputs of `limbs` limbs. Forms: sqr, mul, triple, csqr,
//!   complex, norm, cross.
//!
//! Build after `cargo build --release` (substitute the rlib's actual hash):
//! rustc --edition=2021 -O -C lto=thin -C panic=abort -C codegen-units=1 \
//!   benches/probes/fft_sizes.rs \
//!   --extern big_bits=target/release/deps/libbig_bits-HASH.rlib \
//!   -L dependency=target/release/deps -o target/fft_sizes
use big_bits::utils::mul::{
    batch_mul_terms_dyn, batch_out_lens, bnm1_size, fft_batch_mul, fft_batch_sound, fft_entry_dyn,
    fft_mid_mul_dyn, fft_sqr_entry_dyn, fft_sqr_mod_bnm1_dyn, ntt_batch_mul_dyn, ntt_entry_dyn,
    ntt_mid_mul_dyn, ntt_sqr_entry_dyn, ntt_sqr_mod_bnm1_dyn, Coef, Form,
};
use big_bits::utils::utils::sub_buf;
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
    let limbs = if op == "cyclic" { bnm1_size(limbs) } else { limbs };
    let (a, b) = match op {
        "mid" => (operand(2 * limbs - 1, &mut seed), operand(limbs, &mut seed)),
        _ => (operand(limbs, &mut seed), operand(limbs, &mut seed)),
    };
    let width = match op {
        "mid" | "cyclic" => limbs,
        _ => 2 * limbs - 1,
    };
    let (mut fft_out, mut ntt_out) = (vec![0; width + 2], vec![0; width + 2]);
    let (mut fft_time, mut ntt_time) = (0.0, 0.0);
    if side != "ntt" {
        fft_time = fastest(rounds, || {
            let out = &mut fft_out;
            match op {
                "mul" => out[width] = fft_entry_dyn(&a, &b, &mut out[..width]),
                "sqr" => out[width] = fft_sqr_entry_dyn(&a, &mut out[..width]),
                "mid" => (out[width], out[width + 1]) = fft_mid_mul_dyn(&a, &b, &mut out[..width]),
                "cyclic" => fft_sqr_mod_bnm1_dyn(&a, &mut out[..width]),
                _ => panic!("op is mul, sqr, mid or cyclic"),
            }
        });
    }
    if side != "fft" {
        ntt_time = fastest(rounds, || {
            let out = &mut ntt_out;
            match op {
                "mul" => out[width] = ntt_entry_dyn(&a, &b, &mut out[..width]),
                "sqr" => out[width] = ntt_sqr_entry_dyn(&a, &mut out[..width]),
                "mid" => (out[width], out[width + 1]) = ntt_mid_mul_dyn(&a, &b, &mut out[..width]),
                "cyclic" => ntt_sqr_mod_bnm1_dyn(&a, &mut out[..width]),
                _ => panic!("op is mul, sqr, mid or cyclic"),
            }
        });
    }
    let wrong = side == "both" && differ(&fft_out, &ntt_out);
    println!(
        "{op} limbs={limbs} fft={:.3}ms ntt={:.3}ms{}",
        fft_time * 1e3,
        ntt_time * 1e3,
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
            z().with::<0, 0>(p(0))
                .with::<1, 1>(p(0))
                .with::<2, 2>(p(0))
                .with::<3, 3>(p(0)),
            z(),
            z(),
        ],
        "cross" => [
            z().with::<0, 0>(p(0))
                .with::<1, 1>(m(0))
                .with::<2, 2>(p(0))
                .with::<3, 3>(m(0)),
            z().with::<0, 1>(p(0))
                .with::<2, 3>(m(0))
                .with::<0, 2>(p(0)),
            z().with::<0, 3>(p(0))
                .with::<1, 2>(m(0))
                .with::<1, 3>(p(0)),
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
    let (fft, fft_out) = time(&mut |i, f, o| {
        fft_batch_mul(i, f, o);
    });
    let (ntt, ntt_out) = time(&mut |i, f, o| {
        ntt_batch_mul_dyn(i, f, o);
    });
    let (terms, terms_out) = time(&mut |i, f, o| {
        batch_mul_terms_dyn(i, f, o);
    });
    let wrong = fft_out != terms_out || ntt_out != terms_out;
    println!(
        "batch form={name} limbs={limbs} sound={} fft={:.3}ms ntt={:.3}ms terms={:.3}ms{}",
        fft_batch_sound(&inputs, &forms),
        fft * 1e3,
        ntt * 1e3,
        terms * 1e3,
        if wrong { " WRONG" } else { "" },
    );
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("entry") => {
            let op = &args[1];
            let limbs: usize = args[2].parse().unwrap();
            let side = args.get(3).map_or("both", String::as_str);
            let rounds: usize = args.get(4).map_or(5, |s| s.parse().unwrap());
            entry(op, limbs, side, rounds);
        }
        Some("batch") => {
            let name = &args[1];
            let limbs: usize = args[2].parse().unwrap();
            let rounds: usize = args.get(3).map_or(5, |s| s.parse().unwrap());
            batch(name, limbs, rounds);
        }
        _ => eprintln!(
            "fft_sizes entry <op> <limbs> <fft|ntt|both> [rounds] | \
             batch <form> <limbs> [rounds]"
        ),
    }
}
