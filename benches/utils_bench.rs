#![allow(dead_code)]

use big_bits::tuning::resolved::sqrt::DYN_ONLY as DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF;
use big_bits::utils::sqrt::{
    binom_sqrt, sqrt_approx_dyn, sqrt_approx_static, sqrt_dyn, sqrt_only_dyn, sqrt_only_static,
    sqrt_static, zimmerman_sqrt_dyn, zimmerman_sqrt_static,
};
use big_bits::{utils::div::*, *};
use criterion::{
    black_box, criterion_group, criterion_main, measurement::WallTime, BatchSize, BenchmarkGroup,
    BenchmarkId, Criterion, Throughput,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn random_limbs(n: usize) -> Vec<u64> {
    let mut rng = rand::thread_rng();
    (0..n).map(|_| rng.gen()).collect()
}

fn random_normalized_limbs(n: usize) -> Vec<u64> {
    let mut limbs = random_limbs(n);
    if let Some(last) = limbs.last_mut() {
        *last |= 1 << 63;
    }
    limbs
}

fn random_unnormalized_limbs(n: usize) -> Vec<u64> {
    let mut limbs = random_limbs(n);
    if let Some(last) = limbs.last_mut() {
        *last = (*last & ((1 << 48) - 1)) | (1 << 47);
    }
    limbs
}

fn random_sh() -> u8 {
    let mut rng = rand::thread_rng();
    rng.gen_range(1..64)
}

fn random_div() -> u64 {
    let mut rng = rand::thread_rng();
    rng.gen::<u64>() | 1
}

const ARCH: &'static str = std::env::consts::ARCH;

fn bz_div_dyn(n: &[u64], d: &[u64], q: &mut [u64]) {
    if let Some(request) = division_preflight(n, d, q) {
        div_prepared_dyn(n, d, q, request, DivAlg::BZ);
    }
}

fn nr_div_dyn(n: &[u64], d: &[u64], q: &mut [u64]) {
    if let Some(request) = division_preflight(n, d, q) {
        div_prepared_dyn(n, d, q, request, DivAlg::NR);
    }
}

fn nr_div_rem_dyn(n: &mut [u64], d: &[u64], q: &mut [u64]) {
    if let Some(request) = division_preflight(n, d, q) {
        div_rem_prepared_dyn(n, d, q, request, DivAlg::NR);
    }
}

fn nr_rcp_dyn(d: &[u64], rcp: &mut [u64]) {
    if reciprocal_preflight(d, rcp) {
        rcp_prepared_dyn(d, rcp, RcpAlg::NR);
    }
}

fn knuth_rcp_dyn(d: &[u64], rcp: &mut [u64]) {
    if reciprocal_preflight(d, rcp) {
        rcp_prepared_dyn(d, rcp, RcpAlg::Knuth);
    }
}

fn set_up_group(group: &mut BenchmarkGroup<'_, WallTime>) {
    group.sample_size(250); // default is 100
    group.sampling_mode(criterion::SamplingMode::Flat);
    group.warm_up_time(std::time::Duration::from_secs(5)); // default is 3s
    group.measurement_time(std::time::Duration::from_secs(15));
}

fn set_up_ratio_group(group: &mut BenchmarkGroup<'_, WallTime>) {
    group.sample_size(100);
    group.sampling_mode(criterion::SamplingMode::Flat);
    group.warm_up_time(std::time::Duration::from_secs(1));
    group.measurement_time(std::time::Duration::from_secs(3));
}

macro_rules! bench_static_sizes {
    ($group:expr, $fn:ident, $(($n:literal, $N:literal)),*) => {
        $(
            $group.throughput(Throughput::Elements($n as u64));
            $group.bench_with_input(BenchmarkId::from_parameter($n), &$n, |bench, &_| {
                let a = random_limbs($n);
                let b = random_limbs($n);
                let mut out = vec![0u64; 2 * $n - 1];
                bench.iter(|| {
                    $fn::<$N>(
                        black_box(&a),
                        black_box(&b),
                        black_box(&mut out),
                    )
                });
            });
        )*
    };
}

macro_rules! bench_static_sqr_sizes {
    ($group:expr, $fn:ident, $(($n:literal, $N:literal)),*) => {
        $(
            $group.throughput(Throughput::Elements($n as u64));
            $group.bench_with_input(BenchmarkId::from_parameter($n), &$n, |bench, &_| {
                let a = random_limbs($n);
                let mut out = vec![0u64; 2 * $n - 1];
                bench.iter(|| {
                    $fn::<$N>(
                        black_box(&a),
                        black_box(&mut out),
                    )
                });
            });
        )*
    };
}

fn bench_add(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("add_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let short = random_limbs(n);
            let long = random_limbs(n + 1);
            bench.iter_batched_ref(
                || long.clone(),
                |long| add_buf(black_box(long.as_mut_slice()), black_box(&short)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_sub(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("sub_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let short = random_limbs(n);
            let long = random_limbs(n + 1);
            bench.iter_batched_ref(
                || long.clone(),
                |long| sub_buf(black_box(long.as_mut_slice()), black_box(&short)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_shl(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("shl_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let src = random_limbs(n);
            let sh = random_sh();
            bench.iter_batched_ref(
                || src.clone(),
                |buf| shl_buf(black_box(buf.as_mut_slice()), black_box(sh)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_shr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("shr_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let src = random_limbs(n);
            let sh = random_sh();
            bench.iter_batched_ref(
                || src.clone(),
                |buf| shr_buf(black_box(buf.as_mut_slice()), black_box(sh)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_school_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("school_mul_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| {
                mul_buf(black_box(&a), black_box(&b), black_box(&mut out));
            });
        });
    }
    group.finish();
}

fn bench_karatsuba_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("karatsuba_mul_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| karatsuba_entry_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_fft_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("fft_mul_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![1 << 10, 1 << 12, 1 << 14, 1 << 16, 1 << 18, 1 << 20];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| fft_entry(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_ntt_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("ntt_mul_buf/{ARCH}"));
    set_up_group(&mut group);
    let mut sizes: Vec<usize> = vec![1 << 5, 1 << 6, 1 << 7, 1 << 8, 1 << 9, 1 << 10];
    sizes.iter_mut().for_each(|x| *x *= 27 * 25);
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| ntt_entry_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_gen_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("gen_mul_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![1 << 3, 1 << 6, 1 << 9, 1 << 12, 1 << 15, 1 << 18];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| mul_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_static_karatsuba_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("static_karatsuba_mul_buf/{ARCH}"));
    set_up_group(&mut group);
    bench_static_sizes!(
        group,
        karatsuba_entry_static,
        (4, 16),
        (16, 64),
        (64, 256),
        (256, 1024),
        (1024, 4096),
        (4096, 16384)
    );
    group.finish();
}

fn bench_static_ntt_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("static_ntt_mul_buf/{ARCH}"));
    set_up_group(&mut group);
    bench_static_sizes!(
        group,
        ntt_entry_static,
        (4, 16),
        (16, 64),
        (64, 256),
        (256, 1024),
        (1024, 4096),
        (4096, 16384)
    );
    group.finish();
}

fn bench_school_sqr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("school_sqr_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![8, 12, 16, 24, 32];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| sqr_buf(black_box(&a), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_fft_sqr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("fft_sqr_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| fft_sqr_entry(black_box(&a), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_gen_sqr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("gen_sqr_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let mut out = vec![0; 2 * n - 1];
            bench.iter(|| sqr_dyn(black_box(&a), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_static_karatsuba_sqr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("static_karatsuba_sqr_buf/{ARCH}"));
    set_up_group(&mut group);
    bench_static_sqr_sizes!(
        group,
        karatsuba_sqr_entry_static,
        (8, 32),
        (12, 48),
        (16, 64),
        (24, 96),
        (32, 128)
    );
    group.finish();
}

fn bench_static_ntt_sqr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("static_ntt_sqr_buf/{ARCH}"));
    set_up_group(&mut group);
    bench_static_sqr_sizes!(group, ntt_sqr_entry_static, (4, 16), (16, 64), (64, 256));
    group.finish();
}

fn bench_hi_school_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("hi_school_mul/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![112, 116, 120, 124, 128];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0; n];
            bench.iter(|| hi_mul_buf(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_hi_gen_mul(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("hi_gen_mul/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![112, 116, 120, 124, 128];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0; n];
            bench.iter(|| hi_mul_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_hi_school_sqr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("hi_school_sqr/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![64, 80, 96, 112, 128];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let mut out = vec![0; n];
            bench.iter(|| hi_sqr_buf(black_box(&a), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_hi_gen_sqr(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("hi_gen_sqr/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![64, 80, 96, 112, 128];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let a = random_limbs(n);
            let mut out = vec![0; n];
            bench.iter(|| hi_sqr_dyn(black_box(&a), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_mid_school(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("mid_school_mul/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![64, 80, 96, 112, 128];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let short = random_limbs(n);
            let long = random_limbs(2 * n - 1);
            let mut out = vec![0; n];
            bench.iter(|| mid_mul_buf(black_box(&long), black_box(&short), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_mid_fft(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("mid_fft_mul/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![64, 80, 96, 112, 128];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let short = random_limbs(n);
            let long = random_limbs(2 * n - 1);
            let mut out = vec![0; n];
            bench.iter(|| fft_mid_mul(black_box(&long), black_box(&short), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_mul_band_ratios(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("mul_band_ratio/{ARCH}"));
    set_up_ratio_group(&mut group);
    let sizes = [
        8, 16, 32, 64, 89, 90, 114, 115, 128, 256, 1024, 4096, 16_384, 21_846, 21_847, 32_768,
        32_769,
    ];

    for n in sizes {
        let a = random_limbs(n);
        let b = random_limbs(n);
        let long = random_limbs(2 * n - 1);
        let short = random_limbs(n);
        let mut full_out = vec![0; 2 * n - 1];
        let mut full_wide_out = vec![0; 3 * n - 2];
        let mut hi_out = vec![0; n];
        let mut mid_out = vec![0; n];

        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("full", n), &n, |bench, _| {
            bench.iter(|| mul_dyn(black_box(&a), black_box(&b), black_box(&mut full_out)));
        });
        group.bench_with_input(BenchmarkId::new("full_wide", n), &n, |bench, _| {
            bench.iter(|| {
                mul_dyn(
                    black_box(&long),
                    black_box(&short),
                    black_box(&mut full_wide_out),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("hi", n), &n, |bench, _| {
            bench.iter(|| hi_mul_dyn(black_box(&a), black_box(&b), black_box(&mut hi_out)));
        });
        group.bench_with_input(BenchmarkId::new("middle", n), &n, |bench, _| {
            bench
                .iter(|| mid_mul_dyn(black_box(&long), black_box(&short), black_box(&mut mid_out)));
        });
    }
    group.finish();
}

fn bench_div_prim(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("div_prim/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let src = random_limbs(n);
            let div = random_div();
            bench.iter_batched_ref(
                || src.clone(),
                |buf| div_prim(black_box(buf.as_mut_slice()), black_box(div)),
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_knuth_div(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("knuth_div_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::from_parameter(n), &n, |bench, &n| {
            let short = random_normalized_limbs(n);
            let long = random_limbs(2 * n);
            bench.iter_batched_ref(
                || (long.clone(), 0u64, vec![0; n + 1]),
                |data| {
                    let (long, of, out) = data;
                    div_buf_of(
                        black_box(long.as_mut_slice()),
                        black_box(of),
                        black_box(short.as_slice()),
                        black_box(out.as_mut_slice()),
                    )
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
}

fn bench_bz_div(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("bz_div_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![4, 16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        for (normalization, short) in [
            ("normalized", random_normalized_limbs(n)),
            ("unnormalized", random_unnormalized_limbs(n)),
        ] {
            let long = random_limbs(2 * n);
            group.bench_with_input(BenchmarkId::new(normalization, n), &n, |bench, &_| {
                bench.iter_batched_ref(
                    || vec![0; n + 1],
                    |out| {
                        bz_div_dyn(
                            black_box(long.as_slice()),
                            black_box(short.as_slice()),
                            black_box(out.as_mut_slice()),
                        )
                    },
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

fn bench_nr_div(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("nr_div_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        for (normalization, short) in [
            ("normalized", random_normalized_limbs(n)),
            ("unnormalized", random_unnormalized_limbs(n)),
        ] {
            let long = random_limbs(2 * n);
            group.bench_with_input(BenchmarkId::new(normalization, n), &n, |bench, &_| {
                bench.iter_batched_ref(
                    || vec![0; n + 1],
                    |out| {
                        nr_div_dyn(
                            black_box(long.as_slice()),
                            black_box(short.as_slice()),
                            black_box(out.as_mut_slice()),
                        )
                    },
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

fn bench_nr_div_rem(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("nr_div_rem_buf/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        for (normalization, short) in [
            ("normalized", random_normalized_limbs(n)),
            ("unnormalized", random_unnormalized_limbs(n)),
        ] {
            let long = random_limbs(2 * n);
            group.bench_with_input(BenchmarkId::new(normalization, n), &n, |bench, &_| {
                bench.iter_batched_ref(
                    || (long.clone(), vec![0; n + 1]),
                    |data| {
                        let (num, out) = data;
                        nr_div_rem_dyn(
                            black_box(num.as_mut_slice()),
                            black_box(short.as_slice()),
                            black_box(out.as_mut_slice()),
                        )
                    },
                    BatchSize::LargeInput,
                );
            });
        }
    }
    group.finish();
}

fn bench_rcp_setup(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("rcp_setup/{ARCH}"));
    set_up_group(&mut group);
    let sizes: Vec<usize> = vec![16, 64, 256, 1024, 4096];
    for &n in &sizes {
        group.throughput(Throughput::Elements(n as u64));
        for (algorithm, reciprocal) in [
            ("knuth", knuth_rcp_dyn as fn(&[u64], &mut [u64])),
            ("nr", nr_rcp_dyn as fn(&[u64], &mut [u64])),
        ] {
            for (normalization, input) in [
                ("normalized", random_normalized_limbs(n)),
                ("unnormalized", random_unnormalized_limbs(n)),
            ] {
                group.bench_with_input(
                    BenchmarkId::new(format!("{algorithm}_{normalization}"), n),
                    &n,
                    |bench, &_| {
                        bench.iter_batched_ref(
                            || vec![0; n + 1],
                            |out| {
                                reciprocal(
                                    black_box(input.as_slice()),
                                    black_box(out.as_mut_slice()),
                                )
                            },
                            BatchSize::LargeInput,
                        );
                    },
                );
            }
        }
    }
    group.finish();
}

fn register_sqrt_size<const N: usize>(group: &mut BenchmarkGroup<'_, WallTime>, root_len: usize) {
    let x_len = 2 * root_len;
    assert_eq!(N, x_len);
    let input = random_normalized_limbs(x_len);
    group.throughput(Throughput::Elements(x_len as u64));

    group.bench_with_input(
        BenchmarkId::new("binom", root_len),
        &root_len,
        |bench, _| {
            bench.iter_batched_ref(
                || (input.clone(), vec![0; root_len]),
                |data| {
                    let (x, root) = data;
                    binom_sqrt(black_box(x.as_mut_slice()), black_box(root.as_mut_slice()))
                },
                BatchSize::LargeInput,
            );
        },
    );

    group.bench_with_input(
        BenchmarkId::new("zimmermann_dyn", root_len),
        &root_len,
        |bench, _| {
            bench.iter_batched_ref(
                || (input.clone(), vec![0; root_len]),
                |data| {
                    let (x, root) = data;
                    zimmerman_sqrt_dyn(black_box(x.as_mut_slice()), black_box(root.as_mut_slice()))
                },
                BatchSize::LargeInput,
            );
        },
    );

    group.bench_with_input(
        BenchmarkId::new(format!("zimmermann_static_n{N}"), root_len),
        &root_len,
        |bench, _| {
            bench.iter_batched_ref(
                || (input.clone(), vec![0; root_len]),
                |data| {
                    let (x, root) = data;
                    zimmerman_sqrt_static::<N>(
                        black_box(x.as_mut_slice()),
                        black_box(root.as_mut_slice()),
                    )
                },
                BatchSize::LargeInput,
            );
        },
    );
}

fn bench_zimmermann_sqrt(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("zimmermann_sqrt/{ARCH}"));
    set_up_group(&mut group);

    register_sqrt_size::<32>(&mut group, 16);
    register_sqrt_size::<64>(&mut group, 32);
    register_sqrt_size::<128>(&mut group, 64);
    register_sqrt_size::<256>(&mut group, 128);
    register_sqrt_size::<512>(&mut group, 256);
    register_sqrt_size::<1024>(&mut group, 512);
    group.finish();
}

fn register_sqrt_only_size<const N: usize>(
    group: &mut BenchmarkGroup<'_, WallTime>,
    root_len: usize,
) {
    assert_eq!(N, 2 * root_len);
    let entries: [(&str, fn(&mut [u64], &mut [u64])); 6] = [
        ("rem_dyn", sqrt_dyn),
        ("only_dyn", sqrt_only_dyn),
        ("approx_dyn", sqrt_approx_dyn),
        ("rem_static", sqrt_static::<N>),
        ("only_static", sqrt_only_static::<N>),
        ("approx_static", sqrt_approx_static::<N>),
    ];
    for (shape, x_len) in [("full", 2 * root_len), ("padded", root_len + 1)] {
        let mut rng = StdRng::seed_from_u64(0x5351_5254 ^ x_len as u64);
        let inputs: Vec<Vec<u64>> = (0..8)
            .map(|_| {
                let mut x: Vec<u64> = (0..x_len).map(|_| rng.gen()).collect();
                x[x_len - 1] |= 1 << 63;
                x
            })
            .collect();
        group.throughput(Throughput::Elements(x_len as u64));
        for (name, entry) in entries {
            group.bench_with_input(
                BenchmarkId::new(format!("{name}/{shape}"), root_len),
                &root_len,
                |bench, &root_len| {
                    let mut case = 0;
                    bench.iter_batched_ref(
                        || {
                            let x = inputs[case].clone();
                            case = (case + 1) % inputs.len();
                            (x, vec![0; root_len])
                        },
                        |(x, root)| {
                            entry(black_box(x.as_mut_slice()), black_box(root.as_mut_slice()))
                        },
                        BatchSize::LargeInput,
                    );
                },
            );
        }
    }
}

fn bench_sqrt_only(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("sqrt_only/{ARCH}"));
    set_up_group(&mut group);
    register_sqrt_only_size::<{ 2 * (DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF - 1) }>(
        &mut group,
        DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF - 1,
    );
    register_sqrt_only_size::<{ 2 * DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF }>(
        &mut group,
        DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF,
    );
    register_sqrt_only_size::<{ 2 * (DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF + 1) }>(
        &mut group,
        DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF + 1,
    );
    register_sqrt_only_size::<64>(&mut group, 32);
    register_sqrt_only_size::<256>(&mut group, 128);
    register_sqrt_only_size::<1024>(&mut group, 512);
    group.finish();
}

fn set_up_micro_group(group: &mut BenchmarkGroup<'_, WallTime>) {
    group.sample_size(100);
    group.warm_up_time(std::time::Duration::from_secs(1));
    group.measurement_time(std::time::Duration::from_secs(2));
}

fn bench_mod_dyn_scratch(c: &mut Criterion) {
    use big_bits::utils::{init_zero, DynScratch};

    let mut group = c.benchmark_group(format!("mod_dyn_scratch/{ARCH}"));
    set_up_micro_group(&mut group);
    for n in [16usize, 64, 256, 1024, 4096] {
        group.throughput(Throughput::Elements(n as u64));
        // Warm pool acquire + get_init + drop (zero memset steady state).
        group.bench_with_input(BenchmarkId::new("pool_get_init", n), &n, |bench, &n| {
            {
                let mut warm = DynScratch::acquire_for(n);
                let _ = warm.get_init(n);
            }
            bench.iter(|| {
                let mut s = DynScratch::acquire_for(black_box(n));
                let buf = s.get_init(black_box(n));
                buf[0] = black_box(1);
                black_box(buf.as_ptr());
            });
        });
        // Baseline comparison: warm pool acquire + init_zero(get_uninit) + drop.
        group.bench_with_input(
            BenchmarkId::new("pool_uninit_init_zero", n),
            &n,
            |bench, &n| {
                {
                    let mut warm = DynScratch::acquire_for(n);
                    let _ = init_zero(warm.get_uninit(n));
                }
                bench.iter(|| {
                    let mut s = DynScratch::acquire_for(black_box(n));
                    let buf = init_zero(s.get_uninit(black_box(n)));
                    buf[0] = black_box(1);
                    black_box(buf.as_ptr());
                });
            },
        );
        // Repeated get_init on a single held guard (warm high-water hit).
        group.bench_with_input(BenchmarkId::new("reuse_get_init", n), &n, |bench, &n| {
            let mut s = DynScratch::acquire_for(n);
            let _ = s.get_init(n);
            bench.iter(|| {
                let buf = s.get_init(black_box(n));
                buf[0] = black_box(1);
                black_box(buf.as_ptr());
            });
        });
    }
    group.finish();
}

fn bench_mod_net_plog2_octave(c: &mut Criterion) {
    use big_bits::utils::net::{octave, plog2};

    let mut group = c.benchmark_group(format!("mod_net_plog2_octave/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0x706C_6F67);
    let inputs: [u64; 64] = core::array::from_fn(|i| match i % 4 {
        0 => rng.gen_range(1u64..1024),
        1 => rng.gen_range(1u64..(1u64 << 24)),
        2 => rng.gen(),
        _ => 1u64 << (i % 64),
    });
    group.throughput(Throughput::Elements(inputs.len() as u64));

    group.bench_function("plog2", |bench| {
        bench.iter(|| {
            let mut acc = 0.0f32;
            for &x in black_box(&inputs) {
                acc += plog2(x);
            }
            black_box(acc)
        });
    });
    group.bench_function("octave", |bench| {
        bench.iter(|| {
            let mut acc = 0.0f32;
            for &x in black_box(&inputs) {
                acc += octave(x);
            }
            black_box(acc)
        });
    });
    group.bench_function("plog2_plus_octave_separate", |bench| {
        bench.iter(|| {
            let mut acc = 0.0f32;
            for &x in black_box(&inputs) {
                acc += plog2(x) + octave(x);
            }
            black_box(acc)
        });
    });
    group.finish();
}

fn bench_mod_net_logits(c: &mut Criterion) {
    use big_bits::tuning::{dims, resolved};
    use big_bits::utils::net::{logits, octave, plog2};

    let mut group = c.benchmark_group(format!("mod_net_logits/{ARCH}"));
    set_up_micro_group(&mut group);

    macro_rules! bench_shape {
        ($label:literal, $i:expr, $h:expr, $o:expr, $weights:expr, $seed:literal) => {{
            let mut rng = StdRng::seed_from_u64($seed);
            let xs: [[f32; $i]; 16] = core::array::from_fn(|s| {
                core::array::from_fn(|j| match (s + j) % 4 {
                    0 => plog2(rng.gen_range(1u64..(1u64 << 20))),
                    1 => octave(rng.gen_range(1u64..(1u64 << 20))),
                    2 => rng.gen_range(0.0f32..1.0f32),
                    _ => {
                        if rng.gen::<bool>() {
                            1.0
                        } else {
                            0.0
                        }
                    }
                })
            });
            let w: &[f32] = $weights;
            let mut idx = 0usize;
            group.bench_function($label, |bench| {
                bench.iter(|| {
                    let x = &xs[idx & 15];
                    idx = idx.wrapping_add(1);
                    black_box(logits::<{ $i }, { $h }, { $o }>(black_box(w), black_box(x)))
                });
            });
        }};
    }

    bench_shape!(
        "mul_pick_15_32_8",
        dims::mul_pick::NET_IN,
        dims::mul_pick::NET_HIDDEN,
        dims::mul_pick::NET_OUT,
        resolved::mul_pick::NET,
        1
    );
    bench_shape!(
        "mul_static_pick_8_32_8",
        dims::mul_static_pick::NET_IN,
        dims::mul_static_pick::NET_HIDDEN,
        dims::mul_static_pick::NET_OUT,
        resolved::mul_static_pick::NET,
        2
    );
    bench_shape!(
        "mid_pick_8_24_4",
        dims::mid_pick::NET_IN,
        dims::mid_pick::NET_HIDDEN,
        dims::mid_pick::NET_OUT,
        resolved::mid_pick::NET,
        3
    );
    bench_shape!(
        "mid_static_pick_4_24_4",
        dims::mid_static_pick::NET_IN,
        dims::mid_static_pick::NET_HIDDEN,
        dims::mid_static_pick::NET_OUT,
        resolved::mid_static_pick::NET,
        4
    );
    bench_shape!(
        "bnm1_pick_7_24_4",
        dims::bnm1_pick::NET_IN,
        dims::bnm1_pick::NET_HIDDEN,
        dims::bnm1_pick::NET_OUT,
        resolved::bnm1_pick::NET,
        5
    );
    bench_shape!(
        "series_pick_26_32_4",
        dims::series::PICK_NET_IN,
        dims::series::PICK_NET_HIDDEN,
        dims::series::PICK_NET_OUT,
        resolved::series::PICK_NET,
        6
    );
    bench_shape!(
        "batch_pick_23_32_4",
        dims::batch_pick::NET_IN,
        dims::batch_pick::NET_HIDDEN,
        dims::batch_pick::NET_OUT,
        resolved::batch_pick::NET,
        7
    );
    bench_shape!(
        "batch_static_pick_14_32_4",
        dims::batch_static_pick::NET_IN,
        dims::batch_static_pick::NET_HIDDEN,
        dims::batch_static_pick::NET_OUT,
        resolved::batch_static_pick::NET,
        8
    );
    bench_shape!(
        "bz_top_pick_6_24_4",
        dims::bz_top_pick::NET_IN,
        dims::bz_top_pick::NET_HIDDEN,
        dims::bz_top_pick::NET_OUT,
        resolved::bz_top_pick::NET,
        9
    );
    bench_shape!(
        "div_pick_13_32_4",
        dims::div_pick::NET_IN,
        dims::div_pick::NET_HIDDEN,
        dims::div_pick::NET_OUT,
        resolved::div_pick::NET,
        10
    );
    bench_shape!(
        "rect_len_23_32_20",
        dims::rect_len::NET_IN,
        dims::rect_len::NET_HIDDEN,
        dims::rect_len::NET_OUT,
        resolved::rect_len::NET,
        11
    );
    bench_shape!(
        "ln_pick_10_24_4",
        dims::ln_pick::NET_IN,
        dims::ln_pick::NET_HIDDEN,
        dims::ln_pick::NET_OUT,
        resolved::ln_pick::NET,
        12
    );

    group.finish();
}

fn bench_mod_in_section(c: &mut Criterion) {
    use big_bits::utils::in_section;

    let mut group = c.benchmark_group(format!("mod_in_section/{ARCH}"));
    set_up_micro_group(&mut group);
    group.bench_function("caller_thread", |bench| {
        bench.iter(|| black_box(in_section()));
    });
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    group.bench_function("rayon_worker", |bench| {
        pool.install(|| {
            bench.iter(|| black_box(in_section()));
        });
    });
    group.finish();
}

fn bench_mod_ntt_fft_knobs(c: &mut Criterion) {
    use big_bits::utils::{fft_calm_points, fft_tuning, ntt_calm, ntt_tuning, ntt_tuning_static};

    let mut group = c.benchmark_group(format!("mod_ntt_knobs/{ARCH}"));
    set_up_micro_group(&mut group);
    group.bench_function("ntt_calm", |bench| {
        bench.iter(|| black_box(ntt_calm()));
    });
    group.bench_function("ntt_tuning_calm", |bench| {
        bench.iter(|| black_box(ntt_tuning(black_box(64))));
    });
    group.bench_function("ntt_tuning_static", |bench| {
        bench.iter(|| black_box(ntt_tuning_static()));
    });
    group.bench_function("fft_calm_points", |bench| {
        bench.iter(|| black_box(fft_calm_points()));
    });
    group.bench_function("fft_tuning_calm", |bench| {
        bench.iter(|| black_box(fft_tuning(black_box(64))));
    });
    group.finish();
}

fn bench_mod_rows_dispatch(c: &mut Criterion) {
    let mut group = c.benchmark_group(format!("mod_rows_dispatch/{ARCH}"));
    set_up_micro_group(&mut group);
    for n in [8usize, 16, 32, 64] {
        group.throughput(Throughput::Elements(n as u64));
        group.bench_with_input(BenchmarkId::new("add_mul_limb", n), &n, |bench, &n| {
            let s = random_limbs(n);
            let mut x = random_limbs(n);
            let d = random_div();
            bench.iter(|| {
                black_box(add_mul_limb(
                    black_box(x.as_mut_slice()),
                    black_box(s.as_slice()),
                    black_box(d),
                ))
            });
        });
        group.bench_with_input(BenchmarkId::new("mul_buf", n), &n, |bench, &n| {
            let a = random_limbs(n);
            let b = random_limbs(n);
            let mut out = vec![0u64; 2 * n - 1];
            bench.iter(|| {
                black_box(mul_buf(
                    black_box(a.as_slice()),
                    black_box(b.as_slice()),
                    black_box(out.as_mut_slice()),
                ))
            });
        });
    }
    group.finish();
}

fn bench_mul_opt_scratch(c: &mut Criterion) {
    use big_bits::utils::mul::{
        fft_entry_dyn, fft_mid_mul_dyn, fft_sqr_mod_bnm1_dyn, ntt_entry_dyn, ntt_mid_mul_dyn,
        ntt_sqr_mod_bnm1_dyn,
    };

    let mut group = c.benchmark_group(format!("mul_opt_scratch/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0x5C4A_7C40);
    for n in [2048usize, 4096] {
        let mut a: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        let mut b: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        a[n - 1] |= 1;
        b[n - 1] |= 1;
        let mut out = vec![0u64; 2 * n - 1];
        group.bench_with_input(BenchmarkId::new("fft_entry_dyn", n), &n, |bench, _| {
            bench.iter(|| fft_entry_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
        group.bench_with_input(BenchmarkId::new("ntt_entry_dyn", n), &n, |bench, _| {
            bench.iter(|| ntt_entry_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    let s = 2048usize;
    let mut long: Vec<u64> = (0..2 * s - 1).map(|_| rng.gen()).collect();
    let mut short: Vec<u64> = (0..s).map(|_| rng.gen()).collect();
    long[2 * s - 2] |= 1;
    short[s - 1] |= 1;
    let mut mid_out = vec![0u64; s];
    group.bench_function("fft_mid_mul_dyn/2048", |bench| {
        bench
            .iter(|| fft_mid_mul_dyn(black_box(&long), black_box(&short), black_box(&mut mid_out)));
    });
    group.bench_function("ntt_mid_mul_dyn/2048", |bench| {
        bench
            .iter(|| ntt_mid_mul_dyn(black_box(&long), black_box(&short), black_box(&mut mid_out)));
    });
    let m = 2048usize;
    let mut bnm1_out = vec![0u64; m];
    group.bench_function("fft_sqr_mod_bnm1_dyn/2048", |bench| {
        bench.iter(|| fft_sqr_mod_bnm1_dyn(black_box(&short), black_box(&mut bnm1_out)));
    });
    group.bench_function("ntt_sqr_mod_bnm1_dyn/2048", |bench| {
        bench.iter(|| ntt_sqr_mod_bnm1_dyn(black_box(&short), black_box(&mut bnm1_out)));
    });
    group.finish();
}

fn bench_mul_opt_dispatch(c: &mut Criterion) {
    use big_bits::utils::mul::{
        hi_sqr_dyn, hi_sqr_guarded_dyn, mid_mul_dyn, mul_dyn, mul_static, sqr_dyn, sqr_static,
    };

    let mut group = c.benchmark_group(format!("mul_opt_dispatch/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0xD15A_7C40);
    for n in [4usize, 8, 16] {
        let mut a: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        let mut b: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        a[n - 1] |= 1;
        b[n - 1] |= 1;
        let mut out = vec![0u64; 2 * n - 1];
        group.bench_with_input(BenchmarkId::new("mul_dyn", n), &n, |bench, _| {
            bench.iter(|| mul_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
        group.bench_with_input(BenchmarkId::new("sqr_dyn", n), &n, |bench, _| {
            bench.iter(|| sqr_dyn(black_box(&a), black_box(&mut out)));
        });
        group.bench_with_input(BenchmarkId::new("mul_static", n), &n, |bench, _| {
            bench.iter(|| mul_static::<64>(black_box(&a), black_box(&b), black_box(&mut out)));
        });
        group.bench_with_input(BenchmarkId::new("sqr_static", n), &n, |bench, _| {
            bench.iter(|| sqr_static::<64>(black_box(&a), black_box(&mut out)));
        });
        let mut long: Vec<u64> = (0..2 * n - 1).map(|_| rng.gen()).collect();
        long[2 * n - 2] |= 1;
        let mut mid_out = vec![0u64; n];
        group.bench_with_input(BenchmarkId::new("mid_mul_dyn", n), &n, |bench, _| {
            bench.iter(|| mid_mul_dyn(black_box(&long), black_box(&a), black_box(&mut mid_out)));
        });
    }
    for n in [200usize, 600] {
        let mut a: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        a[n - 1] |= 1;
        let mut out = vec![0u64; n];
        group.bench_with_input(BenchmarkId::new("hi_sqr_guarded_dyn", n), &n, |bench, _| {
            bench.iter(|| hi_sqr_guarded_dyn(black_box(&a), black_box(&mut out)));
        });
        group.bench_with_input(BenchmarkId::new("hi_sqr_dyn", n), &n, |bench, _| {
            bench.iter(|| hi_sqr_dyn(black_box(&a), black_box(&mut out)));
        });
    }
    for n in [4096usize, 8192] {
        let mut a: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        let mut b: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        a[n - 1] |= 1;
        b[n - 1] |= 1;
        let mut out = vec![0u64; 2 * n - 1];
        group.bench_with_input(BenchmarkId::new("mul_dyn_fft", n), &n, |bench, _| {
            bench.iter(|| mul_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }
    group.finish();
}

fn bench_mul_opt_batch(c: &mut Criterion) {
    use big_bits::utils::mul::{
        batch_mul_dyn, batch_mul_static, batch_mul_terms_dyn, batch_out_lens, fft_batch_mul,
        ntt_batch_mul_dyn, Coef, Form,
    };

    let mut group = c.benchmark_group(format!("mul_opt_batch/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0xBA7C_4001);
    let make = |n: usize, r: &mut StdRng| -> Vec<u64> {
        let mut v: Vec<u64> = (0..n).map(|_| r.gen()).collect();
        v[n - 1] |= 1;
        v
    };

    // OPT-MUL-04: floored small batch (dyn + static) & pre-shifts solver overhead
    {
        let a = make(16, &mut rng);
        let b = make(16, &mut rng);
        let c_in = make(16, &mut rng);
        let mut f0 = Form::<3>::zero();
        f0.set(0, 1, Coef::ONE);
        f0.set(1, 2, Coef::NEG_ONE);
        let mut f1 = Form::<3>::zero();
        f1.set(0, 2, Coef::ONE);
        f1.set(0, 0, Coef { neg: false, sh: 1 });
        let forms = [f0, f1];
        let ins = [&a[..], &b[..], &c_in[..]];
        let lens = batch_out_lens(&ins, &forms);
        let mut o0 = vec![0u64; lens[0]];
        let mut o1 = vec![0u64; lens[1]];
        group.bench_function("floored_small_dyn/16", |bench| {
            bench.iter(|| {
                batch_mul_dyn(
                    black_box(ins),
                    black_box(&forms),
                    [black_box(&mut o0[..]), black_box(&mut o1[..])],
                )
            });
        });
        group.bench_function("floored_small_static/16", |bench| {
            bench.iter(|| {
                batch_mul_static::<64, 3, 2>(
                    black_box(ins),
                    black_box(&forms),
                    [black_box(&mut o0[..]), black_box(&mut o1[..])],
                )
            });
        });
    }

    // OPT-MUL-06: bit-shifted first terms (all-direct path)
    {
        let a = make(64, &mut rng);
        let b = make(64, &mut rng);
        let c_in = make(64, &mut rng);
        let mut f0 = Form::<3>::zero();
        f0.set(0, 1, Coef { neg: false, sh: 1 });
        let mut f1 = Form::<3>::zero();
        f1.set(0, 1, Coef { neg: false, sh: 3 });
        f1.set(1, 2, Coef { neg: false, sh: 2 });
        let forms = [f0, f1];
        let ins = [&a[..], &b[..], &c_in[..]];
        let lens = batch_out_lens(&ins, &forms);
        let mut o0 = vec![0u64; lens[0]];
        let mut o1 = vec![0u64; lens[1]];
        group.bench_function("terms_direct_shifted/64", |bench| {
            bench.iter(|| {
                batch_mul_terms_dyn(
                    black_box(ins),
                    black_box(&forms),
                    [black_box(&mut o0[..]), black_box(&mut o1[..])],
                )
            });
        });
    }

    // OPT-MUL-04 + OPT-MUL-05: NTT batch (fused accumulate) & FFT batch (pre_shifts + apart)
    {
        let n = 2048usize;
        let a = make(n, &mut rng);
        let b = make(n, &mut rng);
        let c_in = make(n, &mut rng);
        let d_in = make(n, &mut rng);
        let mut f0 = Form::<4>::zero();
        f0.set(0, 1, Coef::ONE);
        f0.set(1, 2, Coef::NEG_ONE);
        f0.set(2, 3, Coef { neg: false, sh: 1 });
        let mut f1 = Form::<4>::zero();
        f1.set(0, 2, Coef::ONE);
        f1.set(0, 3, Coef::NEG_ONE);
        f1.set(1, 3, Coef { neg: false, sh: 2 });
        let forms = [f0, f1];
        let ins = [&a[..], &b[..], &c_in[..], &d_in[..]];
        let lens = batch_out_lens(&ins, &forms);
        let mut o0 = vec![0u64; lens[0]];
        let mut o1 = vec![0u64; lens[1]];
        group.bench_function("ntt_batch_dyn/2048", |bench| {
            bench.iter(|| {
                ntt_batch_mul_dyn(
                    black_box(ins),
                    black_box(&forms),
                    [black_box(&mut o0[..]), black_box(&mut o1[..])],
                )
            });
        });
        group.bench_function("fft_batch_dyn/2048", |bench| {
            bench.iter(|| {
                fft_batch_mul(
                    black_box(ins),
                    black_box(&forms),
                    [black_box(&mut o0[..]), black_box(&mut o1[..])],
                )
            });
        });
        // Asymmetric shifts to exercise batch_pre_shifts and batch_mul_dyn (Apart / FftShared)
        let mut g0 = Form::<4>::zero();
        g0.set(
            0,
            1,
            Coef {
                neg: false,
                sh: 128,
            },
        );
        g0.set(2, 3, Coef::ONE);
        let mut g1 = Form::<4>::zero();
        g1.set(
            0,
            2,
            Coef {
                neg: false,
                sh: 384,
            },
        );
        g1.set(1, 3, Coef::NEG_ONE);
        let gforms = [g0, g1];
        let glens = batch_out_lens(&ins, &gforms);
        let mut go0 = vec![0u64; glens[0]];
        let mut go1 = vec![0u64; glens[1]];
        group.bench_function("batch_mul_dyn_shifted/2048", |bench| {
            bench.iter(|| {
                batch_mul_dyn(
                    black_box(ins),
                    black_box(&gforms),
                    [black_box(&mut go0[..]), black_box(&mut go1[..])],
                )
            });
        });
    }

    group.finish();
}

fn bench_div_providers(c: &mut Criterion) {
    use big_bits::utils::mul::{
        bnm1_size, hi_mul_dyn, lo_mul_buf, lo_mul_dyn, mid_mul_dyn, mul_dyn, mul_mod_bnm1_dyn,
        nr_quo_shared_dyn, nr_rcp_shared_dyn,
    };

    let mut group = c.benchmark_group(format!("mul_opt_div_providers/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0xD100_9801);

    for n in [32usize, 180, 1024] {
        let mut a: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        let mut b: Vec<u64> = (0..n).map(|_| rng.gen()).collect();
        a[n - 1] |= 1;
        b[n - 1] |= 1;
        let w = n + 1;
        let mut lo_out = vec![0u64; w];
        let mut full_out = vec![0u64; 2 * n];
        if n <= 32 {
            group.bench_with_input(BenchmarkId::new("lo_mul_buf", n), &n, |bench, _| {
                bench.iter(|| lo_mul_buf(black_box(&a), black_box(&b), black_box(&mut lo_out)));
            });
        }
        group.bench_with_input(BenchmarkId::new("lo_mul_dyn", n), &n, |bench, _| {
            bench.iter(|| lo_mul_dyn(black_box(&a), black_box(&b), black_box(&mut lo_out)));
        });
        group.bench_with_input(BenchmarkId::new("full_mul_dyn", n), &n, |bench, _| {
            bench.iter(|| mul_dyn(black_box(&a), black_box(&b), black_box(&mut full_out)));
        });
    }

    for min_m in [1024usize, 2048] {
        let m = bnm1_size(min_m);
        let mut a: Vec<u64> = (0..m).map(|_| rng.gen()).collect();
        let mut b: Vec<u64> = (0..m).map(|_| rng.gen()).collect();
        a[m - 1] |= 1;
        b[m - 1] |= 1;
        let mut out = vec![0u64; m];
        group.bench_with_input(BenchmarkId::new("mul_mod_bnm1_dyn", m), &m, |bench, _| {
            bench.iter(|| mul_mod_bnm1_dyn(black_box(&a), black_box(&b), black_box(&mut out)));
        });
    }

    // OPT-DIV-04 paired spectrum reuse vs separate mid_mul + hi_mul at s = 2048
    let s = 2048usize;
    let mut d: Vec<u64> = (0..2 * s - 1).map(|_| rng.gen()).collect();
    let mut x: Vec<u64> = (0..s).map(|_| rng.gen()).collect();
    d[2 * s - 2] |= 1;
    x[s - 1] |= 1;
    let mut err = vec![0u64; s + 2];
    let mut cor = vec![0u64; s];
    group.bench_function("nr_rcp_separate/2048", |bench| {
        bench.iter(|| {
            let c = mid_mul_dyn(black_box(&d), black_box(&x), black_box(&mut err[..s]));
            let t = hi_mul_dyn(
                black_box(&x),
                black_box(&err[..s]),
                black_box(&mut cor[..s - 1]),
            );
            black_box((c, t))
        });
    });
    group.bench_function("nr_rcp_shared_dyn/2048", |bench| {
        bench.iter(|| {
            black_box(nr_rcp_shared_dyn(
                black_box(&d),
                black_box(&x),
                black_box(&mut err),
                black_box(&mut cor),
                |_, _| Some((s, s - 1, ())),
            ))
        });
    });

    let h = 2048usize;
    let mut n_top: Vec<u64> = (0..2 * h + 1).map(|_| rng.gen()).collect();
    let mut x_norm: Vec<u64> = (0..h + 3).map(|_| rng.gen()).collect();
    n_top[2 * h] |= 1;
    x_norm[h + 2] |= 1;
    let mut hq = vec![0u64; h + 2];
    let mut q_err = vec![0u64; h + 4];
    let mut q_corr = vec![0u64; h + 2];
    for limb in &mut q_err[..h + 1] {
        *limb = rng.gen();
    }
    group.bench_function("nr_quo_hi_pair_separate/2048", |bench| {
        bench.iter(|| {
            let t1 = hi_mul_dyn(black_box(&n_top), black_box(&x_norm), black_box(&mut hq));
            let t2 = hi_mul_dyn(
                black_box(&x_norm),
                black_box(&q_err[..h + 1]),
                black_box(&mut q_corr[..h + 1]),
            );
            black_box((t1, t2))
        });
    });
    group.bench_function("nr_quo_shared_dyn/2048", |bench| {
        bench.iter(|| {
            black_box(nr_quo_shared_dyn(
                black_box(&n_top),
                black_box(&x_norm),
                black_box(&mut hq),
                black_box(&mut q_err),
                black_box(&mut q_corr),
                |_, _, _| Some((h + 1, h + 1, ())),
            ))
        });
    });

    group.finish();
}

fn bench_consts_opt_build(c: &mut Criterion) {
    use big_bits::utils::consts::{ln2_build, pi_build};

    let mut group = c.benchmark_group(format!("consts_opt_build/{ARCH}"));
    group.sample_size(30);
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(2));

    for len in [128usize, 512, 1040, 1280, 2048] {
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::new("pi_build", len), &len, |bench, &len| {
            let mut buf = Vec::with_capacity(len + 1);
            bench.iter(|| {
                let mut node = None;
                pi_build(black_box(&mut node), black_box(&mut buf), black_box(len));
                black_box(buf[0])
            });
        });
        group.bench_with_input(BenchmarkId::new("ln2_build", len), &len, |bench, &len| {
            let mut buf = Vec::with_capacity(len + 1);
            bench.iter(|| {
                let mut nodes = Default::default();
                ln2_build(black_box(&mut nodes), black_box(&mut buf), black_box(len));
                black_box(buf[0])
            });
        });
    }
    group.finish();
}

fn bench_consts_opt_static(c: &mut Criterion) {
    use big_bits::utils::consts::{ln2_static, pi_static};

    let mut group = c.benchmark_group(format!("consts_opt_static/{ARCH}"));
    group.sample_size(20);
    group.warm_up_time(std::time::Duration::from_millis(500));
    group.measurement_time(std::time::Duration::from_secs(2));

    group.bench_function("pi_static_n4096/1025", |bench| {
        let mut out = vec![0u64; 1025];
        bench.iter(|| {
            pi_static::<4096>(black_box(&mut out)).unwrap();
            black_box(out[0])
        });
    });
    group.bench_function("pi_static_n2048/1040", |bench| {
        let mut out = vec![0u64; 1040];
        bench.iter(|| {
            pi_static::<2048>(black_box(&mut out)).unwrap();
            black_box(out[0])
        });
    });
    group.bench_function("ln2_static_n4096/1025", |bench| {
        let mut out = vec![0u64; 1025];
        bench.iter(|| {
            ln2_static::<4096>(black_box(&mut out)).unwrap();
            black_box(out[0])
        });
    });
    group.bench_function("ln2_static_n2048/1040", |bench| {
        let mut out = vec![0u64; 1040];
        bench.iter(|| {
            ln2_static::<2048>(black_box(&mut out)).unwrap();
            black_box(out[0])
        });
    });
    group.finish();
}

fn bench_consts_opt_dyn_inc(c: &mut Criterion) {
    use big_bits::utils::consts::{ln2_dyn, pi_dyn};

    // Each iteration advances precision by 32 consecutive +1-limb extensions past the 1024-limb
    // tables. 1ns warm-up/measurement with Flat mode pins Criterion to 1 iter/sample (1 warmup +
    // 10 samples = 352 limbs walked, spanning 1025..=1376), exercising geometric cache growth
    // without unbounded precision growth across samples.
    let mut group = c.benchmark_group(format!("consts_opt_dyn_inc/{ARCH}"));
    group.sample_size(10);
    group.sampling_mode(criterion::SamplingMode::Flat);
    group.warm_up_time(std::time::Duration::from_nanos(1));
    group.measurement_time(std::time::Duration::from_nanos(1));

    group.bench_function("pi_dyn_step32", |bench| {
        let mut next_len = 1025usize;
        let mut out = Vec::with_capacity(2048);
        bench.iter(|| {
            let mut acc = 0u64;
            for _ in 0..32 {
                out.resize(next_len, 0);
                pi_dyn(black_box(&mut out));
                acc ^= out[0];
                next_len += 1;
            }
            black_box(acc)
        });
    });
    group.bench_function("ln2_dyn_step32", |bench| {
        let mut next_len = 1025usize;
        let mut out = Vec::with_capacity(2048);
        bench.iter(|| {
            let mut acc = 0u64;
            for _ in 0..32 {
                out.resize(next_len, 0);
                ln2_dyn(black_box(&mut out));
                acc ^= out[0];
                next_len += 1;
            }
            black_box(acc)
        });
    });
    group.finish();
}

fn bench_trans_opt_exp(c: &mut Criterion) {
    use big_bits::utils::trans::{exp_dyn, exp_dyn_entry, exp_static, exp_static_entry};

    let mut group = c.benchmark_group(format!("trans_opt_exp/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0xE901_0001);

    for o in [1usize, 4, 16, 64] {
        let mut x_lt = vec![0u64; o + 1];
        let mut x_gt = vec![0u64; o + 1];
        let mut x_lg = vec![0u64; o + 1];
        for i in 0..=o {
            x_lt[i] = rng.gen();
            x_gt[i] = rng.gen();
            x_lg[i] = rng.gen();
        }
        // 0 < X < ln 2 (m = -1; top limb < 0xb17217f7d1cf79ab)
        x_lt[o] = (x_lt[o] & 0x7fff_ffff_ffff_ffff) | 0x4000_0000_0000_0000;
        // ln 2 < X < 1 (m = -1; top limb > 0xb17217f7d1cf79ab)
        x_gt[o] = (x_gt[o] & 0x1fff_ffff_ffff_ffff) | 0xd000_0000_0000_0000;
        // Larger X (m = 0; X in [1, 2^64))
        x_lg[o] = (x_lg[o] % 1000) + 7;

        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));

        group.bench_with_input(BenchmarkId::new("exp_dyn/lt_ln2", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(exp_dyn(black_box(&x_lt), black_box(-1), black_box(&mut out)).unwrap())
            });
        });
        group.bench_with_input(BenchmarkId::new("exp_dyn/gt_ln2", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(exp_dyn(black_box(&x_gt), black_box(-1), black_box(&mut out)).unwrap())
            });
        });
        group.bench_with_input(BenchmarkId::new("exp_dyn/large_x", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(exp_dyn(black_box(&x_lg), black_box(0), black_box(&mut out)).unwrap())
            });
        });
        group.bench_with_input(
            BenchmarkId::new("exp_static_512/lt_ln2", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        exp_static::<512>(black_box(&x_lt), black_box(-1), black_box(&mut out))
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("exp_static_512/gt_ln2", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        exp_static::<512>(black_box(&x_gt), black_box(-1), black_box(&mut out))
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("exp_static_512/large_x", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        exp_static::<512>(black_box(&x_lg), black_box(0), black_box(&mut out))
                            .unwrap(),
                    )
                });
            },
        );
    }

    // Entry-level benchmarks covering serial/parallel chunk allocation (OPT-TRANS-03) and
    // static by-value `[u64; N]` return overhead (OPT-TRANS-04).
    for o in [16usize, 64, 256] {
        let mut xf: Vec<u64> = (0..o).map(|_| rng.gen()).collect();
        xf[o - 1] = (xf[o - 1] >> 2) | (1u64 << 61);
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));
        group.bench_with_input(BenchmarkId::new("exp_dyn_entry", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(exp_dyn_entry(
                    black_box(&xf),
                    black_box(0),
                    black_box(&mut out),
                ))
            });
        });
        if o <= 64 {
            group.bench_with_input(
                BenchmarkId::new("exp_static_entry_512", o),
                &o,
                |bench, _| {
                    bench.iter(|| {
                        black_box(
                            exp_static_entry::<512>(
                                black_box(&xf),
                                black_box(0),
                                black_box(&mut out),
                            )
                            .unwrap(),
                        )
                    });
                },
            );
        }
    }

    group.finish();
}

fn bench_trans_opt_ln(c: &mut Criterion) {
    use big_bits::utils::trans::{
        ln_agm_dyn_at, ln_dyn, ln_dyn_at, ln_dyn_entry, ln_static, ln_static_at, ln_static_entry,
    };

    let mut group = c.benchmark_group(format!("trans_opt_ln/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0x1401_0002);

    for o in [1usize, 4, 16, 64, 256] {
        let mut x_gen: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x_gen[o] = (x_gen[o] % 1000) + 17; // e >= 4 (generic |c| > 1)

        // |c| == 1 in ln2_combine: X in [2, 4), e == 1 (m = 0, top limb = 2 or 3)
        let mut x_c1: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x_c1[o] = 3;

        // c == 0 in ln_reduced (e == 0, X in [1, 2)) and below (e == -1, X in [1/2, 1))
        let mut x_e0: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x_e0[o] = 1;
        let mut x_below: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x_below[o] |= 1u64 << 63;

        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));

        group.bench_with_input(BenchmarkId::new("ln_dyn/generic", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(ln_dyn(black_box(&x_gen), black_box(0), black_box(&mut out)).unwrap())
            });
        });
        group.bench_with_input(BenchmarkId::new("ln_dyn/c1", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(ln_dyn(black_box(&x_c1), black_box(0), black_box(&mut out)).unwrap())
            });
        });
        group.bench_with_input(BenchmarkId::new("ln_dyn/j0_above", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(
                    ln_dyn_at(
                        black_box(&x_e0),
                        black_box(0),
                        black_box(&mut out),
                        black_box(0.0),
                    )
                    .unwrap(),
                )
            });
        });
        group.bench_with_input(BenchmarkId::new("ln_dyn/j0_below", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(
                    ln_dyn_at(
                        black_box(&x_below),
                        black_box(-1),
                        black_box(&mut out),
                        black_box(0.0),
                    )
                    .unwrap(),
                )
            });
        });
        group.bench_with_input(
            BenchmarkId::new("ln_static_512/generic", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        ln_static::<512>(black_box(&x_gen), black_box(0), black_box(&mut out))
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("ln_static_512/j0_below", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        ln_static_at::<512>(
                            black_box(&x_below),
                            black_box(-1),
                            black_box(&mut out),
                            black_box(0.0),
                        )
                        .unwrap(),
                    )
                });
            },
        );
    }

    // ln_agm_dyn_at::<5> with exact cl == 0 (tests OPT-TRANS-10 c == 0 fast path in ln2_combine).
    for o in [16usize, 64] {
        let f = o + 1;
        let l = (64u64 * (f as u64 + 1) + 3).div_ceil(4 * 6 * 6).max(2);
        let e = -(l as i128 + 1);
        let me = e.div_euclid(64) as i64;
        let bit = e.rem_euclid(64) as u32;
        let mut x_c0: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x_c0[o] = (x_c0[o] >> (63 - bit)) | (1u64 << bit);
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));
        group.bench_with_input(BenchmarkId::new("ln_agm_dyn/c0", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(
                    ln_agm_dyn_at::<5>(black_box(&x_c0), black_box(me), black_box(&mut out))
                        .unwrap(),
                )
            });
        });
    }

    // Entry-level ln benchmarks (OPT-TRANS-03 / 04 / 07 / 08).
    for o in [16usize, 64, 256] {
        let mut xf: Vec<u64> = (0..o).map(|_| rng.gen()).collect();
        xf[o - 1] = (xf[o - 1] >> 3) | (1u64 << 60);
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));
        group.bench_with_input(BenchmarkId::new("ln_dyn_entry", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(ln_dyn_entry(
                    black_box(&xf),
                    black_box(0),
                    black_box(false),
                    black_box(&mut out),
                ))
            });
        });
        if o <= 64 {
            group.bench_with_input(
                BenchmarkId::new("ln_static_entry_512", o),
                &o,
                |bench, _| {
                    bench.iter(|| {
                        black_box(
                            ln_static_entry::<512>(
                                black_box(&xf),
                                black_box(0),
                                black_box(false),
                                black_box(&mut out),
                            )
                            .unwrap(),
                        )
                    });
                },
            );
        }
    }

    group.finish();
}

fn bench_trans_opt_agm(c: &mut Criterion) {
    use big_bits::utils::trans::{agm_dyn, agm_dyn_at, agm_static};

    let mut group = c.benchmark_group(format!("trans_opt_agm/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0xA641_0003);

    for o in [32usize, 128, 512] {
        let mut a: Vec<u64> = (0..o).map(|_| rng.gen()).collect();
        let mut b: Vec<u64> = (0..o).map(|_| rng.gen()).collect();
        a[o - 1] |= 1u64 << 63;
        b[o - 1] = (b[o - 1] >> 2) | (1u64 << 60);
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));

        group.bench_with_input(BenchmarkId::new("agm_dyn", o), &o, |bench, _| {
            bench.iter(|| {
                agm_dyn(black_box(&a), black_box(&b), black_box(&mut out));
                black_box(out[0])
            });
        });
        if o <= 128 {
            group.bench_with_input(BenchmarkId::new("agm_static_256", o), &o, |bench, _| {
                bench.iter(|| {
                    agm_static::<256>(black_box(&a), black_box(&b), black_box(&mut out)).unwrap();
                    black_box(out[0])
                });
            });
        } else {
            group.bench_with_input(BenchmarkId::new("agm_static_516", o), &o, |bench, _| {
                bench.iter(|| {
                    agm_static::<516>(black_box(&a), black_box(&b), black_box(&mut out)).unwrap();
                    black_box(out[0])
                });
            });
        }

        // Tail-focused inputs (gap t chosen so agm_tail runs ~10 and ~16 terms directly,
        // targeting OPT-TRANS-13 Paterson-Stockmeyer).
        if o >= 128 {
            let mut b_tail = a.clone();
            let top_diff = o - o / 16 - 1;
            b_tail[top_diff] ^= 1u64 << 32;
            group.bench_with_input(BenchmarkId::new("agm_dyn_tail_10", o), &o, |bench, _| {
                bench.iter(|| {
                    black_box(agm_dyn_at(
                        black_box(&a),
                        black_box(&b_tail),
                        black_box(10),
                        black_box(&mut out),
                    ))
                });
            });
            group.bench_with_input(BenchmarkId::new("agm_dyn_tail_19", o), &o, |bench, _| {
                bench.iter(|| {
                    black_box(agm_dyn_at(
                        black_box(&a),
                        black_box(&b_tail),
                        black_box(19),
                        black_box(&mut out),
                    ))
                });
            });
        }
    }

    group.finish();
}

fn bench_trans_opt_theta(c: &mut Criterion) {
    use big_bits::utils::trans::{theta_dyn, theta_dyn_at, ThetaMode};

    let mut group = c.benchmark_group(format!("trans_opt_theta/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0x74E7_A004);

    // Near dyn_par_limbs (256) and exact power-of-2 wq frames (wq = 512, 1024 with l = 16).
    for (label, w2, w3, l) in [
        ("par_258", 256usize, 257usize, 16u64),
        ("par_300", 298, 299, 16),
        ("pow2_wq512", 510, 511, 16),
        ("pow2_wq1024", 1022, 1023, 16),
    ] {
        let mut x: Vec<u64> = (0..w3).map(|_| rng.gen()).collect();
        x[w3 - 1] |= 1u64 << 63;
        let shift = 64 * x.len() as u64 + l;
        let mut th2 = vec![0u64; w2];
        let mut th3 = vec![0u64; w3];
        group.throughput(Throughput::Elements(w3 as u64));

        group.bench_with_input(
            BenchmarkId::new("theta_dyn_t4_auto", label),
            &label,
            |bench, _| {
                bench.iter(|| {
                    black_box(theta_dyn::<4>(
                        black_box(&x),
                        black_box(shift),
                        black_box(&mut th2),
                        black_box(&mut th3),
                    ))
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("theta_dyn_t10_par", label),
            &label,
            |bench, _| {
                bench.iter(|| {
                    black_box(theta_dyn_at::<10>(
                        black_box(&x),
                        black_box(shift),
                        black_box(&mut th2),
                        black_box(&mut th3),
                        ThetaMode::Parallel { threads: true },
                    ))
                });
            },
        );
    }

    group.finish();
}

fn bench_trans_w4a(c: &mut Criterion) {
    use big_bits::utils::trans::{
        agm_first_dyn, exp_dyn, exp_static, ln_agm_dyn_at, ln_dyn, ln_dyn_at, ln_static, theta_dyn,
    };

    let mut group = c.benchmark_group(format!("trans_w4a/{ARCH}"));
    set_up_micro_group(&mut group);
    let mut rng = StdRng::seed_from_u64(0x4A00_74A5);

    // OPT-TRANS-02: small-o exp (dyn and static::<64>, 0 < X < 1 and X >= 1).
    for o in [1usize, 2, 4, 8] {
        let mut x_lt1: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x_lt1[o] = (x_lt1[o] & 0x7fff_ffff_ffff_ffff) | 0x4000_0000_0000_0000;
        let mut x_ge1: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x_ge1[o] = (x_ge1[o] % 1000) + 7;
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));

        group.bench_with_input(BenchmarkId::new("exp_small_dyn/lt1", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(exp_dyn(black_box(&x_lt1), black_box(-1), black_box(&mut out)).unwrap())
            });
        });
        group.bench_with_input(BenchmarkId::new("exp_small_dyn/ge1", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(exp_dyn(black_box(&x_ge1), black_box(0), black_box(&mut out)).unwrap())
            });
        });
        group.bench_with_input(
            BenchmarkId::new("exp_small_static/lt1", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        exp_static::<64>(black_box(&x_lt1), black_box(-1), black_box(&mut out))
                            .unwrap(),
                    )
                });
            },
        );
        group.bench_with_input(
            BenchmarkId::new("exp_small_static/ge1", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        exp_static::<64>(black_box(&x_ge1), black_box(0), black_box(&mut out))
                            .unwrap(),
                    )
                });
            },
        );
    }

    // OPT-TRANS-05: pooled exp_dyn at parallel-chunk sizes (o = 300, 500).
    for o in [300usize, 500] {
        let mut x: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x[o] = (x[o] & 0x7fff_ffff_ffff_ffff) | 0x4000_0000_0000_0000;
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));
        group.bench_with_input(BenchmarkId::new("exp_par_chunk", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(exp_dyn(black_box(&x), black_box(-1), black_box(&mut out)).unwrap())
            });
        });
    }

    // OPT-TRANS-09: ln argument reduction for generic X ≈ 1.5 (lead < 20).
    for o in [16usize, 64, 256, 512] {
        let mut x: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x[o] = 1;
        x[o - 1] = (x[o - 1] & 0x1fff_ffff_ffff_ffff) | 0x8000_0000_0000_0000;
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));
        group.bench_with_input(BenchmarkId::new("ln_red_dyn", o), &o, |bench, _| {
            bench.iter(|| {
                black_box(ln_dyn(black_box(&x), black_box(0), black_box(&mut out)).unwrap())
            });
        });
        if o == 512 {
            // Also force series path at o = 512 in case ln_pick.net selects AGM at 512.
            group.bench_with_input(BenchmarkId::new("ln_red_series_dyn", o), &o, |bench, _| {
                bench.iter(|| {
                    black_box(
                        ln_dyn_at(
                            black_box(&x),
                            black_box(0),
                            black_box(&mut out),
                            black_box(big_bits::tuning::k::ln::dyn_sqrt_a()),
                        )
                        .unwrap(),
                    )
                });
            });
        }
        if o <= 256 {
            group.bench_with_input(BenchmarkId::new("ln_red_static", o), &o, |bench, _| {
                bench.iter(|| {
                    black_box(
                        ln_static::<512>(black_box(&x), black_box(0), black_box(&mut out)).unwrap(),
                    )
                });
            });
        }
    }

    // OPT-TRANS-11: agm_first_dyn directly and ln_agm_dyn_at::<5> end-to-end.
    for g in [128usize, 160, 200, 300] {
        let mut th2: Vec<u64> = (0..g).map(|_| rng.gen()).collect();
        th2[g - 1] >>= 1;
        let mut th3_src: Vec<u64> = (0..g + 1).map(|_| rng.gen()).collect();
        th3_src[g] = 1;
        th3_src[g - 1] >>= 7;
        let mut th3 = th3_src.clone();
        let mut b1 = vec![0u64; g];
        let mut s = vec![0u64; g + 1];
        group.throughput(Throughput::Elements(g as u64));
        group.bench_with_input(BenchmarkId::new("agm_first", g), &g, |bench, _| {
            bench.iter(|| {
                th3.copy_from_slice(&th3_src);
                agm_first_dyn(
                    black_box(&th2),
                    black_box(&mut th3),
                    black_box(&mut b1),
                    black_box(&mut s),
                );
                black_box((b1[0], s[0]))
            });
        });
    }
    for o in [128usize, 200] {
        let mut x: Vec<u64> = (0..o + 1).map(|_| rng.gen()).collect();
        x[o] = (x[o] % 1000) + 17;
        let mut out = vec![0u64; o];
        group.throughput(Throughput::Elements(o as u64));
        group.bench_with_input(
            BenchmarkId::new("agm_first_ln_agm_t5", o),
            &o,
            |bench, _| {
                bench.iter(|| {
                    black_box(
                        ln_agm_dyn_at::<5>(black_box(&x), black_box(0), black_box(&mut out))
                            .unwrap(),
                    )
                });
            },
        );
    }

    // OPT-TRANS-14: theta_dyn::<6> and theta_dyn::<10> at 160, 300, 512 limbs (default pool + 1-thread).
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    for w in [160usize, 300, 512] {
        let mut x: Vec<u64> = (0..w).map(|_| rng.gen()).collect();
        x[w - 1] |= 1u64 << 63;
        let lead6 = (64 * w as u64 / (4 * 7 * 7)).max(2);
        let shift6 = 64 * x.len() as u64 + lead6;
        let lead10 = (64 * w as u64 / (4 * 11 * 11)).max(2);
        let shift10 = 64 * x.len() as u64 + lead10;
        let mut th2 = vec![0u64; w];
        let mut th3 = vec![0u64; w + 1];
        group.throughput(Throughput::Elements(w as u64));

        group.bench_with_input(BenchmarkId::new("theta_levels/t6", w), &w, |bench, _| {
            bench.iter(|| {
                black_box(theta_dyn::<6>(
                    black_box(&x),
                    black_box(shift6),
                    black_box(&mut th2),
                    black_box(&mut th3),
                ))
            });
        });
        group.bench_with_input(BenchmarkId::new("theta_levels/t10", w), &w, |bench, _| {
            bench.iter(|| {
                black_box(theta_dyn::<10>(
                    black_box(&x),
                    black_box(shift10),
                    black_box(&mut th2),
                    black_box(&mut th3),
                ))
            });
        });
        group.bench_with_input(BenchmarkId::new("theta_levels_1t/t6", w), &w, |bench, _| {
            pool1.install(|| {
                bench.iter(|| {
                    black_box(theta_dyn::<6>(
                        black_box(&x),
                        black_box(shift6),
                        black_box(&mut th2),
                        black_box(&mut th3),
                    ))
                });
            });
        });
        group.bench_with_input(
            BenchmarkId::new("theta_levels_1t/t10", w),
            &w,
            |bench, _| {
                pool1.install(|| {
                    bench.iter(|| {
                        black_box(theta_dyn::<10>(
                            black_box(&x),
                            black_box(shift10),
                            black_box(&mut th2),
                            black_box(&mut th3),
                        ))
                    });
                });
            },
        );
    }

    group.finish();
}

#[path = "probes/division_flow.rs"]
mod division_flow;

criterion_group!(
    benches,
    division_flow::bench_division_flow,
    bench_zimmermann_sqrt,
    bench_sqrt_only,
    bench_mul_band_ratios,
    bench_mod_dyn_scratch,
    bench_mod_net_plog2_octave,
    bench_mod_net_logits,
    bench_mod_in_section,
    bench_mod_ntt_fft_knobs,
    bench_mod_rows_dispatch,
    bench_mul_opt_scratch,
    bench_mul_opt_dispatch,
    bench_mul_opt_batch,
    bench_div_providers,
    bench_consts_opt_build,
    bench_consts_opt_static,
    bench_consts_opt_dyn_inc,
    bench_trans_opt_exp,
    bench_trans_opt_ln,
    bench_trans_opt_agm,
    bench_trans_opt_theta,
    bench_trans_w4a
);

criterion_main!(benches);
