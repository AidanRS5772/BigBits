use big_bits::utils::series::{
    bin_split, bin_split_tree_at, rect_dyn_m, rect_static_m, series_eval_at, series_eval_range,
    BBPSeries, DynHyperCtx, DynNodeBBP, DynNodeEngel, DynNodeHyper, EngelSeries, HyperSeries, Node,
    SeriesAlg, SeriesNode, Shift, SplitCutoffs, StaticHyperCtx, StaticNodeBBP, StaticNodeEngel,
    StaticNodeHyper, WideBBPSeries, WideHyperSeries,
};
use std::{
    env,
    hint::black_box,
    time::{Duration, Instant},
};

// START, and a tail bound of 0: these series are only summed over explicit ranges.
macro_rules! no_tail {
    ($start:expr) => {
        const START: u64 = $start;
        fn tail_bits(_: u64, _: i64) -> u64 {
            0
        }
    };
}

// The four ln(2) series, sum 1 / (q(n) 16^n).
struct Ln2A;
impl BBPSeries for Ln2A {
    no_tail!(1);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n
    }
}
struct Ln2B;
impl BBPSeries for Ln2B {
    no_tail!(0);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        2 * n + 1
    }
}
struct Ln2C;
impl BBPSeries for Ln2C {
    no_tail!(0);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        4 * n + 1
    }
}
struct Ln2D;
impl BBPSeries for Ln2D {
    no_tail!(0);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        4 * n + 3
    }
}

// Non-trivial polynomial BBP series for horner_bbp & Shape evaluation benchmarks.
struct BbpRich;
impl BBPSeries for BbpRich {
    no_tail!(1);
    fn p(n: u64) -> u64 {
        3 * n * n + 5 * n + 7
    }
    fn q(n: u64) -> u64 {
        (4 * n + 1) * (4 * n + 3)
    }
}

// Wide-trait BBP and Hyper series (so LLVM cannot constant-fold `fits_u64` to true).
struct WideBbpRich;
impl WideBBPSeries for WideBbpRich {
    no_tail!(1);
    fn p(n: u128) -> u128 {
        3 * n * n + 5 * n + 7
    }
    fn q(n: u128) -> u128 {
        (4 * n + 1) * (4 * n + 3)
    }
}

struct WideHypBench;
impl WideHyperSeries for WideHypBench {
    no_tail!(0);
    fn p(n: u128) -> u128 {
        n + 1
    }
    fn q(n: u128) -> u128 {
        2 * n + 2
    }
    fn r(n: u128) -> u128 {
        2 * n + 1
    }
}

// Sparse-numerator BBP series (exercises lp.is_empty() in floored dyn_merge_own).
struct BbpSparse;
impl BBPSeries for BbpSparse {
    no_tail!(1);
    fn p(n: u64) -> u64 {
        if n % 8 == 7 {
            1
        } else {
            0
        }
    }
    fn q(n: u64) -> u64 {
        4 * n + 3
    }
}

// e - 2 = sum_{n >= 2} 1 / n!
struct EMinus2;
impl EngelSeries for EMinus2 {
    no_tail!(2);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n
    }
}

// Ratio 1 / (n + 1) * x / 2^shift per term (r == 1, Exp-like).
struct ExpLike;
impl HyperSeries for ExpLike {
    no_tail!(1);
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        n
    }
    fn r(_: u64) -> u64 {
        1
    }
}

// Ratio (2n + 1) / (2n + 2) * x / 2^shift per term (r > 1).
struct Hyp;
impl HyperSeries for Hyp {
    no_tail!(0);
    fn p(n: u64) -> u64 {
        n + 1
    }
    fn q(n: u64) -> u64 {
        2 * n + 2
    }
    fn r(n: u64) -> u64 {
        2 * n + 1
    }
}

// Signed Hyper series for add_weighted / p_sum subtraction benchmarks.
struct SgHyp;
impl HyperSeries for SgHyp {
    no_tail!(0);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        (n % 5) + 1
    }
    fn q(n: u64) -> u64 {
        2 * n + 4
    }
    fn r(n: u64) -> u64 {
        2 * n + 1
    }
    fn neg(n: u64) -> bool {
        n & 1 == 1
    }
}

// Signed BBP series for p_sum subtraction benchmarks.
struct SgBbp;
impl BBPSeries for SgBbp {
    no_tail!(1);
    const SIGNED: bool = true;
    fn p(n: u64) -> u64 {
        (n % 7) + 1
    }
    fn q(n: u64) -> u64 {
        4 * n + 3
    }
    fn neg(n: u64) -> bool {
        n & 1 == 1
    }
}

fn make_x(limbs: usize, seed: u64) -> Vec<u64> {
    let mut s = seed;
    let mut x = Vec::with_capacity(limbs);
    for _ in 0..limbs {
        s = s
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        x.push(s);
    }
    x[0] |= 1;
    x[limbs - 1] |= 1 << 63;
    x
}

// Time a closure over batches for ~`seconds`, reporting median ns/iter.
fn bench_case(name: &str, seconds: f64, mut f: impl FnMut()) {
    // Warmup
    let warm_end = Instant::now() + Duration::from_secs_f64((seconds * 0.1).min(0.05));
    let mut batch = 1usize;
    let t0 = Instant::now();
    f();
    let one = t0.elapsed().as_secs_f64().max(1e-9);
    while Instant::now() < warm_end && batch < 1024 {
        f();
        batch += 1;
    }
    // Aim for ~5ms per sample batch (capped for slow cases).
    let per_sample = ((0.005 / one).round() as usize).clamp(1, 100_000);
    let target = Duration::from_secs_f64(seconds.max(0.01));
    let start = Instant::now();
    let mut samples = Vec::with_capacity(64);
    while samples.len() < 3 || (start.elapsed() < target && samples.len() < 200) {
        let s = Instant::now();
        for _ in 0..per_sample {
            f();
        }
        let dt = s.elapsed().as_secs_f64() / per_sample as f64;
        samples.push(dt);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let med_ns = samples[samples.len() / 2] * 1e9;
    let min_ns = samples[0] * 1e9;
    if med_ns >= 1e6 {
        println!(
            "{name:<42} median {:>9.3} ms  min {:>9.3} ms  (n={}, b={})",
            med_ns / 1e6,
            min_ns / 1e6,
            samples.len(),
            per_sample
        );
    } else if med_ns >= 1e3 {
        println!(
            "{name:<42} median {:>9.2} us  min {:>9.2} us  (n={}, b={})",
            med_ns / 1e3,
            min_ns / 1e3,
            samples.len(),
            per_sample
        );
    } else {
        println!(
            "{name:<42} median {:>9.1} ns  min {:>9.1} ns  (n={}, b={})",
            med_ns,
            min_ns,
            samples.len(),
            per_sample
        );
    }
}

#[derive(Default, Clone, Copy)]
struct Times {
    total: f64,
    leaves: f64,
    finalize: f64,
}

// Time only the leaves of the same tree bin_split builds.
fn leaf_time<N: Node>(ctx: &N::Ctx, a: u64, b: u64, last: bool) -> Duration {
    let cut = SplitCutoffs::of::<N>();
    if b - a <= cut.leaf_terms.max(1) || N::limbs(ctx, a, b) < cut.leaf_limbs {
        let s = Instant::now();
        black_box(N::leaf(ctx, a, b, last));
        return s.elapsed();
    }
    let m = a + (b - a) / 2;
    leaf_time::<N>(ctx, a, m, false) + leaf_time::<N>(ctx, m, b, last)
}

fn profile<N: Node + Send>(ctx: &N::Ctx, a: u64, b: u64, limbs: usize, reps: usize) -> Times
where
    N::Ctx: Sync,
{
    let mut out = vec![0; limbs];
    let mut t = Times {
        total: f64::MAX,
        leaves: f64::MAX,
        finalize: f64::MAX,
    };
    for _ in 0..reps {
        let s = Instant::now();
        let node = bin_split::<N>(ctx, a, b);
        let built = s.elapsed().as_secs_f64();
        let f = Instant::now();
        node.finalize(ctx, 0, &mut out);
        let fin = f.elapsed().as_secs_f64();
        black_box(&out);
        t.total = t.total.min(built + fin);
        t.finalize = t.finalize.min(fin);
        t.leaves = t.leaves.min(leaf_time::<N>(ctx, a, b, true).as_secs_f64());
    }
    t
}

fn add(a: Times, b: Times) -> Times {
    Times {
        total: a.total + b.total,
        leaves: a.leaves + b.leaves,
        finalize: a.finalize + b.finalize,
    }
}

// Leaves are timed serially, so the merge share is only meaningful on one thread.
fn report(name: &str, limbs: usize, t: Times) {
    let merges = if rayon::current_num_threads() == 1 {
        let m = t.total - t.leaves - t.finalize;
        format!("{:>10.3} ms ({:>4.1}%)", m * 1e3, 100.0 * m / t.total)
    } else {
        "n/a (parallel)".to_string()
    };
    println!(
        "{name:<12} {limbs:>6} limbs  total {:>10.3} ms  leaves(serial) {:>9.3} ms  merges {merges}  finalize {:>8.3} ms",
        t.total * 1e3,
        t.leaves * 1e3,
        t.finalize * 1e3,
    );
}

// Terms of the Engel series until sum log2(n) covers bits.
fn engel_terms(bits: f64) -> u64 {
    let (mut n, mut acc) = (2u64, 0.0);
    while acc < bits {
        acc += (n as f64).log2();
        n += 1;
    }
    n
}

fn run_bin_split(sizes: &[usize]) {
    println!(
        "rayon threads: {}, leaf cutoffs: BBP {:?}, Engel {:?}, Hyper {:?}",
        rayon::current_num_threads(),
        SplitCutoffs::of::<DynNodeBBP<Ln2A>>(),
        SplitCutoffs::of::<DynNodeEngel<EMinus2>>(),
        SplitCutoffs::of::<DynNodeHyper<Hyp>>(),
    );

    for &limbs in sizes {
        let reps = (20_000 / limbs).clamp(1, 20);
        let bits = 64.0 * (limbs + 1) as f64;

        let ctx = Shift(4);
        let n = 1 + 16 * (limbs as u64 + 1) + 4;
        let ln2 = [
            profile::<DynNodeBBP<Ln2A>>(&ctx, 1, n, limbs, reps),
            profile::<DynNodeBBP<Ln2B>>(&ctx, 1, n, limbs, reps),
            profile::<DynNodeBBP<Ln2C>>(&ctx, 1, n, limbs, reps),
            profile::<DynNodeBBP<Ln2D>>(&ctx, 1, n, limbs, reps),
        ]
        .into_iter()
        .fold(Times::default(), add);
        report("ln2 (4xBBP)", limbs, ln2);

        let ctx = Shift(0);
        let n = engel_terms(bits);
        report(
            "engel e-2",
            limbs,
            profile::<DynNodeEngel<EMinus2>>(&ctx, 2, n, limbs, reps),
        );

        let terms = (bits / 8.0) as u64 + 4;
        let ctx = DynHyperCtx::new(&[1], 8);
        report(
            "hyper x=1",
            limbs,
            profile::<DynNodeHyper<Hyp>>(&ctx, 0, terms, limbs, reps),
        );
        let x = [0x9e37_79b9_7f4a_7c15, 0x0000_00ff_ffff_ffff];
        let ctx = DynHyperCtx::new(&x, 8 + 104);
        report(
            "hyper x=2L",
            limbs,
            profile::<DynNodeHyper<Hyp>>(&ctx, 0, terms, limbs, reps),
        );
    }
}

fn run_scratch(seconds: f64) {
    // Warm DynScratch reuse across dynamic horner, rect, and hyper x-leaf.
    for len in [32usize, 128, 256] {
        let mut out = vec![0u64; len];
        let ctx_bbp = Shift(8);
        let t_bbp = (len as u64 * 8).min(512);
        bench_case(
            &format!("dyn_bbp_horner len={len} t={t_bbp}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeBBP<Ln2D>>(
                    &ctx_bbp,
                    0,
                    t_bbp,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );

        let x2 = make_x(2, 0x1234);
        let ctx_h = DynHyperCtx::new(&x2, 136);
        let t_h = 32u64;
        bench_case(
            &format!("dyn_hyper_horner_2L len={len} t={t_h}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeHyper<ExpLike>>(
                    &ctx_h,
                    1,
                    1 + t_h,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );

        let x_half = make_x((len / 2).max(2), 0x5678);
        let ctx_r = DynHyperCtx::new(&x_half, 64 * x_half.len() as u64 + 8);
        let m = 16usize;
        bench_case(&format!("dyn_rect len={len} m={m} t=32"), seconds, || {
            black_box(rect_dyn_m::<ExpLike>(&ctx_r, 1, 33, 0, &mut out, m));
            black_box(&out);
        });
    }
    let x2 = make_x(2, 0x9abc);
    let ctx_l = DynHyperCtx::new(&x2, 136);
    bench_case("dyn_hyper_x_leaf t=32", seconds, || {
        black_box(DynNodeHyper::<Hyp>::leaf(&ctx_l, 0, 32, false));
    });
}

fn run_short_horner(seconds: f64) {
    // Targets OPT-SERIES-01: short-to-medium Horner + StaticNode::eligible + SeriesNode::small.
    for (len, t) in [(2usize, 60u64), (4, 200), (16, 400), (32, 600)] {
        let mut out = vec![0u64; len];
        let ctx = Shift(4);
        bench_case(&format!("dyn_bbp_horner len={len} t={t}"), seconds, || {
            black_box(series_eval_at::<DynNodeBBP<BbpRich>>(
                &ctx,
                1,
                1 + t,
                0,
                &mut out,
                SeriesAlg::Horner,
            ));
            black_box(&out);
        });
        bench_case(
            &format!("static_bbp_horner len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<StaticNodeBBP<64, BbpRich>>(
                    &ctx,
                    1,
                    1 + t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
        bench_case(
            &format!("static_engel_horner len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<StaticNodeEngel<64, EMinus2>>(
                    &ctx,
                    2,
                    2 + t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
        let hctx = DynHyperCtx::new_shift(8);
        let shctx = StaticHyperCtx::<64>::new(&[1], 8);
        bench_case(
            &format!("dyn_hyper_horner len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeHyper<Hyp>>(
                    &hctx,
                    0,
                    t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
        bench_case(
            &format!("static_hyper_horner len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<StaticNodeHyper<64, Hyp>>(
                    &shctx,
                    0,
                    t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
    }
    // StaticNode::eligible fast exits & SeriesNode::small on tabled BinSplit.
    let sctx_small = StaticHyperCtx::<4>::new(&[1], 8);
    bench_case("static_hyper_eligible N=4 len=2 t=500", seconds, || {
        black_box(StaticNodeHyper::<4, WideHypBench>::eligible(
            black_box(&sctx_small),
            black_box(0),
            black_box(500),
            black_box(2),
            0,
        ));
    });
    let ctx_s = Shift(4);
    bench_case("static_bbp_eligible N=64 len=8 t=500", seconds, || {
        black_box(StaticNodeBBP::<64, WideBbpRich>::eligible(
            black_box(&ctx_s),
            black_box(1),
            black_box(501),
            black_box(8),
            0,
        ));
    });
    let mut out4 = [0u64; 4];
    bench_case("dyn_wide_bbp_horner len=4 t=400", seconds, || {
        black_box(series_eval_at::<DynNodeBBP<WideBbpRich>>(
            black_box(&ctx_s),
            black_box(1),
            black_box(401),
            0,
            &mut out4,
            SeriesAlg::Horner,
        ));
        black_box(&out4);
    });
    bench_case("static_wide_bbp_horner len=4 t=400", seconds, || {
        black_box(series_eval_at::<StaticNodeBBP<64, WideBbpRich>>(
            black_box(&ctx_s),
            black_box(1),
            black_box(401),
            0,
            &mut out4,
            SeriesAlg::Horner,
        ));
        black_box(&out4);
    });
    let hctx_big = DynHyperCtx::new_shift(4);
    bench_case("dyn_wide_hyper_horner len=4 t=400", seconds, || {
        black_box(series_eval_at::<DynNodeHyper<WideHypBench>>(
            black_box(&hctx_big),
            black_box(0),
            black_box(400),
            0,
            &mut out4,
            SeriesAlg::Horner,
        ));
        black_box(&out4);
    });
    let shctx_big = StaticHyperCtx::<64>::new(&[1], 4);
    bench_case("static_wide_hyper_horner len=4 t=400", seconds, || {
        black_box(series_eval_at::<StaticNodeHyper<64, WideHypBench>>(
            black_box(&shctx_big),
            black_box(0),
            black_box(400),
            0,
            &mut out4,
            SeriesAlg::Horner,
        ));
        black_box(&out4);
    });
    bench_case("dyn_hyper_small len=32 t=400", seconds, || {
        black_box(DynNodeHyper::<WideHypBench>::small(
            black_box(&hctx_big),
            black_box(0),
            black_box(400),
            black_box(32),
            0,
        ));
    });
    let mut out32 = [0u64; 32];
    bench_case("dyn_hyper_eval_range len=32 t=400", seconds, || {
        black_box(series_eval_range::<DynNodeHyper<Hyp>>(
            black_box(&hctx_big),
            black_box(0),
            black_box(400),
            0,
            &mut out32,
        ));
        black_box(&out32);
    });
}

fn run_shape(seconds: f64) {
    // Targets OPT-SERIES-02: Shape & CoreShape construction and decide.
    let ctx_s = Shift(4);
    let hctx = DynHyperCtx::new(&[0x9e37_79b9_7f4a_7c15, 0x0000_00ff_ffff_ffff], 112);
    let shctx = StaticHyperCtx::<64>::new(&[0x9e37_79b9_7f4a_7c15, 0x0000_00ff_ffff_ffff], 112);

    bench_case("dyn_bbp_shape t=500 len=16", seconds, || {
        black_box(DynNodeBBP::<BbpRich>::shape(
            black_box(&ctx_s),
            black_box(1),
            black_box(501),
            black_box(16),
            0,
        ));
    });
    bench_case("dyn_engel_shape t=500 len=16", seconds, || {
        black_box(DynNodeEngel::<EMinus2>::shape(
            black_box(&ctx_s),
            black_box(2),
            black_box(502),
            black_box(16),
            0,
        ));
    });
    bench_case("dyn_hyper_shape t=500 len=16", seconds, || {
        black_box(DynNodeHyper::<Hyp>::shape(
            black_box(&hctx),
            black_box(0),
            black_box(500),
            black_box(16),
            0,
        ));
    });
    bench_case("static_bbp_core_shape t=500 len=16", seconds, || {
        black_box(StaticNodeBBP::<64, BbpRich>::core_shape(
            black_box(&ctx_s),
            black_box(1),
            black_box(501),
            black_box(16),
            0,
        ));
    });
    bench_case("static_engel_core_shape t=500 len=16", seconds, || {
        black_box(StaticNodeEngel::<64, EMinus2>::core_shape(
            black_box(&ctx_s),
            black_box(2),
            black_box(502),
            black_box(16),
            0,
        ));
    });
    bench_case("static_hyper_core_shape t=500 len=16", seconds, || {
        black_box(StaticNodeHyper::<64, Hyp>::core_shape(
            black_box(&shctx),
            black_box(0),
            black_box(500),
            black_box(16),
            0,
        ));
    });
    bench_case("dyn_bbp_decide t=500 len=16", seconds, || {
        black_box(DynNodeBBP::<BbpRich>::decide(
            black_box(&ctx_s),
            black_box(1),
            black_box(501),
            black_box(16),
            0,
        ));
    });
    bench_case("dyn_engel_decide t=500 len=16", seconds, || {
        black_box(DynNodeEngel::<EMinus2>::decide(
            black_box(&ctx_s),
            black_box(2),
            black_box(502),
            black_box(16),
            0,
        ));
    });
    bench_case("static_bbp_decide t=500 len=16", seconds, || {
        black_box(StaticNodeBBP::<64, BbpRich>::decide(
            black_box(&ctx_s),
            black_box(1),
            black_box(501),
            black_box(16),
            0,
        ));
    });
}

fn run_horner_hyper(seconds: f64) {
    // Targets OPT-SERIES-03: horner_hyper with 1-limb and 2-limb x (r == 1 and r > 1).
    let x1 = [0x9e37_79b9_7f4a_7c15u64];
    let x2 = [0x9e37_79b9_7f4a_7c15u64, 0x0000_00ff_ffff_ffffu64];
    let ctx1 = DynHyperCtx::new(&x1, 72);
    let ctx2 = DynHyperCtx::new(&x2, 112);
    let sctx1 = StaticHyperCtx::<300>::new(&x1, 72);

    for (len, t) in [
        (8usize, 64u64),
        (32, 128),
        (64, 160),
        (128, 200),
        (256, 200),
    ] {
        let mut out = vec![0u64; len];
        bench_case(
            &format!("horner_hyper x=1L Exp len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeHyper<ExpLike>>(
                    &ctx1,
                    1,
                    1 + t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
        bench_case(
            &format!("horner_hyper x=1L Hyp(r>1) len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeHyper<Hyp>>(
                    &ctx1,
                    0,
                    t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
        bench_case(
            &format!("horner_hyper x=2L Exp len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeHyper<ExpLike>>(
                    &ctx2,
                    1,
                    1 + t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
        bench_case(
            &format!("horner_hyper x=2L Hyp(r>1) len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeHyper<Hyp>>(
                    &ctx2,
                    0,
                    t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
    }
    let mut out64 = [0u64; 64];
    bench_case("static_horner_hyper x=1L Hyp len=64 t=160", seconds, || {
        black_box(series_eval_at::<StaticNodeHyper<300, Hyp>>(
            &sctx1,
            0,
            160,
            0,
            &mut out64,
            SeriesAlg::Horner,
        ));
        black_box(&out64);
    });
}

fn run_rect_hyper(seconds: f64) {
    // Targets OPT-SERIES-04: add_weighted (add4), add_u128_at (x==ONE), add_pass/sub_mul_flip (m/d==1).
    for (len, x_limbs, m, t) in [
        (32usize, 4usize, 8usize, 128u64),
        (64, 8, 8, 160),
        (128, 16, 16, 192),
    ] {
        let x = make_x(x_limbs, 0x4444 + len as u64);
        let ctx = DynHyperCtx::new(&x, 64 * x_limbs as u64 + 4);
        let mut out = vec![0u64; len];
        bench_case(
            &format!("rect_hyper Hyp len={len} x={x_limbs}L m={m} t={t}"),
            seconds,
            || {
                black_box(rect_dyn_m::<Hyp>(&ctx, 0, t, 0, &mut out, m));
                black_box(&out);
            },
        );
        bench_case(
            &format!("rect_hyper SgHyp len={len} x={x_limbs}L m={m} t={t}"),
            seconds,
            || {
                black_box(rect_dyn_m::<SgHyp>(&ctx, 0, t, 0, &mut out, m));
                black_box(&out);
            },
        );
    }
    // x == ONE fast path in horner_bbp & horner_hyper (x = 1).
    for len in [8usize, 32, 64] {
        let mut out = vec![0u64; len];
        let ctx = Shift(4);
        let t = (len as u64 * 16).min(512);
        bench_case(&format!("horner_bbp_one len={len} t={t}"), seconds, || {
            black_box(series_eval_at::<DynNodeBBP<Ln2D>>(
                &ctx,
                0,
                t,
                0,
                &mut out,
                SeriesAlg::Horner,
            ));
            black_box(&out);
        });
        let hctx = DynHyperCtx::new_shift(4);
        bench_case(
            &format!("horner_hyper_one len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeHyper<Hyp>>(
                    &hctx,
                    0,
                    t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
    }
    // Signed merges exercising p_sum -> sub_mul_flip(d == 1).
    let ctx_sg = Shift(4);
    let cut = SplitCutoffs {
        leaf_limbs: 4,
        leaf_terms: 4,
        par_limbs: u64::MAX,
        par_work: u64::MAX,
    };
    bench_case("signed_static_bbp_p_sum N=64 t=256", seconds, || {
        black_box(bin_split_tree_at::<StaticNodeBBP<64, SgBbp>>(
            &ctx_sg, 1, 257, true, cut,
        ));
    });
}

fn run_static_bin_split(seconds: f64) {
    // Targets OPT-SERIES-05: small-in-large N static bin_split + full-N static bin_split.
    let ctx = Shift(4);
    let x2 = [0x9e37_79b9_7f4a_7c15u64, 0x0000_00ff_ffff_ffffu64];
    let hctx1_2k = StaticHyperCtx::<2048>::new(&[1], 8);
    let hctx2_2k = StaticHyperCtx::<2048>::new(&x2, 112);

    for (len, t_bbp, t_hyp) in [(8usize, 140u64, 70u64), (32, 520, 260), (64, 1040, 520)] {
        let mut out = vec![0u64; len];
        bench_case(
            &format!("static_bbp N=2048 len={len} t={t_bbp}"),
            seconds,
            || {
                let n = bin_split::<StaticNodeBBP<2048, Ln2D>>(&ctx, 0, t_bbp);
                black_box(n.finalize(&ctx, 0, &mut out));
                black_box(&out);
            },
        );
        let t_eng = engel_terms(64.0 * (len + 1) as f64);
        bench_case(
            &format!("static_engel N=2048 len={len} t={t_eng}"),
            seconds,
            || {
                let n = bin_split::<StaticNodeEngel<2048, EMinus2>>(&Shift(0), 2, t_eng);
                black_box(n.finalize(&Shift(0), 0, &mut out));
                black_box(&out);
            },
        );
        bench_case(
            &format!("static_hyper_x1 N=2048 len={len} t={t_hyp}"),
            seconds,
            || {
                let n = bin_split::<StaticNodeHyper<2048, Hyp>>(&hctx1_2k, 0, t_hyp);
                black_box(n.finalize(&hctx1_2k, 0, &mut out));
                black_box(&out);
            },
        );
        bench_case(
            &format!("static_hyper_x2L N=2048 len={len} t={t_hyp}"),
            seconds,
            || {
                let n = bin_split::<StaticNodeHyper<2048, Hyp>>(&hctx2_2k, 0, t_hyp);
                black_box(n.finalize(&hctx2_2k, 0, &mut out));
                black_box(&out);
            },
        );
    }

    // Full-N case (N=256, len=200)
    let mut out200 = vec![0u64; 200];
    let hctx1_256 = StaticHyperCtx::<256>::new(&[1], 8);
    bench_case("static_bbp N=256 len=200 t=1600", seconds, || {
        let n = bin_split::<StaticNodeBBP<256, Ln2D>>(&ctx, 0, 1600);
        black_box(n.finalize(&ctx, 0, &mut out200));
        black_box(&out200);
    });
    bench_case("static_hyper_x1 N=256 len=200 t=1600", seconds, || {
        let n = bin_split::<StaticNodeHyper<256, Hyp>>(&hctx1_256, 0, 1600);
        black_box(n.finalize(&hctx1_256, 0, &mut out200));
        black_box(&out200);
    });
}

fn run_dyn_floored(seconds: f64) {
    // Targets OPT-SERIES-06: floored dynamic merges (< batch.sparse_to ~129 limbs),
    // sparse lp.is_empty(), and Hyper final leaf (need_r = !last).
    let ctx = Shift(4);
    let x2 = [0x9e37_79b9_7f4a_7c15u64, 0x0000_00ff_ffff_ffffu64];
    let hctx1 = DynHyperCtx::new(&[1], 8);
    let hctx2 = DynHyperCtx::new(&x2, 112);

    for limbs in [32usize, 64, 100] {
        let mut out = vec![0u64; limbs];
        let n_bbp = 1 + 16 * (limbs as u64 + 1);
        bench_case(&format!("dyn_bbp_floored len={limbs}"), seconds, || {
            let node = bin_split::<DynNodeBBP<Ln2D>>(&ctx, 0, n_bbp);
            black_box(node.finalize(&ctx, 0, &mut out));
            black_box(&out);
        });
        bench_case(
            &format!("dyn_bbp_sparse_floored len={limbs}"),
            seconds,
            || {
                let node = bin_split::<DynNodeBBP<BbpSparse>>(&ctx, 1, n_bbp);
                black_box(node.finalize(&ctx, 0, &mut out));
                black_box(&out);
            },
        );
        let n_hyp = (limbs as u64 * 8) + 4;
        bench_case(
            &format!("dyn_hyper_x1_floored len={limbs}"),
            seconds,
            || {
                let node = bin_split::<DynNodeHyper<Hyp>>(&hctx1, 0, n_hyp);
                black_box(node.finalize(&hctx1, 0, &mut out));
                black_box(&out);
            },
        );
        bench_case(
            &format!("dyn_hyper_x2L_floored len={limbs}"),
            seconds,
            || {
                let node = bin_split::<DynNodeHyper<Hyp>>(&hctx2, 0, n_hyp);
                black_box(node.finalize(&hctx2, 0, &mut out));
                black_box(&out);
            },
        );
    }
    // Final leaf (last=true) directly to measure need_r = !last.
    bench_case("dyn_hyper_x1_leaf last=true t=64", seconds, || {
        black_box(DynNodeHyper::<Hyp>::leaf(&hctx1, 0, 64, true));
    });
    bench_case("dyn_hyper_x2L_leaf last=true t=32", seconds, || {
        black_box(DynNodeHyper::<Hyp>::leaf(&hctx2, 0, 32, true));
    });
}

fn run_rect_powers(seconds: f64) {
    // Targets OPT-SERIES-07p1: rect_powers_dyn with m=16, 32, 64 past batch floor.
    for len in [256usize, 512] {
        let x = make_x(len / 2, 0x7777 + len as u64);
        let ctx = DynHyperCtx::new(&x, 64 * x.len() as u64 + 8);
        let mut out = vec![0u64; len];
        for m in [16usize, 32, 64] {
            // t = m (1 block: heavily weighted to rect_powers_dyn) and t = 2*m.
            bench_case(
                &format!("rect_dyn_m len={len} m={m} t={m}"),
                seconds,
                || {
                    black_box(rect_dyn_m::<ExpLike>(&ctx, 1, 1 + m as u64, 0, &mut out, m));
                    black_box(&out);
                },
            );
            let t = 2 * m as u64;
            bench_case(
                &format!("rect_dyn_m len={len} m={m} t={t}"),
                seconds,
                || {
                    black_box(rect_dyn_m::<ExpLike>(&ctx, 1, 1 + t, 0, &mut out, m));
                    black_box(&out);
                },
            );
        }
    }
}

fn run_rect_static(seconds: f64) {
    // Targets OPT-SERIES-08: rect_static_m with m <= 4, m <= 8, m <= 16 in large N.
    for len in [32usize, 64, 128] {
        let x = make_x(4, 0x8888 + len as u64);
        let ctx = StaticHyperCtx::<2048>::new(&x, 64 * 4 + 8);
        let mut out = vec![0u64; len];
        for m in [2usize, 4, 8, 16] {
            let t = 32u64;
            bench_case(
                &format!("rect_static_m N=2048 len={len} m={m} t={t}"),
                seconds,
                || {
                    black_box(rect_static_m::<2048, ExpLike>(
                        &ctx,
                        1,
                        1 + t,
                        0,
                        &mut out,
                        m,
                    ));
                    black_box(&out);
                },
            );
        }
    }
}

fn run_horner_bbp(seconds: f64) {
    // Targets OPT-SERIES-09: horner_bbp (1x (p,q) eval per term) & rect low_zeros skipping.
    let ctx = Shift(4);
    for (len, t) in [(4usize, 128u64), (16, 256), (32, 512), (64, 1024)] {
        let mut out = vec![0u64; len];
        bench_case(
            &format!("horner_bbp Rich dyn len={len} t={t}"),
            seconds,
            || {
                black_box(series_eval_at::<DynNodeBBP<BbpRich>>(
                    &ctx,
                    1,
                    1 + t,
                    0,
                    &mut out,
                    SeriesAlg::Horner,
                ));
                black_box(&out);
            },
        );
        if len + 4 <= 128 {
            bench_case(
                &format!("horner_bbp Rich static len={len} t={t}"),
                seconds,
                || {
                    black_box(series_eval_at::<StaticNodeBBP<128, BbpRich>>(
                        &ctx,
                        1,
                        1 + t,
                        0,
                        &mut out,
                        SeriesAlg::Horner,
                    ));
                    black_box(&out);
                },
            );
        }
    }
    // Power chains with short x (many low zero limbs skipped by low_zeros_from).
    let x2 = make_x(2, 0x9999);
    let dctx = DynHyperCtx::new(&x2, 136);
    let sctx = StaticHyperCtx::<128>::new(&x2, 136);
    let mut out = vec![0u64; 100];
    bench_case("rect_dyn_m short_x len=100 m=16 t=16", seconds, || {
        black_box(rect_dyn_m::<ExpLike>(&dctx, 1, 17, 0, &mut out, 16));
        black_box(&out);
    });
    bench_case("rect_static_m short_x len=100 m=16 t=16", seconds, || {
        black_box(rect_static_m::<128, ExpLike>(&sctx, 1, 17, 0, &mut out, 16));
        black_box(&out);
    });
}

fn run_short_x_rect(seconds: f64) {
    // Targets OPT-SERIES-07p2: short-x gate in rect_powers_dyn (`x1.len() < p / 3` on frames
    // up to 1,000 output limbs) plus wide-x (`x1.len() >= p / 3`) and large-frame (`len = 1200`)
    // controls.
    let short_cases: &[(usize, usize, usize)] = &[
        // len = 64 (p = 67, p/3 = 22, p/6 = 11): under batch floor (sanity)
        (64, 1, 8),
        (64, 4, 16),
        (64, 11, 8),
        // len = 128 (p = 131, p/3 = 43, p/6 = 21): crosses sparse_to floor mid-chain
        (128, 4, 32),
        (128, 16, 16),
        (128, 21, 16),
        // len = 256 (p = 259, p/3 = 86, p/6 = 43)
        (256, 4, 64),
        (256, 16, 16),
        (256, 16, 32),
        (256, 43, 16),
        (256, 43, 32),
        (256, 64, 16),
        // len = 512 (p = 515, p/3 = 171, p/6 = 85)
        (512, 4, 64),
        (512, 16, 32),
        (512, 85, 16),
        (512, 85, 32),
        (512, 128, 16),
        // len = 900 (p = 903, p/3 = 301, p/6 = 150)
        (900, 1, 64),
        (900, 16, 32),
        (900, 16, 64),
        (900, 150, 16),
        (900, 150, 32),
        (900, 225, 16),
    ];
    let control_cases: &[(&str, usize, usize, usize)] = &[
        // Wide-x controls (`x1.len() >= p / 3`) on gated frames: must stay on rect_round.
        ("wide_x", 256, 86, 16),
        ("wide_x", 256, 128, 16),
        ("wide_x", 512, 171, 16),
        ("wide_x", 512, 256, 32),
        ("wide_x", 900, 301, 16),
        ("wide_x", 900, 450, 16),
        // Large-frame controls (`len = 1200`, `p = 1203 > 1003`): must stay on rect_round.
        ("large_short_x", 1200, 16, 32),
        ("large_short_x", 1200, 200, 16),
        ("large_wide_x", 1200, 600, 16),
    ];

    for &(len, x_limbs, m) in short_cases {
        let x = make_x(x_limbs, 0x7200 + len as u64 * 31 + x_limbs as u64);
        let ctx = DynHyperCtx::new(&x, 64 * x.len() as u64 + 8);
        let mut out = vec![0u64; len];
        let t = m as u64;
        bench_case(
            &format!("short_x len={len} x={x_limbs}L m={m}"),
            seconds,
            || {
                black_box(rect_dyn_m::<ExpLike>(&ctx, 1, 1 + t, 0, &mut out, m));
                black_box(&out);
            },
        );
    }
    for &(tag, len, x_limbs, m) in control_cases {
        let x = make_x(x_limbs, 0x7300 + len as u64 * 31 + x_limbs as u64);
        let ctx = DynHyperCtx::new(&x, 64 * x.len() as u64 + 8);
        let mut out = vec![0u64; len];
        let t = m as u64;
        bench_case(
            &format!("ctrl_{tag} len={len} x={x_limbs}L m={m}"),
            seconds,
            || {
                black_box(rect_dyn_m::<ExpLike>(&ctx, 1, 1 + t, 0, &mut out, m));
                black_box(&out);
            },
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    let mut mode: Option<String> = None;
    let mut seconds = 0.5f64;
    let mut sizes: Vec<usize> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" => {
                i += 1;
                mode = args.get(i).cloned();
            }
            "--seconds" => {
                i += 1;
                if let Some(s) = args.get(i).and_then(|v| v.parse().ok()) {
                    seconds = s;
                }
            }
            "--limbs" => {
                i += 1;
                if let Some(list) = args.get(i) {
                    sizes.extend(list.split(',').filter_map(|v| v.parse::<usize>().ok()));
                }
            }
            "--bench" => {}
            other => {
                if let Ok(n) = other.parse::<usize>() {
                    sizes.push(n);
                }
            }
        }
        i += 1;
    }

    match mode.as_deref() {
        None | Some("bin-split") => {
            if sizes.is_empty() {
                sizes = vec![256, 1024, 4096, 16384];
            }
            run_bin_split(&sizes);
        }
        Some("scratch") => run_scratch(seconds),
        Some("short-horner") => run_short_horner(seconds),
        Some("shape") => run_shape(seconds),
        Some("horner-hyper") => run_horner_hyper(seconds),
        Some("rect-hyper") => run_rect_hyper(seconds),
        Some("static-bin-split") => run_static_bin_split(seconds),
        Some("dyn-floored") => run_dyn_floored(seconds),
        Some("rect-powers") => run_rect_powers(seconds),
        Some("rect-static") => run_rect_static(seconds),
        Some("horner-bbp") => run_horner_bbp(seconds),
        Some("short-x-rect") => run_short_x_rect(seconds),
        Some("all") => {
            run_scratch(seconds);
            run_short_horner(seconds);
            run_shape(seconds);
            run_horner_hyper(seconds);
            run_rect_hyper(seconds);
            run_static_bin_split(seconds);
            run_dyn_floored(seconds);
            run_rect_powers(seconds);
            run_rect_static(seconds);
            run_horner_bbp(seconds);
            run_short_x_rect(seconds);
        }
        Some(other) => {
            eprintln!(
                "unknown --mode {other:?}; expected one of: bin-split, scratch, short-horner, \
                 shape, horner-hyper, rect-hyper, static-bin-split, dyn-floored, rect-powers, \
                 rect-static, horner-bbp, short-x-rect, all"
            );
            std::process::exit(1);
        }
    }
}
