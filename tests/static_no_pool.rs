//! No static entry reaches rayon, in a build that has it. The large static entries run (the
//! sizes their forks and pooled transforms began at, and the NTT's forced entries under a tuning
//! whose every floor sends a call to the pool), and rayon's global pool has still not been
//! started: it can be built. One width asked (`rayon::current_num_threads`) or one `join` would
//! have started it, and the build would fail. A pool is fixed once a process, so this file is
//! one test and runs in a process of its own (`cargo test --test static_no_pool`).
//!
//! What a build without `std` cannot name at all (threads, the heap) needs no test: the crate
//! does not compile with it (`scripts/no_std.sh`), and static code is the same code in both
//! builds.

use big_bits::utils::consts::{ln2_static, pi_static};
use big_bits::utils::div::{div_rem_static, div_static, rcp_static};
use big_bits::utils::mul::{
    batch_mul_static, fft_batch_mul_static_at, fft_entry_static_at, fft_mid_mul_static_at,
    fft_sqr_entry_static_at, fft_sqr_mod_bnm1_static_at, hi_mul_static, mid_mul_static, mul_static,
    ntt_batch_mul_static, ntt_entry_static_at, ntt_mid_mul_static_at, ntt_sqr_entry_static_at,
    sqr_static, Coef, Form,
};
use big_bits::utils::series::{series_eval_static, series_eval_static_at, Bbp, Hyper, SeriesAlg};
use big_bits::utils::sqrt::sqrt_static;
use big_bits::utils::trans::{
    agm_static, exp_static, ln_agm_static_at, ln_static, theta_static_at, ATanh, Exp, ThetaMode,
};
use big_bits::utils::NTT_ONE;

fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ len as u64;
    let mut v: Vec<u64> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            state ^ state >> 29
        })
        .collect();
    v[len - 1] |= 1 << 63;
    v
}

// Every static entry that forked, or whose transforms a tuning could send to the pool, at a
// size past where it did.
fn static_entries() {
    // The NTT: by the dispatchers, and forced under a tuning with every floor at 0.
    let cut = bigbits_ntt::Cut { least: 1, count: 1 };
    let pooled = NTT_ONE
        .with_pool_from(Some(0))
        .with_pool_from64(Some(0))
        .with_split_from(Some(0))
        .with_cut_light(cut);
    let (a, b) = (limbs(4000, 1), limbs(4000, 2));
    let mut out = vec![0; 7999];
    mul_static::<8192>(&a, &b, &mut out);
    sqr_static::<8192>(&a, &mut out);
    for tuning in [
        pooled,
        pooled.with_wide(Some(0)).with_turn64(None),
        pooled.with_wide(Some(0)).with_turn64(Some(0)),
    ] {
        ntt_entry_static_at::<8192>(&a, &b, &mut out, &tuning);
        ntt_sqr_entry_static_at::<8192>(&a, &mut out, &tuning);
        let mut mid = vec![0; 1000];
        ntt_mid_mul_static_at::<2048>(&a[..1999], &b[..1000], &mut mid, &tuning);
    }
    let mut mid = vec![0; 1000];
    mid_mul_static::<2048>(&a[..1999], &b[..1000], &mut mid);
    let mut window = vec![0; 2500];
    hi_mul_static::<4096>(&a, &b, &mut window);

    let z = Form::<4>::zero;
    let forms = [
        z().with::<0, 1>(Coef::ONE),
        z().with::<2, 3>(Coef::NEG_ONE),
        z().with::<0, 2>(Coef { sh: 7, neg: false })
            .with::<1, 3>(Coef::NEG_ONE),
    ];
    let (c, d) = (limbs(3900, 3), limbs(3800, 4));
    let mut outs = [vec![0; 8192], vec![0; 8192], vec![0; 8192]];
    let [o0, o1, o2] = &mut outs;
    batch_mul_static::<8192, 4, 3>([&a, &c, &b, &d], &forms, [o0, o1, o2]).unwrap();
    let [o0, o1, o2] = &mut outs;
    ntt_batch_mul_static::<8192, 4, 3>([&a, &c, &b, &d], &forms, [o0, o1, o2]).unwrap();

    // The FFT: forced under an aggressively pooled tuning — static entries clamp off-pool via
    // `fft_off_pool` and must never initialize rayon.
    let fft_pooled = bigbits_fft::Tuning::preset(8)
        .with_par_fft_grain(256)
        .with_par_fft_from(Some(256))
        .with_par_pair_from(Some(64))
        .with_par_chunk_from(Some(256))
        .with_par_linear_from(Some(256));
    fft_entry_static_at::<8192>(&a, &b, &mut out, &fft_pooled);
    fft_sqr_entry_static_at::<8192>(&a, &mut out, &fft_pooled);
    fft_mid_mul_static_at::<2048>(&a[..1999], &b[..1000], &mut mid, &fft_pooled);
    let mut cyclic_out = vec![0; 4096];
    fft_sqr_mod_bnm1_static_at::<4096>(&a[..3000], &mut cyclic_out, &fft_pooled);
    let [o0, o1, o2] = &mut outs;
    fft_batch_mul_static_at::<8192, 4, 3>([&a, &c, &b, &d], &forms, [o0, o1, o2], &fft_pooled)
        .unwrap();

    // Division, the reciprocal and the root, on the NTT's products.
    let (n, dv) = (limbs(4096, 5), limbs(1365, 6));
    let mut q = vec![0; 4096 - 1365 + 1];
    div_static::<4096>(&n, &dv, &mut q);
    div_rem_static::<4096>(&mut n.clone(), &dv, &mut q);
    let mut rcp = vec![0; 4000];
    rcp_static::<4096>(&limbs(2000, 7), &mut rcp);
    let mut root = vec![0; 1000];
    sqrt_static::<2048>(&mut limbs(2000, 8), &mut root);

    // The series, exp, ln, theta, the AGM and the constants past their tables: where the static
    // entries forked.
    let x = limbs(3, 9);
    let mut sum = vec![0; 1000];
    series_eval_static::<1100, _>(&Hyper::<Exp>::new(&x, 600).unwrap(), &mut sum).unwrap();
    series_eval_static_at::<1100, _>(&Bbp::<ATanh>::new(70), &mut sum, SeriesAlg::BinSplit)
        .unwrap();
    let arg = limbs(1040, 10);
    let mut e = vec![0; 1040];
    exp_static::<1100>(&arg, -1, &mut e).unwrap();
    ln_static::<1100>(&arg, 0, &mut e).unwrap();
    ln_agm_static_at::<2400, 6>(&arg, 0, &mut e).unwrap();
    let (mut th2, mut th3) = (vec![0; 1000], vec![0; 1001]);
    for mode in [
        ThetaMode::Auto,
        ThetaMode::Serial,
        ThetaMode::Parallel { threads: true },
    ] {
        theta_static_at::<1100, 3>(&x, 64 * 3 + 70, &mut th2, &mut th3, mode).unwrap();
    }
    let mut mean = vec![0; 1000];
    agm_static::<1100>(&arg[..1000], &limbs(1000, 11), &mut mean).unwrap();
    let mut constant = vec![0; 1060];
    ln2_static::<1100>(&mut constant).unwrap();
    pi_static::<1100>(&mut constant).unwrap();
}

#[test]
fn static_entries_leave_the_pool_unstarted() {
    // A static entry's depth is on its caller's stack.
    std::thread::Builder::new()
        .stack_size(1 << 30)
        .spawn(static_entries)
        .unwrap()
        .join()
        .unwrap();
    let build = || {
        rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .build_global()
    };
    assert!(
        build().is_ok(),
        "a static entry started rayon's global pool"
    );
    // The check's own check: a pool once started cannot be built.
    assert!(build().is_err());
}
