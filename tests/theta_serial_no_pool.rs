#![cfg(feature = "std")]
//! Dynamic `theta_dyn_at` in non-threaded modes (`Serial`, `Parallel { threads: false }`,
//! `Levels`) and small `theta_dyn` below `theta.dyn_par_limbs` (as well as calm `exp_dyn` /
//! `ln_dyn`) must NOT initialize rayon's global thread pool, so a subsequent `set_threads(2)`
//! succeeds (`BUG-TRANS-02`).
//!
//! Rayon's global pool can only be initialized once per process, so this file is one test in its
//! own integration test process (`cargo test --test theta_serial_no_pool`).

use big_bits::tuning::k;
use big_bits::utils::set_threads;
use big_bits::utils::trans::{
    agm_dyn, exp_dyn, exp_dyn_entry, ln_dyn, ln_dyn_entry, theta_dyn, theta_dyn_at, ThetaMode,
};

fn bits(x: &[u64]) -> u64 {
    64 * x.len() as u64 - x.last().unwrap().leading_zeros() as u64
}

#[test]
fn theta_serial_and_small_leave_pool_unstarted() {
    let x = [0x9e37_79b9_7f4a_7c15u64, 0xd1b5_4a32_d192_ed03];
    let shift = bits(&x) + 3;

    // Non-threaded modes must never query rayon, even at frames wider than small cutoffs (still
    // well below FFT/NTT calm thresholds so inner multiplications stay serial).
    for mode in [
        ThetaMode::Serial,
        ThetaMode::Parallel { threads: false },
        ThetaMode::Levels { parallel: false },
        ThetaMode::Levels { parallel: true },
    ] {
        let (mut th2, mut th3) = ([0u64; 16], [0u64; 16]);
        let z = theta_dyn_at::<4>(&x, shift, &mut th2, &mut th3, mode);
        assert_eq!(z, 0);
        assert_eq!(th3[15], 1);
    }

    // Small `theta_dyn` (Auto mode) below `theta.dyn_par_limbs` must not query rayon.
    let small_w = k::theta::dyn_par_limbs().saturating_sub(2).clamp(1, 8);
    if small_w + 1 < k::theta::dyn_par_limbs() {
        let (mut th2, mut th3) = (vec![0u64; small_w], vec![0u64; small_w]);
        let z = theta_dyn::<4>(&x, shift, &mut th2, &mut th3);
        assert_eq!(z, 0);
        assert_eq!(th3[small_w - 1], 1);
    }

    // Width-1 plans (`T = 0`, `T = 1`) in `Auto` mode cannot use workers and must not query rayon.
    let (mut th2, mut th3) = ([0u64; 4], [0u64; 4]);
    theta_dyn::<0>(&x, shift, &mut th2, &mut th3);
    theta_dyn::<1>(&x, shift, &mut th2, &mut th3);

    // Calm `exp_dyn`, `exp_dyn_entry`, `ln_dyn`, `ln_dyn_entry`, and `agm_dyn` below
    // `dyn_chunk_par_work` (including multi-chunk inputs so `chunks_par` evaluates `n >= 2 &&
    // n * v < work` without querying rayon) must leave rayon unstarted.
    let mut out = [0u64; 4];
    exp_dyn(&x, -1, &mut out).unwrap();
    let frac = [0x9e37_79b9_7f4a_7c15u64, 0x31b5_4a32_d192_ed03];
    exp_dyn_entry(&frac, 0, &mut out);
    ln_dyn(&x, 0, &mut out).unwrap();
    ln_dyn_entry(&frac, 0, false, &mut out);
    agm_dyn(&x, &frac, &mut out);

    // If any of the calls above had queried `rayon::current_num_threads()` or spawned on the
    // global pool, `set_threads(2)` would return `Err(ThreadsError { .. })`.
    assert!(
        set_threads(2).is_ok(),
        "serial/small dynamic theta (or calm exp/ln) unexpectedly started rayon's global pool"
    );
    // Sanity check: once started, a second `set_threads` call must fail.
    assert!(set_threads(2).is_err());
}
