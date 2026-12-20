#![cfg(feature = "std")]
//! Serial `pi_build` (`par == false`, below `consts.dyn_pi_par`) stays off rayon completely and
//! leaves rayon's global pool unstarted, so `set_threads(2)` still succeeds afterward.
//!
//! Because rayon's global pool is initialized once per process, this test runs in its own binary
//! (`cargo test --test pi_serial_no_pool`).

use big_bits::utils::consts::consts::{pi_build, pi_dyn};
use big_bits::utils::set_threads;

#[test]
fn pi_serial_build_leaves_pool_unstarted() {
    let mut node = None;
    let mut buf = Vec::new();

    // Cold serial build well below `consts.dyn_pi_par` (104 limbs).
    pi_build(&mut node, &mut buf, 16);
    assert_eq!(buf.len(), 16);
    let mut want = vec![0u64; 15];
    pi_dyn(&mut want);
    assert_eq!(&buf[1..], &want[..]);

    // Serial extension of the cached node, still below `consts.dyn_pi_par`.
    pi_build(&mut node, &mut buf, 32);
    assert_eq!(buf.len(), 32);
    let mut want2 = vec![0u64; 31];
    pi_dyn(&mut want2);
    assert_eq!(&buf[1..], &want2[..]);

    // Proves neither `pi_build` (serial) nor `pi_dyn` (table hit) initialized rayon's global pool.
    assert!(
        set_threads(2).is_ok(),
        "serial pi_build initialized rayon's global pool"
    );
    // Sanity check on the check itself: a started pool cannot be configured again.
    assert!(set_threads(2).is_err());
}
