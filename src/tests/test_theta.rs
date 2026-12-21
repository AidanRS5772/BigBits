use super::{mul_ref, rand_nonzero_vec};
use crate::utils::trans::{
    theta_dyn, theta_dyn_at, theta_dyn_flow_scoped, theta_plan, theta_static, theta_static_at,
    verify_slot_pool_concurrent_aliasing_and_reuse, ThetaMode,
};
use crate::utils::utils::{add_buf, buf_len, cmp_buf, sub_buf, trim_lz};
use crate::utils::CapacityError;
use std::cell::Cell;
use std::cmp::Ordering;
use std::f64::consts::{LN_2, PI};

fn bits(x: &[u64]) -> u64 {
    x.last()
        .map_or(0, |&top| 64 * x.len() as u64 - top.leading_zeros() as u64)
}

// floor(x 2^-lo) mod 2^64.
fn window(x: &[u64], lo: i64) -> u64 {
    let get = |i: i64| {
        usize::try_from(i)
            .ok()
            .and_then(|i| x.get(i))
            .map_or(0, |&l| l as u128)
    };
    let l = lo.div_euclid(64);
    ((get(l + 1) << 64 | get(l)) >> lo.rem_euclid(64)) as u64
}

// floor(a b 2^-64w) for w-limb fractions a and b, by schoolbook.
fn fmul(a: &[u64], b: &[u64], w: usize) -> Vec<u64> {
    let p = mul_ref(&a[..buf_len(a)], &b[..buf_len(b)]);
    (0..w).map(|i| p.get(w + i).copied().unwrap_or(0)).collect()
}

// q^e for a w-limb fraction q by binary powering, each product cut to w limbs.
fn fpow(q: &[u64], e: u64, w: usize) -> Vec<u64> {
    let mut p = q.to_vec();
    for i in (0..63 - e.leading_zeros()).rev() {
        p = fmul(&p, &p, w);
        if e >> i & 1 == 1 {
            p = fmul(&p, q, w);
        }
    }
    p
}

// (th2, th3, z) as theta_dyn defines them, from sums in one absolute frame of w fraction limbs,
// two or more past both outputs. Each power comes from binary powering, not theta's recurrence.
fn theta_oracle(
    x: &[u64],
    shift: u64,
    terms: usize,
    w2: usize,
    w3: usize,
) -> (Vec<u64>, Vec<u64>, usize) {
    let z = ((shift - bits(x) - 2) / 64) as usize;
    let w = (w3 + 2).max(z + w2 + 3);
    let q: Vec<u64> = (0..w)
        .map(|i| window(x, 64 * i as i64 + shift as i64 - 64 * w as i64))
        .collect();
    let (mut s2, mut s3) = (vec![0; w + 1], vec![0; w + 1]);
    for n in 1..=2 * terms as u64 + 1 {
        let p = fpow(&q, n * n, w);
        if buf_len(&p) == 0 {
            break;
        }
        let s = if n % 2 == 1 { &mut s2 } else { &mut s3 };
        add_buf(s, &p);
        add_buf(s, &p);
    }
    s3[w] += 1;
    (s2[w - z - w2..w - z].to_vec(), s3[w + 1 - w3..].to_vec(), z)
}

fn assert_within_unit(got: &[u64], want: &[u64], what: &str) {
    let (hi, lo) = match cmp_buf(got, want) {
        Ordering::Less => (want, got),
        _ => (got, want),
    };
    let mut diff = hi.to_vec();
    sub_buf(&mut diff, lo);
    trim_lz(&mut diff);
    assert!(
        diff.len() <= 1 && diff.first().map_or(true, |&d| d <= 1),
        "{what}: diff={diff:?}"
    );
}

type ThetaFn<'a> = &'a dyn Fn(&[u64], u64, usize, &mut [u64], &mut [u64], ThetaMode) -> usize;

const MODES: [ThetaMode; 6] = [
    ThetaMode::Auto,
    ThetaMode::Serial,
    ThetaMode::Parallel { threads: false },
    ThetaMode::Parallel { threads: true },
    ThetaMode::Levels { parallel: false },
    ThetaMode::Levels { parallel: true },
];

// theta_dyn_at at T = terms, for the T these tests use.
fn theta_dyn_terms(
    x: &[u64],
    shift: u64,
    terms: usize,
    th2: &mut [u64],
    th3: &mut [u64],
    mode: ThetaMode,
) -> usize {
    macro_rules! at {
        ($($t:literal)*) => {
            match terms {
                $($t => theta_dyn_at::<$t>(x, shift, th2, th3, mode),)*
                _ => panic!("no plan instantiated for T = {terms}"),
            }
        };
    }
    at!(0 1 2 3 7 10 16)
}

// theta_static_at::<N, T> at T = terms; its plans must fit THETA_STATIC_SLOTS.
fn theta_static_terms<const N: usize>(
    x: &[u64],
    shift: u64,
    terms: usize,
    th2: &mut [u64],
    th3: &mut [u64],
    mode: ThetaMode,
) -> Result<usize, CapacityError> {
    macro_rules! at {
        ($($t:literal)*) => {
            match terms {
                $($t => theta_static_at::<N, $t>(x, shift, th2, th3, mode),)*
                _ => panic!("no plan instantiated for T = {terms}"),
            }
        };
    }
    at!(0 1 2 3 6)
}

// theta at q = x 2^-(bits(x) + l) against the oracle in every mode; exact demands bit-identical
// outputs. The parallel plan must give the same bits threaded or in order. Either plan a level
// a batch (dynamic; the static entry runs it op by op) is held to the oracle alone: its products
// are the batch's windows.
fn check(theta: ThetaFn, x: &[u64], l: u64, terms: usize, w2: usize, w3: usize, exact: bool) {
    let shift = bits(x) + l;
    let (want2, want3, wz) = theta_oracle(x, shift, terms, w2, w3);
    let mut parallel: Option<(Vec<u64>, Vec<u64>)> = None;
    for mode in MODES {
        let (mut th2, mut th3) = (vec![0; w2], vec![0; w3]);
        let z = theta(x, shift, terms, &mut th2, &mut th3, mode);
        let what = format!(
            "x.len()={} l={l} terms={terms} w2={w2} w3={w3} {mode:?}",
            x.len()
        );
        assert_eq!(z, wz, "z {what}");
        if exact {
            assert_eq!(th2, want2, "th2 {what}");
            assert_eq!(th3, want3, "th3 {what}");
        } else {
            assert_within_unit(&th2, &want2, &format!("th2 {what}"));
            assert_within_unit(&th3, &want3, &format!("th3 {what}"));
        }
        if let ThetaMode::Parallel { .. } = mode {
            let got = (th2, th3);
            assert_eq!(
                parallel.get_or_insert_with(|| got.clone()),
                &got,
                "threads {what}"
            );
        }
    }
}

const LS: [u64; 11] = [2, 3, 63, 64, 65, 66, 127, 128, 129, 130, 1000];

// x shorter and longer than both frames, at every l in LS, with terms both capped by T and by
// the frames (16 at small l), and outputs of very different lengths, so a value's width follows
// the wider of the terms it feeds.
fn theta_random(theta: ThetaFn, ws: &[(usize, usize)], mut seed: u64) {
    for &l in &LS {
        for terms in [0, 1, 2, 3, 7, 16] {
            for &(w2, w3) in ws {
                for xl in [1, w2.max(w3) + 3] {
                    let x = rand_nonzero_vec(xl, seed);
                    seed += 1;
                    check(theta, &x, l, terms, w2, w3, false);
                }
            }
        }
    }
}

#[test]
fn test_theta_dyn_random() {
    let ws = [(1, 1), (2, 5), (5, 2), (17, 17), (40, 3), (3, 40)];
    theta_random(&theta_dyn_terms, &ws, 1);
}

// q a power of two makes every power and product exact (u = 1/2, so each product
// renormalizes), and the terms' single bits never carry.
#[test]
fn test_theta_dyn_exact_powers_of_two() {
    for k in [0, 1, 37, 63] {
        for &l in &LS {
            for x in [vec![1u64 << k], vec![0, 0, 1u64 << k]] {
                for (w2, w3) in [(1, 1), (3, 7), (9, 2)] {
                    check(&theta_dyn_terms, &x, l, 16, w2, w3, true);
                }
            }
        }
    }
}

// u just below 1 (all ones) and sparse u just above 1/2.
#[test]
fn test_theta_dyn_sparse_and_all_ones() {
    let xs = [
        vec![u64::MAX; 4],
        vec![1, 0, 0, 1 << 63],
        vec![1, 1 << 63],
        vec![u64::MAX, 0, 0, 1],
    ];
    for x in &xs {
        for &l in &LS {
            for (w2, w3) in [(1, 1), (4, 4), (12, 3)] {
                check(&theta_dyn_terms, x, l, 16, w2, w3, false);
            }
        }
    }
}

// Past `mul_floors.dyn_partial_mul` and `mul_floors.static_partial_sqr`, so the guarded high products and
// the transforms run, and past theta.dyn_par_limbs, so Auto takes the threaded parallel plan: l
// for N = 3 (p / (4 (N + 1)²)), and a small l capped by the frame.
#[test]
fn test_theta_dyn_large() {
    let x = rand_nonzero_vec(702, 7000);
    check(&theta_dyn_terms, &x, 2800, 3, 700, 700, false);
    check(&theta_dyn_terms, &x, 700, 16, 700, 650, false);
}

// On a one-thread pool the threaded plan still runs (its tasks in turn) and gives the same bits.
#[test]
fn test_theta_dyn_one_thread_pool() {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool.install(|| {
        let x = rand_nonzero_vec(40, 7100);
        for terms in [1, 3, 16] {
            check(&theta_dyn_terms, &x, 130, terms, 37, 40, false);
        }
    });
}

fn theta_static_cases<const N: usize>(seed: u64) {
    let theta = |x: &[u64], s, t, a: &mut [u64], b: &mut [u64], m| {
        theta_static_terms::<N>(x, s, t, a, b, m).expect("within N")
    };
    let ws = [(N - 2, N - 1), (1, N - 1), (N - 2, 1), (1, 1)];
    let mut seed = seed;
    for l in [2, 65, 130, 16 * N as u64] {
        for terms in [1, 3, 6] {
            for &(w2, w3) in &ws {
                for xl in [1, N + 3] {
                    let x = rand_nonzero_vec(xl, seed);
                    seed += 1;
                    check(&theta, &x, l, terms, w2, w3, false);
                }
            }
        }
    }
    // One limb past the bound through either output.
    let x = rand_nonzero_vec(3, seed);
    for (w2, w3) in [(N - 1, 1), (1, N)] {
        let (mut th2, mut th3) = (vec![0xAA; w2], vec![0xAA; w3]);
        let r = theta_static::<N, 3>(&x, bits(&x) + 70, &mut th2, &mut th3);
        assert_eq!(r, Err(CapacityError { min_n: N + 1 }));
        assert!(th2.iter().chain(&th3).all(|&l| l == 0xAA));
    }
}

#[test]
fn test_theta_static() {
    theta_static_cases::<4>(100);
    theta_static_cases::<8>(200);
    theta_static_cases::<16>(300);
    theta_static_cases::<64>(400);
    theta_static_cases::<400>(500);
}

#[test]
fn test_theta_static_large() {
    let theta = |x: &[u64], s, t, a: &mut [u64], b: &mut [u64], m| {
        theta_static_terms::<702>(x, s, t, a, b, m).expect("within N")
    };
    let x = rand_nonzero_vec(702, 7001);
    check(&theta, &x, 2800, 3, 700, 700, false);
}

// ln(1/q) = π / (4 AGM(θ2², θ3²)) in f64, independent of the oracle's formula: checks the
// identity and the outputs' scaling (θ2's factor 2 and z, θ3's integer limb).
#[test]
fn test_theta_agm_identity() {
    let mut seed = 900;
    for l in [2, 3, 5, 10, 31, 64, 65, 100, 200, 400] {
        for xl in 1..=3 {
            let x = rand_nonzero_vec(xl, seed);
            seed += 1;
            let shift = bits(&x) + l;
            let (mut th2, mut th3) = ([0; 3], [0; 2]);
            let z = theta_dyn::<10>(&x, shift, &mut th2, &mut th3);
            let b64 = 2f64.powi(-64);
            let t2 = (th2[2] as f64 + th2[1] as f64 * b64) * 2f64.powi(-64 * (z as i32 + 1));
            let t3 = th3[1] as f64 + th3[0] as f64 * b64;
            let (mut a, mut b) = (t2 * t2, t3 * t3);
            for _ in 0..64 {
                (a, b) = ((a + b) / 2.0, (a * b).sqrt());
            }
            let xm = x[xl - 1] as f64 + if xl > 1 { x[xl - 2] as f64 * b64 } else { 0.0 };
            let want = (shift as f64 - 64.0 * (xl - 1) as f64) * LN_2 - xm.ln();
            let got = PI / (4.0 * a);
            assert!(
                (got - want).abs() <= 1e-12 * want,
                "l={l} xl={xl}: {got} vs {want}"
            );
        }
    }
}

#[test]
#[should_panic]
fn test_theta_q_at_least_quarter_panics() {
    theta_dyn::<3>(&[1], 2, &mut [0; 2], &mut [0; 2]);
}

#[test]
#[should_panic]
fn test_theta_untrimmed_x_panics() {
    theta_dyn::<3>(&[1, 0], 200, &mut [0; 2], &mut [0; 2]);
}

// `theta_plan` must query `cpus()` lazily — only when `Parallel { threads: true }` or `Auto`
// actually needs a worker count (`BUG-TRANS-02`).
#[test]
fn test_theta_plan_lazy_cpus() {
    let assert_not_called = |run: &dyn Fn(&dyn Fn() -> usize) -> Option<usize>, what: &str| {
        let called = Cell::new(false);
        let workers = run(&|| {
            called.set(true);
            8
        });
        assert!(!called.get(), "{what}: cpus() must not be called");
        assert_eq!(workers, None, "{what}: expected no workers");
    };

    assert_not_called(
        &|c| theta_plan::<4>(ThetaMode::Serial, 1024, 64, true, c).1,
        "Serial above cutoff",
    );
    assert_not_called(
        &|c| theta_plan::<4>(ThetaMode::Levels { parallel: false }, 1024, 64, true, c).1,
        "Levels(serial)",
    );
    assert_not_called(
        &|c| theta_plan::<4>(ThetaMode::Levels { parallel: true }, 1024, 64, true, c).1,
        "Levels(parallel)",
    );
    assert_not_called(
        &|c| theta_plan::<4>(ThetaMode::Parallel { threads: false }, 1024, 64, true, c).1,
        "Parallel(threads=false)",
    );
    assert_not_called(
        &|c| theta_plan::<4>(ThetaMode::Auto, 63, 64, true, c).1,
        "Auto below cutoff",
    );
    assert_not_called(
        &|c| theta_plan::<4>(ThetaMode::Auto, 1024, 64, false, c).1,
        "Auto when !fits",
    );
    // Width-1 plans (T = 0, T = 1) never use workers even above cutoff.
    assert_not_called(
        &|c| theta_plan::<0>(ThetaMode::Auto, 1024, 64, true, c).1,
        "Auto T=0 width 1",
    );
    assert_not_called(
        &|c| theta_plan::<1>(ThetaMode::Auto, 1024, 64, true, c).1,
        "Auto T=1 width 1",
    );

    // Arms that DO need a thread count:
    let called = Cell::new(false);
    let (p, w) = theta_plan::<4>(ThetaMode::Parallel { threads: true }, 4, 64, true, || {
        called.set(true);
        4
    });
    assert!(called.get(), "Parallel(threads=true) must query cpus()");
    assert_eq!(w, Some(4usize.min(p.width).max(2)));

    let called = Cell::new(false);
    let (p, w) = theta_plan::<4>(ThetaMode::Auto, 64, 64, true, || {
        called.set(true);
        4
    });
    assert!(
        called.get(),
        "Auto at cutoff with width > 1 must query cpus()"
    );
    assert_eq!(w, Some(4usize.min(p.width)));

    let called = Cell::new(false);
    let (_, w) = theta_plan::<4>(ThetaMode::Auto, 64, 64, true, || {
        called.set(true);
        1
    });
    assert!(called.get());
    assert_eq!(w, None, "Auto with 1 thread runs serially");
}

// Exercises `SlotPool` + `Flow` + `Job::run` + `Flow::complete` across `T = 0` (`v == 0` alone),
// `T = 1` (squares `o.a == o.b` and shared operand reads), and `T = 4` (concurrent multi-consumer
// sibling DAG slots and slot reuse) via `std::thread::scope` (avoiding `crossbeam-epoch`'s known
// Stacked Borrows limitation in Rayon) alongside `theta_dyn_at` in `Parallel { threads: false }`,
// `Serial`, `Auto`, and `Levels`. Passes Miri under Stacked Borrows, Strict Provenance, and Tree
// Borrows (both with and without `debug_assertions`).
#[test]
fn test_theta_slot_pool_miri_t0_t1_t4() {
    fn run_t<const T: usize>(x: &[u64], l: u64, w2: usize, w3: usize, exact: bool) {
        let shift = bits(x) + l;
        let (want2, want3, wz) = theta_oracle(x, shift, T, w2, w3);
        let (mut par_f2, mut par_f3) = (vec![0u64; w2], vec![0u64; w3]);
        let z_par_f = theta_dyn_at::<T>(
            x,
            shift,
            &mut par_f2,
            &mut par_f3,
            ThetaMode::Parallel { threads: false },
        );
        assert_eq!(z_par_f, wz);

        // Multi-threaded `SlotPool` + `Flow` across minimal (`p.slots`, `workers = 1`),
        // 2-worker, and 4-worker slot budgets.
        for workers in [1usize, 2, 4] {
            let (mut th2, mut th3) = (vec![0u64; w2], vec![0u64; w3]);
            let z = theta_dyn_flow_scoped::<T>(x, shift, &mut th2, &mut th3, workers);
            assert_eq!(z, wz);
            assert_eq!(
                th2, par_f2,
                "T={T} l={l} w={workers}: scoped SlotPool vs serial parallel th2"
            );
            assert_eq!(
                th3, par_f3,
                "T={T} l={l} w={workers}: scoped SlotPool vs serial parallel th3"
            );
            if exact {
                assert_eq!(th2, want2, "T={T} l={l}: exact th2");
                assert_eq!(th3, want3, "T={T} l={l}: exact th3");
            } else {
                assert_within_unit(&th2, &want2, &format!("T={T} l={l} th2"));
                assert_within_unit(&th3, &want3, &format!("T={T} l={l} th3"));
            }
        }

        // Also check non-threaded dynamic modes on the same small shapes.
        for mode in [
            ThetaMode::Serial,
            ThetaMode::Auto,
            ThetaMode::Levels { parallel: false },
            ThetaMode::Levels { parallel: true },
        ] {
            let (mut th2, mut th3) = (vec![0u64; w2], vec![0u64; w3]);
            let z = theta_dyn_at::<T>(x, shift, &mut th2, &mut th3, mode);
            assert_eq!(z, wz);
            if exact {
                assert_eq!(th2, want2);
                assert_eq!(th3, want3);
            } else {
                assert_within_unit(&th2, &want2, &format!("T={T} l={l} {mode:?} th2"));
                assert_within_unit(&th3, &want3, &format!("T={T} l={l} {mode:?} th3"));
            }
        }
    }

    let cases: [(&[u64], u64, usize, usize, bool); 3] = [
        (&[1u64 << 63], 2, 2, 2, true),
        (
            &[0x9e37_79b9_7f4a_7c15, 0xd1b5_4a32_d192_ed03],
            3,
            3,
            4,
            false,
        ),
        // High `l` prunes late terms (`t.w[v] == 0`), testing `Flow::dispatch`/`pop` skipping.
        (&[0xfeed_face_cafe_babe], 129, 2, 2, false),
    ];
    for &(x, l, w2, w3, exact) in &cases {
        run_t::<0>(x, l, w2, w3, exact);
        run_t::<1>(x, l, w2, w3, exact);
        run_t::<4>(x, l, w2, w3, exact);
    }
}

// Exercises `theta_dyn_at::<0>`, `theta_dyn_at::<1>`, and `theta_dyn_at::<4>` end-to-end through
// `theta_flow_dyn` (`rayon::scope`) in `ThetaMode::Parallel { threads: true }` vs `false`.
// Under Miri, verify with `MIRIFLAGS="-Zmiri-tree-borrows -Zmiri-ignore-leaks"` (upstream
// `crossbeam-epoch 0.9.18` inside rayon trips Stacked Borrows and leaks deferred epoch bags).
#[test]
fn test_theta_dyn_rayon_slot_pool_t0_t1_t4() {
    fn run_t<const T: usize>(x: &[u64], l: u64, w2: usize, w3: usize, exact: bool) {
        let shift = bits(x) + l;
        let (want2, want3, wz) = theta_oracle(x, shift, T, w2, w3);
        let (mut par_t2, mut par_t3) = (vec![0u64; w2], vec![0u64; w3]);
        let z_par_t = theta_dyn_at::<T>(
            x,
            shift,
            &mut par_t2,
            &mut par_t3,
            ThetaMode::Parallel { threads: true },
        );
        let (mut par_f2, mut par_f3) = (vec![0u64; w2], vec![0u64; w3]);
        let z_par_f = theta_dyn_at::<T>(
            x,
            shift,
            &mut par_f2,
            &mut par_f3,
            ThetaMode::Parallel { threads: false },
        );
        assert_eq!(z_par_t, wz);
        assert_eq!(z_par_f, wz);
        assert_eq!(
            par_t2, par_f2,
            "T={T} l={l}: threaded vs serial parallel plan th2"
        );
        assert_eq!(
            par_t3, par_f3,
            "T={T} l={l}: threaded vs serial parallel plan th3"
        );
        if exact {
            assert_eq!(par_t2, want2, "T={T} l={l}: exact th2");
            assert_eq!(par_t3, want3, "T={T} l={l}: exact th3");
        } else {
            assert_within_unit(&par_t2, &want2, &format!("T={T} l={l} th2"));
            assert_within_unit(&par_t3, &want3, &format!("T={T} l={l} th3"));
        }
    }

    let pool2 = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    let cases: [(&[u64], u64, usize, usize, bool); 3] = [
        (&[1u64 << 63], 2, 2, 2, true),
        (
            &[0x9e37_79b9_7f4a_7c15, 0xd1b5_4a32_d192_ed03],
            3,
            3,
            4,
            false,
        ),
        (&[0xfeed_face_cafe_babe], 129, 2, 2, false),
    ];
    pool2.install(|| {
        for &(x, l, w2, w3, exact) in &cases {
            run_t::<0>(x, l, w2, w3, exact);
            run_t::<1>(x, l, w2, w3, exact);
            run_t::<4>(x, l, w2, w3, exact);
        }
    });

    // Under native builds, also stress `SlotPool` with 4 and 8 rayon threads across T = 4, 10, 16.
    #[cfg(not(miri))]
    {
        let pool4 = rayon::ThreadPoolBuilder::new()
            .num_threads(4)
            .build()
            .unwrap();
        let x = rand_nonzero_vec(12, 0x74e7_a004);
        pool4.install(|| {
            for iter in 0..8 {
                let l = 2 + (iter % 4) as u64;
                run_t::<4>(&x, l, 10, 11, false);
                run_t::<10>(&x, l, 10, 11, false);
            }
        });
        let pool8 = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .unwrap();
        pool8.install(|| {
            for l in [2u64, 3, 5] {
                run_t::<16>(&x, l, 12, 13, false);
            }
        });
    }
}

// Barrier-synchronized test guaranteeing simultaneous multi-thread `SlotPool::get_ref` +
// same-thread duplicate `get_ref` (square) + concurrent disjoint `SlotPool::get` + slot reuse +
// `&mut [u64]` function-parameter protector survival under Miri (Stacked & Tree Borrows).
#[test]
fn test_slot_pool_barrier_concurrent_aliasing_and_reuse() {
    let mut backing = vec![0u64; 3 * 4];
    verify_slot_pool_concurrent_aliasing_and_reuse(&mut backing, 4);
}

// Fast Miri-friendly static theta check (covers `StaticScratch::get_splits_uninit` + `init_zero`
// for `T = 0, 1, 4` across all static modes and exact `N == min_n` bounds, including with
// `debug_assertions=off`).
#[test]
fn test_theta_static_miri_small() {
    fn run_t<const N: usize, const T: usize>(x: &[u64], l: u64, w2: usize, w3: usize) {
        let shift = bits(x) + l;
        let (want2, want3, wz) = theta_oracle(x, shift, T, w2, w3);
        for mode in [
            ThetaMode::Auto,
            ThetaMode::Serial,
            ThetaMode::Parallel { threads: false },
            ThetaMode::Parallel { threads: true },
        ] {
            let (mut th2, mut th3) = (vec![0u64; w2], vec![0u64; w3]);
            let z = theta_static_at::<N, T>(x, shift, &mut th2, &mut th3, mode).unwrap();
            assert_eq!(z, wz);
            assert_within_unit(
                &th2,
                &want2,
                &format!("static N={N} T={T} l={l} {mode:?} th2"),
            );
            assert_within_unit(
                &th3,
                &want3,
                &format!("static N={N} T={T} l={l} {mode:?} th3"),
            );
        }
    }

    let x = [0x9e37_79b9_7f4a_7c15u64, 0xd1b5_4a32_d192_ed03];
    for l in [2u64, 3, 65] {
        run_t::<8, 0>(&x, l, 2, 2);
        run_t::<8, 1>(&x, l, 3, 3);
        run_t::<8, 4>(&x, l, 3, 4);
    }
    // Exact `N == min_n` boundaries: `(w2 + 2).max(w3 + 1) == N`.
    for l in [2u64, 64, 65, 1000] {
        run_t::<4, 0>(&x, l, 2, 3);
        run_t::<4, 1>(&x, l, 1, 3);
        run_t::<4, 4>(&x, l, 2, 1);
    }
}

// Verifies `OPT-TRANS-14`:
// 1. Under `ThetaMode::Auto`, 1-thread execution falls back to the least-work `SERIAL` plan
//    (even when `g >= dyn_par_limbs`), while `ThetaMode::Parallel { threads: false }` keeps the
//    `PARALLEL` plan so bit-identity tests remain exact.
// 2. `theta.dyn_levels_limbs` gates `Theta::levels` under `ThetaMode::Auto`: below the cutoff it
//    matches `ThetaMode::Serial` bit-for-bit, above the cutoff (and past `batch_floored`) it
//    matches `ThetaMode::Levels { parallel: false }` bit-for-bit, and every cutoff agrees within
//    1 unit across `{0, 128, 480, usize::MAX}`.
#[test]
fn test_theta_auto_one_thread_serial_and_levels_cutoff() {
    use crate::utils::mul::batch_floored;
    use crate::utils::trans::theta_dyn_levels_for_test;

    // Plan selection checks for T = 6 and T = 10 (where SERIAL and PARALLEL are distinct plans).
    fn check_plans<const T: usize>() {
        let (ser_p, ser_w) = theta_plan::<T>(ThetaMode::Serial, 1024, 64, true, || {
            panic!("Serial must not query cpus()")
        });
        let (par_f_p, par_f_w) = theta_plan::<T>(
            ThetaMode::Parallel { threads: false },
            1024,
            64,
            true,
            || panic!("Parallel(threads=false) must not query cpus()"),
        );
        assert_eq!(ser_w, None);
        assert_eq!(par_f_w, None);
        assert!(
            !core::ptr::eq(ser_p, par_f_p),
            "T={T}: expected distinct SERIAL and PARALLEL plans"
        );

        let (auto_1_p, auto_1_w) = theta_plan::<T>(ThetaMode::Auto, 1024, 64, true, || 1);
        assert_eq!(auto_1_w, None);
        assert!(
            core::ptr::eq(auto_1_p, ser_p),
            "T={T}: Auto on 1 thread must select SERIAL plan"
        );

        let (auto_4_p, auto_4_w) = theta_plan::<T>(ThetaMode::Auto, 1024, 64, true, || 4);
        assert_eq!(auto_4_w, Some(4usize.min(par_f_p.width)));
        assert!(
            core::ptr::eq(auto_4_p, par_f_p),
            "T={T}: Auto on 4 threads above cutoff must select PARALLEL plan"
        );
    }
    check_plans::<6>();
    check_plans::<10>();

    // End-to-end `dyn_levels_limbs` checks on a 1-thread pool across `{0, 128, 480, usize::MAX}`.
    let pool1 = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .unwrap();
    pool1.install(|| {
        fn check_cutoffs<const T: usize>(w: usize, seed: u64) {
            let x = rand_nonzero_vec(w, seed);
            let lead = (64 * w as u64 / (4 * (T as u64 + 1) * (T as u64 + 1))).max(2);
            let shift = bits(&x) + lead;
            let (mut ser2, mut ser3) = (vec![0u64; w], vec![0u64; w + 1]);
            let z_ser = theta_dyn_at::<T>(&x, shift, &mut ser2, &mut ser3, ThetaMode::Serial);
            let (mut lvl2, mut lvl3) = (vec![0u64; w], vec![0u64; w + 1]);
            let z_lvl = theta_dyn_at::<T>(
                &x,
                shift,
                &mut lvl2,
                &mut lvl3,
                ThetaMode::Levels { parallel: false },
            );
            assert_eq!(z_ser, z_lvl);
            assert_within_unit(&lvl2, &ser2, &format!("T={T} w={w} levels vs serial th2"));
            assert_within_unit(&lvl3, &ser3, &format!("T={T} w={w} levels vs serial th3"));

            // `wq` for `term 1` is `w + 2` (or `w + 1` when `(lead - 1) % 64 == 63`).
            let z_q = ((lead - 2) / 64) as usize;
            let zn1 = ((lead as u128 - 1 - 64 * z_q as u128) / 64) as usize;
            let wq = (w + 1) - zn1 + 1;

            for &cutoff in &[0usize, 128, 480, usize::MAX] {
                let (mut g2, mut g3) = (vec![0u64; w], vec![0u64; w + 1]);
                let z = theta_dyn_levels_for_test::<T>(
                    &x,
                    shift,
                    &mut g2,
                    &mut g3,
                    ThetaMode::Auto,
                    cutoff,
                );
                assert_eq!(z, z_ser);
                let expect_levels = wq >= cutoff && !batch_floored(wq, 2, 5);
                if expect_levels {
                    assert_eq!(g2, lvl2, "T={T} w={w} cut={cutoff}: expected levels th2");
                    assert_eq!(g3, lvl3, "T={T} w={w} cut={cutoff}: expected levels th3");
                } else {
                    assert_eq!(g2, ser2, "T={T} w={w} cut={cutoff}: expected serial th2");
                    assert_eq!(g3, ser3, "T={T} w={w} cut={cutoff}: expected serial th3");
                }
            }
        }

        for (i, w) in [40usize, 160, 300, 512].into_iter().enumerate() {
            check_cutoffs::<6>(w, 0x14_0000 + i as u64);
            if w <= 300 {
                check_cutoffs::<10>(w, 0x14_1000 + i as u64);
            }
        }
    });
}
