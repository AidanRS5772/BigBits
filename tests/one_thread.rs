//! `set_threads(1)`, the single-threaded mode: nothing is spawned and every call stays on its
//! caller. One test, in a process of its own (`cargo test --test one_thread`), as rayon's global
//! pool is fixed once a process.

use big_bits::utils::consts::{ln2_dyn, pi_dyn};
use big_bits::utils::mul::{
    batch_mul_dyn, fft_batch_mul, mul_buf, ntt_batch_mul_dyn, ntt_entry_dyn, Coef, Form,
};
use big_bits::utils::series::{bin_split_tree_at, pool_fork, Node, SplitCutoffs};
use big_bits::utils::trans::exp_dyn_entry;
use big_bits::utils::{in_section, set_threads, ThreadsError};
use std::thread::{self, ThreadId};

fn rand_vec(n: usize, seed: u64) -> Vec<u64> {
    let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut v: Vec<u64> = (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            x
        })
        .collect();
    v[n - 1] |= 1 << 63;
    v
}

// A tree node that records the threads its leaves ran on.
struct Seen {
    range: (u64, u64),
    threads: Vec<ThreadId>,
}

impl Node for Seen {
    type Ctx = ();
    fn fork<L, R>(cut: &SplitCutoffs, limbs: u64, terms: u64, l: L, r: R) -> (Self, Self)
    where
        L: FnOnce() -> Self + Send,
        R: FnOnce() -> Self + Send,
    {
        pool_fork(cut, limbs, terms, l, r)
    }
    fn leaf_limbs() -> u64 {
        0
    }
    fn limbs(_: &(), _: u64, _: u64) -> u64 {
        1
    }
    fn range(&self) -> (u64, u64) {
        self.range
    }
    fn merge(_: &(), mut l: Self, r: Self) -> Self {
        l.threads.extend(r.threads);
        Seen {
            range: (l.range.0, r.range.1),
            threads: l.threads,
        }
    }
    fn leaf(_: &(), a: u64, b: u64, _: bool) -> Self {
        Seen {
            range: (a, b),
            threads: vec![thread::current().id()],
        }
    }
    fn finalize(&self, _: &(), _: usize, _: &mut [u64]) -> bool {
        false
    }
}

#[test]
fn one_thread_stays_on_the_caller() {
    assert_eq!(set_threads(1), Ok(()));
    assert_eq!(rayon::current_num_threads(), 1);
    assert_eq!(
        rayon::current_thread_index(),
        Some(0),
        "the caller is the whole pool"
    );
    assert_eq!(set_threads(4), Err(ThreadsError { threads: 1 }));
    assert!(!in_section());

    // A tree free to split at every node is built here, leaf by leaf.
    let me = thread::current().id();
    let cut = SplitCutoffs {
        leaf_limbs: 0,
        leaf_terms: 1,
        par_limbs: 0,
        par_work: 0,
    };
    let t = bin_split_tree_at::<Seen>(&(), 0, 64, true, cut);
    assert_eq!((t.range, t.threads.len()), ((0, 64), 64));
    assert!(t.threads.iter().all(|&id| id == me));

    // The sections whose gates don't read the thread count, run in turn. The NTT's convolutions
    // and its transforms' splits, against schoolbook:
    for (l, s) in [(300, 300), (700, 650), (5000, 4000)] {
        let (a, b) = (rand_vec(l, 1), rand_vec(s, 2));
        let (mut want, mut got) = (vec![0; l + s], vec![0; l + s]);
        mul_buf(&a, &b, &mut want);
        ntt_entry_dyn(&a, &b, &mut got);
        assert_eq!(got, want, "ntt_entry_dyn {l}x{s}");
    }
    // The batch engines' stages, which are tasks on the pool past their gates and run in turn
    // here: a^2, a b and b^2 on shared transforms, against schoolbook.
    let triple = [
        Form::<2>::zero().with::<0, 0>(Coef::ONE),
        Form::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<1, 1>(Coef::ONE),
    ];
    let engines: [(
        &str,
        fn([&[u64]; 2], &[Form<2>; 3], [&mut [u64]; 3]) -> [bool; 3],
    ); 3] = [
        ("batch_mul_dyn", batch_mul_dyn),
        ("fft_batch_mul", fft_batch_mul),
        ("ntt_batch_mul_dyn", ntt_batch_mul_dyn),
    ];
    for l in [300, 2500] {
        let (a, b) = (rand_vec(l, 5), rand_vec(l, 6));
        let mut want = [vec![0; 2 * l], vec![0; 2 * l], vec![0; 2 * l]];
        mul_buf(&a, &a, &mut want[0]);
        mul_buf(&a, &b, &mut want[1]);
        mul_buf(&b, &b, &mut want[2]);
        for (name, engine) in engines {
            let mut got = [vec![1; 2 * l], vec![1; 2 * l], vec![1; 2 * l]];
            let [x, y, z] = &mut got;
            assert_eq!(
                engine([&a, &b], &triple, [x, y, z]),
                [false; 3],
                "{name} {l}"
            );
            assert_eq!(got, want, "{name} {l}");
        }
    }
    // The constants past their 1024-limb tables, where every build passes its parallel gate:
    // the series' top limbs are the table's.
    for (name, constant) in [("pi", pi_dyn as fn(&mut [u64])), ("ln 2", ln2_dyn)] {
        let (mut table, mut series) = (vec![0; 1024], vec![0; 1100]);
        constant(&mut table);
        constant(&mut series);
        assert_eq!(series[76..], table[..], "{name}");
    }
    // exp's chunks, against a pool of three with this thread outside it.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();
    for (l, m) in [(150, 0), (600, 40)] {
        let mut x = rand_vec(l, 3 + l as u64);
        x[l - 1] >>= 1;
        let (mut ser, mut par) = (vec![0; l], vec![0; l]);
        let zs = exp_dyn_entry(&x, m, &mut ser);
        let zp = pool.install(|| exp_dyn_entry(&x, m, &mut par));
        assert_eq!((zs, &ser), (zp, &par), "exp_dyn_entry l={l} m={m}");
    }
}
