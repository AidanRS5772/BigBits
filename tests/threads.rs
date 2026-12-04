//! `set_threads` with several threads: the caller becomes a member of rayon's global pool. A
//! process can do that once, so this file is one test and runs in a process of its own
//! (`cargo test --test threads`). `tests/one_thread.rs` is the single-threaded mode.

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

// A tree node that records where its leaves ran.
struct Seen {
    range: (u64, u64),
    leaves: u64,
    nested: u64,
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
        Seen { range: (l.range.0, r.range.1), leaves: l.leaves + r.leaves, nested: l.nested + r.nested, threads: l.threads }
    }
    fn leaf(_: &(), a: u64, b: u64, _: bool) -> Self {
        Seen { range: (a, b), leaves: 1, nested: in_section() as u64, threads: vec![thread::current().id()] }
    }
    fn finalize(&self, _: &(), _: usize, _: &mut [u64]) -> bool {
        false
    }
}

#[test]
fn set_threads_makes_the_caller_a_member() {
    assert_eq!(set_threads(3), Ok(()));
    assert_eq!(rayon::current_num_threads(), 3);
    assert_eq!(rayon::current_thread_index(), Some(0), "the caller is the pool's first thread");
    // The pool starts once: a later call reports it and changes nothing.
    assert_eq!(set_threads(8), Err(ThreadsError { threads: 3 }));
    assert_eq!(rayon::current_num_threads(), 3);

    // A member's top level is a caller's, not a worker's: a tree there splits in parallel only
    // with par_work, and without it every leaf is built here, outside any section.
    assert!(!in_section());
    let me = thread::current().id();
    let cut = |par_work| SplitCutoffs { leaf_limbs: 0, leaf_terms: 1, par_limbs: 0, par_work };
    let t = bin_split_tree_at::<Seen>(&(), 0, 64, true, cut(u64::MAX));
    assert_eq!((t.range, t.leaves, t.nested), ((0, 64), 64, 0));
    assert!(t.threads.iter().all(|&id| id == me));
    let t = bin_split_tree_at::<Seen>(&(), 0, 64, true, cut(0));
    assert_eq!((t.leaves, t.nested), (64, 64));
    assert!(!in_section());

    // Parallel sections started by a member give the results they give anyone. The NTT's three
    // convolutions against schoolbook:
    let (a, b) = (rand_vec(700, 1), rand_vec(650, 2));
    let (mut want, mut got) = (vec![0; 1350], vec![0; 1350]);
    mul_buf(&a, &b, &mut want);
    ntt_entry_dyn(&a, &b, &mut got);
    assert_eq!(got, want);
    // The batch engines' stages (each a branch of a section, the member taking tasks with its
    // helpers): a^2, a b and b^2 on shared transforms, against schoolbook, and the member still
    // at its top level afterwards.
    let triple = [
        Form::<2>::zero().with::<0, 0>(Coef::ONE),
        Form::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<1, 1>(Coef::ONE),
    ];
    let engines: [(&str, fn([&[u64]; 2], &[Form<2>; 3], [&mut [u64]; 3]) -> [bool; 3]); 3] =
        [("batch_mul_dyn", batch_mul_dyn), ("fft_batch_mul", fft_batch_mul), ("ntt_batch_mul_dyn", ntt_batch_mul_dyn)];
    for l in [300, 2500] {
        let (a, b) = (rand_vec(l, 5), rand_vec(l, 6));
        let mut want = [vec![0; 2 * l], vec![0; 2 * l], vec![0; 2 * l]];
        mul_buf(&a, &a, &mut want[0]);
        mul_buf(&a, &b, &mut want[1]);
        mul_buf(&b, &b, &mut want[2]);
        for (name, engine) in engines {
            let mut got = [vec![1; 2 * l], vec![1; 2 * l], vec![1; 2 * l]];
            let [x, y, z] = &mut got;
            assert_eq!(engine([&a, &b], &triple, [x, y, z]), [false; 3], "{name} {l}");
            assert_eq!(got, want, "{name} {l}");
            assert!(!in_section(), "{name} {l}: a stage's mark outlived it");
        }
    }
    // exp's chunks, which combine in the serial loop's order, against a one-thread pool:
    let one = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    for (l, m) in [(150, 0), (300, 1), (600, 40)] {
        let mut x = rand_vec(l, 3 + l as u64);
        x[l - 1] >>= 1;
        let (mut par, mut ser) = (vec![0; l], vec![0; l]);
        let zp = exp_dyn_entry(&x, m, &mut par);
        let zs = one.install(|| exp_dyn_entry(&x, m, &mut ser));
        assert_eq!((zp, &par), (zs, &ser), "exp_dyn_entry l={l} m={m}");
    }
}
