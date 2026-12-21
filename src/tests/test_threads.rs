// The pool's interface in utils/mod.rs: join's one-thread rule, and what counts as nested in a
// parallel section. set_threads fixes rayon's global pool for the whole process, so it has a
// process of its own for each mode: tests/threads.rs and tests/one_thread.rs.
use crate::utils::series::{bin_split_tree_at, pool_fork, Node, SplitCutoffs};
use crate::utils::{in_section, join, join_at, nested, section};
use std::thread;

// A tree node that only counts its leaves, and those that ran nested in a section.
struct Seen {
    range: (u64, u64),
    leaves: u64,
    nested: u64,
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
    fn merge(_: &(), l: Self, r: Self) -> Self {
        Seen {
            range: (l.range.0, r.range.1),
            leaves: l.leaves + r.leaves,
            nested: l.nested + r.nested,
        }
    }
    fn leaf(_: &(), a: u64, b: u64, _: bool) -> Self {
        Seen {
            range: (a, b),
            leaves: 1,
            nested: in_section() as u64,
        }
    }
    fn finalize(&self, _: &(), _: usize, _: &mut [u64]) -> bool {
        false
    }
}

// A test thread is a caller outside the pool, where rayon's own join would run both branches on
// pool threads and block. On a pool of one thread they must stay here.
#[test]
fn test_join_on_one_thread_stays_on_the_caller() {
    let me = thread::current().id();
    let ids = join_at(1, || thread::current().id(), || thread::current().id());
    assert_eq!(ids, (me, me));
    // In order, like rayon's join on one thread.
    let order = std::sync::Mutex::new(Vec::new());
    join_at(
        1,
        || order.lock().unwrap().push('a'),
        || order.lock().unwrap().push('b'),
    );
    assert_eq!(*order.lock().unwrap(), ['a', 'b']);
    // On more it is rayon's join: the same results, wherever they ran.
    assert_eq!(join_at(2, || 1 + 1, || "b"), (2, "b"));
    assert_eq!(join(|| 1 + 1, || "b"), (2, "b"));
}

#[test]
fn test_nested_truth_table() {
    // A caller outside the pool, at its top level.
    assert!(!nested(false, false, false));
    // A pool's own worker, wherever it is.
    assert!(nested(false, false, true));
    // The thread set_threads made a member, at its top level: a caller's, not a worker's.
    assert!(!nested(false, true, true));
    // A section's branch, on any thread.
    for (member, on_pool) in [(false, false), (false, true), (true, true)] {
        assert!(nested(true, member, on_pool));
    }
}

#[test]
fn test_sections_mark_their_branches() {
    assert!(!in_section());
    assert!(section(in_section));
    assert!(!in_section(), "a section's mark ends with it");
    assert_eq!(join(in_section, in_section), (true, true));
    assert_eq!(join_at(1, in_section, in_section), (true, true));
    assert!(!in_section());
    // Nested sections restore the outer mark, not a clear one.
    assert!(section(|| {
        section(|| ());
        in_section()
    }));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(2)
        .build()
        .unwrap();
    assert!(
        pool.install(in_section),
        "a pool's worker is nested wherever it is"
    );
}

// From a caller's top level a tree splits in parallel only with `par_work` (a join, whose
// branches are marked); without it the tree is built in place and no leaf is nested.
#[test]
fn test_tree_gate_reads_the_section() {
    let cut = |par_work| SplitCutoffs {
        leaf_limbs: 0,
        leaf_terms: 1,
        par_limbs: 0,
        par_work,
    };
    let t = bin_split_tree_at::<Seen>(&(), 0, 64, true, cut(u64::MAX));
    assert_eq!((t.range, t.leaves, t.nested), ((0, 64), 64, 0));
    let t = bin_split_tree_at::<Seen>(&(), 0, 64, true, cut(0));
    let split = rayon::current_num_threads() > 1;
    assert_eq!((t.leaves, t.nested), (64, if split { 64 } else { 0 }));
    // Inside a section the limb gate alone decides, so the same tree splits without par_work.
    let (t, ()) = join(
        || bin_split_tree_at::<Seen>(&(), 0, 64, true, cut(u64::MAX)),
        || (),
    );
    assert_eq!((t.leaves, t.nested), (64, 64));
}
