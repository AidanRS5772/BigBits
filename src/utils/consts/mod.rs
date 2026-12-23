#[cfg(feature = "std")]
use core::{cell::Cell, mem};
#[cfg(feature = "std")]
use std::sync::{Condvar, Mutex, PoisonError, RwLock, RwLockReadGuard, RwLockWriteGuard};

use crate::utils::{
    init_zero,
    mul::{hi_mul_static, mul_prim},
    series::{
        bin_split, ratio_to_fraction_static, BBPSeries, Hyper, Series, StaticHyperCtx,
        StaticNodeHyper, WideHyperSeries,
    },
    sqrt::sqrt_approx_static,
    utils::{add_buf, buf_len, mul_set, shifted, shr_buf, sub_buf},
    CapacityError, StaticScratch,
};
#[cfg(feature = "std")]
use crate::{
    tuning::k,
    utils::{
        div::div_dyn,
        join2,
        mul::mul_dyn,
        section,
        series::{bin_split_extend, ratio_to_fraction_dyn, DynHyperCtx, DynNodeHyper, Node},
        sqrt::sqrt_approx_dyn,
        DynScratch,
    },
};

// Whether a cache extension builds in parallel: new * (cached^2 + half^2) >= cutoff * half^2, in
// output limbs (`consts.dyn_<ln2|pi>_par` and `_par_half`). Saturating, so every knob value is
// valid (invariant 1); the same as the plain products wherever those don't overflow.
#[cfg(feature = "std")]
fn cache_par(new: u64, cached: u64, cutoff: u64, half: u64) -> bool {
    let half_sq = half.saturating_mul(half);
    new.saturating_mul(cached.saturating_mul(cached).saturating_add(half_sq))
        >= cutoff.saturating_mul(half_sq)
}

const fn limbs<const L: usize>(bytes: &[u8]) -> [u64; L] {
    let mut t = [0; L];
    let mut i = 0;
    while i < 8 * L {
        t[i / 8] |= (bytes[i] as u64) << (8 * (i % 8));
        i += 1;
    }
    t
}

fn from_table(table: &[u64], out: &mut [u64]) -> bool {
    let hit = out.len() <= table.len();
    if hit {
        out.copy_from_slice(&table[table.len() - out.len()..]);
    }
    hit
}

#[cfg(feature = "std")]
trait CacheNodes: Default + Send {
    type Range: Eq;
    fn is_consistent(&self) -> bool;
    fn consistent_range(&self) -> Option<Self::Range>;
}

#[cfg(feature = "std")]
impl<N: Node + Send> CacheNodes for Option<N> {
    type Range = (u64, u64);

    fn is_consistent(&self) -> bool {
        match self {
            None => true,
            Some(s) => {
                let (a, b) = s.range();
                a < b
            }
        }
    }

    fn consistent_range(&self) -> Option<Self::Range> {
        self.as_ref().and_then(|s| {
            let (a, b) = s.range();
            (a < b).then_some((a, b))
        })
    }
}

#[cfg(feature = "std")]
impl CacheNodes for Ln2Nodes {
    type Range = [(u64, u64); 3];

    fn is_consistent(&self) -> bool {
        match (&self.0, &self.1, &self.2) {
            (None, None, None) => true,
            (Some(a), Some(b), Some(c)) => {
                let (ra, rb, rc) = (a.range(), b.range(), c.range());
                ra.0 == 1 && ra.0 < ra.1 && rb.0 == 1 && rb.0 < rb.1 && rc.0 == 1 && rc.0 < rc.1
            }
            _ => false,
        }
    }

    fn consistent_range(&self) -> Option<Self::Range> {
        match (&self.0, &self.1, &self.2) {
            (Some(a), Some(b), Some(c)) => {
                let (ra, rb, rc) = (a.range(), b.range(), c.range());
                (ra.0 == 1 && ra.0 < ra.1 && rb.0 == 1 && rb.0 < rb.1 && rc.0 == 1 && rc.0 < rc.1)
                    .then_some([ra, rb, rc])
            }
            _ => None,
        }
    }
}

#[cfg(feature = "std")]
thread_local! {
    static BUILDING: Cell<bool> = const { Cell::new(false) };
}

// Runs a cache build. While one waits at a `join` its worker may steal another request, whose own
// build would sit on the same stack, and so on: a build under another runs instead on a pool of one
// thread, which has nothing to steal, while this thread blocks.
#[cfg(feature = "std")]
fn run_build(build: impl FnOnce() + Send) {
    struct Leave;
    impl Drop for Leave {
        fn drop(&mut self) {
            BUILDING.set(false);
        }
    }
    if !BUILDING.replace(true) {
        let _leave = Leave;
        return build();
    }
    let alone = rayon::ThreadPoolBuilder::new()
        .num_threads(1)
        .build()
        .expect("a thread for a nested constant build");
    // Entered from a plain thread: a worker of another pool would steal while it waited.
    let done = std::thread::scope(|s| s.spawn(|| alone.install(build)).join());
    if let Err(panic) = done {
        std::panic::resume_unwind(panic);
    }
}

#[cfg(feature = "std")]
struct DynCacheState<T> {
    nodes: T,
    buf: Vec<u64>,
}

#[cfg(feature = "std")]
struct DynCache<T> {
    state: RwLock<DynCacheState<T>>,
    building: Mutex<bool>,
    built: Condvar,
}

#[cfg(feature = "std")]
impl<T> DynCache<T> {
    const fn new(nodes: T) -> Self {
        Self {
            state: RwLock::new(DynCacheState {
                nodes,
                buf: Vec::new(),
            }),
            building: Mutex::new(false),
            built: Condvar::new(),
        }
    }
}

#[cfg(feature = "std")]
fn read_cache<T>(cache: &DynCache<T>) -> RwLockReadGuard<'_, DynCacheState<T>> {
    cache.state.read().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(feature = "std")]
fn write_cache<T>(cache: &DynCache<T>) -> RwLockWriteGuard<'_, DynCacheState<T>> {
    cache.state.write().unwrap_or_else(PoisonError::into_inner)
}

macro_rules! const_cache {
    ($limbs:ident, $table:ident, $file:literal, $dyn_fn:ident, $cache_ty:ty, $init:expr, $max_len:expr, $build:path) => {
        pub(crate) const $limbs: usize = include_bytes!($file).len() / 8;
        static $table: [u64; $limbs] = {
            const BIN: &[u8] = include_bytes!($file);
            assert!(
                BIN.len() % 8 == 0,
                concat!($file, " must hold whole u64 limbs")
            );
            limbs(BIN)
        };
        #[cfg(feature = "std")]
        pub fn $dyn_fn(out: &mut [u64]) {
            static CACHE: DynCache<$cache_ty> = DynCache::new($init);
            cached_capped(&$table, &CACHE, out, $max_len, $build);
        }
    };
}

// Target length for a cache-miss build: exact `out_len + 1` on a cold cache (`prev_len == 0`) so
// cold calls pay zero overhead, and geometric `1.25x` growth (`prev_len + prev_len / 4`, clamped
// to `max_len`) on warm extensions so unit-step precision sweeps amortize to O(log K) builds.
#[cfg(feature = "std")]
#[inline]
fn cached_target_len(out_len: usize, prev_len: usize, max_len: usize) -> usize {
    let min_len = out_len
        .checked_add(1)
        .expect("cached output length overflow");
    if prev_len > 0 {
        min_len.max(prev_len.saturating_add(prev_len / 4).min(max_len))
    } else {
        min_len
    }
}

#[cfg(all(test, feature = "std"))]
fn cached<T: CacheNodes>(
    table: &[u64],
    cache: &DynCache<T>,
    out: &mut [u64],
    build: impl FnOnce(&mut T, &mut Vec<u64>, usize) + Send,
) {
    cached_capped(table, cache, out, usize::MAX, build);
}

#[cfg(feature = "std")]
fn cached_capped<T: CacheNodes>(
    table: &[u64],
    cache: &DynCache<T>,
    out: &mut [u64],
    max_len: usize,
    build: impl FnOnce(&mut T, &mut Vec<u64>, usize) + Send,
) {
    struct BuildGuard<'a, T: CacheNodes> {
        cache: &'a DynCache<T>,
        nodes: T,
        buf: Vec<u64>,
        prev_range: Option<T::Range>,
        committed: bool,
    }
    impl<T: CacheNodes> Drop for BuildGuard<'_, T> {
        fn drop(&mut self) {
            if !self.committed {
                // Restore the previous tree only when it is internally consistent and still
                // covers the exact range it had before `build` started (restoring an advanced
                // or mutated node without updating `buf` would violate later build preconditions).
                let can_restore =
                    self.prev_range.is_some() && self.nodes.consistent_range() == self.prev_range;
                if can_restore {
                    write_cache(self.cache).nodes = mem::take(&mut self.nodes);
                }
            }
            // Release the build slot only after `cache.state` is committed or restored so no
            // waiting thread can observe a stale or missing tree.
            let mut owner = self
                .cache
                .building
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *owner = false;
            self.cache.built.notify_all();
        }
    }

    let get =
        |c: &DynCacheState<T>, out: &mut [u64]| c.buf.get(1..).is_some_and(|b| from_table(b, out));
    let read_hit = |out: &mut [u64]| get(&read_cache(cache), out);
    if from_table(table, out) || read_hit(out) {
        return;
    }

    // One thread extends the cache at a time. A plain thread waits for it; a pool worker never does
    // and builds a private copy, since the build it waited for could be suspended lower on its own
    // stack, at a `join` that stole this request, or need this worker for its own tasks.
    let on_pool = rayon::current_thread_index().is_some();
    let (mut guard, prev_len) = loop {
        let mut owner = cache
            .building
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if !*owner {
            let (prev_nodes, prev_len) = {
                let mut c = write_cache(cache);
                if get(&c, out) {
                    return;
                }
                (mem::take(&mut c.nodes), c.buf.len())
            };
            let prev_range = prev_nodes.consistent_range();
            *owner = true;
            break (
                BuildGuard {
                    cache,
                    nodes: prev_nodes,
                    buf: Vec::new(),
                    prev_range,
                    committed: false,
                },
                prev_len,
            );
        }

        if on_pool {
            drop(owner);
            let (mut nodes, mut buf, len) = (T::default(), Vec::new(), out.len() + 1);
            run_build(|| build(&mut nodes, &mut buf, len));
            out.copy_from_slice(&buf[1..]);
            return;
        }
        drop(
            cache
                .built
                .wait_while(owner, |busy| *busy)
                .unwrap_or_else(PoisonError::into_inner),
        );
        if read_hit(out) {
            return;
        }
    };

    let target = cached_target_len(out.len(), prev_len, max_len);
    {
        let (nodes, buf) = (&mut guard.nodes, &mut guard.buf);
        run_build(|| build(nodes, buf, target));
    }
    assert_eq!(
        guard.buf.len(),
        target,
        "cached build must produce target limbs"
    );
    let start = guard.buf.len() - out.len();
    out.copy_from_slice(&guard.buf[start..]);
    guard.committed = true;
    let nodes = mem::take(&mut guard.nodes);
    let buf = mem::take(&mut guard.buf);
    {
        let mut c = write_cache(cache);
        if buf.len() > c.buf.len() {
            if nodes.is_consistent() {
                c.nodes = nodes;
            }
            c.buf = buf;
        }
    }
    drop(guard);
}

// Legacy base-64 BBP series retained for `tuning/tuner/sections/bin_split.rs` and
// `tests/test_series.rs`: 1 / ((A n + B) 64^n), summed from n = 0.
#[allow(dead_code)]
pub(crate) struct Ln2S<const A: u64, const B: u64>;
impl<const A: u64, const B: u64> BBPSeries for Ln2S<A, B> {
    const START: u64 = 0;
    // Term n is 2^(-s (n + 1)) / (A n + B), so for s >= 1 the tail from n is at most twice it.
    fn tail_bits(n: u64, s: i64) -> u64 {
        let s = s.max(0) as u64;
        (n + 1)
            .saturating_mul(s)
            .saturating_add(A.saturating_mul(n).saturating_add(B).ilog2() as u64)
            .saturating_sub(1)
    }
    fn p(_: u64) -> u64 {
        1
    }
    fn q(n: u64) -> u64 {
        A * n + B
    }
}

// Machin-like identity for ln 2:
//   ln 2 = 18 atanh(1/26) - 2 atanh(1/4801) + 8 atanh(1/8749)
//        = 29_100_567 / 42_003_949
//          + (9/13) S_1(26^2) - (2/4801) S_2(4801^2) + (8/8749) S_3(8749^2)
// where S_k(a^2) = sum_{n=1}^\infty 1 / ((2n + 1) a^(2n)).
// Factoring 26^2 = 676 = 169 * 2^2 gives Shift = 2 for S_1 and Shift = 0 for S_2, S_3.
// Folding the numerator 9 into S_1's p(n) = 9 leaves each Hyper share with weight 2^-k / d:
//   S_1: p = 9, X2 = 169,        shift = 2, weight = +1 / 13   (d = 13,   k =  0)
//   S_2: p = 1, X2 = 23_049_601, shift = 0, weight = -2 / 4801 (d = 4801, k = -1)
//   S_3: p = 1, X2 = 76_545_001, shift = 0, weight = +8 / 8749 (d = 8749, k = -3)
const LN2_C0_NUM: u64 = 29_100_567;
const LN2_C0_DEN: u64 = 42_003_949;

// Exact rational n = 0 term: out = floor(LN2_C0_NUM * B^out.len() / LN2_C0_DEN).
// LN2_C0_DEN < 2^26, so rem << 32 < 2^58 stays in u64 and compiles to constant-divisor multiplies.
fn ln2_c0(out: &mut [u64]) {
    let mut rem = LN2_C0_NUM;
    for limb in out.iter_mut().rev() {
        let hi_n = rem << 32;
        let hi_q = hi_n / LN2_C0_DEN;
        rem = hi_n % LN2_C0_DEN;
        let lo_n = rem << 32;
        let lo_q = lo_n / LN2_C0_DEN;
        rem = lo_n % LN2_C0_DEN;
        *limb = (hi_q << 32) | lo_q;
    }
}

struct Ln2Machin<
    const P: u64,
    const X2: u64,
    const SHIFT: u64,
    const LOG2_X2_MICRO: u64,
    const DEN: u64,
    const K: i64,
>;

type Ln2A1 = Ln2Machin<9, 169, 2, 7_400_879, 13, 0>;
type Ln2A2 = Ln2Machin<1, 23_049_601, 0, 24_458_238, 4801, -1>;
type Ln2A3 = Ln2Machin<1, 76_545_001, 0, 26_189_804, 8749, -3>;

impl<
        const P: u64,
        const X2: u64,
        const SHIFT: u64,
        const LOG2_X2_MICRO: u64,
        const DEN: u64,
        const K: i64,
    > WideHyperSeries for Ln2Machin<P, X2, SHIFT, LOG2_X2_MICRO, DEN, K>
{
    const START: u64 = 1;
    // Term n is P / ((2n + 1) (X2 * 2^s)^n). Since X2 >= 169, the tail from n is at most
    // (169 / 168) times term n (< 2 * term n), and P < 2^(64 - P.leading_zeros()), so
    // -log2(tail) > n * (s + log2(X2)) + log2(2n + 1) - (bit_len(P) + 1).
    fn tail_bits(n: u64, s: i64) -> u64 {
        let s = s.max(0) as u64;
        let rate = (s as u128) * 1_000_000 + LOG2_X2_MICRO as u128;
        let exp = ((n as u128).saturating_mul(rate) / 1_000_000).min(u64::MAX as u128) as u64;
        let denom = (2 * n.min(u64::MAX / 4) + 1).ilog2() as u64;
        let lead = (64 - P.leading_zeros()) as u64;
        exp.saturating_add(denom).saturating_sub(lead + 1)
    }
    fn p(_: u128) -> u128 {
        P as u128
    }
    fn q(n: u128) -> u128 {
        (2 * n + 1) * X2 as u128
    }
    fn r(n: u128) -> u128 {
        2 * n + 1
    }
}

trait Ln2MachinSpec: WideHyperSeries {
    const SHIFT: u64;
    const WEIGHT: (u64, i64);
    #[cfg(feature = "std")]
    const DYN_CTX: DynHyperCtx = DynHyperCtx::new_shift(Self::SHIFT);
}

impl<
        const P: u64,
        const X2: u64,
        const SHIFT: u64,
        const LOG2_X2_MICRO: u64,
        const DEN: u64,
        const K: i64,
    > Ln2MachinSpec for Ln2Machin<P, X2, SHIFT, LOG2_X2_MICRO, DEN, K>
{
    const SHIFT: u64 = SHIFT;
    const WEIGHT: (u64, i64) = (DEN, K);
}

fn ln2_series_end<S: Ln2MachinSpec>(bits: u64) -> u64 {
    let tail = |n| S::tail_bits(n, S::SHIFT as i64);
    let (mut lo, mut hi) = (1u64, 2u64);
    while tail(hi) < bits {
        lo = hi;
        hi = hi.checked_mul(2).expect("ln2 term count overflow");
    }
    while hi - lo > 1 {
        let mid = lo + (hi - lo) / 2;
        if tail(mid) >= bits {
            hi = mid;
        } else {
            lo = mid;
        }
    }
    hi
}

// The three Machin Hyper series' term ranges [1, n_k) for len limbs (a full slack limb past len).
pub(crate) fn ln2_ends(len: usize) -> [u64; 3] {
    let bits = (len as u64)
        .checked_add(1)
        .and_then(|limbs| limbs.checked_mul(64))
        .expect("ln2 precision overflow");
    [
        ln2_series_end::<Ln2A1>(bits),
        ln2_series_end::<Ln2A2>(bits),
        ln2_series_end::<Ln2A3>(bits),
    ]
}

// t <- w S for a series' S = P / (Q 2^sh) and weight w = 2^-k / d: d scales Q's top
// dq.len() - 1 limbs into dq (finalize reads Q's top t.len() + 2), and 2^-k joins the shift.
fn ln2_share(
    (p, q, sh): (&[u64], &[u64], i64),
    (d, k): (u64, i64),
    dq: &mut [u64],
    t: &mut [u64],
    finalize: fn(&[u64], &[u64], i64, &mut [u64]),
) {
    let q = &q[..buf_len(q)];
    let cut = q.len().saturating_sub(dq.len() - 1);
    let top = q.len() - cut;
    let hi = mul_set(&mut dq[..top], &q[cut..], d);
    dq[top] = hi;
    let dq = &dq[..=top];
    finalize(p, &dq[..buf_len(dq)], sh + k + 64 * cut as i64, t);
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[derive(Default)]
pub struct Ln2Nodes(
    Option<DynNodeHyper<Ln2A1>>,
    Option<DynNodeHyper<Ln2A2>>,
    Option<DynNodeHyper<Ln2A3>>,
);

#[cfg(feature = "std")]
impl Ln2Nodes {
    pub(crate) const fn new() -> Self {
        Self(None, None, None)
    }
}

// ln 2 at len limbs into buf: C_0 + (9/13) S_1 - (2/4801) S_2 + (8/8749) S_3, each Hyper share
// extending its cached node and finalizing in its own task.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ln2_build(nodes: &mut Ln2Nodes, buf: &mut Vec<u64>, len: usize) {
    fn share<'a, S: Ln2MachinSpec>(
        node: &mut Option<DynNodeHyper<S>>,
        n: u64,
        t: &'a mut [u64],
    ) -> &'a mut [u64] {
        let s = match node {
            Some(old) if old.range() == (1, n) => &*old,
            _ => bin_split_extend(&S::DYN_CTX, node, 1, n),
        };
        let sh = (S::SHIFT * (s.b - s.a)) as i64;
        let dq_len = t.len().checked_add(3).expect("scratch split size overflow");
        let mut scratch = DynScratch::acquire_for(dq_len);
        let dq = scratch.get_init(dq_len);
        ln2_share((&s.p, &s.q, sh), S::WEIGHT, dq, t, ratio_to_fraction_dyn);
        t
    }

    struct ConsistentGuard<'a> {
        nodes: &'a mut Ln2Nodes,
        prev_range: Option<[(u64, u64); 3]>,
        committed: bool,
    }
    impl Drop for ConsistentGuard<'_> {
        fn drop(&mut self) {
            if !self.committed && self.nodes.consistent_range() != self.prev_range {
                *self.nodes = Ln2Nodes::new();
            }
        }
    }

    let [n1, n2, n3] = ln2_ends(len);
    let [h1, h2, h3] = match (&nodes.0, &nodes.1, &nodes.2) {
        (None, None, None) => [1, 1, 1],
        (Some(a), Some(b), Some(c)) => {
            let (ra, rb, rc) = (a.range(), b.range(), c.range());
            assert!(
                ra.0 == 1 && ra.0 < ra.1 && rb.0 == 1 && rb.0 < rb.1 && rc.0 == 1 && rc.0 < rc.1,
                "ln2_build requires cached nodes with valid [1, end) ranges"
            );
            [ra.1, rb.1, rc.1]
        }
        _ => panic!("ln2_build requires cached nodes to be all None or all Some"),
    };
    assert!(
        n1 >= h1 && n2 >= h2 && n3 >= h3,
        "ln2_build cannot shrink cached nodes (have [{h1}, {h2}, {h3}], need [{n1}, {n2}, {n3}] for {len} limbs)"
    );
    if len == 0 {
        buf.clear();
        return;
    }
    // Rounded up, so a one-limb extension counts (Series 1 advances ~9.400879 bits/term).
    let limbs = |terms: u64| terms.saturating_mul(9401).div_ceil(64_000);
    let par = cache_par(
        limbs(n1 - h1),
        limbs(h1 - 1),
        k::consts::dyn_ln2_par(),
        k::consts::dyn_ln2_par_half(),
    );
    let mut scratch =
        DynScratch::acquire_for(len.checked_mul(3).expect("scratch split size overflow"));
    let [t1, t2, t3] = scratch.get_splits_init([len; 3]);
    let prev_range = nodes.consistent_range();
    let mut guard = ConsistentGuard {
        nodes,
        prev_range,
        committed: false,
    };
    let Ln2Nodes(s1, s2, s3) = &mut *guard.nodes;
    let (t1, (t2, t3)) = join2(
        par,
        || share(s1, n1, t1),
        || join2(par, || share(s2, n2, t2), || share(s3, n3, t3)),
    );
    guard.committed = true;
    buf.clear();
    buf.resize(len, 0);
    ln2_c0(buf);
    let c1 = add_buf(buf, t1);
    let c3 = add_buf(buf, t3);
    let b2 = sub_buf(buf, t2);
    debug_assert!(!c1 && !c3 && !b2, "ln(2) in (0, 1)");
}

const_cache!(
    LN2_LIMBS,
    LN2_TABLE,
    "ln2.bin",
    ln2_dyn,
    Ln2Nodes,
    Ln2Nodes::new(),
    usize::MAX,
    ln2_build
);

#[inline(never)]
fn ln2_share_static<const N: usize, S: Ln2MachinSpec>(n: u64, t: &mut [u64]) {
    let ctx = StaticHyperCtx::<N>::new(&[1], S::SHIFT);
    let s = bin_split::<StaticNodeHyper<N, S>>(&ctx, 1, n);
    let mut dq = StaticScratch::<N>::new();
    let dq = init_zero(dq.get_uninit((t.len() + 3).min(N)));
    ln2_share(
        s.ratio(&ctx),
        S::WEIGHT,
        dq,
        t,
        ratio_to_fraction_static::<N>,
    );
}

// Past the table, sums the series at out.len() + guard limbs.
fn ln2_sum<const N: usize>(out: &mut [u64], guard: usize) -> Result<(), CapacityError> {
    if from_table(&LN2_TABLE, out) {
        return Ok(());
    }
    ln2_static_sum::<N>(out, guard)
}

// The series at out.len() + guard limbs, which tests call directly to skip the table.
pub(crate) fn ln2_static_sum<const N: usize>(
    out: &mut [u64],
    guard: usize,
) -> Result<(), CapacityError> {
    let len = out.len() + guard;
    // Static finalize needs 2 limbs past its output.
    if len + 2 > N {
        return Err(CapacityError { min_n: len + 2 });
    }
    if out.is_empty() {
        return Ok(());
    }

    let [n1, n2, n3] = ln2_ends(len);
    let mut scratch = StaticScratch::<N, 2>::new();
    let [buf, share] = scratch.get_splits_uninit([len, len]);
    let (buf, share) = (init_zero(buf), init_zero(share));
    ln2_c0(buf);
    ln2_share_static::<N, Ln2A1>(n1, share);
    let c1 = add_buf(buf, share);
    ln2_share_static::<N, Ln2A3>(n3, share);
    let c3 = add_buf(buf, share);
    ln2_share_static::<N, Ln2A2>(n2, share);
    let b2 = sub_buf(buf, share);
    debug_assert!(!c1 && !c3 && !b2, "ln(2) in (0, 1)");
    out.copy_from_slice(&buf[guard..]);
    Ok(())
}

pub fn ln2_static<const N: usize>(out: &mut [u64]) -> Result<(), CapacityError> {
    ln2_sum::<N>(out, 1)
}

pub(crate) fn ln2_static_unguarded<const N: usize>(out: &mut [u64]) -> Result<(), CapacityError> {
    ln2_sum::<N>(out, 0)
}

//$1/\pi = \frac{\sqrt{10005}}{4270934400} \; \sum^{\infty}_{n=0} (-1)^{n} \frac{(6n)!}{(3n)!(n!)^3 640320^{3n}} (545140134 \cdot n + 13591409)$
//$P / Q = \sum^{\infty}_{n=1} (-1)^{n} (545140134 \cdot n + 13591409) \prod^{n}_{r=1} \frac{(6r-5)(6r-1)(2r-1)}{r^3 \cdot 333833583375 \cdot 2^{15}}$
//$\pi = \frac{426880 \sqrt{10005} \cdot Q}{13591409 \cdot Q + P}$

const PI_POW: u128 = 333_833_583_375;
const PI_SHIFT: u64 = 15;
// Largest term index n for which `Pi::p(n)` fits in `u128` (`Pi::p(9_649_387) > u128::MAX`).
const PI_MAX_TERM: u128 = 9_649_386;
// Largest `len` accepted by `pi_build` (`f = len - 1`, `pi_end(f) <= PI_MAX_TERM + 1`).
#[cfg(feature = "std")]
const PI_MAX_CACHE_LEN: usize = 7_102_912;
#[cfg(feature = "std")]
const PI_CTX: DynHyperCtx = DynHyperCtx::new_shift(PI_SHIFT);

#[doc(hidden)]
pub struct Pi;
impl WideHyperSeries for Pi {
    const SIGNED: bool = true;
    const START: u64 = 1;
    // |term n| = (13591409 + 545140134 n) prod r(i) / (q(i) 2^s), and each r(i) / q(i) <
    // 72 / PI_POW < 2^-32.110413, so the terms fall far faster than by half and the tail from n
    // is under twice term n.
    fn tail_bits(n: u64, s: i64) -> u64 {
        let s = s.max(0) as u64;
        let lead = 128 - (13591409 + 545140134 * n as u128).leading_zeros() as u64;
        n.saturating_mul(s + 32)
            .saturating_add(n.saturating_mul(1104) / 10000)
            .saturating_sub(lead + 1)
    }
    fn p(n: u128) -> u128 {
        assert!(
            n <= PI_MAX_TERM,
            "Pi::p overflows u128 past 9,649,386 terms"
        );
        (13591409 + 545140134 * n)
            .checked_mul(Self::r(n))
            .expect("Pi::p overflows u128 past 9,649,386 terms")
    }
    fn q(n: u128) -> u128 {
        n * n * n * PI_POW
    }
    fn r(n: u128) -> u128 {
        (6 * n - 5) * (6 * n - 1) * (2 * n - 1)
    }
    fn neg(n: u128) -> bool {
        (n & 1) == 1
    }
}

// The terms [1, n) for f fraction limbs: an error e in S moves pi by about e pi / 13591409,
// so a tail bound a limb past f leaves room to spare.
pub(crate) fn pi_end(f: usize) -> u64 {
    let bits = (f as u64)
        .checked_add(1)
        .and_then(|limbs| limbs.checked_mul(64))
        .expect("Pi::p overflows u128 past 9,649,386 terms");
    let ctx = Hyper::<Pi>::new(&[1], PI_SHIFT).expect("x = 1 is below 2^PI_SHIFT");
    let n = ctx.range(bits).1;
    assert!(
        n <= PI_MAX_TERM as u64 + 1,
        "Pi::p overflows u128 past 9,649,386 terms"
    );
    n
}

fn pi_denominator<'a>(
    (p, q, sh): (&[u64], &[u64], i64),
    qt: &'a mut [u64],
    pt: &mut [u64],
    t: &'a mut [u64],
) -> (&'a [u64], &'a [u64]) {
    let q = &q[..buf_len(q)];
    let a = 64 * (qt.len() as i64 - q.len() as i64) + q[q.len() - 1].leading_zeros() as i64;
    shifted(q, a, qt);
    shifted(p, a - sh, pt);
    debug_assert_eq!(t.len(), qt.len() + 1);
    let hi = mul_set(&mut t[..qt.len()], qt, 13591409);
    t[qt.len()] = hi;
    let borrow = sub_buf(t, pt);
    debug_assert!(!borrow, "T is positive and fits its limbs");
    (&qt[..buf_len(qt)], &t[..buf_len(t)])
}

fn pi_root(x: &mut [u64], root: &mut [u64], sqrt: fn(&mut [u64], &mut [u64])) {
    debug_assert!(x.iter().all(|&l| l == 0), "pi_root expects zeroed x");
    x[root.len()] = 10005;
    sqrt(x, root);
    shr_buf(root, 32);
    let c = mul_prim(root, 426880);
    debug_assert_eq!(c, 0);
}

#[cfg(feature = "std")]
fn pi_build_with(
    node: &mut Option<DynNodeHyper<Pi>>,
    buf: &mut Vec<u64>,
    len: usize,
    sqrt: fn(&mut [u64], &mut [u64]),
) {
    assert!(len >= 1, "pi_build requires len >= 1");
    let f = len - 1;
    let n = pi_end(f);
    let have = node.as_ref().map_or(1, |s| {
        let (start, end) = s.range();
        assert!(
            start == 1 && end > 1,
            "pi_build requires cached node with range [1, end) where end > 1"
        );
        end
    });
    assert!(
        n >= have,
        "pi_build cannot shrink cached node (have {have}, need {n} for {len} limbs)"
    );
    let limbs = |terms: u64| terms * 4711 / 6400;
    let par = cache_par(
        limbs(n - have),
        limbs(have - 1),
        k::consts::dyn_pi_par(),
        k::consts::dyn_pi_par_half(),
    );
    let mut scratch = DynScratch::acquire_for(
        len.checked_mul(7)
            .and_then(|total| total.checked_add(2))
            .expect("scratch split size overflow"),
    );
    let [qt, pt, t, x, root, num] =
        scratch.get_splits_init([len, len, len + 1, len + 1, len, 2 * len]);
    let mut den = None;
    let den_ref = &mut den;
    let series = move || {
        let (node, qt, pt, t) = (node, qt, pt, t);
        let s = match node {
            Some(old) if old.range() == (1, n) => &*old,
            _ => bin_split_extend(&PI_CTX, node, 1, n),
        };
        debug_assert!(s.neg && !s.p.is_empty(), "S < 0");
        *den_ref = Some(pi_denominator(
            (&s.p, &s.q, (PI_CTX.shift * (s.b - s.a)) as i64),
            qt,
            pt,
            t,
        ));
    };
    // On one thread or below the cutoff, stay off rayon completely so serial builds never
    // start the global pool. On the parallel path, mark both tasks as inside a section.
    if par && crate::utils::pool_width() > 1 {
        rayon::in_place_scope(|sc| {
            sc.spawn(|_| section(series));
            section(|| {
                x.fill(0);
                pi_root(x, root, sqrt);
            });
        });
    } else {
        series();
        x.fill(0);
        pi_root(x, root, sqrt);
    }
    let (qt, t) = den.unwrap();
    let num = &mut num[..root.len() + qt.len()];
    let c = mul_dyn(root, qt, num);
    debug_assert_eq!(c, 0);
    buf.clear();
    buf.resize(len + 1, 0);
    let c = div_dyn(&num[..buf_len(num)], t, buf);
    debug_assert!(c == 0 && buf[f] == 3 && buf[len] == 0);
    buf.truncate(len);
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn pi_build(node: &mut Option<DynNodeHyper<Pi>>, buf: &mut Vec<u64>, len: usize) {
    pi_build_with(node, buf, len, sqrt_approx_dyn);
}

const_cache!(
    PI_LIMBS,
    PI_TABLE,
    "pi.bin",
    pi_dyn,
    Option<DynNodeHyper<Pi>>,
    None,
    PI_MAX_CACHE_LEN,
    pi_build
);

#[inline(never)]
fn pi_ratio_static<const N: usize>(f: usize, v: &mut [u64]) {
    debug_assert_eq!(v.len(), f + 1);
    let ctx = StaticHyperCtx::<N>::new(&[1], PI_SHIFT);
    let s = bin_split::<StaticNodeHyper<N, Pi>>(&ctx, 1, pi_end(f));
    debug_assert!(s.is_neg(), "S < 0");
    let mut scratch = StaticScratch::<N, 2>::new();
    let [qt, t] = scratch.get_splits_uninit([f + 1, f + 2]);
    let (qt, t) = pi_denominator(s.ratio(&ctx), init_zero(qt), v, init_zero(t));
    ratio_to_fraction_static::<N>(qt, t, 0, v);
}

// A frame of its own, as pi_ratio_static's: the radicand's scratch is gone before the product.
#[inline(never)]
fn pi_root_static<const N: usize>(f: usize, root: &mut [u64]) {
    debug_assert_eq!(root.len(), f + 1);
    let mut x = StaticScratch::<N>::new();
    pi_root(
        init_zero(x.get_uninit(f + 2)),
        root,
        sqrt_approx_static::<N>,
    );
}

pub(crate) fn pi_static_sum<const N: usize>(out: &mut [u64]) -> Result<(), CapacityError> {
    let f = out.len();
    if f + 3 > N {
        return Err(CapacityError { min_n: f + 3 });
    }
    let mut scratch = StaticScratch::<N, 3>::new();
    let [v, root, buf] = scratch.get_splits_uninit([f + 1, f + 1, f + 1]);
    let (v, root, buf) = (init_zero(v), init_zero(root), init_zero(buf));
    // The series' ratio, then the root, in turn.
    pi_ratio_static::<N>(f, v);
    pi_root_static::<N>(f, root);

    let top = hi_mul_static::<N>(root, v, &mut buf[..f]);
    debug_assert_eq!(top, 3);
    buf[f] = top;
    out.copy_from_slice(&buf[1..]);
    Ok(())
}

pub fn pi_static<const N: usize>(out: &mut [u64]) -> Result<(), CapacityError> {
    if from_table(&PI_TABLE, out) {
        return Ok(());
    }
    pi_static_sum::<N>(out)
}

#[cfg(all(test, feature = "std"))]
mod tests {
    use super::*;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::thread;

    #[derive(Default)]
    struct MockNodes {
        end: Option<u64>,
        tag: u64,
    }

    impl CacheNodes for MockNodes {
        type Range = (u64, u64);

        fn is_consistent(&self) -> bool {
            true
        }

        fn consistent_range(&self) -> Option<Self::Range> {
            self.end.filter(|&e| e > 0).map(|e| (0, e))
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RangeNode {
        a: u64,
        b: u64,
    }

    impl Node for RangeNode {
        type Ctx = ();

        fn leaf_limbs() -> u64 {
            u64::MAX
        }

        fn limbs(_: &Self::Ctx, _: u64, _: u64) -> u64 {
            1
        }

        fn range(&self) -> (u64, u64) {
            (self.a, self.b)
        }

        fn merge(_: &Self::Ctx, l: Self, r: Self) -> Self {
            assert_eq!(l.b, r.a);
            RangeNode { a: l.a, b: r.b }
        }

        fn leaf(_: &Self::Ctx, a: u64, b: u64, _: bool) -> Self {
            RangeNode { a, b }
        }

        fn finalize(&self, _: &Self::Ctx, _: usize, _: &mut [u64]) -> bool {
            false
        }
    }

    // The builds on one thread's stack at once, and the most any thread has held.
    struct Depth(AtomicUsize);
    impl Depth {
        fn hold<R>(&self, f: impl FnOnce() -> R) -> R {
            thread_local!(static HELD: Cell<usize> = const { Cell::new(0) });
            HELD.set(HELD.get() + 1);
            self.0.fetch_max(HELD.get(), Ordering::SeqCst);
            let r = f();
            HELD.set(HELD.get() - 1);
            r
        }
    }

    fn synth_buf(len: usize) -> Vec<u64> {
        (0..len as u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x55aa)
            .collect()
    }

    // ─── BUG-CONSTS-01: cached concurrency & unwind safety ───────────────────

    #[test]
    fn test_cached_concurrent_misses_build_once() {
        let cache = Arc::new(DynCache::<MockNodes>::new(MockNodes::default()));
        let builds = Arc::new(AtomicUsize::new(0));
        let threads = 6;
        let barrier = Arc::new(Barrier::new(threads));

        let mut handles = Vec::with_capacity(threads);
        for _ in 0..threads {
            let cache = Arc::clone(&cache);
            let builds = Arc::clone(&builds);
            let barrier = Arc::clone(&barrier);
            handles.push(thread::spawn(move || {
                let mut out = vec![0u64; 16];
                barrier.wait();
                cached(&[], &cache, &mut out, |nodes, buf, len| {
                    builds.fetch_add(1, Ordering::SeqCst);
                    thread::yield_now();
                    nodes.end = Some(len as u64);
                    nodes.tag = 1;
                    *buf = synth_buf(len);
                });
                out
            }));
        }

        let expected = synth_buf(17);
        for h in handles {
            assert_eq!(h.join().unwrap(), &expected[1..]);
        }
        assert_eq!(
            builds.load(Ordering::SeqCst),
            1,
            "concurrent misses for the same size must build only once"
        );

        // Second concurrent wave extending to 32 limbs: must build once more and observe
        // the previously cached nodes from the first build.
        let observed_prev = Arc::new(AtomicUsize::new(0));
        let barrier2 = Arc::new(Barrier::new(threads));
        let mut handles2 = Vec::with_capacity(threads);
        for _ in 0..threads {
            let cache = Arc::clone(&cache);
            let builds = Arc::clone(&builds);
            let barrier = Arc::clone(&barrier2);
            let observed_prev = Arc::clone(&observed_prev);
            handles2.push(thread::spawn(move || {
                let mut out = vec![0u64; 32];
                barrier.wait();
                cached(&[], &cache, &mut out, |nodes, buf, len| {
                    builds.fetch_add(1, Ordering::SeqCst);
                    observed_prev.store(nodes.end.unwrap_or(0) as usize, Ordering::SeqCst);
                    thread::yield_now();
                    nodes.end = Some(len as u64);
                    nodes.tag = 2;
                    *buf = synth_buf(len);
                });
                out
            }));
        }

        let expected2 = synth_buf(33);
        for h in handles2 {
            assert_eq!(h.join().unwrap(), &expected2[1..]);
        }
        assert_eq!(builds.load(Ordering::SeqCst), 2);
        assert_eq!(observed_prev.load(Ordering::SeqCst), 17);
    }

    // Regression test: an external (non-rayon) thread holding the build slot while submitting
    // work to rayon's global pool MUST NOT deadlock when all rayon workers simultaneously hit
    // cache misses on the same `DynCache`. The workers build copies of their own.
    #[cfg(not(miri))]
    #[test]
    fn test_cached_rayon_workers_and_external_thread_no_deadlock() {
        use rayon::prelude::*;

        let cache = Arc::new(DynCache::<MockNodes>::new(MockNodes::default()));
        let builds = Arc::new(AtomicUsize::new(0));
        let in_build = Arc::new(Barrier::new(2));
        let workers_started = Arc::new(AtomicUsize::new(0));

        let cache_ext = Arc::clone(&cache);
        let builds_ext = Arc::clone(&builds);
        let in_build_ext = Arc::clone(&in_build);
        let workers_ext = Arc::clone(&workers_started);

        let ext = thread::spawn(move || {
            let mut out = vec![0u64; 16];
            cached(&[], &cache_ext, &mut out, |nodes, buf, len| {
                builds_ext.fetch_add(1, Ordering::SeqCst);
                // Let the main thread launch `par_iter` on all rayon workers.
                in_build_ext.wait();
                // Wait until at least one rayon worker is already contending on `cached`.
                while workers_ext.load(Ordering::SeqCst) == 0 {
                    thread::yield_now();
                }
                // Submit work to the global pool from this non-rayon thread: would deadlock
                // if rayon workers were blocked waiting for this build.
                let (a, b) = rayon::join(|| 21usize, || 21usize);
                assert_eq!(a + b, 42);
                nodes.end = Some(len as u64);
                *buf = synth_buf(len);
            });
            out
        });

        // Wait until the external thread holds the build slot.
        in_build.wait();
        let n_tasks = rayon::current_num_threads() * 4;
        let results: Vec<Vec<u64>> = (0..n_tasks)
            .into_par_iter()
            .map(|_| {
                workers_started.fetch_add(1, Ordering::SeqCst);
                let mut out = vec![0u64; 16];
                cached(&[], &cache, &mut out, |nodes, buf, len| {
                    builds.fetch_add(1, Ordering::SeqCst);
                    nodes.end = Some(len as u64);
                    *buf = synth_buf(len);
                });
                out
            })
            .collect();

        let expected = synth_buf(17);
        assert_eq!(ext.join().unwrap(), &expected[1..]);
        for r in results {
            assert_eq!(r, &expected[1..]);
        }
        assert!((1..=n_tasks + 1).contains(&builds.load(Ordering::SeqCst)));
    }

    // Regression test: a worker waiting at a `join` inside its own build steals another request for
    // the same constant. That request must not wait for the build suspended under it.
    #[cfg(not(miri))]
    #[test]
    fn test_cached_request_stolen_by_its_own_builder_no_deadlock() {
        use std::sync::atomic::AtomicBool;

        const REQUESTS: usize = 8;
        fn body() -> (Vec<Vec<u64>>, usize, bool) {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(2)
                .build()
                .unwrap();
            let cache = DynCache::<MockNodes>::new(MockNodes::default());
            let depth = Depth(AtomicUsize::new(0));
            let (long_started, stolen) = (AtomicBool::new(false), AtomicBool::new(false));
            let mut outs = vec![vec![0u64; 16]; REQUESTS + 1];
            let (first, rest) = outs.split_first_mut().unwrap();
            let build = |nodes: &mut MockNodes, buf: &mut Vec<u64>, len: usize| {
                depth.hold(|| {
                    rayon::join(thread::yield_now, thread::yield_now);
                    nodes.end = Some(len as u64);
                    *buf = synth_buf(len);
                })
            };
            pool.scope(|s| {
                let builder = thread::current().id();
                cached(&[], &cache, first, |nodes, buf, len| {
                    depth.hold(|| {
                        rayon::join(
                            // The other worker holds the long half before this one waits on it.
                            || {
                                while !long_started.load(Ordering::SeqCst) {
                                    thread::yield_now();
                                }
                            },
                            || {
                                long_started.store(true, Ordering::SeqCst);
                                for out in rest {
                                    let (cache, stolen, build) = (&cache, &stolen, &build);
                                    s.spawn(move |_| {
                                        if thread::current().id() == builder {
                                            stolen.store(true, Ordering::SeqCst);
                                        }
                                        cached(&[], cache, out, build);
                                    });
                                }
                                // Only the builder is free to take one.
                                while !stolen.load(Ordering::SeqCst) {
                                    thread::yield_now();
                                }
                            },
                        );
                        nodes.end = Some(len as u64);
                        *buf = synth_buf(len);
                    })
                });
            });
            let most = depth.0.load(Ordering::SeqCst);
            (outs, most, stolen.load(Ordering::SeqCst))
        }

        let (tx, rx) = std::sync::mpsc::channel();
        thread::spawn(move || tx.send(body()));
        let (outs, most, stolen) = rx
            .recv_timeout(std::time::Duration::from_secs(60))
            .expect("a request waited for the build under it");
        assert!(stolen);
        assert_eq!(most, 1, "builds piled up on one stack");
        for out in outs {
            assert_eq!(out, &synth_buf(17)[1..]);
        }
    }

    #[test]
    fn test_cached_unwind_preserves_unmodified_nodes() {
        let cache = DynCache::<Option<DynNodeHyper<Pi>>>::new(None);
        let mut first = vec![0u64; 4];
        cached(&[], &cache, &mut first, pi_build);
        assert_eq!(first, &PI_TABLE[PI_LIMBS - 4..]);
        let initial_end = pi_end(4);
        assert_eq!(
            cache
                .state
                .read()
                .unwrap()
                .nodes
                .as_ref()
                .map(|n| n.range()),
            Some((1, initial_end))
        );

        // A build that panics before mutating `nodes` must restore the cached tree and leave
        // `buf` untouched.
        let mut failed = vec![0u64; 10];
        let res = catch_unwind(AssertUnwindSafe(|| {
            cached(&[], &cache, &mut failed, |node, _buf, _len| {
                assert_eq!(node.as_ref().map(|n| n.range()), Some((1, initial_end)));
                panic!("simulated panic before modifying cached node");
            });
        }));
        assert!(res.is_err());

        {
            let st = cache.state.read().unwrap_or_else(PoisonError::into_inner);
            assert_eq!(st.nodes.as_ref().map(|n| n.range()), Some((1, initial_end)));
            assert_eq!(st.buf.len(), 5);
        }

        // Smaller request still hits `buf` without invoking `build`.
        let mut hit = vec![0u64; 4];
        cached(&[], &cache, &mut hit, |_, _, _| {
            panic!("cache hit must not call build");
        });
        assert_eq!(hit, &PI_TABLE[PI_LIMBS - 4..]);

        // Larger request reuses the restored tree (extending from `initial_end`).
        let mut saw_end = None;
        let mut extended = vec![0u64; 8];
        cached(&[], &cache, &mut extended, |node, buf, len| {
            saw_end = node.as_ref().map(|n| n.range().1);
            pi_build(node, buf, len);
        });
        assert_eq!(saw_end, Some(initial_end));
        assert_eq!(extended, &PI_TABLE[PI_LIMBS - 8..]);
    }

    #[test]
    fn test_cached_unwind_drops_advanced_node_so_smaller_miss_succeeds() {
        let cache = DynCache::<Option<DynNodeHyper<Pi>>>::new(None);
        let mut first = vec![0u64; 4];
        cached(&[], &cache, &mut first, pi_build);
        assert_eq!(first, &PI_TABLE[PI_LIMBS - 4..]);

        // Advance `node` to 12 limbs' worth of terms and then panic before `buf` commits.
        let mut failed = vec![0u64; 12];
        let res = catch_unwind(AssertUnwindSafe(|| {
            cached(&[], &cache, &mut failed, |node, _buf, len| {
                bin_split_extend(&PI_CTX, node, 1, pi_end(len - 1));
                panic!("simulated panic after advancing node");
            });
        }));
        assert!(res.is_err());
        assert!(
            cache
                .state
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .nodes
                .is_none(),
            "advanced node must not be restored ahead of buf"
        );

        // A subsequent miss strictly between 4 and 12 limbs must succeed without hitting n < have.
        let mut mid = vec![0u64; 8];
        cached(&[], &cache, &mut mid, pi_build);
        assert_eq!(mid, &PI_TABLE[PI_LIMBS - 8..]);
    }

    #[test]
    fn test_cached_unwind_drops_partial_ln2_nodes() {
        let cache = DynCache::<Ln2Nodes>::new(Ln2Nodes::new());
        let mut first = vec![0u64; 4];
        cached(&[], &cache, &mut first, ln2_build);
        assert_eq!(first, &LN2_TABLE[LN2_LIMBS - 4..]);

        // Partially update only share 0, then unwind.
        let mut failed = vec![0u64; 10];
        let res = catch_unwind(AssertUnwindSafe(|| {
            cached(&[], &cache, &mut failed, |nodes, _buf, len| {
                bin_split_extend(&Ln2A1::DYN_CTX, &mut nodes.0, 1, ln2_ends(len)[0]);
                panic!("simulated partial 3-share panic");
            });
        }));
        assert!(res.is_err());
        {
            let st = cache.state.read().unwrap_or_else(PoisonError::into_inner);
            assert!(
                st.nodes.0.is_none() && st.nodes.1.is_none() && st.nodes.2.is_none(),
                "mismatched Ln2Nodes shares must never be restored"
            );
            assert_eq!(st.buf.len(), 5);
        }

        // Subsequent miss rebuilds cleanly and matches LN2_TABLE.
        let mut next = vec![0u64; 6];
        cached(&[], &cache, &mut next, ln2_build);
        assert_eq!(next, &LN2_TABLE[LN2_LIMBS - 6..]);
    }

    // ─── BUG-CONSTS-05: Pi::p and pi_end u128 overflow bounds ────────────────

    #[test]
    fn test_pi_end_and_p_max_valid() {
        let end = pi_end(7_102_911);
        assert!(end <= 9_649_387, "pi_end(7_102_911) = {end} exceeded bound");
        let p = Pi::p(9_649_386);
        assert!(p > 0);
        // Check exact polynomial value against u128::MAX margin.
        assert_eq!(u128::MAX - p, 109_553_989_387_990_548_277_077_993_513_460);
    }

    #[test]
    #[should_panic(expected = "9,649,386")]
    fn test_pi_end_overflow_panics() {
        let _ = pi_end(7_102_912);
    }

    #[test]
    #[should_panic(expected = "9,649,386")]
    fn test_pi_p_overflow_panics() {
        let _ = Pi::p(9_649_387);
    }

    // ─── BUG-CONSTS-06: reused buf, guards & small static smoke tests ────────

    #[test]
    fn test_ln2_build_reused_nonzero_buf() {
        let mut nodes = Ln2Nodes::new();
        // Pre-filled shorter, equal, and longer non-zero Vecs must all produce exact LN2_TABLE.
        let mut buf = vec![0xdead_beef_u64; 1];
        ln2_build(&mut nodes, &mut buf, 4);
        assert_eq!(buf.len(), 4);
        assert_eq!(&buf[1..], &LN2_TABLE[LN2_LIMBS - 3..]);

        // Re-running at the same len with a dirty longer Vec must also match exactly.
        buf = vec![u64::MAX; 16];
        ln2_build(&mut nodes, &mut buf, 4);
        assert_eq!(buf.len(), 4);
        assert_eq!(&buf[1..], &LN2_TABLE[LN2_LIMBS - 3..]);

        // Extending to a larger len with a dirty equal-length Vec.
        buf = vec![0x5555_5555_5555_5555_u64; 8];
        ln2_build(&mut nodes, &mut buf, 8);
        assert_eq!(buf.len(), 8);
        assert_eq!(&buf[1..], &LN2_TABLE[LN2_LIMBS - 7..]);
    }

    #[test]
    fn test_pi_build_reused_nonzero_buf_and_idempotent() {
        let mut node = None;
        let mut buf = vec![u64::MAX; 12];
        pi_build(&mut node, &mut buf, 1);
        assert_eq!(buf, vec![3]);

        buf = vec![0xaaaa_aaaa_aaaa_aaaa_u64; 12];
        pi_build(&mut node, &mut buf, 5);
        assert_eq!(buf.len(), 5);
        assert_eq!(&buf[1..], &PI_TABLE[PI_LIMBS - 4..]);

        // Same-len call is idempotent even with dirty buf.
        buf = vec![0x1111_2222_3333_4444_u64; 3];
        pi_build(&mut node, &mut buf, 5);
        assert_eq!(buf.len(), 5);
        assert_eq!(&buf[1..], &PI_TABLE[PI_LIMBS - 4..]);
    }

    #[test]
    #[should_panic(expected = "len >= 1")]
    fn test_pi_build_zero_len_panics() {
        let mut node = None;
        let mut buf = Vec::new();
        pi_build(&mut node, &mut buf, 0);
    }

    #[test]
    #[should_panic(expected = "cannot shrink")]
    fn test_pi_build_shrink_panics() {
        let mut node = None;
        let mut buf = Vec::new();
        pi_build(&mut node, &mut buf, 5);
        pi_build(&mut node, &mut buf, 3);
    }

    #[test]
    #[should_panic(expected = "cannot shrink")]
    fn test_ln2_build_shrink_panics() {
        let mut nodes = Ln2Nodes::new();
        let mut buf = Vec::new();
        ln2_build(&mut nodes, &mut buf, 5);
        ln2_build(&mut nodes, &mut buf, 3);
    }

    #[test]
    fn test_small_static_consts_match_tables() {
        for l in 1..=4 {
            let mut out = vec![0u64; l];
            ln2_static_sum::<8>(&mut out, 1).unwrap();
            assert_eq!(out, &LN2_TABLE[LN2_LIMBS - l..], "ln2_static_sum len {l}");

            let mut pi_out = vec![0u64; l];
            pi_static_sum::<8>(&mut pi_out).unwrap();
            assert_eq!(pi_out, &PI_TABLE[PI_LIMBS - l..], "pi_static_sum len {l}");
        }
        // Table-served static entries too.
        let mut out = [0u64; 3];
        ln2_static::<4>(&mut out).unwrap();
        assert_eq!(out, &LN2_TABLE[LN2_LIMBS - 3..]);
        ln2_static_unguarded::<4>(&mut out).unwrap();
        assert_eq!(out, &LN2_TABLE[LN2_LIMBS - 3..]);
        pi_static::<4>(&mut out).unwrap();
        assert_eq!(out, &PI_TABLE[PI_LIMBS - 3..]);
    }

    // ─── Additional edge-case & regression tests ─────────────────────────────

    #[test]
    fn test_cached_unwind_rejects_mutated_and_empty_range_nodes() {
        let cache = DynCache::<Option<RangeNode>>::new(None);
        let mut out = vec![0u64; 4];
        cached(&[], &cache, &mut out, |node, buf, len| {
            *node = Some(RangeNode { a: 1, b: 100 });
            *buf = synth_buf(len);
        });
        assert_eq!(
            cache
                .state
                .read()
                .unwrap()
                .nodes
                .as_ref()
                .map(|n| n.range()),
            Some((1, 100))
        );

        // Build mutates `node` to a different start (50 instead of 1) with smaller end (80 <= 100)
        // and panics: BuildGuard must NOT restore the mutated node.
        let mut out2 = vec![0u64; 8];
        let res = catch_unwind(AssertUnwindSafe(|| {
            cached(&[], &cache, &mut out2, |node, _buf, _len| {
                *node = Some(RangeNode { a: 50, b: 80 });
                panic!("mutated start then panicked");
            });
        }));
        assert!(res.is_err());
        assert_eq!(
            cache.state.read().unwrap().nodes,
            None,
            "mutated-range node must not be restored on unwind"
        );

        // Re-populate with valid node, then mutate to an empty/inverted range [50, 50) and panic.
        let mut out3 = vec![0u64; 10];
        cached(&[], &cache, &mut out3, |node, buf, len| {
            *node = Some(RangeNode { a: 1, b: 120 });
            *buf = synth_buf(len);
        });
        let mut out4 = vec![0u64; 12];
        let res = catch_unwind(AssertUnwindSafe(|| {
            cached(&[], &cache, &mut out4, |node, _buf, _len| {
                *node = Some(RangeNode { a: 50, b: 50 });
                panic!("corrupted empty range then panicked");
            });
        }));
        assert!(res.is_err());
        assert_eq!(
            cache.state.read().unwrap().nodes,
            None,
            "invalid empty-range node must not be restored on unwind"
        );
    }

    #[test]
    fn test_cached_unwind_wakes_waiting_threads() {
        let cache = Arc::new(DynCache::<MockNodes>::new(MockNodes::default()));
        let entered = Arc::new(Barrier::new(2));
        let release_panic = Arc::new(std::sync::atomic::AtomicBool::new(false));

        let c1 = Arc::clone(&cache);
        let e1 = Arc::clone(&entered);
        let r1 = Arc::clone(&release_panic);
        let panicker = thread::spawn(move || {
            let mut out = vec![0u64; 8];
            let res = catch_unwind(AssertUnwindSafe(|| {
                cached(&[], &c1, &mut out, |_nodes, _buf, _len| {
                    e1.wait();
                    while !r1.load(Ordering::Acquire) {
                        thread::yield_now();
                    }
                    panic!("first builder fails");
                });
            }));
            assert!(res.is_err());
        });

        // Wait until `panicker` owns the build slot, then launch a waiter that blocks on `built`.
        entered.wait();
        let c2 = Arc::clone(&cache);
        let waiter = thread::spawn(move || {
            let mut out = vec![0u64; 8];
            cached(&[], &c2, &mut out, |nodes, buf, len| {
                nodes.end = Some(len as u64);
                *buf = synth_buf(len);
            });
            out
        });

        // Give the waiter a moment to reach the Condvar, then release the panicking builder.
        thread::yield_now();
        release_panic.store(true, Ordering::Release);
        panicker.join().unwrap();
        assert_eq!(waiter.join().unwrap(), &synth_buf(9)[1..]);
    }

    #[test]
    #[should_panic(expected = "9,649,386")]
    fn test_pi_end_usize_max_panics() {
        let _ = pi_end(usize::MAX);
    }

    #[test]
    fn test_ln2_build_zero_len_clears_dirty_buf() {
        let mut nodes = Ln2Nodes::new();
        let mut buf = vec![0xdead_beef_u64; 5];
        ln2_build(&mut nodes, &mut buf, 0);
        assert!(buf.is_empty());
    }

    #[test]
    #[should_panic(expected = "all None or all Some")]
    fn test_ln2_build_partial_nodes_panics() {
        let mut nodes = Ln2Nodes::new();
        bin_split_extend(&Ln2A1::DYN_CTX, &mut nodes.0, 1, ln2_ends(4)[0]);
        let mut buf = Vec::new();
        ln2_build(&mut nodes, &mut buf, 8);
    }

    #[cfg(not(miri))]
    #[test]
    fn test_pi_build_section_marking() {
        use std::sync::atomic::AtomicBool;
        static SAW_SECTION: AtomicBool = AtomicBool::new(false);
        fn spy_sqrt(x: &mut [u64], root: &mut [u64]) {
            SAW_SECTION.store(crate::utils::in_section(), Ordering::SeqCst);
            sqrt_approx_dyn(x, root);
        }

        // Serial branch (`len = 16`, well below `consts.dyn_pi_par`): `pi_root` is NOT in a section.
        let mut node = None;
        let mut buf = Vec::new();
        SAW_SECTION.store(true, Ordering::SeqCst);
        pi_build_with(&mut node, &mut buf, 16, spy_sqrt);
        assert!(
            !SAW_SECTION.load(Ordering::SeqCst),
            "serial pi_build must not mark pi_root as in_section"
        );
        assert_eq!(&buf[1..], &PI_TABLE[PI_LIMBS - 15..]);
        assert!(!crate::utils::in_section());

        // Parallel branch (`len = 128`, above `consts.dyn_pi_par = 104`): when `pool_width() > 1`,
        // `pi_root` MUST run inside `section(...)` and `SECTION` must be restored afterward.
        let mut par_node = None;
        SAW_SECTION.store(false, Ordering::SeqCst);
        pi_build_with(&mut par_node, &mut buf, 128, spy_sqrt);
        if crate::utils::pool_width() > 1 {
            assert!(
                SAW_SECTION.load(Ordering::SeqCst),
                "parallel pi_build must wrap pi_root in section(...)"
            );
        }
        assert_eq!(&buf[1..], &PI_TABLE[PI_LIMBS - 127..]);
        assert!(!crate::utils::in_section());
    }

    #[cfg(not(miri))]
    #[test]
    fn test_cached_rayon_scope_fanout_no_stack_overflow() {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(2)
            .stack_size(512 * 1024)
            .build()
            .unwrap();
        let cache = Arc::new(DynCache::<MockNodes>::new(MockNodes::default()));
        let builds = Arc::new(AtomicUsize::new(0));
        let depth = Arc::new(Depth(AtomicUsize::new(0)));

        #[inline(never)]
        fn task(cache: &DynCache<MockNodes>, builds: &AtomicUsize, depth: &Depth) -> Vec<u64> {
            let mut stack_buf = [0u64; 1024]; // 8 KiB on worker stack
            let buf = core::hint::black_box(&mut stack_buf[..16]);
            cached(&[], cache, buf, |nodes, out, len| {
                builds.fetch_add(1, Ordering::SeqCst);
                // Give the other worker time to pick up queued scope tasks while building.
                depth.hold(|| {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                    let (a, b) = rayon::join(|| 20usize, || 22usize);
                    assert_eq!(a + b, 42);
                });
                nodes.end = Some(len as u64);
                *out = synth_buf(len);
            });
            buf.to_vec()
        }

        let results = pool.install(|| {
            let mut slots: Vec<Option<Vec<u64>>> = vec![None; 160];
            rayon::scope(|s| {
                for slot in &mut slots {
                    let cache = Arc::clone(&cache);
                    let builds = Arc::clone(&builds);
                    let depth = Arc::clone(&depth);
                    s.spawn(move |_| {
                        *slot = Some(task(&cache, &builds, &depth));
                    });
                }
            });
            slots
        });

        let expected = synth_buf(17);
        for r in results {
            assert_eq!(r.unwrap(), &expected[1..]);
        }
        assert!((1..=160).contains(&builds.load(Ordering::SeqCst)));
        assert_eq!(depth.0.load(Ordering::SeqCst), 1);
    }

    // ─── OPT-CONSTS-02: geometric 1.25x cache growth & cap safety ────────────

    #[test]
    fn test_cached_geometric_growth_and_cap_safety() {
        // Cold builds stay exact `out_len + 1` (0% cold overhead).
        assert_eq!(cached_target_len(16, 0, PI_MAX_CACHE_LEN), 17);
        assert_eq!(cached_target_len(1025, 0, PI_MAX_CACHE_LEN), 1026);
        assert_eq!(cached_target_len(1025, 0, usize::MAX), 1026);

        // Warm small extensions grow geometrically by 1.25x (`prev + prev / 4`).
        assert_eq!(cached_target_len(1026, 1026, PI_MAX_CACHE_LEN), 1282);
        assert_eq!(cached_target_len(1282, 1282, PI_MAX_CACHE_LEN), 1602);
        // Large jumps exceeding 1.25x stay exact `out_len + 1`.
        assert_eq!(cached_target_len(4096, 1026, PI_MAX_CACHE_LEN), 4097);

        // Cap safety near `PI_MAX_CACHE_LEN`: overshoot clamps cleanly without tripping `Pi::p`.
        assert!(pi_end(PI_MAX_CACHE_LEN - 1) <= PI_MAX_TERM as u64 + 1);
        assert_eq!(
            cached_target_len(6_500_000, 6_000_000, PI_MAX_CACHE_LEN),
            PI_MAX_CACHE_LEN
        );
        assert_eq!(
            cached_target_len(PI_MAX_CACHE_LEN - 1, PI_MAX_CACHE_LEN - 4, PI_MAX_CACHE_LEN),
            PI_MAX_CACHE_LEN
        );
        // Explicitly invalid request past the cap is never silently shrunk.
        assert_eq!(
            cached_target_len(PI_MAX_CACHE_LEN, PI_MAX_CACHE_LEN - 4, PI_MAX_CACHE_LEN),
            PI_MAX_CACHE_LEN + 1
        );

        // End-to-end capped mock cache: verify exact build sizes and top-limb slicing.
        let cache = DynCache::<MockNodes>::new(MockNodes::default());
        let mut built_lens = Vec::new();
        let cap = 40usize;
        let run = |len: usize, built_lens: &mut Vec<usize>| {
            let mut out = vec![0u64; len];
            cached_capped(&[], &cache, &mut out, cap, |nodes, buf, target| {
                built_lens.push(target);
                nodes.end = Some(target as u64);
                // Store MSB-aligned synthetic limbs from a common 64-limb reference so top-`len`
                // slices match across every build length.
                let ref_buf = synth_buf(64);
                *buf = ref_buf[64 - target..].to_vec();
            });
            out
        };
        let ref_buf = synth_buf(64);
        assert_eq!(run(16, &mut built_lens), &ref_buf[64 - 16..]);
        assert_eq!(built_lens, vec![17]);
        // Warm +1 extension grows 17 -> 17 + 4 = 21.
        assert_eq!(run(17, &mut built_lens), &ref_buf[64 - 17..]);
        assert_eq!(built_lens, vec![17, 21]);
        // 18..=20 are pure cache hits (zero additional builds).
        for l in 18..=20 {
            assert_eq!(run(l, &mut built_lens), &ref_buf[64 - l..]);
        }
        assert_eq!(built_lens, vec![17, 21]);
        // 21 grows 21 -> 26; 26 grows 26 -> 32; 32 grows 32 -> 40 (exact cap); 39 hits.
        assert_eq!(run(21, &mut built_lens), &ref_buf[64 - 21..]);
        assert_eq!(run(26, &mut built_lens), &ref_buf[64 - 26..]);
        assert_eq!(run(32, &mut built_lens), &ref_buf[64 - 32..]);
        assert_eq!(run(39, &mut built_lens), &ref_buf[64 - 39..]);
        assert_eq!(built_lens, vec![17, 21, 26, 32, 40]);

        // End-to-end incremental unit-step sweep on real `pi_build` and `ln2_build` (16..=80):
        // O(log K) builds instead of 65 linear rebuilds, exact match against `PI_TABLE`/`LN2_TABLE`.
        let pi_cache = DynCache::<Option<DynNodeHyper<Pi>>>::new(None);
        let mut pi_builds = 0usize;
        for l in 16..=80 {
            let mut out = vec![0u64; l];
            cached_capped(&[], &pi_cache, &mut out, PI_MAX_CACHE_LEN, |n, b, t| {
                pi_builds += 1;
                pi_build(n, b, t);
            });
            assert_eq!(out, &PI_TABLE[PI_LIMBS - l..], "pi incremental len {l}");
        }
        assert!(
            pi_builds <= 10,
            "expected O(log K) geometric pi builds over 65 unit steps, got {pi_builds}"
        );

        let ln2_cache = DynCache::<Ln2Nodes>::new(Ln2Nodes::new());
        let mut ln2_builds = 0usize;
        for l in 16..=80 {
            let mut out = vec![0u64; l];
            cached_capped(&[], &ln2_cache, &mut out, usize::MAX, |n, b, t| {
                ln2_builds += 1;
                ln2_build(n, b, t);
            });
            assert_eq!(out, &LN2_TABLE[LN2_LIMBS - l..], "ln2 incremental len {l}");
        }
        assert!(
            ln2_builds <= 10,
            "expected O(log K) geometric ln2 builds over 65 unit steps, got {ln2_builds}"
        );
    }

    // ─── OPT-CONSTS-04: static out-slice paths (len << N and full-N tight) ──

    #[test]
    fn test_static_consts_small_and_full_n_exact() {
        // Miri-friendly sizes exercising both `len << N` (len = 1, 2, 4 in N = 16/32)
        // and full-`N` capacity bounds (`N - 3` guarded / `N - 2` unguarded, plus error path).
        fn check_n<const N: usize>(lens: &[usize]) {
            // Empty outputs at tight N >= 3.
            let mut empty = [];
            ln2_static_sum::<N>(&mut empty, 0).unwrap();
            ln2_static_sum::<N>(&mut empty, 1).unwrap();
            pi_static_sum::<N>(&mut empty).unwrap();

            for &l in lens {
                let mut ln2_out = vec![0xdead_beef_u64; l];
                ln2_static_sum::<N>(&mut ln2_out, 1).unwrap();
                assert_eq!(ln2_out, &LN2_TABLE[LN2_LIMBS - l..], "ln2 N={N} len={l}");

                let mut pi_out = vec![0xdead_beef_u64; l];
                pi_static_sum::<N>(&mut pi_out).unwrap();
                assert_eq!(pi_out, &PI_TABLE[PI_LIMBS - l..], "pi N={N} len={l}");
            }

            // Full-`N` capacity exact match + 1-past-capacity `CapacityError`.
            let full = N - 3;
            let mut ln2_full = vec![0u64; full];
            ln2_static_sum::<N>(&mut ln2_full, 1).unwrap();
            assert_eq!(
                ln2_full,
                &LN2_TABLE[LN2_LIMBS - full..],
                "ln2 full N={N} len={full}"
            );
            assert_eq!(
                ln2_static_sum::<N>(&mut vec![0u64; full + 1], 1),
                Err(CapacityError { min_n: N + 1 })
            );

            // Unguarded `ln2_static_sum` at `len = N - 2` (C0 + S1 - S2 + S3: within 4 ulps).
            let mut ln2_ung = vec![0u64; N - 2];
            ln2_static_sum::<N>(&mut ln2_ung, 0).unwrap();
            let want_ung = &LN2_TABLE[LN2_LIMBS - (N - 2)..];
            let (mut hi, lo) = if ln2_ung.iter().rev().le(want_ung.iter().rev()) {
                (want_ung.to_vec(), &ln2_ung[..])
            } else {
                (ln2_ung.clone(), want_ung)
            };
            let borrow = sub_buf(&mut hi, lo);
            assert!(
                !borrow && hi[0] <= 4 && hi[1..].iter().all(|&l| l == 0),
                "ln2 unguarded N={N} out of 4-ulp bound: diff={hi:#x?}"
            );

            let mut pi_full = vec![0u64; full];
            pi_static_sum::<N>(&mut pi_full).unwrap();
            assert_eq!(
                pi_full,
                &PI_TABLE[PI_LIMBS - full..],
                "pi full N={N} len={full}"
            );
            assert_eq!(
                pi_static_sum::<N>(&mut vec![0u64; full + 1]),
                Err(CapacityError { min_n: N + 1 })
            );
        }

        check_n::<6>(&[1, 2]);
        check_n::<16>(&[1, 2, 4, 8]);
        #[cfg(not(miri))]
        {
            check_n::<64>(&[1, 4, 16, 32]);
            check_n::<256>(&[1, 8, 32, 64, 128]);
        }
    }

    // ─── OPT-CONSTS-01 & OPT-CONSTS-07: Machin ln2 & Pi tail bounds ──────────

    #[test]
    fn test_ln2_ends_tail_bounds() {
        let specs: [(f64, u64, fn(u64, i64) -> u64, i64); 3] = [
            (676.0f64.log2(), 4, Ln2A1::tail_bits, 2),
            ((4801.0f64 * 4801.0).log2(), 1, Ln2A2::tail_bits, 0),
            ((8749.0f64 * 8749.0).log2(), 1, Ln2A3::tail_bits, 0),
        ];
        for n in [1u64, 2, 10, 100, 1_000, 10_000, 100_000, 1_000_000] {
            let denom = (2 * n + 1).ilog2() as u64;
            for &(rate, lead, tail_bits, shift) in &specs {
                let got = tail_bits(n, shift);
                let exact = ((n as f64) * rate).floor() as u64 + denom;
                assert!(
                    got <= exact.saturating_sub(lead + 1),
                    "Ln2Machin tail_bits({n}) = {got} exceeded exact bound"
                );
            }
        }
        for len in (0..=256usize).chain([512, 1024, 1025, 2048, 4096, 100_000]) {
            let bits = 64 * (len as u64 + 1);
            let [n1, n2, n3] = ln2_ends(len);
            assert!(n1 >= 2 && n2 >= 2 && n3 >= 2);
            assert!(Ln2A1::tail_bits(n1, 2) >= bits && Ln2A1::tail_bits(n1 - 1, 2) < bits);
            assert!(Ln2A2::tail_bits(n2, 0) >= bits && Ln2A2::tail_bits(n2 - 1, 0) < bits);
            assert!(Ln2A3::tail_bits(n3, 0) >= bits && Ln2A3::tail_bits(n3 - 1, 0) < bits);
        }
    }

    #[test]
    fn test_pi_tail_bits_bound_and_past_table_accuracy() {
        // Strict lower bound on `n * (15 + log2(PI_POW / 72)) - lead - 1`.
        let exact_per_term = PI_SHIFT as f64 + ((PI_POW as f64) / 72.0).log2();
        assert!(exact_per_term > 47.110413);
        for n in [1u64, 2, 10, 100, 1_000, 10_000, 100_000, PI_MAX_TERM as u64] {
            let lead = 128 - (13591409 + 545140134 * n as u128).leading_zeros() as u64;
            let got = Pi::tail_bits(n, PI_SHIFT as i64);
            let exact = ((n as f64) * exact_per_term).floor() as u64;
            assert!(
                got <= exact.saturating_sub(lead + 1),
                "Pi::tail_bits({n}) = {got} exceeded exact bound"
            );
        }

        #[cfg(not(miri))]
        {
            // Full-table (1024 limbs) and past-table (1040 limbs) agreement against a higher-precision
            // 1060-limb build and against the static series entries.
            let mut pi_ref = Vec::new();
            pi_build(&mut None, &mut pi_ref, 1061);
            assert_eq!(&pi_ref[pi_ref.len() - PI_LIMBS..], &PI_TABLE[..]);

            let mut pi_1040 = Vec::new();
            pi_build(&mut None, &mut pi_1040, 1041);
            assert_eq!(
                &pi_1040[1..],
                &pi_ref[pi_ref.len() - 1040..],
                "pi_build past-table 1040 limbs"
            );

            let (pi_st, ln2_st) = thread::Builder::new()
                .stack_size(8 * 1024 * 1024)
                .spawn(|| {
                    let mut pi_st = vec![0u64; 1040];
                    pi_static::<1050>(&mut pi_st).unwrap();
                    let mut ln2_st = vec![0u64; 1040];
                    ln2_static::<1050>(&mut ln2_st).unwrap();
                    (pi_st, ln2_st)
                })
                .unwrap()
                .join()
                .unwrap();
            assert_eq!(
                pi_st.as_slice(),
                &pi_ref[pi_ref.len() - 1040..],
                "pi_static past-table 1040 limbs"
            );

            let mut ln2_ref = Vec::new();
            ln2_build(&mut Ln2Nodes::new(), &mut ln2_ref, 1061);
            assert_eq!(&ln2_ref[ln2_ref.len() - LN2_LIMBS..], &LN2_TABLE[..]);

            let mut ln2_1040 = Vec::new();
            ln2_build(&mut Ln2Nodes::new(), &mut ln2_1040, 1041);
            assert_eq!(
                &ln2_1040[1..],
                &ln2_ref[ln2_ref.len() - 1040..],
                "ln2_build past-table 1040 limbs"
            );

            assert_eq!(
                ln2_st.as_slice(),
                &ln2_ref[ln2_ref.len() - 1040..],
                "ln2_static past-table 1040 limbs"
            );
        }
    }
}
