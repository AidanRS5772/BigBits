#[cfg(feature = "std")]
use core::cell::Cell;
#[cfg(feature = "std")]
use core::mem;
use core::mem::MaybeUninit;
#[cfg(feature = "std")]
use core::sync::atomic::{AtomicU8, Ordering};
#[cfg(feature = "std")]
use std::sync::{Condvar, Mutex, PoisonError, RwLock};

#[cfg(feature = "std")]
use crate::tuning::k;
#[cfg(feature = "std")]
use crate::utils::div::div_dyn;
#[cfg(feature = "std")]
use crate::utils::mul::mul_dyn;
#[cfg(feature = "std")]
use crate::utils::series::{join2, ratio_to_fraction_dyn, DynHyperCtx, DynNodeBBP, DynNodeHyper};
#[cfg(feature = "std")]
use crate::utils::sqrt::sqrt_approx_dyn;
use crate::utils::{
    assume_init_ref, init_copy, init_zero,
    mul::{hi_mul_static, mul_prim},
    series::{
        bin_split, bin_split_tree, ratio_to_fraction_static, BBPSeries, Bbp, Hyper, Node, Series,
        Shift, StaticHyperCtx, StaticNodeBBP, StaticNodeHyper, WideHyperSeries,
    },
    sqrt::sqrt_approx_static,
    utils::{add_buf, add_mul, buf_len, shl_buf, shr_buf, sub_buf},
    CapacityError, StaticScratch,
};
#[cfg(feature = "std")]
use crate::utils::{section, DynScratch};

// Whether a cache extension builds in parallel: new * (cached^2 + half^2) >= cutoff * half^2, in
// output limbs (`consts.dyn_<ln2|pi>_par` and `_par_half`). Saturating, so every knob value is
// valid (invariant 1); the same as the plain products wherever those don't overflow.
#[cfg(feature = "std")]
fn cache_par(new: u64, cached: u64, cutoff: u64, half: u64) -> bool {
    let half_sq = half.saturating_mul(half);
    new.saturating_mul(cached.saturating_mul(cached).saturating_add(half_sq))
        >= cutoff.saturating_mul(half_sq)
}

/// Builds or strictly extends a binary-splitting tree in `node` to cover `[start, end)`.
///
/// # Panics
/// - If `start >= end`.
/// - If `node` is `Some(old)` and `old.range().0 >= old.range().1`, `old.range().0 != start`,
///   or `old.range().1 >= end`.
pub fn bin_split_extend<'a, N>(ctx: &N::Ctx, node: &'a mut Option<N>, start: u64, end: u64) -> &'a N
where
    N: Node + Send,
    N::Ctx: Sync,
{
    assert!(start < end, "bin_split_extend requires start < end");
    let s = match node.as_ref() {
        Some(old) => {
            let (old_start, old_end) = old.range();
            assert!(
                old_start < old_end,
                "bin_split_extend cached node has invalid range [{old_start}, {old_end})"
            );
            assert_eq!(
                old_start, start,
                "bin_split_extend requires cached start ({old_start}) == start ({start})"
            );
            assert!(
                old_end < end,
                "bin_split_extend requires cached end ({old_end}) < end ({end})"
            );
            let new = bin_split_tree::<N>(ctx, old_end, end, false);
            let old = node.take().unwrap();
            N::merge(ctx, old, new)
        }
        None => bin_split_tree::<N>(ctx, start, end, false),
    };
    node.insert(s)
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
trait CacheNodes: Default {
    fn is_consistent(&self) -> bool;
    fn consistent_range(&self) -> Option<(u64, u64)>;
}

#[cfg(feature = "std")]
impl<N: Node> CacheNodes for Option<N> {
    fn is_consistent(&self) -> bool {
        match self {
            None => true,
            Some(s) => {
                let (a, b) = s.range();
                a < b
            }
        }
    }

    fn consistent_range(&self) -> Option<(u64, u64)> {
        self.as_ref().and_then(|s| {
            let (a, b) = s.range();
            (a < b).then_some((a, b))
        })
    }
}

#[cfg(feature = "std")]
impl CacheNodes for Ln2Nodes {
    fn is_consistent(&self) -> bool {
        match self {
            (None, None, None, None) => true,
            (Some(a), Some(b), Some(c), Some(d)) => {
                let r = a.range();
                r.0 < r.1 && b.range() == r && c.range() == r && d.range() == r
            }
            _ => false,
        }
    }

    fn consistent_range(&self) -> Option<(u64, u64)> {
        match self {
            (Some(a), Some(b), Some(c), Some(d)) => {
                let r = a.range();
                (r.0 < r.1 && b.range() == r && c.range() == r && d.range() == r).then_some(r)
            }
            _ => None,
        }
    }
}

#[cfg(feature = "std")]
const BUILD_IDLE: u8 = 0;
#[cfg(feature = "std")]
const BUILD_ON_POOL: u8 = 1;
#[cfg(feature = "std")]
const BUILD_EXTERNAL: u8 = 2;

// Cap recursive `rayon::yield_now()` nesting on a worker while another Rayon worker builds, so
// high-fan-out `rayon::scope` workloads never overflow the worker stack while still letting
// shallow waiters steal and help execute the builder's parallel subtasks.
#[cfg(feature = "std")]
const MAX_ON_POOL_YIELD_DEPTH: usize = 4;

#[cfg(feature = "std")]
thread_local! {
    static CACHED_YIELD_DEPTH: Cell<usize> = const { Cell::new(0) };
}

#[cfg(feature = "std")]
fn yield_on_pool_tracked() -> Option<rayon::Yield> {
    struct DepthGuard(usize);
    impl Drop for DepthGuard {
        fn drop(&mut self) {
            CACHED_YIELD_DEPTH.set(self.0);
        }
    }
    let prev = CACHED_YIELD_DEPTH.get();
    let _g = DepthGuard(prev);
    CACHED_YIELD_DEPTH.set(prev + 1);
    rayon::yield_now()
}

#[cfg(feature = "std")]
struct DynCacheState<T> {
    nodes: T,
    buf: Vec<u64>,
}

#[cfg(feature = "std")]
struct DynCache<T> {
    state: RwLock<DynCacheState<T>>,
    building: Mutex<u8>,
    owner_flag: AtomicU8,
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
            building: Mutex::new(BUILD_IDLE),
            owner_flag: AtomicU8::new(BUILD_IDLE),
            built: Condvar::new(),
        }
    }
}

#[cfg(feature = "std")]
fn cached<T: CacheNodes>(
    table: &[u64],
    cache: &DynCache<T>,
    out: &mut [u64],
    build: impl FnOnce(&mut T, &mut Vec<u64>, usize),
) {
    struct BuildGuard<'a, T: CacheNodes> {
        cache: &'a DynCache<T>,
        nodes: T,
        buf: Vec<u64>,
        prev_range: Option<(u64, u64)>,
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
                    let mut c = self
                        .cache
                        .state
                        .write()
                        .unwrap_or_else(PoisonError::into_inner);
                    c.nodes = mem::take(&mut self.nodes);
                }
            }
            // Release the build slot only after `cache.state` is committed or restored so no
            // waiting thread can observe a stale or missing tree.
            let mut owner = self
                .cache
                .building
                .lock()
                .unwrap_or_else(PoisonError::into_inner);
            *owner = BUILD_IDLE;
            self.cache.owner_flag.store(BUILD_IDLE, Ordering::Release);
            self.cache.built.notify_all();
        }
    }

    let get = |c: &DynCacheState<T>, out: &mut [u64]| {
        let hit = out.len() < c.buf.len();
        if hit {
            out.copy_from_slice(&c.buf[c.buf.len() - out.len()..]);
        }
        hit
    };
    if from_table(table, out)
        || get(
            &cache.state.read().unwrap_or_else(PoisonError::into_inner),
            out,
        )
    {
        return;
    }

    // Serialize cache-miss extensions without deadlocking rayon's pool or overflowing worker stacks:
    // - Non-rayon threads block on `built` (`Condvar`).
    // - If a non-rayon thread owns the build (`BUILD_EXTERNAL`), waiting rayon workers must keep
    //   driving pool work via `rayon::yield_now()` so the external builder's `join2`/scope tasks
    //   cannot starve.
    // - If a rayon worker owns the build (`BUILD_ON_POOL`), it drives its own parallel subtasks
    //   even if other workers sleep; waiting workers yield up to `MAX_ON_POOL_YIELD_DEPTH` to
    //   help steal subtasks and then sleep on `built` (waking whenever owner leaves `BUILD_ON_POOL`)
    //   so high-fan-out `rayon::scope` workloads never blow worker stacks.
    let on_pool = rayon::current_thread_index().is_some();
    let mut guard = loop {
        if on_pool {
            let owner = cache.owner_flag.load(Ordering::Acquire);
            if owner == BUILD_EXTERNAL
                || (owner == BUILD_ON_POOL && CACHED_YIELD_DEPTH.get() < MAX_ON_POOL_YIELD_DEPTH)
            {
                if !matches!(yield_on_pool_tracked(), Some(rayon::Yield::Executed)) {
                    std::thread::yield_now();
                }
                if cache.owner_flag.load(Ordering::Acquire) == BUILD_IDLE
                    && get(
                        &cache.state.read().unwrap_or_else(PoisonError::into_inner),
                        out,
                    )
                {
                    return;
                }
                continue;
            }
        }

        let mut owner = cache
            .building
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if *owner == BUILD_IDLE {
            let prev_nodes = {
                let mut c = cache.state.write().unwrap_or_else(PoisonError::into_inner);
                if get(&c, out) {
                    return;
                }
                mem::take(&mut c.nodes)
            };
            let prev_range = prev_nodes.consistent_range();
            let tag = if on_pool {
                BUILD_ON_POOL
            } else {
                BUILD_EXTERNAL
            };
            *owner = tag;
            cache.owner_flag.store(tag, Ordering::Release);
            break BuildGuard {
                cache,
                nodes: prev_nodes,
                buf: Vec::new(),
                prev_range,
                committed: false,
            };
        }

        if on_pool {
            if *owner == BUILD_ON_POOL && CACHED_YIELD_DEPTH.get() >= MAX_ON_POOL_YIELD_DEPTH {
                let _owner = cache
                    .built
                    .wait_while(owner, |o| *o == BUILD_ON_POOL)
                    .unwrap_or_else(PoisonError::into_inner);
                drop(_owner);
                if get(
                    &cache.state.read().unwrap_or_else(PoisonError::into_inner),
                    out,
                ) {
                    return;
                }
            } else {
                drop(owner);
                if !matches!(yield_on_pool_tracked(), Some(rayon::Yield::Executed)) {
                    std::thread::yield_now();
                }
            }
        } else {
            let _owner = cache
                .built
                .wait_while(owner, |o| *o != BUILD_IDLE)
                .unwrap_or_else(PoisonError::into_inner);
            drop(_owner);
            if get(
                &cache.state.read().unwrap_or_else(PoisonError::into_inner),
                out,
            ) {
                return;
            }
        }
    };

    build(&mut guard.nodes, &mut guard.buf, out.len() + 1);
    assert_eq!(
        guard.buf.len(),
        out.len() + 1,
        "cached build must produce out.len() + 1 limbs"
    );
    out.copy_from_slice(&guard.buf[1..]);
    guard.committed = true;
    let nodes = mem::take(&mut guard.nodes);
    let buf = mem::take(&mut guard.buf);
    {
        let mut c = cache.state.write().unwrap_or_else(PoisonError::into_inner);
        if buf.len() > c.buf.len() {
            if nodes.is_consistent() {
                c.nodes = nodes;
            }
            c.buf = buf;
        }
    }
    drop(guard);
}

// $ln(2) = \frac{1}{192} \sum^{\infty}_{n=0}\left(\frac{128}{6n+1} + \frac{8}{6n+3} + \frac{8}{6n+5} + \frac{1}{2n+2}\right) 64^{-n}$
// $ln(2) = 2/3 \sum^{\infty}_{n=0} \frac{1}{6n+1} \; 64^{-n} + 1/24 \sum^{\infty}_{n=0} \frac{1}{6n+5} \; 64^{-n} + 1/72 \sum^{\infty}_{n=0} \frac{1}{2n+1} \; 64^{-n} + 1/384 \sum^{\infty}_{n=0} \frac{1}{n+1} \; 64^{-n} $
const LN2_CTX: Shift = Shift(6);

// 1 / ((A n + B) 64^n), summed from n = 0.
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

// Each series' weight 2^-k / d, as (d, k).
const LN2_W: [(u64, i64); 4] = [(3, -1), (3, 3), (9, 3), (3, 7)];

// The four series' terms [0, n) for len limbs: the most any of their tail bounds needs to
// reach a limb past len, which covers the shares' weights (at most 2^7 / 3 on a node's S).
pub(crate) fn ln2_end(len: usize) -> u64 {
    fn end<const A: u64, const B: u64>(bits: u64) -> u64 {
        Bbp::<Ln2S<A, B>>::new(LN2_CTX.0).range(bits).1
    }
    let bits = 64 * (len as u64 + 1);
    let ends = [end::<6, 1>, end::<6, 5>, end::<2, 1>, end::<1, 1>];
    ends.into_iter().map(|end| end(bits)).max().unwrap()
}

// t <- w S for a series' S = P / (Q 2^sh) and weight w = 2^-k / d: d scales Q's top
// dq.len() - 1 limbs into dq (finalize reads Q's top t.len() + 2), and 2^-k joins the
// shift. A tree from 0 sums its terms 64^-(n + 1), which the shift's -6 undoes.
fn ln2_share(
    (p, q, sh): (&[u64], &[u64], i64),
    (d, k): (u64, i64),
    dq: &mut [MaybeUninit<u64>],
    t: &mut [u64],
    finalize: fn(&[u64], &[u64], i64, &mut [u64]),
) {
    let q = &q[..buf_len(q)];
    let cut = q.len().saturating_sub(dq.len() - 1);
    let top = q.len() - cut;
    let dq_lo = init_copy(&mut dq[..top], &q[cut..]);
    let hi = mul_prim(dq_lo, d);
    dq[top].write(hi);
    // SAFETY: `dq[..top]` was initialized by `init_copy` and `dq[top]` by `write`.
    let dq = unsafe { assume_init_ref(&dq[..=top]) };
    finalize(p, &dq[..buf_len(dq)], sh + k - 6 + 64 * cut as i64, t);
}

#[cfg(feature = "std")]
pub(crate) type Ln2Nodes = (
    Option<DynNodeBBP<Ln2S<6, 1>>>,
    Option<DynNodeBBP<Ln2S<6, 5>>>,
    Option<DynNodeBBP<Ln2S<2, 1>>>,
    Option<DynNodeBBP<Ln2S<1, 1>>>,
);

// ln 2 at len limbs into buf: the sum of the series' shares, each extending its cached
// node and finalizing in its own task.
#[cfg(feature = "std")]
pub(crate) fn ln2_build(nodes: &mut Ln2Nodes, buf: &mut Vec<u64>, len: usize) {
    fn share<'a, S: BBPSeries>(
        node: &mut Option<DynNodeBBP<S>>,
        n: u64,
        w: (u64, i64),
        t: &'a mut [MaybeUninit<u64>],
    ) -> &'a mut [u64] {
        let s = match node {
            Some(old) if old.range() == (0, n) => &*old,
            _ => bin_split_extend(&LN2_CTX, node, 0, n),
        };
        let sh = (LN2_CTX.0 * (s.b - s.a)) as i64;
        let dq_len = t.len().checked_add(3).expect("scratch split size overflow");
        let mut scratch = DynScratch::acquire_for(dq_len);
        let dq = scratch.get_uninit(dq_len);
        let t = init_zero(t);
        ln2_share((&s.p, &s.q, sh), w, dq, t, ratio_to_fraction_dyn);
        t
    }

    struct ConsistentGuard<'a>(&'a mut Ln2Nodes);
    impl Drop for ConsistentGuard<'_> {
        fn drop(&mut self) {
            if !self.0.is_consistent() {
                *self.0 = (None, None, None, None);
            }
        }
    }

    let n = ln2_end(len);
    let have = match &*nodes {
        (None, None, None, None) => 0,
        (Some(a), Some(b), Some(c), Some(d)) => {
            let r = a.range();
            assert!(
                r.0 == 0 && b.range() == r && c.range() == r && d.range() == r,
                "ln2_build requires all four cached nodes to share the same [0, have) range"
            );
            r.1
        }
        _ => panic!("ln2_build requires cached nodes to be all None or all Some"),
    };
    assert!(
        n >= have,
        "ln2_build cannot shrink cached nodes (have {have} terms, need {n} for {len} limbs)"
    );
    // Rounded up, so a one-limb extension counts.
    let limbs = |terms: u64| (3 * terms).div_ceil(32);
    let par = cache_par(
        limbs(n - have),
        limbs(have),
        k::consts::dyn_ln2_par(),
        k::consts::dyn_ln2_par_half(),
    );
    let mut scratch =
        DynScratch::acquire_for(len.checked_mul(4).expect("scratch split size overflow"));
    let [t1, t2, t3, t4] = scratch.get_splits_uninit([len; 4]);
    let guard = ConsistentGuard(nodes);
    let (s1, s2, s3, s4) = &mut *guard.0;
    let [w1, w2, w3, w4] = LN2_W;
    let ((t1, t2), (t3, t4)) = join2(
        par,
        || join2(par, || share(s1, n, w1, t1), || share(s2, n, w2, t2)),
        || join2(par, || share(s3, n, w3, t3), || share(s4, n, w4, t4)),
    );
    buf.clear();
    buf.extend_from_slice(t1);
    for t in [t2, t3, t4] {
        let carry = add_buf(buf, t);
        debug_assert!(!carry, "ln(2) < 1");
    }
}

const LN2_BIN: &[u8] = include_bytes!("ln2.bin");
pub(crate) const LN2_LIMBS: usize = LN2_BIN.len() / 8;
const _: () = assert!(LN2_BIN.len() % 8 == 0, "ln2.bin must hold whole u64 limbs");
static LN2_TABLE: [u64; LN2_LIMBS] = limbs(LN2_BIN);

#[cfg(feature = "std")]
pub fn ln2_dyn(out: &mut [u64]) {
    static LN2: DynCache<Ln2Nodes> = DynCache::new((None, None, None, None));
    cached(&LN2_TABLE, &LN2, out, ln2_build);
}

#[inline(never)]
fn ln2_share_static<const N: usize, S: BBPSeries>(n: u64, w: (u64, i64), len: usize) -> [u64; N] {
    let s = bin_split::<StaticNodeBBP<N, S>>(&LN2_CTX, 0, n);
    let (mut dq, mut t) = (StaticScratch::<N>::new(), [0; N]);
    let dq = dq.get_uninit((len + 3).min(N));
    ln2_share(
        s.ratio(&LN2_CTX),
        w,
        dq,
        &mut t[..len],
        ratio_to_fraction_static::<N>,
    );
    t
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

    let n = ln2_end(len);
    let [w1, w2, w3, w4] = LN2_W;
    let mut buf = StaticScratch::<N>::new();
    let buf = init_copy(
        buf.get_uninit(len),
        &ln2_share_static::<N, Ln2S<6, 1>>(n, w1, len)[..len],
    );
    // The remaining three shares in turn, each summed as it comes.
    let mut add = |share: [u64; N]| {
        let carry = add_buf(buf, &share[..len]);
        debug_assert!(!carry, "ln(2) < 1");
    };
    add(ln2_share_static::<N, Ln2S<6, 5>>(n, w2, len));
    add(ln2_share_static::<N, Ln2S<2, 1>>(n, w3, len));
    add(ln2_share_static::<N, Ln2S<1, 1>>(n, w4, len));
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
#[cfg(feature = "std")]
const PI_CTX: DynHyperCtx = DynHyperCtx::new_shift(PI_SHIFT);

#[doc(hidden)]
pub struct Pi;
impl WideHyperSeries for Pi {
    const SIGNED: bool = true;
    const START: u64 = 1;
    // |term n| = (13591409 + 545140134 n) prod r(i) / (q(i) 2^s), and each r(i) / q(i) <
    // 72 / PI_POW < 2^-32.11, so the terms fall far faster than by half and the tail from n
    // is under twice term n.
    fn tail_bits(n: u64, s: i64) -> u64 {
        let s = s.max(0) as u64;
        let lead = 128 - (13591409 + 545140134 * n as u128).leading_zeros() as u64;
        n.saturating_mul(s + 32)
            .saturating_add(n / 10)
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

// Writes floor(x * 2^sh) into an already-zeroed `out`, which must fit the result.
fn shifted_zeroed(x: &[u64], sh: i64, out: &mut [u64]) {
    let x = &x[..buf_len(x)];
    if x.is_empty() {
        return;
    }
    let abs = sh.unsigned_abs();
    let v = (abs % 64) as u8;
    if sh >= 0 {
        let w = usize::try_from(abs / 64).expect("shifted result does not fit output buffer");
        let end = w
            .checked_add(x.len())
            .expect("shifted result does not fit output buffer");
        assert!(
            end <= out.len(),
            "shifted result does not fit output buffer"
        );
        out[w..end].copy_from_slice(x);
        let c = shl_buf(&mut out[w..], v);
        assert_eq!(c, 0, "shifted result does not fit output buffer");
    } else {
        let Ok(w) = usize::try_from(abs / 64) else {
            return;
        };
        if w < x.len() {
            let x = &x[w..];
            let n = x.len().min(out.len());
            assert!(
                x.len() <= n + 1,
                "shifted result does not fit output buffer"
            );
            if let Some(&hi) = x.get(n) {
                assert!(
                    n > 0 && v > 0 && hi >> v == 0,
                    "shifted result does not fit output buffer"
                );
                out[..n].copy_from_slice(&x[..n]);
                shr_buf(&mut out[..n], v);
                out[n - 1] |= hi << (64 - v);
            } else {
                out[..n].copy_from_slice(&x[..n]);
                shr_buf(&mut out[..n], v);
            }
        }
    }
}

// out <- floor(x * 2^sh), which must fit out.
pub(crate) fn shifted(x: &[u64], sh: i64, out: &mut [u64]) {
    out.fill(0);
    shifted_zeroed(x, sh, out);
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

// Expects `pt` to be zeroed by the caller (`pi_build` uses `init_zero`; `pi_ratio_static` uses `[0; N]`).
fn pi_denominator<'a>(
    (p, q, sh): (&[u64], &[u64], i64),
    qt: &'a mut [MaybeUninit<u64>],
    pt: &mut [u64],
    t: &'a mut [MaybeUninit<u64>],
) -> (&'a [u64], &'a [u64]) {
    let q = &q[..buf_len(q)];
    let a = 64 * (qt.len() as i64 - q.len() as i64) + q[q.len() - 1].leading_zeros() as i64;
    let qt = init_zero(qt);
    shifted_zeroed(q, a, qt);
    debug_assert!(
        pt.iter().all(|&l| l == 0),
        "pi_denominator expects zeroed pt"
    );
    shifted_zeroed(p, a - sh, pt);
    let t = init_zero(t);
    let c = add_mul(t, qt, 13591409);
    let borrow = sub_buf(t, pt);
    debug_assert!(c == 0 && !borrow, "T is positive and fits its limbs");
    (&qt[..buf_len(qt)], &t[..buf_len(t)])
}

fn pi_root(x: &mut [MaybeUninit<u64>], root: &mut [u64], sqrt: fn(&mut [u64], &mut [u64])) {
    let x = init_zero(x);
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
        scratch.get_splits_uninit([len, len, len + 1, len + 1, len, 2 * len]);
    let root = init_zero(root);
    let mut den = None;
    let den_ref = &mut den;
    let series = move || {
        let (node, qt, pt, t) = (node, qt, pt, t);
        let s = match node {
            Some(old) if old.range() == (1, n) => &*old,
            _ => bin_split_extend(&PI_CTX, node, 1, n),
        };
        debug_assert!(s.neg && !s.p.is_empty(), "S < 0");
        let pt = init_zero(pt);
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
            section(|| pi_root(x, root, sqrt));
        });
    } else {
        series();
        pi_root(x, root, sqrt);
    }
    let (qt, t) = den.unwrap();
    let num = init_zero(&mut num[..root.len() + qt.len()]);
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

const PI_BIN: &[u8] = include_bytes!("pi.bin");
pub(crate) const PI_LIMBS: usize = PI_BIN.len() / 8;
const _: () = assert!(PI_BIN.len() % 8 == 0, "pi.bin must hold whole u64 limbs");
static PI_TABLE: [u64; PI_LIMBS] = limbs(PI_BIN);

#[cfg(feature = "std")]
pub fn pi_dyn(out: &mut [u64]) {
    static PI: DynCache<Option<DynNodeHyper<Pi>>> = DynCache::new(None);
    cached(&PI_TABLE, &PI, out, pi_build);
}

#[inline(never)]
fn pi_ratio_static<const N: usize>(f: usize) -> [u64; N] {
    let ctx = StaticHyperCtx::<N>::new(&[1], PI_SHIFT);
    let s = bin_split::<StaticNodeHyper<N, Pi>>(&ctx, 1, pi_end(f));
    debug_assert!(s.is_neg(), "S < 0");
    let (mut scratch, mut v) = (StaticScratch::<N, 2>::new(), [0; N]);
    let [qt, t] = scratch.get_splits_uninit([f + 1, f + 2]);
    let (qt, t) = pi_denominator(s.ratio(&ctx), qt, &mut v[..f + 1], t);
    ratio_to_fraction_static::<N>(qt, t, 0, &mut v[..f + 1]);
    v
}

// A frame of its own, as pi_ratio_static's: the radicand's scratch is gone before the product.
#[inline(never)]
fn pi_root_static<const N: usize>(f: usize) -> [u64; N] {
    let (mut x, mut root) = (StaticScratch::<N>::new(), [0; N]);
    pi_root(
        x.get_uninit(f + 2),
        &mut root[..f + 1],
        sqrt_approx_static::<N>,
    );
    root
}

pub(crate) fn pi_static_sum<const N: usize>(out: &mut [u64]) -> Result<(), CapacityError> {
    let f = out.len();
    if f + 3 > N {
        return Err(CapacityError { min_n: f + 3 });
    }
    // The series' ratio, then the root, in turn.
    let v = pi_ratio_static::<N>(f);
    let root = pi_root_static::<N>(f);

    let mut buf = StaticScratch::<N>::new();
    let buf = init_zero(buf.get_uninit(f + 1));
    let top = hi_mul_static::<N>(&root[..f + 1], &v[..f + 1], &mut buf[..f]);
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
        fn is_consistent(&self) -> bool {
            true
        }

        fn consistent_range(&self) -> Option<(u64, u64)> {
            self.end.filter(|&e| e > 0).map(|e| (0, e))
        }
    }

    #[derive(Debug, Clone, PartialEq, Eq)]
    struct RangeNode {
        a: u64,
        b: u64,
        merges: usize,
    }

    struct RangeCtx {
        panic_at: Option<u64>,
    }

    impl Node for RangeNode {
        type Ctx = RangeCtx;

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
            RangeNode {
                a: l.a,
                b: r.b,
                merges: l.merges + r.merges + 1,
            }
        }

        fn leaf(ctx: &Self::Ctx, a: u64, b: u64, _: bool) -> Self {
            if ctx.panic_at == Some(b) {
                panic!("simulated leaf panic at {b}");
            }
            RangeNode { a, b, merges: 0 }
        }

        fn finalize(&self, _: &Self::Ctx, _: usize, _: &mut [u64]) -> bool {
            false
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
    // cache misses on the same `DynCache`.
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
                // if rayon workers were blocked on an OS Mutex instead of yielding.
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
        assert_eq!(builds.load(Ordering::SeqCst), 1);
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
        let cache = DynCache::<Ln2Nodes>::new((None, None, None, None));
        let mut first = vec![0u64; 4];
        cached(&[], &cache, &mut first, ln2_build);
        assert_eq!(first, &LN2_TABLE[LN2_LIMBS - 4..]);

        // Partially update only share 0, then unwind.
        let mut failed = vec![0u64; 10];
        let res = catch_unwind(AssertUnwindSafe(|| {
            cached(&[], &cache, &mut failed, |nodes, _buf, len| {
                bin_split_extend(&LN2_CTX, &mut nodes.0, 0, ln2_end(len));
                panic!("simulated partial 4-share panic");
            });
        }));
        assert!(res.is_err());
        {
            let st = cache.state.read().unwrap_or_else(PoisonError::into_inner);
            assert!(
                matches!(st.nodes, (None, None, None, None)),
                "mismatched Ln2Nodes shares must never be restored"
            );
            assert_eq!(st.buf.len(), 5);
        }

        // Subsequent miss rebuilds cleanly and matches LN2_TABLE.
        let mut next = vec![0u64; 6];
        cached(&[], &cache, &mut next, ln2_build);
        assert_eq!(next, &LN2_TABLE[LN2_LIMBS - 6..]);
    }

    // ─── BUG-CONSTS-02: bin_split_extend preconditions ───────────────────────

    #[test]
    fn test_bin_split_extend_valid_and_inner_panic_preserves_old() {
        let ctx = RangeCtx { panic_at: Some(20) };
        let mut node: Option<RangeNode> = None;
        let r1 = bin_split_extend(&ctx, &mut node, 0, 5);
        assert_eq!(r1.range(), (0, 5));

        let r2 = bin_split_extend(&ctx, &mut node, 0, 10);
        assert_eq!(r2.range(), (0, 10));
        assert_eq!(r2.merges, 1);

        // If `bin_split_tree` panics while building the extension, `old` stays intact.
        let res = catch_unwind(AssertUnwindSafe(|| {
            bin_split_extend(&ctx, &mut node, 0, 20);
        }));
        assert!(res.is_err());
        assert_eq!(node.as_ref().map(|n| n.range()), Some((0, 10)));

        // Extending to a non-panicking end still merges onto the preserved `[0, 10)`.
        let r3 = bin_split_extend(&ctx, &mut node, 0, 15);
        assert_eq!(r3.range(), (0, 15));
        assert_eq!(r3.merges, 2);
    }

    #[test]
    #[should_panic(expected = "start < end")]
    fn test_bin_split_extend_equal_start_end_panics() {
        let ctx = RangeCtx { panic_at: None };
        let mut node: Option<RangeNode> = None;
        bin_split_extend(&ctx, &mut node, 5, 5);
    }

    #[test]
    #[should_panic(expected = "start < end")]
    fn test_bin_split_extend_inverted_start_end_panics() {
        let ctx = RangeCtx { panic_at: None };
        let mut node: Option<RangeNode> = None;
        bin_split_extend(&ctx, &mut node, 6, 5);
    }

    #[test]
    #[should_panic(expected = "cached end")]
    fn test_bin_split_extend_equal_cached_end_panics() {
        let ctx = RangeCtx { panic_at: None };
        let mut node = Some(RangeNode {
            a: 0,
            b: 5,
            merges: 0,
        });
        bin_split_extend(&ctx, &mut node, 0, 5);
    }

    #[test]
    #[should_panic(expected = "cached end")]
    fn test_bin_split_extend_shrinking_end_panics() {
        let ctx = RangeCtx { panic_at: None };
        let mut node = Some(RangeNode {
            a: 0,
            b: 8,
            merges: 0,
        });
        bin_split_extend(&ctx, &mut node, 0, 4);
    }

    #[test]
    #[should_panic(expected = "cached start")]
    fn test_bin_split_extend_mismatched_start_panics() {
        let ctx = RangeCtx { panic_at: None };
        let mut node = Some(RangeNode {
            a: 0,
            b: 5,
            merges: 0,
        });
        bin_split_extend(&ctx, &mut node, 1, 10);
    }

    // ─── BUG-CONSTS-04: shifted edge cases ───────────────────────────────────

    #[test]
    fn test_shifted_empty_and_zero_inputs() {
        let mut out = [0xdead_beef_u64; 1];
        shifted(&[], 128, &mut out);
        assert_eq!(out, [0]);

        let mut out = [0xfeed_face_u64; 1];
        shifted(&[0, 0], 192, &mut out);
        assert_eq!(out, [0]);

        shifted(&[], 128, &mut []);
        shifted(&[0, 0], -128, &mut []);
        // Shifting a nonzero limb completely below bit 0 into an empty slice gives 0.
        shifted(&[1], -64, &mut []);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn test_shifted_negative_empty_out_panics() {
        shifted(&[1], -1, &mut []);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn test_shifted_negative_overflow_hi_bits_panics() {
        shifted(&[0, 2], -1, &mut [0; 1]);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn test_shifted_negative_overflow_extra_limbs_panics() {
        shifted(&[0, 0, 1], -1, &mut [0; 1]);
    }

    #[test]
    fn test_shifted_positive_and_negative_normal() {
        // Positive shifts: 0, sub-limb, exact limb, limb + sub-limb.
        let mut out = [99u64; 3];
        shifted(&[0x1234_5678_9abc_def0], 0, &mut out);
        assert_eq!(out, [0x1234_5678_9abc_def0, 0, 0]);

        shifted(&[0x8000_0000_0000_0001], 1, &mut out);
        assert_eq!(out, [2, 1, 0]);

        shifted(&[0xdead_beef], 64, &mut out);
        assert_eq!(out, [0, 0xdead_beef, 0]);

        shifted(&[0x8000_0000_0000_0001], 65, &mut out);
        assert_eq!(out, [0, 2, 1]);

        // Negative shifts: exact fit from hi limb, sub-limb, whole limb, shift to zero.
        let mut out1 = [99u64; 1];
        shifted(&[0, 1], -1, &mut out1);
        assert_eq!(out1, [1 << 63]);

        shifted(&[0x8000_0000_0000_0000, 3], -2, &mut out1);
        assert_eq!(out1, [0xe000_0000_0000_0000]);

        shifted(&[0x1234, 0x5678], -64, &mut out1);
        assert_eq!(out1, [0x5678]);

        shifted(&[1], -1, &mut out1);
        assert_eq!(out1, [0]);

        shifted(&[0, 1], -65, &mut out1);
        assert_eq!(out1, [0]);

        shifted(&[1, 2], -128, &mut out1);
        assert_eq!(out1, [0]);
    }

    // ─── BUG-CONSTS-05: Pi::p and pi_end u128 overflow bounds ────────────────

    #[test]
    fn test_pi_end_and_p_max_valid() {
        let end = pi_end(7_101_343);
        assert!(end <= 9_649_387, "pi_end(7_101_343) = {end} exceeded bound");
        let p = Pi::p(9_649_386);
        assert!(p > 0);
        // Check exact polynomial value against u128::MAX margin.
        assert_eq!(u128::MAX - p, 109_553_989_387_990_548_277_077_993_513_460);
    }

    #[test]
    #[should_panic(expected = "9,649,386")]
    fn test_pi_end_overflow_panics() {
        let _ = pi_end(7_101_344);
    }

    #[test]
    #[should_panic(expected = "9,649,386")]
    fn test_pi_p_overflow_panics() {
        let _ = Pi::p(9_649_387);
    }

    // ─── BUG-CONSTS-06: reused buf, guards & small static smoke tests ────────

    #[test]
    fn test_ln2_build_reused_nonzero_buf() {
        let mut nodes = (None, None, None, None);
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
        let mut nodes = (None, None, None, None);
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
            *node = Some(RangeNode {
                a: 1,
                b: 100,
                merges: 0,
            });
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
                *node = Some(RangeNode {
                    a: 50,
                    b: 80,
                    merges: 0,
                });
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
            *node = Some(RangeNode {
                a: 1,
                b: 120,
                merges: 0,
            });
            *buf = synth_buf(len);
        });
        let mut out4 = vec![0u64; 12];
        let res = catch_unwind(AssertUnwindSafe(|| {
            cached(&[], &cache, &mut out4, |node, _buf, _len| {
                *node = Some(RangeNode {
                    a: 50,
                    b: 50,
                    merges: 0,
                });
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
    #[should_panic(expected = "does not fit")]
    fn test_shifted_positive_sub_limb_overflow_panics() {
        shifted(&[1u64 << 63], 1, &mut [0; 1]);
    }

    #[test]
    fn test_shifted_extreme_shifts() {
        let mut out = [0xaaaa_u64; 1];
        shifted(&[1], i64::MIN, &mut out);
        assert_eq!(out, [0]);

        let mut out = [0xbbbb_u64; 1];
        shifted(&[], i64::MAX, &mut out);
        assert_eq!(out, [0]);
        shifted(&[0], i64::MAX, &mut out);
        assert_eq!(out, [0]);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn test_shifted_i64_max_nonzero_panics() {
        shifted(&[1], i64::MAX, &mut [0; 1]);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn test_shifted_zero_shift_empty_out_panics() {
        shifted(&[1], 0, &mut []);
    }

    #[test]
    #[should_panic(expected = "does not fit")]
    fn test_shifted_negative_whole_limb_overflow_panics() {
        shifted(&[1, 2, 3], -64, &mut [0; 1]);
    }

    #[test]
    #[should_panic(expected = "9,649,386")]
    fn test_pi_end_usize_max_panics() {
        let _ = pi_end(usize::MAX);
    }

    #[test]
    fn test_ln2_build_zero_len_clears_dirty_buf() {
        let mut nodes = (None, None, None, None);
        let mut buf = vec![0xdead_beef_u64; 5];
        ln2_build(&mut nodes, &mut buf, 0);
        assert!(buf.is_empty());
    }

    #[test]
    #[should_panic(expected = "all None or all Some")]
    fn test_ln2_build_partial_nodes_panics() {
        let mut nodes: Ln2Nodes = (None, None, None, None);
        bin_split_extend(&LN2_CTX, &mut nodes.0, 0, ln2_end(4));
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
        let waiters = Arc::new(AtomicUsize::new(0));

        #[inline(never)]
        fn task(
            cache: &DynCache<MockNodes>,
            builds: &AtomicUsize,
            waiters: &AtomicUsize,
        ) -> Vec<u64> {
            let mut stack_buf = [0u64; 1024]; // 8 KiB on worker stack
            let buf = core::hint::black_box(&mut stack_buf[..16]);
            waiters.fetch_add(1, Ordering::SeqCst);
            cached(&[], cache, buf, |nodes, out, len| {
                builds.fetch_add(1, Ordering::SeqCst);
                // Give the other worker time to pick up queued scope tasks while building.
                std::thread::sleep(std::time::Duration::from_millis(20));
                let (a, b) = rayon::join(|| 20usize, || 22usize);
                assert_eq!(a + b, 42);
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
                    let waiters = Arc::clone(&waiters);
                    s.spawn(move |_| {
                        *slot = Some(task(&cache, &builds, &waiters));
                    });
                }
            });
            slots
        });

        let expected = synth_buf(17);
        for r in results {
            assert_eq!(r.unwrap(), &expected[1..]);
        }
        assert_eq!(builds.load(Ordering::SeqCst), 1);
    }
}
