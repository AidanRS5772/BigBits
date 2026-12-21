//! The series' pick network (docs/nn_dispatch.md): which of Horner, rect and binary splitting
//! sums a dynamic range, from `Shape::inputs`. Candidates are the synthetic family's shapes over
//! the thorough range, their inputs computed and nothing timed; the council's tune is
//! `tuner/council.rs`'s, this the series' side of it (`SeriesStack`).
//!
//! `cargo tune series --net` runs it and reports; `tune` writes its network, the section's last step.

use crate::tuning::dims;
use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained};
use crate::tuning::tuner::design::{scatter, scatter3, UNSEEN};
use crate::tuning::tuner::measure::{less_harness, on_one_thread, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sections::series::{along, framed, ALGS};
use crate::tuning::tuner::synth::{x_of, Big, Den, Fact, Geo, Odd, Synth};
use crate::utils::series::{
    series_eval_dyn_at, BBPSeries, Bbp, Engel, EngelSeries, Hyper, HyperSeries, Node, Series,
    SeriesAlg, SeriesNode, Shape,
};
use std::cell::RefCell;
use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Instant;

// The ways: Horner, rect and binary splitting.
const K: usize = 3;
// The thread count's place among the inputs.
const THREADS: usize = dims::series::PICK_NET_IN - 1;
// The thorough range, which the candidates span at every level: frames to this many limbs, and
// a probe's work (limbs times terms) to this much.
const TOP: (f64, u64) = (4096.0, 1 << 21);
// Candidates a unit of a set's weight: about 14,000 in all.
pub(super) const PER_UNIT: usize = 90;
// A frame or a tree of this many limbs may run on the pool: the shape is timed on one thread too.
// Under every pool gate that reads a frame's limbs.
const POOL_FROM: usize = 128;

/// A level's range: frames to this many limbs and a probe's work to this much (the user's
/// decision: the range and the stop follow the level, nothing else; the stop is the council's).
pub(super) fn range(level: Level) -> (f64, u64) {
    match level {
        Level::Quick => (1024.0, 1 << 19),
        Level::Normal => (2048.0, 1 << 20),
        Level::Thorough => (4096.0, 1 << 21),
    }
}

/// A member of the family with its terms' signs alternating: the kernels' signed adds, which no
/// other member takes. Its tail bound is its member's, which is on the terms' sizes. Here and not
/// in `synth.rs`, which the bias bench takes whole.
pub(crate) struct Alt<S>(std::marker::PhantomData<fn() -> S>);

impl<S: Synth> Synth for Alt<S> {
    fn name() -> String {
        format!("{}-alt", S::name())
    }
    fn decay(bits: u64, t: u64) -> u64 {
        S::decay(bits, t)
    }
}

impl<S: HyperSeries> HyperSeries for Alt<S> {
    const SIGNED: bool = true;
    const START: u64 = S::START;
    fn tail_bits(n: u64, s: i64) -> u64 {
        S::tail_bits(n, s)
    }
    fn p(n: u64) -> u64 {
        S::p(n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn r(n: u64) -> u64 {
        S::r(n)
    }
    fn neg(n: u64) -> bool {
        n & 1 == 1
    }
}

impl<S: EngelSeries> EngelSeries for Alt<S> {
    const SIGNED: bool = true;
    const START: u64 = S::START;
    fn tail_bits(n: u64, s: i64) -> u64 {
        S::tail_bits(n, s)
    }
    fn p(n: u64) -> u64 {
        S::p(n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn neg(n: u64) -> bool {
        n & 1 == 1
    }
}

impl<S: BBPSeries> BBPSeries for Alt<S> {
    const SIGNED: bool = true;
    const START: u64 = S::START;
    fn tail_bits(n: u64, s: i64) -> u64 {
        S::tail_bits(n, s)
    }
    fn p(n: u64) -> u64 {
        S::p(n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn neg(n: u64) -> bool {
        n & 1 == 1
    }
}

/// A member of the family with a p of PB bits (8 or more, under its q's LQ): a numerator of some
/// size, which every other member has at 1. A term is under 2^PB times its member's and p / q is
/// under 1, so the sum stays under 1. Not for `Fact` or `Odd`, whose q is small.
pub(crate) struct Num<S, const PB: u32>(std::marker::PhantomData<fn() -> S>);

// An odd number of exactly PB bits that changes from term to term (`synth::sized`).
const fn numerator(bits: u32, n: u64) -> u64 {
    (1 << (bits - 1)) + 2 * (n & 31) + 3
}

impl<S: Synth, const PB: u32> Synth for Num<S, PB> {
    fn name() -> String {
        format!("{}-p{PB}", S::name())
    }
    fn decay(bits: u64, t: u64) -> u64 {
        S::decay(bits + PB as u64, t)
    }
}

impl<S: HyperSeries, const PB: u32> HyperSeries for Num<S, PB> {
    const SIGNED: bool = S::SIGNED;
    const START: u64 = S::START;
    fn tail_bits(n: u64, s: i64) -> u64 {
        S::tail_bits(n, s).saturating_sub(PB as u64)
    }
    fn p(n: u64) -> u64 {
        numerator(PB, n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn r(n: u64) -> u64 {
        S::r(n)
    }
    fn neg(n: u64) -> bool {
        S::neg(n)
    }
}

impl<S: EngelSeries, const PB: u32> EngelSeries for Num<S, PB> {
    const SIGNED: bool = S::SIGNED;
    const START: u64 = S::START;
    fn tail_bits(n: u64, s: i64) -> u64 {
        S::tail_bits(n, s).saturating_sub(PB as u64)
    }
    fn p(n: u64) -> u64 {
        numerator(PB, n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn neg(n: u64) -> bool {
        S::neg(n)
    }
}

impl<S: BBPSeries, const PB: u32> BBPSeries for Num<S, PB> {
    const SIGNED: bool = S::SIGNED;
    const START: u64 = S::START;
    fn tail_bits(n: u64, s: i64) -> u64 {
        S::tail_bits(n, s).saturating_sub(PB as u64)
    }
    fn p(n: u64) -> u64 {
        numerator(PB, n)
    }
    fn q(n: u64) -> u64 {
        S::q(n)
    }
    fn neg(n: u64) -> bool {
        S::neg(n)
    }
}

/// A shape of the family: its set and its place in the set's sequence.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Id {
    set: usize,
    at: usize,
}

pub(super) trait Visit {
    fn series<C: Series + 'static>(&mut self, id: Id, name: String, ctx: C, w: usize);
}

// The most terms at w limbs under a work bound: a term a bit.
fn most_terms(w: usize, work: u64) -> u64 {
    (64 * w as u64).min(work / w as u64).max(2)
}

// An x, leaked once: a context borrows its x for as long as its probes live, and a shape is built
// again for every pass that times it.
fn x_once(bits: u64, seed: u64) -> &'static [u64] {
    static XS: std::sync::Mutex<Option<HashMap<(u64, u64), &'static [u64]>>> =
        std::sync::Mutex::new(None);
    let mut xs = XS.lock().unwrap();
    xs.get_or_insert_with(HashMap::new)
        .entry((bits, seed))
        .or_insert_with(|| Box::leak(x_of(bits, seed).into_boxed_slice()))
}

// The points a set walks: `n` from `from` in its own stretch of the sequence, or the one of `only`.
fn stretch(set: usize, from: usize, n: usize, only: Option<Id>) -> (usize, usize) {
    match only {
        Some(id) => (id.at - 1, 1),
        None => (from + 20_000 * set, n),
    }
}

trait VisitSync {
    fn series<C>(&mut self, id: Id, name: String, ctx: C, w: usize)
    where
        C: Series + Send + Sync + 'static,
        <C::Dyn as Node>::Ctx: Send + Sync;
}

struct SyncAdapter<'a, V: Visit>(&'a mut V);

impl<V: Visit> VisitSync for SyncAdapter<'_, V> {
    fn series<C>(&mut self, id: Id, name: String, ctx: C, w: usize)
    where
        C: Series + Send + Sync + 'static,
        <C::Dyn as Node>::Ctx: Send + Sync,
    {
        self.0.series(id, name, ctx, w);
    }
}

// A member's Hyper series with an x, at points of (frame, terms, x's bits).
fn hyper_x<S: HyperSeries + Synth + 'static, V: VisitSync>(
    set: usize,
    from: usize,
    n: usize,
    only: Option<Id>,
    v: &mut V,
) {
    let (start, n) = stretch(set, from, n, only);
    for (i, (w, y, z)) in scatter3(start, n, (4.0, TOP.0), (1.0, 2.0), (1.0, 2.0))
        .into_iter()
        .enumerate()
    {
        let w = w.round() as usize;
        let (t, xb) = (
            along(2.0, most_terms(w, TOP.1) as f64, y),
            along(2.0, 64.0 * w as f64, z),
        );
        let ctx = Hyper::<S>::new(
            x_once(xb, 31 * xb + w as u64),
            xb + S::decay(64 * w as u64, t),
        )
        .expect("x 2^-shift <= 1/2");
        v.series(
            Id {
                set,
                at: start + i + 1,
            },
            format!("hyper {} w{w} t{t} x{xb}", S::name()),
            ctx,
            w,
        );
    }
}

// A member's series without an x of its own, at points of (frame, terms).
fn plain<S: Synth, C, V: VisitSync>(
    set: usize,
    kind: &str,
    make: impl Fn(u64) -> C,
    from: usize,
    n: usize,
    only: Option<Id>,
    v: &mut V,
) where
    C: Series + Send + Sync + 'static,
    <C::Dyn as Node>::Ctx: Send + Sync,
{
    let (start, n) = stretch(set, from, n, only);
    for (i, (w, y)) in scatter(start, n, (4.0, TOP.0), (1.0, 2.0))
        .into_iter()
        .enumerate()
    {
        let w = w.round() as usize;
        let t = along(2.0, most_terms(w, TOP.1) as f64, y);
        v.series(
            Id {
                set,
                at: start + i + 1,
            },
            format!("{kind} {} w{w} t{t}", S::name()),
            make(S::decay(64 * w as u64, t)),
            w,
        );
    }
}

/// The family over the thorough range: `per` points a unit of each set's weight from `from`, or
/// the one shape `only`. The fits' family (`series::family`) with coefficients of every size from
/// 8 to 62 bits, members of alternating sign and members with a p of 8, 24 and 40 bits, which a
/// network that reads those needs to see. A new set goes last: a set's place is its sequence.
pub(super) fn walk<V: Visit>(from: usize, per: usize, only: Option<Id>, v: &mut V) {
    walk_sync(from, per, only, &mut SyncAdapter(v));
}

fn walk_sync<V: VisitSync>(from: usize, per: usize, only: Option<Id>, v: &mut V) {
    let mut set = 0;
    let mut wanted = || {
        set += 1;
        (set - 1, only.is_none_or(|o| o.set == set - 1))
    };
    macro_rules! hx {
        ($S:ty, $units:expr) => {
            if let (set, true) = wanted() {
                hyper_x::<$S, V>(set, from, $units * per, only, v);
            }
        };
    }
    macro_rules! x0 {
        ($S:ty, $units:expr) => {
            if let (set, true) = wanted() {
                plain::<$S, _, V>(
                    set,
                    "hyper x0",
                    |s| Hyper::<$S>::new(&[1], s).expect("a shift of 1 or more"),
                    from,
                    $units * per,
                    only,
                    v,
                );
            }
        };
    }
    macro_rules! engel {
        ($S:ty, $units:expr) => {
            if let (set, true) = wanted() {
                plain::<$S, _, V>(set, "engel", Engel::<$S>::new, from, $units * per, only, v);
            }
        };
    }
    macro_rules! bbp {
        ($S:ty, $units:expr) => {
            if let (set, true) = wanted() {
                plain::<$S, _, V>(set, "bbp", Bbp::<$S>::new, from, $units * per, only, v);
            }
        };
    }
    hx!(Geo<8>, 6);
    hx!(Geo<16>, 4);
    hx!(Geo<24>, 4);
    hx!(Geo<32>, 4);
    hx!(Geo<40>, 4);
    hx!(Geo<48>, 4);
    hx!(Geo<56>, 6);
    hx!(Geo<62>, 4);
    hx!(Den<8>, 3);
    hx!(Den<16>, 3);
    hx!(Den<24>, 3);
    hx!(Den<32>, 4);
    hx!(Den<40>, 3);
    hx!(Den<48>, 3);
    hx!(Den<56>, 3);
    hx!(Den<62>, 3);
    hx!(Fact, 12);
    hx!(Alt<Geo<32>>, 4);
    hx!(Alt<Den<32>>, 3);
    hx!(Alt<Fact>, 4);
    x0!(Geo<8>, 2);
    x0!(Geo<32>, 2);
    x0!(Geo<56>, 2);
    x0!(Den<8>, 1);
    x0!(Den<32>, 2);
    x0!(Den<62>, 1);
    x0!(Fact, 4);
    x0!(Alt<Den<32>>, 1);
    engel!(Fact, 6);
    engel!(Den<8>, 1);
    engel!(Den<16>, 1);
    engel!(Den<24>, 1);
    engel!(Den<32>, 2);
    engel!(Den<40>, 1);
    engel!(Den<48>, 1);
    engel!(Den<56>, 1);
    engel!(Den<62>, 1);
    engel!(Alt<Fact>, 2);
    bbp!(Odd, 6);
    bbp!(Big<8>, 1);
    bbp!(Big<16>, 1);
    bbp!(Big<24>, 1);
    bbp!(Big<32>, 1);
    bbp!(Big<40>, 2);
    bbp!(Big<48>, 1);
    bbp!(Big<56>, 1);
    bbp!(Big<62>, 1);
    bbp!(Alt<Odd>, 2);
    hx!(Num<Geo<32>, 8>, 2);
    hx!(Num<Geo<32>, 24>, 2);
    hx!(Num<Geo<56>, 24>, 2);
    hx!(Num<Geo<56>, 40>, 2);
    hx!(Num<Den<32>, 8>, 2);
    hx!(Num<Den<32>, 24>, 1);
    hx!(Num<Den<56>, 40>, 2);
    x0!(Num<Geo<32>, 8>, 1);
    x0!(Num<Den<32>, 24>, 1);
    engel!(Num<Den<32>, 8>, 1);
    engel!(Num<Den<32>, 24>, 1);
    engel!(Num<Den<56>, 40>, 1);
    bbp!(Num<Big<32>, 8>, 1);
    bbp!(Num<Big<32>, 24>, 1);
    bbp!(Num<Big<56>, 40>, 1);
}

/// A candidate: a shape's inputs on one thread, what can sum it, and where it sits.
struct Cands {
    reach: (f64, u64),
    list: Vec<Cand<Id>>,
    seen: HashSet<String>,
}

impl Visit for Cands {
    fn series<C: Series + 'static>(&mut self, id: Id, name: String, ctx: C, w: usize) {
        let Some((zeros, len, (a, b))) = framed(&ctx, w) else {
            return;
        };
        if !self.seen.insert(name.clone()) {
            return;
        }
        let node = ctx.dyn_ctx();
        let ok = <C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros);
        let shape = <C::Dyn as SeriesNode>::shape(&node, a, b, len, zeros);
        let tree = shape.dials()[12] as usize;
        self.list.push(Cand {
            id,
            name,
            x: shape.inputs(1).to_vec(),
            can: vec![ok.horner, ok.rect && <C::Dyn as SeriesNode>::RECT, true],
            size: w as f64,
            inside: w as f64 <= self.reach.0 && w as u64 * (b - a) <= self.reach.1,
            pool: len.max(tree) >= POOL_FROM,
        });
    }
}

// The family's candidates: `per` points a unit of a set's weight from `from`, `inside` the reach.
pub(super) fn candidates(from: usize, per: usize, reach: (f64, u64)) -> Vec<Cand<Id>> {
    let mut c = Cands {
        reach,
        list: Vec::new(),
        seen: HashSet::new(),
    };
    walk(from, per, None, &mut c);
    c.list
}

// Per-shape built series state: constructed once per `Id` via `walk_sync` and cached across
// thread counts (pool vs single-thread) and `--collect` retries. Probes borrow the cached context
// and a shared output workspace through `council::time_ways_with`, avoiding redundant `walk`,
// `framed`, `dyn_ctx`, and per-probe output buffer allocations.
trait ShapeState: Send + Sync {
    fn len(&self) -> usize;
    fn live(&self) -> usize;
    fn way<'a>(&'a self, k: usize, pass: usize, out: &'a RefCell<Vec<u64>>) -> Probe<'a>;
    fn entry<'a>(&'a self) -> Probe<'a>;
}

struct Built<C>
where
    C: Series + Send + Sync + 'static,
    <C::Dyn as Node>::Ctx: Send + Sync,
{
    ctx: C,
    node: <C::Dyn as Node>::Ctx,
    zeros: usize,
    len: usize,
    a: u64,
    b: u64,
}

impl<C> ShapeState for Built<C>
where
    C: Series + Send + Sync + 'static,
    <C::Dyn as Node>::Ctx: Send + Sync,
{
    fn len(&self) -> usize {
        self.len
    }

    fn live(&self) -> usize {
        // Re-evaluates dispatch on the current thread pool and live knobs while reusing cached
        // `(node, a, b, len, zeros)` invariants.
        let alg: SeriesAlg =
            <C::Dyn as SeriesNode>::dispatch(&self.node, self.a, self.b, self.len, self.zeros);
        ALGS.iter()
            .position(|&x| x == alg)
            .expect("one of the three")
    }

    fn way<'a>(&'a self, k: usize, pass: usize, out: &'a RefCell<Vec<u64>>) -> Probe<'a> {
        let alg = ALGS[k];
        let ctx = &self.ctx;
        let len = self.len;
        let off = 13 * pass + 1;
        Probe::new("forced", move || {
            let mut buf = out.borrow_mut();
            black_box(series_eval_dyn_at(ctx, &mut buf[off..off + len], alg));
        })
    }

    fn entry<'a>(&'a self) -> Probe<'a> {
        let ctx = &self.ctx;
        let len = self.len;
        Probe::new("entry", move || {
            let (node, zeros) = (ctx.dyn_ctx(), ctx.zeros());
            let (a, b) = ctx.range(64 * (len + zeros) as u64);
            black_box(<C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros));
        })
    }
}

struct BuildState(Option<Arc<dyn ShapeState>>);

impl VisitSync for BuildState {
    fn series<C>(&mut self, _: Id, _: String, ctx: C, w: usize)
    where
        C: Series + Send + Sync + 'static,
        <C::Dyn as Node>::Ctx: Send + Sync,
    {
        let (zeros, len, (a, b)) = framed(&ctx, w).expect("a candidate has a frame");
        let node = ctx.dyn_ctx();
        self.0 = Some(Arc::new(Built {
            ctx,
            node,
            zeros,
            len,
            a,
            b,
        }));
    }
}

/// Thread-safe cache of `Series` shape invariants `(ctx, node, zeros, len, a, b)` keyed by `Id`,
/// shared across pool and single-thread timing calls in `council::Clock::time`.
pub(crate) struct ShapeCache {
    entries: Mutex<HashMap<Id, Arc<dyn ShapeState>>>,
    #[cfg(test)]
    builds: std::sync::atomic::AtomicUsize,
}

impl ShapeCache {
    pub(crate) fn new() -> Self {
        ShapeCache {
            entries: Mutex::new(HashMap::new()),
            #[cfg(test)]
            builds: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    #[cfg(test)]
    pub(crate) fn builds(&self) -> usize {
        self.builds.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn get_or_build(&self, id: Id) -> Arc<dyn ShapeState> {
        if let Some(hit) = self.entries.lock().unwrap().get(&id).cloned() {
            return hit;
        }
        let mut b = BuildState(None);
        walk_sync(0, 0, Some(id), &mut b);
        let built = b.0.expect("one shape");
        #[cfg(test)]
        self.builds
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let mut map = self.entries.lock().unwrap();
        map.entry(id).or_insert_with(|| built.clone()).clone()
    }
}

fn global_shape_cache() -> &'static ShapeCache {
    static CACHE: OnceLock<ShapeCache> = OnceLock::new();
    CACHE.get_or_init(ShapeCache::new)
}

/// Times shapes using `cache` and `council::time_ways_with`, reusing per-`Id` shape invariants
/// and a single shared output workspace buffer across screening, both `time_fit` passes, and
/// thread modes.
pub(crate) fn time_here_with_cache(
    cache: &ShapeCache,
    level: Level,
    shapes: &[(Id, Vec<bool>)],
    entry: bool,
) -> Vec<Run> {
    let states: Vec<Arc<dyn ShapeState>> = shapes
        .iter()
        .map(|&(id, _)| cache.get_or_build(id))
        .collect();
    let max_len = states.iter().map(|s| s.len()).max().unwrap_or(0);
    // Shift pass 0 and pass 1 slices by 13 limbs each inside one reused workspace.
    let out_buf = RefCell::new(vec![0u64; max_len + 13 * 2 + 1]);
    council::time_ways_with(
        level,
        K,
        shapes,
        &states,
        |_, _, _| None,
        |_, state| state.live(),
        |_, state, _| entry.then(|| state.entry()),
        |_, state, k, pass| state.way(k, pass, &out_buf),
    )
}

/// Times shapes where it is called: each algorithm that can sum a shape runs once (twice where
/// it reads hopeless), and those within `HOPELESS` of the fastest go through `time_fit`.
fn time_here(level: Level, shapes: &[(Id, Vec<bool>)], entry: bool) -> Vec<Run> {
    time_here_with_cache(global_shape_cache(), level, shapes, entry)
}

// The reference probe: a fixed series, Horner forced, on the dedicated fast-core single-thread
// pool. A machine that has warmed reads it slow. Run for 60 ms before it is read: a thread back
// from a sleep can wake on an idle/efficiency core, which reads several times slow by itself.
pub(super) fn reference() -> f64 {
    on_one_thread(|| {
        let ctx = Hyper::<Geo<8>>::new(x_once(1000, 7), 1000 + 64).expect("x 2^-shift <= 1/2");
        let mut out = vec![0u64; 128];
        let mut p = Probe::new("reference", move || {
            black_box(series_eval_dyn_at(&ctx, &mut out, SeriesAlg::Horner));
        });
        let t = Instant::now();
        while t.elapsed().as_millis() < 60 {
            (p.run)();
        }
        (0..5).map(|_| once(&mut p)).fold(f64::INFINITY, f64::min)
    })
}

/// The series' side of a pick network's tune.
pub(crate) struct SeriesStack;

impl Stack for SeriesStack {
    type Id = Id;
    const WHAT: &'static str = "the series' pick network";
    const TAG: &'static str = "series pick network";
    const DUMP: &'static str = "series";
    const WAYS: &'static [&'static str] = &["horner", "rect", "bin_split"];
    const SIZE: (&'static str, &'static str) = ("frames", "frame");
    const SPAN: (f64, f64) = (4.0, TOP.0);
    const SHAPES: &'static str = "synthetic series";
    const HIDDEN: usize = dims::series::PICK_NET_HIDDEN;
    const OUTPUTS: usize = dims::series::PICK_NET_OUT;
    const THREADS: Option<usize> = Some(THREADS);

    fn inputs() -> &'static [&'static str] {
        &Shape::INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &Shape::INPUT_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let (frames, work) = range(level);
        (
            format!(
                "frames to {frames} limbs, a probe's work to 2^{}",
                work.ilog2()
            ),
            frames,
        )
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Id>> {
        let (frames, work) = range(level);
        match unseen {
            true => candidates(UNSEEN, PER_UNIT / 6, (frames, work)),
            false => candidates(0, PER_UNIT, (frames, work)),
        }
    }

    fn time_here(&self, level: Level, shapes: &[(Id, Vec<bool>)], entry: bool) -> Vec<Run> {
        time_here(level, shapes, entry)
    }

    fn reference(&self) -> f64 {
        reference()
    }

    // The forced times hold the entry's own work (the term count, the eligibility pass): taken off.
    fn own(t: f64, entry: f64) -> f64 {
        less_harness(t, entry)
    }
}

/// The section's last step, once `series.small` is in force: the network trained at `level`'s
/// range (rect at the lengths `rect_len.net` gives, which is tuned before it).
pub fn tune(level: Level) -> Vec<Tuned> {
    council::tune_net(&SeriesStack, level, "series", "pick_net")
}

/// The series' pick network trained at `level`'s range and reported: `tune`, and `cargo tune
/// series --net`.
pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&SeriesStack, level, analyze, timings)
}

/// `cargo tune series --net --collect FILE`.
pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&SeriesStack, level, path)
}
