//! The series' pick network (docs/nn_dispatch.md): which of Horner, rect and binary splitting
//! sums a dynamic range, from `Shape::inputs`. Candidates are the synthetic family's shapes over
//! the thorough range, their inputs computed and nothing timed; a council is trained on those
//! timed, the timed set grown where it splits, and one network copies its vote. A level sets how
//! far the timed set reaches and how long it may take, nothing else.
//!
//! `cargo tune series --net` runs it and reports. No entry reads a network yet: the weights go to
//! `target/tuning/series_pick_net.txt`.

use crate::tuning::tuner::design::{scatter, scatter3, UNSEEN};
use crate::tuning::tuner::fit::REJECTED;
use crate::tuning::tuner::measure::{dump, less_harness, on_one_thread, time_fit, Level, Probe};
use crate::tuning::tuner::net::{self, Mlp, Rng, Samples};
use crate::tuning::tuner::sections::series::{along, framed, ALGS};
use crate::tuning::tuner::synth::{x_of, Big, Den, Fact, Geo, Odd, Synth};
use crate::utils::net::plog2;
use crate::utils::series::{series_eval_dyn_at, BBPSeries, Bbp, Engel, EngelSeries, Hyper, HyperSeries, Series, SeriesAlg, SeriesNode, Shape};
use std::collections::{HashMap, HashSet};
use std::hint::black_box;
use std::path::Path;
use std::rc::Rc;
use std::time::Instant;

const K: usize = 3;
const F: usize = Shape::INPUTS.len();
// The thread count's place among the inputs.
const THREADS: usize = F - 1;
// The thorough range, which the candidates span at every level: frames to this many limbs, and
// a probe's work (limbs times terms) to this much.
const TOP: (f64, u64) = (4096.0, 1 << 21);
// Candidates a unit of a set's weight: about 14,000 in all.
const PER_UNIT: usize = 90;
// The first batch timed, and the least a later one adds.
const FIRST: usize = 240;
const STEP: usize = 120;
// Shapes a call of `time_fit`: the budget is read between them.
const CHUNK: usize = 48;
// A frame or a tree of this many limbs may run on the pool: the shape is timed on one thread too.
// Under every pool gate (the least is `mul.ntt_par_conv`).
const POOL_FROM: usize = 128;
// A collection times a shape again, this many times at most, while the two passes of one of its
// algorithms are further apart than this: something else ran.
const AGREE: f64 = 1.10;
const TRIES: u32 = 3;
// An algorithm past this many times its shape's fastest in one run is charged that run.
const HOPELESS: f64 = 4.0;
// The reference probe may read this much over its first reading before a round waits.
const WARM: f64 = 1.05;

/// A level's range and stop: frames to this many limbs and a probe's work to this much; the timed
/// set is enough once the council splits on under this percentage of the untimed candidates in
/// range (the user's numbers); and the most seconds of timing (a cap, a starting value). The
/// user's decisions: the range and the stop follow the level, nothing else. The stop is never
/// judged against the held-out's splits: neither is trained on, so the two are one population.
fn range(level: Level) -> (f64, u64, f64, f64) {
    match level {
        Level::Quick => (1024.0, 1 << 19, 2.0, 120.0),
        Level::Normal => (2048.0, 1 << 20, 1.0, 360.0),
        Level::Thorough => (4096.0, 1 << 21, 0.5, 1200.0),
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
struct Id {
    set: usize,
    at: usize,
}

trait Visit {
    fn series<C: Series + 'static>(&mut self, id: Id, name: String, ctx: C, w: usize);
}

// The most terms at w limbs under a work bound: a term a bit.
fn most_terms(w: usize, work: u64) -> u64 {
    (64 * w as u64).min(work / w as u64).max(2)
}

// An x, leaked once: a context borrows its x for as long as its probes live, and a shape is built
// again for every pass that times it.
fn x_once(bits: u64, seed: u64) -> &'static [u64] {
    static XS: std::sync::Mutex<Option<HashMap<(u64, u64), &'static [u64]>>> = std::sync::Mutex::new(None);
    let mut xs = XS.lock().unwrap();
    xs.get_or_insert_with(HashMap::new).entry((bits, seed)).or_insert_with(|| Box::leak(x_of(bits, seed).into_boxed_slice()))
}

// The points a set walks: `n` from `from` in its own stretch of the sequence, or the one of `only`.
fn stretch(set: usize, from: usize, n: usize, only: Option<Id>) -> (usize, usize) {
    match only {
        Some(id) => (id.at - 1, 1),
        None => (from + 20_000 * set, n),
    }
}

// A member's Hyper series with an x, at points of (frame, terms, x's bits).
fn hyper_x<S: HyperSeries + Synth + 'static, V: Visit>(set: usize, from: usize, n: usize, only: Option<Id>, v: &mut V) {
    let (start, n) = stretch(set, from, n, only);
    for (i, (w, y, z)) in scatter3(start, n, (4.0, TOP.0), (1.0, 2.0), (1.0, 2.0)).into_iter().enumerate() {
        let w = w.round() as usize;
        let (t, xb) = (along(2.0, most_terms(w, TOP.1) as f64, y), along(2.0, 64.0 * w as f64, z));
        let ctx = Hyper::<S>::new(x_once(xb, 31 * xb + w as u64), xb + S::decay(64 * w as u64, t)).expect("x 2^-shift <= 1/2");
        v.series(Id { set, at: start + i + 1 }, format!("hyper {} w{w} t{t} x{xb}", S::name()), ctx, w);
    }
}

// A member's series without an x of its own, at points of (frame, terms).
fn plain<S: Synth, C: Series + 'static, V: Visit>(set: usize, kind: &str, make: impl Fn(u64) -> C, from: usize, n: usize, only: Option<Id>, v: &mut V) {
    let (start, n) = stretch(set, from, n, only);
    for (i, (w, y)) in scatter(start, n, (4.0, TOP.0), (1.0, 2.0)).into_iter().enumerate() {
        let w = w.round() as usize;
        let t = along(2.0, most_terms(w, TOP.1) as f64, y);
        v.series(Id { set, at: start + i + 1 }, format!("{kind} {} w{w} t{t}", S::name()), make(S::decay(64 * w as u64, t)), w);
    }
}

/// The family over the thorough range: `per` points a unit of each set's weight from `from`, or
/// the one shape `only`. The fits' family (`series::family`) with coefficients of every size from
/// 8 to 62 bits, members of alternating sign and members with a p of 8, 24 and 40 bits, which a
/// network that reads those needs to see. A new set goes last: a set's place is its sequence.
fn walk<V: Visit>(from: usize, per: usize, only: Option<Id>, v: &mut V) {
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
                plain::<$S, _, V>(set, "hyper x0", |s| Hyper::<$S>::new(&[1], s).expect("a shift of 1 or more"), from, $units * per, only, v);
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
struct Cand {
    id: Id,
    name: String,
    x: [f32; F],
    can: [bool; K],
    frame: usize,
    /// Within the level's range.
    inside: bool,
    /// Large enough for the pool to change its times.
    pool: bool,
}

struct Cands {
    reach: (f64, u64),
    list: Vec<Cand>,
    seen: HashSet<String>,
}

impl Visit for Cands {
    fn series<C: Series + 'static>(&mut self, id: Id, name: String, ctx: C, w: usize) {
        let Some((zeros, len, (a, b))) = framed(&ctx, w) else { return };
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
            x: shape.inputs(1),
            can: [ok.horner, ok.rect && <C::Dyn as SeriesNode>::RECT, true],
            frame: w,
            inside: w as f64 <= self.reach.0 && w as u64 * (b - a) <= self.reach.1,
            pool: len.max(tree) >= POOL_FROM,
        });
    }
}

fn candidates(from: usize, per: usize, reach: (f64, u64)) -> Vec<Cand> {
    let mut c = Cands { reach, list: Vec::new(), seen: HashSet::new() };
    walk(from, per, None, &mut c);
    c.list
}

// A shape's probes: each algorithm of `want` forced, then with `entry` the entry's own work.
struct Build<'p> {
    want: [bool; K],
    entry: bool,
    probes: &'p mut Vec<Probe<'static>>,
}

impl Visit for Build<'_> {
    fn series<C: Series + 'static>(&mut self, _: Id, _: String, ctx: C, w: usize) {
        let (_, len, _) = framed(&ctx, w).expect("a candidate has a frame");
        let ctx = Rc::new(ctx);
        for (i, alg) in ALGS.into_iter().enumerate() {
            if self.want[i] {
                let (ctx, mut out) = (ctx.clone(), vec![0u64; len]);
                self.probes.push(Probe::new("forced", move || {
                    black_box(series_eval_dyn_at(&*ctx, &mut out, alg));
                }));
            }
        }
        if self.entry {
            self.probes.push(Probe::new("entry", move || {
                let (node, zeros) = (ctx.dyn_ctx(), ctx.zeros());
                let (a, b) = ctx.range(64 * (len + zeros) as u64);
                black_box(<C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros));
            }));
        }
    }
}

// The live dispatch's pick for a shape, on the thread that asks.
struct Live(usize);

impl Visit for Live {
    fn series<C: Series + 'static>(&mut self, _: Id, _: String, ctx: C, w: usize) {
        let (zeros, len, (a, b)) = framed(&ctx, w).expect("a candidate has a frame");
        let alg: SeriesAlg = <C::Dyn as SeriesNode>::dispatch(&ctx.dyn_ctx(), a, b, len, zeros);
        self.0 = ALGS.iter().position(|&x| x == alg).expect("one of the three");
    }
}

/// One shape timed on the calling thread's pool.
#[derive(Clone, Copy)]
struct Run {
    /// Each algorithm's ns (not a number: it can't sum the shape), the entry's own work inside.
    ns: [f64; K],
    /// The same by each of the two passes, for those timed past their first run.
    pass: [[f64; K]; 2],
    entry: f64,
    live: usize,
}

impl Run {
    // A run as a file's fields, and back.
    fn fields(&self) -> String {
        let v: Vec<String> = [self.ns, self.pass[0], self.pass[1]].iter().flatten().map(|t| format!("{t}")).collect();
        format!("{}\t{}\t{}", self.live, self.entry, v.join("\t"))
    }

    fn of(f: &[&str]) -> Option<Run> {
        let t: Vec<f64> = f.get(1..11)?.iter().map(|v| v.parse().ok()).collect::<Option<_>>()?;
        let three = |i: usize| [t[i], t[i + 1], t[i + 2]];
        Some(Run { live: f[0].parse().ok().filter(|&l: &usize| l < K)?, entry: t[0], ns: three(1), pass: [three(4), three(7)] })
    }

    // Its two passes within `AGREE` of each other, for every algorithm timed twice.
    fn agrees(&self) -> bool {
        (0..K).all(|k| !(self.pass[0][k].is_finite() && self.pass[1][k].is_finite()) || (self.pass[0][k] / self.pass[1][k]).ln().abs() <= AGREE.ln())
    }
}

/// Timings kept in a file, which `--collect` writes and `--timings` reads: a shape's two runs
/// and the seconds its timing took, by its name. They are one build's on one pool: a change to
/// what the series' algorithms run on wants them collected again.
struct Saved {
    threads: usize,
    runs: HashMap<String, ([Run; 2], f64)>,
}

impl Saved {
    // The file's timings, or none where there is no file yet.
    fn load(path: &Path) -> Result<Option<Saved>, String> {
        let Ok(text) = std::fs::read_to_string(path) else { return Ok(None) };
        let bad = |what: &str| format!("{}: {what}", path.display());
        let mut lines = text.lines();
        let threads = lines.next().and_then(|l| l.strip_prefix("# series pick network timings, a pool of ")).and_then(|n| n.parse().ok()).ok_or_else(|| bad("not a file of `--collect`'s"))?;
        let mut runs = HashMap::new();
        for l in lines {
            let f: Vec<&str> = l.split('\t').collect();
            // A line cut short by a stop is the last one: left out, and timed again.
            let row = (|| Some((f.get(1)?.parse::<f64>().ok()?, Run::of(f.get(2..13)?)?, Run::of(f.get(13..24)?)?)))();
            if let Some((secs, a, b)) = row {
                runs.insert(f[0].to_string(), ([a, b], secs));
            }
        }
        Ok(Some(Saved { threads, runs }))
    }
}

// ns a call of a probe: one run to warm it, then the mean of as many as fill 20 us.
fn once(p: &mut Probe) -> f64 {
    (p.run)();
    let t = Instant::now();
    (p.run)();
    let first = t.elapsed().as_nanos() as f64;
    if first >= 2e4 {
        return first;
    }
    let reps = (2e4 / first.max(1.0)).ceil() as u32;
    let t = Instant::now();
    for _ in 0..reps {
        (p.run)();
    }
    t.elapsed().as_nanos() as f64 / reps as f64
}

/// Times shapes where it is called: each algorithm that can sum a shape runs once (twice where
/// it reads hopeless), and those within `HOPELESS` of the fastest go through `time_fit`.
fn time_here(level: Level, shapes: &[(Id, [bool; K])], entry: bool) -> Vec<Run> {
    let mut runs: Vec<Run> = Vec::with_capacity(shapes.len());
    let mut keep: Vec<[bool; K]> = Vec::with_capacity(shapes.len());
    for &(id, can) in shapes {
        let mut probes = Vec::new();
        walk(0, 0, Some(id), &mut Build { want: can, entry: false, probes: &mut probes });
        let of: Vec<usize> = (0..K).filter(|&i| can[i]).collect();
        let mut ns = [f64::NAN; K];
        for (p, &i) in probes.iter_mut().zip(&of) {
            ns[i] = once(p);
        }
        let least = |ns: &[f64; K]| ns.iter().cloned().filter(|t| t.is_finite()).fold(f64::INFINITY, f64::min);
        // What reads hopeless is read again and the lesser kept: one slow reading of the fastest
        // algorithm would otherwise be its time, charged to every pick of it.
        let first = least(&ns);
        for (p, &i) in probes.iter_mut().zip(&of) {
            if ns[i] > HOPELESS * first {
                ns[i] = ns[i].min(once(p));
            }
        }
        let best = least(&ns);
        keep.push([0, 1, 2].map(|i| ns[i] <= HOPELESS * best));
        let mut live = Live(0);
        walk(0, 0, Some(id), &mut live);
        runs.push(Run { ns, pass: [ns; 2], entry: 0.0, live: live.0 });
    }
    let timed = time_fit(level, |_| {
        let mut probes = Vec::new();
        for (&(id, _), &want) in shapes.iter().zip(&keep) {
            walk(0, 0, Some(id), &mut Build { want, entry, probes: &mut probes });
        }
        probes
    });
    let mut at = 0;
    for (run, want) in runs.iter_mut().zip(&keep) {
        for i in (0..K).filter(|&i| want[i]) {
            (run.ns[i], run.pass[0][i], run.pass[1][i]) = (timed.ns[at], timed.passes[0][at], timed.passes[1][at]);
            at += 1;
        }
        if entry {
            run.entry = timed.ns[at];
            at += 1;
        }
    }
    runs
}

/// A timed shape: on the pool, and on one thread (the pool's again for a shape too small for it
/// to matter).
struct Shot {
    cand: usize,
    held: bool,
    runs: [Run; 2],
}

// The reference probe: a fixed series, Horner forced. A machine that has warmed reads it slow.
// Run for 30 ms before it is read: a thread back from a sleep is on an idle core, which reads
// several times slow by itself (the wait below then never ended).
fn reference() -> f64 {
    let ctx = Hyper::<Geo<8>>::new(x_once(1000, 7), 1000 + 64).expect("x 2^-shift <= 1/2");
    let mut out = vec![0u64; 128];
    let mut p = Probe::new("reference", move || {
        black_box(series_eval_dyn_at(&ctx, &mut out, SeriesAlg::Horner));
    });
    let t = Instant::now();
    while t.elapsed().as_millis() < 30 {
        (p.run)();
    }
    (0..5).map(|_| once(&mut p)).fold(f64::INFINITY, f64::min)
}

/// What the timing of a run of `tune` has cost and seen.
struct Clock {
    first: f64,
    /// The reference's worst reading at the start of a round, over its first.
    drift: f64,
    spent: f64,
    waited: f64,
    /// Timings read in place of timing: a shape not among them is left out.
    saved: Option<Saved>,
}

impl Clock {
    fn new() -> Self {
        Clock { first: reference(), drift: 1.0, spent: 0.0, waited: 0.0, saved: None }
    }

    // Waits, a minute at most, while the reference reads warm.
    fn settle(&mut self) {
        let t = Instant::now();
        let mut now = reference() / self.first;
        while now > WARM && t.elapsed().as_secs_f64() < 60.0 {
            std::thread::sleep(std::time::Duration::from_secs(5));
            now = reference() / self.first;
        }
        self.drift = self.drift.max(now);
        self.waited += t.elapsed().as_secs_f64();
    }

    /// Times the candidates `which`, in chunks, while `budget` seconds of timing are not spent
    /// (every one of them with no budget). Returns those timed. With saved timings nothing is
    /// timed: a shape's are read, and the seconds they took are spent as a tune's would be.
    fn time(&mut self, level: Level, cands: &[Cand], which: &[usize], threads: usize, budget: Option<f64>) -> Vec<(usize, [Run; 2])> {
        let mut out = Vec::new();
        for chunk in which.chunks(CHUNK) {
            if budget.is_some_and(|b| self.spent >= b) {
                break;
            }
            if let Some(saved) = &self.saved {
                for &c in chunk {
                    if let Some(&(runs, secs)) = saved.runs.get(&cands[c].name) {
                        self.spent += secs;
                        out.push((c, runs));
                    }
                }
                continue;
            }
            self.settle();
            let t = Instant::now();
            let shapes: Vec<(Id, [bool; K])> = chunk.iter().map(|&c| (cands[c].id, cands[c].can)).collect();
            let pool = time_here(level, &shapes, true);
            // On one thread, those the pool can change.
            let wide: Vec<usize> = (0..chunk.len()).filter(|&i| threads > 1 && cands[chunk[i]].pool).collect();
            let narrow: Vec<(Id, [bool; K])> = wide.iter().map(|&i| shapes[i]).collect();
            let one = if narrow.is_empty() { Vec::new() } else { on_one_thread(|| time_here(level, &narrow, false)) };
            for (i, &c) in chunk.iter().enumerate() {
                let alone = wide.iter().position(|&w| w == i).map_or(pool[i], |j| Run { entry: pool[i].entry, ..one[j] });
                out.push((c, [pool[i], alone]));
            }
            self.spent += t.elapsed().as_secs_f64();
        }
        out
    }
}

/// Shapes as a network sees and is charged for them, a row a shape a thread count.
#[derive(Default)]
struct Rows {
    x: Vec<f32>,
    can: Vec<bool>,
    /// Each algorithm's own ns: the entry's work taken off.
    ns: Vec<f64>,
    pass: [Vec<f64>; 2],
    live: Vec<usize>,
    frame: Vec<usize>,
    /// 0 on the pool, 1 on one thread.
    mode: Vec<usize>,
}

impl Rows {
    fn len(&self) -> usize {
        self.live.len()
    }

    fn push(&mut self, c: &Cand, run: &Run, mode: usize, threads: usize) {
        let mut x = c.x;
        x[THREADS] = plog2(if mode == 0 { threads as u64 } else { 1 });
        self.x.extend(x);
        self.can.extend(c.can);
        let own = |t: f64| if t.is_finite() { less_harness(t, run.entry) } else { f64::NAN };
        self.ns.extend(run.ns.map(own));
        for p in 0..2 {
            self.pass[p].extend(run.pass[p].map(own));
        }
        self.live.push(run.live);
        self.frame.push(c.frame);
        self.mode.push(mode);
    }

    fn of<'a>(cands: &[Cand], shots: impl Iterator<Item = &'a Shot>, threads: usize) -> Rows {
        let mut r = Rows::default();
        for s in shots {
            for mode in 0..if threads > 1 { 2 } else { 1 } {
                r.push(&cands[s.cand], &s.runs[mode], mode, threads);
            }
        }
        r
    }

    fn samples(&self) -> Samples {
        let mut s = Samples::new(F, K);
        for (x, ns) in self.x.chunks(F).zip(self.ns.chunks(K)) {
            s.push_times(x, ns);
        }
        s
    }

    fn only(&self, keep: impl Fn(usize) -> bool) -> Rows {
        let mut r = Rows::default();
        for i in (0..self.len()).filter(|&i| keep(i)) {
            r.x.extend_from_slice(&self.x[F * i..F * (i + 1)]);
            r.can.extend_from_slice(&self.can[K * i..K * (i + 1)]);
            r.ns.extend_from_slice(&self.ns[K * i..K * (i + 1)]);
            for p in 0..2 {
                r.pass[p].extend_from_slice(&self.pass[p][K * i..K * (i + 1)]);
            }
            r.live.push(self.live[i]);
            r.frame.push(self.frame[i]);
            r.mode.push(self.mode[i]);
        }
        r
    }

    // The fastest algorithm by one pass, charged at the other: what the noise alone costs a pick.
    fn floor(&self) -> f64 {
        let fastest = |t: &[f64]| (0..K).filter(|&i| t[i].is_finite()).min_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap()).unwrap_or(K - 1);
        let picks: Vec<usize> = self.pass[0].chunks(K).map(fastest).collect();
        net::lost_by(&picks, &self.pass[1], K).0
    }
}

// Every untimed candidate's rows of inputs, one a thread count.
fn inputs_of(cands: &[Cand], which: &[usize], threads: usize) -> (Vec<f32>, Vec<bool>) {
    let (mut x, mut can) = (Vec::new(), Vec::new());
    for &c in which {
        for t in if threads > 1 { vec![threads, 1] } else { vec![1] } {
            let mut row = cands[c].x;
            row[THREADS] = plog2(t as u64);
            x.extend(row);
            can.extend(cands[c].can);
        }
    }
    (x, can)
}

// For each of `which`: whether the council splits on it at either thread count, and the least
// margin of its vote between its two likeliest algorithms.
fn splits(members: &[Mlp], cands: &[Cand], which: &[usize], threads: usize) -> Vec<(bool, f32)> {
    let (x, can) = inputs_of(cands, which, threads);
    let per = if threads > 1 { 2 } else { 1 };
    let (split, vote) = (net::split(members, &x, &can), net::vote(members, &x, &can));
    (0..which.len())
        .map(|i| {
            let rows = per * i..per * (i + 1);
            let margin = rows
                .clone()
                .map(|r| {
                    let mut v: Vec<f32> = (0..K).filter(|&k| can[K * r + k]).map(|k| vote[K * r + k]).collect();
                    v.sort_by(|a, b| b.partial_cmp(a).unwrap());
                    if v.len() > 1 {
                        v[0] - v[1]
                    } else {
                        f32::INFINITY
                    }
                })
                .fold(f32::INFINITY, f32::min);
            (rows.clone().any(|r| split[r]), margin)
        })
        .collect()
}

fn share(v: impl Iterator<Item = bool>) -> f64 {
    let (mut n, mut yes) = (0usize, 0usize);
    for b in v {
        n += 1;
        yes += b as usize;
    }
    100.0 * yes as f64 / n.max(1) as f64
}

fn line(label: &str, picks: &[usize], rows: &Rows) {
    let l = net::lost_by(picks, &rows.ns, K);
    println!("    {label:<28} mean {:>5.2}%, worst {:>6.1}%, {:>5.2}% of the total time", 100.0 * l.0, 100.0 * l.1, 100.0 * l.2);
}

// A set of shapes charged: the live dispatch's picks, a member's, the vote's and the copy's.
fn show(what: &str, rows: &Rows, members: &[Mlp], copy: &Mlp) {
    if rows.len() == 0 {
        return;
    }
    println!("  {what} ({} rows; the noise alone costs a pick {:.2}%):", rows.len(), 100.0 * rows.floor());
    line("the live dispatch's picks", &rows.live, rows);
    let each: Vec<f64> = members.iter().map(|m| net::lost_by(&net::picks(&m.logits(&rows.x), &rows.can, K), &rows.ns, K).0).collect();
    let mean = each.iter().sum::<f64>() / each.len() as f64;
    let sd = (each.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / each.len() as f64).sqrt();
    println!("    {:<28} mean {:>5.2}% (the members differ {:.2}%)", "one member of the council", 100.0 * mean, 100.0 * sd);
    line("the council's vote", &net::picks(&net::vote(members, &rows.x, &rows.can), &rows.can, K), rows);
    line("the copy", &net::picks(&copy.logits(&rows.x), &rows.can, K), rows);
}

/// A tune's network: the copy's weights, flat as `series.pick_net` holds them, and its evidence
/// (marked `fit::REJECTED` where the copy misses `net::ACCEPT`).
pub struct Trained {
    pub weights: Vec<f32>,
    pub evidence: String,
}

/// The series' pick network trained at `level`'s range and reported: a tune's last step
/// (`series::tune_late`), and `cargo tune series --net`. With `analyze`, also what each group of
/// inputs is worth (developer analysis, as a fit's terms are).
pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    let began = Instant::now();
    let (frames, work, settled, budget) = range(level);
    let saved = match timings {
        Some(path) => Some(Saved::load(path)?.ok_or_else(|| format!("{}: no such file (`--collect` writes one)", path.display()))?),
        None => None,
    };
    let threads = saved.as_ref().map_or(rayon::current_num_threads(), |s| s.threads);
    println!(
        "the series' pick network ({}): frames to {frames} limbs, a probe's work to 2^{}, timed until the council splits on under {settled}% of the untimed (at most {budget:.0} s), a pool of {threads}",
        level.name(),
        work.ilog2()
    );
    let cands = candidates(0, PER_UNIT, (frames, work));
    // With saved timings a shape that is not among them is never chosen: it could not be timed.
    let kept = |c: &Cand| saved.as_ref().is_none_or(|s| s.runs.contains_key(&c.name));
    let inside: Vec<usize> = (0..cands.len()).filter(|&c| cands[c].inside && kept(&cands[c])).collect();
    println!("  {} candidates over frames to {} limbs, {} of them within this level's range", cands.len(), TOP.0, cands.iter().filter(|c| c.inside).count());
    // Shapes no round can choose, scattered over the level's range: timed first, so that every
    // round's council is charged on the same ones.
    let unseen = candidates(UNSEEN, PER_UNIT / 6, (frames, work));
    let mut pick: Vec<usize> = (0..unseen.len()).filter(|&c| unseen[c].inside && kept(&unseen[c])).collect();
    if let (Some(s), Some(path)) = (&saved, timings) {
        println!(
            "  nothing is timed: {} holds {} shapes' timings (a pool of {}), {} of the candidates in range and {} of the unseen",
            path.display(),
            s.runs.len(),
            s.threads,
            inside.len(),
            pick.len()
        );
    }
    let mut rng = Rng::new(1);
    let mut clock = Clock::new();
    clock.saved = saved;
    let want = match level {
        Level::Quick => 160,
        Level::Normal => 320,
        Level::Thorough => 1280,
    };
    let chosen: Vec<usize> = (0..want.min(pick.len())).map(|_| pick.swap_remove(rng.below(pick.len()))).collect();
    let fresh_shots: Vec<Shot> = clock.time(level, &unseen, &chosen, threads, None).into_iter().map(|(cand, runs)| Shot { cand, held: true, runs }).collect();
    let fresh = Rows::of(&unseen, fresh_shots.iter(), threads);
    println!("  {} unseen shapes timed in {:.0} s", fresh.len() / if threads > 1 { 2 } else { 1 }, clock.spent);
    let unseen_secs = clock.spent;
    clock.spent = 0.0;
    let mut timed: HashSet<usize> = HashSet::new();
    let mut shots: Vec<Shot> = Vec::new();
    let mut trained = 0.0;
    // The first batch: at random among those in range.
    let mut next: Vec<usize> = {
        let mut pool = inside.clone();
        (0..FIRST.min(pool.len())).map(|_| pool.swap_remove(rng.below(pool.len()))).collect()
    };
    let mut round = 0;
    let (members, held_split, stopped) = loop {
        round += 1;
        for (c, runs) in clock.time(level, &cands, &next, threads, Some(budget)) {
            timed.insert(c);
            // Every fourth timed shape is held out of training.
            shots.push(Shot { cand: c, held: shots.len() % 4 == 3, runs });
        }
        let t = Instant::now();
        let members = net::council(&Rows::of(&cands, shots.iter().filter(|s| !s.held), threads).samples(), 0);
        trained += t.elapsed().as_secs_f64();
        let held: Vec<usize> = shots.iter().filter(|s| s.held).map(|s| s.cand).collect();
        let held_split = share(splits(&members, &cands, &held, threads).into_iter().map(|s| s.0));
        let left: Vec<usize> = inside.iter().cloned().filter(|c| !timed.contains(c)).collect();
        let s = splits(&members, &cands, &left, threads);
        let rows = Rows::of(&cands, shots.iter().filter(|s| s.held), threads);
        let lost = |r: &Rows| 100.0 * net::lost_by(&net::picks(&net::vote(&members, &r.x, &r.can), &r.can, K), &r.ns, K).0;
        let open = share(s.iter().map(|s| s.0));
        println!(
            "  round {round}: {} shapes timed in {:.0} s; the council splits on {open:.1}% of the {} untimed in range; its vote loses {:.2}% on the unseen and {:.2}% on the {} held out",
            shots.len(),
            clock.spent,
            left.len(),
            lost(&fresh),
            lost(&rows),
            held.len()
        );
        let stop = if left.is_empty() {
            Some("every candidate in range is timed".to_string())
        } else if open < settled {
            Some(format!("the council splits on under {settled}% of the untimed"))
        } else if clock.spent >= budget {
            Some(format!("the cap on timing is spent, the council still splitting on {open:.1}% of the untimed"))
        } else {
            None
        };
        if let Some(why) = stop {
            println!("  stopped: {why}");
            break (members, held_split, why);
        }
        // The next batch: half where the council splits, the least margin first, half at random.
        let n = STEP.max(shots.len() / 4).min(left.len());
        let mut by_margin: Vec<usize> = (0..left.len()).filter(|&i| s[i].0).collect();
        by_margin.sort_by(|&a, &b| s[a].1.partial_cmp(&s[b].1).unwrap());
        let mut chosen: HashSet<usize> = by_margin.into_iter().take(n / 2).collect();
        while chosen.len() < n {
            chosen.insert(rng.below(left.len()));
        }
        let mut chosen: Vec<usize> = chosen.into_iter().map(|i| left[i]).collect();
        chosen.sort_unstable();
        // Timed in an order that is not the sequence's: a budget that ends a round early leaves no set out.
        next = (0..chosen.len()).map(|_| chosen.swap_remove(rng.below(chosen.len()))).collect();
    };
    let fitted = Rows::of(&cands, shots.iter().filter(|s| !s.held), threads);
    let held = Rows::of(&cands, shots.iter().filter(|s| s.held), threads);
    // The copy: the vote over every candidate, in range or past it.
    let all: Vec<usize> = (0..cands.len()).collect();
    let (pool_x, pool_can) = inputs_of(&cands, &all, threads);
    let t = Instant::now();
    let copy = net::copy(&members, &pool_x, &pool_can, 100);
    trained += t.elapsed().as_secs_f64();
    println!(
        "{} shapes timed ({} held out) in {:.0} s, {:.0} s of it waiting for the machine (the reference read up to {:.1}% over its first); {trained:.0} s of training",
        shots.len(),
        shots.iter().filter(|s| s.held).count(),
        clock.spent + clock.waited,
        clock.waited,
        100.0 * (clock.drift - 1.0)
    );
    if !members[0].flat.is_empty() {
        let names: Vec<&str> = members[0].flat.iter().map(|&i| Shape::INPUTS[i]).collect();
        println!("  inputs that did not vary over the timed shapes, their weights zero: {}", names.join(", "));
    }
    println!("time lost by a pick, the decision's own time not counted:");
    show("timed and held out (half of the timed were chosen where a council split)", &held, &members, &copy);
    if threads > 1 {
        show("  of them on the pool", &held.only(|i| held.mode[i] == 0), &members, &copy);
        show("  of them on one thread", &held.only(|i| held.mode[i] == 1), &members, &copy);
    }
    show("unseen, scattered over the range", &fresh, &members, &copy);
    // The verdict is the copy's, on the unseen: the held-out are harder the sooner a tune stops.
    let verdict = if fresh.len() == 0 {
        "not judged: no unseen shapes".to_string()
    } else {
        let l = net::lost_by(&net::picks(&copy.logits(&fresh.x), &fresh.can, K), &fresh.ns, K);
        format!(
            "{}: the copy loses {:.2}% on the unseen and {:.2}% of their time, against {}%{}",
            if l.0 <= net::ACCEPT && l.2 <= net::ACCEPT { "accepted" } else { REJECTED },
            100.0 * l.0,
            100.0 * l.2,
            100.0 * net::ACCEPT,
            if matches!(level, Level::Thorough) { "" } else { " (the thorough level is the standard)" }
        )
    };
    println!("  {verdict}");
    let evidence = format!(
        "{verdict}; one network trained to copy the vote of {} from fixed seeds, on {} synthetic series timed over frames to {frames} limbs with {} more held out ({stopped}), the unseen being {} others no round chose",
        net::COUNCIL,
        shots.iter().filter(|s| !s.held).count(),
        shots.iter().filter(|s| s.held).count(),
        fresh_shots.len()
    );
    // Peel: the outer octave of frames withheld, against the council that saw it.
    let outer = |frame: usize| frame as f64 > frames / 2.0;
    let far = held.only(|i| outer(held.frame[i]));
    let near = fitted.only(|i| !outer(fitted.frame[i]));
    if far.len() > 0 && near.len() > 0 {
        let t = Instant::now();
        let peeled = net::council(&near.samples(), 0);
        trained += t.elapsed().as_secs_f64();
        let of = |m: &[Mlp]| net::lost_by(&net::picks(&net::vote(m, &far.x, &far.can), &far.can, K), &far.ns, K).0;
        println!(
            "  peel: on the {} held-out rows past {} limbs, a council that timed nothing there loses {:.2}%, this one {:.2}%",
            far.len(),
            frames / 2.0,
            100.0 * of(&peeled),
            100.0 * of(&members)
        );
    }
    // Reach: where the timings settle the pick, by the frame's octave, over the thorough range.
    let s = splits(&members, &cands, &all, threads);
    println!("  the council's splits by frame (held-out timed shapes split {held_split:.1}%):");
    let mut lo = 4usize;
    while (lo as f64) < TOP.0 {
        // (lo, 2 lo], the first with lo itself.
        let of: Vec<usize> = all.iter().cloned().filter(|&c| cands[c].frame <= 2 * lo && (cands[c].frame > lo || lo == 4)).collect();
        println!(
            "    {:>4}-{:<4} limbs: {:>5.1}% of {:>4} candidates split, {:>4} timed{}",
            if lo == 4 { 4 } else { lo + 1 },
            2 * lo,
            share(of.iter().map(|&c| s[c].0)),
            of.len(),
            of.iter().filter(|c| timed.contains(c)).count(),
            if lo as f64 >= frames { "   (past this level's range)" } else { "" }
        );
        lo *= 2;
    }
    let t = Instant::now();
    if analyze {
        groups(&fitted, &held, &fresh);
    }
    let analysed = t.elapsed().as_secs_f64();
    let flat = copy.weights(crate::tuning::schema::SERIES_NET.2 as usize);
    let weights: Vec<String> = flat.iter().map(|w| format!("{w:e}")).collect();
    dump("series_pick_net.txt", &format!("# {F}-{}-4, {} weights: {}\n# {verdict}\n{}\n", net::HIDDEN, weights.len(), Shape::INPUTS.join(" "), weights.join("\n")));
    // Every timed row, for a script: a tune's own timings, which no saved file has. `held` is 0
    // for a row trained on, 1 for one held out, 2 for an unseen one.
    let mut tsv = vec![format!("name\theld\tmode\t{}\thorner\trect\tbin_split\tlive", Shape::INPUTS.join("\t"))];
    for (list, of, unseen_set) in [(&shots, &cands, false), (&fresh_shots, &unseen, true)] {
        for s in list {
            let r = Rows::of(of, std::iter::once(s), threads);
            let held = if unseen_set { 2 } else { s.held as u8 };
            for i in 0..r.len() {
                let x: Vec<String> = r.x[F * i..F * (i + 1)].iter().map(|v| format!("{v}")).collect();
                tsv.push(format!("{}\t{held}\t{}\t{}\t{}\t{}\t{}\t{}", of[s.cand].name, r.mode[i], x.join("\t"), r.ns[K * i], r.ns[K * i + 1], r.ns[K * i + 2], r.live[i]));
            }
        }
    }
    dump("series_net_timed.tsv", &(tsv.join("\n") + "\n"));
    println!("wrote target/tuning/series_pick_net.txt (the copy's weights) and series_net_timed.tsv (every timed row)");
    let all = began.elapsed().as_secs_f64();
    if timings.is_some() {
        println!(
            "{all:.0} s in all, nothing timed (the tune replayed spent {:.0} s timing): {trained:.0} training, {analysed:.0} on what the inputs are worth, {:.0} setting up and reporting",
            unseen_secs + clock.spent,
            all - trained - analysed
        );
    } else {
        println!(
            "{all:.0} s in all: {unseen_secs:.0} timing the unseen shapes, {:.0} timing the loop's, {:.0} waiting for the machine, {trained:.0} training, {analysed:.0} on what the inputs are worth, {:.0} setting up and reporting",
            clock.spent,
            clock.waited,
            all - unseen_secs - clock.spent - clock.waited - trained - analysed
        );
    }
    Ok(Trained { weights: flat, evidence })
}

/// `cargo tune series --net --collect FILE`: every unseen shape and every candidate in the
/// level's range timed into FILE, a shape a line, for `--timings FILE` to read in place of
/// timing. A shape already there is left alone, so a collection stopped is one resumed; they are
/// taken in a random order, so one stopped early is a sample of the range. A shape whose passes
/// disagree is timed again (`AGREE`, `TRIES`).
pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    use std::io::Write;
    let (frames, work, _, _) = range(level);
    let threads = rayon::current_num_threads();
    let have = Saved::load(path)?;
    if let Some(h) = have.as_ref().filter(|h| h.threads != threads) {
        return Err(format!("{}: its timings are a pool of {}'s, and this is one of {threads}", path.display(), h.threads));
    }
    let mut file = std::fs::OpenOptions::new().create(true).append(true).open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if have.is_none() {
        writeln!(file, "# series pick network timings, a pool of {threads}").map_err(|e| e.to_string())?;
    }
    let mut have: HashSet<String> = have.map_or_else(HashSet::new, |h| h.runs.into_keys().collect());
    println!("collecting the series' pick network's timings ({}): frames to {frames} limbs, a probe's work to 2^{}, a pool of {threads}; {} shapes in {} already", level.name(), work.ilog2(), have.len(), path.display());
    let (mut clock, mut rng) = (Clock::new(), Rng::new(2));
    let (mut again, mut noisy) = (0usize, 0usize);
    for (what, list) in [("unseen shapes", candidates(UNSEEN, PER_UNIT / 6, (frames, work))), ("candidates", candidates(0, PER_UNIT, (frames, work)))] {
        let mut todo: Vec<usize> = (0..list.len()).filter(|&c| list[c].inside && !have.contains(&list[c].name)).collect();
        let total = todo.len();
        let mut queue: std::collections::VecDeque<usize> = (0..total).map(|_| todo.swap_remove(rng.below(todo.len()))).collect();
        let mut tries: HashMap<usize, u32> = HashMap::new();
        let (mut done, mut said) = (0usize, Instant::now());
        while !queue.is_empty() {
            let batch: Vec<usize> = (0..queue.len().min(2 * CHUNK)).filter_map(|_| queue.pop_front()).collect();
            let before = clock.spent;
            let got = clock.time(level, &list, &batch, threads, None);
            let secs = (clock.spent - before) / batch.len() as f64;
            let mut lines = String::new();
            for (c, runs) in got {
                let n = tries.entry(c).or_insert(0);
                *n += 1;
                let agree = runs[0].agrees() && runs[1].agrees();
                if !agree && *n < TRIES {
                    again += 1;
                    queue.push_back(c);
                    continue;
                }
                noisy += !agree as usize;
                lines.push_str(&format!("{}\t{secs}\t{}\t{}\n", list[c].name, runs[0].fields(), runs[1].fields()));
                have.insert(list[c].name.clone());
                done += 1;
            }
            file.write_all(lines.as_bytes()).and_then(|_| file.flush()).map_err(|e| e.to_string())?;
            if said.elapsed().as_secs() >= 60 || queue.is_empty() {
                println!("  {done} of {total} {what} timed; {:.0} s of timing, {:.0} s of waiting for the machine", clock.spent, clock.waited);
                said = Instant::now();
            }
        }
    }
    println!(
        "{} shapes in {}; {again} timings taken again for passes over {:.0}% apart, {noisy} kept that way after {TRIES}; the reference read up to {:.1}% over its first",
        have.len(),
        path.display(),
        100.0 * (AGREE - 1.0),
        100.0 * (clock.drift - 1.0)
    );
    Ok(())
}

// The seeds of the councils with every input, which say what a difference between two councils is.
const FULL: [u64; 4] = [0, 100, 200, 300];

// What the inputs are worth (developer analysis, as a fit's terms are): a council without a group,
// or without one input, by its vote's time lost on the unseen rows (what a network is judged on)
// and on the held-out ones (more of them, and harder). The user's rule: a group stays unless a
// council without it loses no more than the councils with every input differ, and then those that
// pass are left out together. Read on both sets: the unseen alone are too few to tell one group
// from another. An input left out is made one value everywhere, so its weights are zero.
fn groups(fitted: &Rows, held: &Rows, fresh: &Rows) {
    let without = |x: &[f32], out: &[usize]| -> Vec<f32> {
        let mut x = x.to_vec();
        for row in x.chunks_mut(F) {
            for &i in out {
                row[i] = 0.0;
            }
        }
        x
    };
    let lost = |out: &[usize], seed: u64| -> (f64, f64) {
        let mut s = fitted.samples();
        s.x = without(&s.x, out);
        let m = net::council(&s, seed);
        let of = |r: &Rows| net::lost_by(&net::picks(&net::vote(&m, &without(&r.x, out), &r.can), &r.can, K), &r.ns, K).0;
        (of(fresh), of(held))
    };
    let row = |what: &str, l: (f64, f64), note: &str| println!("    {what:<34} {:>5.2}%  {:>5.2}%{note}", 100.0 * l.0, 100.0 * l.1);
    println!("  what the inputs are worth: a council's vote, its time lost on the {} unseen rows and on the {} held out", fresh.len(), held.len());
    let full: Vec<(f64, f64)> = FULL.iter().map(|&seed| lost(&[], seed)).collect();
    for (seed, &l) in FULL.iter().zip(&full) {
        row(&format!("every input, seeds from {seed}"), l, "");
    }
    // The line: the most a council with every input loses, on each set.
    let line = full.iter().fold((0.0, 0.0), |m: (f64, f64), l| (m.0.max(l.0), m.1.max(l.1)));
    let within = |l: (f64, f64)| l.0 <= line.0 && l.1 <= line.1;
    const MARK: &str = "no worse than every input";
    let (mut at, mut pass, mut passed) = (0, Vec::new(), Vec::new());
    for (name, n) in Shape::INPUT_GROUPS {
        let cols: Vec<usize> = (at..at + n).collect();
        at += n;
        let l = lost(&cols, FULL[0]);
        if within(l) {
            pass.extend(&cols);
            passed.push(name);
        }
        row(&format!("without {name}"), l, &format!("   ({}){}", Shape::INPUTS[cols[0]..at].join(", "), if within(l) { format!(": {MARK}") } else { String::new() }));
    }
    if passed.len() > 1 {
        let l = lost(&pass, FULL[0]);
        row("without all of those together", l, &format!("   ({}){}", passed.join(", "), if within(l) { format!(": {MARK}") } else { String::new() }));
    }
    println!("    one input left out, of the groups of several:");
    let mut at = 0;
    for (_, n) in Shape::INPUT_GROUPS {
        for i in (at..at + n).filter(|_| n > 1) {
            let l = lost(&[i], FULL[0]);
            row(&format!("without {}", Shape::INPUTS[i]), l, &if within(l) { format!("   {MARK}") } else { String::new() });
        }
        at += n;
    }
}
