//! Section `series`: the dynamic nodes' dispatch among Horner, rect and binary splitting. The
//! pick past the small-series table is a network's (`series_net.rs`, which `tune_late` trains);
//! what is fitted here are Horner's and rect's equations (`SeriesEq` over each one's `Parts`),
//! which the entry reads for rect's block length and nothing else. `timings` forces the two on
//! the synthetic family (`tuner/synth.rs`: no caller's series) and times the decision; `tune`
//! fits them on the series whose decision is within the share of the call; `small_table`
//! measures the table under that fit; `tune_late` fits again on what the table leaves (`Rows`)
//! and trains the network; `report` is `cargo tune series`. Each forced time has the entry's
//! own work taken off (context, term count, eligibility: the same whichever algorithm runs).

use crate::tuning::Value;
use crate::tuning::tuner::design::{Design, UNSEEN};
use crate::tuning::tuner::fit::{fit_named, fit_rel, rel_rms, Fit};
use crate::tuning::tuner::measure::{dump, pad, time_fit, verbose, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::tuner::synth::{x_static, Big, Den, Fact, Geo, Odd, Synth};
use crate::tuning::tuner::tables::{self, Plan, Row, Spec};
use crate::utils::series::{
    series_eval_at, series_eval_dyn_at, small_frame_span, BBPSeries, Bbp, Costs, Engel, EngelSeries, Hyper, HyperSeries, Parts, Series, SeriesAlg, SeriesEnv,
    SeriesEq, SeriesNode, Shape, SMALL_KINDS, SMALL_PICKS, SMALL_ROWS,
};
use std::cell::RefCell;
use std::hint::black_box;
use std::rc::Rc;

pub const ALGS: [SeriesAlg; 3] = [SeriesAlg::Horner, SeriesAlg::Rect, SeriesAlg::BinSplit];
// The two with an equation, in `ALGS`' order: its knobs' name and the columns its fit prices.
const EQS: [(&str, &[usize]); 2] = [("horner", &SeriesEq::HORNER), ("rect", &SeriesEq::RECT)];

// An equation set's prices, in `EQS`' order.
fn prices(eq: &SeriesEq) -> [&[f64; Parts::N]; 2] {
    [&eq.horner, &eq.rect]
}

// The column of `Parts` a kind of work is counted in.
fn col(name: &str) -> usize {
    Parts::NAMES.iter().position(|n| *n == name).expect("a column of Parts")
}

// The least of a range's predictions, over the algorithms that have one and can sum it.
fn least(c: &Costs) -> f64 {
    ALGS.iter().filter_map(|&alg| c.of(alg)).fold(f64::INFINITY, f64::min)
}

/// The frame a context's series is summed in at `w` limbs, as the typed entry's caller gets it:
/// (zero limbs, output limbs below them, range of terms). None when no limb is left.
pub(crate) fn framed<C: Series>(ctx: &C, w: usize) -> Option<(usize, usize, (u64, u64))> {
    let zeros = ctx.zeros();
    let len = w.checked_sub(zeros).filter(|&l| l > 0)?;
    Some((zeros, len, ctx.range(64 * (len + zeros) as u64)))
}

// The family is walked this many times over: a fit takes only the part its equations are read for.
const WALK: usize = 3;

// Where each of the two is timed, and so fitted: rect from a rho of 1/4 (below it its powers save
// nothing), Horner to a rho of 64 where x has 16 limbs or more and rect can run.
const RECT_FROM: f64 = 0.25;
const HORNER_TO: (f64, usize) = (64.0, 16);
// A forced algorithm predicted past this many ns, or 50 times the other's, isn't timed.
const HOPELESS_NS: f64 = 1e8;

/// One workload's measurements: Horner's and rect's forced ns (infinite where not timed), the
/// decision's, each one's parts, and what the table says of the range.
#[derive(Clone)]
pub struct SeriesTiming {
    pub name: String,
    /// Held out of a fit.
    pub held: bool,
    pub ns: [f64; 2],
    /// The entry's own work, inside every forced time.
    pub entry: f64,
    /// The decision: the shape, the network's pick, and rect's block length where it picks rect.
    pub decide: f64,
    /// Each one's parts under the live knobs (rect's at the block length timed).
    pub parts: [Option<Parts>; 2],
    /// The small-series table's pick under the live knobs.
    pub small: Option<SeriesAlg>,
    /// Whether each is in its area: a fit reads only those.
    pub area: [bool; 2],
    /// The shape's two ratios.
    pub rho: f64,
    pub beta: f64,
    /// `Shape::dials` and the table's class, for the dump.
    pub dials: [f64; 13],
    pub class: Option<usize>,
}

impl SeriesTiming {
    // Algorithm i's own time, where it was timed.
    fn own(&self, i: usize) -> Option<f64> {
        Some(self.ns[i] - self.entry).filter(|v| v.is_finite() && *v > 0.0)
    }

    // The faster of the two's time (binary splitting is not timed here: it has no equation).
    fn best(&self) -> f64 {
        self.ns.iter().cloned().fold(f64::INFINITY, f64::min)
    }

    /// Whether the decision is within `share` of the call (else the workload is the table's).
    pub fn read(&self, share: f64) -> bool {
        self.decide <= share * self.best()
    }

    /// Whether a fit takes the workload.
    pub fn fitted(&self, rows: Rows) -> bool {
        match rows {
            Rows::Share(share) => self.read(share),
            Rows::Table => self.small.is_none(),
        }
    }
}

/// Which workloads a fit takes: the calls its equations are read for.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Rows {
    /// Those whose own decision is within this share of the call (a first fit; `report`).
    Share(f64),
    /// Those the table in force names no algorithm for. Not `Share`: a row stands for a kind of
    /// series, so it takes some within the share and hands on some past it.
    Table,
}

/// Walks the family: a workload's typed context, its precision in limbs, whether a fit holds it out.
trait Visit {
    fn series<C: Series + 'static>(&mut self, name: String, ctx: C, w: usize, held: bool);
}

const FRAMES: (f64, f64) = (4.0, 1024.0);

// The most terms at w limbs: a term a bit, and a bound on a probe's cost.
fn most_terms(w: usize) -> u64 {
    (64 * w as u64).min((1 << 19) / w as u64).max(2)
}

// A point between lo and hi in log scale, from a scatter's y in [1, 2).
pub(crate) fn along(lo: f64, hi: f64, y: f64) -> u64 {
    (lo * (hi / lo).powf(y.log2())).round() as u64
}

// A member's Hyper series with an x, at n points of (frame, terms, x's bits).
fn hyper_x<S: HyperSeries + Synth + 'static>(from: usize, n: usize, v: &mut impl Visit) {
    let d = Design::of3(from, n, FRAMES, (1.0, 2.0), (1.0, 2.0), |w, y, z| {
        let w = w.round() as usize;
        Some((w, along(2.0, most_terms(w) as f64, y), along(2.0, 64.0 * w as f64, z)))
    })
    .in_pairs();
    for (&(w, t, xb), &held) in d.shapes.iter().zip(&d.held) {
        let ctx = Hyper::<S>::new(x_static(xb, 31 * xb + w as u64), xb + S::decay(64 * w as u64, t)).expect("x 2^-shift <= 1/2");
        v.series(format!("hyper {} w{w} t{t} x{xb}", S::name()), ctx, w, held);
    }
}

// A member's series without an x of its own (`make` gives its context from the shift), at n
// points of (frame, terms).
fn plain<S: Synth, C: Series + 'static>(kind: &str, tail: &str, make: impl Fn(u64) -> C, from: usize, n: usize, v: &mut impl Visit) {
    let d = Design::of(from, n, FRAMES, (1.0, 2.0), |w, y| {
        let w = w.round() as usize;
        Some((w, along(2.0, most_terms(w) as f64, y)))
    })
    .in_pairs();
    for (&(w, t), &held) in d.shapes.iter().zip(&d.held) {
        v.series(format!("{kind} {} w{w} t{t}{tail}", S::name()), make(S::decay(64 * w as u64, t)), w, held);
    }
}

/// The family, `n(quick)` shapes of each set (80 at the quick level), each set from its own
/// stretch of its sequence past `from`.
fn family(from: usize, n: &dyn Fn(usize) -> usize, v: &mut impl Visit) {
    // Sets apart in their sequences: no two share a point.
    let at = |set: usize| from + 20_000 * set;
    hyper_x::<Geo<8>>(at(0), n(12), v);
    hyper_x::<Geo<56>>(at(1), n(12), v);
    hyper_x::<Den<32>>(at(2), n(8), v);
    hyper_x::<Fact>(at(3), n(12), v);
    let one = "a shift of 1 or more";
    plain::<Geo<8>, _>("hyper", " x0", |s| Hyper::<Geo<8>>::new(&[1], s).expect(one), at(4), n(4), v);
    plain::<Den<32>, _>("hyper", " x0", |s| Hyper::<Den<32>>::new(&[1], s).expect(one), at(5), n(4), v);
    plain::<Fact, _>("hyper", " x0", |s| Hyper::<Fact>::new(&[1], s).expect(one), at(6), n(4), v);
    plain::<Fact, _>("engel", "", Engel::<Fact>::new, at(7), n(6), v);
    plain::<Den<32>, _>("engel", "", Engel::<Den<32>>::new, at(8), n(6), v);
    plain::<Odd, _>("bbp", "", Bbp::<Odd>::new, at(9), n(6), v);
    plain::<Big<40>, _>("bbp", "", Bbp::<Big<40>>::new, at(10), n(6), v);
}

// The fit's walk: each workload's parts and probes (Horner and rect, each in its area, then the
// entry's own work and the decision).
struct Timer<'p> {
    probes: &'p mut Vec<Probe<'static>>,
    rows: Vec<SeriesTiming>,
}

impl Visit for Timer<'_> {
    fn series<C: Series + 'static>(&mut self, name: String, ctx: C, w: usize, held: bool) {
        let Some((zeros, len, (a, b))) = framed(&ctx, w) else { return };
        let node = ctx.dyn_ctx();
        let ok = <C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros);
        let shape = <C::Dyn as SeriesNode>::shape(&node, a, b, len, zeros);
        let costs: Costs = shape.predictions_at(ok, &SeriesEq::read());
        let parts = <C::Dyn as SeriesNode>::parts(&node, a, b, len, zeros, None, &SeriesEnv::read());
        let (rho, beta) = (shape.rho(), shape.beta());
        let in_area = [!(ok.rect && rho > HORNER_TO.0 && shape.x_limbs() >= HORNER_TO.1), rho >= RECT_FROM];
        let area = [0, 1].map(|i| costs.of(ALGS[i]).is_some() && in_area[i]);
        let best = least(&costs);
        let ctx = Rc::new(ctx);
        let mut ns = [f64::INFINITY; 2];
        for i in 0..2 {
            let Some(pred) = costs.of(ALGS[i]) else { continue };
            if !area[i] || pred > HOPELESS_NS || pred > 50.0 * best {
                continue;
            }
            ns[i] = 0.0; // timed: filled in from the probes' order
            let (ctx, mut out, alg) = (ctx.clone(), vec![0u64; len], ALGS[i]);
            self.probes.push(Probe::new("forced", move || {
                black_box(series_eval_dyn_at(&*ctx, &mut out, alg));
            }));
        }
        let entry_ctx = ctx.clone();
        self.probes.push(Probe::new("entry", move || {
            let node = entry_ctx.dyn_ctx();
            let zeros = entry_ctx.zeros();
            let (a, b) = entry_ctx.range(64 * (len + zeros) as u64);
            black_box(<C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros));
        }));
        self.probes.push(decide_probe::<C>(Rc::new(ctx.dyn_ctx()), (a, b), (len, zeros)));
        self.rows.push(SeriesTiming {
            name,
            held,
            ns,
            entry: 0.0,
            decide: 0.0,
            parts,
            small: <C::Dyn as SeriesNode>::small(&node, a, b, len, zeros).map(|s| s.0),
            area,
            rho,
            beta,
            dials: shape.dials(),
            class: <C::Dyn as SeriesNode>::small_class(&node, a, b),
        });
    }
}

// A probe of the decision for a range: its shape, the network's inputs and its pick (and rect's
// block length by its own network where it picks rect), the networks read beforehand. What a
// decision costs does not follow its weights, so the table is measured before a tune trains them.
pub(crate) fn decide_probe<C: Series + 'static>(node: Rc<<C::Dyn as crate::utils::series::Node>::Ctx>, (a, b): (u64, u64), (len, zeros): (usize, usize)) -> Probe<'static> {
    let ok = <C::Dyn as SeriesNode>::eligible(&node, a, b, len, zeros);
    let (net, len_net, threads) = (crate::tuning::k::series::pick_net(), crate::tuning::k::rect_len::net(), rayon::current_num_threads());
    Probe::new("decide", move || {
        let shape = <C::Dyn as SeriesNode>::shape(black_box(&node), a, b, len, zeros);
        black_box(shape.decide_at(ok, net, len_net, threads));
    })
}

/// The family's timings and their noise: on the points a tune takes, or with `report` on points
/// none does; `cache` reads the times from a file that holds this set, else writes it.
pub fn timings(level: Level, report: bool, cache: Option<&std::path::Path>) -> (Vec<SeriesTiming>, Option<f64>) {
    let build = |probes: &mut Vec<Probe<'static>>| -> Vec<SeriesTiming> {
        let mut timer = Timer { probes, rows: Vec::new() };
        // BIGBITS_SERIES_FROM: a report on another stretch of the sequences.
        let unseen = std::env::var("BIGBITS_SERIES_FROM").ok().and_then(|v| v.parse().ok()).unwrap_or(UNSEEN);
        family(if report { unseen } else { 0 }, &|quick| WALK * level.fit_shapes(quick), &mut timer);
        timer.rows
    };
    let mut rows = build(&mut Vec::new());
    if let Some(path) = cache {
        if load(path, &mut rows) {
            return (rows, None);
        }
    }
    let timed = time_fit(level, |_| {
        let mut probes = Vec::new();
        build(&mut probes);
        probes
    });
    let mut at = 0;
    for r in &mut rows {
        // A workload's probes, in the order the walk pushed them.
        for v in r.ns.iter_mut().filter(|v| v.is_finite()) {
            *v = timed.ns[at];
            at += 1;
        }
        (r.entry, r.decide) = (timed.ns[at], timed.ns[at + 1]);
        at += 2;
    }
    if let Some(path) = cache {
        save(path, &rows);
    }
    (rows, Some(timed.noise))
}

// `--timings FILE`: a line a workload (name, the two forced times, entry, decision), so a change
// to the equations is read against the same measurements.
fn load(path: &std::path::Path, rows: &mut [SeriesTiming]) -> bool {
    let Ok(text) = std::fs::read_to_string(path) else { return false };
    let lines: std::collections::HashMap<&str, Vec<f64>> = text
        .lines()
        .filter_map(|l| {
            let mut f = l.split('\t');
            Some((f.next()?, f.filter_map(|v| v.parse().ok()).collect()))
        })
        .collect();
    if !rows.iter().all(|r| lines.get(r.name.as_str()).is_some_and(|v| v.len() == 4)) {
        return false;
    }
    for r in rows {
        let v = &lines[r.name.as_str()];
        (r.ns, r.entry, r.decide) = ([v[0], v[1]], v[2], v[3]);
    }
    true
}

fn save(path: &std::path::Path, rows: &[SeriesTiming]) {
    use std::io::Write;
    let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) else { return };
    for r in rows {
        let _ = writeln!(f, "{}\t{}\t{}\t{}\t{}", r.name, r.ns[0], r.ns[1], r.entry, r.decide);
    }
}

// Algorithm i's prices over its columns (`EQS`), fitted to its own times in its area on the
// workloads `rows` takes; the other columns keep `base`'s prices. `tied` (into, from, weight)
// prices `from` at `weight` times `into`. Returns the prices, the fit and the workload it misses
// most.
fn fit_cols(t: &[SeriesTiming], i: usize, base: [f64; Parts::N], tied: Option<(usize, usize, f64)>, noise: Option<f64>, rows: Rows) -> ([f64; Parts::N], Fit, String) {
    let (alg, cols) = EQS[i];
    let (mut x, mut y, mut fixed, mut held, mut names) = (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for r in t {
        if let (Some(p), Some(own)) = (r.parts[i].filter(|_| r.area[i] && r.fitted(rows)), r.own(i)) {
            let mut f = p.features();
            // A tied column is that much of the other's work.
            if let Some((into, from, weight)) = tied {
                f[into] += weight * f[from];
                f[from] = 0.0;
            }
            x.push(cols.iter().map(|&c| f[c]).collect::<Vec<f64>>());
            y.push(own);
            fixed.push((0..Parts::N).filter(|c| !cols.contains(c)).map(|c| base[c] * f[c]).sum::<f64>());
            held.push(r.held);
            names.push(r.name.as_str());
        }
    }
    let keys: Vec<&str> = cols.iter().map(|&c| Parts::NAMES[c]).collect();
    let fit = fit_named(&format!("series {alg} (forced, the entry's own work taken off): a price for each kind of work"), &keys, &x, &y, &fixed, &held, noise);
    let mut prices = base;
    for (&c, &v) in cols.iter().zip(&fit.beta) {
        prices[c] = v;
    }
    if let Some((into, from, weight)) = tied {
        prices[from] = weight * prices[into];
    }
    let worst = fit.worst.map_or(String::new(), |(k, miss)| format!("; worst at {} ({:+.0}%, {:.0} ns)", names[k], 100.0 * miss, y[k]));
    (prices, fit, worst)
}

/// The equations fitted to a set of timings.
pub struct Fitted {
    pub eq: SeriesEq,
    /// Horner's and rect's fits, and each one's worst workload.
    pub fits: [Fit; 2],
    pub worst: [String; 2],
}

/// Fits the two equations to the workloads `rows` takes: Horner, and rect on Horner's prices for
/// the kernels they share.
pub fn fit_equations(t: &[SeriesTiming], noise: Option<f64>, rows: Rows) -> Fitted {
    // A two-limb pass is priced at the kernels' ratio times a one-limb pass.
    let pass2 = (col("mul1"), col("mul2"), crate::tuning::k::series::horner_pass2());
    let (horner, fh, wh) = fit_cols(t, 0, [0.0; Parts::N], Some(pass2), noise, rows);
    // Rect has no price a call or a group.
    let mut base = horner;
    (base[col("call")], base[col("step")]) = (0.0, 0.0);
    let (rect, fr, wr) = fit_cols(t, 1, base, None, noise, rows);
    Fitted { eq: SeriesEq { horner, rect }, fits: [fh, fr], worst: [wh, wr] }
}

// A tune's timings, their noise and its first fits' held-out rms: first phase to second.
type Kept = (Vec<SeriesTiming>, Option<f64>, [f64; 2]);

thread_local! {
    static KEPT: RefCell<Option<Kept>> = const { RefCell::new(None) };
}

// The equations' prices as tuned values, set live. `said` gives a fit's evidence.
fn keep_fitted(f: &Fitted, said: &dyn Fn(usize, &Fit, &str) -> String, out: &mut Vec<Tuned>) {
    const WHAT: [&str; 2] = ["Horner forced", "rect forced, on Horner's prices for the kernels they share"];
    for (i, prices) in prices(&f.eq).into_iter().enumerate() {
        let ((alg, cols), what) = (EQS[i], WHAT[i]);
        // A column's knob: `series.<alg>_ns_<column>`.
        let key = |c: &usize| crate::tuning::knob(&format!("series.{alg}_ns_{}", Parts::NAMES[*c])).expect("every fitted column has its knob").name;
        let keys: Vec<&'static str> = cols.iter().map(key).collect();
        let evidence = said(i, &f.fits[i], &format!("{what}, in its area")) + &f.fits[i].dropped_text(&keys);
        for (&c, &key) in cols.iter().zip(&keys) {
            keep("series", out, Tuned { key, value: Value::Float(prices[c]), evidence: evidence.clone() });
        }
    }
}

// `series.horner_pass2`: `mul_prim2`'s ns a limb over `mul_prim`'s, each timed in place over
// 64-1024 limbs and fitted as a L + c. None when a fit gives no slope.
fn pass2_ratio(level: Level) -> Option<Tuned> {
    use crate::utils::mul::{mul_prim, mul_prim2};
    let n = level.fit_shapes(16);
    let lens: Vec<usize> = (0..n).map(|i| (64.0 * 16f64.powf((i as f64 + 0.5) / n as f64)).round() as usize).collect();
    let timed = time_fit(level, |pass| {
        let mut probes = Vec::new();
        for (i, &l) in lens.iter().enumerate() {
            // Odd multipliers never run a buffer to 0.
            let (mut a, mut b, m) = (pad(l, 2 * i as u64 + 3, pass), pad(l, 2 * i as u64 + 5, pass), 0x9e37_79b9_7f4a_7c15u64);
            probes.push(Probe::new("mul_prim", move || {
                black_box(mul_prim(black_box(&mut a), m));
            }));
            probes.push(Probe::new("mul_prim2", move || {
                black_box(mul_prim2(black_box(&mut b), ((m as u128) << 64) | m as u128));
            }));
        }
        probes
    });
    let x: Vec<Vec<f64>> = lens.iter().map(|&l| vec![l as f64, 1.0]).collect();
    let of = |from: usize| -> Vec<f64> { timed.ns.iter().skip(from).step_by(2).cloned().collect() };
    let (one, two) = (fit_rel(&x, &of(0)), fit_rel(&x, &of(1)));
    if !(one.beta[0] > 0.0 && two.beta[0] > 0.0) {
        return None;
    }
    let evidence = format!(
        "mul_prim2 at {:.3} ns a limb over mul_prim at {:.3}, each timed in place at {n} lengths of 64-1024 limbs and fitted as a L + c (relative rms {:.1}% and {:.1}%; passes differ {:.1}%)",
        two.beta[0],
        one.beta[0],
        100.0 * two.rel_rms,
        100.0 * one.rel_rms,
        100.0 * timed.noise
    );
    Some(Tuned { key: "horner_pass2", value: Value::Float((two.beta[0] / one.beta[0]).clamp(1.0, 16.0)), evidence })
}

/// First phase: Horner's and rect's equations fitted to the family, on the series the rule on
/// tables would leave the decision one by one (`Rows::Share`). The table is measured under this
/// fit (its rect cells run at the block length it gives), which carries no verdict.
pub fn tune(level: Level) -> Vec<Tuned> {
    let saved = crate::tuning::snapshot();
    let mut out = Vec::new();
    let share = tables::share();
    let (t, noise) = timings(level, false, None);
    // After the timings: as a tune's first measurement both kernels read 1.85x slow.
    if let Some(ratio) = pass2_ratio(level) {
        keep("series", &mut out, ratio);
    }
    let f = fit_equations(&t, noise, Rows::Share(share));
    let (read, all) = (t.iter().filter(|r| r.read(share)).count(), t.len());
    let said = |_: usize, fit: &Fit, what: &str| {
        format!(
            "a first fit, which the table is measured under (fitted again after it, on the series it hands on): {} shapes, held out {:.1}% ({what}; of the {read} of {all} synthetic series whose decision is within {:.0}% of the call)",
            fit.n,
            100.0 * fit.judged(),
            100.0 * share
        )
    };
    keep_fitted(&f, &said, &mut out);
    let first = [0, 1].map(|i| f.fits[i].judged());
    KEPT.with(|k| *k.borrow_mut() = Some((t, noise, first)));
    crate::tuning::restore(&saved);
    out
}

// The table's pick for every workload of the walk, by name.
impl Visit for std::collections::HashMap<String, Option<SeriesAlg>> {
    fn series<C: Series + 'static>(&mut self, name: String, ctx: C, w: usize, _: bool) {
        let Some((zeros, len, (a, b))) = framed(&ctx, w) else { return };
        self.insert(name, <C::Dyn as SeriesNode>::small(&ctx.dyn_ctx(), a, b, len, zeros).map(|s| s.0));
    }
}

/// Second phase, once `series.small` is in force: the equations fitted again from the first
/// phase's timings on the series the table leaves them (`Rows::Table`), then the pick network
/// trained under them (rect is timed at the block length they give). A fit above the line reads
/// NOISY (the model was revised once). Nothing without a first phase.
pub fn tune_late(level: Level) -> Vec<Tuned> {
    let Some((mut t, noise, first)) = KEPT.with(|k| k.borrow_mut().take()) else { return Vec::new() };
    let saved = crate::tuning::snapshot();
    let mut out = Vec::new();
    // The table just measured decides each timing's pick now.
    let mut named = std::collections::HashMap::new();
    family(0, &|quick| WALK * level.fit_shapes(quick), &mut named);
    for r in t.iter_mut() {
        r.small = named[&r.name];
    }
    let f = fit_equations(&t, noise, Rows::Table);
    let (read, all, share) = (t.iter().filter(|r| r.fitted(Rows::Table)).count(), t.len(), tables::share());
    // What the two rules differ by.
    let taken = t.iter().filter(|r| r.read(share) && !r.fitted(Rows::Table)).count();
    let handed = t.iter().filter(|r| !r.read(share) && r.fitted(Rows::Table)).count();
    let said = |i: usize, fit: &Fit, what: &str| {
        format!(
            "{} ({what}; the {read} of {all} synthetic series series.small names no algorithm for, where rect's block length is read from these equations: the table takes {taken} whose own decision is within {:.0}% of the call and hands on {handed} past it; the first fit, on the series within it, read {:.1}% held out; the entry's own work taken off{})",
            fit.evidence_revised(),
            100.0 * share,
            100.0 * first[i],
            f.worst[i]
        )
    };
    keep_fitted(&f, &said, &mut out);
    match super::series_net::report(level, false, None) {
        Ok(t) => keep("series", &mut out, Tuned { key: "pick_net", value: Value::Net(t.weights), evidence: t.evidence }),
        Err(e) => eprintln!("the series' pick network: {e}"),
    }
    crate::tuning::restore(&saved);
    out
}

// The small-series table's rows: every kind, an octave of frames at a time. A kind closes once a
// frame's first index is the equations'.
struct SmallSpec {
    terms: Vec<u32>,
    bucket: usize,
    open: Vec<usize>,
    rows: Vec<Row>,
}

// A kind's members, the series its cells are timed on: a width of x (ten), q's bits
// (`MEMBER_Q`) and an r past 1 or not, numbered (width * 4 + q) * 2 + r.
pub(crate) const MEMBERS: usize = MEMBER_KIND.len() * MEMBER_Q.len() * 2;
const MEMBER_Q: [u64; 4] = [8, 16, 32, 62];
// The table's kind of each width.
const MEMBER_KIND: [usize; 10] = [0, 1, 2, 3, 3, 4, 5, 5, 6, 7];

pub(crate) fn member_kind(member: usize) -> usize {
    MEMBER_KIND[member / 2 / MEMBER_Q.len()]
}

// A member's series at `len` limbs and `n` terms, as probes (each algorithm that can sum it,
// forced, then the decision); None where the member has no series.
pub(crate) fn member_cell(member: usize, len: usize, n: u64, probes: &mut Vec<Probe<'static>>) -> Option<Plan> {
    // Each Hyper width's x in bits.
    const X_BITS: [u64; 8] = [0, 12, 60, 2 * 64 - 8, 7 * 64, 14 * 64, 28 * 64, 48 * 64];
    let (rc, qc, width) = (member % 2, member / 2 % MEMBER_Q.len(), member / 2 / MEMBER_Q.len());
    if width >= MEMBER_KIND.len() || (width < 2 && rc == 1) {
        return None;
    }
    let class = MEMBER_KIND[width];
    // The shift's inputs, by the member's own rule: the frame's bits over the terms after the first.
    let (bits, after) = (64 * len as u64, n.max(2) - 1);
    fn cell<C: Series + 'static>(ctx: C, class: usize, len: usize, n: u64, probes: &mut Vec<Probe<'static>>) -> Option<Plan> {
        let (zeros, a) = (ctx.zeros(), ctx.start());
        let node = Rc::new(ctx.dyn_ctx());
        // Not filed under the member's kind: it would be timed for the wrong row.
        if <C::Dyn as SeriesNode>::small_class(&node, a, a + n) != Some(class) {
            return None;
        }
        let ok = <C::Dyn as SeriesNode>::eligible(&node, a, a + n, len, zeros);
        let mut picks = Vec::new();
        for (i, alg) in ALGS.into_iter().enumerate() {
            if !ok.allows(alg) || (alg == SeriesAlg::Rect && !<C::Dyn as SeriesNode>::RECT) {
                continue;
            }
            debug_assert_eq!(SMALL_PICKS[i], Some(alg));
            picks.push(i as u32);
            let (node, mut out) = (node.clone(), vec![0u64; len]);
            probes.push(Probe::new("cell", move || {
                black_box(series_eval_at::<C::Dyn>(&node, a, a + n, zeros, &mut out, alg));
            }));
        }
        // For the dump: the series' numbers and its two ratios.
        let shape = <C::Dyn as SeriesNode>::shape(&node, a, a + n, len, zeros);
        let note: Vec<f64> = shape.dials().into_iter().chain([shape.rho(), shape.beta()]).collect();
        probes.push(decide_probe::<C>(node, (a, a + n), (len, zeros)));
        Some(Plan { harness: false, picks, decide: true, least: 1.0, note })
    }
    // The cell of the context `$ctx` makes of the member `$S` with q of the member's bits.
    macro_rules! by_q {
        ($member:ident, |$S:ident| $ctx:expr) => {
            match qc {
                0 => by_q!(@ $member<8>, $S, $ctx),
                1 => by_q!(@ $member<16>, $S, $ctx),
                2 => by_q!(@ $member<32>, $S, $ctx),
                _ => by_q!(@ $member<62>, $S, $ctx),
            }
        };
        (@ $ty:ty, $S:ident, $ctx:expr) => {{
            type $S = $ty;
            cell($ctx, class, len, n, probes)
        }};
    }
    match (width, rc) {
        (0, _) => by_q!(Big, |S| Bbp::<S>::new(S::decay(bits, after))),
        (1, _) => by_q!(Den, |S| Engel::<S>::new(S::decay(bits, after))),
        (width, rc) => {
            let xb = X_BITS[width - 2];
            let x: &'static [u64] = if xb == 0 { &[1] } else { x_static(xb, 31 * xb + len as u64) };
            if rc == 1 {
                by_q!(Geo, |S| Hyper::<S>::new(x, xb + S::decay(bits, after)).ok()?)
            } else {
                by_q!(Den, |S| Hyper::<S>::new(x, xb + S::decay(bits, after)).ok()?)
            }
        }
    }
}

impl Spec for SmallSpec {
    fn equations(&self) -> Option<u32> {
        Some((SMALL_PICKS.len() - 1) as u32)
    }

    fn group(&mut self) -> Option<Vec<(u32, Vec<u32>)>> {
        if self.bucket >= SMALL_ROWS || self.open.is_empty() {
            return None;
        }
        Some(self.open.iter().map(|&kind| ((kind * SMALL_ROWS + self.bucket) as u32, self.terms.clone())).collect())
    }

    fn probes(&self, key: u32, size: u32, _: usize, probes: &mut Vec<Probe<'static>>) -> Vec<Plan> {
        let (kind, bucket) = (key as usize / SMALL_ROWS, key as usize % SMALL_ROWS);
        // The octave's smallest frame: its shortest series.
        let frame = small_frame_span(bucket).0;
        // A grid step is timed at its last term count (binary splitting steps up where its Q passes
        // a limb); the rule is read at its first, that fraction of the terms timed.
        let i = self.terms.iter().position(|&t| t == size).expect("a size of the grid");
        let count = self.terms.get(i + 1).map_or(size, |&next| next - 1) as u64;
        let least = size as f64 / count as f64;
        (0..MEMBERS).filter(|&m| member_kind(m) == kind).filter_map(|m| member_cell(m, frame, count, probes)).map(|p| Plan { least, ..p }).collect()
    }

    fn settled(&mut self, rows: Vec<Row>) {
        let equations = self.equations();
        self.open.retain(|&kind| !rows.iter().any(|r| r.key as usize / SMALL_ROWS == kind && r.all_equations(equations)));
        self.rows.extend(rows);
        self.bucket += 1;
    }
}

/// The `series.small` table and its evidence: for every kind and octave of frames, over the terms
/// by thirds of an octave, the kind's members each summed by every algorithm that can, with the
/// decision beside them (`tables::measure`).
pub fn small_table(level: Level) -> (Vec<u32>, String) {
    let mut spec = SmallSpec { terms: tables::octave_steps(1, 1 << 15, 3.0), bucket: 0, open: (0..SMALL_KINDS).collect(), rows: Vec::new() };
    let eps = level.eps().max(0.03);
    // Timed at the level below: tens of thousands of probes.
    let tally = tables::measure(level.lighter(), &mut spec, eps);
    spec.rows.sort_by_key(|r| r.key);
    if verbose() {
        // Every series at every index: a layout can be scored on these without timing again.
        let mut tsv = vec![format!("kind\tbucket\tstep\tleast\t{}\trho\tbeta\thorner\trect\tbin_split\tdecide", Shape::DIALS.join("\t"))];
        for r in &spec.rows {
            for c in &r.cells {
                for m in &c.of {
                    let of = |pick: u32| m.ns.iter().find(|x| x.0 == pick).map_or(f64::NAN, |x| x.1);
                    let note: Vec<String> = m.note.iter().map(|v| format!("{v}")).collect();
                    tsv.push(format!(
                        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                        r.key as usize / SMALL_ROWS,
                        r.key as usize % SMALL_ROWS,
                        c.size,
                        c.least,
                        note.join("\t"),
                        of(0),
                        of(1),
                        of(2),
                        m.decide.unwrap_or(f64::NAN)
                    ));
                }
            }
        }
        dump("series_cells.tsv", &(tsv.join("\n") + "\n"));
    }
    let same = |a: u32, b: u32| a as usize / SMALL_ROWS == b as usize / SMALL_ROWS;
    let t = tables::assemble(&spec.rows, same);
    let equations = spec.equations();
    let others = tables::sizes_above(&spec.rows, equations, eps, same);
    // The table's cells by pick.
    let mut cells = [0usize; 3];
    for r in &spec.rows {
        for c in &r.cells {
            let pick = tables::pick_at(&r.points, c.size).unwrap_or(u32::MAX) as usize;
            if pick < 3 {
                cells[pick] += 1;
            }
        }
    }
    let all = cells.iter().sum::<usize>().max(1) as f64;
    let ev = format!(
        "measured (table): {} change points over {} kinds, each cell on its kind's members ({others}); {}; inside it Horner has {:.0}% of the cells, rect {:.0}%, binary splitting {:.0}%",
        t.len() / 3,
        SMALL_KINDS,
        tally.text(),
        100.0 * cells[0] as f64 / all,
        100.0 * cells[1] as f64 / all,
        100.0 * cells[2] as f64 / all
    );
    (t, ev)
}

// One set's line: each equation's relative rms against its algorithm's own times, under `eq`.
fn show(label: &str, t: &[&SeriesTiming], eq: &SeriesEq) {
    let prices = prices(eq);
    let e = [0, 1].map(|i| {
        let v: Vec<f64> = t.iter().filter_map(|r| Some(r.parts[i]?.ns_with(prices[i]) / r.own(i)? - 1.0)).collect();
        (v.len(), rel_rms(&v))
    });
    println!("    {label:<12} rms Horner {:.1}% over {}, rect {:.1}% over {}", 100.0 * e[0].1, e[0].0, 100.0 * e[1].1, e[1].0);
}

/// `cargo tune series`, on workloads no tune fitted: Horner's and rect's equations, which the
/// entry reads for rect's block length (its pick is the network's: `series --net`), fitted now on
/// the half not held out; each one's rms on each half under the live prices and the fitted; and
/// the decision's share of the call.
pub fn report(level: Level, cache: Option<&std::path::Path>) {
    let here = tables::share();
    // The table in force was measured at the rule's share: under another, a series is the
    // decision's by its own cost.
    let rows = if here == tables::SHARE { Rows::Table } else { Rows::Share(here) };
    println!("the series' equations ({}): Horner's and rect's, on the synthetic family", level.name());
    let (all, noise) = timings(level, true, cache);
    let live = SeriesEq::read();
    let f = fit_equations(&all, noise, rows);
    let read: Vec<&SeriesTiming> = all.iter().filter(|r| r.fitted(rows)).collect();
    println!(
        "{} workloads: the table names an algorithm for {}; the other {} are the network's to pick for, and rect's block length there is these equations'",
        all.len(),
        all.len() - read.len(),
        read.len()
    );
    let named = |cols: &[usize], prices: &[f64; Parts::N]| -> String {
        cols.iter().map(|&c| format!("{} {:.4}", Parts::NAMES[c], prices[c])).collect::<Vec<_>>().join(", ")
    };
    for (i, prices) in prices(&f.eq).into_iter().enumerate() {
        println!("  fitted now, {:?}: {}{}\n    {}", ALGS[i], f.fits[i].evidence_revised(), f.worst[i], named(EQS[i].1, prices));
    }
    for (name, held) in [("fitted set", false), ("held-out set", true)] {
        let t: Vec<&SeriesTiming> = read.iter().cloned().filter(|r| r.held == held).collect();
        println!("  {name} ({} workloads):", t.len());
        show("live prices", &t, &live);
        show("fitted now", &t, &f.eq);
    }
    // The decision against the call, by the faster of the two timed.
    let share: Vec<f64> = read.iter().filter(|r| r.best().is_finite()).map(|r| r.decide / r.best()).collect();
    if !share.is_empty() {
        println!(
            "  the decision is {:.1}% of the call on average over {} of them and {:.1}% at most (against the faster of Horner and rect: binary splitting is not timed here)",
            100.0 * share.iter().sum::<f64>() / share.len() as f64,
            share.len(),
            100.0 * share.iter().cloned().fold(0.0, f64::max)
        );
    }
    if verbose() {
        let mut tsv: Vec<String> = Vec::new();
        for r in all.iter() {
            for (i, prices) in prices(&f.eq).into_iter().enumerate() {
                if let (Some(p), Some(own)) = (r.parts[i], r.own(i)) {
                    let cols: Vec<String> = p.features().iter().map(|v| format!("{v}")).collect();
                    tsv.push(format!(
                        "{}\t{}\t{}\t{:?}\t{own}\t{}\t{}\t{}\t{}\t{}\t{}",
                        if r.fitted(rows) { "read" } else { "table" },
                        if r.held { "held" } else { "fit" },
                        r.name,
                        ALGS[i],
                        p.ns_with(prices),
                        r.decide,
                        cols.join("\t"),
                        r.rho,
                        r.beta,
                        r.area[i] as u8
                    ));
                }
            }
        }
        let head = format!("region\tset\tname\talg\tns\tpred\tdecide\t{}\trho\tbeta\tarea", Parts::NAMES.join("\t"));
        dump("series_parts.tsv", &format!("{head}\n{}\n", tsv.join("\n")));
    }
}
