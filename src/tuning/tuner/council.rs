//! A pick network's tune, whatever its stack picks among (docs/nn_dispatch.md, "The council"):
//! candidates with their inputs computed and nothing timed; a council of networks from fixed
//! seeds trained on those timed, the timed set grown where it splits, and one network trained to
//! copy its vote. A level sets how far the timed set reaches and how long it may take, nothing
//! else. A stack (`Stack`) gives its candidates, its timing and its reference probe; the loop, the
//! verdict, the inputs' analysis and the collection a tune replays (`collect`) are here.

use crate::tuning::tuner::measure::{
    dump, on_one_thread, rest, time_fit_with_seeds, Level, Probe, WARM,
};
use crate::tuning::tuner::net::{self, Mlp, Rng, Samples};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::net::plog2;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::time::Instant;

/// Marker placed in a rejected network's (or fit's) evidence string, counted by the tuner.
pub const REJECTED: &str = "REJECTED";

// The first batch timed, and the least a later one adds.
const FIRST: usize = 240;
const STEP: usize = 120;
/// Shapes a call of a stack's timing: the budget is read between them.
pub const CHUNK: usize = 48;
/// A collection times a shape again, this many times at most, while the two passes of one of its
/// ways are further apart than this: something else ran.
pub const AGREE: f64 = 1.10;
pub const TRIES: u32 = 3;
/// A way past this many times its shape's fastest in one run is charged that run.
pub const HOPELESS: f64 = 4.0;
/// A level's stop and cap: the timed set is enough once the council splits on under this
/// percentage of the untimed candidates in range (the user's numbers), and the most seconds of
/// timing. The user's decisions: the range and the stop follow the level, nothing else. The stop
/// is never judged against the held-out's splits: neither is trained on, so they are one
/// population.
pub fn stop(level: Level) -> (f64, f64) {
    match level {
        Level::Quick => (3.0, 120.0),
        Level::Normal => (2.0, 360.0),
        Level::Thorough => (1.0, 1200.0),
    }
}

/// A candidate: a shape's inputs on one thread, the ways that can take it (one a way of the
/// stack's `WAYS`), and where it sits.
pub struct Cand<I> {
    pub id: I,
    pub name: String,
    pub x: Vec<f32>,
    pub can: Vec<bool>,
    /// What the range and the reports go by (a series' frame, a batch's longest input).
    pub size: f64,
    /// Within the level's range.
    pub inside: bool,
    /// Large enough for the pool to change its times: timed on one thread too.
    pub pool: bool,
}

/// A stack's side of its tune.
pub trait Stack: Sync {
    /// What builds a candidate's shape again, on any thread.
    type Id: Copy + Send + Sync;
    /// "the series' pick network".
    const WHAT: &'static str;
    /// A collection's header names it: "series pick network".
    const TAG: &'static str;
    /// Its dumps: target/tuning/{DUMP}_pick_net.txt and {DUMP}_net_timed.tsv.
    const DUMP: &'static str;
    /// The ways it picks among, as many as the stack has (`OUTPUTS` or fewer).
    const WAYS: &'static [&'static str];
    /// Ways this close in `WAYS`' order count as one pick to the stop: a council whose members'
    /// picks lie within it does not split there. 0: every way is its own. For ways in order of a
    /// size (rect's block lengths), where neighbours are near ties by nature.
    const NEAR: usize = 0;
    /// What the timings' `live` is.
    const LIVE: &'static str = "the live dispatch's picks";
    /// What `size` is, many and one: ("frames", "frame").
    const SIZE: (&'static str, &'static str);
    /// The reach report's octaves of `size`: from the first to the thorough range's top.
    const SPAN: (f64, f64);
    /// What a candidate is, in the evidence: "synthetic series".
    const SHAPES: &'static str;
    /// The network's hidden units (defaults to `net::HIDDEN` = 32).
    const HIDDEN: usize = net::HIDDEN;
    /// The network's logits, its last layer's width.
    const OUTPUTS: usize;
    /// Unseen mean-loss acceptance threshold (time-weighted loss stays at `net::ACCEPT` = 1%).
    const ACCEPT_MEAN: f64 = net::ACCEPT;
    /// The thread count's place among the inputs; None for a stack whose times the pool can't
    /// change, which is timed and trained on the pool alone.
    const THREADS: Option<usize>;
    /// The inputs' names, and their groups in order (the inputs' analysis).
    fn inputs() -> &'static [&'static str];
    fn groups() -> &'static [(&'static str, usize)];
    /// The level's reach as said, and its top `size` (the peel withholds its upper half).
    fn reach(level: Level) -> (String, f64);
    /// The candidates over the thorough range, `inside` the level's, or the unseen ones: shapes
    /// no round can choose.
    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Self::Id>>;
    /// Times shapes where it is called (on the pool or on one thread): each way of `can`, the
    /// fastest's rivals past `HOPELESS` charged one run, and with `entry` the entry's own time.
    fn time_here(&self, level: Level, shapes: &[(Self::Id, Vec<bool>)], entry: bool) -> Vec<Run>;
    /// A fixed probe a machine that has warmed reads slow.
    fn reference(&self) -> f64;
    /// A way's own ns from its timing and the entry's.
    fn own(t: f64, entry: f64) -> f64;
    /// A candidate's thread-count input on `threads`: `0.0` when `c.pool` is false (so training
    /// matches runtime dispatchers that gate `pool_width()` on `c.pool`).
    fn threads_input(c: &Cand<Self::Id>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }
    /// Updates a candidate's input vector for `threads` (called for both pool and 1-thread rows).
    /// Stacks with additional thread-dependent flags (such as `gpu_can`) override this so training
    /// and inference inputs match on every thread count.
    fn adjust_inputs(c: &Cand<Self::Id>, x: &mut [f32], threads: usize) {
        if let Some(at) = Self::THREADS {
            x[at] = Self::threads_input(c, threads);
        }
    }
}

/// ns a call of a probe: one run to warm it, then the mean of as many as fill 20 us.
pub fn once(p: &mut Probe) -> f64 {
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

/// Runs `time_fit` across the kept ways (and optional entry probe) of each shape, writing
/// two-pass timings into `runs`. Shared by `time_ways` and custom screeners such as `rect_len`.
pub fn time_kept<'s, 'p, Id: Copy, State>(
    level: Level,
    shapes: &[(Id, Vec<bool>)],
    states: &'s [State],
    kept: &[Vec<usize>],
    runs: &mut [Run],
    mut build_shape: impl FnMut(Id, &'s State, &[usize], usize, &mut Vec<Probe<'p>>) -> bool,
) {
    assert_eq!(
        shapes.len(),
        states.len(),
        "time_kept: shapes/states length mismatch"
    );
    assert_eq!(
        shapes.len(),
        kept.len(),
        "time_kept: shapes/kept length mismatch"
    );
    assert_eq!(
        shapes.len(),
        runs.len(),
        "time_kept: shapes/runs length mismatch"
    );
    let mut pass0_entry: Option<Vec<bool>> = None;
    let mut has_entry = Vec::with_capacity(shapes.len());
    let target_ns = level.batch_ns();
    let timed = time_fit_with_seeds(level, |pass, seeds| {
        has_entry.clear();
        let mut probes = Vec::new();
        for ((((id, _), state), ways), run) in shapes.iter().zip(states).zip(kept).zip(runs.iter())
        {
            let before = probes.len();
            let e = build_shape(*id, state, ways, pass, &mut probes);
            assert_eq!(
                probes.len() - before,
                ways.len() + usize::from(e),
                "time_kept: build_shape pushed unexpected number of probes"
            );
            if pass == 0 {
                for &w in ways {
                    let ns = run.ns[w];
                    let seed = if ns.is_finite() && ns > 0.0 {
                        ((target_ns / ns.max(1.0)).ceil() as u64).clamp(1, 1 << 26)
                    } else {
                        0
                    };
                    seeds.push(seed);
                }
                if e {
                    // Entry probes seed from the prior `"entry"` probe in `calibrate_slice`.
                    seeds.push(0);
                }
            }
            has_entry.push(e);
        }
        if let Some(ref prev) = pass0_entry {
            assert_eq!(
                prev, &has_entry,
                "time_kept: build_shape entry flags differed between passes"
            );
        } else {
            pass0_entry = Some(has_entry.clone());
        }
        probes
    });
    let mut at = 0;
    for ((run, ways), e) in runs.iter_mut().zip(kept).zip(has_entry) {
        for &w in ways {
            (run.ns[w], run.pass[0][w], run.pass[1][w]) =
                (timed.ns[at], timed.passes[0][at], timed.passes[1][at]);
            at += 1;
        }
        if e {
            run.entry = timed.ns[at];
            at += 1;
        }
    }
    assert_eq!(
        at,
        timed.ns.len(),
        "time_kept: unpacked probe count mismatch"
    );
}

/// Shared two-stage timing driver for `Stack::time_here` using precomputed per-shape `states`
/// (allowing probes to borrow from `states` without cloning):
/// 1. Screens each eligible way once (twice if it reads past `HOPELESS * first`), or charges
///    `hopeless_floor` without running a probe when provided.
/// 2. Times all ways within `HOPELESS * best` (plus optional `entry_probe`) via `time_fit`.
#[allow(clippy::too_many_arguments)]
pub fn time_ways_with<'s, 'p, Id: Copy, State>(
    level: Level,
    k: usize,
    shapes: &[(Id, Vec<bool>)],
    states: &'s [State],
    mut hopeless_floor: impl FnMut(Id, &'s State, usize) -> Option<f64>,
    mut live: impl FnMut(Id, &'s State) -> usize,
    mut entry_probe: impl FnMut(Id, &'s State, usize) -> Option<Probe<'p>>,
    mut way_probe: impl FnMut(Id, &'s State, usize, usize) -> Probe<'p>,
) -> Vec<Run> {
    assert_eq!(
        shapes.len(),
        states.len(),
        "time_ways_with: shapes/states length mismatch"
    );
    let mut runs = Vec::with_capacity(shapes.len());
    let mut kept = Vec::with_capacity(shapes.len());
    for ((id, can), state) in shapes.iter().zip(states) {
        assert_eq!(
            can.len(),
            k,
            "time_ways_with: candidate eligibility mask length must equal k"
        );
        let id = *id;
        let mut ns = vec![f64::NAN; k];
        let mut probes: Vec<(usize, Probe<'p>)> = Vec::new();
        for w in 0..k {
            if !can[w] {
                continue;
            }
            if let Some(floor) = hopeless_floor(id, state, w) {
                ns[w] = floor;
                continue;
            }
            probes.push((w, way_probe(id, state, w, 0)));
        }
        for (w, p) in probes.iter_mut() {
            ns[*w] = once(p);
        }
        // What reads hopeless is read again and the lesser kept: one slow reading of the fastest
        // way would otherwise be its time, charged to every pick of it.
        let first = net::best_time(&ns);
        for (w, p) in probes.iter_mut() {
            if ns[*w] > HOPELESS * first {
                ns[*w] = ns[*w].min(once(p));
            }
        }
        let best = net::best_time(&ns);
        kept.push(
            (0..k)
                .filter(|&w| can[w] && ns[w] <= HOPELESS * best)
                .collect::<Vec<_>>(),
        );
        runs.push(Run {
            pass: [ns.clone(), ns.clone()],
            ns,
            entry: 0.0,
            live: live(id, state),
        });
    }
    time_kept(
        level,
        shapes,
        states,
        &kept,
        &mut runs,
        |id, state, ways, pass, out| {
            for &w in ways {
                out.push(way_probe(id, state, w, pass));
            }
            if let Some(ep) = entry_probe(id, state, pass) {
                out.push(ep);
                true
            } else {
                false
            }
        },
    );
    runs
}

/// Shared two-stage timing driver with a per-shape `setup` hook (for `'static` probes).
#[allow(clippy::too_many_arguments)]
pub fn time_ways<Id: Copy, State>(
    level: Level,
    k: usize,
    shapes: &[(Id, Vec<bool>)],
    mut setup: impl FnMut(Id, &[bool]) -> State,
    hopeless_floor: impl FnMut(Id, &State, usize) -> Option<f64>,
    live: impl FnMut(Id, &State) -> usize,
    entry_probe: impl FnMut(Id, &State, usize) -> Option<Probe<'static>>,
    way_probe: impl FnMut(Id, &State, usize, usize) -> Probe<'static>,
) -> Vec<Run> {
    let states: Vec<State> = shapes.iter().map(|(id, can)| setup(*id, can)).collect();
    time_ways_with(
        level,
        k,
        shapes,
        &states,
        hopeless_floor,
        live,
        entry_probe,
        way_probe,
    )
}

/// Shared `adjust_inputs` helper for stacks with a `gpu_can` input: sets the thread input and
/// zeroes `gpu_can` off-pool or whenever `threads` differs from `ntt.threads`.
pub fn adjust_gpu_inputs<S: Stack>(c: &Cand<S::Id>, x: &mut [f32], threads: usize) {
    if let Some(at) = S::THREADS {
        x[at] = S::threads_input(c, threads);
    }
    if let Some(g) = S::inputs().iter().position(|&n| n == "gpu_can") {
        if !c.pool || threads != crate::utils::NttKnobs::read().threads {
            x[g] = 0.0;
        }
    }
}

/// Trains a stack's pick network at `level` and installs it live as `section.key`.
pub fn tune_net<S: Stack>(stack: &S, level: Level, section: &str, key: &'static str) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(stack, level, false, None) {
        Ok(t) => keep(
            section,
            &mut out,
            Tuned {
                key,
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("{}: {e}", S::WHAT),
    }
    out
}

/// One shape timed on the calling thread's pool, a number a way of the stack's `WAYS`.
#[derive(Clone)]
pub struct Run {
    /// Each way's ns (not a number: it can't take the shape).
    pub ns: Vec<f64>,
    /// The same by each of the two passes, for those timed past their first run.
    pub pass: [Vec<f64>; 2],
    pub entry: f64,
    pub live: usize,
}

impl Run {
    /// A run of `k` ways with nothing timed yet.
    pub fn new(k: usize) -> Run {
        Run {
            ns: vec![f64::NAN; k],
            pass: [vec![f64::NAN; k], vec![f64::NAN; k]],
            entry: 0.0,
            live: 0,
        }
    }

    // A run as a file's fields (its live pick, its entry, then each way's ns, its first pass's
    // and its second's: 2 + 3 k), and back.
    pub(crate) fn fields(&self) -> String {
        let v: Vec<String> = [&self.ns, &self.pass[0], &self.pass[1]]
            .into_iter()
            .flatten()
            .map(|t| format!("{t}"))
            .collect();
        format!("{}\t{}\t{}", self.live, self.entry, v.join("\t"))
    }

    pub(crate) fn of(f: &[&str], k: usize) -> Option<Run> {
        let t: Vec<f64> = f
            .get(1..2 + 3 * k)?
            .iter()
            .map(|v| v.parse().ok())
            .collect::<Option<_>>()?;
        let entry = t[0];
        if !entry.is_finite() || entry < 0.0 {
            return None;
        }
        let ways = |i: usize| t[i..i + k].to_vec();
        let ns = ways(1);
        let pass0 = ways(1 + k);
        let pass1 = ways(1 + 2 * k);
        let valid_timing = |v: f64| v.is_nan() || (v.is_finite() && v > 0.0);
        if !ns.iter().copied().all(valid_timing)
            || !ns.iter().any(|v| v.is_finite())
            || !pass0.iter().copied().all(valid_timing)
            || !pass1.iter().copied().all(valid_timing)
        {
            return None;
        }
        Some(Run {
            live: f[0].parse().ok().filter(|&l: &usize| l < k)?,
            entry,
            ns,
            pass: [pass0, pass1],
        })
    }

    // Its two passes within `AGREE` of each other, for every way timed twice.
    fn agrees(&self) -> bool {
        self.pass[0]
            .iter()
            .zip(&self.pass[1])
            .all(|(a, b)| !(a.is_finite() && b.is_finite()) || (a / b).ln().abs() <= AGREE.ln())
    }
}

/// Timings kept in a file, which `collect` writes and a replay reads: a shape's two runs and the
/// seconds its timing took, by its name. They are one build's on one pool: a change to what the
/// stack's ways run on wants them collected again.
pub(crate) struct Saved {
    pub(crate) threads: usize,
    pub(crate) runs: HashMap<String, ([Run; 2], f64)>,
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) skipped: usize,
}

impl Saved {
    // The file's timings for a stack of `k` ways, or none where there is no file yet.
    pub(crate) fn load(path: &Path, tag: &str, k: usize) -> Result<Option<Saved>, String> {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        let bad = |what: &str| format!("{}: {what}", path.display());
        let mut lines = text.lines();
        let head = format!("# {tag} timings, a pool of ");
        let threads = lines
            .next()
            .and_then(|l| l.strip_prefix(head.as_str()))
            .and_then(|n| n.parse::<usize>().ok())
            .filter(|&n| n > 0)
            .ok_or_else(|| bad("not a file of this network's `--collect`"))?;
        let mut runs = HashMap::new();
        let mut skipped = 0usize;
        let w = 2 + 3 * k;
        let expected_cols = 2 + 2 * w;
        for l in lines {
            if l.is_empty() {
                continue;
            }
            let f: Vec<&str> = l.split('\t').collect();
            // A line cut short by a stop or corrupted is skipped and counted.
            let row = if f.len() == expected_cols && !f[0].is_empty() {
                (|| {
                    let secs = f
                        .get(1)?
                        .parse::<f64>()
                        .ok()
                        .filter(|s| s.is_finite() && *s >= 0.0)?;
                    Some((
                        secs,
                        Run::of(f.get(2..2 + w)?, k)?,
                        Run::of(f.get(2 + w..2 + 2 * w)?, k)?,
                    ))
                })()
            } else {
                None
            };
            if let Some((secs, a, b)) = row {
                runs.insert(f[0].to_string(), ([a, b], secs));
            } else {
                skipped += 1;
            }
        }
        if skipped > 0 {
            eprintln!(
                "warning: {}: skipped {skipped} malformed timing line(s)",
                path.display()
            );
        }
        Ok(Some(Saved {
            threads,
            runs,
            skipped,
        }))
    }
}

/// Checks an existing `--collect` file on resume: if its last line is not newline-terminated,
/// truncates that unterminated trailing partial line (or terminates a header-only line) so
/// subsequent appends cannot glue onto a partial row. Returns the number of truncated bytes.
pub(crate) fn sanitize_partial_last_line(path: &Path) -> Result<usize, String> {
    use std::io::Write;
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    if bytes.is_empty() || bytes.ends_with(b"\n") {
        return Ok(0);
    }
    if let Some(last_nl) = bytes.iter().rposition(|&b| b == b'\n') {
        let new_len = last_nl + 1;
        let dropped = bytes.len() - new_len;
        let file = std::fs::OpenOptions::new()
            .write(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        file.set_len(new_len as u64)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        eprintln!(
            "warning: {}: truncated unterminated partial last line ({dropped} bytes) before resuming",
            path.display()
        );
        Ok(dropped)
    } else {
        // Only the validated header line is present, without a trailing newline: terminate it.
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(path)
            .map_err(|e| format!("{}: {e}", path.display()))?;
        file.write_all(b"\n")
            .and_then(|_| file.flush())
            .map_err(|e| format!("{}: {e}", path.display()))?;
        Ok(0)
    }
}

/// A timed shape: on the pool, and on one thread (the pool's again for a shape too small for it
/// to matter).
struct Shot {
    cand: usize,
    held: bool,
    runs: [Run; 2],
}

/// What the timing of a tune has cost and seen.
struct Clock<'s, S: Stack> {
    stack: &'s S,
    first: f64,
    /// The reference's worst reading at the start of a round, over its first.
    drift: f64,
    spent: f64,
    waited: f64,
    /// Previous stalled ratio after a full 60 s settle, for bounded thermal re-anchoring.
    prev_warm: Option<f64>,
    wait_cap_warned: bool,
    /// Timings read in place of timing: a shape not among them is left out.
    saved: Option<Saved>,
}

/// One settle step with a cumulative wait cap and bounded steady-state thermal re-anchoring
/// (re-anchors only after two full settles stabilize within 2% in `(WARM, 1.25]`; never past 1.25x).
pub(crate) fn settle_step(
    first: &mut f64,
    drift: &mut f64,
    waited: &mut f64,
    prev_warm: &mut Option<f64>,
    wait_cap_warned: &mut bool,
    wait_cap: f64,
    probe: impl Fn() -> f64,
    wait_fn: impl FnOnce(f64, f64) -> (f64, f64),
) {
    if *waited >= wait_cap {
        let now = probe() / *first;
        *drift = drift.max(now);
        if now > WARM && !*wait_cap_warned {
            *wait_cap_warned = true;
            eprintln!(
                "  warning: settle wait cap ({wait_cap:.0} s) reached with reference {:.1}% over its first; continuing without further waits",
                100.0 * (now - 1.0)
            );
        }
        return;
    }
    let most = 60.0_f64.min((wait_cap - *waited).max(0.0));
    let (w, now) = wait_fn(*first, most);
    *drift = drift.max(now);
    *waited += w;
    if now <= WARM {
        *prev_warm = None;
        return;
    }
    if most >= 59.0 && w >= 59.0 {
        if now > 1.25 {
            *prev_warm = None;
            eprintln!(
                "  warning: reference stayed {:.1}% over its first ({now:.2}x) after {w:.0} s (likely E-core scheduling or heavy throttling); not re-anchoring",
                100.0 * (now - 1.0)
            );
        } else if prev_warm.is_some_and(|p| (now / p - 1.0).abs() <= 0.02) {
            eprintln!(
                "  note: reference stabilized at {:.1}% over its first across two settles; re-anchoring baseline",
                100.0 * (now - 1.0)
            );
            *first *= now;
            *prev_warm = None;
        } else {
            *prev_warm = Some(now);
        }
    }
}

impl<'s, S: Stack> Clock<'s, S> {
    fn new(stack: &'s S) -> Self {
        Clock {
            stack,
            first: stack.reference(),
            drift: 1.0,
            spent: 0.0,
            waited: 0.0,
            prev_warm: None,
            wait_cap_warned: false,
            saved: None,
        }
    }

    // Waits, up to 60 s per chunk and bounded cumulatively by `wait_cap`, while reference reads warm.
    fn settle(&mut self, wait_cap: f64) {
        let stack = self.stack;
        settle_step(
            &mut self.first,
            &mut self.drift,
            &mut self.waited,
            &mut self.prev_warm,
            &mut self.wait_cap_warned,
            wait_cap,
            || stack.reference(),
            |first, most| rest(&|| stack.reference(), first, most),
        );
    }

    /// Times the candidates `which`, in chunks, while `budget` seconds of timing are not spent
    /// (every one of them with no budget). Returns those timed. With saved timings nothing is
    /// timed: a shape's are read, and the seconds they took are spent as a tune's would be.
    fn time(
        &mut self,
        level: Level,
        cands: &[Cand<S::Id>],
        which: &[usize],
        threads: usize,
        budget: Option<f64>,
    ) -> Vec<(usize, [Run; 2])> {
        let mut out = Vec::new();
        let wait_cap = budget.map_or(120.0, |b| 0.10 * b);
        for chunk in which.chunks(CHUNK) {
            if budget.is_some_and(|b| self.spent >= b) {
                break;
            }
            if let Some(saved) = &self.saved {
                for &c in chunk {
                    if let Some((runs, secs)) = saved.runs.get(&cands[c].name) {
                        self.spent += secs;
                        out.push((c, runs.clone()));
                    }
                }
                continue;
            }
            self.settle(wait_cap);
            let t = Instant::now();
            let shapes: Vec<(S::Id, Vec<bool>)> = chunk
                .iter()
                .map(|&c| (cands[c].id, cands[c].can.clone()))
                .collect();
            let pool = self.stack.time_here(level, &shapes, true);
            // On one thread, those the pool can change.
            let wide: Vec<usize> = (0..chunk.len())
                .filter(|&i| modes::<S>(threads) > 1 && cands[chunk[i]].pool)
                .collect();
            let narrow: Vec<(S::Id, Vec<bool>)> = wide.iter().map(|&i| shapes[i].clone()).collect();
            let stack = self.stack;
            let one = if narrow.is_empty() {
                Vec::new()
            } else {
                on_one_thread(|| stack.time_here(level, &narrow, false))
            };
            for (i, &c) in chunk.iter().enumerate() {
                let alone = wide.iter().position(|&w| w == i).map_or_else(
                    || pool[i].clone(),
                    |j| Run {
                        entry: pool[i].entry,
                        ..one[j].clone()
                    },
                );
                out.push((c, [pool[i].clone(), alone]));
            }
            self.spent += t.elapsed().as_secs_f64();
        }
        out
    }
}

/// Shapes as a network sees and is charged for them, a row a shape a thread count, `k` ways a row.
struct Rows {
    f: usize,
    k: usize,
    x: Vec<f32>,
    can: Vec<bool>,
    /// Each way's own ns.
    ns: Vec<f64>,
    pass: [Vec<f64>; 2],
    live: Vec<usize>,
    size: Vec<f64>,
    /// 0 on the pool, 1 on one thread.
    mode: Vec<usize>,
}

impl Rows {
    fn new(f: usize, k: usize) -> Rows {
        Rows {
            f,
            k,
            x: Vec::new(),
            can: Vec::new(),
            ns: Vec::new(),
            pass: [Vec::new(), Vec::new()],
            live: Vec::new(),
            size: Vec::new(),
            mode: Vec::new(),
        }
    }

    fn len(&self) -> usize {
        self.live.len()
    }

    fn push<S: Stack>(&mut self, c: &Cand<S::Id>, run: &Run, mode: usize, threads: usize) {
        let mut x = c.x.clone();
        S::adjust_inputs(c, &mut x, if mode == 0 { threads } else { 1 });
        self.x.extend(x);
        self.can.extend(&c.can);
        let own = |&t: &f64| {
            if t.is_finite() {
                S::own(t, run.entry)
            } else {
                f64::NAN
            }
        };
        self.ns.extend(run.ns.iter().map(own));
        for p in 0..2 {
            self.pass[p].extend(run.pass[p].iter().map(own));
        }
        self.live.push(run.live);
        self.size.push(c.size);
        self.mode.push(mode);
    }

    fn of<'a, S: Stack>(
        cands: &[Cand<S::Id>],
        shots: impl Iterator<Item = &'a Shot>,
        threads: usize,
    ) -> Rows {
        let mut r = Rows::new(S::inputs().len(), S::WAYS.len());
        for s in shots {
            for mode in 0..modes::<S>(threads) {
                r.push::<S>(&cands[s.cand], &s.runs[mode], mode, threads);
            }
        }
        r
    }

    fn samples(&self) -> Samples {
        let mut s = Samples::new(self.f, self.k);
        for (x, ns) in self.x.chunks(self.f).zip(self.ns.chunks(self.k)) {
            s.push_times(x, ns);
        }
        s
    }

    fn only(&self, keep: impl Fn(usize) -> bool) -> Rows {
        let (f, k, mut r) = (self.f, self.k, Rows::new(self.f, self.k));
        for i in (0..self.len()).filter(|&i| keep(i)) {
            r.x.extend_from_slice(&self.x[f * i..f * (i + 1)]);
            r.can.extend_from_slice(&self.can[k * i..k * (i + 1)]);
            r.ns.extend_from_slice(&self.ns[k * i..k * (i + 1)]);
            for p in 0..2 {
                r.pass[p].extend_from_slice(&self.pass[p][k * i..k * (i + 1)]);
            }
            r.live.push(self.live[i]);
            r.size.push(self.size[i]);
            r.mode.push(self.mode[i]);
        }
        r
    }

    // The fastest way by one pass, charged at the other: what the noise alone costs a pick.
    fn floor(&self) -> f64 {
        let k = self.k;
        let fastest = |t: &[f64]| {
            (0..k)
                .filter(|&i| t[i].is_finite())
                .min_by(|&a, &b| t[a].partial_cmp(&t[b]).unwrap())
                .unwrap_or(k - 1)
        };
        let picks: Vec<usize> = self.pass[0].chunks(k).map(fastest).collect();
        net::lost_by(&picks, &self.pass[1], k).0
    }

    // Each row's picks by logits `z` (the vote's or a network's), and what they lose.
    fn picks(&self, z: &[f32]) -> Vec<usize> {
        net::picks(z, &self.can, self.k)
    }

    fn lost(&self, picks: &[usize]) -> (f64, f64, f64) {
        net::lost_by(picks, &self.ns, self.k)
    }

    fn vote_lost(&self, members: &[Mlp]) -> (f64, f64, f64) {
        self.lost(&self.picks(&net::vote(members, &self.x, &self.can)))
    }

    fn mlp_lost(&self, m: &Mlp) -> (f64, f64, f64) {
        self.lost(&self.picks(&m.logits(&self.x)))
    }
}

fn draw_without_replacement(pool: &mut Vec<usize>, n: usize, rng: &mut Rng) -> Vec<usize> {
    (0..n.min(pool.len()))
        .map(|_| pool.swap_remove(rng.below(pool.len())))
        .collect()
}

// The thread counts a shape's rows are for: the pool's and one thread's, or one row where the
// pool is one thread or the stack reads no thread count.
fn modes<S: Stack>(threads: usize) -> usize {
    if S::THREADS.is_some() && threads > 1 {
        2
    } else {
        1
    }
}

// Every candidate of `which`'s rows of inputs, one a thread count.
fn inputs_of<S: Stack>(
    cands: &[Cand<S::Id>],
    which: &[usize],
    threads: usize,
) -> (Vec<f32>, Vec<bool>) {
    let (mut x, mut can) = (Vec::new(), Vec::new());
    for &c in which {
        for t in if modes::<S>(threads) > 1 {
            vec![threads, 1]
        } else {
            vec![1]
        } {
            let mut row = cands[c].x.clone();
            S::adjust_inputs(&cands[c], &mut row, t);
            x.extend(row);
            can.extend(&cands[c].can);
        }
    }
    (x, can)
}

// For each of `which`: whether the council splits on it at either thread count (its members'
// picks further apart than `S::NEAR`), and the least margin of its vote between its likeliest way
// and the likeliest past `S::NEAR` of it.
fn splits<S: Stack>(
    members: &[Mlp],
    cands: &[Cand<S::Id>],
    which: &[usize],
    threads: usize,
) -> Vec<(bool, f32)> {
    let (x, can) = inputs_of::<S>(cands, which, threads);
    let (per, k) = (modes::<S>(threads), S::WAYS.len());
    let (split, vote) = net::split_and_vote(members, &x, &can, S::NEAR);
    (0..which.len())
        .map(|i| {
            let rows = per * i..per * (i + 1);
            let margin = rows
                .clone()
                .map(|r| {
                    let v = |w: usize| vote[k * r + w];
                    let ways: Vec<usize> = (0..k).filter(|&w| can[k * r + w]).collect();
                    let Some(&top) = ways
                        .iter()
                        .max_by(|&&a, &&b| v(a).partial_cmp(&v(b)).unwrap())
                    else {
                        return f32::INFINITY;
                    };
                    ways.iter()
                        .filter(|&&w| w.abs_diff(top) > S::NEAR)
                        .map(|&w| v(top) - v(w))
                        .fold(f32::INFINITY, f32::min)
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
    let l = rows.lost(picks);
    println!(
        "    {label:<28} mean {:>5.2}%, worst {:>6.1}%, {:>5.2}% of the total time",
        100.0 * l.0,
        100.0 * l.1,
        100.0 * l.2
    );
}

// A set of shapes charged: the live picks, a member's, the vote's and the copy's.
fn show<S: Stack>(what: &str, rows: &Rows, members: &[Mlp], copy: &Mlp) {
    if rows.len() == 0 {
        return;
    }
    println!(
        "  {what} ({} rows; the noise alone costs a pick {:.2}%):",
        rows.len(),
        100.0 * rows.floor()
    );
    line(S::LIVE, &rows.live, rows);
    let each: Vec<f64> = members.iter().map(|m| rows.mlp_lost(m).0).collect();
    let mean = each.iter().sum::<f64>() / each.len() as f64;
    let sd = (each.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / each.len() as f64).sqrt();
    println!(
        "    {:<28} mean {:>5.2}% (the members differ {:.2}%)",
        "one member of the council",
        100.0 * mean,
        100.0 * sd
    );
    line(
        "the council's vote",
        &rows.picks(&net::vote(members, &rows.x, &rows.can)),
        rows,
    );
    line("the copy", &rows.picks(&copy.logits(&rows.x)), rows);
}

/// A tune's network: the copy's weights, flat as its knob holds them, and its evidence (marked
/// `REJECTED` where the copy misses `net::ACCEPT`).
pub struct Trained {
    pub weights: Vec<f32>,
    pub evidence: String,
}

/// A stack's pick network trained at `level`'s range and reported: a tune's last step, and its
/// `cargo tune ... --net`. With `analyze`, also what each group of inputs is worth (developer
/// analysis, as a fit's terms are). With `timings`, nothing is timed: the shapes' times are read
/// from a collection.
pub fn report<S: Stack>(
    stack: &S,
    level: Level,
    analyze: bool,
    timings: Option<&Path>,
) -> Result<Trained, String> {
    let began = Instant::now();
    let (f, k) = (S::inputs().len(), S::WAYS.len());
    let ((reach, top), (settled, budget)) = (S::reach(level), stop(level));
    let saved =
        match timings {
            Some(path) => Some(Saved::load(path, S::TAG, S::WAYS.len())?.ok_or_else(|| {
                format!("{}: no such file (`--collect` writes one)", path.display())
            })?),
            None => None,
        };
    let threads = saved
        .as_ref()
        .map_or(rayon::current_num_threads(), |s| s.threads);
    println!("{} ({}): {reach}, timed until the council splits on under {settled}% of the untimed (at most {budget:.0} s), a pool of {threads}", S::WHAT, level.name());
    let cands = stack.candidates(level, false);
    // With saved timings a shape that is not among them is never chosen: it could not be timed.
    let kept = |c: &Cand<S::Id>| saved.as_ref().is_none_or(|s| s.runs.contains_key(&c.name));
    let inside: Vec<usize> = (0..cands.len())
        .filter(|&c| cands[c].inside && kept(&cands[c]))
        .collect();
    println!(
        "  {} candidates over {} to {} limbs, {} of them within this level's range",
        cands.len(),
        S::SIZE.0,
        S::SPAN.1,
        cands.iter().filter(|c| c.inside).count()
    );
    // Shapes no round can choose, scattered over the level's range: timed first, so that every
    // round's council is charged on the same ones.
    let unseen = stack.candidates(level, true);
    let mut pick: Vec<usize> = (0..unseen.len())
        .filter(|&c| unseen[c].inside && kept(&unseen[c]))
        .collect();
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
    if inside.is_empty() {
        return Err(match timings {
            Some(path) => format!(
                "{}: no candidates in this level's range match the saved timings (empty or mismatched dataset)",
                path.display()
            ),
            None => format!("{}: no candidates in this level's range to train on", S::WHAT),
        });
    }
    let mut rng = Rng::new(1);
    let mut clock = Clock::new(stack);
    clock.saved = saved;
    let want = match level {
        Level::Quick => 160,
        Level::Normal => 320,
        Level::Thorough => 1280,
    };
    let chosen = draw_without_replacement(&mut pick, want, &mut rng);
    let fresh_shots: Vec<Shot> = clock
        .time(level, &unseen, &chosen, threads, None)
        .into_iter()
        .map(|(cand, runs)| Shot {
            cand,
            held: true,
            runs,
        })
        .collect();
    let fresh = Rows::of::<S>(&unseen, fresh_shots.iter(), threads);
    println!(
        "  {} unseen shapes timed in {:.0} s",
        fresh.len() / modes::<S>(threads),
        clock.spent
    );
    let unseen_secs = clock.spent;
    clock.spent = 0.0;
    let mut timed: HashSet<usize> = HashSet::new();
    let mut shots: Vec<Shot> = Vec::new();
    let mut trained = 0.0;
    // The first batch: at random among those in range.
    let mut next = draw_without_replacement(&mut inside.clone(), FIRST, &mut rng);
    let mut round = 0;
    let (members, held_split, stopped) = loop {
        round += 1;
        for (c, runs) in clock.time(level, &cands, &next, threads, Some(budget)) {
            timed.insert(c);
            // Every fourth timed shape is held out of training.
            shots.push(Shot {
                cand: c,
                held: shots.len() % 4 == 3,
                runs,
            });
        }
        let t = Instant::now();
        let train_samples =
            Rows::of::<S>(&cands, shots.iter().filter(|s| !s.held), threads).samples();
        if train_samples.is_empty() {
            return Err(match timings {
                Some(path) => format!(
                    "{}: no valid training samples loaded (0 rows after filtering)",
                    path.display()
                ),
                None => format!("{}: no valid training samples timed", S::WHAT),
            });
        }
        let members = net::council_hidden(&train_samples, 0, S::HIDDEN);
        trained += t.elapsed().as_secs_f64();
        let held: Vec<usize> = shots.iter().filter(|s| s.held).map(|s| s.cand).collect();
        let held_split = share(
            splits::<S>(&members, &cands, &held, threads)
                .into_iter()
                .map(|s| s.0),
        );
        let left: Vec<usize> = inside
            .iter()
            .cloned()
            .filter(|c| !timed.contains(c))
            .collect();
        let s = splits::<S>(&members, &cands, &left, threads);
        let rows = Rows::of::<S>(&cands, shots.iter().filter(|s| s.held), threads);
        let open = share(s.iter().map(|s| s.0));
        println!(
            "  round {round}: {} shapes timed in {:.0} s; the council splits on {open:.1}% of the {} untimed in range; its vote loses {:.2}% on the unseen and {:.2}% on the {} held out",
            shots.len(),
            clock.spent,
            left.len(),
            100.0 * fresh.vote_lost(&members).0,
            100.0 * rows.vote_lost(&members).0,
            held.len()
        );
        let stop = if left.is_empty() {
            Some("every candidate in range is timed".to_string())
        } else if open < settled {
            Some(format!(
                "the council splits on under {settled}% of the untimed"
            ))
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
        let len = chosen.len();
        next = draw_without_replacement(&mut chosen, len, &mut rng);
    };
    let fitted = Rows::of::<S>(&cands, shots.iter().filter(|s| !s.held), threads);
    let held = Rows::of::<S>(&cands, shots.iter().filter(|s| s.held), threads);
    // The copy: the vote over every candidate, in range or past it.
    let all: Vec<usize> = (0..cands.len()).collect();
    let (pool_x, pool_can) = inputs_of::<S>(&cands, &all, threads);
    let t = Instant::now();
    let copy = net::copy_hidden(&members, &pool_x, &pool_can, 100, S::HIDDEN);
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
        let names: Vec<&str> = members[0].flat.iter().map(|&i| S::inputs()[i]).collect();
        println!(
            "  inputs that did not vary over the timed shapes, their weights zero: {}",
            names.join(", ")
        );
    }
    println!("time lost by a pick, the decision's own time not counted:");
    show::<S>(
        "timed and held out (half of the timed were chosen where a council split)",
        &held,
        &members,
        &copy,
    );
    if modes::<S>(threads) > 1 {
        show::<S>(
            "  of them on the pool",
            &held.only(|i| held.mode[i] == 0),
            &members,
            &copy,
        );
        show::<S>(
            "  of them on one thread",
            &held.only(|i| held.mode[i] == 1),
            &members,
            &copy,
        );
    }
    show::<S>("unseen, scattered over the range", &fresh, &members, &copy);
    // The verdict is the copy's, on the unseen: the held-out are harder the sooner a tune stops.
    let verdict = if fresh.len() == 0 {
        "not judged: no unseen shapes".to_string()
    } else {
        let l = fresh.mlp_lost(&copy);
        let ok = l.0 <= S::ACCEPT_MEAN && l.2 <= net::ACCEPT;
        let bar = if (S::ACCEPT_MEAN - net::ACCEPT).abs() < 1e-12 {
            format!("{}%", 100.0 * net::ACCEPT)
        } else {
            format!(
                "{:.1}% mean / {}% time",
                100.0 * S::ACCEPT_MEAN,
                100.0 * net::ACCEPT
            )
        };
        format!(
            "{}: the copy loses {:.2}% on the unseen and {:.2}% of their time, against {bar}{}",
            if ok { "accepted" } else { REJECTED },
            100.0 * l.0,
            100.0 * l.2,
            if matches!(level, Level::Thorough) {
                ""
            } else {
                " (the thorough level is the standard)"
            }
        )
    };
    println!("  {verdict}");
    let evidence = format!(
        "{verdict}; one network trained to copy the vote of {} from fixed seeds, on {} {} timed over {} to {top} limbs with {} more held out ({stopped}), the unseen being {} others no round chose",
        net::COUNCIL,
        shots.iter().filter(|s| !s.held).count(),
        S::SHAPES,
        S::SIZE.0,
        shots.iter().filter(|s| s.held).count(),
        fresh_shots.len()
    );
    // Peel: the outer octave of the range withheld, against the council that saw it.
    let outer = |size: f64| size > top / 2.0;
    let far = held.only(|i| outer(held.size[i]));
    let near = fitted.only(|i| !outer(fitted.size[i]));
    if far.len() > 0 && near.len() > 0 {
        let t = Instant::now();
        let peeled = net::council_hidden(&near.samples(), 0, S::HIDDEN);
        trained += t.elapsed().as_secs_f64();
        println!(
            "  peel: on the {} held-out rows past {} limbs, a council that timed nothing there loses {:.2}%, this one {:.2}%",
            far.len(),
            top / 2.0,
            100.0 * far.vote_lost(&peeled).0,
            100.0 * far.vote_lost(&members).0
        );
    }
    // Reach: where the timings settle the pick, by the size's octave, over the thorough range.
    let s = splits::<S>(&members, &cands, &all, threads);
    println!(
        "  the council's splits by {} (held-out timed shapes split {held_split:.1}%):",
        S::SIZE.1
    );
    let from = S::SPAN.0 as usize;
    let mut lo = from;
    while (lo as f64) < S::SPAN.1 {
        // (lo, 2 lo], the first with lo itself.
        let of: Vec<usize> = all
            .iter()
            .cloned()
            .filter(|&c| {
                cands[c].size <= (2 * lo) as f64 && (cands[c].size > lo as f64 || lo == from)
            })
            .collect();
        println!(
            "    {:>4}-{:<4} limbs: {:>5.1}% of {:>4} candidates split, {:>4} timed{}",
            if lo == from { from } else { lo + 1 },
            2 * lo,
            share(of.iter().map(|&c| s[c].0)),
            of.len(),
            of.iter().filter(|c| timed.contains(c)).count(),
            if lo as f64 >= top {
                "   (past this level's range)"
            } else {
                ""
            }
        );
        lo *= 2;
    }
    let t = Instant::now();
    if analyze {
        groups::<S>(&fitted, &held, &fresh);
    }
    let analysed = t.elapsed().as_secs_f64();
    let flat = copy.weights(S::OUTPUTS);
    let weights: Vec<String> = flat.iter().map(|w| format!("{w:e}")).collect();
    let names = (
        format!("{}_pick_net.txt", S::DUMP),
        format!("{}_net_timed.tsv", S::DUMP),
    );
    dump(
        &names.0,
        &format!(
            "# {f}-{}-{}, {} weights: {}\n# {verdict}\n{}\n",
            S::HIDDEN,
            S::OUTPUTS,
            weights.len(),
            S::inputs().join(" "),
            weights.join("\n")
        ),
    );
    // Every timed row, for a script: a tune's own timings, which no saved file has. `held` is 0
    // for a row trained on, 1 for one held out, 2 for an unseen one.
    let mut tsv = vec![format!(
        "name\theld\tmode\t{}\t{}\tlive",
        S::inputs().join("\t"),
        S::WAYS.join("\t")
    )];
    for (list, of, unseen_set) in [(&shots, &cands, false), (&fresh_shots, &unseen, true)] {
        for s in list {
            let r = Rows::of::<S>(of, std::iter::once(s), threads);
            let held = if unseen_set { 2 } else { s.held as u8 };
            for i in 0..r.len() {
                let x: Vec<String> = r.x[f * i..f * (i + 1)]
                    .iter()
                    .map(|v| format!("{v}"))
                    .collect();
                let ns: Vec<String> = r.ns[k * i..k * (i + 1)]
                    .iter()
                    .map(|v| format!("{v}"))
                    .collect();
                tsv.push(format!(
                    "{}\t{held}\t{}\t{}\t{}\t{}",
                    of[s.cand].name,
                    r.mode[i],
                    x.join("\t"),
                    ns.join("\t"),
                    r.live[i]
                ));
            }
        }
    }
    dump(&names.1, &(tsv.join("\n") + "\n"));
    println!(
        "wrote target/tuning/{} (the copy's weights) and {} (every timed row)",
        names.0, names.1
    );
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
    Ok(Trained {
        weights: flat,
        evidence,
    })
}

/// `cargo tune ... --net --collect FILE`: every unseen shape and every candidate in the level's
/// range timed into FILE, a shape a line, for a replay to read in place of timing. A shape
/// already there is left alone, so a collection stopped is one resumed; they are taken in a
/// random order, so one stopped early is a sample of the range. A shape whose passes disagree
/// is timed again (`AGREE`, `TRIES`).
pub fn collect<S: Stack>(stack: &S, level: Level, path: &Path) -> Result<(), String> {
    use std::io::Write;
    let (reach, _) = S::reach(level);
    let threads = rayon::current_num_threads();
    let mut have = Saved::load(path, S::TAG, S::WAYS.len())?;
    if let Some(h) = have.as_ref().filter(|h| h.threads != threads) {
        return Err(format!(
            "{}: its timings are a pool of {}'s, and this is one of {threads}",
            path.display(),
            h.threads
        ));
    }
    if have.is_some() && sanitize_partial_last_line(path)? > 0 {
        // Reload after truncating an unterminated trailing line so `have` matches disk exactly.
        have = Saved::load(path, S::TAG, S::WAYS.len())?;
    }
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if have.is_none() {
        writeln!(file, "# {} timings, a pool of {threads}", S::TAG).map_err(|e| e.to_string())?;
    }
    let mut have: HashSet<String> =
        have.map_or_else(HashSet::new, |h| h.runs.into_keys().collect());
    println!(
        "collecting {}'s timings ({}): {reach}, a pool of {threads}; {} shapes in {} already",
        S::WHAT,
        level.name(),
        have.len(),
        path.display()
    );
    let (mut clock, mut rng) = (Clock::new(stack), Rng::new(2));
    let (mut again, mut noisy) = (0usize, 0usize);
    for (what, list) in [
        ("unseen shapes", stack.candidates(level, true)),
        ("candidates", stack.candidates(level, false)),
    ] {
        let mut todo: Vec<usize> = (0..list.len())
            .filter(|&c| list[c].inside && !have.contains(&list[c].name))
            .collect();
        let total = todo.len();
        let mut queue: std::collections::VecDeque<usize> =
            draw_without_replacement(&mut todo, total, &mut rng).into();
        let mut tries: HashMap<usize, u32> = HashMap::new();
        let (mut done, mut said) = (0usize, Instant::now());
        while !queue.is_empty() {
            let batch: Vec<usize> = (0..queue.len().min(2 * CHUNK))
                .filter_map(|_| queue.pop_front())
                .collect();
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
                lines.push_str(&format!(
                    "{}\t{secs}\t{}\t{}\n",
                    list[c].name,
                    runs[0].fields(),
                    runs[1].fields()
                ));
                have.insert(list[c].name.clone());
                done += 1;
            }
            file.write_all(lines.as_bytes())
                .and_then(|_| file.flush())
                .map_err(|e| e.to_string())?;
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
fn groups<S: Stack>(fitted: &Rows, held: &Rows, fresh: &Rows) {
    let (f, inputs) = (fitted.f, S::inputs());
    let without = |x: &[f32], out: &[usize]| -> Vec<f32> {
        let mut x = x.to_vec();
        for row in x.chunks_mut(f) {
            for &i in out {
                row[i] = 0.0;
            }
        }
        x
    };
    let lost = |out: &[usize], seed: u64| -> (f64, f64) {
        let mut s = fitted.samples();
        s.x = without(&s.x, out);
        let m = net::council_hidden(&s, seed, S::HIDDEN);
        let of = |r: &Rows| {
            r.lost(&r.picks(&net::vote(&m, &without(&r.x, out), &r.can)))
                .0
        };
        (of(fresh), of(held))
    };
    let row = |what: &str, l: (f64, f64), note: &str| {
        println!(
            "    {what:<34} {:>5.2}%  {:>5.2}%{note}",
            100.0 * l.0,
            100.0 * l.1
        )
    };
    println!("  what the inputs are worth: a council's vote, its time lost on the {} unseen rows and on the {} held out", fresh.len(), held.len());
    let full: Vec<(f64, f64)> = FULL.iter().map(|&seed| lost(&[], seed)).collect();
    for (seed, &l) in FULL.iter().zip(&full) {
        row(&format!("every input, seeds from {seed}"), l, "");
    }
    // The line: the most a council with every input loses, on each set.
    let line = full
        .iter()
        .fold((0.0, 0.0), |m: (f64, f64), l| (m.0.max(l.0), m.1.max(l.1)));
    let within = |l: (f64, f64)| l.0 <= line.0 && l.1 <= line.1;
    const MARK: &str = "no worse than every input";
    let (mut at, mut pass, mut passed) = (0, Vec::new(), Vec::new());
    for &(name, n) in S::groups() {
        let cols: Vec<usize> = (at..at + n).collect();
        at += n;
        let l = lost(&cols, FULL[0]);
        if within(l) {
            pass.extend(&cols);
            passed.push(name);
        }
        row(
            &format!("without {name}"),
            l,
            &format!(
                "   ({}){}",
                inputs[cols[0]..at].join(", "),
                if within(l) {
                    format!(": {MARK}")
                } else {
                    String::new()
                }
            ),
        );
    }
    if passed.len() > 1 {
        let l = lost(&pass, FULL[0]);
        row(
            "without all of those together",
            l,
            &format!(
                "   ({}){}",
                passed.join(", "),
                if within(l) {
                    format!(": {MARK}")
                } else {
                    String::new()
                }
            ),
        );
    }
    println!("    one input left out, of the groups of several:");
    let mut at = 0;
    for &(_, n) in S::groups() {
        for i in (at..at + n).filter(|_| n > 1) {
            let l = lost(&[i], FULL[0]);
            row(
                &format!("without {}", inputs[i]),
                l,
                &if within(l) {
                    format!("   {MARK}")
                } else {
                    String::new()
                },
            );
        }
        at += n;
    }
}
