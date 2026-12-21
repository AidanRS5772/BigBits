//! Section `mul`: `mul.kara` (schoolbook vs Karatsuba table), Karatsuba square leaf, Toom-3
//! leaves, high-product cutoffs, and the pre-NN floors (`mid_floor`, `mid_static_floor`,
//! `bnm1_floor`). Past these floors and `mul.kara`, dispatch is by neural networks (`mul_pick`,
//! `mul_static_pick`, `mid_pick`, `mid_static_pick`, `bnm1_pick`).

use crate::tuning::tuner::measure::{pad, time_min, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{
    binary_probe, cutoff_sweep, floor_sweep_whole, geo_to, keep, pairs, sweep_cutoff, unary_probe,
};
use crate::tuning::tuner::tables::{self, Plan, Row, Spec};
use crate::tuning::Value;
use crate::utils::mul::{
    bnm1_size, dyn_sqr_dispatch_at, fft_mid_mul_dyn, fft_mid_mul_static, fft_sqr_mod_bnm1_dyn,
    hi_mul_buf, hi_mul_buf_by_rows, hi_mul_buf_cols, hi_mul_guarded_dyn, hi_mul_guarded_static,
    hi_sqr_buf, hi_sqr_buf_by_rows, hi_sqr_buf_cols, hi_sqr_guarded_dyn, hi_sqr_guarded_static,
    karatsuba_entry_dyn, karatsuba_split, karatsuba_sqr_core, karatsuba_sqr_entry_dyn, mid_mul_buf,
    mul_buf, sqr_buf, sqr_dyn, toom_3_entry_dyn_at, toom_3_sqr_entry_dyn, toom_3_sqr_entry_dyn_at,
    MulPickKnobs, TOOM_3_MIN_LEAF,
};
use crate::utils::utils::fold_mod_bnm1;
use std::cell::RefCell;
use std::hint::black_box;
use std::ops::Range;
use std::rc::Rc;

/// Pre-filled xorshift limb buffer shared across sweep candidates, sliced at pass-dependent
/// offsets (`13 * pass + 1`) to preserve per-pass alignment shifts without per-size allocations.
#[derive(Clone)]
struct OperandPool(Rc<Vec<u64>>);

impl OperandPool {
    fn new(max_len: usize, seed: u64, max_passes: usize) -> Self {
        let pad_extra = 13 * (max_passes + 3) + 1;
        let mut x = seed | 1;
        let mut v = Vec::with_capacity(max_len + pad_extra);
        for _ in 0..max_len + pad_extra {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push(x);
        }
        OperandPool(Rc::new(v))
    }

    #[inline]
    fn range(len: usize, pass: usize) -> Range<usize> {
        let off = 13 * pass + 1;
        off..off + len
    }
}

/// Reusable mutable output/workspace buffer shared across sequential sweep probes.
#[derive(Clone)]
struct ScratchPool(Rc<RefCell<Vec<u64>>>);

impl ScratchPool {
    fn new(max_len: usize, seed: u64, max_passes: usize) -> Self {
        let pad_extra = 13 * (max_passes + 3) + 1;
        let mut x = seed | 1;
        let mut v = Vec::with_capacity(max_len + pad_extra);
        for _ in 0..max_len + pad_extra {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            v.push(x);
        }
        ScratchPool(Rc::new(RefCell::new(v)))
    }

    #[inline]
    fn range(len: usize, pass: usize) -> Range<usize> {
        let off = 13 * pass + 1;
        off..off + len
    }
}

fn pooled_binary_probe<R: 'static>(
    name: impl Into<String>,
    f: fn(&[u64], &[u64], &mut [u64]) -> R,
    a: &OperandPool,
    ar: Range<usize>,
    b: &OperandPool,
    br: Range<usize>,
    o: &ScratchPool,
    or: Range<usize>,
) -> Probe<'static> {
    let (a, b, o) = (a.0.clone(), b.0.clone(), o.0.clone());
    Probe::new(name, move || {
        let mut out = o.borrow_mut();
        black_box(f(
            black_box(&a[ar.clone()]),
            black_box(&b[br.clone()]),
            black_box(&mut out[or.clone()]),
        ));
    })
}

fn pooled_unary_probe<R: 'static>(
    name: impl Into<String>,
    f: fn(&[u64], &mut [u64]) -> R,
    a: &OperandPool,
    ar: Range<usize>,
    o: &ScratchPool,
    or: Range<usize>,
) -> Probe<'static> {
    let (a, o) = (a.0.clone(), o.0.clone());
    Probe::new(name, move || {
        let mut out = o.borrow_mut();
        black_box(f(
            black_box(&a[ar.clone()]),
            black_box(&mut out[or.clone()]),
        ));
    })
}

type Mul = fn(&[u64], &[u64], &mut [u64]) -> u64;
type Sqr = fn(&[u64], &mut [u64]) -> u64;

const KARA_FROM: usize = 8;
const KARA_RUN: usize = 6;
const KARA_ROWS: usize = 512;

struct KaraSpec {
    s: usize,
    step: u8,
    cells: Vec<tables::Cell>,
    rows: Vec<Row>,
    run: usize,
    eps: f64,
}

impl KaraSpec {
    fn grid(s: usize) -> Vec<u32> {
        let (s, top) = (s as u32, 4 * s as u32);
        let mut g: Vec<u32> = if top - s < 40 {
            (s..=top).collect()
        } else {
            tables::octave_steps(s, top, 16.0)
        };
        g.extend([2 * s - 2, 2 * s - 1, top]);
        g.sort_unstable();
        g.dedup();
        g
    }

    fn table(&self, forced: Option<u32>) -> Vec<u32> {
        let mut t: Vec<u32> = (1..KARA_FROM as u32).flat_map(|s| [s, s, 0]).collect();
        t.extend(tables::assemble(&self.rows, |_, _| false));
        let mut points = tables::row(&self.cells, None, self.eps, tables::share());
        if let Some(l) = forced.filter(|_| points.last().is_none_or(|p| p.1 != 1)) {
            points.push((l, 1));
        }
        for (l, pick) in points {
            t.extend([self.s as u32, l, pick]);
        }
        t
    }
}

impl Spec for KaraSpec {
    fn equations(&self) -> Option<u32> {
        None
    }

    fn group(&mut self) -> Option<Vec<(u32, Vec<u32>)>> {
        if self.run >= KARA_RUN || self.s > KARA_ROWS {
            return None;
        }
        let s = self.s as u32;
        let sizes: Vec<u32> = Self::grid(self.s)
            .into_iter()
            .filter(|&l| match self.step {
                0 => l == s,
                1 => l > s && l <= 2 * s - 2,
                _ => l >= 2 * s - 1,
            })
            .collect();
        crate::tuning::set("mul.kara", Value::Table(self.table(sizes.first().copied())))
            .expect("a valid table");
        Some(vec![(s, sizes)])
    }

    fn probes(
        &self,
        key: u32,
        size: u32,
        pass: usize,
        probes: &mut Vec<Probe<'static>>,
    ) -> Vec<Plan> {
        for f in [mul_buf as Mul, karatsuba_entry_dyn] {
            probes.push(product(f)((size as usize, key as usize), pass));
        }
        vec![Plan {
            picks: vec![0, 1],
            ..Plan::default()
        }]
    }

    fn settled(&mut self, rows: Vec<Row>) {
        self.cells.extend(rows.into_iter().flat_map(|r| r.cells));
        if self.step == 2 {
            let (s, cells) = (self.s as u32, std::mem::take(&mut self.cells));
            let points = tables::row(&cells, None, self.eps, tables::share());
            self.run = if points == [(s, 1)] { self.run + 1 } else { 0 };
            self.rows.push(Row {
                key: s,
                sizes: Self::grid(self.s),
                points,
                cells,
            });
            self.s += 1;
        }
        self.step = (self.step + 1) % 3;
    }
}

/// The `mul.kara` table and its evidence: at each index (s, l), `mul_buf` against
/// `karatsuba_entry_dyn`.
pub fn kara_table(level: Level) -> (Vec<u32>, String) {
    let saved = crate::tuning::snapshot();
    let mut spec = KaraSpec {
        s: KARA_FROM,
        step: 0,
        cells: Vec::new(),
        rows: Vec::new(),
        run: 0,
        eps: level.eps(),
    };
    let tally = tables::measure(level, &mut spec, level.eps());
    crate::tuning::restore(&saved);
    let keep = spec.rows.len() - spec.run.saturating_sub(1).min(spec.rows.len());
    spec.rows.truncate(keep);
    let t = spec.table(None);
    let first = |m: u32| {
        spec.rows
            .iter()
            .find(|r| tables::pick_at(&r.points, m * r.key) == Some(1))
            .map_or(0, |r| r.key)
    };
    let ev = format!(
        "measured (table): Karatsuba from {} for squares and {} at l = 4s; every row from s = {} is Karatsuba throughout; {} change points; {}",
        first(1),
        first(4),
        spec.rows.last().map_or(0, |r| r.key),
        t.len() / 3,
        tally.text()
    );
    (t, ev)
}

const SQR_SMALL_FROM: u32 = 6;
const SQR_SMALL_MAX: u32 = 512;
const SQR_MODEL: u32 = 3;
static SQR_MODEL_TABLE: [u32; 4] = [1, 0, SQR_SMALL_FROM, SQR_MODEL];

struct SqrSmallSpec {
    lo: u32,
    cells: Vec<tables::Cell>,
    done: bool,
    eps: f64,
}

impl SqrSmallSpec {
    fn table(&self, finish: bool) -> Vec<u32> {
        let mut out = vec![1u32, 0];
        let points = tables::row_from(
            &self.cells,
            Some(SQR_MODEL),
            self.eps,
            tables::share(),
            SQR_SMALL_FROM,
        );
        for (sz, pick) in points {
            if out[out.len() - 1] != pick {
                out.extend([sz, pick]);
            }
        }
        if finish && out[out.len() - 1] != SQR_MODEL {
            let next = self.cells.last().map_or(SQR_SMALL_FROM, |c| c.size + 1);
            out.extend([next.max(SQR_SMALL_FROM), SQR_MODEL]);
        }
        out
    }
}

impl Spec for SqrSmallSpec {
    fn equations(&self) -> Option<u32> {
        Some(SQR_MODEL)
    }

    fn min_end(&self) -> u32 {
        SQR_SMALL_FROM
    }

    fn group(&mut self) -> Option<Vec<(u32, Vec<u32>)>> {
        if self.done || self.lo > SQR_SMALL_MAX {
            return None;
        }
        // Every recursive sub-square of n <= hi has size <= ceil(hi/2) + 1 <= lo - 1, so every
        // sub-square of Karatsuba and Toom-3 reads an already-settled entry of `mul.sqr_small`.
        let hi = (2 * (self.lo - 2)).min(SQR_SMALL_MAX);
        let sizes: Vec<u32> = if hi <= 194 {
            (self.lo..=hi).collect()
        } else {
            let mut s: Vec<u32> = (self.lo..=hi)
                .filter(|&n| n <= 194 || (n - 194) % 4 == 0)
                .collect();
            if s.last().copied() != Some(hi) {
                s.push(hi);
            }
            s
        };
        crate::tuning::set("mul.sqr_small", Value::Table(self.table(false)))
            .expect("a valid sqr_small table");
        self.lo = hi + 1;
        Some(vec![(0, sizes)])
    }

    fn probes(
        &self,
        _key: u32,
        size: u32,
        pass: usize,
        probes: &mut Vec<Probe<'static>>,
    ) -> Vec<Plan> {
        let n = size as usize;
        for f in [
            sqr_buf as Sqr,
            karatsuba_sqr_entry_dyn,
            toom_3_sqr_entry_dyn,
        ] {
            probes.push(unary_probe(
                "sqr",
                f,
                pad(n, n as u64 * 61, pass),
                pad(2 * n - 1, 23, pass),
            ));
        }
        let kn = MulPickKnobs {
            sqr_small: &SQR_MODEL_TABLE,
            ..MulPickKnobs::read()
        };
        probes.push(Probe::new("decide", move || {
            black_box(dyn_sqr_dispatch_at(black_box(n), &kn));
        }));
        let least = if size > 194 {
            ((size - 3) as f64 / size as f64).powi(2)
        } else {
            1.0
        };
        vec![Plan {
            picks: vec![0, 1, 2],
            decide: true,
            least,
            ..Plan::default()
        }]
    }

    fn settled(&mut self, rows: Vec<Row>) {
        let share = tables::share();
        for r in rows {
            if r.cells
                .last()
                .is_some_and(|c| c.past(share) && c.size >= SQR_SMALL_FROM)
            {
                self.done = true;
            }
            self.cells.extend(r.cells);
        }
    }
}

/// The `mul.sqr_small` table and its evidence: bottom-up over `n`, measuring `sqr_buf`,
/// `karatsuba_sqr_entry_dyn`, and `toom_3_sqr_entry_dyn` against `mul_pick.net`'s decision until
/// the decision is within `tables::share()` of the call.
pub fn sqr_small_table(level: Level) -> (Vec<u32>, String) {
    let saved = crate::tuning::snapshot();
    let mut spec = SqrSmallSpec {
        lo: SQR_SMALL_FROM,
        cells: Vec::new(),
        done: false,
        eps: level.eps(),
    };
    let tally = tables::measure(level, &mut spec, level.eps());
    crate::tuning::restore(&saved);
    let t = spec.table(true);
    let first = |alg: u32| {
        t.chunks_exact(2)
            .find(|c| c[1] == alg)
            .map_or("never".to_string(), |c| c[0].to_string())
    };
    let ev = format!(
        "measured (table): kara from {}, toom3 from {}, model from {}; {} change points; {}",
        first(1),
        first(2),
        first(SQR_MODEL),
        t.len() / 2,
        tally.text()
    );
    (t, ev)
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    let max_passes = level.passes().max(2);
    // mul.karatsuba_sqr, a sweep: sqr_buf against one level over sqr_buf leaves, 40 to 140 limbs.
    let sizes: Vec<usize> = (40..=140).collect();
    let max_n = *sizes.last().unwrap();
    let max_cross = karatsuba_split(max_n, max_n).1;
    let a_pool = OperandPool::new(320, 47, max_passes);
    let o_pool = ScratchPool::new(2 * 320 - 1, 25, max_passes);
    let cross_pool = ScratchPool::new(max_cross, 29, max_passes);
    let scratch_pool = ScratchPool::new(8, 31, max_passes);

    let saved = crate::tuning::snapshot();
    crate::tuning::set("mul.karatsuba_sqr", Value::Int(usize::MAX as u64)).unwrap();
    crate::tuning::set("mul.sqr_small", Value::Table(vec![1, 0])).unwrap();
    let t = time_min(level, |pass| {
        let mut probes = Vec::with_capacity(2 * sizes.len());
        for &n in &sizes {
            let (h, cross_len) = karatsuba_split(n, n);
            let ar = OperandPool::range(n, pass);
            let or = ScratchPool::range(2 * n - 1, pass + 1);
            let cr = ScratchPool::range(cross_len, pass + 2);
            let sr = ScratchPool::range(8, pass);
            probes.push(pooled_unary_probe(
                "sqr_buf",
                sqr_buf,
                &a_pool,
                ar.clone(),
                &o_pool,
                or.clone(),
            ));
            let (a2, o2, cross, scratch) = (
                a_pool.0.clone(),
                o_pool.0.clone(),
                cross_pool.0.clone(),
                scratch_pool.0.clone(),
            );
            probes.push(Probe::new("level", move || {
                let mut o2 = o2.borrow_mut();
                let mut cross = cross.borrow_mut();
                let mut scratch = scratch.borrow_mut();
                black_box(karatsuba_sqr_core(
                    black_box(&a2[ar.clone()]),
                    h,
                    &mut o2[or.clone()],
                    &mut cross[cr.clone()],
                    &mut scratch[sr.clone()],
                ));
            }));
        }
        probes
    });
    crate::tuning::restore(&saved);
    keep(
        "mul",
        &mut out,
        sweep_cutoff("mul.karatsuba_sqr", &sizes, &pairs(&t), 0, level.eps()).0,
    );

    // mul.toom3_sqr_leaf: Karatsuba against one Toom-3 square level over Karatsuba leaves, tuned
    // before `mul.sqr_small` so both `karatsuba_sqr` and `toom3_sqr_leaf` are live for the table.
    let toom_sizes = geo_to(12.0, 8.0, 320);
    crate::tuning::set("mul.sqr_small", Value::Table(SQR_MODEL_TABLE.to_vec())).unwrap();
    let toom_sqr = cutoff_sweep(
        level,
        "mul.toom3_sqr_leaf",
        &toom_sizes,
        Some(320),
        1,
        &|n, pass| {
            let leaf = (n.div_ceil(3) + 2).max(TOOM_3_MIN_LEAF).min(n);
            let ar = OperandPool::range(n, pass);
            let or = ScratchPool::range(2 * n - 1, pass + 1);
            let (a2, o2) = (a_pool.0.clone(), o_pool.0.clone());
            [
                pooled_unary_probe(
                    "kara_sqr",
                    karatsuba_sqr_entry_dyn,
                    &a_pool,
                    ar.clone(),
                    &o_pool,
                    or.clone(),
                ),
                Probe::new("toom3_sqr_level", move || {
                    let mut o2 = o2.borrow_mut();
                    black_box(toom_3_sqr_entry_dyn_at(
                        black_box(&a2[ar.clone()]),
                        &mut o2[or.clone()],
                        leaf,
                    ));
                }),
            ]
        },
    );
    crate::tuning::restore(&saved);
    out.push(toom_sqr);
    out
}

fn product(f: Mul) -> impl Fn((usize, usize), usize) -> Probe<'static> {
    move |(l, s), pass| {
        binary_probe(
            "product",
            f,
            pad(l, l as u64 * 53, pass),
            pad(s, s as u64 * 59, pass),
            pad(l + s - 1, 19, pass),
        )
    }
}

/// Second phase, once `mul.kara`, `mul.sqr_small`, `mul.karatsuba_sqr`, and `mul.toom3_sqr_leaf`
/// are in force: Toom-3 product leaf, high-product row cutoffs, and middle-product pre-NN floors.
pub fn tune_late(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    const N: usize = 4096;
    let grid = |lo: f64, hi: usize| geo_to(lo, 8.0, hi);
    let max_passes = level.passes().max(2);
    // Shared operand/workspace pools sized for all `tune_late` sweeps (max a = 2*400-1, b = 400,
    // o = 2*320-1), reused across every size and pass without per-candidate allocations.
    let a_pool = OperandPool::new(2 * 400 - 1, 53, max_passes);
    let b_pool = OperandPool::new(400, 59, max_passes);
    let o_pool = ScratchPool::new(2 * 320 - 1, 19, max_passes);

    // Toom-3 product leaf: Karatsuba against one Toom-3 level over Karatsuba leaves
    // (leaf = ceil(n/3) + 2 forces exactly one Toom-3 level at size n).
    let toom_sizes = grid(12.0, 320);
    out.push(cutoff_sweep(
        level,
        "mul.toom3_leaf",
        &toom_sizes,
        Some(320),
        1,
        &|n, pass| {
            let leaf = (n.div_ceil(3) + 2).max(TOOM_3_MIN_LEAF).min(n);
            let ar = OperandPool::range(n, pass);
            let br = OperandPool::range(n, pass + 1);
            let or = ScratchPool::range(2 * n - 1, pass + 2);
            let (a2, b2, o2) = (a_pool.0.clone(), b_pool.0.clone(), o_pool.0.clone());
            [
                pooled_binary_probe(
                    "product",
                    karatsuba_entry_dyn,
                    &a_pool,
                    ar.clone(),
                    &b_pool,
                    br.clone(),
                    &o_pool,
                    or.clone(),
                ),
                Probe::new("toom3_level", move || {
                    let mut o2 = o2.borrow_mut();
                    black_box(toom_3_entry_dyn_at(
                        black_box(&a2[ar.clone()]),
                        black_box(&b2[br.clone()]),
                        &mut o2[or.clone()],
                        leaf,
                    ));
                }),
            ]
        },
    ));

    // High-product row vs col cutoffs.
    let every: Vec<usize> = (6..=200).collect();
    out.push(cutoff_sweep(
        level,
        "mul.hi_mul_row",
        &every,
        None,
        0,
        &|w, p| {
            let ar = OperandPool::range(w, p);
            let br = OperandPool::range(w, p + 1);
            let or = ScratchPool::range(w, p + 2);
            [
                pooled_binary_probe(
                    "hi_mul",
                    hi_mul_buf_cols,
                    &a_pool,
                    ar.clone(),
                    &b_pool,
                    br.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_binary_probe(
                    "hi_mul",
                    hi_mul_buf_by_rows,
                    &a_pool,
                    ar,
                    &b_pool,
                    br,
                    &o_pool,
                    or,
                ),
            ]
        },
    ));
    out.push(cutoff_sweep(
        level,
        "mul.hi_sqr_row",
        &every,
        None,
        0,
        &|w, p| {
            let ar = OperandPool::range(w, p);
            let or = ScratchPool::range(w, p + 1);
            [
                pooled_unary_probe(
                    "hi_sqr",
                    hi_sqr_buf_cols,
                    &a_pool,
                    ar.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_unary_probe("hi_sqr", hi_sqr_buf_by_rows, &a_pool, ar, &o_pool, or),
            ]
        },
    ));

    // Pre-NN floors for middle products (independent of mul_pick / mul_static_pick).
    out.push(floor_sweep_whole(
        level,
        "mul.mid_floor",
        &grid(24.0, 400),
        &|n, p| {
            let ar = OperandPool::range(2 * n - 1, p);
            let br = OperandPool::range(n, p + 1);
            let or = ScratchPool::range(n, p + 2);
            [
                pooled_binary_probe(
                    "mid",
                    mid_mul_buf,
                    &a_pool,
                    ar.clone(),
                    &b_pool,
                    br.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_binary_probe(
                    "mid",
                    fft_mid_mul_dyn,
                    &a_pool,
                    ar,
                    &b_pool,
                    br,
                    &o_pool,
                    or,
                ),
            ]
        },
    ));
    out.push(floor_sweep_whole(
        level,
        "mul.mid_static_floor",
        &grid(24.0, 400),
        &|n, p| {
            let ar = OperandPool::range(2 * n - 1, p);
            let br = OperandPool::range(n, p + 1);
            let or = ScratchPool::range(n, p + 2);
            [
                pooled_binary_probe(
                    "mid",
                    mid_mul_buf,
                    &a_pool,
                    ar.clone(),
                    &b_pool,
                    br.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_binary_probe(
                    "mid",
                    fft_mid_mul_static::<N>,
                    &a_pool,
                    ar,
                    &b_pool,
                    br,
                    &o_pool,
                    or,
                ),
            ]
        },
    ));

    out
}

/// Section `mul_floors`: high-product guarded cutoffs and cyclic-square pre-NN floor, tuned after
/// `mul_pick` and `mul_static_pick` so guarded-product and full-square probes use tuned dispatch.
pub fn tune_floors(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    const N: usize = 4096;
    let grid = |lo: f64, hi: usize| geo_to(lo, 8.0, hi);
    let (g, gs) = (grid(96.0, 1500), grid(96.0, 1300));
    let mut ms: Vec<usize> = (32..=900).map(bnm1_size).collect();
    ms.dedup();
    let max_m = ms.iter().copied().max().unwrap_or(900);
    let max_passes = level.passes().max(2);
    let a_pool = OperandPool::new((2 * 1500).max(max_m), 3, max_passes);
    let b_pool = OperandPool::new(1500, 5, max_passes);
    let o_pool = ScratchPool::new(1500.max(max_m), 7, max_passes);
    let sq_pool = ScratchPool::new(2 * max_m, 41, max_passes);

    out.push(cutoff_sweep(
        level,
        "mul_floors.dyn_partial_mul",
        &g,
        Some(1500),
        0,
        &|w, p| {
            let ar = OperandPool::range(2 * w, p);
            let br = OperandPool::range(w, p + 1);
            let or = ScratchPool::range(w, p + 2);
            [
                pooled_binary_probe(
                    "hi_mul",
                    hi_mul_buf,
                    &a_pool,
                    ar.clone(),
                    &b_pool,
                    br.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_binary_probe(
                    "hi_mul",
                    hi_mul_guarded_dyn,
                    &a_pool,
                    ar,
                    &b_pool,
                    br,
                    &o_pool,
                    or,
                ),
            ]
        },
    ));
    out.push(cutoff_sweep(
        level,
        "mul_floors.static_partial_mul",
        &gs,
        Some(1300),
        0,
        &|w, p| {
            let ar = OperandPool::range(2 * w, p);
            let br = OperandPool::range(w, p + 1);
            let or = ScratchPool::range(w, p + 2);
            [
                pooled_binary_probe(
                    "hi_mul",
                    hi_mul_buf,
                    &a_pool,
                    ar.clone(),
                    &b_pool,
                    br.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_binary_probe(
                    "hi_mul",
                    hi_mul_guarded_static::<N>,
                    &a_pool,
                    ar,
                    &b_pool,
                    br,
                    &o_pool,
                    or,
                ),
            ]
        },
    ));
    out.push(cutoff_sweep(
        level,
        "mul_floors.dyn_partial_sqr",
        &g,
        Some(1500),
        0,
        &|w, p| {
            let ar = OperandPool::range(w, p);
            let or = ScratchPool::range(w, p + 1);
            [
                pooled_unary_probe(
                    "hi_sqr",
                    hi_sqr_buf,
                    &a_pool,
                    ar.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_unary_probe("hi_sqr", hi_sqr_guarded_dyn, &a_pool, ar, &o_pool, or),
            ]
        },
    ));
    out.push(cutoff_sweep(
        level,
        "mul_floors.static_partial_sqr",
        &gs,
        Some(1300),
        0,
        &|w, p| {
            let ar = OperandPool::range(w, p);
            let or = ScratchPool::range(w, p + 1);
            [
                pooled_unary_probe(
                    "hi_sqr",
                    hi_sqr_buf,
                    &a_pool,
                    ar.clone(),
                    &o_pool,
                    or.clone(),
                ),
                pooled_unary_probe(
                    "hi_sqr",
                    hi_sqr_guarded_static::<N>,
                    &a_pool,
                    ar,
                    &o_pool,
                    or,
                ),
            ]
        },
    ));
    out.push(floor_sweep_whole(
        level,
        "mul_floors.bnm1_floor",
        &ms,
        &|m, p| {
            let ar = OperandPool::range(m, p);
            let or = ScratchPool::range(m, p + 1);
            let sqr = ScratchPool::range(2 * m, p + 2);
            let (a1, o1, sq1) = (a_pool.0.clone(), o_pool.0.clone(), sq_pool.0.clone());
            let (a2, o2) = (a_pool.0.clone(), o_pool.0.clone());
            let (ar2, or2) = (ar.clone(), or.clone());
            [
                Probe::new("fold", move || {
                    let mut sq = sq1.borrow_mut();
                    let mut o = o1.borrow_mut();
                    sqr_dyn(black_box(&a1[ar.clone()]), &mut sq[sqr.clone()]);
                    fold_mod_bnm1(&sq[sqr.clone()], &mut o[or.clone()]);
                    black_box(&o[or.clone()]);
                }),
                Probe::new("cyclic", move || {
                    let mut o = o2.borrow_mut();
                    fft_sqr_mod_bnm1_dyn(black_box(&a2[ar2.clone()]), &mut o[or2.clone()]);
                    black_box(&o[or2.clone()]);
                }),
            ]
        },
    ));

    out
}
