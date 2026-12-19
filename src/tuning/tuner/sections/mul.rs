//! Section `mul`: `mul.kara` (schoolbook vs Karatsuba table), Karatsuba square leaf, Toom-3
//! leaves, high-product cutoffs, and the pre-NN floors (`mid_floor`, `mid_static_floor`,
//! `bnm1_floor`). Past these floors and `mul.kara`, dispatch is by neural networks (`mul_pick`,
//! `mul_static_pick`, `mid_pick`, `mid_static_pick`, `bnm1_pick`).

use crate::tuning::tuner::measure::{pad, time_min, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{
    cutoff_sweep, floor_sweep_whole, geo_to, keep, pairs, sweep_cutoff,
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
use std::hint::black_box;

type Mul = fn(&[u64], &[u64], &mut [u64]) -> u64;
type Sqr = fn(&[u64], &mut [u64]) -> u64;
type Mid = fn(&[u64], &[u64], &mut [u64]) -> (u64, u64);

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
            probes.push(unary(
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
    // mul.karatsuba_sqr, a sweep: sqr_buf against one level over sqr_buf leaves, 40 to 140 limbs.
    let sizes: Vec<usize> = (40..=140).collect();
    let saved = crate::tuning::snapshot();
    crate::tuning::set("mul.karatsuba_sqr", Value::Int(usize::MAX as u64)).unwrap();
    crate::tuning::set("mul.sqr_small", Value::Table(vec![1, 0])).unwrap();
    let t = time_min(level, |pass| {
        sizes
            .iter()
            .flat_map(|&n| {
                let (h, cross_len) = karatsuba_split(n, n);
                let (a, a2) = (pad(n, n as u64 * 47, pass), pad(n, n as u64 * 47, pass));
                let (mut o, mut o2) = (pad(2 * n - 1, 25, pass), pad(2 * n - 1, 27, pass));
                let (mut cross, mut scratch) = (pad(cross_len, 29, pass), pad(8, 31, pass));
                [
                    Probe::new("sqr_buf", move || {
                        black_box(sqr_buf(black_box(&a), &mut o));
                    }),
                    Probe::new("level", move || {
                        black_box(karatsuba_sqr_core(
                            black_box(&a2),
                            h,
                            &mut o2,
                            &mut cross,
                            &mut scratch,
                        ));
                    }),
                ]
            })
            .collect()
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
            let (a, mut o) = (pad(n, n as u64 * 61, pass), pad(2 * n - 1, 23, pass));
            let (a2, mut o2) = (pad(n, n as u64 * 61, pass), pad(2 * n - 1, 23, pass));
            [
                Probe::new("kara_sqr", move || {
                    black_box(karatsuba_sqr_entry_dyn(black_box(&a), &mut o));
                }),
                Probe::new("toom3_sqr_level", move || {
                    black_box(toom_3_sqr_entry_dyn_at(black_box(&a2), &mut o2, leaf));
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
        binary(
            "product",
            f,
            pad(l, l as u64 * 53, pass),
            pad(s, s as u64 * 59, pass),
            pad(l + s - 1, 19, pass),
        )
    }
}

fn binary<R: 'static>(
    name: impl Into<String>,
    f: fn(&[u64], &[u64], &mut [u64]) -> R,
    a: PadBuf,
    b: PadBuf,
    mut o: PadBuf,
) -> Probe<'static> {
    Probe::new(name, move || {
        black_box(f(black_box(&a), black_box(&b), &mut o));
    })
}

fn unary(name: &str, f: Sqr, a: PadBuf, mut o: PadBuf) -> Probe<'static> {
    Probe::new(name, move || {
        black_box(f(black_box(&a), &mut o));
    })
}

/// Second phase, once `mul.kara`, `mul.sqr_small`, `mul.karatsuba_sqr`, and `mul.toom3_sqr_leaf`
/// are in force: Toom-3 product leaf, high-product row cutoffs, and middle-product pre-NN floors.
pub fn tune_late(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    const N: usize = 4096;
    let grid = |lo: f64, hi: usize| geo_to(lo, 8.0, hi);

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
            let (a, b, mut o) = (
                pad(n, n as u64 * 53, pass),
                pad(n, n as u64 * 59, pass),
                pad(2 * n - 1, 19, pass),
            );
            let (a2, b2, mut o2) = (
                pad(n, n as u64 * 53, pass),
                pad(n, n as u64 * 59, pass),
                pad(2 * n - 1, 19, pass),
            );
            [
                Probe::new("kara", move || {
                    black_box(karatsuba_entry_dyn(black_box(&a), black_box(&b), &mut o));
                }),
                Probe::new("toom3_level", move || {
                    black_box(toom_3_entry_dyn_at(
                        black_box(&a2),
                        black_box(&b2),
                        &mut o2,
                        leaf,
                    ));
                }),
            ]
        },
    ));

    // High-product row vs col and guarded cutoffs.
    let hi_mul = |f: Mul, wide: usize| {
        move |w: usize, pass: usize| {
            binary(
                "hi_mul",
                f,
                pad(wide * w, w as u64 * 3, pass),
                pad(w, w as u64 * 5, pass),
                pad(w, 7, pass),
            )
        }
    };
    let hi_sqr = |f: Sqr| {
        move |w: usize, pass: usize| {
            unary("hi_sqr", f, pad(w, w as u64 * 11, pass), pad(w, 13, pass))
        }
    };
    let mid = |f: Mid| {
        move |n: usize, pass: usize| {
            binary(
                "mid",
                f,
                pad(2 * n - 1, n as u64 * 17, pass),
                pad(n, n as u64 * 19, pass),
                pad(n, 23, pass),
            )
        }
    };
    let every: Vec<usize> = (6..=200).collect();
    out.push(cutoff_sweep(
        level,
        "mul.hi_mul_row",
        &every,
        None,
        0,
        &|w, p| {
            [
                hi_mul(hi_mul_buf_cols, 1)(w, p),
                hi_mul(hi_mul_buf_by_rows, 1)(w, p),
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
            [
                hi_sqr(hi_sqr_buf_cols)(w, p),
                hi_sqr(hi_sqr_buf_by_rows)(w, p),
            ]
        },
    ));

    // Pre-NN floors for middle products (independent of mul_pick / mul_static_pick).
    out.push(floor_sweep_whole(
        level,
        "mul.mid_floor",
        &grid(24.0, 400),
        &|n, p| [mid(mid_mul_buf)(n, p), mid(fft_mid_mul_dyn)(n, p)],
    ));
    out.push(floor_sweep_whole(
        level,
        "mul.mid_static_floor",
        &grid(24.0, 400),
        &|n, p| [mid(mid_mul_buf)(n, p), mid(fft_mid_mul_static::<N>)(n, p)],
    ));

    out
}

/// Section `mul_floors`: high-product guarded cutoffs and cyclic-square pre-NN floor, tuned after
/// `mul_pick` and `mul_static_pick` so guarded-product and full-square probes use tuned dispatch.
pub fn tune_floors(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    const N: usize = 4096;
    let grid = |lo: f64, hi: usize| geo_to(lo, 8.0, hi);
    let hi_mul = |f: Mul, wide: usize| {
        move |w: usize, pass: usize| {
            binary(
                "hi_mul",
                f,
                pad(wide * w, w as u64 * 3, pass),
                pad(w, w as u64 * 5, pass),
                pad(w, 7, pass),
            )
        }
    };
    let hi_sqr = |f: Sqr| {
        move |w: usize, pass: usize| {
            unary("hi_sqr", f, pad(w, w as u64 * 11, pass), pad(w, 13, pass))
        }
    };
    let (g, gs) = (grid(96.0, 1500), grid(96.0, 1300));
    out.push(cutoff_sweep(
        level,
        "mul_floors.dyn_partial_mul",
        &g,
        Some(1500),
        0,
        &|w, p| {
            [
                hi_mul(hi_mul_buf, 2)(w, p),
                hi_mul(hi_mul_guarded_dyn, 2)(w, p),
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
            [
                hi_mul(hi_mul_buf, 2)(w, p),
                hi_mul(hi_mul_guarded_static::<N>, 2)(w, p),
            ]
        },
    ));
    out.push(cutoff_sweep(
        level,
        "mul_floors.dyn_partial_sqr",
        &g,
        Some(1500),
        0,
        &|w, p| [hi_sqr(hi_sqr_buf)(w, p), hi_sqr(hi_sqr_guarded_dyn)(w, p)],
    ));
    out.push(cutoff_sweep(
        level,
        "mul_floors.static_partial_sqr",
        &gs,
        Some(1300),
        0,
        &|w, p| {
            [
                hi_sqr(hi_sqr_buf)(w, p),
                hi_sqr(hi_sqr_guarded_static::<N>)(w, p),
            ]
        },
    ));
    let mut ms: Vec<usize> = (32..=900).map(bnm1_size).collect();
    ms.dedup();
    out.push(floor_sweep_whole(
        level,
        "mul_floors.bnm1_floor",
        &ms,
        &|m, p| {
            let (a, a2) = (pad(m, m as u64 * 29, p), pad(m, m as u64 * 29, p));
            let (mut o, mut o2, mut sq) = (pad(m, 31, p), pad(m, 37, p), pad(2 * m, 41, p));
            [
                Probe::new("fold", move || {
                    sqr_dyn(black_box(&a), &mut sq);
                    fold_mod_bnm1(&sq, &mut o);
                    black_box(&o);
                }),
                Probe::new("cyclic", move || {
                    fft_sqr_mod_bnm1_dyn(black_box(&a2), &mut o2);
                    black_box(&o2);
                }),
            ]
        },
    ));

    out
}
