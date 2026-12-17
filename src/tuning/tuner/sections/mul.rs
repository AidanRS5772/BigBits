//! Section `mul`: `mul.kara` (schoolbook vs Karatsuba table), Karatsuba square leaf, Toom-3
//! leaves, high-product cutoffs, and the pre-NN floors (`mid_floor`, `mid_static_floor`,
//! `bnm1_floor`). Past these floors and `mul.kara`, dispatch is by neural networks (`mul_pick`,
//! `mul_static_pick`, `mid_pick`, `mid_static_pick`, `bnm1_pick`).

use crate::tuning::resolve::Value;
use crate::tuning::tuner::measure::{pad, time_min, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{cutoff_sweep, geo_to, pairs, sweep_cutoff};
use crate::tuning::tuner::tables::{self, Plan, Row, Spec};
use crate::utils::mul::{
    bnm1_size, fft_mid_mul_dyn, fft_mid_mul_static, fft_sqr_mod_bnm1_dyn, hi_mul_buf,
    hi_mul_buf_by_rows, hi_mul_buf_cols, hi_mul_guarded_dyn, hi_mul_guarded_static, hi_sqr_buf,
    hi_sqr_buf_by_rows, hi_sqr_buf_cols, hi_sqr_guarded_dyn, hi_sqr_guarded_static,
    karatsuba_entry_dyn, karatsuba_split, karatsuba_sqr_core, karatsuba_sqr_entry_dyn, mid_mul_buf,
    mul_buf, sqr_buf, sqr_dyn, toom_3_entry_dyn_at, toom_3_sqr_entry_dyn_at, TOOM_3_MIN_LEAF,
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
        vec![Plan { picks: vec![0, 1], ..Plan::default() }]
    }

    fn settled(&mut self, rows: Vec<Row>) {
        self.cells.extend(rows.into_iter().flat_map(|r| r.cells));
        if self.step == 2 {
            let (s, cells) = (self.s as u32, std::mem::take(&mut self.cells));
            let points = tables::row(&cells, None, self.eps, tables::share());
            self.run = if points == [(s, 1)] { self.run + 1 } else { 0 };
            self.rows
                .push(Row { key: s, sizes: Self::grid(self.s), points, cells });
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

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    // mul.karatsuba_sqr, a sweep: sqr_buf against one level over sqr_buf leaves, 40 to 140 limbs.
    let sizes: Vec<usize> = (40..=140).collect();
    let saved = crate::tuning::snapshot();
    crate::tuning::set("mul.karatsuba_sqr", Value::Int(usize::MAX as u64)).unwrap();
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
    out.push(sweep_cutoff("mul.karatsuba_sqr", &sizes, &pairs(&t), 0, level.eps()).0);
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

/// Second phase, once `mul.kara` and `mul.karatsuba_sqr` are in force: Toom-3 leaves, high-product
/// cutoffs, and pre-NN floors for middle products and cyclic squares.
pub fn tune_late(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    const N: usize = 4096;
    let grid = |lo: f64, hi: usize| geo_to(lo, 8.0, hi);

    // Toom-3 leaves: Karatsuba against one Toom-3 level over Karatsuba leaves (leaf = ceil(n/3) + 2
    // forces exactly one Toom-3 level at size n).
    let toom_sizes = grid(12.0, 320);
    out.push(cutoff_sweep(level, "mul.toom3_leaf", &toom_sizes, Some(320), 1, &|n, pass| {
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
                black_box(toom_3_entry_dyn_at(black_box(&a2), black_box(&b2), &mut o2, leaf));
            }),
        ]
    }));
    out.push(cutoff_sweep(level, "mul.toom3_sqr_leaf", &toom_sizes, Some(320), 1, &|n, pass| {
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
    }));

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
    out.push(cutoff_sweep(level, "mul.hi_mul_row", &every, None, 0, &|w, p| {
        [hi_mul(hi_mul_buf_cols, 1)(w, p), hi_mul(hi_mul_buf_by_rows, 1)(w, p)]
    }));
    out.push(cutoff_sweep(level, "mul.hi_sqr_row", &every, None, 0, &|w, p| {
        [hi_sqr(hi_sqr_buf_cols)(w, p), hi_sqr(hi_sqr_buf_by_rows)(w, p)]
    }));
    let (g, gs) = (grid(96.0, 1500), grid(96.0, 1300));
    out.push(cutoff_sweep(level, "mul.dyn_partial_mul", &g, Some(1500), 0, &|w, p| {
        [hi_mul(hi_mul_buf, 2)(w, p), hi_mul(hi_mul_guarded_dyn, 2)(w, p)]
    }));
    out.push(cutoff_sweep(level, "mul.static_partial_mul", &gs, Some(1300), 0, &|w, p| {
        [hi_mul(hi_mul_buf, 2)(w, p), hi_mul(hi_mul_guarded_static::<N>, 2)(w, p)]
    }));
    out.push(cutoff_sweep(level, "mul.dyn_partial_sqr", &g, Some(1500), 0, &|w, p| {
        [hi_sqr(hi_sqr_buf)(w, p), hi_sqr(hi_sqr_guarded_dyn)(w, p)]
    }));
    out.push(cutoff_sweep(level, "mul.static_partial_sqr", &gs, Some(1300), 0, &|w, p| {
        [hi_sqr(hi_sqr_buf)(w, p), hi_sqr(hi_sqr_guarded_static::<N>)(w, p)]
    }));

    // Pre-NN floors for middle products and cyclic squares (conservative: half of where transforms
    // first beat schoolbook/fold so the NN owns the crossover region cleanly).
    let clamp_floor = |mut t: Tuned, lo: usize| -> Tuned {
        if let Value::Int(v) = t.value {
            t.value = Value::Int((v as usize * 3 / 4).max(lo) as u64);
        }
        t
    };
    out.push(clamp_floor(
        cutoff_sweep(level, "mul.mid_floor", &grid(24.0, 400), Some(400), 1, &|n, p| {
            [mid(mid_mul_buf)(n, p), mid(fft_mid_mul_dyn)(n, p)]
        }),
        16,
    ));
    out.push(clamp_floor(
        cutoff_sweep(level, "mul.mid_static_floor", &grid(24.0, 400), Some(400), 1, &|n, p| {
            [mid(mid_mul_buf)(n, p), mid(fft_mid_mul_static::<N>)(n, p)]
        }),
        16,
    ));
    let mut ms: Vec<usize> = (48..=900).map(bnm1_size).collect();
    ms.dedup();
    out.push(clamp_floor(
        cutoff_sweep(level, "mul.bnm1_floor", &ms, None, 0, &|m, p| {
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
        }),
        32,
    ));

    out
}
