//! Section `fft`: the bigbits-fft crate's tuning (`bigbits_fft::Tuning`): its five multithreading
//! thresholds (`par_fft_grain`, `par_fft_from`, `par_pair_from`, `par_linear_from`,
//! `par_chunk_from`). Swept warm (least-mean-loss) through BigBits' own dynamic FFT entries
//! (`fft_entry_dyn`, `fft_sqr_entry_dyn`, `fft_mid_mul_dyn`, `fft_sqr_mod_bnm1_dyn`,
//! `fft_batch_mul`) on rayon's pool. Static FFT entries always run `Tuning::preset(1)` off the pool.

use std::hint::black_box;

use bigbits_fft::{limb as fft_limb, Product, Tuning};

use crate::tuning::resolve::Value;
use crate::tuning::tuner::measure::{pad, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{
    cutoff_sweep_whole, geo_to, ints, keep, map_roof_never, param_sweep, with_knob,
};
use crate::utils::mul::{
    bnm1_size, fft_batch_mul_at, fft_entry_dyn_at, fft_mid_mul_dyn_at, fft_sqr_entry_dyn_at,
    fft_sqr_mod_bnm1_dyn_at, BatchSplit, Coef, Form,
};
use crate::utils::{FftKnobs, FFT_BNM1_16BIT_CUTOFF, FFT_MID_16BIT_CUTOFF, FFT_NEVER, FFT_ONE};

const NEVER: u64 = FFT_NEVER as u64;
const MIN_FLOOR: u64 = 256;
// `bigbits-fft` disables paired forward FFTs above this complex length when fft_workers >= 4.
const PAR_PAIR_L3_CAP: usize = 262_144;

fn is_hetero_or_wide(width: usize) -> bool {
    cfg!(all(target_os = "macos", target_arch = "aarch64")) || width > 8
}

fn live_fft_tuning() -> Tuning {
    FftKnobs::read().at(rayon::current_num_threads())
}

fn row(v: Option<usize>) -> u64 {
    v.map_or(NEVER, |x| x as u64)
}

fn triple() -> [Form<2>; 3] {
    let z = Form::<2>::zero;
    [
        z().with::<0, 0>(Coef::ONE),
        z().with::<0, 1>(Coef::ONE),
        z().with::<1, 1>(Coef::ONE),
    ]
}

// One probe per FFT call kind, returning its complex point count (for single-FFT and pair sweeps)
// or linear work estimate.
#[derive(Clone, Copy)]
enum Load {
    Mul(usize),
    Sqr(usize),
    Mid(usize),
    Cyclic(usize),
    Batch(usize),
    // Lopsided product (l, s) with l >= 4 * s that exercises band-parallel chunking.
    Chunk(usize, usize),
}

impl Load {
    fn name(self) -> String {
        match self {
            Load::Mul(l) => format!("fft mul {l}x{l}"),
            Load::Sqr(l) => format!("fft sqr {l}"),
            Load::Mid(s) => format!("fft mid {s}"),
            Load::Cyclic(m) => format!("fft cyclic {m}"),
            Load::Batch(l) => format!("fft batch {l}"),
            Load::Chunk(l, s) => format!("fft chunk {l}x{s}"),
        }
    }

    // Exact smooth complex transform length from `bigbits-fft` (O(1) plan query).
    fn transform_len(self) -> Option<usize> {
        match self {
            Load::Mul(l) | Load::Sqr(l) => {
                Product::new(l, l, &FFT_ONE).ok().map(|p| p.transform_len())
            }
            Load::Mid(s) => {
                let terms = fft_limb::SpectrumPlan::term_weight(2 * s - 1, s);
                fft_limb::SpectrumPlan::new(2 * s, terms, &FFT_ONE)
                    .ok()
                    .map(|p| p.transform_len())
            }
            Load::Cyclic(m) => {
                let terms = fft_limb::SpectrumPlan::term_weight(m, m);
                fft_limb::SpectrumPlan::cyclic(m, terms, &FFT_ONE)
                    .ok()
                    .map(|p| p.transform_len())
            }
            Load::Batch(l) => {
                let terms = fft_limb::SpectrumPlan::term_weight(l, l);
                fft_limb::SpectrumPlan::new(2 * l, terms, &FFT_ONE)
                    .ok()
                    .map(|p| p.transform_len())
            }
            Load::Chunk(l, s) => Product::new(l, s, &FFT_ONE).ok().map(|p| p.transform_len()),
        }
    }

    // Effective `par_fft_from` threshold where this load toggles single-FFT parallelism:
    // `SpectrumPlan` (`Mid`, `Cyclic`) runs `!in_pool` and requires `4/3 * from` on Apple ARM / >8 threads.
    fn single_fft_key(self, width: usize) -> Option<usize> {
        let m = self.transform_len()?;
        match self {
            Load::Mid(_) | Load::Cyclic(_) if is_hetero_or_wide(width) => Some(3 * m / 4),
            _ => Some(m),
        }
    }

    // Effective `par_linear_from` threshold where this load toggles linear-pass parallelism,
    // matching `bigbits-fft`'s `3 * out_limbs` outside the pool and `max(3 * out_limbs, m) * scale`
    // inside the pool (when `par_fft_from` already enters the pool).
    fn linear_key(self, width: usize, par_fft_from: usize) -> Option<usize> {
        let m = self.transform_len()?;
        let raw = match self {
            Load::Mul(l) | Load::Sqr(l) | Load::Batch(l) => 6 * l,
            Load::Mid(s) => (3 * s).max(m),
            Load::Cyclic(cm) => 3 * cm,
            Load::Chunk(l, s) => 3 * (l + s),
        };
        let in_pool_scale = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
            4
        } else {
            2
        };
        let key = if m >= par_fft_from {
            raw.max(m).saturating_mul(in_pool_scale)
        } else {
            raw
        };
        Some(if width > 8 { 2 * key / 3 } else { key })
    }

    // Calls `*_at` directly with `FftKnobs::read().at(width)` so `calm_points()` never overrides
    // swept thresholds during tuning.
    fn probe(self, pass: usize) -> Probe<'static> {
        match self {
            Load::Mul(l) => {
                let (a, b, mut out) = (
                    pad(l, l as u64 * 3 + 1, pass),
                    pad(l, l as u64 * 5 + 1, pass),
                    pad(2 * l - 1, 7, pass),
                );
                Probe::new(self.name(), move || {
                    let t = live_fft_tuning();
                    black_box(fft_entry_dyn_at(black_box(&a), black_box(&b), &mut out, &t));
                })
            }
            Load::Sqr(l) => {
                let (a, mut out) = (pad(l, l as u64 * 3 + 1, pass), pad(2 * l - 1, 7, pass));
                Probe::new(self.name(), move || {
                    let t = live_fft_tuning();
                    black_box(fft_sqr_entry_dyn_at(black_box(&a), &mut out, &t));
                })
            }
            Load::Mid(s) => {
                let (long, short, mut out) = (
                    pad(2 * s - 1, s as u64 * 3 + 1, pass),
                    pad(s, s as u64 * 5 + 1, pass),
                    pad(s, 7, pass),
                );
                Probe::new(self.name(), move || {
                    let t = live_fft_tuning();
                    black_box(fft_mid_mul_dyn_at(
                        black_box(&long),
                        black_box(&short),
                        &mut out,
                        &t,
                    ));
                })
            }
            Load::Cyclic(m) => {
                let (a, mut out) = (pad(m, m as u64 * 3 + 1, pass), pad(m, 7, pass));
                Probe::new(self.name(), move || {
                    let t = live_fft_tuning();
                    fft_sqr_mod_bnm1_dyn_at(black_box(&a), &mut out, &t);
                    black_box(out[0]);
                })
            }
            Load::Batch(l) => {
                let (a, b) = (
                    pad(l, l as u64 * 3 + 1, pass),
                    pad(l, l as u64 * 5 + 1, pass),
                );
                let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(2 * l, 7 + k as u64, pass));
                let forms = triple();
                Probe::new(self.name(), move || {
                    let t = live_fft_tuning();
                    let [x, y, z] = &mut outs;
                    black_box(fft_batch_mul_at(
                        black_box([&a, &b]),
                        &forms,
                        [x, y, z],
                        BatchSplit::Solved,
                        true,
                        Some(&t),
                    ));
                })
            }
            Load::Chunk(l, s) => {
                let (a, b, mut out) = (
                    pad(l, l as u64 * 3 + 1, pass),
                    pad(s, s as u64 * 5 + 1, pass),
                    pad(l + s - 1, 7, pass),
                );
                Probe::new(self.name(), move || {
                    let t = live_fft_tuning();
                    black_box(fft_entry_dyn_at(black_box(&a), black_box(&b), &mut out, &t));
                })
            }
        }
    }
}

fn probe(loads: &[Load], pass: usize) -> Probe<'static> {
    let mut each: Vec<Probe<'static>> = loads.iter().map(|l| l.probe(pass)).collect();
    let name = each
        .iter()
        .map(|p| p.name.as_str())
        .collect::<Vec<_>>()
        .join(" + ");
    Probe::new(name, move || each.iter_mut().for_each(|p| (p.run)()))
}

fn group_by(mut items: Vec<(usize, Load)>) -> Vec<(usize, Vec<Load>)> {
    items.sort_by_key(|x| x.0);
    let mut out: Vec<(usize, Vec<Load>)> = Vec::new();
    for (k, load) in items {
        match out.last_mut() {
            Some(last) if last.0 == k => last.1.push(load),
            _ => out.push((k, vec![load])),
        }
    }
    out
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    let width = rayon::current_num_threads();
    let preset = Tuning::preset(width);
    let from_row = |key: &'static str, v: u64| Tuned {
        key,
        value: Value::Int(v),
        evidence: format!("the crate's preset for {width} thread(s), not swept"),
    };
    keep(
        "fft",
        &mut out,
        Tuned {
            key: "enabled",
            value: Value::Bool(true),
            evidence: format!("tuned on {width} thread(s)"),
        },
    );
    keep(
        "fft",
        &mut out,
        from_row("par_fft_grain", preset.par_fft_grain() as u64),
    );
    keep(
        "fft",
        &mut out,
        from_row("par_fft_from", row(preset.par_fft_from())),
    );
    keep(
        "fft",
        &mut out,
        from_row("par_pair_from", row(preset.par_pair_from())),
    );
    keep(
        "fft",
        &mut out,
        from_row("par_chunk_from", row(preset.par_chunk_from())),
    );
    keep(
        "fft",
        &mut out,
        from_row("par_linear_from", row(preset.par_linear_from())),
    );

    if width <= 1 {
        return out;
    }

    let max_sqr = Product::MAX_CHECKED_SQUARE_LIMBS;
    let per = level.fit_shapes(1) as f64;
    let never = Value::Int(NEVER);

    // Stage 1: par_fft_grain on large single-FFT workloads (par_fft_from low, pair/linear/chunk off).
    let grain_loads: Vec<Load> = [4096usize, 8192, 12288]
        .into_iter()
        .filter(|&l| l <= max_sqr)
        .flat_map(|l| [Load::Sqr(l), Load::Mul(l)])
        .collect();
    let grain_idx: Vec<usize> = (0..grain_loads.len()).collect();
    let grain = param_sweep(
        level,
        "fft.par_fft_grain",
        &grain_idx,
        &ints(&[1024, 2048, 4096, 8192, 16384, 32768]),
        &|i, c, pass| {
            with_knob(
                "fft.par_fft_from",
                &Value::Int(MIN_FLOOR),
                with_knob(
                    "fft.par_pair_from",
                    &never,
                    with_knob(
                        "fft.par_linear_from",
                        &never,
                        with_knob(
                            "fft.par_chunk_from",
                            &never,
                            with_knob("fft.par_fft_grain", c, grain_loads[i].probe(pass)),
                        ),
                    ),
                ),
            )
        },
    );
    keep("fft", &mut out, grain);

    let map_over_top = |t: Tuned, top: usize| -> Tuned {
        map_roof_never(t, top, NEVER, "; mapped past top to NEVER")
    };

    // Stage 2: par_fft_from (single FFT parallelism cutoff, warm least-mean-loss, [NEVER, MIN_FLOOR]).
    let single_groups = group_by(
        geo_to(256.0, per, max_sqr)
            .into_iter()
            .flat_map(|l| {
                let mut v = vec![Load::Sqr(l)];
                if l <= FFT_MID_16BIT_CUTOFF {
                    v.push(Load::Mid(l));
                }
                let cm = bnm1_size(l);
                if cm <= FFT_BNM1_16BIT_CUTOFF {
                    v.push(Load::Cyclic(cm));
                }
                v
            })
            .filter_map(|load| Some((load.single_fft_key(width)?, load)))
            .collect(),
    );
    let single_pts: Vec<usize> = single_groups.iter().map(|g| g.0).collect();
    let at_single = |pts: usize| &single_groups[single_pts.binary_search(&pts).unwrap()].1;
    let fft_from = cutoff_sweep_whole(level, "fft.par_fft_from", &single_pts, 1, &|pts, pass| {
        [NEVER, MIN_FLOOR].map(|from| {
            with_knob(
                "fft.par_pair_from",
                &never,
                with_knob(
                    "fft.par_linear_from",
                    &never,
                    with_knob(
                        "fft.par_chunk_from",
                        &never,
                        with_knob(
                            "fft.par_fft_from",
                            &Value::Int(from),
                            probe(at_single(pts), pass),
                        ),
                    ),
                ),
            )
        })
    });
    let fft_from = map_over_top(fft_from, *single_pts.last().unwrap_or(&0));
    keep("fft", &mut out, fft_from);

    // Stage 3: par_pair_from (pairing two independent forward FFTs in `Product::mul` and parallel
    // batch stages in `fft_batch_dyn`/`fft_batch_apart`, warm least-mean-loss).
    // `Product::mul` only toggles `may_pair` above `par_fft_from` on heterogeneous pools and up to
    // PAR_PAIR_L3_CAP when fft_workers >= 4; `fft_batch_dyn` reads `par_pair_from` directly at
    // every size, so `Load::Batch` is included across its full range.
    let live_fft_from = crate::tuning::k::fft::par_fft_from();
    let mul_pair_lo = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        live_fft_from
    } else {
        0
    };
    let pair_hi = if width >= 4 {
        PAR_PAIR_L3_CAP
    } else {
        usize::MAX
    };
    let pair_groups = group_by(
        geo_to(128.0, per, max_sqr)
            .into_iter()
            .flat_map(|l| {
                let mut v = Vec::new();
                if l <= max_sqr / 2 {
                    let b = Load::Batch(l);
                    if let Some(m) = b.transform_len() {
                        v.push((m, b));
                    }
                }
                let mul = Load::Mul(l);
                if let Some(m) = mul.transform_len() {
                    if m >= mul_pair_lo && m <= pair_hi {
                        v.push((m, mul));
                    }
                }
                v
            })
            .collect(),
    );
    if !pair_groups.is_empty() {
        let pair_pts: Vec<usize> = pair_groups.iter().map(|g| g.0).collect();
        let at_pair = |pts: usize| &pair_groups[pair_pts.binary_search(&pts).unwrap()].1;
        let pair_from =
            cutoff_sweep_whole(level, "fft.par_pair_from", &pair_pts, 1, &|pts, pass| {
                [NEVER, MIN_FLOOR].map(|from| {
                    with_knob(
                        "fft.par_linear_from",
                        &never,
                        with_knob(
                            "fft.par_chunk_from",
                            &never,
                            with_knob(
                                "fft.par_pair_from",
                                &Value::Int(from),
                                probe(at_pair(pts), pass),
                            ),
                        ),
                    )
                })
            });
        let pair_from = map_over_top(pair_from, *pair_pts.last().unwrap_or(&0));
        keep("fft", &mut out, pair_from);
    } else {
        keep(
            "fft",
            &mut out,
            Tuned {
                key: "par_pair_from",
                value: Value::Int(NEVER),
                evidence: "no sizes in range where may_pair toggles; disabled".into(),
            },
        );
    }

    // Stage 4: par_linear_from (parallel linear passes across products, squares, mid, batches; warm least-mean-loss).
    let lin_groups = group_by(
        geo_to(256.0, per, max_sqr)
            .into_iter()
            .flat_map(|l| {
                let mut v = vec![Load::Mul(l), Load::Sqr(l)];
                if l <= max_sqr / 2 {
                    v.push(Load::Batch(l));
                }
                if l <= FFT_MID_16BIT_CUTOFF {
                    v.push(Load::Mid(l));
                }
                v
            })
            .filter_map(|load| Some((load.linear_key(width, live_fft_from)?, load)))
            .collect(),
    );
    let lin_works: Vec<usize> = lin_groups.iter().map(|g| g.0).collect();
    let at_lin = |w: usize| &lin_groups[lin_works.binary_search(&w).unwrap()].1;
    let linear_from =
        cutoff_sweep_whole(level, "fft.par_linear_from", &lin_works, 1, &|w, pass| {
            [NEVER, MIN_FLOOR].map(|from| {
                with_knob(
                    "fft.par_chunk_from",
                    &never,
                    with_knob(
                        "fft.par_linear_from",
                        &Value::Int(from),
                        probe(at_lin(w), pass),
                    ),
                )
            })
        });
    let linear_from = map_over_top(linear_from, *lin_works.last().unwrap_or(&0));
    keep("fft", &mut out, linear_from);

    // Stage 5: par_chunk_from (band-parallel lopsided products l x s, l >= CHUNK_MIN_RATIO * s = 5 s; warm least-mean-loss).
    let chunk_groups = group_by(
        geo_to(128.0, per, 2048)
            .into_iter()
            .flat_map(|s| {
                [6usize, 8, 16]
                    .into_iter()
                    .map(move |r| (r * s, s))
                    .filter(|&(l, s)| {
                        l + s <= 2 * max_sqr && crate::utils::fft_product_allowed(l, s)
                    })
            })
            .filter_map(|(l, s)| {
                let load = Load::Chunk(l, s);
                Some((load.transform_len()?, load))
            })
            .collect(),
    );
    if !chunk_groups.is_empty() {
        let chunk_pts: Vec<usize> = chunk_groups.iter().map(|g| g.0).collect();
        let at_chunk = |pts: usize| &chunk_groups[chunk_pts.binary_search(&pts).unwrap()].1;
        let chunk_from =
            cutoff_sweep_whole(level, "fft.par_chunk_from", &chunk_pts, 1, &|pts, pass| {
                [NEVER, MIN_FLOOR].map(|from| {
                    with_knob(
                        "fft.par_chunk_from",
                        &Value::Int(from),
                        probe(at_chunk(pts), pass),
                    )
                })
            });
        let chunk_from = map_over_top(chunk_from, *chunk_pts.last().unwrap_or(&0));
        keep("fft", &mut out, chunk_from);
    }

    out
}
