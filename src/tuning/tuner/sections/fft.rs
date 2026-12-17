//! Section `fft`: the bigbits-fft crate's tuning (`bigbits_fft::Tuning`): its five multithreading
//! thresholds (`par_fft_grain`, `par_fft_from`, `par_pair_from`, `par_linear_from`,
//! `par_chunk_from`). Swept through BigBits' own dynamic FFT entries (`fft_entry_dyn`,
//! `fft_sqr_entry_dyn`, `fft_mid_mul_dyn`, `fft_sqr_mod_bnm1_dyn`, `fft_batch_mul`) on rayon's
//! pool, both warm (back to back) and with the pool asleep (`200 us` apart). Static FFT entries
//! always run `Tuning::preset(1)` off the pool.

use std::hint::black_box;
use std::time::{Duration, Instant};

use bigbits_fft::{Product, Tuning};

use crate::tuning::resolve::Value;
use crate::tuning::tuner::measure::{pad, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{geo_to, ints, keep, param_sweep, roof_sweep_whole, with_knob};
use crate::utils::mul::{
    bnm1_size, fft_batch_mul, fft_entry_dyn, fft_mid_mul_dyn, fft_sqr_entry_dyn,
    fft_sqr_mod_bnm1_dyn, Coef, Form,
};
use crate::utils::{FFT_BNM1_16BIT_CUTOFF, FFT_MID_16BIT_CUTOFF, FFT_NEVER};

const NEVER: u64 = FFT_NEVER as u64;
const PAUSE: Duration = Duration::from_micros(200);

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

    // Complex points of the single transform (or total chunk complex points for `Chunk`).
    fn points(self) -> usize {
        match self {
            Load::Mul(l) | Load::Sqr(l) | Load::Batch(l) => 4 * l,
            Load::Mid(s) => 4 * s,
            Load::Cyclic(m) => 2 * m,
            Load::Chunk(l, s) => {
                let chunk_pts = (4 * s).next_power_of_two().max(256);
                let chunks = l.div_ceil(s.max(1));
                chunks.saturating_mul(chunk_pts)
            }
        }
    }

    // Normalized linear-pass work units (roughly 4 limbs -> 4 digits -> 2 complex points).
    fn linear_work(self) -> usize {
        match self {
            Load::Mul(l) | Load::Sqr(l) | Load::Batch(l) => 8 * l,
            Load::Mid(s) => 8 * s,
            Load::Cyclic(m) => 4 * m,
            Load::Chunk(l, s) => 4 * (l + s),
        }
    }

    fn probe(self, pass: usize) -> Probe<'static> {
        match self {
            Load::Mul(l) => {
                let (a, b, mut out) = (pad(l, l as u64 * 3 + 1, pass), pad(l, l as u64 * 5 + 1, pass), pad(2 * l - 1, 7, pass));
                Probe::new(self.name(), move || {
                    black_box(fft_entry_dyn(black_box(&a), black_box(&b), &mut out));
                })
            }
            Load::Sqr(l) => {
                let (a, mut out) = (pad(l, l as u64 * 3 + 1, pass), pad(2 * l - 1, 7, pass));
                Probe::new(self.name(), move || {
                    black_box(fft_sqr_entry_dyn(black_box(&a), &mut out));
                })
            }
            Load::Mid(s) => {
                let (long, short, mut out) = (pad(2 * s - 1, s as u64 * 3 + 1, pass), pad(s, s as u64 * 5 + 1, pass), pad(s, 7, pass));
                Probe::new(self.name(), move || {
                    black_box(fft_mid_mul_dyn(black_box(&long), black_box(&short), &mut out));
                })
            }
            Load::Cyclic(m) => {
                let (a, mut out) = (pad(m, m as u64 * 3 + 1, pass), pad(m, 7, pass));
                Probe::new(self.name(), move || {
                    fft_sqr_mod_bnm1_dyn(black_box(&a), &mut out);
                    black_box(out[0]);
                })
            }
            Load::Batch(l) => {
                let (a, b) = (pad(l, l as u64 * 3 + 1, pass), pad(l, l as u64 * 5 + 1, pass));
                let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(2 * l, 7 + k as u64, pass));
                let forms = triple();
                Probe::new(self.name(), move || {
                    let [x, y, z] = &mut outs;
                    black_box(fft_batch_mul(black_box([&a, &b]), &forms, [x, y, z]));
                })
            }
            Load::Chunk(l, s) => {
                let (a, b, mut out) = (pad(l, l as u64 * 3 + 1, pass), pad(s, s as u64 * 5 + 1, pass), pad(l + s - 1, 7, pass));
                Probe::new(self.name(), move || {
                    black_box(fft_entry_dyn(black_box(&a), black_box(&b), &mut out));
                })
            }
        }
    }
}

fn probe(loads: &[Load], pass: usize) -> Probe<'static> {
    let mut each: Vec<Probe<'static>> = loads.iter().map(|l| l.probe(pass)).collect();
    let name = each.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(" + ");
    Probe::new(name, move || each.iter_mut().for_each(|p| (p.run)()))
}

fn apart(loads: &[Load], pass: usize) -> Probe<'static> {
    let mut each: Vec<Probe<'static>> = loads.iter().map(|l| l.probe(pass)).collect();
    let name = each.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(" + ") + " apart";
    Probe::new(name, move || {
        for p in &mut each {
            let from = Instant::now();
            while from.elapsed() < PAUSE {
                std::hint::spin_loop();
            }
            (p.run)();
        }
    })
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
    keep("fft", &mut out, Tuned { key: "enabled", value: Value::Bool(true), evidence: format!("tuned on {width} thread(s)") });
    keep("fft", &mut out, from_row("par_fft_grain", preset.par_fft_grain() as u64));
    keep("fft", &mut out, from_row("par_fft_from", row(preset.par_fft_from())));
    keep("fft", &mut out, from_row("par_pair_from", row(preset.par_pair_from())));
    keep("fft", &mut out, from_row("par_chunk_from", row(preset.par_chunk_from())));
    keep("fft", &mut out, from_row("par_linear_from", row(preset.par_linear_from())));

    if width <= 1 {
        return out;
    }

    let max_sqr = Product::MAX_CHECKED_SQUARE_LIMBS;
    let per = level.fit_shapes(1) as f64;
    let never = Value::Int(NEVER);

    // Stage 1: par_fft_grain on large single-FFT workloads (par_fft_from low, pair & linear off).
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
                &Value::Int(256),
                with_knob(
                    "fft.par_pair_from",
                    &never,
                    with_knob("fft.par_linear_from", &never, with_knob("fft.par_fft_grain", c, grain_loads[i].probe(pass))),
                ),
            )
        },
    );
    keep("fft", &mut out, grain);

    // Stage 2: par_fft_from (single FFT parallelism floor, warm + apart).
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
            .map(|load| (load.points(), load))
            .collect(),
    );
    let single_pts: Vec<usize> = single_groups.iter().map(|g| g.0).collect();
    let at_single = |pts: usize| &single_groups[single_pts.binary_search(&pts).unwrap()].1;
    let harness_single = |pts: usize, reading: usize| {
        if reading == 0 { 0.0 } else { PAUSE.as_nanos() as f64 * at_single(pts).len() as f64 }
    };
    let fft_from = roof_sweep_whole(
        level,
        "fft.par_fft_from",
        &single_pts,
        &["back to back", "apart"],
        &harness_single,
        &|pts, reading, pass| {
            [pts + 1, pts].map(|from| {
                let timed = if reading == 0 { probe(at_single(pts), pass) } else { apart(at_single(pts), pass) };
                with_knob(
                    "fft.par_pair_from",
                    &never,
                    with_knob("fft.par_linear_from", &never, with_knob("fft.par_fft_from", &Value::Int(from as u64), timed)),
                )
            })
        },
    );
    keep("fft", &mut out, fft_from);

    // Stage 3: par_pair_from (pairing two independent forward FFTs in `Product::mul`, warm + apart).
    let pair_groups = group_by(
        geo_to(128.0, per, max_sqr)
            .into_iter()
            .map(|l| {
                let load = Load::Mul(l);
                (load.points(), load)
            })
            .collect(),
    );
    let pair_pts: Vec<usize> = pair_groups.iter().map(|g| g.0).collect();
    let at_pair = |pts: usize| &pair_groups[pair_pts.binary_search(&pts).unwrap()].1;
    let harness_pair = |pts: usize, reading: usize| {
        if reading == 0 { 0.0 } else { PAUSE.as_nanos() as f64 * at_pair(pts).len() as f64 }
    };
    let pair_from = roof_sweep_whole(
        level,
        "fft.par_pair_from",
        &pair_pts,
        &["back to back", "apart"],
        &harness_pair,
        &|pts, reading, pass| {
            [pts + 1, pts].map(|from| {
                let timed = if reading == 0 { probe(at_pair(pts), pass) } else { apart(at_pair(pts), pass) };
                with_knob("fft.par_linear_from", &never, with_knob("fft.par_pair_from", &Value::Int(from as u64), timed))
            })
        },
    );
    keep("fft", &mut out, pair_from);

    // Stage 4: par_linear_from (parallel linear passes across products, squares, mid, cyclic, batches).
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
            .map(|load| (load.linear_work(), load))
            .collect(),
    );
    let lin_works: Vec<usize> = lin_groups.iter().map(|g| g.0).collect();
    let at_lin = |w: usize| &lin_groups[lin_works.binary_search(&w).unwrap()].1;
    let harness_lin = |w: usize, reading: usize| {
        if reading == 0 { 0.0 } else { PAUSE.as_nanos() as f64 * at_lin(w).len() as f64 }
    };
    let linear_from = roof_sweep_whole(
        level,
        "fft.par_linear_from",
        &lin_works,
        &["back to back", "apart"],
        &harness_lin,
        &|w, reading, pass| {
            [w + 1, w].map(|from| {
                let timed = if reading == 0 { probe(at_lin(w), pass) } else { apart(at_lin(w), pass) };
                with_knob("fft.par_linear_from", &Value::Int(from as u64), timed)
            })
        },
    );
    keep("fft", &mut out, linear_from);

    // Stage 5: par_chunk_from (band-parallel lopsided products l x s, l >= 4 s).
    let chunk_groups = group_by(
        geo_to(256.0, per, 4096)
            .into_iter()
            .flat_map(|s| {
                [4usize, 8, 16]
                    .into_iter()
                    .map(move |r| (r * s, s))
                    .filter(|&(l, s)| l + s <= 2 * max_sqr && crate::utils::fft_product_allowed(l, s))
            })
            .map(|(l, s)| {
                let load = Load::Chunk(l, s);
                (load.points(), load)
            })
            .collect(),
    );
    if !chunk_groups.is_empty() {
        let chunk_pts: Vec<usize> = chunk_groups.iter().map(|g| g.0).collect();
        let at_chunk = |pts: usize| &chunk_groups[chunk_pts.binary_search(&pts).unwrap()].1;
        let harness_chunk = |pts: usize, reading: usize| {
            if reading == 0 { 0.0 } else { PAUSE.as_nanos() as f64 * at_chunk(pts).len() as f64 }
        };
        let chunk_from = roof_sweep_whole(
            level,
            "fft.par_chunk_from",
            &chunk_pts,
            &["back to back", "apart"],
            &harness_chunk,
            &|pts, reading, pass| {
                [pts + 1, pts].map(|from| {
                    let timed = if reading == 0 { probe(at_chunk(pts), pass) } else { apart(at_chunk(pts), pass) };
                    with_knob("fft.par_chunk_from", &Value::Int(from as u64), timed)
                })
            },
        );
        keep("fft", &mut out, chunk_from);
    }

    out
}
