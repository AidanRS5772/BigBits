//! Section `ntt`: the bigbits-ntt crate's tuning (`bigbits_ntt::Tuning`): CPU load fusion
//! (`load_top_from`), overlap-add chunking (`chunk_from`), 30-bit and 60-bit pool floors
//! (`pool_from`, `pool_from64`), pool transform/light cuts (`split_from`, `cut_light_*`), thorough
//! 60-bit tuning (`trip`, `wide`), and optional GPU offload (`device_group`, `device_native64`,
//! `device_wide`, `device_from`, `device_spec_from` when compiled with `--features gpu`).
//!
//! Swept through the NTT entries every caller reaches (rule 7): products and squares, middle
//! products, cyclic squares, and batches. Pool floors follow the warm least-mean-loss policy.

use std::hint::black_box;

#[cfg(feature = "gpu")]
use bigbits_ntt::Convolution;
use bigbits_ntt::{Bound, Product, SpectrumPlan, Tuning};

use crate::tuning::resolve::Value;
use crate::tuning::tuner::measure::{pad, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
#[cfg(feature = "gpu")]
use crate::tuning::tuner::sweep::roof_sweep_whole;
use crate::tuning::tuner::sweep::{
    cutoff_sweep_whole, geo_to, ints, keep, map_roof_never, param_sweep, with_knob,
};
#[cfg(feature = "gpu")]
use crate::utils::mul::ntt_sqr_mod_bnm1_dyn;
use crate::utils::mul::{
    ntt_batch_mul_dyn, ntt_batch_mul_static, ntt_entry_dyn, ntt_entry_static, ntt_mid_mul_dyn,
    ntt_mid_mul_static, ntt_sqr_entry_dyn, ntt_sqr_entry_static, Coef, Form,
};
use crate::utils::{NTT_NEVER, NTT_ONE};

// The static entries' N: a product of two operands of N / 2 limbs fits it.
const N: usize = 8192;
const NEVER: u64 = NTT_NEVER;

#[derive(Clone, Copy, PartialEq, Eq)]
enum Load {
    Mul(usize, bool),
    Sqr(usize, bool),
    Mid(usize, bool),
    Batch(usize, bool),
    #[cfg(feature = "gpu")]
    Cyclic(usize),
    // Lopsided product (l, s) for overlap-add `chunk_from` sweep.
    Chunk(usize, usize),
}

fn triple() -> [Form<2>; 3] {
    let z = Form::<2>::zero;
    [
        z().with::<0, 0>(Coef::ONE),
        z().with::<0, 1>(Coef::ONE),
        z().with::<1, 1>(Coef::ONE),
    ]
}

impl Load {
    fn name(self) -> String {
        let side = |fixed: bool| if fixed { "static" } else { "dyn" };
        match self {
            Load::Mul(l, fixed) => format!("ntt {} {l}x{l}", side(fixed)),
            Load::Sqr(l, fixed) => format!("ntt sqr {} {l}", side(fixed)),
            Load::Mid(s, fixed) => format!("ntt mid {} {s}", side(fixed)),
            Load::Batch(l, fixed) => format!("ntt batch {} {l}", side(fixed)),
            #[cfg(feature = "gpu")]
            Load::Cyclic(m) => format!("ntt cyclic dyn {m}"),
            Load::Chunk(l, s) => format!("ntt chunk dyn {l}x{s}"),
        }
    }

    fn fixed(self) -> bool {
        match self {
            Load::Mul(_, fixed)
            | Load::Sqr(_, fixed)
            | Load::Mid(_, fixed)
            | Load::Batch(_, fixed) => fixed,
            #[cfg(feature = "gpu")]
            Load::Cyclic(_) => false,
            Load::Chunk(_, _) => false,
        }
    }

    fn fits(self) -> bool {
        match self {
            Load::Mul(l, fixed) | Load::Sqr(l, fixed) | Load::Batch(l, fixed) => {
                !fixed || 2 * l <= N
            }
            Load::Mid(s, fixed) => !fixed || s <= N / 2,
            #[cfg(feature = "gpu")]
            Load::Cyclic(_) => true,
            Load::Chunk(_, _) => true,
        }
    }

    // Work in points as `bigbits-ntt e9df366` counts it against `pool_from` (30-bit):
    // - Product: 3 convolutions + 3/8 CRT = 27/8 * points; Square: 2 + 3/8 = 19/8 * points;
    // - Mid (`plan.scope(3, ...)`): 3 * points;
    // - Triple batch (2 inputs + 3 outputs -> `plan.scope(5, ...)`): 5 * points;
    // - Cyclic square: 2 * points.
    fn work32(self) -> usize {
        let points = |len: usize, bound: Bound| {
            SpectrumPlan::table_len32(len, bound).expect("a plan of the tune's sizes")
        };
        match self {
            Load::Mul(l, _) => {
                27 * Product::table_len(l, l, &NTT_ONE).expect("a product of the tune's sizes") / 8
            }
            Load::Sqr(l, _) => {
                19 * Product::table_len(l, l, &NTT_ONE).expect("a square of the tune's sizes") / 8
            }
            Load::Mid(s, _) => 3 * points(2 * s + 1, Bound::Terms(s as u64)),
            Load::Batch(l, _) => {
                5 * points(
                    2 * l - 1,
                    Bound::Signed(128 + (usize::BITS - (l - 1).leading_zeros())),
                )
            }
            #[cfg(feature = "gpu")]
            Load::Cyclic(m) => 2 * m,
            Load::Chunk(l, s) => l + s,
        }
    }

    // Work in points on the 60-bit tier (`wide = 0`), compared against `pool_from64`:
    // 60-bit Product uses 2 primes (~3/2 * table_len for Mul, table_len for Sqr);
    // Mid/Batch use SpectrumPlan::table_len64 scaled by 3/2 and 5/2.
    fn work64(self) -> usize {
        let t64 = NTT_ONE.with_wide(Some(0));
        match self {
            Load::Mul(l, _) => 3 * Product::table_len(l, l, &t64).expect("60-bit product") / 2,
            Load::Sqr(l, _) => Product::table_len(l, l, &t64).expect("60-bit square"),
            Load::Mid(s, _) => {
                3 * SpectrumPlan::table_len64(2 * s + 1, Bound::Terms(s as u64))
                    .expect("60-bit mid")
                    / 2
            }
            Load::Batch(l, _) => {
                5 * SpectrumPlan::table_len64(
                    2 * l - 1,
                    Bound::Signed(128 + (usize::BITS - (l - 1).leading_zeros())),
                )
                .expect("60-bit batch")
                    / 2
            }
            #[cfg(feature = "gpu")]
            Load::Cyclic(m) => m,
            Load::Chunk(l, s) => l + s - 1,
        }
    }

    // Output coefficients checked by runtime GPU thresholds (`on_device` / `ntt_want_gpu_spec`).
    #[cfg(feature = "gpu")]
    pub(crate) fn coefs(self) -> usize {
        match self {
            Load::Mul(l, _) | Load::Sqr(l, _) | Load::Batch(l, _) => 2 * l - 1,
            Load::Mid(s, _) => 2 * s + 1,
            Load::Cyclic(m) => m,
            Load::Chunk(l, s) => l + s - 1,
        }
    }

    fn probe(self, pass: usize) -> Probe<'static> {
        let seed = |k: u64| match self {
            Load::Mul(l, _) | Load::Sqr(l, _) | Load::Mid(l, _) | Load::Batch(l, _) => {
                l as u64 * k + 1
            }
            #[cfg(feature = "gpu")]
            Load::Cyclic(l) => l as u64 * k + 1,
            Load::Chunk(l, s) => (l ^ s) as u64 * k + 1,
        };
        match self {
            Load::Mul(l, fixed) => {
                let (a, b, mut out) = (
                    pad(l, seed(3), pass),
                    pad(l, seed(5), pass),
                    pad(2 * l - 1, 7, pass),
                );
                Probe::new(self.name(), move || match fixed {
                    true => drop(black_box(ntt_entry_static::<N>(
                        black_box(&a),
                        black_box(&b),
                        &mut out,
                    ))),
                    false => drop(black_box(ntt_entry_dyn(
                        black_box(&a),
                        black_box(&b),
                        &mut out,
                    ))),
                })
            }
            Load::Sqr(l, fixed) => {
                let (a, mut out) = (pad(l, seed(3), pass), pad(2 * l - 1, 7, pass));
                Probe::new(self.name(), move || match fixed {
                    true => drop(black_box(ntt_sqr_entry_static::<N>(
                        black_box(&a),
                        &mut out,
                    ))),
                    false => drop(black_box(ntt_sqr_entry_dyn(black_box(&a), &mut out))),
                })
            }
            Load::Mid(s, fixed) => {
                let (long, short, mut out) = (
                    pad(2 * s - 1, seed(3), pass),
                    pad(s, seed(5), pass),
                    pad(s, 7, pass),
                );
                Probe::new(self.name(), move || match fixed {
                    true => drop(black_box(ntt_mid_mul_static::<N>(
                        black_box(&long),
                        black_box(&short),
                        &mut out,
                    ))),
                    false => drop(black_box(ntt_mid_mul_dyn(
                        black_box(&long),
                        black_box(&short),
                        &mut out,
                    ))),
                })
            }
            Load::Batch(l, fixed) => {
                let (a, b) = (pad(l, seed(3), pass), pad(l, seed(5), pass));
                let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(2 * l, 7 + k as u64, pass));
                let forms = triple();
                Probe::new(self.name(), move || {
                    let [x, y, z] = &mut outs;
                    match fixed {
                        true => drop(black_box(
                            ntt_batch_mul_static::<N, 2, 3>(black_box([&a, &b]), &forms, [x, y, z])
                                .unwrap(),
                        )),
                        false => drop(black_box(ntt_batch_mul_dyn(
                            black_box([&a, &b]),
                            &forms,
                            [x, y, z],
                        ))),
                    }
                })
            }
            #[cfg(feature = "gpu")]
            Load::Cyclic(m) => {
                let (a, mut out) = (pad(m, seed(3), pass), pad(m, 7, pass));
                Probe::new(self.name(), move || {
                    ntt_sqr_mod_bnm1_dyn(black_box(&a), &mut out);
                    black_box(out[0]);
                })
            }
            Load::Chunk(l, s) => {
                let (a, b, mut out) = (
                    pad(l, seed(3), pass),
                    pad(s, seed(5), pass),
                    pad(l + s - 1, 7, pass),
                );
                Probe::new(self.name(), move || {
                    black_box(ntt_entry_dyn(black_box(&a), black_box(&b), &mut out));
                })
            }
        }
    }
}

fn group_by(mut each: Vec<(usize, Load)>) -> Vec<(usize, Vec<Load>)> {
    each.sort_by_key(|l| l.0);
    let mut all: Vec<(usize, Vec<Load>)> = Vec::new();
    for (work, load) in each {
        match all.last_mut() {
            Some(last) if last.0 == work => last.1.push(load),
            _ => all.push((work, vec![load])),
        }
    }
    all
}

fn loads(per: f64) -> Vec<(usize, Vec<Load>)> {
    let each: Vec<(usize, Load)> = geo_to(96.0, per, 16384)
        .into_iter()
        .flat_map(|l| {
            [false, true].into_iter().flat_map(move |fixed| {
                [
                    Load::Mul(l, fixed),
                    Load::Sqr(l, fixed),
                    Load::Mid(l, fixed),
                    Load::Batch(l, fixed),
                ]
            })
        })
        .filter(|load| load.fits())
        .map(|load| (load.work32(), load))
        .collect();
    group_by(each)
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

fn row(v: Option<usize>) -> u64 {
    v.map_or(NEVER, |v| v as u64)
}

#[cfg(feature = "gpu")]
fn gpu_available() -> bool {
    SpectrumPlan::gpu32(64, Bound::Terms(1), &NTT_ONE).is_ok()
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    let width = rayon::current_num_threads();
    let preset = Tuning::preset(width);

    // Seed every knob in section `ntt` from the crate's preset for this pool width so anything
    // not swept stays clean and consistent.
    let from_row = |key: &'static str, v: u64| Tuned {
        key,
        value: Value::Int(v),
        evidence: format!("the crate's preset for {width} thread(s), not swept"),
    };
    keep(
        "ntt",
        &mut out,
        Tuned {
            key: "threads",
            value: Value::Int(width as u64),
            evidence: "the tune's pool".into(),
        },
    );
    keep(
        "ntt",
        &mut out,
        from_row("pool_from", row(preset.pool_from())),
    );
    keep(
        "ntt",
        &mut out,
        from_row("pool_from64", row(preset.pool_from64())),
    );
    keep(
        "ntt",
        &mut out,
        from_row("split_from", row(preset.split_from())),
    );
    keep(
        "ntt",
        &mut out,
        from_row("cut_light_least", preset.cut_light().least as u64),
    );
    keep(
        "ntt",
        &mut out,
        from_row("cut_light_count", preset.cut_light().count as u64),
    );
    keep(
        "ntt",
        &mut out,
        from_row("load_top_from", row(preset.load_top_from())),
    );
    keep(
        "ntt",
        &mut out,
        from_row("chunk_from", row(preset.chunk_from())),
    );
    keep("ntt", &mut out, from_row("wide", row(preset.wide())));
    keep("ntt", &mut out, from_row("trip", row(preset.trip())));
    keep("ntt", &mut out, from_row("device_from", NEVER));
    keep(
        "ntt",
        &mut out,
        from_row("device_group", preset.device_group() as u64),
    );
    keep(
        "ntt",
        &mut out,
        from_row("device_wide", row(preset.device_wide())),
    );
    keep(
        "ntt",
        &mut out,
        from_row("device_native64", preset.device_native64() as u64),
    );
    keep("ntt", &mut out, from_row("device_spec_from", NEVER));

    let per = level.fit_shapes(1) as f64;
    let all = loads(per);
    let never = Value::Int(NEVER);

    // 1. One-pass load fusion (`load_top_from`), on one thread across all loads (dyn + static).
    let picked: Vec<usize> = (0..all.len()).collect();
    let load_top = param_sweep(
        level,
        "ntt.load_top_from",
        &picked,
        &ints(&[2, 128, 256, 512, 1024, 2048, 4096, 16384, NEVER]),
        &|i, c, pass| {
            with_knob(
                "ntt.pool_from",
                &never,
                with_knob("ntt.load_top_from", c, probe(&all[i].1, pass)),
            )
        },
    );
    keep("ntt", &mut out, load_top);

    // 2. Overlap-add chunking (`chunk_from`) on lopsided dynamic products (l >= 4 s).
    let chunk_loads: Vec<Load> = [
        (8192usize, 1024usize),
        (16384, 1024),
        (16384, 2048),
        (32768, 2048),
    ]
    .into_iter()
    .map(|(l, s)| Load::Chunk(l, s))
    .collect();
    let chunk_idx: Vec<usize> = (0..chunk_loads.len()).collect();
    let chunk_from = param_sweep(
        level,
        "ntt.chunk_from",
        &chunk_idx,
        &ints(&[4096, 8192, 16384, 32768, 65536, NEVER]),
        &|i, c, pass| {
            with_knob(
                "ntt.pool_from",
                &never,
                with_knob("ntt.chunk_from", c, chunk_loads[i].probe(pass)),
            )
        },
    );
    keep("ntt", &mut out, chunk_from);

    if width > 1 {
        let dyn_all: Vec<(usize, Vec<Load>)> = all
            .into_iter()
            .map(|(work, loads)| {
                (
                    work,
                    loads.into_iter().filter(|l| !l.fixed()).collect::<Vec<_>>(),
                )
            })
            .filter(|(_, loads)| !loads.is_empty())
            .collect();

        // 3. 30-bit pool cutoff (`pool_from`), warm least-mean-loss.
        let works: Vec<usize> = dyn_all.iter().map(|l| l.0).collect();
        let at = |w: usize| &dyn_all[works.binary_search(&w).expect("sweep work")].1;
        let floor = cutoff_sweep_whole(level, "ntt.pool_from", &works, 1, &|w, pass| {
            [NEVER, 0].map(|from| with_knob("ntt.pool_from", &Value::Int(from), probe(at(w), pass)))
        });
        let floor = map_roof_never(
            floor,
            *works.last().unwrap_or(&0),
            NEVER,
            "; mapped past top to NEVER",
        );
        keep("ntt", &mut out, floor);

        // 4. Pool cuts (`split_from`, `cut_light_least`, `cut_light_count`) on calls that reach the pool.
        let from = crate::tuning::k::ntt::pool_from();
        let pooled: Vec<usize> = (0..dyn_all.len())
            .filter(|&i| dyn_all[i].0 >= from)
            .collect();
        if !pooled.is_empty() {
            let sweeps: [(&'static str, &[u64]); 3] = [
                ("ntt.split_from", &[256, 1024, 4096, 16384, 65536, NEVER]),
                ("ntt.cut_light_least", &[256, 1024, 4096, 16384, 65536]),
                ("ntt.cut_light_count", &[1, 2, 4, 8, 16]),
            ];
            for (path, values) in sweeps {
                let t = param_sweep(level, path, &pooled, &ints(values), &|i, c, pass| {
                    with_knob(path, c, probe(&dyn_all[i].1, pass))
                });
                keep("ntt", &mut out, t);
            }
        }

        // 5. 60-bit pool cutoff (`pool_from64`), forcing 60-bit via `wide = 0`, warm least-mean-loss.
        let all64 = group_by(
            geo_to(256.0, per, 16384)
                .into_iter()
                .flat_map(|l| [Load::Mul(l, false), Load::Sqr(l, false)])
                .map(|load| (load.work64(), load))
                .collect(),
        );
        let works64: Vec<usize> = all64.iter().map(|l| l.0).collect();
        let at64 = |w: usize| &all64[works64.binary_search(&w).expect("64-bit work")].1;
        let floor64 = cutoff_sweep_whole(level, "ntt.pool_from64", &works64, 1, &|w, pass| {
            [NEVER, 0].map(|from| {
                with_knob(
                    "ntt.wide",
                    &Value::Int(0),
                    with_knob("ntt.pool_from64", &Value::Int(from), probe(at64(w), pass)),
                )
            })
        });
        let floor64 = map_roof_never(
            floor64,
            *works64.last().unwrap_or(&0),
            NEVER,
            "; mapped past top to NEVER",
        );
        keep("ntt", &mut out, floor64);

        // 6. Thorough-only 60-bit `trip` and `wide` sweeps (capped to avoid excessive memory).
        if matches!(level, Level::Thorough) {
            let trip_loads = [
                Load::Mul(4096, false),
                Load::Sqr(8192, false),
                Load::Mul(16384, false),
            ];
            let trip_idx: Vec<usize> = (0..trip_loads.len()).collect();
            let trip = param_sweep(
                level,
                "ntt.trip",
                &trip_idx,
                &ints(&[16, 32, 64, 128, 256, NEVER]),
                &|i, c, pass| {
                    with_knob(
                        "ntt.wide",
                        &Value::Int(0),
                        with_knob("ntt.trip", c, trip_loads[i].probe(pass)),
                    )
                },
            );
            keep("ntt", &mut out, trip);

            // Include `Sqr(131072)` (`coefs = 262143`) so `wide = 131072` vs `NEVER` actually differs.
            let wide_loads = [
                Load::Mul(16384, false),
                Load::Sqr(32768, false),
                Load::Mul(65536, false),
                Load::Sqr(131072, false),
            ];
            let wide_idx: Vec<usize> = (0..wide_loads.len()).collect();
            let wide = param_sweep(
                level,
                "ntt.wide",
                &wide_idx,
                &ints(&[16384, 32768, 65536, 131072, NEVER]),
                &|i, c, pass| with_knob("ntt.wide", c, wide_loads[i].probe(pass)),
            );
            keep("ntt", &mut out, wide);
        }
    }

    // 7. Optional GPU tuning (`--features gpu`), probing availability via public `SpectrumPlan::gpu32`.
    #[cfg(feature = "gpu")]
    {
        if !gpu_available() {
            eprintln!("  ntt GPU: no wgpu adapter available; leaving device_from and device_spec_from disabled");
        } else {
            // Warm up 30-bit and 60-bit GPU shader pipelines before timing so cold compilation
            // doesn't perturb `device_group` or `device_wide`.
            for &dw in &[NEVER, 0] {
                let mut p = with_knob(
                    "ntt.device_from",
                    &Value::Int(0),
                    with_knob(
                        "ntt.device_wide",
                        &Value::Int(dw),
                        Load::Mul(4096, false).probe(0),
                    ),
                );
                (p.run)();
            }
            // Lengths 65535, 131071, 327679 cross all `device_wide` candidates (1<<14, 1<<16, 1<<18).
            let gpu_shape_loads = [
                Load::Mul(32768, false),
                Load::Sqr(65536, false),
                Load::Mul(163840, false),
            ];
            let gpu_idx: Vec<usize> = (0..gpu_shape_loads.len()).collect();

            // 7a. `device_group` (30-bit workgroup size).
            let dg = param_sweep(
                level,
                "ntt.device_group",
                &gpu_idx,
                &ints(&[64, 128, 256]),
                &|i, c, pass| {
                    with_knob(
                        "ntt.device_from",
                        &Value::Int(0),
                        with_knob(
                            "ntt.device_wide",
                            &never,
                            with_knob("ntt.device_group", c, gpu_shape_loads[i].probe(pass)),
                        ),
                    )
                },
            );
            keep("ntt", &mut out, dg);

            // 7b. `device_native64` (60-bit u64 vs u32-pair GPU kernels).
            let dn64 = param_sweep(
                level,
                "ntt.device_native64",
                &gpu_idx,
                &ints(&[0, 1]),
                &|i, c, pass| {
                    with_knob(
                        "ntt.device_from",
                        &Value::Int(0),
                        with_knob(
                            "ntt.device_wide",
                            &Value::Int(0),
                            with_knob("ntt.device_native64", c, gpu_shape_loads[i].probe(pass)),
                        ),
                    )
                },
            );
            keep("ntt", &mut out, dn64);

            // 7c. `device_wide` (30-bit vs 60-bit GPU crossover).
            let dw = param_sweep(
                level,
                "ntt.device_wide",
                &gpu_idx,
                &ints(&[1 << 14, 1 << 16, 1 << 18, NEVER]),
                &|i, c, pass| {
                    with_knob(
                        "ntt.device_from",
                        &Value::Int(0),
                        with_knob("ntt.device_wide", c, gpu_shape_loads[i].probe(pass)),
                    )
                },
            );
            keep("ntt", &mut out, dw);

            let map_gpu_over_top = |t: Tuned, top: usize| -> Tuned {
                map_roof_never(
                    t,
                    top,
                    NEVER,
                    "; GPU never won in sweep range; mapped to NEVER",
                )
            };

            // 7d. `device_from` (CPU vs GPU crossover for `Product` in coefficients).
            let gpu_prod_groups = group_by(
                geo_to(2048.0, per, 65536)
                    .into_iter()
                    .flat_map(|l| [Load::Mul(l, false), Load::Sqr(l, false)])
                    .map(|load| (load.coefs(), load))
                    .collect(),
            );
            let prod_coefs: Vec<usize> = gpu_prod_groups.iter().map(|g| g.0).collect();
            let at_gp = |c: usize| &gpu_prod_groups[prod_coefs.binary_search(&c).unwrap()].1;
            let zero_h = |_: usize, _: usize| 0.0;
            let df = roof_sweep_whole(
                level,
                "ntt.device_from",
                &prod_coefs,
                &["cpu vs gpu"],
                &zero_h,
                &|c, _, pass| {
                    [NEVER, 0].map(|from| {
                        with_knob("ntt.device_from", &Value::Int(from), probe(at_gp(c), pass))
                    })
                },
            );
            let df = map_gpu_over_top(df, *prod_coefs.last().unwrap_or(&0));
            keep("ntt", &mut out, df);

            // 7e. `device_spec_from` (CPU vs GPU crossover for mid, batch, cyclic).
            let gpu_spec_groups = group_by(
                geo_to(2048.0, per, 131_072)
                    .into_iter()
                    .flat_map(|l| {
                        let mut v = vec![Load::Mid(l, false), Load::Batch(l, false)];
                        if let Ok(m) = Convolution::cyclic_len32(l) {
                            v.push(Load::Cyclic(m));
                        }
                        v
                    })
                    .map(|load| (load.coefs(), load))
                    .collect(),
            );
            let spec_coefs: Vec<usize> = gpu_spec_groups.iter().map(|g| g.0).collect();
            let at_gs = |c: usize| &gpu_spec_groups[spec_coefs.binary_search(&c).unwrap()].1;
            let dsf = roof_sweep_whole(
                level,
                "ntt.device_spec_from",
                &spec_coefs,
                &["cpu vs gpu"],
                &zero_h,
                &|c, _, pass| {
                    [NEVER, 0].map(|from| {
                        with_knob(
                            "ntt.device_spec_from",
                            &Value::Int(from),
                            probe(at_gs(c), pass),
                        )
                    })
                },
            );
            let dsf = map_gpu_over_top(dsf, *spec_coefs.last().unwrap_or(&0));
            keep("ntt", &mut out, dsf);
        }
    }

    out
}
