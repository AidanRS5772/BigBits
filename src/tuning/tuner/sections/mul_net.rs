//! Dynamic and static product/square pick networks (`mul_pick.net` and `mul_static_pick.net`):
//! 5-way dispatch among School, Karatsuba, Toom-3, FFT, and NTT past `mul.kara` /
//! `mul.sqr_small`.

use crate::tuning::dims;
use crate::tuning::tuner::council::{self, Cand, Run, Stack, Trained};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{on_big_stack, pad, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::utils::mul::{
    dyn_dispatch_at, dyn_sqr_dispatch_at, fft_entry_dyn, fft_entry_static, fft_sqr_entry_dyn,
    fft_sqr_entry_static, karatsuba_entry_dyn, karatsuba_entry_static, karatsuba_sqr_entry_dyn,
    karatsuba_sqr_entry_static, mul_buf, mul_net_inputs, mul_net_pool, mul_static_net_inputs,
    mul_static_ways, mul_ways, ntt_entry_dyn, ntt_entry_static, ntt_sqr_entry_dyn,
    ntt_sqr_entry_static, school_at, sqr_buf, static_dispatch_at, static_sqr_dispatch_at,
    toom_3_entry_dyn_at, toom_3_entry_static_at, toom_3_sqr_entry_dyn, toom_3_sqr_entry_static,
    MulDynDispatch, MulPickKnobs, MulStaticPickKnobs, StaticDispatch, MUL_NET_GROUPS,
    MUL_NET_INPUTS, MUL_STATIC_NET_GROUPS, MUL_STATIC_NET_INPUTS, MUL_STATIC_WAYS, MUL_WAYS,
};
use crate::utils::net::plog2;
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;

const K: usize = 5;
const DYN_TOP: f64 = if crate::utils::GPU_ENABLED {
    262_144.0
} else {
    131_072.0
};
const STATIC_TOP: f64 = 8192.0;
const DRAWN: (usize, usize) = (6000, 1500);

type Shape = (usize, usize, bool);

fn label((l, s, sqr): Shape) -> String {
    if sqr {
        format!("sqr {l}")
    } else {
        format!("{l}x{s}")
    }
}

fn range<const STATIC: bool>(level: Level) -> f64 {
    if STATIC {
        match level {
            Level::Quick => 2048.0,
            Level::Normal => 4096.0,
            Level::Thorough => STATIC_TOP,
        }
    } else {
        match level {
            Level::Quick => 8192.0,
            Level::Normal => 32_768.0,
            Level::Thorough => DYN_TOP,
        }
    }
}

fn points(start: usize, n: usize, top: f64, l_cap: usize) -> Vec<Shape> {
    let sqr_n = n / 4;
    let mul_n = n - sqr_n;
    let mut out = Vec::with_capacity(n);
    for (s, r) in scatter(start, mul_n, (16.0, top), (1.0, 32.0)) {
        let s = s.round() as usize;
        let l = ((s as f64 * r).round() as usize).max(s);
        if l <= l_cap && s >= 4 {
            out.push((l, s, false));
        }
    }
    for (s, _) in scatter(start + 70_000, sqr_n, (16.0, top), (1.0, 2.0)) {
        let s = s.round() as usize;
        if s <= l_cap && s >= 4 {
            out.push((s, s, true));
        }
    }
    out
}

fn mul_probe(
    (l, s, sqr): Shape,
    name: &'static str,
    pass: usize,
    mut run_sqr: impl FnMut(&[u64], &mut [u64]) -> u64 + 'static,
    mut run_mul: impl FnMut(&[u64], &[u64], &mut [u64]) -> u64 + 'static,
) -> Probe<'static> {
    if sqr {
        let a = pad(l, l as u64 * 61, pass);
        let mut o = pad(2 * l - 1, 23, pass);
        Probe::new(name, move || {
            black_box(run_sqr(black_box(&a), &mut o));
        })
    } else {
        let (a, b) = (pad(l, l as u64 * 53, pass), pad(s, s as u64 * 59, pass));
        let mut o = pad(l + s - 1, 19, pass);
        Probe::new(name, move || {
            black_box(run_mul(black_box(&a), black_box(&b), &mut o));
        })
    }
}

fn dyn_way(at: Shape, k: usize, kn: &MulPickKnobs, pass: usize) -> Probe<'static> {
    let leaf = kn.toom3_leaf;
    mul_probe(
        at,
        "mul_dyn",
        pass,
        move |a, o| match k {
            0 => sqr_buf(a, o),
            1 => karatsuba_sqr_entry_dyn(a, o),
            2 => toom_3_sqr_entry_dyn(a, o),
            3 => fft_sqr_entry_dyn(a, o),
            _ => ntt_sqr_entry_dyn(a, o),
        },
        move |a, b, o| match k {
            0 => mul_buf(a, b, o),
            1 => karatsuba_entry_dyn(a, b, o),
            2 => toom_3_entry_dyn_at(a, b, o, leaf),
            3 => fft_entry_dyn(a, b, o),
            _ => ntt_entry_dyn(a, b, o),
        },
    )
}

fn run_static_way<const N: usize>(at: Shape, k: usize, leaf: usize, pass: usize) -> Probe<'static> {
    mul_probe(
        at,
        "mul_static",
        pass,
        move |a, o| match k {
            0 => sqr_buf(a, o),
            1 => karatsuba_sqr_entry_static::<N>(a, o),
            2 => toom_3_sqr_entry_static::<N>(a, o),
            3 => fft_sqr_entry_static::<N>(a, o),
            _ => ntt_sqr_entry_static::<N>(a, o),
        },
        move |a, b, o| match k {
            0 => mul_buf(a, b, o),
            1 => karatsuba_entry_static::<N>(a, b, o),
            2 => toom_3_entry_static_at::<N>(a, b, o, leaf),
            3 => fft_entry_static::<N>(a, b, o),
            _ => ntt_entry_static::<N>(a, b, o),
        },
    )
}

fn static_way(
    at @ (l, s, sqr): Shape,
    k: usize,
    kn: &MulStaticPickKnobs,
    pass: usize,
) -> Probe<'static> {
    let leaf = if sqr {
        kn.toom3_sqr_leaf
    } else {
        kn.toom3_leaf
    };
    let need = l + s;
    if need <= 1024 {
        run_static_way::<1024>(at, k, leaf, pass)
    } else if need <= 2048 {
        run_static_way::<2048>(at, k, leaf, pass)
    } else if need <= 4096 {
        run_static_way::<4096>(at, k, leaf, pass)
    } else if need <= 8192 {
        run_static_way::<8192>(at, k, leaf, pass)
    } else {
        run_static_way::<16384>(at, k, leaf, pass)
    }
}

fn dyn_way_index(d: MulDynDispatch) -> usize {
    MUL_WAYS.iter().position(|&w| w == d).unwrap_or(0)
}

fn static_way_index(d: StaticDispatch) -> usize {
    MUL_STATIC_WAYS.iter().position(|&w| w == d).unwrap_or(0)
}

// O(l*s) schoolbook is far beyond HOPELESS here; charge a finite hopeless floor without probing.
fn school_floor((l, s, _): Shape, k: usize) -> Option<f64> {
    (k == 0 && (l as u64) * (s as u64) > 150_000).then_some((l as f64) * (s as f64))
}

pub(crate) struct MulStack<const STATIC: bool>;

impl<const STATIC: bool> Stack for MulStack<STATIC> {
    type Id = Shape;
    const WHAT: &'static str = if STATIC {
        "the static product/square pick network"
    } else {
        "the dynamic product/square pick network"
    };
    const TAG: &'static str = if STATIC {
        "mul_static pick network"
    } else {
        "mul pick network"
    };
    const DUMP: &'static str = if STATIC { "mul_static" } else { "mul" };
    const WAYS: &'static [&'static str] = &["ns_school", "ns_kara", "ns_toom3", "ns_fft", "ns_ntt"];
    const SIZE: (&'static str, &'static str) = ("operand lengths", "longer operand");
    const SPAN: (f64, f64) = (16.0, if STATIC { STATIC_TOP } else { DYN_TOP });
    const SHAPES: &'static str = if STATIC {
        "static products and squares"
    } else {
        "products and squares"
    };
    const HIDDEN: usize = if STATIC {
        dims::mul_static_pick::NET_HIDDEN
    } else {
        dims::mul_pick::NET_HIDDEN
    };
    const OUTPUTS: usize = if STATIC {
        dims::mul_static_pick::NET_OUT
    } else {
        dims::mul_pick::NET_OUT
    };
    const THREADS: Option<usize> = if STATIC {
        None
    } else {
        Some(dims::mul_pick::NET_IN - 1)
    };

    fn inputs() -> &'static [&'static str] {
        if STATIC {
            &MUL_STATIC_NET_INPUTS
        } else {
            &MUL_NET_INPUTS
        }
    }

    fn groups() -> &'static [(&'static str, usize)] {
        if STATIC {
            &MUL_STATIC_NET_GROUPS
        } else {
            &MUL_NET_GROUPS
        }
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range::<STATIC>(level);
        let kind = if STATIC {
            "static operands"
        } else {
            "operands"
        };
        (format!("{kind} of 16 to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Shape>> {
        let top = range::<STATIC>(level);
        let span_top = Self::SPAN.1;
        let cap = span_top as usize;
        let mut seen: HashSet<String> = if unseen {
            points(0, DRAWN.0, span_top, cap)
                .into_iter()
                .map(label)
                .collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen {
            (UNSEEN, DRAWN.1)
        } else {
            (0, DRAWN.0)
        };
        let (dyn_kn, stat_kn) = (MulPickKnobs::read(), MulStaticPickKnobs::read());
        let (kara, sqr_small) = if STATIC {
            (stat_kn.kara, stat_kn.sqr_small)
        } else {
            (dyn_kn.kara, dyn_kn.sqr_small)
        };
        let mut out = Vec::new();
        for at @ (l, s, sqr) in points(start, n, span_top, cap) {
            let eligible = if sqr {
                crate::tuning::table::pick1(sqr_small, l as u64) == 3
            } else {
                !school_at(kara, l, s)
            };
            if !eligible || (STATIC && l + s > 16_384) || !seen.insert(label(at)) {
                continue;
            }
            let (x, can, pool) = if STATIC {
                (
                    mul_static_net_inputs(l, s, sqr, &stat_kn).to_vec(),
                    mul_static_ways(l, s, sqr, &stat_kn).to_vec(),
                    false,
                )
            } else {
                (
                    mul_net_inputs(l, s, sqr, &dyn_kn, rayon::current_num_threads).to_vec(),
                    mul_ways(l, s, sqr, &dyn_kn).to_vec(),
                    mul_net_pool(l, s, &dyn_kn),
                )
            };
            out.push(Cand {
                id: at,
                name: label(at),
                x,
                can,
                size: l as f64,
                inside: l as f64 <= top,
                pool,
            });
        }
        out
    }

    fn time_here(&self, level: Level, shapes: &[(Shape, Vec<bool>)], _entry: bool) -> Vec<Run> {
        if STATIC {
            let owned = shapes.to_vec();
            on_big_stack("static-mul-tuner", move || {
                let kn = MulStaticPickKnobs::read();
                council::time_ways(
                    level,
                    K,
                    &owned,
                    |_, _| (),
                    |at, _, k| school_floor(at, k),
                    |(l, s, sqr), _| {
                        static_way_index(if sqr {
                            static_sqr_dispatch_at(l, &kn)
                        } else {
                            static_dispatch_at(l, s, &kn)
                        })
                    },
                    |_, _, _| None,
                    |at, _, k, pass| static_way(at, k, &kn, pass),
                )
            })
        } else {
            let kn = MulPickKnobs::read();
            council::time_ways(
                level,
                K,
                shapes,
                |_, _| (),
                |at, _, k| school_floor(at, k),
                |(l, s, sqr), _| {
                    dyn_way_index(if sqr {
                        dyn_sqr_dispatch_at(l, &kn)
                    } else {
                        dyn_dispatch_at(l, s, &kn)
                    })
                },
                |_, _, _| None,
                |at, _, k, pass| dyn_way(at, k, &kn, pass),
            )
        }
    }

    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    fn own(t: f64, _: f64) -> f64 {
        t
    }

    fn threads_input(c: &Cand<Shape>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }

    fn adjust_inputs(c: &Cand<Shape>, x: &mut [f32], threads: usize) {
        council::adjust_gpu_inputs::<Self>(c, x, threads);
    }
}

pub fn tune(level: Level) -> Vec<Tuned> {
    council::tune_net(&MulStack::<false>, level, "mul_pick", "net")
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&MulStack::<false>, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MulStack::<false>, level, path)
}

pub fn tune_static(level: Level) -> Vec<Tuned> {
    council::tune_net(&MulStack::<true>, level, "mul_static_pick", "net")
}

pub fn report_static(
    level: Level,
    analyze: bool,
    timings: Option<&Path>,
) -> Result<Trained, String> {
    council::report(&MulStack::<true>, level, analyze, timings)
}

pub fn collect_static(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MulStack::<true>, level, path)
}
