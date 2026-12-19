//! Dynamic and static product/square pick networks (`mul_pick.net` and `mul_static_pick.net`):
//! 5-way dispatch among School, Karatsuba, Toom-3, FFT, and NTT past `mul.kara` /
//! `mul.sqr_small`.

use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{pad, time_fit, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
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

fn dyn_range(level: Level) -> f64 {
    match level {
        Level::Quick => 8192.0,
        Level::Normal => 32_768.0,
        Level::Thorough => DYN_TOP,
    }
}

fn static_range(level: Level) -> f64 {
    match level {
        Level::Quick => 2048.0,
        Level::Normal => 4096.0,
        Level::Thorough => STATIC_TOP,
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

fn dyn_way((l, s, sqr): Shape, k: usize, kn: &MulPickKnobs, pass: usize) -> Probe<'static> {
    let leaf = kn.toom3_leaf;
    if sqr {
        let a = pad(l, l as u64 * 61, pass);
        let mut o = pad(2 * l - 1, 23, pass);
        Probe::new("mul_dyn", move || {
            let top = match k {
                0 => sqr_buf(black_box(&a), &mut o),
                1 => karatsuba_sqr_entry_dyn(black_box(&a), &mut o),
                2 => toom_3_sqr_entry_dyn(black_box(&a), &mut o),
                3 => fft_sqr_entry_dyn(black_box(&a), &mut o),
                _ => ntt_sqr_entry_dyn(black_box(&a), &mut o),
            };
            black_box(top);
        })
    } else {
        let (a, b) = (pad(l, l as u64 * 53, pass), pad(s, s as u64 * 59, pass));
        let mut o = pad(l + s - 1, 19, pass);
        Probe::new("mul_dyn", move || {
            let top = match k {
                0 => mul_buf(black_box(&a), black_box(&b), &mut o),
                1 => karatsuba_entry_dyn(black_box(&a), black_box(&b), &mut o),
                2 => toom_3_entry_dyn_at(black_box(&a), black_box(&b), &mut o, leaf),
                3 => fft_entry_dyn(black_box(&a), black_box(&b), &mut o),
                _ => ntt_entry_dyn(black_box(&a), black_box(&b), &mut o),
            };
            black_box(top);
        })
    }
}

fn dyn_way_index(d: MulDynDispatch) -> usize {
    MUL_WAYS.iter().position(|&w| w == d).unwrap_or(0)
}

fn static_way_index(d: StaticDispatch) -> usize {
    MUL_STATIC_WAYS.iter().position(|&w| w == d).unwrap_or(0)
}

fn run_static_way<const N: usize>(
    (l, s, sqr): Shape,
    k: usize,
    leaf: usize,
    pass: usize,
) -> Probe<'static> {
    if sqr {
        let a = pad(l, l as u64 * 61, pass);
        let mut o = pad(2 * l - 1, 23, pass);
        Probe::new("mul_static", move || {
            let top = match k {
                0 => sqr_buf(black_box(&a), &mut o),
                1 => karatsuba_sqr_entry_static::<N>(black_box(&a), &mut o),
                2 => toom_3_sqr_entry_static::<N>(black_box(&a), &mut o),
                3 => fft_sqr_entry_static::<N>(black_box(&a), &mut o),
                _ => ntt_sqr_entry_static::<N>(black_box(&a), &mut o),
            };
            black_box(top);
        })
    } else {
        let (a, b) = (pad(l, l as u64 * 53, pass), pad(s, s as u64 * 59, pass));
        let mut o = pad(l + s - 1, 19, pass);
        Probe::new("mul_static", move || {
            let top = match k {
                0 => mul_buf(black_box(&a), black_box(&b), &mut o),
                1 => karatsuba_entry_static::<N>(black_box(&a), black_box(&b), &mut o),
                2 => toom_3_entry_static_at::<N>(black_box(&a), black_box(&b), &mut o, leaf),
                3 => fft_entry_static::<N>(black_box(&a), black_box(&b), &mut o),
                _ => ntt_entry_static::<N>(black_box(&a), black_box(&b), &mut o),
            };
            black_box(top);
        })
    }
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

struct MulStack;

impl Stack for MulStack {
    type Id = Shape;
    const WHAT: &'static str = "the dynamic product/square pick network";
    const TAG: &'static str = "mul pick network";
    const DUMP: &'static str = "mul";
    const WAYS: &'static [&'static str] = &["ns_school", "ns_kara", "ns_toom3", "ns_fft", "ns_ntt"];
    const SIZE: (&'static str, &'static str) = ("operand lengths", "longer operand");
    const SPAN: (f64, f64) = (16.0, DYN_TOP);
    const SHAPES: &'static str = "products and squares";
    const HIDDEN: usize = crate::tuning::schema::MUL_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::MUL_NET.2 as usize;
    const THREADS: Option<usize> = Some(MUL_NET_INPUTS.len() - 1);

    fn inputs() -> &'static [&'static str] {
        &MUL_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &MUL_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = dyn_range(level);
        (format!("operands of 16 to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Shape>> {
        let (top, kn) = (dyn_range(level), MulPickKnobs::read());
        let cap = DYN_TOP as usize;
        let mut seen: HashSet<String> = if unseen {
            points(0, DRAWN.0, DYN_TOP, cap)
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
        let mut out = Vec::new();
        for at @ (l, s, sqr) in points(start, n, DYN_TOP, cap) {
            let eligible = if sqr {
                crate::tuning::table::pick1(kn.sqr_small, l as u64) == 3
            } else {
                !school_at(kn.kara, l, s)
            };
            if !eligible || !seen.insert(label(at)) {
                continue;
            }
            let x = mul_net_inputs(l, s, sqr, &kn, rayon::current_num_threads).to_vec();
            let can = mul_ways(l, s, sqr, &kn).to_vec();
            let pool = mul_net_pool(l, s, &kn);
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
        let kn = MulPickKnobs::read();
        let (mut runs, mut keep_w) = (
            Vec::with_capacity(shapes.len()),
            Vec::with_capacity(shapes.len()),
        );
        for (at, can) in shapes {
            let at @ (l, s, sqr) = *at;
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> = Vec::new();
            for k in 0..K {
                if !can[k] {
                    continue;
                }
                if k == 0 && (l as u64) * (s as u64) > 150_000 {
                    // O(l*s) schoolbook is far beyond HOPELESS here; charge a finite hopeless floor.
                    ns[0] = (l as f64) * (s as f64);
                    continue;
                }
                probes.push((k, dyn_way(at, k, &kn, 0)));
            }
            for (k, p) in probes.iter_mut() {
                ns[*k] = once(p);
            }
            let least = |ns: &[f64; K]| {
                ns.iter()
                    .copied()
                    .filter(|t| t.is_finite())
                    .fold(f64::INFINITY, f64::min)
            };
            let first = least(&ns);
            for (k, p) in probes.iter_mut() {
                if ns[*k] > HOPELESS * first {
                    ns[*k] = ns[*k].min(once(p));
                }
            }
            let best = least(&ns);
            keep_w.push([0, 1, 2, 3, 4].map(|k| can[k] && ns[k] <= HOPELESS * best));
            let live_alg = if sqr {
                dyn_sqr_dispatch_at(l, &kn)
            } else {
                dyn_dispatch_at(l, s, &kn)
            };
            runs.push(Run {
                ns: ns.to_vec(),
                pass: [ns.to_vec(), ns.to_vec()],
                entry: 0.0,
                live: dyn_way_index(live_alg),
            });
        }
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for (&(at, _), want) in shapes.iter().zip(&keep_w) {
                probes.extend(
                    (0..K)
                        .filter(|&k| want[k])
                        .map(|k| dyn_way(at, k, &kn, pass)),
                );
            }
            probes
        });
        let mut i = 0;
        for (run, want) in runs.iter_mut().zip(&keep_w) {
            for k in (0..K).filter(|&k| want[k]) {
                (run.ns[k], run.pass[0][k], run.pass[1][k]) =
                    (timed.ns[i], timed.passes[0][i], timed.passes[1][i]);
                i += 1;
            }
        }
        runs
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
        if let Some(at) = Self::THREADS {
            x[at] = Self::threads_input(c, threads);
        }
        if let Some(g) = Self::inputs().iter().position(|&n| n == "gpu_can") {
            if !c.pool || threads != crate::utils::NttKnobs::read().threads {
                x[g] = 0.0;
            }
        }
    }
}

struct MulStaticStack;

impl Stack for MulStaticStack {
    type Id = Shape;
    const WHAT: &'static str = "the static product/square pick network";
    const TAG: &'static str = "mul_static pick network";
    const DUMP: &'static str = "mul_static";
    const WAYS: &'static [&'static str] = &["ns_school", "ns_kara", "ns_toom3", "ns_fft", "ns_ntt"];
    const SIZE: (&'static str, &'static str) = ("operand lengths", "longer operand");
    const SPAN: (f64, f64) = (16.0, STATIC_TOP);
    const SHAPES: &'static str = "static products and squares";
    const HIDDEN: usize = crate::tuning::schema::MUL_STATIC_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::MUL_STATIC_NET.2 as usize;
    const THREADS: Option<usize> = None;

    fn inputs() -> &'static [&'static str] {
        &MUL_STATIC_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &MUL_STATIC_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = static_range(level);
        (format!("static operands of 16 to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<Shape>> {
        let (top, kn) = (static_range(level), MulStaticPickKnobs::read());
        let cap = STATIC_TOP as usize;
        let mut seen: HashSet<String> = if unseen {
            points(0, DRAWN.0, STATIC_TOP, cap)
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
        let mut out = Vec::new();
        for at @ (l, s, sqr) in points(start, n, STATIC_TOP, cap) {
            let eligible = if sqr {
                crate::tuning::table::pick1(kn.sqr_small, l as u64) == 3
            } else {
                !school_at(kn.kara, l, s)
            };
            if !eligible || l + s > 16_384 || !seen.insert(label(at)) {
                continue;
            }
            out.push(Cand {
                id: at,
                name: label(at),
                x: mul_static_net_inputs(l, s, sqr, &kn).to_vec(),
                can: mul_static_ways(l, s, sqr, &kn).to_vec(),
                size: l as f64,
                inside: l as f64 <= top,
                pool: false,
            });
        }
        out
    }

    fn time_here(&self, level: Level, shapes: &[(Shape, Vec<bool>)], _entry: bool) -> Vec<Run> {
        let shapes_owned: Vec<(Shape, Vec<bool>)> = shapes.to_vec();
        crate::tuning::tuner::measure::on_big_stack("static-mul-tuner", move || {
            let kn = MulStaticPickKnobs::read();
            let (mut runs, mut keep_w) = (
                Vec::with_capacity(shapes_owned.len()),
                Vec::with_capacity(shapes_owned.len()),
            );
            for (at, can) in &shapes_owned {
                let at @ (l, s, sqr) = *at;
                let mut ns = [f64::NAN; K];
                let mut probes: Vec<(usize, Probe)> = Vec::new();
                for k in 0..K {
                    if !can[k] {
                        continue;
                    }
                    if k == 0 && (l as u64) * (s as u64) > 150_000 {
                        ns[0] = (l as f64) * (s as f64);
                        continue;
                    }
                    probes.push((k, static_way(at, k, &kn, 0)));
                }
                for (k, p) in probes.iter_mut() {
                    ns[*k] = once(p);
                }
                let least = |ns: &[f64; K]| {
                    ns.iter()
                        .copied()
                        .filter(|t| t.is_finite())
                        .fold(f64::INFINITY, f64::min)
                };
                let first = least(&ns);
                for (k, p) in probes.iter_mut() {
                    if ns[*k] > HOPELESS * first {
                        ns[*k] = ns[*k].min(once(p));
                    }
                }
                let best = least(&ns);
                keep_w.push([0, 1, 2, 3, 4].map(|k| can[k] && ns[k] <= HOPELESS * best));
                let live_alg = if sqr {
                    static_sqr_dispatch_at(l, &kn)
                } else {
                    static_dispatch_at(l, s, &kn)
                };
                runs.push(Run {
                    ns: ns.to_vec(),
                    pass: [ns.to_vec(), ns.to_vec()],
                    entry: 0.0,
                    live: static_way_index(live_alg),
                });
            }
            let timed = time_fit(level, |pass| {
                let mut probes = Vec::new();
                for (&(at, _), want) in shapes_owned.iter().zip(&keep_w) {
                    probes.extend(
                        (0..K)
                            .filter(|&k| want[k])
                            .map(|k| static_way(at, k, &kn, pass)),
                    );
                }
                probes
            });
            let mut i = 0;
            for (run, want) in runs.iter_mut().zip(&keep_w) {
                for k in (0..K).filter(|&k| want[k]) {
                    (run.ns[k], run.pass[0][k], run.pass[1][k]) =
                        (timed.ns[i], timed.passes[0][i], timed.passes[1][i]);
                    i += 1;
                }
            }
            runs
        })
    }

    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    fn own(t: f64, _: f64) -> f64 {
        t
    }
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(level, false, None) {
        Ok(t) => keep(
            "mul_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("mul_pick network: {e}"),
    }
    out
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&MulStack, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MulStack, level, path)
}

pub fn tune_static(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report_static(level, false, None) {
        Ok(t) => keep(
            "mul_static_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("mul_static_pick network: {e}"),
    }
    out
}

pub fn report_static(
    level: Level,
    analyze: bool,
    timings: Option<&Path>,
) -> Result<Trained, String> {
    council::report(&MulStaticStack, level, analyze, timings)
}

pub fn collect_static(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MulStaticStack, level, path)
}
