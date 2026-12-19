//! Dynamic and static middle-product pick networks (`mid_pick.net` and `mid_static_pick.net`):
//! 3-way dispatch among School, FFT, and NTT from `mul.mid_floor` / `mul.mid_static_floor`.

use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{pad, time_fit, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
use crate::utils::mul::{
    dyn_mid_pick_at, fft_mid_mul_dyn, fft_mid_mul_static, mid_mul_buf, mid_net_inputs,
    mid_net_pool, mid_static_net_inputs, mid_static_pick_at, mid_static_ways, mid_ways,
    ntt_mid_mul_dyn, ntt_mid_mul_static, MidPick, MidPickKnobs, MidStaticPickKnobs, MID_NET_GROUPS,
    MID_NET_INPUTS, MID_STATIC_NET_GROUPS, MID_STATIC_NET_INPUTS, MID_WAYS,
};
use crate::utils::net::plog2;
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;

const K: usize = 3;
const DYN_TOP: f64 = 32_768.0;
const STATIC_NS: [usize; 6] = [256, 512, 1024, 2048, 4096, 8192];
const STATIC_TOP: f64 = 4096.0;

fn dyn_range(level: Level) -> f64 {
    match level {
        Level::Quick => 4096.0,
        Level::Normal => 12_288.0,
        Level::Thorough => DYN_TOP,
    }
}

fn static_range(level: Level) -> f64 {
    match level {
        Level::Quick => 1024.0,
        Level::Normal => 2048.0,
        Level::Thorough => STATIC_TOP,
    }
}

fn way_index(p: MidPick) -> usize {
    MID_WAYS.iter().position(|&w| w == p).unwrap_or(0)
}

fn dyn_way(s: usize, k: usize, pass: usize) -> Probe<'static> {
    let (long, short) = (
        pad(2 * s - 1, s as u64 * 17, pass),
        pad(s, s as u64 * 19, pass),
    );
    let mut o = pad(s, 23, pass);
    Probe::new("mid_dyn", move || {
        let c = match k {
            0 => mid_mul_buf(black_box(&long), black_box(&short), &mut o),
            1 => fft_mid_mul_dyn(black_box(&long), black_box(&short), &mut o),
            _ => ntt_mid_mul_dyn(black_box(&long), black_box(&short), &mut o),
        };
        black_box(c);
    })
}

fn run_static_mid<const N: usize>(s: usize, k: usize, pass: usize) -> Probe<'static> {
    let (long, short) = (
        pad(2 * s - 1, s as u64 * 17, pass),
        pad(s, s as u64 * 19, pass),
    );
    let mut o = pad(s, 23, pass);
    Probe::new("mid_static", move || {
        let c = match k {
            0 => mid_mul_buf(black_box(&long), black_box(&short), &mut o),
            1 => fft_mid_mul_static::<N>(black_box(&long), black_box(&short), &mut o),
            _ => ntt_mid_mul_static::<N>(black_box(&long), black_box(&short), &mut o),
        };
        black_box(c);
    })
}

fn static_way((n_idx, s): (usize, usize), k: usize, pass: usize) -> Probe<'static> {
    match n_idx {
        0 => run_static_mid::<256>(s, k, pass),
        1 => run_static_mid::<512>(s, k, pass),
        2 => run_static_mid::<1024>(s, k, pass),
        3 => run_static_mid::<2048>(s, k, pass),
        4 => run_static_mid::<4096>(s, k, pass),
        _ => run_static_mid::<8192>(s, k, pass),
    }
}

fn static_meta(
    n_idx: usize,
    s: usize,
    kn: &MidStaticPickKnobs,
) -> ([f32; MID_STATIC_NET_INPUTS.len()], [bool; 3], MidPick) {
    match n_idx {
        0 => (
            mid_static_net_inputs::<256>(s),
            mid_static_ways::<256>(s),
            mid_static_pick_at::<256>(s, kn),
        ),
        1 => (
            mid_static_net_inputs::<512>(s),
            mid_static_ways::<512>(s),
            mid_static_pick_at::<512>(s, kn),
        ),
        2 => (
            mid_static_net_inputs::<1024>(s),
            mid_static_ways::<1024>(s),
            mid_static_pick_at::<1024>(s, kn),
        ),
        3 => (
            mid_static_net_inputs::<2048>(s),
            mid_static_ways::<2048>(s),
            mid_static_pick_at::<2048>(s, kn),
        ),
        4 => (
            mid_static_net_inputs::<4096>(s),
            mid_static_ways::<4096>(s),
            mid_static_pick_at::<4096>(s, kn),
        ),
        _ => (
            mid_static_net_inputs::<8192>(s),
            mid_static_ways::<8192>(s),
            mid_static_pick_at::<8192>(s, kn),
        ),
    }
}

struct MidStack;

impl Stack for MidStack {
    type Id = usize;
    const WHAT: &'static str = "the dynamic middle-product pick network";
    const TAG: &'static str = "mid pick network";
    const DUMP: &'static str = "mid";
    const WAYS: &'static [&'static str] = &["ns_school", "ns_fft", "ns_ntt"];
    const SIZE: (&'static str, &'static str) = ("short lengths", "short operand");
    const SPAN: (f64, f64) = (16.0, DYN_TOP);
    const SHAPES: &'static str = "middle products";
    const HIDDEN: usize = crate::tuning::schema::MID_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::MID_NET.2 as usize;
    const THREADS: Option<usize> = Some(MID_NET_INPUTS.len() - 1);

    fn inputs() -> &'static [&'static str] {
        &MID_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &MID_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = dyn_range(level);
        (
            format!("short operands from mul.mid_floor to {top} limbs"),
            top,
        )
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<usize>> {
        let (top, kn) = (dyn_range(level), MidPickKnobs::read());
        let lo = kn.floor.max(4) as f64;
        let gen = |start: usize, n: usize| -> Vec<usize> {
            scatter(start, n, (lo, DYN_TOP), (1.0, 2.0))
                .into_iter()
                .map(|(s, _)| s.round() as usize)
                .filter(|&s| s >= kn.floor)
                .collect()
        };
        let mut seen: HashSet<usize> = if unseen {
            gen(0, 1200).into_iter().collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen { (UNSEEN, 400) } else { (0, 1200) };
        let mut out = Vec::new();
        for s in gen(start, n) {
            if !seen.insert(s) {
                continue;
            }
            out.push(Cand {
                id: s,
                name: format!("mid {s}"),
                x: mid_net_inputs(s, &kn, rayon::current_num_threads).to_vec(),
                can: mid_ways(s).to_vec(),
                size: s as f64,
                inside: s as f64 <= top,
                pool: mid_net_pool(s, &kn),
            });
        }
        out
    }

    fn time_here(&self, level: Level, shapes: &[(usize, Vec<bool>)], _entry: bool) -> Vec<Run> {
        let kn = MidPickKnobs::read();
        let (mut runs, mut keep_w) = (
            Vec::with_capacity(shapes.len()),
            Vec::with_capacity(shapes.len()),
        );
        for &(s, ref can) in shapes {
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> = Vec::new();
            for k in 0..K {
                if !can[k] {
                    continue;
                }
                if k == 0 && s > 1500 {
                    ns[0] = (s as f64) * (s as f64);
                    continue;
                }
                probes.push((k, dyn_way(s, k, 0)));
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
            keep_w.push([0, 1, 2].map(|k| can[k] && ns[k] <= HOPELESS * best));
            runs.push(Run {
                ns: ns.to_vec(),
                pass: [ns.to_vec(), ns.to_vec()],
                entry: 0.0,
                live: way_index(dyn_mid_pick_at(s, &kn, rayon::current_num_threads)),
            });
        }
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for (&(s, _), want) in shapes.iter().zip(&keep_w) {
                probes.extend((0..K).filter(|&k| want[k]).map(|k| dyn_way(s, k, pass)));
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

    fn threads_input(c: &Cand<usize>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }

    fn adjust_inputs(c: &Cand<usize>, x: &mut [f32], threads: usize) {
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

struct MidStaticStack;

impl Stack for MidStaticStack {
    type Id = (usize, usize);
    const WHAT: &'static str = "the static middle-product pick network";
    const TAG: &'static str = "mid_static pick network";
    const DUMP: &'static str = "mid_static";
    const WAYS: &'static [&'static str] = &["ns_school", "ns_fft", "ns_ntt"];
    const SIZE: (&'static str, &'static str) = ("short lengths", "short operand");
    const SPAN: (f64, f64) = (16.0, STATIC_TOP);
    const SHAPES: &'static str = "static middle products";
    const HIDDEN: usize = crate::tuning::schema::MID_STATIC_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::MID_STATIC_NET.2 as usize;
    const THREADS: Option<usize> = None;

    fn inputs() -> &'static [&'static str] {
        &MID_STATIC_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &MID_STATIC_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = static_range(level);
        (
            format!("static short operands from mul.mid_static_floor to {top} limbs"),
            top,
        )
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<(usize, usize)>> {
        let (top, kn) = (static_range(level), MidStaticPickKnobs::read());
        let lo = kn.floor.max(4) as f64;
        let gen = |start: usize, n: usize| -> Vec<(usize, usize)> {
            scatter(start, n, (lo, STATIC_TOP), (0.0, STATIC_NS.len() as f64))
                .into_iter()
                .enumerate()
                .filter_map(|(i, (s, _))| {
                    let s = s.round() as usize;
                    let n_idx = i % STATIC_NS.len();
                    let cap = STATIC_NS[n_idx];
                    (s >= kn.floor && 2 * s - 1 <= cap).then_some((n_idx, s))
                })
                .collect()
        };
        let mut seen: HashSet<(usize, usize)> = if unseen {
            gen(0, 2400).into_iter().collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen { (UNSEEN, 600) } else { (0, 2400) };
        let mut out = Vec::new();
        for at @ (n_idx, s) in gen(start, n) {
            if !seen.insert(at) {
                continue;
            }
            let (x, can, _) = static_meta(n_idx, s, &kn);
            if !can[1] && !can[2] {
                continue;
            }
            out.push(Cand {
                id: at,
                name: format!("mid_s<{}> {}", STATIC_NS[n_idx], s),
                x: x.to_vec(),
                can: can.to_vec(),
                size: s as f64,
                inside: s as f64 <= top,
                pool: false,
            });
        }
        out
    }

    fn time_here(
        &self,
        level: Level,
        shapes: &[((usize, usize), Vec<bool>)],
        _entry: bool,
    ) -> Vec<Run> {
        let owned: Vec<((usize, usize), Vec<bool>)> = shapes.to_vec();
        crate::tuning::tuner::measure::on_big_stack("static-mid-tuner", move || {
            let kn = MidStaticPickKnobs::read();
            let (mut runs, mut keep_w) = (
                Vec::with_capacity(owned.len()),
                Vec::with_capacity(owned.len()),
            );
            for &(at @ (n_idx, s), ref can) in &owned {
                let mut ns = [f64::NAN; K];
                let mut probes: Vec<(usize, Probe)> = Vec::new();
                for k in 0..K {
                    if !can[k] {
                        continue;
                    }
                    if k == 0 && s > 1500 {
                        ns[0] = (s as f64) * (s as f64);
                        continue;
                    }
                    probes.push((k, static_way(at, k, 0)));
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
                keep_w.push([0, 1, 2].map(|k| can[k] && ns[k] <= HOPELESS * best));
                let (_, _, live) = static_meta(n_idx, s, &kn);
                runs.push(Run {
                    ns: ns.to_vec(),
                    pass: [ns.to_vec(), ns.to_vec()],
                    entry: 0.0,
                    live: way_index(live),
                });
            }
            let timed = time_fit(level, |pass| {
                let mut probes = Vec::new();
                for (&(at, _), want) in owned.iter().zip(&keep_w) {
                    probes.extend((0..K).filter(|&k| want[k]).map(|k| static_way(at, k, pass)));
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
            "mid_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("mid_pick network: {e}"),
    }
    out
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&MidStack, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MidStack, level, path)
}

pub fn tune_static(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report_static(level, false, None) {
        Ok(t) => keep(
            "mid_static_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("mid_static_pick network: {e}"),
    }
    out
}

pub fn report_static(
    level: Level,
    analyze: bool,
    timings: Option<&Path>,
) -> Result<Trained, String> {
    council::report(&MidStaticStack, level, analyze, timings)
}

pub fn collect_static(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MidStaticStack, level, path)
}
