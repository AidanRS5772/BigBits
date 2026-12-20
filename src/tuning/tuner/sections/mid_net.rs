//! Dynamic and static middle-product pick networks (`mid_pick.net` and `mid_static_pick.net`):
//! 3-way dispatch among School, FFT, and NTT from `mul.mid_floor` / `mul.mid_static_floor`.

use crate::tuning::dims;
use crate::tuning::tuner::council::{self, Cand, Run, Stack, Trained};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{on_big_stack, pad, Level, Probe};
use crate::tuning::tuner::out::Tuned;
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

fn range<const STATIC: bool>(level: Level) -> f64 {
    if STATIC {
        match level {
            Level::Quick => 1024.0,
            Level::Normal => 2048.0,
            Level::Thorough => STATIC_TOP,
        }
    } else {
        match level {
            Level::Quick => 4096.0,
            Level::Normal => 12_288.0,
            Level::Thorough => DYN_TOP,
        }
    }
}

fn way_index(p: MidPick) -> usize {
    MID_WAYS.iter().position(|&w| w == p).unwrap_or(0)
}

fn mid_probe(
    s: usize,
    name: &'static str,
    pass: usize,
    mut run: impl FnMut(&[u64], &[u64], &mut [u64]) -> (u64, u64) + 'static,
) -> Probe<'static> {
    let (long, short) = (
        pad(2 * s - 1, s as u64 * 17, pass),
        pad(s, s as u64 * 19, pass),
    );
    let mut o = pad(s, 23, pass);
    Probe::new(name, move || {
        black_box(run(black_box(&long), black_box(&short), &mut o));
    })
}

fn dyn_way(s: usize, k: usize, pass: usize) -> Probe<'static> {
    mid_probe(s, "mid_dyn", pass, move |long, short, o| match k {
        0 => mid_mul_buf(long, short, o),
        1 => fft_mid_mul_dyn(long, short, o),
        _ => ntt_mid_mul_dyn(long, short, o),
    })
}

fn run_static_mid<const N: usize>(s: usize, k: usize, pass: usize) -> Probe<'static> {
    mid_probe(s, "mid_static", pass, move |long, short, o| match k {
        0 => mid_mul_buf(long, short, o),
        1 => fft_mid_mul_static::<N>(long, short, o),
        _ => ntt_mid_mul_static::<N>(long, short, o),
    })
}

macro_rules! dispatch_static_n {
    ($n_idx:expr, |$N:ident| $body:expr) => {
        match $n_idx {
            0 => {
                const $N: usize = 256;
                $body
            }
            1 => {
                const $N: usize = 512;
                $body
            }
            2 => {
                const $N: usize = 1024;
                $body
            }
            3 => {
                const $N: usize = 2048;
                $body
            }
            4 => {
                const $N: usize = 4096;
                $body
            }
            _ => {
                const $N: usize = 8192;
                $body
            }
        }
    };
}

fn static_way((n_idx, s): (usize, usize), k: usize, pass: usize) -> Probe<'static> {
    dispatch_static_n!(n_idx, |N| run_static_mid::<N>(s, k, pass))
}

fn static_meta(
    n_idx: usize,
    s: usize,
    kn: &MidStaticPickKnobs,
) -> ([f32; dims::mid_static_pick::NET_IN], [bool; 3], MidPick) {
    dispatch_static_n!(n_idx, |N| (
        mid_static_net_inputs::<N>(s),
        mid_static_ways::<N>(s),
        mid_static_pick_at::<N>(s, kn),
    ))
}

fn school_floor(s: usize, k: usize) -> Option<f64> {
    (k == 0 && s > 1500).then_some((s as f64) * (s as f64))
}

pub(crate) struct MidStack<const STATIC: bool>;

impl<const STATIC: bool> Stack for MidStack<STATIC> {
    type Id = (usize, usize);
    const WHAT: &'static str = if STATIC {
        "the static middle-product pick network"
    } else {
        "the dynamic middle-product pick network"
    };
    const TAG: &'static str = if STATIC {
        "mid_static pick network"
    } else {
        "mid pick network"
    };
    const DUMP: &'static str = if STATIC { "mid_static" } else { "mid" };
    const WAYS: &'static [&'static str] = &["ns_school", "ns_fft", "ns_ntt"];
    const SIZE: (&'static str, &'static str) = ("short lengths", "short operand");
    const SPAN: (f64, f64) = (16.0, if STATIC { STATIC_TOP } else { DYN_TOP });
    const SHAPES: &'static str = if STATIC {
        "static middle products"
    } else {
        "middle products"
    };
    const HIDDEN: usize = if STATIC {
        dims::mid_static_pick::NET_HIDDEN
    } else {
        dims::mid_pick::NET_HIDDEN
    };
    const OUTPUTS: usize = if STATIC {
        dims::mid_static_pick::NET_OUT
    } else {
        dims::mid_pick::NET_OUT
    };
    const THREADS: Option<usize> = if STATIC {
        None
    } else {
        Some(dims::mid_pick::NET_IN - 1)
    };

    fn inputs() -> &'static [&'static str] {
        if STATIC {
            &MID_STATIC_NET_INPUTS
        } else {
            &MID_NET_INPUTS
        }
    }

    fn groups() -> &'static [(&'static str, usize)] {
        if STATIC {
            &MID_STATIC_NET_GROUPS
        } else {
            &MID_NET_GROUPS
        }
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range::<STATIC>(level);
        if STATIC {
            (
                format!("static short operands from mul.mid_static_floor to {top} limbs"),
                top,
            )
        } else {
            (
                format!("short operands from mul.mid_floor to {top} limbs"),
                top,
            )
        }
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<(usize, usize)>> {
        let top = range::<STATIC>(level);
        let (dyn_kn, stat_kn) = (MidPickKnobs::read(), MidStaticPickKnobs::read());
        let floor = if STATIC { stat_kn.floor } else { dyn_kn.floor };
        let lo = floor.max(4) as f64;
        let (drawn_all, drawn_unseen) = if STATIC { (2400, 600) } else { (1200, 400) };
        let gen = |start: usize, n: usize| -> Vec<(usize, usize)> {
            if STATIC {
                scatter(start, n, (lo, STATIC_TOP), (0.0, STATIC_NS.len() as f64))
                    .into_iter()
                    .enumerate()
                    .filter_map(|(i, (s, _))| {
                        let s = s.round() as usize;
                        let n_idx = i % STATIC_NS.len();
                        (s >= floor && 2 * s - 1 <= STATIC_NS[n_idx]).then_some((n_idx, s))
                    })
                    .collect()
            } else {
                scatter(start, n, (lo, DYN_TOP), (1.0, 2.0))
                    .into_iter()
                    .map(|(s, _)| s.round() as usize)
                    .filter(|&s| s >= floor)
                    .map(|s| (0, s))
                    .collect()
            }
        };
        let mut seen: HashSet<(usize, usize)> = if unseen {
            gen(0, drawn_all).into_iter().collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen {
            (UNSEEN, drawn_unseen)
        } else {
            (0, drawn_all)
        };
        let mut out = Vec::new();
        for at @ (n_idx, s) in gen(start, n) {
            if !seen.insert(at) {
                continue;
            }
            if STATIC {
                let (x, can, _) = static_meta(n_idx, s, &stat_kn);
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
            } else {
                out.push(Cand {
                    id: at,
                    name: format!("mid {s}"),
                    x: mid_net_inputs(s, &dyn_kn, rayon::current_num_threads).to_vec(),
                    can: mid_ways(s).to_vec(),
                    size: s as f64,
                    inside: s as f64 <= top,
                    pool: mid_net_pool(s, &dyn_kn),
                });
            }
        }
        out
    }

    fn time_here(
        &self,
        level: Level,
        shapes: &[((usize, usize), Vec<bool>)],
        _entry: bool,
    ) -> Vec<Run> {
        if STATIC {
            let owned = shapes.to_vec();
            on_big_stack("static-mid-tuner", move || {
                let kn = MidStaticPickKnobs::read();
                council::time_ways(
                    level,
                    K,
                    &owned,
                    |_, _| (),
                    |(_, s), _, k| school_floor(s, k),
                    |(n_idx, s), _| way_index(static_meta(n_idx, s, &kn).2),
                    |_, _, _| None,
                    |at, _, k, pass| static_way(at, k, pass),
                )
            })
        } else {
            let kn = MidPickKnobs::read();
            council::time_ways(
                level,
                K,
                shapes,
                |_, _| (),
                |(_, s), _, k| school_floor(s, k),
                |(_, s), _| way_index(dyn_mid_pick_at(s, &kn, rayon::current_num_threads)),
                |_, _, _| None,
                |(_, s), _, k, pass| dyn_way(s, k, pass),
            )
        }
    }

    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    fn own(t: f64, _: f64) -> f64 {
        t
    }

    fn threads_input(c: &Cand<(usize, usize)>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }

    fn adjust_inputs(c: &Cand<(usize, usize)>, x: &mut [f32], threads: usize) {
        council::adjust_gpu_inputs::<Self>(c, x, threads);
    }
}

pub fn tune(level: Level) -> Vec<Tuned> {
    council::tune_net(&MidStack::<false>, level, "mid_pick", "net")
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&MidStack::<false>, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MidStack::<false>, level, path)
}

pub fn tune_static(level: Level) -> Vec<Tuned> {
    council::tune_net(&MidStack::<true>, level, "mid_static_pick", "net")
}

pub fn report_static(
    level: Level,
    analyze: bool,
    timings: Option<&Path>,
) -> Result<Trained, String> {
    council::report(&MidStack::<true>, level, analyze, timings)
}

pub fn collect_static(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&MidStack::<true>, level, path)
}
