//! Dynamic cyclic-square (mod B^m - 1) pick network (`bnm1_pick.net`): 3-way dispatch among
//! full `sqr_dyn` + fold, cyclic FFT, and cyclic NTT from `mul_floors.bnm1_floor`.

use crate::tuning::dims;
use crate::tuning::tuner::council::{self, Cand, Run, Stack, Trained};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{pad, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::utils::mul::{
    bnm1_net_inputs, bnm1_net_pool, bnm1_pick_at, bnm1_size, bnm1_ways, fft_sqr_mod_bnm1_dyn,
    ntt_sqr_mod_bnm1_dyn, sqr_dyn, Bnm1Pick, Bnm1PickKnobs, BNM1_NET_GROUPS, BNM1_NET_INPUTS,
    BNM1_WAYS,
};
use crate::utils::net::plog2;
use crate::utils::utils::fold_mod_bnm1;
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;

const K: usize = 3;
const TOP: f64 = 32_768.0;

fn range(level: Level) -> f64 {
    match level {
        Level::Quick => 8192.0,
        Level::Normal => 16_384.0,
        Level::Thorough => TOP,
    }
}

fn way_index(p: Bnm1Pick) -> usize {
    BNM1_WAYS.iter().position(|&w| w == p).unwrap_or(0)
}

fn way((a_len, m): (usize, usize), k: usize, pass: usize) -> Probe<'static> {
    let a = pad(a_len, a_len as u64 * 29 + m as u64, pass);
    let mut o = pad(m, 31, pass);
    let mut sq = if k == 0 {
        pad(2 * a_len, 41, pass)
    } else {
        pad(1, 41, pass)
    };
    Probe::new("bnm1", move || {
        match k {
            0 => {
                sqr_dyn(black_box(&a), &mut sq);
                fold_mod_bnm1(&sq, &mut o);
            }
            1 => fft_sqr_mod_bnm1_dyn(black_box(&a), &mut o),
            _ => ntt_sqr_mod_bnm1_dyn(black_box(&a), &mut o),
        }
        black_box(&o);
    })
}

pub(crate) struct Bnm1Stack;

impl Stack for Bnm1Stack {
    type Id = (usize, usize);
    const WHAT: &'static str = "the cyclic-square (mod B^m - 1) pick network";
    const TAG: &'static str = "bnm1 pick network";
    const DUMP: &'static str = "bnm1";
    const WAYS: &'static [&'static str] = &["ns_sqr_fold", "ns_cyclic_fft", "ns_cyclic_ntt"];
    const SIZE: (&'static str, &'static str) = ("modulus lengths", "modulus m");
    const SPAN: (f64, f64) = (64.0, TOP);
    const SHAPES: &'static str = "cyclic squares";
    const HIDDEN: usize = dims::bnm1_pick::NET_HIDDEN;
    const OUTPUTS: usize = dims::bnm1_pick::NET_OUT;
    const THREADS: Option<usize> = Some(dims::bnm1_pick::NET_IN - 1);

    fn inputs() -> &'static [&'static str] {
        &BNM1_NET_INPUTS
    }

    fn groups() -> &'static [(&'static str, usize)] {
        &BNM1_NET_GROUPS
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range(level);
        (
            format!("moduli m from mul_floors.bnm1_floor to {top} limbs"),
            top,
        )
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<(usize, usize)>> {
        let (top, kn) = (range(level), Bnm1PickKnobs::read());
        let lo = kn.floor.max(16) as f64;
        let gen = |start: usize, n: usize| -> Vec<(usize, usize)> {
            scatter(start, n, (lo, TOP), (0.3, 1.0))
                .into_iter()
                .filter_map(|(m_raw, fill)| {
                    let m = bnm1_size(m_raw.round() as usize);
                    if m as f64 > TOP {
                        return None;
                    }
                    let a_len = ((m as f64 * fill).round() as usize).clamp(1, m);
                    (a_len >= kn.floor).then_some((a_len, m))
                })
                .collect()
        };
        let mut seen: HashSet<(usize, usize)> = if unseen {
            gen(0, 2000).into_iter().collect()
        } else {
            HashSet::new()
        };
        let (start, n) = if unseen { (UNSEEN, 500) } else { (0, 2000) };
        let mut out = Vec::new();
        for at @ (a_len, m) in gen(start, n) {
            if !seen.insert(at) {
                continue;
            }
            let can = bnm1_ways(m);
            if !can[1] && !can[2] {
                continue;
            }
            out.push(Cand {
                id: at,
                name: format!("bnm1 a={a_len} m={m}"),
                x: bnm1_net_inputs(a_len, m, &kn, rayon::current_num_threads).to_vec(),
                can: can.to_vec(),
                size: m as f64,
                inside: m as f64 <= top,
                pool: bnm1_net_pool(a_len, m, can[2], &kn),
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
        let kn = Bnm1PickKnobs::read();
        council::time_ways(
            level,
            K,
            shapes,
            |_, _| (),
            |_, _, _| None,
            |(a_len, m), _| way_index(bnm1_pick_at(a_len, m, &kn, rayon::current_num_threads)),
            |_, _, _| None,
            |at, _, k, pass| way(at, k, pass),
        )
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
    council::tune_net(&Bnm1Stack, level, "bnm1_pick", "net")
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&Bnm1Stack, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&Bnm1Stack, level, path)
}
