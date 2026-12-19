//! Dynamic cyclic-square (mod B^m - 1) pick network (`bnm1_pick.net`): 3-way dispatch among
//! full `sqr_dyn` + fold, cyclic FFT, and cyclic NTT from `mul_floors.bnm1_floor`.

use crate::tuning::tuner::council::{self, once, Cand, Run, Stack, Trained, HOPELESS};
use crate::tuning::tuner::design::{scatter, UNSEEN};
use crate::tuning::tuner::measure::{pad, time_fit, Level, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::keep;
use crate::tuning::Value;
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

struct Bnm1Stack;

impl Stack for Bnm1Stack {
    type Id = (usize, usize);
    const WHAT: &'static str = "the cyclic-square (mod B^m - 1) pick network";
    const TAG: &'static str = "bnm1 pick network";
    const DUMP: &'static str = "bnm1";
    const WAYS: &'static [&'static str] = &["ns_sqr_fold", "ns_cyclic_fft", "ns_cyclic_ntt"];
    const SIZE: (&'static str, &'static str) = ("modulus lengths", "modulus m");
    const SPAN: (f64, f64) = (64.0, TOP);
    const SHAPES: &'static str = "cyclic squares";
    const HIDDEN: usize = crate::tuning::schema::BNM1_NET.1 as usize;
    const OUTPUTS: usize = crate::tuning::schema::BNM1_NET.2 as usize;
    const THREADS: Option<usize> = Some(BNM1_NET_INPUTS.len() - 1);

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
        let (mut runs, mut keep_w) = (
            Vec::with_capacity(shapes.len()),
            Vec::with_capacity(shapes.len()),
        );
        for &(at @ (a_len, m), ref can) in shapes {
            let mut ns = [f64::NAN; K];
            let mut probes: Vec<(usize, Probe)> = (0..K)
                .filter(|&k| can[k])
                .map(|k| (k, way(at, k, 0)))
                .collect();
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
                live: way_index(bnm1_pick_at(a_len, m, &kn, rayon::current_num_threads)),
            });
        }
        let timed = time_fit(level, |pass| {
            let mut probes = Vec::new();
            for (&(at, _), want) in shapes.iter().zip(&keep_w) {
                probes.extend((0..K).filter(|&k| want[k]).map(|k| way(at, k, pass)));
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

    fn threads_input(c: &Cand<(usize, usize)>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }

    fn adjust_inputs(c: &Cand<(usize, usize)>, x: &mut [f32], threads: usize) {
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

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    match report(level, false, None) {
        Ok(t) => keep(
            "bnm1_pick",
            &mut out,
            Tuned {
                key: "net",
                value: Value::Net(t.weights),
                evidence: t.evidence,
            },
        ),
        Err(e) => eprintln!("bnm1_pick network: {e}"),
    }
    out
}

pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&Bnm1Stack, level, analyze, timings)
}

pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&Bnm1Stack, level, path)
}
