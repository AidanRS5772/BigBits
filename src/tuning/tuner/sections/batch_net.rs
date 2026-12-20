//! Dynamic and static batch pick networks (`batch_pick.net` and `batch_static_pick.net`):
//! 4-way dynamic dispatch (term by term, shared FFT, shared NTT, products apart) and 3-way static
//! (`no_std`) dispatch (term by term, shared FFT, shared NTT) past the batch floors.

use super::batch::{case, family, lens_of, Engine, Shape, CALLERS, FULL, TOPS, WINDOW_SETS};
use crate::tuning::dims;
use crate::tuning::tuner::council::{self, Cand, Run, Stack, Trained};
use crate::tuning::tuner::design::{scatter, scatter3, UNSEEN};
use crate::tuning::tuner::measure::{on_big_stack, pad, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::utils::mul::{
    batch_mul_static_at, batch_out_lens, batch_static_facts_at, fft_batch_mul_static,
    ntt_batch_mul_static, BatchFacts, BatchKnobs, BatchStaticFacts, BatchStaticKnobs, Form,
    BATCH_NET_GROUPS, BATCH_NET_INPUTS, BATCH_STATIC_NET_GROUPS, BATCH_STATIC_NET_INPUTS,
};
use crate::utils::net::plog2;
use std::collections::HashSet;
use std::hint::black_box;
use std::path::Path;

// The family's form sets a network decides for: every one but the one product (4).
const FAMILY: [usize; 10] = [0, 1, 2, 3, 5, 6, 7, 8, 9, 10];
// The thorough ranges: the longest input a component reads, from 64 limbs to these maxima.
const DYN_TOP: f64 = 32768.0;
const STATIC_TOP: f64 = 3800.0;
const STATIC_N: usize = 8192;
// Points drawn over the thorough range before those under the floors are dropped, for the
// candidates and for the unseen. 8,000 were too few: the loop timed every one before its stop
// decided (2026-12-01).
const DRAWN: (usize, usize) = (16000, 4000);
const DYN_K: usize = 4;
const STATIC_K: usize = 3;

fn range<const STATIC: bool>(level: Level) -> f64 {
    if STATIC {
        match level {
            Level::Quick => 1024.0,
            Level::Normal => 2048.0,
            Level::Thorough => STATIC_TOP,
        }
    } else {
        match level {
            Level::Quick => 8192.0,
            Level::Normal => 16384.0,
            Level::Thorough => DYN_TOP,
        }
    }
}

/// What a dynamic candidate's batch is built from on any thread: a form set, the longest input,
/// the ratio of the others, and the windows (`batch::case`).
type Point = (usize, f64, f64, usize);
type StaticPoint = (usize, [usize; 4]);

#[derive(Clone, Copy)]
pub(crate) enum BatchId {
    Dyn(Point),
    Static(StaticPoint),
}

// A point's batch and its one component's facts with floors zeroed (so `batch_pick` trains over
// the full `[64, DYN_TOP]` span before `batch` sweeps its pre-NN floors); None where the
// dispatcher has no choice to make there (one product, several components, or no transform).
fn build_dyn(at: Point) -> (Shape, Option<BatchFacts>) {
    let shape = case(at.0, at.1, at.2, at.3);
    let kn = BatchKnobs {
        terms_to: 0,
        sparse_to: 0,
        ..BatchKnobs::read()
    };
    let mut facts = shape.facts(&kn);
    let one = facts.len() == 1
        && !facts[0].floored
        && (facts[0].can[1] || facts[0].can[2] || facts[0].can[3]);
    (shape, if one { facts.pop() } else { None })
}

// `n` points from `start` in each of three stretches of the sequence: four in ten of the family's
// sets in full, a quarter under its windows, the rest its callers' own.
fn dyn_points(start: usize, n: usize) -> Vec<Point> {
    let sizes = (64.0, DYN_TOP);
    let full = scatter(start, 2 * n / 5, sizes, (0.25, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| (FAMILY[i % FAMILY.len()], l, r, FULL));
    let windows = scatter3(start + 50_000, n / 4, sizes, (0.25, 1.0), TOPS)
        .into_iter()
        .enumerate()
        .map(|(i, (l, r, t))| (WINDOW_SETS[i % WINDOW_SETS.len()], l, r, t.round() as usize));
    let callers = scatter(start + 100_000, n - 2 * n / 5 - n / 4, sizes, (0.25, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| (CALLERS[i % CALLERS.len()], l, r, FULL));
    full.chain(windows).chain(callers).collect()
}

fn dyn_way(shape: &Shape, k: usize, pass: usize) -> Probe<'static> {
    match k {
        0 => shape.probe(Engine::Terms, pass),
        1 => shape.probe(Engine::Fft("fft"), pass),
        2 => shape.probe(Engine::Ntt, pass),
        _ => shape.probe(Engine::Apart, pass),
    }
}

fn static_label((set, lens): StaticPoint) -> String {
    format!("s{set}:{lens:?}")
}

fn static_build((set, lens): StaticPoint, kn: &BatchStaticKnobs) -> Option<BatchStaticFacts> {
    let forms = family(set);
    let ins_v = lens.map(|l| vec![u64::MAX; l]);
    let ins = [&ins_v[0][..], &ins_v[1], &ins_v[2], &ins_v[3]];
    let out_lens = batch_out_lens(&ins, &forms);
    if out_lens.into_iter().max().unwrap_or(0) > STATIC_N {
        return None;
    }
    let mut facts = batch_static_facts_at::<STATIC_N, 4, 3>(&ins, &forms, kn);
    let one = facts.len() == 1 && !facts[0].floored && (facts[0].can[1] || facts[0].can[2]);
    if one {
        facts.pop()
    } else {
        None
    }
}

fn static_way((set, lens): StaticPoint, k: usize, pass: usize) -> Probe<'static> {
    let forms: [Form<4>; 3] = family(set);
    let ins_v: [PadBuf; 4] =
        std::array::from_fn(|i| pad(lens[i], 31 * (i as u64 + 1) + lens[i] as u64, pass));
    let out_lens =
        batch_out_lens(&[&ins_v[0][..], &ins_v[1], &ins_v[2], &ins_v[3]], &forms).map(|l| l.max(1));
    let mut outs: [PadBuf; 3] = std::array::from_fn(|j| pad(out_lens[j], 7 + j as u64, pass));
    let terms_kn = BatchStaticKnobs {
        terms_to: usize::MAX,
        ..BatchStaticKnobs::read()
    };
    Probe::new("batch_static", move || {
        let ins = black_box([&ins_v[0][..], &ins_v[1], &ins_v[2], &ins_v[3]]);
        let [o0, o1, o2] = &mut outs;
        match k {
            0 => {
                black_box(batch_mul_static_at::<STATIC_N, 4, 3>(
                    ins,
                    &forms,
                    [o0, o1, o2],
                    &terms_kn,
                ))
                .unwrap();
            }
            1 => {
                black_box(fft_batch_mul_static::<STATIC_N, 4, 3>(
                    ins,
                    &forms,
                    [o0, o1, o2],
                ))
                .unwrap();
            }
            _ => {
                black_box(ntt_batch_mul_static::<STATIC_N, 4, 3>(
                    ins,
                    &forms,
                    [o0, o1, o2],
                ))
                .unwrap();
            }
        }
    })
}

pub(crate) struct BatchStack<const STATIC: bool>;

impl<const STATIC: bool> Stack for BatchStack<STATIC> {
    type Id = BatchId;
    const WHAT: &'static str = if STATIC {
        "the static batch pick network"
    } else {
        "the batch's pick network"
    };
    const TAG: &'static str = if STATIC {
        "batch_static pick network"
    } else {
        "batch pick network"
    };
    const DUMP: &'static str = if STATIC { "batch_static" } else { "batch" };
    const WAYS: &'static [&'static str] = if STATIC {
        &["ns_terms", "ns_fft", "ns_ntt"]
    } else {
        &["ns_terms", "ns_fft", "ns_ntt", "ns_apart"]
    };
    const LIVE: &'static str = if STATIC {
        "the live static network's picks"
    } else {
        "the live network's picks"
    };
    const SIZE: (&'static str, &'static str) = ("longest inputs", "longest input");
    const SPAN: (f64, f64) = (64.0, if STATIC { STATIC_TOP } else { DYN_TOP });
    const SHAPES: &'static str = if STATIC { "static batches" } else { "batches" };
    const HIDDEN: usize = if STATIC {
        dims::batch_static_pick::NET_HIDDEN
    } else {
        dims::batch_pick::NET_HIDDEN
    };
    const OUTPUTS: usize = if STATIC {
        dims::batch_static_pick::NET_OUT
    } else {
        dims::batch_pick::NET_OUT
    };
    const THREADS: Option<usize> = if STATIC {
        None
    } else {
        Some(dims::batch_pick::NET_IN - 1)
    };

    fn inputs() -> &'static [&'static str] {
        if STATIC {
            &BATCH_STATIC_NET_INPUTS
        } else {
            &BATCH_NET_INPUTS
        }
    }

    fn groups() -> &'static [(&'static str, usize)] {
        if STATIC {
            &BATCH_STATIC_NET_GROUPS
        } else {
            &BATCH_NET_GROUPS
        }
    }

    fn reach(level: Level) -> (String, f64) {
        let top = range::<STATIC>(level);
        let kind = if STATIC {
            "static longest inputs"
        } else {
            "longest inputs"
        };
        (format!("{kind} of 64 to {top} limbs"), top)
    }

    fn candidates(&self, level: Level, unseen: bool) -> Vec<Cand<BatchId>> {
        let top = range::<STATIC>(level);
        let mut out = Vec::new();
        if STATIC {
            let kn = BatchStaticKnobs {
                terms_to: 0,
                ..BatchStaticKnobs::read()
            };
            let gen = |start: usize, n: usize| -> Vec<StaticPoint> {
                scatter(start, n, (64.0, STATIC_TOP), (0.25, 1.0))
                    .into_iter()
                    .enumerate()
                    .map(|(i, (l, r))| (FAMILY[i % FAMILY.len()], lens_of(l, r)))
                    .collect()
            };
            let mut seen: HashSet<String> = if unseen {
                gen(0, 4000).into_iter().map(static_label).collect()
            } else {
                HashSet::new()
            };
            let (start, n) = if unseen { (UNSEEN, 1000) } else { (0, 4000) };
            for at in gen(start, n) {
                let name = static_label(at);
                if !seen.insert(name.clone()) {
                    continue;
                }
                let Some(facts) = static_build(at, &kn) else {
                    continue;
                };
                let size = facts.longest as f64;
                out.push(Cand {
                    id: BatchId::Static(at),
                    name,
                    x: facts.x,
                    can: facts.can.to_vec(),
                    size,
                    inside: size <= top,
                    pool: false,
                });
            }
        } else {
            let (start, n) = if unseen {
                (UNSEEN, DRAWN.1)
            } else {
                (0, DRAWN.0)
            };
            let mut seen = HashSet::new();
            for at in dyn_points(start, n) {
                let (shape, Some(facts)) = build_dyn(at) else {
                    continue;
                };
                let name = shape.label();
                if !seen.insert(name.clone()) {
                    continue;
                }
                let size = facts.longest as f64;
                out.push(Cand {
                    id: BatchId::Dyn(at),
                    name,
                    x: facts.x,
                    can: facts.can.to_vec(),
                    size,
                    inside: size <= top,
                    pool: facts.pool,
                });
            }
        }
        out
    }

    fn time_here(&self, level: Level, shapes: &[(BatchId, Vec<bool>)], _entry: bool) -> Vec<Run> {
        if STATIC {
            let owned = shapes.to_vec();
            on_big_stack("static-batch-tuner", move || {
                let kn = BatchStaticKnobs {
                    terms_to: 0,
                    ..BatchStaticKnobs::read()
                };
                council::time_ways(
                    level,
                    STATIC_K,
                    &owned,
                    |_, _| (),
                    |_, _, _| None,
                    |id, _| match id {
                        BatchId::Static(at) => {
                            static_build(at, &kn).map_or(0, |f| f.net_pick(kn.net))
                        }
                        BatchId::Dyn(_) => unreachable!(),
                    },
                    |_, _, _| None,
                    |id, _, k, pass| match id {
                        BatchId::Static(at) => static_way(at, k, pass),
                        BatchId::Dyn(_) => unreachable!(),
                    },
                )
            })
        } else {
            let net = BatchKnobs::read().net;
            council::time_ways(
                level,
                DYN_K,
                shapes,
                |id, _| match id {
                    BatchId::Dyn(at) => {
                        let (s, f) = build_dyn(at);
                        (s, f.expect("a candidate has a choice"))
                    }
                    BatchId::Static(_) => unreachable!(),
                },
                |_, _, _| None,
                |_, (_, facts)| facts.net_pick(net, rayon::current_num_threads()),
                |_, _, _| None,
                |_, (shape, _), k, pass| dyn_way(shape, k, pass),
            )
        }
    }

    fn reference(&self) -> f64 {
        super::batch::reference()
    }

    fn own(t: f64, _: f64) -> f64 {
        t
    }

    // The dispatcher reads the pool's size only where the pool can matter (batch_net_pool).
    fn threads_input(c: &Cand<BatchId>, threads: usize) -> f32 {
        if c.pool {
            plog2(threads as u64)
        } else {
            0.0
        }
    }
}

/// The section's tune: the network trained at `level`'s range (the batch's floors and prices in
/// force, which `batch` has tuned before it).
pub fn tune(level: Level) -> Vec<Tuned> {
    council::tune_net(&BatchStack::<false>, level, "batch_pick", "net")
}

/// The batch's pick network trained at `level`'s range and reported: `cargo tune batch --net`.
pub fn report(level: Level, analyze: bool, timings: Option<&Path>) -> Result<Trained, String> {
    council::report(&BatchStack::<false>, level, analyze, timings)
}

/// `cargo tune batch --net --collect FILE`.
pub fn collect(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&BatchStack::<false>, level, path)
}

pub fn tune_static(level: Level) -> Vec<Tuned> {
    council::tune_net(&BatchStack::<true>, level, "batch_static_pick", "net")
}

pub fn report_static(
    level: Level,
    analyze: bool,
    timings: Option<&Path>,
) -> Result<Trained, String> {
    council::report(&BatchStack::<true>, level, analyze, timings)
}

pub fn collect_static(level: Level, path: &Path) -> Result<(), String> {
    council::collect(&BatchStack::<true>, level, path)
}
