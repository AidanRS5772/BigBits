//! Section `ntt`: the bigbits-ntt crate's tuning, as far as a tune here can time it: the
//! convolution's one-pass load (`load_top_from`), where a call goes to the pool (`pool_from`),
//! and how the pool cuts a transform and a light pass (`split_from`, `cut_light`). Each is swept
//! through the NTT entries every caller of it reaches (rule 7): products and squares, middle
//! products and batches. The load is every entry's, dynamic and static; the pool's three are the
//! dynamic entries' alone, as a static entry runs on its caller's thread under one thread's
//! tuning (`utils::ntt_tuning_static`). The section starts from the crate's preset for the
//! tune's pool and records the pool's width (`threads`), which is what makes its values read
//! (`utils::NttKnobs`).
//!
//! The pool's floor is settled as the crate settles its own: where a call gains with the pool's
//! threads awake (calls back to back) and with them asleep (the caller's own work between
//! calls). A caller is in either, and near the floor a call moves between a gain and a loss of a
//! third of its time; the least-loss cut on back-to-back calls sits where the second loses.

use std::hint::black_box;
use std::time::{Duration, Instant};

use bigbits_ntt::{Bound, Product, SpectrumPlan, Tuning};

use crate::tuning::resolve::Value;
use crate::tuning::tuner::measure::{pad, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{geo_to, ints, keep, param_sweep, roof_sweep_whole, with_knob};
use crate::utils::mul::{
    ntt_batch_mul_dyn, ntt_batch_mul_static, ntt_entry_dyn, ntt_entry_static, ntt_mid_mul_dyn, ntt_mid_mul_static, ntt_sqr_entry_dyn,
    ntt_sqr_entry_static, Coef, Form,
};
use crate::utils::NTT_ONE;

// The static entries' N: a product of two operands of N / 2 limbs fits it.
const N: usize = 8192;

// A value no call's work reaches: a field that is off.
const NEVER: u64 = 1 << 40;

// The caller's own work between two calls, by which the pool's other threads are asleep (the
// crate's own number: they sleep within a few dozen microseconds).
const PAUSE: Duration = Duration::from_micros(200);

// An NTT call as a caller makes it, by its operands' limbs (a middle product's short operand).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Load {
    Mul(usize, bool),
    Sqr(usize, bool),
    Mid(usize, bool),
    Batch(usize, bool),
}

// a^2, a b, b^2: one term an output, three outputs of two inputs.
fn triple() -> [Form<2>; 3] {
    let z = Form::<2>::zero;
    [z().with::<0, 0>(Coef::ONE), z().with::<0, 1>(Coef::ONE), z().with::<1, 1>(Coef::ONE)]
}

impl Load {
    fn name(self) -> String {
        let side = |fixed: bool| if fixed { "static" } else { "dyn" };
        match self {
            Load::Mul(l, fixed) => format!("ntt {} {l}x{l}", side(fixed)),
            Load::Sqr(l, fixed) => format!("ntt sqr {} {l}", side(fixed)),
            Load::Mid(s, fixed) => format!("ntt mid {} {s}", side(fixed)),
            Load::Batch(l, fixed) => format!("ntt batch {} {l}", side(fixed)),
        }
    }

    // Whether it is a static entry's call.
    fn fixed(self) -> bool {
        match self {
            Load::Mul(_, fixed) | Load::Sqr(_, fixed) | Load::Mid(_, fixed) | Load::Batch(_, fixed) => fixed,
        }
    }

    // Whether the static entry at N takes it on the NTT.
    fn fits(self) -> bool {
        match self {
            Load::Mul(l, fixed) | Load::Sqr(l, fixed) | Load::Batch(l, fixed) => !fixed || 2 * l <= N,
            Load::Mid(s, fixed) => !fixed || s <= N / 2,
        }
    }

    // The work of its largest call, as the crate counts it against `pool_from`: a product's
    // three transforms a prime, a square's two, and one transform of a spectrum, on the plan
    // the entry makes (a middle product's of 2 s + 1 coefficients under `Terms(s)`; a batch's of
    // its span under the signed bound of a term of l limb products, as mul::ntt_batch_bound
    // gives it). The floor's two sides are a load at this work and one past it.
    fn work(self) -> usize {
        let points = |len: usize, bound: Bound| SpectrumPlan::table_len32(len, bound).expect("a plan of the tune's sizes");
        match self {
            Load::Mul(l, _) => 3 * Product::table_len(l, l, &NTT_ONE).expect("a product of the tune's sizes"),
            Load::Sqr(l, _) => 2 * Product::table_len(l, l, &NTT_ONE).expect("a square of the tune's sizes"),
            Load::Mid(s, _) => points(2 * s + 1, Bound::Terms(s as u64)),
            Load::Batch(l, _) => points(2 * l - 1, Bound::Signed(128 + (usize::BITS - (l - 1).leading_zeros()))),
        }
    }

    fn probe(self, pass: usize) -> Probe<'static> {
        let seed = |k: u64| match self {
            Load::Mul(l, _) | Load::Sqr(l, _) | Load::Mid(l, _) | Load::Batch(l, _) => l as u64 * k + 1,
        };
        match self {
            Load::Mul(l, fixed) => {
                let (a, b, mut out) = (pad(l, seed(3), pass), pad(l, seed(5), pass), pad(2 * l - 1, 7, pass));
                Probe::new(self.name(), move || match fixed {
                    true => drop(black_box(ntt_entry_static::<N>(black_box(&a), black_box(&b), &mut out))),
                    false => drop(black_box(ntt_entry_dyn(black_box(&a), black_box(&b), &mut out))),
                })
            }
            Load::Sqr(l, fixed) => {
                let (a, mut out) = (pad(l, seed(3), pass), pad(2 * l - 1, 7, pass));
                Probe::new(self.name(), move || match fixed {
                    true => drop(black_box(ntt_sqr_entry_static::<N>(black_box(&a), &mut out))),
                    false => drop(black_box(ntt_sqr_entry_dyn(black_box(&a), &mut out))),
                })
            }
            Load::Mid(s, fixed) => {
                let (long, short, mut out) = (pad(2 * s - 1, seed(3), pass), pad(s, seed(5), pass), pad(s, 7, pass));
                Probe::new(self.name(), move || match fixed {
                    true => drop(black_box(ntt_mid_mul_static::<N>(black_box(&long), black_box(&short), &mut out))),
                    false => drop(black_box(ntt_mid_mul_dyn(black_box(&long), black_box(&short), &mut out))),
                })
            }
            Load::Batch(l, fixed) => {
                let (a, b) = (pad(l, seed(3), pass), pad(l, seed(5), pass));
                let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(2 * l, 7 + k as u64, pass));
                let forms = triple();
                Probe::new(self.name(), move || {
                    let [x, y, z] = &mut outs;
                    match fixed {
                        true => drop(black_box(ntt_batch_mul_static::<N, 2, 3>(black_box([&a, &b]), &forms, [x, y, z]).unwrap())),
                        false => drop(black_box(ntt_batch_mul_dyn(black_box([&a, &b]), &forms, [x, y, z]))),
                    }
                })
            }
        }
    }
}

// The section's calls by their work, in order of it: every kind at lengths `per` to a doubling
// from 96 limbs to 16384, on both sides where the static one holds it. Calls of one work (a
// static entry and its dynamic twin, a middle product and a batch) are one size of a sweep.
fn loads(per: f64) -> Vec<(usize, Vec<Load>)> {
    let mut each: Vec<(usize, Load)> = geo_to(96.0, per, 16384)
        .into_iter()
        .flat_map(|l| [false, true].into_iter().flat_map(move |fixed| [Load::Mul(l, fixed), Load::Sqr(l, fixed), Load::Mid(l, fixed), Load::Batch(l, fixed)]))
        .filter(|load| load.fits())
        .map(|load| (load.work(), load))
        .collect();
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

// One call of each of a size's loads, as one probe.
fn probe(loads: &[Load], pass: usize) -> Probe<'static> {
    let mut each: Vec<Probe<'static>> = loads.iter().map(|l| l.probe(pass)).collect();
    let name = each.iter().map(|p| p.name.as_str()).collect::<Vec<_>>().join(" + ");
    Probe::new(name, move || each.iter_mut().for_each(|p| (p.run)()))
}

// The same with the caller's own work before each call (a spin of PAUSE, which a reading takes
// off again): what a call costs when the pool has gone to sleep since the last.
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

// A field of the crate's row as a knob's value: one that is off, as a value nothing reaches.
fn row(v: Option<usize>) -> u64 {
    v.map_or(NEVER, |v| v as u64)
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    let width = rayon::current_num_threads();
    let preset = Tuning::preset(width);

    // The crate's row for this pool, in force from here: each sweep starts from it, and what a
    // sweep cannot run for (a pool of one thread, a floor no call reached) stays the crate's.
    let from_row = |key: &'static str, v: u64| Tuned { key, value: Value::Int(v), evidence: format!("the crate's preset for {width} thread(s), not swept") };
    keep("ntt", &mut out, Tuned { key: "threads", value: Value::Int(width as u64), evidence: "the tune's pool".into() });
    keep("ntt", &mut out, from_row("pool_from", row(preset.pool_from())));
    keep("ntt", &mut out, from_row("split_from", row(preset.split_from())));
    keep("ntt", &mut out, from_row("cut_light_least", preset.cut_light().least as u64));
    keep("ntt", &mut out, from_row("cut_light_count", preset.cut_light().count as u64));
    keep("ntt", &mut out, from_row("load_top_from", row(preset.load_top_from())));

    let all = loads(level.fit_shapes(1) as f64);
    let never = Value::Int(NEVER);

    // The one-pass load, which every width reads: on one thread (the pool's floor out of reach),
    // over every call.
    let picked: Vec<usize> = (0..all.len()).collect();
    let load_top = param_sweep(level, "ntt.load_top_from", &picked, &ints(&[2, 128, 256, 512, 1024, 2048, 4096, 16384, NEVER]), &|i, c, pass| {
        with_knob("ntt.pool_from", &never, with_knob("ntt.load_top_from", c, probe(&all[i].1, pass)))
    });
    keep("ntt", &mut out, load_top);
    if width == 1 {
        return out;
    }

    // The pool's sweeps go over the dynamic calls: no floor takes a static one to the pool.
    let all: Vec<(usize, Vec<Load>)> = all
        .into_iter()
        .map(|(work, loads)| (work, loads.into_iter().filter(|l| !l.fixed()).collect::<Vec<_>>()))
        .filter(|(_, loads)| !loads.is_empty())
        .collect();

    // The pool's floor: each call with the floor just past its work, where nothing of it reaches
    // the pool, against the floor at its work, where its largest calls do, back to back and
    // apart. One floor for all of them, in the crate's own count of work: the least from which
    // no size loses either way.
    let works: Vec<usize> = all.iter().map(|l| l.0).collect();
    let at = |w: usize| &all[works.binary_search(&w).expect("one of the sweep's own works")].1;
    // Apart, a probe's call holds a pause a load.
    let harness = |w: usize, reading: usize| if reading == 0 { 0.0 } else { PAUSE.as_nanos() as f64 * at(w).len() as f64 };
    let floor = roof_sweep_whole(level, "ntt.pool_from", &works, &["back to back", "apart"], &harness, &|w, reading, pass| {
        [w + 1, w].map(|from| {
            let timed = if reading == 0 { probe(at(w), pass) } else { apart(at(w), pass) };
            with_knob("ntt.pool_from", &Value::Int(from as u64), timed)
        })
    });
    keep("ntt", &mut out, floor);

    // How the pool cuts what reaches it, on the calls that do under the floor just taken. With
    // none (the pool never won), the cuts stay the crate's.
    let from = crate::tuning::k::ntt::pool_from();
    let pooled: Vec<usize> = (0..all.len()).filter(|&i| all[i].0 >= from).collect();
    if pooled.is_empty() {
        return out;
    }
    let sweeps: [(&'static str, &[u64]); 3] = [
        ("ntt.split_from", &[256, 1024, 4096, 16384, 65536, NEVER]),
        ("ntt.cut_light_least", &[256, 1024, 4096, 16384, 65536]),
        ("ntt.cut_light_count", &[1, 2, 4, 8, 16]),
    ];
    for (path, values) in sweeps {
        let t = param_sweep(level, path, &pooled, &ints(values), &|i, c, pass| with_knob(path, c, probe(&all[i].1, pass)));
        keep("ntt", &mut out, t);
    }
    out
}
