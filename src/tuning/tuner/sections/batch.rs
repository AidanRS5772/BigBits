//! The batch dispatcher's section: the FFT batch's pool gate, the floors under which a component
//! goes term by term undecided, and the static side's one cutoff, on a family of synthetic
//! batches and on its callers' own. Past the floors the pick is the network's (`batch_net.rs`,
//! section `batch_pick`); the paths' equations went on 2026-12-01.

use std::hint::black_box;
use std::rc::Rc;
use std::time::Instant;

use crate::tuning::resolve::Value;
use crate::tuning::tuner::council::once;
use crate::tuning::tuner::design::{scatter, scatter3};
use crate::tuning::tuner::measure::{on_one_thread, pad, rest, Level, PadBuf, Probe};
use crate::tuning::tuner::out::Tuned;
use crate::tuning::tuner::sweep::{floor_sweep_whole, keep, key_of, lost, measure_twice, pairs};
use crate::utils::mul::*;
use crate::utils::series::{bbp_forms, hyper_forms, rect_forms};
use crate::utils::trans::{AGM_FIRST, PAIR};

// The family's form sets. They differ in what a batch's ways count: inputs transformed,
// outputs, terms, terms shifted by whole limbs, and passes with bits.
pub(super) fn family(which: usize) -> [Form<4>; 3] {
    let (one, neg) = (Coef::ONE, Coef::NEG_ONE);
    let c = |sh: u64, neg: bool| Coef { sh, neg };
    let z = Form::<4>::zero;
    match which {
        // a^2, a b, b^2.
        0 => [
            z().with::<0, 0>(one),
            z().with::<0, 1>(one),
            z().with::<1, 1>(one),
        ],
        // (a + i b)(c + i d).
        1 => [
            z().with::<0, 2>(one).with::<1, 3>(neg),
            z().with::<0, 3>(one).with::<1, 2>(one),
            z(),
        ],
        // a^2 + b^2 + c^2 + d^2.
        2 => [
            z().with::<0, 0>(one)
                .with::<1, 1>(one)
                .with::<2, 2>(one)
                .with::<3, 3>(one),
            z(),
            z(),
        ],
        // Limb shifts, across three outputs.
        3 => [
            z().with::<0, 0>(one).with::<0, 1>(c(64, false)),
            z().with::<1, 2>(one).with::<2, 2>(c(192, true)),
            z().with::<3, 3>(one).with::<0, 3>(c(128, true)),
        ],
        // One product.
        4 => [z().with::<0, 1>(one), z(), z()],
        // Shifts with bits, a limb apart within an output.
        5 => [
            z().with::<0, 1>(c(7, false)).with::<2, 3>(c(71, true)),
            z().with::<0, 2>(c(3, false)),
            z().with::<1, 1>(one),
        ],
        // Past FAMILIES, for the floor's sweep alone: as many terms as transforms, the densest
        // batches `batch.terms_to` decides for. a^2 + a b + b^2.
        6 => [
            z().with::<0, 0>(one).with::<0, 1>(one).with::<1, 1>(one),
            z(),
            z(),
        ],
        // Six products of four inputs in two outputs.
        7 => [
            z().with::<0, 0>(one).with::<1, 1>(one).with::<0, 1>(one),
            z().with::<2, 2>(one).with::<3, 3>(one).with::<1, 2>(one),
            z(),
        ],
        // And for the sparse floor's sweep alone (`batch.sparse_to`), at most half as many terms
        // as transforms. Two products with an operand in common: a b, a c.
        8 => [z().with::<0, 1>(one), z().with::<0, 2>(one), z()],
        // Three in a chain: a d, b c, b d.
        9 => [
            z().with::<0, 3>(one),
            z().with::<1, 2>(one),
            z().with::<1, 3>(one),
        ],
        // Two that share no operand, in one output: a b + c d.
        _ => [z().with::<0, 1>(one).with::<2, 3>(one), z(), z()],
    }
}

// The callers' form sets, each as its kernel hands it to the dispatcher: the kernel's own forms
// at its own counts of inputs and outputs (the dispatcher's entry walks the forms' grid), and its
// own windows. A BBP merge and a Hyper merge, P's two products fused; ln's chain pair; the AGM's
// first step; a round of rect's powers; a group of a theta level. A sweep or a network that left
// them out would be read on shapes it never took (rule 7).
const MERGE4: usize = 11;
const MERGE6: usize = 12;
const CHAIN_PAIR: usize = 13;
const AGM_STEP: usize = 14;
const RECT_ROUND: usize = 15;
const THETA_GROUP: usize = 16;
// ln's chain pair as `ln_dyn` hands it over: a short multiplier (a 128th to a half of the others)
// by two long operands, each output a window above the multiplier's limbs.
pub(super) const CHAIN_SHORT: usize = 17;
pub(super) const CALLERS: [usize; 7] = [
    MERGE4,
    MERGE6,
    CHAIN_PAIR,
    AGM_STEP,
    RECT_ROUND,
    THETA_GROUP,
    CHAIN_SHORT,
];

// The form sets the floor's sweep takes: every one that isn't one product and has more than
// half as many terms as transforms.
const FLOOR_SETS: [usize; 8] = [0, 1, 2, 3, 5, 6, 7, AGM_STEP];

// The sparse floor's: those with at most half as many.
const SPARSE_SETS: [usize; 9] = [
    8,
    9,
    10,
    MERGE4,
    MERGE6,
    CHAIN_PAIR,
    RECT_ROUND,
    THETA_GROUP,
    CHAIN_SHORT,
];

// The form sets the pick network's candidates take with a window: every one of the family's but
// the one product, whose window is its high product and nothing to pick.
pub(super) const WINDOW_SETS: [usize; 5] = [0, 1, 2, 3, 5];

// How much of each output a batch's windows ask for, in thousandths of its limbs: a tenth to
// all but a twentieth.
pub(super) const TOPS: (f64, f64) = (100.0, 950.0);

// A batch's `top` with every output in full.
pub(super) const FULL: usize = 1000;

// An engine alone, and the name its probes go by.
#[derive(Clone, Copy)]
pub(super) enum Engine {
    Terms,
    Fft(&'static str),
    Ntt,
    Apart,
}

// A batch a sweep or the pick network takes, of any counts of inputs and outputs: what the
// section reads of one.
pub(super) trait Case {
    fn label(&self) -> String;
    // The longest input of the batch as it is run (its own in full, the cut inputs' under
    // windows): what `batch.terms_to` and `batch.sparse_to` are compared with.
    fn cut_longest(&self) -> usize;
    // An engine alone, as a pick would run it: on the batch in full, and under windows on the
    // cut inputs' batch, in the buffers the dispatcher has its outputs made in (term by term
    // from each output's floor). What the dispatcher does around the engine for a window is the
    // same whichever it picks, so it is in no way's time.
    fn probe(&self, engine: Engine, pass: usize) -> Probe<'static>;
    // The full dynamic batch dispatcher entry at explicit `BatchKnobs` (including decision overhead
    // and windowing, so floor sweeps compare forced term-by-term directly against tuned `batch_pick.net`).
    fn entry_probe(&self, kn: BatchKnobs<'static>, pass: usize) -> Probe<'static>;
    // What the dispatcher reads of each component it would pick for (batch_facts_at), on inputs
    // full to their top limbs.
    fn facts(&self, kn: &BatchKnobs) -> Vec<BatchFacts>;
}

pub(super) type Shape = Rc<dyn Case>;

// A batch: its form set, its inputs' limbs, its forms, and the limbs its output buffers hold
// (`top`: FULL where that is every output in full, the thousandths of each a family's windows
// take, 0 for a caller's own windows).
struct Batch<const I: usize, const O: usize> {
    set: usize,
    lens: [usize; I],
    forms: [Form<I>; O],
    outs: [usize; O],
    top: usize,
}

impl<const I: usize, const O: usize> Batch<I, O> {
    // Each output's limbs in full (batch_out_lens).
    fn full(lens: &[usize; I], forms: &[Form<I>; O]) -> [usize; O] {
        let ins = lens.map(|l| vec![u64::MAX; l]);
        batch_out_lens(&std::array::from_fn(|i| &ins[i][..]), forms)
    }

    // A family's batch: buffers of all of each output's limbs (one limb where it has none), or
    // of the top thousandths of them.
    fn top(set: usize, lens: [usize; I], forms: [Form<I>; O], top: usize) -> Shape {
        let outs = Self::full(&lens, &forms).map(|l| {
            if top == FULL {
                l.max(1)
            } else {
                (l * top / FULL).clamp(1, l.max(1))
            }
        });
        Rc::new(Batch {
            set,
            lens,
            forms,
            outs,
            top,
        })
    }

    // A caller's batch: buffers of `outs` limbs, none longer than its output (None: in full).
    fn of(set: usize, lens: [usize; I], forms: [Form<I>; O], outs: Option<[usize; O]>) -> Shape {
        let full = Self::full(&lens, &forms).map(|l| l.max(1));
        let outs = outs.map_or(full, |o| std::array::from_fn(|k| o[k].clamp(1, full[k])));
        Rc::new(Batch {
            set,
            lens,
            forms,
            outs,
            top: if outs == full { FULL } else { 0 },
        })
    }

    // Its inputs as the shapes read them: only the lengths matter.
    fn with_inputs<R>(&self, f: impl FnOnce(&[&[u64]; I], &[Form<I>; O], &[usize; I]) -> R) -> R {
        let ins = self.lens.map(|l| vec![u64::MAX; l]);
        f(
            &std::array::from_fn(|i| &ins[i][..]),
            &self.forms,
            &self.lens,
        )
    }

    // What the dispatcher makes of its windows: the limbs each input loses, the cut inputs'
    // forms, and each output's floor in their batch (0 for a batch in full).
    fn windows(&self) -> BatchWindows<I, O> {
        BatchWindows::new(
            &self.lens,
            &self.forms,
            &batch_cuts(&self.lens, &self.forms, &self.outs),
        )
    }

    // The batch as it is run: its own in full, and under windows the cut inputs', which is the
    // batch the pick and the floors read.
    fn with_cut<R>(&self, f: impl FnOnce(&[&[u64]; I], &[Form<I>; O], &[usize; I]) -> R) -> R {
        if self.top == FULL {
            return self.with_inputs(f);
        }
        let win = self.windows();
        let lens: [usize; I] = std::array::from_fn(|i| self.lens[i] - win.drop[i]);
        let ins = lens.map(|l| vec![u64::MAX; l]);
        f(&std::array::from_fn(|i| &ins[i][..]), &win.forms, &lens)
    }
}

impl<const I: usize, const O: usize> Case for Batch<I, O> {
    fn label(&self) -> String {
        match self.top {
            FULL => format!("{}:{:?}", self.set, self.lens),
            0 => format!("{}:{:?} to {:?}", self.set, self.lens, self.outs),
            top => format!("{}:{:?} top {top}", self.set, self.lens),
        }
    }

    fn cut_longest(&self) -> usize {
        self.with_cut(|_, _, lens| lens.iter().copied().max().unwrap_or(0))
    }

    fn probe(&self, engine: Engine, pass: usize) -> Probe<'static> {
        let (forms, lens, outs) = self.with_cut(|ins, forms, lens| {
            (*forms, *lens, batch_out_lens(ins, forms).map(|l| l.max(1)))
        });
        let floor = self.windows().floor;
        let name = |engine: &str| format!("{engine} {}", self.label());
        match engine {
            Engine::Terms => buffers_probe(name("terms"), lens, outs, pass, move |ins, outs| {
                black_box(batch_mul_terms_from_dyn(ins, &forms, outs, &floor));
            }),
            Engine::Fft(what) => buffers_probe(name(what), lens, outs, pass, move |ins, outs| {
                black_box(fft_batch_mul(ins, &forms, outs));
            }),
            Engine::Ntt => buffers_probe(name("ntt"), lens, outs, pass, move |ins, outs| {
                black_box(ntt_batch_mul_dyn(ins, &forms, outs));
            }),
            // Never under a window: the dispatcher doesn't offer it there.
            Engine::Apart => buffers_probe(name("apart"), lens, outs, pass, move |ins, outs| {
                black_box(fft_batch_apart_mul_at(ins, &forms, outs, None));
            }),
        }
    }

    fn entry_probe(&self, kn: BatchKnobs<'static>, pass: usize) -> Probe<'static> {
        let forms = self.forms;
        buffers_probe(
            format!("entry {}", self.label()),
            self.lens,
            self.outs,
            pass,
            move |ins, outs| {
                black_box(batch_mul_dyn_at(ins, &forms, outs, None, &kn));
            },
        )
    }

    fn facts(&self, kn: &BatchKnobs) -> Vec<BatchFacts> {
        self.with_inputs(|ins, forms, _| batch_facts_at(ins, forms, &self.outs, kn))
    }
}

// A probe on buffers of these limbs, seeded by their place and size: `call` on the inputs and
// the outputs.
fn buffers_probe<const I: usize, const O: usize>(
    name: String,
    lens: [usize; I],
    outs: [usize; O],
    pass: usize,
    mut call: impl FnMut([&[u64]; I], [&mut [u64]; O]) + 'static,
) -> Probe<'static> {
    let ins: [PadBuf; I] =
        std::array::from_fn(|i| pad(lens[i], 31 * (i as u64 + 1) + lens[i] as u64, pass));
    let mut outs: [PadBuf; O] = std::array::from_fn(|k| pad(outs[k], 7 + k as u64, pass));
    Probe::new(name, move || {
        let mut bufs = outs.iter_mut();
        let outs: [&mut [u64]; O] =
            std::array::from_fn(|_| &mut bufs.next().expect("a buffer an output")[..]);
        call(black_box(std::array::from_fn(|i| &ins[i][..])), outs);
    })
}

// A family's inputs from a scatter's point: two of l limbs, and two of r times as many.
pub(super) fn lens_of(l: f64, r: f64) -> [usize; 4] {
    let (l, s) = (l.round() as usize, ((l * r).round() as usize).max(1));
    [l, s, l, s]
}

// A form set's batch from a scatter's point, a of l limbs and b of r times as many (r <= 1). A
// family's takes the top thousandths `top` of each output; a caller's has its kernel's shape:
//
// - a merge's parts are [P, Q] a child (and Hyper's R between them), P the longer by the
//   child's shift, which is the shift of P's first product, with bits a digit doesn't hold;
// - the chain pair is a by two shorter, unequal operands, each product from its shift's limbs up;
// - the AGM's first step is two inputs a limb apart, each output from the limb its frame starts at;
// - a round is a power of the frame's limbs by x'^1..x'^4, each a window of the frame and a limb;
// - a theta group is a square and two products of one value, each as wide as its other operand.
pub(super) fn case(set: usize, l: f64, r: f64, top: usize) -> Shape {
    let lens @ [a, b, ..] = lens_of(l, r);
    let one = Coef::ONE;
    match set {
        MERGE4 => Batch::of(
            set,
            lens,
            bbp_forms(64 * (a - b) as u64 + 21, (a % 2 == 1, false)),
            None,
        ),
        MERGE6 => {
            let c = (a + b) / 2;
            Batch::of(
                set,
                [a, b, c, a, b, c],
                hyper_forms(64 * (a - b) as u64 + 37, (a % 2 == 1, false)),
                None,
            )
        }
        CHAIN_PAIR => Batch::of(set, [a, b, (4 * b / 5).max(1)], PAIR, Some([a + 1; 2])),
        CHAIN_SHORT => {
            // r of 0.25 to 1 puts the multiplier at 2^-7 to 2^-1 of a, a power of two apart per
            // eighth of the range: ln's chunks double.
            let x = ((a as f64) * (-7.0 + 8.0 * (r - 0.25)).exp2())
                .round()
                .max(1.0) as usize;
            let c = (9 * a / 10).max(1);
            Batch::of(set, [x, a, c], PAIR, Some([a, c]))
        }
        AGM_STEP => {
            let full = Batch::full(&[a, a + 1], &AGM_FIRST);
            Batch::of(set, [a, a + 1], AGM_FIRST, Some(full.map(|n| n - a)))
        }
        RECT_ROUND => {
            let x = (b / 4).max(1);
            Batch::of(
                set,
                [a, x, (2 * x).min(a), (3 * x).min(a), (4 * x).min(a)],
                rect_forms::<5, 4>(5),
                Some([a + 1; 4]),
            )
        }
        THETA_GROUP => {
            let c = (a + b) / 2;
            let forms = [
                Form::<6>::zero().with::<0, 0>(one),
                Form::zero().with::<0, 1>(one),
                Form::zero().with::<0, 2>(one),
            ];
            Batch::of(set, [a, c, b, 0, 0, 0], forms, Some([a, c, b]))
        }
        _ => Batch::top(set, lens, family(set), top),
    }
}

// `most` of these batches, each with what it is ordered by: evenly through those that differ in it.
fn spread(mut of: Vec<(usize, Shape)>, most: usize) -> Vec<(usize, Shape)> {
    of.sort_by_key(|f| f.0);
    of.dedup_by_key(|f| f.0);
    let every = of.len().div_ceil(most);
    of.into_iter().step_by(every.max(1)).collect()
}

// The section's reference probe: term by term on a complex form of 512 limbs, on the dedicated
// fast-core single-thread pool so it stays serial and migrates promptly off efficiency cores
// after a sleep. Used by `batch`, `bin_split`, and the non-series NN councils.
pub(super) fn reference() -> f64 {
    on_one_thread(|| {
        let mut p = case(1, 512.0, 1.0, FULL).probe(Engine::Terms, 0);
        let t = Instant::now();
        while t.elapsed().as_millis() < 60 {
            (p.run)();
        }
        (0..5).map(|_| once(&mut p)).fold(f64::INFINITY, f64::min)
    })
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    let n = level.fit_shapes(24);

    // The machine as the section starts. A pooled sweep heats this fanless M1 into what follows
    // it, so each sweep after the first waits for the reference to read within `WARM` of this
    // (the user's word, 2026-12-01; docs/tuning_implementation.md, "What is left", 16).
    let first = reference();
    let most = if matches!(level, Level::Thorough) {
        300.0
    } else {
        60.0
    };
    let rested = |what: &str| {
        let (waited, now) = rest(&reference, first, most);
        if waited >= 1.0 {
            eprintln!(
                "  rested {waited:.0} s before {what}: the reference {:.1}% over its first",
                100.0 * (now - 1.0)
            );
        }
    };

    rested("the floors");
    // The floors under which a batch goes term by term unasked: a two-pass floor sweep comparing
    // forced term-by-term (`terms_to = sparse_to = MAX`) directly against the live tuned
    // `batch_pick.net` (`terms_to = sparse_to = 0`, including its decision overhead).
    let live = BatchKnobs::read();
    let terms_kn = BatchKnobs {
        terms_to: usize::MAX,
        sparse_to: usize::MAX,
        ..live
    };
    let net_kn = BatchKnobs {
        terms_to: 0,
        sparse_to: 0,
        ..live
    };
    let mut sweep_floor = |path: &'static str, sets: &[usize], each: usize, to: f64| {
        let whole = each * sets.len();
        let sized = |s: Shape| (s.cut_longest(), s);
        let in_full = scatter(3000, 3 * whole, (24.0, to), (0.5, 1.0))
            .into_iter()
            .enumerate()
            .map(|(i, (l, r))| sized(case(sets[i % sets.len()], l, r, FULL)))
            .filter(|f| (24..=to as usize).contains(&f.0))
            .collect();
        let cut = scatter3(3000, 3 * whole, (24.0, 3.0 * to), (0.5, 1.0), TOPS)
            .into_iter()
            .enumerate()
            .map(|(i, (l, r, top))| sized(case(sets[i % sets.len()], l, r, top.round() as usize)))
            .filter(|f| (24..=to as usize).contains(&f.0))
            .collect();
        let mut floored = spread(in_full, whole);
        floored.extend(spread(cut, whole / 2));
        let floored = spread(floored, usize::MAX);
        // Keep only shapes where at least one non-Terms engine is eligible.
        let plan: Vec<(usize, Shape)> = floored
            .into_iter()
            .filter(|(_, s)| {
                let facts = s.facts(&net_kn);
                !facts.is_empty() && facts.iter().any(|f| f.can[1] || f.can[2] || f.can[3])
            })
            .collect();
        let longest: Vec<usize> = plan.iter().map(|p| p.0).collect();
        let (runs, least) = measure_twice(level, &|pass| {
            plan.iter()
                .flat_map(|(_, s)| [s.entry_probe(terms_kn, pass), s.entry_probe(net_kn, pass)])
                .collect()
        });
        let under = |t: &[f64]| match pairs(t)
            .iter()
            .position(|&(lower, upper)| lower > (1.0 + level.eps()) * upper)
        {
            Some(0) => longest[0].saturating_sub(1),
            Some(first) => longest[first - 1],
            None => longest[longest.len() - 1],
        };
        let value = under(&least);
        let lp = pairs(&least);
        let (mean, worst) = lost(&lp, |i| longest[i] <= value);
        let evidence = format!(
            "floor sweep {}-{}, {} sizes: the largest size up to which terms is never more than {:.1}% slower than tuned batch_pick.net, on the least of two measurements ({} and {} on each alone); measured time lost mean {:.2}%, worst {:.1}%",
            longest[0],
            longest[longest.len() - 1],
            longest.len(),
            100.0 * level.eps(),
            under(&runs[0]),
            under(&runs[1]),
            100.0 * mean,
            100.0 * worst
        );
        keep(
            "batch",
            &mut out,
            Tuned {
                key: key_of(path),
                value: Value::Int(value as u64),
                evidence,
            },
        );
    };
    sweep_floor("batch.terms_to", &FLOOR_SETS, 2 * n / 7, 320.0);
    sweep_floor("batch.sparse_to", &SPARSE_SETS, 2 * n / 3, 1200.0);

    rested("the static floor");
    // Static pre-NN floor (`batch.static_terms_to`): a^2, a b, b^2 at N = 4096, forced term-by-term
    // directly against the live tuned `batch_static_pick.net` (`terms_to = 0`).
    const N: usize = 4096;
    let lens: Vec<usize> = (3..=9)
        .flat_map(|e| [1usize << e, 3 << (e - 1)])
        .filter(|&l| l >= 16 && l <= 512)
        .collect();
    let static_floor = floor_sweep_whole(level, "batch.static_terms_to", &lens, &|l, pass| {
        let forms = [
            Form::<2>::zero().with::<0, 0>(Coef::ONE),
            Form::zero().with::<0, 1>(Coef::ONE),
            Form::zero().with::<1, 1>(Coef::ONE),
        ];
        let skn = BatchStaticKnobs::read();
        let (a0, b0) = (pad(l, l as u64 * 13, pass), pad(l, l as u64 * 11, pass));
        let mut outs0: [PadBuf; 3] = std::array::from_fn(|k| pad(2 * l, 7 + k as u64, pass));
        let terms_kn = BatchStaticKnobs {
            terms_to: usize::MAX,
            ..skn
        };
        let p_terms = Probe::new(format!("static_terms {l}"), move || {
            let [x, y, z] = &mut outs0;
            black_box(batch_mul_static_at::<N, 2, 3>(
                black_box([&a0, &b0]),
                &forms,
                [x, y, z],
                &terms_kn,
            ))
            .unwrap();
        });
        let (a1, b1) = (pad(l, l as u64 * 13, pass), pad(l, l as u64 * 11, pass));
        let mut outs1: [PadBuf; 3] = std::array::from_fn(|k| pad(2 * l, 7 + k as u64, pass));
        let net_kn = BatchStaticKnobs { terms_to: 0, ..skn };
        let p_net = Probe::new(format!("static_net {l}"), move || {
            let [x, y, z] = &mut outs1;
            black_box(batch_mul_static_at::<N, 2, 3>(
                black_box([&a1, &b1]),
                &forms,
                [x, y, z],
                &net_kn,
            ))
            .unwrap();
        });
        [p_terms, p_net]
    });
    out.push(static_floor);

    out
}
