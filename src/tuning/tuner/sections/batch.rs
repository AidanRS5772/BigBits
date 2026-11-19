//! The batch dispatcher's section: the prices of the kernels mul's equations don't cover, each
//! path's equation on a family of synthetic batches, and the static side's one cutoff.

use std::hint::black_box;

use crate::tuning::tuner::design::{scatter, scatter3, Design};
use crate::tuning::tuner::fit::{fit_named, fit_rel, rel_rms, Fit};
use crate::tuning::tuner::measure::{dump, pad, time_fit, verbose, Level, PadBuf, Probe};
use crate::tuning::tuner::out::{push_fit, Tuned};
use crate::tuning::tuner::sweep::{cutoff_sweep, cutoff_sweep_whole, floor_sweep_whole, ints, keep, key_of, with_knob};
use crate::utils::mul::*;
use crate::utils::FFT_16BIT_CUTOFF;

type Forms = [Form<4>; 3];

// The FFT batch's one-thread equation is fitted from transforms of more points than this (the
// user's say, 2026-11-17). Up to it the batch takes 3 to 10 times term by term's time, and its
// own time follows the exact size, which no smooth form does.
const FFT_FIT_FROM: usize = 128;

// Whether a tune measures the pool's side of the section: the FFT batch's gate and its price
// past it, the NTT's kernels and the NTT batch. Off on this branch (the user's say,
// 2026-11-18): the batch goes onto master's parallel engine first, and until then those knobs
// keep the values in force.
const POOL: bool = false;

// Whether a tune sweeps the static side's cutoff. Off with POOL (the user's say, 2026-11-18):
// the static code changes with the threading, so a tune here is the dynamic dispatcher's on
// one thread.
const STATIC: bool = false;

// The family's form sets. They differ in what the paths' equations count: inputs transformed,
// outputs, terms, terms shifted by whole limbs, and passes with bits.
const FAMILIES: usize = 6;

fn family(which: usize) -> Forms {
    let (one, neg) = (Coef::ONE, Coef::NEG_ONE);
    let c = |sh: u64, neg: bool| Coef { sh, neg };
    let z = Form::<4>::zero;
    match which {
        // a^2, a b, b^2.
        0 => [z().with::<0, 0>(one), z().with::<0, 1>(one), z().with::<1, 1>(one)],
        // (a + i b)(c + i d).
        1 => [z().with::<0, 2>(one).with::<1, 3>(neg), z().with::<0, 3>(one).with::<1, 2>(one), z()],
        // a^2 + b^2 + c^2 + d^2.
        2 => [z().with::<0, 0>(one).with::<1, 1>(one).with::<2, 2>(one).with::<3, 3>(one), z(), z()],
        // Limb shifts, across three outputs.
        3 => [
            z().with::<0, 0>(one).with::<0, 1>(c(64, false)),
            z().with::<1, 2>(one).with::<2, 2>(c(192, true)),
            z().with::<3, 3>(one).with::<0, 3>(c(128, true)),
        ],
        // One product.
        4 => [z().with::<0, 1>(one), z(), z()],
        // Shifts with bits, a limb apart within an output.
        5 => [z().with::<0, 1>(c(7, false)).with::<2, 3>(c(71, true)), z().with::<0, 2>(c(3, false)), z().with::<1, 1>(one)],
        // Past FAMILIES, for the floor's sweep alone: as many terms as transforms, the densest
        // batches `batch.terms_to` decides for. a^2 + a b + b^2.
        6 => [z().with::<0, 0>(one).with::<0, 1>(one).with::<1, 1>(one), z(), z()],
        // Six products of four inputs in two outputs.
        7 => [z().with::<0, 0>(one).with::<1, 1>(one).with::<0, 1>(one), z().with::<2, 2>(one).with::<3, 3>(one).with::<1, 2>(one), z()],
        // And for the sparse floor's sweep alone (`batch.sparse_to`), at most half as many terms
        // as transforms. Two products with an operand in common, as a merge of binary splitting
        // has them: a b, a c.
        8 => [z().with::<0, 1>(one), z().with::<0, 2>(one), z()],
        // Three in a chain, a BBP merge's: a d, b c, b d.
        9 => [z().with::<0, 3>(one), z().with::<1, 2>(one), z().with::<1, 3>(one)],
        // Two that share no operand, in one output: a b + c d.
        _ => [z().with::<0, 1>(one).with::<2, 3>(one), z(), z()],
    }
}

// The form sets the floor's sweep takes: every one that isn't one product and has more than
// half as many terms as transforms.
const FLOOR_SETS: [usize; 7] = [0, 1, 2, 3, 5, 6, 7];

// The sparse floor's: those with at most half as many.
const SPARSE_SETS: [usize; 3] = [8, 9, 10];

// The form sets a fit takes with a window: every one of the family's but the one product, whose
// window is its high product with nothing priced.
const WINDOW_SETS: [usize; 5] = [0, 1, 2, 3, 5];

// How much of each output a batch's windows ask for, in thousandths of its limbs: a tenth to
// all but a twentieth.
const TOPS: (f64, f64) = (100.0, 950.0);

// A shape's `top` with every output in full.
const FULL: usize = 1000;

// A batch of the family: its form set, its inputs' limbs, and the top thousandths of each
// output's limbs its buffers hold (FULL: every output in full; under it, every one a window).
#[derive(Clone, Copy, PartialEq)]
struct Shape {
    family: usize,
    lens: [usize; 4],
    top: usize,
}

fn label(s: &Shape) -> String {
    match s.top {
        FULL => format!("{}:{:?}", s.family, s.lens),
        top => format!("{}:{:?} top {top}", s.family, s.lens),
    }
}

// A batch's inputs from a scatter's point: two of l limbs, and two of r times as many.
fn lens_of(l: f64, r: f64) -> [usize; 4] {
    let (l, s) = (l.round() as usize, ((l * r).round() as usize).max(1));
    [l, s, l, s]
}

// `most` of these batches, each with what it is ordered by: evenly through those that differ in it.
fn spread(mut of: Vec<(usize, Shape)>, most: usize) -> Vec<(usize, Shape)> {
    of.sort_by_key(|f| f.0);
    of.dedup_by_key(|f| f.0);
    let every = of.len().div_ceil(most);
    of.into_iter().step_by(every.max(1)).collect()
}

// `n` batches in full with inputs of `sizes` limbs, two of them a quarter to all of the others'
// length, the form sets in turn.
fn full_shapes(n: usize, sizes: (f64, f64), keep: impl Fn(&Shape) -> bool) -> Vec<Shape> {
    scatter(0, n, sizes, (0.25, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| Shape { family: i % FAMILIES, lens: lens_of(l, r), top: FULL })
        .filter(keep)
        .collect()
}

// As many with windows, over TOPS: the shapes a call with short outputs is priced on.
fn window_shapes(n: usize, sizes: (f64, f64), keep: impl Fn(&Shape) -> bool) -> Vec<Shape> {
    scatter3(0, n, sizes, (0.25, 1.0), TOPS)
        .into_iter()
        .enumerate()
        .map(|(i, (l, r, top))| Shape { family: WINDOW_SETS[i % WINDOW_SETS.len()], lens: lens_of(l, r), top: top.round() as usize })
        .filter(keep)
        .collect()
}

// A design of `shapes`. A set's batches are held out alternately by size, those in full and those
// with windows apart: six steps of the scatter move the size half its range, so a split by rounds
// of the sets puts the two halves at different sizes.
fn held_by_size(shapes: Vec<Shape>) -> Design<Shape> {
    let mut held = vec![false; shapes.len()];
    for family in 0..FAMILIES {
        for windows in [false, true] {
            let mut set: Vec<usize> = (0..shapes.len()).filter(|&i| shapes[i].family == family && (shapes[i].top != FULL) == windows).collect();
            set.sort_by_key(|&i| shapes[i].lens[0]);
            for (rank, i) in set.into_iter().enumerate() {
                held[i] = rank % 2 == 1;
            }
        }
    }
    Design { shapes, held }
}

fn design(n: usize, sizes: (f64, f64), keep: impl Fn(&Shape) -> bool) -> Design<Shape> {
    held_by_size(full_shapes(n, sizes, keep))
}

// A shape's inputs as the shapes and the equations read them: only the lengths matter.
fn with_inputs<R>(s: Shape, f: impl FnOnce(&[&[u64]; 4], &Forms, &[usize; 4]) -> R) -> R {
    let ins = s.lens.map(|l| vec![u64::MAX; l]);
    f(&[&ins[0], &ins[1], &ins[2], &ins[3]], &family(s.family), &s.lens)
}

// A shape's outputs: each one's limbs in full (batch_out_lens), and its buffer's, which hold all
// of them (one limb where it has none) or the top thousandths of them the shape asks for.
fn out_lens(s: Shape) -> ([usize; 3], [usize; 3]) {
    let full = with_inputs(s, |ins, forms, _| batch_out_lens(ins, forms));
    (full, full.map(|l| if s.top == FULL { l.max(1) } else { (l * s.top / FULL).clamp(1, l.max(1)) }))
}

// What the dispatcher makes of a shape's windows: the limbs each input loses, the cut inputs'
// forms, and each output's floor in their batch (0 for a shape in full).
fn windows(s: Shape) -> BatchWindows<4, 3> {
    let forms = family(s.family);
    BatchWindows::new(&s.lens, &forms, &batch_cuts(&s.lens, &forms, &out_lens(s).1))
}

// A shape's batch as it is run: its own in full, and under windows the cut inputs', which is the
// batch the pick prices and the floors read.
fn with_cut<R>(s: Shape, f: impl FnOnce(&[&[u64]; 4], &Forms, &[usize; 4]) -> R) -> R {
    if s.top == FULL {
        return with_inputs(s, f);
    }
    let win = windows(s);
    let lens: [usize; 4] = std::array::from_fn(|i| s.lens[i] - win.drop[i]);
    let ins = lens.map(|l| vec![u64::MAX; l]);
    f(&[&ins[0], &ins[1], &ins[2], &ins[3]], &win.forms, &lens)
}

// The longest input of that batch: what `batch.terms_to` and `batch.sparse_to` are compared with.
fn cut_longest(s: Shape) -> usize {
    with_cut(s, |_, _, lens| lens.iter().copied().max().unwrap_or(0))
}

// Whether a shape's windows leave every term of its forms in the cut batch, which is then one
// component as its forms are: one shape for its transforms, and no product left on its own.
fn keeps_terms(s: Shape) -> bool {
    let terms = |forms: &Forms| forms.iter().map(|f| f.terms().count()).sum::<usize>();
    s.top == FULL || terms(&windows(s).forms) == terms(&family(s.family))
}

// A probe on buffers of these limbs, seeded by their place and size: `call` on the inputs and
// the outputs.
fn buffers_probe(name: String, lens: [usize; 4], outs: [usize; 3], pass: usize, mut call: impl FnMut([&[u64]; 4], [&mut [u64]; 3]) + 'static) -> Probe<'static> {
    let ins: [PadBuf; 4] = std::array::from_fn(|i| pad(lens[i], 31 * (i as u64 + 1) + lens[i] as u64, pass));
    let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(outs[k], 7 + k as u64, pass));
    Probe::new(name, move || {
        let [a, b, c] = &mut outs;
        call(black_box([&ins[0], &ins[1], &ins[2], &ins[3]]), [a, b, c]);
    })
}

// An engine alone, as a pick would run it for a shape: on its batch in full, and under windows
// on the cut inputs' batch (`with_cut`'s), in the buffers the dispatcher has its outputs made
// in. What the dispatcher does around the engine for a window is the same whichever it picks,
// so it is in neither price.
fn probe(name: &str, f: impl Fn([&[u64]; 4], &Forms, [&mut [u64]; 3]) -> [bool; 3] + 'static, s: Shape, pass: usize) -> Probe<'static> {
    let (forms, lens, outs) = with_cut(s, |ins, forms, lens| (*forms, *lens, batch_out_lens(ins, forms)));
    buffers_probe(format!("{name} {}", label(&s)), lens, outs.map(|l| l.max(1)), pass, move |ins, outs| {
        black_box(f(ins, &forms, outs));
    })
}

// Term by term alone, from each output's floor (batch_mul_terms_from_dyn): limb 0 for a shape
// in full, and under windows the cut batch's floors, its products there high products.
fn terms_probe(s: Shape, pass: usize) -> Probe<'static> {
    let floor = windows(s).floor;
    probe("terms", move |ins, forms, outs| batch_mul_terms_from_dyn(ins, forms, outs, &floor), s, pass)
}

// The dispatcher at explicit knobs, on a shape's buffers.
fn dispatch_probe(name: &str, kn: BatchKnobs<'static>, s: Shape, pass: usize) -> Probe<'static> {
    let forms = family(s.family);
    buffers_probe(format!("{name} {}", label(&s)), s.lens, out_lens(s).1, pass, move |ins, outs| {
        black_box(batch_mul_dyn_at(ins, &forms, outs, None, &kn));
    })
}

// Fits t = fixed + b . w to `build`'s probes, judged on those held out, and records the knobs.
// `revised`: the form was already changed once after a rejection, so a miss reads NOISY. Under
// BIGBITS_TUNE_VERBOSE each shape's label, time and prediction go to target/tuning.
fn fit(level: Level, out: &mut Vec<Tuned>, keys: &[&'static str], (what, revised): (&str, bool), (held, labels): (&[bool], Vec<String>), rows: Vec<Vec<f64>>, fixed: Vec<f64>, build: impl FnMut(usize) -> Vec<Probe<'static>>) {
    let timed = time_fit(level, build);
    let fit = fit_named(&format!("batch.{}: {what}", keys[0]), keys, &rows, &timed.ns, &fixed, held, Some(timed.noise));
    if verbose() {
        let mut text = format!("label\theld\tns\tfixed\tpredicted\t{}\n", keys.join("\t"));
        for i in 0..rows.len() {
            let predicted = fixed[i] + rows[i].iter().zip(&fit.beta).map(|(w, b)| w * b).sum::<f64>();
            let row = rows[i].iter().map(|w| format!("{w:e}")).collect::<Vec<_>>().join("\t");
            text += &format!("{}\t{}\t{:e}\t{:e}\t{:e}\t{row}\n", labels[i], held[i] as u8, timed.ns[i], fixed[i], predicted);
        }
        dump(&format!("batch_{}.tsv", keys[0]), &text);
    }
    push_fit(out, keys, &fit, fit.evidence_with(revised) + " (" + what + ")");
}

// Fits the price of a batch past its pool gate: the lesser of alone + wait, `alone` being the
// one-thread equation's price, already fitted, and b . w. Each of the two is fitted to the
// shapes it is the lesser for, in turn, until no shape changes sides; judged on the shapes held
// out, by constants found without them. `keys` name b and then the wait. The dump's `fixed` is
// the one-thread side's price.
fn fit_lesser(level: Level, out: &mut Vec<Tuned>, keys: &[&'static str], what: &str, (held, labels): (&[bool], Vec<String>), rows: Vec<Vec<f64>>, alone: Vec<f64>, build: impl FnMut(usize) -> Vec<Probe<'static>>) {
    let timed = time_fit(level, build);
    let (t, n) = (&timed.ns, timed.ns.len());
    let sides = |i: usize, beta: &[f64], wait: f64| (rows[i].iter().zip(beta).map(|(w, b)| w * b).sum::<f64>(), alone[i] + wait);
    // Both fits on the rows `on` takes, and each row's relative miss under them.
    let solve = |on: &dyn Fn(usize) -> bool| {
        let (mut by_side, mut fit, mut wait) = (vec![true; n], None, 0.0);
        for _ in 0..32 {
            let rows_of = |want: bool| (0..n).filter(|&i| on(i) && by_side[i] == want).collect::<Vec<_>>();
            let (side, rest) = (rows_of(true), rows_of(false));
            // (No shape left that the side-by-side equation is the lesser for: its last fit stands.)
            if side.is_empty() {
                break;
            }
            let f = fit_rel(&side.iter().map(|&i| rows[i].clone()).collect::<Vec<_>>(), &side.iter().map(|&i| t[i]).collect::<Vec<_>>());
            if !rest.is_empty() {
                // One constant on relative error: what the one-thread price leaves, each shape weighed by 1 / t^2.
                let (num, den) = rest.iter().fold((0.0, 0.0), |(num, den), &i| (num + (t[i] - alone[i]) / (t[i] * t[i]), den + 1.0 / (t[i] * t[i])));
                wait = f64::max(num / den, 0.0);
            }
            let next: Vec<bool> = (0..n).map(|i| { let (side, alone) = sides(i, &f.beta, wait); side < alone }).collect();
            let settled = next == by_side;
            (by_side, fit) = (next, Some(f));
            if settled {
                break;
            }
        }
        let fit = fit.expect("a shape to fit");
        let rel: Vec<f64> = (0..n).map(|i| { let (side, alone) = sides(i, &fit.beta, wait); side.min(alone) / t[i] - 1.0 }).collect();
        (fit, wait, rel, by_side)
    };
    let (all, wait, rel, by_side) = solve(&|_| true);
    let (_, _, apart, _) = solve(&|i| !held[i]);
    let held_rel: Vec<f64> = (0..n).filter(|&i| held[i]).map(|i| apart[i]).collect();
    let worst = (0..n).max_by(|&a, &b| rel[a].abs().total_cmp(&rel[b].abs())).map(|i| (i, rel[i]));
    let fit = Fit {
        beta: all.beta.iter().copied().chain([wait]).collect(),
        se: all.se.iter().copied().chain([0.0]).collect(),
        cond: all.cond,
        rel_rms: rel_rms(&rel),
        max_rel: rel.iter().fold(0.0f64, |m, r| m.max(r.abs())),
        worst,
        n,
        held: (!held_rel.is_empty() && held_rel.len() < n).then(|| (held_rel.len(), rel_rms(&held_rel))),
        noise: Some(timed.noise),
        dropped: all.dropped.clone(),
    };
    if verbose() {
        let mut text = format!("label\theld\tns\tfixed\tpredicted\t{}\n", keys[..keys.len() - 1].join("\t"));
        for i in 0..n {
            let row = rows[i].iter().map(|w| format!("{w:e}")).collect::<Vec<_>>().join("\t");
            text += &format!("{}\t{}\t{:e}\t{:e}\t{:e}\t{row}\n", labels[i], held[i] as u8, t[i], alone[i] + wait, (1.0 + rel[i]) * t[i]);
        }
        dump(&format!("batch_{}.tsv", keys[0]), &text);
    }
    let alone_for = by_side.iter().filter(|side| !**side).count();
    push_fit(out, keys, &fit, fit.evidence_with(true) + &format!(" ({what}; the one-thread price the lesser for {alone_for} shapes)"));
}

// Adds `more` to a design, every other one held out.
fn pin<S>(d: &mut Design<S>, more: impl IntoIterator<Item = S>) {
    for (i, s) in more.into_iter().enumerate() {
        d.shapes.push(s);
        d.held.push(i % 2 == 1);
    }
}

// Coefficient counts whose transforms are powers of two on all three primes: `per` to each power
// of two from `lo` to `hi`, the first at the power and the rest within 1% under it. A scatter
// seldom lands on one, and ntt_stages prices them apart.
fn pow2_counts(lo: usize, hi: usize, per: usize) -> Vec<usize> {
    let mut out = Vec::new();
    let mut p = lo.next_power_of_two();
    while p <= hi {
        out.extend((0..per).map(|j| p - j * (p / 512)).filter(|&n| ntt_stages(n)[..3] == [0.0; 3]));
        p *= 2;
    }
    out
}

// A kernel of one operand, fitted over `sizes` limbs and at `pinned`.
fn fit_square(level: Level, out: &mut Vec<Tuned>, keys: &[&'static str], what: (&str, bool), n: usize, sizes: (f64, f64), pinned: &[usize], f: fn(&[u64], &mut [u64]) -> u64, work: impl Fn(usize) -> Vec<f64>) {
    let mut d: Design<usize> = Design::of(0, n, sizes, (1.0, 2.0), |l, _| Some(l.round() as usize));
    pin(&mut d, pinned.iter().copied());
    let rows = d.shapes.iter().map(|&l| work(l)).collect::<Vec<_>>();
    let zero = vec![0.0; rows.len()];
    let labels = d.shapes.iter().map(|l| l.to_string()).collect();
    fit(level, out, keys, what, (&d.held, labels), rows, zero, |pass| {
        d.shapes
            .iter()
            .map(|&l| {
                let (a, mut o) = (pad(l, l as u64 * 29, pass), pad(2 * l, 5, pass));
                Probe::new(format!("{} {l}", keys[0]), move || {
                    black_box(f(black_box(&a), &mut o));
                })
            })
            .collect()
    });
}

// One of hi_sqr_buf's kernels, forced, on windows of w limbs of a square of len limbs: len from
// just over half the window (under that the square is whole) to half as long again (past the
// window an operand's low limbs aren't read). Its multiplications, a term a row or a column
// (`each`), and a shift.
fn fit_hi_square(level: Level, out: &mut Vec<Tuned>, keys: &[&'static str], what: &str, n: usize, windows: (f64, f64), f: fn(&[u64], &mut [u64]) -> u64, each: impl Fn(usize, usize) -> usize) {
    let d: Design<(usize, usize)> = Design::of(0, n, windows, (1.0, 2.0), |w, y| {
        let w = w.round() as usize;
        Some((w, ((w as f64 * (0.55 + 0.95 * (y - 1.0))).round() as usize).max(w / 2 + 2)))
    });
    let rows = d.shapes.iter().map(|&(w, len)| vec![hi_sqr_products(len, 2 * len - 1 - w), each(w, len) as f64, 1.0]).collect::<Vec<_>>();
    let zero = vec![0.0; rows.len()];
    let labels = d.shapes.iter().map(|(w, len)| format!("{len}^2 to {w}")).collect();
    fit(level, out, keys, (what, false), (&d.held, labels), rows, zero, |pass| {
        d.shapes
            .iter()
            .map(|&(w, len)| {
                let (a, mut o) = (pad(len, len as u64 * 41, pass), pad(w, 11, pass));
                Probe::new(format!("{} {len}^2 to {w}", keys[0]), move || {
                    black_box(f(black_box(&a), &mut o));
                })
            })
            .collect()
    });
}

pub fn tune(level: Level) -> Vec<Tuned> {
    let mut out = Vec::new();
    let n = level.fit_shapes(24);
    let live = |out: &[Tuned]| out.iter().for_each(|t| t.set_live("batch").expect("a valid value"));
    if !POOL {
        eprintln!("  batch: the pool's side is left as it is (batch.fft_par, the FFT batch's price past it, the NTT's kernels and the NTT batch)");
    }
    if !STATIC {
        eprintln!("  batch: the static side is left as it is (batch.static_ntt)");
    }

    // The light fits come first and the NTT's last: nothing before them reads an NTT price, and
    // their transforms are what loads an 8 GB machine.
    fit_square(level, &mut out, &["sqr_school_scale", "sqr_school_row", "sqr_school_shift"], ("sqr_buf, 8-96 limbs; W = n^2, n, 1", true), n, (8.0, 96.0), &[], sqr_buf, |l| {
        vec![(l * l) as f64, l as f64, 1.0]
    });
    fit_square(level, &mut out, &["sqr_kara_scale", "sqr_kara_school"], ("karatsuba_sqr_entry_dyn, 48-600 limbs; W = n^1.585, n^2", false), n, (48.0, 600.0), &[], karatsuba_sqr_entry_dyn, |l| {
        vec![karatsuba_cost(l, l), (l * l) as f64]
    });
    fit_square(level, &mut out, &["sqr_fft_scale"], ("fft_sqr_entry, 200-60000 limbs; W = fft_transform_work", false), n, (200.0, 60_000.0), &[], fft_sqr_entry, |l| {
        vec![fft_transform_work(fft_sqr_size(l))]
    });
    // hi_sqr_buf's two kernels, which term by term's windowed squares are priced at: by rows to a
    // tenth past `mul.dyn_partial_sqr`, where the guarded square takes over, and by columns to a
    // third past `mul.hi_sqr_row`, as mul fits hi_mul_buf's.
    let rows_to = 11 * crate::tuning::k::mul::dyn_partial_sqr() / 10;
    let cols_to = (4 * crate::tuning::k::mul::hi_sqr_row() / 3).clamp(16, 256);
    fit_hi_square(level, &mut out, &["hi_sqr_rows_scale", "hi_sqr_rows_row", "hi_sqr_rows_shift"], &format!("hi_sqr_buf_by_rows, windows of 12-{rows_to} limbs of squares 0.55-1.5 times as long; W = its multiplications, rows, 1"), n, (12.0, rows_to as f64), hi_sqr_buf_by_rows, |w, len| len.min(w));
    fit_hi_square(level, &mut out, &["hi_sqr_cols_scale", "hi_sqr_cols_col", "hi_sqr_cols_shift"], &format!("hi_sqr_buf_cols, windows of 2-{cols_to} limbs of squares 0.55-1.5 times as long; W = its multiplications, columns, 1"), n, (2.0, cols_to as f64), hi_sqr_buf_cols, |w, _| w);
    live(&out);

    // Term by term: past its products, a pass a use but the one a product is made in, a
    // constant a product and one a call (the form's one revision: without the two a batch whose
    // products are all made in their outputs had no term, and small ones read 13% low). Its
    // products here are under the FFT's limit. In full, and as many batches with windows, on
    // their cut inputs, where a product is its high product and a pass covers what its output
    // reads: those past the floor, where a pick reads this price.
    let kn = BatchKnobs::read();
    let mut shapes = full_shapes(2 * n, (16.0, 20_000.0), |_| true);
    shapes.extend(window_shapes(2 * n, (64.0, 20_000.0), |s| cut_longest(*s) > kn.terms_to));
    let d = held_by_size(shapes);
    let parts: Vec<(f64, [f64; 4])> = d.shapes.iter().map(|&s| with_cut(s, |_, forms, lens| kn.terms_parts_of(forms, lens, &[true; 3], &windows(s).floor))).collect();
    fit(
        level,
        &mut out,
        &["terms_add", "terms_add_mul", "terms_product", "terms_call"],
        ("batch_mul_terms_from_dyn, in full and on windows' cut batches from their floors, past its products' prices; W = limbs added whole, with bits (and a guarded high product's guard limbs), the output a product is made in apart, products, 1", true),
        (&d.held, d.shapes.iter().map(label).collect()),
        parts.iter().map(|p| p.1.to_vec()).collect(),
        parts.iter().map(|p| p.0).collect(),
        |pass| d.shapes.iter().map(|&s| terms_probe(s, pass)).collect(),
    );

    // The FFT batch has a pool gate and an equation for each side of it. The gate first: it reads
    // no equation, and each equation is fitted on the shapes it is read for.
    // `batch.fft_par`'s two ends: no batch handed to the pool, and every one.
    let ends = ints(&[1 << 40, 0]);
    // (A shape with windows by its cut batch, which is what the engine is handed.)
    let fft_counts = |s: Shape| with_cut(s, |ins, forms, lens| batch_fft_counts(&fft_batch_shape(ins, forms), forms, lens));
    let sound = |s: &Shape| with_cut(*s, |ins, forms, _| fft_batch_sound(ins, forms));
    // Batches of every count of tasks, in order of the points each would hand to the pool, each
    // on one thread and side by side. One cut for all of them.
    let handed = |s: Shape| { let (m, c) = fft_counts(s); c.handed() * m };
    if POOL {
        let gated: Vec<(usize, Shape)> = scatter(1000, 6 * n, (150.0, 6000.0), (0.5, 1.0))
            .into_iter()
            .enumerate()
            .map(|(i, (l, r))| Shape { family: i % FAMILIES, lens: lens_of(l, r), top: FULL })
            .map(|s| (handed(s), s))
            .filter(|&(h, _)| (2000..=60_000).contains(&h))
            .collect();
        // As many batches as a fit takes shapes, evenly through them.
        let gated = spread(gated, 2 * n);
        let cuts: Vec<usize> = gated.iter().map(|g| g.0).collect();
        let gate = cutoff_sweep_whole(level, "batch.fft_par", &cuts, 0, &|h, pass| {
            let s = gated[cuts.binary_search(&h).expect("one of the sweep's own sizes")].1;
            [0, 1].map(|side| with_knob("batch.fft_par", &ends[side], probe("fft_par", fft_batch_mul, s, pass)))
        });
        keep("batch", &mut out, gate);
    }
    let gate = crate::tuning::k::batch::fft_par();

    // On one thread: the shapes under the gate just swept, which are the ones the pick reads this
    // equation for, from transforms of more than FFT_FIT_FROM points. The scatter reaches the
    // longest input a batch of one product has there (two points a limb of the product, one
    // transform handed over).
    let longest = (0.4 * gate as f64).clamp(64.0, 14_000.0);
    let under = |s: &Shape| sound(s) && !fft_batch_par_at(handed(*s), gate) && fft_counts(*s).0 > FFT_FIT_FROM;
    // Half as many batches again with windows, whose cut batch is the one priced and run: inputs
    // up to three times as long, as a window cuts them, and those whose windows keep every term,
    // so that the cut batch is one component, as the dispatcher would hand it over.
    let mut shapes = full_shapes(4 * n, (16.0, longest), under);
    shapes.extend(window_shapes(2 * n, (32.0, 3.0 * longest), |s| keeps_terms(*s) && under(s)));
    let d = held_by_size(shapes);
    if !d.shapes.is_empty() {
        let rows = d.shapes.iter().map(|&s| { let (m, c) = fft_counts(s); batch_fft_parts(m, &c).to_vec() }).collect::<Vec<_>>();
        let zero = vec![0.0; rows.len()];
        fit(
            level,
            &mut out,
            &["fft_transform_o1", "fft_transform_o3", "fft_transform_o5", "fft_transform_o7", "fft_transform_o9", "fft_point_in", "fft_point_out", "fft_shifted", "fft_term", "fft_call"],
            ("fft_batch_mul on one thread, under its pool gate, from transforms of 129 points, on batches in full and on windows' cut batches; W = transforms' n log2 n at a size of odd part 1, 3, 5, 7, 9, inputs m, outputs m, shifted terms m, terms, 1", true),
            (&d.held, d.shapes.iter().map(label).collect()),
            rows,
            zero,
            |pass| d.shapes.iter().map(|&s| with_knob("batch.fft_par", &ends[0], probe("fft", fft_batch_mul, s, pass))).collect(),
        );
        live(&out);
    }

    // And past the gate, as it ships: the lesser of the one-thread price just fitted, a wait
    // more, and the side-by-side equation.
    let d = design(4 * n, (150.0, 14_000.0), |s| sound(s) && fft_batch_par_at(handed(*s), gate));
    if POOL && !d.shapes.is_empty() {
        let eq = BatchKnobs::read().eq;
        let counts: Vec<(usize, BatchCounts)> = d.shapes.iter().map(|&s| fft_counts(s)).collect();
        let alone = counts.iter().map(|(m, c)| batch_fft_parts(*m, c).iter().zip(&eq.fft).map(|(w, price)| w * price).sum()).collect();
        fit_lesser(
            level,
            &mut out,
            &["fft_pool_lead", "fft_pool_in", "fft_pool_term", "fft_pool_handed", "fft_pool_call", "fft_pool_wait"],
            "fft_batch_mul past its pool gate: the lesser of its one-thread price and a wait, and W = work of a stage's first transform, points of the inputs' transforms handed over, terms m, tasks handed over, 1",
            (&d.held, d.shapes.iter().map(label).collect()),
            counts.iter().map(|(m, c)| batch_fft_pool_parts(*m, c).to_vec()).collect(),
            alone,
            |pass| d.shapes.iter().map(|&s| probe("fft pool", fft_batch_mul, s, pass)).collect(),
        );
    }
    live(&out);

    // The floors under which a sparse batch goes term by term unasked: the dispatcher with a
    // floor past every size against the dispatcher with none, which prices the batch with the
    // equations just fitted, by the longest input. One cut for every form set a floor is for, and
    // the largest under which term by term never loses (the user's say): a floor decides without
    // looking. `at` gives the dispatcher's knobs with the floor swept at a value and the other
    // floor out of the way.
    let kn = BatchKnobs::read();
    let mut sweep_floor = |path: &'static str, sets: &[usize], to: f64, at: &dyn Fn(usize) -> BatchKnobs<'static>| {
        // (By the longest input: `spread` takes them evenly through its sizes.)
        let in_full = scatter(3000, 6 * n, (24.0, to), (0.5, 1.0))
            .into_iter()
            .enumerate()
            .map(|(i, (l, r))| (l.round() as usize, Shape { family: sets[i % sets.len()], lens: lens_of(l, r), top: FULL }))
            .collect();
        // Half as many again with windows, by the longest input of the cut batch, which is what
        // a floor reads: inputs up to three times the sweep's sizes, as a window cuts them.
        let cut = scatter3(3000, 6 * n, (24.0, 3.0 * to), (0.5, 1.0), TOPS)
            .into_iter()
            .enumerate()
            .map(|(i, (l, r, top))| Shape { family: sets[i % sets.len()], lens: lens_of(l, r), top: top.round() as usize })
            .map(|s| (cut_longest(s), s))
            .filter(|f| (24..=to as usize).contains(&f.0))
            .collect();
        // (Where the two meet at a size, the batch in full is the one kept: it comes first.)
        let mut floored = spread(in_full, 2 * n);
        floored.extend(spread(cut, n));
        let floored = spread(floored, usize::MAX);
        let longest: Vec<usize> = floored.iter().map(|f| f.0).collect();
        let floor = floor_sweep_whole(level, path, &longest, &|l, pass| {
            let s = floored[longest.binary_search(&l).expect("one of the sweep's own sizes")].1;
            [usize::MAX, 0].map(|floor| dispatch_probe(key_of(path), at(floor), s, pass))
        });
        keep("batch", &mut out, floor);
    };
    sweep_floor("batch.terms_to", &FLOOR_SETS, 320.0, &|terms_to| BatchKnobs { terms_to, sparse_to: 0, ..kn });
    // The sparse floor, on its own form sets and to sizes where a transform has won on each.
    sweep_floor("batch.sparse_to", &SPARSE_SETS, 1200.0, &|sparse_to| BatchKnobs { terms_to: 0, sparse_to, ..kn });

    // The static side's cutoff: a^2, a b, b^2 at N = 8192, term by term against the NTT batch,
    // over the span 2 n - 1.
    const N: usize = 8192;
    let spans: Vec<usize> = (3..=12).flat_map(|e| [1usize << e, 3 << (e - 1)]).map(|s| s | 1).chain([N - 1]).collect();
    let static_cutoff = |level: Level| cutoff_sweep(level, "batch.static_ntt", &spans, None, 1, &|span, pass| {
        let forms = [Form::<2>::zero().with::<0, 0>(Coef::ONE), Form::zero().with::<0, 1>(Coef::ONE), Form::zero().with::<1, 1>(Coef::ONE)];
        [usize::MAX, 0].map(|static_ntt| {
            let l = (span + 1) / 2;
            let (a, b) = (pad(l, l as u64 * 13, pass), pad(l, l as u64 * 11, pass));
            let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(2 * l, 7 + k as u64, pass));
            Probe::new(format!("static {span}"), move || {
                let [x, y, z] = &mut outs;
                black_box(batch_mul_static_at::<N, 2, 3>(black_box([&a, &b]), &forms, [x, y, z], static_ntt)).unwrap();
            })
        })
    });
    if STATIC {
        out.push(static_cutoff(level));
    }

    if !POOL {
        return out;
    }
    // The NTT's kernels, past the FFT's limits, with power-of-two sizes pinned: a few to a power,
    // as the level's shapes go.
    let per = (n / 24).max(1);
    let pinned: Vec<usize> = pow2_counts(132_000, 1_000_000, per).into_iter().map(|n| n / 2).collect();
    fit_square(level, &mut out, &["ntt_sqr_r2", "ntt_sqr_r3", "ntt_sqr_r5", "ntt_sqr_pow2"], ("ntt_sqr_entry_dyn, 66000-500000 limbs; W = points x stages of radix 2, 3, 5, and of 2 in a power of two", true), n, (66_000.0, 500_000.0), &pinned, ntt_sqr_entry_dyn, |l| {
        ntt_stages(2 * l - 1).to_vec()
    });
    let fits = |l: usize, s: usize| l + s - 1 > FFT_16BIT_CUTOFF && l + s < 1_000_000;
    let mut d: Design<(usize, usize)> = Design::of(0, n, (40_000.0, 300_000.0), (1.0, 4.0), |s, r| {
        let (s, l) = (s.round() as usize, (s * r).round() as usize);
        fits(l, s).then_some((l, s))
    });
    // Its pinned products are square and three to one in turn.
    let pinned = pow2_counts(FFT_16BIT_CUTOFF + 2, 999_999, per).into_iter().enumerate().map(|(i, n)| (n - n / [2, 4][i % 2], n / [2, 4][i % 2]));
    pin(&mut d, pinned.filter(|&(l, s)| fits(l, s)));
    let rows = d.shapes.iter().map(|&(l, s)| ntt_stages(l + s - 1).to_vec()).collect::<Vec<_>>();
    let zero = vec![0.0; rows.len()];
    let labels = d.shapes.iter().map(|(l, s)| format!("{l}x{s}")).collect();
    fit(level, &mut out, &["ntt_mul_r2", "ntt_mul_r3", "ntt_mul_r5", "ntt_mul_pow2"], ("ntt_entry_dyn past the FFT's limit; W = points x stages of radix 2, 3, 5, and of 2 in a power of two", true), (&d.held, labels), rows, zero, |pass| {
        d.shapes
            .iter()
            .map(|&(l, s)| {
                let (a, b, mut o) = (pad(l, l as u64 * 31, pass), pad(s, s as u64 * 17, pass), pad(l + s, 3, pass));
                Probe::new(format!("ntt_entry_dyn {l}x{s}"), move || {
                    black_box(ntt_entry_dyn(black_box(&a), black_box(&b), &mut o));
                })
            })
            .collect()
    });
    live(&out);

    // The NTT batch, on the shapes its equation is read for: where the FFT isn't sound. Its
    // probes' buffers are all held at once, so the shapes are kept to what 8 GB takes easily.
    let read = |s: &Shape| with_inputs(*s, |ins, forms, _| !fft_batch_sound(ins, forms) && ntt_batch_sound(ins, forms));
    let ntt_par = crate::tuning::k::mul::ntt_par();
    let parts = |s: Shape| with_inputs(s, |ins, forms, lens| {
        let shape = ntt_batch_shape(ins, forms);
        batch_ntt_parts(shape.digits as usize, &batch_ntt_counts(&shape, forms, lens), ntt_par)
    });
    let mut d = design(3 * n, (16_000.0, 130_000.0), read);
    // Each form set just under each power of two of span, where a transform is one.
    let pinned = (16..=18).flat_map(|e| (0..FAMILIES).map(move |family| Shape { family, lens: [(1 << (e - 1)) - 8; 4], top: FULL }));
    pin(&mut d, pinned.step_by(4 / per.min(4)).filter(|s| read(s) && parts(*s)[3] > 0.0));
    // (parts[3]: the stages of a power-of-two size that the call waits for in turn.)
    let rows = d.shapes.iter().map(|&s| parts(s).to_vec()).collect::<Vec<_>>();
    let zero = vec![0.0; rows.len()];
    fit(
        level,
        &mut out,
        &["ntt_transform_r2", "ntt_transform_r3", "ntt_transform_r5", "ntt_transform_pow2", "ntt_side_r2", "ntt_side_r3", "ntt_side_r5", "ntt_side_pow2", "ntt_term", "ntt_shifted", "ntt_coef", "ntt_call"],
        ("ntt_batch_mul_dyn where the FFT isn't sound; W = points x stages of radix 2, 3, 5, and of 2 in a power of two, of the transforms waited for in turn and of those beside them, terms points, shifted terms points, outputs span, 1", true),
        (&d.held, d.shapes.iter().map(label).collect()),
        rows,
        zero,
        |pass| d.shapes.iter().map(|&s| probe("ntt", ntt_batch_mul_dyn, s, pass)).collect(),
    );
    out
}
