//! The batch dispatcher's section: the prices of the kernels mul's equations don't cover, each
//! path's equation on a family of synthetic batches, and the static side's one cutoff.

use std::hint::black_box;

use crate::tuning::tuner::design::{scatter, Design};
use crate::tuning::tuner::fit::{fit_named, fit_rel, rel_rms, Fit};
use crate::tuning::tuner::measure::{dump, pad, time_fit, verbose, Level, PadBuf, Probe};
use crate::tuning::tuner::out::{push_fit, Tuned};
use crate::tuning::tuner::sweep::{cutoff_sweep, cutoff_sweep_whole, floor_sweep_whole, ints, keep, with_knob};
use crate::utils::mul::*;
use crate::utils::FFT_16BIT_CUTOFF;

type Forms = [Form<4>; 3];
type Engine = fn([&[u64]; 4], &Forms, [&mut [u64]; 3]) -> [bool; 3];

// The FFT batch's one-thread equation is fitted from transforms of more points than this (the
// user's say, 2026-11-17). Up to it the batch takes 3 to 10 times term by term's time, and its
// own time follows the exact size, which no smooth form does.
const FFT_FIT_FROM: usize = 128;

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
        _ => [z().with::<0, 0>(one).with::<1, 1>(one).with::<0, 1>(one), z().with::<2, 2>(one).with::<3, 3>(one).with::<1, 2>(one), z()],
    }
}

// The form sets the floor's sweep takes: every one that isn't one product.
const FLOOR_SETS: [usize; 7] = [0, 1, 2, 3, 5, 6, 7];

// A batch of the family: its form set, and its inputs' limbs.
#[derive(Clone, Copy, PartialEq)]
struct Shape {
    family: usize,
    lens: [usize; 4],
}

// `n` batches with inputs of `sizes` limbs, two of them a quarter to all of the others' length,
// the form sets in turn. A set's batches are held out alternately by size: six steps of the
// scatter move the size half its range, so a split by rounds of the sets puts the two halves at
// different sizes.
fn design(n: usize, sizes: (f64, f64), keep: impl Fn(&Shape) -> bool) -> Design<Shape> {
    let shapes: Vec<Shape> = scatter(0, n, sizes, (0.25, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| {
            let (l, s) = (l.round() as usize, ((l * r).round() as usize).max(1));
            Shape { family: i % FAMILIES, lens: [l, s, l, s] }
        })
        .filter(keep)
        .collect();
    let mut held = vec![false; shapes.len()];
    for family in 0..FAMILIES {
        let mut set: Vec<usize> = (0..shapes.len()).filter(|&i| shapes[i].family == family).collect();
        set.sort_by_key(|&i| shapes[i].lens[0]);
        for (rank, i) in set.into_iter().enumerate() {
            held[i] = rank % 2 == 1;
        }
    }
    Design { shapes, held }
}

// A shape's inputs as the shapes and the equations read them: only the lengths matter.
fn with_inputs<R>(s: Shape, f: impl FnOnce(&[&[u64]; 4], &Forms, &[usize; 4]) -> R) -> R {
    let ins = s.lens.map(|l| vec![u64::MAX; l]);
    f(&[&ins[0], &ins[1], &ins[2], &ins[3]], &family(s.family), &s.lens)
}

fn probe(name: &str, f: Engine, s: Shape, pass: usize) -> Probe<'static> {
    let forms = family(s.family);
    let ins: [PadBuf; 4] = std::array::from_fn(|i| pad(s.lens[i], 31 * (i as u64 + 1) + s.lens[i] as u64, pass));
    let lens = batch_out_lens(&[&ins[0], &ins[1], &ins[2], &ins[3]], &forms);
    let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(lens[k].max(1), 7 + k as u64, pass));
    Probe::new(format!("{name} {} {:?}", s.family, s.lens), move || {
        let [a, b, c] = &mut outs;
        black_box(f(black_box([&ins[0], &ins[1], &ins[2], &ins[3]]), &forms, [a, b, c]));
    })
}

// The dispatcher at explicit knobs.
fn dispatch_probe(name: &str, kn: BatchKnobs<'static>, s: Shape, pass: usize) -> Probe<'static> {
    let forms = family(s.family);
    let ins: [PadBuf; 4] = std::array::from_fn(|i| pad(s.lens[i], 31 * (i as u64 + 1) + s.lens[i] as u64, pass));
    let lens = batch_out_lens(&[&ins[0], &ins[1], &ins[2], &ins[3]], &forms);
    let mut outs: [PadBuf; 3] = std::array::from_fn(|k| pad(lens[k].max(1), 7 + k as u64, pass));
    Probe::new(format!("{name} {} {:?}", s.family, s.lens), move || {
        let [a, b, c] = &mut outs;
        black_box(batch_mul_dyn_at(black_box([&ins[0], &ins[1], &ins[2], &ins[3]]), &forms, [a, b, c], None, &kn));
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
    let label = |s: &Shape| format!("{}:{:?}", s.family, s.lens);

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

    // Term by term: past its products, a pass a use. Its products here are under the FFT's limit.
    let kn = BatchKnobs::read();
    let d = design(2 * n, (16.0, 20_000.0), |_| true);
    let parts: Vec<(f64, [f64; 2])> = d.shapes.iter().map(|&s| with_inputs(s, |_, forms, lens| kn.terms_parts(forms, lens))).collect();
    fit(
        level,
        &mut out,
        &["terms_add", "terms_add_mul"],
        ("batch_mul_terms_dyn past its products' prices; W = limbs added whole, with bits", false),
        (&d.held, d.shapes.iter().map(label).collect()),
        parts.iter().map(|p| p.1.to_vec()).collect(),
        parts.iter().map(|p| p.0).collect(),
        |pass| d.shapes.iter().map(|&s| probe("terms", batch_mul_terms_dyn, s, pass)).collect(),
    );

    // The FFT batch has a pool gate and an equation for each side of it. The gate first: it reads
    // no equation, and each equation is fitted on the shapes it is read for.
    // `batch.fft_par`'s two ends: no batch handed to the pool, and every one.
    let ends = ints(&[1 << 40, 0]);
    let fft_counts = |s: Shape| with_inputs(s, |ins, forms, lens| batch_fft_counts(&fft_batch_shape(ins, forms), forms, lens));
    let sound = |s: &Shape| with_inputs(*s, |ins, forms, _| fft_batch_sound(ins, forms));
    // Batches of every count of tasks, in order of the points each would hand to the pool, each
    // on one thread and side by side. One cut for all of them.
    let handed = |s: Shape| { let (m, c) = fft_counts(s); c.handed() * m };
    let mut gated: Vec<(usize, Shape)> = scatter(1000, 6 * n, (150.0, 6000.0), (0.5, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| Shape { family: i % FAMILIES, lens: [l.round() as usize, (l * r).round() as usize, l.round() as usize, (l * r).round() as usize] })
        .map(|s| (handed(s), s))
        .filter(|&(h, _)| (2000..=60_000).contains(&h))
        .collect();
    gated.sort_by_key(|g| g.0);
    gated.dedup_by_key(|g| g.0);
    // As many batches as a fit takes shapes, evenly through them.
    let every = gated.len().div_ceil(2 * n);
    let gated: Vec<(usize, Shape)> = gated.into_iter().step_by(every.max(1)).collect();
    let cuts: Vec<usize> = gated.iter().map(|g| g.0).collect();
    let gate = cutoff_sweep_whole(level, "batch.fft_par", &cuts, 0, &|h, pass| {
        let s = gated[cuts.binary_search(&h).expect("one of the sweep's own sizes")].1;
        [0, 1].map(|side| with_knob("batch.fft_par", &ends[side], probe("fft_par", fft_batch_mul, s, pass)))
    });
    keep("batch", &mut out, gate);
    let gate = crate::tuning::k::batch::fft_par();

    // On one thread: the shapes under the gate just swept, which are the ones the pick reads this
    // equation for, from transforms of more than FFT_FIT_FROM points. The scatter reaches the
    // longest input a batch of one product has there (two points a limb of the product, one
    // transform handed over).
    let longest = (0.4 * gate as f64).clamp(64.0, 14_000.0);
    let d = design(4 * n, (16.0, longest), |s| sound(s) && !fft_batch_par_at(handed(*s), gate) && fft_counts(*s).0 > FFT_FIT_FROM);
    if !d.shapes.is_empty() {
        let rows = d.shapes.iter().map(|&s| { let (m, c) = fft_counts(s); batch_fft_parts(m, &c).to_vec() }).collect::<Vec<_>>();
        let zero = vec![0.0; rows.len()];
        fit(
            level,
            &mut out,
            &["fft_transform_o1", "fft_transform_o3", "fft_transform_o5", "fft_transform_o7", "fft_transform_o9", "fft_point_in", "fft_point_out", "fft_shifted", "fft_term", "fft_call"],
            ("fft_batch_mul on one thread, under its pool gate, from transforms of 129 points; W = transforms' n log2 n at a size of odd part 1, 3, 5, 7, 9, inputs m, outputs m, shifted terms m, terms, 1", true),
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
    if !d.shapes.is_empty() {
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

    // The floor under which a sparse batch goes term by term unasked: the dispatcher with its
    // floor past every size against the dispatcher with none, which prices the batch with the
    // equations just fitted, by the longest input. One cut for every form set, and the largest
    // under which term by term never loses (the user's say): a floor decides without looking.
    let kn = BatchKnobs::read();
    let mut floored: Vec<(usize, Shape)> = scatter(3000, 6 * n, (24.0, 320.0), (0.5, 1.0))
        .into_iter()
        .enumerate()
        .map(|(i, (l, r))| (l.round() as usize, Shape { family: FLOOR_SETS[i % FLOOR_SETS.len()], lens: [l.round() as usize, (l * r).round() as usize, l.round() as usize, (l * r).round() as usize] }))
        .collect();
    floored.sort_by_key(|f| f.0);
    floored.dedup_by_key(|f| f.0);
    let every = floored.len().div_ceil(2 * n);
    let floored: Vec<(usize, Shape)> = floored.into_iter().step_by(every.max(1)).collect();
    let longest: Vec<usize> = floored.iter().map(|f| f.0).collect();
    let floor = floor_sweep_whole(level, "batch.terms_to", &longest, &|l, pass| {
        let s = floored[longest.binary_search(&l).expect("one of the sweep's own sizes")].1;
        [usize::MAX, 0].map(|terms_to| dispatch_probe("terms_to", BatchKnobs { terms_to, ..kn }, s, pass))
    });
    keep("batch", &mut out, floor);

    // The static side's cutoff: a^2, a b, b^2 at N = 8192, term by term against the NTT batch,
    // over the span 2 n - 1.
    const N: usize = 8192;
    let spans: Vec<usize> = (3..=12).flat_map(|e| [1usize << e, 3 << (e - 1)]).map(|s| s | 1).chain([N - 1]).collect();
    out.push(cutoff_sweep(level, "batch.static_ntt", &spans, None, 1, &|span, pass| {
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
    }));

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
    let pinned = (16..=18).flat_map(|e| (0..FAMILIES).map(move |family| Shape { family, lens: [(1 << (e - 1)) - 8; 4] }));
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
