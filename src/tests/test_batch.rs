//! The batch engines: quadratic forms of several inputs on shared transforms. The oracle is schoolbook
//! (mul_ref) with shifts and signed sums done here on plain vectors, sharing nothing with the code
//! under test. A checked entry redoes a wrong FFT, so the arithmetic is tested through
//! fft_batch_mul_raw, as the other FFT entries' is through theirs.
use super::{fft_worst_operand, mul_ref, rand_nonzero_vec, structured_vec, FFT_WORST_KINDS};
use crate::utils::mul::*;
use crate::utils::verify::Residues;
use crate::utils::{CapacityError, FFT_COEF_ROOM, FFT_FOLD_TRIGGER, NTT_COEF_ROOM};
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};
use rustfft::num_complex::Complex;
use std::cmp::Ordering;

const POISON: u64 = 0xDEAD_BEEF_DEAD_BEEF;

fn c(sh: u64, neg: bool) -> Coef {
    Coef { sh, neg }
}

fn trimmed(x: &[u64]) -> &[u64] {
    &x[..x.iter().rposition(|&l| l != 0).map_or(0, |i| i + 1)]
}

// x << sh.
fn shl(x: &[u64], sh: u64) -> Vec<u64> {
    let (off, bit) = ((sh / 64) as usize, (sh % 64) as u32);
    let mut v = vec![0u64; off + x.len() + 1];
    for (i, &l) in x.iter().enumerate() {
        v[off + i] |= l << bit;
        if bit != 0 {
            v[off + i + 1] |= l >> (64 - bit);
        }
    }
    v
}

fn add(acc: &mut Vec<u64>, x: &[u64]) {
    if acc.len() < x.len() + 1 {
        acc.resize(x.len() + 1, 0);
    }
    let mut carry = 0u128;
    for (i, slot) in acc.iter_mut().enumerate() {
        let t = *slot as u128 + x.get(i).copied().unwrap_or(0) as u128 + carry;
        *slot = t as u64;
        carry = t >> 64;
    }
    if carry != 0 {
        acc.push(carry as u64);
    }
}

fn cmp(a: &[u64], b: &[u64]) -> Ordering {
    let (a, b) = (trimmed(a), trimmed(b));
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

// a - b for a >= b, trimmed.
fn sub(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = a.to_vec();
    let mut borrow = 0u64;
    for (i, slot) in out.iter_mut().enumerate() {
        let (d, b1) = slot.overflowing_sub(b.get(i).copied().unwrap_or(0));
        let (d, b2) = d.overflowing_sub(borrow);
        *slot = d;
        borrow = (b1 | b2) as u64;
    }
    assert_eq!(borrow, 0, "sub: a < b");
    trimmed(&out).to_vec()
}

// A form's value by schoolbook: (negative, magnitude), the magnitude trimmed.
fn form_ref<const I: usize>(inputs: &[&[u64]; I], form: &Form<I>) -> (bool, Vec<u64>) {
    let (mut pos, mut neg) = (vec![0u64], vec![0u64]);
    for (a, b, coef) in form.terms() {
        let (xa, xb) = (trimmed(inputs[a]), trimmed(inputs[b]));
        if xa.is_empty() || xb.is_empty() {
            continue;
        }
        let term = shl(&mul_ref(xa, xb), coef.sh);
        add(if coef.neg { &mut neg } else { &mut pos }, &term);
    }
    match cmp(&pos, &neg) {
        Ordering::Less => (true, sub(&neg, &pos)),
        _ => (false, sub(&pos, &neg)),
    }
}

// One entry on poisoned outputs of batch_out_lens + extra limbs: each output's sign and buffer.
fn run<const I: usize, const O: usize>(
    entry: impl FnOnce([&[u64]; I], &[Form<I>; O], [&mut [u64]; O]) -> [bool; O],
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
) -> [(bool, Vec<u64>); O] {
    let lens = batch_out_lens(&inputs, forms);
    let mut bufs: [Vec<u64>; O] = std::array::from_fn(|k| vec![POISON; lens[k] + extra]);
    let mut left = bufs.iter_mut();
    let outs: [&mut [u64]; O] = std::array::from_fn(|_| left.next().unwrap().as_mut_slice());
    let signs = entry(inputs, forms, outs);
    let mut k = 0;
    bufs.map(|buf| {
        k += 1;
        (signs[k - 1], buf)
    })
}

// fft_batch_mul_at with its split of the shifts and its guards as given: the outputs, and each one's
// route.
fn run_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    split: BatchSplit<I>,
    gate: bool,
    fold: bool,
) -> ([(bool, Vec<u64>); O], [BatchRoute; O]) {
    let mut routes = [BatchRoute::Terms; O];
    let got = run(
        |i, f, o| {
            let done = fft_batch_mul_at(i, f, o, split, gate, fold);
            routes = done.map(|(_, route)| route);
            done.map(|(neg, _)| neg)
        },
        inputs,
        forms,
        extra,
    );
    (got, routes)
}

fn assert_outputs<const I: usize, const O: usize>(
    got: &[(bool, Vec<u64>); O],
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    what: &str,
) {
    for k in 0..O {
        let (neg, mut want) = form_ref(inputs, &forms[k]);
        let (got_neg, got) = &got[k];
        assert!(
            want.len() <= got.len(),
            "{what}: output {k} is too short for the oracle"
        );
        want.resize(got.len(), 0);
        if let Some(i) = (0..got.len()).find(|&i| got[i] != want[i]) {
            panic!(
                "{what}: output {k} limb {i} of {}: {:#x}, want {:#x}",
                got.len(),
                got[i],
                want[i]
            );
        }
        assert_eq!(*got_neg, neg, "{what}: output {k} sign");
    }
}

// The three entries against the oracle: the checked one, the term-by-term one, and the raw FFT
// where the batch is sound, which must also read under the trigger.
fn check<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    what: &str,
) {
    let got = run(fft_batch_mul::<I, O>, inputs, forms, extra);
    assert_outputs(&got, &inputs, forms, &format!("{what} (fft_batch_mul)"));
    let again = check_at(inputs, forms, extra, BatchSplit::Solved, what);
    assert_eq!(again, got, "{what}: fft_batch_mul_at");
}

// check under a forced split of the shifts: every split gives the same outputs, by spending each
// term's shift in other places. Returns the checked entry's outputs.
fn check_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    split: BatchSplit<I>,
    what: &str,
) -> [(bool, Vec<u64>); O] {
    let what = &format!("{what} {split:?}");
    let shape = fft_batch_shape_at(&inputs, forms, split);
    // Its route: the FFT's own outputs while the batch is sound (a right output is never redone),
    // else term by term.
    let (got, routes) = run_at(inputs, forms, extra, split, true, true);
    assert_outputs(&got, &inputs, forms, &format!("{what} (fft_batch_mul_at)"));
    let want = if shape.digits != 0 && shape.sound {
        BatchRoute::Fft
    } else {
        BatchRoute::Terms
    };
    assert_eq!(routes, [want; O], "{what}: route under {shape:?}");
    let terms = run(batch_mul_terms_dyn::<I, O>, inputs, forms, extra);
    assert_outputs(&terms, &inputs, forms, &format!("{what} (terms)"));
    if shape.sound {
        check_raw_at(inputs, forms, extra, split, what);
    }
    // The same split is one of the NTT's too: its pre-shifts are under a limb.
    check_ntt(inputs, forms, extra, split, what);
    got
}

// The two NTT engines against the oracle under a split of the shifts: the dynamic one, with its
// route, and the static one at the least of the tests' Ns that holds the outputs. Returns the
// static engine's routes, where it ran.
fn check_ntt<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    split: BatchSplit<I>,
    what: &str,
) -> Option<[BatchRoute; O]> {
    let shape = ntt_batch_shape_at(&inputs, forms, split);
    let mut routes = [BatchRoute::Terms; O];
    let got = run(
        |i, f, o| {
            let done = ntt_batch_mul_dyn_at(i, f, o, split);
            routes = done.map(|(_, route)| route);
            done.map(|(neg, _)| neg)
        },
        inputs,
        forms,
        extra,
    );
    assert_outputs(&got, &inputs, forms, &format!("{what} (ntt dyn)"));
    let want = if shape.digits != 0 && shape.sound {
        BatchRoute::Ntt
    } else {
        BatchRoute::Terms
    };
    assert_eq!(routes, [want; O], "{what}: ntt route under {shape:?}");
    let (fixed, routes) = run_static(inputs, forms, extra, split)?;
    assert_outputs(&fixed, &inputs, forms, &format!("{what} (ntt static)"));
    assert_eq!(fixed, got, "{what}: the NTT engines differ");
    Some(routes)
}

// ntt_batch_mul_static_at at the least of these Ns that holds the outputs; None past the last.
// 23, 70, 127 and 4200 sit just above a transform size, where a batch's transform wraps.
fn run_static<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    split: BatchSplit<I>,
) -> Option<([(bool, Vec<u64>); O], [BatchRoute; O])> {
    let need = batch_out_lens(&inputs, forms).into_iter().max().unwrap();
    macro_rules! least {
        ($($n:literal)*) => {$(
            if need <= $n {
                let done = run_static_at::<$n, I, O>(inputs, forms, extra, split);
                return Some(done.expect("the outputs are within N"));
            }
        )*};
    }
    least!(2 5 7 23 70 127 520 1100 4200);
    None
}

// ntt_batch_mul_static_at::<N> on poisoned outputs, on a thread with stack for its buffers: the
// outputs and their routes, or its error, which must leave the outputs untouched.
fn run_static_at<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    split: BatchSplit<I>,
) -> Result<([(bool, Vec<u64>); O], [BatchRoute; O]), CapacityError> {
    let lens = batch_out_lens(&inputs, forms);
    let mut bufs: [Vec<u64>; O] = std::array::from_fn(|k| vec![POISON; lens[k] + extra]);
    let done = std::thread::scope(|scope| {
        let mut left = bufs.iter_mut();
        let outs: [&mut [u64]; O] = std::array::from_fn(|_| left.next().unwrap().as_mut_slice());
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn_scoped(scope, move || {
                ntt_batch_mul_static_at::<N, I, O>(inputs, forms, outs, split)
            })
            .unwrap()
            .join()
            .unwrap()
    });
    let done = done.inspect_err(|_| {
        assert!(
            bufs.iter().flatten().all(|&limb| limb == POISON),
            "an error touched an output"
        );
    })?;
    let mut k = 0;
    let outs = bufs.map(|buf| {
        k += 1;
        (done[k - 1].0, buf)
    });
    Ok((outs, done.map(|(_, route)| route)))
}

fn check_raw<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    what: &str,
) {
    check_raw_at(inputs, forms, extra, BatchSplit::Solved, what)
}

fn check_raw_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    split: BatchSplit<I>,
    what: &str,
) {
    let mut rounding = [FftRounding::default(); O];
    let got = run(
        |i, f, o| {
            let (signs, r) = fft_batch_mul_raw_at(i, f, o, split);
            rounding = r;
            signs
        },
        inputs,
        forms,
        extra,
    );
    assert_outputs(&got, &inputs, forms, &format!("{what} (raw)"));
    for r in rounding {
        assert!(r.err < FFT_FOLD_TRIGGER, "{what} (raw): {r:?}");
    }
}

fn square() -> [Form<1>; 1] {
    [Form::zero().with::<0, 0>(Coef::ONE)]
}

fn product() -> [Form<2>; 1] {
    [Form::zero().with::<0, 1>(Coef::ONE)]
}

// a^2, a b, b^2.
fn triple() -> [Form<2>; 3] {
    [
        Form::zero().with::<0, 0>(Coef::ONE),
        Form::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<1, 1>(Coef::ONE),
    ]
}

// (a + i b)(c + i d): a c - b d and a d + b c.
fn complex() -> [Form<4>; 2] {
    [
        Form::zero()
            .with::<0, 2>(Coef::ONE)
            .with::<1, 3>(Coef::NEG_ONE),
        Form::zero().with::<0, 3>(Coef::ONE).with::<1, 2>(Coef::ONE),
    ]
}

// a^2 + b^2 + c^2 - d^2, and every cross product with mixed signs.
fn wide() -> [Form<4>; 2] {
    [
        Form::zero()
            .with::<0, 0>(Coef::ONE)
            .with::<1, 1>(Coef::ONE)
            .with::<2, 2>(Coef::ONE)
            .with::<3, 3>(Coef::NEG_ONE),
        Form::zero()
            .with::<0, 1>(Coef::NEG_ONE)
            .with::<0, 2>(Coef::ONE)
            .with::<0, 3>(Coef::NEG_ONE)
            .with::<1, 2>(Coef::ONE)
            .with::<1, 3>(Coef::NEG_ONE)
            .with::<2, 3>(Coef::ONE),
    ]
}

fn close(a: &[Complex<f64>], b: &[Complex<f64>], what: &str) {
    let largest = b
        .iter()
        .fold(0f64, |m, c| m.max(c.re.abs()).max(c.im.abs()));
    let limit = largest * f64::EPSILON * 64.0;
    for (i, (f, g)) in a.iter().zip(b).enumerate() {
        assert!(
            (f.re - g.re).abs() <= limit && (f.im - g.im).abs() <= limit,
            "{what}: element {i}: {f} vs {g} (limit {limit})"
        );
    }
}

// The kernels on spectra with the magnitudes of real ones, at every m that leaves a different
// count of pairs: repack undoes unpack (times 2), and unpack, a product a slot, repack is the
// square's own recombine (times 2), which is exact against schoolbook elsewhere.
#[test]
fn test_batch_kernels_match_the_square() {
    let mut rng = StdRng::seed_from_u64(0xba70);
    for m in (2..80).step_by(2).chain([256, 1024, 7 << 8, 9 << 8]) {
        let tw = fft_twidles(2 * m);
        let source: Vec<Complex<f64>> = (0..m)
            .map(|_| Complex::new(rng.gen_range(-1e9..1e9), rng.gen_range(-1e9..1e9)))
            .collect();
        let doubled: Vec<Complex<f64>> = source.iter().map(|z| z.scale(2.0)).collect();

        let mut a = source.clone();
        fft_batch_unpack(&mut a, &tw);
        let mut back = a.clone();
        fft_batch_repack(&mut back, &tw);
        close(&back, &doubled, &format!("round trip m={m}"));

        let mut y = vec![Complex::new(0.0, 0.0); m];
        fft_batch_add_term(&mut y, &a, &a, 0, 1.0, &tw);
        fft_batch_repack(&mut y, &tw);
        let mut want = source.clone();
        sqr_recombine_standard(&mut want, m, &tw);
        let want: Vec<Complex<f64>> = want.iter().map(|z| z.scale(2.0)).collect();
        close(&y, &want, &format!("square m={m}"));

        // A second term adds, and a negative scale takes it back out.
        let mut twice = vec![Complex::new(0.0, 0.0); m];
        fft_batch_add_term(&mut twice, &a, &a, 0, 4.0, &tw);
        fft_batch_add_term(&mut twice, &a, &a, 0, -3.0, &tw);
        fft_batch_repack(&mut twice, &tw);
        close(&twice, &want, &format!("scaled terms m={m}"));
    }
}

// The SIMD kernels against their scalar loops, at every m that leaves a different count of pairs
// for the scalar tail (NEON takes two pairs a step, AVX2 four). NEON fuses its products, so it
// agrees to a few ulps of the largest term; AVX2 takes the scalar loop's own operations, unfused,
// so it agrees exactly. A term is checked onto a nonzero sum, shifted by digit counts of every
// residue mod 4 and past a half turn, with either sign and with leftover bits.
#[test]
fn test_batch_kernels_match_standard() {
    let mut rng = StdRng::seed_from_u64(0xba7a);
    let spectrum = |len: usize, rng: &mut StdRng| -> Vec<Complex<f64>> {
        (0..len)
            .map(|_| Complex::new(rng.gen_range(-1e9..1e9), rng.gen_range(-1e9..1e9)))
            .collect()
    };
    let agree = |fast: &[Complex<f64>], standard: &[Complex<f64>], what: &str| {
        if cfg!(target_arch = "x86_64") {
            if let Some(i) = (0..fast.len()).find(|&i| fast[i] != standard[i]) {
                panic!("{what}: element {i}: {} vs {}", fast[i], standard[i]);
            }
        } else {
            close(fast, standard, what);
        }
    };
    for m in (2..80)
        .step_by(2)
        .chain([256, 1024, 1 << 13, 7 << 8, 9 << 8])
    {
        let n = 2 * m;
        let tw = fft_twidles(n);
        let source = spectrum(m, &mut rng);
        let (mut fast, mut standard) = (source.clone(), source.clone());
        fft_batch_unpack(&mut fast, &tw);
        fft_batch_unpack_standard(&mut standard, &tw);
        agree(&fast, &standard, &format!("unpack m={m}"));

        let (mut fast, mut standard) = (source.clone(), source);
        fft_batch_repack(&mut fast, &tw);
        fft_batch_repack_standard(&mut standard, &tw);
        agree(&fast, &standard, &format!("repack m={m}"));

        let (a, b) = (spectrum(m, &mut rng), spectrum(m, &mut rng));
        let sum = spectrum(m, &mut rng);
        for d in [0usize, 1, 2, 3, 4, 5, m / 2, m - 1, m, m + 1, n - 3, n - 1] {
            if d >= n {
                continue;
            }
            for scale in [1.0, -1.0, 8.0, -4096.0] {
                let (mut fast, mut standard) = (sum.clone(), sum.clone());
                fft_batch_add_term(&mut fast, &a, &b, d, scale, &tw);
                fft_batch_add_term_standard(&mut standard, &a, &b, d, scale, &tw);
                agree(&fast, &standard, &format!("term m={m} d={d} scale={scale}"));
                let (mut fast, mut standard) = (sum.clone(), sum.clone());
                fft_batch_add_term(&mut fast, &a, &a, d, scale, &tw);
                fft_batch_add_term_standard(&mut standard, &a, &a, d, scale, &tw);
                agree(
                    &fast,
                    &standard,
                    &format!("square term m={m} d={d} scale={scale}"),
                );
            }
        }
    }
}

// The quarter table read around the whole circle: the root of unity at every index (cis of the
// whole angle rounds its argument, so to a few ulps of it), and a quarter turn on is the same
// value times -i bit for bit, which is what keeps the table's accuracy all the way round.
#[test]
fn test_fft_batch_twiddle_is_the_root_of_unity() {
    for n in [4usize, 8, 12, 20, 28, 36, 1024, 7 << 6, 9 << 6] {
        let tw = fft_twidles(n);
        assert_eq!(fft_batch_twiddle(&tw, n, 0), Complex::new(1.0, 0.0));
        for q in 0..n {
            let want = Complex::cis(-std::f64::consts::TAU * q as f64 / n as f64);
            let got = fft_batch_twiddle(&tw, n, q);
            assert!(
                (got.re - want.re).abs() < 1e-14 && (got.im - want.im).abs() < 1e-14,
                "n={n} q={q}: {got} vs {want}"
            );
            if q + n / 4 < n {
                let turned = fft_batch_twiddle(&tw, n, q + n / 4);
                assert_eq!(
                    turned,
                    Complex::new(got.im, -got.re),
                    "n={n} q={q}: a quarter on"
                );
            }
        }
    }
}

// A digit shift in the spectrum is the shift itself: x^d a(x) b(x) through the kernels against the
// transform of the shifted operand's square, for odd and even d and every quadrant of the twiddle.
#[test]
fn test_batch_digit_shift_is_a_rotation() {
    use rustfft::FftPlanner;
    let mut rng = StdRng::seed_from_u64(0xba71);
    let mut planner = FftPlanner::<f64>::new();
    for m in [2usize, 4, 6, 10, 16, 36, 256] {
        let n = 2 * m;
        let tw = fft_twidles(n);
        let fwd = planner.plan_fft_forward(m);
        // A real sequence of n digits with zeros at the top, packed two a point.
        for d in [1usize, 2, 3, 4, 5, n / 4, n / 2 - 1] {
            if d == 0 || 2 * (n / 4) + d > n {
                continue;
            }
            let digits: Vec<f64> = (0..n)
                .map(|j| {
                    if j < n / 4 {
                        rng.gen_range(-32768..32768) as f64
                    } else {
                        0.0
                    }
                })
                .collect();
            let pack = |shift: usize| -> Vec<Complex<f64>> {
                let at = |j: usize| if j >= shift { digits[j - shift] } else { 0.0 };
                (0..m)
                    .map(|j| Complex::new(at(2 * j), at(2 * j + 1)))
                    .collect()
            };
            // a * a shifted by d, as a term with a twiddle.
            let mut a = pack(0);
            fwd.process(&mut a);
            fft_batch_unpack(&mut a, &tw);
            let mut got = vec![Complex::new(0.0, 0.0); m];
            fft_batch_add_term(&mut got, &a, &a, d, 1.0, &tw);
            // (x^d a) * a, as a term of a shifted operand and the plain one.
            let mut shifted = pack(d);
            fwd.process(&mut shifted);
            fft_batch_unpack(&mut shifted, &tw);
            let mut want = vec![Complex::new(0.0, 0.0); m];
            fft_batch_add_term(&mut want, &shifted, &a, 0, 1.0, &tw);
            close(&got, &want, &format!("m={m} d={d}"));
        }
    }
}

// The raw batch on ordinary and worst-case operands at every odd part of the size set: exact
// against schoolbook, and reading far under the trigger.
#[test]
fn test_batch_raw_is_exact_at_every_odd_part() {
    let mut rng = StdRng::seed_from_u64(0xba72);
    for o in [1usize, 3, 5, 7, 9] {
        for a in [4usize, 6, 8] {
            let n = o << (a + 2);
            assert_eq!(find_fft_size(n), n);
            let l = n / 8;
            let ones = vec![u64::MAX; l];
            let shape = fft_batch_shape(&[&ones[..]], &square());
            assert_eq!(
                find_fft_size(shape.digits as usize),
                n,
                "the square of l={l}"
            );
            let mut firsts = vec![
                rand_nonzero_vec(l, (n + 1) as u64),
                ones,
                structured_vec(l, &mut rng),
            ];
            for kind in 0..FFT_WORST_KINDS {
                firsts.push(fft_worst_operand(kind, l, &mut rng));
            }
            for x in &firsts {
                let y = rand_nonzero_vec(l, (n + 2) as u64);
                let z = structured_vec(l, &mut rng);
                let w = fft_worst_operand(rng.gen_range(0..FFT_WORST_KINDS), l, &mut rng);
                let what = format!("n={n}");
                check_raw([&x[..]], &square(), 0, &what);
                check_raw([&x[..], &y], &product(), 0, &what);
                check_raw([&x[..], &y], &triple(), 0, &what);
                check_raw([&x[..], &y, &z, &w], &complex(), 0, &what);
                check_raw([&x[..], &y, &z, &w], &wide(), 0, &what);
                // The same operand in every slot: squares through the product's cells.
                check_raw([&x[..], x, x, x], &wide(), 0, &what);
            }
        }
    }
}

// Shifts: limb-aligned, whole digits (odd and even counts), leftover bits, a base with a bit part,
// and all of them mixed in one form, on inputs of unequal lengths.
#[test]
fn test_batch_shifts() {
    let mut rng = StdRng::seed_from_u64(0xba73);
    for (la, lb, lc) in [
        (1usize, 1usize, 1usize),
        (3, 2, 1),
        (9, 4, 7),
        (40, 37, 3),
        (65, 130, 17),
    ] {
        let sets = [
            [
                rand_nonzero_vec(la, 1),
                rand_nonzero_vec(lb, 2),
                rand_nonzero_vec(lc, 3),
            ],
            [vec![u64::MAX; la], vec![u64::MAX; lb], vec![u64::MAX; lc]],
            [
                structured_vec(la, &mut rng),
                structured_vec(lb, &mut rng),
                structured_vec(lc, &mut rng),
            ],
            [
                fft_worst_operand(0, la, &mut rng),
                fft_worst_operand(1, lb, &mut rng),
                fft_worst_operand(4, lc, &mut rng),
            ],
        ];
        for set in &sets {
            let inputs = [&set[0][..], &set[1], &set[2]];
            let what = format!("({la}, {lb}, {lc})");
            // Limb-aligned.
            let limbs = [
                Form::zero()
                    .with::<0, 1>(c(0, false))
                    .with::<2, 2>(c(128, false))
                    .with::<0, 2>(c(64, true)),
                Form::zero()
                    .with::<0, 0>(c(192, true))
                    .with::<1, 2>(c(64, false)),
            ];
            // Whole digits: 1, 3 and 5 of them, then 2 and 6, so both parities and (-i)^d.
            let digits = [
                Form::zero()
                    .with::<0, 0>(c(0, false))
                    .with::<0, 1>(c(16, false))
                    .with::<1, 1>(c(48, true))
                    .with::<2, 2>(c(80, false)),
                Form::zero()
                    .with::<0, 2>(c(32, true))
                    .with::<1, 2>(c(0, false))
                    .with::<1, 1>(c(96, false)),
            ];
            // Leftover bits, with and without digits beside them.
            let bits = [
                Form::zero()
                    .with::<0, 0>(c(0, false))
                    .with::<0, 1>(c(1, false)),
                Form::zero()
                    .with::<0, 1>(c(0, true))
                    .with::<1, 1>(c(21, false)),
                Form::zero()
                    .with::<1, 2>(c(3, false))
                    .with::<2, 2>(c(8, true)),
            ];
            // A base with a bit part, which the output's write shifts by.
            let based = [
                Form::zero()
                    .with::<0, 0>(c(7, false))
                    .with::<0, 1>(c(23, true))
                    .with::<1, 2>(c(71, false)),
                Form::zero().with::<2, 2>(c(63, true)),
                Form::zero()
                    .with::<0, 2>(c(1000, false))
                    .with::<1, 1>(c(1016, false)),
            ];
            // Two squares 15 bits apart: no pre-shift brings an odd distance between squares to
            // zero, so one keeps a bit of scale. With the 15 bits all left as scale, no size fits:
            // term by term.
            let far = [
                Form::zero()
                    .with::<0, 0>(c(0, false))
                    .with::<1, 1>(c(15, true)),
                Form::zero()
                    .with::<0, 1>(c(5, false))
                    .with::<2, 2>(c(4, false)),
            ];
            let scaled = fft_batch_shape_at(&inputs, &far, BatchSplit::Scaled);
            assert!(!scaled.sound, "{what}: 15 bits of scale");
            assert!(fft_batch_sound(&inputs, &far), "{what}: one bit of scale");
            for extra in [0usize, 1, 5] {
                check(inputs, &limbs, extra, &format!("{what} limbs +{extra}"));
                check(inputs, &digits, extra, &format!("{what} digits +{extra}"));
                check(inputs, &bits, extra, &format!("{what} bits +{extra}"));
                check(inputs, &based, extra, &format!("{what} based +{extra}"));
                check(inputs, &far, extra, &format!("{what} far +{extra}"));
                // The same with every leftover bit as scale (the batch before pre-shifts), and
                // with no pre-shifts but each output free to move down.
                for split in [BatchSplit::Scaled, BatchSplit::Pre([0; 3])] {
                    check_at(
                        inputs,
                        &bits,
                        extra,
                        split,
                        &format!("{what} bits +{extra}"),
                    );
                    check_at(
                        inputs,
                        &based,
                        extra,
                        split,
                        &format!("{what} based +{extra}"),
                    );
                    check_at(inputs, &far, extra, split, &format!("{what} far +{extra}"));
                }
            }
            // Outputs longer than the transform's own limbs: the sign fills the rest.
            check(
                inputs,
                &digits,
                2 * (la + lb + lc) + 40,
                &format!("{what} long outputs"),
            );
        }
    }
}

// Signs: negative results, an exact zero, a difference that all but cancels, in either order.
#[test]
fn test_batch_signs_and_cancellation() {
    let mut rng = StdRng::seed_from_u64(0xba74);
    for l in [1usize, 2, 5, 33, 200] {
        let a = rand_nonzero_vec(l, 10 + l as u64);
        let b = structured_vec(l, &mut rng);
        let mut b1 = b.clone();
        b1[0] = b1[0].wrapping_add(1);
        if b1[0] == 0 {
            b1[0] = 2;
        }
        let small = rand_nonzero_vec(l.div_ceil(2), 20 + l as u64);
        let diff = [
            Form::zero()
                .with::<0, 1>(Coef::ONE)
                .with::<2, 3>(Coef::NEG_ONE),
            Form::zero()
                .with::<0, 1>(Coef::NEG_ONE)
                .with::<2, 3>(Coef::ONE),
        ];
        let what = format!("l={l}");
        // a b - a b = 0: the same product through two pairs of inputs.
        check([&a[..], &b, &a, &b], &diff, 0, &format!("{what} zero"));
        check(
            [&a[..], &b, &a, &b],
            &diff,
            3,
            &format!("{what} zero, long"),
        );
        // a b - a (b ± 1) = ∓a.
        check([&a[..], &b, &a, &b1], &diff, 0, &format!("{what} near"));
        // A small product less a large one, and the reverse.
        check(
            [&small[..], &small, &a, &b],
            &diff,
            0,
            &format!("{what} small - large"),
        );
        check(
            [&a[..], &b, &small, &small],
            &diff,
            1,
            &format!("{what} large - small"),
        );
        // The same, shifted so the small one is the larger.
        let lifted = [Form::zero()
            .with::<0, 1>(c(64 * 2 * l as u64 + 5, false))
            .with::<2, 3>(Coef::NEG_ONE)];
        check(
            [&small[..], &small, &a, &b],
            &lifted,
            0,
            &format!("{what} lifted"),
        );
    }
}

// Zero and untrimmed inputs, forms with no live term or no term, one limb against many, and the
// smallest transform.
#[test]
fn test_batch_edges() {
    let mut rng = StdRng::seed_from_u64(0xba75);
    let a = rand_nonzero_vec(12, 1);
    let mut padded = structured_vec(9, &mut rng);
    padded.extend([0, 0, 0]);
    let zeros = vec![0u64; 5];
    let empty: Vec<u64> = Vec::new();
    let one = vec![3u64];
    let forms = [
        Form::zero()
            .with::<0, 1>(Coef::ONE)
            .with::<2, 2>(Coef::NEG_ONE),
        Form::zero()
            .with::<1, 2>(c(64, false))
            .with::<1, 3>(c(3, true)),
        Form::zero().with::<2, 3>(Coef::ONE),
        Form::zero(),
    ];
    for extra in [0usize, 2] {
        check(
            [&a[..], &padded, &zeros, &empty],
            &forms,
            extra,
            "zero and empty inputs",
        );
        check([&a[..], &padded, &one, &a], &forms, extra, "padded");
        check(
            [&zeros[..], &empty, &zeros, &empty],
            &forms,
            extra,
            "nothing live",
        );
        check([&one[..], &one, &one, &one], &forms, extra, "single digits");
        check(
            [&one[..], &a, &one, &padded],
            &forms,
            extra,
            "one limb against many",
        );
    }
    // One digit times one digit: the smallest transform there is.
    let (x, y) = ([3u64], [5u64]);
    assert_eq!(fft_batch_shape(&[&x[..], &y], &product()).digits, 1);
    check([&x[..], &y], &product(), 0, "3 x 5");
    check([&x[..], &y], &triple(), 0, "3, 5");
    // A long operand against a single digit, the tightest fit of a buffer to its operand.
    for l in [1usize, 2, 3, 5, 7] {
        let mut long = vec![u64::MAX; l];
        long[l - 1] = 0x7FFF;
        check(
            [&long[..], &x],
            &product(),
            0,
            &format!("{l} limbs x one digit"),
        );
    }
}

// The bound's edge, found with the predicate: equal terms are sound while their digit products,
// scaled by the bits of shift left to scale, stay under FFT_COEF_ROOM, and both sides of the edge
// are exact.
#[test]
fn test_fft_batch_sound_is_the_coefficient_bound() {
    // With its 8 bits left as scale, one term scaled by 2^8 beside one that isn't:
    // (4 l + 8) (1 + 2^8) < 2^18.
    let forms = [Form::zero()
        .with::<0, 0>(Coef::ONE)
        .with::<1, 1>(c(8, false))];
    let sound = |l: usize| {
        let x = vec![u64::MAX; l];
        fft_batch_shape_at(&[&x[..], &x], &forms, BatchSplit::Scaled).sound
    };
    let edge = (1..1000).find(|&l| !sound(l)).unwrap();
    assert!((1..edge).all(sound) && !(edge..edge + 50).any(sound));
    assert!(
        (4 * (edge as u64 - 1) + 8) * 257 < FFT_COEF_ROOM,
        "edge {edge}"
    );
    assert!((4 * edge as u64 + 8) * 257 >= FFT_COEF_ROOM, "edge {edge}");
    let mut rng = StdRng::seed_from_u64(0xba76);
    for l in [edge - 1, edge] {
        for kind in 0..FFT_WORST_KINDS {
            let (x, y) = (
                fft_worst_operand(kind, l, &mut rng),
                fft_worst_operand(kind, l, &mut rng),
            );
            let what = format!("l={l} kind {kind}");
            check_at([&x[..], &y], &forms, 0, BatchSplit::Scaled, &what);
            // Under the solver the second input takes four bits and nothing is left to scale.
            check([&x[..], &y], &forms, 0, &what);
        }
    }

    // Lengths alone decide the rest: the terms of one output add up, each output stands alone,
    // and a transform past the square's largest is out whatever its coefficients.
    let x = vec![1u64 << 63; 65534];
    // The form above under the solver: its edge is two unscaled terms'.
    let shape = fft_batch_shape(&[&x[..9], &x[..9]], &forms);
    assert_eq!((shape.pre, shape.down), ([0, 4], [0]), "{shape:?}");
    let unscaled = |l: usize| fft_batch_sound(&[&x[..l], &x[..l]], &forms);
    assert!(unscaled(32765) && !unscaled(32766));
    // Two squares an odd distance apart keep one bit of scale on one of them: three terms' worth.
    let odd = [Form::zero()
        .with::<0, 0>(Coef::ONE)
        .with::<1, 1>(c(1, false))];
    let parity = |l: usize| fft_batch_sound(&[&x[..l], &x[..l]], &odd);
    assert!(parity(21843) && !parity(21844));
    let one = |l: usize| fft_batch_sound(&[&x[..l]], &square());
    assert!(one(65533) && !one(65534));
    let two = |l: usize| fft_batch_sound(&[&x[..l], &x[..l], &x[..l], &x[..l]], &complex());
    assert!(two(32765) && !two(32766));
    let apart = |l: usize| fft_batch_sound(&[&x[..l], &x[..l]], &triple());
    assert!(apart(65533) && !apart(65534));
    // Two one-digit squares 2^19 digits apart need a transform of 2^19 + 1 digits: one digit
    // closer and they fit the largest.
    let tiny = [5u64];
    let apart_by = |digits: u64| {
        [Form::zero()
            .with::<0, 0>(Coef::ONE)
            .with::<1, 1>(c(16 * digits, false))]
    };
    assert!(fft_batch_sound(
        &[&tiny[..], &tiny],
        &apart_by((1 << 19) - 1)
    ));
    assert!(!fft_batch_sound(&[&tiny[..], &tiny], &apart_by(1 << 19)));
    check([&tiny[..], &tiny], &apart_by(1 << 19), 0, "spread");
}

// A larger batch through the checked entry, where the kernels' main loops and the residue check
// run: verified by residues, as its products are past a debug schoolbook's reach.
#[test]
fn test_batch_mul_large_by_residues() {
    let mut rng = StdRng::seed_from_u64(0xba77);
    let l = 6000;
    let ins = [
        rand_nonzero_vec(l, 1),
        fft_worst_operand(2, l, &mut rng),
        structured_vec(l - 700, &mut rng),
        fft_worst_operand(4, l + 300, &mut rng),
    ];
    let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
    let forms = [
        Form::zero()
            .with::<0, 2>(c(64, false))
            .with::<1, 3>(c(0, true)),
        Form::zero()
            .with::<0, 3>(c(48, false))
            .with::<1, 2>(c(48, false)),
        Form::zero()
            .with::<0, 0>(c(3, false))
            .with::<3, 3>(c(3, true)),
    ];
    assert!(fft_batch_sound(&inputs, &forms));
    let residues = inputs.map(Residues::of);
    let verify = |got: &[(bool, Vec<u64>); 3], what: &str| {
        for (k, (neg, out)) in got.iter().enumerate() {
            let mut want = Residues::ZERO;
            for (a, b, coef) in forms[k].terms() {
                let term = residues[a].mul(residues[b]).shl_bits(coef.sh);
                want = if coef.neg {
                    want.sub(term)
                } else {
                    want.add(term)
                };
            }
            let have = Residues::of(out);
            let have = if *neg { Residues::ZERO.sub(have) } else { have };
            assert_eq!(have, want, "{what}: output {k}");
        }
    };
    let checked = run(fft_batch_mul::<4, 3>, inputs, &forms, 0);
    verify(&checked, "fft_batch_mul");
    let terms = run(batch_mul_terms_dyn::<4, 3>, inputs, &forms, 0);
    verify(&terms, "terms");
    assert_eq!(checked, terms);
    // The NTT engine at a size where each prime's transforms run on rayon's threads.
    assert!(ntt_batch_sound(&inputs, &forms));
    let ntt = run(ntt_batch_mul_dyn::<4, 3>, inputs, &forms, 0);
    verify(&ntt, "ntt_batch_mul_dyn");
    assert_eq!(ntt, terms);
    let mut rounding = [FftRounding::default(); 3];
    let raw = run(
        |i, f, o| {
            let (signs, r) = fft_batch_mul_raw(i, f, o);
            rounding = r;
            signs
        },
        inputs,
        &forms,
        0,
    );
    assert_eq!(raw, terms, "{rounding:?}");
    assert!(
        rounding.iter().all(|r| r.err < FFT_FOLD_TRIGGER),
        "{rounding:?}"
    );
}

// The split scaled_case forces: every bit of its second term's shift is scale.
const SCALED: BatchSplit<2> = BatchSplit::Scaled;

// One raw call of a^2 - 2^r b^2 on worst-case operands of 256 limbs, its r bits left as scale: its
// rounding and whether it is wrong. They scale the second term's coefficients, so r walks the batch
// out past its bound at a size schoolbook still checks: 2^48 at r = 8, 2^53 at r = 13. (Under the
// solver the second input takes r / 2 of them and at most one is left.)
fn scaled_case(
    kind: usize,
    r: u64,
    rng: &mut StdRng,
) -> ([Vec<u64>; 2], [Form<2>; 1], FftRounding, bool) {
    let ins = [
        fft_worst_operand(kind, 256, rng),
        fft_worst_operand(kind, 256, rng),
    ];
    let forms = [Form::zero()
        .with::<0, 0>(Coef::ONE)
        .with::<1, 1>(c(r, true))];
    let inputs = [&ins[0][..], &ins[1]];
    let mut rounding = [FftRounding::default(); 1];
    let got = run(
        |i, f, o| {
            let (signs, e) = fft_batch_mul_raw_at(i, f, o, SCALED);
            rounding = e;
            signs
        },
        inputs,
        &forms,
        0,
    );
    let (neg, mut want) = form_ref(&inputs, &forms[0]);
    want.resize(got[0].1.len(), 0);
    let wrong = got[0] != (neg, want);
    (ins, forms, rounding[0], wrong)
}

// Past the bound, while coefficients still fit a double (under 2^53), a reading still means
// something: every wrong raw output reads past the trigger and fails the fold check, a right one
// that reads high passes it, and each guard of the checked entry redoes the wrong ones alone.
#[test]
fn test_batch_checks_catch_wrong_outputs() {
    let mut rng = StdRng::seed_from_u64(0xba78);
    let (folds, residues) = (fft_fold_reroutes(), fft_residue_reroutes());
    let (mut wrong, mut kept) = (0, 0);
    for kind in 0..FFT_WORST_KINDS {
        for r in 8..=12 {
            let (ins, forms, rounding, raw_wrong) = scaled_case(kind, r, &mut rng);
            let inputs = [&ins[0][..], &ins[1]];
            let what = format!("kind {kind} r={r}");
            assert!(!fft_batch_shape_at(&inputs, &forms, SCALED).sound, "{what}");
            if raw_wrong {
                wrong += 1;
                assert!(
                    rounding.fold_failed,
                    "{what}: a wrong output passed with {rounding:?}"
                );
            } else {
                assert!(
                    !rounding.fold_failed,
                    "{what}: a right output failed with {rounding:?}"
                );
                kept += (rounding.err > FFT_FOLD_TRIGGER) as usize;
            }
            // The gate sends it term by term; without the gate the fold check redoes a wrong one;
            // without either, the residue check does, where it runs.
            let (gated, route) = run_at(inputs, &forms, 0, SCALED, true, true);
            assert_outputs(&gated, &inputs, &forms, &format!("{what} (gated)"));
            assert_eq!(route, [BatchRoute::Terms], "{what} (gated)");
            let (folded, route) = run_at(inputs, &forms, 0, SCALED, false, true);
            assert_outputs(&folded, &inputs, &forms, &format!("{what} (fold)"));
            let redone = |by| if raw_wrong { by } else { BatchRoute::Fft };
            assert_eq!(route, [redone(BatchRoute::FoldRedo)], "{what} (fold)");
            if cfg!(debug_assertions) || crate::utils::FFT_RESIDUE_CHECK {
                let (checked, route) = run_at(inputs, &forms, 0, SCALED, false, false);
                assert_outputs(&checked, &inputs, &forms, &format!("{what} (residues)"));
                assert_eq!(
                    route,
                    [redone(BatchRoute::ResidueRedo)],
                    "{what} (residues)"
                );
            }
        }
    }
    // The shapes were picked by their M1 rounding; another FPU path may round them otherwise.
    #[cfg(target_arch = "aarch64")]
    {
        assert!(wrong > 0, "no raw output is wrong: pick shapes that fail");
        assert!(
            kept > 0,
            "no right output read past the trigger: pick shapes that do"
        );
        assert!(fft_fold_reroutes() > folds, "the fold check redid nothing");
        if cfg!(debug_assertions) || crate::utils::FFT_RESIDUE_CHECK {
            assert!(
                fft_residue_reroutes() > residues,
                "the residue check redid nothing"
            );
        }
    }
    let _ = (wrong, kept, folds, residues);
}

// Why the bound is a limit and not a speed choice: far enough past it a coefficient no longer fits
// a double, so a wrong output reads as exact and the fold check never runs. Only the predicate
// keeps such a batch off the FFT.
#[test]
fn test_batch_bound_stands_where_readings_cannot() {
    let mut rng = StdRng::seed_from_u64(0xba79);
    let (ins, forms, rounding, raw_wrong) = scaled_case(1, 15, &mut rng);
    let inputs = [&ins[0][..], &ins[1]];
    assert!(!fft_batch_shape_at(&inputs, &forms, SCALED).sound);
    #[cfg(target_arch = "aarch64")]
    assert!(
        raw_wrong && rounding.err <= FFT_FOLD_TRIGGER && !rounding.fold_failed,
        "expected a wrong output that reads clean: {rounding:?}, wrong {raw_wrong}"
    );
    let _ = (rounding, raw_wrong);
    let (got, route) = run_at(inputs, &forms, 0, SCALED, true, true);
    assert_outputs(&got, &inputs, &forms, "past every reading");
    assert_eq!(route, [BatchRoute::Terms], "the bound let it onto the FFT");
    // Under the solver one bit of the fifteen is scale and the batch is well inside the bound.
    check(inputs, &forms, 0, "fifteen bits, pre-shifted");
}

// The bits each live term of a batch is left to scale by (rho), output by output.
fn scales<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> Vec<Vec<u64>> {
    let shape = fft_batch_shape_at(inputs, forms, split);
    (0..O)
        .map(|k| {
            let live = forms[k].terms().filter(|&(a, b, _)| {
                !trimmed(inputs[a]).is_empty() && !trimmed(inputs[b]).is_empty()
            });
            live.map(|(a, b, coef)| shape.rest(k, a, b, coef) % 16)
                .collect()
        })
        .collect()
}

// The pre-shift solver on forms whose answer is known. Shifts that come from one exponent an input
// and one an output (fixed-point alignment) always split with nothing left to scale, including on
// the pair of outputs where passing shifts from term to term gets it wrong; squares an odd distance
// apart keep exactly one bit; and each form is exact against the oracle under the split it gets.
#[test]
fn test_batch_pre_shifts_leave_the_least_to_scale() {
    let mut rng = StdRng::seed_from_u64(0xba7b);
    let ins: [Vec<u64>; 4] = std::array::from_fn(|i| rand_nonzero_vec(9 + 3 * i, 30 + i as u64));
    let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
    let none = |rests: &Vec<Vec<u64>>| rests.iter().flatten().all(|&rho| rho == 0);

    // Shifts that already agree mod 16 take no pre-shift at all.
    let agree = [
        Form::zero()
            .with::<0, 1>(c(3, false))
            .with::<2, 3>(c(19, true)),
        Form::zero()
            .with::<0, 0>(c(64, false))
            .with::<1, 1>(c(0, false)),
    ];
    assert_eq!(fft_batch_shape(&inputs, &agree).pre, [0; 4]);
    check(inputs, &agree, 0, "agree");

    for round in 0..200 {
        // sh = e_a + e_b - E + 64 q: an exponent an input, one an output, whole limbs besides.
        let e: [u64; 4] = std::array::from_fn(|_| rng.gen_range(0..64));
        let big: [u64; 3] = std::array::from_fn(|_| rng.gen_range(0..40));
        let mut sh = |a: usize, b: usize, k: usize| {
            let q = rng.gen_range(1..4u64);
            c(e[a] + e[b] + 64 * q - big[k], rng.gen())
        };
        // Every square in one output, every cross product in another, and the pair that defeats
        // passing shifts along: (ab + cd, ac + bd) fixes c - b only through both outputs.
        let aligned = [
            Form::zero()
                .with::<0, 0>(sh(0, 0, 0))
                .with::<1, 1>(sh(1, 1, 0))
                .with::<2, 2>(sh(2, 2, 0))
                .with::<3, 3>(sh(3, 3, 0)),
            Form::zero()
                .with::<0, 1>(sh(0, 1, 1))
                .with::<0, 2>(sh(0, 2, 1))
                .with::<0, 3>(sh(0, 3, 1))
                .with::<1, 2>(sh(1, 2, 1))
                .with::<1, 3>(sh(1, 3, 1))
                .with::<2, 3>(sh(2, 3, 1)),
            Form::zero().with::<0, 3>(sh(0, 3, 2)),
        ];
        let rests = scales(&inputs, &aligned, BatchSplit::Solved);
        assert!(none(&rests), "round {round}: e {e:?} E {big:?}: {rests:?}");
        let crossed = [
            Form::zero()
                .with::<0, 1>(sh(0, 1, 0))
                .with::<2, 3>(sh(2, 3, 0)),
            Form::zero()
                .with::<0, 2>(sh(0, 2, 1))
                .with::<1, 3>(sh(1, 3, 1)),
        ];
        let rests = scales(&inputs, &crossed, BatchSplit::Solved);
        assert!(
            none(&rests),
            "round {round} crossed: e {e:?} E {big:?}: {rests:?}"
        );
        if round < 12 {
            check(inputs, &aligned, round % 3, &format!("aligned {round}"));
            check(inputs, &crossed, round % 3, &format!("crossed {round}"));
            // Whatever the pre-shifts, the outputs are the same.
            let any = BatchSplit::Pre(std::array::from_fn(|_| rng.gen_range(0..16)));
            check_at(inputs, &aligned, 0, any, &format!("aligned {round}"));
            check_at(inputs, &crossed, 0, any, &format!("crossed {round}"));
        }
    }

    let two = [&ins[0][..], &ins[1]];
    // a^2 + 2ab + 4b^2 and ab + 2^5 a^2: a square's pre-shift counts twice, and still fits.
    for form in [
        [Form::zero()
            .with::<0, 0>(c(0, false))
            .with::<0, 1>(c(1, false))
            .with::<1, 1>(c(2, true))],
        [Form::zero()
            .with::<0, 1>(c(0, true))
            .with::<0, 0>(c(5, false))],
        [Form::zero()
            .with::<0, 0>(c(6, false))
            .with::<1, 1>(c(0, false))],
    ] {
        let rests = scales(&two, &form, BatchSplit::Solved);
        assert!(none(&rests), "{rests:?}");
        check(two, &form, 0, "squares that fit");
    }
    // a^2 + 2^r b^2 for odd r: no pre-shift moves a square by an odd amount, so one of the two
    // keeps one bit, and nothing is shifted that needn't be.
    for r in [1u64, 3, 7, 15, 17, 63] {
        let form = [Form::zero()
            .with::<0, 0>(c(0, false))
            .with::<1, 1>(c(r, true))];
        let rests = scales(&two, &form, BatchSplit::Solved);
        let mut sorted = rests[0].clone();
        sorted.sort();
        assert_eq!(sorted, [0, 1], "r={r}");
        check(two, &form, 0, &format!("odd squares r={r}"));
    }
    // a^2 + 2 b^2: with operands of one length nothing is shifted and b^2 takes the bit. With a
    // the shorter, a^2 is the lighter term in the bound, so it takes the bit instead (b shifted
    // by one, the output moved down by one): least to scale comes first.
    let odd = [Form::zero()
        .with::<0, 0>(c(0, false))
        .with::<1, 1>(c(1, false))];
    let same = [&ins[0][..], &ins[0]];
    assert_eq!(fft_batch_shape(&same, &odd).pre, [0, 0]);
    assert_eq!(scales(&same, &odd, BatchSplit::Solved), [[0, 1]]);
    assert!(two[0].len() < two[1].len());
    let shape = fft_batch_shape(&two, &odd);
    assert_eq!((shape.pre, shape.down), ([0, 1], [1]), "{shape:?}");
    assert_eq!(scales(&two, &odd, BatchSplit::Solved), [[1, 0]]);
    // a^2 + 2^9 b^2: the odd bit can go either way, and the way matters. Eight of the nine go on
    // b as a pre-shift of four and b^2 keeps the last; the other rounding would shift b by five
    // and move the output down a bit for it.
    let nine = [Form::zero()
        .with::<0, 0>(c(0, false))
        .with::<1, 1>(c(9, true))];
    let shape = fft_batch_shape(&same, &nine);
    assert_eq!((shape.pre, shape.down), ([0, 4], [0]), "{shape:?}");
    assert_eq!(scales(&same, &nine, BatchSplit::Solved), [[0, 1]]);
    check(same, &nine, 0, "nine bits apart");

    // Shifts no pre-shifts fit: the same three products in two outputs, at odds with each other.
    // Whatever is left to scale, the outputs are exact.
    let three = [&ins[0][..], &ins[1], &ins[2]];
    for (x, y) in [(1u64, 0u64), (5, 3), (9, 14), (2, 2)] {
        let odds = [
            Form::zero()
                .with::<0, 1>(c(0, false))
                .with::<0, 2>(c(0, false))
                .with::<1, 2>(c(0, true)),
            Form::zero()
                .with::<0, 1>(c(0, false))
                .with::<0, 2>(c(x, true))
                .with::<1, 2>(c(y, false)),
        ];
        check(three, &odds, 0, &format!("at odds ({x}, {y})"));
    }
}

// An output moved down: a shared input's pre-shift, set by one output's terms, passes the shift
// of a term elsewhere, so that output comes out of its transform with bits to spare below and is
// shifted right, exactly. Outputs are sized by batch_out_lens alone, so the spare bits have only
// the write's own room to stand in.
#[test]
fn test_batch_outputs_moved_down() {
    let mut rng = StdRng::seed_from_u64(0xba7c);
    for (la, lb, lc) in [
        (1usize, 1usize, 1usize),
        (2, 3, 1),
        (7, 7, 7),
        (16, 16, 16),
        (33, 9, 40),
    ] {
        let sets = [
            [
                rand_nonzero_vec(la, 1),
                rand_nonzero_vec(lb, 2),
                rand_nonzero_vec(lc, 3),
            ],
            [vec![u64::MAX; la], vec![u64::MAX; lb], vec![u64::MAX; lc]],
            [
                structured_vec(la, &mut rng),
                structured_vec(lb, &mut rng),
                structured_vec(lc, &mut rng),
            ],
            [
                fft_worst_operand(0, la, &mut rng),
                fft_worst_operand(1, lb, &mut rng),
                fft_worst_operand(3, lc, &mut rng),
            ],
        ];
        for set in &sets {
            let inputs = [&set[0][..], &set[1], &set[2]];
            let what = format!("({la}, {lb}, {lc})");
            // The first output sets c five bits past b; the others, with small shifts of their
            // own, are then over-shifted by their inputs.
            let forms = [
                Form::zero()
                    .with::<0, 1>(c(0, false))
                    .with::<0, 2>(c(5, true)),
                Form::zero().with::<1, 2>(c(0, true)),
                Form::zero()
                    .with::<2, 2>(c(3, false))
                    .with::<1, 1>(c(9, true)),
            ];
            let shape = fft_batch_shape(&inputs, &forms);
            assert!(shape.down.iter().any(|&d| d != 0), "{what}: {shape:?}");
            for extra in [0usize, 1, 4] {
                check(inputs, &forms, extra, &format!("{what} +{extra}"));
            }
            // Forced: each output of a product and two squares moves down by its inputs' pre-shifts.
            for pre in [[3u8, 5, 0], [15, 15, 15], [1, 0, 14], [8, 8, 8]] {
                let split = BatchSplit::Pre(pre);
                let forced = fft_batch_shape_at(&inputs, &triple3(), split);
                let down = [pre[0] + pre[1], 2 * pre[2], 2 * pre[1]];
                assert_eq!(forced.down, down, "{what}: {forced:?}");
                for extra in [0usize, 2] {
                    check_at(
                        inputs,
                        &triple3(),
                        extra,
                        split,
                        &format!("{what} +{extra}"),
                    );
                }
            }
        }
    }
}

// a b, -(c^2), b^2: three outputs of one term each, over three inputs.
fn triple3() -> [Form<3>; 3] {
    [
        Form::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<2, 2>(Coef::NEG_ONE),
        Form::zero().with::<1, 1>(Coef::ONE),
    ]
}

// The limb a pre-shift carries into. At a length whose product just fills a transform (8 l digits,
// an FFT size) it would take the next size up, so it is left out and put back afterwards; at any
// other length it stays in. Both against the oracle, on the operands that exercise each part put
// back: the limb of one input, of the other, of both, of a square; a lone top bit, whose shifted
// low limbs are all zero; a top limb too small to carry; terms that subtract; and a term whose
// digits and scale together pass a limb, which takes two passes.
#[test]
fn test_batch_overflow_limb_kept_or_stripped() {
    let mut rng = StdRng::seed_from_u64(0xba7d);
    // (limbs, whether 8 l digits is a transform size)
    for (l, fits) in [
        (4usize, true),
        (8, true),
        (12, true),
        (16, true),
        (64, true),
        (11, false),
        (13, false),
        (15, false),
        (33, false),
    ] {
        assert_eq!(find_fft_size(8 * l) == 8 * l, fits, "l={l}");
        let mut top_bit = vec![0u64; l];
        top_bit[l - 1] = 1 << 63;
        let mut small_top = rand_nonzero_vec(l, 77);
        small_top[l - 1] = 5;
        let operands = [
            vec![u64::MAX; l],
            top_bit,
            rand_nonzero_vec(l, 70 + l as u64)
                .iter()
                .map(|&x| x | 1 << 63)
                .collect(),
            structured_vec(l, &mut rng),
            fft_worst_operand(0, l, &mut rng),
            small_top,
        ];
        for (i, x) in operands.iter().enumerate() {
            let y = &operands[(i + 2) % operands.len()];
            let carries = |v: &[u64], s: u32| v[l - 1].leading_zeros() < s;
            let what = format!("l={l} operand {i}");
            for pre in [[7u8, 0], [0, 7], [3, 5], [15, 15], [1, 1]] {
                let split = BatchSplit::Pre(pre);
                let inputs = [&x[..], &y[..]];
                // a^2, ab, b^2: the square of an input that carries needs 8 l + 1 digits with its
                // limb in, so the limb comes out exactly where 8 l digits is a transform.
                let shape = fft_batch_shape_at(&inputs, &triple(), split);
                let any = carries(x, pre[0] as u32) || carries(y, pre[1] as u32);
                assert_eq!(shape.strip, fits && any, "{what} {pre:?}: {shape:?}");
                if shape.strip {
                    assert_eq!(
                        find_fft_size(shape.digits as usize),
                        8 * l,
                        "{what} {pre:?}"
                    );
                }
                // The same inputs under terms that subtract and sit digits apart: whichever way
                // the limb goes, the outputs are the oracle's.
                let apart = [
                    Form::zero().with::<0, 0>(c(64, true)),
                    Form::zero()
                        .with::<0, 1>(c(0, false))
                        .with::<1, 1>(c(160, true)),
                    Form::zero().with::<0, 1>(c(3, true)),
                ];
                for extra in [0usize, 3] {
                    check_at(inputs, &triple(), extra, split, &what);
                    check_at(inputs, &apart, extra, split, &what);
                }
            }
        }
    }

    // A limb put back by more than one limb's multiplier: b's fifteen bits of overflow, under a
    // term that sits three digits and eight bits up (2^56), so the product passes 2^64 and takes
    // two passes. c's square, at a length that just fills the transform, is what strips the limbs;
    // a is long, so that b's term is the one left the eight bits to scale.
    let wide = [
        Form::zero().with::<2, 2>(c(0, false)),
        Form::zero()
            .with::<0, 0>(c(0, false))
            .with::<1, 1>(c(86, true)),
    ];
    let split = BatchSplit::Pre([0, 15, 1]);
    for kind in 0..4 {
        let a = rand_nonzero_vec(16, 90 + kind);
        let b = match kind {
            0 => vec![u64::MAX; 4],
            1 => vec![0, 0, 0, 1 << 63],
            2 => rand_nonzero_vec(4, 95)
                .iter()
                .map(|&x| x | 0xFFFF << 48)
                .collect(),
            _ => fft_worst_operand(1, 4, &mut rng),
        };
        let top = rand_nonzero_vec(16, 99)
            .iter()
            .map(|&x| x | 1 << 63)
            .collect::<Vec<u64>>();
        let inputs = [&a[..], &b, &top];
        let shape = fft_batch_shape_at(&inputs, &wide, split);
        assert!(shape.strip, "{shape:?}");
        assert_eq!(shape.rest(1, 1, 1, c(86, true)), 56, "{shape:?}");
        for extra in [0usize, 2] {
            check_at(
                inputs,
                &wide,
                extra,
                split,
                &format!("two passes, kind {kind}"),
            );
        }
    }
}

// The fold check on operands as transformed. A one-sign square large enough to read past the
// trigger, with its input pre-shifted five bits and the limb that carries left out of the
// transform: the check must test the coefficients against the shifted, stripped operand (it is the
// transform it vouches for; what is put back afterwards is the residue check's), and pass a right
// output. The input is built so that its worst-case digits are the ones the shift produces.
#[test]
fn test_batch_fold_check_reads_the_operands_as_transformed() {
    let mut rng = StdRng::seed_from_u64(0xba7f);
    let l = 49152;
    assert_eq!(find_fft_size(8 * l), 8 * l);
    for kind in [0usize, 1] {
        // x << 5 is the worst case with its low five bits clear, and 0b10110 carried above it.
        let worst = fft_worst_operand(kind, l, &mut rng);
        let mut x: Vec<u64> = (0..l)
            .map(|i| worst[i] >> 5 | worst.get(i + 1).map_or(0b10110 << 59, |&up| up << 59))
            .collect();
        x[l - 1] |= 0b10110 << 59;
        let inputs = [&x[..]];
        let split = BatchSplit::Pre([5]);
        let shape = fft_batch_shape_at(&inputs, &square(), split);
        assert!(shape.strip && shape.sound, "{shape:?}");
        assert_eq!(
            (shape.down, find_fft_size(shape.digits as usize)),
            ([10], 8 * l)
        );

        let mut out = vec![POISON; batch_out_lens(&inputs, &square())[0]];
        let (signs, rounding) = fft_batch_mul_raw_at(inputs, &square(), [&mut out[..]], split);
        let r = Residues::of(&x);
        assert_eq!(Residues::of(&out), r.mul(r), "kind {kind}: {rounding:?}");
        assert_eq!(signs, [false]);
        assert!(
            !rounding[0].fold_failed,
            "kind {kind}: a right output failed: {rounding:?}"
        );
        // On the M1 it reads past the trigger, so the check did run.
        #[cfg(target_arch = "aarch64")]
        assert!(
            rounding[0].err > FFT_FOLD_TRIGGER,
            "kind {kind}: {rounding:?}"
        );
        // The checked entry keeps the FFT's output.
        let (checked, routes) = run_at(inputs, &square(), 0, split, true, true);
        assert_eq!((&checked[0].1, routes), (&out, [BatchRoute::Fft]));
    }
}

// What the pre-shifts are for: a batch whose shifts come from its operands' exponents, at a size
// where leaving those bits as scale is far past the bound. Under the solver it is inside the bound
// and the FFT's own outputs stand, verified by residues, as its products are past a debug
// schoolbook's reach.
#[test]
fn test_batch_unaligned_shifts_stay_on_the_fft() {
    let mut rng = StdRng::seed_from_u64(0xba7e);
    let l = 4096;
    let ins = [
        rand_nonzero_vec(l, 1)
            .iter()
            .map(|&x| x | 1 << 63)
            .collect::<Vec<u64>>(),
        fft_worst_operand(2, l, &mut rng),
        structured_vec(l, &mut rng),
        fft_worst_operand(4, l, &mut rng),
    ];
    let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
    // Exponents 3, 11, 6, 14 on the inputs and 5, 9 on the outputs.
    let forms = [
        Form::zero()
            .with::<0, 2>(c(3 + 6 + 64 - 5, false))
            .with::<1, 3>(c(11 + 14 + 64 - 5, true)),
        Form::zero()
            .with::<0, 3>(c(3 + 14 + 128 - 9, false))
            .with::<1, 2>(c(11 + 6 + 128 - 9, false))
            .with::<0, 0>(c(3 + 3 + 128 - 9, true)),
    ];
    assert!(!fft_batch_shape_at(&inputs, &forms, BatchSplit::Scaled).sound);
    let shape = fft_batch_shape(&inputs, &forms);
    assert!(shape.sound && shape.strip, "{shape:?}");
    assert!(scales(&inputs, &forms, BatchSplit::Solved)
        .iter()
        .flatten()
        .all(|&rho| rho == 0));
    let residues = inputs.map(Residues::of);
    let verify = |got: &[(bool, Vec<u64>); 2], what: &str| {
        for (k, (neg, out)) in got.iter().enumerate() {
            let mut want = Residues::ZERO;
            for (a, b, coef) in forms[k].terms() {
                let term = residues[a].mul(residues[b]).shl_bits(coef.sh);
                want = if coef.neg {
                    want.sub(term)
                } else {
                    want.add(term)
                };
            }
            let have = Residues::of(out);
            let have = if *neg { Residues::ZERO.sub(have) } else { have };
            assert_eq!(have, want, "{what}: output {k}");
        }
    };
    let (checked, routes) = run_at(inputs, &forms, 0, BatchSplit::Solved, true, true);
    verify(&checked, "fft_batch_mul");
    assert_eq!(routes, [BatchRoute::Fft; 2]);
    let terms = run(batch_mul_terms_dyn::<4, 2>, inputs, &forms, 0);
    verify(&terms, "terms");
    assert_eq!(checked, terms);
    // On the NTT the same exponents split with nothing to scale either, and the carried limbs
    // put back are nearly whole ones.
    assert!(ntt_scales(&inputs, &forms, BatchSplit::Solved)
        .iter()
        .flatten()
        .all(|&rho| rho == 0));
    let ntt = run(ntt_batch_mul_dyn::<4, 2>, inputs, &forms, 0);
    verify(&ntt, "ntt_batch_mul_dyn");
    assert_eq!(ntt, terms);
    let mut rounding = [FftRounding::default(); 2];
    let raw = run(
        |i, f, o| {
            let (signs, r) = fft_batch_mul_raw(i, f, o);
            rounding = r;
            signs
        },
        inputs,
        &forms,
        0,
    );
    assert_eq!(raw, terms, "{rounding:?}");
    assert!(
        rounding.iter().all(|r| r.err < FFT_FOLD_TRIGGER),
        "{rounding:?}"
    );
}

// The bits each live term of a batch is left to scale by on the NTT (rho), output by output.
fn ntt_scales<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> Vec<Vec<u64>> {
    let shape = ntt_batch_shape_at(inputs, forms, split);
    (0..O)
        .map(|k| {
            let live = forms[k].terms().filter(|&(a, b, _)| {
                !trimmed(inputs[a]).is_empty() && !trimmed(inputs[b]).is_empty()
            });
            live.map(|(a, b, coef)| shape.rest(k, a, b, coef) % 64)
                .collect()
        })
        .collect()
}

// A term's shift on the NTT is 64 d + rho past its inputs' pre-shifts. Here d limbs of twiddle run
// at transform sizes of every radix, and at spans where the three primes' sizes differ (81 is a
// size of two of them, 125 of the third), and rho takes every kind of amount: as scale, with the
// split forced so that no pre-shift takes the bits, and under the solver. Limbs of all ones make
// the largest coefficients.
#[test]
fn test_ntt_batch_limb_and_bit_shifts() {
    let mut rng = StdRng::seed_from_u64(0xba80);
    for l in [1usize, 2, 3, 5, 8, 12, 13, 20, 23, 31, 38, 41, 61, 63] {
        let ones = vec![u64::MAX; l];
        let other = structured_vec(l + l / 3, &mut rng);
        let third = rand_nonzero_vec(l.div_ceil(2), l as u64);
        let inputs = [&ones[..], &other, &third];
        for d in [0u64, 1, 2, 3, l as u64, 2 * l as u64 + 3] {
            for r in [0u64, 1, 15, 16, 17, 31, 32, 33, 47, 62, 63] {
                let forms = [
                    Form::zero()
                        .with::<0, 0>(c(0, false))
                        .with::<0, 1>(c(64 * d + r, true))
                        .with::<2, 2>(c(64 * d, false)),
                    Form::zero()
                        .with::<1, 1>(c(64 * d + r, false))
                        .with::<0, 2>(c(r, true))
                        .with::<1, 2>(c(64 * (d + 1) + r, true)),
                ];
                for split in [BatchSplit::Solved, BatchSplit::Scaled] {
                    let what = format!("l={l} d={d} r={r} {split:?}");
                    // As scale, r bits sit on one term. Up to 47 are inside the bound at these
                    // lengths, so the scale itself runs, and past that the bound sends the batch
                    // term by term. The solver's split leaves what it leaves: check_ntt holds the
                    // route to it.
                    if split == BatchSplit::Scaled {
                        let shape = ntt_batch_shape_at(&inputs, &forms, split);
                        assert_eq!(shape.sound, r <= 47, "{what}: {shape:?}");
                        assert_eq!(ntt_scales(&inputs, &forms, split), [[0, r, 0], [0, 0, 0]]);
                    }
                    check_ntt(inputs, &forms, l % 2, split, &what);
                }
            }
        }
    }
}

// The NTT's pre-shifts are the FFT's with a limb for 16 bits. Shifts that come from one exponent
// an input and one an output leave nothing to scale mod 64; squares an odd distance apart keep
// one bit; pre-shifts past 16 bits, forced, move an output down by more than a limb; and an
// operand of all ones shifted by 63 carries nearly a whole limb, kept at a length where the
// primes' sizes stay as they were and left out where one would grow.
#[test]
fn test_ntt_batch_pre_shifts() {
    let mut rng = StdRng::seed_from_u64(0xba81);
    for round in 0..24u64 {
        let ins: [Vec<u64>; 4] = std::array::from_fn(|i| match (round + i as u64) % 3 {
            0 => vec![u64::MAX; 9 + i],
            1 => structured_vec(14 - i, &mut rng),
            _ => rand_nonzero_vec(11 + 2 * i, round),
        });
        let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
        let e: [u64; 4] = std::array::from_fn(|_| rng.gen_range(0..64));
        let f: [u64; 2] = std::array::from_fn(|_| rng.gen_range(0..64));
        let sh = |a: usize, b: usize, k: usize, limbs: u64| e[a] + e[b] + 64 * (2 + limbs) - f[k];
        let aligned = [
            Form::zero()
                .with::<0, 2>(c(sh(0, 2, 0, 0), false))
                .with::<1, 3>(c(sh(1, 3, 0, 1), true))
                .with::<0, 0>(c(sh(0, 0, 0, 3), false)),
            Form::zero()
                .with::<0, 3>(c(sh(0, 3, 1, 2), true))
                .with::<1, 2>(c(sh(1, 2, 1, 0), false))
                .with::<3, 3>(c(sh(3, 3, 1, 0), false)),
        ];
        let rho = ntt_scales(&inputs, &aligned, BatchSplit::Solved);
        assert!(
            rho.iter().flatten().all(|&r| r == 0),
            "{e:?} {f:?}: {rho:?}"
        );
        check_ntt(
            inputs,
            &aligned,
            0,
            BatchSplit::Solved,
            &format!("aligned {round}"),
        );
        // Any pre-shifts under a limb are another split of the same shifts.
        let any = BatchSplit::Pre(std::array::from_fn(|_| rng.gen_range(0..64)));
        check_ntt(
            inputs,
            &aligned,
            1,
            any,
            &format!("aligned {round} {any:?}"),
        );
    }

    let a = vec![u64::MAX; 12];
    let b = structured_vec(12, &mut rng);
    let two = [&a[..], &b];
    for r in [1u64, 3, 33, 63] {
        let form = [Form::zero()
            .with::<0, 0>(c(0, false))
            .with::<1, 1>(c(r, true))];
        let rho = ntt_scales(&two, &form, BatchSplit::Solved);
        assert_eq!(rho.iter().flatten().sum::<u64>(), 1, "r={r}: {rho:?}");
        check_ntt(
            two,
            &form,
            0,
            BatchSplit::Solved,
            &format!("odd squares r={r}"),
        );
    }

    // Down by 126 bits: a limb and 62 bits.
    let far = BatchSplit::Pre([63, 63]);
    let shape = ntt_batch_shape_at(&two, &triple(), far);
    assert_eq!(shape.down, [126; 3], "{shape:?}");
    check_ntt(two, &triple(), 0, far, "down 126");
    check_ntt(two, &triple(), 2, far, "down 126");

    // Down by more than the 127 bits two spare limbs hold beside a sign. x y under 63-bit
    // pre-shifts is 126 bits down, and the output takes the residue of the heavy z², 34 bits into
    // a limb, which is 32 more. z² fills its output to within 29 bits of the top.
    let (x, y, z) = (vec![3u64], vec![5u64], vec![u64::MAX; 8]);
    let three = [&x[..], &y, &z];
    for neg in [false, true] {
        let form = [Form::<3>::zero()
            .with::<0, 1>(c(0, neg))
            .with::<2, 2>(c(34, !neg))];
        let split = BatchSplit::Pre([63, 63, 0]);
        let shape = ntt_batch_shape_at(&three, &form, split);
        assert!(shape.sound && shape.down == [158], "{shape:?}");
        check_ntt(three, &form, 0, split, "down 158");
        check_ntt(three, &form, 3, split, "down 158");
    }

    // 2 l - 1 limbs kept as they are, and 2 l + 1 with the carried limbs: the same sizes for
    // every prime at 7 limbs (13 and 15 both take 15) and at 21 (45), and not at 8 (15 against
    // 18) or 16 (32 against 36).
    for (l, strip) in [(7usize, false), (8, true), (16, true), (21, false)] {
        let a = vec![u64::MAX; l];
        let b = vec![u64::MAX; l];
        let two = [&a[..], &b];
        for split in [BatchSplit::Pre([63, 63]), BatchSplit::Pre([1, 62])] {
            let shape = ntt_batch_shape_at(&two, &triple(), split);
            assert_eq!(shape.strip, strip, "l={l}: {shape:?}");
            check_ntt(
                two,
                &triple(),
                0,
                split,
                &format!("carried l={l} {split:?}"),
            );
        }
        // With bits left to scale, and a limb of twiddle, on the parts put back. Past the
        // pre-shifts the terms are 0, 9 and 40 bits into a limb, and the output takes the 40, which
        // leaves the least to scale.
        let apart = [Form::zero()
            .with::<0, 0>(c(126, false))
            .with::<0, 1>(c(126 + 64 + 9, true))
            .with::<1, 1>(c(126 + 128 + 40, false))];
        let split = BatchSplit::Pre([63, 63]);
        assert_eq!(ntt_scales(&two, &apart, split), [[24, 33, 0]]);
        check_ntt(two, &apart, 0, split, &format!("carried apart l={l}"));
    }
}

// ntt_batch_sound is the bound NTT_COEF_ROOM: the limbs of the shorter operand of each term, 2^rho
// times over, summed over an output's terms. Both sides of it are exact, the near side on the
// NTT with coefficients that reach within a part in 500 of 2^186 either side of zero.
#[test]
fn test_ntt_batch_sound_is_the_coefficient_bound() {
    let x = vec![u64::MAX; 511];
    let y = vec![u64::MAX; 511];
    let inputs = [&x[..], &y];
    for neg in [false, true] {
        for (rho, sound) in [(49u64, true), (50, false)] {
            // 511 2^49 + 511 is under 2^58, and 511 2^50 is over it.
            let forms = [Form::zero()
                .with::<0, 0>(c(0, !neg))
                .with::<1, 1>(c(rho, neg))];
            let shape = ntt_batch_shape_at(&inputs, &forms, BatchSplit::Scaled);
            assert_eq!(shape.sound, sound, "rho={rho}: {shape:?}");
            assert_eq!(ntt_scales(&inputs, &forms, BatchSplit::Scaled), [[0, rho]]);
            let what = format!("rho={rho} neg={neg}");
            let routes = check_ntt(inputs, &forms, 0, BatchSplit::Scaled, &what);
            let want = if sound {
                BatchRoute::Ntt
            } else {
                BatchRoute::Terms
            };
            assert_eq!(routes, Some([want; 1]), "{what}");
        }
    }
    // The shorter operand's limbs are a term's weight, and an output's terms add up.
    let short = vec![u64::MAX; 4];
    let weigh = |forms: &[Form<2>; 1]| {
        ntt_batch_shape_at(&[&x[..], &short], forms, BatchSplit::Scaled).sound
    };
    let lone = |rho| {
        [Form::zero()
            .with::<0, 1>(c(rho, false))
            .with::<1, 1>(c(0, true))]
    };
    assert!(weigh(&lone(55)) && !weigh(&lone(56)));
    let pair = |rho| {
        [Form::zero()
            .with::<0, 1>(c(rho, false))
            .with::<1, 1>(c(rho, true))
            .with::<0, 0>(c(0, false))]
    };
    assert!(weigh(&pair(54)) && !weigh(&pair(55)));
    assert_eq!(NTT_COEF_ROOM, 1 << 58);
    check_ntt(
        [&x[..], &short],
        &lone(55),
        0,
        BatchSplit::Scaled,
        "lone 55",
    );
    check_ntt(
        [&x[..], &short],
        &pair(54),
        0,
        BatchSplit::Scaled,
        "pair 54",
    );
}

// A static batch at N whose coefficients span exactly `span` limbs, a·b being that long with b of
// `short` limbs (3 or more), against the oracle: its routes. Top limbs of 1 keep each output as
// long as its span and no longer, so that the span can reach N.
//   a b - 2^(64 d + r) c², with c² put where its top is the span's: wholly past a wrap from 3
//     limbs past it, and
//   c² + 2^64 a c, or c² + a c where r is set: a term wholly below the wrap, and a second use of
//     a. Without the limb's shift that one reaches a limb less past the wrap than a b does, so a's
//     top is needed at two lengths, the shorter by the later term.
fn wrapped_case<const N: usize>(
    span: usize,
    short: usize,
    r: u64,
    extra: usize,
    rng: &mut StdRng,
) -> [BatchRoute; 2] {
    let topped = |mut v: Vec<u64>| {
        *v.last_mut().unwrap() = 1;
        v
    };
    let a = topped(structured_vec(span + 1 - short, rng));
    let b = topped(vec![u64::MAX; short]);
    let third = topped(vec![u64::MAX; 2]);
    let inputs = [&a[..], &b, &third];
    let d = (span - 3) as u64;
    let forms = [
        Form::zero()
            .with::<0, 1>(c(0, false))
            .with::<2, 2>(c(64 * d + r, true)),
        Form::zero()
            .with::<2, 2>(c(0, false))
            .with::<0, 2>(c(if r == 0 { 64 } else { 0 }, false)),
    ];
    let what = format!("N={N} span={span} short={short} r={r} +{extra}");
    assert_eq!(batch_out_lens(&inputs, &forms)[0], span, "{what}");
    // The bits as scale, which leaves the span as it is.
    let split = BatchSplit::Scaled;
    assert_eq!(
        ntt_batch_shape_at(&inputs, &forms, split).digits,
        span as u64
    );
    let (got, routes) = run_static_at::<N, 3, 2>(inputs, &forms, extra, split).expect(&what);
    assert_outputs(&got, &inputs, &forms, &what);
    routes
}

// The static engine where a prime has no transform size between the batch's span and N: it runs
// the batch wrapped at its largest size inside N and unwraps it. N sits just above a size (20,
// 64, 120 and 125, 4096), with spans from one past it to N: every prime wraps, or at 127 with a
// span up to 125 two of the three, the third having 125 for a size.
#[test]
fn test_ntt_batch_static_wraps() {
    let mut rng = StdRng::seed_from_u64(0xba82);
    fn sweep<const N: usize>(spans: &[usize], rng: &mut StdRng) {
        for &span in spans {
            let wraps = find_max_ntt_size(span) > N;
            for short in [3, (span + 1) / 2] {
                for (r, extra) in [(0, 0), (5, 1)] {
                    let routes = wrapped_case::<N>(span, short, r, extra, rng);
                    let want = match wraps {
                        true => BatchRoute::NttWrapped,
                        false => BatchRoute::Ntt,
                    };
                    assert_eq!(routes, [want; 2], "N={N} span={span} short={short}");
                }
            }
        }
    }
    sweep::<23>(&[16, 20, 21, 22, 23], &mut rng);
    sweep::<70>(&[64, 65, 66, 67, 68, 69, 70], &mut rng);
    sweep::<127>(&[120, 121, 122, 123, 124, 125, 126, 127], &mut rng);
    sweep::<4200>(&[4096, 4097, 4099, 4160, 4200], &mut rng);
    assert!(find_max_ntt_size(23) > 23 && find_max_ntt_size(4200) > 4200);
    assert!(find_max_ntt_size(125) > 127 && find_max_ntt_size(20) == 20);

    // Wrapped, with each operand's carried limb left out and the output moved down 126 bits. The
    // carried limbs take the span from 21 to 23, which changes no prime's size (24 either way),
    // so a dynamic batch keeps them. At N = 22 that is past N, so the static one leaves them out.
    let a = [vec![u64::MAX; 10], vec![2]].concat();
    let b = [structured_vec(10, &mut rng), vec![3]].concat();
    let inputs = [&a[..], &b];
    assert_eq!(batch_out_lens(&inputs, &product()), [21]);
    let split = BatchSplit::Pre([63, 63]);
    let shape = ntt_batch_shape_at(&inputs, &product(), split);
    assert!(
        !shape.strip && shape.digits == 23 && shape.down == [126],
        "{shape:?}"
    );
    for extra in [0, 2] {
        let (got, routes) = run_static_at::<22, 2, 1>(inputs, &product(), extra, split).unwrap();
        assert_outputs(&got, &inputs, &product(), "stripped to fit");
        assert_eq!(routes, [BatchRoute::NttWrapped]);
        let (got, routes) = run_static_at::<23, 2, 1>(inputs, &product(), extra, split).unwrap();
        assert_outputs(&got, &inputs, &product(), "kept");
        assert_eq!(routes, [BatchRoute::NttWrapped]);
    }
}

// The small batch that unwraps a wrapped one has to fit N itself. It does at every N, for every
// prime, at the longest span, which needs the most.
#[test]
fn test_ntt_batch_unwrap_fits_every_n() {
    for cap in 1..=40_000 {
        assert!(ntt_batch_unwrap_fits(cap), "N = {cap}");
    }
}

// The static engine's capacity is its outputs' limbs: an output longer than N is an error that
// touches nothing (run_static_at checks that), and one of exactly N limbs is computed. A batch
// whose coefficients span more than N, as an output moved down can, goes term by term.
#[test]
fn test_ntt_batch_static_capacity() {
    let ones = vec![u64::MAX; 12];
    let topped = [vec![u64::MAX; 11], vec![1]].concat();
    let split = BatchSplit::Solved;
    let full = [&ones[..], &ones];
    assert_eq!(
        run_static_at::<23, 2, 1>(full, &product(), 0, split),
        Err(CapacityError { min_n: 24 })
    );
    assert_eq!(
        run_static_at::<23, 2, 3>(full, &triple(), 1, split),
        Err(CapacityError { min_n: 24 })
    );
    let exact = [&topped[..], &topped];
    for (forms, what) in [(triple(), "triple"), (apart_exact(), "apart")] {
        assert_eq!(batch_out_lens(&exact, &forms).into_iter().max(), Some(23));
        let (got, routes) = run_static_at::<23, 2, 3>(exact, &forms, 0, split).unwrap();
        assert_outputs(&got, &exact, &forms, what);
        assert_eq!(routes, [BatchRoute::NttWrapped; 3], "{what}");
    }
    // x y + z² with x and y pre-shifted 32 bits each moves the output down a limb, which puts z²
    // a limb up in the working sum: 24 limbs of coefficients for an output of 23, with nothing
    // carried that could be left out.
    let (x, y) = ([5u64], [7u64]);
    let low = [&x[..], &y, &topped];
    let sum = [Form::<3>::zero()
        .with::<0, 1>(Coef::ONE)
        .with::<2, 2>(Coef::ONE)];
    let far = BatchSplit::Pre([32, 32, 0]);
    assert_eq!(batch_out_lens(&low, &sum), [23]);
    let shape = ntt_batch_shape_at(&low, &sum, far);
    assert!(
        shape.sound && shape.digits == 24 && shape.down == [64],
        "{shape:?}"
    );
    let (got, routes) = run_static_at::<23, 3, 1>(low, &sum, 0, far).unwrap();
    assert_outputs(&got, &low, &sum, "span past N");
    assert_eq!(routes, [BatchRoute::Terms]);
    // With a limb more it runs on the transforms.
    let (got, routes) = run_static_at::<70, 3, 1>(low, &sum, 0, far).unwrap();
    assert_outputs(&got, &low, &sum, "span inside N");
    assert_eq!(routes, [BatchRoute::Ntt]);
    // One limb: nothing to share, and no room for a working sum.
    let (x, y) = ([3u64], [5u64]);
    let (got, routes) = run_static_at::<1, 2, 3>([&x[..], &y], &triple(), 0, split).unwrap();
    assert_outputs(&got, &[&x[..], &y], &triple(), "N = 1");
    assert_eq!(routes, [BatchRoute::Terms; 3]);
    let wide = [u64::MAX];
    assert_eq!(
        run_static_at::<1, 2, 1>([&wide[..], &wide], &product(), 0, split),
        Err(CapacityError { min_n: 2 })
    );
}

// a², a b and b² shifted apart by limbs, each inside 23 limbs for operands of 12 with a top of 1.
fn apart_exact() -> [Form<2>; 3] {
    [
        Form::zero()
            .with::<0, 0>(c(0, false))
            .with::<0, 1>(c(0, true)),
        Form::zero().with::<0, 1>(Coef::ONE),
        Form::zero()
            .with::<1, 1>(c(0, true))
            .with::<0, 0>(c(0, false))
            .with::<0, 1>(c(0, false)),
    ]
}

// The NTT's largest batch is read from the primes: the largest transform all three have. A span
// of exactly that is inside it, where every prime still has a size to give, and one limb more is
// outside, where one has none to ask for.
#[test]
fn test_ntt_batch_max_size_is_the_primes() {
    let max = NTT_BATCH_MAX_SIZE;
    // The least of the three: the third prime's, 2^46 3^4 5^2.
    assert_eq!(max, (1 << 46) * 81 * 25);
    let (x, y) = ([1u64], [1u64]);
    let apart = |limbs: u64| {
        [Form::<2>::zero()
            .with::<0, 0>(Coef::ONE)
            .with::<1, 1>(c(64 * limbs, false))]
    };
    let at = ntt_batch_shape(&[&x[..], &y], &apart(max - 1));
    assert!(at.sound && at.digits == max, "{at:?}");
    let past = ntt_batch_shape(&[&x[..], &y], &apart(max));
    assert!(!past.sound && past.digits == max + 1, "{past:?}");
    assert!(find_max_ntt_size(max as usize) as u64 >= max);
    assert!(std::panic::catch_unwind(|| find_max_ntt_size(max as usize + 1)).is_err());
}
