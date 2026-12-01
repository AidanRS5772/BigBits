//! The batch engines: quadratic forms of several inputs on shared transforms. The oracle is schoolbook
//! (mul_ref) with shifts and signed sums done here on plain vectors, sharing nothing with the code
//! under test. A checked entry redoes a wrong FFT, so the arithmetic is tested through
//! fft_batch_mul_raw, as the other FFT entries' is through theirs.
use super::{fft_worst_operand, mul_ref, rand_nonzero_vec, structured_vec, FFT_WORST_KINDS};
use crate::utils::mul::*;
use bigbits_ntt::find_max_ntt_size;
use crate::utils::utils::inc_buf;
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

// An entry on poisoned outputs of these lengths: each output's sign and buffer, and what the
// entry answers beside its signs (its routes, its roundings).
fn run_on<const O: usize, R>(
    lens: [usize; O],
    entry: impl FnOnce([&mut [u64]; O]) -> ([bool; O], R),
) -> ([(bool, Vec<u64>); O], R) {
    let mut bufs = lens.map(|n| vec![POISON; n]);
    let (signs, rest) = entry(bufs.each_mut().map(|buf| &mut buf[..]));
    let mut signs = signs.into_iter();
    (bufs.map(|buf| (signs.next().unwrap(), buf)), rest)
}

// An entry's signs and routes apart, as run_on takes them.
fn routed<const O: usize>(done: [(bool, BatchRoute); O]) -> ([bool; O], [BatchRoute; O]) {
    (done.map(|(neg, _)| neg), done.map(|(_, route)| route))
}

// batch_out_lens + extra limbs for each output.
fn full_lens<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
) -> [usize; O] {
    batch_out_lens(inputs, forms).map(|n| n + extra)
}

// One entry on poisoned outputs of batch_out_lens + extra limbs: each output's sign and buffer.
fn run<const I: usize, const O: usize>(
    entry: impl FnOnce([&[u64]; I], &[Form<I>; O], [&mut [u64]; O]) -> [bool; O],
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
) -> [(bool, Vec<u64>); O] {
    run_on(full_lens(&inputs, forms, extra), |outs| (entry(inputs, forms, outs), ())).0
}

// fft_batch_mul_at with its split of the shifts and its guards as given: the outputs, and each one's
// route. It runs with no transform on the pool and with every one there (`batch.fft_par` at its
// two ends), which must give the same outputs by the same routes.
fn run_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    split: BatchSplit<I>,
    gate: bool,
    fold: bool,
) -> ([(bool, Vec<u64>); O], [BatchRoute; O]) {
    let lens = full_lens(&inputs, forms, extra);
    let at = |fft_par: usize| {
        run_on(lens, |outs| routed(fft_batch_mul_at(inputs, forms, outs, split, gate, fold, fft_par)))
    };
    let (alone, pooled) = (at(usize::MAX), at(0));
    assert_eq!(alone, pooled, "the FFT batch on the pool differs from the loop");
    alone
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
// where the batch is sound, which must also read under the trigger. And the FFT with each
// product on an inverse transform of its own, which gives the same outputs by its own route.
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
    let (apart, routes) = run_apart(inputs, forms, extra);
    assert_outputs(&apart, &inputs, forms, &format!("{what} (apart)"));
    assert_eq!(apart, got, "{what}: the products apart");
    // Every product of a batch the fused FFT can vouch for is within a single product's bound.
    if fft_batch_sound(&inputs, forms) && fft_batch_shape(&inputs, forms).digits != 0 {
        assert_eq!(routes, [BatchRoute::Apart; O], "{what}: apart's route");
    }
    check_dispatch(inputs, forms, extra, what);
}

// fft_batch_apart_mul_at: the outputs, and each one's route. With no transform
// on the pool and with every one there, which must agree.
fn run_apart<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
) -> ([(bool, Vec<u64>); O], [BatchRoute; O]) {
    let lens = full_lens(&inputs, forms, extra);
    let at = |fft_par: usize| {
        run_on(lens, |outs| routed(fft_batch_apart_mul_at(inputs, forms, outs, fft_par)))
    };
    let (alone, pooled) = (at(usize::MAX), at(0));
    assert_eq!(alone, pooled, "the products apart on the pool differ from the loop");
    alone
}

// The dispatcher's knobs with its transforms' prices pinned: free, so that a component takes a
// transform wherever one is sound, or past any price, so that none does. Either way the pick is
// one the preset has no say in.
// batch_pick_at for outputs in full.
fn pick_full<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    kn: &BatchKnobs,
) -> BatchPick<I, O> {
    batch_pick_at(inputs, forms, &[usize::MAX; O], kn)
}

// The live knobs with the transforms' prices at `transform` and the floors at 0, and a network
// that picks as those prices would: with them free (0) the shared transform wherever it can run,
// else products apart, else term by term; past any price term by term.
fn knobs(transform: f64) -> BatchKnobs<'static> {
    let mut kn = BatchKnobs::read();
    (kn.eq.fft, kn.eq.fft_pool, kn.eq.ntt_batch) = ([transform; 10], [transform; 5], [transform; 12]);
    (kn.eq.fft_pool_wait, kn.terms_to, kn.sparse_to) = (transform, 0, 0);
    kn.net = forced_net(if transform == 0.0 { [0.0, 2.0, 1.0] } else { [1.0, 0.0, 0.0] });
    kn
}

// A batch network whose logits are `prefer` (term by term, the shared transform, products apart)
// whatever its inputs: every weight 0 but the last layer's biases.
fn forced_net(prefer: [f32; 3]) -> &'static [f32] {
    let (i, h, o) = crate::tuning::schema::BATCH_NET;
    let (i, h, o) = (i as usize, h as usize, o as usize);
    let mut w = vec![0.0f32; crate::utils::net::len(i, h, o)];
    let b = i * h + h + h * o;
    w[b..b + 3].copy_from_slice(&prefer);
    Box::leak(w.into_boxed_slice())
}

// The equations' way for a batch of one component (0 term by term, 1 the shared transform, 2
// products apart; term by term under a floor): the price `batch_forms_ns` reads, and what the
// network's tuner compares its picks with.
fn eq_way<const I: usize, const O: usize>(inputs: &[&[u64]; I], forms: &[Form<I>; O], out_lens: &[usize; O], kn: &BatchKnobs) -> usize {
    let facts = batch_facts_at(inputs, forms, out_lens, kn);
    assert_eq!(facts.len(), 1, "one component");
    if facts[0].floored { 0 } else { facts[0].eq_pick() }
}

// A network that takes products apart wherever they can run, else the shared transform.
fn apart_net(kn: BatchKnobs<'static>) -> BatchKnobs<'static> {
    BatchKnobs { net: forced_net([0.0, 1.0, 2.0]), ..kn }
}

// batch_mul_dyn_at at explicit knobs, the FFT forced under a split where one is given: the
// outputs, and each one's route.
fn run_dispatch<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    forced: Option<BatchSplit<I>>,
    kn: &BatchKnobs,
) -> ([(bool, Vec<u64>); O], [BatchRoute; O]) {
    run_lens(inputs, forms, full_lens(&inputs, forms, extra), forced, kn)
}

// The two dispatchers against the oracle: the dynamic one under the build's knobs, with its
// transforms free and with them past any price; and the static one at the least of the tests' Ns
// that holds the outputs, with its NTT batch from any span and from none. Returns the dynamic
// one's routes with its transforms free.
fn check_dispatch<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    what: &str,
) -> [BatchRoute; O] {
    let got = run(batch_mul_dyn::<I, O>, inputs, forms, extra);
    assert_outputs(&got, &inputs, forms, &format!("{what} (batch_mul_dyn)"));
    let (again, _) = run_dispatch(inputs, forms, extra, None, &BatchKnobs::read());
    assert_eq!(again, got, "{what}: batch_mul_dyn_at");
    let (free, routes) = run_dispatch(inputs, forms, extra, None, &knobs(0.0));
    assert_eq!(free, got, "{what}: transforms free");
    // The same picks with every transform a task on the pool, and with none.
    for par in [(0, 0), (usize::MAX, usize::MAX)] {
        let kn = BatchKnobs { par, ..knobs(0.0) };
        let pooled = run_dispatch(inputs, forms, extra, None, &kn);
        assert_eq!(pooled, (free.clone(), routes), "{what}: pool gates {par:?}");
    }
    let (dear, terms) = run_dispatch(inputs, forms, extra, None, &knobs(f64::MAX));
    assert_eq!(dear, got, "{what}: transforms dear");
    for (free, dear) in routes.iter().zip(&terms) {
        let (single, by_terms) = (BatchRoute::Single, BatchRoute::Terms);
        assert!(
            *dear == by_terms || (*dear == single && *free == single),
            "{what}: {routes:?} {terms:?}"
        );
    }
    for static_ntt in [0, usize::MAX] {
        let entry = StaticEntry::Dispatch(static_ntt);
        if let Some((fixed, static_routes)) = run_static(inputs, forms, extra, entry) {
            let what = format!("{what} (batch_mul_static, from {static_ntt})");
            assert_outputs(&fixed, &inputs, forms, &what);
            assert_eq!(fixed, got, "{what}: the dispatchers differ");
            // A single product is one in either, and with no span reaching the cutoff nothing
            // takes a transform.
            for k in 0..O {
                let single = (
                    routes[k] == BatchRoute::Single,
                    static_routes[k] == BatchRoute::Single,
                );
                assert_eq!(single.0, single.1, "{what}: output {k}");
                let transform =
                    static_routes[k] == BatchRoute::Ntt;
                assert!(
                    static_ntt == 0 || !transform,
                    "{what}: output {k} {static_routes:?}"
                );
            }
        }
    }
    routes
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
    // With no transform or output on the pool, and with every one there (`mul.ntt_par` at its
    // two ends).
    let lens = full_lens(&inputs, forms, extra);
    let at = |ntt_par: usize| {
        run_on(lens, |outs| routed(ntt_batch_mul_dyn_at(inputs, forms, outs, split, ntt_par)))
    };
    let (got, routes) = at(usize::MAX);
    assert_eq!(at(0), (got.clone(), routes), "{what}: the NTT batch on the pool differs");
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

// A static entry for run_static_at: the NTT engine under a split of the shifts, or the
// dispatcher at an explicit `batch.static_ntt`.
#[derive(Clone, Copy)]
enum StaticEntry<const I: usize> {
    Engine(BatchSplit<I>),
    Dispatch(usize),
}

impl<const I: usize> From<BatchSplit<I>> for StaticEntry<I> {
    fn from(split: BatchSplit<I>) -> Self {
        StaticEntry::Engine(split)
    }
}

// A static entry at the least of these Ns that holds the outputs; None past the last.
// 23, 70, 127 and 4200 sit just above a transform size, where a batch's transform wraps.
fn run_static<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    extra: usize,
    entry: impl Into<StaticEntry<I>>,
) -> Option<([(bool, Vec<u64>); O], [BatchRoute; O])> {
    let entry = entry.into();
    let need = batch_out_lens(&inputs, forms).into_iter().max().unwrap();
    macro_rules! least {
        ($($n:literal)*) => {$(
            if need <= $n {
                let done = run_static_at::<$n, I, O>(inputs, forms, extra, entry);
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
    entry: impl Into<StaticEntry<I>>,
) -> Result<([(bool, Vec<u64>); O], [BatchRoute; O]), CapacityError> {
    let entry = entry.into();
    let lens = batch_out_lens(&inputs, forms);
    let mut bufs: [Vec<u64>; O] = std::array::from_fn(|k| vec![POISON; lens[k] + extra]);
    let done = std::thread::scope(|scope| {
        let mut left = bufs.iter_mut();
        let outs: [&mut [u64]; O] = std::array::from_fn(|_| left.next().unwrap().as_mut_slice());
        std::thread::Builder::new()
            .stack_size(64 << 20)
            .spawn_scoped(scope, move || match entry {
                StaticEntry::Engine(split) => {
                    ntt_batch_mul_static_at::<N, I, O>(inputs, forms, outs, split)
                }
                StaticEntry::Dispatch(static_ntt) => {
                    batch_mul_static_at::<N, I, O>(inputs, forms, outs, static_ntt)
                }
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
    // The pool's tasks do the loop's arithmetic in its order: the same outputs, and the same
    // roundings to the bit.
    let lens = full_lens(&inputs, forms, extra);
    let at = |fft_par: usize| {
        run_on(lens, |outs| fft_batch_mul_raw_par_at(inputs, forms, outs, split, fft_par))
    };
    let (got, rounding) = at(usize::MAX);
    assert_eq!(at(0), (got.clone(), rounding), "{what} (raw): the pool differs from the loop");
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
        assert_residues(&residues, &forms, got, what)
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
    let (raw, rounding) =
        run_on(full_lens(&inputs, &forms, 0), |outs| fft_batch_mul_raw(inputs, &forms, outs));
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
    let (got, rounding) = run_on(full_lens(&inputs, &forms, 0), |outs| {
        fft_batch_mul_raw_at(inputs, &forms, outs, SCALED)
    });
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
            // The dispatcher redoes what the fold check refuses on the NTT, which is sound here.
            let (sent, route) = run_dispatch(inputs, &forms, 0, Some(SCALED), &knobs(0.0));
            assert_outputs(&sent, &inputs, &forms, &format!("{what} (dispatched)"));
            assert_eq!(route, [redone(BatchRoute::NttRedo)], "{what} (dispatched)");
            // Left to itself it splits the shifts, and the FFT is sound.
            let (sent, route) = run_dispatch(inputs, &forms, 0, None, &knobs(0.0));
            assert_outputs(&sent, &inputs, &forms, &format!("{what} (solved)"));
            assert_eq!(route, [BatchRoute::Fft], "{what} (dispatched, solved)");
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

// Each output against its form's value mod the NTT primes, from the inputs' residues.
fn assert_residues<const I: usize, const O: usize>(
    residues: &[Residues; I],
    forms: &[Form<I>; O],
    got: &[(bool, Vec<u64>); O],
    what: &str,
) {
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
}

// The bits each live term of a batch is left to scale by (rho) under a shape of `width`-bit
// digits, output by output.
fn rhos<const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    width: u64,
) -> Vec<Vec<u64>> {
    (0..O)
        .map(|k| {
            let live = forms[k].terms().filter(|&(a, b, _)| {
                !trimmed(inputs[a]).is_empty() && !trimmed(inputs[b]).is_empty()
            });
            live.map(|(a, b, coef)| shape.rest(k, a, b, coef) % width)
                .collect()
        })
        .collect()
}

// rhos on the FFT.
fn scales<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> Vec<Vec<u64>> {
    rhos(&fft_batch_shape_at(inputs, forms, split), inputs, forms, 16)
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

// A form's cell set at run time: `with` takes the cell as const parameters.
fn with3(form: Form<3>, a: usize, b: usize, coef: Coef) -> Form<3> {
    match (a, b) {
        (0, 0) => form.with::<0, 0>(coef),
        (0, 1) => form.with::<0, 1>(coef),
        (0, 2) => form.with::<0, 2>(coef),
        (1, 1) => form.with::<1, 1>(coef),
        (1, 2) => form.with::<1, 2>(coef),
        _ => form.with::<2, 2>(coef),
    }
}

// An output's shift under given pre-shifts, and under none with every leftover bit as scale,
// against the rule written out with whole-number remainders, on both engines' digits. Of the
// residues mod the digit's width of its live terms' shifts less their inputs' pre-shifts, the
// output takes the first that leaves the least to scale, a term weighing what the bound counts
// for its shorter operand; then the most that leaves every term's digits nonnegative. The shape
// computes it by masks, costing a residue once. Shifts sit either side of a digit, of a limb and
// of the most a move down takes, far apart, and at the top of a u64; one input in five is zero.
#[test]
fn test_batch_out_shift_is_the_cheapest_residue() {
    type Shape = fn(&[&[u64]; 3], &[Form<3>; 2], BatchSplit<3>) -> BatchShape<3, 2>;
    let engines: [(i128, fn(usize) -> u128, Shape); 2] = [
        (16, |short| 4 * short as u128 + 8, fft_batch_shape_at),
        (64, |short| short as u128, ntt_batch_shape_at),
    ];
    let mut rng = StdRng::seed_from_u64(0x0ff5e7);
    let mut seen = (0, 0, 0);
    for round in 0..3000 {
        for (w, weight, shape_at) in engines {
            let lens: [usize; 3] = std::array::from_fn(|_| match rng.gen_ratio(1, 5) {
                true => 0,
                false => rng.gen_range(1..=40),
            });
            let ins = lens.map(|l| match l {
                0 => vec![],
                _ => rand_nonzero_vec(l, round as u64 + l as u64),
            });
            let inputs = [&ins[0][..], &ins[1], &ins[2]];
            let shift = |rng: &mut StdRng| {
                let near = [0, w as u64, 64, 3 * w as u64 - 3, 1 << 40, u64::MAX - 200];
                near[rng.gen_range(0..near.len())].saturating_add_signed(rng.gen_range(-3..=67))
            };
            let mut terms: [Vec<(usize, usize, u64)>; 2] = [vec![], vec![]];
            let mut forms = [Form::<3>::zero(); 2];
            for k in 0..2 {
                for a in 0..3 {
                    for b in a..3 {
                        if rng.gen_ratio(1, 2) {
                            let sh = shift(&mut rng);
                            forms[k] = with3(forms[k], a, b, c(sh, rng.gen()));
                            terms[k].push((a, b, sh));
                        }
                    }
                }
            }
            let pre: [u8; 3] = std::array::from_fn(|_| rng.gen_range(0..w) as u8);
            for (split, pre, scaled) in [
                (BatchSplit::Pre(pre), pre, false),
                (BatchSplit::Scaled, [0; 3], true),
            ] {
                let shape = shape_at(&inputs, &forms, split);
                for k in 0..2 {
                    // Each live term's weight, and its shift less its inputs' pre-shifts.
                    let live: Vec<(u128, i128)> = terms[k]
                        .iter()
                        .filter(|&&(a, b, _)| lens[a] != 0 && lens[b] != 0)
                        .map(|&(a, b, sh)| {
                            let left = sh as i128 - pre[a] as i128 - pre[b] as i128;
                            (weight(lens[a].min(lens[b])), left)
                        })
                        .collect();
                    let what = format!("round {round} w {w} {split:?} output {k}: {shape:?}");
                    if live.is_empty() {
                        assert_eq!((shape.base[k], shape.down[k]), (None, 0), "{what}");
                        continue;
                    }
                    let cost = |u: i128| {
                        live.iter()
                            .map(|&(weight, left)| weight << (left - u).rem_euclid(w))
                            .fold(0u128, u128::saturating_add)
                    };
                    let residues = live.iter().map(|&(_, left)| left.rem_euclid(w));
                    let u = match scaled {
                        true => live.iter().map(|&(_, left)| left).min().unwrap(),
                        false => residues.min_by_key(|&u| cost(u)).unwrap(),
                    };
                    let most = live.iter().map(|&(_, left)| left - (left - u).rem_euclid(w));
                    let want = match most.min().unwrap() {
                        up if up >= 0 => (Some(up as u64), 0),
                        down => (Some(0), (-down) as u8),
                    };
                    assert_eq!((shape.base[k], shape.down[k]), want, "{what}");
                    seen.0 += (want.1 != 0) as usize;
                    seen.1 += (cost(u) != cost(live[0].1)) as usize;
                    seen.2 += (live.len() > 1 && want.0 > Some(1 << 39)) as usize;
                }
            }
        }
    }
    // Outputs moved down, ones whose first term's residue isn't the cheapest, and ones based far
    // up all came by.
    assert!(seen.0 > 500 && seen.1 > 500 && seen.2 > 50, "{seen:?}");
}

// The limb a pre-shift carries into is part of its input: it is transformed, and nothing is put
// back afterwards. At a length whose product just fills a transform (8 l digits, an FFT size) it
// takes the next size up; at any other length the size is the same with it. Both against the
// oracle, on operands that carry in each place: one input, the other, both, a square; a lone top
// bit, whose shifted low limbs are all zero; a top limb too small to carry; terms that subtract;
// and a carried limb under a term left bits to scale.
#[test]
fn test_batch_carried_limb_is_transformed() {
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
                // a^2, ab, b^2: the square of an input that carries needs 8 l + 1 digits, which is
                // a larger transform exactly where 8 l digits is one.
                let shape = fft_batch_shape_at(&inputs, &triple(), split);
                let any = carries(x, pre[0] as u32) || carries(y, pre[1] as u32);
                let size = find_fft_size(shape.digits as usize);
                assert_eq!(shape.digits as usize == 8 * l + 1, any, "{what} {pre:?}: {shape:?}");
                assert_eq!(size > find_fft_size(8 * l), fits && any, "{what} {pre:?}: {shape:?}");
                // The same inputs under terms that subtract and sit digits apart: the outputs are
                // the oracle's.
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

    // A carried limb under a term with digits of twiddle and bits of scale: b's fifteen bits of
    // overflow, under a term that sits three digits and eight bits up (2^56). c's square, at a
    // length that just fills a transform, carries too and takes the next size; a is long, so that
    // b's term is the one left the eight bits to scale.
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
        assert!(find_fft_size(shape.digits as usize) > 8 * 16, "{shape:?}");
        assert_eq!(shape.rest(1, 1, 1, c(86, true)), 56, "{shape:?}");
        for extra in [0usize, 2] {
            check_at(
                inputs,
                &wide,
                extra,
                split,
                &format!("carried under scale, kind {kind}"),
            );
        }
    }
}

// The fold check on operands as transformed. A one-sign square large enough to read past the
// trigger, with its input pre-shifted five bits and the limb that carries in its transform: the
// check must test the coefficients against the shifted operand, its carried limb with it (it is
// the transform it vouches for; the move down afterwards is the residue check's), and pass a
// right output. The input is built so that its worst-case digits are the ones the shift produces.
#[test]
fn test_batch_fold_check_reads_the_operands_as_transformed() {
    let mut rng = StdRng::seed_from_u64(0xba7f);
    // A length whose square reads past the trigger on the M1 (0.26 and 0.28 for the two kinds;
    // at 49151 limbs, which just fills the same transform, the first reads 0.25, at the trigger).
    let l = 45000;
    let mut past = false;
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
        assert!(shape.sound, "{shape:?}");
        assert_eq!((shape.down, shape.digits as usize), ([10], 8 * l + 1));

        let mut out = vec![POISON; batch_out_lens(&inputs, &square())[0]];
        let (signs, rounding) = fft_batch_mul_raw_at(inputs, &square(), [&mut out[..]], split);
        let r = Residues::of(&x);
        assert_eq!(Residues::of(&out), r.mul(r), "kind {kind}: {rounding:?}");
        assert_eq!(signs, [false]);
        assert!(
            !rounding[0].fold_failed,
            "kind {kind}: a right output failed: {rounding:?}"
        );
        past |= rounding[0].err > FFT_FOLD_TRIGGER;
        // The checked entry keeps the FFT's output.
        let (checked, routes) = run_at(inputs, &square(), 0, split, true, true);
        assert_eq!((&checked[0].1, routes), (&out, [BatchRoute::Fft]));
    }
    // On the M1 a kind reads past the trigger, so the check did run.
    #[cfg(target_arch = "aarch64")]
    assert!(past, "no kind read past the trigger");
    let _ = past;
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
    assert!(shape.sound, "{shape:?}");
    assert!(scales(&inputs, &forms, BatchSplit::Solved)
        .iter()
        .flatten()
        .all(|&rho| rho == 0));
    let residues = inputs.map(Residues::of);
    let verify = |got: &[(bool, Vec<u64>); 2], what: &str| {
        assert_residues(&residues, &forms, got, what)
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
    let (raw, rounding) =
        run_on(full_lens(&inputs, &forms, 0), |outs| fft_batch_mul_raw(inputs, &forms, outs));
    assert_eq!(raw, terms, "{rounding:?}");
    assert!(
        rounding.iter().all(|r| r.err < FFT_FOLD_TRIGGER),
        "{rounding:?}"
    );
}

// rhos on the NTT.
fn ntt_scales<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> Vec<Vec<u64>> {
    rhos(&ntt_batch_shape_at(inputs, forms, split), inputs, forms, 64)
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

    // The carried limbs are transformed: 2 l + 1 limbs of span where the inputs as they are
    // take 2 l - 1. The same sizes for every prime at 7 limbs (13 and 15 both take 15) and at 21
    // (45), and larger ones at 8 (15 against 18) and 16 (32 against 36).
    for (l, grows) in [(7usize, false), (8, true), (16, true), (21, false)] {
        let a = vec![u64::MAX; l];
        let b = vec![u64::MAX; l];
        let two = [&a[..], &b];
        let sizes = (find_max_ntt_size(2 * l - 1), find_max_ntt_size(2 * l + 1));
        assert_eq!(sizes.1 > sizes.0, grows, "l={l}: {sizes:?}");
        for split in [BatchSplit::Pre([63, 63]), BatchSplit::Pre([1, 62])] {
            let shape = ntt_batch_shape_at(&two, &triple(), split);
            assert_eq!(shape.digits as usize, 2 * l + 1, "l={l}: {shape:?}");
            check_ntt(
                two,
                &triple(),
                0,
                split,
                &format!("carried l={l} {split:?}"),
            );
        }
        // With bits left to scale, and a limb of twiddle, on operands that carry. Past the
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
//   a b - 2^(64 d + r) c², with c² put where its top is the span's, at the transform's last
//     points, and
//   c² + 2^64 a c, or c² + a c where r is set: a term at the transform's first points, and a
//     second use of a.
fn spanning_case<const N: usize>(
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
    assert_eq!(batch_tight_lens(&inputs, &forms)[0], span, "{what}");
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

// The static engine where a prime has no transform size between the batch's span and N: the
// transform passes N, and runs whole in the guards (until 2026-11-19 it was wrapped at the
// largest size inside N and unwrapped). N sits just above a size (20, 64, 120 and 125, 4096),
// with spans from one past it to N.
#[test]
fn test_ntt_batch_static_transforms_past_n() {
    let mut rng = StdRng::seed_from_u64(0xba82);
    fn sweep<const N: usize>(spans: &[usize], rng: &mut StdRng) {
        for &span in spans {
            for short in [3, (span + 1) / 2] {
                for (r, extra) in [(0, 0), (5, 1)] {
                    let routes = spanning_case::<N>(span, short, r, extra, rng);
                    assert_eq!(routes, [BatchRoute::Ntt; 2], "N={N} span={span} short={short}");
                }
            }
        }
    }
    sweep::<23>(&[16, 20, 21, 22, 23], &mut rng);
    sweep::<70>(&[64, 65, 66, 67, 68, 69, 70], &mut rng);
    sweep::<127>(&[120, 121, 122, 123, 124, 125, 126, 127], &mut rng);
    sweep::<4200>(&[4096, 4097, 4099, 4160, 4200], &mut rng);
    // The sizes those spans take: past N at the top of each sweep, and inside it at its start.
    assert!(find_max_ntt_size(23) > 23 && find_max_ntt_size(4200) > 4200);
    assert!(find_max_ntt_size(125) > 127 && find_max_ntt_size(20) == 20);

    // Each operand's carried limb in its transform, and the output moved down 126 bits. The
    // carried limbs take the span from 21 to 23. At N = 23 that fits and the batch runs on its
    // transforms; at N = 22 it is past N, so the batch isn't sound there and goes term by term.
    let a = [vec![u64::MAX; 10], vec![2]].concat();
    let b = [structured_vec(10, &mut rng), vec![3]].concat();
    let inputs = [&a[..], &b];
    assert_eq!(batch_tight_lens(&inputs, &product()), [21]);
    let split = BatchSplit::Pre([63, 63]);
    let shape = ntt_batch_shape_at(&inputs, &product(), split);
    assert!(shape.digits == 23 && shape.down == [126], "{shape:?}");
    for extra in [0, 2] {
        let (got, routes) = run_static_at::<22, 2, 1>(inputs, &product(), extra, split).unwrap();
        assert_outputs(&got, &inputs, &product(), "past N");
        assert_eq!(routes, [BatchRoute::Terms]);
        let (got, routes) = run_static_at::<23, 2, 1>(inputs, &product(), extra, split).unwrap();
        assert_outputs(&got, &inputs, &product(), "within N");
        assert_eq!(routes, [BatchRoute::Ntt]);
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
        assert_eq!(batch_tight_lens(&exact, &forms).into_iter().max(), Some(23));
        let (got, routes) = run_static_at::<23, 2, 3>(exact, &forms, 0, split).unwrap();
        assert_outputs(&got, &exact, &forms, what);
        assert_eq!(routes, [BatchRoute::Ntt; 3], "{what}");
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
    assert_eq!(batch_tight_lens(&low, &sum), [23]);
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

// The dispatcher splits a call into components, the outputs that share an input directly or
// through other outputs, and runs each on its own: a lone product goes to the product or square
// entry, an output with no live term is zero, and a small group beside a large one keeps its own
// shape.
#[test]
fn test_batch_dispatch_components() {
    let mut rng = StdRng::seed_from_u64(0xba83);
    let ins: [Vec<u64>; 6] = [
        structured_vec(40, &mut rng),
        vec![u64::MAX; 37],
        rand_nonzero_vec(300, 7),
        structured_vec(280, &mut rng),
        vec![u64::MAX; 3],
        vec![0; 5],
    ];
    let six = [&ins[0][..], &ins[1], &ins[2], &ins[3], &ins[4], &ins[5]];
    use BatchRoute::{Fft, Single, Terms};

    // a b and c d: two products with nothing shared.
    let apart = [
        Form::<6>::zero().with::<0, 1>(c(70, true)),
        Form::zero().with::<2, 3>(Coef::ONE),
    ];
    assert_eq!(check_dispatch(six, &apart, 1, "two products"), [Single; 2]);
    // Squares, each alone, and a product with a zero input, which is no term at all.
    let squares = [
        Form::<6>::zero().with::<4, 4>(c(129, false)),
        Form::zero().with::<0, 5>(Coef::ONE),
        Form::zero().with::<2, 2>(Coef::NEG_ONE),
    ];
    let routes = check_dispatch(six, &squares, 2, "squares");
    assert_eq!(routes, [Single, Terms, Single]);
    // One output of two products shares its inverse transform, so it is not a single; nor are two
    // outputs that share an input.
    let shared = [
        Form::<6>::zero()
            .with::<0, 1>(Coef::ONE)
            .with::<2, 3>(Coef::NEG_ONE),
        Form::zero().with::<4, 4>(Coef::ONE),
    ];
    assert_eq!(check_dispatch(six, &shared, 0, "a sum"), [Fft, Single]);
    let chained = [
        Form::<6>::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<1, 2>(Coef::ONE),
        Form::zero().with::<2, 3>(Coef::ONE),
        Form::zero().with::<4, 4>(Coef::ONE),
    ];
    let routes = check_dispatch(six, &chained, 0, "a chain");
    assert_eq!(routes, [Fft, Fft, Fft, Single]);

    // A small group beside a large one: each on a transform of its own size, where one batch
    // would put both on the large one's.
    let two = [
        Form::<6>::zero()
            .with::<0, 0>(Coef::ONE)
            .with::<0, 1>(c(3, true)),
        Form::zero().with::<1, 1>(Coef::ONE),
        Form::zero()
            .with::<2, 2>(Coef::ONE)
            .with::<2, 3>(c(64, false)),
        Form::zero().with::<3, 3>(Coef::NEG_ONE),
    ];
    assert_eq!(check_dispatch(six, &two, 1, "two groups"), [Fft; 4]);
    let small = [two[0], two[1], Form::zero(), Form::zero()];
    let large = [Form::zero(), Form::zero(), two[2], two[3]];
    let (whole, lone) = (fft_batch_shape(&six, &two), fft_batch_shape(&six, &small));
    assert_eq!(whole.digits, fft_batch_shape(&six, &large).digits);
    assert!(4 * lone.digits < whole.digits, "{lone:?} {whole:?}");
}

// A merge of binary splitting as the batch takes it (`series.rs`: `bbp_forms`, `hyper_forms`,
// `hyper_last_forms`, `engel_forms`): P's two products fused in one output, one of them shifted
// far past the other, beside Q and R. Every engine and both dispatchers against the schoolbook
// oracle, on structured parts: each sign of P's terms, shifts on each side of a digit, of a limb
// and far past the products, a part that is zero, all ones or a power of two, and a P whose
// terms cancel to nothing or to a part's own length.
#[test]
fn test_batch_merge_forms_match_the_oracle() {
    use crate::utils::series::{bbp_forms, engel_forms, hyper_forms, hyper_last_forms};
    let mut rng = StdRng::seed_from_u64(0xba90);
    let ones = |n: usize| vec![u64::MAX; n];
    let pow2 = |n: usize| {
        let mut x = vec![0; n];
        x[n - 1] = 1 << 63;
        x
    };
    let zero: Vec<u64> = vec![];
    // [lp, lq, lr, rp, rq, rr]: P the longest of a node's parts, as a merge has them.
    let nodes: Vec<[Vec<u64>; 6]> = vec![
        [structured_vec(40, &mut rng), structured_vec(23, &mut rng), structured_vec(31, &mut rng),
         structured_vec(37, &mut rng), structured_vec(19, &mut rng), structured_vec(28, &mut rng)],
        [ones(33), ones(20), ones(26), ones(30), ones(20), ones(24)],
        [pow2(30), pow2(18), pow2(22), pow2(29), pow2(17), pow2(21)],
        [zero.clone(), rand_nonzero_vec(12, 1), rand_nonzero_vec(9, 2), rand_nonzero_vec(25, 3), rand_nonzero_vec(11, 4), zero.clone()],
        [rand_nonzero_vec(26, 5), rand_nonzero_vec(13, 6), zero.clone(), zero.clone(), rand_nonzero_vec(14, 7), rand_nonzero_vec(8, 8)],
        [rand_nonzero_vec(150, 9), ones(90), structured_vec(120, &mut rng), rand_nonzero_vec(140, 10), pow2(85), ones(110)],
    ];
    for (i, n) in nodes.iter().enumerate() {
        let [lp, lq, lr, rp, rq, rr] = n.each_ref().map(|x| &x[..]);
        for sh in [0u64, 1, 15, 16, 17, 63, 64, 65, 1000, 64 * 300 + 7] {
            for signs in [(false, false), (false, true), (true, false), (true, true)] {
                let what = format!("node {i}, shift {sh}, signs {signs:?}");
                check([lp, lq, rp, rq], &bbp_forms(sh, signs), 0, &format!("bbp {what}"));
                // The far shift on the big node is the NTT static engine's whole N: the dynamic
                // routes cover it on the others.
                if sh < 1000 || i < 5 {
                    check([lp, lq, lr, rp, rq, rr], &hyper_forms(sh, signs), 0, &format!("hyper {what}"));
                    check([lp, lq, lr, rp, rq], &hyper_last_forms(sh, signs), 1, &format!("hyper last {what}"));
                }
            }
            check([lp, lq, rq], &engel_forms(sh), 2, &format!("engel node {i}, shift {sh}"));
        }
    }
    // P's terms cancel: lq = lp 2^sh and rp = rq give lp rq 2^sh - lq rp = 0, and one more in lq
    // leaves -rp, a part's length from two terms of three times it.
    for sh in [0u64, 13, 64, 200] {
        let (lp, rq) = (rand_nonzero_vec(60, 0x51 + sh), rand_nonzero_vec(45, 0x52 + sh));
        let mut lq = shl(&lp, sh);
        let forms = bbp_forms(sh, (false, true));
        let got = run(batch_mul_dyn::<4, 2>, [&lp, &lq, &rq, &rq], &forms, 0);
        assert!(got[0].1.iter().all(|&l| l == 0), "shift {sh}: P cancels to zero");
        check([&lp[..], &lq, &rq, &rq], &forms, 0, &format!("cancelled, shift {sh}"));
        inc_buf(&mut lq);
        let got = run(batch_mul_dyn::<4, 2>, [&lp, &lq, &rq, &rq], &forms, 0);
        assert_eq!((got[0].0, trimmed(&got[0].1)), (true, trimmed(&rq)), "shift {sh}: P = -rp");
        check([&lp[..], &lq, &rq, &rq], &forms, 0, &format!("nearly cancelled, shift {sh}"));
    }
}

// The dispatcher's third way, a component's products apart on the FFT (`BatchPick::Apart`): each
// distinct product on its own inverse transform from the spectra they share, then term by term's
// sums. The equations price it under the fused batch and term by term where a far-shifted term
// makes the fused transform the longer one, on one thread and past the pool gate, and never for
// a sum whose terms lie together; it can't run for a component with no sum or under a window.
// Where a fused sum is past the FFT's bound and each product is within it, it is the FFT's only
// way. The transforms cost almost nothing here and term by term's passes nothing, so the prices
// follow the transforms' sizes and counts alone. A network that takes it is handed its shape,
// and the outputs are the oracle's.
#[test]
fn test_batch_pick_takes_products_apart_where_they_are_shorter() {
    let cheap = |par: (usize, usize)| {
        let mut kn = BatchKnobs { par, ..knobs(1e-9) };
        kn.eq.terms = [0.0; 4];
        kn
    };
    let lens = [300usize, 60, 300, 60];
    let x: [Vec<u64>; 4] = std::array::from_fn(|i| rand_nonzero_vec(lens[i], 0xba91 + i as u64));
    let inputs = [&x[0][..], &x[1], &x[2], &x[3]];
    let merge = |sh: u64| {
        [
            Form::<4>::zero().with::<0, 3>(c(sh, false)).with::<1, 2>(c(0, true)),
            Form::zero().with::<1, 3>(Coef::ONE),
        ]
    };
    let whole = [usize::MAX; 2];
    for par in [(usize::MAX, usize::MAX), (0, 0)] {
        let kn = cheap(par);
        // A term 300 limbs past the other: the fused transform holds 660 limbs, a product 360.
        let far = merge(64 * 300 + 5);
        assert_eq!(eq_way(&inputs, &far, &whole, &kn), 2, "gates {par:?}");
        let pick = pick_full(&inputs, &far, &apart_net(kn));
        let BatchPick::Apart(shape) = pick else {
            panic!("gates {par:?}: {pick:?}");
        };
        assert!(shape.sound && shape.pre == [0; 4] && shape.down == [0; 2], "{shape:?}");
        assert_eq!(shape.digits, 4 * 360 - 1);
        assert!(3 * shape.digits < 2 * fft_batch_shape(&inputs, &far).digits);
        let (got, routes) = run_dispatch(inputs, &far, 0, None, &apart_net(kn));
        assert_outputs(&got, &inputs, &far, &format!("apart, gates {par:?}"));
        assert_eq!(routes, [BatchRoute::Apart; 2], "gates {par:?}");
        // The terms together: one inverse fewer on transforms no longer.
        let near = merge(0);
        assert_eq!(eq_way(&inputs, &near, &whole, &kn), 1, "gates {par:?}");
        // No sum to split: it can't run, and the network is left the fused batch.
        let plain = [
            Form::<4>::zero().with::<0, 3>(c(64 * 300 + 5, false)),
            Form::zero().with::<1, 3>(Coef::ONE),
        ];
        assert!(!batch_facts_at(&inputs, &plain, &whole, &kn)[0].can[2]);
        assert_eq!(pick_full(&inputs, &plain, &apart_net(kn)), BatchPick::Fft(fft_batch_shape(&inputs, &plain)));
        // A window is the cut batch's, which has the fused way and term by term.
        let full = batch_out_lens(&inputs, &far);
        let windowed = batch_pick_at(&inputs, &far, &[full[0] - 200, full[1]], &apart_net(kn));
        assert!(!matches!(windowed, BatchPick::Apart(_)), "{windowed:?}");
    }
    // Three equal terms in one output pass the FFT's bound from 21844 limbs, each alone far
    // within it: apart where the fused sum has only the NTT. Nothing is multiplied.
    let l = 21844usize;
    let big: [Vec<u64>; 3] = std::array::from_fn(|i| rand_nonzero_vec(l, 0xba95 + i as u64));
    let three = [&big[0][..], &big[1], &big[2]];
    let sum = [Form::<3>::zero()
        .with::<0, 0>(Coef::ONE)
        .with::<1, 1>(Coef::ONE)
        .with::<2, 2>(Coef::ONE)];
    assert!(!fft_batch_sound(&three, &sum) && ntt_batch_sound(&three, &sum));
    let mut kn = cheap((usize::MAX, usize::MAX));
    kn.eq.ntt_batch = [f64::MAX; 12];
    assert_eq!(eq_way(&three, &sum, &[usize::MAX], &kn), 2);
    assert!(matches!(pick_full(&three, &sum, &apart_net(kn)), BatchPick::Apart(shape) if shape.sound));
    // With the transforms past any price it is term by term, as ever.
    assert_eq!(eq_way(&three, &sum, &[usize::MAX], &knobs(f64::MAX)), 0);
    assert_eq!(pick_full(&three, &sum, &knobs(f64::MAX)), BatchPick::Terms);
}

// `batch_forms_ns`, a batch's price from its inputs' lengths: products that share nothing at
// their own entries' prices, and a component at its pick's, which is a transform's with them
// free and term by term's with them past any price. `batch_floored` is the floors' predicate at
// the build's own.
#[test]
fn test_batch_forms_ns_is_the_picks_price() {
    let (free, dear) = (knobs(0.0), knobs(f64::MAX));
    let lens = [300usize, 120, 310, 140];
    let apart = [Form::<4>::zero().with::<0, 1>(Coef::ONE), Form::zero().with::<2, 2>(c(70, true))];
    let own = free.mul_ns(300, 120) + free.sqr_ns(310);
    assert_eq!(batch_forms_ns(&lens, &apart, &[usize::MAX; 2], &free), own);
    assert_eq!(batch_forms_ns(&lens, &apart, &[usize::MAX; 2], &dear), own);
    // A merge's P and Q: one component, at the transforms' price or at term by term's.
    let merge = [
        Form::<4>::zero().with::<0, 3>(c(640, false)).with::<1, 2>(Coef::ONE),
        Form::zero().with::<1, 3>(Coef::ONE),
    ];
    let (shared, terms) = (batch_forms_ns(&lens, &merge, &[usize::MAX; 2], &free), batch_forms_ns(&lens, &merge, &[usize::MAX; 2], &dear));
    assert!(terms.is_finite() && terms > 0.0 && shared < terms, "{shared} {terms}");
    // Under a floor it is term by term's price, which the floor spares the dispatcher alone.
    let floored = BatchKnobs { sparse_to: 310, ..free };
    assert_eq!(batch_forms_ns(&lens, &merge, &[usize::MAX; 2], &floored), terms);
    // An input that is zero takes its terms with it.
    assert_eq!(batch_forms_ns(&[300, 0, 310, 140], &merge, &[usize::MAX; 2], &dear), dear.mul_ns(300, 140));
    // A window is the cut batch's price: under the batch's in full, as its products are high
    // products of what the window needs; and one product as a window is its high product's,
    // under the product's own.
    let full = batch_out_lens(&[&vec![0; 300][..], &vec![0; 120], &vec![0; 310], &vec![0; 140]], &merge);
    let top = [full[0] / 4, full[1]];
    let windowed = batch_forms_ns(&lens, &merge, &top, &dear);
    assert!(windowed.is_finite() && windowed > 0.0 && windowed < terms, "{windowed} {terms}");
    let one = [Form::<4>::zero().with::<0, 2>(Coef::ONE), Form::zero()];
    let (high, whole) = (batch_forms_ns(&lens, &one, &[100, usize::MAX], &dear), dear.mul_ns(300, 310));
    assert_eq!(batch_forms_ns(&lens, &one, &[usize::MAX; 2], &dear), whole);
    assert!(high > 0.0 && high < whole, "{high} {whole}");
    let live = (crate::tuning::k::batch::terms_to(), crate::tuning::k::batch::sparse_to());
    for (longest, terms, transforms) in [(1, 2, 5), (live.0, 5, 5), (live.0 + 1, 5, 5), (live.1, 3, 6), (live.1 + 1, 3, 6), (1, 7, 6)] {
        assert_eq!(batch_floored(longest, terms, transforms), batch_terms_at(longest, terms, transforms, live));
    }
}

// The floor (`batch.terms_to`): a component whose longest input is within it, and that has no
// more terms than transforms, goes term by term with no shape worked out and no price read. The
// predicate; the pick at floors on either side of a batch's own length, transforms being free;
// the input that counts, which is the longest one a term reads; a batch too dense for any floor;
// and the outputs, which no floor changes. The second floor (`batch.sparse_to`) is the same for
// a batch with at most half as many terms as transforms, and no other.
#[test]
fn test_batch_floor_is_its_predicate() {
    assert!(batch_terms_at(64, 5, 5, (64, 0)) && !batch_terms_at(65, 5, 5, (64, 0)));
    assert!(!batch_terms_at(64, 6, 5, (64, 0)) && !batch_terms_at(1, 1, 2, (0, 0)));
    assert!(batch_terms_at(300, 2, 5, (64, 300)) && !batch_terms_at(301, 2, 5, (64, 300)));
    assert!(batch_terms_at(300, 3, 6, (64, 300)) && !batch_terms_at(300, 3, 5, (64, 300)));
    // Either floor is enough for a batch that sparse.
    assert!(batch_terms_at(64, 2, 5, (64, 0)) && !batch_terms_at(65, 2, 5, (64, 0)));
    let l = 100usize;
    let x: [Vec<u64>; 4] = std::array::from_fn(|i| rand_nonzero_vec(l, 0xba7f + i as u64));
    let inputs = [&x[0][..], &x[1], &x[2], &x[3]];
    let at = |terms_to: usize| BatchKnobs { terms_to, ..knobs(0.0) };
    let fft = BatchPick::Fft(fft_batch_shape(&inputs, &complex()));
    for (terms_to, pick) in [(l, BatchPick::Terms), (l - 1, fft), (usize::MAX, BatchPick::Terms), (0, fft)] {
        assert_eq!(pick_full(&inputs, &complex(), &at(terms_to)), pick, "floor {terms_to}");
    }
    // A long input no term reads is not the batch's size: a^2, a b, b^2 beside an idle input.
    let long = rand_nonzero_vec(5 * l, 0xba7e);
    let idle = [&x[0][..], &x[1], &long, &x[3]];
    let triple = [
        Form::<4>::zero().with::<0, 0>(Coef::ONE),
        Form::zero().with::<0, 1>(Coef::ONE),
        Form::zero().with::<1, 1>(Coef::ONE),
    ];
    assert_eq!(pick_full(&idle, &triple, &at(l)), BatchPick::Terms);
    assert_eq!(
        pick_full(&idle, &triple, &at(l - 1)),
        BatchPick::Fft(fft_batch_shape(&idle, &triple))
    );
    // Ten terms on six transforms share them among more products than the floor is swept for:
    // priced under any floor.
    let dense = BatchPick::Fft(fft_batch_shape(&inputs, &wide()));
    assert_eq!(pick_full(&inputs, &wide(), &at(usize::MAX)), dense);
    // The second floor: a b and a c are two terms on five transforms, and go by it; the complex
    // product's four on six don't.
    let sparse = |sparse_to: usize| BatchKnobs { sparse_to, ..knobs(0.0) };
    let pair = [Form::<4>::zero().with::<0, 1>(Coef::ONE), Form::zero().with::<0, 2>(Coef::ONE)];
    let shared = BatchPick::Fft(fft_batch_shape(&inputs, &pair));
    for (sparse_to, pick) in [(l, BatchPick::Terms), (l - 1, shared), (usize::MAX, BatchPick::Terms), (0, shared)] {
        assert_eq!(pick_full(&inputs, &pair, &sparse(sparse_to)), pick, "sparse floor {sparse_to}");
    }
    assert_eq!(pick_full(&inputs, &complex(), &sparse(usize::MAX)), fft);
    // The outputs are the oracle's under the floor and past it, and the routes say which.
    for (terms_to, route) in [(usize::MAX, BatchRoute::Terms), (0, BatchRoute::Fft)] {
        let (got, routes) = run_dispatch(inputs, &complex(), 0, None, &at(terms_to));
        assert_outputs(&got, &inputs, &complex(), &format!("floor {terms_to}"));
        assert_eq!(routes, [route; 2], "floor {terms_to}");
    }
}

// The dynamic dispatcher's pick and its prices: a network that takes the shared transform is
// handed the FFT's shape wherever that is sound and the NTT's wherever only that is, one that
// takes term by term goes term by term, and the shape is the one its engine would compute. The
// equations price what each way runs (`batch_forms_ns` and the tuner read them): products once,
// passes, the FFT's two equations by the way the engine will run it, the NTT's counts. Nothing is
// multiplied here, so the sizes are the ones the choice is about.
#[test]
fn test_batch_pick_and_its_prices() {
    let (free, dear) = (knobs(0.0), knobs(f64::MAX));
    // Three equal terms in one output pass the FFT's bound from 21844 limbs.
    let sum = [Form::<3>::zero()
        .with::<0, 0>(Coef::ONE)
        .with::<1, 1>(Coef::ONE)
        .with::<2, 2>(Coef::NEG_ONE)];
    for (l, fft) in [(64usize, true), (21000, true), (22000, false)] {
        let x = vec![u64::MAX; l];
        let inputs = [&x[..], &x, &x];
        assert_eq!(fft_batch_sound(&inputs, &sum), fft, "l={l}");
        assert!(ntt_batch_sound(&inputs, &sum));
        let want = match fft {
            true => BatchPick::Fft(fft_batch_shape(&inputs, &sum)),
            false => BatchPick::Ntt(ntt_batch_shape(&inputs, &sum)),
        };
        assert_eq!(pick_full(&inputs, &sum, &free), want, "l={l}");
        assert_eq!(
            pick_full(&inputs, &sum, &dear),
            BatchPick::Terms,
            "l={l}"
        );
    }
    // What the equations price: a product once however many outputs have it, made in the first
    // output that can take it and a pass for each other use, and a square as a square.
    let kn = BatchKnobs::read();
    let lens = [100usize, 80, 0];
    let once = [Form::<3>::zero().with::<0, 1>(Coef::ONE)];
    let twice = [once[0], Form::zero().with::<0, 1>(c(7, true))];
    let again = [once[0], Form::zero().with::<0, 1>(Coef::NEG_ONE)];
    let (product, limbs) = (kn.mul_ns(100, 80), 180.0);
    let close = |got: f64, want: f64| (got - want).abs() <= 1e-9 * want.abs();
    // (And a constant a product and a call.)
    let [whole, bits, each, call] = kn.eq.terms;
    assert!(close(kn.terms_ns(&once, &lens), product + each + call));
    assert!(close(kn.terms_ns(&twice, &lens), product + limbs * bits + each + call));
    assert!(close(kn.terms_ns(&again, &lens), product + limbs * whole + each + call));
    assert_eq!(kn.mul_ns(80, 100), product);
    let square = [Form::<3>::zero().with::<1, 1>(Coef::ONE)];
    assert!(close(kn.terms_ns(&square, &lens), kn.sqr_ns(80) + each + call));
    let none = [Form::<3>::zero().with::<0, 2>(Coef::ONE)];
    assert_eq!(kn.terms_ns(&none, &lens), 0.0, "no live product, no call");
    // The static side's one cutoff.
    assert!(batch_static_ntt_at(64, 64) && !batch_static_ntt_at(63, 64));

    // The FFT batch's pool gate counts the points it would hand over: every transform but the
    // first of its stage. A complex product has four inputs and two outputs, so four.
    assert_eq!((batch_handed(4, 2), batch_handed(2, 1), batch_handed(1, 1)), (4, 1, 0));
    assert!(fft_batch_par_at(4 * 512, 2047) && !fft_batch_par_at(4 * 512, 2048));
    let x = vec![u64::MAX; 100];
    let inputs = [&x[..], &x, &x, &x];
    let shape = fft_batch_shape(&inputs, &complex());
    let (m, counts) = batch_fft_counts(&shape, &complex(), &[100; 4]);
    let want = BatchCounts { used: 4, outs: 2, terms: 4, shifted: 0 };
    assert_eq!((m, counts), (find_fft_size(shape.digits as usize) / 2, want));
    // Its two equations' counts. On one thread: every transform's n log2 n, under the price of
    // its size's odd part, and the four inputs' points and the two outputs'. Side by side: a
    // stage's first, and the points of the three inputs handed over.
    let (work, pts) = (fft_transform_work(m), m as f64);
    let odd_parts = [1usize, 3, 5, 7, 9];
    let at = odd_parts.iter().position(|&o| o == m >> m.trailing_zeros()).unwrap();
    let mut alone = [0.0; 10];
    (alone[at], alone[5], alone[6]) = (6.0 * pts * pts.log2(), 4.0 * pts, 2.0 * pts);
    (alone[8], alone[9]) = (4.0, 1.0);
    assert_eq!(batch_fft_parts(m, &counts), alone);
    for (at, o) in odd_parts.into_iter().enumerate() {
        let parts = batch_fft_parts(64 * o, &counts);
        assert!((0..5).all(|j| (parts[j] != 0.0) == (j == at)), "odd part {o}");
    }
    let pooled = [2.0 * work, 3.0 * pts, 4.0 * pts, 4.0, 1.0];
    assert_eq!(batch_fft_pool_parts(m, &counts), pooled);
    // Past the gate a batch is priced at the lesser of its one-thread price and the wait, and
    // its side-by-side price.
    let mut kn = knobs(1.0);
    let (one, side): (f64, f64) = (alone.iter().sum(), pooled.iter().sum());
    assert!(side < one);
    kn.eq.fft_pool_wait = 5.0;
    assert_eq!(batch_fft_pool_ns(&kn.eq, m, &counts), side);
    kn.eq.fft_pool = [8.0; 5];
    assert_eq!(batch_fft_pool_ns(&kn.eq, m, &counts), one + 5.0);
    // The price is the way the engine will run the batch. With the side-by-side equation and the
    // wait past any price, the transform is priced under term by term while the gate keeps it on
    // one thread, and not once the gate hands it over; with the wait free it is under there too,
    // at its one-thread price.
    let mut kn = knobs(0.0);
    (kn.eq.fft_pool, kn.eq.fft_pool_wait) = ([f64::MAX; 5], f64::MAX);
    let whole = [usize::MAX; 2];
    for (fft_par, way) in [(4 * m, 1), (4 * m - 1, 0)] {
        kn.par.0 = fft_par;
        assert_eq!(eq_way(&inputs, &complex(), &whole, &kn), way, "gate {fft_par}");
    }
    kn.eq.fft_pool_wait = 0.0;
    assert_eq!(eq_way(&inputs, &complex(), &whole, &kn), 1);
    assert_eq!(pick_full(&inputs, &complex(), &kn), BatchPick::Fft(shape));
    // The NTT batch's counts: under `mul.ntt_par` the call waits for all six transforms in turn;
    // past it for one a stage, with four beside them.
    let stages = ntt_stages(1000);
    let in_turn = batch_ntt_parts(1000, &counts, 1000);
    let beside = batch_ntt_parts(1000, &counts, 999);
    for r in 0..4 {
        assert_eq!((in_turn[r], in_turn[4 + r]), (6.0 * stages[r], 0.0));
        assert_eq!((beside[r], beside[4 + r]), (2.0 * stages[r], 4.0 * stages[r]));
    }
    assert_eq!(in_turn[8..], beside[8..]);
    assert_eq!(in_turn[10..], [2000.0, 1.0]);
}

// The engines on the pool from inside the pool. Batches with every transform a task are started
// together from pool tasks, beside FFT products, at a size where a transform lasts long enough to
// be stolen: a thread then waits on its batch's tasks and picks up another batch or another FFT.
// The FFT batch must hold no borrow of the FFT's per-thread cache while it waits (a second borrow
// panics), and each task's scratch is its own. What each call must give is worked out first, one
// call at a time, and held to the oracle.
#[test]
fn test_batch_engines_on_the_pool_are_reentrant() {
    use rayon::prelude::*;
    let forms = complex();
    fn fft(i: [&[u64]; 4], f: &[Form<4>; 2], o: [&mut [u64]; 2], fft_par: usize) -> [bool; 2] {
        fft_batch_mul_at(i, f, o, BatchSplit::Solved, true, true, fft_par).map(|(neg, _)| neg)
    }
    fn ntt(i: [&[u64]; 4], f: &[Form<4>; 2], o: [&mut [u64]; 2], ntt_par: usize) -> [bool; 2] {
        ntt_batch_mul_dyn_at(i, f, o, BatchSplit::Solved, ntt_par).map(|(neg, _)| neg)
    }
    let product = |ins: &[Vec<u64>; 4]| {
        let mut out = vec![0u64; ins[0].len() + ins[1].len()];
        fft_entry(&ins[0], &ins[1], &mut out);
        out
    };
    let cases: Vec<_> = (0..24u64)
        .map(|s| {
            let ins: [Vec<u64>; 4] =
                std::array::from_fn(|i| rand_nonzero_vec(600 + 31 * i + s as usize, 31 * s + i as u64));
            let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
            let want = run(|i, f, o| fft(i, f, o, usize::MAX), inputs, &forms, 0);
            assert_outputs(&want, &inputs, &forms, "one at a time");
            let single = product(&ins);
            assert_eq!(trimmed(&single), trimmed(&mul_ref(&ins[0], &ins[1])));
            (ins, want, single)
        })
        .collect();
    // A round catches a borrow held across the pool about one time in two.
    for _ in 0..10 {
        cases.par_iter().for_each(|(ins, want, single)| {
            let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
            assert_eq!(&run(|i, f, o| fft(i, f, o, 0), inputs, &forms, 0), want, "the FFT batch");
            assert_eq!(&product(ins), single, "an FFT product beside the batches");
            assert_eq!(&run(|i, f, o| ntt(i, f, o, 0), inputs, &forms, 0), want, "the NTT batch");
        });
    }
}

// The batch section's check under the live knobs (the random-knob test): every pick is exact, so
// both dispatchers must meet the oracle whatever the equations and the cutoff hold.
#[cfg(feature = "tune")]
pub(super) fn random_knob_check(rng: &mut StdRng) {
    for l in [3usize, 20, 70, 260] {
        let a = structured_vec(l, rng);
        let b = rand_nonzero_vec(l + l / 2, l as u64);
        let two = [&a[..], &b];
        check_dispatch(two, &triple(), 0, &format!("knobs triple {l}"));
        let sum = [Form::zero()
            .with::<0, 0>(c(3, false))
            .with::<0, 1>(c(64 + 3, true))
            .with::<1, 1>(c(9, false))];
        check_dispatch(two, &sum, 1, &format!("knobs sum {l}"));
        // Two terms on five transforms: `batch.sparse_to`'s kind.
        let pair = [Form::<3>::zero().with::<0, 1>(Coef::ONE), Form::zero().with::<0, 2>(c(64, true))];
        check_dispatch([&a[..], &b, &a], &pair, 0, &format!("knobs pair {l}"));
    }
}

// WINDOWS: an output shorter than its batch_out_lens is its top limbs, a high product.

// batch_mul_dyn_at on poisoned outputs of the given lengths: the outputs, and each one's route.
fn run_lens<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    lens: [usize; O],
    forced: Option<BatchSplit<I>>,
    kn: &BatchKnobs,
) -> ([(bool, Vec<u64>); O], [BatchRoute; O]) {
    run_on(lens, |outs| routed(batch_mul_dyn_at(inputs, forms, outs, forced, kn)))
}

// An output against the oracle's (negative, magnitude). In full (`full` limbs or more) it is the
// value, zero above it. As a window it is the top limbs of the output's `full`, the floor of the
// magnitude, within a unit; a window whose sign isn't the oracle's is zero, as the oracle's then
// is, the value being within a unit of zero.
fn assert_window(got: &(bool, Vec<u64>), oracle: &(bool, Vec<u64>), full: usize, what: &str) {
    let (neg, got) = (got.0, &got.1);
    let mut want = oracle.1.clone();
    assert!(want.len() <= full, "{what}: the oracle passes batch_out_lens");
    want.resize(full.max(got.len()), 0);
    let cut = full.saturating_sub(got.len());
    let want = &want[cut..cut + got.len()];
    if cut == 0 {
        assert_eq!((neg, &got[..]), (oracle.0, want), "{what}: in full");
        return;
    }
    let off = match cmp(got, want) {
        Ordering::Less => sub(want, got),
        _ => sub(got, want),
    };
    assert!(
        off.is_empty() || off == [1],
        "{what}: a window of {} limbs of {full} is off by {off:x?}",
        got.len()
    );
    if neg != oracle.0 {
        let zero = trimmed(got).is_empty() && trimmed(want).is_empty();
        assert!(zero, "{what}: a window's sign");
    }
}

// The dynamic dispatcher on outputs of these lengths against the oracle: under the build's knobs,
// with its transforms free (every one on the pool, and none, which must agree to the bit), and
// with them past any price. Returns the routes with transforms free and with them dear.
fn check_windows<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    lens: [usize; O],
    what: &str,
) -> ([BatchRoute; O], [BatchRoute; O]) {
    let full = batch_out_lens(&inputs, forms);
    let oracle: [(bool, Vec<u64>); O] = std::array::from_fn(|k| form_ref(&inputs, &forms[k]));
    let check = |kn: &BatchKnobs, name: &str| {
        let (got, routes) = run_lens(inputs, forms, lens, None, kn);
        for k in 0..O {
            let what = format!("{what} ({name}) output {k}");
            assert_window(&got[k], &oracle[k], full[k], &what);
        }
        (got, routes)
    };
    check(&BatchKnobs::read(), "the build's knobs");
    let (free, routes) = check(&knobs(0.0), "transforms free");
    for par in [(0, 0), (usize::MAX, usize::MAX)] {
        let pooled = check(&BatchKnobs { par, ..knobs(0.0) }, "pool gates");
        assert_eq!(pooled, (free.clone(), routes), "{what}: pool gates {par:?}");
    }
    let (_, dear) = check(&knobs(f64::MAX), "transforms dear");
    (routes, dear)
}

// The operands the windows are tested on: random, sparse and topped as structured_vec makes
// them, all ones, a lone top bit, and the FFT's worst digits.
fn window_operand(kind: usize, l: usize, seed: u64, rng: &mut StdRng) -> Vec<u64> {
    match kind {
        0 => rand_nonzero_vec(l, seed),
        1 => structured_vec(l, rng),
        2 => vec![u64::MAX; l],
        3 => {
            let mut v = vec![0; l];
            v[l - 1] = 1 << 63;
            v
        }
        _ => fft_worst_operand(seed as usize, l, rng),
    }
}

// The lengths a window is tested at for an output of `full` limbs: one limb, a few, half, the
// last three under full (where the guard limbs reach the output's own lowest limb, and nothing is
// cut), full, and past it.
fn window_lens(full: usize) -> Vec<usize> {
    let mut lens = vec![0, 1, 2, 3, full / 2, full.saturating_sub(3), full.saturating_sub(2)];
    lens.extend([full.saturating_sub(1), full, full + 2]);
    lens.sort();
    lens.dedup();
    lens
}

// Windows by the oracle, through every way the dispatcher has: sums and differences of products,
// shifts of whole limbs and with bits, a term far above the others, on each kind of operand, at
// sizes either side of the floor and of schoolbook, with every output a window of each length and
// with one output in full beside a window. Each window is within a unit, and an output in full is
// exact beside one.
#[test]
fn test_batch_windows_match_the_oracle() {
    let mut rng = StdRng::seed_from_u64(0xba90);
    let shifted = [
        Form::<4>::zero()
            .with::<0, 1>(c(7, false))
            .with::<2, 2>(c(71, true)),
        Form::zero()
            .with::<1, 3>(c(128, false))
            .with::<0, 2>(Coef::ONE)
            .with::<3, 3>(c(64, true)),
    ];
    let (mut transforms, mut by_terms) = (0, 0);
    for (round, l) in [1usize, 2, 3, 5, 9, 24, 40, 97, 130].into_iter().enumerate() {
        for kind in 0..5 {
            let ins: [Vec<u64>; 4] = std::array::from_fn(|i| {
                window_operand(kind, l + i * l / 5, (17 * round + 3 * i) as u64, &mut rng)
            });
            let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
            for (name, forms) in [("complex", complex()), ("wide", wide()), ("shifted", shifted)] {
                let full = batch_out_lens(&inputs, &forms);
                let what = format!("{name} l={l} kind {kind}");
                let (first, second) = (window_lens(full[0]), window_lens(full[1]));
                // Both outputs a window of each length, and each in full beside the other's.
                let mut cases: Vec<[usize; 2]> = Vec::new();
                for i in 0..first.len().max(second.len()) {
                    let (a, b) = (first[i.min(first.len() - 1)], second[i.min(second.len() - 1)]);
                    cases.extend([[a, b], [full[0], b], [a, full[1]]]);
                }
                for lens in cases {
                    let (free, dear) = check_windows(inputs, &forms, lens, &format!("{what} {lens:?}"));
                    transforms += free.iter().filter(|r| **r == BatchRoute::Fft).count();
                    by_terms += dear.iter().filter(|r| **r == BatchRoute::Terms).count();
                }
            }
        }
    }
    // Both ways ran: the cut inputs' batch on its transforms, and term by term's high products.
    assert!(transforms > 1000 && by_terms > 1000, "{transforms} {by_terms}");
}

// One product as a window is its high product: hi_mul_dyn's or hi_sqr_dyn's, by the schoolbook
// window, and by the guarded product past the partial cutoffs, which the lengths here are taken
// from. With a shift of whole limbs, and of bits, the window is the shifted product's.
#[test]
fn test_batch_single_windows_are_high_products() {
    let mut rng = StdRng::seed_from_u64(0xba91);
    let cutoffs = (
        crate::tuning::k::mul::dyn_partial_mul(),
        crate::tuning::k::mul::dyn_partial_sqr(),
    );
    for (l, s) in [(1usize, 1usize), (2, 1), (7, 3), (30, 30), (64, 9), (cutoffs.0 + 40, cutoffs.0 + 25)] {
        for kind in 0..5 {
            let (x, y) = (window_operand(kind, l, 5, &mut rng), window_operand(kind, s, 6, &mut rng));
            for sh in [0u64, 64, 5, 197] {
                let forms = [Form::<2>::zero().with::<0, 1>(c(sh, kind % 2 == 1))];
                let inputs = [&x[..], &y];
                let full = batch_out_lens(&inputs, &forms)[0];
                for len in window_lens(full) {
                    let what = format!("{l}x{s} << {sh} kind {kind}");
                    let (free, dear) = check_windows(inputs, &forms, [len], &what);
                    assert_eq!((free, dear), ([BatchRoute::Single], [BatchRoute::Single]), "{what}");
                }
            }
        }
    }
    for n in [1usize, 2, 9, 40, 100, cutoffs.1 + 30] {
        for kind in 0..5 {
            let x = window_operand(kind, n, 7, &mut rng);
            for sh in [0u64, 128, 33] {
                let forms = [Form::<1>::zero().with::<0, 0>(c(sh, false))];
                let full = batch_out_lens(&[&x[..]], &forms)[0];
                for len in window_lens(full) {
                    let what = format!("{n}^2 << {sh} kind {kind}");
                    let (free, _) = check_windows([&x[..]], &forms, [len], &what);
                    assert_eq!(free, [BatchRoute::Single], "{what}");
                }
            }
        }
    }
    // The windows past the cutoffs are guarded products, the others schoolbook windows.
    let window = |l: usize, s: usize, len: usize| l + s - 1 - (l + s - len);
    assert_eq!(
        hi_alg(2 * cutoffs.0 + 64, window(cutoffs.0 + 40, cutoffs.0 + 25, cutoffs.0 + 30), cutoffs.0),
        HiAlg::Guarded
    );
    assert_eq!(hi_alg(59, window(30, 30, 20), cutoffs.0), HiAlg::School);
}

// A window's place is set by its inputs' lengths as they are given, and by nothing in them: the
// same limbs of the output for inputs that fill their top limbs, that barely reach them, and that
// have zero limbs above their value. batch_out_lens reads no limb.
#[test]
fn test_batch_window_is_placed_by_lengths() {
    // 5 x 7 in two limbs is [35, 0]: a window of one limb is the top one, which is zero.
    let (five, seven) = ([5u64], [7u64]);
    let forms = product();
    assert_eq!(batch_out_lens(&[&five[..], &seven], &forms), [2]);
    assert_eq!(batch_tight_lens(&[&five[..], &seven], &forms), [1]);
    let (got, _) = run_lens([&five[..], &seven], &forms, [1], None, &BatchKnobs::read());
    assert_eq!(got, [(false, vec![0])]);
    let (got, _) = run_lens([&five[..], &seven], &forms, [2], None, &BatchKnobs::read());
    assert_eq!(got, [(false, vec![35, 0])]);

    let mut rng = StdRng::seed_from_u64(0xba92);
    for l in [3usize, 20, 120] {
        // The same lengths as given: full to the top, a top limb of 1, and two zero limbs on top.
        let values: [[Vec<u64>; 4]; 3] = std::array::from_fn(|fill| {
            std::array::from_fn(|i| {
                let mut v = window_operand(1, l + i, 9 + i as u64, &mut rng);
                match fill {
                    0 => v[l + i - 1] = u64::MAX,
                    1 => v[l + i - 1] = 1,
                    _ => v[l + i - 2..].fill(0),
                }
                v
            })
        });
        let lens = values.each_ref().map(|ins| {
            batch_out_lens(&[&ins[0][..], &ins[1], &ins[2], &ins[3]], &complex())
        });
        assert!(lens[0] == lens[1] && lens[1] == lens[2], "{lens:?}");
        for ins in &values {
            let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
            for len in window_lens(lens[0][0]) {
                check_windows(inputs, &complex(), [len, len + 1], &format!("l={l} given lengths"));
            }
        }
    }
}

// What a call with windows cuts (BatchWindows). An output in full keeps its inputs whole. An
// input two windows read is cut once, to what the wider needs. A term under its output's floor
// is dropped, and an input only it read is dropped with it. Shifts move by whole limbs, so every
// term keeps its bits.
#[test]
fn test_batch_windows_cut_each_input_once() {
    let lens = [100usize, 100, 100, 100];
    // a c - b d and a d + b c, each of 201 limbs in full.
    let cuts = |cut: [usize; 2]| BatchWindows::new(&lens, &complex(), &cut);
    let whole = cuts([0, 0]);
    assert_eq!((whole.floor, whole.drop, whole.base), ([0; 2], [0; 4], [0; 2]));
    // A window of 51 limbs: computed from limb 148, each input from its limb 48. The cut batch's
    // limb 0 is then the output's limb 96, and its floor that batch's limb 52.
    let both = cuts([150, 150]);
    assert_eq!((both.floor, both.drop), ([52; 2], [48; 4]));
    assert_eq!(both.base, [96; 2]);
    // One output in full keeps every input it reads whole, whatever the other asks.
    let one = cuts([150, 0]);
    assert_eq!((one.floor, one.drop, one.base), ([148, 0], [0; 4], [0; 2]));
    // Two windows on the same inputs: the wider one's cut, and each output's own floor.
    let two = cuts([150, 120]);
    assert_eq!((two.floor, two.drop), ([148 - 36, 118 - 36], [18; 4]));
    assert_eq!(two.base, [36; 2]);

    // 2^6400 a b + c d: under a window of 60 of its 301 limbs, c d (200 limbs) is dropped, and
    // c and d with it; a and b keep what reaches limb 239.
    let far = [Form::<4>::zero()
        .with::<0, 1>(c(6400 + 5, true))
        .with::<2, 3>(c(9, false))];
    let win = BatchWindows::new(&lens, &far, &[241]);
    assert_eq!((win.floor, win.drop), ([239 - 178], [39, 39, 100, 100]));
    let kept: Vec<_> = win.forms[0].terms().collect();
    assert_eq!(kept.len(), 1);
    let (a, b, coef) = kept[0];
    assert_eq!((a, b, coef.neg, coef.sh % 64), (0, 1, true, 5));
    // Its limb 0 is the output's limb 100 + 39 + 39: the shift's limbs and the two cuts.
    assert_eq!((win.base, coef.sh / 64), ([178], 0));
    // By the oracle, with the term dropped and with it kept (a window a limb longer than c d's
    // reach).
    let mut rng = StdRng::seed_from_u64(0xba93);
    let ins: [Vec<u64>; 4] = std::array::from_fn(|i| window_operand(i % 3, 100, i as u64, &mut rng));
    let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
    assert_eq!(batch_out_lens(&inputs, &far), [301]);
    for len in [1, 60, 99, 100, 101, 102, 103, 104, 300] {
        check_windows(inputs, &far, [len], &format!("a far term, {len} limbs"));
    }
}

// A difference that cancels: a c - b d with b = a and d = c + 1 is -a, a hundred limbs under its
// terms. Its windows are zero down to where -a begins, either sign, and -a's own limbs within a
// unit below. With d = c the value is zero at every length.
#[test]
fn test_batch_windows_of_a_cancelled_sum() {
    let mut rng = StdRng::seed_from_u64(0xba94);
    for l in [4usize, 60, 150] {
        let a = window_operand(0, l, 21, &mut rng);
        let low = window_operand(0, l, 22, &mut rng);
        let mut next = low.clone();
        assert!(!inc_buf(&mut next), "c + 1 keeps its length");
        for (d, what) in [(&next, "-a"), (&low, "zero")] {
            let inputs = [&a[..], &a, &low, d];
            let full = batch_out_lens(&inputs, &complex());
            for len in window_lens(full[0]).into_iter().chain([l, l + 1, l + 2, l + 3]) {
                check_windows(inputs, &complex(), [len, full[1]], &format!("{what} l={l}"));
            }
        }
    }
}

// The pick under windows (batch_pick_at): the floor and the transform read the cut inputs. A
// complex product of 300-limb inputs takes the FFT in full and for a window of half, on a
// transform of under half the digits; a window short enough to bring the cut inputs under the
// floor goes term by term unpriced, where the call in full is priced. And the route is the pick.
#[test]
fn test_batch_pick_reads_the_cut_inputs() {
    let x: [Vec<u64>; 4] = std::array::from_fn(|i| rand_nonzero_vec(300, 0xba95 + i as u64));
    let inputs = [&x[0][..], &x[1], &x[2], &x[3]];
    let full = batch_out_lens(&inputs, &complex());
    assert_eq!(full, [601; 2]);
    let free = knobs(0.0);
    let digits = |lens: [usize; 2]| match batch_pick_at(&inputs, &complex(), &lens, &free) {
        BatchPick::Fft(shape) => shape.digits,
        pick => panic!("{lens:?}: {pick:?}"),
    };
    let (whole, half) = (digits(full), digits([300; 2]));
    // Half the output reaches down to limb 301, and its guard to 299: under what an input's
    // lowest limb gives with the other's 300, so nothing is cut.
    assert_eq!((whole, half), (8 * 300 - 1, 8 * 300 - 1), "nothing is cut for half");
    // A window of 120 limbs is computed from limb 479: the products' top 121 limbs, which the
    // top 121 of each input reach.
    let fifth = digits([120; 2]);
    assert_eq!(fifth, 8 * 121 - 1);
    // One output in full keeps the whole transform.
    assert_eq!(digits([120, 601]), whole);

    // A floor of 150 limbs: the call in full is past it, a window of 120 limbs under it.
    let floored = BatchKnobs { terms_to: 150, ..free };
    assert!(matches!(batch_pick_at(&inputs, &complex(), &full, &floored), BatchPick::Fft(_)));
    assert_eq!(batch_pick_at(&inputs, &complex(), &[120; 2], &floored), BatchPick::Terms);
    assert!(matches!(batch_pick_at(&inputs, &complex(), &[160; 2], &floored), BatchPick::Fft(_)));
    for (lens, want) in [([120; 2], BatchRoute::Terms), ([160; 2], BatchRoute::Fft)] {
        let (_, routes) = run_lens(inputs, &complex(), lens, None, &floored);
        assert_eq!(routes, [want; 2], "{lens:?}");
    }
    // Transforms past any price: term by term, through its high products.
    assert_eq!(batch_pick_at(&inputs, &complex(), &[120; 2], &knobs(f64::MAX)), BatchPick::Terms);

    // Term by term is priced at what it will run, on the cut inputs: each of the four products
    // of their 121 limbs read from its limb 121 up (the output's 479), at its high product's
    // price, and a pass over those 121 limbs for the second product of each output; the first is
    // made in the output. With the transform priced a part in a thousand over that it loses, and
    // under it it wins; at the products' prices in full it would win both.
    let one = BatchKnobs { par: (usize::MAX, usize::MAX), ..free };
    let [whole, _, each, call] = one.eq.terms;
    let by_terms = 4.0 * (one.hi_mul_ns(121, 121, 121) + each) + whole * (2 * 121) as f64 + call;
    assert!(by_terms < 0.9 * one.terms_ns(&complex(), &[300; 4]));
    let BatchPick::Fft(shape) = batch_pick_at(&inputs, &complex(), &[120; 2], &one) else {
        panic!("the transform is free");
    };
    let win = BatchWindows::new(&[300; 4], &complex(), &[481; 2]);
    let (m, counts) = batch_fft_counts(&shape, &win.forms, &[121; 4]);
    let work: f64 = batch_fft_parts(m, &counts).iter().sum();
    for (over, way) in [(1.001, 0), (0.999, 1)] {
        let mut kn = one;
        kn.eq.fft = [over * by_terms / work; 10];
        assert_eq!(eq_way(&inputs, &complex(), &[120; 2], &kn), way, "priced {over}");
    }
}

// Windows where only the NTT batch is sound: a b + 2^8 c d beside a b - c d leaves a term eight
// bits to scale whatever the pre-shifts (half a digit either way), past the FFT's bound from 254
// limbs of the cut inputs. At 600 limbs a window of 500 is on the NTT and one of 100 back on the
// FFT.
#[test]
fn test_batch_windows_on_the_ntt() {
    let x: [Vec<u64>; 4] = std::array::from_fn(|i| rand_nonzero_vec(600, 0xba96 + i as u64));
    let inputs = [&x[0][..], &x[1], &x[2], &x[3]];
    let odds = [
        Form::<4>::zero().with::<0, 1>(Coef::ONE).with::<2, 3>(c(8, false)),
        Form::zero().with::<0, 1>(Coef::ONE).with::<2, 3>(c(0, true)),
    ];
    assert!(!fft_batch_shape(&inputs, &odds).sound && ntt_batch_shape(&inputs, &odds).sound);
    let full = batch_out_lens(&inputs, &odds);
    for (lens, want) in [
        (full, BatchRoute::Ntt),
        ([500, 500], BatchRoute::Ntt),
        ([500, full[1]], BatchRoute::Ntt),
        ([100, 100], BatchRoute::Fft),
    ] {
        let (free, dear) = check_windows(inputs, &odds, lens, &format!("odds {lens:?}"));
        assert_eq!((free, dear), ([want; 2], [BatchRoute::Terms; 2]), "{lens:?}");
    }
}

// A window whose FFT output is wrong is redone as an output in full is: the cut inputs' batch
// with its bits left as scale walks past the bound (test_batch_checks_catch_wrong_outputs' form),
// the fold check refuses what is wrong, and the NTT batch redoes it, into the window's scratch.
#[test]
fn test_batch_window_redone_after_a_wrong_fft() {
    let mut rng = StdRng::seed_from_u64(0xba97);
    let mut redone = 0;
    for kind in 0..FFT_WORST_KINDS {
        for r in 8..=12 {
            let ins = [fft_worst_operand(kind, 256, &mut rng), fft_worst_operand(kind, 256, &mut rng)];
            let forms = [Form::zero().with::<0, 0>(Coef::ONE).with::<1, 1>(c(r, true))];
            let inputs = [&ins[0][..], &ins[1]];
            let full = batch_out_lens(&inputs, &forms)[0];
            let oracle = form_ref(&inputs, &forms[0]);
            for len in [full - 3, full - 40] {
                let (got, routes) = run_lens(inputs, &forms, [len], Some(SCALED), &knobs(0.0));
                let what = format!("kind {kind} r={r} {len} limbs");
                assert_window(&got[0], &oracle, full, &what);
                assert!(matches!(routes[0], BatchRoute::Fft | BatchRoute::NttRedo), "{what}: {routes:?}");
                redone += (routes[0] == BatchRoute::NttRedo) as usize;
            }
        }
    }
    // The shapes were picked by their M1 rounding; another FPU path may round them otherwise.
    #[cfg(target_arch = "aarch64")]
    assert!(redone > 0, "no window was redone: pick shapes that fail");
    let _ = redone;
}

// The work counts the windows' prices read. hi_products and hi_sqr_products by counting: a
// product's limb products in the columns from two under `from`, and a square's multiplications
// there (the pairs off the diagonal once, the diagonal's squares). hi_window_products is the
// first at an l x s product's window of l limbs.
#[test]
fn test_batch_window_prices_count_the_kernels() {
    for (la, lb) in [(1usize, 1usize), (2, 5), (7, 7), (9, 4), (30, 12)] {
        for from in 0..la + lb + 2 {
            let low = from.saturating_sub(2);
            let count = (0..la).flat_map(|i| (0..lb).map(move |j| i + j)).filter(|&col| col >= low).count();
            assert_eq!(hi_products(la, lb, from), count as f64, "{la}x{lb} from {from}");
        }
        if lb >= 3 && la >= lb {
            assert_eq!(hi_products(la, lb, lb - 1), hi_window_products(la as f64, lb as f64));
        }
    }
    for n in [1usize, 2, 3, 8, 21] {
        for from in 0..2 * n + 2 {
            let low = from.saturating_sub(2);
            let count = (0..n).flat_map(|i| (i..n).map(move |j| i + j)).filter(|&col| col >= low).count();
            assert_eq!(hi_sqr_products(n, from), count as f64, "{n}^2 from {from}");
        }
    }
    // A product read from limb 0 is the whole product's price. A guarded window whose cores are
    // the operands whole is that product again; one that cuts them is the cut product, and a pass
    // for each guard limb.
    let mut kn = BatchKnobs::read();
    kn.partial = (100, 100);
    assert_eq!(kn.hi_mul_ns(200, 150, 0), kn.mul_ns(200, 150));
    assert_eq!(kn.hi_sqr_ns(200, 0), kn.sqr_ns(200));
    assert_eq!(kn.hi_mul_ns(200, 150, 50), kn.mul_ns(200, 150));
    assert_eq!(kn.hi_sqr_ns(200, 50), kn.sqr_ns(200));
    let pass = kn.eq.terms[1];
    assert_eq!(kn.hi_mul_ns(200, 150, 229), kn.mul_ns(120, 120) + pass * (2 * 120 + 2 * 120) as f64);
    assert_eq!(kn.hi_mul_ns(200, 119, 198), kn.mul_ns(120, 119) + pass * (2 * 119) as f64);
    assert_eq!(kn.hi_sqr_ns(200, 279), kn.sqr_ns(120) + pass * (2 * 2 * 120) as f64);
    // A schoolbook window is its kernel's equation at the window's own count: by columns up to
    // the row cutoffs, by rows past them.
    kn.partial = (1000, 1000);
    (kn.hi.row, kn.hi_sqr_row) = (40.0, 40);
    let line = |[scale, each, shift]: [f64; 3], work: f64, count: usize| scale * work + each * count as f64 + shift;
    assert_eq!(kn.hi_mul_ns(200, 150, 319), line(kn.hi.cols, hi_products(200, 150, 319), 30));
    assert_eq!(kn.hi_mul_ns(200, 150, 229), line(kn.hi.rows, hi_products(200, 150, 229), 120));
    assert_eq!(kn.hi_mul_ns(200, 50, 149), line(kn.hi.rows, hi_products(200, 50, 149), 50));
    assert_eq!(kn.hi_sqr_ns(200, 369), line(kn.eq.hi_sqr[1], hi_sqr_products(200, 369), 30));
    assert_eq!(kn.hi_sqr_ns(200, 279), line(kn.eq.hi_sqr[0], hi_sqr_products(200, 279), 120));
    assert_eq!(kn.hi_sqr_ns(60, 19), line(kn.eq.hi_sqr[0], hi_sqr_products(60, 19), 60));
    // Term by term's equation takes a guarded product in two parts, as the tuner fits them: the
    // cores' product among its products, and the guard limbs' passes among the passes that have
    // bits. A product at a whole-limb shift is made in its output, with no pass; one with bits
    // has a pass over what the output reads (121 limbs here).
    kn.partial = (100, 100);
    for (sh, passes) in [(0, [0.0, 480.0, 1.0, 1.0]), (64, [0.0, 480.0, 1.0, 1.0]), (7, [0.0, 601.0, 1.0, 1.0])] {
        let product = [Form::<2>::zero().with::<0, 1>(c(sh, false))];
        let floor = 229 + sh as usize / 64;
        assert_eq!(kn.terms_parts_of(&product, &[200, 150], &[true], &[floor]), (kn.mul_ns(120, 120), passes));
        let square = [Form::<2>::zero().with::<0, 0>(c(sh, false))];
        assert_eq!(kn.terms_parts_of(&square, &[200, 0], &[true], &[floor + 50]), (kn.sqr_ns(120), passes));
    }
    // An output's first product is made in it and its others are passes over their limbs; a
    // product two outputs have is made in the first and is a pass for the second; and an output
    // that reads a product from higher than it is made from is a pass over what it reads.
    let sum = [Form::<2>::zero().with::<0, 0>(Coef::ONE).with::<0, 1>(Coef::NEG_ONE).with::<1, 1>(c(3, false))];
    let products = kn.sqr_ns(200) + kn.mul_ns(200, 150) + kn.sqr_ns(150);
    assert_eq!(kn.terms_parts_of(&sum, &[200, 150], &[true], &[0]), (products, [350.0, 300.0, 3.0, 1.0]));
    let twice = [Form::<2>::zero().with::<0, 1>(Coef::ONE), Form::zero().with::<0, 1>(c(128, true))];
    assert_eq!(kn.terms_parts_of(&twice, &[200, 150], &[true; 2], &[0; 2]), (kn.mul_ns(200, 150), [350.0, 0.0, 1.0, 1.0]));
    // (The second output reads the product from its limb 298, two under its floor's 300, and
    // the first from its limb 340: made in the second, a pass of 10 limbs for the first.)
    kn.partial = (1000, 1000);
    let both = kn.terms_parts_of(&twice, &[200, 150], &[true; 2], &[340, 300]);
    assert_eq!(both, (kn.hi_mul_ns(200, 150, 298), [10.0, 0.0, 1.0, 1.0]));
}

// Term by term from a floor, alone (batch_mul_terms_from_dyn), which is what the tuner times for
// a window's price: an output's limbs from its floor up, by the oracle, off by under a limb of
// its two lowest, and its limbs under the floor untouched, at floors that leave every product
// whole, read each as a high product and drop one, on each kind of operand and with one output
// from limb 0 beside another's floor.
#[test]
fn test_batch_terms_from_a_floor() {
    let mut rng = StdRng::seed_from_u64(0xba97);
    for (round, l) in [9usize, 40, 130, 700].into_iter().enumerate() {
        for kind in 0..5 {
            let ins: [Vec<u64>; 4] = std::array::from_fn(|i| {
                window_operand(kind, l + i * l / 5, (11 * round + 5 * i) as u64, &mut rng)
            });
            let inputs = [&ins[0][..], &ins[1], &ins[2], &ins[3]];
            for (name, forms) in [("complex", complex()), ("wide", wide())] {
                let full = batch_out_lens(&inputs, &forms);
                let oracle: [(bool, Vec<u64>); 2] = std::array::from_fn(|k| form_ref(&inputs, &forms[k]));
                let floors = [[0, 0], [1, 2], full.map(|n| n / 2), [0, 4 * full[1] / 5], [full[0] - 3, l]];
                for floor in floors {
                    let what = format!("{name} l={l} kind {kind} floors {floor:?}");
                    let mut bufs: [Vec<u64>; 2] = std::array::from_fn(|k| vec![POISON; full[k]]);
                    let [x, y] = &mut bufs;
                    let signs = batch_mul_terms_from_dyn(inputs, &forms, [x, y], &floor);
                    for k in 0..2 {
                        let mut want = oracle[k].1.clone();
                        want.resize(full[k], 0);
                        let (under, got) = bufs[k].split_at(floor[k]);
                        let want = &want[floor[k]..];
                        let what = format!("{what} output {k}");
                        assert!(under.iter().all(|&l| l == POISON), "{what}: written under its floor");
                        if floor[k] == 0 {
                            assert_eq!((signs[k], got), (oracle[k].0, want), "{what}: in full");
                            continue;
                        }
                        let off = match cmp(got, want) {
                            Ordering::Less => sub(want, got),
                            _ => sub(got, want),
                        };
                        assert!(off.len() <= 2, "{what}: off by {off:x?}");
                        // A sign that isn't the oracle's is a value within that of zero.
                        assert!(signs[k] == oracle[k].0 || trimmed(want).len() <= 2, "{what}: its sign");
                    }
                }
            }
        }
    }
}

// Term by term makes a product in the first output that can take it as its own limbs, and adds
// it from there into the others (batch_direct). By the oracle, on poisoned buffers: a first term
// under a minus sign, whose output holds its sum negated until the end, with the sum positive,
// negative and zero; a product two and three outputs have, at shifts of whole limbs and with
// bits; a first term with bits, which no output takes; and a buffer a limb short of a product
// whose top limb is zero, as an engine called alone may be handed, where the product goes by
// scratch. On each kind of operand, alone and through the dispatcher.
#[test]
fn test_batch_terms_make_a_product_in_its_output() {
    let mut rng = StdRng::seed_from_u64(0xba98);
    let z = Form::<4>::zero;
    let sets = [
        (
            "minus first",
            [
                z().with::<0, 1>(Coef::NEG_ONE).with::<2, 3>(Coef::ONE),
                z().with::<0, 1>(Coef::NEG_ONE),
                z().with::<2, 3>(c(64, true)).with::<0, 0>(Coef::ONE),
            ],
        ),
        (
            "shared",
            [
                z().with::<0, 1>(Coef::ONE),
                z().with::<0, 1>(c(128, true)).with::<2, 2>(Coef::ONE),
                z().with::<0, 1>(c(5, false)),
            ],
        ),
        (
            "bits first",
            [
                z().with::<0, 1>(c(7, false)).with::<2, 3>(Coef::NEG_ONE),
                z().with::<0, 1>(c(192, false)),
                z().with::<1, 1>(c(63, true)),
            ],
        ),
        (
            "lifted",
            [
                z().with::<0, 2>(c(192, true)).with::<1, 3>(Coef::ONE),
                z().with::<1, 3>(c(64, false)).with::<0, 2>(Coef::ONE),
                z(),
            ],
        ),
    ];
    let dear = knobs(f64::MAX);
    for (round, l) in [1usize, 2, 7, 40, 130].into_iter().enumerate() {
        for kind in 0..5 {
            let mut ins: [Vec<u64>; 4] = std::array::from_fn(|i| {
                window_operand(kind, l + i * l / 4, (7 * round + i) as u64, &mut rng)
            });
            for low_tops in [false, true] {
                // (Top limbs of 1: every product is a limb under its operands' limbs together.)
                if low_tops {
                    ins.iter_mut().for_each(|x| *x.last_mut().unwrap() = 1);
                }
                // The four apart; c d = a b, where the sets' differences are zero; and the pairs
                // the other way round, which turns their signs.
                for order in [[0, 1, 2, 3], [0, 1, 0, 1], [2, 3, 0, 1]] {
                    let inputs = order.map(|i| &ins[i][..]);
                    for (name, forms) in &sets {
                        let what = format!("{name} l={l} kind {kind} low tops {low_tops} {order:?}");
                        for extra in [0, 2] {
                            let got = run(batch_mul_terms_dyn::<4, 3>, inputs, forms, extra);
                            assert_outputs(&got, &inputs, forms, &format!("{what} +{extra}"));
                        }
                        let tight = batch_tight_lens(&inputs, forms);
                        let (got, _) = run_on(tight, |outs| (batch_mul_terms_dyn(inputs, forms, outs), ()));
                        assert_outputs(&got, &inputs, forms, &format!("{what} tight"));
                        let (got, routes) = run_dispatch(inputs, forms, 0, None, &dear);
                        assert_outputs(&got, &inputs, forms, &format!("{what} dispatched"));
                        assert!(routes.iter().all(|r| matches!(r, BatchRoute::Terms | BatchRoute::Single)), "{what}: {routes:?}");
                    }
                }
            }
        }
    }
}

// `batch_facts_at`, what the batch network's tuner trains on, is the dispatcher's own decision:
// the network's pick from its inputs is `batch_pick_at`'s on one-component batches in full and
// under windows, from under the floors to past the FFT's reach (the NTT's shape), at the live
// knobs and with forced networks; its ways are those that can run, and the equations' pick is
// the least of their prices.
#[test]
fn test_batch_facts_are_the_pick() {
    let pair = [Form::<4>::zero().with::<0, 1>(Coef::ONE), Form::zero().with::<0, 2>(Coef::ONE)];
    let chain = [Form::<4>::zero().with::<0, 3>(Coef::ONE), Form::zero().with::<1, 2>(Coef::ONE).with::<1, 3>(c(64, false))];
    let merge = [Form::<4>::zero().with::<0, 3>(c(640 + 21, false)).with::<1, 2>(Coef::ONE), Form::zero().with::<1, 3>(Coef::ONE)];
    let sum = [Form::<4>::zero().with::<0, 1>(Coef::ONE).with::<2, 3>(c(7, true)), Form::zero()];
    let way = |pick: &BatchPick<4, 2>| match pick {
        BatchPick::Terms => (0, None),
        BatchPick::Fft(_) => (1, Some(false)),
        BatchPick::Ntt(_) => (1, Some(true)),
        BatchPick::Apart(_) => (2, None),
    };
    let floors = BatchKnobs { terms_to: 0, sparse_to: 0, ..BatchKnobs::read() };
    let apart = BatchKnobs { net: forced_net([0.0, 1.0, 2.0]), ..floors };
    let threads = rayon::current_num_threads();
    let (mut seen, mut ways, mut on_ntt) = (0, [0usize; 3], 0);
    for (n, forms) in [complex(), wide(), pair, chain, merge, sum].iter().enumerate() {
        for l in [60usize, 100, 300, 1000, 3000, 12000, 30000] {
            let lens = [l, 2 * l / 3, l, l / 2];
            let x: [Vec<u64>; 4] = std::array::from_fn(|i| rand_nonzero_vec(lens[i], 0xfac7 + (n * 4 + i) as u64));
            let inputs = [&x[0][..], &x[1], &x[2], &x[3]];
            let full = batch_out_lens(&inputs, forms);
            for outs in [[usize::MAX; 2], full.map(|f| (f / 3).max(1))] {
                for kn in [BatchKnobs::read(), floors, apart, knobs(0.0), knobs(f64::MAX)] {
                    let facts = batch_facts_at(&inputs, forms, &outs, &kn);
                    assert_eq!(facts.len(), 1, "form set {n} at {l}");
                    let f = &facts[0];
                    let (pick, ntt) = way(&batch_pick_at(&inputs, forms, &outs, &kn));
                    let at = format!("form set {n} at {l} into {outs:?}: {f:?}");
                    assert!(f.can[pick], "{at}");
                    if f.floored {
                        assert_eq!(pick, 0, "{at}");
                    } else {
                        assert_eq!(f.net_pick(kn.net, threads), pick, "{at}");
                        assert_eq!(f.x.len(), BATCH_NET_INPUTS.len(), "{at}");
                        assert!(!f.ns[f.eq_pick()].is_nan() && (0..3).all(|k| f.can[k] == !f.ns[k].is_nan()), "{at}");
                    }
                    if pick == 1 {
                        assert_eq!(Some(f.ntt), ntt, "{at}");
                        on_ntt += f.ntt as usize;
                    }
                    (seen, ways[pick]) = (seen + 1, ways[pick] + 1);
                }
            }
        }
    }
    // Every way is the pick somewhere: the test reaches each branch.
    assert!(ways.iter().all(|&w| w > 0) && on_ntt > 0, "{ways:?} ({on_ntt} on the NTT) of {seen}");
}
