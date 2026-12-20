//! What a build without `std` has, through the public names alone: the static family (every
//! `*_static` entry, `UBitIntStatic`, `BitIntStatic`), on `core`, one thread and the caller's
//! stack.
//!
//! `cargo test --no-default-features --test no_std` builds the crate `#![no_std]`, with no
//! dependency but the NTT crate built the same way, and runs this against it (the test itself is
//! an ordinary program with `std`). Under the default features the same calls run on the build
//! with `std`. `scripts/no_std.sh` runs both and holds them to each other:
//!
//! - **Exact entries** (products, batches, quotients, roots, powers, the number types) come to
//!   `EXACT`, a digest of every limb they write: the same in both builds, on every target and
//!   under every tuning. Each is also held to an oracle written here (schoolbook, q d + r,
//!   s^2 + r).
//! - **Approximate entries** (windows, middle products, reciprocals, series, exp, ln, theta, the
//!   AGM, the constants past their tables) are held to bounds against oracles written here or to
//!   each other, and their digest is printed: it follows the tuning (which tier ran), so it is
//!   not pinned, and the script requires the two builds to print the same one.
//!
//! A dispatcher's tiers are each asserted seen, by its public predicate, so a tuning that moves
//! every boundary past these sizes fails here instead of testing less.
//!
//! Every body runs on a thread with a large stack: a static entry's whole depth is on its
//! caller's stack, and what a caller must provide is in `docs/scratch.md`.

use big_bits::bit_nums::bitint_static::BitIntStatic;
use big_bits::bit_nums::traits::{DivRem, LogI, PowI, Sqr};
use big_bits::bit_nums::ubitint_static::UBitIntStatic;
use big_bits::tuning::{k, resolved};
use big_bits::utils::consts::consts::{ln2_static, pi_static};
use big_bits::utils::div::{
    div_prepared_static, div_rem_prepared_static, div_rem_static, div_static, division_preflight,
    hi_div_static, rcp_prepared_static, rcp_static, reciprocal_preflight, DivAlg, RcpAlg,
};
use big_bits::utils::mul::{
    batch_mul_static, bnm1_size, fft_batch_mul_static, fft_entry_static, fft_mid_mul_static,
    fft_sqr_entry_static, fft_sqr_mod_bnm1_static, hi_mul_guarded_static, hi_mul_static,
    hi_sqr_guarded_static, hi_sqr_static, karatsuba_entry_static, karatsuba_sqr_entry_static,
    mid_mul_static, mul_static, ntt_batch_mul_static, ntt_entry_static, ntt_mid_mul_static,
    ntt_sqr_entry_static, powi_static_entry, powi_sz, sqr_static, static_dispatch,
    static_mid_dispatch, toom_3_entry_static, toom_3_sqr_entry_static, Coef, Form, MidPick,
    StaticDispatch,
};
use big_bits::utils::series::{
    series_eval_static, series_eval_static_at, Bbp, Engel, Hyper, SeriesAlg,
};
use big_bits::utils::sqrt::{sqrt_approx_static, sqrt_only_static, sqrt_static};
use big_bits::utils::trans::{
    agm_static, exp_static, ln_agm_static_at, ln_static, ln_static_at, theta_static,
    theta_static_at, ATanh, Exp, ExpError, LnError, ThetaMode,
};
use big_bits::utils::CapacityError;
use std::cmp::Ordering;

// What an output holds before the call.
const DIRTY: u64 = 0x5ca7_c4ed_5ca7_c4ed;

// The digest of every limb the exact entries write: the same in every build, on every target
// and under every tuning.
const EXACT: u64 = 0x9ebb_0ae3_346e_dd0f;

// The digest of the constants' tables (ln 2 and pi to 1024 limbs each).
const TABLES: u64 = 0xf7ae_7f74_dedd_ef51;

// A body on a stack a static entry's depth fits at these N.
fn on_stack(f: impl FnOnce() + Send + 'static) {
    std::thread::Builder::new()
        .stack_size(512 << 20)
        .spawn(f)
        .unwrap()
        .join()
        .unwrap()
}

// Dense limbs, every one its own, the top one not zero.
fn limbs(len: usize, seed: u64) -> Vec<u64> {
    let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ len as u64;
    let mut v: Vec<u64> = (0..len)
        .map(|_| {
            state = state
                .wrapping_mul(0x5851_f42d_4c95_7f2d)
                .wrapping_add(0x1405_7b7e_f767_814f);
            state ^ state >> 29
        })
        .collect();
    if let Some(top) = v.last_mut() {
        *top |= 1;
    }
    v
}

// The operands a shape is run on: dense, all ones, a power of two, and limbs with runs of zeros.
fn kinds(len: usize, seed: u64) -> [Vec<u64>; 4] {
    let mut pow2 = vec![0; len];
    pow2[len - 1] = 1 << 63;
    let mut sparse = limbs(len, seed + 77);
    for (i, limb) in sparse.iter_mut().enumerate() {
        if i + 1 != len && (i / 3) % 2 == 1 {
            *limb = 0;
        }
    }
    [limbs(len, seed), vec![u64::MAX; len], pow2, sparse]
}

// FNV-1a over the words' bytes.
fn digest(acc: &mut u64, words: &[u64]) {
    for word in words {
        for byte in word.to_le_bytes() {
            *acc = (*acc ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
}

fn digest_text(acc: &mut u64, text: &str) {
    for byte in text.bytes() {
        *acc = (*acc ^ byte as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
}

// ─── arithmetic of its own, for the oracles ─────────────────────────────────

// a b in a.len() + b.len() limbs.
fn school(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut out = vec![0u64; a.len() + b.len()];
    for (i, &x) in a.iter().enumerate() {
        if x == 0 {
            continue;
        }
        let mut carry = 0u128;
        for (j, &y) in b.iter().enumerate() {
            let t = x as u128 * y as u128 + out[i + j] as u128 + carry;
            out[i + j] = t as u64;
            carry = t >> 64;
        }
        out[i + b.len()] = carry as u64;
    }
    out
}

fn trimmed(a: &[u64]) -> &[u64] {
    let len = a.iter().rposition(|&limb| limb != 0).map_or(0, |i| i + 1);
    &a[..len]
}

fn cmp(a: &[u64], b: &[u64]) -> Ordering {
    let (a, b) = (trimmed(a), trimmed(b));
    a.len()
        .cmp(&b.len())
        .then_with(|| a.iter().rev().cmp(b.iter().rev()))
}

// a + b.
fn add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let len = a.len().max(b.len()) + 1;
    let mut out = vec![0; len];
    let mut carry = 0u128;
    for (i, limb) in out.iter_mut().enumerate() {
        let t = *a.get(i).unwrap_or(&0) as u128 + *b.get(i).unwrap_or(&0) as u128 + carry;
        *limb = t as u64;
        carry = t >> 64;
    }
    out
}

// a - b for a >= b.
fn sub(a: &[u64], b: &[u64]) -> Vec<u64> {
    assert!(
        cmp(a, b) != Ordering::Less,
        "the oracle's difference is negative"
    );
    let mut out = a.to_vec();
    let mut borrow = false;
    for (i, limb) in out.iter_mut().enumerate() {
        let (d, b1) = limb.overflowing_sub(*b.get(i).unwrap_or(&0));
        let (d, b2) = d.overflowing_sub(borrow as u64);
        *limb = d;
        borrow = b1 | b2;
    }
    out
}

// |a - b|.
fn gap(a: &[u64], b: &[u64]) -> Vec<u64> {
    if cmp(a, b) == Ordering::Less {
        sub(b, a)
    } else {
        sub(a, b)
    }
}

// a 2^bits.
fn shl(a: &[u64], bits: u64) -> Vec<u64> {
    let (limbs, bits) = ((bits / 64) as usize, bits % 64);
    let mut out = vec![0; limbs + a.len() + 1];
    for (i, &x) in a.iter().enumerate() {
        out[limbs + i] |= x << bits;
        if bits != 0 {
            out[limbs + i + 1] |= x >> (64 - bits);
        }
    }
    out
}

// floor(a / 2).
fn half(a: &[u64]) -> Vec<u64> {
    let mut out = a.to_vec();
    for i in 0..out.len() {
        out[i] = out[i] >> 1 | a.get(i + 1).map_or(0, |&up| up << 63);
    }
    out
}

// Whether |a - b| <= bound.
fn within(a: &[u64], b: &[u64], bound: u128) -> bool {
    cmp(&gap(a, b), &[bound as u64, (bound >> 64) as u64]) != Ordering::Greater
}

fn padded(a: &[u64], len: usize) -> Vec<u64> {
    assert!(
        trimmed(a).len() <= len,
        "a value past the length it is padded to"
    );
    let mut out = a[..a.len().min(len)].to_vec();
    out.resize(len, 0);
    out
}

// ─── exact entries ──────────────────────────────────────────────────────────

// A product entry into its least limbs (the top one returned) and into a limb more (stored, 0
// returned), against `want`.
fn product(what: &str, call: &dyn Fn(&mut [u64]) -> u64, want: &[u64], words: &mut u64) {
    let least_len = want.len() - 1;
    let mut least = vec![DIRTY; least_len];
    let top = call(&mut least);
    assert!(
        least == want[..least_len] && top == want[least_len],
        "{what}, in its least limbs"
    );
    let mut whole = vec![DIRTY; want.len()];
    assert_eq!(call(&mut whole), 0, "{what}, into a limb more");
    assert!(whole == want, "{what}, into a limb more");
    digest(words, &whole);
}

// A forced engine (an entry under the dispatchers) takes its exact length alone: the product's
// least limbs, the top one returned.
fn engine(what: &str, call: &dyn Fn(&mut [u64]) -> u64, want: &[u64], words: &mut u64) {
    let least_len = want.len() - 1;
    let mut least = vec![DIRTY; least_len];
    let top = call(&mut least);
    assert!(
        least == want[..least_len] && top == want[least_len],
        "{what}"
    );
    digest(words, &least);
    digest(words, &[top]);
}

// mul_static's tier for l >= s, by its NN dispatcher.
fn mul_tier(l: usize, s: usize) -> usize {
    match static_dispatch(l, s) {
        StaticDispatch::Prim => 0,
        StaticDispatch::Prim2 => 1,
        StaticDispatch::School => 2,
        StaticDispatch::Karatsuba => 3,
        StaticDispatch::Toom3 => 4,
        StaticDispatch::FFT => 5,
        StaticDispatch::NTT => 6,
    }
}

fn products<const N: usize>(shapes: &[(usize, usize)], tiers: &mut [bool; 6], words: &mut u64) {
    for &(l, s) in shapes {
        assert!(l >= s && l + s <= N);
        tiers[mul_tier(l, s)] = true;
        let (a, b) = (kinds(l, 3), kinds(s, 5));
        for kind in 0..4 {
            let (a, b) = (&a[kind], &b[(kind + 1) % 4]);
            let want = school(a, b);
            let what = format!("{l} by {s} limbs (kind {kind}) at N = {N}");
            product(
                &format!("mul_static {what}"),
                &|out| mul_static::<N>(a, b, out),
                &want,
                words,
            );
            product(
                &format!("mul_static, swapped, {what}"),
                &|out| mul_static::<N>(b, a, out),
                &want,
                words,
            );
            if s >= 12 {
                engine(
                    &format!("karatsuba_entry_static {what}"),
                    &|out| karatsuba_entry_static::<N>(a, b, out),
                    &want,
                    words,
                );
                engine(
                    &format!("toom_3_entry_static {what}"),
                    &|out| toom_3_entry_static::<N>(a, b, out),
                    &want,
                    words,
                );
                engine(
                    &format!("fft_entry_static {what}"),
                    &|out| fft_entry_static::<N>(a, b, out),
                    &want,
                    words,
                );
                engine(
                    &format!("ntt_entry_static {what}"),
                    &|out| ntt_entry_static::<N>(a, b, out),
                    &want,
                    words,
                );
            }
            if 2 * l > N {
                continue;
            }
            let want = school(a, a);
            product(
                &format!("sqr_static {what}"),
                &|out| sqr_static::<N>(a, out),
                &want,
                words,
            );
            if l >= 12 {
                engine(
                    &format!("karatsuba_sqr_entry_static {what}"),
                    &|out| karatsuba_sqr_entry_static::<N>(a, out),
                    &want,
                    words,
                );
                engine(
                    &format!("toom_3_sqr_entry_static {what}"),
                    &|out| toom_3_sqr_entry_static::<N>(a, out),
                    &want,
                    words,
                );
                engine(
                    &format!("fft_sqr_entry_static {what}"),
                    &|out| fft_sqr_entry_static::<N>(a, out),
                    &want,
                    words,
                );
                engine(
                    &format!("ntt_sqr_entry_static {what}"),
                    &|out| ntt_sqr_entry_static::<N>(a, out),
                    &want,
                    words,
                );
            }
        }
    }
}

// x0 x1, -x2 x3 and 2^7 x0 x2 - x1 x3 as one batch, by the dispatcher and on the NTT engine.
fn batches<const N: usize>(lens: [usize; 4], words: &mut u64) {
    let z = Form::<4>::zero;
    let forms = [
        z().with::<0, 1>(Coef::ONE),
        z().with::<2, 3>(Coef::NEG_ONE),
        z().with::<0, 2>(Coef { sh: 7, neg: false })
            .with::<1, 3>(Coef::NEG_ONE),
    ];
    let all: [[Vec<u64>; 4]; 4] = std::array::from_fn(|i| kinds(lens[i], 30 + i as u64));
    for round in 0..4 {
        let x: [&[u64]; 4] = std::array::from_fn(|i| &all[i][(round + i) % 4][..]);
        let (up, down) = (shl(&school(x[0], x[2]), 7), school(x[1], x[3]));
        let want = [
            (false, padded(&school(x[0], x[1]), N)),
            (true, padded(&school(x[2], x[3]), N)),
            (
                cmp(&up, &down) == Ordering::Less,
                padded(&gap(&up, &down), N),
            ),
        ];
        type Batch<const N: usize> =
            fn([&[u64]; 4], &[Form<4>; 3], [&mut [u64]; 3]) -> Result<[bool; 3], CapacityError>;
        let entries: [(&str, Batch<N>); 3] = [
            ("batch_mul_static", batch_mul_static::<N, 4, 3>),
            ("fft_batch_mul_static", fft_batch_mul_static::<N, 4, 3>),
            ("ntt_batch_mul_static", ntt_batch_mul_static::<N, 4, 3>),
        ];
        for (name, batch) in entries {
            let mut outs = [vec![DIRTY; N], vec![DIRTY; N], vec![DIRTY; N]];
            let [o0, o1, o2] = &mut outs;
            let signs = batch(x, &forms, [o0, o1, o2]).unwrap();
            for (i, (neg, magnitude)) in want.iter().enumerate() {
                assert!(
                    outs[i] == *magnitude && signs[i] == *neg,
                    "{name} at N = {N}, {lens:?}, round {round}, output {i}"
                );
                digest(words, &outs[i]);
            }
        }
    }
}

// Every division entry on an nl / dl division, each algorithm forced too: one quotient and one
// remainder, with q d + r = n and r < d by the schoolbook product here.
fn divisions<const N: usize>(nl: usize, dl: usize, words: &mut u64) {
    let ql = nl - dl;
    let (ns, ds) = (kinds(nl, 40), kinds(dl, 41));
    for kind in 0..4 {
        let (n, d) = (&ns[kind], &ds[(kind + 1) % 4]);
        let what = format!("{nl} / {dl} limbs (kind {kind}) at N = {N}");
        let mut q = vec![DIRTY; ql + 1];
        assert_eq!(div_static::<N>(n, d, &mut q), 0, "div_static {what}");
        let (mut r, mut q2) = (n.clone(), vec![DIRTY; ql + 1]);
        assert_eq!(
            div_rem_static::<N>(&mut r, d, &mut q2),
            0,
            "div_rem_static {what}"
        );
        assert!(q == q2, "div_rem_static's quotient, {what}");
        assert!(
            cmp(&r, d) == Ordering::Less,
            "a remainder at or past its divisor, {what}"
        );
        assert!(
            cmp(&add(&school(&q, d), &r), n) == Ordering::Equal,
            "q d + r is not n, {what}"
        );
        digest(words, &q);
        digest(words, trimmed(&r));

        // Into its exact length, the structural limb comes back.
        let mut body = vec![DIRTY; ql];
        let top = div_static::<N>(n, d, &mut body);
        assert!(
            body == q[..ql] && top == q[ql],
            "div_static into its exact length, {what}"
        );

        for alg in [DivAlg::Knuth, DivAlg::BZ, DivAlg::NR] {
            let mut forced = vec![DIRTY; ql + 1];
            let request = division_preflight(n, d, &mut forced).unwrap();
            assert_eq!(div_prepared_static::<N>(n, d, &mut forced, request, alg), 0);
            assert!(forced == q, "div_prepared_static {alg:?}, {what}");
            let (mut rest, mut forced) = (n.clone(), vec![DIRTY; ql + 1]);
            let request = division_preflight(&rest, d, &mut forced).unwrap();
            assert_eq!(
                div_rem_prepared_static::<N>(&mut rest, d, &mut forced, request, alg),
                0
            );
            assert!(
                forced == q && rest == r,
                "div_rem_prepared_static {alg:?}, {what}"
            );
        }

        // The quotient's high limbs alone.
        if ql >= 4 {
            let window = ql / 2;
            let mut high = vec![DIRTY; window];
            let top = hi_div_static::<N>(n, d, &mut high);
            assert!(
                high == q[ql - window..ql] && top == q[ql],
                "hi_div_static, {what}"
            );
        }
    }
}

// The exact root with its remainder (s^2 + r = X, r <= 2 s), the root alone, and the
// approximate root (it or one more), of X = x B^(2 sl - xl).
fn roots<const N: usize>(xl: usize, sl: usize, exact: &mut u64, approx: &mut u64) {
    for (kind, x) in kinds(xl, 60).into_iter().enumerate() {
        let what = format!("{xl} limbs to {sl} (kind {kind}) at N = {N}");
        let big = shl(&x, 64 * (2 * sl - xl) as u64);
        let (mut rem, mut s) = (x.clone(), vec![DIRTY; sl]);
        sqrt_static::<N>(&mut rem, &mut s);
        assert!(
            cmp(&add(&school(&s, &s), &rem), &big) == Ordering::Equal,
            "s^2 + r is not X, sqrt_static {what}"
        );
        assert!(
            cmp(&rem, &shl(&s, 1)) != Ordering::Greater,
            "a remainder past 2 s, sqrt_static {what}"
        );
        digest(exact, &s);
        digest(exact, trimmed(&rem));

        let (mut scratch, mut only) = (x.clone(), vec![DIRTY; sl]);
        sqrt_only_static::<N>(&mut scratch, &mut only);
        assert!(only == s, "sqrt_only_static {what}");

        let (mut scratch, mut near) = (x.clone(), vec![DIRTY; sl]);
        sqrt_approx_static::<N>(&mut scratch, &mut near);
        assert!(
            near == s || cmp(&near, &add(&s, &[1])) == Ordering::Equal,
            "sqrt_approx_static {what}"
        );
        digest(approx, &near);
    }
}

fn powers(words: &mut u64) {
    for (kind, base) in kinds(5, 30).into_iter().enumerate() {
        let mut want = vec![1u64];
        for pow in 0..=13usize {
            if [0, 1, 2, 7, 12, 13].contains(&pow) {
                let (_, len) = powi_sz(&base, pow);
                let mut out = vec![DIRTY; len];
                powi_static_entry::<96>(&base, pow, &mut out);
                assert!(
                    cmp(&out, &want) == Ordering::Equal,
                    "powi_static_entry, kind {kind}, power {pow}"
                );
                digest(words, trimmed(&out));
            }
            want = trimmed(&school(&want, &base)).to_vec();
        }
    }
}

// A decimal string's value, by Horner in the arithmetic here.
fn decimal(text: &str) -> Vec<u64> {
    text.bytes().fold(Vec::new(), |value, digit| {
        assert!(digit.is_ascii_digit(), "not a digit in {text}");
        trimmed(&add(&school(&value, &[10]), &[(digit - b'0') as u64])).to_vec()
    })
}

type U = UBitIntStatic<12>;
type I = BitIntStatic<12>;

fn number(seed: u64, len: usize) -> U {
    let mut data = [0u64; 12];
    data[..len].copy_from_slice(&limbs(len, seed));
    U::make(data)
}

fn is(value: U, want: &[u64]) -> bool {
    cmp(&value.get_data(), want) == Ordering::Equal
}

// The number types, where they hold today (`number_types_products_sums_and_parsing`, below, is
// what does not): sums and differences of the unsigned type, both types' quotients, powers,
// shifts, order and digits, each against the arithmetic here.
fn numbers(words: &mut u64) {
    for seed in 0..6 {
        let (a, b) = (number(seed, 5), number(seed + 100, 3));
        let (ad, bd) = (a.get_data(), b.get_data());
        let (sum, difference) = (a + b, a - b);
        assert!(
            is(sum, &add(&ad, &bd)) && is(difference, &sub(&ad, &bd)),
            "a sum or a difference"
        );
        assert!(sum - b == a && difference + b == a && sum > a && a > b && a != b && b < a);
        assert!(is(a + 9u64, &add(&ad, &[9])) && is(a - 9u64, &sub(&ad, &[9])));

        let (q, r) = a.div_rem(b);
        assert!(
            cmp(&add(&school(&q.get_data(), &bd), &r.get_data()), &ad) == Ordering::Equal && r < b
        );
        assert!(a / b == q && a % b == r);
        let small = 0x1234_5678_9abc_def1u64;
        let (q1, r1) = a.div_rem(small);
        assert!(
            cmp(&add(&school(&q1.get_data(), &[small]), &[r1]), &ad) == Ordering::Equal
                && r1 < small
        );
        let pair = (small as u128) << 40 | 12_345;
        let (q2, r2) = a.div_rem(pair);
        assert!(U::from(small) == small && U::from(pair) == pair);
        let (pair_limbs, r2_limbs) = (
            [pair as u64, (pair >> 64) as u64],
            [r2 as u64, (r2 >> 64) as u64],
        );
        assert!(
            cmp(&add(&school(&q2.get_data(), &pair_limbs), &r2_limbs), &ad) == Ordering::Equal
                && r2 < pair
        );

        let cube = b.powi(3);
        assert!(is(cube, &school(&school(&bd, &bd), &bd)) && is(b.powi(0), &[1]) && b.powi(1) == b);
        let up = a << 70;
        assert!(is(up, &shl(&ad, 70)) && up >> 70 == a && is(a >> 64, &ad[1..]));
        assert!(a.ilog2() == 64 * 4 + ad[4].ilog2() as usize && a.ilog2pow64() == 4);

        for value in [sum, difference, q, r, q1, q2, cube, up] {
            let text = value.to_string();
            assert!(
                is(value, &decimal(&text)),
                "a number's digits are not its limbs': {text}"
            );
            digest(words, &value.get_data());
            digest_text(words, &text);
        }

        // The signed type: a magnitude and a sign.
        let (x, y) = (I::make(ad, true), I::make(bd, false));
        assert!(x < y && -x > y && -(-x) == x && x.get_sign() && !(-x).get_sign());
        let (q, r) = x.div_rem(y);
        assert!(
            q.get_sign() && r.get_sign(),
            "a quotient's sign is the signs' product, a remainder's its dividend's"
        );
        let whole = add(&school(&q.get_data(), &bd), &r.get_data());
        assert!(cmp(&whole, &ad) == Ordering::Equal && cmp(&r.get_data(), &bd) == Ordering::Less);
        let scaled = x * -9i64;
        assert!(
            !scaled.get_sign() && cmp(&scaled.get_data(), &school(&ad, &[9])) == Ordering::Equal
        );
        let cube = (-y).powi(3);
        assert!(
            cube.get_sign()
                && cmp(&cube.get_data(), &school(&school(&bd, &bd), &bd)) == Ordering::Equal
        );
        let up = x << 70;
        assert!(
            up.get_sign() && cmp(&up.get_data(), &shl(&ad, 70)) == Ordering::Equal && up >> 70 == x
        );
        for value in [x, q, r, scaled, cube, up] {
            let text = value.to_string();
            let digits = text.strip_prefix('-').unwrap_or(&text);
            assert!(
                value.get_sign() == text.starts_with('-')
                    && cmp(&value.get_data(), &decimal(digits)) == Ordering::Equal
            );
            digest(words, &value.get_data());
            digest_text(words, &text);
        }
    }
    assert_eq!(U::from(u64::MAX).to_string(), "18446744073709551615");
    assert_eq!(
        U::from(10u64).powi(38).to_string(),
        format!("1{}", "0".repeat(38))
    );
    assert_eq!(I::from(-42i64).to_string(), "-42");
    assert_eq!(U::zero().to_string(), "0");
}

// What the static number types get wrong today, kept as the test they should pass. Not a matter
// of `std`: the same in both builds, and older than the build without it.
// - `UBitIntStatic`'s and `BitIntStatic`'s `*` and `sqr` hand `mul_static` all N limbs of each
//   operand, so a product of any two numbers is refused as past N (from N = 2).
// - `UBitIntStatic`'s `*` by a `u64` or a `u128` asserts that the product overflowed.
// - `from_str` (both) and `ilog` (unsigned) are built on those.
// - `u64::try_from` and `u128::try_from` read all N limbs, so they refuse every number from
//   N = 3.
// - `BitIntStatic`'s `+` and `-` add the magnitudes where the signs differ and subtract them
//   where they agree.
#[test]
#[ignore = "the static number types' products, signed sums and parsing are wrong: see the comment"]
fn number_types_products_sums_and_parsing() {
    on_stack(|| {
        for seed in 0..6 {
            let (a, b) = (number(seed, 5), number(seed + 100, 3));
            let (ad, bd) = (a.get_data(), b.get_data());
            let product = a * b;
            assert!(is(product, &school(&ad, &bd)) && product / b == a && (product % b).is_zero());
            assert!(is(a.sqr(), &school(&ad, &ad)) && is(a * 9u64, &school(&ad, &[9])));
            assert!(is(a * (9u128 << 64), &school(&ad, &[0, 9])) && 9u64 * a == a * 9u64);
            let text = product.to_string();
            assert!(text.parse::<U>().unwrap() == product && product.ilog(10) == text.len() - 1);
            assert!(
                u64::try_from(U::from(7u64)).ok() == Some(7)
                    && u128::try_from(U::from(7u64)).ok() == Some(7)
            );

            let (x, y) = (I::make(ad, true), I::make(bd, false));
            let (sum, difference) = (x + y, x - y);
            assert!(sum.get_sign() && cmp(&sum.get_data(), &sub(&ad, &bd)) == Ordering::Equal);
            assert!(
                difference.get_sign()
                    && cmp(&difference.get_data(), &add(&ad, &bd)) == Ordering::Equal
            );
            assert!(sum - y == x && y - x == -difference && x + x == x * 2i64);
            let product = x * y;
            assert!(
                product.get_sign()
                    && cmp(&product.get_data(), &school(&ad, &bd)) == Ordering::Equal
            );
            assert!(
                !x.sqr().get_sign()
                    && cmp(&x.sqr().get_data(), &school(&ad, &ad)) == Ordering::Equal
            );
            assert!(product.to_string().parse::<I>().unwrap() == product);
        }
    });
}

#[test]
fn exact_entries_are_exact_and_the_same_in_every_build() {
    on_stack(|| {
        let mut words = 0xcbf2_9ce4_8422_2325;
        let mut tiers = [false; 6];
        products::<8192>(
            &[
                (1, 1),
                (37, 1),
                (50, 2),
                (20, 20),
                (64, 64),
                (100, 100),
                (160, 160),
                (200, 200),
                (300, 300),
                (450, 151),
                (350, 58),
            ],
            &mut tiers,
            &mut words,
        );
        products::<8192>(
            &[(1500, 1500), (3000, 900), (4000, 4000), (4090, 4090)],
            &mut tiers,
            &mut words,
        );
        // N that are no transform's size.
        products::<407>(&[(204, 203), (350, 57)], &mut [false; 6], &mut words);
        products::<23>(&[(12, 11)], &mut [false; 6], &mut words);
        assert_eq!(
            tiers, [true; 6],
            "mul_static's tiers seen: Prim, Prim2, School, Karatsuba, Toom3, FFT"
        );
        assert_eq!(
            static_dispatch(20_000, 20_000),
            StaticDispatch::NTT,
            "mul_static reaches NTT past FFT reach"
        );

        // Static cyclic square mod B^m - 1 (exact against folded schoolbook square).
        for len in [12usize, 64, 250] {
            let m = bnm1_size(len);
            for (kind, a) in kinds(len, 17).into_iter().enumerate() {
                let sq = school(&a, &a);
                let mut want = vec![0u64; m];
                big_bits::utils::utils::fold_mod_bnm1(&sq, &mut want);
                let mut got = vec![DIRTY; m];
                fft_sqr_mod_bnm1_static::<512>(&a, &mut got);
                assert!(
                    got == want,
                    "fft_sqr_mod_bnm1_static len={len} m={m} kind={kind}"
                );
                digest(&mut words, &got);
            }
        }

        batches::<600>([300, 290, 150, 140], &mut words);
        batches::<256>([100, 60, 90, 80], &mut words);
        batches::<23>([11, 11, 10, 10], &mut words);
        batches::<407>([203, 203, 203, 202], &mut words);
        batches::<8192>([4000, 3900, 4000, 3800], &mut words);

        for (nl, dl) in [
            (400, 200),
            (500, 37),
            (512, 255),
            (512, 300),
            (300, 150),
            (256, 200),
            (40, 1),
        ] {
            divisions::<512>(nl, dl, &mut words);
        }
        divisions::<64>(64, 30, &mut words);
        for (nl, dl) in [(4000, 1000), (4096, 2040), (3000, 100), (4096, 1365)] {
            divisions::<4096>(nl, dl, &mut words);
        }

        let mut approx = 0;
        for (xl, sl) in [(200, 100), (199, 100), (256, 128), (129, 128)] {
            roots::<256>(xl, sl, &mut words, &mut approx);
        }
        roots::<64>(20, 10, &mut words, &mut approx);
        roots::<64>(4, 2, &mut words, &mut approx);
        roots::<64>(3, 2, &mut words, &mut approx);
        roots::<2048>(2000, 1000, &mut words, &mut approx);
        roots::<2048>(1999, 1000, &mut words, &mut approx);
        for cutoff in [
            k::sqrt::static_rem(),
            k::sqrt::static_only(),
            k::sqrt::static_approx(),
        ] {
            assert!(
                2 < cutoff && cutoff <= 1000,
                "the roots seen: the binomial under each cutoff, Zimmermann from it"
            );
        }

        powers(&mut words);
        numbers(&mut words);
        assert_eq!(words, EXACT, "the exact entries' limbs: {words:#018x}");
    });
}

// ─── approximate entries ────────────────────────────────────────────────────

// The product's top limbs: columns from la + lb - 1 - window up, the top one returned.
fn windows<const N: usize>(l: usize, s: usize, window: usize, words: &mut u64) {
    let (a, b) = (kinds(l, 10), kinds(s, 11));
    for kind in 0..4 {
        let (a, b) = (&a[kind], &b[(kind + 1) % 4]);
        let what = format!("{l} by {s} limbs into {window} (kind {kind}) at N = {N}");
        let check = |name: &str, out: &[u64], top: u64, full: &[u64], words: &mut u64| {
            let mut got = out.to_vec();
            got.push(top);
            assert!(
                within(&got, &full[full.len() - 1 - window..], 4),
                "{name} {what}"
            );
            digest(words, &got);
        };
        let full = school(a, b);
        let mut out = vec![DIRTY; window];
        let top = hi_mul_static::<N>(a, b, &mut out);
        check("hi_mul_static", &out, top, &full, words);
        let mut out = vec![DIRTY; window];
        let top = hi_mul_guarded_static::<N>(a, b, &mut out);
        check("hi_mul_guarded_static", &out, top, &full, words);
        if window <= 2 * l - 1 {
            let full = school(a, a);
            let mut out = vec![DIRTY; window];
            let top = hi_sqr_static::<N>(a, &mut out);
            check("hi_sqr_static", &out, top, &full, words);
            let mut out = vec![DIRTY; window];
            let top = hi_sqr_guarded_static::<N>(a, &mut out);
            check("hi_sqr_guarded_static", &out, top, &full, words);
        }
    }
}

// long[2 n - 1] x short[n]: the terms long[i] short[j] B^(i + j - (n - 1)) with i + j from n - 1 to
// 2 n - 2 (the band), in n + 2 limbs, and what the columns under the band carry into it: by
// schoolbook column n - 2's carry, under (n - 1) B, and on the NTT at most that again.
fn middles<const N: usize>(n: usize, words: &mut u64) {
    let (long, short) = (kinds(2 * n - 1, 20), kinds(n, 21));
    for kind in 0..4 {
        let (long, short) = (&long[kind], &short[(kind + 1) % 4]);
        let mut band = vec![0u64; n + 2];
        for (j, &limb) in short.iter().enumerate() {
            band = padded(
                &add(&band, &school(&long[n - 1 - j..2 * n - 1 - j], &[limb])),
                n + 2,
            );
        }
        type Mid = fn(&[u64], &[u64], &mut [u64]) -> (u64, u64);
        let entries: [(&str, Mid); 3] = [
            ("mid_mul_static", mid_mul_static::<N>),
            ("fft_mid_mul_static", fft_mid_mul_static::<N>),
            ("ntt_mid_mul_static", ntt_mid_mul_static::<N>),
        ];
        for (name, mid) in entries {
            let mut out = vec![DIRTY; n];
            let (c0, c1) = mid(long, short, &mut out);
            out.extend([c0, c1]);
            let over = cmp(&out, &band) != Ordering::Less
                && within(&out, &band, (2 * n as u128 + 2) << 64);
            assert!(
                over,
                "{name}, a short operand of {n} limbs (kind {kind}) at N = {N}"
            );
            digest(words, &out);
        }
    }
}

fn reciprocals<const N: usize>(dl: usize, rl: usize, words: &mut u64) {
    for (kind, d) in kinds(dl, 50).into_iter().enumerate() {
        let what = format!("a {rl}-limb reciprocal of {dl} limbs (kind {kind}) at N = {N}");
        let mut got = vec![DIRTY; rl];
        assert!(reciprocal_preflight(&d, &got));
        rcp_static::<N>(&d, &mut got);
        let mut knuth = vec![DIRTY; rl];
        rcp_prepared_static::<N>(&d, &mut knuth, RcpAlg::Knuth);
        assert!(
            within(&got, &knuth, u64::MAX as u128),
            "rcp_static against Knuth's, {what}"
        );
        let mut newton = vec![DIRTY; rl];
        rcp_prepared_static::<N>(&d, &mut newton, RcpAlg::NR);
        assert!(
            within(&newton, &knuth, u64::MAX as u128),
            "Newton's reciprocal against Knuth's, {what}"
        );
        digest(words, &got);
    }
}

// A series by every algorithm that can sum it: each within 2 units of the sum, so of each other
// within 4.
fn series<const N: usize>(lens: &[usize], x: &[u64], shift: u64, words: &mut u64) {
    for &len in lens {
        let run = |alg: Option<SeriesAlg>, kind: usize| {
            let mut out = vec![DIRTY; len];
            let hyper = Hyper::<Exp>::new(x, shift).unwrap();
            let at = match (kind, alg) {
                (0, None) => series_eval_static::<N, _>(&hyper, &mut out),
                (0, Some(alg)) => series_eval_static_at::<N, _>(&hyper, &mut out, alg),
                (1, None) => series_eval_static::<N, _>(&Engel::<Exp>::new(5), &mut out),
                (1, Some(alg)) => {
                    series_eval_static_at::<N, _>(&Engel::<Exp>::new(5), &mut out, alg)
                }
                (_, None) => series_eval_static::<N, _>(&Bbp::<ATanh>::new(70), &mut out),
                (_, Some(alg)) => {
                    series_eval_static_at::<N, _>(&Bbp::<ATanh>::new(70), &mut out, alg)
                }
            };
            (out, at.unwrap())
        };
        for kind in 0..3 {
            let (sum, at) = run(None, kind);
            digest(words, &sum);
            let mut algs = vec![SeriesAlg::BinSplit];
            // Horner and rect where both can run: Hyper's, with its accumulator inside N.
            if kind == 0 && len <= N / 2 + 8 {
                algs.extend([SeriesAlg::Horner, SeriesAlg::Rect]);
            }
            for alg in algs {
                let (forced, forced_at) = run(Some(alg), kind);
                assert!(
                    forced_at == at && within(&forced, &sum, 4),
                    "series kind {kind} by {alg:?}, {len} limbs at N = {N}"
                );
            }
        }
    }
}

// exp and ln at `len` limbs: e^(ln 2) is 2, ln(e^X) is X, ln 2 is the constant, and the theta-AGM
// logarithm is the series'.
fn exp_and_ln<const N: usize>(len: usize, words: &mut u64) {
    let what = format!("{len} limbs at N = {N}");
    let mut ln2 = vec![DIRTY; len + 1];
    ln2_static::<N>(&mut ln2).unwrap();

    // e^(ln 2), to a limb more than is compared.
    let mut two = vec![DIRTY; len + 1];
    assert_eq!(
        exp_static::<N>(&ln2, -1, &mut two),
        Ok(0),
        "exp_static's scale, {what}"
    );
    let mut want = vec![0; len + 1];
    want[len] = 2;
    assert!(within(&two, &want, 1 << 16), "e^(ln 2) is not 2, {what}");
    digest(words, &two);

    for seed in 0..3 {
        // X in [1/2, 1): e^X to a limb more, and its logarithm back.
        let mut x = limbs(len, 90 + seed);
        x[len - 1] |= 1 << 63;
        let mut e = vec![DIRTY; len + 1];
        assert_eq!(
            exp_static::<N>(&x, -1, &mut e),
            Ok(0),
            "exp_static's scale, {what}"
        );
        let mut back = vec![DIRTY; len];
        assert_eq!(
            ln_static::<N>(&e, 0, &mut back),
            Ok((-1, false)),
            "ln_static's scale, {what}"
        );
        assert!(within(&back, &x, 1 << 16), "ln(e^X) is not X, {what}");
        digest(words, &e);
        digest(words, &back);

        // ln X by the series with its roots, and by theta and the AGM, for X in [2^63, 2^64).
        let mut dispatched = vec![DIRTY; len];
        let scale = ln_static::<N>(&x, 0, &mut dispatched).unwrap();
        let mut by_series = vec![DIRTY; len];
        assert_eq!(
            ln_static_at::<N>(&x, 0, &mut by_series, k::ln::static_sqrt_a()),
            Ok(scale)
        );
        assert!(
            within(&by_series, &dispatched, 1 << 16),
            "ln_static_at against ln_static, {what}"
        );
        if N >= 2 * len + 16 {
            let mut by_agm = vec![DIRTY; len];
            assert_eq!(
                ln_agm_static_at::<N, { resolved::ln::STATIC_AGM_TERMS }>(&x, 0, &mut by_agm),
                Ok(scale)
            );
            assert!(
                within(&by_agm, &by_series, 1 << 16),
                "the theta-AGM logarithm against the series', {what}"
            );
            digest(words, &by_agm);
        }
        digest(words, &dispatched);
    }

    // ln 2 itself, from X = 2.
    let mut got = vec![DIRTY; len];
    assert_eq!(ln_static::<N>(&[2], 0, &mut got), Ok((-1, false)));
    assert!(
        within(&got, &ln2[1..], 1 << 16),
        "ln 2 is not the constant, {what}"
    );
    digest(words, &got);
}

// theta at q = 2^-s, where each term is one bit: th3 = 1 + 2 sum q^(4 k^2) and th2 = 2 sum
// q^((2 k + 1)^2), each at most a unit under its truncated sum.
fn theta_of_a_power<const N: usize, const T: usize>(s: u64, w2: usize, w3: usize, words: &mut u64) {
    let (mut th2, mut th3) = (vec![DIRTY; w2], vec![DIRTY; w3]);
    let z = theta_static::<N, T>(&[1], s, &mut th2, &mut th3).unwrap();
    assert_eq!(z as u64, (s - 3) / 64, "theta's zero limbs at s = {s}");
    // A value's bits from the top of a frame of `len` limbs whose top bit is 2^top.
    let sum = |len: usize, top: i64, powers: &[i64]| {
        let mut out = vec![0u64; len];
        for &p in powers {
            let bit = 64 * len as i64 - 1 - (top - p);
            if bit >= 0 {
                out[bit as usize / 64] |= 1 << (bit % 64);
            }
        }
        out
    };
    let s = s as i64;
    let mut three = vec![0];
    three.extend((1..=T as i64).map(|k| 1 - 4 * k * k * s));
    let two: Vec<i64> = (0..=T as i64)
        .map(|k| 1 - (2 * k + 1) * (2 * k + 1) * s)
        .collect();
    let (want2, want3) = (sum(w2, -(64 * z as i64) - 1, &two), sum(w3, 63, &three));
    for (name, got, want) in [("th2", &th2, &want2), ("th3", &th3, &want3)] {
        assert!(
            cmp(got, want) != Ordering::Greater && within(got, want, 2),
            "{name} at q = 2^-{s}, N = {N}"
        );
        digest(words, got);
    }
}

// theta by each plan, which agree to a unit or two, and the AGM against a step of its own
// recurrence taken here: AGM(a, b) = AGM((a + b) / 2, sqrt(a b)).
fn theta_and_agm<const N: usize>(l: usize, words: &mut u64) {
    let x = limbs(3, 91);
    let x_bits = 64 * 3 - x[2].leading_zeros() as u64;
    for extra in [2u64, 70, 130] {
        let run = |mode: ThetaMode| {
            let (mut th2, mut th3) = (vec![DIRTY; l], vec![DIRTY; l + 1]);
            let z = theta_static_at::<N, 3>(&x, x_bits + extra, &mut th2, &mut th3, mode).unwrap();
            (th2, th3, z)
        };
        let (th2, th3, z) = run(ThetaMode::Auto);
        for mode in [
            ThetaMode::Serial,
            ThetaMode::Parallel { threads: false },
            ThetaMode::Parallel { threads: true },
        ] {
            let (o2, o3, oz) = run(mode);
            assert!(
                oz == z && within(&o2, &th2, 4) && within(&o3, &th3, 4),
                "theta by {mode:?}, {l} limbs at N = {N}"
            );
        }
        digest(words, &th2);
        digest(words, &th3);
    }

    for seed in 0..3 {
        let (mut a, mut b) = (limbs(l, 95 + seed), limbs(l, 195 + seed));
        a[l - 1] |= 1 << 63;
        b[l - 1] |= 1 << 62;
        let mut got = vec![DIRTY; l];
        agm_static::<N>(&a, &b, &mut got).unwrap();
        let mean = padded(&half(&add(&a, &b)), l);
        // The root of a product of two l limbs, past N: at an N of its own.
        let (mut square, mut root) = (school(&a, &b), vec![DIRTY; l]);
        sqrt_only_static::<2048>(&mut square, &mut root);
        let mut stepped = vec![DIRTY; l];
        agm_static::<N>(&mean, &root, &mut stepped).unwrap();
        assert!(
            within(&got, &stepped, 1 << 12),
            "the AGM against a step of its recurrence, {l} limbs at N = {N}"
        );
        digest(words, &got);

        let mut same = vec![DIRTY; l];
        agm_static::<N>(&a, &a, &mut same).unwrap();
        assert!(
            within(&same, &a, 4),
            "AGM(a, a) is not a, {l} limbs at N = {N}"
        );
    }
}

// The constants: their first limbs as known, a table's read the longer read's top limbs, and
// the sums past the tables the tables' continuation.
fn constants(exact: &mut u64, approx: &mut u64) {
    const N: usize = 1100;
    const LN2: [u64; 3] = [
        0x40f3_4326_7298_b62d,
        0xc9e3_b398_03f2_f6af,
        0xb172_17f7_d1cf_79ab,
    ];
    const PI: [u64; 3] = [0x1319_8a2e_0370_7344, 0x243f_6a88_85a3_08d3, 3];
    type Constant = fn(&mut [u64]) -> Result<(), CapacityError>;
    let entries: [(&str, Constant, [u64; 3]); 2] = [
        ("ln2_static", ln2_static::<N>, LN2),
        ("pi_static", pi_static::<N>, PI),
    ];
    for (name, constant, first) in entries {
        let mut table = vec![DIRTY; 1024];
        constant(&mut table).unwrap();
        assert!(table[1021..] == first, "{name}'s first limbs");
        digest(exact, &table);
        for len in [1usize, 3, 20, 500] {
            let mut out = vec![DIRTY; len];
            constant(&mut out).unwrap();
            assert!(
                out[..] == table[1024 - len..],
                "{name} at {len} limbs is not the table's top"
            );
        }
        // Past the table: a sum from scratch, whose top limbs are the table's to a unit.
        for len in [1030usize, 1060] {
            let mut out = vec![DIRTY; len];
            constant(&mut out).unwrap();
            assert!(
                within(&out[len - 1024..], &table, 1),
                "{name} summed to {len} limbs against its table"
            );
            digest(approx, &out);
        }
    }
    // A request an N cannot hold is refused before the output is touched.
    let mut out = vec![DIRTY; 30];
    assert_eq!(
        ln2_static::<1030>(&mut vec![DIRTY; 1029]).map_err(|_| ()),
        Err(())
    );
    assert!(matches!(
        exp_static::<8>(&[1 << 63], -1, &mut out),
        Err(ExpError::Capacity(CapacityError { .. }))
    ));
    assert!(matches!(
        ln_static::<8>(&[3], 0, &mut out),
        Err(LnError::Capacity(CapacityError { .. }))
    ));
    assert!(
        out.iter().all(|&limb| limb == DIRTY),
        "a refused call wrote its output"
    );
    assert_eq!(
        ln_static::<64>(&[0, 0], 0, &mut out[..4]).map_err(|e| e == LnError::Zero),
        Err(true)
    );
}

#[test]
fn approximate_entries_hold_their_bounds() {
    on_stack(|| {
        let mut words = 0xcbf2_9ce4_8422_2325;
        for (l, s, window) in [
            (256, 256, 100),
            (256, 256, 126),
            (256, 256, 200),
            (256, 256, 255),
            (256, 256, 256),
            (256, 90, 200),
        ] {
            windows::<256>(l, s, window, &mut words);
        }
        windows::<257>(257, 257, 257, &mut words);
        windows::<1024>(1000, 1000, 500, &mut words);
        windows::<1024>(729, 729, 728, &mut words);
        windows::<4096>(4000, 4000, 2500, &mut words);
        // The whole product, where it fits the window.
        windows::<256>(100, 50, 149, &mut words);
        for cutoff in [
            k::mul_floors::static_partial_mul(),
            k::mul_floors::static_partial_sqr(),
        ] {
            assert!(
                100 <= cutoff && cutoff < 2500,
                "the windows seen: by columns to each cutoff, guarded past it"
            );
        }

        for n in [204, 205, 300] {
            middles::<407>(n, &mut words);
        }
        middles::<256>(40, &mut words);
        middles::<256>(2, &mut words);
        middles::<2048>(700, &mut words);
        middles::<2048>(1000, &mut words);
        assert_eq!(static_mid_dispatch::<2048>(40), MidPick::School);
        assert!(
            matches!(
                static_mid_dispatch::<2048>(1000),
                MidPick::Fft | MidPick::Ntt
            ),
            "mid_mul_static dispatches to a transform past mul.mid_static_floor"
        );

        for (dl, rl) in [(100, 200), (300, 510), (512, 512), (1, 40)] {
            reciprocals::<512>(dl, rl, &mut words);
        }
        reciprocals::<12>(12, 12, &mut words);
        reciprocals::<4096>(2000, 4000, &mut words);

        let x = limbs(3, 70);
        series::<64>(&[1, 5, 20, 40, 62], &x, 600, &mut words);
        series::<1100>(&[300, 1000], &x, 600, &mut words);

        for len in [1, 20, 60] {
            exp_and_ln::<96>(len, &mut words);
        }
        exp_and_ln::<1100>(300, &mut words);
        exp_and_ln::<1100>(1040, &mut words);

        theta_of_a_power::<96, 4>(70, 40, 41, &mut words);
        theta_of_a_power::<96, 9>(3, 94, 95, &mut words);
        theta_of_a_power::<1100, 8>(131, 1000, 1001, &mut words);
        for l in [4, 30, 94] {
            theta_and_agm::<96>(l, &mut words);
        }
        theta_and_agm::<1100>(600, &mut words);

        let mut exact = 0xcbf2_9ce4_8422_2325;
        constants(&mut exact, &mut words);
        // The constants' tables are the same limbs everywhere.
        assert_eq!(exact, TABLES, "the constants' tables: {exact:#018x}");
        // What scripts/no_std.sh holds the two builds to.
        println!("approximate digest: {words:#018x}");
    });
}
