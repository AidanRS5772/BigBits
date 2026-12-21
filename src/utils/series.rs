use core::{fmt, marker::PhantomData, mem::MaybeUninit};

use crate::tuning::k;
#[cfg(feature = "std")]
use crate::utils::div::div_dyn;
#[cfg(feature = "std")]
use crate::utils::mul::{
    batch_floored, batch_mul_dyn, batch_out_lens, hi_mul_dyn, mul_dyn, Coef, Form,
};
#[cfg(feature = "std")]
use crate::utils::utils::trim_lz;
use crate::utils::{
    assume_init_mut, assume_init_ref,
    div::{div_prim, div_prim2, rcp_static},
    init_copy, init_zero,
    mul::{hi_mul_static, mul_add_prim, mul_prim, mul_prim2, mul_static, mul_work},
    split_uninit_off,
    utils::{
        add_buf, add_mul, add_prim, bit_len, bits, buf_len, dec_buf, fmath, inc_buf, shl_buf,
        shr_buf, split_sh, sub_mul,
    },
    CapacityError, StaticScratch,
};
#[cfg(feature = "std")]
use crate::utils::{in_section, join2, pool_width, DynScratch};

fn push(buf: &mut [u64], len: &mut usize, c: u64) {
    if c != 0 {
        buf[*len] = c;
        *len += 1;
    }
}

// Pushes carry c, or once buf is full keeps its top 64 buf.len() - 1 bits (a spare bit for
// a term) and raises the bit exponent e by what it drops.
fn push_or_drop(buf: &mut [u64], len: &mut usize, e: &mut u64, c: u64) {
    if c == 0 {
        return;
    }
    if *len < buf.len() {
        buf[*len] = c;
        *len += 1;
    } else {
        let k = bit_len(c) + 1;
        *len = shr_bits(buf, *len, c, k);
        *e += k;
    }
}

// (ov : buf[..len]) >> k, returning its length.
fn shr_bits(buf: &mut [u64], mut len: usize, ov: u64, k: u64) -> usize {
    if k == 0 {
        push(buf, &mut len, ov);
        return len;
    }
    let (kl, kb) = split_sh(k);
    if kl > len {
        buf[..len].fill(0);
        return 0;
    }
    if kl == 0 {
        if len != 0 {
            shr_buf(&mut buf[..len], kb);
            buf[len - 1] |= ov << (64 - kb);
        }
        if ov >> kb != 0 {
            buf[len] = ov >> kb;
            return len + 1;
        }
    } else {
        buf.copy_within(kl..len, 0);
        buf[len - kl] = ov;
        buf[len - kl + 1..len].fill(0);
        shr_buf(&mut buf[..=len - kl], kb);
    }
    buf_len(&buf[..len])
}

fn shl_bits(buf: &mut [u64], mut len: usize, k: u8) -> usize {
    let c = shl_buf(&mut buf[..len], k);
    push(buf, &mut len, c);
    len
}

#[inline(always)]
fn add_pass(
    p: &mut [u64],
    len: &mut usize,
    e: &mut u64,
    pn: &mut bool,
    (off, x, m): (usize, &[u64], u64),
    neg: bool,
    signed: bool,
) -> bool {
    if x.is_empty() || m == 0 {
        return false;
    }
    *len = (*len).max(off + x.len());
    let c = if signed && neg != *pn {
        sub_mul_flip(p, len, off, x, m, pn)
    } else {
        add_mul(&mut p[off..*len], x, m)
    };
    let e0 = *e;
    push_or_drop(p, len, e, c);
    *e != e0
}

// p += w x 2^d, rounding the bits below p's bit 0.
fn add_term(
    p: &mut [u64],
    len: &mut usize,
    e: &mut u64,
    pn: &mut bool,
    (x, d): (&[u64], i64),
    w: u64,
    neg: bool,
    signed: bool,
) {
    let mut pass = |off, x, m| add_pass(p, len, e, pn, (off, x, m), neg, signed);
    let mulhi = |a: u64, b: u64| ((a as u128 * b as u128) >> 64) as u64;
    let (l, s) = split_sh(d.unsigned_abs());
    if d >= 0 {
        let m = (w as u128) << s;
        pass(l, x, m as u64);
        pass(l + 1, x, (m >> 64) as u64);
        return;
    }
    // g, the limb below x's part, rounds the bits it drops.
    let g = x.get(l.wrapping_sub(1)).copied().unwrap_or(0);
    let x = &x[l.min(x.len())..];
    if s == 0 {
        if !pass(0, x, w) {
            pass(0, &[mulhi(g, w)], 1);
        }
        return;
    }
    let m = (w as u128) << (64 - s);
    let (hi, lo) = ((m >> 64) as u64, m as u64);
    let x0 = x.first().copied().unwrap_or(0);
    let low = mulhi(x0, lo) as u128 + mulhi(g, hi) as u128;
    pass(0, x, hi);
    pass(0, x.get(1..).unwrap_or(&[]), lo);
    pass(
        0,
        &[low as u64, (low >> 64) as u64][..1 + (low >> 64 != 0) as usize],
        1,
    );
}

// Drops P's low bits until P plus a term below 2^top fits p, as add_term needs.
fn make_room(p: &mut [u64], len: &mut usize, e: &mut u64, top: u64) {
    let cap = *e + 64 * p.len() as u64;
    if top.max(*e + 64 * *len as u64) < cap {
        return;
    }
    let need = top.max(*e + bits(&p[..*len])) + 1;
    if need > cap {
        *len = shr_bits(p, *len, 0, need - cap);
        *e += need - cap;
    }
}

fn sub_mul_flip(
    p: &mut [u64],
    len: &mut usize,
    off: usize,
    s: &[u64],
    d: u64,
    neg: &mut bool,
) -> u64 {
    let x = &mut p[..*len];
    let borrow = sub_mul(&mut x[off..], s, d);
    let c = if borrow == 0 {
        0
    } else {
        for l in x.iter_mut() {
            *l = !*l;
        }
        *neg = !*neg;
        borrow - 1 + inc_buf(x) as u64
    };
    if c == 0 {
        *len = buf_len(&p[..*len]);
    }
    c
}

#[inline(always)]
fn add_or_sub(acc: u128, t: u128, sub: bool) -> (u128, bool) {
    if sub {
        (acc.abs_diff(t), t > acc)
    } else {
        (acc + t, false)
    }
}

// buf = (buf u + add) 2^sh, dropping low bits like push_or_drop.
fn mul_shl(buf: &mut [u64], len: &mut usize, e: &mut u64, u: u64, sh: u64, add: u64) {
    let sb = (sh % 64) as u32;
    let f = if u.leading_zeros() >= sb { sb } else { 0 };
    let bits = sh - f as u64;
    let shift = *len != 0 && bits != 0;
    let c = mul_add_prim(&mut buf[..*len], u << f, add);
    push_or_drop(buf, len, e, c);
    if shift {
        shift_up(buf, len, e, bits);
    }
}

// buf = buf 2^bits for a nonzero buf, dropping low bits like push_or_drop.
#[inline(always)]
fn shift_up(buf: &mut [u64], len: &mut usize, e: &mut u64, bits: u64) {
    let free = 64 * (buf.len() - *len) as u64;
    let s = if bits <= free {
        bits
    } else {
        let top = buf[*len - 1];
        let room = free
            + if top == 0 {
                0
            } else {
                top.leading_zeros() as u64
            };
        if bits <= room {
            bits
        } else {
            room.saturating_sub(1)
        }
    };
    *e += bits - s;
    let (sl, sb) = split_sh(s);
    if sl != 0 {
        buf.copy_within(..*len, sl);
        buf[..sl].fill(0);
        *len += sl;
    }
    let c = shl_buf(&mut buf[..*len], sb);
    push(buf, len, c);
}

fn push2(buf: &mut [u64], len: &mut usize, c: u128) {
    if c != 0 {
        buf[*len] = c as u64;
        *len += 1;
        push(buf, len, (c >> 64) as u64);
    }
}

fn push_or_drop2(buf: &mut [u64], len: &mut usize, e: &mut u64, c: u128) {
    let (lo, hi) = (c as u64, (c >> 64) as u64);
    if hi == 0 {
        return push_or_drop(buf, len, e, lo);
    }
    if *len < buf.len() {
        buf[*len] = lo;
        *len += 1;
    } else {
        // Drop a whole limb so that hi is the limb right above.
        shr_bits(buf, *len, lo, 64);
        *e += 64;
    }
    push_or_drop(buf, len, e, hi);
}

fn mul_shl_wide(buf: &mut [u64], len: &mut usize, e: &mut u64, u: u128, sh: u64) {
    let shift = *len != 0 && sh != 0;
    let c = mul_prim2(&mut buf[..*len], u);
    push_or_drop2(buf, len, e, c);
    if shift {
        shift_up(buf, len, e, sh);
    }
}

// A term's own numerator, p(n) 2^d at the term's bit.
const ONE: &[u64] = &[1];

// p += w x 2^(ex - *e) for a two-limb w, rounding the bits below p's bit 0. Callers with a
// growing *e pass the absolute exponent ex (Horner/rect have *e == 0, so ex == d) and make room
// first. A term's own numerator (x = ONE) goes in as one two-limb vector, a general x one limb
// of w at a time (re-reading *e between limbs in case the low limb shifts p).
fn add_term_wide(
    p: &mut [u64],
    (len, e, pn): (&mut usize, &mut u64, &mut bool),
    (x, ex): (&[u64], i64),
    w: u128,
    neg: bool,
    signed: bool,
) {
    if x == ONE {
        let limbs = [w as u64, (w >> 64) as u64];
        let x = (&limbs[..buf_len(&limbs)], ex - *e as i64);
        return add_term(p, len, e, pn, x, 1, neg, signed);
    }
    add_term(p, len, e, pn, (x, ex - *e as i64), w as u64, neg, signed);
    if w >> 64 != 0 {
        add_term(
            p,
            len,
            e,
            pn,
            (x, ex + 64 - *e as i64),
            (w >> 64) as u64,
            neg,
            signed,
        );
    }
}

// Attempts to pack one narrow term into `(q_acc, r_acc, p_acc, sign)` (pass `1, 1` for
// `r_acc, rn` when unused): `q_acc *= qn`, `r_acc *= rn`, and `p_acc = (p_acc * qn << shift) ± term`.
// Returns `None` if any intermediate overflows u64.
#[inline(always)]
fn pack_step(
    (q_acc, r_acc, p_acc, sign): (u64, u64, u64, bool),
    (qn, rn, term, t_neg): (u64, u64, u128, bool),
    shift: u64,
    signed: bool,
) -> Option<(u64, u64, u64, bool)> {
    let (uq, vr, pq) = (
        q_acc as u128 * qn as u128,
        r_acc as u128 * rn as u128,
        p_acc as u128 * qn as u128,
    );
    if (uq >> 64 | vr >> 64 | pq >> 64) != 0 || (pq as u64).leading_zeros() < shift as u32 {
        return None;
    }
    let (pw, flip) = add_or_sub(
        ((pq as u64) << shift) as u128,
        term,
        signed && t_neg != sign,
    );
    if pw >> 64 != 0 {
        return None;
    }
    Some((uq as u64, vr as u64, pw as u64, sign ^ flip))
}

// Narrow (`!WIDE`) leaves pack multiple terms into u64 when shift < 64; wide (`WIDE`) leaves
// take one term per step since wide coefficients seldom leave room to pack two.
fn bbp_leaf_terms<S: WideBBPSeries, const WIDE: bool>(
    a: u64,
    b: u64,
    shift: u64,
    p: &mut [u64],
    q: &mut [u64],
) -> (usize, usize, u64, bool) {
    q[0] = 1;
    let (mut p_len, mut q_len, mut e, mut pn) = (0, 1, 0, false);
    let mut n = a;
    while n < b {
        let ni = n as u128;
        debug_assert!(S::SIGNED || !S::neg(ni), "negative terms need SIGNED");
        let mut vn = S::SIGNED && S::neg(ni);
        let (mut u, mut v, mut j) = (S::q(ni), S::p(ni), 1u64);
        n += 1;
        if !WIDE {
            let (mut u64, mut v64) = (u as u64, v as u64);
            while shift < 64 && n < b {
                let m = n as u128;
                debug_assert!(S::SIGNED || !S::neg(m), "negative terms need SIGNED");
                let term = u64 as u128 * (S::p(m) as u64) as u128;
                let Some((nu, _, nv, sign)) = pack_step(
                    (u64, 1, v64, vn),
                    (S::q(m) as u64, 1, term, S::neg(m)),
                    shift,
                    S::SIGNED,
                ) else {
                    break;
                };
                (u64, v64, vn, j) = (nu, nv, sign, j + 1);
                n += 1;
            }
            (u, v) = (u64 as u128, v64 as u128);
        }
        if WIDE {
            mul_shl_wide(p, &mut p_len, &mut e, u, shift);
            add_term_wide(
                p,
                (&mut p_len, &mut e, &mut pn),
                (&q[..q_len], 0),
                v,
                vn,
                S::SIGNED,
            );
        } else {
            mul_shl(p, &mut p_len, &mut e, u as u64, shift * j, 0);
            let qv = (0, &q[..q_len], v as u64);
            add_pass(p, &mut p_len, &mut e, &mut pn, qv, vn, S::SIGNED);
        }
        mul_acc(q, &mut q_len, u);
    }
    (buf_len(&p[..p_len]), q_len, e, pn)
}

fn engel_leaf_terms<S: WideEngelSeries, const WIDE: bool>(
    a: u64,
    b: u64,
    shift: u64,
    p: &mut [u64],
    q: &mut [u64],
) -> (usize, usize, u64, bool) {
    let shr = |v: u64, e: u64| if e < 64 { v >> e } else { 0 };
    q[0] = 1;
    let (mut p_len, mut q_len, mut e, mut pn) = (0, 1, 0, false);
    let mut n = a;
    while n < b {
        let ni = n as u128;
        debug_assert!(S::SIGNED || !S::neg(ni), "negative terms need SIGNED");
        let mut vn = S::SIGNED && S::neg(ni);
        let (mut u, mut v, mut j) = (S::q(ni), S::p(ni), 1u64);
        n += 1;
        if !WIDE {
            let (mut u64, mut v64) = (u as u64, v as u64);
            while shift < 64 && n < b {
                let m = n as u128;
                debug_assert!(S::SIGNED || !S::neg(m), "negative terms need SIGNED");
                let Some((nu, _, nv, sign)) = pack_step(
                    (u64, 1, v64, vn),
                    (S::q(m) as u64, 1, (S::p(m) as u64) as u128, S::neg(m)),
                    shift,
                    S::SIGNED,
                ) else {
                    break;
                };
                (u64, v64, vn, j) = (nu, nv, sign, j + 1);
                n += 1;
            }
            (u, v) = (u64 as u128, v64 as u128);
        }
        if p_len == 0 {
            (e, pn) = (0, vn);
        }
        if WIDE {
            mul_shl_wide(p, &mut p_len, &mut e, u, shift);
            make_room(p, &mut p_len, &mut e, bit_len128(v));
            add_term_wide(p, (&mut p_len, &mut e, &mut pn), (ONE, 0), v, vn, S::SIGNED);
        } else {
            let (u64, v64, sh) = (u as u64, v as u64, shift * j);
            let opposite = S::SIGNED && vn != pn;
            let fused = !opposite && (p_len == 0 || (sh < 64 && u64.leading_zeros() as u64 >= sh));
            // v lands at P's exponent, before the shift when fused and after it otherwise.
            let add = if fused { shr(v64, e) } else { 0 };
            mul_shl(p, &mut p_len, &mut e, u64, sh, add);
            let v64 = shr(v64, e);
            if !fused && v64 != 0 {
                let c = if opposite {
                    sub_mul_flip(p, &mut p_len, 0, &[v64], 1, &mut pn)
                } else {
                    add_prim(&mut p[..p_len], v64) as u64
                };
                push_or_drop(p, &mut p_len, &mut e, c);
            }
        }
        mul_acc(q, &mut q_len, u);
    }
    (buf_len(&p[..p_len]), q_len, e, pn)
}

fn hyper_leaf_terms<S: WideHyperSeries, const WIDE: bool>(
    a: u64,
    b: u64,
    shift: u64,
    need_r: bool,
    p: &mut [u64],
    q: &mut [u64],
    r: &mut [u64],
) -> (usize, usize, usize, u64, bool) {
    (q[0], r[0]) = (1, 1);
    let (mut p_len, mut q_len, mut r_len, mut e, mut pn) = (0, 1, 1, 0, false);
    let mut n = a;
    while n < b {
        let ni = n as u128;
        debug_assert!(S::SIGNED || !S::neg(ni), "negative terms need SIGNED");
        let mut wn = S::SIGNED && S::neg(ni);
        let (mut u, mut v, mut w, mut j) = (
            S::q(ni),
            if n + 1 < b || need_r { S::r(ni) } else { 0 },
            S::p(ni),
            1u64,
        );
        n += 1;
        if !WIDE {
            let (mut u64, mut v64, mut w64) = (u as u64, v as u64, w as u64);
            while shift < 64 && n < b {
                let m = n as u128;
                debug_assert!(S::SIGNED || !S::neg(m), "negative terms need SIGNED");
                let term = v64 as u128 * (S::p(m) as u64) as u128;
                let rm = if n + 1 < b || need_r {
                    S::r(m) as u64
                } else {
                    1
                };
                let Some((nu, nv, nw, sign)) = pack_step(
                    (u64, v64, w64, wn),
                    (S::q(m) as u64, rm, term, S::neg(m)),
                    shift,
                    S::SIGNED,
                ) else {
                    break;
                };
                (u64, v64, w64, wn, j) = (nu, nv, nw, sign, j + 1);
                n += 1;
            }
            (u, v, w) = (u64 as u128, v64 as u128, w64 as u128);
        }
        if p_len == 0 {
            e = 0;
        }
        if WIDE {
            mul_shl_wide(p, &mut p_len, &mut e, u, shift);
        } else {
            mul_shl(p, &mut p_len, &mut e, u as u64, shift * j, 0);
        }
        if r_len != 0 {
            if WIDE {
                make_room(p, &mut p_len, &mut e, bits(&r[..r_len]) + bit_len128(w));
                add_term_wide(
                    p,
                    (&mut p_len, &mut e, &mut pn),
                    (&r[..r_len], 0),
                    w,
                    wn,
                    S::SIGNED,
                );
            } else {
                if e % 64 != 0 {
                    make_room(p, &mut p_len, &mut e, bits(&r[..r_len]) + bit_len(w as u64));
                }
                let rs = (&r[..r_len], -(e as i64));
                add_term(p, &mut p_len, &mut e, &mut pn, rs, w as u64, wn, S::SIGNED);
            }
            if n < b || need_r {
                // BUG-SERIES-03: v == 0 clears and trims r_len to 0 (handled inside mul_acc).
                mul_acc(r, &mut r_len, v);
            }
        }
        mul_acc(q, &mut q_len, u);
    }
    (buf_len(&p[..p_len]), q_len, r_len, e, pn)
}

// The x != 1 leaf, one term per step, with Q into q. t_mul(t, x, et, e, out) puts
// t x 2^et in out as (len, exponent), keeping at least its bits from P's exponent e up.
// A WIDE leaf's q may need 128 bits.
fn hyper_x_leaf_terms<'t, S: WideHyperSeries, const WIDE: bool>(
    a: u64,
    b: u64,
    (shift, x, need_r): (u64, &[u64], bool),
    p: &mut [u64],
    q: &mut [u64],
    mut t: &'t mut [u64],
    mut tmp: &'t mut [u64],
    t_mul: impl Fn(&[u64], &[u64], u64, u64, &mut [u64]) -> (usize, u64),
) -> (usize, usize, u64, &'t [u64], u64, bool) {
    t[0] = 1;
    let (mut p_len, mut e, mut t_len, mut et, mut pn) = (0, 0, 1, 0, false);
    for n in (a..b).map(u128::from) {
        debug_assert!(S::SIGNED || !S::neg(n), "negative terms need SIGNED");
        if p_len == 0 {
            e = 0;
        }
        if WIDE {
            mul_shl_wide(p, &mut p_len, &mut e, S::q(n), shift);
        } else {
            mul_shl(p, &mut p_len, &mut e, S::q(n) as u64, shift, 0);
        }
        if t_len != 0 {
            let w = S::p(n);
            let top = et + bits(&t[..t_len]) + bits(x) + bit_len128(w);
            make_room(p, &mut p_len, &mut e, top);
            (t_len, et) = t_mul(&t[..t_len], x, et, e, tmp);
            core::mem::swap(&mut t, &mut tmp);
            if t_len != 0 {
                let ts = (&t[..t_len], et as i64);
                add_term_wide(
                    p,
                    (&mut p_len, &mut e, &mut pn),
                    ts,
                    w,
                    S::neg(n),
                    S::SIGNED,
                );
                if n + 1 < b as u128 || need_r {
                    let r = S::r(n);
                    if r == 0 {
                        t_len = 0;
                        et = 0;
                    } else {
                        let c = mul_prim2(&mut t[..t_len], r);
                        push_or_drop2(t, &mut t_len, &mut et, c);
                    }
                }
            }
        }
    }
    let mut q_len = 1;
    q[0] = 1;
    for n in a as u128..b as u128 {
        mul_acc(q, &mut q_len, S::q(n));
    }
    let t: &'t [u64] = t;
    (buf_len(&p[..p_len]), q_len, e, &t[..t_len], et, pn)
}

fn fits_u64(a: u64, b: u64, f: impl Fn(u128) -> u128) -> bool {
    (a..b).all(|n| f(n as u128) >> 64 == 0)
}

#[cfg(feature = "std")]
fn leaf_lens(narrow: bool, terms: usize, words: usize) -> (usize, usize) {
    if narrow {
        (terms + words, terms)
    } else {
        (2 * terms + words + 3, 2 * terms + 1)
    }
}

#[cfg(feature = "std")]
fn mul_exact(a: &[u64], b: &[u64], out: &mut [u64]) -> usize {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let n = a.len() + b.len();
    mul_dyn(a, b, &mut out[..n]);
    buf_len(&out[..n])
}

#[cfg(feature = "std")]
fn product(a: &[u64], b: &[u64]) -> Vec<u64> {
    let mut v = vec![0; a.len() + b.len()];
    let n = mul_exact(a, b, &mut v);
    v.truncate(n);
    v
}

fn bit_len128(x: u128) -> u64 {
    (128 - x.leading_zeros()) as u64
}

fn prod_fits(a: u64, b: u64, f: impl Fn(u128) -> u128, cap: u64) -> bool {
    let mut bits = 0u64;
    for n in a..b {
        bits = bits.saturating_add(bit_len128(f(n as u128)));
        if bits > cap {
            return false;
        }
    }
    true
}

// Static nodes keep each part as m 2^e, m in N limbs and e in bits: exact while it fits N
// limbs, and afterwards its top 64 N bits (P a bit or two fewer, for carries).

#[inline(always)]
const fn uninit_array<const N: usize>() -> [MaybeUninit<u64>; N] {
    // SAFETY: an array of `MaybeUninit<u64>` requires no initialization.
    unsafe { MaybeUninit::<[MaybeUninit<u64>; N]>::uninit().assume_init() }
}

// `shr_bits` on a `MaybeUninit<u64>` buffer whose `..len` prefix is initialized, initializing the
// optional `out[len]` carry slot before exposing `&mut [u64]`. Returns `new_len` with
// `out[..new_len]` initialized.
#[inline(always)]
fn shr_bits_uninit(out: &mut [MaybeUninit<u64>], len: usize, ov: u64, k: u64) -> usize {
    let expose = (len + 1).min(out.len());
    if expose > len {
        out[len].write(0);
    }
    // SAFETY: `out[..len]` was initialized by the caller and `out[len]` was written if `expose > len`.
    shr_bits(unsafe { assume_init_mut(&mut out[..expose]) }, len, ov, k)
}

// a b's limbs from its bit e up, for trimmed a and b, as (len, ov, e') for
// (ov : out[..len]) 2^e' with e' <= e. Its bits from e up must fit N + 1 limbs.
// Initializes `out[..len]`.
fn hi_mul_from<const N: usize>(
    a: &[u64],
    b: &[u64],
    e: u64,
    out: &mut [MaybeUninit<u64>],
) -> (usize, u64, u64) {
    let n = a.len() + b.len();
    let d = ((e / 64) as usize).min(n - 2);
    if n - d <= N + 1 {
        let len = n - d - 1;
        let out_init = init_zero(&mut out[..len]);
        let ov = hi_mul_static::<N>(a, b, out_init);
        return (len, ov, 64 * d as u64);
    }
    // Then a b's top limb is zero, so normalizing the operand with more leading zeros
    // moves the window down a limb.
    let lz = |x: &[u64]| x[x.len() - 1].leading_zeros() as u64;
    let (x, y) = if lz(a) >= lz(b) { (a, b) } else { (b, a) };
    let z = lz(x);
    let d = (((e + z) / 64) as usize).min(n - 2);
    debug_assert!(n - d <= N + 1 && 64 * d as u64 >= z);
    let len = n - d - 1;
    let out_init = init_zero(&mut out[..len]);
    let ov = hi_mul_shifted::<N>(x, y, out_init);
    (len, ov, 64 * d as u64 - z)
}

// hi_mul_static of x << lz(x) and y, with x's copy out of the caller's frame.
#[cold]
#[inline(never)]
fn hi_mul_shifted<const N: usize>(x: &[u64], y: &[u64], out: &mut [u64]) -> u64 {
    let mut s = StaticScratch::<N>::new();
    let s = init_copy(s.get_uninit(x.len()), x);
    shl_buf(s, x[x.len() - 1].leading_zeros() as u8);
    hi_mul_static::<N>(s, y, out)
}

// a b as (len, e), with its top bit at 64 N - 1 once it doesn't fit N limbs.
// Initializes `out[..len]`.
fn hi_mul_norm<const N: usize>(a: &[u64], b: &[u64], out: &mut [MaybeUninit<u64>]) -> (usize, u64) {
    if a.is_empty() || b.is_empty() {
        return (0, 0);
    }
    let (top, cap) = (bits(a) + bits(b), 64 * N as u64);
    if top <= cap {
        let m = (a.len() + b.len()).min(N);
        let out_init = init_zero(&mut out[..m]);
        let c = mul_static::<N>(a, b, out_init);
        debug_assert_eq!(c, 0);
        return (buf_len(out_init), 0);
    }
    // a b has top or top - 1 bits, so this window holds 64 N of them or more.
    let (len, ov, e) = hi_mul_from::<N>(a, b, top - 1 - cap, out);
    // SAFETY: `hi_mul_from` initialized `out[..len]`.
    let win = if ov != 0 {
        64 * len as u64 + bit_len(ov)
    } else {
        bits(unsafe { assume_init_ref(&out[..len]) })
    };
    (shr_bits_uninit(out, len, ov, win - cap), e + win - cap)
}

// floor(a b 2^(ea - e)) into out[off..off + len] above off zero limbs, returning
// (off, len). It must fit N limbs. Initializes `out[..off + len]`.
fn product_at<const N: usize>(
    a: &[u64],
    b: &[u64],
    ea: u128,
    e: u128,
    out: &mut [MaybeUninit<u64>],
) -> (usize, usize) {
    if a.is_empty() || b.is_empty() {
        return (0, 0);
    }
    if ea >= e {
        let (off, s) = split_sh((ea - e) as u64);
        init_zero(&mut out[..off]);
        let rem = &mut out[off..];
        let m = (a.len() + b.len()).min(rem.len());
        let init_m = (m + usize::from(s != 0)).min(rem.len());
        let rem_init = init_zero(&mut rem[..init_m]);
        let c = mul_static::<N>(a, b, &mut rem_init[..m]);
        debug_assert_eq!(c, 0);
        let bl = buf_len(&rem_init[..m]);
        (off, shl_bits(rem_init, bl, s))
    } else {
        let diff = e - ea;
        if diff >= (bits(a) + bits(b)) as u128 {
            return (0, 0);
        }
        let diff = diff as u64;
        let (len, ov, er) = hi_mul_from::<N>(a, b, diff, out);
        (0, shr_bits_uninit(out, len, ov, diff - er))
    }
}

// Tight upper bounds on exact `(p_cap, q_cap)` for a static leaf of `terms >= 1` terms,
// clamped to `cap`. When `p_cap < cap`, exact P fits without dropping bits (`e == 0`).
fn static_leaf_caps(narrow: bool, terms: u64, shift: u64, cap: usize) -> (usize, usize) {
    let t = usize::try_from(terms).unwrap_or(cap).min(cap);
    let words = shift
        .saturating_mul(terms - 1)
        .saturating_add(bit_len(terms))
        .div_ceil(64)
        .max(1);
    let words = usize::try_from(words).unwrap_or(cap).min(cap);
    let (pl, ql) = if narrow {
        (t.saturating_add(words).saturating_add(1), t.max(1))
    } else {
        (
            t.saturating_mul(2).saturating_add(words).saturating_add(4),
            t.saturating_mul(2).saturating_add(1),
        )
    };
    (pl.min(cap), ql.min(cap))
}

// One past the top bit a b 2^e can have, or 0 when it's zero.
fn term_top(a: &[u64], b: &[u64], e: u128) -> u128 {
    if a.is_empty() || b.is_empty() {
        0
    } else {
        e.saturating_add(bits(a) as u128)
            .saturating_add(bits(b) as u128)
    }
}

// A merge's P = T + U exponent, from its terms' exponents and top bits (0 for a zero term),
// before either product. P is exact while it fits N limbs, and otherwise keeps its top 64 N
// bits less up to two: a carry, and a product's top bit known only within one.
fn p_exponent<const N: usize>(ta: u128, ea: u128, tu: u128, eu: u128, same: bool) -> u128 {
    let low = |top: u128, e: u128| if top == 0 { u128::MAX } else { e };
    let low = low(ta, ea).min(low(tu, eu));
    if low == u128::MAX {
        return 0;
    }
    low.max(
        ta.max(tu)
            .saturating_add(same as u128)
            .saturating_sub(64 * N as u128),
    )
}

fn sub_u128_to_i128(a: u128, b: u128) -> i128 {
    if a >= b {
        (a - b).min(i128::MAX as u128) as i128
    } else {
        -((b - a).min(i128::MAX as u128) as i128)
    }
}

// A static binary-splitting node's P 2^ep, Q 2^eq (exponents in bits), and P's sign.
// Storage invariant: `p[..p_len]` and `q[..q_len]` are initialized; tails are uninitialized.
// Canonical invariant (BUG-SERIES-01): `p_len == 0 => ep == 0`.
// Kept private so `p`/`q` storage is isolated in one type.
struct StaticPQ<const N: usize> {
    p: [MaybeUninit<u64>; N],
    p_len: usize,
    ep: u128,
    q: [MaybeUninit<u64>; N],
    q_len: usize,
    eq: u128,
    neg: bool,
}

impl<const N: usize> Clone for StaticPQ<N> {
    fn clone(&self) -> Self {
        let mut p = uninit_array::<N>();
        let mut q = uninit_array::<N>();
        init_copy(&mut p[..self.p_len], self.p_slice());
        init_copy(&mut q[..self.q_len], self.q_slice());
        StaticPQ {
            p,
            p_len: self.p_len,
            ep: self.ep,
            q,
            q_len: self.q_len,
            eq: self.eq,
            neg: self.neg,
        }
    }
}

impl<const N: usize> fmt::Debug for StaticPQ<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaticPQ")
            .field("p", &self.p_slice())
            .field("p_len", &self.p_len)
            .field("ep", &self.ep)
            .field("q", &self.q_slice())
            .field("q_len", &self.q_len)
            .field("eq", &self.eq)
            .field("neg", &self.neg)
            .finish()
    }
}

impl<const N: usize> StaticPQ<N> {
    #[inline(always)]
    const fn uninit() -> Self {
        StaticPQ {
            p: uninit_array::<N>(),
            p_len: 0,
            ep: 0,
            q: uninit_array::<N>(),
            q_len: 0,
            eq: 0,
            neg: false,
        }
    }

    #[inline(always)]
    fn p_slice(&self) -> &[u64] {
        // SAFETY: `self.p[..self.p_len]` is always initialized.
        unsafe { assume_init_ref(&self.p[..self.p_len]) }
    }

    #[inline(always)]
    fn q_slice(&self) -> &[u64] {
        // SAFETY: `self.q[..self.q_len]` is always initialized.
        unsafe { assume_init_ref(&self.q[..self.q_len]) }
    }

    // Records leaf lengths/exponents/sign while enforcing canonical `p_len == 0 => ep == 0`.
    // Caller must have initialized `self.p[..p_len]` and `self.q[..q_len]`.
    fn set_leaf(&mut self, p_len: usize, ep: u128, q_len: usize, neg: bool) {
        self.p_len = p_len;
        self.ep = if p_len == 0 { 0 } else { ep };
        self.q_len = q_len;
        self.eq = 0;
        self.neg = neg;
    }

    fn shift_for(&self, shift: u64, terms: u64, zeros: usize) -> i128 {
        let total = (shift as u128 * terms as u128).saturating_add(self.eq);
        sub_u128_to_i128(total, self.ep.saturating_add(64u128 * zeros as u128))
    }

    // (P, Q, shift) with S = P / (Q 2^shift).
    fn ratio(&self, shift: u64, terms: u64) -> (&[u64], &[u64], i64) {
        let shift = self
            .shift_for(shift, terms, 0)
            .clamp(i64::MIN as i128, i64::MAX as i128) as i64;
        (self.p_slice(), self.q_slice(), shift)
    }

    fn is_neg(&self, signed: bool) -> bool {
        signed && self.neg && self.p_len != 0
    }
}

fn static_finalize<const N: usize>(
    pq: &StaticPQ<N>,
    shift: u64,
    terms: u64,
    zeros: usize,
    signed: bool,
    out: &mut [u64],
) -> bool {
    let len = out.len();
    assert!(len + 2 <= N, "finalize output needs out.len() + 2 <= N");
    let sh = pq.shift_for(shift, terms, zeros);
    if pq.p_len == 0 || len == 0 || sh > 64 * (pq.p_len + len + 1) as i128 {
        out.fill(0);
    } else {
        debug_assert!(sh >= i64::MIN as i128 && sh <= i64::MAX as i128);
        ratio_to_fraction_static::<N>(pq.p_slice(), pq.q_slice(), sh as i64, out);
    }
    pq.is_neg(signed)
}

enum MergeU<'a> {
    LeftQ,
    RightP,
    RightFactor(&'a [u64], u128),
}

struct MergedMeta {
    p_len: usize,
    ep: u128,
    q_len: usize,
    eq: u128,
    neg: bool,
}

// Merges two static nodes' (P, Q) in place without zero-filling `[0; N]`:
// - LeftQ (BBP):             P = lp rq 2^sh + lq rp, Q = lq rq
// - RightP (Engel):          P = lp rq 2^sh + rp,    Q = lq rq
// - RightFactor(lr, ler):    P = lp rq 2^sh + rp lr, Q = lq rq
// Initializes and writes merged `P` into `p_out[..m.p_len]`, merged `Q` into `r.p[..m.q_len]`,
// and leaves `l.p` spare so `StaticNodeHyper::merge` reuses it for `R`.
// Enforces canonical `p_len == 0 => ep == 0` (BUG-SERIES-01).
fn static_merge_pq<const N: usize>(
    l: &mut StaticPQ<N>,
    r: &mut StaticPQ<N>,
    sh: u128,
    u_kind: MergeU<'_>,
    signed: bool,
    p_out: &mut [MaybeUninit<u64>; N],
) -> MergedMeta {
    const { assert!(N >= 2) };
    let ea = l.ep.saturating_add(r.eq).saturating_add(sh);
    let ta = term_top(l.p_slice(), r.q_slice(), ea);
    let (eu, tu) = match u_kind {
        MergeU::LeftQ => {
            let eu = l.eq.saturating_add(r.ep);
            (eu, term_top(l.q_slice(), r.p_slice(), eu))
        }
        MergeU::RightP => {
            let tu = if r.p_len == 0 {
                0
            } else {
                r.ep.saturating_add(bits(r.p_slice()) as u128)
            };
            (r.ep, tu)
        }
        MergeU::RightFactor(lr, ler) => {
            let eu = r.ep.saturating_add(ler);
            (eu, term_top(r.p_slice(), lr, eu))
        }
    };
    let ep = p_exponent::<N>(ta, ea, tu, eu, !signed || l.neg == r.neg);

    let (off, n) = product_at::<N>(l.p_slice(), r.q_slice(), ea, ep, p_out);
    let t_init = off + n;
    let (p_len, neg) = match u_kind {
        MergeU::RightP => {
            // rp moves to P's exponent in place, dropping its bits below it.
            let (uo, un) = if r.p_len == 0 {
                (0, 0)
            } else if r.ep >= ep {
                let (off, s) = split_sh((r.ep - ep) as u64);
                let expose_r = (r.p_len + usize::from(s != 0)).min(N);
                if expose_r > r.p_len {
                    r.p[r.p_len].write(0);
                }
                // SAFETY: `r.p[..r.p_len]` is initialized, and `r.p[r.p_len]` was written if needed.
                let rp = unsafe { assume_init_mut(&mut r.p[..expose_r]) };
                (off, shl_bits(rp, r.p_len, s))
            } else if ep - r.ep >= bits(r.p_slice()) as u128 {
                (0, 0)
            } else {
                // SAFETY: `r.p[..r.p_len]` is initialized; `shr_bits` with `ov == 0` stays in `..r.p_len`.
                let rp = unsafe { assume_init_mut(&mut r.p[..r.p_len]) };
                (0, shr_bits(rp, r.p_len, 0, (ep - r.ep) as u64))
            };
            let new_len = t_init.max(uo + un);
            let expose_p = (new_len + 1).min(N);
            if expose_p > t_init {
                init_zero(&mut p_out[t_init..expose_p]);
            }
            // SAFETY: `p_out[..t_init]` was initialized by `product_at`, `p_out[t_init..expose_p]`
            // was zero-initialized above, and `r.p[..un]` is initialized.
            p_sum(
                unsafe { assume_init_mut(&mut p_out[..expose_p]) },
                t_init,
                (uo, unsafe { assume_init_ref(&r.p[..un]) }),
                (l.neg, r.neg),
                ta == 0,
                signed,
            )
        }
        MergeU::LeftQ | MergeU::RightFactor(_, _) => {
            let (uo, un) = match u_kind {
                MergeU::LeftQ => {
                    // SAFETY: `l.q[..l.q_len]` and `r.p[..r.p_len]` are initialized and disjoint from `l.p`.
                    let lq = unsafe { assume_init_ref(&l.q[..l.q_len]) };
                    let rp = unsafe { assume_init_ref(&r.p[..r.p_len]) };
                    product_at::<N>(lq, rp, eu, ep, &mut l.p)
                }
                MergeU::RightFactor(lr, _) => {
                    // SAFETY: `r.p[..r.p_len]` is initialized.
                    let rp = unsafe { assume_init_ref(&r.p[..r.p_len]) };
                    product_at::<N>(rp, lr, eu, ep, &mut l.p)
                }
                MergeU::RightP => unreachable!(),
            };
            let new_len = t_init.max(uo + un);
            let expose_p = (new_len + 1).min(N);
            if expose_p > t_init {
                init_zero(&mut p_out[t_init..expose_p]);
            }
            // SAFETY: `p_out[..t_init]` initialized by `product_at`, `p_out[t_init..expose_p]`
            // zero-initialized above, and `l.p[..uo + un]` initialized by `product_at` above.
            p_sum(
                unsafe { assume_init_mut(&mut p_out[..expose_p]) },
                t_init,
                (uo, unsafe { assume_init_ref(&l.p[uo..uo + un]) }),
                (l.neg, r.neg),
                ta == 0,
                signed,
            )
        }
    };
    // SAFETY: `l.q[..l.q_len]` and `r.q[..r.q_len]` are initialized and disjoint from `r.p`.
    let (q_len, e) = hi_mul_norm::<N>(
        unsafe { assume_init_ref(&l.q[..l.q_len]) },
        unsafe { assume_init_ref(&r.q[..r.q_len]) },
        &mut r.p,
    );
    MergedMeta {
        p_len,
        ep: if p_len == 0 { 0 } else { ep },
        q_len,
        eq: l.eq.saturating_add(r.eq).saturating_add(e as u128),
        neg,
    }
}

// P = T + U, with T in p[..len] (zero when t_zero) and U at limb offset off, each with
// its sign. Returns P's length and sign.
fn p_sum(
    p: &mut [u64],
    len: usize,
    (off, us): (usize, &[u64]),
    (tn, un): (bool, bool),
    t_zero: bool,
    signed: bool,
) -> (usize, bool) {
    let mut neg = if t_zero { un } else { tn };
    let mut len = len.max(off + us.len());
    let c = if signed && neg != un {
        sub_mul_flip(p, &mut len, off, us, 1, &mut neg)
    } else {
        add_buf(&mut p[off..len], us) as u64
    };
    push(p, &mut len, c);
    (buf_len(&p[..len]), neg)
}

// out = floor(p * 2^(64 out.len() - shift) / q) up to truncation error. Only the top
// out.len() + 2 limbs of p and q reach out, so the division is sized by out. When
// discarded low limbs of q are nonzero, q's kept prefix is rounded up by 1 so
// q_up * B^kq > Q and p_trunc / q_up < 1 is guaranteed for every exact P / (Q 2^shift) < 1.
#[cfg(feature = "std")]
pub fn ratio_to_fraction_dyn(p: &[u64], q: &[u64], shift: i64, out: &mut [u64]) {
    let len = out.len();
    out.fill(0);
    if p.is_empty() || len == 0 {
        return;
    }

    let keep = len + 2;
    let (kp, kq) = (p.len().saturating_sub(keep), q.len().saturating_sub(keep));
    let round_up = kq > 0 && q[..kq].iter().any(|&l| l != 0);
    let (p, q_trunc) = (&p[kp..], &q[kq..]);
    let e = 64 * (len + kp) as i128 - 64 * kq as i128 - shift as i128;

    let n_need = if e >= 0 {
        let (w, _) = split_sh(e as u64);
        w + p.len() + 1
    } else {
        let abs_e = e.unsigned_abs();
        if abs_e >= 64 * p.len() as u128 {
            return;
        }
        let (w, _) = split_sh(abs_e as u64);
        p.len() - w
    };
    let q_need = if round_up { keep + 1 } else { 0 };

    let mut scratch = DynScratch::acquire_for(n_need + q_need);
    let [n_buf, q_buf] = scratch.get_splits_init([n_need, q_need]);
    let n: &[u64] = if e >= 0 {
        let (w, v) = split_sh(e as u64);
        n_buf[..w].fill(0);
        let hi = &mut n_buf[w..w + p.len()];
        hi.copy_from_slice(p);
        let carry = shl_buf(hi, v);
        n_buf[w + p.len()] = carry;
        &*n_buf
    } else {
        let (w, v) = split_sh(e.unsigned_abs() as u64);
        n_buf.copy_from_slice(&p[w..]);
        shr_buf(n_buf, v);
        &*n_buf
    };
    let q_div: &[u64] = if round_up {
        let lo = &mut q_buf[..keep];
        lo.copy_from_slice(q_trunc);
        if inc_buf(lo) {
            q_buf[keep] = 1;
            &*q_buf
        } else {
            &q_buf[..keep]
        }
    } else {
        q_trunc
    };
    let n = &n[..buf_len(n)];
    debug_assert!(n.len() <= q_div.len() + len, "finalize expects S < 1");
    let top = div_dyn(n, q_div, out);
    debug_assert_eq!(top, 0, "finalize expects S < 1");
}

// ratio_to_fraction_dyn without its 2 out.len()-limb numerator, which wouldn't fit N:
// p times a (len + 2)-limb reciprocal of q, whose error costs out under one ulp.
// `rcp_static` reads at most `len + 3` top limbs of q; when discarded low limbs are nonzero,
// rounding that prefix up into `y_raw` (before `hi_mul_static` uses it) keeps q_up * B^kq > Q.
// Under NR (`len + 2 >= static_rcp_knuth_nr`), `rcp_static` can overshoot `floor(B^(D+R-1)/q_up)`
// by 1 ulp of `x` (< 2^-64 ulp of `out`); decrementing `x` by 1 guarantees `x <= floor(...) <= B^(D+R-1)/Q`
// so `y < B^(len + 1)` holds for every exact `S < 1`.
pub fn ratio_to_fraction_static<const N: usize>(p: &[u64], q: &[u64], shift: i64, out: &mut [u64]) {
    let len = out.len();
    assert!(len + 2 <= N, "finalize output needs out.len() + 2 <= N");
    out.fill(0);
    if p.is_empty() || len == 0 {
        return;
    }

    let keep = len + 3;
    let kq = q.len().saturating_sub(keep);
    let round_up = kq > 0 && q[..kq].iter().any(|&l| l != 0);
    let y_need = if round_up { keep + 1 } else { len + 2 };
    let mut scratch = StaticScratch::<N, 2>::new();
    let [x_raw, y_raw] = scratch.get_splits_uninit([len + 2, y_need]);
    let x = init_zero(x_raw);
    let (q_eff_len, q_div_len) = if round_up {
        let lo = init_copy(&mut y_raw[..keep], &q[kq..]);
        if inc_buf(lo) {
            y_raw[keep].write(1);
            (kq + keep + 1, keep + 1)
        } else {
            (kq + keep, keep)
        }
    } else {
        (q.len(), 0)
    };
    if q_div_len != 0 {
        // SAFETY: `y_raw[..q_div_len]` was initialized above.
        rcp_static::<N>(unsafe { assume_init_ref(&y_raw[..q_div_len]) }, x);
    } else {
        rcp_static::<N>(q, x);
    }
    if x.len() >= k::div::static_rcp_knuth_nr() {
        dec_buf(x);
    }
    let bits = 64 * (q_eff_len + x.len() - 1 - len) as i128 + shift as i128;
    // At w = 1 the window below is the whole product, exactly.
    debug_assert!(bits >= 64, "finalize needs w >= 1 whole limb");
    let full = p.len() + x.len();
    if bits >= 64 * full as i128 {
        return;
    }
    let (w, v) = split_sh(bits as u64);

    // y = p x / 2^(64 (w - 1)), with hi_mul's overflow on top, zero once y has len + 2
    // limbs below it.
    let core = full - w;
    debug_assert!(core <= len + 2, "finalize expects S < 1");
    let y = if core < len + 2 {
        let y_core = init_zero(&mut y_raw[..core]);
        let top = hi_mul_static::<N>(p, x, y_core);
        y_raw[core].write(top);
        // SAFETY: `y_raw[..core]` was initialized by `init_zero` and `y_raw[core]` was written.
        unsafe { assume_init_mut(&mut y_raw[..=core]) }
    } else {
        let y_core = init_zero(&mut y_raw[..core]);
        let top = hi_mul_static::<N>(p, x, y_core);
        debug_assert_eq!(top, 0, "finalize expects S < 1");
        y_core
    };
    shr_buf(y, v);
    let y = &y[1..];
    let n = y.len().min(len);
    out[..n].copy_from_slice(&y[..n]);
    debug_assert!(y[n..].iter().all(|&l| l == 0), "finalize expects S < 1");
}

// Limbs of t terms that each add about coef_bits + shift bits.
#[inline(always)]
fn limbs_from_bits(t: u64, coef_bits: u64, shift: u64) -> u64 {
    t.saturating_mul(coef_bits.saturating_add(shift))
        .div_ceil(64)
}

// Limbs of b - a terms that each add about bits(f(midpoint)) + shift bits.
fn est_limbs(a: u64, b: u64, f: impl Fn(u128) -> u128, shift: u64) -> u64 {
    let t = b - a;
    limbs_from_bits(t, bit_len128(f((a + t / 2) as u128)), shift)
}

// A BBP or Engel leaf kernel: (a, b, shift, p, q) -> (P's length, Q's, P's exponent, sign).
type LeafKernel = fn(u64, u64, u64, &mut [u64], &mut [u64]) -> (usize, usize, u64, bool);

// A dynamic BBP or Engel leaf's exact P and Q, and P's sign.
#[cfg(feature = "std")]
fn dyn_leaf(a: u64, b: u64, shift: u64, narrow: bool, k: LeafKernel) -> (Vec<u64>, Vec<u64>, bool) {
    let words = split_sh(shift * (b - a)).0 + 1;
    let (pl, ql) = leaf_lens(narrow, (b - a) as usize, words);
    let (mut p, mut q) = (vec![0; pl], vec![0; ql]);
    let (p_len, q_len, e, neg) = k(a, b, shift, &mut p, &mut q);
    debug_assert_eq!(e, 0);
    p.truncate(p_len);
    q.truncate(q_len);
    (p, q, neg)
}

// A dynamic merge past the batch dispatcher's floor is one call of it, P's two products fused
// in one output beside Q (and Hyper's R): an inverse transform for P where its products apart
// take two, and no sum by hand. Under the floor (`merge_floored`) a merge multiplies and sums on
// its own (`dyn_merge_own`): the dispatcher's entry would cost more than it could save there.
//
// Each family's forms, with the terms they hold, which the floor reads.

// BBP's P = lp rq 2^sh + lq rp and Q = lq rq of [lp, lq, rp, rq], the P terms' signs given.
#[cfg(feature = "std")]
pub(crate) const BBP_TERMS: usize = 3;
#[cfg(feature = "std")]
pub(crate) fn bbp_forms(sh: u64, (ln, rn): (bool, bool)) -> [Form<4>; 2] {
    [
        Form::zero()
            .with::<0, 3>(Coef { sh, neg: ln })
            .with::<1, 2>(Coef { sh: 0, neg: rn }),
        Form::zero().with::<1, 3>(Coef::ONE),
    ]
}

// Engel's lp rq 2^sh and Q = lq rq of [lp, lq, rq]: its P adds rp, which is no product.
#[cfg(feature = "std")]
pub(crate) const ENGEL_TERMS: usize = 2;
#[cfg(feature = "std")]
pub(crate) fn engel_forms(sh: u64) -> [Form<3>; 2] {
    [
        Form::zero().with::<0, 2>(Coef { sh, neg: false }),
        Form::zero().with::<1, 2>(Coef::ONE),
    ]
}

// Hyper's P = lp rq 2^sh + rp lr, Q = lq rq and R = lr rr of [lp, lq, lr, rp, rq, rr].
#[cfg(feature = "std")]
pub(crate) const HYPER_TERMS: usize = 4;
#[cfg(feature = "std")]
pub(crate) fn hyper_forms(sh: u64, (ln, rn): (bool, bool)) -> [Form<6>; 3] {
    [
        Form::zero()
            .with::<0, 4>(Coef { sh, neg: ln })
            .with::<2, 3>(Coef { sh: 0, neg: rn }),
        Form::zero().with::<1, 4>(Coef::ONE),
        Form::zero().with::<2, 5>(Coef::ONE),
    ]
}

// Hyper's P and Q of [lp, lq, lr, rp, rq], for a right child that ends the sum and has no R.
#[cfg(feature = "std")]
pub(crate) const HYPER_LAST_TERMS: usize = 3;
#[cfg(feature = "std")]
pub(crate) fn hyper_last_forms(sh: u64, (ln, rn): (bool, bool)) -> [Form<5>; 2] {
    [
        Form::zero()
            .with::<0, 4>(Coef { sh, neg: ln })
            .with::<2, 3>(Coef { sh: 0, neg: rn }),
        Form::zero().with::<1, 4>(Coef::ONE),
    ]
}

// Whether a merge of these parts into `outs` outputs, `terms` products in all, is under the batch
// dispatcher's floor: by the parts' lengths alone.
#[cfg(feature = "std")]
fn merge_floored<const I: usize>(parts: &[&[u64]; I], terms: usize, outs: usize) -> bool {
    let longest = parts.iter().map(|x| x.len()).max().unwrap_or(0);
    batch_floored(longest, terms, I + outs)
}

// A merge's forms on the batch dispatcher: each output exact, in a buffer of its full length,
// trimmed, and its sign.
#[cfg(feature = "std")]
fn merge_batch<const I: usize, const O: usize>(
    parts: [&[u64]; I],
    forms: &[Form<I>; O],
) -> ([Vec<u64>; O], [bool; O]) {
    let mut bufs = batch_out_lens(&parts, forms).map(|n| vec![0; n]);
    let signs = batch_mul_dyn(parts, forms, bufs.each_mut().map(|v| &mut v[..]));
    bufs.iter_mut().for_each(trim_lz);
    (bufs, signs)
}

// A dynamic merge's exact P = lp rq 2^sh + u and Q = lq rq, and P's sign, for a u that is no
// product of this merge's (Engel's rp): its two products read rq, and go to the batch dispatcher
// past its floor.
#[cfg(feature = "std")]
fn dyn_merge(
    (lp, lq, ln): (&[u64], &[u64], bool),
    (u, rq, un): (&[u64], &[u64], bool),
    sh: u64,
    signed: bool,
) -> (Vec<u64>, Vec<u64>, bool) {
    let parts = [lp, lq, rq];
    if merge_floored(&parts, ENGEL_TERMS, 2) {
        return dyn_merge_own((lp, lq, ln), (u, rq, un), sh, signed);
    }
    let forms = engel_forms(sh);
    let [tl, ql] = batch_out_lens(&parts, &forms);
    // A spare limb past the longer of t 2^sh and u, for their sum.
    let (mut p, mut q) = (vec![0; tl.max(u.len()) + 1], vec![0; ql]);
    batch_mul_dyn(parts, &forms, [&mut p, &mut q]);
    trim_lz(&mut q);
    let (p, neg) = dyn_p(p, None, u, (ln, un), signed);
    (p, q, neg)
}

// A merge under the batch dispatcher's floor: P = lp rq 2^sh + u and Q = lq rq, each product its
// own and P summed here.
#[cfg(feature = "std")]
fn dyn_merge_own(
    (lp, lq, ln): (&[u64], &[u64], bool),
    (u, rq, un): (&[u64], &[u64], bool),
    sh: u64,
    signed: bool,
) -> (Vec<u64>, Vec<u64>, bool) {
    if lp.is_empty() || rq.is_empty() {
        let q = product(lq, rq);
        let p = u[..buf_len(u)].to_vec();
        let neg = signed && un && !p.is_empty();
        return (p, q, neg);
    }
    let (sl, _) = split_sh(sh);
    let pl = lp.len() + rq.len();
    let mut p = vec![0; (sl + pl + 1).max(u.len()) + 1];
    mul_dyn(lp, rq, &mut p[sl..sl + pl]);
    let q = product(lq, rq);
    let (p, neg) = dyn_p(p, Some((pl, sh)), u, (ln, un), signed);
    (p, q, neg)
}

// A merge's P = t 2^sh + u (`shift = Some((tl, sh))` finishes shifting `tl` limbs of t at
// limb `sh / 64` in `p`, `None` when `p` is already shifted), and its sign.
#[cfg(feature = "std")]
fn dyn_p(
    mut p: Vec<u64>,
    shift: Option<(usize, u64)>,
    u: &[u64],
    signs: (bool, bool),
    signed: bool,
) -> (Vec<u64>, bool) {
    if let Some((tl, sh)) = shift {
        let (sl, sb) = split_sh(sh);
        p[sl + tl] = shl_buf(&mut p[sl..sl + tl], sb);
    }
    let n = p.len();
    let (len, neg) = p_sum(&mut p, n, (0, u), signs, false, signed);
    p.truncate(len);
    (p, neg)
}

// A dynamic node's S = P / (Q 2^bits) into out, and whether it's negative.
#[cfg(feature = "std")]
fn dyn_finalize(p: &[u64], q: &[u64], neg: bool, bits: u64, zeros: usize, out: &mut [u64]) -> bool {
    ratio_to_fraction_dyn(p, q, bits as i64 - 64 * zeros as i64, out);
    neg && !p.is_empty()
}

pub trait Node: Sized {
    type Ctx;
    // A tree splits [a, b) while it has more than leaf_terms() terms and an estimated
    // leaf_limbs() limbs or more: the knobs `bin_split.<dyn|static>_<kind>_leaf_*`.
    fn leaf_limbs() -> u64;
    fn leaf_terms() -> u64 {
        1
    }
    // The two halves of a split of `terms` terms and `limbs` estimated limbs: in turn, on the
    // thread the tree is built on. A static node's, which names no pool; a dynamic node builds
    // them side by side where its cutoffs say (`pool_fork`).
    fn fork<L, R>(cut: &SplitCutoffs, limbs: u64, terms: u64, l: L, r: R) -> (Self, Self)
    where
        Self: Send,
        L: FnOnce() -> Self + Send,
        R: FnOnce() -> Self + Send,
    {
        let _ = (cut, limbs, terms);
        (l(), r())
    }
    // Estimated limbs of the largest part of the node [a, b). It only shapes the tree.
    fn limbs(ctx: &Self::Ctx, a: u64, b: u64) -> u64;
    // The terms [a, b) this node sums.
    fn range(&self) -> (u64, u64);
    fn merge(ctx: &Self::Ctx, l: Self, r: Self) -> Self;
    fn leaf(ctx: &Self::Ctx, a: u64, b: u64, last: bool) -> Self;
    // out <- S 2^(64 (out.len() + zeros)), skipping S's top zeros limbs, which the
    // caller knows are zero. Returns whether S is negative.
    fn finalize(&self, ctx: &Self::Ctx, zeros: usize, out: &mut [u64]) -> bool;
}

// Where a tree stops splitting, and from what size a tree of dynamic nodes (`pool_fork`) builds
// a split's halves in parallel (on a pool of two or more threads): a tree's knobs, read once
// and passed down it. A static tree reads the first two alone.
// A split started at a caller's top level, from outside the pool, has to wake it, about 14 us on
// the M1, so there it also needs `par_work` of limbs times terms: a 2-term tree at 1024 limbs
// took 15.8 us split against 2.1 us serial. Nested in a section the limb gate alone decides, as
// it was tuned through exp and ln, whose chunks build their trees there. A member of the pool
// (set_threads) pays no wake at its top level, and is held to the same gate (in_section).
#[derive(Debug, Clone, Copy)]
pub struct SplitCutoffs {
    pub leaf_limbs: u64,
    pub leaf_terms: u64,
    pub par_limbs: u64,
    pub par_work: u64,
}

impl SplitCutoffs {
    pub fn of<N: Node>() -> Self {
        SplitCutoffs {
            leaf_limbs: N::leaf_limbs(),
            leaf_terms: N::leaf_terms(),
            par_limbs: k::bin_split::dyn_par(),
            par_work: k::bin_split::dyn_par_work(),
        }
    }

    // Whether a node of `limbs` estimated limbs over `terms` terms builds its halves in parallel.
    #[cfg(feature = "std")]
    fn splits(&self, limbs: u64, terms: u64) -> bool {
        limbs >= self.par_limbs
            && pool_width() > 1
            && (limbs.saturating_mul(terms) >= self.par_work || in_section())
    }
}

// bin_split_tree with explicit cutoffs, for tests and tuning.
#[doc(hidden)]
pub fn bin_split_tree_at<N>(ctx: &N::Ctx, a: u64, b: u64, last: bool, cut: SplitCutoffs) -> N
where
    N: Node + Send,
    N::Ctx: Sync,
{
    debug_assert!(a < b);
    if b - a <= cut.leaf_terms.max(1) {
        return N::leaf(ctx, a, b, last);
    }
    let limbs = N::limbs(ctx, a, b);
    if limbs < cut.leaf_limbs {
        return N::leaf(ctx, a, b, last);
    }
    let m = a + (b - a) / 2;
    let (l, r) = N::fork(
        &cut,
        limbs,
        b - a,
        || bin_split_tree_at::<N>(ctx, a, m, false, cut),
        || bin_split_tree_at::<N>(ctx, m, b, last, cut),
    );
    N::merge(ctx, l, r)
}

/// A dynamic node's [`Node::fork`]: the halves side by side on the pool where the cutoffs say so
/// (`SplitCutoffs::splits`), in turn otherwise.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn pool_fork<N: Send>(
    cut: &SplitCutoffs,
    limbs: u64,
    terms: u64,
    l: impl FnOnce() -> N + Send,
    r: impl FnOnce() -> N + Send,
) -> (N, N) {
    join2(cut.splits(limbs, terms), l, r)
}

pub fn bin_split_tree<N>(ctx: &N::Ctx, a: u64, b: u64, last: bool) -> N
where
    N: Node + Send,
    N::Ctx: Sync,
{
    bin_split_tree_at::<N>(ctx, a, b, last, SplitCutoffs::of::<N>())
}

pub fn bin_split<N>(ctx: &N::Ctx, a: u64, b: u64) -> N
where
    N: Node + Send,
    N::Ctx: Sync,
{
    bin_split_tree::<N>(ctx, a, b, true)
}

/// Builds or strictly extends a binary-splitting tree in `node` to cover `[start, end)`.
///
/// # Panics
/// - If `start >= end`.
/// - If `node` is `Some(old)` and `old.range().0 >= old.range().1`, `old.range().0 != start`,
///   or `old.range().1 >= end`.
pub fn bin_split_extend<'a, N>(ctx: &N::Ctx, node: &'a mut Option<N>, start: u64, end: u64) -> &'a N
where
    N: Node + Send,
    N::Ctx: Sync,
{
    assert!(start < end, "bin_split_extend requires start < end");
    let s = match node.as_ref() {
        Some(old) => {
            let (old_start, old_end) = old.range();
            assert!(
                old_start < old_end,
                "bin_split_extend cached node has invalid range [{old_start}, {old_end})"
            );
            assert_eq!(
                old_start, start,
                "bin_split_extend requires cached start ({old_start}) == start ({start})"
            );
            assert!(
                old_end < end,
                "bin_split_extend requires cached end ({old_end}) < end ({end})"
            );
            let new = bin_split_tree::<N>(ctx, old_end, end, false);
            let old = node.take().unwrap();
            N::merge(ctx, old, new)
        }
        None => bin_split_tree::<N>(ctx, start, end, false),
    };
    node.insert(s)
}

// Only merges drop bits, so a static leaf too big for N limbs splits itself.
fn split_leaf<T: Node>(ctx: &T::Ctx, a: u64, b: u64, last: bool) -> T {
    let m = a + (b - a) / 2;
    T::merge(ctx, T::leaf(ctx, a, m, false), T::leaf(ctx, m, b, last))
}

// A narrow series trait (u64 coefficients) and its wide twin (u128). Every narrow series is
// a wide one; a type implements one of the two, and calling p or q on a concrete narrow series
// with both in scope needs <T as BBPSeries>::q.
macro_rules! series_traits {
    ($narrow:ident, $wide:ident, $($f:ident),+) => {
        pub trait $narrow {
            const SIGNED: bool = false;
            // The first term's index.
            const START: u64;
            // Some b with |R_n| < 2^-b for the tail R_n from term n, given a per-term decay (2^-k,
            // or |x 2^-k| for Hyper) of at most 2^-s. Any lower bound on -log2 |R_n| is valid (0
            // always is); a tighter one takes fewer terms.
            fn tail_bits(n: u64, s: i64) -> u64;
            $(fn $f(n: u64) -> u64;)+
            fn neg(_: u64) -> bool {
                false
            }
        }

        pub trait $wide {
            const SIGNED: bool = false;
            const START: u64;
            fn tail_bits(n: u64, s: i64) -> u64;
            $(fn $f(n: u128) -> u128;)+
            fn neg(_: u128) -> bool {
                false
            }
        }

        impl<S: $narrow> $wide for S {
            const SIGNED: bool = <S as $narrow>::SIGNED;
            const START: u64 = <S as $narrow>::START;
            fn tail_bits(n: u64, s: i64) -> u64 {
                <S as $narrow>::tail_bits(n, s)
            }
            $(fn $f(n: u128) -> u128 {
                <S as $narrow>::$f(n as u64) as u128
            })+
            fn neg(n: u128) -> bool {
                <S as $narrow>::neg(n as u64)
            }
        }
    };
}

// Common `Node` methods for Shift-context nodes (BBP and Engel), keeping `std` and `core` separate.
macro_rules! impl_shift_node_common {
    (@dyn $node:ident, $leaf_limbs:ident, $kernel:ident) => {
        type Ctx = Shift;
        fn leaf_limbs() -> u64 {
            k::bin_split::$leaf_limbs()
        }
        fn fork<L, R>(cut: &SplitCutoffs, limbs: u64, terms: u64, l: L, r: R) -> (Self, Self)
        where
            L: FnOnce() -> Self + Send,
            R: FnOnce() -> Self + Send,
        {
            pool_fork(cut, limbs, terms, l, r)
        }
        fn range(&self) -> (u64, u64) {
            (self.a, self.b)
        }
        // P, about Q 2^(shift t).
        fn limbs(ctx: &Shift, a: u64, b: u64) -> u64 {
            est_limbs(a, b, S::q, ctx.0)
        }
        fn leaf(ctx: &Shift, a: u64, b: u64, _: bool) -> Self {
            let narrow = fits_u64(a, b, |n| S::p(n) | S::q(n));
            let k: LeafKernel = if narrow {
                $kernel::<S, false>
            } else {
                $kernel::<S, true>
            };
            let (p, q, neg) = dyn_leaf(a, b, ctx.0, narrow, k);
            $node {
                a,
                b,
                p,
                q,
                neg,
                _s: PhantomData,
            }
        }
        fn finalize(&self, ctx: &Shift, zeros: usize, out: &mut [u64]) -> bool {
            let bits = ctx.0 * (self.b - self.a);
            dyn_finalize(&self.p, &self.q, S::SIGNED && self.neg, bits, zeros, out)
        }
    };
    (@static $leaf_limbs:ident) => {
        type Ctx = Shift;
        fn leaf_limbs() -> u64 {
            k::bin_split::$leaf_limbs()
        }
        fn range(&self) -> (u64, u64) {
            (self.a, self.b)
        }
        fn limbs(ctx: &Shift, a: u64, b: u64) -> u64 {
            est_limbs(a, b, S::q, ctx.0).min(N as u64)
        }
        fn finalize(&self, ctx: &Shift, zeros: usize, out: &mut [u64]) -> bool {
            static_finalize(&self.pq, ctx.0, self.b - self.a, zeros, S::SIGNED, out)
        }
    };
}

#[derive(Debug, Clone, Copy)]
pub struct Shift(pub u64);

//$\sum^{N}_{n = 1} (-1)^{\sigma(n)} \; \frac{P(n)}{Q(n)} \; 2^{-kn}$
// Summed from n = START, with term n weighted 2^(-k (n - START + 1)).
series_traits!(BBPSeries, WideBBPSeries, p, q);

#[cfg(feature = "std")]
#[derive(Debug, Clone)]
pub struct DynNodeBBP<S: WideBBPSeries> {
    pub a: u64,
    pub b: u64,
    pub p: Vec<u64>,
    pub q: Vec<u64>,
    // P's sign.
    pub neg: bool,
    _s: PhantomData<fn() -> S>,
}

#[cfg(feature = "std")]
impl<S: WideBBPSeries> Node for DynNodeBBP<S> {
    impl_shift_node_common!(@dyn DynNodeBBP, dyn_bbp_leaf_limbs, bbp_leaf_terms);

    // P = lp rq 2^(shift (b - m)) + lq rp, Q = lq rq: one batch, P's two products fused.
    fn merge(ctx: &Shift, l: Self, r: Self) -> Self {
        let sh = ctx.0 * (r.b - r.a);
        let parts = [&l.p[..], &l.q, &r.p, &r.q];
        let (p, q, neg) = if merge_floored(&parts, BBP_TERMS, 2) {
            let u_cap = if l.q.is_empty() || r.p.is_empty() {
                0
            } else {
                l.q.len() + r.p.len()
            };
            let mut scratch = DynScratch::acquire_for(u_cap);
            let u_buf = scratch.get_init(u_cap);
            let u_len = mul_exact(&l.q, &r.p, u_buf);
            dyn_merge_own(
                (&l.p, &l.q, l.neg),
                (&u_buf[..u_len], &r.q, r.neg),
                sh,
                S::SIGNED,
            )
        } else {
            let signs = (S::SIGNED && l.neg, S::SIGNED && r.neg);
            let ([p, q], [neg, _]) = merge_batch(parts, &bbp_forms(sh, signs));
            (p, q, neg)
        };
        DynNodeBBP {
            a: l.a,
            b: r.b,
            p,
            q,
            neg,
            _s: PhantomData,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StaticNodeBBP<const N: usize, S: WideBBPSeries> {
    a: u64,
    b: u64,
    pq: StaticPQ<N>,
    _s: PhantomData<fn() -> S>,
}

impl<const N: usize, S: WideBBPSeries> StaticNodeBBP<N, S> {
    #[inline(never)]
    fn exact_leaf(shift: u64, a: u64, b: u64) -> Self {
        let mut pq = StaticPQ::uninit();
        let narrow = fits_u64(a, b, |n| S::p(n) | S::q(n));
        let (p_cap, q_cap) = static_leaf_caps(narrow, b - a, shift, N);
        let p_init = init_zero(&mut pq.p[..p_cap]);
        let q_init = init_zero(&mut pq.q[..q_cap]);
        let k: LeafKernel = if narrow {
            bbp_leaf_terms::<S, false>
        } else {
            bbp_leaf_terms::<S, true>
        };
        let (p_len, q_len, e, neg) = k(a, b, shift, p_init, q_init);
        debug_assert_eq!(e, 0, "leaf checks that P stays exact");
        pq.set_leaf(p_len, 0, q_len, neg);
        StaticNodeBBP {
            a,
            b,
            pq,
            _s: PhantomData,
        }
    }

    // (P, Q, shift) with S = P / (Q 2^shift).
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn ratio(&self, ctx: &Shift) -> (&[u64], &[u64], i64) {
        self.pq.ratio(ctx.0, self.b - self.a)
    }
}

impl<const N: usize, S: WideBBPSeries> Node for StaticNodeBBP<N, S> {
    impl_shift_node_common!(@static static_bbp_leaf_limbs);

    // A leaf's exact P, at most prod q 2^(shift (t - 1)) t max p, must fit N limbs.
    fn leaf(ctx: &Shift, a: u64, b: u64, last: bool) -> Self {
        let t = b - a;
        let (mut bits, mut p_bits) = (ctx.0.saturating_mul(t - 1).saturating_add(bit_len(t)), 0);
        let mut fits = |n| {
            bits = bits.saturating_add(bit_len128(S::q(n as u128)));
            p_bits = p_bits.max(bit_len128(S::p(n as u128)));
            bits.saturating_add(p_bits) <= 64 * N as u64
        };
        if t > 1 && !(a..b).all(&mut fits) {
            return split_leaf(ctx, a, b, last);
        }
        Self::exact_leaf(ctx.0, a, b)
    }

    // P = lp rq 2^(shift (b - m)) + lq rp, Q = lq rq.
    fn merge(ctx: &Shift, mut l: Self, mut r: Self) -> Self {
        let sh = ctx.0 as u128 * (r.b - r.a) as u128;
        let mut p = uninit_array::<N>();
        let m = static_merge_pq(&mut l.pq, &mut r.pq, sh, MergeU::LeftQ, S::SIGNED, &mut p);
        StaticNodeBBP {
            a: l.a,
            b: r.b,
            pq: StaticPQ {
                p,
                p_len: m.p_len,
                ep: m.ep,
                q: r.pq.p,
                q_len: m.q_len,
                eq: m.eq,
                neg: m.neg,
            },
            _s: PhantomData,
        }
    }
}

//$\sum^{N}_{n=1} (-1)^{\sigma(n)} \; P(n) \prod^{n}_{r=1} \frac{2^{-k}}{Q(r)}$
// Summed from n = START, with the product from r = START.
series_traits!(EngelSeries, WideEngelSeries, p, q);

#[cfg(feature = "std")]
#[derive(Debug, Clone)]
pub struct DynNodeEngel<S: WideEngelSeries> {
    pub(crate) a: u64,
    pub(crate) b: u64,
    pub(crate) p: Vec<u64>,
    pub(crate) q: Vec<u64>,
    // P's sign.
    pub(crate) neg: bool,
    _s: PhantomData<fn() -> S>,
}

#[cfg(feature = "std")]
impl<S: WideEngelSeries> Node for DynNodeEngel<S> {
    impl_shift_node_common!(@dyn DynNodeEngel, dyn_engel_leaf_limbs, engel_leaf_terms);

    // P = lp rq 2^(shift (b - m)) + rp, Q = lq rq.
    fn merge(ctx: &Shift, l: Self, r: Self) -> Self {
        let sh = ctx.0 * (r.b - r.a);
        let (p, q, neg) = dyn_merge((&l.p, &l.q, l.neg), (&r.p, &r.q, r.neg), sh, S::SIGNED);
        DynNodeEngel {
            a: l.a,
            b: r.b,
            p,
            q,
            neg,
            _s: PhantomData,
        }
    }
}

#[derive(Debug, Clone)]
pub struct StaticNodeEngel<const N: usize, S: WideEngelSeries> {
    a: u64,
    b: u64,
    pq: StaticPQ<N>,
    _s: PhantomData<fn() -> S>,
}

impl<const N: usize, S: WideEngelSeries> StaticNodeEngel<N, S> {
    #[inline(never)]
    fn exact_leaf(shift: u64, a: u64, b: u64) -> Self {
        let mut pq = StaticPQ::uninit();
        let narrow = fits_u64(a, b, |n| S::p(n) | S::q(n));
        let (p_cap, q_cap) = static_leaf_caps(narrow, b - a, shift, N);
        let p_init = init_zero(&mut pq.p[..p_cap]);
        let q_init = init_zero(&mut pq.q[..q_cap]);
        let k: LeafKernel = if narrow {
            engel_leaf_terms::<S, false>
        } else {
            engel_leaf_terms::<S, true>
        };
        let (p_len, q_len, ep, neg) = k(a, b, shift, p_init, q_init);
        pq.set_leaf(p_len, ep as u128, q_len, neg);
        StaticNodeEngel {
            a,
            b,
            pq,
            _s: PhantomData,
        }
    }

    // (P, Q, shift) with S = P / (Q 2^shift).
    #[cfg(all(test, feature = "std"))]
    pub(crate) fn ratio(&self, ctx: &Shift) -> (&[u64], &[u64], i64) {
        self.pq.ratio(ctx.0, self.b - self.a)
    }
}

impl<const N: usize, S: WideEngelSeries> Node for StaticNodeEngel<N, S> {
    impl_shift_node_common!(@static static_engel_leaf_limbs);

    // P drops bits on its own, but a leaf's exact Q must fit N limbs and its exponent must
    // stay within a leaf kernel's i64 range.
    fn leaf(ctx: &Shift, a: u64, b: u64, last: bool) -> Self {
        if b - a > 1
            && (ctx.0.saturating_mul(b - a - 1) >= (i64::MAX / 2) as u64
                || !prod_fits(a, b, S::q, 64 * N as u64))
        {
            return split_leaf(ctx, a, b, last);
        }
        Self::exact_leaf(ctx.0, a, b)
    }

    // P = lp rq 2^(shift (b - m)) + rp, Q = lq rq.
    fn merge(ctx: &Shift, mut l: Self, mut r: Self) -> Self {
        let sh = ctx.0 as u128 * (r.b - r.a) as u128;
        let mut p = uninit_array::<N>();
        let m = static_merge_pq(&mut l.pq, &mut r.pq, sh, MergeU::RightP, S::SIGNED, &mut p);
        StaticNodeEngel {
            a: l.a,
            b: r.b,
            pq: StaticPQ {
                p,
                p_len: m.p_len,
                ep: m.ep,
                q: r.pq.p,
                q_len: m.q_len,
                eq: m.eq,
                neg: m.neg,
            },
            _s: PhantomData,
        }
    }
}

//$\sum^{N}_{n=1} (-1)^{\sigma(n)} \; x^{n} \; \frac{P(n)}{R(n)} \; \prod^{n}_{r=1} \frac{R(r)}{Q(r)} \; 2^{-k}$
// Summed from n = START, with x^(n - START + 1) and the product from r = START.
series_traits!(HyperSeries, WideHyperSeries, p, q, r);

#[cfg(feature = "std")]
#[derive(Debug, Clone)]
pub struct DynHyperCtx {
    pub shift: u64,
    // None when x = 1, and x_bits are the bits x^n adds per term.
    x: Option<Vec<u64>>,
    x_bits: u64,
}

#[cfg(feature = "std")]
impl DynHyperCtx {
    pub fn new(x: &[u64], shift: u64) -> Self {
        debug_assert!(
            x.last().is_some_and(|&l| l != 0),
            "x must be trimmed and nonzero"
        );
        DynHyperCtx {
            shift,
            x: (x != [1]).then(|| x.to_vec()),
            x_bits: if x == [1] { 0 } else { bits(x) },
        }
    }

    pub const fn new_shift(shift: u64) -> Self {
        DynHyperCtx {
            shift,
            x: None,
            x_bits: 0,
        }
    }
}

pub struct StaticHyperCtx<const N: usize> {
    shift: u64,
    // Only `limbs[..len]` is initialized when `Some((limbs, len))`.
    x: Option<([MaybeUninit<u64>; N], usize)>,
    x_bits: u64,
}

impl<const N: usize> Clone for StaticHyperCtx<N> {
    fn clone(&self) -> Self {
        let x = self.x_slice().map(|xs| {
            let mut limbs = uninit_array::<N>();
            init_copy(&mut limbs[..xs.len()], xs);
            (limbs, xs.len())
        });
        StaticHyperCtx {
            shift: self.shift,
            x,
            x_bits: self.x_bits,
        }
    }
}

impl<const N: usize> fmt::Debug for StaticHyperCtx<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaticHyperCtx")
            .field("shift", &self.shift)
            .field("x", &self.x_slice())
            .field("x_bits", &self.x_bits)
            .finish()
    }
}

impl<const N: usize> StaticHyperCtx<N> {
    pub fn new(x: &[u64], shift: u64) -> Self {
        debug_assert!(
            x.last().is_some_and(|&l| l != 0),
            "x must be trimmed and nonzero"
        );
        assert!(x.len() <= N, "x must fit N limbs");
        let (x_opt, x_bits) = if x != [1] {
            let mut limbs = uninit_array::<N>();
            init_copy(&mut limbs[..x.len()], x);
            (Some((limbs, x.len())), bits(x))
        } else {
            (None, 0)
        };
        StaticHyperCtx {
            shift,
            x: x_opt,
            x_bits,
        }
    }

    #[inline(always)]
    fn x_slice(&self) -> Option<&[u64]> {
        self.x.as_ref().map(|(x, len)| {
            // SAFETY: `x[..*len]` was initialized in `new` or `clone`.
            unsafe { assume_init_ref(&x[..*len]) }
        })
    }
}

#[cfg(feature = "std")]
#[derive(Debug, Clone)]
pub struct DynNodeHyper<S: WideHyperSeries> {
    pub(crate) a: u64,
    pub(crate) b: u64,
    pub(crate) p: Vec<u64>,
    pub(crate) q: Vec<u64>,
    pub(crate) r: Option<Vec<u64>>,
    pub(crate) neg: bool,
    _s: PhantomData<fn() -> S>,
}

#[cfg(feature = "std")]
impl<S: WideHyperSeries> Node for DynNodeHyper<S> {
    type Ctx = DynHyperCtx;
    fn leaf_limbs() -> u64 {
        k::bin_split::dyn_hyper_leaf_limbs()
    }
    fn leaf_terms() -> u64 {
        k::bin_split::dyn_hyper_leaf_terms()
    }
    fn fork<L, R>(cut: &SplitCutoffs, limbs: u64, terms: u64, l: L, r: R) -> (Self, Self)
    where
        L: FnOnce() -> Self + Send,
        R: FnOnce() -> Self + Send,
    {
        pool_fork(cut, limbs, terms, l, r)
    }

    fn range(&self) -> (u64, u64) {
        (self.a, self.b)
    }

    // P, about the larger of Q 2^(shift t) and R x^t.
    fn limbs(ctx: &DynHyperCtx, a: u64, b: u64) -> u64 {
        est_limbs(a, b, S::q, ctx.shift).max(est_limbs(a, b, S::r, ctx.x_bits))
    }

    fn leaf(ctx: &DynHyperCtx, a: u64, b: u64, last: bool) -> Self {
        let terms = (b - a) as usize;
        let words = split_sh(ctx.shift * (b - a)).0 + 1;
        let narrow = fits_u64(a, b, |n| S::p(n) | S::q(n) | S::r(n));
        let (pl, ql) = leaf_lens(narrow, terms, words);
        let mut q = vec![0; ql];
        let (p, q_len, r, neg) = match ctx.x.as_deref() {
            None => {
                let (mut p, mut r) = (vec![0; pl], vec![0; ql]);
                let (p_len, q_len, r_len, e, neg) = if narrow {
                    hyper_leaf_terms::<S, false>(a, b, ctx.shift, !last, &mut p, &mut q, &mut r)
                } else {
                    hyper_leaf_terms::<S, true>(a, b, ctx.shift, !last, &mut p, &mut q, &mut r)
                };
                debug_assert_eq!(e, 0);
                p.truncate(p_len);
                r.truncate(r_len);
                (p, q_len, (!last).then_some(r), neg)
            }
            Some(x) => {
                // A spare limb past P keeps make_room from dropping bits. A wide term's q
                // and r can add two limbs each.
                let cap = (terms + 1) * (x.len() + if narrow { 1 } else { 4 }) + 1;
                let mut p = vec![0; cap + words + 1];
                let buf_len = cap + x.len();
                let mut scratch = DynScratch::acquire_for(2 * buf_len);
                let [t, tmp] = scratch.get_splits_init([buf_len; 2]);
                let exact =
                    |a: &[u64], b: &[u64], ea, _, out: &mut [u64]| (mul_exact(a, b, out), ea);
                let k = (ctx.shift, x, !last);
                let (p_len, q_len, e, t, et, neg) = if narrow {
                    hyper_x_leaf_terms::<S, false>(a, b, k, &mut p, &mut q, t, tmp, exact)
                } else {
                    hyper_x_leaf_terms::<S, true>(a, b, k, &mut p, &mut q, t, tmp, exact)
                };
                debug_assert_eq!(e + et, 0);
                p.truncate(p_len);
                (p, q_len, (!last).then(|| t.to_vec()), neg)
            }
        };
        q.truncate(q_len);
        DynNodeHyper {
            a,
            b,
            p,
            q,
            r,
            neg,
            _s: PhantomData,
        }
    }

    // P = lp rq 2^(shift (b - m)) + rp lr, Q = lq rq, R = lr rr: one batch, P's two products
    // fused. A right node that ends the sum has no R.
    fn merge(ctx: &DynHyperCtx, left: Self, right: Self) -> Self {
        let lr = left
            .r
            .expect("a node that ends the sum can't merge as a left child");
        let sh = ctx.shift * (right.b - right.a);
        let signs = (S::SIGNED && left.neg, S::SIGNED && right.neg);
        let (lp, lq, rp, rq) = (&left.p[..], &left.q[..], &right.p[..], &right.q[..]);
        let own = |r: Option<Vec<u64>>| {
            let u_cap = if rp.is_empty() || lr.is_empty() {
                0
            } else {
                rp.len() + lr.len()
            };
            let mut scratch = DynScratch::acquire_for(u_cap);
            let u_buf = scratch.get_init(u_cap);
            let u_len = mul_exact(rp, &lr, u_buf);
            let (p, q, neg) = dyn_merge_own(
                (lp, lq, left.neg),
                (&u_buf[..u_len], rq, right.neg),
                sh,
                S::SIGNED,
            );
            (p, q, r, neg)
        };
        let (p, q, r, neg) = match right.r.as_deref() {
            Some(rr) if merge_floored(&[lp, lq, &lr, rp, rq, rr], HYPER_TERMS, 3) => {
                own(Some(product(&lr, rr)))
            }
            Some(rr) => {
                let forms = hyper_forms(sh, signs);
                let ([p, q, r], [neg, ..]) = merge_batch([lp, lq, &lr, rp, rq, rr], &forms);
                (p, q, Some(r), neg)
            }
            None if merge_floored(&[lp, lq, &lr, rp, rq], HYPER_LAST_TERMS, 2) => own(None),
            None => {
                let forms = hyper_last_forms(sh, signs);
                let ([p, q], [neg, _]) = merge_batch([lp, lq, &lr, rp, rq], &forms);
                (p, q, None, neg)
            }
        };
        DynNodeHyper {
            a: left.a,
            b: right.b,
            p,
            q,
            r,
            neg,
            _s: PhantomData,
        }
    }

    fn finalize(&self, ctx: &DynHyperCtx, zeros: usize, out: &mut [u64]) -> bool {
        let bits = ctx.shift * (self.b - self.a);
        dyn_finalize(&self.p, &self.q, S::SIGNED && self.neg, bits, zeros, out)
    }
}

// Static Hyper node's R 2^e factor. Invariant: `buf[..len]` is initialized.
struct StaticR<const N: usize> {
    buf: [MaybeUninit<u64>; N],
    len: usize,
    e: u128,
}

impl<const N: usize> StaticR<N> {
    #[inline(always)]
    fn as_slice(&self) -> &[u64] {
        // SAFETY: `self.buf[..self.len]` is always initialized.
        unsafe { assume_init_ref(&self.buf[..self.len]) }
    }
}

impl<const N: usize> Clone for StaticR<N> {
    fn clone(&self) -> Self {
        let mut buf = uninit_array::<N>();
        init_copy(&mut buf[..self.len], self.as_slice());
        StaticR {
            buf,
            len: self.len,
            e: self.e,
        }
    }
}

impl<const N: usize> fmt::Debug for StaticR<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("StaticR")
            .field("buf", &self.as_slice())
            .field("len", &self.len)
            .field("e", &self.e)
            .finish()
    }
}

#[derive(Debug, Clone)]
pub struct StaticNodeHyper<const N: usize, S: WideHyperSeries> {
    a: u64,
    b: u64,
    pq: StaticPQ<N>,
    r: Option<StaticR<N>>,
    _s: PhantomData<fn() -> S>,
}

impl<const N: usize, S: WideHyperSeries> StaticNodeHyper<N, S> {
    // t keeps its top 64 N bits as R for a later merge, or, in a leaf that ends the sum,
    // only its bits from P's exponent up. Only writes `r` when `last == false`.
    #[inline(never)]
    fn x_leaf(
        a: u64,
        b: u64,
        (shift, x, last): (u64, &[u64], bool),
        p: &mut [MaybeUninit<u64>; N],
        q: &mut [MaybeUninit<u64>; N],
    ) -> (usize, usize, u64, bool, Option<StaticR<N>>) {
        let terms = b - a;
        let narrow = fits_u64(a, b, |n| S::p(n) | S::q(n) | S::r(n));
        let t_us = usize::try_from(terms).unwrap_or(N).min(N);
        let words = shift
            .saturating_mul(terms - 1)
            .saturating_add(bit_len(terms))
            .div_ceil(64)
            .max(1);
        let w_us = usize::try_from(words).unwrap_or(N).min(N);
        let p_cap = t_us
            .saturating_add(1)
            .saturating_mul(x.len().saturating_add(if narrow { 1 } else { 4 }))
            .saturating_add(w_us)
            .saturating_add(2)
            .min(N);
        let q_cap = if narrow {
            t_us.max(1)
        } else {
            t_us.saturating_mul(2).saturating_add(1)
        }
        .min(N);
        let t_cap = if p_cap < N {
            t_us.saturating_mul(x.len().saturating_add(if narrow { 1 } else { 2 }))
                .saturating_add(2)
                .min(N)
        } else {
            N
        };
        let p_init = init_zero(&mut p[..p_cap]);
        let q_init = init_zero(&mut q[..q_cap]);
        let mut scratch = StaticScratch::<N, 2>::new();
        let [t_raw, tmp_raw] = scratch.get_splits_uninit([t_cap, t_cap]);
        let (t, tmp) = (init_zero(t_raw), init_zero(tmp_raw));
        let t_mul = |t: &[u64], x: &[u64], et: u64, e: u64, out: &mut [u64]| {
            // SAFETY: `MaybeUninit<u64>` has identical layout to `u64`, and neither `product_at`
            // nor `hi_mul_norm` ever writes uninitialized bytes into `out`.
            let out_u = unsafe {
                core::slice::from_raw_parts_mut(
                    out.as_mut_ptr().cast::<MaybeUninit<u64>>(),
                    out.len(),
                )
            };
            if last {
                let (off, len) = product_at::<N>(t, x, et as u128, e as u128, out_u);
                (off + len, e)
            } else {
                let (len, d) = hi_mul_norm::<N>(t, x, out_u);
                (len, et + d)
            }
        };
        let k = (shift, x, !last);
        let (p_len, q_len, ep, t, er, neg) = if narrow {
            hyper_x_leaf_terms::<S, false>(a, b, k, p_init, q_init, t, tmp, t_mul)
        } else {
            hyper_x_leaf_terms::<S, true>(a, b, k, p_init, q_init, t, tmp, t_mul)
        };
        let r = (!last).then(|| {
            let mut buf = uninit_array::<N>();
            init_copy(&mut buf[..t.len()], t);
            StaticR {
                buf,
                len: t.len(),
                e: if t.is_empty() { 0 } else { er as u128 },
            }
        });
        (p_len, q_len, ep, neg, r)
    }

    #[inline(never)]
    fn exact_leaf(ctx: &StaticHyperCtx<N>, a: u64, b: u64, last: bool) -> Self {
        let mut pq = StaticPQ::uninit();
        let (p_len, q_len, ep, neg, r) = match ctx.x_slice() {
            None => {
                let narrow = fits_u64(a, b, |n| S::p(n) | S::q(n) | S::r(n));
                let (p_cap, q_cap) = static_leaf_caps(narrow, b - a, ctx.shift, N);
                let p_init = init_zero(&mut pq.p[..p_cap]);
                let q_init = init_zero(&mut pq.q[..q_cap]);
                let mut r_buf = uninit_array::<N>();
                let r_cap = if last && b - a == 1 { 1 } else { q_cap };
                let r_init = init_zero(&mut r_buf[..r_cap]);
                let (p_len, q_len, r_len, ep, neg) = if narrow {
                    hyper_leaf_terms::<S, false>(a, b, ctx.shift, !last, p_init, q_init, r_init)
                } else {
                    hyper_leaf_terms::<S, true>(a, b, ctx.shift, !last, p_init, q_init, r_init)
                };
                let r = (!last).then(|| StaticR {
                    buf: r_buf,
                    len: r_len,
                    e: 0,
                });
                (p_len, q_len, ep, neg, r)
            }
            Some(x) => Self::x_leaf(a, b, (ctx.shift, x, last), &mut pq.p, &mut pq.q),
        };
        pq.set_leaf(p_len, ep as u128, q_len, neg);
        StaticNodeHyper {
            a,
            b,
            pq,
            r,
            _s: PhantomData,
        }
    }

    // (P, Q, shift) with S = P / (Q 2^shift).
    pub(crate) fn ratio(&self, ctx: &StaticHyperCtx<N>) -> (&[u64], &[u64], i64) {
        self.pq.ratio(ctx.shift, self.b - self.a)
    }

    // Whether S is negative.
    pub(crate) fn is_neg(&self) -> bool {
        self.pq.is_neg(S::SIGNED)
    }
}

impl<const N: usize, S: WideHyperSeries> Node for StaticNodeHyper<N, S> {
    type Ctx = StaticHyperCtx<N>;
    fn leaf_limbs() -> u64 {
        k::bin_split::static_hyper_leaf_limbs()
    }
    fn leaf_terms() -> u64 {
        k::bin_split::static_hyper_leaf_terms()
    }

    fn range(&self) -> (u64, u64) {
        (self.a, self.b)
    }

    fn limbs(ctx: &StaticHyperCtx<N>, a: u64, b: u64) -> u64 {
        let est = est_limbs(a, b, S::q, ctx.shift).max(est_limbs(a, b, S::r, ctx.x_bits));
        est.min(N as u64)
    }

    // P, and R when x != 1, drop bits on their own, but a leaf's exact Q, and R when
    // x = 1, must fit N limbs, and its shift exponent must stay within a leaf kernel's i64 range.
    fn leaf(ctx: &StaticHyperCtx<N>, a: u64, b: u64, last: bool) -> Self {
        let cap = 64 * N as u64;
        let fits = || {
            ctx.shift.saturating_mul(b - a - 1) < (i64::MAX / 2) as u64
                && prod_fits(a, b, S::q, cap)
                && (ctx.x.is_some() || prod_fits(a, b, S::r, cap))
        };
        if b - a > 1 && !fits() {
            return split_leaf(ctx, a, b, last);
        }
        Self::exact_leaf(ctx, a, b, last)
    }

    // P = lp rq 2^(shift (b - m)) + rp lr, Q = lq rq, R = lr rr (reusing left.p).
    fn merge(ctx: &StaticHyperCtx<N>, mut left: Self, mut right: Self) -> Self {
        let sh = ctx.shift as u128 * (right.b - right.a) as u128;
        let left_r = left
            .r
            .as_ref()
            .expect("a node that ends the sum can't merge as a left child");
        let (lr, ler) = (left_r.as_slice(), left_r.e);
        let mut p = uninit_array::<N>();
        let m = static_merge_pq(
            &mut left.pq,
            &mut right.pq,
            sh,
            MergeU::RightFactor(lr, ler),
            S::SIGNED,
            &mut p,
        );
        let r = right.r.as_ref().map(|rr| {
            let (r_len, k) = hi_mul_norm::<N>(lr, rr.as_slice(), &mut left.pq.p);
            let er_out = if r_len == 0 {
                0
            } else {
                ler.saturating_add(rr.e).saturating_add(k as u128)
            };
            StaticR {
                buf: left.pq.p,
                len: r_len,
                e: er_out,
            }
        });
        StaticNodeHyper {
            a: left.a,
            b: right.b,
            pq: StaticPQ {
                p,
                p_len: m.p_len,
                ep: m.ep,
                q: right.pq.p,
                q_len: m.q_len,
                eq: m.eq,
                neg: m.neg,
            },
            r,
            _s: PhantomData,
        }
    }

    fn finalize(&self, ctx: &StaticHyperCtx<N>, zeros: usize, out: &mut [u64]) -> bool {
        static_finalize(&self.pq, ctx.shift, self.b - self.a, zeros, S::SIGNED, out)
    }
}

// The series_eval functions sum by reverse Horner, rectangular splitting (Hyper with x of
// two or more limbs) or binary splitting, whichever their dispatch picks (a dynamic node's
// table, then its network; a static node's cost model), and write S as Node::finalize does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SeriesAlg {
    Horner,
    Rect,
    BinSplit,
}

// Which algorithms can sum a range. Binary splitting always can.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Eligible {
    pub horner: bool,
    pub rect: bool,
}

impl Eligible {
    pub fn allows(self, alg: SeriesAlg) -> bool {
        match alg {
            SeriesAlg::Horner => self.horner,
            SeriesAlg::Rect => self.rect,
            SeriesAlg::BinSplit => true,
        }
    }
}

// The node types the series_eval functions sum with. Only they and the tests call these.
pub trait SeriesNode: Node + Send {
    // Whether the kind has a rect kernel: only Hyper's, whose steps multiply by x.
    #[doc(hidden)]
    const RECT: bool = false;
    // Horner accepts u128 coefficients; rect still requires u64 coefficients. Hyper needs
    // r(n) <= q(n) and k >= bits(x), and static kernels need room for their accumulators.
    #[doc(hidden)]
    fn eligible(ctx: &Self::Ctx, a: u64, b: u64, len: usize, zeros: usize) -> Eligible;
    // What the static cost model sees of the range.
    #[doc(hidden)]
    fn core_shape(ctx: &Self::Ctx, a: u64, b: u64, len: usize, zeros: usize) -> CoreShape;
    // What a dynamic node's dispatch networks see of the range (overridden only on dynamic nodes).
    #[cfg(feature = "std")]
    #[doc(hidden)]
    fn shape(_: &Self::Ctx, _: u64, _: u64, _: usize, _: usize) -> Shape {
        unreachable!("only dynamic nodes have Shape")
    }
    // A static node's predicted ns for each eligible algorithm, rect's at block length m (None:
    // its model's). A dynamic node has no cost model (it panics): its pick and rect's block
    // length are networks'.
    #[doc(hidden)]
    fn costs(ctx: &Self::Ctx, a: u64, b: u64, len: usize, zeros: usize, m: Option<usize>) -> Costs {
        let ok = Self::eligible(ctx, a, b, len, zeros);
        Self::core_shape(ctx, a, b, len, zeros).costs(ok, m)
    }
    // Whether the node reads the small-series table: the dynamic nodes. A static node has no
    // table (its model is approximate) and keeps `horner_first` in its place.
    #[doc(hidden)]
    const TABLED: bool = false;
    // Whether the range goes to Horner without the cost model (horner_first), for a node with
    // no table: for BBP and Engel, a range of at most `series.horner_terms` terms.
    #[doc(hidden)]
    fn horner_first(ctx: &Self::Ctx, a: u64, b: u64, len: usize, zeros: usize) -> bool {
        !Self::TABLED
            && horner_first(b - a <= k::series::horner_terms(), len, || {
                Self::eligible(ctx, a, b, len, zeros)
            })
    }
    // The range's class in the small-series table (`small_class`): None for a static node and
    // for coefficients past 64 bits, which the table doesn't hold.
    #[doc(hidden)]
    fn small_class(_: &Self::Ctx, _: u64, _: u64) -> Option<usize> {
        None
    }
    // What the small-series table (`series.small`) says to run, and rect's block length: None
    // where it leaves the range to the network, or names an algorithm that can't sum it.
    // Read ahead of everything else: a lookup costs a coefficient or two and a few compares,
    // where the network costs a share of a short series.
    #[doc(hidden)]
    fn small(
        ctx: &Self::Ctx,
        a: u64,
        b: u64,
        len: usize,
        zeros: usize,
    ) -> Option<(SeriesAlg, Option<usize>)> {
        let alg = small_pick(
            k::series::small(),
            Self::small_class(ctx, a, b)?,
            len,
            b - a,
        )?;
        if alg == SeriesAlg::BinSplit {
            return Some((SeriesAlg::BinSplit, None));
        }
        if (alg == SeriesAlg::Rect && !Self::RECT)
            || !Self::eligible(ctx, a, b, len, zeros).allows(alg)
        {
            return None;
        }
        // Rect's block length is its network's, as wherever a dynamic rect runs without one.
        let m = (alg == SeriesAlg::Rect).then(|| Self::rect_len(ctx, a, b, len, zeros));
        Some((alg, m))
    }
    // Rect's block length where a run is given none: the model's (`CoreShape::rect_model_len`). A
    // dynamic node with a rect kernel overrides it with its network's (`Shape::rect_net_len`).
    #[doc(hidden)]
    fn rect_len(ctx: &Self::Ctx, a: u64, b: u64, len: usize, zeros: usize) -> usize {
        Self::core_shape(ctx, a, b, len, zeros).rect_model_len()
    }
    // The algorithm the range runs where no table (or, for a static node, horner_first) has
    // settled it, and rect's block length: the eligible algorithm of the least predicted time
    // (`CoreShape::decide_model`), which is a static node's. A dynamic node takes its network's
    // pick among the algorithms that can sum the range instead (`Shape::decide_net`).
    #[doc(hidden)]
    fn decide(
        ctx: &Self::Ctx,
        a: u64,
        b: u64,
        len: usize,
        zeros: usize,
    ) -> (SeriesAlg, Option<usize>) {
        let ok = Self::eligible(ctx, a, b, len, zeros);
        Self::core_shape(ctx, a, b, len, zeros).decide_model(ok)
    }
    // The small-series table's pick where it has one, Horner when horner_first, otherwise
    // `decide`'s, together with rect's block length when picked.
    #[doc(hidden)]
    fn pick(
        ctx: &Self::Ctx,
        a: u64,
        b: u64,
        len: usize,
        zeros: usize,
    ) -> (SeriesAlg, Option<usize>) {
        if let Some(pick) = Self::small(ctx, a, b, len, zeros) {
            return pick;
        }
        if Self::horner_first(ctx, a, b, len, zeros) {
            return (SeriesAlg::Horner, None);
        }
        Self::decide(ctx, a, b, len, zeros)
    }
    // The small-series table's algorithm where it has one, Horner when horner_first, otherwise
    // `decide`'s.
    #[doc(hidden)]
    fn dispatch(ctx: &Self::Ctx, a: u64, b: u64, len: usize, zeros: usize) -> SeriesAlg {
        Self::pick(ctx, a, b, len, zeros).0
    }
    #[doc(hidden)]
    fn horner(ctx: &Self::Ctx, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool;
    // Rect at block length m, or the cost model's.
    #[doc(hidden)]
    fn rect(_: &Self::Ctx, _: u64, _: u64, _: usize, _: &mut [u64], _: Option<usize>) -> bool {
        unreachable!("only a RECT kind has a rect kernel")
    }
}

// A static node's small range at a small precision goes to Horner without the cost model,
// which costs about as much as the sum there: a Hyper range with a one-limb x, where the model
// picks Horner anyway, or a BBP or Engel range of a few terms, where Horner beats the model and
// its pick. (A dynamic node reads the small-series table there, which is measured.)
fn horner_first(small: bool, len: usize, eligible: impl FnOnce() -> Eligible) -> bool {
    small && len <= k::series::horner_limbs() && eligible().horner
}

fn eval_alg<N>(
    ctx: &N::Ctx,
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    alg: SeriesAlg,
    m: Option<usize>,
) -> bool
where
    N: SeriesNode,
    N::Ctx: Sync,
{
    match alg {
        SeriesAlg::Horner => N::horner(ctx, a, b, zeros, out),
        SeriesAlg::Rect => N::rect(ctx, a, b, zeros, out, m),
        SeriesAlg::BinSplit => bin_split::<N>(ctx, a, b).finalize(ctx, zeros, out),
    }
}

// Node::finalize's output for the terms [a, b) by dispatch's pick, for tests and tuning.
// Horner and rect are within one unit of out's last limb, not bit-identical to bin_split.
#[doc(hidden)]
pub fn series_eval_range<N>(ctx: &N::Ctx, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool
where
    N: SeriesNode,
    N::Ctx: Sync,
{
    debug_assert!(a < b);
    let (alg, m) = N::pick(ctx, a, b, out.len(), zeros);
    eval_alg::<N>(ctx, a, b, zeros, out, alg, m)
}

// series_eval_range with the algorithm forced, for tests and tuning.
#[doc(hidden)]
pub fn series_eval_at<N>(
    ctx: &N::Ctx,
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    alg: SeriesAlg,
) -> bool
where
    N: SeriesNode,
    N::Ctx: Sync,
{
    debug_assert!(a < b);
    let ok = N::eligible(ctx, a, b, out.len(), zeros).allows(alg);
    assert!(ok, "{alg:?} can't sum this range");
    if alg == SeriesAlg::Rect {
        assert!(N::RECT, "only a RECT kind has a rect kernel");
    }
    eval_alg::<N>(ctx, a, b, zeros, out, alg, None)
}

// A series with its shift, and x for Hyper. The context's type picks the series kind, so its
// constructor only accepts a series of that kind; series_eval_dyn and series_eval_static sum
// it to out's precision.
pub struct Hyper<'a, S> {
    x: &'a [u64],
    shift: u64,
    // |x 2^-shift| <= 2^-s.
    s: i64,
    _s: PhantomData<fn() -> S>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HyperCtxError {
    // x is empty or its top limb is zero.
    NotTrimmed,
    // x 2^-shift > 1/2: shift must be at least min_shift = ceil(log2 x) + 1.
    ShiftTooSmall { min_shift: u64 },
}

impl fmt::Display for HyperCtxError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            HyperCtxError::NotTrimmed => write!(f, "x must be trimmed and nonzero"),
            HyperCtxError::ShiftTooSmall { min_shift } => {
                write!(
                    f,
                    "x 2^-shift must be at most 1/2: shift must be >= {min_shift}"
                )
            }
        }
    }
}

impl core::error::Error for HyperCtxError {}

fn decay(shift: u64) -> i64 {
    shift.min(i64::MAX as u64) as i64
}

// ceil(log2 x) for a trimmed x != 0.
fn ceil_log2(x: &[u64]) -> u64 {
    let (top, low) = x.split_last().unwrap();
    bits(x) - (top.is_power_of_two() && low.iter().all(|&l| l == 0)) as u64
}

impl<'a, S: WideHyperSeries> Hyper<'a, S> {
    /// Fails unless x is trimmed and nonzero, with x 2^-shift <= 1/2. Only a Hyper series
    /// has a Hyper context:
    ///
    /// ```compile_fail
    /// use big_bits::utils::series::{EngelSeries, Hyper};
    /// struct EngelOnly;
    /// impl EngelSeries for EngelOnly {
    ///     const START: u64 = 1;
    ///     fn tail_bits(_: u64, _: i64) -> u64 { 0 }
    ///     fn p(_: u64) -> u64 { 1 }
    ///     fn q(n: u64) -> u64 { n }
    /// }
    /// let _ = Hyper::<EngelOnly>::new(&[3], 8);
    /// ```
    pub fn new(x: &'a [u64], shift: u64) -> Result<Self, HyperCtxError> {
        if x.last().map_or(true, |&l| l == 0) {
            return Err(HyperCtxError::NotTrimmed);
        }
        let lg = ceil_log2(x);
        if shift <= lg {
            return Err(HyperCtxError::ShiftTooSmall { min_shift: lg + 1 });
        }
        Ok(Hyper {
            x,
            shift,
            s: decay(shift - lg),
            _s: PhantomData,
        })
    }
}

mod sealed {
    pub trait Sealed {}
}

impl<S> sealed::Sealed for Hyper<'_, S> {}

// Past this many terms, a tail bound is taken never to reach its target.
const MAX_TERMS: u64 = 1 << 40;

// The least end b > a, by doubling and then bisection, whose tail(b) reaches bits, given that
// tail(a) doesn't (else a). A monotone tail gives the fewest terms; any other still stops
// where its own bound holds.
fn min_end(a: u64, bits: u64, tail: impl Fn(u64) -> u64) -> u64 {
    if tail(a) >= bits {
        return a;
    }
    let (mut lo, mut hi) = (0, 1);
    while tail(a.saturating_add(hi)) < bits {
        assert!(
            hi < MAX_TERMS,
            "the series' tail bound doesn't reach {bits} bits within 2^40 terms"
        );
        (lo, hi) = (hi, 2 * hi);
    }
    while hi - lo > 1 {
        let m = lo + (hi - lo) / 2;
        if tail(a + m) >= bits {
            hi = m;
        } else {
            lo = m;
        }
    }
    a + hi
}

// A context's nodes and its series' tail. The node items are for series_eval_dyn and
// series_eval_static.
pub trait Series: sealed::Sealed {
    #[cfg(feature = "std")]
    #[doc(hidden)]
    type Dyn: SeriesNode<Ctx: Sync>;
    #[doc(hidden)]
    type Static<const N: usize>: SeriesNode<Ctx: Sync>;
    #[cfg(feature = "std")]
    #[doc(hidden)]
    fn dyn_ctx(&self) -> <Self::Dyn as Node>::Ctx;
    // Err when x doesn't fit N limbs.
    #[doc(hidden)]
    fn static_ctx<const N: usize>(&self) -> Result<<Self::Static<N> as Node>::Ctx, CapacityError>;
    #[doc(hidden)]
    fn start(&self) -> u64;
    // The series' tail_bits at this context's s.
    #[doc(hidden)]
    fn tail_bits(&self, n: u64) -> u64;

    // S's leading zero limbs, from its tail bound at START: S < 2^(-64 zeros).
    fn zeros(&self) -> usize {
        (self.tail_bits(self.start()) / 64) as usize
    }

    // [START, end), the fewest terms whose tail bound reaches bits. Panics when the bound
    // doesn't within 2^40 terms.
    fn range(&self, bits: u64) -> (u64, u64) {
        let a = self.start();
        (a, min_end(a, bits, |n| self.tail_bits(n)))
    }
}

// Bbp and Engel, whose contexts are a shift.
macro_rules! shift_ctx {
    ($ctx:ident, $series:ident, $dyn:ident, $stat:ident) => {
        pub struct $ctx<S> {
            shift: u64,
            _s: PhantomData<fn() -> S>,
        }

        impl<S: $series> $ctx<S> {
            pub const fn new(shift: u64) -> Self {
                $ctx {
                    shift,
                    _s: PhantomData,
                }
            }
        }

        impl<S> sealed::Sealed for $ctx<S> {}

        impl<S: $series> Series for $ctx<S> {
            #[cfg(feature = "std")]
            type Dyn = $dyn<S>;
            type Static<const N: usize> = $stat<N, S>;

            #[cfg(feature = "std")]
            fn dyn_ctx(&self) -> Shift {
                Shift(self.shift)
            }

            fn static_ctx<const N: usize>(&self) -> Result<Shift, CapacityError> {
                Ok(Shift(self.shift))
            }

            fn start(&self) -> u64 {
                S::START
            }

            fn tail_bits(&self, n: u64) -> u64 {
                S::tail_bits(n, decay(self.shift))
            }
        }
    };
}

shift_ctx!(Bbp, WideBBPSeries, DynNodeBBP, StaticNodeBBP);
shift_ctx!(Engel, WideEngelSeries, DynNodeEngel, StaticNodeEngel);

impl<S: WideHyperSeries> Series for Hyper<'_, S> {
    #[cfg(feature = "std")]
    type Dyn = DynNodeHyper<S>;
    type Static<const N: usize> = StaticNodeHyper<N, S>;

    #[cfg(feature = "std")]
    fn dyn_ctx(&self) -> DynHyperCtx {
        DynHyperCtx::new(self.x, self.shift)
    }

    fn static_ctx<const N: usize>(&self) -> Result<StaticHyperCtx<N>, CapacityError> {
        if self.x.len() > N {
            return Err(CapacityError {
                min_n: self.x.len(),
            });
        }
        Ok(StaticHyperCtx::new(self.x, self.shift))
    }

    fn start(&self) -> u64 {
        S::START
    }

    fn tail_bits(&self, n: u64) -> u64 {
        S::tail_bits(n, self.s)
    }
}

// out <- S 2^(64 (out.len() + zeros)) for zeros = ctx.zeros(), the limbs S's tail bound puts
// above it. The sum stops once that bound reaches out's last limb, so out is within 2 units
// of S. Returns (S < 0, zeros).
#[cfg(feature = "std")]
pub fn series_eval_dyn<C: Series>(ctx: &C, out: &mut [u64]) -> (bool, usize) {
    eval::<C, C::Dyn>(ctx, &ctx.dyn_ctx(), out, None)
}

// series_eval_dyn with the algorithm forced, for tests and tuning.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn series_eval_dyn_at<C: Series>(ctx: &C, out: &mut [u64], alg: SeriesAlg) -> (bool, usize) {
    eval::<C, C::Dyn>(ctx, &ctx.dyn_ctx(), out, Some(alg))
}

// series_eval_dyn with [u64; N] storage. Without touching out, returns Err unless out.len() +
// 2 <= N, as static finalize needs, and a Hyper x fits N limbs.
pub fn series_eval_static<const N: usize, C: Series>(
    ctx: &C,
    out: &mut [u64],
) -> Result<(bool, usize), CapacityError> {
    eval_static::<N, C>(ctx, out, None)
}

// series_eval_static with the algorithm forced, for tests and tuning.
#[doc(hidden)]
pub fn series_eval_static_at<const N: usize, C: Series>(
    ctx: &C,
    out: &mut [u64],
    alg: SeriesAlg,
) -> Result<(bool, usize), CapacityError> {
    eval_static::<N, C>(ctx, out, Some(alg))
}

fn eval_static<const N: usize, C: Series>(
    ctx: &C,
    out: &mut [u64],
    alg: Option<SeriesAlg>,
) -> Result<(bool, usize), CapacityError> {
    let need = out.len() + 2;
    match ctx.static_ctx::<N>() {
        Ok(node) if need <= N => Ok(eval::<C, C::Static<N>>(ctx, &node, out, alg)),
        r => Err(CapacityError {
            min_n: need.max(r.err().map_or(0, |e| e.min_n)),
        }),
    }
}

// Sums ctx's range to out's precision on T's nodes, by the cost model or alg.
fn eval<C: Series, T: SeriesNode<Ctx: Sync>>(
    ctx: &C,
    node: &T::Ctx,
    out: &mut [u64],
    alg: Option<SeriesAlg>,
) -> (bool, usize) {
    let zeros = ctx.zeros();
    if out.is_empty() {
        return (false, zeros);
    }
    let (a, b) = ctx.range(64 * (out.len() + zeros) as u64);
    let neg = match alg {
        None => series_eval_range::<T>(node, a, b, zeros, out),
        Some(alg) => series_eval_at::<T>(node, a, b, zeros, out, alg),
    };
    (neg, zeros)
}

// hi_mul_dyn or hi_mul_static.
type HiMul = fn(&[u64], &[u64], &mut [u64]) -> u64;
// Term n's bit in Horner's frame.
type Bit<'a> = &'a dyn Fn(u64) -> i64;

// Horner's guard limb below out: each division truncates by a few units at most and scales
// the error below it by at most 1.
const HORNER_GUARD: usize = 1;
// At most this many powers of x on a static rect's stack, 8 N bytes each.
const RECT_MAX_M: usize = 16;
// At most this many terms share one division.
const GROUP_MAX: usize = 32;

// Horner's accumulator: out, its guard limb and 2 limbs before division by q(n), plus one for
// wide coefficients and carries.
fn horner_acc_len(len: usize, narrow: bool) -> usize {
    len + HORNER_GUARD + 2 + usize::from(!narrow)
}

// The accumulator Horner runs in within cap limbs: the wide one when it fits, for its 128-bit
// group budget, and at least horner_acc_len, which eligibility checks.
fn horner_room(len: usize, narrow: bool, cap: usize) -> usize {
    horner_acc_len(len, false)
        .min(cap)
        .max(horner_acc_len(len, narrow))
}

// The bits a group's divisor Q = ∏q(n) may take: 64 per accumulator limb past the single-term
// layout, at most 128, as the un-divided sum is Q times one step's.
fn group_budget(acc: usize, out: usize) -> u64 {
    64 * (acc - out - HORNER_GUARD - 1).min(2) as u64
}

// Runs a Horner or rect kernel in the frame F = S 2^(64 w), w = len + zeros + HORNER_GUARD:
// term n's numerator lands at bit 64 w - k (n - a + 1), so 2^-k is never applied and acc is F
// throughout. `acc` must be zero-initialized by the caller. Writes acc above its guard limb
// to out; returns S < 0.
fn horner_run(
    (k, a, zeros): (u64, u64, usize),
    out: &mut [u64],
    acc: &mut [u64],
    signed: bool,
    kernel: impl FnOnce(Bit, u64, &mut [u64]) -> (usize, bool),
) -> bool {
    let w = 64 * (out.len() + zeros + HORNER_GUARD) as i128;
    let bit = |n: u64| (w - k as i128 * (n - a + 1) as i128).max((i64::MIN / 2) as i128) as i64;
    let budget = group_budget(acc.len(), out.len());
    let (len, neg) = kernel(&bit, budget, acc);
    let g = HORNER_GUARD;
    out.copy_from_slice(&acc[g..g + out.len()]);
    debug_assert!(
        acc[g + out.len()..].iter().all(|&l| l == 0),
        "series_eval_range expects S < 2^(-64 zeros)"
    );
    signed && neg && len != 0
}

// acc[..len] <- about acc[..len] x / 2^(64 x.len()): fast in-place scalar pass for 1- and
// 2-limb x (exact floor), else hi_mul's window one limb lower in tmp plus its top limb.
fn mul_frac(acc: &mut [u64], len: usize, x: &[u64], tmp: &mut [u64], hi_mul: HiMul) -> usize {
    if len == 0 {
        return 0;
    }
    if x.len() == 1 {
        let top = mul_prim(&mut acc[..len], x[0]);
        acc.copy_within(1..len, 0);
        acc[len - 1] = top;
        return buf_len(&acc[..len]);
    }
    if x.len() == 2 {
        let x01 = x[0] as u128 | ((x[1] as u128) << 64);
        let c = mul_prim2(&mut acc[..len], x01);
        if len == 1 {
            acc[0] = (c >> 64) as u64;
            return usize::from(acc[0] != 0);
        }
        acc.copy_within(2..len, 0);
        acc[len - 2] = c as u64;
        acc[len - 1] = (c >> 64) as u64;
        return buf_len(&acc[..len]);
    }
    let top = hi_mul(&acc[..len], x, &mut tmp[..len]);
    acc[..len - 1].copy_from_slice(&tmp[1..len]);
    acc[len - 1] = top;
    buf_len(&acc[..len])
}

// x shifted so its top bit is set, in out: x' = xn 2^(-64 x.len()) = x 2^(-bits(x)).
fn normalize<'x>(x: &[u64], out: &'x mut [MaybeUninit<u64>]) -> &'x [u64] {
    let out = init_copy(&mut out[..x.len()], x);
    shl_buf(out, x[x.len() - 1].leading_zeros() as u8);
    out
}

#[cfg(feature = "std")]
fn normalize_init<'x>(x: &[u64], out: &'x mut [u64]) -> &'x [u64] {
    let out = &mut out[..x.len()];
    out.copy_from_slice(x);
    shl_buf(out, x[x.len() - 1].leading_zeros() as u8);
    out
}

// x's zero low limbs. A power of x' padded to its frame keeps them, and products and adds
// skip them: x = x[z..] B^z.
fn low_zeros(x: &[u64]) -> usize {
    x.iter().position(|&l| l != 0).unwrap_or(0)
}

// x's zero low limbs, given that `x[..start]` are all zero.
#[inline(always)]
fn low_zeros_from(x: &[u64], start: usize) -> usize {
    debug_assert!(x[..start].iter().all(|&l| l == 0));
    match x[start..].iter().position(|&l| l != 0) {
        Some(i) => start + i,
        None => 0,
    }
}

// The terms n - 1 down to n - m that share one division: while Q = ∏q(j) fits budget bits,
// the largest p(j) times Q (a bound on every weight, as r(j) <= q(j)) fits u128, and
// room(j, its bits) allows, but always one. rs[k] gets term n - 1 - k's r; returns (m, Q).
fn group(
    (a, n): (u64, u64),
    budget: u64,
    coef: impl Fn(u128) -> (u128, u128, u128),
    room: impl Fn(u64, u64) -> bool,
    rs: &mut [u128; GROUP_MAX],
) -> (usize, u128) {
    let (mut m, mut q_all, mut p_max) = (0, 1u128, 0u128);
    for j in (a..n).rev() {
        let (p, q, r) = coef(j as u128);
        if m != 0 {
            let fits = |nq: u128| {
                let w = p_max.max(p).checked_mul(nq);
                bit_len128(nq) <= budget && w.is_some_and(|w| room(j, bit_len128(w)))
            };
            if m == GROUP_MAX || !q_all.checked_mul(q).is_some_and(fits) {
                break;
            }
        }
        q_all *= q;
        p_max = p_max.max(p);
        rs[m] = r;
        m += 1;
    }
    (m, q_all)
}

// rs[k] <- ∏_{i>k} rs[i] over the group's m terms; returns ∏ rs (at most the group's Q).
fn suffix(rs: &mut [u128], m: usize) -> u128 {
    let mut all = 1u128;
    for r in rs[..m].iter_mut().rev() {
        (*r, all) = (all, all * *r);
    }
    all
}

// acc[..len] *= u, pushing the carry; 1 leaves it, 0 clears and trims it.
fn mul_acc(acc: &mut [u64], len: &mut usize, u: u128) {
    if u == 1 {
        return;
    }
    if u == 0 {
        acc[..*len].fill(0);
        *len = 0;
        return;
    }
    if u >> 64 == 0 {
        let c = mul_prim(&mut acc[..*len], u as u64);
        push(acc, len, c);
    } else {
        let c = mul_prim2(&mut acc[..*len], u);
        push2(acc, len, c);
    }
}

// acc[..len] /= q, truncating.
fn div_acc(acc: &mut [u64], len: &mut usize, q: u128) {
    if q >> 64 == 0 {
        div_prim(&mut acc[..*len], q as u64);
    } else {
        div_prim2(&mut acc[..*len], q);
    }
    *len = buf_len(&acc[..*len]);
}

// One group's steps acc = (r acc + p x 2^d) / q, terms j = n - 1 - k for k < m, as one
// product and one division: acc = (R acc + Σ_k W_k p_k x_k 2^(d_k)) / Q with W_k =
// ∏_{i<k} q_i ∏_{i>k} r_i. term(j) is term j's (x, d); rs holds the group's r from group.
fn fold_group<'x, S: WideHyperSeries>(
    acc: &mut [u64],
    st: (&mut usize, &mut u64, &mut bool),
    (n, m, q_all): (u64, usize, u128),
    rs: &mut [u128; GROUP_MAX],
    term: impl Fn(u64) -> (&'x [u64], i64),
) {
    let (len, e, neg) = st;
    let r_all = suffix(rs, m);
    mul_acc(acc, len, r_all);
    let mut pre = 1u128;
    for (k, &suf) in rs[..m].iter().enumerate() {
        let j = n - 1 - k as u64;
        let i = j as u128;
        debug_assert!(S::SIGNED || !S::neg(i), "negative terms need SIGNED");
        let sub = S::SIGNED && S::neg(i);
        let w = S::p(i) * pre * suf;
        add_term_wide(acc, (len, e, neg), term(j), w, sub, S::SIGNED);
        pre *= S::q(i);
    }
    div_acc(acc, len, q_all);
}

// Engel's acc = (acc + p(n) 2^d) / q(n) is Hyper's step with r(n) = 1.
struct EngelHyper<S>(PhantomData<S>);

impl<S: WideEngelSeries> WideHyperSeries for EngelHyper<S> {
    const SIGNED: bool = S::SIGNED;
    const START: u64 = S::START;
    fn tail_bits(n: u64, s: i64) -> u64 {
        S::tail_bits(n, s)
    }
    fn p(n: u128) -> u128 {
        S::p(n)
    }
    fn q(n: u128) -> u128 {
        S::q(n)
    }
    fn r(_: u128) -> u128 {
        1
    }
    fn neg(n: u128) -> bool {
        S::neg(n)
    }
}

// acc += floor(Σ_k p_k 2^(d_k) / q_k) per group of terms, from n = b - 1 down: the group's
// numerator Σ_k p_k (Q / q_k) 2^(d_k) in t (signed, as its terms may differ in sign), one
// division by Q, and one pass into acc. Caches `(p, q)` pairs on the stack so each term
// evaluates `S::p` and `S::q` once.
fn horner_bbp<S: WideBBPSeries>(
    a: u64,
    b: u64,
    bit: Bit,
    budget: u64,
    acc: &mut [u64],
    t: &mut [u64],
) -> (usize, bool) {
    let (mut len, mut e, mut neg) = (0, 0, false);
    let mut pq = [(0u128, 0u128); GROUP_MAX];
    let mut pending: Option<(u128, u128)> = None;
    // The group's numerator stays below GROUP_MAX times its largest weighted term.
    let cap = 64 * t.len() as u64;
    let room = |j: u64, w: u64| bit(j).max(0) as u64 + w + 8 <= cap;
    let mut n = b;
    while n > a {
        let (mut m, mut q_all, mut p_max) = (0, 1u128, 0u128);
        for j in (a..n).rev() {
            if m == GROUP_MAX {
                break;
            }
            let (p, q) = pending.take().unwrap_or_else(|| {
                let i = j as u128;
                (S::p(i), S::q(i))
            });
            if m != 0 {
                let fits = |nq: u128| {
                    let w = p_max.max(p).checked_mul(nq);
                    bit_len128(nq) <= budget && w.is_some_and(|w| room(j, bit_len128(w)))
                };
                if !q_all.checked_mul(q).is_some_and(fits) {
                    pending = Some((p, q));
                    break;
                }
            }
            q_all *= q;
            p_max = p_max.max(p);
            pq[m] = (p, q);
            m += 1;
        }
        let mut pre = 1u128;
        for (p, q) in pq[..m].iter_mut() {
            *p *= pre;
            pre *= *q;
        }
        let (mut suf, mut top) = (1u128, 0u64);
        for k in (0..m).rev() {
            let j = n - 1 - k as u64;
            let (wp, q) = pq[k];
            let w = wp * suf;
            pq[k].0 = w;
            suf *= q;
            top = top.max(bit(j).max(0) as u64 + bit_len128(w));
        }
        let top = ((top + 8) / 64 + 1).min(t.len() as u64) as usize;
        t[..top].fill(0);
        let (mut tl, mut te, mut tn) = (0, 0, false);
        for (k, &(w, _)) in pq[..m].iter().enumerate() {
            let j = n - 1 - k as u64;
            let i = j as u128;
            debug_assert!(S::SIGNED || !S::neg(i), "negative terms need SIGNED");
            let sub = S::SIGNED && S::neg(i);
            let st = (&mut tl, &mut te, &mut tn);
            add_term_wide(t, st, (ONE, bit(j)), w, sub, S::SIGNED);
        }
        debug_assert_eq!(te, 0, "Horner's term overflowed");
        div_acc(t, &mut tl, q_all);
        let x = (0, &t[..tl], 1);
        add_pass(acc, &mut len, &mut e, &mut neg, x, tn, S::SIGNED);
        n -= m as u64;
    }
    debug_assert!(pending.is_none());
    debug_assert_eq!(e, 0, "Horner's accumulator overflowed");
    (len, neg)
}

// acc = x' (r(n) acc + p(n) 2^d) / q(n), from n = b - 1 down, x' = xn 2^(-64 xn.len()) through
// tmp, or 1 without x (the frame's k excludes bits(x)). A group of terms shares one division;
// without x it is also one product, and with x each step keeps its products by r and x'.
fn horner_hyper<S: WideHyperSeries>(
    a: u64,
    b: u64,
    bit: Bit,
    budget: u64,
    mut x: Option<(&[u64], &mut [u64], HiMul)>,
    acc: &mut [u64],
) -> (usize, bool) {
    let (mut len, mut e, mut neg) = (0, 0, false);
    let mut rs = [0u128; GROUP_MAX];
    let mut n = b;
    while n > a {
        let coef = |i: u128| (S::p(i), S::q(i), S::r(i));
        let (m, q_all) = group((a, n), budget, coef, |_, _| true, &mut rs);
        let st = (&mut len, &mut e, &mut neg);
        match x.as_mut() {
            None => fold_group::<S>(acc, st, (n, m, q_all), &mut rs, |j| (ONE, bit(j))),
            Some((xn, tmp, hi_mul)) => {
                let mut pre = 1u128;
                for (k, &r) in rs[..m].iter().enumerate() {
                    let j = n - 1 - k as u64;
                    let i = j as u128;
                    debug_assert!(S::SIGNED || !S::neg(i), "negative terms need SIGNED");
                    let sub = S::SIGNED && S::neg(i);
                    let w = S::p(i) * pre;
                    let d = bit(j);
                    // Fuse `mul_acc(r)` + `mul_frac(x0)` into `((r*x0)*acc ± (w*x0)*2^d) >> 64`
                    // when `xn` is 1 limb, `r > 1`, `d >= 0`, both products fit u128, and `acc`
                    // has room for the shifted 2-limb carry out.
                    if xn.len() == 1 && r > 1 && d >= 0 && *st.0 < acc.len() {
                        let x0 = xn[0] as u128;
                        if let (Some(rx), Some(wx)) = (r.checked_mul(x0), w.checked_mul(x0)) {
                            let cur = *st.0;
                            if cur != 0 {
                                let c = mul_prim2(&mut acc[..cur], rx);
                                acc.copy_within(1..cur, 0);
                                acc[cur - 1] = c as u64;
                                acc[cur] = (c >> 64) as u64;
                                *st.0 = buf_len(&acc[..=cur]);
                            }
                            add_term_wide(
                                acc,
                                (st.0, st.1, st.2),
                                (ONE, d - 64),
                                wx,
                                sub,
                                S::SIGNED,
                            );
                            pre *= S::q(i);
                            continue;
                        }
                    }
                    mul_acc(acc, st.0, r);
                    add_term_wide(acc, (st.0, st.1, st.2), (ONE, d), w, sub, S::SIGNED);
                    *st.0 = mul_frac(acc, *st.0, xn, tmp, *hi_mul);
                    pre *= S::q(i);
                }
                div_acc(acc, st.0, q_all);
            }
        }
        n -= m as u64;
    }
    debug_assert_eq!(e, 0, "Horner's accumulator overflowed");
    (len, neg)
}

// Rect's powers: pw[j] <- x'^(j + 1) 2^(64 P), P = pw[0].len(), for x' = xn 2^(-64 xn.len()), and
// zs[j] <- pw[j]'s zero low limbs. A power of j x-lengths has P less that many zero limbs while it
// is short of the frame, and every product is made on its operands' limbs past them.
type RectPowers = fn(&[u64], &mut [&mut [u64]], &mut [u64], &mut [u64]);

// x' as the first power: xn's top limbs at the top of the frame.
fn rect_first(xn: &[u64], first: &mut [u64]) {
    let (p, c) = (first.len(), xn.len().min(first.len()));
    first[..p - c].fill(0);
    first[p - c..].copy_from_slice(&xn[xn.len() - c..]);
}

// The next power from the last: out <- about prev x' at the frame, for x1 = x' without its zero
// low limbs and `prev_z = low_zeros(prev)`. Returns `low_zeros(out)`, starting past the `p - full`
// explicit zero limbs when the product fits the frame.
fn rect_step(
    prev: &[u64],
    prev_z: usize,
    x1: &[u64],
    out: &mut [u64],
    tmp: &mut [u64],
    hi_mul: HiMul,
) -> usize {
    let (p, a) = (out.len(), &prev[prev_z..]);
    let full = a.len() + x1.len();
    if full <= p {
        let low = p - full;
        out[..low].fill(0);
        out[p - 1] = hi_mul(a, x1, &mut out[low..p - 1]);
        low_zeros_from(out, low)
    } else {
        let top = hi_mul(a, x1, &mut tmp[..p]);
        out[..p - 1].copy_from_slice(&tmp[1..p]);
        out[p - 1] = top;
        low_zeros(out)
    }
}

// Computes `pw[1..]` from `pw[0]` (whose `z0` low limbs are zero) by repeated `rect_step`
// products by `x1 = &pw[0][z0..]`.
fn rect_powers_chain(
    pw: &mut [&mut [u64]],
    zs: &mut [u64],
    z0: usize,
    tmp: &mut [u64],
    hi_mul: HiMul,
) {
    let (first, rest) = pw.split_first_mut().expect("rect needs a power");
    let x1 = &first[z0..];
    let mut prev: &[u64] = first;
    let mut prev_z = z0;
    for (x, z) in rest.iter_mut().zip(&mut zs[1..]) {
        prev_z = rect_step(prev, prev_z, x1, x, tmp, hi_mul);
        *z = prev_z as u64;
        prev = x;
    }
}

// The powers as a chain, each from the last by x': the static kernel's, and the dynamic one's
// under the batch dispatcher's floor or the short-x gate.
pub(crate) fn rect_powers(
    xn: &[u64],
    pw: &mut [&mut [u64]],
    zs: &mut [u64],
    tmp: &mut [u64],
    hi_mul: HiMul,
) {
    let first = pw.first_mut().expect("rect needs a power");
    rect_first(xn, first);
    let z0 = low_zeros_from(first, first.len() - xn.len().min(first.len()));
    zs[0] = z0 as u64;
    rect_powers_chain(pw, zs, z0, tmp, hi_mul);
}

fn rect_powers_static<const N: usize>(
    xn: &[u64],
    pw: &mut [&mut [u64]],
    zs: &mut [u64],
    tmp: &mut [u64],
) {
    rect_powers(xn, pw, zs, tmp, hi_mul_static::<N>)
}

// The most powers one round makes (rect_powers_dyn).
#[cfg(feature = "std")]
const RECT_ROUND: usize = 16;

// Maximum accumulator frame `p = len + HORNER_GUARD + 2` for the short-x chain gate
// (`len <= 1000` limbs, docs/tuning_implementation.md item 18): when `x1.len() < p / 3` on frames
// up to 1,000 output limbs, `rect_step`'s chain beats `rect_round`'s batch products (which multiply
// by `x'^1..x'^n` instead of `x'`).
#[cfg(feature = "std")]
const RECT_SHORT_X_MAX_FRAME: usize = 1000 + HORNER_GUARD + 2;

// The dynamic powers, in rounds: from x'^1..x'^j the next n <= min(j, RECT_ROUND) are x'^j by each
// of x'^1..x'^n, n products with x'^j in common, which is one batch (the user's say, 2026-11-20:
// "skip zeros and fully use the batch multiplier"). Uses doubling stages up to O in {2, 3, 4, 8, 16}.
// Short-x frames (`p <= RECT_SHORT_X_MAX_FRAME && x1.len() < p / 3`) stay on `rect_step`'s chain;
// elsewhere a round under the batch dispatcher's floor, by x'^j's limbs, and a round of one, is a
// step of the chain.
#[cfg(feature = "std")]
pub(crate) fn rect_powers_dyn(xn: &[u64], pw: &mut [&mut [u64]], zs: &mut [u64], tmp: &mut [u64]) {
    let (p, m) = (pw[0].len(), pw.len());
    rect_first(xn, pw[0]);
    let z0 = low_zeros_from(pw[0], p - xn.len().min(p));
    zs[0] = z0 as u64;
    if p <= RECT_SHORT_X_MAX_FRAME && p - z0 < p / 3 {
        rect_powers_chain(pw, zs, z0, tmp, hi_mul_dyn);
        return;
    }
    let mut j = 1;
    while j < m {
        let avail = j.min(RECT_ROUND).min(m - j);
        let n = match avail {
            16.. => 16,
            8..=15 => 8,
            4..=7 => 4,
            _ => avail,
        };
        if n == 1 || batch_floored(p - zs[j - 1] as usize, n, 2 * n + 1) {
            let (made, rest) = pw.split_at_mut(j);
            let x1 = &made[0][z0..];
            zs[j] = rect_step(
                made[j - 1],
                zs[j - 1] as usize,
                x1,
                rest[0],
                tmp,
                hi_mul_dyn,
            ) as u64;
            j += 1;
            continue;
        }
        match n {
            2 => rect_round::<3, 2>(pw, zs, j),
            3 => rect_round::<4, 3>(pw, zs, j),
            4 => rect_round::<5, 4>(pw, zs, j),
            8 => rect_round::<9, 8>(pw, zs, j),
            _ => rect_round::<17, 16>(pw, zs, j),
        }
        j += n;
    }
}

// A round's products as one batch reads them, over [x'^j, x'^1, .., x'^O]: output k is x'^j by
// x'^(k + 1), which is x'^j's own square where k + 1 = j (its slot is then left empty). The
// batch section's fits and its network's candidates take the same ones.
#[cfg(feature = "std")]
pub(crate) fn rect_forms<const I: usize, const O: usize>(j: usize) -> [Form<I>; O] {
    let mut forms = [Form::<I>::zero(); O];
    for (k, form) in forms.iter_mut().enumerate() {
        form.set(0, if k + 1 == j { 0 } else { k + 1 }, Coef::ONE);
    }
    forms
}

// The next O powers of pw from its first j, as one batch of I = O + 1 inputs: x'^j, and x'^1..x'^O
// (x'^j's own square where O = j), each a power's limbs past its zero low ones. A product longer
// than the frame is a window with a limb under it, which is dropped as rect_step drops its own;
// a shorter one is exact, above the limbs it leaves zero. Updates `zs[j..j + O]`.
// Kept out of `rect_powers_dyn`'s frame so `O = 8, 16` stack buffers are not stacked together.
#[cfg(feature = "std")]
#[inline(never)]
pub(crate) fn rect_round<const I: usize, const O: usize>(
    pw: &mut [&mut [u64]],
    zs: &mut [u64],
    j: usize,
) {
    let p = pw[0].len();
    let (made, new) = pw.split_at_mut(j);
    let (zs_made, zs_new) = zs.split_at_mut(j);
    let power = |i: usize| &made[i - 1][zs_made[i - 1] as usize..];
    let inputs: [&[u64]; I] = core::array::from_fn(|i| match i {
        0 => power(j),
        i if i != j => power(i),
        _ => &[][..],
    });
    let forms = rect_forms::<I, O>(j);
    let full: [usize; O] = core::array::from_fn(|k| power(j).len() + power(k + 1).len());
    let sizes = full.map(|n| if n > p { p + 1 } else { 0 });
    let mut guard = DynScratch::acquire_for(sizes.into_iter().sum());
    let mut windows = guard.get_splits_init(sizes);
    {
        let (mut rows, mut scratch) = (new.iter_mut(), windows.iter_mut());
        let outs: [&mut [u64]; O] = core::array::from_fn(|k| {
            let (row, window) = (rows.next().expect("a row a power"), scratch.next().unwrap());
            match full[k] > p {
                true => &mut **window,
                false => {
                    let low = p - full[k];
                    row[..low].fill(0);
                    &mut row[low..]
                }
            }
        });
        batch_mul_dyn(inputs, &forms, outs);
    }
    for k in 0..O {
        if full[k] > p {
            new[k].copy_from_slice(&windows[k][1..]);
            zs_new[k] = low_zeros(new[k]) as u64;
        } else {
            zs_new[k] = low_zeros_from(new[k], p - full[k]) as u64;
        }
    }
}

// Rectangular splitting: blocks of m = pw.len() terms from n = b - 1 down, each one high
// product by x'^s for its s terms and then Horner's x = 1 steps with p(n) x'^(i + 1) in
// place of p(n), so x' never multiplies in a step, grouped as fold_group does. Powers skip
// their zs[i] zero low limbs.
fn rect_hyper<S: WideHyperSeries>(
    a: u64,
    b: u64,
    bit: Bit,
    budget: u64,
    (pw, zs): (&[&mut [u64]], &[u64]),
    acc: &mut [u64],
    tmp: &mut [u64],
    hi_mul: HiMul,
) -> (usize, bool) {
    let (m, pb) = (pw.len() as u64, 64 * pw[0].len() as i64);
    let pow = |i: usize| (&pw[i][zs[i] as usize..], 64 * zs[i] as i64 - pb);
    let (mut len, mut e, mut neg) = (0, 0, false);
    let mut rs = [0u128; GROUP_MAX];
    let mut n = b;
    while n > a {
        let lo = n.saturating_sub(m).max(a);
        len = mul_frac(acc, len, pow((n - lo - 1) as usize).0, tmp, hi_mul);
        let mut j = n;
        while j > lo {
            let coef = |i: u128| (S::p(i), S::q(i), S::r(i));
            let (g, q_all) = group((lo, j), budget, coef, |_, _| true, &mut rs);
            let term = |k: u64| {
                let (x, d) = pow((k - lo) as usize);
                (x, bit(k) + d)
            };
            let st = (&mut len, &mut e, &mut neg);
            fold_group::<S>(acc, st, (j, g, q_all), &mut rs, term);
            j -= g as u64;
        }
        n = lo;
    }
    debug_assert_eq!(e, 0, "rect's accumulator overflowed");
    (len, neg)
}

// Horner needs k >= bits(x) and r(n) <= q(n), and rect also narrow coefficients. One pass.
fn hyper_eligible<S: WideHyperSeries>(a: u64, b: u64, k: u64, x_bits: u64) -> Eligible {
    let mut narrow = true;
    let horner = k >= x_bits
        && (a as u128..b as u128).all(|n| {
            let (p, q, r) = (S::p(n), S::q(n), S::r(n));
            narrow &= (p | q | r) >> 64 == 0;
            r <= q
        });
    Eligible {
        horner,
        rect: horner && narrow,
    }
}

fn bbp_horner<S: WideBBPSeries>(
    shift: u64,
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    acc: &mut [u64],
    t: &mut [u64],
) -> bool {
    let kernel = |bit: Bit, budget, acc: &mut [u64]| horner_bbp::<S>(a, b, bit, budget, acc, t);
    horner_run((shift, a, zeros), out, acc, S::SIGNED, kernel)
}

fn engel_horner<S: WideEngelSeries>(
    shift: u64,
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    acc: &mut [u64],
) -> bool {
    let kernel = |bit: Bit, budget, acc: &mut [u64]| {
        horner_hyper::<EngelHyper<S>>(a, b, bit, budget, None, acc)
    };
    horner_run((shift, a, zeros), out, acc, S::SIGNED, kernel)
}

// `acc` (zero-initialized) and `tmp` hold horner_room limbs; `xn` is normalized x (if x != 1).
fn hyper_horner<S: WideHyperSeries>(
    (k, xn): (u64, Option<&[u64]>),
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    (acc, tmp): (&mut [u64], &mut [u64]),
    hi_mul: HiMul,
) -> bool {
    let x = xn.map(|xn| (xn, tmp, hi_mul));
    let kernel = |bit: Bit, budget, acc: &mut [u64]| horner_hyper::<S>(a, b, bit, budget, x, acc);
    horner_run((k, a, zeros), out, acc, S::SIGNED, kernel)
}

// hyper_horner's buffers, plus m powers of narrow Horner's accumulator length in pw and their
// zero low limb counts in zs.
fn hyper_rect<S: WideHyperSeries>(
    (k, xn): (u64, &[u64]),
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    (acc, tmp): (&mut [u64], &mut [u64]),
    (pw, zs): (&mut [&mut [u64]], &mut [u64]),
    (powers, hi_mul): (RectPowers, HiMul),
) -> bool {
    powers(xn, pw, zs, tmp);
    let kernel = |bit: Bit, budget, acc: &mut [u64]| {
        let p = (&*pw, &*zs);
        rect_hyper::<S>(a, b, bit, budget, p, acc, tmp, hi_mul)
    };
    horner_run((k, a, zeros), out, acc, S::SIGNED, kernel)
}

// Rectangular evaluation at an explicit block length. Used by the default policy too.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn rect_dyn_m<S: WideHyperSeries>(
    ctx: &DynHyperCtx,
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    m: usize,
) -> bool {
    assert!(
        m >= 1 && m as u64 <= b - a,
        "invalid rectangular block length"
    );
    let x = ctx.x.as_deref().expect("rect needs x != 1");
    let n = horner_acc_len(out.len(), true);
    let pw_len = n.checked_mul(m).expect("scratch split size overflow");
    let total = (2 * n)
        .checked_add(x.len())
        .and_then(|s| s.checked_add(m))
        .and_then(|s| s.checked_add(pw_len))
        .expect("scratch split size overflow");
    let mut scratch = DynScratch::acquire_for(total);
    let [acc, tmp, xs, zs, pw_raw] = scratch.get_splits_init([n, n, x.len(), m, pw_len]);
    acc.fill(0);
    let mut pw: Vec<&mut [u64]> = pw_raw.chunks_exact_mut(n).collect();
    let xn = normalize_init(x, xs);
    hyper_rect::<S>(
        (ctx.shift - bits(x), xn),
        a,
        b,
        zeros,
        out,
        (acc, tmp),
        (&mut pw[..], zs),
        (rect_powers_dyn, hi_mul_dyn),
    )
}

// series_eval's dispatch. A dynamic node's pick is a network's (`series.pick_net`, read by
// `Shape::decide_at`), and so is rect's block length (`rect_len.net`), both trained on measured
// times; the fitted runtime equations they replaced went on 2026-11-23 (the pick's) and
// 2026-12-01 (Horner's and rect's, read for the length). Static nodes predict each eligible
// algorithm's time and take the fastest, by the older model, approximate like every static
// decision: each
// algorithm's kernel primitive counts (`Work`), read off the kernels, times one ns constant per
// primitive shared by the three (`series.ns_*`), with products as mul_work's schoolbook limb
// products along mul_static's tiers. See docs/series.md, "Static nodes".

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Family {
    BBP,
    Engel,
    Hyper,
}

// A node part: P, Q or Hyper's R.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Part {
    P,
    Q,
    R,
}

impl Family {
    // A merge's products, as pairs of its children's parts: BBP's lq rp, lp rq and lq rq;
    // Engel's last two; Hyper's rp lr, lr rr, lp rq and lq rq. A leaf's term multiplies
    // each pair's first part by a coefficient.
    fn products(self) -> &'static [(Part, Part)] {
        use Part::*;
        match self {
            Family::BBP => &[(Q, P), (P, Q), (Q, Q)],
            Family::Engel => &[(P, Q), (Q, Q)],
            Family::Hyper => &[(R, P), (R, R), (P, Q), (Q, Q)],
        }
    }
}

// A static algorithm's predicted work, by primitive.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Work {
    // Limbs of div_prim and div_prim2 passes, and Knuth quotient limbs.
    pub div: f64,
    // Limbs times scalar limbs of linear passes: products and multiply-adds by a one- or
    // two-limb scalar, additions, negations, clears and copies.
    pub scalar: f64,
    // Products of multi-limb operands, in schoolbook limb products (mul_work).
    pub product: f64,
    // Horner's and rect's terms, for their group and weight bookkeeping.
    pub term: f64,
    // Kernel calls (passes, products, divisions), for their fixed cost.
    pub call: f64,
    // Limbs of static [u64; N] arrays zero-filled or moved.
    pub fill: f64,
}

// The static model's ns per unit of each kind of work (the `series.ns_*` knobs), read once per
// decision (invariant 7).
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SeriesModel {
    pub div: f64,
    pub scalar: f64,
    pub product: f64,
    pub term: f64,
    pub call: f64,
    pub fill: f64,
}

impl SeriesModel {
    pub fn read() -> Self {
        SeriesModel {
            div: k::series::ns_div(),
            scalar: k::series::ns_scalar(),
            product: k::series::ns_product(),
            term: k::series::ns_term(),
            call: k::series::ns_call(),
            fill: k::series::ns_fill(),
        }
    }
}

impl Work {
    // The predicted time in ns under the model `m`.
    pub fn ns_with(&self, m: &SeriesModel) -> f64 {
        m.div * self.div
            + m.scalar * self.scalar
            + m.product * self.product
            + m.term * self.term
            + m.call * self.call
            + m.fill * self.fill
    }
}

// A static node's predicted ns for each eligible algorithm, and rect's block length.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Costs {
    pub horner: Option<f64>,
    pub rect: Option<(usize, f64)>,
    pub bin_split: Option<f64>,
}

impl Costs {
    pub fn of(&self, alg: SeriesAlg) -> Option<f64> {
        match alg {
            SeriesAlg::Horner => self.horner,
            SeriesAlg::Rect => self.rect.map(|r| r.1),
            SeriesAlg::BinSplit => self.bin_split,
        }
    }

    // A static node's pick: the eligible algorithm with the least predicted time (binary
    // splitting on a tie, and when a prediction isn't a number).
    pub fn pick(&self) -> SeriesAlg {
        let mut best = (SeriesAlg::BinSplit, self.bin_split.unwrap_or(f64::INFINITY));
        for alg in [SeriesAlg::Rect, SeriesAlg::Horner] {
            if let Some(ns) = self.of(alg).filter(|&ns| ns <= best.1) {
                best = (alg, ns);
            }
        }
        best.0
    }
}

/// The small-series table, `series.small` (a measured table, as `mul.kara` is): what to run for a
/// short series without reading the network. It is a two-input table whose row key is
/// `kind * SMALL_ROWS + the frame's bucket` (`small_frame`: the octave of its limbs, to 65535)
/// and whose other input is the terms; a cell is an index into `SMALL_PICKS`, the last of which
/// hands the range to the network. A kind (`SMALL_KINDS`, the table's class) is the family and
/// x's width: BBP, Engel, and Hyper with no x, an x of up to a limb, of 2 limbs, of 3-16, of
/// 17-32, or of more. The tuner measures it (since 2026-11-12, the user's decision: a table
/// comes from timings at each of its indices, never from the fits): at each index it times a
/// spread of synthetic series of the kind (coefficients of 8, 16, 32 and 62 bits, with and
/// without an r, at one or two widths of x), each summed by every algorithm that can, with the
/// decision itself. The cell is the pick that costs them least together, and handing the range
/// to the network is one of the picks: where no one algorithm serves the kind's spread, the cell
/// hands it on and the row goes on. A row ends where the decision is within the tuning
/// system's share of every one of them (`tuner/tables.rs`, `tuner/sections/series.rs`).
///
/// The layout is the table's size, and the user's choice (2026-11-12: kinds alone, with no
/// bucket of q's bits and no flag for an r past 1; "That is roughly the size I want cahces to be
/// at"). With ten kinds of x, four buckets of q and the r flag (72 classes, each timed on one
/// series) the M1's table was 1873 change points and its picks lost 0.8% on the mean and 1.7% of
/// the time on unseen short series; with these eight kinds it is 218, and they lose 1.5% and
/// 2.3% (worst 45% in both). What can't be merged is x's width at its wide end: with an x past
/// 16 limbs as one kind, a series at an x of 414 limbs was read off a row timed at 28 and 48
/// and ran 426% slow, which is why an x past 32 limbs is a kind of its own. An index on the two
/// ratios rho and beta in place of the frame and the terms lost 10% at every grain: half the
/// short series have no x (rho is 0), and what decides a short series is its fixed costs, which
/// follow the raw sizes. A changed layout needs the series section's `derive` number raised
/// (`tuning/schema.rs`), so a table of the old layout is not read as one of the new, and the
/// table measured again (`cargo tune tune series --tables`).
#[doc(hidden)]
pub const SMALL_PICKS: [Option<SeriesAlg>; 4] = [
    Some(SeriesAlg::Horner),
    Some(SeriesAlg::Rect),
    Some(SeriesAlg::BinSplit),
    None,
];
#[doc(hidden)]
pub const SMALL_ROWS: usize = 16;
#[cfg(feature = "std")]
#[doc(hidden)]
pub const SMALL_KINDS: usize = 8;

/// A Hyper range's kind in the table, by x's bits (0: x = 1).
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn small_kind_hyper(x_bits: u64) -> usize {
    match x_bits.div_ceil(64) {
        0 => 2,
        1 => 3,
        2 => 4,
        3..=16 => 5,
        17..=32 => 6,
        _ => 7,
    }
}

/// The table's class of a kind (0: BBP, 1: Engel, `small_kind_hyper`) with q and r of these
/// bits at the range's midpoint (r's 0 without one): the kind itself, and None past 64 bits,
/// which the table doesn't hold (its series are of narrow coefficients).
#[doc(hidden)]
pub fn small_class(kind: usize, q_bits: u64, r_bits: u64) -> Option<usize> {
    (q_bits <= 64 && r_bits <= 64).then_some(kind)
}

/// A frame's bucket in the table, the octave of its limbs: 1, 2-3, 4-7, ... to 32768-65535
/// (`SMALL_ROWS` buckets). None from 65536 limbs. Every series whose decision is past the rule's
/// share has to have a bucket: what decides past the table learns the longer ones, and is far
/// off on a short one (under the equations it had before the network, a 3-term series in 648
/// limbs, when the buckets stopped at 255, ran 66% slow by their pick).
#[doc(hidden)]
pub fn small_frame(len: usize) -> Option<usize> {
    match len {
        0 | 65536.. => None,
        _ => Some(len.ilog2() as usize),
    }
}

/// The frames a bucket of `small_frame` holds, first and last.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn small_frame_span(bucket: usize) -> (usize, usize) {
    (1 << bucket, (2 << bucket) - 1)
}

/// The table's pick for a class, a frame and a term count, at an explicit table: None where it
/// hands the range to the network (and for a frame past the table's buckets).
#[doc(hidden)]
pub fn small_pick(
    table: &crate::tuning::table::Table2,
    class: usize,
    len: usize,
    terms: u64,
) -> Option<SeriesAlg> {
    let pick = table.pick(
        class * SMALL_ROWS + small_frame(len)?,
        terms.min(u32::MAX as u64) as usize,
    );
    SMALL_PICKS.get(pick).copied().flatten()
}

/// Frame / tree-width threshold in limbs from which a dynamic series can use the pool
/// (`series_net.rs` and `rect_len.rs` share this threshold). Below it, dispatchers pass
/// `threads = 1` (`plog2(1) = 0.0`) without querying `pool_width()`, keeping small series off
/// rayon's global pool and matching council training inputs (`Cand::pool`).
#[cfg(feature = "std")]
#[doc(hidden)]
pub const SERIES_NET_POOL_FROM: usize = 128;

// The pick network's widths (`series.pick_net`): its inputs are `Shape::inputs`.
#[cfg(feature = "std")]
const NET_IN: usize = crate::tuning::dims::series::PICK_NET_IN;
#[cfg(feature = "std")]
const NET_HIDDEN: usize = crate::tuning::dims::series::PICK_NET_HIDDEN;
#[cfg(feature = "std")]
const NET_OUT: usize = crate::tuning::dims::series::PICK_NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(NET_IN == Shape::INPUTS.len());

/// Rect's block lengths for a dynamic node, a logit of `rect_len.net` each: round(√2^i) for i
/// from 0 to 20, 1 to 1,024 (√2 rounds to 1 again: 20 rungs; docs/series.md, "Rect's block
/// length"). Rect's time is flat near its best length
/// but for dips where a length fits its powers' rounds or the blocks, so a ladder this fine
/// loses 0.5% to the best length where powers of two lose 3% (the test of 2026-12-01).
#[cfg(feature = "std")]
#[doc(hidden)]
pub const RECT_LADDER: [usize; 20] = [
    1, 2, 3, 4, 6, 8, 11, 16, 23, 32, 45, 64, 91, 128, 181, 256, 362, 512, 724, 1024,
];

// The block length network's widths (`rect_len.net`): `Shape::inputs()[3..]` (dropping the three
// constant family flags since only Hyper uses rect), a logit a rung.
#[cfg(feature = "std")]
const LEN_IN: usize = crate::tuning::dims::rect_len::NET_IN;
#[cfg(feature = "std")]
const LEN_HIDDEN: usize = crate::tuning::dims::rect_len::NET_HIDDEN;
#[cfg(feature = "std")]
const LEN_OUT: usize = crate::tuning::dims::rect_len::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(LEN_IN == Shape::RECT_INPUTS.len() && LEN_OUT == RECT_LADDER.len());

/// The rungs of `RECT_LADDER` a range of `terms` allows: those under it, and the first at or past
/// it, which runs at `terms` (every term in one block, which needs no block product).
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn rect_rungs(terms: u64) -> usize {
    (RECT_LADDER
        .iter()
        .take_while(|&&m| (m as u64) < terms)
        .count()
        + 1)
    .min(RECT_LADDER.len())
}

/// Rung `i`'s block length on a range of `terms`: within 1 and `terms` for every rung it allows.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn rect_rung_len(i: usize, terms: u64) -> usize {
    RECT_LADDER[i].min(usize::try_from(terms).unwrap_or(usize::MAX))
}

// What the static cost model sees of a call, O(1) from the series at its midpoint.
// Pure `core`: no `log2`, Gauss-point, or Stirling math.
#[doc(hidden)]
pub struct CoreShape {
    family: Family,
    t: u64,
    len: usize,
    zeros: usize,
    // Horner's frame shift per term, x's limbs (0 for x = 1), and the leaves' shift per term.
    k: u64,
    xl: usize,
    shift: u64,
    signed: bool,
    // q(n)'s and p(n)'s bits at the midpoint.
    qb: u64,
    pb: u64,
    // The range's P (Node::limbs before N's cap), Q and R, in limbs.
    p: u64,
    q: u64,
    r: u64,
    // N for static nodes, 0 for dynamic ones.
    cap: usize,
    // Node::leaf_limbs() and leaf_terms().
    leaf: (u64, u64),
}

// What a dynamic node's dispatch networks see of a call: `CoreShape` plus the `std`-only NN
// features (`rb, xb, lq, lr, gq, qs, q1`).
#[cfg(feature = "std")]
#[doc(hidden)]
pub struct Shape {
    core: CoreShape,
    // r(n)'s bits at the midpoint, x's bits, and log2 of q(n) and of r(n): the bits a term adds
    // to Q and (with x's) to R.
    rb: u64,
    xb: u64,
    lq: f64,
    lr: f64,
    // log2 of q(n) at the range's two Gauss points, whose mean is lq: what a group of Horner's
    // holds is a whole number of terms at each.
    gq: [f64; 2],
    // The bits of the range's ∏q, which Horner's groups divide among them.
    qs: f64,
    // Whether the first term's q is 1: a group that holds that term alone divides by nothing.
    q1: bool,
}

// A pass by a `limbs`-limb scalar, per limb: mul_prim2 costs about four mul_prim passes.
fn scalar_units(limbs: usize) -> f64 {
    (limbs * limbs) as f64
}

struct RectFixed {
    p: usize,
    g: u64,
    limbs: (usize, usize),
    steps: f64,
    top: f64,
    power: f64,
}

// Limbs of a coefficient or weight of `bits` bits: one or two.
fn coef_limbs(bits: u64) -> usize {
    1 + usize::from(bits > 64)
}

impl CoreShape {
    // A range's CoreShape and midpoint `r` bit-length (0 unless Hyper): the frame shifts
    // k = shift - bits(x) a term, and P (the tree's width) is the larger of Q 2^(shift t) and
    // R x^t, as Node::limbs estimates it. Evaluates p(mid), q(mid), and (for Hyper) r(mid) once.
    fn new_with_rb<N: Node>(
        family: Family,
        (a, b): (u64, u64),
        (len, zeros): (usize, usize),
        (shift, x_bits, xl, signed): (u64, u64, usize, bool),
        (p, q, r): (
            impl Fn(u128) -> u128,
            impl Fn(u128) -> u128,
            impl Fn(u128) -> u128,
        ),
        cap: usize,
    ) -> (CoreShape, u64) {
        let t = b - a;
        let mid = (a + t / 2) as u128;
        let qb = bit_len128(q(mid));
        let pb = bit_len128(p(mid));
        let (rb, rl) = if family == Family::Hyper {
            let rb = bit_len128(r(mid));
            (rb, limbs_from_bits(t, rb, x_bits))
        } else {
            (0, 0)
        };
        (
            CoreShape {
                family,
                t,
                len,
                zeros,
                k: shift.saturating_sub(x_bits),
                xl,
                shift,
                signed,
                qb,
                pb,
                p: limbs_from_bits(t, qb, shift).max(rl),
                q: limbs_from_bits(t, qb, 0),
                r: rl,
                cap,
                leaf: (N::leaf_limbs(), N::leaf_terms()),
            },
            rb,
        )
    }

    // A range's CoreShape: pure `core`, with no Gauss/Stirling/log2 features.
    fn new<N: Node>(
        family: Family,
        range: (u64, u64),
        out: (usize, usize),
        params: (u64, u64, usize, bool),
        coefs: (
            impl Fn(u128) -> u128,
            impl Fn(u128) -> u128,
            impl Fn(u128) -> u128,
        ),
        cap: usize,
    ) -> CoreShape {
        Self::new_with_rb::<N>(family, range, out, params, coefs, cap).0
    }

    // A static node's algorithm and rect's block length: the least of its model's predictions.
    fn decide_model(&self, ok: Eligible) -> (SeriesAlg, Option<usize>) {
        let costs = self.costs(ok, None);
        (costs.pick(), costs.rect.map(|r| r.0))
    }

    // A static node's prediction of every eligible algorithm, rect's at block length m (None: its
    // model's), by the shared prices over `Work` (approximate, like every static decision): its
    // dispatch takes the least. A dynamic node has none: its pick and rect's length are networks'.
    fn costs(&self, ok: Eligible, m: Option<usize>) -> Costs {
        assert!(self.stat(), "a dynamic node has no cost model");
        let model = SeriesModel::read();
        let rect = |m| match m {
            Some(m) => (m, self.rect(&self.rect_fixed(), m)),
            None => self.rect_best(),
        };
        Costs {
            horner: ok.horner.then(|| self.horner().ns_with(&model)),
            rect: ok
                .rect
                .then(|| rect(m))
                .map(|(m, w)| (m, w.ns_with(&model))),
            bin_split: Some(self.bin_split().ns_with(&model)),
        }
    }

    // Rect's block length, as a static run takes it when none is given: its model's.
    fn rect_model_len(&self) -> usize {
        self.rect_best().0
    }

    fn stat(&self) -> bool {
        self.cap != 0
    }

    // Limbs of `arrays` static [u64; N] arrays.
    fn fill(&self, arrays: f64) -> f64 {
        arrays * self.cap as f64
    }

    // Terms per division in an acc-limb accumulator, as `group` stops: Q = ∏q within the
    // budget, and p Q within 128 bits.
    fn group(&self, acc: usize) -> u64 {
        let q = self.qb.max(1);
        let g = (group_budget(acc, self.len) / q).min(128u64.saturating_sub(self.pb) / q);
        g.clamp(1, GROUP_MAX as u64)
    }

    // Limbs of a group's R (at most its Q) and of its terms' weights p Q / q.
    fn group_limbs(&self, g: u64) -> (usize, usize) {
        let q = (g * self.qb).min(128);
        (coef_limbs(q), coef_limbs((q + self.pb).min(128)))
    }

    // The frame's limbs summed over terms 1, 1 + stride, ... up to t, in an acc-limb
    // accumulator: term i spans about w + 1 - k i / 64 limbs, capped at acc.
    fn frame(&self, t: u64, acc: usize, stride: u64) -> f64 {
        let (g, top, cap) = (
            stride.max(1),
            (self.len + self.zeros + HORNER_GUARD + 1) as u64,
            acc as u64,
        );
        // How many of the sampled terms lie at or before term i.
        let count = |i: u64| if i == 0 { 0 } else { (i.min(t) - 1) / g + 1 };
        if self.k == 0 {
            return (cap.min(top) * count(t)) as f64;
        }
        // Terms up to i = (top - cap) / s span the whole accumulator, and those below top / s
        // part of it, with s = k / 64 limbs a term.
        let full = count(64 * top.saturating_sub(cap) / self.k);
        let n = (count((64 * top - 1) / self.k) - full) as f64;
        let (full, s, g) = (full as f64, self.k as f64 / 64.0, g as f64);
        let linear = n * (top as f64 - s) - s * g * (2.0 * full + n - 1.0) * n / 2.0;
        full * cap as f64 + linear.max(0.0)
    }

    // The static nodes' counts from here to `bin_split`. Horner: per group a division, BBP's
    // temp clear and add, and Hyper's product by R; per term its weight's add and bookkeeping,
    // and with x a product by r and a high product by x. A signed term usually flips the sum's
    // sign, negating the active limbs.
    fn horner(&self) -> Work {
        // Eligibility already requires a narrow series where only narrow Horner fits.
        let acc = horner_room(self.len, true, self.cap);
        let (g, t) = (self.group(acc), self.t as f64);
        let (steps, groups) = (self.frame(self.t, acc, 1), self.frame(self.t, acc, g));
        let n_groups = self.t.div_ceil(g) as f64;
        let mut work = Work {
            div: groups,
            term: t,
            call: n_groups + 2.0 * t,
            // A static Horner's N-limb buffers (acc and t; acc; acc, tmp and xs), priced as the
            // zeroed arrays they were when ns_fill was fitted. They are unfilled scratch now, so
            // this over-charges until the static model is refitted (docs/series.md).
            fill: self.fill(match self.family {
                Family::BBP => 2.0,
                Family::Engel => 1.0,
                Family::Hyper => 3.0,
            }),
            ..Work::default()
        };
        match (self.family, self.xl) {
            (Family::BBP, _) => {
                work.scalar = 2.0 * groups;
                work.call += 2.0 * n_groups;
            }
            (Family::Engel, _) => (),
            (Family::Hyper, 0) => {
                work.scalar = groups * scalar_units(self.group_limbs(g).0);
                work.call += n_groups;
            }
            (Family::Hyper, xl) => {
                let r = scalar_units(coef_limbs(self.qb));
                work.scalar = steps * (r + 1.0);
                work.product = steps * mul_work(acc, xl.min(acc)) / acc as f64;
                work.call += 3.0 * t;
            }
        }
        if self.signed {
            work.scalar += steps;
        }
        work
    }

    // Rect's work that doesn't depend on its block length.
    fn rect_fixed(&self) -> RectFixed {
        let p = horner_acc_len(self.len, true);
        let g = self.group(p);
        RectFixed {
            p,
            g,
            limbs: self.group_limbs(g),
            steps: self.frame(self.t, p, 1),
            top: self.frame(1, p, 1),
            power: mul_work(p, self.xl.max(1)),
        }
    }

    // Powers x'^2..x'^m, a high product by x'^m per block before its terms, and grouped
    // scalar steps adding weights times the powers' significant limbs.
    fn rect(&self, f: &RectFixed, m: usize) -> Work {
        let (p, xl, (rl, wl)) = (f.p, self.xl.max(1), f.limbs);
        let (mf, t) = (m as f64, self.t as f64);
        // Groups don't cross a block: ⌈m / g⌉ divisions a block.
        let per_block = (m as u64).div_ceil(f.g) as f64;
        let tops = self.frame(self.t, p, m as u64);
        let n_blocks = self.t.div_ceil(m as u64) as f64;
        let groups = tops * per_block;
        // A block's product comes before its terms, at the deeper block's top limbs.
        let blocks = tops - f.top;
        // The mean of min(p, j xl) over j = 1..=m.
        let short = (p / xl).min(m);
        let adds = (xl * short * (short + 1) / 2 + (m - short) * p) as f64 / mf;
        let block = mul_work(p, (m * xl).min(p)) / p as f64;
        let flips = if self.signed { f.steps } else { 0.0 };
        Work {
            div: groups,
            scalar: groups * scalar_units(rl) + t * adds * scalar_units(wl) + blocks + flips,
            product: (mf - 1.0) * f.power + blocks * block,
            term: t,
            call: mf + n_blocks * (2.0 + 2.0 * per_block) + 2.0 * wl as f64 * t,
            // The powers and Horner's three buffers, priced as zeroed arrays: as horner's.
            fill: self.fill((RECT_MAX_M + 3) as f64),
        }
    }

    // Rect's block length and work: the fastest of the balance of block products against
    // powers and term adds, 1, and the length whose power first fills the accumulator.
    fn rect_best(&self) -> (usize, Work) {
        let hi = RECT_MAX_M
            .min(usize::try_from(self.t).unwrap_or(usize::MAX))
            .max(1);
        let (f, xl) = (self.rect_fixed(), self.xl.max(1));
        let model = SeriesModel::read();
        // Time ~ a / m + b m: full blocks and their divisions against the powers and the
        // growth of the term adds while powers are short.
        let a = model.product * f.steps / f.p as f64 * mul_work(f.p, f.p) + model.div * f.steps;
        let b = model.product * f.power + model.scalar * self.t as f64 * xl as f64 / 2.0;
        let ms = [
            fmath::round(fmath::sqrt(a / b)) as usize,
            1,
            f.p.div_ceil(xl),
        ]
        .map(|m| m.clamp(1, hi));
        let mut best = (0, Work::default(), f64::INFINITY);
        for (i, &m) in ms.iter().enumerate() {
            if ms[..i].contains(&m) {
                continue;
            }
            let w = self.rect(&f, m);
            let ns = w.ns_with(&model);
            // The first candidate always stands, so an infinite or NaN prediction (a model
            // coefficient at its maximum) still gives a valid block length.
            if best.0 == 0 || ns < best.2 {
                best = (m, w, ns);
            }
        }
        (best.0, best.1)
    }

    // A static tree: leaves (each term a scalar pass per merge product), merges level by level,
    // and finalize's reciprocal and high product.
    fn bin_split(&self) -> Work {
        let (fam, t, n) = (self.family, self.t as f64, self.cap as f64);
        let parts = if fam == Family::Hyper { 3.0 } else { 2.0 };
        // Levels of splits: a node at level d has t / 2^d terms and E / 2^d limbs, capped at N.
        let (e, cap) = (self.p.max(1) as u128, self.cap as u128);
        let (leaf_limbs, leaf_terms) = (self.leaf.0 as u128, self.leaf.1.max(1) as u128);
        let mut d = 0;
        while d < 60 {
            let small = e < leaf_limbs << d || cap < leaf_limbs;
            if self.t as u128 <= leaf_terms << d || small && e <= cap << d {
                break;
            }
            d += 1;
        }
        let leaves = (1u64 << d) as f64;
        // A part's limbs at level j, and its product with another's.
        let part = |x: Part, j: i32| {
            let l = match x {
                Part::P => self.p,
                Part::Q => self.q,
                Part::R => self.r,
            };
            (l.max(1) as f64 / (1u64 << j) as f64).min(n)
        };
        let product = |a: f64, b: f64| {
            mul_work(
                fmath::ceil(a).max(1.0) as usize,
                fmath::ceil(b).max(1.0) as usize,
            )
        };
        let pairs = fam.products();
        let (mut merges, mut passes) = (0.0, 0.0);
        for j in 0..d as i32 {
            let level: f64 = pairs
                .iter()
                .map(|&(a, b)| product(part(a, j + 1), part(b, j + 1)))
                .sum();
            let nodes = (1u64 << j) as f64;
            merges += nodes * level;
            // The merged P is shifted into place and summed: two passes.
            passes += nodes * 2.0 * part(Part::P, j);
        }
        // A leaf term multiplies each part, about half built, by a coefficient, and an x-leaf
        // term also its running term, about xl limbs a term, by x.
        let (d, cl) = (d as i32, coef_limbs(self.qb.max(self.pb)));
        // P's 2^shift moves P by whole limbs, and bit-shifts it unless the shift's low bits
        // fit beside q(n) in the multiplier (mul_shl).
        let (whole, bits) = (
            self.shift >= 64,
            self.shift % 64 > 64u64.saturating_sub(self.qb),
        );
        let units = |x: Part| match x {
            Part::R if self.xl != 0 => scalar_units(2),
            Part::P => scalar_units(cl) + f64::from(u8::from(whole) + u8::from(bits)),
            _ => scalar_units(cl),
        };
        let leaf_term: f64 = pairs
            .iter()
            .map(|&(a, _)| part(a, d) / 2.0 * units(a))
            .sum();
        let (mut leaf_product, mut leaf_calls, mut leaf_terms) = (0.0, pairs.len() as f64, 0.0);
        let mut leaf_arrays = 2.0 * parts;
        if self.xl != 0 {
            // An x-leaf's term multiplies its running term by x, adds it to P and multiplies
            // it by r(n) in two-limb passes.
            leaf_product = t * product(t / leaves * self.xl as f64 / 2.0, self.xl as f64);
            leaf_calls += 1.0;
            leaf_arrays += 2.0;
            leaf_terms = t;
        }
        // Finalize: a reciprocal of f limbs and a high product.
        let f = self.len + 2;
        let ql = (self.q.max(1) as usize).min(f);
        let finalize = ((f * ql) as f64).min(2.0 * mul_work(f, f)) + mul_work(f, f);
        let merge_n = leaves - 1.0;
        Work {
            div: f as f64,
            scalar: t * leaf_term + passes,
            product: merges + leaf_product + finalize,
            term: leaf_terms,
            call: t * leaf_calls + merge_n * (pairs.len() + 1) as f64 + 4.0,
            // Leaves' and merges' parts (arrays, still filled and moved), and finalize's
            // reciprocal and product (unfilled scratch now, priced as arrays: as horner's).
            fill: self.fill(leaves * leaf_arrays + merge_n * (parts + 1.0) + 4.0),
        }
    }
}

#[cfg(feature = "std")]
impl Shape {
    // A dynamic range's Shape: CoreShape plus Gauss/Stirling/log2 NN features.
    fn new<N: Node>(
        family: Family,
        (a, b): (u64, u64),
        (len, zeros): (usize, usize),
        (shift, x_bits, xl, signed): (u64, u64, usize, bool),
        (p, q, r): (
            impl Fn(u128) -> u128,
            impl Fn(u128) -> u128,
            impl Fn(u128) -> u128,
        ),
    ) -> Shape {
        let (core, rb) = CoreShape::new_with_rb::<N>(
            family,
            (a, b),
            (len, zeros),
            (shift, x_bits, xl, signed),
            (p, &q, &r),
            0,
        );
        // The mean of log2 f over the range, from the two Gauss points (the midpoint alone is
        // half a bit high for a coefficient that grows like n).
        // log2 to within 0.01, without libm: the bit length and a parabola across the top bits,
        // using IEEE-754 exponent/mantissa bit-packing (bit-exact with `(top >> 75) / 2^52 - 1`).
        let log2 = |v: u128| {
            if v <= 1 {
                return 0.0;
            }
            let lz = v.leading_zeros();
            let b = 127 - lz;
            let f = f64::from_bits(
                0x3FF0_0000_0000_0000 | (((v << lz) >> 75) as u64 & ((1 << 52) - 1)),
            ) - 1.0;
            b as f64 + f + 0.344 * f * (1.0 - f)
        };
        let at = |x: f64| a as u128 + (((b - a) as f64 * x) as u128).min((b - a - 1) as u128);
        let (lo, hi) = (at(0.211_324_865), at(0.788_675_135));
        let gq = [log2(q(lo)), log2(q(hi))];
        let lq = (gq[0] + gq[1]) / 2.0;
        let lr = if family == Family::Hyper {
            (log2(r(lo)) + log2(r(hi))) / 2.0
        } else {
            0.0
        };
        // The bits of ∏q over the range. For a q that grows, as c n^d through the two Gauss
        // points, summed by Stirling's formula: their mean alone is 2-3.5% high for q(n) = n
        // from n = 1 (the sum of a logarithm from near its singularity), and whether a range
        // makes one group or two turns on less.
        let qs = {
            let t = (b - a) as f64;
            let (l0, l1) = if (gq[1] - gq[0]).abs() <= 0.02 * lq.max(1.0) {
                (0.0, 0.0)
            } else {
                (log2(lo), log2(hi))
            };
            // A q of one size needs none of it (and the dispatch pays for every logarithm).
            if l1 <= l0 {
                t * lq
            } else {
                let d = (gq[1] - gq[0]) / (l1 - l0);
                // log2 n!, to a hundredth of a bit from n = 1.
                let lf = |n: u64| {
                    if n <= 1 {
                        return 0.0;
                    }
                    let (x, l) = (n as f64, log2(n as u128));
                    x * (l - core::f64::consts::LOG2_E) + 0.5 * (2.651_496_129 + l) + 0.120_224 / x
                };
                let (most, least) = (t * gq[0].max(gq[1]), t * gq[0].min(gq[1]));
                (t * (gq[0] - d * l0) + d * (lf(b - 1) - lf(a.saturating_sub(1))))
                    .clamp(least, most)
            }
        };
        Shape {
            core,
            rb,
            xb: x_bits,
            lq,
            lr,
            gq,
            qs,
            q1: q(a as u128) == 1,
        }
    }

    /// rho: x's bits over the bits a term fixes (the frame's bits over the terms). It is what
    /// rect against Horner turns on: once a block's power fills the frame, rect's products by x
    /// come to about 2 / sqrt(rho) of Horner's. 0 without an x.
    pub fn rho(&self) -> f64 {
        self.xb as f64 * self.core.t as f64 / (64.0 * self.core.len as f64)
    }

    /// x's limbs (0 without an x).
    pub fn x_limbs(&self) -> usize {
        self.core.xl
    }

    /// beta: the exact fraction's width, the tree's P, over the frame. Binary splitting's
    /// numbers are that fraction's, so its work follows beta where Horner's and rect's follow
    /// the frame. (P carries the shift as well as x and the coefficients, so this is at most 1
    /// above (x's bits + the coefficients') over the bits a term fixes.)
    pub fn beta(&self) -> f64 {
        self.core.p as f64 / self.core.len as f64
    }

    /// The names of `dials`' numbers.
    pub const DIALS: [&'static str; 13] = [
        "family", "terms", "len", "zeros", "k", "shift", "x_bits", "x_limbs", "q_bits", "r_bits",
        "lq", "lr", "p_limbs",
    ];

    /// The shape's own numbers, for the tuner's dumps (`DIALS`): the family (0 BBP, 1 Engel,
    /// 2 Hyper), the terms, the output's limbs and the zero limbs above it, the frame's and the
    /// leaves' shift a term, x's bits and limbs, q's and r's bits at the midpoint and log2 of
    /// each, and P's limbs.
    pub fn dials(&self) -> [f64; 13] {
        let c = &self.core;
        [
            c.family as u8 as f64,
            c.t as f64,
            c.len as f64,
            c.zeros as f64,
            c.k as f64,
            c.shift as f64,
            self.xb as f64,
            c.xl as f64,
            c.qb as f64,
            self.rb as f64,
            self.lq,
            self.lr,
            c.p as f64,
        ]
    }

    /// The names of `inputs`' numbers, and their groups in order: (name, how many).
    pub const INPUTS: [&'static str; 26] = [
        "bbp",
        "engel",
        "hyper",
        "terms",
        "len",
        "zeros",
        "k",
        "shift",
        "x_bits",
        "x_limbs",
        "q_bits",
        "r_bits",
        "p_bits",
        "lq",
        "lr",
        "gq0",
        "gq1",
        "qs",
        "q1",
        "p_limbs",
        "q_limbs",
        "r_limbs",
        "signed",
        "len_octave",
        "p_octave",
        "threads",
    ];
    pub const INPUT_GROUPS: [(&'static str, usize); 10] = [
        ("kind", 3),
        ("call", 3),
        ("shifts", 2),
        ("x", 2),
        ("coefficients", 5),
        ("growth of q", 4),
        ("exact fraction", 3),
        ("sign", 1),
        ("transform position", 2),
        ("pool", 1),
    ];
    /// Inputs of `rect_len.net`: `INPUTS[3..]` (omitting the three constant family flags since
    /// only Hyper is eligible for rectangular splitting).
    pub const RECT_INPUTS: [&'static str; Self::INPUTS.len() - 3] = {
        let mut out = [""; Self::INPUTS.len() - 3];
        let mut i = 0;
        while i < out.len() {
            out[i] = Self::INPUTS[i + 3];
            i += 1;
        }
        out
    };
    pub const RECT_INPUT_GROUPS: [(&'static str, usize); Self::INPUT_GROUPS.len() - 1] = {
        let mut out = [("", 0); Self::INPUT_GROUPS.len() - 1];
        let mut i = 0;
        while i < out.len() {
            out[i] = Self::INPUT_GROUPS[i + 1];
            i += 1;
        }
        out
    };

    /// What a dispatch network sees of the shape on a pool of `threads` (docs/nn_dispatch.md):
    /// the family as three flags, sizes as `plog2(v + 1)`, the logarithms as they are, the
    /// frame's and P's places in their octaves, and the thread count. A dynamic node's.
    pub fn inputs(&self, threads: usize) -> [f32; Self::INPUTS.len()] {
        use crate::utils::net::{octave, plog2};
        let c = &self.core;
        let size = |v: u64| plog2(v.saturating_add(1));
        let flag = |b: bool| b as u8 as f32;
        [
            flag(c.family == Family::BBP),
            flag(c.family == Family::Engel),
            flag(c.family == Family::Hyper),
            size(c.t),
            size(c.len as u64),
            size(c.zeros as u64),
            size(c.k),
            size(c.shift),
            size(self.xb),
            size(c.xl as u64),
            size(c.qb),
            size(self.rb),
            size(c.pb),
            self.lq as f32,
            self.lr as f32,
            self.gq[0] as f32,
            self.gq[1] as f32,
            size(self.qs as u64),
            flag(self.q1),
            size(c.p),
            size(c.q),
            size(c.r),
            flag(c.signed),
            octave(c.len as u64),
            octave(c.p),
            plog2(threads as u64),
        ]
    }

    /// Whether `series.pick_net` can use the thread pool (`len.max(tree) >= 128`), matching
    /// `series_net.rs`'s `Cand::pool`.
    pub fn series_net_pool(&self) -> bool {
        (self.core.len as u64).max(self.core.p) >= SERIES_NET_POOL_FROM as u64
    }

    /// Whether `rect_len.net` can use the thread pool (`len >= 128`), matching
    /// `rect_len.rs`'s `Cand::pool`.
    pub fn rect_net_pool(&self) -> bool {
        self.core.len >= SERIES_NET_POOL_FROM
    }

    // A dynamic node's algorithm and rect's block length: by its networks (`series.pick_net`,
    // `rect_len.net`), querying `pool_width()` only when `series_net_pool()` holds.
    fn decide_net(&self, ok: Eligible) -> (SeriesAlg, Option<usize>) {
        self.decide_with(ok, k::series::pick_net(), k::rect_len::net(), pool_width)
    }

    /// Like `decide_at`, querying `threads` lazily only when `series_net_pool()` holds.
    /// When `rect_len.net` is evaluated for `SeriesAlg::Rect`, its `threads` feature is gated by
    /// `rect_net_pool()` (`len >= 128`) so it matches `rect_len_at` and `RectStack`'s training.
    #[doc(hidden)]
    pub fn decide_with(
        &self,
        ok: Eligible,
        net: &[f32],
        len_net: &[f32],
        threads: impl FnOnce() -> usize,
    ) -> (SeriesAlg, Option<usize>) {
        let t = if self.series_net_pool() { threads() } else { 1 };
        let mut x = self.inputs(t);
        let pick = crate::utils::net::pick::<NET_IN, NET_HIDDEN, NET_OUT, 3>(
            net,
            &x,
            [ok.horner, ok.rect, true],
        );
        let alg = [SeriesAlg::Horner, SeriesAlg::Rect, SeriesAlg::BinSplit][pick];
        (
            alg,
            (alg == SeriesAlg::Rect).then(|| {
                if !self.rect_net_pool() {
                    x[NET_IN - 1] = 0.0;
                }
                rect_rung_len(self.rung_of(len_net, &x), self.core.t)
            }),
        )
    }

    /// A dynamic node's decision at explicit networks and thread count (invariant 6): the
    /// greatest logit of `net` among the algorithms that can sum the range, and where that is
    /// rect, its block length by `len_net` from the same inputs (`rect_len_at`), whatever the
    /// weights are.
    pub fn decide_at(
        &self,
        ok: Eligible,
        net: &[f32],
        len_net: &[f32],
        threads: usize,
    ) -> (SeriesAlg, Option<usize>) {
        self.decide_with(ok, net, len_net, || threads)
    }

    /// Like `rect_len_at`, querying `threads` lazily only when `rect_net_pool()` holds.
    #[doc(hidden)]
    pub fn rect_len_with(&self, net: &[f32], threads: impl FnOnce() -> usize) -> usize {
        rect_rung_len(self.rect_rung_with(net, threads), self.core.t)
    }

    /// A dynamic node's rect block length at an explicit network and thread count (invariant
    /// 6): the rung of `RECT_LADDER` of the greatest logit among those the range allows
    /// (`rect_rungs`), whatever the weights are, so within 1 and the range's terms.
    pub fn rect_len_at(&self, net: &[f32], threads: usize) -> usize {
        self.rect_len_with(net, || threads)
    }

    /// Like `rect_rung_at`, querying `threads` lazily only when `rect_net_pool()` holds.
    #[doc(hidden)]
    pub fn rect_rung_with(&self, net: &[f32], threads: impl FnOnce() -> usize) -> usize {
        let t = if self.rect_net_pool() { threads() } else { 1 };
        self.rung_of(net, &self.inputs(t))
    }

    /// The rung `rect_len_at` takes.
    pub fn rect_rung_at(&self, net: &[f32], threads: usize) -> usize {
        self.rect_rung_with(net, || threads)
    }

    fn rung_of(&self, net: &[f32], x: &[f32; NET_IN]) -> usize {
        let n = rect_rungs(self.core.t);
        let rx: &[f32; LEN_IN] = (&x[3..]).try_into().expect("rect_len drops family flags");
        crate::utils::net::pick::<LEN_IN, LEN_HIDDEN, LEN_OUT, LEN_OUT>(
            net,
            rx,
            core::array::from_fn(|i| i < n),
        )
    }

    // Rect's block length for a dynamic run: its network's, querying `pool_width()` only when
    // `rect_net_pool()` holds.
    fn rect_net_len(&self) -> usize {
        self.rect_len_with(k::rect_len::net(), pool_width)
    }
}

#[cfg(feature = "std")]
macro_rules! impl_dyn_decide {
    () => {
        const TABLED: bool = true;

        fn decide(
            ctx: &Self::Ctx,
            a: u64,
            b: u64,
            len: usize,
            zeros: usize,
        ) -> (SeriesAlg, Option<usize>) {
            Self::shape(ctx, a, b, len, zeros).decide_net(Self::eligible(ctx, a, b, len, zeros))
        }
    };
}

macro_rules! impl_shift_series_common {
    (@dyn $family:expr, $kind:literal) => {
        impl_dyn_decide!();

        fn eligible(_: &Shift, _: u64, _: u64, _: usize, _: usize) -> Eligible {
            Eligible {
                horner: true,
                rect: false,
            }
        }

        fn small_class(_: &Shift, a: u64, b: u64) -> Option<usize> {
            small_class($kind, bit_len128(S::q((a + (b - a) / 2) as u128)), 0)
        }

        fn core_shape(ctx: &Shift, a: u64, b: u64, len: usize, zeros: usize) -> CoreShape {
            let coefs = (S::p, S::q, |_| 0);
            let k = (ctx.0, 0, 0, S::SIGNED);
            CoreShape::new::<Self>($family, (a, b), (len, zeros), k, coefs, 0)
        }

        fn shape(ctx: &Shift, a: u64, b: u64, len: usize, zeros: usize) -> Shape {
            let coefs = (S::p, S::q, |_| 0);
            let k = (ctx.0, 0, 0, S::SIGNED);
            Shape::new::<Self>($family, (a, b), (len, zeros), k, coefs)
        }
    };
    (@static $family:expr) => {
        fn eligible(_: &Shift, a: u64, b: u64, len: usize, _: usize) -> Eligible {
            let horner = if N >= horner_acc_len(len, false) {
                true
            } else if N < horner_acc_len(len, true) {
                false
            } else {
                fits_u64(a, b, |n| S::p(n) | S::q(n))
            };
            Eligible {
                horner,
                rect: false,
            }
        }

        fn core_shape(ctx: &Shift, a: u64, b: u64, len: usize, zeros: usize) -> CoreShape {
            let coefs = (S::p, S::q, |_| 0);
            let k = (ctx.0, 0, 0, S::SIGNED);
            CoreShape::new::<Self>($family, (a, b), (len, zeros), k, coefs, N)
        }
    };
}

#[cfg(feature = "std")]
impl<S: WideBBPSeries> SeriesNode for DynNodeBBP<S> {
    impl_shift_series_common!(@dyn Family::BBP, 0);

    fn horner(ctx: &Shift, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool {
        let n = horner_acc_len(out.len(), false);
        let mut scratch = DynScratch::acquire_for(2 * n);
        let [acc, t] = scratch.get_splits_init([n, n]);
        acc.fill(0);
        bbp_horner::<S>(ctx.0, a, b, zeros, out, acc, t)
    }
}

impl<const N: usize, S: WideBBPSeries> SeriesNode for StaticNodeBBP<N, S> {
    impl_shift_series_common!(@static Family::BBP);

    fn horner(ctx: &Shift, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool {
        debug_assert!(
            horner_acc_len(out.len(), fits_u64(a, b, |n| S::p(n) | S::q(n))) <= N,
            "horner needs a larger static capacity N"
        );
        let n = horner_acc_len(out.len(), false).min(N);
        let mut scratch = StaticScratch::<N, 2>::new();
        let [acc, t] = scratch.get_splits_uninit([n, n]);
        bbp_horner::<S>(ctx.0, a, b, zeros, out, init_zero(acc), init_zero(t))
    }
}

#[cfg(feature = "std")]
impl<S: WideEngelSeries> SeriesNode for DynNodeEngel<S> {
    impl_shift_series_common!(@dyn Family::Engel, 1);

    fn horner(ctx: &Shift, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool {
        let n = horner_acc_len(out.len(), false);
        let mut scratch = DynScratch::acquire_for(n);
        let acc = scratch.get_init(n);
        acc.fill(0);
        engel_horner::<S>(ctx.0, a, b, zeros, out, acc)
    }
}

impl<const N: usize, S: WideEngelSeries> SeriesNode for StaticNodeEngel<N, S> {
    impl_shift_series_common!(@static Family::Engel);

    fn horner(ctx: &Shift, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool {
        debug_assert!(
            horner_acc_len(out.len(), fits_u64(a, b, |n| S::p(n) | S::q(n))) <= N,
            "horner needs a larger static capacity N"
        );
        let mut scratch = StaticScratch::<N>::new();
        let acc = scratch.get_uninit(horner_acc_len(out.len(), false).min(N));
        engel_horner::<S>(ctx.0, a, b, zeros, out, init_zero(acc))
    }
}

#[cfg(feature = "std")]
impl<S: WideHyperSeries> SeriesNode for DynNodeHyper<S> {
    const RECT: bool = true;
    impl_dyn_decide!();

    fn rect_len(ctx: &DynHyperCtx, a: u64, b: u64, len: usize, zeros: usize) -> usize {
        Self::shape(ctx, a, b, len, zeros).rect_net_len()
    }

    fn eligible(ctx: &DynHyperCtx, a: u64, b: u64, _: usize, _: usize) -> Eligible {
        let mut ok = hyper_eligible::<S>(a, b, ctx.shift, ctx.x_bits);
        ok.rect &= ctx.x.as_ref().is_some_and(|x| x.len() >= 2);
        ok
    }

    fn small_class(ctx: &DynHyperCtx, a: u64, b: u64) -> Option<usize> {
        let mid = (a + (b - a) / 2) as u128;
        small_class(
            small_kind_hyper(ctx.x_bits),
            bit_len128(S::q(mid)),
            bit_len128(S::r(mid)),
        )
    }

    fn core_shape(ctx: &DynHyperCtx, a: u64, b: u64, len: usize, zeros: usize) -> CoreShape {
        let k = (
            ctx.shift,
            ctx.x_bits,
            ctx.x.as_ref().map_or(0, Vec::len),
            S::SIGNED,
        );
        CoreShape::new::<Self>(
            Family::Hyper,
            (a, b),
            (len, zeros),
            k,
            (S::p, S::q, S::r),
            0,
        )
    }

    fn shape(ctx: &DynHyperCtx, a: u64, b: u64, len: usize, zeros: usize) -> Shape {
        let k = (
            ctx.shift,
            ctx.x_bits,
            ctx.x.as_ref().map_or(0, Vec::len),
            S::SIGNED,
        );
        Shape::new::<Self>(Family::Hyper, (a, b), (len, zeros), k, (S::p, S::q, S::r))
    }

    fn horner(ctx: &DynHyperCtx, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool {
        let (n, x) = (horner_acc_len(out.len(), false), ctx.x.as_deref());
        let xl = x.map_or(0, <[u64]>::len);
        let tmp_len = if x.is_some() { n } else { 0 };
        let mut scratch = DynScratch::acquire_for(n + tmp_len + xl);
        let [acc, tmp, xs] = scratch.get_splits_init([n, tmp_len, xl]);
        acc.fill(0);
        let (k, xn) = match x {
            None => (ctx.shift, None),
            Some(x) => (ctx.shift - bits(x), Some(normalize_init(x, xs))),
        };
        hyper_horner::<S>((k, xn), a, b, zeros, out, (acc, tmp), hi_mul_dyn)
    }

    fn rect(
        ctx: &DynHyperCtx,
        a: u64,
        b: u64,
        zeros: usize,
        out: &mut [u64],
        m: Option<usize>,
    ) -> bool {
        let m = m.unwrap_or_else(|| Self::rect_len(ctx, a, b, out.len(), zeros));
        rect_dyn_m::<S>(ctx, a, b, zeros, out, m)
    }
}

impl<const N: usize, S: WideHyperSeries> SeriesNode for StaticNodeHyper<N, S> {
    const RECT: bool = true;

    fn eligible(ctx: &StaticHyperCtx<N>, a: u64, b: u64, len: usize, _: usize) -> Eligible {
        if horner_acc_len(len, true) > N {
            return Eligible {
                horner: false,
                rect: false,
            };
        }
        let mut ok = hyper_eligible::<S>(a, b, ctx.shift, ctx.x_bits);
        ok.horner &= horner_acc_len(len, ok.rect) <= N;
        ok.rect &= ok.horner && ctx.x.as_ref().is_some_and(|&(_, l)| l >= 2);
        ok
    }

    fn horner_first(ctx: &StaticHyperCtx<N>, a: u64, b: u64, len: usize, zeros: usize) -> bool {
        let xl = ctx.x.as_ref().map_or(0, |x| x.1);
        horner_first(xl == 1, len, || Self::eligible(ctx, a, b, len, zeros))
    }

    fn core_shape(ctx: &StaticHyperCtx<N>, a: u64, b: u64, len: usize, zeros: usize) -> CoreShape {
        let k = (
            ctx.shift,
            ctx.x_bits,
            ctx.x.as_ref().map_or(0, |x| x.1),
            S::SIGNED,
        );
        CoreShape::new::<Self>(
            Family::Hyper,
            (a, b),
            (len, zeros),
            k,
            (S::p, S::q, S::r),
            N,
        )
    }

    fn horner(ctx: &StaticHyperCtx<N>, a: u64, b: u64, zeros: usize, out: &mut [u64]) -> bool {
        debug_assert!(
            horner_acc_len(out.len(), fits_u64(a, b, |n| S::p(n) | S::q(n) | S::r(n))) <= N,
            "horner needs a larger static capacity N"
        );
        let n = horner_acc_len(out.len(), false).min(N);
        let x = ctx.x_slice();
        let xl = x.map_or(0, <[u64]>::len);
        let tmp_len = if x.is_some() { n } else { 0 };
        let mut scratch = StaticScratch::<N, 3>::new();
        let [acc, tmp, xs] = scratch.get_splits_uninit([n, tmp_len, xl]);
        let (k, xn) = match x {
            None => (ctx.shift, None),
            Some(x) => (ctx.shift - bits(x), Some(normalize(x, xs))),
        };
        hyper_horner::<S>(
            (k, xn),
            a,
            b,
            zeros,
            out,
            (init_zero(acc), init_zero(tmp)),
            hi_mul_static::<N>,
        )
    }

    #[inline(never)]
    fn rect(
        ctx: &StaticHyperCtx<N>,
        a: u64,
        b: u64,
        zeros: usize,
        out: &mut [u64],
        m: Option<usize>,
    ) -> bool {
        let m = m.unwrap_or_else(|| Self::rect_len(ctx, a, b, out.len(), zeros));
        rect_static_m::<N, S>(ctx, a, b, zeros, out, m)
    }
}

// The static evaluator shares its explicit block implementation with tuning and tests.
// Dispatches `m <= 4`, `m <= 8`, `m <= 16` to separate `#[inline(never)]` frames so smaller
// block lengths reserve 4*N or 8*N power limbs instead of 16*N on the caller's stack.
#[doc(hidden)]
#[inline(never)]
pub fn rect_static_m<const N: usize, S: WideHyperSeries>(
    ctx: &StaticHyperCtx<N>,
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    m: usize,
) -> bool {
    assert!(
        m >= 1 && m <= RECT_MAX_M && m as u64 <= b - a,
        "invalid rectangular block length"
    );
    match m {
        ..=4 => rect_static_k::<N, 4, S>(ctx, a, b, zeros, out, m),
        ..=8 => rect_static_k::<N, 8, S>(ctx, a, b, zeros, out, m),
        _ => rect_static_k::<N, RECT_MAX_M, S>(ctx, a, b, zeros, out, m),
    }
}

#[inline(never)]
fn rect_static_k<const N: usize, const K: usize, S: WideHyperSeries>(
    ctx: &StaticHyperCtx<N>,
    a: u64,
    b: u64,
    zeros: usize,
    out: &mut [u64],
    m: usize,
) -> bool {
    debug_assert!(m >= 1 && m <= K);
    let x = ctx.x_slice().expect("rect needs x != 1");
    let n = horner_acc_len(out.len(), true);
    let (mut scratch, mut store) = (StaticScratch::<N, 3>::new(), StaticScratch::<N, K>::new());
    let [acc, tmp, xs] = scratch.get_splits_uninit([n, n, x.len()]);
    let mut pw_rest = store.get_uninit(m * n);
    let mut pw: [&mut [u64]; K] = core::array::from_fn(|i| {
        if i < m {
            init_zero(split_uninit_off(&mut pw_rest, n))
        } else {
            &mut [][..]
        }
    });
    let mut zs = [0; K];
    let xn = normalize(x, xs);
    let p = (&mut pw[..m], &mut zs[..m]);
    hyper_rect::<S>(
        (ctx.shift - bits(x), xn),
        a,
        b,
        zeros,
        out,
        (init_zero(acc), init_zero(tmp)),
        p,
        (rect_powers_static::<N>, hi_mul_static::<N>),
    )
}
