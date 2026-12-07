#![allow(dead_code)]
use crate::tuning::k;
use crate::utils::{rows_dispatch, Rows};
use core::arch::asm;

#[cfg(feature = "std")]
#[inline(always)]
pub fn trim_lz(vec: &mut Vec<u64>) {
    if let Some(idx) = vec.iter().rposition(|&x| x != 0) {
        vec.truncate(idx + 1);
    } else {
        vec.clear();
    }
}

#[inline(always)]
pub fn buf_len(val: &[u64]) -> usize {
    return if let Some(idx) = val.iter().rposition(|&x| x != 0) {
        idx + 1
    } else {
        0
    };
}

#[inline(always)]
pub fn scmp(s: bool, ord: core::cmp::Ordering) -> core::cmp::Ordering {
    return if s { ord.reverse() } else { ord };
}

#[cfg(feature = "std")]
#[inline(always)]
pub fn push_prim2(buf: &mut Vec<u64>, mut prim: u128) {
    if prim > 0 {
        buf.push(prim as u64);
        prim >>= 64;
        if prim > 0 {
            buf.push(prim as u64);
        }
    }
}

#[inline(always)]
pub fn combine_u64(x0: u64, x1: u64) -> u128 {
    x0 as u128 | (x1 as u128) << 64
}

#[inline(always)]
pub fn safe_split_buf<const N: usize>(
    buf: &[u64],
    sizes: [usize; N],
) -> ([Option<&[u64]>; N], &[u64]) {
    let mut rest = buf;
    let mut fits = true;
    let pieces = core::array::from_fn(|i| {
        if !fits {
            return None;
        }
        match rest.split_at_checked(sizes[i]) {
            Some((piece, tail)) => {
                rest = tail;
                Some(piece)
            }
            None => {
                fits = false;
                None
            }
        }
    });
    (pieces, rest)
}

#[inline(always)]
pub fn split_buf<const N: usize>(buf: &[u64], sizes: [usize; N]) -> ([&[u64]; N], &[u64]) {
    let mut rest = buf;
    let pieces = core::array::from_fn(|i| {
        let (piece, tail) = rest.split_at(sizes[i]);
        rest = tail;
        piece
    });
    (pieces, rest)
}

#[inline(always)]
pub fn split_buf_mut<const N: usize>(
    buf: &mut [u64],
    sizes: [usize; N],
) -> ([&mut [u64]; N], &mut [u64]) {
    let mut rest = buf;
    let pieces = core::array::from_fn(|i| {
        let (piece, tail) = core::mem::take(&mut rest).split_at_mut(sizes[i]);
        rest = tail;
        piece
    });
    (pieces, rest)
}

pub fn eq_buf(lhs: &[u64], rhs: &[u64]) -> bool {
    use core::cmp::Ordering::*;

    match lhs.len().cmp(&rhs.len()) {
        Greater => {
            if lhs[rhs.len()..].iter().any(|&x| x != 0) {
                return false;
            }
        }
        Less => {
            if rhs[lhs.len()..].iter().any(|&x| x != 0) {
                return false;
            }
        }
        Equal => {}
    }

    for (l, r) in lhs.iter().zip(rhs) {
        if l != r {
            return false;
        }
    }
    return true;
}

pub fn cmp_buf(lhs: &[u64], rhs: &[u64]) -> core::cmp::Ordering {
    use core::cmp::Ordering::*;

    match lhs.len().cmp(&rhs.len()) {
        Greater => {
            if lhs[rhs.len()..].iter().any(|&x| x != 0) {
                return Greater;
            }
        }
        Less => {
            if rhs[lhs.len()..].iter().any(|&x| x != 0) {
                return Less;
            }
        }
        Equal => {}
    }

    for (l, r) in lhs.iter().zip(rhs).rev() {
        let cmp = l.cmp(r);
        if cmp != Equal {
            return cmp;
        }
    }

    return Equal;
}

#[inline]
pub fn signed_shl(val: u64, sh: i32) -> u64 {
    if sh < 0 {
        val.checked_shr(sh.unsigned_abs()).unwrap_or(0)
    } else {
        val.checked_shl(sh.unsigned_abs()).unwrap_or(0)
    }
}

#[inline]
pub fn signed_shr(val: u64, sh: i32) -> u64 {
    if sh < 0 {
        val.checked_shl(sh.unsigned_abs()).unwrap_or(0)
    } else {
        val.checked_shr(sh.unsigned_abs()).unwrap_or(0)
    }
}

#[inline]
pub fn lsb(val: u64, sh: i32) -> u64 {
    if sh <= 0 {
        0
    } else if sh >= 64 {
        val
    } else {
        val & ((1 << sh.unsigned_abs()) - 1)
    }
}

// x86-64's add and sub, one template: 4 limbs a block, counted in rcx, then a limb at a time (mov,
// lea, dec and jrcxz leave CF alone, so it runs through). CF clear is nothing owed for adc and sbb
// alike, and the CF it returns is the carry or the borrow out. Any len, 0 included.
#[cfg(target_arch = "x86_64")]
macro_rules! aors_x86 {
    ($op:literal, $d:expr, $l:expr, $r:expr, $len:expr) => {{
        let c: u8;
        asm!(
            "clc",
            "jrcxz 3f",
            "2:",
            "mov {t0}, [{l}]",
            concat!($op, " {t0}, [{r}]"),
            "mov [{d}], {t0}",
            "mov {t1}, [{l} + 8]",
            concat!($op, " {t1}, [{r} + 8]"),
            "mov [{d} + 8], {t1}",
            "mov {t0}, [{l} + 16]",
            concat!($op, " {t0}, [{r} + 16]"),
            "mov [{d} + 16], {t0}",
            "mov {t1}, [{l} + 24]",
            concat!($op, " {t1}, [{r} + 24]"),
            "mov [{d} + 24], {t1}",
            "lea {l}, [{l} + 32]",
            "lea {r}, [{r} + 32]",
            "lea {d}, [{d} + 32]",
            "dec rcx",
            "jnz 2b",
            "3:",
            "mov rcx, {rem}",
            "jrcxz 5f",
            "4:",
            "mov {t0}, [{l}]",
            concat!($op, " {t0}, [{r}]"),
            "mov [{d}], {t0}",
            "lea {l}, [{l} + 8]",
            "lea {r}, [{r} + 8]",
            "lea {d}, [{d} + 8]",
            "dec rcx",
            "jnz 4b",
            "5:",
            "setc {c}",
            d = inout(reg) $d => _,
            l = inout(reg) $l => _,
            r = inout(reg) $r => _,
            inout("rcx") $len >> 2 => _,
            rem = in(reg) $len & 3,
            c = lateout(reg_byte) c,
            t0 = out(reg) _,
            t1 = out(reg) _,
            options(nostack),
        );
        c != 0
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn add_asm_x86(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    aors_x86!("adc", dst, lhs, rhs, len)
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn sub_asm_x86(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    aors_x86!("sbb", dst, lhs, rhs, len)
}

// aarch64's add and sub, one template: a limb, then a pair, by tbz on len's low bits, then 4 limbs a
// block by ldp/stp (tbz, cbz, ldp and stp leave the flags alone, so C runs through). $c0 is C
// before the first limb: 0 for adcs (no carry), 1 for sbcs (no borrow). Any len, 0 included.
#[cfg(target_arch = "aarch64")]
macro_rules! aors_aarch {
    ($op:literal, $c0:expr, $d:expr, $l:expr, $r:expr, $len:expr) => {{
        let c: u64;
        asm!(
            "cmp {c}, #1",
            "tbz {n}, #0, 2f",
            "ldr {a0}, [{l}], #8",
            "ldr {b0}, [{r}], #8",
            concat!($op, " {a0}, {a0}, {b0}"),
            "str {a0}, [{d}], #8",
            "2:",
            "tbz {n}, #1, 3f",
            "ldp {a0}, {a1}, [{l}], #16",
            "ldp {b0}, {b1}, [{r}], #16",
            concat!($op, " {a0}, {a0}, {b0}"),
            concat!($op, " {a1}, {a1}, {b1}"),
            "stp {a0}, {a1}, [{d}], #16",
            "3:",
            "lsr {n}, {n}, #2",
            "cbz {n}, 5f",
            "4:",
            "ldp {a0}, {a1}, [{l}], #16",
            "ldp {a2}, {a3}, [{l}], #16",
            "ldp {b0}, {b1}, [{r}], #16",
            "ldp {b2}, {b3}, [{r}], #16",
            concat!($op, " {a0}, {a0}, {b0}"),
            concat!($op, " {a1}, {a1}, {b1}"),
            concat!($op, " {a2}, {a2}, {b2}"),
            concat!($op, " {a3}, {a3}, {b3}"),
            "stp {a0}, {a1}, [{d}], #16",
            "stp {a2}, {a3}, [{d}], #16",
            "sub {n}, {n}, #1",
            "cbnz {n}, 4b",
            "5:",
            "cset {c}, cs",
            d = inout(reg) $d => _,
            l = inout(reg) $l => _,
            r = inout(reg) $r => _,
            n = inout(reg) $len => _,
            c = inout(reg) $c0 => c,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            b0 = out(reg) _,
            b1 = out(reg) _,
            b2 = out(reg) _,
            b3 = out(reg) _,
            options(nostack),
        );
        c != $c0
    }};
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn add_asm_aarch(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    aors_aarch!("adcs", 0u64, dst, lhs, rhs, len)
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn sub_asm_aarch(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    aors_aarch!("sbcs", 1u64, dst, lhs, rhs, len)
}

// buf[..len] + step in place (len >= 1), carrying while a limb wraps to wrap, and whether the top
// limb wrapped. carry_asm's one loop for + 1 and - 1 (step all ones): a limb wraps to 0 or to all ones.
#[cfg(target_arch = "x86_64")]
#[inline]
unsafe fn carry_asm_x86(buf: *mut u64, len: usize, step: u64, wrap: u64) -> bool {
    let last: u64;
    asm!(
        "2:",
        "mov {t}, [{l}]",
        "add {t}, {s}",
        "mov [{l}], {t}",
        "lea {l}, [{l} + 8]",
        "cmp {t}, {w}",
        "jne 3f",
        "dec {n}",
        "jnz 2b",
        "3:",
        l = inout(reg) buf => _,
        n = inout(reg) len => _,
        t = out(reg) last,
        s = in(reg) step,
        w = in(reg) wrap,
        options(nostack),
    );
    last == wrap
}

#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn carry_asm_aarch(buf: *mut u64, len: usize, step: u64, wrap: u64) -> bool {
    let last: u64;
    asm!(
        "2:",
        "ldr {t}, [{l}]",
        "add {t}, {t}, {s}",
        "str {t}, [{l}], #8",
        "cmp {t}, {w}",
        "b.ne 3f",
        "subs {n}, {n}, #1",
        "b.ne 2b",
        "3:",
        l = inout(reg) buf => _,
        n = inout(reg) len => _,
        t = out(reg) last,
        s = in(reg) step,
        w = in(reg) wrap,
        options(nostack),
    );
    last == wrap
}

// dst[..len] = lhs[..len] + rhs[..len], and the carry out.
// SAFETY: dst, lhs, rhs must be valid for len limbs; dst may equal lhs or rhs (each kernel loads
// every limb before its store) but must not otherwise overlap them.
#[inline(always)]
unsafe fn add_asm(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        add_asm_aarch(dst, lhs, rhs, len)
    }

    #[cfg(target_arch = "x86_64")]
    {
        add_asm_x86(dst, lhs, rhs, len)
    }
}

// dst[..len] = lhs[..len] - rhs[..len], and the borrow out. SAFETY: add_asm's contract.
#[inline(always)]
unsafe fn sub_asm(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        sub_asm_aarch(dst, lhs, rhs, len)
    }

    #[cfg(target_arch = "x86_64")]
    {
        sub_asm_x86(dst, lhs, rhs, len)
    }
}

// buf[..len] + 1 (ADD) or - 1 in place, len >= 1, and the carry or borrow out of its top limb.
#[inline(always)]
unsafe fn carry_asm<const ADD: bool>(buf: *mut u64, len: usize) -> bool {
    let (step, wrap) = if ADD { (1, 0) } else { (u64::MAX, u64::MAX) };
    #[cfg(target_arch = "aarch64")]
    {
        carry_asm_aarch(buf, len, step, wrap)
    }
    #[cfg(target_arch = "x86_64")]
    {
        carry_asm_x86(buf, len, step, wrap)
    }
}

#[inline]
pub fn add_buf(lhs: &mut [u64], rhs: &[u64]) -> bool {
    let rhs_len = rhs.len();
    let lhs_len = lhs.len();
    assert!(lhs_len >= rhs_len, "lhs must be longer then rhs");
    if rhs_len == 0 {
        return false;
    }
    let lhs_ptr = lhs.as_mut_ptr();
    let rhs_ptr = rhs.as_ptr();
    let mut carry: bool;
    unsafe {
        carry = add_asm(lhs_ptr, lhs_ptr, rhs_ptr, rhs_len);
        if carry && lhs_len > rhs_len {
            carry = carry_asm::<true>(lhs_ptr.add(rhs_len), lhs_len - rhs_len);
        }
    }
    carry
}

#[inline]
pub fn sub_buf(lhs: &mut [u64], rhs: &[u64]) -> bool {
    let rhs_len = rhs.len();
    let lhs_len = lhs.len();
    assert!(lhs_len >= rhs_len, "lhs must be longer then rhs");
    if rhs_len == 0 {
        return false;
    }
    let lhs_ptr = lhs.as_mut_ptr();
    let rhs_ptr = rhs.as_ptr();
    let mut carry: bool;
    unsafe {
        carry = sub_asm(lhs_ptr, lhs_ptr, rhs_ptr, rhs_len);
        if carry && lhs_len > rhs_len {
            carry = carry_asm::<false>(lhs_ptr.add(rhs_len), lhs_len - rhs_len);
        }
    }
    carry
}

// x + y into d (as long as x; y no longer), and the carry out: add_buf without a copy first.
#[inline]
pub fn add_into(d: &mut [u64], x: &[u64], y: &[u64]) -> bool {
    addsub_into::<true>(d, x, y)
}

// x - y into d (as long as x; y no longer), and the borrow out.
#[inline]
pub fn sub_into(d: &mut [u64], x: &[u64], y: &[u64]) -> bool {
    addsub_into::<false>(d, x, y)
}

#[inline(always)]
fn addsub_into<const ADD: bool>(d: &mut [u64], x: &[u64], y: &[u64]) -> bool {
    assert!(d.len() == x.len() && x.len() >= y.len());
    let n = y.len();
    if n == 0 {
        if !d.is_empty() {
            d.copy_from_slice(x);
        }
        return false;
    }
    let mut c = unsafe {
        if ADD {
            add_asm(d.as_mut_ptr(), x.as_ptr(), y.as_ptr(), n)
        } else {
            sub_asm(d.as_mut_ptr(), x.as_ptr(), y.as_ptr(), n)
        }
    };
    if n < x.len() {
        let (xh, dh) = (&x[n..], &mut d[n..]);
        let mut i = 0;
        while c && i < xh.len() {
            (dh[i], c) = if ADD {
                xh[i].overflowing_add(1)
            } else {
                xh[i].overflowing_sub(1)
            };
            i += 1;
        }
        if i < xh.len() {
            dh[i..].copy_from_slice(&xh[i..]);
        }
    }
    c
}

#[inline]
pub fn inc_buf(buf: &mut [u64]) -> bool {
    let buf_len = buf.len();
    if buf_len == 0 {
        return true;
    }

    unsafe {
        return carry_asm::<true>(buf.as_mut_ptr(), buf_len);
    }
}

#[inline]
pub fn dec_buf(buf: &mut [u64]) -> bool {
    let buf_len = buf.len();
    if buf_len == 0 {
        return true;
    }

    unsafe {
        return carry_asm::<false>(buf.as_mut_ptr(), buf_len);
    }
}

#[inline]
pub fn add_prim(buf: &mut [u64], prim: u64) -> bool {
    if prim == 0 {
        return false;
    }
    let buf_len = buf.len();
    if buf_len == 0 {
        return true;
    }
    let (res, c) = buf[0].overflowing_add(prim);
    buf[0] = res;
    return if c && buf_len > 1 {
        unsafe { carry_asm::<true>(buf.as_mut_ptr().add(1), buf_len - 1) }
    } else {
        c
    };
}

#[inline]
pub fn sub_prim(buf: &mut [u64], prim: u64) -> bool {
    if prim == 0 {
        return false;
    }
    let buf_len = buf.len();
    if buf_len == 0 {
        return true;
    }
    let (res, c) = buf[0].overflowing_sub(prim);
    buf[0] = res;
    return if c && buf_len > 1 {
        unsafe { carry_asm::<false>(buf.as_mut_ptr().add(1), buf_len - 1) }
    } else {
        c
    };
}

// Adds s * d into x (equal lengths) and returns the carry limb owed to x's next limb.
#[inline(always)]
pub fn add_mul_limb(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() == s.len(), "x and s must have equal length");
    if s.is_empty() {
        return 0;
    }
    add_mul_row(x, s, d)
}

// Subtracts s * d from x (equal lengths) and returns the borrow limb owed by x's next limb.
#[inline(always)]
pub fn sub_mul_limb(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() == s.len(), "x and s must have equal length");
    if s.is_empty() {
        return 0;
    }
    sub_mul_row(x, s, d)
}

// The rows behind add_mul_limb and sub_mul_limb, checked first: the ADX row runs from
// base.limb_adx limbs, below which its bmi2/adx call costs more than it saves.
rows_dispatch!(#[inline(always)]
    fn add_mul_row(x: &mut [u64], s: &[u64], d: u64) -> u64 = add_mul_rows
    if s.len() >= k::base::limb_adx());
rows_dispatch!(#[inline(always)]
    fn sub_mul_row(x: &mut [u64], s: &[u64], d: u64) -> u64 = sub_mul_rows
    if s.len() >= k::base::limb_adx());

#[inline(always)]
fn add_mul_rows<K: Rows>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    unsafe { K::add(d, s, x) }
}

#[inline(always)]
fn sub_mul_rows<K: Rows>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    unsafe { K::sub(d, s, x) }
}

// Adds s * d into x (x.len() >= s.len()), carrying through x's upper limbs, and
// returns the carry limb out of the top of x.
#[inline]
pub fn add_mul(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() >= s.len(), "x must be at least as long as s");
    let (lo, hi) = x.split_at_mut(s.len());
    let carry = add_mul_limb(lo, s, d);
    if hi.is_empty() {
        carry
    } else {
        add_prim(hi, carry) as u64
    }
}

// Subtracts s * d from x (x.len() >= s.len()), borrowing through x's upper limbs,
// and returns the borrow limb owed by the limb above x.
#[inline]
pub fn sub_mul(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() >= s.len(), "x must be at least as long as s");
    let (lo, hi) = x.split_at_mut(s.len());
    let borrow = sub_mul_limb(lo, s, d);
    if hi.is_empty() {
        borrow
    } else {
        sub_prim(hi, borrow) as u64
    }
}

pub fn twos_comp(buf: &mut [u64]) {
    for l in buf.iter_mut() {
        *l = !*l;
    }
    inc_buf(buf);
}

// (x - y) / 3 into x, or (x + y) / 3 with add (x and y the same length), where the sum fits and 3
// divides it (exact division): GMP's bdiv_dbm1 on each limb of the sum, whose product by
// (B - 1) / 3 is off the carry chain, which carries h alone; h ends at 0 where 3 divides.
pub fn addsub_divexact_by3(x: &mut [u64], y: &[u64], add: bool) {
    assert_eq!(x.len(), y.len(), "x and y must have the same length");
    if x.is_empty() {
        return;
    }
    let (x, y, len) = (x.as_mut_ptr(), y.as_ptr(), x.len());
    // SAFETY: x and y are valid for len limbs, and each limb of x is read before it is written.
    let (c, h) = unsafe {
        if add {
            by3_asm::<true>(x, y, len)
        } else {
            by3_asm::<false>(x, y, len)
        }
    };
    debug_assert!(!c && h == 0, "a sum 3 does not divide");
}

// The kernel: the sums' carry or borrow out, and h. The sums are a carry chain and the step's
// subtraction another: CF (x86) or C (aarch64) is kept in a register across each block's steps.
// x86: q = h - lo by sub, h = q - hi - borrow by sbb; aarch64 the same by subs and sbc.
#[cfg(target_arch = "x86_64")]
macro_rules! by3_x86 {
    ($op:literal, $x:expr, $y:expr, $len:expr) => {{
        let (cb, h): (u64, u64);
        asm!(
            "test {r}, {r}",
            "jz 3f",
            "2:",
            "add {cb}, {cb}",
            "mov rax, [{x}]",
            concat!($op, " rax, [{y}]"),
            "sbb {cb}, {cb}",
            "mul {d}",
            "sub {h}, rax",
            "mov [{x}], {h}",
            "sbb {h}, rdx",
            "lea {x}, [{x} + 8]",
            "lea {y}, [{y} + 8]",
            "dec {r}",
            "jnz 2b",
            "3:",
            "test {n}, {n}",
            "jz 5f",
            "4:",
            "add {cb}, {cb}",
            "mov rax, [{x}]",
            concat!($op, " rax, [{y}]"),
            "mov {t1}, [{x} + 8]",
            concat!($op, " {t1}, [{y} + 8]"),
            "mov {t2}, [{x} + 16]",
            concat!($op, " {t2}, [{y} + 16]"),
            "mov {t3}, [{x} + 24]",
            concat!($op, " {t3}, [{y} + 24]"),
            "sbb {cb}, {cb}",
            "mul {d}",
            "sub {h}, rax",
            "mov [{x}], {h}",
            "sbb {h}, rdx",
            "mov rax, {t1}",
            "mul {d}",
            "sub {h}, rax",
            "mov [{x} + 8], {h}",
            "sbb {h}, rdx",
            "mov rax, {t2}",
            "mul {d}",
            "sub {h}, rax",
            "mov [{x} + 16], {h}",
            "sbb {h}, rdx",
            "mov rax, {t3}",
            "mul {d}",
            "sub {h}, rax",
            "mov [{x} + 24], {h}",
            "sbb {h}, rdx",
            "lea {x}, [{x} + 32]",
            "lea {y}, [{y} + 32]",
            "dec {n}",
            "jnz 4b",
            "5:",
            x = inout(reg) $x => _,
            y = inout(reg) $y => _,
            n = inout(reg) $len >> 2 => _,
            r = inout(reg) $len & 3 => _,
            d = in(reg) u64::MAX / 3,
            cb = inout(reg) 0u64 => cb,
            h = inout(reg) 0u64 => h,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            out("rax") _,
            out("rdx") _,
            options(nostack),
        );
        (cb != 0, h)
    }};
}

// $c0 is C before the first sum: 0 for adcs (no carry), 1 for sbcs (no borrow).
#[cfg(target_arch = "aarch64")]
macro_rules! by3_aarch {
    ($op:literal, $c0:expr, $x:expr, $y:expr, $len:expr) => {{
        let (c, h): (u64, u64);
        asm!(
            "cbz {r}, 3f",
            "2:",
            "cmp {c}, #1",
            "ldr {a0}, [{x}]",
            "ldr {b0}, [{y}], #8",
            concat!($op, " {a0}, {a0}, {b0}"),
            "cset {c}, cs",
            "mul {b0}, {a0}, {d}",
            "umulh {m0}, {a0}, {d}",
            "subs {a0}, {h}, {b0}",
            "sbc {h}, {a0}, {m0}",
            "str {a0}, [{x}], #8",
            "sub {r}, {r}, #1",
            "cbnz {r}, 2b",
            "3:",
            "cbz {n}, 5f",
            "4:",
            "cmp {c}, #1",
            "ldp {a0}, {a1}, [{x}]",
            "ldp {a2}, {a3}, [{x}, #16]",
            "ldp {b0}, {b1}, [{y}], #16",
            "ldp {b2}, {b3}, [{y}], #16",
            concat!($op, " {a0}, {a0}, {b0}"),
            concat!($op, " {a1}, {a1}, {b1}"),
            concat!($op, " {a2}, {a2}, {b2}"),
            concat!($op, " {a3}, {a3}, {b3}"),
            "cset {c}, cs",
            "mul {b0}, {a0}, {d}",
            "umulh {m0}, {a0}, {d}",
            "mul {b1}, {a1}, {d}",
            "umulh {m1}, {a1}, {d}",
            "mul {b2}, {a2}, {d}",
            "umulh {m2}, {a2}, {d}",
            "mul {b3}, {a3}, {d}",
            "umulh {m3}, {a3}, {d}",
            "subs {a0}, {h}, {b0}",
            "sbc {h}, {a0}, {m0}",
            "subs {a1}, {h}, {b1}",
            "sbc {h}, {a1}, {m1}",
            "subs {a2}, {h}, {b2}",
            "sbc {h}, {a2}, {m2}",
            "subs {a3}, {h}, {b3}",
            "sbc {h}, {a3}, {m3}",
            "stp {a0}, {a1}, [{x}], #16",
            "stp {a2}, {a3}, [{x}], #16",
            "sub {n}, {n}, #1",
            "cbnz {n}, 4b",
            "5:",
            x = inout(reg) $x => _,
            y = inout(reg) $y => _,
            n = inout(reg) $len >> 2 => _,
            r = inout(reg) $len & 3 => _,
            d = in(reg) u64::MAX / 3,
            c = inout(reg) $c0 => c,
            h = inout(reg) 0u64 => h,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            b0 = out(reg) _,
            b1 = out(reg) _,
            b2 = out(reg) _,
            b3 = out(reg) _,
            m0 = out(reg) _,
            m1 = out(reg) _,
            m2 = out(reg) _,
            m3 = out(reg) _,
            options(nostack),
        );
        (c != $c0, h)
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn by3_asm_x86<const ADD: bool>(x: *mut u64, y: *const u64, len: usize) -> (bool, u64) {
    if ADD {
        by3_x86!("adc", x, y, len)
    } else {
        by3_x86!("sbb", x, y, len)
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn by3_asm_aarch<const ADD: bool>(x: *mut u64, y: *const u64, len: usize) -> (bool, u64) {
    if ADD {
        by3_aarch!("adcs", 0u64, x, y, len)
    } else {
        by3_aarch!("sbcs", 1u64, x, y, len)
    }
}

// len >= 1.
#[inline(always)]
unsafe fn by3_asm<const ADD: bool>(x: *mut u64, y: *const u64, len: usize) -> (bool, u64) {
    #[cfg(target_arch = "aarch64")]
    {
        by3_asm_aarch::<ADD>(x, y, len)
    }
    #[cfg(target_arch = "x86_64")]
    {
        by3_asm_x86::<ADD>(x, y, len)
    }
}

const RSH1_ADD: u8 = 0;
const RSH1_SUB: u8 = 1;
const RSH1_RSUB: u8 = 2;

// (x + y) >> 1 into x (x and y the same length); the carry out of x + y shifts into x's top bit.
pub fn add_rsh1(x: &mut [u64], y: &[u64]) {
    addsub_rsh1::<RSH1_ADD>(x, y);
}

// (x - y) >> 1 into x (x and y the same length, x >= y).
pub fn sub_rsh1(x: &mut [u64], y: &[u64]) {
    addsub_rsh1::<RSH1_SUB>(x, y);
}

// (y - x) >> 1 into x (x and y the same length, y >= x).
pub fn rsub_rsh1(x: &mut [u64], y: &[u64]) {
    addsub_rsh1::<RSH1_RSUB>(x, y);
}

#[inline(always)]
fn addsub_rsh1<const MODE: u8>(x: &mut [u64], y: &[u64]) {
    assert_eq!(x.len(), y.len(), "x and y must have the same length");
    if x.is_empty() {
        return;
    }
    // SAFETY: x and y are valid for len limbs, and each limb of both is read before x's is written.
    let c = unsafe { rsh1_asm::<MODE>(x.as_mut_ptr(), y.as_ptr(), x.len()) };
    debug_assert!(MODE == RSH1_ADD || !c, "addsub_rsh1 underflow");
}

// The kernel: s = x ± y limb by limb, each limb of x the one below's s >> 1 with this one's low bit
// on top, and the carry or borrow out shifted in at the top (which it returns). $ld is the operand
// loaded and $om the op's memory operand, so (y - x) is ld y, om x; x is the one stored, a limb
// behind. x86: 8 limbs a block, its CF kept in cb (0 or all ones) across the shrd that clobber it.
#[cfg(target_arch = "x86_64")]
macro_rules! rsh1_x86 {
    ($op:literal, $ld:literal, $om:literal, $x:expr, $y:expr, $len:expr) => {{
        let cb: u64;
        asm!(
            "mov {t7}, {n}",
            "and {t7}, 7",
            "shr {n}, 3",
            "clc",
            concat!("mov {p}, [{", $ld, "}]"),
            concat!($op, " {p}, [{", $om, "}]"),
            "sbb {cb}, {cb}",
            "lea {x}, [{x} + 8]",
            "lea {y}, [{y} + 8]",
            "test {t7}, {t7}",
            "jz 3f",
            "2:",
            "add {cb}, {cb}",
            concat!("mov {t0}, [{", $ld, "}]"),
            concat!($op, " {t0}, [{", $om, "}]"),
            "sbb {cb}, {cb}",
            "shrd {p}, {t0}, 1",
            "mov [{x} - 8], {p}",
            "mov {p}, {t0}",
            "lea {x}, [{x} + 8]",
            "lea {y}, [{y} + 8]",
            "dec {t7}",
            "jnz 2b",
            "3:",
            "test {n}, {n}",
            "jz 5f",
            "4:",
            "add {cb}, {cb}",
            concat!("mov {t0}, [{", $ld, "}]"),
            concat!($op, " {t0}, [{", $om, "}]"),
            concat!("mov {t1}, [{", $ld, "} + 8]"),
            concat!($op, " {t1}, [{", $om, "} + 8]"),
            concat!("mov {t2}, [{", $ld, "} + 16]"),
            concat!($op, " {t2}, [{", $om, "} + 16]"),
            concat!("mov {t3}, [{", $ld, "} + 24]"),
            concat!($op, " {t3}, [{", $om, "} + 24]"),
            concat!("mov {t4}, [{", $ld, "} + 32]"),
            concat!($op, " {t4}, [{", $om, "} + 32]"),
            concat!("mov {t5}, [{", $ld, "} + 40]"),
            concat!($op, " {t5}, [{", $om, "} + 40]"),
            concat!("mov {t6}, [{", $ld, "} + 48]"),
            concat!($op, " {t6}, [{", $om, "} + 48]"),
            concat!("mov {t7}, [{", $ld, "} + 56]"),
            concat!($op, " {t7}, [{", $om, "} + 56]"),
            "sbb {cb}, {cb}",
            "shrd {p}, {t0}, 1",
            "mov [{x} - 8], {p}",
            "shrd {t0}, {t1}, 1",
            "mov [{x}], {t0}",
            "shrd {t1}, {t2}, 1",
            "mov [{x} + 8], {t1}",
            "shrd {t2}, {t3}, 1",
            "mov [{x} + 16], {t2}",
            "shrd {t3}, {t4}, 1",
            "mov [{x} + 24], {t3}",
            "shrd {t4}, {t5}, 1",
            "mov [{x} + 32], {t4}",
            "shrd {t5}, {t6}, 1",
            "mov [{x} + 40], {t5}",
            "shrd {t6}, {t7}, 1",
            "mov [{x} + 48], {t6}",
            "mov {p}, {t7}",
            "lea {x}, [{x} + 64]",
            "lea {y}, [{y} + 64]",
            "dec {n}",
            "jnz 4b",
            "5:",
            "add {cb}, {cb}",
            "rcr {p}, 1",
            "mov [{x} - 8], {p}",
            x = inout(reg) $x => _,
            y = inout(reg) $y => _,
            n = inout(reg) $len - 1 => _,
            p = out(reg) _,
            cb = out(reg) cb,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            t4 = out(reg) _,
            t5 = out(reg) _,
            t6 = out(reg) _,
            t7 = out(reg) _,
            options(nostack),
        );
        cb != 0
    }};
}

// aarch64: 4 limbs a block; extr leaves the flags alone, so C runs through. w is x's write cursor.
// $c0 is C before the first limb: 0 for adcs (no carry), 1 for sbcs (no borrow).
#[cfg(target_arch = "aarch64")]
macro_rules! rsh1_aarch {
    ($op:literal, $ld:literal, $om:literal, $c0:expr, $x:expr, $y:expr, $len:expr) => {{
        let c: u64;
        asm!(
            "cmp {c}, #1",
            concat!("ldr {p}, [{", $ld, "}], #8"),
            concat!("ldr {a0}, [{", $om, "}], #8"),
            concat!($op, " {p}, {p}, {a0}"),
            "cbz {r}, 3f",
            "2:",
            concat!("ldr {a0}, [{", $ld, "}], #8"),
            concat!("ldr {b0}, [{", $om, "}], #8"),
            concat!($op, " {a0}, {a0}, {b0}"),
            "extr {p}, {a0}, {p}, #1",
            "str {p}, [{w}], #8",
            "mov {p}, {a0}",
            "sub {r}, {r}, #1",
            "cbnz {r}, 2b",
            "3:",
            "cbz {n}, 5f",
            "4:",
            concat!("ldp {a0}, {a1}, [{", $ld, "}], #16"),
            concat!("ldp {a2}, {a3}, [{", $ld, "}], #16"),
            concat!("ldp {b0}, {b1}, [{", $om, "}], #16"),
            concat!("ldp {b2}, {b3}, [{", $om, "}], #16"),
            concat!($op, " {a0}, {a0}, {b0}"),
            concat!($op, " {a1}, {a1}, {b1}"),
            concat!($op, " {a2}, {a2}, {b2}"),
            concat!($op, " {a3}, {a3}, {b3}"),
            "extr {p}, {a0}, {p}, #1",
            "extr {a0}, {a1}, {a0}, #1",
            "extr {a1}, {a2}, {a1}, #1",
            "extr {a2}, {a3}, {a2}, #1",
            "stp {p}, {a0}, [{w}], #16",
            "stp {a1}, {a2}, [{w}], #16",
            "mov {p}, {a3}",
            "sub {n}, {n}, #1",
            "cbnz {n}, 4b",
            "5:",
            "cset {a0}, cs",
            "eor {c}, {a0}, {c}",
            "extr {p}, {c}, {p}, #1",
            "str {p}, [{w}]",
            x = inout(reg) $x => _,
            y = inout(reg) $y => _,
            w = inout(reg) $x => _,
            n = inout(reg) ($len - 1) >> 2 => _,
            r = inout(reg) ($len - 1) & 3 => _,
            c = inout(reg) $c0 => c,
            p = out(reg) _,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            b0 = out(reg) _,
            b1 = out(reg) _,
            b2 = out(reg) _,
            b3 = out(reg) _,
            options(nostack),
        );
        c != 0
    }};
}

#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn rsh1_asm_x86<const MODE: u8>(x: *mut u64, y: *const u64, len: usize) -> bool {
    match MODE {
        RSH1_ADD => rsh1_x86!("adc", "x", "y", x, y, len),
        RSH1_SUB => rsh1_x86!("sbb", "x", "y", x, y, len),
        _ => rsh1_x86!("sbb", "y", "x", x, y, len),
    }
}

#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn rsh1_asm_aarch<const MODE: u8>(x: *mut u64, y: *const u64, len: usize) -> bool {
    match MODE {
        RSH1_ADD => rsh1_aarch!("adcs", "x", "y", 0u64, x, y, len),
        RSH1_SUB => rsh1_aarch!("sbcs", "x", "y", 1u64, x, y, len),
        _ => rsh1_aarch!("sbcs", "y", "x", 1u64, x, y, len),
    }
}

// len >= 1.
#[inline(always)]
unsafe fn rsh1_asm<const MODE: u8>(x: *mut u64, y: *const u64, len: usize) -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        rsh1_asm_aarch::<MODE>(x, y, len)
    }
    #[cfg(target_arch = "x86_64")]
    {
        rsh1_asm_x86::<MODE>(x, y, len)
    }
}

// Residues mod B^m - 1, m = buf.len(), B = 2^64. Zero has two forms there, 0 and all ones; the
// canonical one is 0, so a canonical residue lies in [0, B^m - 1).

// Turns the all-ones form of zero into 0.
#[inline]
pub fn canon_mod_bnm1(buf: &mut [u64]) {
    if buf.iter().all(|&limb| limb == u64::MAX) {
        buf.fill(0);
    }
}

// out = x mod (B^m - 1), canonical, for m = out.len() >= 1 and any x. Since B^m = 1 there, it
// adds x's m-limb chunks, and a carry out of the top wraps to the bottom.
pub fn fold_mod_bnm1(x: &[u64], out: &mut [u64]) {
    let m = out.len();
    assert!(m != 0, "mod B^m - 1 needs m >= 1");
    let first = x.len().min(m);
    out[..first].copy_from_slice(&x[..first]);
    out[first..].fill(0);
    for chunk in x[first..].chunks(m) {
        // The sum is at most 2B^m - 2, so out + chunk - B^m + 1 can't carry again.
        if add_buf(out, chunk) {
            inc_buf(out);
        }
    }
    canon_mod_bnm1(out);
}

// a = (a - b) mod (B^m - 1) for canonical a and b of m limbs; the result is canonical.
pub fn sub_mod_bnm1(a: &mut [u64], b: &[u64]) {
    debug_assert_eq!(a.len(), b.len());
    // On a borrow a holds a - b + B^m >= 2 (b <= B^m - 2), so taking 1 off can't borrow, and
    // without one a - b <= B^m - 2.
    if sub_buf(a, b) {
        dec_buf(a);
    }
}

// buf >> sh in place, returning the bits shifted out of the bottom (at the top of the
// returned limb). Plain Rust, reading each limb's upper neighbour before it is overwritten,
// which LLVM vectorizes: about 1.5 cycles a limb from 64 limbs, against 3 for one shrd asm
// block per limb, and ahead from 8 limbs (a few cycles behind at 4).
pub fn shr_buf(buf: &mut [u64], sh: u8) -> u64 {
    assert!(sh < 64, "shift right must be less then 64");
    if sh == 0 || buf.is_empty() {
        return 0;
    }
    let (r, l) = (sh as u32, 64 - sh as u32);
    let carry = buf[0] << l;
    for i in 0..buf.len() - 1 {
        buf[i] = (buf[i] >> r) | (buf[i + 1] << l);
    }
    *buf.last_mut().unwrap() >>= r;
    carry
}

// buf << sh in place, returning the bits shifted out of the top. It runs upward, carrying each
// limb's old value to the next, a first-order recurrence LLVM vectorizes (the in-place
// downward loop doesn't vectorize): about 1.5 cycles a limb, as shr_buf.
pub fn shl_buf(buf: &mut [u64], sh: u8) -> u64 {
    assert!(sh < 64, "shift left must be less then 64");
    if sh == 0 || buf.is_empty() {
        return 0;
    }
    let (l, r) = (sh as u32, 64 - sh as u32);
    let mut prev = 0u64;
    for x in buf.iter_mut() {
        let cur = *x;
        *x = (cur << l) | (prev >> r);
        prev = cur;
    }
    prev >> r
}

// Copies the top out.len() limbs of (src << sh) into out; reads one limb below
// the copied window for the shifted-in bits and zero-pads when src is shorter.
pub(crate) fn shl_top_copy(src: &[u64], out: &mut [u64], sh: u8) {
    let copy_len = src.len().min(out.len());
    let src_start = src.len() - copy_len;
    let out_start = out.len() - copy_len;

    out[..out_start].fill(0);
    out[out_start..].copy_from_slice(&src[src_start..]);

    if sh != 0 && copy_len != 0 {
        shl_buf(&mut out[out_start..], sh);
        if src_start != 0 {
            out[0] |= src[src_start - 1] >> (64 - sh);
        }
    }
}

pub(crate) fn split_sh(bits: u64) -> (usize, u8) {
    ((bits / 64) as usize, (bits % 64) as u8)
}

#[inline(always)]
pub fn end_ref(buf: &[u64], idx: usize) -> &[u64] {
    &buf[buf.len().saturating_sub(idx)..]
}

#[inline(always)]
pub fn end_mut(buf: &mut [u64], idx: usize) -> &mut [u64] {
    let len = buf.len();
    &mut buf[len.saturating_sub(idx)..]
}
