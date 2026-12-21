#[cfg(all(target_arch = "x86_64", not(miri)))]
use crate::tuning::k;
#[cfg(target_arch = "x86_64")]
use crate::utils::Adx;
use crate::utils::{rows_dispatch, Base, Rows};
#[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
use core::arch::asm;

#[cfg(feature = "std")]
#[inline(always)]
pub fn trim_lz(vec: &mut Vec<u64>) {
    vec.truncate(buf_len(vec));
}

#[inline(always)]
pub fn buf_len(val: &[u64]) -> usize {
    val.iter().rposition(|&x| x != 0).map_or(0, |i| i + 1)
}

#[inline(always)]
pub(crate) fn bit_len(x: u64) -> u64 {
    (64 - x.leading_zeros()) as u64
}

// Bits of x, whose top limb is nonzero.
#[inline(always)]
pub(crate) fn bits(x: &[u64]) -> u64 {
    x.last()
        .map_or(0, |&top| 64 * x.len() as u64 - top.leading_zeros() as u64)
}

#[inline(always)]
pub fn scmp(s: bool, ord: core::cmp::Ordering) -> core::cmp::Ordering {
    if s {
        ord.reverse()
    } else {
        ord
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub fn push_prim2(buf: &mut Vec<u64>, prim: u128) {
    if prim > 0 {
        buf.push(prim as u64);
        let hi = (prim >> 64) as u64;
        if hi > 0 {
            buf.push(hi);
        }
    }
}

#[inline(always)]
pub fn combine_u64(x0: u64, x1: u64) -> u128 {
    x0 as u128 | (x1 as u128) << 64
}

/// Returns `(hi, lo)` of the 128-bit product `a * b`.
#[inline(always)]
pub fn mul_u64(a: u64, b: u64) -> (u64, u64) {
    let t = a as u128 * b as u128;
    ((t >> 64) as u64, t as u64)
}

pub fn eq_buf(lhs: &[u64], rhs: &[u64]) -> bool {
    let n = lhs.len().min(rhs.len());
    lhs[n..].iter().rev().all(|&x| x == 0)
        && rhs[n..].iter().rev().all(|&x| x == 0)
        && lhs[..n] == rhs[..n]
}

pub fn cmp_buf(lhs: &[u64], rhs: &[u64]) -> core::cmp::Ordering {
    let n = lhs.len().min(rhs.len());
    if lhs[n..].iter().rev().any(|&x| x != 0) {
        return core::cmp::Ordering::Greater;
    }
    if rhs[n..].iter().rev().any(|&x| x != 0) {
        return core::cmp::Ordering::Less;
    }
    lhs[..n].iter().rev().cmp(rhs[..n].iter().rev())
}

// x86-64's add and sub, one template: 4 limbs a block, counted in rcx, then a limb at a time (mov,
// lea, dec and jrcxz leave CF alone, so it runs through). CF clear is nothing owed for adc and sbb
// alike, and the CF it returns is the carry or the borrow out. Any len, 0 included.
#[cfg(all(not(miri), target_arch = "x86_64"))]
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

// aarch64's add/sub template: 1-limb, 2-limb, then 4-limb ldp/stp blocks (`$c0` = 0 for adcs, 1 for sbcs).
#[cfg(all(not(miri), target_arch = "aarch64"))]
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

#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline]
pub(crate) unsafe fn add_asm_portable(
    dst: *mut u64,
    lhs: *const u64,
    rhs: *const u64,
    len: usize,
) -> bool {
    let mut c = false;
    for i in 0..len {
        let (s1, c1) = (*lhs.add(i)).overflowing_add(*rhs.add(i));
        let (s2, c2) = s1.overflowing_add(c as u64);
        *dst.add(i) = s2;
        c = c1 | c2;
    }
    c
}

#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline]
pub(crate) unsafe fn sub_asm_portable(
    dst: *mut u64,
    lhs: *const u64,
    rhs: *const u64,
    len: usize,
) -> bool {
    let mut b = false;
    for i in 0..len {
        let (d1, b1) = (*lhs.add(i)).overflowing_sub(*rhs.add(i));
        let (d2, b2) = d1.overflowing_sub(b as u64);
        *dst.add(i) = d2;
        b = b1 | b2;
    }
    b
}

#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline]
pub(crate) unsafe fn carry_asm_portable<const ADD: bool>(buf: *mut u64, len: usize) -> bool {
    for i in 0..len {
        let p = buf.add(i);
        let (res, c) = if ADD {
            (*p).overflowing_add(1)
        } else {
            (*p).overflowing_sub(1)
        };
        *p = res;
        if !c {
            return false;
        }
    }
    true
}

// dst[..len] = lhs[..len] + rhs[..len], returning carry out.
// SAFETY: dst, lhs, rhs valid for len limbs; dst may equal lhs or rhs but must not otherwise overlap.
#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
pub(crate) unsafe fn add_asm(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        aors_aarch!("adcs", 0u64, dst, lhs, rhs, len)
    }
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        aors_x86!("adc", dst, lhs, rhs, len)
    }
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        add_asm_portable(dst, lhs, rhs, len)
    }
}

// dst[..len] = lhs[..len] - rhs[..len], returning borrow out. SAFETY: as `add_asm`.
#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
pub(crate) unsafe fn sub_asm(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        aors_aarch!("sbcs", 1u64, dst, lhs, rhs, len)
    }
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        aors_x86!("sbb", dst, lhs, rhs, len)
    }
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        sub_asm_portable(dst, lhs, rhs, len)
    }
}

// buf[..len] += 1 (ADD) or -= 1 in place (len >= 1), returning carry/borrow out of top limb.
#[inline]
pub(crate) unsafe fn carry_asm<const ADD: bool>(buf: *mut u64, len: usize) -> bool {
    debug_assert!(len >= 1);
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        let (step, wrap): (u64, u64) = if ADD { (1, 0) } else { (u64::MAX, u64::MAX) };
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
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        let (step, wrap): (u64, u64) = if ADD { (1, 0) } else { (u64::MAX, u64::MAX) };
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
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        carry_asm_portable::<ADD>(buf, len)
    }
}

#[inline(always)]
fn aors_buf<const ADD: bool>(lhs: &mut [u64], rhs: &[u64]) -> bool {
    let (lhs_len, rhs_len) = (lhs.len(), rhs.len());
    assert!(lhs_len >= rhs_len, "lhs must be longer than rhs");
    if rhs_len <= 1 {
        return rhs_len == 1 && aors_prim::<ADD>(lhs, rhs[0]);
    }
    let lp = lhs.as_mut_ptr();
    unsafe {
        let c = if ADD {
            add_asm(lp, lp, rhs.as_ptr(), rhs_len)
        } else {
            sub_asm(lp, lp, rhs.as_ptr(), rhs_len)
        };
        if c && lhs_len > rhs_len {
            carry_asm::<ADD>(lp.add(rhs_len), lhs_len - rhs_len)
        } else {
            c
        }
    }
}

#[inline]
pub fn add_buf(lhs: &mut [u64], rhs: &[u64]) -> bool {
    aors_buf::<true>(lhs, rhs)
}

#[inline]
pub fn sub_buf(lhs: &mut [u64], rhs: &[u64]) -> bool {
    aors_buf::<false>(lhs, rhs)
}

#[inline(always)]
fn carry_buf<const ADD: bool>(buf: &mut [u64]) -> bool {
    if buf.is_empty() {
        return true;
    }
    unsafe { carry_asm::<ADD>(buf.as_mut_ptr(), buf.len()) }
}

#[inline]
pub fn inc_buf(buf: &mut [u64]) -> bool {
    carry_buf::<true>(buf)
}

#[inline]
pub fn dec_buf(buf: &mut [u64]) -> bool {
    carry_buf::<false>(buf)
}

#[inline(always)]
fn aors_prim<const ADD: bool>(buf: &mut [u64], prim: u64) -> bool {
    if prim == 0 {
        return false;
    }
    if buf.is_empty() {
        return true;
    }
    let (res, c) = if ADD {
        buf[0].overflowing_add(prim)
    } else {
        buf[0].overflowing_sub(prim)
    };
    buf[0] = res;
    if c && buf.len() > 1 {
        unsafe { carry_asm::<ADD>(buf.as_mut_ptr().add(1), buf.len() - 1) }
    } else {
        c
    }
}

#[inline]
pub fn add_prim(buf: &mut [u64], prim: u64) -> bool {
    aors_prim::<true>(buf, prim)
}

#[inline]
pub fn sub_prim(buf: &mut [u64], prim: u64) -> bool {
    aors_prim::<false>(buf, prim)
}

#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline]
pub(crate) unsafe fn add_shl1_asm_portable(u: *mut u64, c: *const u64, len: usize) -> u64 {
    let (mut prev, mut carry) = (0u64, false);
    for i in 0..len {
        let ui = *u.add(i);
        let ci = *c.add(i);
        let two_u = (ui << 1) | (prev >> 63);
        prev = ui;
        let (s1, c1) = two_u.overflowing_add(ci);
        let (s2, c2) = s1.overflowing_add(carry as u64);
        *u.add(i) = s2;
        carry = c1 | c2;
    }
    (prev >> 63) + carry as u64
}

// u[..len] = 2 * u[..len] + c[..len] (len >= 1), returning carry out in 0..=2.
// SAFETY: u and c valid for len limbs; u may equal c, must not otherwise overlap.
#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
pub(crate) unsafe fn add_shl1_asm(u: *mut u64, c: *const u64, len: usize) -> u64 {
    debug_assert!(len >= 1);
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        let carry: u64;
        asm!(
            "cmn xzr, xzr",                         // C = 0
            "mov {p}, xzr",
            "tbz {n}, #0, 2f",
            "ldr {a0}, [{u}]",
            "ldr {b0}, [{c}], #8",
            "extr {p}, {a0}, {p}, #63",
            "adcs {p}, {p}, {b0}",
            "str {p}, [{u}], #8",
            "mov {p}, {a0}",
            "2:",
            "tbz {n}, #1, 3f",
            "ldp {a0}, {a1}, [{u}]",
            "ldp {b0}, {b1}, [{c}], #16",
            "extr {p}, {a0}, {p}, #63",
            "extr {a0}, {a1}, {a0}, #63",
            "adcs {p}, {p}, {b0}",
            "adcs {a0}, {a0}, {b1}",
            "stp {p}, {a0}, [{u}], #16",
            "mov {p}, {a1}",
            "3:",
            "lsr {n}, {n}, #2",
            "cbz {n}, 5f",
            "4:",
            "ldp {a0}, {a1}, [{u}]",
            "ldp {a2}, {a3}, [{u}, #16]",
            "ldp {b0}, {b1}, [{c}], #16",
            "ldp {b2}, {b3}, [{c}], #16",
            "extr {p}, {a0}, {p}, #63",
            "extr {a0}, {a1}, {a0}, #63",
            "extr {a1}, {a2}, {a1}, #63",
            "extr {a2}, {a3}, {a2}, #63",
            "adcs {p}, {p}, {b0}",
            "adcs {a0}, {a0}, {b1}",
            "adcs {a1}, {a1}, {b2}",
            "adcs {a2}, {a2}, {b3}",
            "stp {p}, {a0}, [{u}], #16",
            "stp {a1}, {a2}, [{u}], #16",
            "mov {p}, {a3}",
            "sub {n}, {n}, #1",
            "cbnz {n}, 4b",
            "5:",
            "cset {o}, cs",
            "add {o}, {o}, {p}, lsr #63",
            u = inout(reg) u => _,
            c = inout(reg) c => _,
            n = inout(reg) len => _,
            o = out(reg) carry,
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
        carry
    }
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        let carry: u64;
        asm!(
            "test {n:e}, 1",
            "jz 2f",
            "mov {p}, [{u}]",
            "lea {t0}, [{p} + {p}]",
            "add {t0}, [{c}]",
            "mov [{u}], {t0}",
            "sbb {cb}, {cb}",
            "lea {u}, [{u} + 8]",
            "lea {c}, [{c} + 8]",
            "2:",
            "test {n:e}, 2",
            "jz 3f",
            "mov {t0}, [{u}]",
            "mov {t1}, [{u} + 8]",
            "mov {t2}, {t1}",
            "shld {t1}, {t0}, 1",
            "shld {t0}, {p}, 1",
            "mov {p}, {t2}",
            "add {cb}, {cb}",
            "adc {t0}, [{c}]",
            "adc {t1}, [{c} + 8]",
            "mov [{u}], {t0}",
            "mov [{u} + 8], {t1}",
            "sbb {cb}, {cb}",
            "lea {u}, [{u} + 16]",
            "lea {c}, [{c} + 16]",
            "3:",
            "shr {n}, 2",
            "jz 5f",
            ".p2align 4",
            "4:",
            "mov {t0}, [{u}]",
            "mov {t1}, [{u} + 8]",
            "mov {t2}, [{u} + 16]",
            "mov {t3}, {t2}",
            "shld {t2}, {t1}, 1",
            "shld {t1}, {t0}, 1",
            "shld {t0}, {p}, 1",
            "mov {p}, [{u} + 24]",
            "shr {t3}, 63",
            "lea {t3}, [{t3} + 2*{p}]",
            "add {cb}, {cb}",
            "adc {t0}, [{c}]",
            "adc {t1}, [{c} + 8]",
            "adc {t2}, [{c} + 16]",
            "adc {t3}, [{c} + 24]",
            "mov [{u}], {t0}",
            "mov [{u} + 8], {t1}",
            "mov [{u} + 16], {t2}",
            "mov [{u} + 24], {t3}",
            "sbb {cb}, {cb}",
            "lea {u}, [{u} + 32]",
            "lea {c}, [{c} + 32]",
            "dec {n}",
            "jnz 4b",
            "5:",
            "shr {p}, 63",
            "sub {p}, {cb}",
            u = inout(reg) u => _,
            c = inout(reg) c => _,
            n = inout(reg) len => _,
            p = inout(reg) 0u64 => carry,
            cb = inout(reg) 0u64 => _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            options(nostack),
        );
        carry
    }
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        add_shl1_asm_portable(u, c, len)
    }
}

/// Computes `u = 2 * u + c` in place (`u.len() >= c.len()`), returning the top carry in `0..=2`.
/// Equivalent to `shl_buf(u, 1)` followed by `add_buf(u, c)` (with the two carries summed),
/// fused into a single pass over the overlapping `c.len()` limbs.
#[inline]
pub fn add_shl1_buf(u: &mut [u64], c: &[u64]) -> u64 {
    assert!(u.len() >= c.len(), "u must be at least as long as c");
    if u.is_empty() {
        return 0;
    }
    let m = c.len();
    if m == 0 {
        return shl_buf(u, 1);
    }
    // SAFETY: u and c are non-overlapping and each has at least m >= 1 limbs.
    let carry = unsafe { add_shl1_asm(u.as_mut_ptr(), c.as_ptr(), m) };
    if m == u.len() {
        return carry;
    }
    // Upper limbs u[m..]: compute 2 * u[m..] + carry (carry in 0..=2).
    // Bit 0 folds into the shift-left-by-1 pass for free; only carry == 2 needs +2 propagation.
    let mut prev = carry & 1;
    for x in &mut u[m..] {
        let cur = *x;
        *x = (cur << 1) | prev;
        prev = cur >> 63;
    }
    if carry == 2 {
        prev += add_prim(&mut u[m..], 2) as u64;
    }
    prev
}

#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline]
pub(crate) unsafe fn avg_asm_portable(out: *mut u64, a: *const u64, b: *const u64, len: usize) {
    debug_assert!(len >= 1);
    let (mut prev, mut carry) = (*a).overflowing_add(*b);
    for i in 1..len {
        let (s1, c1) = (*a.add(i)).overflowing_add(*b.add(i));
        let (s2, c2) = s1.overflowing_add(carry as u64);
        carry = c1 | c2;
        *out.add(i - 1) = (prev >> 1) | (s2 << 63);
        prev = s2;
    }
    *out.add(len - 1) = (prev >> 1) | ((carry as u64) << 63);
}

// out[..len] = (a[..len] + b[..len]) >> 1 with exact carry bit shifted into top limb (len >= 1).
// SAFETY: out, a, b valid for len limbs; out may equal a and/or b, must not otherwise overlap.
#[cfg_attr(target_arch = "x86_64", inline(never))]
#[cfg_attr(not(target_arch = "x86_64"), inline)]
pub(crate) unsafe fn avg_asm(out: *mut u64, a: *const u64, b: *const u64, len: usize) {
    debug_assert!(len >= 1);
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        asm!(
            "ldr {p}, [{a}], #8",
            "ldr {a0}, [{b}], #8",
            "adds {p}, {p}, {a0}",
            "tbz {n}, #0, 2f",
            "ldr {a0}, [{a}], #8",
            "ldr {b0}, [{b}], #8",
            "adcs {a0}, {a0}, {b0}",
            "extr {p}, {a0}, {p}, #1",
            "str {p}, [{o}], #8",
            "mov {p}, {a0}",
            "2:",
            "tbz {n}, #1, 3f",
            "ldp {a0}, {a1}, [{a}], #16",
            "ldp {b0}, {b1}, [{b}], #16",
            "adcs {a0}, {a0}, {b0}",
            "adcs {a1}, {a1}, {b1}",
            "extr {p}, {a0}, {p}, #1",
            "extr {a0}, {a1}, {a0}, #1",
            "stp {p}, {a0}, [{o}], #16",
            "mov {p}, {a1}",
            "3:",
            "lsr {n}, {n}, #2",
            "cbz {n}, 5f",
            "4:",
            "ldp {a0}, {a1}, [{a}], #16",
            "ldp {a2}, {a3}, [{a}], #16",
            "ldp {b0}, {b1}, [{b}], #16",
            "ldp {b2}, {b3}, [{b}], #16",
            "adcs {a0}, {a0}, {b0}",
            "adcs {a1}, {a1}, {b1}",
            "adcs {a2}, {a2}, {b2}",
            "adcs {a3}, {a3}, {b3}",
            "extr {p}, {a0}, {p}, #1",
            "extr {a0}, {a1}, {a0}, #1",
            "extr {a1}, {a2}, {a1}, #1",
            "extr {a2}, {a3}, {a2}, #1",
            "stp {p}, {a0}, [{o}], #16",
            "stp {a1}, {a2}, [{o}], #16",
            "mov {p}, {a3}",
            "sub {n}, {n}, #1",
            "cbnz {n}, 4b",
            "5:",
            "cset {a0}, cs",
            "extr {p}, {a0}, {p}, #1",
            "str {p}, [{o}]",
            a = inout(reg) a => _,
            b = inout(reg) b => _,
            o = inout(reg) out => _,
            n = inout(reg) len - 1 => _,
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
    }
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        asm!(
            "mov {p}, [{a}]",
            "add {p}, [{b}]",
            "sbb {cb}, {cb}",
            "lea {a}, [{a} + 8]",
            "lea {b}, [{b} + 8]",
            "test {n:e}, 1",
            "jz 2f",
            "add {cb}, {cb}",
            "mov {t0}, [{a}]",
            "adc {t0}, [{b}]",
            "sbb {cb}, {cb}",
            "shrd {p}, {t0}, 1",
            "mov [{o}], {p}",
            "mov {p}, {t0}",
            "lea {a}, [{a} + 8]",
            "lea {b}, [{b} + 8]",
            "lea {o}, [{o} + 8]",
            "2:",
            "test {n:e}, 2",
            "jz 3f",
            "add {cb}, {cb}",
            "mov {t0}, [{a}]",
            "adc {t0}, [{b}]",
            "mov {t1}, [{a} + 8]",
            "adc {t1}, [{b} + 8]",
            "sbb {cb}, {cb}",
            "shrd {p}, {t0}, 1",
            "mov [{o}], {p}",
            "shrd {t0}, {t1}, 1",
            "mov [{o} + 8], {t0}",
            "mov {p}, {t1}",
            "lea {a}, [{a} + 16]",
            "lea {b}, [{b} + 16]",
            "lea {o}, [{o} + 16]",
            "3:",
            "shr {n}, 2",
            "jz 5f",
            ".p2align 4",
            "4:",
            "add {cb}, {cb}",
            "mov {t0}, [{a}]",
            "adc {t0}, [{b}]",
            "mov {t1}, [{a} + 8]",
            "adc {t1}, [{b} + 8]",
            "mov {t2}, [{a} + 16]",
            "adc {t2}, [{b} + 16]",
            "mov {t3}, [{a} + 24]",
            "adc {t3}, [{b} + 24]",
            "sbb {cb}, {cb}",
            "shrd {p}, {t0}, 1",
            "mov [{o}], {p}",
            "shrd {t0}, {t1}, 1",
            "mov [{o} + 8], {t0}",
            "shrd {t1}, {t2}, 1",
            "mov [{o} + 16], {t1}",
            "shrd {t2}, {t3}, 1",
            "mov [{o} + 24], {t2}",
            "mov {p}, {t3}",
            "lea {a}, [{a} + 32]",
            "lea {b}, [{b} + 32]",
            "lea {o}, [{o} + 32]",
            "dec {n}",
            "jnz 4b",
            "5:",
            "add {cb}, {cb}",
            "rcr {p}, 1",
            "mov [{o}], {p}",
            a = inout(reg) a => _,
            b = inout(reg) b => _,
            o = inout(reg) out => _,
            n = inout(reg) len - 1 => _,
            p = out(reg) _,
            cb = out(reg) _,
            t0 = out(reg) _,
            t1 = out(reg) _,
            t2 = out(reg) _,
            t3 = out(reg) _,
            options(nostack),
        );
    }
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        avg_asm_portable(out, a, b, len);
    }
}

/// Computes `out = (a + b) >> 1` with the carry bit of `a + b` shifted into `out`'s top bit.
/// All three slices must have equal length.
#[inline]
pub fn avg_buf(a: &[u64], b: &[u64], out: &mut [u64]) {
    assert!(
        a.len() == b.len() && out.len() == a.len(),
        "a, b, and out must have the same length"
    );
    if a.is_empty() {
        return;
    }
    // SAFETY: out, a, b are valid for a.len() >= 1 limbs and out does not alias a or b.
    unsafe { avg_asm(out.as_mut_ptr(), a.as_ptr(), b.as_ptr(), a.len()) }
}

// The row kernels behind Rows (mod.rs), shared by mul_buf, sqr_buf and the high products
// (mul.rs), Knuth's division (div.rs), add_mul and sub_mul below, and the tuner.

// Rows (mod.rs) for mul_buf and its kin; callers check out.len() >= l.len() once per
// product. mulx/adcx/adox rows, run inside rows_dispatch!'s bmi2/adx copies.
// Four-row fused pass on x86-64 ADX: rotates (w0, w1, w2, w3) across 4 limbs per block and
// folds both CF and OF into the fresh high word at the end of every step.

#[cfg(all(not(miri), target_arch = "x86_64"))]
macro_rules! adx_row4_impl {
    (@step add, $off:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        adx_row4_impl!(
            @step_emit ("adox {", $r0, "}, [{o}", $off, "]\n",),
            $off, $r0, $r1, $r2, $r3
        )
    };
    (@step set, $off:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        adx_row4_impl!(@step_emit (), $off, $r0, $r1, $r2, $r3)
    };
    (@step_emit ($($rd:literal,)*), $off:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "mov rdx, [{a}", $off, "]\n",
            $($rd,)*
            "mulx {hi}, {lo}, [{b}]\n",
            "adcx {", $r0, "}, {lo}\n",
            "mov [{o}", $off, "], {", $r0, "}\n",
            "adox {", $r1, "}, {hi}\n",
            "mulx {hi}, {lo}, [{b} + 8]\n",
            "adcx {", $r1, "}, {lo}\n",
            "adox {", $r2, "}, {hi}\n",
            "mulx {hi}, {lo}, [{b} + 16]\n",
            "adcx {", $r2, "}, {lo}\n",
            "adox {", $r3, "}, {hi}\n",
            "mulx {", $r0, "}, {lo}, [{b} + 24]\n",
            "adcx {", $r3, "}, {lo}\n",
            "adox {", $r0, "}, {z}\n",
            "adcx {", $r0, "}, {z}",
        )
    };
    ($mode:ident, $a:expr, $b:expr, $out:expr, $init:expr) => {{
        let (a, b, out, [mut w0, mut w1, mut w2, mut w3]): (&[u64], [u64; 4], &mut [u64], [u64; 4]) =
            ($a, $b, $out, $init);
        debug_assert!(out.len() >= a.len());
        let (len, a, b_ptr, out) = (a.len(), a.as_ptr(), b.as_ptr(), out.as_mut_ptr());
        asm!(
            "xor {z:e}, {z:e}",
            "test rcx, rcx",                        // CF = OF = 0
            "jz 3f",
            ".p2align 4",
            "2:",
            // Rotate (w0, w1, w2, w3) across 4 steps so each ends at the next slot.
            adx_row4_impl!(@step $mode, "", "w0", "w1", "w2", "w3"),
            adx_row4_impl!(@step $mode, " + 8", "w1", "w2", "w3", "w0"),
            adx_row4_impl!(@step $mode, " + 16", "w2", "w3", "w0", "w1"),
            adx_row4_impl!(@step $mode, " + 24", "w3", "w0", "w1", "w2"),
            "lea {a}, [{a} + 32]",
            "lea {o}, [{o} + 32]",
            "dec rcx",
            "jnz 2b",
            "3:",
            "mov rcx, {rem}",
            "test rcx, rcx",                        // CF = OF = 0
            "jz 5f",
            "4:",
            adx_row4_impl!(@step $mode, "", "w0", "w1", "w2", "w3"),
            // Rotate (w1, w2, w3, w0) -> (w0, w1, w2, w3)
            "mov {hi}, {w0}",
            "mov {w0}, {w1}",
            "mov {w1}, {w2}",
            "mov {w2}, {w3}",
            "mov {w3}, {hi}",
            "lea {a}, [{a} + 8]",
            "lea {o}, [{o} + 8]",
            "dec rcx",
            "jnz 4b",
            "5:",
            inout("rcx") len / 4 => _,
            rem = in(reg) len % 4,
            a = inout(reg) a => _,
            o = inout(reg) out => _,
            b = in(reg) b_ptr,
            w0 = inout(reg) w0,
            w1 = inout(reg) w1,
            w2 = inout(reg) w2,
            w3 = inout(reg) w3,
            hi = out(reg) _,
            lo = out(reg) _,
            z = out(reg) _,
            out("rdx") _,
            options(nostack),
        );
        [w0, w1, w2, w3]
    }};
}

// Eight-limb mulx/adcx/adox row kernel: `add` (out += s*l + c), `sub` (out -= s*l), and `set`
// (out = s*l + c, alias-safe when l == out because each limb is read before it is stored).
// Each 8-limb block uses macro-fused `dec rcx; jnz` by folding OF into the fresh high word
// (clearing OF while preserving CF across `dec rcx`).
#[cfg(all(not(miri), target_arch = "x86_64"))]
macro_rules! adx_row8_impl {
    (@step add, $off:literal, $hin:literal, $hout:literal) => {
        concat!(
            "mulx {", $hout, "}, {lo}, [{l}", $off, "]\n",
            "adcx {lo}, {", $hin, "}\n",
            "adox {lo}, [{o}", $off, "]\n",
            "mov [{o}", $off, "], {lo}",
        )
    };
    (@step sub, $off:literal, $hin:literal, $hout:literal) => {
        concat!(
            "mulx {", $hout, "}, {lo}, [{l}", $off, "]\n",
            "adox {lo}, {", $hin, "}\n",
            "not {lo}\n",
            "adcx {lo}, [{o}", $off, "]\n",
            "mov [{o}", $off, "], {lo}",
        )
    };
    (@step set, $off:literal, $hin:literal, $hout:literal) => {
        concat!(
            "mulx {", $hout, "}, {lo}, [{l}", $off, "]\n",
            "adcx {lo}, {", $hin, "}\n",
            "mov [{o}", $off, "], {lo}",
        )
    };
    (@body $mode:ident,
        init: [$($init:tt)*],
        blk_fold: [$($blk_fold:tt)*],
        mid: [$($mid:tt)*],
        tail_fold: [$($tail_fold:tt)*],
        epilogue: [$($epilogue:tt)*],
        s: $s:expr, l: $l:expr, o: $o:expr, len: $len:expr,
        extra: [$($extra:tt)*]
    ) => {
        asm!(
            $($init)*
            "jz 3f",
            ".p2align 4",
            "2:",
            adx_row8_impl!(@step $mode, "", "h0", "h1"),
            adx_row8_impl!(@step $mode, " + 8", "h1", "h0"),
            adx_row8_impl!(@step $mode, " + 16", "h0", "h1"),
            adx_row8_impl!(@step $mode, " + 24", "h1", "h0"),
            adx_row8_impl!(@step $mode, " + 32", "h0", "h1"),
            adx_row8_impl!(@step $mode, " + 40", "h1", "h0"),
            adx_row8_impl!(@step $mode, " + 48", "h0", "h1"),
            adx_row8_impl!(@step $mode, " + 56", "h1", "h0"),
            $($blk_fold)*
            "lea {l}, [{l} + 64]",
            "lea {o}, [{o} + 64]",
            "dec rcx",                              // preserves CF, clears OF
            "jnz 2b",
            "3:",
            $($mid)*
            "4:",
            adx_row8_impl!(@step $mode, "", "h0", "h1"),
            $($tail_fold)*
            "mov {h0}, {h1}",
            "lea {l}, [{l} + 8]",
            "lea {o}, [{o} + 8]",
            "dec rcx",                              // preserves CF, clears OF
            "jnz 4b",
            "5:",
            $($epilogue)*
            inout("rdx") $s => _,
            inout("rcx") $len / 8 => _,
            rem = inout(reg) $len % 8 => _,
            l = inout(reg) $l => _,
            o = inout(reg) $o => _,
            $($extra)*
            options(nostack),
        )
    };
    (@set $s:expr, $l:expr, $out:expr, $len:expr, $c:expr) => {{
        let top: u64;
        adx_row8_impl!(@body set,
            init: ["test rcx, rcx",],
            blk_fold: [],
            // Fold CF into h0 (rcx == 0): 0 blocks => CF == 0; >=1 blocks => h0 <= B - 2.
            mid: ["adcx {h0}, rcx", "mov rcx, {rem}", "test rcx, rcx", "jz 5f",],
            tail_fold: [],
            epilogue: ["adcx {h0}, rcx",],
            s: $s, l: $l, o: $out, len: $len,
            extra: [h0 = inout(reg) $c => top, h1 = out(reg) _, lo = out(reg) _,]
        );
        top
    }};
    (add, $s:expr, $l:expr, $out:expr, $c:expr) => {{
        let (l, out): (&[u64], &mut [u64]) = ($l, $out);
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let top: u64;
        adx_row8_impl!(@body add,
            init: ["xor {z:e}, {z:e}", "test rcx, rcx",],
            // OF = 0; h0 <= B - 1; CF still live.
            blk_fold: ["adox {h0}, {z}",],
            // Fold remaining CF into h0 (rcx == 0): out + c + s*l < B^(len+1) so h0 + CF <= B - 1
            // and CF clears to 0 on both paths (0 blocks => CF == 0 already).
            mid: ["adcx {h0}, rcx", "mov rcx, {rem}", "test rcx, rcx", "jz 5f",],
            tail_fold: ["adox {h1}, {z}",],
            epilogue: ["adcx {h0}, rcx",],
            s: $s, l: l, o: out, len: len,
            extra: [h0 = inout(reg) $c => top, h1 = out(reg) _, lo = out(reg) _, z = out(reg) _,]
        );
        top
    }};
    (sub, $s:expr, $l:expr, $out:expr) => {{
        let (l, out): (&[u64], &mut [u64]) = ($l, $out);
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let borrow: u64;
        adx_row8_impl!(@body sub,
            // OF = 0, ZF = (rcx == 0), then CF = 1 (no-borrow) leaving ZF & OF untouched.
            init: ["xor {h0:e}, {h0:e}", "xor {z:e}, {z:e}", "test rcx, rcx", "stc",],
            // Fold product OF into h0 <= B - 2; OF = 0.
            blk_fold: ["adox {h0}, {z}",],
            // 4-limb tail (len & 4), then len % 4 scalar limbs — stays in 9 caller-saved GPRs
            // (zero stack frame): `dec` preserves CF, clears OF (lo in -3..=4), and sets SF = (rem < 4).
            mid: [
                "lea {lo}, [{rem} - 3]",
                "dec {lo}",
                "js 6f",
                "mov {rem}, {lo}",
                adx_row8_impl!(@step sub, "", "h0", "h1"),
                adx_row8_impl!(@step sub, " + 8", "h1", "h0"),
                adx_row8_impl!(@step sub, " + 16", "h0", "h1"),
                adx_row8_impl!(@step sub, " + 24", "h1", "h0"),
                "adox {h0}, {z}",
                "lea {l}, [{l} + 32]",
                "lea {o}, [{o} + 32]",
                "6:",
                "mov rcx, {rem}",
                "jrcxz 5f",
            ],
            tail_fold: ["adox {h1}, {z}",],
            // h0 is the exact top limb of s * l (<= B - 2), CF is 1 - borrow_out.
            epilogue: ["lea {lo}, [{h0} + 1]", "cmovc {lo}, {h0}",],
            s: $s, l: l, o: out, len: len,
            extra: [h0 = out(reg) _, h1 = out(reg) _, z = out(reg) _, lo = out(reg) borrow,]
        );
        borrow
    }};
    (set, $s:expr, $l:expr, $out:expr, $c:expr) => {{
        let (l, out): (&[u64], &mut [u64]) = ($l, $out);
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        adx_row8_impl!(@set $s, l, out, len, $c)
    }};
    (set_in_place, $s:expr, $buf:expr, $c:expr) => {{
        let buf: &mut [u64] = $buf;
        let (len, p) = (buf.len(), buf.as_mut_ptr());
        adx_row8_impl!(@set $s, p as *const u64, p, len, $c)
    }};
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
impl Rows for Adx {
    const PREFER_COMP: bool = true;

    #[inline(always)]
    unsafe fn add_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        adx_row8_impl!(add, s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        adx_row8_impl!(set, s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c_in_place(s: u64, buf: &mut [u64], c: u64) -> u64 {
        adx_row8_impl!(set_in_place, s, buf, c)
    }

    #[inline(always)]
    unsafe fn set2(p0: u64, p1: u64, l: &[u64], out: &mut [u64]) -> u128 {
        debug_assert!(out.len() >= l.len());
        adx_set2_row(l.as_ptr(), out.as_mut_ptr(), l.len(), p0, p1)
    }

    #[inline(always)]
    unsafe fn set2_in_place(p0: u64, p1: u64, buf: &mut [u64]) -> u128 {
        adx_set2_row(buf.as_ptr(), buf.as_mut_ptr(), buf.len(), p0, p1)
    }

    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        adx_row8_impl!(sub, s, l, out)
    }

    #[inline(always)]
    unsafe fn set4(a: &[u64], b: [u64; 4], out: &mut [u64], init: [u64; 4]) -> [u64; 4] {
        adx_row4_impl!(set, a, b, out, init)
    }

    #[inline(always)]
    unsafe fn add4(a: &[u64], b: [u64; 4], out: &mut [u64], init: [u64; 4]) -> [u64; 4] {
        adx_row4_impl!(add, a, b, out, init)
    }

    #[inline(always)]
    unsafe fn diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        debug_assert!(!x.is_empty() && out.len() == 2 * x.len() - 1 && bit <= 1);
        macro_rules! diag_step {
            ($xoff:literal, $o0:literal, $o1:literal $(, $save:literal)?) => {
                concat!(
                    "mov rdx, [{x}", $xoff, "]\n",
                    "mulx {h}, {l}, rdx\n",
                    "mov {o0}, [{o}", $o0, "]\n",
                    "mov {o1}, [{o}", $o1, "]\n",
                    $($save, "\n",)?
                    "adox {o0}, {o0}\n",
                    "adcx {o0}, {l}\n",
                    "adox {o1}, {o1}\n",
                    "adcx {o1}, {h}\n",
                    "mov [{o}", $o0, "], {o0}\n",
                    "mov [{o}", $o1, "], {o1}",
                )
            };
        }
        let (n, x, out) = (x.len(), x.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
            // Test n8 before `neg {b}` sets CF/OF so we avoid `jrcxz` inside the hot loop.
            "test rcx, rcx",
            "jz 3f",
            "neg {b}",                              // CF = bit, OF = 0
            ".p2align 4",
            "2:",
            diag_step!("", "", " + 8"),
            diag_step!(" + 8", " + 16", " + 24"),
            diag_step!(" + 16", " + 32", " + 40"),
            diag_step!(" + 24", " + 48", " + 56"),
            diag_step!(" + 32", " + 64", " + 72"),
            diag_step!(" + 40", " + 80", " + 88"),
            diag_step!(" + 48", " + 96", " + 104"),
            // Save pre-doubled o1 in dead `{b}`: `adox {b}, {b}` after `dec rcx` restores
            // OF = msb(o1) regardless of OF_in without touching CF or ZF.
            diag_step!(" + 56", " + 112", " + 120", "mov {b}, {o1}"),
            "lea {x}, [{x} + 64]",
            "lea {o}, [{o} + 128]",
            "dec rcx",
            "adox {b}, {b}",
            "jnz 2b",
            "jmp 7f",
            "3:",
            "neg {b}",                              // CF = bit, OF = 0
            "7:",
            // The remaining (n - 1) % 8 limbs, one per pass.
            "mov rcx, {rem}",
            "jrcxz 5f",
            "4:",
            diag_step!("", "", " + 8", "mov {b}, {o1}"),
            "lea {x}, [{x} + 8]",
            "lea {o}, [{o} + 16]",
            "dec rcx",
            "adox {b}, {b}",
            "jnz 4b",
            "5:",
            // x's top limb: its square's low limb into out's last, its high limb returned with
            // both carries (out + bit + x² < B^(2n), so no carry out). rcx is zero here.
            "mov rdx, [{x}]",
            "mulx {h}, {l}, rdx",
            "mov {o0}, [{o}]",
            "adox {o0}, {o0}",
            "adcx {o0}, {l}",
            "mov [{o}], {o0}",
            "adcx {h}, rcx",
            "adox {h}, rcx",
            inout("rcx") (n - 1) / 8 => _,
            rem = in(reg) (n - 1) % 8,
            x = inout(reg) x => _,
            o = inout(reg) out => _,
            b = inout(reg) bit => _,
            h = out(reg) top,
            l = out(reg) _,
            o0 = out(reg) _,
            o1 = out(reg) _,
            out("rdx") _,
            options(nostack),
        );
        top
    }
}

#[cfg(all(miri, target_arch = "x86_64"))]
impl Rows for Adx {
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        Base::sub(s, l, out)
    }
}

// out[..len] = l[..len] * (p1 B + p0), returning the top two limbs as u128.
// Single-pass rolling 2-row kernel: loads each `l[j]` once into `rdx` before storing `out[j]`, so
// it works both out-of-place (`Adx::set2`) and in-place (`Adx::set2_in_place`, `l == out`). Uses
// 12 GPRs (zero XMM spills) and macro-fused `dec rcx; jnz`. By induction `w1*B + w0 <= B^2 - 2`,
// so at every step `T <= B^3 - B - 1` and the final `adox`/`adcx` folds both clear CF and OF.
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
unsafe fn adx_set2_row(l: *const u64, out: *mut u64, len: usize, p0: u64, p1: u64) -> u128 {
    #[rustfmt::skip]
    macro_rules! step2 {
        ($off:literal, $a:literal, $b:literal) => {
            concat!(
                "xor {z:e}, {z:e}\n",               // z = 0, CF = OF = 0 (breaks flag dep)
                "mov rdx, [{l}", $off, "]\n",
                "mulx {hi}, {lo}, {p0}\n",
                "adcx {", $a, "}, {lo}\n",
                "mov [{o}", $off, "], {", $a, "}\n",
                "adox {", $b, "}, {hi}\n",
                "mulx {", $a, "}, {lo}, {p1}\n",
                "adcx {", $b, "}, {lo}\n",
                "adox {", $a, "}, {z}\n",
                "adcx {", $a, "}, {z}",
            )
        };
    }
    let (w0, w1): (u64, u64);
    asm!(
        "xor {w0:e}, {w0:e}",
        "xor {w1:e}, {w1:e}",
        "test rcx, rcx",
        "jz 3f",
        ".p2align 4",
        "2:",
        step2!("", "w0", "w1"),
        step2!(" + 8", "w1", "w0"),
        step2!(" + 16", "w0", "w1"),
        step2!(" + 24", "w1", "w0"),
        "lea {l}, [{l} + 32]",
        "lea {o}, [{o} + 32]",
        "dec rcx",
        "jnz 2b",
        "3:",
        "mov rcx, {rem}",
        "test rcx, rcx",
        "jz 5f",
        "4:",
        step2!("", "w0", "w1"),
        // Rotate (w1, w0) -> (w0, w1)
        "mov {hi}, {w0}",
        "mov {w0}, {w1}",
        "mov {w1}, {hi}",
        "lea {l}, [{l} + 8]",
        "lea {o}, [{o} + 8]",
        "dec rcx",
        "jnz 4b",
        "5:",
        inout("rcx") len / 4 => _,
        out("rdx") _,
        rem = in(reg) len % 4,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        p0 = in(reg) p0,
        p1 = in(reg) p1,
        w0 = out(reg) w0,
        w1 = out(reg) w1,
        hi = out(reg) _,
        lo = out(reg) _,
        z = out(reg) _,
        options(nostack),
    );
    (w0 as u128) | ((w1 as u128) << 64)
}

// Base: the rows every CPU of the architecture runs, AArch64 asm, x86-64 staged asm, and plain
// Rust elsewhere.

// out[..len] = s * l[..len] + c, returning the top limb. Works both out-of-place (`Base::set_c`)
// and in-place (`Base::set_c_in_place`, `l == out`): all four limbs of a block are loaded before
// storing. Keeps the carry flag C live across blocks and into the tail, with `h` holding the
// pending product high word; `sub`, `cbz`, `cbnz`, `add`, `mov`, `mul`, `umulh`, `ldp`, `stp`
// leave NZCV untouched.
#[cfg(all(not(miri), target_arch = "aarch64"))]
#[inline(always)]
unsafe fn aarch64_set_row(s: u64, l: *const u64, out: *mut u64, len: usize, c: u64) -> u64 {
    let top: u64;
    asm!(
        "cmn xzr, xzr",                         // C = 0
        "cbz {n}, 3f",
        "2:",
        "ldp {a0}, {a1}, [{l}]",
        "ldp {a2}, {a3}, [{l}, #16]",
        "umulh {h0}, {a0}, {s}",
        "mul {a0}, {a0}, {s}",
        "umulh {h1}, {a1}, {s}",
        "mul {a1}, {a1}, {s}",
        "umulh {h2}, {a2}, {s}",
        "mul {a2}, {a2}, {s}",
        "umulh {h3}, {a3}, {s}",
        "mul {a3}, {a3}, {s}",
        "adcs {a0}, {a0}, {h}",
        "adcs {a1}, {a1}, {h0}",
        "adcs {a2}, {a2}, {h1}",
        "adcs {a3}, {a3}, {h2}",
        "mov {h}, {h3}",                        // C stays live
        "stp {a0}, {a1}, [{o}]",
        "stp {a2}, {a3}, [{o}, #16]",
        "add {l}, {l}, #32",
        "add {o}, {o}, #32",
        "sub {n}, {n}, #1",
        "cbnz {n}, 2b",
        "3:",
        "cbz {rem}, 5f",
        "4:",
        "ldr {a0}, [{l}], #8",
        "umulh {h0}, {a0}, {s}",
        "mul {a0}, {a0}, {s}",
        "adcs {a0}, {a0}, {h}",
        "mov {h}, {h0}",                        // C stays live
        "str {a0}, [{o}], #8",
        "sub {rem}, {rem}, #1",
        "cbnz {rem}, 4b",
        "5:",
        // For len == 0, C == 0 so h + 0 = c; for len >= 1, h <= B - 2 so h + C <= B - 1.
        "adc {h}, {h}, xzr",
        s = in(reg) s,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        n = inout(reg) len / 4 => _,
        rem = inout(reg) len % 4 => _,
        h = inout(reg) c => top,
        a0 = out(reg) _,
        a1 = out(reg) _,
        a2 = out(reg) _,
        a3 = out(reg) _,
        h0 = out(reg) _,
        h1 = out(reg) _,
        h2 = out(reg) _,
        h3 = out(reg) _,
        options(nostack),
    );
    top
}

// out[..len] = l[..len] * (p1 B + p0), returning the top two limbs as u128.
// Works both out-of-place (`Base::set2`) and in-place (`Base::set2_in_place`, `l == out`): all
// four limbs of a block are loaded before storing. Decomposes each 4-limb block as
// `T = (c0 + A * p0) + B * (c1 + A * p1)` with three 5-word carry chains (no carry out of
// `c1`: `T <= (B^2 - 1) + (B^4 - 1)(B^2 - 1) = B^6 - 1`).
#[cfg(all(not(miri), target_arch = "aarch64"))]
#[inline(always)]
unsafe fn aarch64_set2_row(l: *const u64, out: *mut u64, len: usize, p0: u64, p1: u64) -> u128 {
    let (c0, c1): (u64, u64);
    asm!(
        "mov {c0}, xzr",
        "mov {c1}, xzr",
        "cbz {n}, 3f",
        "2:",
        "ldp {a0}, {a1}, [{l}]",
        "ldp {a2}, {a3}, [{l}, #16]",
        // P0 = c0 + A * p0 -> (r0, r1, r2, r3, r4)
        "mul {r0}, {a0}, {p0}",
        "umulh {h0}, {a0}, {p0}",
        "mul {r1}, {a1}, {p0}",
        "umulh {h1}, {a1}, {p0}",
        "mul {r2}, {a2}, {p0}",
        "umulh {h2}, {a2}, {p0}",
        "mul {r3}, {a3}, {p0}",
        "umulh {h3}, {a3}, {p0}",
        "adds {r0}, {r0}, {c0}",
        "adcs {r1}, {r1}, {h0}",
        "adcs {r2}, {r2}, {h1}",
        "adcs {r3}, {r3}, {h2}",
        "adc {r4}, {h3}, xzr",
        // P1 = c1 + A * p1 -> (a0, a1, a2, a3, h3)
        "umulh {h0}, {a0}, {p1}",
        "mul {a0}, {a0}, {p1}",
        "umulh {h1}, {a1}, {p1}",
        "mul {a1}, {a1}, {p1}",
        "umulh {h2}, {a2}, {p1}",
        "mul {a2}, {a2}, {p1}",
        "umulh {h3}, {a3}, {p1}",
        "mul {a3}, {a3}, {p1}",
        "adds {a0}, {a0}, {c1}",
        "adcs {a1}, {a1}, {h0}",
        "adcs {a2}, {a2}, {h1}",
        "adcs {a3}, {a3}, {h2}",
        "adc {h3}, {h3}, xzr",
        // Combine T = P0 + B * P1
        "adds {r1}, {r1}, {a0}",
        "adcs {r2}, {r2}, {a1}",
        "adcs {r3}, {r3}, {a2}",
        "adcs {c0}, {r4}, {a3}",
        "adc {c1}, {h3}, xzr",
        "stp {r0}, {r1}, [{o}]",
        "stp {r2}, {r3}, [{o}, #16]",
        "add {l}, {l}, #32",
        "add {o}, {o}, #32",
        "sub {n}, {n}, #1",
        "cbnz {n}, 2b",
        "3:",
        "cbz {rem}, 5f",
        "4:",
        "ldr {a0}, [{l}], #8",
        "mul {r0}, {a0}, {p0}",
        "umulh {h0}, {a0}, {p0}",
        "mul {r1}, {a0}, {p1}",
        "umulh {h1}, {a0}, {p1}",
        "adds {r0}, {r0}, {c0}",
        "adc {r2}, {h0}, xzr",
        "adds {r1}, {r1}, {c1}",
        "adc {c1}, {h1}, xzr",
        "adds {c0}, {r2}, {r1}",
        "adc {c1}, {c1}, xzr",
        "str {r0}, [{o}], #8",
        "sub {rem}, {rem}, #1",
        "cbnz {rem}, 4b",
        "5:",
        p0 = in(reg) p0,
        p1 = in(reg) p1,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        n = inout(reg) len / 4 => _,
        rem = inout(reg) len % 4 => _,
        c0 = out(reg) c0,
        c1 = out(reg) c1,
        a0 = out(reg) _,
        a1 = out(reg) _,
        a2 = out(reg) _,
        a3 = out(reg) _,
        r0 = out(reg) _,
        r1 = out(reg) _,
        r2 = out(reg) _,
        r3 = out(reg) _,
        r4 = out(reg) _,
        h0 = out(reg) _,
        h1 = out(reg) _,
        h2 = out(reg) _,
        h3 = out(reg) _,
        options(nostack),
    );
    ((c1 as u128) << 64) | (c0 as u128)
}

// AArch64 has one carry flag, so each pass of four limbs adds/subtracts the low limbs, then
// the high limbs one up with the carry/borrow in.
#[cfg(all(not(miri), target_arch = "aarch64"))]
macro_rules! aarch64_aors_row {
    (@body
        init: [$($init:tt)*],
        op: $op:literal, opc: $opc:literal, f1: $f1:literal, f2: $f2:literal,
        tail: [$($tail:tt)*],
        s: $s:expr, l: $l:expr, o: $o:expr, len: $len:expr,
        extra: [$($extra:tt)*]
    ) => {
        asm!(
            $($init)*
            "cbz {n}, 3f",
            "2:",
            "ldp {a0}, {a1}, [{l}]",
            "ldp {a2}, {a3}, [{l}, #16]",
            "ldp {w0}, {w1}, [{o}]",
            "ldp {w2}, {w3}, [{o}, #16]",
            "umulh {h0}, {a0}, {s}",
            "mul {a0}, {a0}, {s}",
            "umulh {h1}, {a1}, {s}",
            "mul {a1}, {a1}, {s}",
            "umulh {h2}, {a2}, {s}",
            "mul {a2}, {a2}, {s}",
            "umulh {h3}, {a3}, {s}",
            "mul {a3}, {a3}, {s}",
            concat!($op, " {w0}, {w0}, {a0}"),
            concat!($opc, " {w1}, {w1}, {a1}"),
            concat!($opc, " {w2}, {w2}, {a2}"),
            concat!($opc, " {w3}, {w3}, {a3}"),
            $f1,
            concat!($op, " {w0}, {w0}, {c}"),
            concat!($opc, " {w1}, {w1}, {h0}"),
            concat!($opc, " {w2}, {w2}, {h1}"),
            concat!($opc, " {w3}, {w3}, {h2}"),
            $f2,
            "stp {w0}, {w1}, [{o}]",
            "stp {w2}, {w3}, [{o}, #16]",
            "add {l}, {l}, #32",
            "add {o}, {o}, #32",
            "sub {n}, {n}, #1",
            "cbnz {n}, 2b",
            "3:",
            "cbz {rem}, 5f",
            "4:",
            $($tail)*
            "str {w0}, [{o}], #8",
            "sub {rem}, {rem}, #1",
            "cbnz {rem}, 4b",
            "5:",
            s = in(reg) $s,
            l = inout(reg) $l => _,
            o = inout(reg) $o => _,
            n = inout(reg) $len / 4 => _,
            rem = inout(reg) $len % 4 => _,
            $($extra)*
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            w0 = out(reg) _,
            w1 = out(reg) _,
            w2 = out(reg) _,
            w3 = out(reg) _,
            h0 = out(reg) _,
            h1 = out(reg) _,
            h2 = out(reg) _,
            h3 = out(reg) _,
            options(nostack),
        )
    };
    (add, $s:expr, $l:expr, $out:expr, $c:expr) => {{
        let (l, out): (&[u64], &mut [u64]) = ($l, $out);
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let top: u64;
        aarch64_aors_row!(@body
            init: [],
            // No carry out: out + c + s * l[0..4] < 2^320.
            op: "adds", opc: "adcs", f1: "cset {t}, cs", f2: "adc {c}, {h3}, {t}",
            tail: [
                "ldr {a0}, [{l}], #8",
                "ldr {w0}, [{o}]",
                "umulh {h0}, {a0}, {s}",
                "mul {a0}, {a0}, {s}",
                "adds {w0}, {w0}, {a0}",
                "adc {h0}, {h0}, xzr",              // h0 <= 2^64 - 2, so no carry out
                "adds {w0}, {w0}, {c}",
                "adc {c}, {h0}, xzr",
            ],
            s: $s, l: l, o: out, len: len,
            extra: [c = inout(reg) $c => top, t = out(reg) _,]
        );
        top
    }};
    // Outgoing borrow <= ceil(((B - 1)(B^4 - 1) + B - 1) / B^4) = B - 1, so neither `cinc` overflows.
    (sub, $s:expr, $l:expr, $out:expr) => {{
        let (l, out): (&[u64], &mut [u64]) = ($l, $out);
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let borrow: u64;
        aarch64_aors_row!(@body
            init: ["mov {c}, xzr",],
            op: "subs", opc: "sbcs", f1: "cinc {h3}, {h3}, cc", f2: "cinc {c}, {h3}, cc",
            tail: [
                "ldr {w0}, [{o}]",
                "ldr {a0}, [{l}], #8",
                "mul {a1}, {a0}, {s}",
                "umulh {h0}, {a0}, {s}",
                "adds {a1}, {a1}, {c}",
                "adc {c}, {h0}, xzr",
                "subs {w0}, {w0}, {a1}",
                "cinc {c}, {c}, cc",
            ],
            s: $s, l: l, o: out, len: len,
            extra: [c = out(reg) borrow,]
        );
        borrow
    }};
}

// Four-row fused pass on AArch64: keeps rolling four-limb carry W in (w0, w1, w2, w3) and
// rotates register names across four steps per block (zero `mov`s in the hot loop).
// Mode-parameterized (`add` for read-modify-write `Base::add4`, `set` for write-only `Base::set4`).
#[cfg(all(not(miri), target_arch = "aarch64"))]
macro_rules! aarch64_row4_impl {
    (@step add, $ap:literal, $op_ld:literal, $op_st:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "ldr {a}, ", $ap, "\n",
            "ldr {d}, ", $op_ld, "\n",
            "umulh {h0}, {a}, {v0}\n",
            "mul {l0}, {a}, {v0}\n",
            "umulh {h1}, {a}, {v1}\n",
            "mul {l1}, {a}, {v1}\n",
            "umulh {h2}, {a}, {v2}\n",
            "mul {l2}, {a}, {v2}\n",
            "umulh {h3}, {a}, {v3}\n",
            "mul {l3}, {a}, {v3}\n",
            "adds {", $r0, "}, {", $r0, "}, {l0}\n",
            "adcs {", $r1, "}, {", $r1, "}, {l1}\n",
            "adcs {", $r2, "}, {", $r2, "}, {l2}\n",
            "adcs {", $r3, "}, {", $r3, "}, {l3}\n",
            "adc {h3}, {h3}, xzr\n",
            "adds {", $r0, "}, {", $r0, "}, {d}\n",
            "adcs {", $r1, "}, {", $r1, "}, {h0}\n",
            "adcs {", $r2, "}, {", $r2, "}, {h1}\n",
            "adcs {", $r3, "}, {", $r3, "}, {h2}\n",
            "str {", $r0, "}, ", $op_st,
        )
    };
    (@step set, $ap:literal, $_op_ld:literal, $op_st:literal, $r0:literal, $r1:literal, $r2:literal, $r3:literal) => {
        concat!(
            "ldr {a}, ", $ap, "\n",
            "umulh {h0}, {a}, {v0}\n",
            "mul {l0}, {a}, {v0}\n",
            "umulh {h1}, {a}, {v1}\n",
            "mul {l1}, {a}, {v1}\n",
            "umulh {h2}, {a}, {v2}\n",
            "mul {l2}, {a}, {v2}\n",
            "umulh {h3}, {a}, {v3}\n",
            "mul {l3}, {a}, {v3}\n",
            "adds {", $r0, "}, {", $r0, "}, {l0}\n",
            "adcs {", $r1, "}, {", $r1, "}, {l1}\n",
            "adcs {", $r2, "}, {", $r2, "}, {l2}\n",
            "adcs {", $r3, "}, {", $r3, "}, {l3}\n",
            "adc {h3}, {h3}, xzr\n",
            "adds {", $r1, "}, {", $r1, "}, {h0}\n",
            "adcs {", $r2, "}, {", $r2, "}, {h1}\n",
            "adcs {", $r3, "}, {", $r3, "}, {h2}\n",
            "str {", $r0, "}, ", $op_st,
        )
    };
    (@body $mode:ident, $a:expr, $b:expr, $out:expr, $init:expr, extra: [$($extra:tt)*]) => {{
        let (a, b, out, [mut w0, mut w1, mut w2, mut w3]): (&[u64], [u64; 4], &mut [u64], [u64; 4]) =
            ($a, $b, $out, $init);
        debug_assert!(out.len() >= a.len());
        let (len, ap, op) = (a.len(), a.as_ptr(), out.as_mut_ptr());
        asm!(
            "cbz {n}, 3f",
            "2:",
            aarch64_row4_impl!(@step $mode, "[{ap}]", "[{op}]", "[{op}]", "w0", "w1", "w2", "w3"),
            "adc {w0}, {h3}, xzr",
            aarch64_row4_impl!(@step $mode, "[{ap}, #8]", "[{op}, #8]", "[{op}, #8]", "w1", "w2", "w3", "w0"),
            "adc {w1}, {h3}, xzr",
            aarch64_row4_impl!(@step $mode, "[{ap}, #16]", "[{op}, #16]", "[{op}, #16]", "w2", "w3", "w0", "w1"),
            "adc {w2}, {h3}, xzr",
            aarch64_row4_impl!(@step $mode, "[{ap}, #24]", "[{op}, #24]", "[{op}, #24]", "w3", "w0", "w1", "w2"),
            "adc {w3}, {h3}, xzr",
            "add {ap}, {ap}, #32",
            "add {op}, {op}, #32",
            "sub {n}, {n}, #1",
            "cbnz {n}, 2b",
            "3:",
            "cbz {rem}, 5f",
            "4:",
            aarch64_row4_impl!(@step $mode, "[{ap}], #8", "[{op}]", "[{op}], #8", "w0", "w1", "w2", "w3"),
            "mov {w0}, {w1}",
            "mov {w1}, {w2}",
            "mov {w2}, {w3}",
            "adc {w3}, {h3}, xzr",
            "sub {rem}, {rem}, #1",
            "cbnz {rem}, 4b",
            "5:",
            ap = inout(reg) ap => _,
            op = inout(reg) op => _,
            n = inout(reg) len / 4 => _,
            rem = inout(reg) len % 4 => _,
            v0 = in(reg) b[0],
            v1 = in(reg) b[1],
            v2 = in(reg) b[2],
            v3 = in(reg) b[3],
            w0 = inout(reg) w0,
            w1 = inout(reg) w1,
            w2 = inout(reg) w2,
            w3 = inout(reg) w3,
            a = out(reg) _,
            $($extra)*
            l0 = out(reg) _,
            l1 = out(reg) _,
            l2 = out(reg) _,
            l3 = out(reg) _,
            h0 = out(reg) _,
            h1 = out(reg) _,
            h2 = out(reg) _,
            h3 = out(reg) _,
            options(nostack),
        );
        [w0, w1, w2, w3]
    }};
    (add, $a:expr, $b:expr, $out:expr, $init:expr) => {
        aarch64_row4_impl!(@body add, $a, $b, $out, $init, extra: [d = out(reg) _,])
    };
    (set, $a:expr, $b:expr, $out:expr, $init:expr) => {
        aarch64_row4_impl!(@body set, $a, $b, $out, $init, extra: [])
    };
}

#[cfg(all(not(miri), target_arch = "aarch64"))]
impl Rows for Base {
    #[inline(always)]
    unsafe fn add_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        aarch64_aors_row!(add, s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        debug_assert!(out.len() >= l.len());
        aarch64_set_row(s, l.as_ptr(), out.as_mut_ptr(), l.len(), c)
    }

    #[inline(always)]
    unsafe fn set_c_in_place(s: u64, buf: &mut [u64], c: u64) -> u64 {
        aarch64_set_row(s, buf.as_ptr(), buf.as_mut_ptr(), buf.len(), c)
    }

    #[inline(always)]
    unsafe fn set2(p0: u64, p1: u64, l: &[u64], out: &mut [u64]) -> u128 {
        debug_assert!(out.len() >= l.len());
        aarch64_set2_row(l.as_ptr(), out.as_mut_ptr(), l.len(), p0, p1)
    }

    #[inline(always)]
    unsafe fn set2_in_place(p0: u64, p1: u64, buf: &mut [u64]) -> u128 {
        aarch64_set2_row(buf.as_ptr(), buf.as_mut_ptr(), buf.len(), p0, p1)
    }

    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        aarch64_aors_row!(sub, s, l, out)
    }

    #[inline(always)]
    unsafe fn set4(a: &[u64], b: [u64; 4], out: &mut [u64], init: [u64; 4]) -> [u64; 4] {
        aarch64_row4_impl!(set, a, b, out, init)
    }

    #[inline(always)]
    unsafe fn add4(a: &[u64], b: [u64; 4], out: &mut [u64], init: [u64; 4]) -> [u64; 4] {
        aarch64_row4_impl!(add, a, b, out, init)
    }

    // One carry chain, the squares': each limb is doubled by shifts (extr and orr take the
    // bit below), which leave C alone, as do the loop's sub and cbnz.
    #[inline(always)]
    unsafe fn diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        debug_assert!(!x.is_empty() && out.len() == 2 * x.len() - 1 && bit <= 1);
        #[rustfmt::skip]
        macro_rules! diag_step {
            ($ai:literal, $ld:literal, $st:literal) => {
                concat!(
                    "ldp {p}, {q}, ", $ld, "\n",
                    "mul {l}, {", $ai, "}, {", $ai, "}\n",
                    "umulh {h}, {", $ai, "}, {", $ai, "}\n",
                    "extr {t}, {q}, {p}, #63\n",
                    "orr {p}, {c}, {p}, lsl #1\n",
                    "lsr {c}, {q}, #63\n",
                    "adcs {p}, {p}, {l}\n",
                    "adcs {t}, {t}, {h}\n",
                    "stp {p}, {t}, ", $st,
                )
            };
        }
        let (n, x, out) = (x.len(), x.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
            "cmn xzr, xzr",                     // C = 0
            // Four limbs of x below its top one per pass.
            "cbz {n}, 3f",
            "2:",
            "ldp {a0}, {a1}, [{x}]",
            "ldp {a2}, {a3}, [{x}, #16]",
            diag_step!("a0", "[{o}]", "[{o}]"),
            diag_step!("a1", "[{o}, #16]", "[{o}, #16]"),
            diag_step!("a2", "[{o}, #32]", "[{o}, #32]"),
            diag_step!("a3", "[{o}, #48]", "[{o}, #48]"),
            "add {x}, {x}, #32",
            "add {o}, {o}, #64",
            "sub {n}, {n}, #1",
            "cbnz {n}, 2b",
            "3:",
            // The other (n - 1) % 4, one a pass.
            "cbz {rem}, 5f",
            "4:",
            "ldr {a0}, [{x}], #8",
            diag_step!("a0", "[{o}]", "[{o}], #16"),
            "sub {rem}, {rem}, #1",
            "cbnz {rem}, 4b",
            "5:",
            // x's top limb: its square's low limb into out's last, its high limb returned
            // with out's top bit and the carry (out + bit + x² < B^(2n), so no carry out).
            "ldr {a0}, [{x}]",
            "ldr {p}, [{o}]",
            "mul {l}, {a0}, {a0}",
            "umulh {h}, {a0}, {a0}",
            "lsr {q}, {p}, #63",
            "orr {p}, {c}, {p}, lsl #1",
            "adcs {p}, {p}, {l}",
            "str {p}, [{o}]",
            "adc {h}, {h}, {q}",
            x = inout(reg) x => _,
            o = inout(reg) out => _,
            n = inout(reg) (n - 1) / 4 => _,
            rem = inout(reg) (n - 1) % 4 => _,
            c = inout(reg) bit => _,
            h = out(reg) top,
            l = out(reg) _,
            p = out(reg) _,
            q = out(reg) _,
            t = out(reg) _,
            a0 = out(reg) _,
            a1 = out(reg) _,
            a2 = out(reg) _,
            a3 = out(reg) _,
            options(nostack),
        );
        top
    }
}

// x86 without ADX: four-limb staged `mul` + `add`/`adc`/`sub`/`sbb` blocks using 13 GPRs.
// Because `mul` clobbers CF/OF, staging 4 products into registers amortizes carry propagation
// into one chain (`set`, alias-safe when l == out because all 4 limbs are multiplied before any
// store) or two chains (`aors`: `add`/`adc` or `sub`/`sbb`) per 4 limbs.
#[cfg(all(not(miri), target_arch = "x86_64"))]
macro_rules! x86_base_row {
    (@body [$($blk_store:tt)*] [$($tail_store:tt)*] $s:expr, $l:expr, $out:expr, $len:expr, $c:expr) => {{
        let carry: u64;
        asm!(
            "mov {l0}, {len}",
            "and {l0}, 3",
            "jz 3f",
            "4:",
            "mov rax, [{l}]",
            "mul {s}",
            "add rax, {c}",
            "adc rdx, 0",
            $($tail_store)*
            "mov {c}, rdx",
            "add {l}, 8",
            "add {o}, 8",
            "dec {l0}",
            "jnz 4b",
            "3:",
            "shr {len}, 2",
            "jz 5f",
            ".p2align 4",
            "2:",
            "mov rax, [{l}]",
            "mul {s}",
            "mov {l0}, rax",
            "mov {h0}, rdx",
            "mov rax, [{l} + 8]",
            "mul {s}",
            "mov {l1}, rax",
            "mov {h1}, rdx",
            "mov rax, [{l} + 16]",
            "mul {s}",
            "mov {l2}, rax",
            "mov {h2}, rdx",
            "mov rax, [{l} + 24]",
            "mul {s}",
            "add {l0}, {c}",
            "adc {l1}, {h0}",
            "adc {l2}, {h1}",
            "adc rax, {h2}",
            "adc rdx, 0",
            $($blk_store)*
            "mov {c}, rdx",
            "add {l}, 32",
            "add {o}, 32",
            "dec {len}",
            "jnz 2b",
            "5:",
            s = in(reg) $s,
            l = inout(reg) $l => _,
            o = inout(reg) $out => _,
            len = inout(reg) $len => _,
            c = inout(reg) $c => carry,
            l0 = out(reg) _,
            h0 = out(reg) _,
            l1 = out(reg) _,
            h1 = out(reg) _,
            l2 = out(reg) _,
            h2 = out(reg) _,
            out("rax") _,
            out("rdx") _,
            options(nostack),
        );
        carry
    }};
    (@set $s:expr, $l:expr, $out:expr, $len:expr, $c:expr) => {
        x86_base_row!(
            @body
            [
                "mov [{o}], {l0}",
                "mov [{o} + 8], {l1}",
                "mov [{o} + 16], {l2}",
                "mov [{o} + 24], rax",
            ]
            [
                "mov [{o}], rax",
            ]
            $s, $l, $out, $len, $c
        )
    };
    (set $s:expr, $l:expr, $out:expr, $c:expr) => {{
        let (l, out): (&[u64], &mut [u64]) = ($l, $out);
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        x86_base_row!(@set $s, l, out, len, $c)
    }};
    (set_in_place $s:expr, $buf:expr, $c:expr) => {{
        let buf: &mut [u64] = $buf;
        let (len, p) = (buf.len(), buf.as_mut_ptr());
        x86_base_row!(@set $s, p as *const u64, p, len, $c)
    }};
    (aors $op:literal, $opc:literal, $s:expr, $l:expr, $out:expr, $c:expr) => {{
        let (l, out): (&[u64], &mut [u64]) = ($l, $out);
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        x86_base_row!(
            @body
            [
                concat!($op, " QWORD PTR [{o}], {l0}"),
                concat!($opc, " QWORD PTR [{o} + 8], {l1}"),
                concat!($opc, " QWORD PTR [{o} + 16], {l2}"),
                concat!($opc, " QWORD PTR [{o} + 24], rax"),
                "adc rdx, 0",
            ]
            [
                concat!($op, " QWORD PTR [{o}], rax"),
                "adc rdx, 0",
            ]
            $s, l, out, len, $c
        )
    }};
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
impl Rows for Base {
    #[inline(always)]
    unsafe fn add_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        x86_base_row!(aors "add", "adc", s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        x86_base_row!(set s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c_in_place(s: u64, buf: &mut [u64], c: u64) -> u64 {
        x86_base_row!(set_in_place s, buf, c)
    }

    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        x86_base_row!(aors "sub", "sbb", s, l, out, 0u64)
    }
}

#[cfg(any(
    test,
    not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))
))]
#[cfg_attr(test, allow(dead_code))]
#[inline]
pub(crate) fn base_sub_portable(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
    // Borrow stays below B: s*x + borrow <= (B - 1)*B, so high limb + borrow bit fits in u64.
    let mut borrow = 0;
    for (o, &x) in out.iter_mut().zip(l) {
        let t = s as u128 * x as u128 + borrow as u128;
        let (r, b) = o.overflowing_sub(t as u64);
        *o = r;
        borrow = (t >> 64) as u64 + b as u64;
    }
    borrow
}

#[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
impl Rows for Base {
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        base_sub_portable(s, l, out)
    }
}

// out = 2 out + bit + Σ x[k]² B^(2k) for out.len() == 2 x.len() - 1, returning the
// limb that belongs at out[out.len()]: Rows::diag's default (x86 without ADX, targets
// without asm rows).
#[inline(always)]
pub(crate) fn double_add_sqr_diag(x: &[u64], out: &mut [u64], mut bit: u64) -> u64 {
    debug_assert_eq!(out.len(), 2 * x.len() - 1);
    let (&last, rest) = x.split_last().unwrap();
    let mut carry = 0u64;
    for (o, &v) in out.chunks_exact_mut(2).zip(rest) {
        let t = (o[1] as u128) << 64 | o[0] as u128;
        let doubled = t << 1 | bit as u128;
        bit = o[1] >> 63;
        // v² + carry <= (2^64 - 1)² + 1 < 2^128, so the single overflowing_add captures the carry.
        let (sum, c) = doubled.overflowing_add(v as u128 * v as u128 + carry as u128);
        o[0] = sum as u64;
        o[1] = (sum >> 64) as u64;
        carry = c as u64;
    }
    let sq = last as u128 * last as u128;
    let o = out.last_mut().unwrap();
    let top_bit = *o >> 63;
    let lo = ((*o << 1) | bit) as u128 + sq as u64 as u128 + carry as u128;
    *o = lo as u64;
    top_bit + (sq >> 64) as u64 + (lo >> 64) as u64
}

// Adds/subtracts `s * d` into/from equal-length `x`, returning the carry/borrow limb.
rows_dispatch!(#[inline(always)]
    pub fn add_mul_limb(x: &mut [u64], s: &[u64], d: u64) -> u64 = add_mul_rows
    if !s.is_empty() && s.len() >= k::base::limb_adx());
rows_dispatch!(#[inline(always)]
    pub fn sub_mul_limb(x: &mut [u64], s: &[u64], d: u64) -> u64 = sub_mul_rows
    if !s.is_empty() && s.len() >= k::base::limb_adx());

#[inline(always)]
fn add_mul_rows<K: Rows>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    aors_mul_rows::<K, true>(x, s, d)
}

#[inline(always)]
fn sub_mul_rows<K: Rows>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    aors_mul_rows::<K, false>(x, s, d)
}

#[inline(always)]
fn aors_mul_rows<K: Rows, const ADD: bool>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() == s.len(), "x and s must have equal length");
    if s.is_empty() {
        return 0;
    }
    unsafe {
        if ADD {
            K::add(d, s, x)
        } else {
            K::sub(d, s, x)
        }
    }
}

#[inline(always)]
fn aors_mul<const ADD: bool>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() >= s.len(), "x must be at least as long as s");
    if d == 0 {
        return 0;
    }
    if d == 1 {
        return aors_buf::<ADD>(x, s) as u64;
    }
    let (lo, hi) = x.split_at_mut(s.len());
    let carry = if ADD {
        add_mul_limb(lo, s, d)
    } else {
        sub_mul_limb(lo, s, d)
    };
    if hi.is_empty() {
        carry
    } else {
        aors_prim::<ADD>(hi, carry) as u64
    }
}

// Adds/subtracts `s * d` into/from `x` (`x.len() >= s.len()`), rippling carry/borrow through upper limbs.
#[inline]
pub fn add_mul(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    aors_mul::<true>(x, s, d)
}

#[inline]
pub fn sub_mul(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    aors_mul::<false>(x, s, d)
}

// Writes `src * s` into `dst` (`dst.len() >= src.len()`), returning the overflow limb when
// `dst.len() == src.len()`, or storing it at `dst[src.len()]` (zeroing any limbs above it) and
// returning `0`.
rows_dispatch!(
    pub(crate) fn mul_set(dst: &mut [u64], src: &[u64], s: u64) -> u64 = mul_set_rows
    if !src.is_empty() && src.len() >= k::base::prim_adx()
);

#[inline(always)]
fn mul_set_rows<K: Rows>(dst: &mut [u64], src: &[u64], s: u64) -> u64 {
    assert!(
        dst.len() >= src.len(),
        "dst must be at least as long as src"
    );
    if src.is_empty() || s == 0 {
        dst.fill(0);
        return 0;
    }
    let carry = unsafe { K::set(s, src, dst) };
    if dst.len() > src.len() {
        dst[src.len()] = carry;
        if dst.len() > src.len() + 1 {
            dst[src.len() + 1..].fill(0);
        }
        0
    } else {
        carry
    }
}

pub fn twos_comp(buf: &mut [u64]) {
    buf.iter_mut().for_each(|l| *l = !*l);
    inc_buf(buf);
}

// Canonical residues mod B^m - 1 in [0, B^m - 1) (all-ones is normalized to 0).

#[inline]
pub fn canon_mod_bnm1(buf: &mut [u64]) {
    if buf.iter().all(|&limb| limb == u64::MAX) {
        buf.fill(0);
    }
}

pub fn fold_mod_bnm1(x: &[u64], out: &mut [u64]) {
    let m = out.len();
    assert!(m != 0, "mod B^m - 1 needs m >= 1");
    if x.len() <= m {
        out[..x.len()].copy_from_slice(x);
        out[x.len()..].fill(0);
        if x.len() == m {
            canon_mod_bnm1(out);
        }
        return;
    }
    let c1 = &x[m..x.len().min(2 * m)];
    let k = c1.len();
    // SAFETY: out, x, and c1 are non-overlapping and each has at least k limbs.
    let mut carry = unsafe { add_asm(out.as_mut_ptr(), x.as_ptr(), c1.as_ptr(), k) };
    if k < m {
        out[k..m].copy_from_slice(&x[k..m]);
        if carry {
            // SAFETY: k < m == out.len(), so out[k..m] has m - k >= 1 limbs.
            carry = unsafe { carry_asm::<true>(out.as_mut_ptr().add(k), m - k) };
        }
    }
    if carry {
        inc_buf(out);
    }
    if x.len() > 2 * m {
        for chunk in x[2 * m..].chunks(m) {
            if add_buf(out, chunk) {
                inc_buf(out);
            }
        }
    }
    canon_mod_bnm1(out);
}

#[cfg(feature = "std")]
pub fn sub_mod_bnm1(a: &mut [u64], b: &[u64]) {
    debug_assert_eq!(a.len(), b.len());
    if sub_buf(a, b) {
        dec_buf(a);
    }
}

// In-place shifts by `sh < 64` bits (both auto-vectorize to ~1.5 cyc/limb).
pub fn shr_buf(buf: &mut [u64], sh: u8) -> u64 {
    assert!(sh < 64, "shift right must be less than 64");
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

pub fn shl_buf(buf: &mut [u64], sh: u8) -> u64 {
    assert!(sh < 64, "shift left must be less than 64");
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

// out <- floor(x * 2^sh), which must fit out. Single-pass fused copy+shift, zeroing only
// untouched prefix/suffix limbs.
pub(crate) fn shifted(x: &[u64], sh: i64, out: &mut [u64]) {
    let x = &x[..buf_len(x)];
    if x.is_empty() {
        out.fill(0);
        return;
    }
    let abs = sh.unsigned_abs();
    let v = (abs % 64) as u32;
    if sh >= 0 {
        let w = usize::try_from(abs / 64).expect("shifted result does not fit output buffer");
        let end = w
            .checked_add(x.len())
            .expect("shifted result does not fit output buffer");
        assert!(
            end <= out.len(),
            "shifted result does not fit output buffer"
        );
        if v == 0 {
            out[..w].fill(0);
            out[w..end].copy_from_slice(x);
            out[end..].fill(0);
        } else {
            let r = 64 - v;
            let top = x[x.len() - 1] >> r;
            assert!(
                end < out.len() || top == 0,
                "shifted result does not fit output buffer"
            );
            out[..w].fill(0);
            let dst = &mut out[w..end];
            dst[0] = x[0] << v;
            for (d, pair) in dst[1..].iter_mut().zip(x.windows(2)) {
                *d = (pair[1] << v) | (pair[0] >> r);
            }
            if end < out.len() {
                out[end] = top;
                out[end + 1..].fill(0);
            }
        }
    } else {
        let Ok(w) = usize::try_from(abs / 64) else {
            out.fill(0);
            return;
        };
        if w >= x.len() {
            out.fill(0);
            return;
        }
        let x = &x[w..];
        let n = x.len().min(out.len());
        assert!(
            x.len() <= n + 1,
            "shifted result does not fit output buffer"
        );
        if let Some(&hi) = x.get(n) {
            assert!(
                n > 0 && v > 0 && hi >> v == 0,
                "shifted result does not fit output buffer"
            );
            let l = 64 - v;
            for (d, pair) in out[..n].iter_mut().zip(x.windows(2)) {
                *d = (pair[0] >> v) | (pair[1] << l);
            }
        } else {
            if v == 0 {
                out[..n].copy_from_slice(x);
            } else {
                let l = 64 - v;
                for (d, pair) in out[..n - 1].iter_mut().zip(x.windows(2)) {
                    *d = (pair[0] >> v) | (pair[1] << l);
                }
                out[n - 1] = x[n - 1] >> v;
            }
            out[n..].fill(0);
        }
    }
}

pub(crate) fn split_sh(bits: u64) -> (usize, u8) {
    ((bits / 64) as usize, (bits % 64) as u8)
}

#[doc(hidden)]
pub mod fmath {
    //! Pure-`core` `f64` helpers for `#![no_std]` cost models and bounds:
    //! `trunc`/`floor`/`ceil`/`round` match `std`; `sqrt` is correctly rounded;
    //! `log2`/`ln`/`powf` are table-free ~16-bit approximations (`log2` exact at powers of two,
    //! under true value by <= 1.6e-5, over only by rounding).

    use core::f64::consts::LN_2;

    const WHOLE: f64 = 4_503_599_627_370_496.0; // 2^52

    #[inline(always)]
    const fn pow2(k: i32) -> f64 {
        f64::from_bits(((k + 1023) as u64) << 52)
    }

    #[inline]
    pub const fn trunc(x: f64) -> f64 {
        if x > -WHOLE && x < WHOLE {
            x as i64 as f64
        } else {
            x
        }
    }

    #[inline]
    pub const fn floor(x: f64) -> f64 {
        let t = trunc(x);
        if t > x {
            t - 1.0
        } else {
            t
        }
    }

    #[inline]
    pub const fn ceil(x: f64) -> f64 {
        let t = trunc(x);
        if t < x {
            t + 1.0
        } else {
            t
        }
    }

    #[inline]
    pub const fn round(x: f64) -> f64 {
        let t = trunc(x);
        let d = x - t;
        if d >= 0.5 {
            t + 1.0
        } else if d <= -0.5 {
            t - 1.0
        } else {
            t
        }
    }

    // log2(1 + f) = f + f(1 - f) g(f), Chebyshev quartic lowered to stay <= true log2 (err <= 1.6e-5).
    const LOG2_G: [f64; 5] = [
        0.4426161125721608,
        -0.2765695030488455,
        0.18410082887414905,
        -0.09720183373340174,
        0.02569126267845146,
    ];
    const NORMALS: u64 = 0x7FE << 52;

    #[inline(always)]
    const fn log2_normal(bits: u64) -> f64 {
        let e = (bits >> 52) as i32 - 1023;
        let f = f64::from_bits(bits & ((1 << 52) - 1) | 1023 << 52) - 1.0;
        let f2 = f * f;
        let g = (LOG2_G[0] + LOG2_G[1] * f) + f2 * ((LOG2_G[2] + LOG2_G[3] * f) + LOG2_G[4] * f2);
        e as f64 + (f + f * (1.0 - f) * g)
    }

    #[cold]
    const fn log2_rare(x: f64) -> f64 {
        if x > 0.0 && x < f64::INFINITY {
            log2_normal((x * pow2(54)).to_bits()) - 54.0
        } else if x == 0.0 {
            f64::NEG_INFINITY
        } else if x == f64::INFINITY {
            x
        } else {
            f64::NAN
        }
    }

    #[inline]
    pub const fn log2(x: f64) -> f64 {
        let bits = x.to_bits();
        if bits.wrapping_sub(1 << 52) >= NORMALS {
            return log2_rare(x);
        }
        log2_normal(bits)
    }

    #[inline]
    pub const fn ln(x: f64) -> f64 {
        log2(x) * LN_2
    }

    // 2^f = 1 + f - f(1 - f) h(f) on [0, 1] (err <= 9.4e-6).
    const EXP2_H: [f64; 3] = [
        0.3069087869981521,
        0.06562509518928807,
        0.013697663659296882,
    ];

    pub(crate) const fn exp2(t: f64) -> f64 {
        if t.is_nan() {
            return t;
        }
        if t >= 1024.0 {
            return f64::INFINITY;
        }
        if t < -1075.0 {
            return 0.0;
        }
        let n = floor(t);
        let f = t - n;
        let p = 1.0 + f - f * (1.0 - f) * (EXP2_H[0] + f * (EXP2_H[1] + f * EXP2_H[2]));
        let n = n as i32;
        p * pow2(n / 2) * pow2(n - n / 2)
    }

    /// Approximate `x^y` for non-negative `x`: returns `1.0` when `y == 0.0 || x == 1.0`,
    /// propagates `NaN` for all other inputs, and returns `NaN` for `x < 0.0` with non-zero `y`.
    pub fn powf(x: f64, y: f64) -> f64 {
        if y == 0.0 || x == 1.0 {
            return 1.0;
        }
        if y.is_nan() {
            return y;
        }
        if x == 0.0 {
            return if y > 0.0 { 0.0 } else { f64::INFINITY };
        }
        if x.is_nan() || x < 0.0 {
            return f64::NAN;
        }
        exp2(y * log2(x))
    }

    #[cfg(any(
        test,
        not(all(
            not(miri),
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                target_arch = "x86_64"
            )
        ))
    ))]
    #[cfg_attr(test, allow(dead_code))]
    #[inline]
    pub(crate) fn sqrt_portable(x: f64) -> f64 {
        if !(x > 0.0) {
            return if x == 0.0 { x } else { f64::NAN };
        }
        if x == f64::INFINITY {
            return x;
        }
        let mut bits = x.to_bits();
        let mut e = -1075; // -1023 - 52
        if bits >> 52 == 0 {
            bits = (x * pow2(54)).to_bits();
            e -= 54;
        }
        e += (bits >> 52) as i32;
        let mut m = (1u64 << 52) | (bits & ((1 << 52) - 1));
        if e & 1 != 0 {
            m <<= 1;
            e -= 1;
        }
        let n = (m as u128) << 54;
        let r = n.isqrt() as u64;
        let inexact = (r as u128 * r as u128 != n) as u64;
        let (half, top) = (r & 1, r >> 1);
        let q = top + (half & (inexact | top & 1));
        q as f64 * pow2(e / 2 - 26)
    }

    /// Correctly rounded `sqrt(x)` via hardware `fsqrt`/`sqrtsd` on AArch64/x86-64
    /// and `u128::isqrt` + round-to-nearest-even elsewhere.
    #[inline]
    pub fn sqrt(x: f64) -> f64 {
        #[cfg(all(not(miri), target_arch = "aarch64", target_feature = "neon"))]
        {
            let out: f64;
            // SAFETY: scalar IEEE-754 `fsqrt` is available with AArch64 FP/NEON and has no memory or stack effects.
            unsafe {
                core::arch::asm!(
                    "fsqrt {out:d}, {x:d}",
                    x = in(vreg) x,
                    out = lateout(vreg) out,
                    options(pure, nomem, nostack),
                );
            }
            out
        }
        #[cfg(all(not(miri), target_arch = "x86_64"))]
        {
            let mut out = x;
            // SAFETY: SSE2 `sqrtsd` is mandatory on x86-64 (enforced by crate's +sse2 check) and
            // has no memory or stack effects; in-place avoids partial-XMM false dependencies.
            unsafe {
                core::arch::asm!(
                    "sqrtsd {x}, {x}",
                    x = inout(xmm_reg) out,
                    options(pure, nomem, nostack),
                );
            }
            out
        }
        #[cfg(not(all(
            not(miri),
            any(
                all(target_arch = "aarch64", target_feature = "neon"),
                target_arch = "x86_64"
            )
        )))]
        {
            sqrt_portable(x)
        }
    }
}
