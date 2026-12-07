#![allow(dead_code)]
use crate::tuning::k;
#[cfg(target_arch = "x86_64")]
use crate::utils::Adx;
use crate::utils::{rows_dispatch, Base, Rows};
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
pub(crate) unsafe fn add_asm(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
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
pub(crate) unsafe fn sub_asm(dst: *mut u64, lhs: *const u64, rhs: *const u64, len: usize) -> bool {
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

// The row kernels behind Rows (mod.rs), shared by mul_buf, sqr_buf and the high products
// (mul.rs), Knuth's division (div.rs), add_mul and sub_mul below, and the tuner.

// Rows (mod.rs) for mul_buf and its kin; callers check out.len() >= l.len() once per
// product. mulx/adcx/adox rows, run inside rows_dispatch!'s bmi2/adx copies. Two carry
// chains run side by side, adcx (CF) between products and adox (OF) into out, so the
// loops count with lea and jrcxz, which leave both flags alone.
#[cfg(target_arch = "x86_64")]
impl Rows for Adx {
    #[inline(always)]
    unsafe fn add(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        adx_add_row(s, l.as_ptr(), out.as_mut_ptr(), l.len(), 0)
    }

    #[inline(always)]
    unsafe fn set(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        adx_set_row(s, l.as_ptr(), out.as_mut_ptr(), l.len(), 0)
    }

    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        adx_sub_row(s, l.as_ptr(), out.as_mut_ptr(), l.len())
    }

    #[inline(always)]
    unsafe fn diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        debug_assert!(!x.is_empty() && out.len() == 2 * x.len() - 1 && bit <= 1);
        adx_sqr_diag(x.as_ptr(), out.as_mut_ptr(), x.len(), bit)
    }
}

// out[..len] += s * l[..len] + c, returning the top limb.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn adx_add_row(s: u64, l: *const u64, out: *mut u64, len: usize, c: u64) -> u64 {
    let top: u64;
    asm!(
        "test {h0}, 0",                         // CF = OF = 0
        // Four limbs per pass; the high limb alternates between h0 and h1.
        "2:",
        "jrcxz 3f",
        "mulx {h1}, {lo}, [{l}]",
        "adcx {lo}, {h0}",
        "adox {lo}, [{o}]",
        "mov [{o}], {lo}",
        "mulx {h0}, {lo}, [{l} + 8]",
        "adcx {lo}, {h1}",
        "adox {lo}, [{o} + 8]",
        "mov [{o} + 8], {lo}",
        "mulx {h1}, {lo}, [{l} + 16]",
        "adcx {lo}, {h0}",
        "adox {lo}, [{o} + 16]",
        "mov [{o} + 16], {lo}",
        "mulx {h0}, {lo}, [{l} + 24]",
        "adcx {lo}, {h1}",
        "adox {lo}, [{o} + 24]",
        "mov [{o} + 24], {lo}",
        "lea {l}, [{l} + 32]",
        "lea {o}, [{o} + 32]",
        "lea rcx, [rcx - 1]",
        "jmp 2b",
        "3:",
        // The last len % 4 limbs, leaving by jrcxz as rcx runs out.
        "mov rcx, {rem}",
        "jrcxz 5f",
        "mulx {h1}, {lo}, [{l}]",
        "adcx {lo}, {h0}",
        "adox {lo}, [{o}]",
        "mov [{o}], {lo}",
        "lea rcx, [rcx - 1]",
        "jrcxz 4f",
        "mulx {h0}, {lo}, [{l} + 8]",
        "adcx {lo}, {h1}",
        "adox {lo}, [{o} + 8]",
        "mov [{o} + 8], {lo}",
        "lea rcx, [rcx - 1]",
        "jrcxz 5f",
        "mulx {h1}, {lo}, [{l} + 16]",
        "adcx {lo}, {h0}",
        "adox {lo}, [{o} + 16]",
        "mov [{o} + 16], {lo}",
        "lea rcx, [rcx - 1]",
        "4:",
        "mov {h0}, {h1}",
        "5:",
        // Fold both carries into the top limb, which can't overflow
        // (out + c + s l < 2^(64(len + 1))). rcx is zero here.
        "adcx {h0}, rcx",
        "adox {h0}, rcx",
        inout("rdx") s => _,
        inout("rcx") len / 4 => _,
        rem = in(reg) len % 4,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        h0 = inout(reg) c => top,
        h1 = out(reg) _,
        lo = out(reg) _,
        options(nostack),
    );
    top
}

// out[..2n - 1] = 2 out + bit + Σ x[k]² B^(2k) for x of n >= 1 limbs (bit 0 or 1), returning
// the limb that belongs at out[2n - 1]. adox (OF) doubles out, each limb plus itself and the
// top bit of the one below, and adcx (CF), starting at bit, adds the squares limb by limb.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn adx_sqr_diag(x: *const u64, out: *mut u64, n: usize, bit: u64) -> u64 {
    let top: u64;
    asm!(
        "neg {b}",                              // CF = bit, OF = 0
        // Four limbs of x below its top one per pass; the test at the bottom, as jrcxz reaches
        // only 127 bytes.
        "jmp 6f",
        "2:",
        "mov rdx, [{x}]",
        "mulx {h}, {l}, rdx",
        "mov {o0}, [{o}]",
        "mov {o1}, [{o} + 8]",
        "adox {o0}, {o0}",
        "adcx {o0}, {l}",
        "adox {o1}, {o1}",
        "adcx {o1}, {h}",
        "mov [{o}], {o0}",
        "mov [{o} + 8], {o1}",
        "mov rdx, [{x} + 8]",
        "mulx {h}, {l}, rdx",
        "mov {o0}, [{o} + 16]",
        "mov {o1}, [{o} + 24]",
        "adox {o0}, {o0}",
        "adcx {o0}, {l}",
        "adox {o1}, {o1}",
        "adcx {o1}, {h}",
        "mov [{o} + 16], {o0}",
        "mov [{o} + 24], {o1}",
        "mov rdx, [{x} + 16]",
        "mulx {h}, {l}, rdx",
        "mov {o0}, [{o} + 32]",
        "mov {o1}, [{o} + 40]",
        "adox {o0}, {o0}",
        "adcx {o0}, {l}",
        "adox {o1}, {o1}",
        "adcx {o1}, {h}",
        "mov [{o} + 32], {o0}",
        "mov [{o} + 40], {o1}",
        "mov rdx, [{x} + 24]",
        "mulx {h}, {l}, rdx",
        "mov {o0}, [{o} + 48]",
        "mov {o1}, [{o} + 56]",
        "adox {o0}, {o0}",
        "adcx {o0}, {l}",
        "adox {o1}, {o1}",
        "adcx {o1}, {h}",
        "mov [{o} + 48], {o0}",
        "mov [{o} + 56], {o1}",
        "lea {x}, [{x} + 32]",
        "lea {o}, [{o} + 64]",
        "lea rcx, [rcx - 1]",
        "6:",
        "jrcxz 3f",
        "jmp 2b",
        "3:",
        // The other (n - 1) % 4, one a pass, leaving by jrcxz as rcx runs out.
        "mov rcx, {rem}",
        "4:",
        "jrcxz 5f",
        "mov rdx, [{x}]",
        "mulx {h}, {l}, rdx",
        "mov {o0}, [{o}]",
        "mov {o1}, [{o} + 8]",
        "adox {o0}, {o0}",
        "adcx {o0}, {l}",
        "adox {o1}, {o1}",
        "adcx {o1}, {h}",
        "mov [{o}], {o0}",
        "mov [{o} + 8], {o1}",
        "lea {x}, [{x} + 8]",
        "lea {o}, [{o} + 16]",
        "lea rcx, [rcx - 1]",
        "jmp 4b",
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
        inout("rcx") (n - 1) / 4 => _,
        rem = in(reg) (n - 1) % 4,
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

// out[..len] -= s * l[..len], returning the borrow limb owed by out[len]. adcx (CF) still
// carries between products, but OF can only add, so each product limb p is complemented
// and added with OF starting at 1: out + !p + 1 = out - p + B^len over the row, and the
// borrow is p's top limb plus one, less the OF that comes out.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn adx_sub_row(s: u64, l: *const u64, out: *mut u64, len: usize) -> u64 {
    let borrow: u64;
    asm!(
        "xor {h0:e}, {h0:e}",
        "mov {lo:e}, 0x7fffffff",
        "add {lo:e}, 1",                        // CF = 0, OF = 1
        "2:",
        "jrcxz 3f",
        "mulx {h1}, {lo}, [{l}]",
        "adcx {lo}, {h0}",
        "not {lo}",
        "adox {lo}, [{o}]",
        "mov [{o}], {lo}",
        "mulx {h0}, {lo}, [{l} + 8]",
        "adcx {lo}, {h1}",
        "not {lo}",
        "adox {lo}, [{o} + 8]",
        "mov [{o} + 8], {lo}",
        "mulx {h1}, {lo}, [{l} + 16]",
        "adcx {lo}, {h0}",
        "not {lo}",
        "adox {lo}, [{o} + 16]",
        "mov [{o} + 16], {lo}",
        "mulx {h0}, {lo}, [{l} + 24]",
        "adcx {lo}, {h1}",
        "not {lo}",
        "adox {lo}, [{o} + 24]",
        "mov [{o} + 24], {lo}",
        "lea {l}, [{l} + 32]",
        "lea {o}, [{o} + 32]",
        "lea rcx, [rcx - 1]",
        "jmp 2b",
        "3:",
        // The last len % 4 limbs, as in adx_add_row.
        "mov rcx, {rem}",
        "jrcxz 5f",
        "mulx {h1}, {lo}, [{l}]",
        "adcx {lo}, {h0}",
        "not {lo}",
        "adox {lo}, [{o}]",
        "mov [{o}], {lo}",
        "lea rcx, [rcx - 1]",
        "jrcxz 4f",
        "mulx {h0}, {lo}, [{l} + 8]",
        "adcx {lo}, {h1}",
        "not {lo}",
        "adox {lo}, [{o} + 8]",
        "mov [{o} + 8], {lo}",
        "lea rcx, [rcx - 1]",
        "jrcxz 5f",
        "mulx {h1}, {lo}, [{l} + 16]",
        "adcx {lo}, {h0}",
        "not {lo}",
        "adox {lo}, [{o} + 16]",
        "mov [{o} + 16], {lo}",
        "lea rcx, [rcx - 1]",
        "4:",
        "mov {h0}, {h1}",
        "5:",
        // p's top limb (rcx is zero here), then the borrow.
        "adcx {h0}, rcx",
        "lea {lo}, [{h0} + 1]",
        "cmovo {lo}, {h0}",
        inout("rdx") s => _,
        inout("rcx") len / 4 => _,
        rem = in(reg) len % 4,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        h0 = out(reg) _,
        h1 = out(reg) _,
        lo = out(reg) borrow,
        options(nostack),
    );
    borrow
}

// out[..len] = s * l[..len] + c, returning the top limb. out may be l itself:
// each limb is read before it is stored.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) unsafe fn adx_set_row(s: u64, l: *const u64, out: *mut u64, len: usize, c: u64) -> u64 {
    let top: u64;
    asm!(
        "test {h0}, 0",                         // CF = 0
        // Four limbs per pass, as in add.
        "2:",
        "jrcxz 3f",
        "mulx {h1}, {lo}, [{l}]",
        "adcx {lo}, {h0}",
        "mov [{o}], {lo}",
        "mulx {h0}, {lo}, [{l} + 8]",
        "adcx {lo}, {h1}",
        "mov [{o} + 8], {lo}",
        "mulx {h1}, {lo}, [{l} + 16]",
        "adcx {lo}, {h0}",
        "mov [{o} + 16], {lo}",
        "mulx {h0}, {lo}, [{l} + 24]",
        "adcx {lo}, {h1}",
        "mov [{o} + 24], {lo}",
        "lea {l}, [{l} + 32]",
        "lea {o}, [{o} + 32]",
        "lea rcx, [rcx - 1]",
        "jmp 2b",
        "3:",
        // The last len % 4 limbs, leaving by jrcxz as rcx runs out.
        "mov rcx, {rem}",
        "jrcxz 5f",
        "mulx {h1}, {lo}, [{l}]",
        "adcx {lo}, {h0}",
        "mov [{o}], {lo}",
        "lea rcx, [rcx - 1]",
        "jrcxz 4f",
        "mulx {h0}, {lo}, [{l} + 8]",
        "adcx {lo}, {h1}",
        "mov [{o} + 8], {lo}",
        "lea rcx, [rcx - 1]",
        "jrcxz 5f",
        "mulx {h1}, {lo}, [{l} + 16]",
        "adcx {lo}, {h0}",
        "mov [{o} + 16], {lo}",
        "lea rcx, [rcx - 1]",
        "4:",
        "mov {h0}, {h1}",
        "5:",
        // Fold the carry into the top limb, which can't overflow. rcx is zero here.
        "adcx {h0}, rcx",
        inout("rdx") s => _,
        inout("rcx") len / 4 => _,
        rem = in(reg) len % 4,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        h0 = inout(reg) c => top,
        h1 = out(reg) _,
        lo = out(reg) _,
        options(nostack),
    );
    top
}

// Base: the rows every CPU of the architecture runs, AArch64 asm and plain Rust elsewhere.

// AArch64 has one carry flag, so each pass of four limbs adds the low limbs, then
// the high limbs one up with the carry in.
#[cfg(target_arch = "aarch64")]
impl Rows for Base {
    #[inline(always)]
    unsafe fn add(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
            "mov {c}, xzr",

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
            "adds {w0}, {w0}, {a0}",
            "adcs {w1}, {w1}, {a1}",
            "adcs {w2}, {w2}, {a2}",
            "adcs {w3}, {w3}, {a3}",
            "cset {t}, cs",
            "adds {w0}, {w0}, {c}",
            "adcs {w1}, {w1}, {h0}",
            "adcs {w2}, {w2}, {h1}",
            "adcs {w3}, {w3}, {h2}",
            // No carry out: out + c + s * l[0..4] < 2^320.
            "adc {c}, {h3}, {t}",
            "stp {w0}, {w1}, [{o}]",
            "stp {w2}, {w3}, [{o}, #16]",
            "add {l}, {l}, #32",
            "add {o}, {o}, #32",
            "sub {n}, {n}, #1",
            "cbnz {n}, 2b",
            "3:",

            "cbz {rem}, 5f",
            "4:",
            "ldr {a0}, [{l}], #8",
            "ldr {w0}, [{o}]",
            "umulh {h0}, {a0}, {s}",
            "mul {a0}, {a0}, {s}",
            "adds {w0}, {w0}, {a0}",
            "adc {h0}, {h0}, xzr",                  // h0 <= 2^64 - 2, so no carry out
            "adds {w0}, {w0}, {c}",
            "adc {c}, {h0}, xzr",
            "str {w0}, [{o}], #8",
            "sub {rem}, {rem}, #1",
            "cbnz {rem}, 4b",
            "5:",
            s = in(reg) s,
            l = inout(reg) l => _,
            o = inout(reg) out => _,
            n = inout(reg) len / 4 => _,
            rem = inout(reg) len % 4 => _,
            c = out(reg) top,
            t = out(reg) _,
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
        );
        top
    }

    #[inline(always)]
    unsafe fn set(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
            "mov {c}, xzr",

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
            "adds {a0}, {a0}, {c}",
            "adcs {a1}, {a1}, {h0}",
            "adcs {a2}, {a2}, {h1}",
            "adcs {a3}, {a3}, {h2}",
            // No carry out: c + s * l[0..4] < 2^320.
            "adc {c}, {h3}, xzr",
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
            "adds {a0}, {a0}, {c}",
            "adc {c}, {h0}, xzr",                   // h0 <= 2^64 - 2, so no carry out
            "str {a0}, [{o}], #8",
            "sub {rem}, {rem}, #1",
            "cbnz {rem}, 4b",
            "5:",
            s = in(reg) s,
            l = inout(reg) l => _,
            o = inout(reg) out => _,
            n = inout(reg) len / 4 => _,
            rem = inout(reg) len % 4 => _,
            c = out(reg) top,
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

    // One limb a pass, as utils' sub_mul loop was: the product's carry limb and the
    // subtraction's borrow share the one flag, so each limb adds the carry in, then
    // subtracts and counts its borrow into the next carry.
    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        if l.is_empty() {
            return 0;
        }
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let borrow: u64;
        asm!(
            "mov {mc}, xzr",
            "2:",
            "ldr {w}, [{dst}]",
            "ldr {sv}, [{src}], #8",
            "mul   {lo}, {sv}, {d}",
            "umulh {hi}, {sv}, {d}",
            "adds {lo}, {lo}, {mc}",
            "adc  {mc}, {hi}, xzr",
            "subs {w}, {w}, {lo}",
            "cinc {mc}, {mc}, cc",
            "str {w}, [{dst}], #8",
            "sub {len}, {len}, #1",
            "cbnz {len}, 2b",
            dst = inout(reg) out => _,
            src = inout(reg) l => _,
            d = in(reg) s,
            len = inout(reg) len => _,
            mc = out(reg) borrow,
            w = out(reg) _,
            sv = out(reg) _,
            lo = out(reg) _,
            hi = out(reg) _,
            options(nostack),
        );
        borrow
    }

    // One carry chain, the squares': each limb is doubled by shifts (extr and orr take the
    // bit below), which leave C alone, as do the loop's sub and cbnz.
    #[inline(always)]
    unsafe fn diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        debug_assert!(!x.is_empty() && out.len() == 2 * x.len() - 1 && bit <= 1);
        let (n, x, out) = (x.len(), x.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
            "cmn xzr, xzr",                     // C = 0
            // Four limbs of x below its top one per pass.
            "cbz {n}, 3f",
            "2:",
            "ldp {a0}, {a1}, [{x}]",
            "ldp {a2}, {a3}, [{x}, #16]",
            "ldp {p}, {q}, [{o}]",
            "mul {l}, {a0}, {a0}",
            "umulh {h}, {a0}, {a0}",
            "extr {t}, {q}, {p}, #63",
            "orr {p}, {c}, {p}, lsl #1",
            "lsr {c}, {q}, #63",
            "adcs {p}, {p}, {l}",
            "adcs {t}, {t}, {h}",
            "stp {p}, {t}, [{o}]",
            "ldp {p}, {q}, [{o}, #16]",
            "mul {l}, {a1}, {a1}",
            "umulh {h}, {a1}, {a1}",
            "extr {t}, {q}, {p}, #63",
            "orr {p}, {c}, {p}, lsl #1",
            "lsr {c}, {q}, #63",
            "adcs {p}, {p}, {l}",
            "adcs {t}, {t}, {h}",
            "stp {p}, {t}, [{o}, #16]",
            "ldp {p}, {q}, [{o}, #32]",
            "mul {l}, {a2}, {a2}",
            "umulh {h}, {a2}, {a2}",
            "extr {t}, {q}, {p}, #63",
            "orr {p}, {c}, {p}, lsl #1",
            "lsr {c}, {q}, #63",
            "adcs {p}, {p}, {l}",
            "adcs {t}, {t}, {h}",
            "stp {p}, {t}, [{o}, #32]",
            "ldp {p}, {q}, [{o}, #48]",
            "mul {l}, {a3}, {a3}",
            "umulh {h}, {a3}, {a3}",
            "extr {t}, {q}, {p}, #63",
            "orr {p}, {c}, {p}, lsl #1",
            "lsr {c}, {q}, #63",
            "adcs {p}, {p}, {l}",
            "adcs {t}, {t}, {h}",
            "stp {p}, {t}, [{o}, #48]",
            "add {x}, {x}, #32",
            "add {o}, {o}, #64",
            "sub {n}, {n}, #1",
            "cbnz {n}, 2b",
            "3:",
            // The other (n - 1) % 4, one a pass.
            "cbz {rem}, 5f",
            "4:",
            "ldr {a0}, [{x}], #8",
            "ldp {p}, {q}, [{o}]",
            "mul {l}, {a0}, {a0}",
            "umulh {h}, {a0}, {a0}",
            "extr {t}, {q}, {p}, #63",
            "orr {p}, {c}, {p}, lsl #1",
            "lsr {c}, {q}, #63",
            "adcs {p}, {p}, {l}",
            "adcs {t}, {t}, {h}",
            "stp {p}, {t}, [{o}], #16",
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

// x86 without ADX: add and sub thread one carry limb through rdx a limb at a time (mul
// clobbers the flags); set stays plain Rust. Against plain Rust rows, sub's loop is 4-14%
// faster at every length and add's ahead to 16 limbs, even to 64 and 6% behind from 128.
#[cfg(target_arch = "x86_64")]
impl Rows for Base {
    #[inline(always)]
    unsafe fn add(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        if l.is_empty() {
            return 0;
        }
        let carry: u64;
        asm!(
            "mov {mc}, 0",
            "2:",
            "mov rax, [{src}]",
            "mul {d}",
            "add rax, {mc}",
            "adc rdx, 0",
            "add QWORD PTR [{dst}], rax",
            "adc rdx, 0",
            "mov {mc}, rdx",
            "lea {dst}, [{dst} + 8]",
            "lea {src}, [{src} + 8]",
            "dec {len}",
            "jnz 2b",
            dst = inout(reg) out.as_mut_ptr() => _,
            src = inout(reg) l.as_ptr() => _,
            len = inout(reg) l.len() => _,
            d = in(reg) s,
            mc = out(reg) carry,
            out("rax") _,
            out("rdx") _,
            options(nostack),
        );
        carry
    }

    unsafe fn set(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        plain_set_row(s, l, out)
    }

    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        if l.is_empty() {
            return 0;
        }
        let borrow: u64;
        asm!(
            "mov {mc}, 0",
            "2:",
            "mov rax, [{src}]",
            "mul {d}",
            "add rax, {mc}",
            "adc rdx, 0",
            "sub QWORD PTR [{dst}], rax",
            "adc rdx, 0",
            "mov {mc}, rdx",
            "lea {dst}, [{dst} + 8]",
            "lea {src}, [{src} + 8]",
            "dec {len}",
            "jnz 2b",
            dst = inout(reg) out.as_mut_ptr() => _,
            src = inout(reg) l.as_ptr() => _,
            len = inout(reg) l.len() => _,
            d = in(reg) s,
            mc = out(reg) borrow,
            out("rax") _,
            out("rdx") _,
            options(nostack),
        );
        borrow
    }
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
impl Rows for Base {
    unsafe fn add(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        let mut carry = 0;
        for (o, &x) in out.iter_mut().zip(l) {
            let t = *o as u128 + s as u128 * x as u128 + carry as u128;
            *o = t as u64;
            carry = (t >> 64) as u64;
        }
        carry
    }

    unsafe fn set(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        plain_set_row(s, l, out)
    }

    // The borrow limb stays below B: s x + borrow < B^2 - B, so its high limb plus one fits.
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        let mut borrow = 0;
        for (o, &x) in out.iter_mut().zip(l) {
            let t = s as u128 * x as u128 + borrow as u128;
            let (r, b) = o.overflowing_sub(t as u64);
            *o = r;
            borrow = (t >> 64) as u64 + b as u64;
        }
        borrow
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn plain_set_row(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
    let mut carry = 0;
    for (o, &x) in out.iter_mut().zip(l) {
        let t = s as u128 * x as u128 + carry as u128;
        *o = t as u64;
        carry = (t >> 64) as u64;
    }
    carry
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
        // At most one of these carries: doubled + v² + 1 < 2^129.
        let (sum, c1) = doubled.overflowing_add(v as u128 * v as u128);
        let (sum, c2) = sum.overflowing_add(carry as u128);
        o[0] = sum as u64;
        o[1] = (sum >> 64) as u64;
        carry = (c1 | c2) as u64;
    }
    let sq = last as u128 * last as u128;
    let o = out.last_mut().unwrap();
    let top_bit = *o >> 63;
    let lo = ((*o << 1) | bit) as u128 + sq as u64 as u128 + carry as u128;
    *o = lo as u64;
    top_bit + (sq >> 64) as u64 + (lo >> 64) as u64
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
