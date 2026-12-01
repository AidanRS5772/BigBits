#![allow(dead_code)]
use crate::tuning::k;
use crate::utils::verify::Residues;
use crate::utils::{utils::*, *};
use core::task;
use rustfft::num_traits::{One, Zero};
use rustfft::{num_complex::Complex, Fft, FftDirection, FftPlanner};
use std::arch::asm;
use std::cell::RefCell;
use std::collections::HashMap;
use std::f64::consts::PI;
use std::ffi::c_short;
use std::marker::PhantomData;
use std::ops::*;
use std::sync::{Arc, LazyLock};
use std::thread::LocalKey;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

// SCHOOL BOOK MULTIPLICATION
// Worst complexity lowest overhead optimized for small inputs. Base tier algorithm.
// General: O(ls)
// Primitive Optimizations: O(l)

// buf = buf * s + c in place, returning the top limb. The whole loop is one asm
// block, so the running carry stays in a register instead of passing through Rust
// between limbs.

// mul clobbers the flags, so each pass multiplies two limbs into registers and
// then closes the pair with one add/adc/adc chain. The pair's top limb can't
// overflow (c + s * buf[i..i + 2] < 2^192), and the block needs only caller-saved
// registers, so short calls pay no spills.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_add_prim_base(buf: &mut [u64], s: u64, c: u64) -> u64 {
    let (len, p) = (buf.len(), buf.as_mut_ptr());
    let top: u64;
    asm!(
        // An odd limb first, then pairs.
        "shr {n}, 1",
        "jnc 2f",
        "mov rax, [{p}]",
        "mul {s}",
        "add rax, {c}",
        "adc rdx, 0",
        "mov [{p}], rax",
        "mov {c}, rdx",
        "add {p}, 8",
        "2:",
        "test {n}, {n}",
        "jz 4f",
        "3:",
        "mov rax, [{p}]",
        "mul {s}",
        "mov {l0}, rax",
        "mov {h0}, rdx",
        "mov rax, [{p} + 8]",
        "mul {s}",
        "add {l0}, {c}",
        "adc rax, {h0}",
        "adc rdx, 0",
        "mov [{p}], {l0}",
        "mov [{p} + 8], rax",
        "mov {c}, rdx",
        "add {p}, 16",
        "dec {n}",
        "jnz 3b",
        "4:",
        s = in(reg) s,
        p = inout(reg) p => _,
        n = inout(reg) len => _,
        c = inout(reg) c => top,
        l0 = out(reg) _,
        h0 = out(reg) _,
        out("rax") _,
        out("rdx") _,
        options(nostack),
    );
    top
}

// mulx leaves the flags alone, so one adcx chain (CF) runs through the whole row:
// Adx's set row, with buf as both the row and its output.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,adx")]
unsafe fn mul_add_prim_adx(buf: &mut [u64], s: u64, c: u64) -> u64 {
    adx_set_row(s, buf.as_ptr(), buf.as_mut_ptr(), buf.len(), c)
}

// One carry flag, as in Base::set: each pass of four limbs multiplies them all,
// then adds the low limbs and the high limbs one up in a single adds/adcs chain.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mul_add_prim_base(buf: &mut [u64], s: u64, c: u64) -> u64 {
    let (len, p) = (buf.len(), buf.as_mut_ptr());
    let top: u64;
    asm!(
        "cbz {n}, 3f",
        "2:",
        "ldp {a0}, {a1}, [{p}]",
        "ldp {a2}, {a3}, [{p}, #16]",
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
        // No carry out: c + s * buf[i..i + 4] < 2^320.
        "adc {c}, {h3}, xzr",
        "stp {a0}, {a1}, [{p}], #16",
        "stp {a2}, {a3}, [{p}], #16",
        "sub {n}, {n}, #1",
        "cbnz {n}, 2b",
        "3:",

        "cbz {rem}, 5f",
        "4:",
        "ldr {a0}, [{p}]",
        "umulh {h0}, {a0}, {s}",
        "mul {a0}, {a0}, {s}",
        "adds {a0}, {a0}, {c}",
        "adc {c}, {h0}, xzr",                   // h0 <= 2^64 - 2, so no carry out
        "str {a0}, [{p}], #8",
        "sub {rem}, {rem}, #1",
        "cbnz {rem}, 4b",
        "5:",
        s = in(reg) s,
        p = inout(reg) p => _,
        n = inout(reg) len / 4 => _,
        rem = inout(reg) len % 4 => _,
        c = inout(reg) c => top,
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

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
unsafe fn mul_add_prim_base(buf: &mut [u64], s: u64, mut c: u64) -> u64 {
    for e in buf {
        let t = *e as u128 * s as u128 + c as u128;
        *e = t as u64;
        c = (t >> 64) as u64;
    }
    c
}

pub fn mul_prim(buf: &mut [u64], prim: u64) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    if prim == 0 {
        buf.fill(0);
        return 0;
    }
    mul_add_prim(buf, prim, 0)
}

// buf = buf * prim + add, returning the carry limb out of the top of buf.
#[inline]
pub fn mul_add_prim(buf: &mut [u64], prim: u64, add: u64) -> u64 {
    #[cfg(target_arch = "x86_64")]
    if buf.len() >= k::base::prim_adx() && adx_available() {
        return unsafe { mul_add_prim_adx(buf, prim, add) };
    }
    unsafe { mul_add_prim_base(buf, prim, add) }
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_asm_x86(a_val: u64, b_val: u64, acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    asm!(
        "mul {b_val}",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        b_val = in(reg) b_val,
        inout("rax") a_val => _,
        out("rdx") _,
        acc0 = inout(reg) *acc0,
        acc1 = inout(reg) *acc1,
        acc2 = inout(reg) *acc2,
        options(nostack, nomem),
    );
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mul_asm_aarch(a_val: u64, b_val: u64, acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    asm!(
        "mul {lo}, {a_val}, {b_val}",
        "umulh {hi}, {a_val}, {b_val}",
        "adds {acc0}, {acc0}, {lo}",
        "adcs {acc1}, {acc1}, {hi}",
        "adc {acc2}, {acc2}, xzr",
        a_val = in(reg) a_val,
        b_val = in(reg) b_val,
        lo = out(reg) _,
        hi = out(reg) _,
        acc0 = inout(reg) *acc0,
        acc1 = inout(reg) *acc1,
        acc2 = inout(reg) *acc2,
        options(nostack, nomem),
    );
}

#[inline(always)]
unsafe fn mul_asm(a_val: u64, b_val: u64, acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    #[cfg(target_arch = "aarch64")]
    mul_asm_aarch(a_val, b_val, acc0, acc1, acc2);

    #[cfg(target_arch = "x86_64")]
    mul_asm_x86(a_val, b_val, acc0, acc1, acc2);
}

pub fn mul_prim2(buf: &mut [u64], prim: u128) -> u128 {
    if buf.is_empty() {
        return 0;
    }
    if prim == 0 {
        buf.fill(0);
        return 0;
    }
    let (p0, p1) = (prim as u64, (prim >> 64) as u64);
    if p1 == 0 {
        return mul_add_prim(buf, p0, 0) as u128;
    }
    #[cfg(target_arch = "x86_64")]
    if adx_available() {
        return unsafe { mul_prim2_adx(buf, p0, p1) };
    }
    unsafe { mul_prim2_base(buf, p0, p1) }
}

// One pass, four limbs of b at a time. Each output limb sums four partial products,
// which takes three carry chains (b p0's, b p1's and their sum), and ADX has two
// flags. So each block runs b p1's row first on CF into registers (ra..rd, one
// limb up), then b p0's row on CF, adding the b p1 limbs on OF and storing. CF
// folds into the pending high limb after each row, which can't overflow (a mulx
// high limb is at most 2^64 - 2), while OF, the sum's carry, stays live to the
// end: mulx, adcx, mov, lea and jrcxz leave it alone. re carries b p1's limb that
// lands on the next block's first limb. A clc after each fold writes CF without
// reading it, so one row's CF chain doesn't wait on the other's (38% faster than
// the mul loop from 64 limbs, against 31% without). All 13 free registers are in
// use (one holds zero for the folds), so p0, p1 and len % 4 wait in xmm registers
// (movq costs port 0, but a stack copy costs store-forwarding at entry). It runs
// at every length: the mul loop is ahead below 8 limbs, by 6.5 ns at one limb and
// 2-3 ns from four, too little to dispatch on.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "bmi2,adx")]
unsafe fn mul_prim2_adx(buf: &mut [u64], p0: u64, p1: u64) -> u128 {
    let (len, p) = (buf.len(), buf.as_mut_ptr());
    let (hp0, hp1, re, of): (u64, u64, u64, u64);
    asm!(
        "xor {z:e}, {z:e}",
        "xor {hp0:e}, {hp0:e}",
        "xor {hp1:e}, {hp1:e}",
        "xor {re:e}, {re:e}",
        "test rcx, rcx",                        // CF = OF = 0
        "jz 3f",
        "2:",
        // b p1 at limbs 1..4 of the block, into ra..rd.
        "movq rdx, {p1}",
        "mulx {x}, {ra}, [{p}]",
        "adcx {ra}, {hp1}",
        "mulx {hp1}, {rb}, [{p} + 8]",
        "adcx {rb}, {x}",
        "mulx {x}, {rc}, [{p} + 16]",
        "adcx {rc}, {hp1}",
        "mulx {hp1}, {rd}, [{p} + 24]",
        "adcx {rd}, {x}",
        "adcx {hp1}, {z}",                      // CF = 0
        "clc",                                  // so b p0's row needn't wait for it
        // b p0 at limbs 0..3, plus b p1's re, ra, rb, rc on OF.
        "movq rdx, {p0}",
        "mulx {x}, {lo}, [{p}]",
        "adcx {lo}, {hp0}",
        "adox {lo}, {re}",
        "mov [{p}], {lo}",
        "mulx {hp0}, {lo}, [{p} + 8]",
        "adcx {lo}, {x}",
        "adox {lo}, {ra}",
        "mov [{p} + 8], {lo}",
        "mulx {x}, {lo}, [{p} + 16]",
        "adcx {lo}, {hp0}",
        "adox {lo}, {rb}",
        "mov [{p} + 16], {lo}",
        "mulx {hp0}, {lo}, [{p} + 24]",
        "adcx {lo}, {x}",
        "adox {lo}, {rc}",
        "mov [{p} + 24], {lo}",
        "adcx {hp0}, {z}",                      // CF = 0
        "clc",
        "mov {re}, {rd}",
        "lea {p}, [{p} + 32]",
        "lea rcx, [rcx - 1]",
        "jrcxz 3f",                             // jrcxz only reaches 128 bytes
        "jmp 2b",
        "3:",
        // The last len % 4 limbs one at a time, the same two rows.
        "movq rcx, {rm}",
        "4:",
        "jrcxz 5f",
        "movq rdx, {p1}",
        "mulx {x}, {ra}, [{p}]",
        "adcx {ra}, {hp1}",
        "mov {hp1}, {x}",
        "adcx {hp1}, {z}",
        "movq rdx, {p0}",
        "mulx {x}, {lo}, [{p}]",
        "adcx {lo}, {hp0}",
        "adox {lo}, {re}",
        "mov [{p}], {lo}",
        "mov {hp0}, {x}",
        "adcx {hp0}, {z}",
        "mov {re}, {ra}",
        "lea {p}, [{p} + 8]",
        "lea rcx, [rcx - 1]",
        "jmp 4b",
        "5:",
        "adox {z}, {z}",                        // z = OF
        inout("rcx") len / 4 => _,
        out("rdx") _,
        p0 = in(xmm_reg) p0,
        p1 = in(xmm_reg) p1,
        rm = in(xmm_reg) (len % 4) as u64,
        p = inout(reg) p => _,
        hp0 = out(reg) hp0,
        hp1 = out(reg) hp1,
        re = out(reg) re,
        z = out(reg) of,
        lo = out(reg) _,
        x = out(reg) _,
        ra = out(reg) _,
        rb = out(reg) _,
        rc = out(reg) _,
        rd = out(reg) _,
        options(nostack),
    );
    // b p0's high limb, b p1's last low limb and OF land on limb len, b p1's high
    // limb on len + 1. The product's top two limbs can't overflow u128.
    hp0 as u128 + re as u128 + of as u128 + ((hp1 as u128) << 64)
}

// buf = buf * (p1 B + p0) in place for nonempty buf, returning the top two limbs.
#[inline(always)]
unsafe fn mul_prim2_base(buf: &mut [u64], p0: u64, p1: u64) -> u128 {
    let len = buf.len();

    let mut acc0: u64 = 0;
    let mut acc1: u64 = 0;
    let mut acc2: u64 = 0;

    let mut prev = buf[0];
    unsafe {
        mul_asm(prev, p0, &mut acc0, &mut acc1, &mut acc2);
    }

    for i in 1..len {
        let cur = unsafe { *buf.get_unchecked(i) };
        unsafe {
            *buf.get_unchecked_mut(i - 1) = acc0;
        }
        acc0 = acc1;
        acc1 = acc2;
        acc2 = 0;
        unsafe {
            mul_asm(prev, p1, &mut acc0, &mut acc1, &mut acc2);
            mul_asm(cur, p0, &mut acc0, &mut acc1, &mut acc2);
        }
        prev = cur;
    }

    buf[len - 1] = acc0;
    acc0 = acc1;
    acc1 = acc2;
    acc2 = 0;

    unsafe {
        mul_asm(prev, p1, &mut acc0, &mut acc1, &mut acc2);
    }

    (acc1 as u128) << 64 | acc0 as u128
}

// acc2:acc1:acc0 += Σ a[k] * b[-k] over k < len: one product column, with b
// pointing at its last limb and read descending.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_col(
    a: *const u64,
    b: *const u64,
    len: usize,
    acc0: &mut u64,
    acc1: &mut u64,
    acc2: &mut u64,
) {
    asm!(
        "test {n4}, {n4}",
        "jz 3f",
        "2:",
        "mov rax, [{a}]",
        "mul qword ptr [{b}]",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        "mov rax, [{a} + 8]",
        "mul qword ptr [{b} - 8]",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        "mov rax, [{a} + 16]",
        "mul qword ptr [{b} - 16]",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        "mov rax, [{a} + 24]",
        "mul qword ptr [{b} - 24]",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        "add {a}, 32",
        "sub {b}, 32",
        "dec {n4}",
        "jnz 2b",
        "3:",

        "test {rem}, {rem}",
        "jz 5f",
        "mov rax, [{a}]",
        "mul qword ptr [{b}]",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        "cmp {rem}, 1",
        "je 5f",
        "mov rax, [{a} + 8]",
        "mul qword ptr [{b} - 8]",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        "cmp {rem}, 2",
        "je 5f",
        "mov rax, [{a} + 16]",
        "mul qword ptr [{b} - 16]",
        "add {acc0}, rax",
        "adc {acc1}, rdx",
        "adc {acc2}, 0",
        "5:",
        a = inout(reg) a => _,
        b = inout(reg) b => _,
        n4 = inout(reg) len / 4 => _,
        rem = in(reg) len % 4,
        acc0 = inout(reg) *acc0,
        acc1 = inout(reg) *acc1,
        acc2 = inout(reg) *acc2,
        out("rax") _,
        out("rdx") _,
        options(nostack, readonly),
    );
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mul_col(
    a: *const u64,
    b: *const u64,
    len: usize,
    acc0: &mut u64,
    acc1: &mut u64,
    acc2: &mut u64,
) {
    asm!(
        "cbz {n4}, 3f",
        "2:",
        "ldp {x0}, {x1}, [{a}]",
        "ldp {x2}, {x3}, [{a}, #16]",
        "ldp {y1}, {y0}, [{b}, #-8]",
        "ldp {y3}, {y2}, [{b}, #-24]",
        "umulh {h0}, {x0}, {y0}",
        "mul {x0}, {x0}, {y0}",
        "umulh {h1}, {x1}, {y1}",
        "mul {x1}, {x1}, {y1}",
        "umulh {h2}, {x2}, {y2}",
        "mul {x2}, {x2}, {y2}",
        "umulh {h3}, {x3}, {y3}",
        "mul {x3}, {x3}, {y3}",
        "adds {acc0}, {acc0}, {x0}",
        "adcs {acc1}, {acc1}, {h0}",
        "adc {acc2}, {acc2}, xzr",
        "adds {acc0}, {acc0}, {x1}",
        "adcs {acc1}, {acc1}, {h1}",
        "adc {acc2}, {acc2}, xzr",
        "adds {acc0}, {acc0}, {x2}",
        "adcs {acc1}, {acc1}, {h2}",
        "adc {acc2}, {acc2}, xzr",
        "adds {acc0}, {acc0}, {x3}",
        "adcs {acc1}, {acc1}, {h3}",
        "adc {acc2}, {acc2}, xzr",
        "add {a}, {a}, #32",
        "sub {b}, {b}, #32",
        "sub {n4}, {n4}, #1",
        "cbnz {n4}, 2b",
        "3:",

        "cbz {rem}, 5f",
        "4:",
        "ldr {x0}, [{a}], #8",
        "ldr {y0}, [{b}], #-8",
        "umulh {h0}, {x0}, {y0}",
        "mul {x0}, {x0}, {y0}",
        "adds {acc0}, {acc0}, {x0}",
        "adcs {acc1}, {acc1}, {h0}",
        "adc {acc2}, {acc2}, xzr",
        "sub {rem}, {rem}, #1",
        "cbnz {rem}, 4b",
        "5:",
        a = inout(reg) a => _,
        b = inout(reg) b => _,
        n4 = inout(reg) len / 4 => _,
        rem = inout(reg) len % 4 => _,
        acc0 = inout(reg) *acc0,
        acc1 = inout(reg) *acc1,
        acc2 = inout(reg) *acc2,
        x0 = out(reg) _,
        x1 = out(reg) _,
        x2 = out(reg) _,
        x3 = out(reg) _,
        y0 = out(reg) _,
        y1 = out(reg) _,
        y2 = out(reg) _,
        y3 = out(reg) _,
        h0 = out(reg) _,
        h1 = out(reg) _,
        h2 = out(reg) _,
        h3 = out(reg) _,
        options(nostack, readonly),
    );
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
unsafe fn mul_col(
    a: *const u64,
    b: *const u64,
    len: usize,
    acc0: &mut u64,
    acc1: &mut u64,
    acc2: &mut u64,
) {
    for k in 0..len {
        let lo = (*acc1 as u128) << 64 | *acc0 as u128;
        let (lo, carry) = lo.overflowing_add(*a.add(k) as u128 * *b.sub(k) as u128);
        *acc0 = lo as u64;
        *acc1 = (lo >> 64) as u64;
        *acc2 += carry as u64;
    }
}

#[inline(always)]
pub fn mul_elem(
    a: &[u64],
    b: &[u64],
    n: usize,
    acc0: &mut u64,
    acc1: &mut u64,
    acc2: &mut u64,
) -> u64 {
    // a[m] * b[n - m] for m in mi..=mf, both indices in bounds.
    let mi = n.saturating_sub(b.len() - 1);
    let mf = n.min(a.len() - 1);
    if mi <= mf {
        unsafe {
            mul_col(
                a.as_ptr().add(mi),
                b.as_ptr().add(n - mi),
                mf - mi + 1,
                acc0,
                acc1,
                acc2,
            );
        }
    }
    let out = *acc0;
    *acc0 = *acc1;
    *acc1 = *acc2;
    *acc2 = 0;
    return out;
}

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
unsafe fn adx_set_row(s: u64, l: *const u64, out: *mut u64, len: usize, c: u64) -> u64 {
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

#[inline(always)]
fn mul_buf_rows<K: Rows>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (a, b) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let len = a.len() + b.len() - 1;
    // The rows rely on this, so it is checked in release builds too.
    assert!(
        out.len() >= len,
        "out is not large enough for multiplication"
    );

    // Row i spans out[i..i + a.len()]; it starts once row i - 1 stores its top limb.
    let (&first, rows) = b.split_first().unwrap();
    let mut top = unsafe { K::set(first, a, out) };
    for (i, &s) in rows.iter().enumerate() {
        out[i + a.len()] = top;
        top = unsafe { K::add(s, a, &mut out[i + 1..]) };
    }
    if out.len() > len {
        out[len] = top;
        out[len + 1..].fill(0);
        return 0;
    }
    top
}

rows_dispatch!(pub fn mul_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 = mul_buf_rows);

//KARATSUBA MULTIPLICATION
// Mid tier complexity overhead is still relatively small, Mid tier algorithm. It handles unbalanced inputs through a
// chunking and non-chunking version. The chunking boundary happens at 2s = l this is given to us
// by the nature of algorithm and doesn't need to be determined through testing.
// Time:
// Karatsuba: O(l^a - (l-s)^a)
// Chunking Karatsuba: O(ls^(a-1))
// where a = log_2(3) = 1.586...
// Space:
// Karatsuba: Omega(2l + 6log_2(l))
// Chunking Karatsuba: Omega(4s + 6log_2(s))

pub fn karatsuba_core(
    a: &[u64],
    b: &[u64],
    half: usize,       // (long + 1) / 2
    out: &mut [u64],   // >= long + short - 1
    cross: &mut [u64], // >= 2*half + 1
    scratch: &mut [u64],
) -> u64 {
    let (a0, a1) = a.split_at(half);
    let (b0, b1) = b.split_at(half);

    {
        let (a_sum, b_sum) = out[..2 * half + 2].split_at_mut(half + 1);
        let mut l_len = half;
        let mut s_len = half;

        a_sum[..l_len].copy_from_slice(a0);
        if add_buf(&mut a_sum[..l_len], a1) {
            a_sum[l_len] = 1;
            l_len += 1;
        }

        b_sum[..s_len].copy_from_slice(b0);
        if add_buf(&mut b_sum[..s_len], b1) {
            b_sum[s_len] = 1;
            s_len += 1;
        }

        karatsuba_mul(&a_sum[..l_len], &b_sum[..s_len], cross, scratch);
    }

    let (z0, z2) = out.split_at_mut(2 * half);
    karatsuba_mul(a0, b0, z0, scratch);
    let mut overflow = karatsuba_mul(a1, b1, z2, scratch);
    let z2_len = buf_len(z2);

    sub_buf(cross, z0);
    sub_buf(cross, &z2[..z2_len]);
    // overflow is the product limb at z2.len(), not at z2's trimmed length.
    if overflow > 0 {
        sub_prim(&mut cross[z2.len()..], overflow);
    }
    let out_cross = &mut out[half..];
    if out_cross.len() >= cross.len() {
        if add_buf(out_cross, cross) {
            overflow += 1;
        }
        return overflow;
    }

    let fit = out_cross.len();
    let carry = add_buf(out_cross, &cross[..fit]) as u64;
    let omitted = cross[fit];
    debug_assert_eq!(buf_len(&cross[fit + 1..]), 0);
    let (overflow, of1) = overflow.overflowing_add(omitted);
    let (overflow, of2) = overflow.overflowing_add(carry);
    debug_assert!(!of1 && !of2);
    overflow
}

pub fn chunking_karatsuba(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    scratch: &mut [u64],
) -> u64 {
    out.fill(0);
    let s = short.len();
    let l = long.len();
    let half = (s + 1) / 2;
    let chunks = (l - s + 1) / s;
    {
        let (val_cross, rest) = scratch.split_at_mut(2 * s + 2 * half + 1);
        let (cross, val) = val_cross.split_at_mut(2 * half + 1);
        for i in 0..chunks {
            let of = s * i;
            karatsuba_core(&long[of..of + s], short, half, val, cross, rest);
            add_buf(&mut out[of..], &val);
        }
    }
    let of = chunks * s;
    let last_chunk = &long[of..];
    let (val, rest) = scratch.split_at_mut(last_chunk.len() + s - 1);
    let mut overflow = karatsuba_mul(last_chunk, short, val, rest);
    if add_buf(&mut out[of..], val) {
        overflow += 1;
    }
    return overflow;
}

// is_school's boundary for any cutoffs. For s > half it is the parabola
// s <= 1.125 c - (l - 1.5 c)^2 / (2 c), computed as its exact expansion 1.5 l - l^2 / (2 c): the
// old form cancelled two terms of size c, which read a large c (1e30 and up) as "never schoolbook"
// instead of 1.5 l, "always" (the random-knob test found it recursing forever). Both give the same
// boundary at every l below 2^21 for c from 3 to 100. c >= 3 keeps 3 x 3 on schoolbook, where a
// Karatsuba level's cross product is 3 x 3 again.
#[inline(always)]
pub fn is_school_at(l: usize, s: usize, chunk: usize, c: f64) -> bool {
    let half = (l + 1) / 2;
    if s <= half {
        s <= chunk
    } else {
        let l = l as f64;
        let boundary = (1.5 * l - l * l / (2.0 * c)).ceil() as usize;
        s <= boundary
    }
}

// Schoolbook or Karatsuba for l x s (l >= s) by the table `mul.kara` (read once per call or
// recursion level): Karatsuba's sub-products, its scratch sizing and the product dispatchers'
// schoolbook tier all ask this, so they agree. Its default is is_school_at(l, s, 63, 52.0).
pub fn is_school(l: usize, s: usize) -> bool {
    school_at(k::mul::kara(), l, s)
}

// is_school at an explicit table (invariant 6).
#[inline(always)]
pub fn school_at(kara: &crate::tuning::table::Table2, l: usize, s: usize) -> bool {
    kara.pick(s, l) == 0
}

fn karatsuba_mul(a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
    let (long, short) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let (l, s) = (long.len(), short.len());
    if s == 1 {
        // mul_prim takes exactly its slice, so out is cut to l first: a wider out (a scratch
        // buffer sized past l + s - 1) would feed what lies past l into the product.
        out[..l].copy_from_slice(long);
        let of = mul_prim(&mut out[..l], short[0]);
        if out.len() > l {
            out[l] = of;
            out[l + 1..].fill(0);
            return 0;
        }
        return of;
    }
    if s == 2 {
        // As for one limb; the u128 it returns is the two limbs past l.
        out[..l].copy_from_slice(long);
        let of = mul_prim2(&mut out[..l], combine_u64(short[0], short[1]));
        let (of_lo, of_hi) = (of as u64, (of >> 64) as u64);
        if out.len() > l {
            out[l] = of_lo;
            if out.len() > l + 1 {
                out[l + 1] = of_hi;
                out[l + 2..].fill(0);
                return 0;
            }
            return of_hi;
        }
        return of_lo;
    }
    if is_school(l, s) {
        return mul_buf(long, short, out);
    }
    if s <= (l + 1) / 2 {
        // Chunks of s limbs. Its buffers: a chunk's value and cross term, then the last chunk's
        // product.
        let last = l - (l - s + 1) / s * s;
        if scratch.len() < (2 * s + 2 * ((s + 1) / 2) + 1).max(last + s - 1) {
            return mul_buf(long, short, out);
        }
        return chunking_karatsuba(long, short, out, scratch);
    }
    let half = (l + 1) / 2;
    if scratch.len() < 2 * half + 1 {
        // See find_karatsuba_scratch: only a non-monotone `mul.kara` table gets here.
        return mul_buf(long, short, out);
    }
    let (cross, rest) = scratch.split_at_mut(2 * half + 1);
    karatsuba_core(long, short, half, out, cross, rest)
}

// Scratch karatsuba_mul needs for l x s, by one largest stand-in per level (the cross product at
// half + 1 square). That holds for the boundaries dispatch has used, but not for every `mul.kara`
// table: one that makes a smaller sub-product Karatsuba and a larger one schoolbook can need more.
// karatsuba_mul therefore falls back to schoolbook wherever its scratch is too short, so any table
// is correct and such a table is only slower.
pub fn find_karatsuba_scratch(l_in: usize, s_in: usize) -> usize {
    let (l, s) = if l_in >= s_in {
        (l_in, s_in)
    } else {
        (s_in, l_in)
    };

    if s <= 2 || is_school(l, s) {
        return 0;
    }

    if s <= (l + 1) / 2 {
        let half = (s + 1) / 2;
        let phase1 = 2 * s + 2 * half + 1 + find_karatsuba_scratch(half + 1, half + 1);
        let chunks = (l - s + 1) / s;
        let last_len = l - chunks * s;
        let phase2 = (last_len + s - 1) + find_karatsuba_scratch(last_len, s);

        phase1.max(phase2)
    } else {
        let half = (l + 1) / 2;
        let inner = find_karatsuba_scratch(half + 1, half + 1)
            .max(find_karatsuba_scratch(l - half, s - half));
        2 * half + 1 + inner
    }
}

pub fn karatsuba_entry_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    let mut scratch_guard = DynScratch::acquire();
    let scratch_sz = find_karatsuba_scratch(long.len(), short.len());
    karatsuba_mul(long, short, out, scratch_guard.get(scratch_sz))
}

// karatsuba_entry_dyn on stack scratch. A product that fits N limbs asks for under 2 N (the most is
// near l = 3 s, about 1.8 N); a table that asks for more runs short at its deepest level, where
// karatsuba_mul takes schoolbook.
pub fn karatsuba_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    type Scratch<const N: usize> = StaticScratch<N, 2>;
    let scratch_sz = find_karatsuba_scratch(long.len(), short.len()).min(Scratch::<N>::LEN);
    let mut scratch = Scratch::<N>::new();
    // SAFETY: karatsuba_mul writes each scratch limb it reads, as the pooled scratch needs too.
    karatsuba_mul(long, short, out, unsafe { scratch.get(scratch_sz) })
}

//FFT MULTIPLICATION
// Low tier complexity overhead is very high, High tier algorithm. An unbalanced product takes one
// transform of l + s digits. Chunking l into pieces of s only pays from about l = F_0 s^2, F_0 > 4
// (2l log(2s) against l log(l)), and nearly every such shape passes the NTT cutoff first, so there
// is no chunking version.
// Time: O((l+s)log(l+s))
// Space:
//  Complex Space: O(l+s)

// recombine's and sqr_recombine's twiddles: e^(2 pi i k / n) for k in 0..=n/4.
pub(crate) fn fft_twidles(n: usize) -> Box<[Complex<f64>]> {
    let th = 2.0 * PI / n as f64;
    (0..=n / 4).map(|k| Complex::cis(th * k as f64)).collect()
}

struct FFTCache {
    planner: FftPlanner<f64>,
    // One exact table per transform size n, so a size's table doesn't depend on the sizes the
    // thread saw before it, and a call reads it straight. Shared, so a batch can take one out of
    // the cache (prep_shared).
    twidles: HashMap<usize, Arc<[Complex<f64>]>>,
}

// A packed transform's plans for both directions at m points, the twiddles of its 2m digits and
// the points rustfft's scratch takes, as handles of their own.
type FftShared = (Arc<dyn Fft<f64>>, Arc<dyn Fft<f64>>, Arc<[Complex<f64>]>, usize);

impl FFTCache {
    fn new() -> Self {
        FFTCache {
            planner: FftPlanner::new(),
            twidles: HashMap::new(),
        }
    }

    fn prep_mul(
        &mut self,
        n: usize,
    ) -> (Arc<dyn Fft<f64>>, Arc<dyn Fft<f64>>, &[Complex<f64>], usize) {
        let fwd = self.planner.plan_fft_forward(n);
        let bwd = self.planner.plan_fft_inverse(n / 2);
        let tw = self.twidles.entry(n).or_insert_with(|| fft_twidles(n).into());
        let scratch_sz = n + fwd
            .get_inplace_scratch_len()
            .max(bwd.get_inplace_scratch_len());
        (fwd, bwd, tw, 2 * scratch_sz)
    }

    // For one operand packed two digits a point (decompose_packed): both directions at m points,
    // the twiddles of its 2m digits, and the points rustfft's scratch takes.
    fn packed(
        &mut self,
        m: usize,
    ) -> (Arc<dyn Fft<f64>>, Arc<dyn Fft<f64>>, &Arc<[Complex<f64>]>, usize) {
        let fwd = self.planner.plan_fft_forward(m);
        let bwd = self.planner.plan_fft_inverse(m);
        let tw = self
            .twidles
            .entry(2 * m)
            .or_insert_with(|| fft_twidles(2 * m).into());
        let scratch = fwd
            .get_inplace_scratch_len()
            .max(bwd.get_inplace_scratch_len());
        (fwd, bwd, tw, scratch)
    }

    // The square's layout: `packed`, and the u64s that one buffer and rustfft's scratch take.
    fn prep_packed(
        &mut self,
        m: usize,
    ) -> (Arc<dyn Fft<f64>>, Arc<dyn Fft<f64>>, &[Complex<f64>], usize) {
        let (fwd, bwd, tw, scratch) = self.packed(m);
        (fwd, bwd, tw, 2 * (m + scratch))
    }

    // `packed` for a batch, which keeps no borrow of the cache while it runs: its transforms
    // can be tasks on the pool, and a thread that waits there may run another FFT, which borrows
    // the cache again.
    fn prep_shared(&mut self, m: usize) -> FftShared {
        let (fwd, bwd, tw, scratch) = self.packed(m);
        (fwd, bwd, Arc::clone(tw), scratch)
    }
}

// A scratch buffer's limbs as points, two limbs a point.
fn as_points(limbs: &mut [u64]) -> &mut [Complex<f64>] {
    unsafe { std::slice::from_raw_parts_mut(limbs.as_mut_ptr() as *mut Complex<f64>, limbs.len() / 2) }
}

thread_local! {
    static FFT_CACHE: RefCell<FFTCache> = RefCell::new(FFTCache::new());
}

// Transform sizes are 4 * o * 2^a for these odd parts. rustfft sends only 2^k and 3 * 2^k through
// its radix-4 kernel, and anything else through a mixed-radix split with two transposes, so a size
// costs more per point the more odd factors it has: about 1.2x for 5, 7, 9 and 15, 1.3-1.5x for
// 21, 25, 27, 35, 45, 49 and 63, and up to 1.9x past that (NEON). Those sizes lose to a slightly
// longer cheap one; these five average within 1% of the fastest size at or above each length. The
// measurements are in docs/fft_precision.md. AVX plans its factors differently: remeasure on x86.
const FFT_ODD_PARTS: [usize; 5] = [1, 3, 5, 7, 9];

/// The FFT's per-point cost for each odd part of FFT_ODD_PARTS, relative to a power of two: a
/// fixed constant per architecture, not a knob (docs/tuning_system.md, "Fixed constants"). AArch64:
/// the NEON medians of docs/fft_precision.md. x86-64 is unmeasured (rustfft's AVX planner chains
/// its radix steps differently), and other targets have no measurement: 1.0 throughout.
#[cfg(target_arch = "aarch64")]
pub const FFT_ODD_COST: [f64; 5] = [1.00, 1.00, 1.21, 1.18, 1.21];
#[cfg(not(target_arch = "aarch64"))]
pub const FFT_ODD_COST: [f64; 5] = [1.0; 5];

/// One real transform's work at size n (an FFT size): rho(o) n log2 n, for n's odd part o. The
/// FFT entries' work functions count it at the size they really use.
pub fn fft_transform_work(n: usize) -> f64 {
    let odd = n >> n.trailing_zeros();
    let rho = match FFT_ODD_PARTS.iter().position(|&o| o == odd) {
        Some(i) => FFT_ODD_COST[i],
        None => 1.0,
    };
    rho * n as f64 * (n as f64).log2()
}

/// fft_entry's transform size for an l x s product, and fft_sqr_entry's for an n-limb square.
pub fn fft_mul_size(l: usize, s: usize) -> usize {
    find_fft_size(4 * l + 4 * s - 1)
}
pub fn fft_sqr_size(n: usize) -> usize {
    find_fft_size(8 * n - 1)
}
/// fft_mid_mul's transform size for a middle product whose short operand has n limbs (operands
/// with full top limbs): 2n + 1 limbs of digits, so nothing wraps onto the band it reads.
pub fn fft_mid_size(n: usize) -> usize {
    find_fft_size(4 * (2 * n + 1))
}

/// The smallest transform size at or above `n` digits: 4 * o * 2^a with o in {1, 3, 5, 7, 9}.
pub const fn find_fft_size(n: usize) -> usize {
    let mut best = usize::MAX;
    let mut i = 0;
    while i < FFT_ODD_PARTS.len() {
        let mut size = 4 * FFT_ODD_PARTS[i];
        while size < n {
            size *= 2;
        }
        if size < best {
            best = size;
        }
        i += 1;
    }
    best
}

/// One FFT call's rounding: `err` is the largest distance from a scaled coefficient to the integer
/// it rounded to, and `fold_failed` whether the fold check ran and failed. The checked entries keep
/// a result only while `fold_failed` is false; the raw ones return it for the probe and the tests.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct FftRounding {
    pub err: f64,
    pub fold_failed: bool,
}

// Each scale_and_round divides the inverse transform's coefficients by its length, rounds them to
// the nearest integer and returns the largest distance it rounded across.
// Coefficients are finite (bounded integers plus rounding error), so the maximum needs no NaN
// handling. A power-of-two length (POW2) multiplies by 1 / scale
// instead: that reciprocal is exact, so the result is bit-identical to the division's. Any other
// length divides, as an inexact reciprocal would move the distance the fold check's trigger reads.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn scale_and_round_x86<const POW2: bool>(x: &mut [Complex<f64>], scale: f64) -> f64 {
    let coefs = std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len() * 2);
    let factor = _mm256_set1_pd(if POW2 { 1.0 / scale } else { scale });
    let sign = _mm256_set1_pd(-0.0);
    // Two accumulators, so the maximum's loop-carried chain doesn't hold up the loop.
    let (mut err0, mut err1) = (_mm256_setzero_pd(), _mm256_setzero_pd());
    const ROUND: i32 = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;
    let chunks = coefs.len() / 8;
    let ptr = coefs.as_mut_ptr();
    for i in 0..chunks {
        let offset = i * 8;
        // Load 8 f64s, scale and round
        let (v0, v1) = (
            _mm256_loadu_pd(ptr.add(offset)),
            _mm256_loadu_pd(ptr.add(offset + 4)),
        );
        let (s0, s1) = if POW2 {
            (_mm256_mul_pd(v0, factor), _mm256_mul_pd(v1, factor))
        } else {
            (_mm256_div_pd(v0, factor), _mm256_div_pd(v1, factor))
        };
        let r0 = _mm256_round_pd::<ROUND>(s0);
        let r1 = _mm256_round_pd::<ROUND>(s1);
        // |scaled - rounded|: clear the sign bits
        err0 = _mm256_max_pd(err0, _mm256_andnot_pd(sign, _mm256_sub_pd(s0, r0)));
        err1 = _mm256_max_pd(err1, _mm256_andnot_pd(sign, _mm256_sub_pd(s1, r1)));
        _mm256_storeu_pd(ptr.add(offset), r0);
        _mm256_storeu_pd(ptr.add(offset + 4), r1);
    }
    let mut errs = [0.0f64; 4];
    _mm256_storeu_pd(errs.as_mut_ptr(), _mm256_max_pd(err0, err1));
    let tail = scale_and_round_slice(&mut coefs[chunks * 8..], scale);
    errs.iter().fold(tail, |m, &err| m.max(err))
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn scale_and_round_aarch<const POW2: bool>(x: &mut [Complex<f64>], scale: f64) -> f64 {
    let coefs = std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len() * 2);
    let factor = vdupq_n_f64(if POW2 { 1.0 / scale } else { scale });
    // Two accumulators, so the maximum's loop-carried chain doesn't hold up the loop.
    let (mut err0, mut err1) = (vdupq_n_f64(0.0), vdupq_n_f64(0.0));
    let chunks = coefs.len() / 4;
    let ptr = coefs.as_mut_ptr();
    for i in 0..chunks {
        let offset = i * 4;
        // Load 4 f64s, scale and round
        let (v0, v1) = (vld1q_f64(ptr.add(offset)), vld1q_f64(ptr.add(offset + 2)));
        let (s0, s1) = if POW2 {
            (vmulq_f64(v0, factor), vmulq_f64(v1, factor))
        } else {
            (vdivq_f64(v0, factor), vdivq_f64(v1, factor))
        };
        let r0 = vrndnq_f64(s0);
        let r1 = vrndnq_f64(s1);
        // |scaled - rounded|
        err0 = vmaxq_f64(err0, vabdq_f64(s0, r0));
        err1 = vmaxq_f64(err1, vabdq_f64(s1, r1));
        vst1q_f64(ptr.add(offset), r0);
        vst1q_f64(ptr.add(offset + 2), r1);
    }
    let tail = scale_and_round_slice(&mut coefs[chunks * 4..], scale);
    tail.max(vmaxvq_f64(vmaxq_f64(err0, err1)))
}

fn scale_and_round_slice(coefs: &mut [f64], scale: f64) -> f64 {
    let mut err = 0f64;
    for c in coefs {
        let scaled = *c / scale;
        *c = scaled.round_ties_even();
        err = err.max((scaled - *c).abs());
    }
    err
}

pub fn scale_and_round_standard(x: &mut [Complex<f64>], scale: f64) -> f64 {
    let coefs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len() * 2) };
    scale_and_round_slice(coefs, scale)
}

pub(crate) fn scale_and_round(x: &mut [Complex<f64>], scale: f64) -> f64 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") {
            return unsafe {
                if (scale as usize).is_power_of_two() {
                    scale_and_round_x86::<true>(x, scale)
                } else {
                    scale_and_round_x86::<false>(x, scale)
                }
            };
        }
        return scale_and_round_standard(x, scale);
    }

    #[cfg(target_arch = "aarch64")]
    {
        return unsafe {
            if (scale as usize).is_power_of_two() {
                scale_and_round_aarch::<true>(x, scale)
            } else {
                scale_and_round_aarch::<false>(x, scale)
            }
        };
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        return scale_and_round_standard(x, scale);
    }
}

#[inline(always)]
fn separate_mul(x: Complex<f64>, y: Complex<f64>) -> Complex<f64> {
    let ar = x.re + y.re;
    let ai = x.im - y.im;
    let br = x.im + y.im;
    let bi = y.re - x.re;
    Complex::new(ar * br - ai * bi, ar * bi + ai * br)
}

// A conjugate pair of a transform of u + i v, u and v real sequences: x at k and y at its mirror
// give u's and v's own spectra at k, (x + conj y) / 2 and (x - conj y) / 2i. For a packed operand
// those are the spectra of its even and odd digits.
#[inline(always)]
fn separate(x: Complex<f64>, y: Complex<f64>) -> (Complex<f64>, Complex<f64>) {
    let a = (x.re + y.re) * 0.5;
    let b = (x.im - y.im) * 0.5;
    let c = (x.im + y.im) * 0.5;
    let d = (x.re - y.re) * 0.5;
    (Complex::new(a, b), Complex::new(c, -d))
}

// A product's spectrum at k (pk) and at m + k (pj), of its 2m digits, back to the packed layout
// the inverse transform takes: with E and O the spectra of the product's even and odd digits,
// pk + pj = 2 E and (pk - pj) tw = 2 O for tw = e^(2 pi i k / 2m), and the pair is 2 (E + i O) at
// k and at its mirror m - k. Unscaled: the caller owns the powers of two.
#[inline(always)]
fn repack_pair(
    pk: Complex<f64>,
    pj: Complex<f64>,
    tw: Complex<f64>,
) -> (Complex<f64>, Complex<f64>) {
    let s = pk + pj;
    let d = pk - pj;
    let dw = d * tw;
    (
        Complex::new(s.re - dw.im, s.im + dw.re),
        Complex::new(s.re + dw.im, dw.re - s.im),
    )
}

// The pairs k..m/2 of recombine, one at a time.
#[inline]
fn recombine_pairs(x: &mut [Complex<f64>], m: usize, n: usize, tw: &[Complex<f64>], from: usize) {
    for k in from..m / 2 {
        let pk = separate_mul(x[k], x[n - k]);
        let pj = separate_mul(x[m + k], x[m - k]);
        let (lo, hi) = repack_pair(pk, pj, tw[k]);
        x[k] = lo.scale(0.25);
        x[m - k] = hi.scale(0.25);
    }
}

// Two consecutive complex values at p, split into a real and an imaginary register, and back. The
// _rev forms take p and p - 1, for the descending half of a conjugate pair.
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_complex2(p: *const f64) -> (float64x2_t, float64x2_t) {
    let (a, b) = (vld1q_f64(p), vld1q_f64(p.add(2)));
    (vtrn1q_f64(a, b), vtrn2q_f64(a, b))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn load_complex2_rev(p: *const f64) -> (float64x2_t, float64x2_t) {
    let (a, b) = (vld1q_f64(p), vld1q_f64(p.sub(2)));
    (vtrn1q_f64(a, b), vtrn2q_f64(a, b))
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_complex2(p: *mut f64, re: float64x2_t, im: float64x2_t) {
    vst1q_f64(p, vtrn1q_f64(re, im));
    vst1q_f64(p.add(2), vtrn2q_f64(re, im));
}

#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn store_complex2_rev(p: *mut f64, re: float64x2_t, im: float64x2_t) {
    vst1q_f64(p, vtrn1q_f64(re, im));
    vst1q_f64(p.sub(2), vtrn2q_f64(re, im));
}

// Four consecutive complex values at p, split into a real and an imaginary register, and back.
// unpack works inside each 128-bit half, so a register holds the four in the order 0, 2, 1, 3:
// every load and store here keeps that order, and an operation a lane never sees it. The _rev forms
// take p down to p - 3, for the descending half of four conjugate pairs.
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_complex4(p: *const f64) -> (__m256d, __m256d) {
    let (a, b) = (_mm256_loadu_pd(p), _mm256_loadu_pd(p.add(4)));
    (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b))
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn load_complex4_rev(p: *const f64) -> (__m256d, __m256d) {
    let (a, b) = (_mm256_loadu_pd(p.sub(2)), _mm256_loadu_pd(p.sub(6)));
    let (re, im) = (_mm256_unpacklo_pd(a, b), _mm256_unpackhi_pd(a, b));
    (
        _mm256_permute2f128_pd(re, re, 0x01),
        _mm256_permute2f128_pd(im, im, 0x01),
    )
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_complex4(p: *mut f64, re: __m256d, im: __m256d) {
    _mm256_storeu_pd(p, _mm256_unpacklo_pd(re, im));
    _mm256_storeu_pd(p.add(4), _mm256_unpackhi_pd(re, im));
}

#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2")]
unsafe fn store_complex4_rev(p: *mut f64, re: __m256d, im: __m256d) {
    let (lo, hi) = (_mm256_unpacklo_pd(re, im), _mm256_unpackhi_pd(re, im));
    _mm256_storeu_pd(p.sub(2), _mm256_permute2f128_pd(lo, lo, 0x01));
    _mm256_storeu_pd(p.sub(6), _mm256_permute2f128_pd(hi, hi, 0x01));
}

// recombine_pairs two pairs at a time, returning the first k it left. Fused products, so its
// rounding differs slightly from the scalar loop's.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn recombine_pairs_aarch(
    x: &mut [Complex<f64>],
    m: usize,
    n: usize,
    tw: &[Complex<f64>],
) -> usize {
    debug_assert!(tw.len() >= m / 2 && x.len() >= n);
    let p = x.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    let quarter = vdupq_n_f64(0.25);
    let mut k = 1;
    while k + 1 < m / 2 {
        let (xr, xi) = load_complex2(p.add(2 * k));
        let (yr, yi) = load_complex2_rev(p.add(2 * (n - k)));
        let (ur, ui) = load_complex2(p.add(2 * (m + k)));
        let (vr, vi) = load_complex2_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex2(t.add(2 * k));
        // separate_mul(x[k], x[n - k])
        let (ar, ai) = (vaddq_f64(xr, yr), vsubq_f64(xi, yi));
        let (br, bi) = (vaddq_f64(xi, yi), vsubq_f64(yr, xr));
        let pkr = vfmsq_f64(vmulq_f64(ar, br), ai, bi);
        let pki = vfmaq_f64(vmulq_f64(ar, bi), ai, br);
        // separate_mul(x[m + k], x[m - k])
        let (ar, ai) = (vaddq_f64(ur, vr), vsubq_f64(ui, vi));
        let (br, bi) = (vaddq_f64(ui, vi), vsubq_f64(vr, ur));
        let pjr = vfmsq_f64(vmulq_f64(ar, br), ai, bi);
        let pji = vfmaq_f64(vmulq_f64(ar, bi), ai, br);
        let (sr, si) = (vaddq_f64(pkr, pjr), vaddq_f64(pki, pji));
        let (dr, di) = (vsubq_f64(pkr, pjr), vsubq_f64(pki, pji));
        let dwr = vfmsq_f64(vmulq_f64(dr, wr), di, wi);
        let dwi = vfmaq_f64(vmulq_f64(dr, wi), di, wr);
        store_complex2(
            p.add(2 * k),
            vmulq_f64(vsubq_f64(sr, dwi), quarter),
            vmulq_f64(vaddq_f64(si, dwr), quarter),
        );
        store_complex2_rev(
            p.add(2 * (m - k)),
            vmulq_f64(vaddq_f64(sr, dwi), quarter),
            vmulq_f64(vsubq_f64(dwr, si), quarter),
        );
        k += 2;
    }
    k
}

// recombine_pairs four pairs at a time, returning the first k it left. Unfused, each element
// taking the scalar loop's own operations in its order, so the two agree exactly and an x86 result
// is the same whichever ran.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn recombine_pairs_x86(
    x: &mut [Complex<f64>],
    m: usize,
    n: usize,
    tw: &[Complex<f64>],
) -> usize {
    debug_assert!(tw.len() >= m / 2 && x.len() >= n);
    let p = x.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    let quarter = _mm256_set1_pd(0.25);
    let mut k = 1;
    while k + 3 < m / 2 {
        let (xr, xi) = load_complex4(p.add(2 * k));
        let (yr, yi) = load_complex4_rev(p.add(2 * (n - k)));
        let (ur, ui) = load_complex4(p.add(2 * (m + k)));
        let (vr, vi) = load_complex4_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex4(t.add(2 * k));
        // separate_mul(x[k], x[n - k])
        let (ar, ai) = (_mm256_add_pd(xr, yr), _mm256_sub_pd(xi, yi));
        let (br, bi) = (_mm256_add_pd(xi, yi), _mm256_sub_pd(yr, xr));
        let pkr = _mm256_sub_pd(_mm256_mul_pd(ar, br), _mm256_mul_pd(ai, bi));
        let pki = _mm256_add_pd(_mm256_mul_pd(ar, bi), _mm256_mul_pd(ai, br));
        // separate_mul(x[m + k], x[m - k])
        let (ar, ai) = (_mm256_add_pd(ur, vr), _mm256_sub_pd(ui, vi));
        let (br, bi) = (_mm256_add_pd(ui, vi), _mm256_sub_pd(vr, ur));
        let pjr = _mm256_sub_pd(_mm256_mul_pd(ar, br), _mm256_mul_pd(ai, bi));
        let pji = _mm256_add_pd(_mm256_mul_pd(ar, bi), _mm256_mul_pd(ai, br));
        // repack_pair(pk, pj, tw[k]), each half then scaled by a quarter
        let (sr, si) = (_mm256_add_pd(pkr, pjr), _mm256_add_pd(pki, pji));
        let (dr, di) = (_mm256_sub_pd(pkr, pjr), _mm256_sub_pd(pki, pji));
        let dwr = _mm256_sub_pd(_mm256_mul_pd(dr, wr), _mm256_mul_pd(di, wi));
        let dwi = _mm256_add_pd(_mm256_mul_pd(dr, wi), _mm256_mul_pd(di, wr));
        store_complex4(
            p.add(2 * k),
            _mm256_mul_pd(_mm256_sub_pd(sr, dwi), quarter),
            _mm256_mul_pd(_mm256_add_pd(si, dwr), quarter),
        );
        store_complex4_rev(
            p.add(2 * (m - k)),
            _mm256_mul_pd(_mm256_add_pd(sr, dwi), quarter),
            _mm256_mul_pd(_mm256_sub_pd(dwr, si), quarter),
        );
        k += 4;
    }
    k
}

// The two terms with no conjugate pair: no pair reads or writes them.
#[inline(always)]
fn recombine_ends(x: &mut [Complex<f64>], m: usize, n: usize) {
    let pk = x[0].re * x[0].im;
    let pj = x[m].re * x[m].im;
    x[0] = Complex::new(pk + pj, pk - pj);
    let k = m / 2;
    x[k] = separate_mul(x[k], x[n - k]).conj().scale(0.5);
}

// The first pair a kernel's SIMD form left for its scalar loop: NEON's on AArch64, AVX2's on
// x86-64 where the CPU has it, and otherwise 1, the first pair there is.
macro_rules! simd_pairs {
    ($aarch:ident, $x86:ident; $($arg:expr),*) => {{
        #[cfg(target_arch = "aarch64")]
        let from = unsafe { $aarch($($arg),*) };
        #[cfg(target_arch = "x86_64")]
        let from = if is_x86_feature_detected!("avx2") {
            unsafe { $x86($($arg),*) }
        } else {
            1
        };
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        let from = 1;
        from
    }};
}

pub(crate) fn recombine(x: &mut [Complex<f64>], m: usize, n: usize, tw: &[Complex<f64>]) {
    recombine_ends(x, m, n);
    let from = simd_pairs!(recombine_pairs_aarch, recombine_pairs_x86; x, m, n, tw);
    recombine_pairs(x, m, n, tw, from);
}

// recombine on its scalar loops alone, for the tests.
#[cfg(test)]
pub(crate) fn recombine_standard(x: &mut [Complex<f64>], m: usize, n: usize, tw: &[Complex<f64>]) {
    recombine_ends(x, m, n);
    recombine_pairs(x, m, n, tw, 1);
}

fn fft_core(
    x: &mut [Complex<f64>],
    fwd: &dyn Fft<f64>,
    bwd: &dyn Fft<f64>,
    tw: &[Complex<f64>],
    fft_scratch: &mut [Complex<f64>],
) -> f64 {
    let n = x.len();
    fwd.process_with_scratch(x, fft_scratch);
    recombine(x, n / 2, n, tw);
    bwd.process_with_scratch(&mut x[..n / 2], fft_scratch);
    scale_and_round(&mut x[..n / 2], n as f64)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompose_16_x86(long: &[u64], short: &[u64], x: &mut [Complex<f64>]) -> (u64, u64) {
    let out = x.as_mut_ptr() as *mut f64;
    let mut idx = 0usize;
    let (mut c_l, mut c_s) = (0, 0);

    for (&l, &s) in long.iter().zip(short) {
        // Broadcast into both 64-bit lanes of a 128-bit register
        // [i16_0, i16_1, i16_2, i16_3] → [i32_0, i32_1, i32_2, i32_3]
        // [i32_0, i32_1, i32_2, i32_3] → [f64_0, f64_1, f64_2, f64_3]
        let l_broadcast = _mm_set1_epi64x(balance_limb(l, &mut c_l) as i64);
        let l_as_i32s = _mm_cvtepi16_epi32(l_broadcast);
        let l_f64s = _mm256_cvtepi32_pd(l_as_i32s);
        let s_broadcast = _mm_set1_epi64x(balance_limb(s, &mut c_s) as i64);
        let s_as_i32s = _mm_cvtepi16_epi32(s_broadcast);
        let s_f64s = _mm256_cvtepi32_pd(s_as_i32s);
        // result: [l0, s0, l2, s2]
        let lo = _mm256_unpacklo_pd(l_f64s, s_f64s);
        // result: [l1, s1, l3, s3]
        let hi = _mm256_unpackhi_pd(l_f64s, s_f64s);
        // result: [l0, s0, l1, s1]
        let first_four = _mm256_permute2f128_pd(lo, hi, 0x20);
        // result: [l2, s2, l3, s3]
        let second_four = _mm256_permute2f128_pd(lo, hi, 0x31);
        // Store 8 f64s = 4 Complex<f64> values
        _mm256_storeu_pd(out.add(idx), first_four);
        _mm256_storeu_pd(out.add(idx + 4), second_four);
        idx += 8;
    }
    let zero = _mm256_setzero_pd();
    for &l in &long[short.len()..] {
        let l_broadcast = _mm_set1_epi64x(balance_limb(l, &mut c_l) as i64);
        let l_as_i32s = _mm_cvtepi16_epi32(l_broadcast);
        let l_f64s = _mm256_cvtepi32_pd(l_as_i32s);
        // Interleave with zeros: same logic but s_f64s is replaced by zero
        let lo = _mm256_unpacklo_pd(l_f64s, zero);
        let hi = _mm256_unpackhi_pd(l_f64s, zero);
        let first_four = _mm256_permute2f128_pd(lo, hi, 0x20);
        let second_four = _mm256_permute2f128_pd(lo, hi, 0x31);
        _mm256_storeu_pd(out.add(idx), first_four);
        _mm256_storeu_pd(out.add(idx + 4), second_four);
        idx += 8;
    }

    // Zero any remaining output
    let total = x.len() * 2;
    if idx < total {
        std::ptr::write_bytes(out.add(idx), 0, total - idx);
    }
    (c_l, c_s)
}

// Balanced digits: a limb's four 16-bit digits as signed values in [-2^15, 2^15), and the carry
// into the next limb. x + bias + carry, with each digit's top bit then flipped, is y_i - 2^15 digit
// by digit, so the digits sum to x with no carry between the lanes. Mixed signs make a coefficient's
// digit products cancel, and an unsigned operand's huge zero-frequency term goes away with them.
const FFT_DIGIT_BIAS: u64 = 0x8000_8000_8000_8000;

#[inline(always)]
fn balance_limb(x: u64, carry: &mut u64) -> u64 {
    let (y, c1) = x.overflowing_add(FFT_DIGIT_BIAS);
    let (y, c2) = y.overflowing_add(*carry);
    *carry = (c1 | c2) as u64;
    y ^ FFT_DIGIT_BIAS
}

// An operand's top digit stays unsigned, so balancing adds no digit and no transform grows: a carry
// out of it (out of the top limb, or into the zero digit above it) goes back in as +2^16, leaving
// that digit at most 2^16. limbs may carry zero top limbs, as a middle product's operands can.
// `coefs` holds the operand's digits at offset + stride * index.
fn fft_absorb_top_carry(
    coefs: &mut [f64],
    offset: usize,
    stride: usize,
    limbs: &[u64],
    carry: u64,
) {
    let len16 = bit16_length(limbs.len(), limbs[limbs.len() - 1].max(1));
    let carried = if len16 == 4 * limbs.len() {
        carry != 0
    } else {
        std::mem::take(&mut coefs[offset + stride * len16]) != 0.0
    };
    if carried {
        coefs[offset + stride * (len16 - 1)] += 65536.0;
    }
}

// Digit i of a balanced limb.
#[inline(always)]
fn balanced_digit(limb: u64, i: usize) -> f64 {
    (limb >> (16 * i)) as u16 as i16 as f64
}

//converts a balanced limb to f64 in signed 16 bit chunks
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn u64_into_2x2f64s_aarch(x: u64) -> (float64x2_t, float64x2_t) {
    // Load into a 64-bit NEON register
    let x_raw = vdup_n_u64(x);
    // Reinterpret the same 64 bits as 4 × i16
    let x_i16x4 = vreinterpret_s16_u64(x_raw);
    // Sign Extend: 4 x i16 -> 4 x i32
    let x_i32x4 = vmovl_s16(x_i16x4);
    // Split: 4 x i32 -> 2 x i32 + 2 x i32
    let (x_i32_lo, x_i32_hi) = (vget_low_s32(x_i32x4), vget_high_s32(x_i32x4));
    // Sign Extend: 2 x i32 -> 2 x i64
    let x_i64_lo = vmovl_s32(x_i32_lo);
    let x_i64_hi = vmovl_s32(x_i32_hi);
    // Float Cast: 2 x i64 -> 2 x f64
    let x_f0 = vcvtq_f64_s64(x_i64_lo);
    let x_f1 = vcvtq_f64_s64(x_i64_hi);
    (x_f0, x_f1)
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decompose_16_aarch(long: &[u64], short: &[u64], x: &mut [Complex<f64>]) -> (u64, u64) {
    let out = x.as_mut_ptr() as *mut f64;
    let mut idx = 0usize;
    let (mut c_l, mut c_s) = (0, 0);

    for (&l, &s) in long.iter().zip(short) {
        let (l_f0, l_f1) = u64_into_2x2f64s_aarch(balance_limb(l, &mut c_l));
        let (s_f0, s_f1) = u64_into_2x2f64s_aarch(balance_limb(s, &mut c_s));
        // [l0, l1] × [s0, s1] → [l0, s0]
        let pair0 = vzip1q_f64(l_f0, s_f0);
        // [l0, l1] × [s0, s1] → [l1, s1]
        let pair1 = vzip2q_f64(l_f0, s_f0);
        // [l2, l3] × [s2, s3] → [l2, s2]
        let pair2 = vzip1q_f64(l_f1, s_f1);
        // [l2, l3] × [s2, s3] → [l3, s3]
        let pair3 = vzip2q_f64(l_f1, s_f1);
        // Store 8 f64s = 4 Complex<f64> values
        vst1q_f64(out.add(idx), pair0);
        vst1q_f64(out.add(idx + 2), pair1);
        vst1q_f64(out.add(idx + 4), pair2);
        vst1q_f64(out.add(idx + 6), pair3);
        idx += 8;
    }

    let zero = vdupq_n_f64(0.0);
    for &l in &long[short.len()..] {
        let (l_f0, l_f1) = u64_into_2x2f64s_aarch(balance_limb(l, &mut c_l));
        // zip with zero register for im = 0.0
        vst1q_f64(out.add(idx), vzip1q_f64(l_f0, zero));
        vst1q_f64(out.add(idx + 2), vzip2q_f64(l_f0, zero));
        vst1q_f64(out.add(idx + 4), vzip1q_f64(l_f1, zero));
        vst1q_f64(out.add(idx + 6), vzip2q_f64(l_f1, zero));
        idx += 8;
    }

    let total = x.len() * 2;
    if idx < total {
        std::ptr::write_bytes(out.add(idx), 0, total - idx);
    }
    (c_l, c_s)
}

pub fn decompose_16_standard(long: &[u64], short: &[u64], x: &mut [Complex<f64>]) -> (u64, u64) {
    let mut idx = 0;
    let (mut c_l, mut c_s) = (0, 0);
    for (&l, &s) in long.iter().zip(short) {
        let (l, s) = (balance_limb(l, &mut c_l), balance_limb(s, &mut c_s));
        for i in 0..4 {
            x[idx + i] = Complex::new(balanced_digit(l, i), balanced_digit(s, i));
        }
        idx += 4;
    }
    for &l in &long[short.len()..] {
        let l = balance_limb(l, &mut c_l);
        for i in 0..4 {
            x[idx + i] = Complex::new(balanced_digit(l, i), 0.0);
        }
        idx += 4;
    }
    if idx < x.len() {
        x[idx..].fill(Complex::zero());
    }
    (c_l, c_s)
}

// long + i short in balanced digits, with each operand's top digit unsigned.
pub(crate) fn decompose(long: &[u64], short: &[u64], x: &mut [Complex<f64>]) {
    #[cfg(target_arch = "x86_64")]
    let (c_l, c_s) = if is_x86_feature_detected!("avx2") {
        unsafe { decompose_16_x86(long, short, x) }
    } else {
        decompose_16_standard(long, short, x)
    };

    #[cfg(target_arch = "aarch64")]
    let (c_l, c_s) = unsafe { decompose_16_aarch(long, short, x) };

    let coefs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len() * 2) };
    fft_absorb_top_carry(coefs, 0, 2, long, c_l);
    fft_absorb_top_carry(coefs, 1, 2, short, c_s);
}

// THE PACKED LAYOUT: one operand, two digits a point (digit 2j real, digit 2j + 1 imaginary), so
// its transform has half the points of its digits. Squares and the batch take their operands so.

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn decompose_packed_16_x86(buf: &[u64], x: &mut [Complex<f64>]) -> u64 {
    let out = x.as_mut_ptr() as *mut f64;
    let mut idx = 0usize;
    let mut carry = 0;
    for &b in buf {
        // The limb's four balanced digits in the low half of a 128-bit register.
        let v = _mm_set1_epi64x(balance_limb(b, &mut carry) as i64);
        // pmovsxwd: sign-extend 4 i16s → 4 i32s
        let i32s = _mm_cvtepi16_epi32(v);
        // cvtepi32_pd: 4 i32 → 4 f64
        let f = _mm256_cvtepi32_pd(i32s);
        _mm256_storeu_pd(out.add(idx), f);
        idx += 4;
    }
    let written = buf.len() * 4;
    if written < x.len() * 2 {
        std::ptr::write_bytes(out.add(written), 0, x.len() * 2 - written);
    }
    carry
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn decompose_packed_16_aarch64(buf: &[u64], x: &mut [Complex<f64>]) -> u64 {
    let out = x.as_mut_ptr() as *mut f64;
    let mut idx = 0usize;
    let mut carry = 0;
    for &b in buf {
        let (f0, f1) = u64_into_2x2f64s_aarch(balance_limb(b, &mut carry));
        vst1q_f64(out.add(idx), f0);
        vst1q_f64(out.add(idx + 2), f1);
        idx += 4;
    }
    let written = buf.len() * 4;
    if written < x.len() * 2 {
        std::ptr::write_bytes(out.add(written), 0, x.len() * 2 - written);
    }
    carry
}

pub fn decompose_packed_16_standard(buf: &[u64], x: &mut [Complex<f64>]) -> u64 {
    let coefs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len() * 2) };
    let mut idx = 0;
    let mut carry = 0;
    for &b in buf {
        let b = balance_limb(b, &mut carry);
        for i in 0..4 {
            coefs[idx + i] = balanced_digit(b, i);
        }
        idx += 4;
    }
    if idx < coefs.len() {
        coefs[idx..].fill(0.0);
    }
    carry
}

// buf in balanced digits, packed, with its top digit unsigned. x holds at least 4 digits a limb.
pub(crate) fn decompose_packed(buf: &[u64], x: &mut [Complex<f64>]) {
    #[cfg(target_arch = "x86_64")]
    let carry = if is_x86_feature_detected!("avx2") {
        unsafe { decompose_packed_16_x86(buf, x) }
    } else {
        decompose_packed_16_standard(buf, x)
    };

    #[cfg(target_arch = "aarch64")]
    let carry = unsafe { decompose_packed_16_aarch64(buf, x) };

    let coefs = unsafe { std::slice::from_raw_parts_mut(x.as_mut_ptr() as *mut f64, x.len() * 2) };
    fft_absorb_top_carry(coefs, 0, 1, buf, carry);
}

// One limb's four 16-bit coefficients, which are signed integers of magnitude below 2^53:
// c0 + c1 2^16 + c2 2^32 + c3 2^48, added in two halves rather than shifted digit by digit.
#[inline(always)]
fn fft_limb_value(c: &[f64]) -> i128 {
    let [c0, c1, c2, c3] = *c else {
        unreachable!("chunks_exact(4)")
    };
    let lo = c0 as i64 as i128 + ((c1 as i64 as i128) << 16);
    let hi = c2 as i64 as i128 + ((c3 as i64 as i128) << 16);
    lo + (hi << 32)
}

#[inline(always)]
fn fft_accumulate_limb(chunks: &mut std::slice::ChunksExact<'_, f64>, carry: &mut i128) -> u64 {
    let total = *carry + fft_limb_value(chunks.next().unwrap());
    *carry = total >> 64;
    total as u64
}

// Writes out and returns the signed value above it. Every coefficient past that value's four is
// zero, as a product has at most 4 digits per limb, so the padding is left unread.
pub(crate) fn fft_accumulate_signed(x: &[Complex<f64>], out: &mut [u64]) -> i128 {
    let coefs = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f64, x.len() * 2) };
    let mut chunks = coefs.chunks_exact(4);
    let mut carry = 0i128;

    for elem in out.iter_mut() {
        *elem = fft_accumulate_limb(&mut chunks, &mut carry);
    }
    if let Some(chunk) = chunks.next() {
        carry += fft_limb_value(chunk);
    }
    carry
}

// A product's limbs and the limb above them, which a nonnegative product can't make negative.
pub(crate) fn fft_accumulate(x: &[Complex<f64>], out: &mut [u64]) -> u64 {
    fft_accumulate_signed(x, out) as u64
}

#[inline(always)]
fn bit16_length(sz: usize, last: u64) -> usize {
    (sz - 1) * 4 + (last.ilog2() as usize) / 16 + 1
}

// THE FOLD CHECK AND ITS TRIGGER
//
// Every 16-bit FFT entry measures its call's rounding (scale_and_round) before it reads the
// coefficients: the largest distance between a coefficient and the integer it rounds to. One that
// reads above FFT_FOLD_TRIGGER runs the fold check (fft_fold_agrees), which tests the result itself,
// and is redone on the NTT only if that fails. A wrong limb needs some coefficient off by more than
// 0.5, which reads 1 - e, so a wrong result can only skip the check with one off by at least 0.75
// while every other reads within 0.25. Balanced digits keep the largest possible coefficient below
// 2^48 at every dispatch limit (asserted in mod.rs), so a coefficient's error is read in steps of at
// most 1/16; those limits are therefore soundness bounds as well as speed choices. FFT products and
// squares then check their result by its residues mod the NTT primes (always in debug builds, in
// release with FFT_RESIDUE_CHECK) and redo a mismatch too. The *_raw entries redo nothing, for the
// precision probe and the tests, and return the call's FftRounding beside the result.

static FFT_REROUTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FFT_RESIDUE_REROUTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FFT_FOLD_CHECKS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FFT_FOLD_REROUTES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

// Whether fft_entry and fft_sqr_entry check their results by residues.
const FFT_RESIDUES: bool = cfg!(debug_assertions) || FFT_RESIDUE_CHECK;

/// How many FFT calls the checked entries have redone on the NTT in this process, for any reason
/// (a diagnostic).
#[doc(hidden)]
pub fn fft_reroutes() -> u64 {
    FFT_REROUTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many of [`fft_reroutes`] passed the fold check or never ran it and failed only the residue
/// check: wrong results the fold check and its trigger missed. It should stay 0.
#[doc(hidden)]
pub fn fft_residue_reroutes() -> u64 {
    FFT_RESIDUE_REROUTES.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many fold checks the checked entries have run in this process (a diagnostic).
#[doc(hidden)]
pub fn fft_fold_checks() -> u64 {
    FFT_FOLD_CHECKS.load(std::sync::atomic::Ordering::Relaxed)
}

/// How many of [`fft_fold_checks`] failed, each redone on the NTT.
#[doc(hidden)]
pub fn fft_fold_reroutes() -> u64 {
    FFT_FOLD_REROUTES.load(std::sync::atomic::Ordering::Relaxed)
}

// The largest transform each dispatcher reaches. A checked entry can only vouch for sizes up to these
// (see the limits in mod.rs), so past one it goes straight to the NTT.
const FFT_MUL_MAX_SIZE: usize = find_fft_size(4 * (FFT_16BIT_CUTOFF + 1));
const FFT_SQR_MAX_SIZE: usize = find_fft_size(8 * FFT_SQR_16BIT_CUTOFF);
const FFT_MID_MAX_SIZE: usize = find_fft_size(8 * FFT_MID_16BIT_CUTOFF + 4);
const FFT_BNM1_MAX_SIZE: usize = 4 * FFT_BNM1_16BIT_CUTOFF;
// A batch's one transform, in the square's layout, so the largest a square takes. Its coefficients
// have their own bound per call (fft_batch_shape), as several terms land in each.
const FFT_BATCH_MAX_SIZE: usize = FFT_SQR_MAX_SIZE;

// THE FOLD CHECK
//
// The transform computes V = a b mod 2^(16 N) - 1, whatever its digits are, where V sums the N
// rounded coefficients at their digit positions. So V = a b must also hold mod any p dividing
// 2^(16 N) - 1, which is what lets a middle product and a cyclic square check themselves: neither
// keeps a whole product. A wrong V passes only if its coefficient errors, weighted by 2^(16 j) mod p,
// sum to zero. docs/fft_precision.md has how these primes were chosen.
//
// One prime per wrapped transform size, from an exhaustive search, each at least 40 bits with the
// longest repeat of those weights up to N/16 digits. Not longer: a smooth rounding wave leaves wrong
// coefficients at its evenly spaced crests, and copies s apart sum to x^t (x^N - 1) / (x^s - 1) = 0
// unless the repeat divides s, so primes repeating at N, N/2 or N/4 pass 9-28% of real wrong results.
// Sizes outside this table have no prime (see fft_fold_prime).
pub(crate) const FFT_FOLD_WRAPPED: &[(usize, u64)] = &[
    (65536, 2327042503868417),
    (73728, 2327042503868417),
    (81920, 2327042503868417),
    (98304, 2327042503868417),
    (114688, 2327042503868417),
    (131072, 2327042503868417),
    (147456, 1094462078977),
    (163840, 2327042503868417),
    (196608, 2327042503868417),
    (229376, 2327042503868417),
    (262144, 31065037602817),
    (294912, 31065037602817),
    (327680, 1753340313601),
    (393216, 31065037602817),
    (458752, 31065037602817),
    (524288, 31065037602817),
];

// Products and squares don't wrap, so any prime holds for them. This is the largest safe prime below
// the kernel's bound, so 2 has order (p - 1) / 2: no weights repeat or negate inside any transform.
pub(crate) const FFT_FOLD_PLAIN: u64 = 3689348814741904247;

// a mod p, four limbs a step. Only the accumulator chains between steps, so the products can run
// in parallel: 0.76 ns a limb on the M1 against div_prim's 3.27. p below 2^64 / 5 keeps the sum of
// five products and a limb inside 128 bits.
struct FftFold {
    p: u64,
    b: [u64; 6],
}

impl FftFold {
    fn new(p: u64) -> Self {
        debug_assert!((p as u128) * 5 < 1u128 << 64);
        let limb = ((1u128 << 64) % p as u128) as u64;
        let mut b = [1u64; 6];
        for k in 1..6 {
            b[k] = fold_mul(b[k - 1], limb, p);
        }
        FftFold { p, b }
    }

    fn rem(&self, x: &[u64]) -> u64 {
        let b = &self.b;
        let wide = |a: u64, c: u64| a as u128 * c as u128;
        let chunks = x.chunks_exact(4);
        let top = chunks.remainder().iter().zip(b);
        let mut acc: u128 = top.map(|(&l, &w)| wide(l, w)).sum();
        for c in chunks.rev() {
            acc = c[0] as u128
                + wide(c[1], b[1])
                + wide(c[2], b[2])
                + wide(c[3], b[3])
                + wide(acc as u64, b[4])
                + wide((acc >> 64) as u64, b[5]);
        }
        (acc % self.p as u128) as u64
    }
}

#[inline]
fn fold_mul(a: u64, b: u64, p: u64) -> u64 {
    (a as u128 * b as u128 % p as u128) as u64
}

fn fold_pow(mut a: u64, mut e: u64, p: u64) -> u64 {
    let mut r = 1 % p;
    while e > 0 {
        if e & 1 == 1 {
            r = fold_mul(r, a, p);
        }
        a = fold_mul(a, a, p);
        e >>= 1;
    }
    r
}

// The prime for a transform of n digits. A wrapped size may have none: those are too small for a
// reading to reach the trigger on any operand measured, and fall back to the NTT if one does.
fn fft_fold_prime(n: usize, wrapped: bool) -> Option<u64> {
    if !wrapped {
        return Some(FFT_FOLD_PLAIN);
    }
    FFT_FOLD_WRAPPED
        .iter()
        .find(|&&(size, _)| size == n)
        .map(|&(_, p)| p)
}

// Whether the rounded coefficients x (all n of them) agree with a b mod the prime for this
// transform, or false when a wrapped size has no prime. The operands are the unbalanced limbs: the
// digits only change the coefficients, not the value V has.
pub(crate) fn fft_fold_agrees(x: &[Complex<f64>], a: &[u64], b: &[u64], wrapped: bool) -> bool {
    let n = x.len() * 2;
    let Some(p) = fft_fold_prime(n, wrapped) else {
        return false;
    };
    let fold = FftFold::new(p);
    let got = fft_fold_value(x, &fold);
    let ra = fold.rem(a);
    let rb = if std::ptr::eq(a, b) { ra } else { fold.rem(b) };
    fold_mul(ra, rb, p) == got
}

// V mod the fold's prime: the n rounded coefficients x, signed, at their digit positions.
fn fft_fold_value(x: &[Complex<f64>], fold: &FftFold) -> u64 {
    let (n, p) = (x.len() * 2, fold.p);
    let mut guard = DynScratch::acquire();
    let v = guard.get(n / 4);
    let top = fft_accumulate_signed(x, v);
    // What lies above n / 4 limbs weighs 2^(16 n), which is 1 for a wrapped prime.
    let weight = fold_pow(fold.b[1], (n / 4) as u64, p);
    let top = top.rem_euclid(p as i128) as u64;
    add_mod(fold.rem(v), fold_mul(top, weight, p), p)
}

// The call's rounding, running the fold check if it read above the trigger, in a raw entry too, so
// the probe and the tests can see its verdict. NaN runs it as well, though finite inputs never make
// one.
#[inline(always)]
fn fft_fold_judge(
    err: f64,
    checked: bool,
    x: &[Complex<f64>],
    a: &[u64],
    b: &[u64],
    wrapped: bool,
) -> FftRounding {
    fft_fold_judge_with(err, checked, || fft_fold_agrees(x, a, b, wrapped))
}

// fft_fold_judge for any identity the coefficients must satisfy: `agrees` is the fold check, run
// only past the trigger.
#[inline(always)]
fn fft_fold_judge_with(err: f64, checked: bool, agrees: impl FnOnce() -> bool) -> FftRounding {
    let mut rounding = FftRounding {
        err,
        fold_failed: false,
    };
    if !(err <= FFT_FOLD_TRIGGER) {
        rounding.fold_failed = !agrees();
        if checked {
            FFT_FOLD_CHECKS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if rounding.fold_failed {
                FFT_FOLD_REROUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
    }
    rounding
}

// long x short mod 2^(16 n) - 1, and `read`'s view of its n rounded coefficients. A checked call that
// fails the fold check doesn't reach `read`, so out stays untouched and the caller redoes it.
#[inline(always)]
fn fft_mul_coefs<R>(
    long: &[u64],
    short: &[u64],
    n: usize,
    wrapped: bool,
    checked: bool,
    read: impl FnOnce(&[Complex<f64>]) -> R,
) -> (Option<R>, FftRounding) {
    FFT_CACHE.with(|cell| {
        let fft_cache = &mut *cell.borrow_mut();
        let (fwd, bwd, tw, scratch_sz) = fft_cache.prep_mul(n);
        let mut scratch_gaurd = DynScratch::acquire();
        let (x, fft_scratch) = as_points(scratch_gaurd.get(scratch_sz)).split_at_mut(n);

        decompose(long, short, x);
        let err = fft_core(x, fwd.as_ref(), bwd.as_ref(), tw, fft_scratch);
        let x = &x[..n / 2];
        let rounding = fft_fold_judge(err, checked, x, long, short, wrapped);
        if checked && rounding.fold_failed {
            return (None, rounding);
        }
        (Some(read(x)), rounding)
    })
}

// a^2 mod 2^(16 n) - 1, with n = 2 m, as fft_mul_coefs.
#[inline(always)]
fn fft_sqr_coefs<R>(
    a: &[u64],
    m: usize,
    wrapped: bool,
    checked: bool,
    read: impl FnOnce(&[Complex<f64>]) -> R,
) -> (Option<R>, FftRounding) {
    FFT_CACHE.with(|cell| {
        let fft_cache = &mut *cell.borrow_mut();
        let (fwd, bwd, tw, scratch_sz) = fft_cache.prep_packed(m);
        let mut scratch_gaurd = DynScratch::acquire();
        let (x, fft_scratch) = as_points(scratch_gaurd.get(scratch_sz)).split_at_mut(m);

        decompose_packed(a, x);
        let err = fft_sqr_core(x, fwd.as_ref(), bwd.as_ref(), tw, fft_scratch);
        let rounding = fft_fold_judge(err, checked, x, a, a, wrapped);
        if checked && rounding.fold_failed {
            return (None, rounding);
        }
        (Some(read(x)), rounding)
    })
}

#[inline]
fn note_reroute() {
    FFT_REROUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

#[inline]
fn note_residue_reroute() {
    FFT_RESIDUE_REROUTES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// long × short into `out` by the 16-bit FFT. The call is redone on the NTT ([`ntt_entry_dyn`])
/// when its rounding fails the fold check, and, in debug builds or
/// with `FFT_RESIDUE_CHECK`, when its result fails the residue check ([`crate::utils::verify`]).
pub fn fft_entry(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    fft_entry_checked(long, short, out, true)
}

// fft_entry with the fold check optional: the tests turn it off to reach the residue check.
pub(crate) fn fft_entry_checked(long: &[u64], short: &[u64], out: &mut [u64], fold: bool) -> u64 {
    if let Some(overflow) = fft_entry_impl(long, short, out, fold).0 {
        if !FFT_RESIDUES
            || Residues::of_with_top(out, overflow) == Residues::of(long).mul(Residues::of(short))
        {
            return overflow;
        }
        note_residue_reroute();
    }
    note_reroute();
    ntt_entry_dyn(&long[..buf_len(long)], &short[..buf_len(short)], out)
}

/// [`fft_entry`] without any check: the FFT's own result, which may be wrong past the dispatch
/// limit, and the call's rounding. For the precision probe and the tests.
#[doc(hidden)]
pub fn fft_entry_raw(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, FftRounding) {
    let (overflow, rounding) = fft_entry_impl(long, short, out, false);
    (overflow.expect("the raw entry never trips"), rounding)
}

// The FFT product, or None (out untouched) when `checked` and the call's rounding trips.
fn fft_entry_impl(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    checked: bool,
) -> (Option<u64>, FftRounding) {
    let l_len = buf_len(long);
    let s_len = buf_len(short);
    if l_len == 0 || s_len == 0 {
        out.fill(0);
        return (Some(0), FftRounding::default());
    }

    let long = &long[..l_len];
    let short = &short[..s_len];
    let (long, short) = if long.len() >= short.len() {
        (long, short)
    } else {
        (short, long)
    };
    let out_len = long.len() + short.len() - 1;
    debug_assert!(
        out.len() >= out_len,
        "out is not large enough for multiplication"
    );
    let (out_core, out_tail) = out.split_at_mut(out_len);
    let (l_len16, s_len16) = (
        bit16_length(long.len(), long[long.len() - 1]),
        bit16_length(short.len(), short[short.len() - 1]),
    );
    let n = find_fft_size(l_len16 + s_len16 - 1);
    if checked && n > FFT_MUL_MAX_SIZE {
        return (None, FftRounding::default());
    }
    let (overflow, rounding) = fft_mul_coefs(long, short, n, false, checked, |x| {
        fft_accumulate(x, out_core)
    });
    (
        overflow.map(|overflow| absorb_overflow(out_tail, overflow)),
        rounding,
    )
}

//NTT MULTIPLICATION

const NTT_RADIX_CNT: usize = 3;

const NTT_RADIX: [usize; NTT_RADIX_CNT] = [2, 3, 5];

pub(crate) const fn exp_cnt(mut p: u64) -> [usize; NTT_RADIX_CNT] {
    let mut exp = [0; NTT_RADIX_CNT];
    let mut idx = 0;
    while idx < NTT_RADIX_CNT {
        let q = NTT_RADIX[idx] as u64;
        while p % q == 0 {
            exp[idx] += 1;
            p /= q;
        }
        idx += 1;
    }
    return exp;
}

pub(crate) const fn neg_inv_mod_2_64(p: u64) -> u64 {
    let mut x: u64 = 1;
    while x.wrapping_mul(p) != u64::MAX {
        let mut tmp = x.wrapping_mul(p);
        tmp = tmp.wrapping_add(2);
        x = x.wrapping_mul(tmp);
    }
    return x;
}

pub(crate) const fn split_mul(a: u64, b: u64) -> (u64, u64) {
    const MASK: u64 = (1 << 32) - 1;
    let a0 = a & MASK;
    let a1 = a >> 32;
    let b0 = b & MASK;
    let b1 = b >> 32;
    let mut r11 = a1 * b1;
    let mut r00 = a0 * b0;
    let r10 = a1 * b0;
    let r01 = a0 * b1;
    let (mid_sum, c0) = r10.overflowing_add(r01);
    r11 += mid_sum >> 32;
    if c0 {
        r11 += 1 << 32;
    }
    let (lo_sum, c1) = r00.overflowing_add(mid_sum << 32);
    r00 = lo_sum;
    if c1 {
        r11 += 1;
    }
    (r11, r00)
}

pub(crate) const fn mod_mul(a: u64, b: u64, p: u64) -> u64 {
    const MASK: u64 = (1 << 32) - 1;
    let d = p << 1;
    let (mut hi, mut lo) = split_mul(a, b);
    hi = (hi << 1) | (lo >> 63);
    lo <<= 1;
    let n1 = lo >> 32;
    let n0 = lo & MASK;
    let d1 = d >> 32;
    let d0 = d & MASK;

    let mut q = hi / d1;
    let mut r = hi % d1;
    let mut c0 = q * d0;
    let mut c1 = (r << 32) + n1;
    if c0 > c1 {
        q -= 1;
        if d < (c0 - c1) {
            q -= 1;
        }
    }
    q &= MASK;

    let rem = (hi << 32).wrapping_add(n1).wrapping_sub(q.wrapping_mul(d));
    q = rem / d1;
    r = rem % d1;
    c0 = q * d0;
    c1 = (r << 32) + n0;
    if c0 > c1 {
        q -= 1;
        if d < (c0 - c1) {
            q -= 1;
        }
    }
    q &= MASK;

    (rem << 32).wrapping_add(n0).wrapping_sub(q.wrapping_mul(d)) >> 1
}

pub(crate) trait NTTPrime: Send + Sync {
    const P: u64;
    const EXP: [usize; NTT_RADIX_CNT] = exp_cnt(Self::P - 1);
    // The largest transform the prime has: every radix to the power it divides P - 1 by.
    const MAX_SIZE: u64 = {
        let (mut n, mut idx) = (1u64, 0);
        while idx < NTT_RADIX_CNT {
            n *= (NTT_RADIX[idx] as u64).pow(Self::EXP[idx] as u32);
            idx += 1;
        }
        n
    };
    const R: u64 = (u64::MAX % Self::P) + 1;
    const P_INV: u64 = neg_inv_mod_2_64(Self::P);
    const R_SQR: u64 = mod_mul(Self::R, Self::R, Self::P);
    const R_CUB: u64 = mod_mul(Self::R, Self::R_SQR, Self::P);
}

// MIN_EXP = [46, 3, 2]
pub(crate) struct P1;
impl NTTPrime for P1 {
    const P: u64 = 5937362789990400001;
    // 2^46 * 3^3 * 5^5 + 1
}

pub(crate) struct P2;
impl NTTPrime for P2 {
    const P: u64 = 8122312296706867201;
    // 19 * 2^46 * 3^5 * 5^2 + 1
}

pub(crate) struct P3;
impl NTTPrime for P3 {
    const P: u64 = 7552325468867788801;
    // 53 * 2^46 * 3^4 * 5^2 + 1
}

// A kernel on this architecture: its asm on x86-64 and AArch64, the portable form elsewhere.
macro_rules! by_arch {
    ($x86:ident, $aarch:ident, $plain:ident($($arg:expr),*)) => {{
        #[cfg(target_arch = "x86_64")]
        unsafe {
            $x86($($arg),*)
        }
        #[cfg(target_arch = "aarch64")]
        unsafe {
            $aarch($($arg),*)
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            $plain($($arg),*)
        }
    }};
}

#[repr(transparent)]
#[derive(Debug)]
pub(crate) struct Montgomery<P: NTTPrime> {
    val: u64,
    _phantom: PhantomData<P>,
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn reduce_x86(t: u128, p: u64, p_inv: u64) -> u64 {
    let t_lo = t as u64;
    let t_hi = (t >> 64) as u64;

    let val: u64;

    core::arch::asm!(
        // m = t_lo * p_inv mod 2^64
        "mov {m}, {t_lo}",
        "imul {m}, {p_inv}",

        // rdx:rax = m * p
        "mov rax, {m}",
        "mul {p}",

        // rdx = high(m*p) + t_hi + carry(low(m*p) + t_lo)
        "add rax, {t_lo}",
        "adc rdx, {t_hi}",

        // conditional subtract p
        "mov {tmp}, rdx",
        "sub {tmp}, {p}",
        "cmovnc rdx, {tmp}",

        m = out(reg) _,
        tmp = out(reg) _,

        t_lo = in(reg) t_lo,
        t_hi = in(reg) t_hi,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        out("rax") _,
        out("rdx") val,

        options(nostack, nomem, pure),
    );

    val
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn reduce_aarch(t: u128, p: u64, p_inv: u64) -> u64 {
    let t_lo = t as u64;
    let t_hi = (t >> 64) as u64;

    let val: u64;

    core::arch::asm!(
        // m = t_lo * p_inv mod 2^64
        "mul {m}, {t_lo}, {p_inv}",

        // mp_lo = low64(m * p)
        // mp_hi = high64(m * p)
        "mul {mp_lo}, {m}, {p}",
        "umulh {mp_hi}, {m}, {p}",

        // val = t_hi + mp_hi + carry(t_lo + mp_lo)
        "adds {mp_lo}, {mp_lo}, {t_lo}",
        "adc {val}, {mp_hi}, {t_hi}",

        // conditional subtract p
        "subs {tmp}, {val}, {p}",
        "csel {val}, {tmp}, {val}, hs",

        m = out(reg) _,
        mp_lo = out(reg) _,
        mp_hi = out(reg) _,
        tmp = out(reg) _,

        val = out(reg) val,

        t_lo = in(reg) t_lo,
        t_hi = in(reg) t_hi,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        options(nostack, nomem, pure),
    );

    val
}

#[inline(always)]
pub fn reduce_no_asm(t: u128, p: u64, p_inv: u64) -> u64 {
    let t_lo = t as u64;
    let m = t_lo.wrapping_mul(p_inv);
    let mp = (m as u128) * (p as u128);

    let mut val = ((t + mp) >> 64) as u64;

    if val >= p {
        val -= p;
    }

    val
}

#[inline]
pub(crate) fn reduce_mont(t: u128, p: u64, p_inv: u64) -> u64 {
    by_arch!(reduce_x86, reduce_aarch, reduce_no_asm(t, p, p_inv))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn mul_reduce_x86(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    let val: u64;

    core::arch::asm!(
        // rdx:rax = a * b
        "mul {b}",

        // Save t_lo and t_hi
        "mov {t_lo}, rax",
        "mov {t_hi}, rdx",

        // m = t_lo * p_inv mod 2^64
        "mov {m}, rax",
        "imul {m}, {p_inv}",

        // rdx:rax = m * p
        "mov rax, {m}",
        "mul {p}",

        // val = t_hi + high(m*p) + carry(t_lo + low(m*p))
        "add rax, {t_lo}",
        "adc rdx, {t_hi}",

        // Conditional subtract p
        "mov {tmp}, rdx",
        "sub {tmp}, {p}",
        "cmovnc rdx, {tmp}",

        t_lo = out(reg) _,
        t_hi = out(reg) _,
        m = out(reg) _,
        tmp = out(reg) _,

        inout("rax") a => _,
        b = in(reg) b,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        out("rdx") val,

        options(nostack, nomem, pure),
    );

    val
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn mul_reduce_aarch(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    let val: u64;

    core::arch::asm!(
        // t = a * b
        "mul {t_lo}, {a}, {b}",
        "umulh {t_hi}, {a}, {b}",

        // m = t_lo * p_inv mod 2^64
        "mul {m}, {t_lo}, {p_inv}",

        // mp = m * p
        "mul {mp_lo}, {m}, {p}",
        "umulh {mp_hi}, {m}, {p}",

        // val = t_hi + mp_hi + carry(t_lo + mp_lo)
        "adds {mp_lo}, {mp_lo}, {t_lo}",
        "adc {val}, {mp_hi}, {t_hi}",

        // if val >= p, val -= p
        "subs {tmp}, {val}, {p}",
        "csel {val}, {tmp}, {val}, hs",

        t_lo = out(reg) _,
        t_hi = out(reg) _,
        m = out(reg) _,
        mp_lo = out(reg) _,
        mp_hi = out(reg) _,
        tmp = out(reg) _,

        val = out(reg) val,

        a = in(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        p_inv = in(reg) p_inv,

        options(nostack, nomem, pure),
    );

    val
}

#[inline(always)]
pub fn mul_reduce_no_asm(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    reduce_no_asm((a as u128) * (b as u128), p, p_inv)
}

#[inline]
fn mul_reduce_mont(a: u64, b: u64, p: u64, p_inv: u64) -> u64 {
    by_arch!(mul_reduce_x86, mul_reduce_aarch, mul_reduce_no_asm(a, b, p, p_inv))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn add_mod_x86(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "add {a}, {b}",
        "mov {tmp}, {a}",
        "sub {tmp}, {p}",
        "cmovnc {a}, {tmp}",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn add_mod_aarch(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "add {a}, {a}, {b}",
        "subs {tmp}, {a}, {p}",
        "csel {a}, {tmp}, {a}, hs",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[inline(always)]
pub fn add_mod_no_asm(mut a: u64, b: u64, p: u64) -> u64 {
    a += b;
    if a >= p {
        a -= p;
    }
    a
}

#[inline]
fn add_mod(a: u64, b: u64, p: u64) -> u64 {
    by_arch!(add_mod_x86, add_mod_aarch, add_mod_no_asm(a, b, p))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn sub_mod_x86(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "sub {a}, {b}",
        "sbb {tmp}, {tmp}",
        "and {tmp}, {p}",
        "add {a}, {tmp}",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn sub_mod_aarch(mut a: u64, b: u64, p: u64) -> u64 {
    core::arch::asm!(
        "subs {a}, {a}, {b}",
        "csel {tmp}, xzr, {p}, hs",
        "add {a}, {a}, {tmp}",
        a = inout(reg) a,
        b = in(reg) b,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[inline(always)]
pub fn sub_mod_no_asm(a: u64, b: u64, p: u64) -> u64 {
    let diff = a.wrapping_sub(b);
    let mask = ((a < b) as u64).wrapping_neg();
    diff.wrapping_add(p & mask)
}

#[inline(always)]
fn sub_mod(a: u64, b: u64, p: u64) -> u64 {
    by_arch!(sub_mod_x86, sub_mod_aarch, sub_mod_no_asm(a, b, p))
}

#[cfg(target_arch = "x86_64")]
#[inline(always)]
unsafe fn neg_mod_x86(mut a: u64, p: u64) -> u64 {
    core::arch::asm!(
        "test {a}, {a}",
        "mov {tmp}, {p}",
        "sub {tmp}, {a}",
        "cmovnz {a}, {tmp}",
        a = inout(reg) a,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn neg_mod_aarch(mut a: u64, p: u64) -> u64 {
    core::arch::asm!(
        "cmp {a}, #0",
        "sub {tmp}, {p}, {a}",
        "csel {a}, xzr, {tmp}, eq",
        a = inout(reg) a,
        p = in(reg) p,
        tmp = out(reg) _,
        options(nostack, nomem, pure),
    );
    a
}

#[inline(always)]
pub fn neg_mod_no_asm(a: u64, p: u64) -> u64 {
    let mask = ((a != 0) as u64).wrapping_neg();
    p.wrapping_sub(a) & mask
}

#[inline]
fn neg_mod(a: u64, p: u64) -> u64 {
    by_arch!(neg_mod_x86, neg_mod_aarch, neg_mod_no_asm(a, p))
}

impl<P: NTTPrime> Montgomery<P> {
    const ZERO: Self = Montgomery {
        val: 0,
        _phantom: PhantomData,
    };

    const ONE: Self = Montgomery {
        val: P::R,
        _phantom: PhantomData,
    };

    const HALF: Self = Self::const_to((P::P + 1) / 2);

    const G: Self = Self::prim_root();

    const G3: Self = Self::G.const_pow((P::P - 1) / 3);

    const INV_G3: Self = Self::G3.const_pow(2);

    const G5: Self = Self::G.const_pow((P::P - 1) / 5);

    const INV_G5: Self = Self::G5.const_pow(4);

    #[inline(always)]
    const fn const_reduce(t_hi: u64, t_lo: u64) -> u64 {
        let m = t_lo.wrapping_mul(P::P_INV);
        let (mp_hi, mp_lo) = split_mul(m, P::P);
        let (_, c) = mp_lo.overflowing_add(t_lo);
        let mut val = t_hi + mp_hi + c as u64;
        if val >= P::P {
            val -= P::P;
        }
        val
    }

    const fn const_to(a: u64) -> Self {
        let (t_hi, t_lo) = split_mul(a, P::R_SQR);
        Montgomery {
            val: Self::const_reduce(t_hi, t_lo),
            _phantom: PhantomData,
        }
    }

    const fn mul_mut(&mut self, rhs: Self) {
        let (t_hi, t_lo) = split_mul(self.val, rhs.val);
        self.val = Self::const_reduce(t_hi, t_lo);
    }

    const fn const_pow(self, pow: u64) -> Self {
        if pow == 0 {
            return Self::ONE;
        } else if pow == 1 {
            return self;
        }
        let mut val = self.const_pow(pow / 2);
        val.mul_mut(val);
        if pow & 1 == 1 {
            val.mul_mut(self);
        }
        return val;
    }

    const fn add_mut(&mut self, rhs: Self) {
        self.val += rhs.val;
        if self.val >= P::P {
            self.val -= P::P;
        }
    }

    const fn prim_root() -> Self {
        let mut g = Montgomery::ONE;
        let mut found = false;
        while !found {
            g.add_mut(Self::ONE);
            found = true;
            let mut idx = 0;
            while idx < NTT_RADIX_CNT && found {
                let q = NTT_RADIX[idx] as u64;
                found &= g.const_pow((P::P - 1) / q).val != P::R;
                idx += 1;
            }
        }
        return g;
    }

    pub(crate) fn to(a: u64) -> Self {
        Montgomery {
            val: mul_reduce_mont(a, P::R_SQR, P::P, P::P_INV),
            _phantom: PhantomData,
        }
    }

    fn to_mut(&mut self) {
        self.val = mul_reduce_mont(self.val, P::R_SQR, P::P, P::P_INV);
    }

    pub(crate) fn from(self) -> u64 {
        reduce_mont(self.val as u128, P::P, P::P_INV)
    }

    pub(crate) fn fuse_mul_to(a: u64, b: u64) -> Self {
        let c = mul_reduce_mont(a, b, P::P, P::P_INV);
        Montgomery {
            val: mul_reduce_mont(c, P::R_CUB, P::P, P::P_INV),
            _phantom: PhantomData,
        }
    }

    pub(crate) fn pow(self, mut exp: u64) -> Self {
        let mut base = self;
        let mut result = Self::ONE;
        while exp > 0 {
            if exp & 1 == 1 {
                result *= base;
            }
            base *= base;
            exp >>= 1;
        }
        result
    }
}

impl<P: NTTPrime> Copy for Montgomery<P> {}

impl<P: NTTPrime> Clone for Montgomery<P> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<P: NTTPrime> PartialEq for Montgomery<P> {
    fn eq(&self, other: &Self) -> bool {
        self.val == other.val
    }
}

impl<P: NTTPrime> Eq for Montgomery<P> {}

impl<P: NTTPrime> AddAssign for Montgomery<P> {
    fn add_assign(&mut self, rhs: Self) {
        self.val = add_mod(self.val, rhs.val, P::P);
    }
}

impl<P: NTTPrime> Add for Montgomery<P> {
    type Output = Montgomery<P>;
    fn add(self, rhs: Self) -> Self::Output {
        Montgomery {
            val: add_mod(self.val, rhs.val, P::P),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> SubAssign for Montgomery<P> {
    fn sub_assign(&mut self, rhs: Self) {
        self.val = sub_mod(self.val, rhs.val, P::P);
    }
}

impl<P: NTTPrime> Sub for Montgomery<P> {
    type Output = Montgomery<P>;
    fn sub(self, rhs: Self) -> Self::Output {
        Montgomery {
            val: sub_mod(self.val, rhs.val, P::P),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> Neg for Montgomery<P> {
    type Output = Montgomery<P>;
    fn neg(self) -> Self::Output {
        Montgomery {
            val: neg_mod(self.val, P::P),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> Mul for Montgomery<P> {
    type Output = Montgomery<P>;
    fn mul(self, rhs: Self) -> Self::Output {
        Montgomery {
            val: mul_reduce_mont(self.val, rhs.val, P::P, P::P_INV),
            _phantom: PhantomData,
        }
    }
}

impl<P: NTTPrime> MulAssign for Montgomery<P> {
    fn mul_assign(&mut self, rhs: Self) {
        self.val = mul_reduce_mont(self.val, rhs.val, P::P, P::P_INV);
    }
}

// A shared table: a handle cloned out of the cache survives the cache growing it.
struct DynNTTTwidles<P: NTTPrime> {
    tw: Arc<Vec<Montgomery<P>>>,
    max_n: usize,
    n: usize,
}

impl<P: NTTPrime> Clone for DynNTTTwidles<P> {
    fn clone(&self) -> Self {
        DynNTTTwidles {
            tw: Arc::clone(&self.tw),
            max_n: self.max_n,
            n: self.n,
        }
    }
}

impl<P: NTTPrime> DynNTTTwidles<P> {
    fn build(n: usize) -> Self {
        let w = Montgomery::G.pow((P::P - 1) / (n as u64));
        let mut tw = Vec::<Montgomery<P>>::with_capacity(n);
        let mut acc = Montgomery::ONE;
        for _ in 0..n {
            tw.push(acc);
            acc *= w;
        }
        DynNTTTwidles {
            tw: Arc::new(tw),
            max_n: n,
            n: n,
        }
    }

    fn ensure(&mut self, new_n: usize) {
        if new_n > self.max_n {
            debug_assert!(new_n % self.max_n == 0);
            let growth = new_n / self.max_n;
            debug_assert!(growth.is_power_of_two());
            let mut new_tw = Vec::<Montgomery<P>>::with_capacity(new_n);
            let w = Montgomery::G.pow((P::P - 1) / (new_n as u64));
            for &tw in self.tw.iter() {
                let mut acc = tw;
                new_tw.push(acc);
                for _ in 1..growth {
                    acc *= w;
                    new_tw.push(acc);
                }
            }
            self.tw = Arc::new(new_tw);
            self.max_n = new_n;
        }
        self.n = new_n;
    }
}

// The static path's table: built for one convolution in limbs its scratch lends.
struct SliceNTTTwidles<'t, P: NTTPrime> {
    tw: &'t [Montgomery<P>],
}

impl<'t, P: NTTPrime> SliceNTTTwidles<'t, P> {
    // The powers of a primitive buf.len()-th root, written over all of buf.
    fn build(buf: &'t mut [u64]) -> Self {
        let n = buf.len();
        let tw: &mut [Montgomery<P>] = unsafe { std::mem::transmute(buf) };
        let w = Montgomery::G.pow((P::P - 1) / (n as u64));
        let mut acc = Montgomery::ONE;
        for t in tw.iter_mut() {
            *t = acc;
            acc *= w;
        }
        Self { tw }
    }
}

trait NTTDir {
    const INV: bool;
    fn advance(idx: usize, step: usize, len: usize) -> usize;
}

struct NTTForward {}

impl NTTDir for NTTForward {
    const INV: bool = false;
    fn advance(idx: usize, step: usize, len: usize) -> usize {
        add_mod(idx as u64, step as u64, len as u64) as usize
    }
}

struct NTTBackward {}

impl NTTDir for NTTBackward {
    const INV: bool = true;
    fn advance(idx: usize, step: usize, len: usize) -> usize {
        sub_mod(idx as u64, step as u64, len as u64) as usize
    }
}

struct TwiddleIter<'a, P: NTTPrime, D: NTTDir> {
    tw: &'a [Montgomery<P>],
    idx: usize,
    step: usize,
    len: usize,
    _dir: PhantomData<D>,
}

impl<'a, P: NTTPrime, D: NTTDir> Iterator for TwiddleIter<'a, P, D> {
    type Item = Montgomery<P>;

    #[inline(always)]
    fn next(&mut self) -> Option<Self::Item> {
        debug_assert!(self.idx < self.tw.len());
        debug_assert!(self.len <= self.tw.len());
        debug_assert!(self.step <= self.len);
        let x = unsafe { *self.tw.get_unchecked(self.idx) };
        self.idx = D::advance(self.idx, self.step, self.len);
        Some(x)
    }
}

trait NTTTwidles<P: NTTPrime>: Send + Sync {
    fn twidles_iter<'a, const R: usize, D: NTTDir>(
        &'a self,
        stride: usize,
    ) -> [TwiddleIter<'a, P, D>; R];
}

impl<P: NTTPrime> NTTTwidles<P> for SliceNTTTwidles<'_, P> {
    fn twidles_iter<'a, const R: usize, D: NTTDir>(
        &'a self,
        stride: usize,
    ) -> [TwiddleIter<'a, P, D>; R] {
        std::array::from_fn(|r| TwiddleIter {
            tw: self.tw,
            idx: 0,
            step: (r + 1) * stride,
            len: self.tw.len(),
            _dir: PhantomData,
        })
    }
}

impl<P: NTTPrime> NTTTwidles<P> for DynNTTTwidles<P> {
    fn twidles_iter<'a, const R: usize, D: NTTDir>(
        &'a self,
        stride: usize,
    ) -> [TwiddleIter<'a, P, D>; R] {
        let cache_stride = self.max_n / self.n;
        debug_assert_eq!(self.tw.len(), self.max_n);
        debug_assert_eq!(self.max_n % self.n, 0);
        std::array::from_fn(|r| {
            let step = (r + 1) * stride * cache_stride;
            debug_assert!(step <= self.max_n);
            TwiddleIter {
                tw: &self.tw,
                idx: 0,
                step,
                len: self.max_n,
                _dir: PhantomData,
            }
        })
    }
}

type DynNTTCache<P> = RefCell<HashMap<usize, DynNTTTwidles<P>>>;

thread_local! {
    static DYN_NTT_CACHE_P1: DynNTTCache<P1> = RefCell::new(HashMap::new());
    static DYN_NTT_CACHE_P2: DynNTTCache<P2> = RefCell::new(HashMap::new());
    static DYN_NTT_CACHE_P3: DynNTTCache<P3> = RefCell::new(HashMap::new());
}

// This thread's table for a transform of n points, kept by n's odd part and grown to n: a handle
// cloned out of the cache, which holds no borrow of it, as a thread blocked in a join may run
// another transform that needs the same cache.
fn dyn_ntt_table<P: NTTPrime>(
    cache: &'static LocalKey<DynNTTCache<P>>,
    n: usize,
) -> DynNTTTwidles<P> {
    cache.with(|cell| {
        let mut cache = cell.borrow_mut();
        let tw = cache
            .entry(n >> n.trailing_zeros())
            .or_insert_with(|| DynNTTTwidles::build(n));
        tw.ensure(n);
        tw.clone()
    })
}

// One prime's cyclic convolution of a and b (a squared when b is None) into res,
// whose length is the transform size, on dyn_ntt_table's twiddles.
fn dyn_convolution<P: NTTPrime>(
    cache: &'static LocalKey<DynNTTCache<P>>,
    a: &[u64],
    b: Option<&[u64]>,
    res: &mut [u64],
) {
    let n = res.len();
    let tw = dyn_ntt_table(cache, n);
    let mut g = DynScratch::acquire();
    match b {
        Some(b) => {
            let [bs, ns] = g.get_splits([n, ntt_convolution_scratch_len(n)]);
            ntt_convolution::<P>(a, b, res, &tw, bs, ns);
        }
        None => ntt_sqr_convolution::<P>(a, res, &tw, g.get(ntt_scratch_len(n))),
    }
}

// A stage of a batch: `task` once for each of `items`, with scratch. With no helpers, or on a pool
// of one thread, in turn on this thread. Otherwise this thread and that many jobs on the pool
// each take the next item until none is left, each as a branch of a section (docs/parallel.md),
// so a stage whose helpers are slow to wake is done by those awake. The scope still waits for
// every helper to have run: the floor under a pooled call. A stage of n tasks asks for n - 1
// helpers.
fn each_task<T: Send>(
    helpers: usize,
    items: impl Iterator<Item = T> + Send,
    task: impl Fn(T, &mut DynScratch) + Sync,
) {
    if helpers == 0 || rayon::current_num_threads() == 1 {
        let mut guard = DynScratch::acquire();
        return items.for_each(|item| task(item, &mut guard));
    }
    let queue = std::sync::Mutex::new(items);
    let work = || {
        section(|| {
            let mut guard = DynScratch::acquire();
            loop {
                // The queue is let go before the task runs.
                let item = queue.lock().unwrap().next();
                match item {
                    Some(item) => task(item, &mut guard),
                    None => break,
                }
            }
        })
    };
    rayon::in_place_scope(|pool| {
        for _ in 0..helpers {
            pool.spawn(|_| work());
        }
        work();
    });
}

// Three jobs, joined on the pool when par: the three primes' shares of a product or of a batch.
fn join3<RA: Send, RB: Send, RC: Send>(
    par: bool,
    a: impl FnOnce() -> RA + Send,
    b: impl FnOnce() -> RB + Send,
    c: impl FnOnce() -> RC + Send,
) -> (RA, RB, RC) {
    if par {
        let (ra, (rb, rc)) = join(a, || join(b, c));
        (ra, rb, rc)
    } else {
        (a(), b(), c())
    }
}

// The three primes' convolutions, joined on the pool when par.
fn dyn_convolutions(a: &[u64], b: Option<&[u64]>, [r1, r2, r3]: [&mut [u64]; 3], par: bool) {
    join3(
        par,
        || dyn_convolution(&DYN_NTT_CACHE_P1, a, b, r1),
        || dyn_convolution(&DYN_NTT_CACHE_P2, a, b, r2),
        || dyn_convolution(&DYN_NTT_CACHE_P3, a, b, r3),
    );
}

// The static NTT's guards: one for an entry's three residue buffers, one for each convolution's
// twiddles, second operand and transform scratch. A transform size is at most 15/13 of its target
// for each prime (the worst is 13 -> 15), so three of them, or one with those buffers, pass
// 3.5 N + 8 only for a target past N.
type NttScratch<const N: usize> = StaticScratch<N, 4, 8>;

// Whether the static NTT can run these three transform sizes on its guards. Always for a product
// or square that fits N limbs; a middle product's sizes follow 2 s + 1 and fit to about s = N / 2.
// Entries take schoolbook otherwise.
pub(crate) fn static_ntt_fits<const N: usize>(sizes: [usize; 3]) -> bool {
    let cap = NttScratch::<N>::LEN;
    sizes.iter().sum::<usize>() <= cap && sizes.iter().all(|&n| 2 * n + ntt_scratch_len(n) <= cap)
}

// dyn_convolution on stack scratch, with the twiddles built in it for this one call. Its own
// frame, so three in a row don't hold three guards.
#[inline(never)]
fn static_convolution<const N: usize, P: NTTPrime>(a: &[u64], b: Option<&[u64]>, res: &mut [u64]) {
    let n = res.len();
    let mut g = NttScratch::<N>::new();
    // SAFETY: build writes every twiddle, and the convolutions write their buffers before reading
    // them, as the pooled scratch needs too.
    let bn = if b.is_some() { n } else { 0 };
    // Enough transform scratch for ntt_convolution's two forward transforms side by side, when
    // that fits beside the twiddles and the second operand.
    let par = ntt_convolution_scratch_len(n);
    let ns = if 2 * n + par <= NttScratch::<N>::LEN { par } else { ntt_scratch_len(n) };
    let [tw, bs, ns] = unsafe { g.get_splits([n, bn, ns]) };
    let tw = SliceNTTTwidles::<P>::build(tw);
    match b {
        Some(b) => ntt_convolution::<P>(a, b, res, &tw, bs, ns),
        None => ntt_sqr_convolution::<P>(a, res, &tw, &mut ns[..ntt_scratch_len(n)]),
    }
}

// dyn_convolutions on stack scratch.
fn static_convolutions<const N: usize>(
    a: &[u64],
    b: Option<&[u64]>,
    [r1, r2, r3]: [&mut [u64]; 3],
    par: bool,
) {
    join3(
        par,
        || static_convolution::<N, P1>(a, b, r1),
        || static_convolution::<N, P2>(a, b, r2),
        || static_convolution::<N, P3>(a, b, r3),
    );
}

fn ntt<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    scratch: &mut [Montgomery<P>],
) {
    debug_assert!(scratch.len() >= ntt_scratch_len(buf.len()));
    if buf.len() % 5 == 0 {
        ntt_5::<P, D>(buf, stride, tw, scratch);
    } else if buf.len() % 3 == 0 {
        ntt_3::<P, D>(buf, stride, tw, scratch);
    } else {
        ntt_2::<P, D>(buf, stride, tw, scratch);
    }
}

fn ntt_scratch_len(n: usize) -> usize {
    if n < 2 {
        return 0;
    }

    if n % 5 == 0 {
        ntt_radix_scratch_len(n, 5, k::mul::ntt_par_radix5())
    } else if n % 3 == 0 {
        ntt_radix_scratch_len(n, 3, k::mul::ntt_par_radix3())
    } else {
        0
    }
}

fn ntt_radix_scratch_len(n: usize, radix: usize, par_cutoff: usize) -> usize {
    let m = n / radix;
    let shuffle_scratch = (radix - 1) * m;
    let child_scratch = ntt_scratch_len(m);
    let recursive_scratch = if n > par_cutoff {
        radix * child_scratch
    } else {
        child_scratch
    };
    shuffle_scratch.max(recursive_scratch)
}

fn ntt_convolution_scratch_len(n: usize) -> usize {
    let ntt_scratch = ntt_scratch_len(n);
    if n > k::mul::ntt_par() {
        2 * ntt_scratch
    } else {
        ntt_scratch
    }
}

fn ntt_2<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    _scratch: &mut [Montgomery<P>],
) {
    let n = buf.len();
    if n < 2 {
        return;
    }
    debug_assert!(n.is_power_of_two());

    let log_n = n.trailing_zeros();
    let shift = usize::BITS - log_n;
    for i in 1..n {
        let j = i.reverse_bits() >> shift;
        if i < j {
            buf.swap(i, j);
        }
    }

    let mut m_half = 1;
    while m_half < n {
        let m = m_half << 1;
        let stage_stride = stride * (n / m);
        let mut k = 0;
        while k < n {
            let [mut tw0] = tw.twidles_iter::<1, D>(stage_stride);
            for j in 0..m_half {
                let t = unsafe { tw0.next().unwrap_unchecked() };
                let [x0, x1] = unsafe { buf.get_disjoint_unchecked_mut([k + j, k + j + m_half]) };
                let u = *x0;
                let v = *x1 * t;
                *x0 = u + v;
                *x1 = u - v;
            }
            k += m;
        }
        m_half = m;
    }
}

fn split<const N: usize, P: NTTPrime>(buf: &mut [Montgomery<P>]) -> [&mut [Montgomery<P>]; N] {
    debug_assert!(
        buf.len() % N == 0,
        "length of buf must be evenly divided by N = {N}"
    );
    let m = buf.len() / N;
    let base = buf.as_mut_ptr();
    let mut offset = 0usize;
    std::array::from_fn(|_| unsafe {
        let s = std::slice::from_raw_parts_mut(base.add(offset), m);
        offset += m;
        s
    })
}

fn shuffle<const N: usize, P: NTTPrime>(buf: &mut [Montgomery<P>], scratch: &mut [Montgomery<P>]) {
    let m = buf.len() / N;
    debug_assert!(scratch.len() >= (N - 1) * m);
    for i in 0..m {
        buf[i] = buf[N * i];
        for j in 1..N {
            scratch[(j - 1) * m + i] = buf[N * i + j];
        }
    }
    for j in 1..N {
        let start = (j - 1) * m;
        buf[j * m..(j + 1) * m].copy_from_slice(&scratch[start..start + m]);
    }
}

fn ntt_3<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    scratch: &mut [Montgomery<P>],
) {
    let n = buf.len();
    let m = buf.len() / 3;
    debug_assert!(scratch.len() >= ntt_scratch_len(n));
    shuffle::<3, P>(buf, scratch);

    let new_stride = 3 * stride;
    {
        let [b0, b1, b2] = split(buf);
        let child_scratch_len = ntt_scratch_len(m);
        if n > k::mul::ntt_par_radix3() {
            let (s0, rest) = scratch.split_at_mut(child_scratch_len);
            let (s1, rest) = rest.split_at_mut(child_scratch_len);
            let (s2, _) = rest.split_at_mut(child_scratch_len);
            let ntt0 = || ntt::<P, D>(b0, new_stride, tw, s0);
            let ntt1 = || ntt::<P, D>(b1, new_stride, tw, s1);
            let ntt2 = || ntt::<P, D>(b2, new_stride, tw, s2);
            join(ntt0, || join(ntt1, ntt2));
        } else {
            let child_scratch = &mut scratch[..child_scratch_len];
            ntt::<P, D>(b0, new_stride, tw, child_scratch);
            ntt::<P, D>(b1, new_stride, tw, child_scratch);
            ntt::<P, D>(b2, new_stride, tw, child_scratch);
        }
    }

    let g = if D::INV {
        Montgomery::INV_G3
    } else {
        Montgomery::G3
    };

    let [mut tw0, mut tw1] = tw.twidles_iter::<2, D>(stride);
    for i in 0..m {
        let [x0, x1, x2] = unsafe { buf.get_disjoint_unchecked_mut([i, i + m, i + 2 * m]) };
        let (t0, t1) = unsafe { (tw0.next().unwrap_unchecked(), tw1.next().unwrap_unchecked()) };
        let a = *x0;
        let b = *x1 * t0;
        let c = *x2 * t1;
        let diff = (b - c) * g;
        *x0 = a + b + c;
        *x1 = a - c + diff;
        *x2 = a - b - diff;
    }
}

fn ntt_5<P: NTTPrime, D: NTTDir>(
    buf: &mut [Montgomery<P>],
    stride: usize,
    tw: &impl NTTTwidles<P>,
    scratch: &mut [Montgomery<P>],
) {
    let n = buf.len();
    let m = buf.len() / 5;
    debug_assert!(scratch.len() >= ntt_scratch_len(n));
    shuffle::<5, P>(buf, scratch);

    let new_stride = 5 * stride;
    {
        let [b0, b1, b2, b3, b4] = split(buf);
        let child_scratch_len = ntt_scratch_len(m);
        if n > k::mul::ntt_par_radix5() {
            let (s0, rest) = scratch.split_at_mut(child_scratch_len);
            let (s1, rest) = rest.split_at_mut(child_scratch_len);
            let (s2, rest) = rest.split_at_mut(child_scratch_len);
            let (s3, rest) = rest.split_at_mut(child_scratch_len);
            let (s4, _) = rest.split_at_mut(child_scratch_len);
            let ntt0 = || ntt::<P, D>(b0, new_stride, tw, s0);
            let ntt1 = || ntt::<P, D>(b1, new_stride, tw, s1);
            let ntt2 = || ntt::<P, D>(b2, new_stride, tw, s2);
            let ntt3 = || ntt::<P, D>(b3, new_stride, tw, s3);
            let ntt4 = || ntt::<P, D>(b4, new_stride, tw, s4);
            join(
                || join(ntt0, ntt1),
                || join(ntt2, || join(ntt3, ntt4)),
            );
        } else {
            let child_scratch = &mut scratch[..child_scratch_len];
            ntt::<P, D>(b0, new_stride, tw, child_scratch);
            ntt::<P, D>(b1, new_stride, tw, child_scratch);
            ntt::<P, D>(b2, new_stride, tw, child_scratch);
            ntt::<P, D>(b3, new_stride, tw, child_scratch);
            ntt::<P, D>(b4, new_stride, tw, child_scratch);
        }
    }

    let g = if D::INV {
        Montgomery::INV_G5
    } else {
        Montgomery::G5
    };
    let g2 = g * g;
    let g3 = g2 * g;
    let g4 = g3 * g;
    let alpha = (g + g4) * Montgomery::HALF;
    let beta = (g2 + g3) * Montgomery::HALF;
    let gamma = (g - g4) * Montgomery::HALF;
    let delta = (g2 - g3) * Montgomery::HALF;

    let [mut tw0, mut tw1, mut tw2, mut tw3] = tw.twidles_iter::<4, D>(stride);
    for i in 0..m {
        let [x0, x1, x2, x3, x4] =
            unsafe { buf.get_disjoint_unchecked_mut([i, i + m, i + 2 * m, i + 3 * m, i + 4 * m]) };
        let (t0, t1, t2, t3) = unsafe {
            (
                tw0.next().unwrap_unchecked(),
                tw1.next().unwrap_unchecked(),
                tw2.next().unwrap_unchecked(),
                tw3.next().unwrap_unchecked(),
            )
        };
        let a = *x0;
        let b = *x1 * t0;
        let c = *x2 * t1;
        let d = *x3 * t2;
        let e = *x4 * t3;

        let sum1 = b + e;
        let dif1 = b - e;
        let sum2 = c + d;
        let dif2 = c - d;
        let as1 = alpha * sum1;
        let gd1 = gamma * dif1;
        let bs2 = beta * sum2;
        let dd2 = delta * dif2;
        let bs1 = beta * sum1;
        let dd1 = delta * dif1;
        let as2 = alpha * sum2;
        let gd2 = gamma * dif2;

        *x0 = a + sum1 + sum2;
        *x1 = a + (as1 + gd1) + (bs2 + dd2);
        *x2 = a + (bs1 + dd1) + (as2 - gd2);
        *x3 = a + (bs1 - dd1) + (as2 + gd2);
        *x4 = a + (as1 - gd1) + (bs2 - dd2);
    }
}

fn ntt_convolution<P: NTTPrime>(
    a_buf: &[u64],
    b_buf: &[u64],
    res: &mut [u64],
    tw: &impl NTTTwidles<P>,
    buf_scratch: &mut [u64],
    ntt_scratch: &mut [u64],
) {
    let n = res.len();
    let ntt_scratch_len = ntt_scratch_len(n);
    debug_assert!(buf_scratch.len() >= n);
    debug_assert!(ntt_scratch.len() >= ntt_scratch_len);

    res[..a_buf.len()].copy_from_slice(a_buf);
    res[a_buf.len()..].fill(0);
    buf_scratch[..b_buf.len()].copy_from_slice(b_buf);
    buf_scratch[b_buf.len()..].fill(0);

    {
        let (a, b) = (&mut *res, &mut *buf_scratch);

        let ntt_a = move || {
            let mont_a: &mut [Montgomery<P>] = unsafe { std::mem::transmute(a) };
            for a in mont_a.iter_mut().take(a_buf.len()) {
                a.to_mut();
            }
            mont_a
        };

        let ntt_b = move || {
            let mont_b: &mut [Montgomery<P>] = unsafe { std::mem::transmute(b) };
            for b in mont_b.iter_mut().take(b_buf.len()) {
                b.to_mut();
            }
            mont_b
        };

        if n > k::mul::ntt_par() && ntt_scratch.len() >= 2 * ntt_scratch_len {
            let (a_ntt_scratch, b_ntt_scratch) = ntt_scratch.split_at_mut(ntt_scratch_len);
            let (mont_a, mont_b) = join(ntt_a, ntt_b);
            let mont_a_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(a_ntt_scratch) };
            let mont_b_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(&mut b_ntt_scratch[..ntt_scratch_len]) };
            join(
                || ntt::<P, NTTForward>(mont_a, 1, tw, mont_a_scratch),
                || ntt::<P, NTTForward>(mont_b, 1, tw, mont_b_scratch),
            );
        } else {
            let mont_a = ntt_a();
            let mont_ntt_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(&mut ntt_scratch[..ntt_scratch_len]) };
            ntt::<P, NTTForward>(mont_a, 1, tw, mont_ntt_scratch);

            let mont_b = ntt_b();
            let mont_ntt_scratch: &mut [Montgomery<P>] =
                unsafe { std::mem::transmute(&mut ntt_scratch[..ntt_scratch_len]) };
            ntt::<P, NTTForward>(mont_b, 1, tw, mont_ntt_scratch);
        }
    }

    let mont_a: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    let mont_b: &mut [Montgomery<P>] = unsafe { std::mem::transmute(buf_scratch) };
    for (a, b) in mont_a.iter_mut().zip(mont_b.iter()) {
        *a *= *b;
    }

    ntt::<P, NTTBackward>(mont_a, 1, tw, mont_b);
}

struct CRT<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> {
    inv_p1_p2: Montgomery<P2>,
    inv_p1_p3: Montgomery<P3>,
    inv_p2_p3: Montgomery<P3>,
    p1p2_lo: u64,
    p1p2_hi: u64,
    _phantom: PhantomData<P1>,
}

impl<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> CRT<P1, P2, P3> {
    fn new() -> Self {
        let inv_p1_p2 = Montgomery::<P2>::to(P1::P).pow(P2::P - 2);
        let inv_p1_p3 = Montgomery::<P3>::to(P1::P).pow(P3::P - 2);
        let inv_p2_p3 = Montgomery::<P3>::to(P2::P).pow(P3::P - 2);
        let p1p2 = (P1::P as u128) * (P2::P as u128);
        CRT {
            inv_p1_p2,
            inv_p1_p3,
            inv_p2_p3,
            p1p2_lo: p1p2 as u64,
            p1p2_hi: (p1p2 >> 64) as u64,
            _phantom: PhantomData,
        }
    }

    // The CRT for residues that carry their transforms' sizes: prime i's is its coefficient
    // times n_i, in Montgomery form, as a convolution leaves it.
    fn scaled(&self, n1: usize, n2: usize, n3: usize) -> ScaledCrt<P1, P2, P3> {
        let inv_n1 = Montgomery::<P1>::to(n1 as u64).pow(P1::P - 2);
        let inv_n2 = Montgomery::<P2>::to(n2 as u64).pow(P2::P - 2);
        let inv_n3 = Montgomery::<P3>::to(n3 as u64).pow(P3::P - 2);
        let inv_p1p2_p3 = self.inv_p1_p3 * self.inv_p2_p3;
        // A reduction divides by 2^64. A residue comes in Montgomery form, so its constant is
        // plain (`from`); a digit is plain, so its constant stays in Montgomery form (`val`).
        ScaledCrt {
            k1: inv_n1.from(),
            k2: [(inv_n2 * self.inv_p1_p2).from(), self.inv_p1_p2.val],
            k3: [
                (inv_n3 * inv_p1p2_p3).from(),
                inv_p1p2_p3.val,
                self.inv_p2_p3.val,
            ],
            p1p2: (self.p1p2_lo, self.p1p2_hi),
            _phantom: PhantomData,
        }
    }
}

// Garner's digits of a coefficient c from its three scaled residues, c = x1 + x2 P1 + x3 P1 P2:
//   x1 = c mod P1,  x2 = (c - x1) / P1 mod P2,  x3 = ((c - x1) / P1 - x2) / P2 mod P3.
// Multiplied out, each digit is a sum of products of a residue or an earlier digit with a
// constant: the sizes' inverses, the primes' and the Montgomery factor are folded into six
// constants, so a digit costs one reduction a term, six in all, and the residues' three don't
// wait on one another. A reduction's result is in [0, P), so the digits are the same numbers
// however the products are grouped.
struct ScaledCrt<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> {
    // x1 = r1 k1.
    k1: u64,
    // x2 = r2 k2[0] - x1 k2[1].
    k2: [u64; 2],
    // x3 = r3 k3[0] - x1 k3[1] - x2 k3[2].
    k3: [u64; 3],
    p1p2: (u64, u64),
    _phantom: PhantomData<(P1, P2, P3)>,
}

impl<P1: NTTPrime, P2: NTTPrime, P3: NTTPrime> ScaledCrt<P1, P2, P3> {
    // A coefficient's residues to its three limbs, low first, in place.
    #[inline(always)]
    fn crt(&self, r1: &mut u64, r2: &mut u64, r3: &mut u64) {
        [*r1, *r2, *r3] = self.limbs(*r1, *r2, *r3);
    }

    // A coefficient's three limbs, low first, from its residues.
    #[inline(always)]
    fn limbs(&self, r1: u64, r2: u64, r3: u64) -> [u64; 3] {
        let x1 = mul_reduce_mont(r1, self.k1, P1::P, P1::P_INV);

        let c2 = mul_reduce_mont(r2, self.k2[0], P2::P, P2::P_INV);
        let x2 = sub_mod(c2, mul_reduce_mont(x1, self.k2[1], P2::P, P2::P_INV), P2::P);

        let c3 = mul_reduce_mont(r3, self.k3[0], P3::P, P3::P_INV);
        let c3 = sub_mod(c3, mul_reduce_mont(x1, self.k3[1], P3::P, P3::P_INV), P3::P);
        let x3 = sub_mod(c3, mul_reduce_mont(x2, self.k3[2], P3::P, P3::P_INV), P3::P);

        let mask = u64::MAX as u128;

        let part1 = x1 as u128;

        let part2 = (x2 as u128) * (P1::P as u128);
        let part2_lo = part2 & mask;
        let part2_hi = part2 >> 64;

        let part3_bot = (x3 as u128) * (self.p1p2.0 as u128);
        let part3_top = (part3_bot >> 64) + (x3 as u128) * (self.p1p2.1 as u128);
        let part3_lo = part3_bot & mask;
        let part3_mid = part3_top & mask;
        let part3_hi = part3_top >> 64;

        let sum1 = part1 + part2_lo + part3_lo;
        let sum2 = (sum1 >> 64) + part2_hi + part3_mid;
        let sum3 = (sum2 >> 64) + part3_hi;

        [sum1 as u64, sum2 as u64, sum3 as u64]
    }
}

static CRT: LazyLock<CRT<P1, P2, P3>> = LazyLock::new(|| CRT::<P1, P2, P3>::new());

// The CRT's limbs for a coefficient given by its remainders mod the primes, each carried as a
// convolution of that size leaves it: for the tests.
#[cfg(test)]
pub(crate) fn crt_limbs(rem: [u64; 3], sizes: [usize; 3]) -> [u64; 3] {
    fn carried<P: NTTPrime>(rem: u64, n: usize) -> u64 {
        (Montgomery::<P>::to(rem) * Montgomery::to(n as u64)).val
    }
    CRT.scaled(sizes[0], sizes[1], sizes[2]).limbs(
        carried::<P1>(rem[0], sizes[0]),
        carried::<P2>(rem[1], sizes[1]),
        carried::<P3>(rem[2], sizes[2]),
    )
}

#[inline]
fn absorb_overflow(out_tail: &mut [u64], overflow: u64) -> u64 {
    if let Some((carry_limb, rest)) = out_tail.split_first_mut() {
        *carry_limb = overflow;
        rest.fill(0);
        0
    } else {
        overflow
    }
}

// n1/n2/n3 are the declared transform sizes the residues are scaled by; the
// res slices may be shorter (clamped to a static buffer) as long as they cover
// out_len.
fn ntt_accumulate(
    res1: &mut [u64],
    res2: &mut [u64],
    res3: &mut [u64],
    out: &mut [u64],
    out_len: usize,
    n1: usize,
    n2: usize,
    n3: usize,
) -> u64 {
    let crt = CRT.scaled(n1, n2, n3);
    for ((r1, r2), r3) in res1[..out_len]
        .iter_mut()
        .zip(&mut res2[..out_len])
        .zip(&mut res3[..out_len])
    {
        crt.crt(r1, r2, r3);
    }
    ntt_sum_limbs(res1, res2, res3, out)
}

// The coefficients' limbs (ScaledCrt::crt: res1 the low ones, res3 the high) summed into out, each
// coefficient a limb past the one before. Returns what passes out's top.
fn ntt_sum_limbs(res1: &[u64], res2: &[u64], res3: &[u64], out: &mut [u64]) -> u64 {
    let len1 = res1.len().min(out.len());
    out[..len1].copy_from_slice(&res1[..len1]);
    let len2 = res2.len().min(out.len().saturating_sub(1));
    let of1 = if len2 == 0 {
        0
    } else {
        add_buf(&mut out[1..], &res2[..len2]) as u64
    };
    let len3 = res3.len().min(out.len().saturating_sub(2));
    let of2 = if len3 == 0 {
        0
    } else {
        add_buf(&mut out[2..], &res3[..len3]) as u64
    };

    let res2_carry = out
        .len()
        .checked_sub(1)
        .and_then(|i| res2.get(i))
        .copied()
        .unwrap_or(0);
    let res3_carry = out
        .len()
        .checked_sub(2)
        .and_then(|i| res3.get(i))
        .copied()
        .unwrap_or(0);
    res2_carry + res3_carry + of1 + of2
}

fn ntt_log_prime_search(
    init: usize,
    target: usize,
    primes: &[usize],
    max_exps: &[usize],
) -> Option<usize> {
    debug_assert_eq!(primes.len(), max_exps.len());
    if init >= target {
        return Some(init);
    }

    let Some((&p, rest_primes)) = primes.split_first() else {
        return None;
    };

    let (&max_exp, rest_exps) = max_exps.split_first().unwrap();
    let mut best: Option<usize> = None;
    let mut val = init;
    for exp in 0..=max_exp {
        let cur = ntt_log_prime_search(val, target, rest_primes, rest_exps);
        best = match (best, cur) {
            (Some(b), Some(c)) => Some(b.min(c)),
            (b, c) => b.or(c),
        };
        if best == Some(target) {
            return best;
        }
        if exp < max_exp {
            match val.checked_mul(p) {
                Some(next) if best.map_or(true, |b| next < b) => val = next,
                _ => break,
            }
        }
    }

    best
}

pub(crate) fn find_ntt_size<P: NTTPrime>(n: usize) -> usize {
    ntt_log_prime_search(1, n, &NTT_RADIX, &P::EXP).expect("Input Is too large for NTT")
}

// The three primes' transform sizes for n coefficients.
fn ntt_sizes(n: usize) -> [usize; 3] {
    [
        find_ntt_size::<P1>(n),
        find_ntt_size::<P2>(n),
        find_ntt_size::<P3>(n),
    ]
}

pub fn find_max_ntt_size(n: usize) -> usize {
    ntt_sizes(n).into_iter().max().unwrap()
}

pub fn ntt_entry_dyn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    ntt_dyn(a, Some(b), out)
}

// a b, or a's square with no b, on the three primes, for nonempty operands.
fn ntt_dyn(a: &[u64], b: Option<&[u64]>, out: &mut [u64]) -> u64 {
    let out_len = a.len() + b.unwrap_or(a).len() - 1;
    assert!(
        out.len() >= out_len,
        "out is not large enough for multiplication"
    );
    let [n1, n2, n3] = ntt_sizes(out_len);
    let mut guard = DynScratch::acquire();
    let [res1, res2, res3] = guard.get_splits([n1, n2, n3]);
    dyn_convolutions(
        a,
        b,
        [&mut *res1, &mut *res2, &mut *res3],
        out_len > k::mul::ntt_par_conv(),
    );
    let (out_core, out_tail) = out.split_at_mut(out_len);
    let overflow = ntt_accumulate(res1, res2, res3, out_core, out_len, n1, n2, n3);
    absorb_overflow(out_tail, overflow)
}

pub(crate) fn acc_convolution<P: NTTPrime, F>(a_buf: &[u64], b_buf: &[u64], res: &mut [u64], op: F)
where
    F: Fn(u64, u64) -> Montgomery<P>,
{
    let mont_res: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    for (i, &a) in a_buf.iter().enumerate() {
        for (j, &b) in b_buf.iter().enumerate() {
            mont_res[i + j] += op(a, b);
        }
    }
}

// ntt_entry_dyn on stack scratch.
pub fn ntt_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    if long.is_empty() || short.is_empty() {
        return 0;
    }
    ntt_static::<N>(long, Some(short), out)
}

// ntt_dyn on stack scratch, schoolbook where its guards don't hold the transforms.
fn ntt_static<const N: usize>(a: &[u64], b: Option<&[u64]>, out: &mut [u64]) -> u64 {
    let out_len = a.len() + b.unwrap_or(a).len() - 1;
    assert!(
        out_len <= N && out.len() >= out_len,
        "inputs exceed static capacity"
    );
    let sizes @ [n1, n2, n3] = ntt_sizes(out_len);
    let (out_core, out_tail) = out.split_at_mut(out_len);
    if !static_ntt_fits::<N>(sizes) {
        let top = match b {
            Some(b) => mul_buf(a, b, out_core),
            None => sqr_buf(a, out_core),
        };
        return absorb_overflow(out_tail, top);
    }
    let mut res = NttScratch::<N>::new();
    // SAFETY: each convolution writes all of its residue buffer.
    let [res1, res2, res3] = unsafe { res.get_splits(sizes) };
    static_convolutions::<N>(
        a,
        b,
        [&mut *res1, &mut *res2, &mut *res3],
        out_len > k::mul::ntt_par_conv(),
    );
    let overflow = ntt_accumulate(res1, res2, res3, out_core, out_len, n1, n2, n3);
    absorb_overflow(out_tail, overflow)
}

//END NTT MULTIPLICATION

pub fn fft_cost(l: usize, s: usize) -> f64 {
    let sum = (l + s) as f64;
    sum * sum.ln()
}

pub fn chunking_karatsuba_cost(l: usize, s: usize) -> f64 {
    const LOG_2_3: f64 = 1.584962501;
    let s_pow = (s as f64).powf(LOG_2_3 - 1.0);
    (l as f64) * s_pow
}

pub fn karatsuba_cost(l: usize, s: usize) -> f64 {
    const LOG_2_3: f64 = 1.584962501;
    let l_pow = (l as f64).powf(LOG_2_3);
    let sum_pow = ((l - s) as f64).powf(LOG_2_3);
    l_pow - sum_pow
}

pub fn is_karatsuba(l: usize, s: usize, chunk: f64, reg: f64) -> bool {
    let fft_cost = fft_cost(l, s);
    let half = (l + 1) / 2;
    if s <= half {
        chunking_karatsuba_cost(l, s) < chunk * fft_cost
    } else {
        karatsuba_cost(l, s) < reg * fft_cost
    }
}

// The work of an l x s product in schoolbook limb products, following mul_static's tiers, for
// the static series nodes' cost model (dynamic nodes price products by `MulEq`). Each tier's scale comes
// from the crossover that selects it, where both sides cost the same: Karatsuba's cost is
// scaled to l s at the school boundary (c^(2 - log2 3) for is_school's cutoff c), and the
// transform's is is_karatsuba's ratio times fft_cost. A two-limb short side counts four
// limb products a limb, as mul_prim2's 128-bit carries cost about four mul_prim passes.
// Only Karatsuba and above call libm.
pub fn mul_work(l: usize, s: usize) -> f64 {
    let (l, s) = if l >= s { (l, s) } else { (s, l) };
    if s <= 2 {
        return (l * s * s) as f64;
    }
    // Its own boundary, the formula its tiers are scaled at, not `mul.kara`: with the table's
    // boundary elsewhere the scaling below would jump. mul_ns replaces all of this.
    if is_school_at(l, s, k::mul::chunking_karatsuba(), k::mul::karatsuba()) {
        return l as f64 * s as f64;
    }
    const SCALE: f64 = 2.0 - 1.584962501;
    let (kara, cut, ratio) = if s <= (l + 1) / 2 {
        (
            chunking_karatsuba_cost(l, s),
            k::mul::chunking_karatsuba() as f64,
            k::mul::ntt_chunking_karatsuba(),
        )
    } else {
        (
            karatsuba_cost(l, s),
            k::mul::karatsuba(),
            k::mul::ntt_karatsuba(),
        )
    };
    cut.powf(SCALE) * kara.min(ratio * fft_cost(l, s))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MulDynDispatch {
    Prim,
    Prim2,
    School,
    Karatsuba,
    FFT,
    NTT,
}

// The static product dispatch's knobs (invariants 6 and 7): the schoolbook boundary and
// is_karatsuba's ratios against the NTT, read once per call. (Dynamic products compare fitted
// equations instead: MulEq.)
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MulKnobs {
    // mul.kara: the schoolbook tier.
    pub kara: &'static crate::tuning::table::Table2,
    pub chunk_ratio: f64,
    pub kara_ratio: f64,
}

impl MulKnobs {
    pub fn static_read() -> Self {
        MulKnobs {
            kara: k::mul::kara(),
            chunk_ratio: k::mul::ntt_chunking_karatsuba(),
            kara_ratio: k::mul::ntt_karatsuba(),
        }
    }
}

/// The fitted runtime equations of the dynamic product entries (docs/tuning_system.md, decision
/// 8): each algorithm's time in ns, in its theoretical form with constants fitted to its own
/// timings by `cargo tune` (knobs `mul.kara_rec_*`, `mul.chunk_rec_*`, `mul.fft_*`). Read once
/// per call.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MulEq {
    /// mul_buf: scale l s + shift, as [scale, shift].
    pub school: [f64; 2],
    /// karatsuba_entry_dyn with s above half of l: scale karatsuba_cost(l, s) + school l s, as
    /// [scale, school]. The first term is Karatsuba's theoretical work, l^e - (l - s)^e at
    /// e = log2 3, and the second schoolbook's, which the recursion's leaves still do: a weight
    /// and not a fitted exponent, so the equation is linear in its constants like every other.
    pub kara: [f64; 2],
    /// karatsuba_entry_dyn with s at most half of l (chunking): scale chunking_karatsuba_cost(l, s)
    /// + school l s, the first term l s^(e - 1) at e = log2 3.
    pub chunk: [f64; 2],
    /// fft_entry: ns per unit of rho(o) N log2 N at its transform size N.
    pub fft: f64,
}

// The forms above are what the timings need (`cargo tune tune --analyze`): schoolbook's term a
// row, recursive Karatsuba's a limb and the FFT's a point, and their shifts, either solved
// negative or didn't lower the error on shapes held out.

impl MulEq {
    pub fn read() -> Self {
        MulEq {
            school: [k::mul::school_scale(), k::mul::school_shift()],
            kara: [k::mul::kara_rec_scale(), k::mul::kara_rec_school()],
            chunk: [k::mul::chunk_rec_scale(), k::mul::chunk_rec_school()],
            fft: k::mul::fft_scale(),
        }
    }

    /// Schoolbook's predicted ns for l x s, l >= s.
    pub fn school_ns(&self, l: usize, s: usize) -> f64 {
        let [a, c] = self.school;
        a * l as f64 * s as f64 + c
    }

    /// mul_dyn's predicted ns for an l x s product, either order: the schoolbook equation where
    /// `kara` (mul.kara's table) keeps schoolbook, else the cheaper of Karatsuba's and the FFT's,
    /// as its dispatch chooses. Other algorithms' equations are built on it (division's).
    pub fn mul_ns(&self, l: usize, s: usize, kara: &crate::tuning::table::Table2) -> f64 {
        let (l, s) = if l >= s { (l, s) } else { (s, l) };
        if s == 0 {
            0.0
        } else if s <= 2 || school_at(kara, l, s) {
            self.school_ns(l, s)
        } else {
            self.kara_ns(l, s).min(self.fft_ns(l, s))
        }
    }

    /// Recursive Karatsuba's predicted ns for l x s, l >= s.
    pub fn kara_ns(&self, l: usize, s: usize) -> f64 {
        let (lf, sf) = (l as f64, s as f64);
        let ([a, q], work) = if s > (l + 1) / 2 {
            (self.kara, karatsuba_cost(l, s))
        } else {
            (self.chunk, chunking_karatsuba_cost(l, s))
        };
        a * work + q * lf * sf
    }

    /// The FFT's predicted ns for l x s, at the transform size it really uses.
    pub fn fft_ns(&self, l: usize, s: usize) -> f64 {
        self.fft_ns_at(fft_mul_size(l, s))
    }

    /// The FFT's predicted ns at transform size n: a product's, or a middle product's
    /// (`fft_mid_size`), which runs the same three transforms.
    pub fn fft_ns_at(&self, n: usize) -> f64 {
        self.fft * fft_transform_work(n)
    }
}

/// The limb products hi_mul_buf makes for a window of l limbs of an l x s product (2 <= s <= l):
/// every column of the window, and the two guard columns below it, which carry into it. The
/// s - 3 columns below those, (s - 2)(s - 3) / 2 products, are the triangle it skips. (For a
/// short side past the window the kernels read only its top l limbs' worth: s = l.)
pub fn hi_window_products(l: f64, s: f64) -> f64 {
    l * s - (s - 2.0) * (s - 3.0) / 2.0
}

/// The limb products hi_mul_buf makes for an la x lb product read from its limb `from` up: every
/// column from two under it, its guard columns. `hi_window_products(l, s)` is this at
/// `from` = s - 1, an l x s product's window of l limbs.
pub fn hi_products(la: usize, lb: usize, from: usize) -> f64 {
    // Less its lowest m columns': the pairs i < la, j < lb with i + j < m.
    let m = from.saturating_sub(2);
    let below = |x: usize| x as f64 * (x as f64 + 1.0) / 2.0;
    let low = below(m) - below(m.saturating_sub(la)) - below(m.saturating_sub(lb))
        + below(m.saturating_sub(la + lb));
    (la * lb) as f64 - low
}

/// The multiplications hi_sqr_buf makes for an n-limb square read from its limb `from` up: of
/// each column's limb products, the ones off the diagonal once (they are doubled), and the
/// square on the diagonal that a column of even index has.
pub fn hi_sqr_products(n: usize, from: usize) -> f64 {
    let low = from.saturating_sub(2);
    let squares = n.saturating_sub(low.div_ceil(2)) as f64;
    (hi_products(n, n, from) + squares) / 2.0
}

/// The fitted runtime equation of `hi_mul_buf`, the high product of windows within
/// `mul.dyn_partial_mul` limbs (knobs `mul.hi_rows_*` and `mul.hi_cols_*`: a kernel's price
/// belongs to the kernel). Its two kernels do
/// the same `hi_window_products` and differ in what their fixed cost attaches to: the rows
/// kernel takes a pass a limb of the shorter operand, the columns kernel a column a limb of the
/// window. Read once per decision by what prices a high product (the series' equations).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HiEq {
    /// hi_mul_buf_by_rows: scale W + row s + shift, as [scale, row, shift].
    pub rows: [f64; 3],
    /// hi_mul_buf_cols: scale W + col l + shift, as [scale, col, shift].
    pub cols: [f64; 3],
    /// `mul.hi_mul_row`: windows of up to this many limbs go by columns.
    pub row: f64,
}

impl HiEq {
    pub fn read() -> Self {
        HiEq {
            rows: [
                k::mul::hi_rows_scale(),
                k::mul::hi_rows_row(),
                k::mul::hi_rows_shift(),
            ],
            cols: [
                k::mul::hi_cols_scale(),
                k::mul::hi_cols_col(),
                k::mul::hi_cols_shift(),
            ],
            row: k::mul::hi_mul_row() as f64,
        }
    }

    /// Whether a window of l limbs (a mean over several, so not whole) goes by rows.
    pub fn by_rows(&self, l: f64) -> bool {
        l > self.row
    }

    /// hi_mul_buf's predicted ns for a window of l limbs by an operand of s (clipped to the
    /// window).
    pub fn ns(&self, l: f64, s: f64) -> f64 {
        let s = s.min(l);
        let (rows, w) = (self.by_rows(l), hi_window_products(l, s));
        let [a, b, c] = if rows { self.rows } else { self.cols };
        a * w + b * if rows { s } else { l } + c
    }

    /// `ns` as a polynomial in the window, [q2, q1, q0] of q2 l^2 + q1 l + q0, for the kernel
    /// `rows` names and an operand of x limbs that the window holds `whole`, or that is clipped
    /// to it (s = l): what a sum over many windows is taken from in closed form.
    pub fn poly(&self, rows: bool, whole: bool, x: f64) -> [f64; 3] {
        let [a, b, c] = if rows { self.rows } else { self.cols };
        if !whole {
            // W = l^2 - (l - 2)(l - 3) / 2, and the term a row or a column is in l either way.
            return [a / 2.0, 2.5 * a + b, c - 3.0 * a];
        }
        let cut = (x - 2.0) * (x - 3.0) / 2.0;
        if rows {
            [0.0, a * x, b * x + c - a * cut]
        } else {
            [0.0, a * x + b, c - a * cut]
        }
    }
}

// mul_dyn's choice for l >= s. The table decides small products before the equations are read
// (constants in a normal build, eleven live values in a tune build).
pub fn dyn_dispatch(l: usize, s: usize) -> MulDynDispatch {
    match dyn_small_dispatch(l, s, k::mul::kara()) {
        Some(alg) => alg,
        None => dyn_large_dispatch(l, s, &MulEq::read()),
    }
}

// mul_dyn's choice at explicit knobs (invariant 6): `kara` is mul.kara's table.
pub fn dyn_dispatch_at(
    l: usize,
    s: usize,
    kara: &crate::tuning::table::Table2,
    eq: &MulEq,
) -> MulDynDispatch {
    dyn_small_dispatch(l, s, kara).unwrap_or_else(|| dyn_large_dispatch(l, s, eq))
}

// The single-limb, two-limb and schoolbook tiers, or None past the table's schoolbook boundary.
fn dyn_small_dispatch(
    l: usize,
    s: usize,
    kara: &crate::tuning::table::Table2,
) -> Option<MulDynDispatch> {
    if s == 1 {
        Some(MulDynDispatch::Prim)
    } else if s == 2 {
        Some(MulDynDispatch::Prim2)
    } else if school_at(kara, l, s) {
        Some(MulDynDispatch::School)
    } else {
        None
    }
}

// Past the schoolbook boundary: recursive Karatsuba or the transform, whichever fitted equation
// predicts less time (the user's rule for a decision with two inputs: fitted runtime equations
// compared per call). The FFT's equation is evaluated at the transform size it really uses, so
// the choice follows its size steps, which one ratio over (l, s) could not: on the M1 the
// equations lose 0.0-0.2% of measured time against the ratios' 0.2-0.7%, and 0-7% at worst
// against 8-18%. Past the FFT's limit the NTT takes the transform's place, decided by the same
// comparison (the FFT's equation at the size it would use: there is no fitted NTT equation), as
// a very unbalanced product still belongs to chunking Karatsuba there.
fn dyn_large_dispatch(l: usize, s: usize, eq: &MulEq) -> MulDynDispatch {
    dyn_large_priced(l, s, eq).0
}

// dyn_large_dispatch with the ns it compared: the choice, and the lesser of the two equations,
// which is `MulEq::mul_ns` there. For a price that follows the choice (the batch dispatcher's),
// at one evaluation of the equations.
#[inline(always)]
fn dyn_large_priced(l: usize, s: usize, eq: &MulEq) -> (MulDynDispatch, f64) {
    let (kara, fft) = (eq.kara_ns(l, s), eq.fft_ns(l, s));
    let alg = if kara < fft {
        MulDynDispatch::Karatsuba
    } else if (l + s - 1) <= FFT_16BIT_CUTOFF {
        MulDynDispatch::FFT
    } else {
        MulDynDispatch::NTT
    };
    (alg, kara.min(fft))
}

pub fn mul_dyn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let out_len = a.len() + b.len() - 1;
    debug_assert!(
        out.len() >= out_len,
        "out is not large enough for multiplication"
    );
    let (long, short) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let out_core = &mut out[..out_len];
    let alg = dyn_dispatch(long.len(), short.len());
    let overflow = match alg {
        MulDynDispatch::Prim => {
            out_core[..long.len()].copy_from_slice(long);
            mul_prim(out_core, short[0])
        }
        MulDynDispatch::Prim2 => {
            out_core[..long.len()].copy_from_slice(long);
            out_core[long.len()] = 0;
            mul_prim2(out_core, combine_u64(short[0], short[1])) as u64
        }
        MulDynDispatch::School => mul_buf(long, short, out_core),
        MulDynDispatch::Karatsuba => karatsuba_entry_dyn(long, short, out_core),
        MulDynDispatch::FFT => fft_entry(long, short, out_core),
        MulDynDispatch::NTT => ntt_entry_dyn(long, short, out_core),
    };
    // Debug builds check every NTT product by its residues mod the NTT primes (linear); FFT
    // products check themselves in fft_entry and redo a mismatch.
    #[cfg(debug_assertions)]
    if matches!(alg, MulDynDispatch::NTT) {
        assert_eq!(
            Residues::of_with_top(out_core, overflow),
            Residues::of(long).mul(Residues::of(short)),
            "mul_dyn: the {}x{} NTT product fails its residue check",
            long.len(),
            short.len()
        );
    }
    if out.len() > out_len {
        out[out_len] = overflow;
        out[out_len + 1..].fill(0);
        0
    } else {
        overflow
    }
}

pub fn mul_vec(a: &[u64], b: &[u64]) -> (Vec<u64>, u64) {
    if a.is_empty() || b.is_empty() {
        return (Vec::new(), 0);
    }
    let mut out = vec![0; a.len() + b.len() - 1];
    let of = mul_dyn(a, b, &mut out);
    (out, of)
}

enum StaticDispatch {
    Prim,
    Prim2,
    School,
    Karatsuba,
    NTT,
}

// mul_static's choice for l >= s at explicit knobs (invariant 6).
fn static_dispatch_at(l: usize, s: usize, kn: &MulKnobs) -> StaticDispatch {
    if s == 1 {
        StaticDispatch::Prim
    } else if s == 2 {
        StaticDispatch::Prim2
    } else if school_at(kn.kara, l, s) {
        StaticDispatch::School
    } else if is_karatsuba(l, s, kn.chunk_ratio, kn.kara_ratio) {
        StaticDispatch::Karatsuba
    } else {
        StaticDispatch::NTT
    }
}

pub fn mul_static<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let out_len = a.len() + b.len() - 1;
    debug_assert!(
        out_len <= out.len(),
        "out is not large enough for multiplication"
    );
    let (long, short) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let out_core = &mut out[..out_len];
    let overflow = match static_dispatch_at(long.len(), short.len(), &MulKnobs::static_read()) {
        StaticDispatch::Prim => {
            out_core[..long.len()].copy_from_slice(long);
            mul_prim(out_core, short[0])
        }
        StaticDispatch::Prim2 => {
            out_core[..long.len()].copy_from_slice(long);
            out_core[long.len()] = 0;
            mul_prim2(out_core, combine_u64(short[0], short[1])) as u64
        }
        StaticDispatch::School => mul_buf(long, short, out_core),
        StaticDispatch::Karatsuba => karatsuba_entry_static::<N>(long, short, out_core),
        StaticDispatch::NTT => ntt_entry_static::<N>(long, short, out_core),
    };
    if out.len() > out_len {
        out[out_len] = overflow;
        out[out_len + 1..].fill(0);
        0
    } else {
        overflow
    }
}

pub fn mul_arr<const N: usize>(a: &[u64], b: &[u64]) -> ([u64; N], u64) {
    let mut out = [0; N];
    let of = mul_static::<N>(a, b, &mut out);
    (out, of)
}

//SQUARE MULTIPLICATION
// Simple hierarchy School < Karatsuba < FFT < NTT. These are optimized algorithms specifically
// for squaring buffers. They all have constant factor speed ups.
// School -> 50%
// Karatsuba -> 40% - 50%
// FTT -> 33%
// NTT -> 33%

// acc2:acc1:acc0 += 2 * s2:s1:s0.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
fn add_twice(s: [u64; 3], acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    unsafe {
        asm!(
            "add {acc0}, {s0}",
            "adc {acc1}, {s1}",
            "adc {acc2}, {s2}",
            "add {acc0}, {s0}",
            "adc {acc1}, {s1}",
            "adc {acc2}, {s2}",
            s0 = in(reg) s[0],
            s1 = in(reg) s[1],
            s2 = in(reg) s[2],
            acc0 = inout(reg) *acc0,
            acc1 = inout(reg) *acc1,
            acc2 = inout(reg) *acc2,
            options(nostack, nomem),
        )
    };
}

#[cfg(target_arch = "aarch64")]
#[inline(always)]
fn add_twice(s: [u64; 3], acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    unsafe {
        asm!(
            "adds {acc0}, {acc0}, {s0}",
            "adcs {acc1}, {acc1}, {s1}",
            "adc {acc2}, {acc2}, {s2}",
            "adds {acc0}, {acc0}, {s0}",
            "adcs {acc1}, {acc1}, {s1}",
            "adc {acc2}, {acc2}, {s2}",
            s0 = in(reg) s[0],
            s1 = in(reg) s[1],
            s2 = in(reg) s[2],
            acc0 = inout(reg) *acc0,
            acc1 = inout(reg) *acc1,
            acc2 = inout(reg) *acc2,
            options(nostack, nomem),
        )
    };
}

#[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
#[inline(always)]
fn add_twice(s: [u64; 3], acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    let lo = (*acc1 as u128) << 64 | *acc0 as u128;
    let (lo, carry) = lo.overflowing_add(((s[1] as u128) << 64 | s[0] as u128) << 1);
    *acc0 = lo as u64;
    *acc1 = (lo >> 64) as u64;
    *acc2 += (s[2] << 1 | s[1] >> 63) + carry as u64;
}

fn sqr_elem(buf: &[u64], n: usize, acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) -> u64 {
    // Off-diagonal products once, doubled, then the diagonal square (even n). The
    // column stays below n B^2 + B^2 < B^3.
    let mi = n.saturating_sub(buf.len() - 1);
    let mf = ((n + 1) / 2).min(buf.len());
    if mi < mf {
        let (mut s0, mut s1, mut s2) = (0, 0, 0);
        unsafe {
            let p = buf.as_ptr();
            mul_col(p.add(mi), p.add(n - mi), mf - mi, &mut s0, &mut s1, &mut s2);
        }
        add_twice([s0, s1, s2], acc0, acc1, acc2);
    }
    if n % 2 == 0 && n / 2 < buf.len() {
        unsafe {
            let d = *buf.get_unchecked(n / 2);
            mul_asm(d, d, acc0, acc1, acc2);
        }
    }
    let out = *acc0;
    *acc0 = *acc1;
    *acc1 = *acc2;
    *acc2 = 0;
    return out;
}

// out = 2 out + bit + Σ x[k]² B^(2k) for out.len() == 2 x.len() - 1, returning the
// limb that belongs at out[out.len()].
#[inline(always)]
fn double_add_sqr_diag(x: &[u64], out: &mut [u64], mut bit: u64) -> u64 {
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

#[inline(always)]
fn sqr_buf_rows<K: Rows>(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    let len = 2 * n - 1;
    // The rows rely on this, so it is checked in release builds too.
    assert!(
        out.len() >= len,
        "out is not large enough for multiplication"
    );

    // The off-diagonal half by rows, as in mul_buf: row i adds buf[i] * buf[i + 1..]
    // into out[2i + 1..] and stores its top limb at out[n + i]. Then double it and
    // add the squares.
    out[0] = 0;
    if n > 1 {
        out[n] = unsafe { K::set(buf[0], &buf[1..], &mut out[1..]) };
    }
    for i in 1..n - 1 {
        out[n + i] = unsafe { K::add(buf[i], &buf[i + 1..], &mut out[2 * i + 1..]) };
    }
    let top = double_add_sqr_diag(buf, &mut out[..len], 0);
    if out.len() > len {
        out[len] = top;
        out[len + 1..].fill(0);
        return 0;
    }
    top
}

rows_dispatch!(pub fn sqr_buf(buf: &[u64], out: &mut [u64]) -> u64 = sqr_buf_rows);

//KARATSUBA SQUARE

// pub(crate) so the tuner can time one level (a forced entry, docs/tuning_system.md).
pub(crate) fn karatsuba_sqr_core(
    buf: &[u64],
    half: usize,
    out: &mut [u64],
    cross: &mut [u64],
    scratch: &mut [u64],
) -> u64 {
    let (x0, x1) = buf.split_at(half);
    {
        let sum = &mut out[..=half];
        sum[..half].copy_from_slice(x0);
        let mut sum_len = half;
        if add_buf(&mut sum[..half], x1) {
            sum[half] = 1;
            sum_len += 1;
        }

        karatsuba_sqr_mul(&sum[..sum_len], cross, scratch);
    }
    out.fill(0);
    let (z0, z2) = out.split_at_mut(2 * half);
    karatsuba_sqr_mul(x0, z0, scratch);
    let mut overflow = karatsuba_sqr_mul(x1, z2, scratch);
    let z2_len = buf_len(z2);
    sub_buf(cross, z0);
    sub_buf(cross, &z2[..z2_len]);
    if overflow > 0 {
        sub_buf(&mut cross[z2.len()..], &[overflow]);
    }
    if add_buf(&mut out[half..], &cross) {
        overflow += 1;
    }

    return overflow;
}

fn karatsuba_sqr_mul(buf: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
    if buf.len() <= k::mul::karatsuba_sqr() {
        return sqr_buf(buf, out);
    }
    let half = (buf.len() + 1) / 2;
    let (cross, rest) = scratch.split_at_mut(2 * half + 1);
    karatsuba_sqr_core(buf, half, out, cross, rest)
}

pub fn find_karatsuba_sqr_scratch_sz(n: usize) -> usize {
    if n <= k::mul::karatsuba_sqr() {
        return 0;
    }
    let half = (n + 1) / 2;
    (2 * half + 1) + find_karatsuba_sqr_scratch_sz(half + 1)
}

// One Karatsuba level at the top, as karatsuba_sqr_entry_static takes, at any
// buf.len() from 6 (at 3 and 5 the cross term is a limb wider than out[half..]).
pub fn karatsuba_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    let half = (buf.len() + 1) / 2;
    let mut scratch_guard = DynScratch::acquire();
    let scratch = scratch_guard.get(2 * half + 1 + find_karatsuba_sqr_scratch_sz(half + 1));
    let (cross, rest) = scratch.split_at_mut(2 * half + 1);
    karatsuba_sqr_core(buf, half, out, cross, rest)
}

// karatsuba_sqr_entry_dyn on stack scratch. A square that fits N limbs asks for N plus about three
// limbs a level; one that asks for more than the guard holds (out of contract) is schoolbook.
pub fn karatsuba_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    type Scratch<const N: usize> = StaticScratch<N, 1, 192>;
    let half = (buf.len() + 1) / 2;
    let cross_sz = 2 * half + 1;
    let scratch_sz = cross_sz + find_karatsuba_sqr_scratch_sz(half + 1);
    if scratch_sz > Scratch::<N>::LEN {
        return sqr_buf(buf, out);
    }
    let mut scratch = Scratch::<N>::new();
    // SAFETY: karatsuba_sqr_core writes each scratch limb it reads, as the pooled scratch needs.
    let (cross, rest) = unsafe { scratch.get(scratch_sz) }.split_at_mut(cross_sz);
    karatsuba_sqr_core(buf, half, out, cross, rest)
}

//FFT SQUARE

// The pairs k..m/2 of sqr_recombine, one at a time.
#[inline]
fn sqr_recombine_pairs(x: &mut [Complex<f64>], m: usize, tw: &[Complex<f64>], from: usize) {
    for k in from..m / 2 {
        let (e, o) = separate(x[k], x[m - k]);
        let (a, b) = separate(e, tw[k] * o.conj());
        let s = (a + b) * (a - b);
        let t = e * o;
        x[k] = Complex::new(s.re - t.im, s.im + t.re).scale(2.0);
        x[m - k] = Complex::new(s.re + t.im, t.re - s.im).scale(2.0);
    }
}

// sqr_recombine_pairs two pairs at a time, as recombine_pairs_aarch.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn sqr_recombine_pairs_aarch(
    x: &mut [Complex<f64>],
    m: usize,
    tw: &[Complex<f64>],
) -> usize {
    debug_assert!(tw.len() >= m / 2 && x.len() >= m);
    let p = x.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    // The scalar loop's halvings are left out, and the powers of two they would have taken come off
    // s and t at the end: scaling by them is exact, so the rounding doesn't change.
    let eighth = vdupq_n_f64(0.125);
    let half = vdupq_n_f64(0.5);
    let mut k = 1;
    while k + 1 < m / 2 {
        let (xr, xi) = load_complex2(p.add(2 * k));
        let (yr, yi) = load_complex2_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex2(t.add(2 * k));
        // (e, o) = separate(x[k], x[m - k]), both doubled
        let er = vaddq_f64(xr, yr);
        let ei = vsubq_f64(xi, yi);
        let or = vaddq_f64(xi, yi);
        let oi = vsubq_f64(yr, xr);
        // v = tw[k] * o.conj(), doubled
        let vr = vfmaq_f64(vmulq_f64(wr, or), wi, oi);
        let vi = vfmsq_f64(vmulq_f64(wi, or), wr, oi);
        // (a, b) = separate(e, v), times 4
        let ar = vaddq_f64(er, vr);
        let ai = vsubq_f64(ei, vi);
        let br = vaddq_f64(ei, vi);
        let bi = vsubq_f64(vr, er);
        // s = (a + b) * (a - b), times 16, and t = e * o, times 4
        let (pr, pi) = (vaddq_f64(ar, br), vaddq_f64(ai, bi));
        let (qr, qi) = (vsubq_f64(ar, br), vsubq_f64(ai, bi));
        let sr = vfmsq_f64(vmulq_f64(pr, qr), pi, qi);
        let si = vfmaq_f64(vmulq_f64(pr, qi), pi, qr);
        let tr = vfmsq_f64(vmulq_f64(er, or), ei, oi);
        let ti = vfmaq_f64(vmulq_f64(er, oi), ei, or);
        // The output is 2 (s + i t) and its conjugate pair's.
        let (sr, si) = (vmulq_f64(sr, eighth), vmulq_f64(si, eighth));
        let (tr, ti) = (vmulq_f64(tr, half), vmulq_f64(ti, half));
        store_complex2(p.add(2 * k), vsubq_f64(sr, ti), vaddq_f64(si, tr));
        store_complex2_rev(p.add(2 * (m - k)), vaddq_f64(sr, ti), vsubq_f64(tr, si));
        k += 2;
    }
    k
}

// sqr_recombine_pairs four pairs at a time, as recombine_pairs_x86: unfused and in the scalar
// loop's order (its halvings where the scalar loop has them, not gathered up as NEON's are), so the
// two agree exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn sqr_recombine_pairs_x86(x: &mut [Complex<f64>], m: usize, tw: &[Complex<f64>]) -> usize {
    debug_assert!(tw.len() >= m / 2 && x.len() >= m);
    let p = x.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    let (half, two) = (_mm256_set1_pd(0.5), _mm256_set1_pd(2.0));
    let mut k = 1;
    while k + 3 < m / 2 {
        let (xr, xi) = load_complex4(p.add(2 * k));
        let (yr, yi) = load_complex4_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex4(t.add(2 * k));
        // (e, o) = separate(x[k], x[m - k])
        let er = _mm256_mul_pd(_mm256_add_pd(xr, yr), half);
        let ei = _mm256_mul_pd(_mm256_sub_pd(xi, yi), half);
        let or = _mm256_mul_pd(_mm256_add_pd(xi, yi), half);
        let oi = _mm256_mul_pd(_mm256_sub_pd(yr, xr), half);
        // v = tw[k] * o.conj()
        let vr = _mm256_add_pd(_mm256_mul_pd(wr, or), _mm256_mul_pd(wi, oi));
        let vi = _mm256_sub_pd(_mm256_mul_pd(wi, or), _mm256_mul_pd(wr, oi));
        // (a, b) = separate(e, v)
        let ar = _mm256_mul_pd(_mm256_add_pd(er, vr), half);
        let ai = _mm256_mul_pd(_mm256_sub_pd(ei, vi), half);
        let br = _mm256_mul_pd(_mm256_add_pd(ei, vi), half);
        let bi = _mm256_mul_pd(_mm256_sub_pd(vr, er), half);
        // s = (a + b) * (a - b)
        let (pr, pi) = (_mm256_add_pd(ar, br), _mm256_add_pd(ai, bi));
        let (qr, qi) = (_mm256_sub_pd(ar, br), _mm256_sub_pd(ai, bi));
        let sr = _mm256_sub_pd(_mm256_mul_pd(pr, qr), _mm256_mul_pd(pi, qi));
        let si = _mm256_add_pd(_mm256_mul_pd(pr, qi), _mm256_mul_pd(pi, qr));
        // t = e * o
        let tr = _mm256_sub_pd(_mm256_mul_pd(er, or), _mm256_mul_pd(ei, oi));
        let ti = _mm256_add_pd(_mm256_mul_pd(er, oi), _mm256_mul_pd(ei, or));
        store_complex4(
            p.add(2 * k),
            _mm256_mul_pd(_mm256_sub_pd(sr, ti), two),
            _mm256_mul_pd(_mm256_add_pd(si, tr), two),
        );
        store_complex4_rev(
            p.add(2 * (m - k)),
            _mm256_mul_pd(_mm256_add_pd(sr, ti), two),
            _mm256_mul_pd(_mm256_sub_pd(tr, si), two),
        );
        k += 4;
    }
    k
}

// The two terms with no conjugate pair: no pair reads or writes them.
#[inline(always)]
fn sqr_recombine_ends(x: &mut [Complex<f64>], m: usize) {
    let Complex::<f64> { re, im } = x[0];
    x[0] = Complex::new(re * re + im * im, 2.0 * re * im);
    x[m / 2] = Complex::new(
        (x[m / 2].re + x[m / 2].im) * (x[m / 2].re - x[m / 2].im),
        2.0 * x[m / 2].re * x[m / 2].im,
    );
}

pub(crate) fn sqr_recombine(x: &mut [Complex<f64>], m: usize, tw: &[Complex<f64>]) {
    sqr_recombine_ends(x, m);
    let from = simd_pairs!(sqr_recombine_pairs_aarch, sqr_recombine_pairs_x86; x, m, tw);
    sqr_recombine_pairs(x, m, tw, from);
}

// sqr_recombine on its scalar loops alone, for the tests.
#[cfg(test)]
pub(crate) fn sqr_recombine_standard(x: &mut [Complex<f64>], m: usize, tw: &[Complex<f64>]) {
    sqr_recombine_ends(x, m);
    sqr_recombine_pairs(x, m, tw, 1);
}

fn fft_sqr_core(
    x: &mut [Complex<f64>],
    fwd: &dyn Fft<f64>,
    bwd: &dyn Fft<f64>,
    tw: &[Complex<f64>],
    fft_scratch: &mut [Complex<f64>],
) -> f64 {
    let m = x.len();
    fwd.process_with_scratch(x, fft_scratch);
    sqr_recombine(x, m, tw);
    bwd.process_with_scratch(x, fft_scratch);
    scale_and_round(x, m as f64)
}

/// buf² into `out` by the 16-bit FFT, redone on the NTT ([`ntt_sqr_entry_dyn`]) when the fold check
/// trips or the result fails the residue check, as [`fft_entry`] does.
pub fn fft_sqr_entry(buf: &[u64], out: &mut [u64]) -> u64 {
    fft_sqr_entry_checked(buf, out, true)
}

// fft_sqr_entry with the fold check optional, as fft_entry_checked.
pub(crate) fn fft_sqr_entry_checked(buf: &[u64], out: &mut [u64], fold: bool) -> u64 {
    if let Some(overflow) = fft_sqr_entry_impl(buf, out, fold).0 {
        if !FFT_RESIDUES || {
            let r = Residues::of(buf);
            Residues::of_with_top(out, overflow) == r.mul(r)
        } {
            return overflow;
        }
        note_residue_reroute();
    }
    note_reroute();
    ntt_sqr_entry_dyn(&buf[..buf_len(buf)], out)
}

/// [`fft_sqr_entry`] without any check, returning the call's rounding beside the FFT's own result.
/// For the precision probe and the tests.
#[doc(hidden)]
pub fn fft_sqr_entry_raw(buf: &[u64], out: &mut [u64]) -> (u64, FftRounding) {
    let (overflow, rounding) = fft_sqr_entry_impl(buf, out, false);
    (overflow.expect("the raw entry never trips"), rounding)
}

fn fft_sqr_entry_impl(buf: &[u64], out: &mut [u64], checked: bool) -> (Option<u64>, FftRounding) {
    let len = buf_len(buf);
    if len == 0 {
        out.fill(0);
        return (Some(0), FftRounding::default());
    }

    let buf = &buf[..len];
    let out_len = 2 * len - 1;
    debug_assert!(
        out.len() >= out_len,
        "out is not large enough for multiplication"
    );
    let (out_core, out_tail) = out.split_at_mut(out_len);
    let bit_len = bit16_length(buf.len(), buf.last().copied().unwrap());
    let n = find_fft_size(2 * bit_len - 1);
    if checked && n > FFT_SQR_MAX_SIZE {
        return (None, FftRounding::default());
    }
    let m = n / 2;
    let (overflow, rounding) =
        fft_sqr_coefs(buf, m, false, checked, |x| fft_accumulate(x, out_core));
    (
        overflow.map(|overflow| absorb_overflow(out_tail, overflow)),
        rounding,
    )
}

// WRAPPED SQUARE (mod B^m - 1)

/// The smallest m >= `min` whose cyclic square mod B^m - 1 runs on an FFT of exactly 4m 16-bit
/// digits: m = o * 2^a with o in {1, 3, 5, 7, 9}, since every FFT size is 4 times one (GMP's
/// mpn_mulmod_bnm1_next_size). Any m >= min serves a caller that only needs the modulus to pass
/// a bound, so rounding up to this size lets the transform wrap at exactly B^m.
pub fn bnm1_size(min: usize) -> usize {
    find_fft_size(4 * min.max(1)) / 4
}

/// Whether [`sqr_mod_bnm1_dyn`] squares an `a_len`-limb operand mod B^m − 1 by the cyclic FFT
/// (above `mul.sqr_bnm1_fft` limbs, with 4m an FFT size of at most its dispatch limit,
/// `FFT_BNM1_16BIT_CUTOFF` modulus limbs), rather than by `sqr_dyn` and a fold.
pub fn bnm1_fft(a_len: usize, m: usize) -> bool {
    bnm1_fft_at(a_len, m, k::mul::sqr_bnm1_fft())
}

// bnm1_fft at an explicit `mul.sqr_bnm1_fft` (invariant 6).
pub fn bnm1_fft_at(a_len: usize, m: usize, cutoff: usize) -> bool {
    a_len > cutoff && m <= FFT_BNM1_16BIT_CUTOFF && find_fft_size(4 * m) == 4 * m
}

// a^2 mod B^m - 1, canonical, m = out.len(), for nonzero a with a.len() <= m and 4m an FFT size.
// It is fft_sqr_entry without the zero padding: a length-4m cyclic convolution of 16-bit digits is
// the square mod 2^(64m) - 1. When the fold check trips it is redone as the NTT's full square,
// folded (not through sqr_dyn, whose FFT square would round about as badly). There is no residue
// check: the primes don't divide B^m − 1. Public (hidden) for benches/probes/fft_precision.rs.
#[doc(hidden)]
pub fn fft_sqr_mod_bnm1(a: &[u64], out: &mut [u64]) {
    if fft_sqr_mod_bnm1_impl(a, out, true).0 {
        return;
    }
    note_reroute();
    let mut scratch = DynScratch::acquire();
    let full = scratch.get(2 * a.len());
    let top = ntt_sqr_entry_dyn(a, &mut full[..2 * a.len() - 1]);
    full[2 * a.len() - 1] = top;
    fold_mod_bnm1(full, out);
}

/// [`fft_sqr_mod_bnm1`] without the fold check's redo, returning the call's rounding. For the
/// precision probe and the tests.
#[doc(hidden)]
pub fn fft_sqr_mod_bnm1_raw(a: &[u64], out: &mut [u64]) -> FftRounding {
    fft_sqr_mod_bnm1_impl(a, out, false).1
}

// Whether the cyclic square was written (false: `checked` and its rounding tripped, out
// untouched), and its rounding.
fn fft_sqr_mod_bnm1_impl(a: &[u64], out: &mut [u64], checked: bool) -> (bool, FftRounding) {
    let n = 4 * out.len();
    debug_assert_eq!(find_fft_size(n), n, "4m must be an FFT size");
    debug_assert!(!a.is_empty() && a.len() <= out.len());
    if checked && n > FFT_BNM1_MAX_SIZE {
        return (false, FftRounding::default());
    }
    let half = n / 2;
    // All n coefficients land in exactly m limbs; the signed carry out of the top (below 2^35 in
    // magnitude, as each coefficient is below 2^50) counts multiples of B^m, which is 1.
    let (carry, rounding) =
        fft_sqr_coefs(a, half, true, checked, |x| fft_accumulate_signed(x, out));
    let Some(carry) = carry else {
        return (false, rounding);
    };
    // The carry is far below B^m, so its wrap can't carry again.
    if carry >= 0 {
        if add_prim(out, carry as u64) {
            inc_buf(out);
        }
    } else if sub_prim(out, carry.unsigned_abs() as u64) {
        dec_buf(out);
    }
    canon_mod_bnm1(out);
    (true, rounding)
}

/// Computes a² mod (B^m − 1), m = `out.len()`, `B = 2^64`, as the canonical residue in
/// [0, B^m − 1). Requires a's trimmed length to be at most m. When [`bnm1_fft`] allows (m from
/// [`bnm1_size`], at most `FFT_BNM1_16BIT_CUTOFF`, and a above `mul.sqr_bnm1_fft` limbs)
/// it is one cyclic FFT square, half the transform of a full square of a; otherwise it squares a
/// with `sqr_dyn` and folds the product.
pub fn sqr_mod_bnm1_dyn(a: &[u64], out: &mut [u64]) {
    let a = &a[..buf_len(a)];
    assert!(a.len() <= out.len(), "a must fit the modulus's m limbs");
    if a.is_empty() {
        out.fill(0);
        return;
    }
    if bnm1_fft(a.len(), out.len()) {
        fft_sqr_mod_bnm1(a, out);
    } else {
        let mut guard = DynScratch::acquire();
        let square = guard.get(2 * a.len());
        sqr_dyn(a, square);
        fold_mod_bnm1(square, out);
    }
}

//NTT SQUARE

fn ntt_sqr_convolution<P: NTTPrime>(
    buf: &[u64],
    res: &mut [u64],
    tw: &impl NTTTwidles<P>,
    ntt_scratch: &mut [u64],
) {
    res[..buf.len()].copy_from_slice(buf);
    res[buf.len()..].fill(0);
    let mont_res: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    for elem in mont_res.iter_mut().take(buf.len()) {
        elem.to_mut();
    }
    let mont_scratch: &mut [Montgomery<P>] = unsafe { std::mem::transmute(ntt_scratch) };

    ntt::<P, NTTForward>(mont_res, 1, tw, mont_scratch);

    for elem in mont_res.iter_mut() {
        *elem *= *elem;
    }

    ntt::<P, NTTBackward>(mont_res, 1, tw, mont_scratch);
}

pub fn ntt_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    ntt_dyn(buf, None, out)
}

// ntt_sqr_entry_dyn on stack scratch.
pub fn ntt_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    ntt_static::<N>(buf, None, out)
}

//END NTT SQUARE

enum DynSqrDispatch {
    School,
    Karatsuba,
    FFT,
    NTT,
}

// sqr_dyn's choice at explicit `mul.karatsuba_sqr` and `mul.fft_sqr` (invariant 6).
fn dyn_sqr_dispatch_at(n: usize, kara: usize, fft: usize) -> DynSqrDispatch {
    if n <= kara {
        DynSqrDispatch::School
    } else if n <= fft {
        DynSqrDispatch::Karatsuba
    } else if n <= FFT_SQR_16BIT_CUTOFF {
        DynSqrDispatch::FFT
    } else {
        DynSqrDispatch::NTT
    }
}

pub fn sqr_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let out_len = 2 * buf.len() - 1;
    assert!(
        out_len <= out.len(),
        "out is not large enough for multiplication"
    );
    let (out_core, out_tail) = out.split_at_mut(out_len);
    let alg = dyn_sqr_dispatch_at(buf.len(), k::mul::karatsuba_sqr(), k::mul::fft_sqr());
    let overflow = match alg {
        DynSqrDispatch::School => sqr_buf(buf, out_core),
        DynSqrDispatch::Karatsuba => karatsuba_sqr_entry_dyn(buf, out_core),
        DynSqrDispatch::FFT => fft_sqr_entry(buf, out_core),
        DynSqrDispatch::NTT => ntt_sqr_entry_dyn(buf, out_core),
    };
    // Debug builds check every NTT square by its residues mod the NTT primes (linear); FFT squares
    // check themselves in fft_sqr_entry and redo a mismatch.
    #[cfg(debug_assertions)]
    if matches!(alg, DynSqrDispatch::NTT) {
        let r = Residues::of(buf);
        assert_eq!(
            Residues::of_with_top(out_core, overflow),
            r.mul(r),
            "sqr_dyn: the {}-limb NTT square fails its residue check",
            buf.len()
        );
    }
    absorb_overflow(out_tail, overflow)
}

pub fn sqr_vec(buf: &[u64]) -> (Vec<u64>, u64) {
    if buf.is_empty() {
        return (Vec::new(), 0);
    }
    let mut out = vec![0; 2 * buf.len() - 1];
    let of = sqr_dyn(buf, &mut out);
    (out, of)
}

enum StaticSqrDispatch {
    School,
    Karatsubaa,
    NTT,
}

// sqr_static's choice at explicit `mul.karatsuba_sqr` and `mul.static_ntt_sqr` (invariant 6).
fn static_sqr_dispatch_at(n: usize, kara: usize, ntt: usize) -> StaticSqrDispatch {
    if n <= kara {
        StaticSqrDispatch::School
    } else if n <= ntt {
        StaticSqrDispatch::Karatsubaa
    } else {
        StaticSqrDispatch::NTT
    }
}

pub fn sqr_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let out_len = 2 * buf.len() - 1;
    debug_assert!(
        out_len <= N,
        "multiplication exceeds static capacity N: {N}"
    );
    debug_assert!(
        out_len <= out.len(),
        "out is not large enough for multiplication"
    );
    let (out_core, out_tail) = out.split_at_mut(out_len);
    let knobs = (k::mul::karatsuba_sqr(), k::mul::static_ntt_sqr());
    let overflow = match static_sqr_dispatch_at(buf.len(), knobs.0, knobs.1) {
        StaticSqrDispatch::School => sqr_buf(buf, out_core),
        StaticSqrDispatch::Karatsubaa => karatsuba_sqr_entry_static::<N>(buf, out_core),
        StaticSqrDispatch::NTT => ntt_sqr_entry_static::<N>(buf, out_core),
    };
    absorb_overflow(out_tail, overflow)
}

pub fn sqr_arr<const N: usize>(buf: &[u64]) -> ([u64; N], u64) {
    let mut out = [0; N];
    let of = sqr_static::<N>(buf, &mut out);
    (out, of)
}

// HIGH MULTIPLICATION
// Gets only the top part of a multiplication, only optimized for small inputs asymptotically same
// computation as a full product other then truncating inputs dynamically.

// Operand limbs kept below the window when truncating: two keep the carry error
// within one ulp, as hi_mul_buf's (with none it is a whole low limb).
pub(crate) const HI_MUL_GUARD_LIMBS: usize = 2;

// (guard, core): x's top `core` limbs and up to `guard` limbs below them.
fn hi_guard_split(x: &[u64], core: usize, guard: usize) -> (&[u64], &[u64]) {
    let core_start = x.len().saturating_sub(core);
    let guard_start = core_start.saturating_sub(guard);
    (&x[guard_start..core_start], &x[core_start..])
}

// The window below the top limb of full = (a_t B^|a_g| + a_g)(b_t B^|b_g| + b_g),
// returning the top limb; `core` writes a_t * b_t into full's top. The guard terms
// are linear add_mul passes, so the core product keeps its unguarded size (one
// limb past a transform size can cost up to 2x).
fn hi_guarded_window(
    full: &mut [u64],
    (a_g, a_t): (&[u64], &[u64]),
    (b_g, b_t): (&[u64], &[u64]),
    out: &mut [u64],
    core: impl FnOnce(&mut [u64]),
) -> u64 {
    let low = a_g.len() + b_g.len();
    core(&mut full[low..]);
    full[..low].fill(0);
    for (j, &limb) in b_g.iter().enumerate() {
        let carry = add_mul(&mut full[a_g.len() + j..], a_t, limb);
        debug_assert_eq!(carry, 0);
    }
    for (i, &limb) in a_g.iter().enumerate() {
        let carry = add_mul(&mut full[b_g.len() + i..], b_t, limb);
        debug_assert_eq!(carry, 0);
        let carry = add_mul(&mut full[i..], b_g, limb);
        debug_assert_eq!(carry, 0);
    }
    let n = full.len();
    out.copy_from_slice(&full[n - 1 - out.len()..n - 1]);
    full[n - 1]
}

// The static guard, clamped so the split paths' low buffers (out_len + 2 guard - 1
// limbs) fit N. With operands of at most N limbs, the windows from N - 1 are exact.
fn hi_mul_static_guard<const N: usize>(out_len: usize) -> usize {
    ((N + 1).saturating_sub(out_len) / 2).min(HI_MUL_GUARD_LIMBS)
}

// Adds acc0 + acc1 B, the guard columns' carry into a non-empty window, to out and
// its top limb, returning the new top.
fn add_guard_carry(out: &mut [u64], mut top: u64, acc0: u64, acc1: u64) -> u64 {
    top += add_prim(out, acc0) as u64;
    if out.len() > 1 {
        top += add_prim(&mut out[1..], acc1) as u64;
    } else {
        top += acc1;
    }
    top
}

#[inline(always)]
fn hi_mul_buf_rows<K: Rows>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let d = (a.len() + b.len() - 1).saturating_sub(out.len());
    if d == 0 {
        return mul_buf_rows::<K>(a, b, out);
    }
    let (a, b) = if a.len() > b.len() { (a, b) } else { (b, a) };

    // The two columns below the window give the carry into it.
    let (mut acc0, mut acc1, mut acc2) = (0, 0, 0);
    if d >= 2 {
        mul_elem(a, b, d - 2, &mut acc0, &mut acc1, &mut acc2);
    }
    mul_elem(a, b, d - 1, &mut acc0, &mut acc1, &mut acc2);
    if out.is_empty() {
        return acc0;
    }

    // Row i adds b[i] * a[j] for every column i + j >= d and stores its top limb
    // at out[i + a.len() - d], as in mul_buf; the first row writes its span.
    let first = (d + 1).saturating_sub(a.len());
    let mut top = unsafe { K::set(b[first], &a[d - first..], out) };
    for i in first + 1..b.len() {
        out[i - 1 + a.len() - d] = top;
        let j0 = d.saturating_sub(i);
        top = unsafe { K::add(b[i], &a[j0..], &mut out[i + j0 - d..]) };
    }
    add_guard_carry(out, top, acc0, acc1)
}

// The window by columns: the two guard columns, then one column per limb.
pub fn hi_mul_buf_cols(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let d = (a.len() + b.len() - 1).saturating_sub(out.len());
    if d == 0 {
        return mul_buf(a, b, out);
    }
    let (mut acc0, mut acc1, mut acc2) = (0, 0, 0);
    if d >= 2 {
        mul_elem(a, b, d - 2, &mut acc0, &mut acc1, &mut acc2);
    }
    mul_elem(a, b, d - 1, &mut acc0, &mut acc1, &mut acc2);
    for (n, o) in (d..).zip(out.iter_mut()) {
        *o = mul_elem(a, b, n, &mut acc0, &mut acc1, &mut acc2);
    }
    acc0
}

pub fn hi_mul_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    // Narrow windows give short rows, whose per-row cost loses to columns.
    if out.len() <= k::mul::hi_mul_row() {
        return hi_mul_buf_cols(a, b, out);
    }
    hi_mul_buf_by_rows(a, b, out)
}

// hi_mul_buf by rows at any width (benchmarks compare it with columns).
rows_dispatch!(
    pub fn hi_mul_buf_by_rows(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 = hi_mul_buf_rows
);

// A high product's algorithm (invariant 6): the whole product when it fits out, else hi_*_buf
// for windows of up to `cutoff` limbs (`mul.<dyn|static>_partial_<mul|sqr>`) and the guarded
// product of the operands' top limbs above.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum HiAlg {
    Full,
    School,
    Guarded,
}

pub fn hi_alg(full_len: usize, out_len: usize, cutoff: usize) -> HiAlg {
    if full_len <= out_len {
        HiAlg::Full
    } else if out_len <= cutoff {
        HiAlg::School
    } else {
        HiAlg::Guarded
    }
}

pub fn hi_mul_dyn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    match hi_alg(a.len() + b.len() - 1, out.len(), k::mul::dyn_partial_mul()) {
        HiAlg::Full => mul_dyn(a, b, out),
        HiAlg::School => hi_mul_buf(a, b, out),
        HiAlg::Guarded => hi_mul_guarded_dyn(a, b, out),
    }
}

// hi_mul_dyn's window from the product of the operands' guarded top limbs, for a
// product wider than out (benchmarks call it directly).
pub fn hi_mul_guarded_dyn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let ((a_g, a_t), (b_g, b_t)) = (
        hi_guard_split(a, out.len(), HI_MUL_GUARD_LIMBS),
        hi_guard_split(b, out.len(), HI_MUL_GUARD_LIMBS),
    );
    let full_len = a_g.len() + a_t.len() + b_g.len() + b_t.len();
    let mut scratch = DynScratch::acquire();
    hi_guarded_window(scratch.get(full_len), (a_g, a_t), (b_g, b_t), out, |p| {
        mul_dyn(a_t, b_t, p);
    })
}

pub fn hi_mul_static<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    debug_assert!(a.len() <= N);
    debug_assert!(b.len() <= N);
    debug_assert!(
        out.len() <= N,
        "out is to large for static parameter N: {N}"
    );
    match hi_alg(
        a.len() + b.len() - 1,
        out.len(),
        k::mul::static_partial_mul(),
    ) {
        HiAlg::Full => mul_static::<N>(a, b, out),
        HiAlg::School => hi_mul_buf(a, b, out),
        HiAlg::Guarded => hi_mul_guarded_static::<N>(a, b, out),
    }
}

// hi_mul_static's counterpart of hi_mul_guarded_dyn.
pub fn hi_mul_guarded_static<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let out_len = out.len();
    let guard = hi_mul_static_guard::<N>(out_len);
    let ((a_g, a_t), (b_g, b_t)) = (
        hi_guard_split(a, out_len, guard),
        hi_guard_split(b, out_len, guard),
    );
    let full_len = a_g.len() + a_t.len() + b_g.len() + b_t.len();
    if full_len <= N {
        let mut full = StaticScratch::<N>::new();
        // SAFETY: the window writes full's top by the core product and zeroes the rest.
        let full = unsafe { full.get(full_len) };
        return hi_guarded_window(full, (a_g, a_t), (b_g, b_t), out, |p| {
            mul_static::<N>(a_t, b_t, p);
        });
    }

    // Too wide for one N-limb product: the same window from split sub-products.
    let trunc_a = &a[a.len() - a_g.len() - a_t.len()..];
    let trunc_b = &b[b.len() - b_g.len() - b_t.len()..];

    let (long, short) = if trunc_a.len() > trunc_b.len() {
        (trunc_a, trunc_b)
    } else {
        (trunc_b, trunc_a)
    };

    let k = out_len + 1;
    let beta_min = k.saturating_sub(long.len()).max(1);
    let beta_max = short.len().min(k - 1);
    let beta_pref = k / 2;
    let beta = beta_pref.clamp(beta_min, beta_max);
    let alpha = k - beta;
    let l_split_idx = long.len() - alpha;
    let s_split_idx = short.len() - beta;
    let (l0, l1) = long.split_at(l_split_idx);
    let (s0, s1) = short.split_at(s_split_idx);

    let mut of = mul_static::<N>(l1, s1, out);
    let mut low_carry = 0u64;
    let low_len = l0.len() + s0.len();
    debug_assert!(low_len <= N);
    // The low product, and the cross products one after the other.
    let mut scratch = StaticScratch::<N, 2>::new();
    // SAFETY: low is written just below; each cross product writes tmp to its length first.
    let [low, tmp] = unsafe { scratch.rows() };
    let low = &mut low[..low_len];

    if !l0.is_empty() && !s0.is_empty() {
        let low_of = mul_static::<N>(l0, s0, low);
        debug_assert_eq!(low_of, 0);
    } else {
        // No low product: the cross terms' carries add into zero.
        low.fill(0);
    }

    if !l0.is_empty() {
        let tmp1_len = l0.len() + s1.len() - 1;
        let tmp1 = &mut tmp[..tmp1_len];
        let tmp1_of = mul_static::<N>(l0, s1, tmp1);

        low_carry += add_buf(&mut low[s0.len()..], &tmp1[..l0.len()]) as u64;
        of += add_buf(out, &tmp1[l0.len()..]) as u64;
        of += add_prim(&mut out[tmp1_len - l0.len()..], tmp1_of) as u64;
    }

    if !s0.is_empty() {
        // Like tmp1, keep the top limb out of the buffer: l1 * s0 can have
        // N + 1 limbs when out_len == N.
        let tmp2_len = l1.len() + s0.len() - 1;
        let tmp2 = &mut tmp[..tmp2_len];
        let tmp2_of = mul_static::<N>(l1, s0, tmp2);

        low_carry += add_buf(&mut low[l0.len()..], &tmp2[..s0.len()]) as u64;
        of += add_buf(out, &tmp2[s0.len()..]) as u64;
        of += add_prim(&mut out[tmp2_len - s0.len()..], tmp2_of) as u64;
    }

    of += add_prim(out, low_carry) as u64;

    return of;
}

// HIGH SQUARING

#[inline(always)]
fn hi_sqr_buf_rows<K: Rows>(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    let d = (2 * n - 1).saturating_sub(out.len());
    if d == 0 {
        return sqr_buf_rows::<K>(buf, out);
    }

    // The two columns below the window give the carry into it.
    let (mut acc0, mut acc1, mut acc2) = (0, 0, 0);
    if d >= 2 {
        sqr_elem(buf, d - 2, &mut acc0, &mut acc1, &mut acc2);
    }
    sqr_elem(buf, d - 1, &mut acc0, &mut acc1, &mut acc2);
    if out.is_empty() {
        return acc0;
    }

    // The off-diagonal half's window: row i adds buf[i] * buf[j] for j > i and
    // i + j >= d and stores its top limb at out[i + n - d]; the first row writes
    // its span, and with no rows the window is just out[0].
    let first = (d + 1).saturating_sub(n);
    if first + 1 < n {
        out[first + n - d] = unsafe { K::set(buf[first], &buf[d - first..], out) };
    } else {
        out[0] = 0;
    }
    for i in first + 1..n - 1 {
        let j0 = (i + 1).max(d.saturating_sub(i));
        out[i + n - d] = unsafe { K::add(buf[i], &buf[j0..], &mut out[i + j0 - d..]) };
    }

    // Double it and add the squares from column d up; for odd d, column d - 1's
    // square is already in the guard, so out[0] is only doubled.
    let i0 = (d + 1) / 2;
    let q0 = 2 * i0 - d;
    let mut bit = 0;
    if q0 == 1 {
        bit = out[0] >> 63;
        out[0] <<= 1;
    }
    let top = double_add_sqr_diag(&buf[i0..], &mut out[q0..], bit);
    add_guard_carry(out, top, acc0, acc1)
}

// The window by columns: the two guard columns, then one column per limb.
pub fn hi_sqr_buf_cols(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let d = (2 * buf.len() - 1).saturating_sub(out.len());
    if d == 0 {
        return sqr_buf(buf, out);
    }
    let (mut acc0, mut acc1, mut acc2) = (0, 0, 0);
    if d >= 2 {
        sqr_elem(buf, d - 2, &mut acc0, &mut acc1, &mut acc2);
    }
    sqr_elem(buf, d - 1, &mut acc0, &mut acc1, &mut acc2);
    for (n, o) in (d..).zip(out.iter_mut()) {
        *o = sqr_elem(buf, n, &mut acc0, &mut acc1, &mut acc2);
    }
    acc0
}

pub fn hi_sqr_buf(buf: &[u64], out: &mut [u64]) -> u64 {
    // Narrow windows give short rows, whose per-row cost loses to columns.
    if out.len() <= k::mul::hi_sqr_row() {
        return hi_sqr_buf_cols(buf, out);
    }
    hi_sqr_buf_by_rows(buf, out)
}

// hi_sqr_buf by rows at any width (benchmarks compare it with columns).
rows_dispatch!(
    pub fn hi_sqr_buf_by_rows(buf: &[u64], out: &mut [u64]) -> u64 = hi_sqr_buf_rows
);

pub fn hi_sqr_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    match hi_alg(2 * buf.len() - 1, out.len(), k::mul::dyn_partial_sqr()) {
        HiAlg::Full => sqr_dyn(buf, out),
        HiAlg::School => hi_sqr_buf(buf, out),
        HiAlg::Guarded => hi_sqr_guarded_dyn(buf, out),
    }
}

// hi_sqr_dyn's counterpart of hi_mul_guarded_dyn.
pub fn hi_sqr_guarded_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    let (x_g, x_t) = hi_guard_split(buf, out.len(), HI_MUL_GUARD_LIMBS);
    let mut scratch = DynScratch::acquire();
    let full = scratch.get(2 * (x_g.len() + x_t.len()));
    hi_guarded_window(full, (x_g, x_t), (x_g, x_t), out, |p| {
        sqr_dyn(x_t, p);
    })
}

pub fn hi_sqr_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    debug_assert!(buf.len() <= N);
    debug_assert!(
        out.len() <= N,
        "out is to large for static parameter N: {N}"
    );
    match hi_alg(2 * buf.len() - 1, out.len(), k::mul::static_partial_sqr()) {
        HiAlg::Full => sqr_static::<N>(buf, out),
        HiAlg::School => hi_sqr_buf(buf, out),
        HiAlg::Guarded => hi_sqr_guarded_static::<N>(buf, out),
    }
}

// hi_sqr_static's counterpart of hi_mul_guarded_dyn.
pub fn hi_sqr_guarded_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    let out_len = out.len();
    let (x_g, x_t) = hi_guard_split(buf, out_len, hi_mul_static_guard::<N>(out_len));
    let full_len = 2 * (x_g.len() + x_t.len());
    if full_len <= N {
        let mut full = StaticScratch::<N>::new();
        // SAFETY: the window writes full's top by the core square and zeroes the rest.
        let full = unsafe { full.get(full_len) };
        return hi_guarded_window(full, (x_g, x_t), (x_g, x_t), out, |p| {
            sqr_static::<N>(x_t, p);
        });
    }

    // Too wide for one N-limb square: the same window from split sub-products.
    let trunc_buf = &buf[buf.len() - x_g.len() - x_t.len()..];
    let tmp_len = 2 * trunc_buf.len() - 1;

    let h = (out_len + 1) / 2;
    let (x0, x1) = trunc_buf.split_at(trunc_buf.len() - h);

    let hi_ofs = out.len() + 1 - 2 * h;
    let d = tmp_len - out_len;
    debug_assert_eq!(2 * x0.len() - hi_ofs, d);

    out[..hi_ofs].fill(0);
    let mut of = sqr_static::<N>(x1, &mut out[hi_ofs..]);

    // x0's square to d limbs (d is its length or one more), and the cross product.
    let mut scratch = StaticScratch::<N, 2>::new();
    // SAFETY: the square and its top limb write low[..d], the product cross[..cross_len].
    let [low, cross] = unsafe { scratch.rows() };
    let x0_sqr_len = 2 * x0.len() - 1;
    let x0_sqr_of = sqr_static::<N>(x0, &mut low[..x0_sqr_len]);
    let x0_high = if x0_sqr_len < d {
        low[x0_sqr_len] = x0_sqr_of;
        0
    } else {
        x0_sqr_of
    };

    let cross_len = x0.len() + x1.len() - 1;
    let mut cross_of = mul_static::<N>(x0, x1, &mut cross[..cross_len]);
    let shl_of = shl_buf(&mut cross[..cross_len], 1);
    let cross_of_hi = cross_of >> 63;
    cross_of = (cross_of << 1) | shl_of;

    let cross_start = d - x0.len();
    let mut low_carry = 0u64;
    if cross_start > 0 {
        low_carry += add_buf(&mut low[x0.len()..d], &cross[..cross_start]) as u64;
    }

    of += add_prim(out, x0_high) as u64;
    of += add_prim(out, low_carry) as u64;
    if cross_start < cross_len {
        let cross_high_len = cross_len - cross_start;
        of += add_buf(out, &cross[cross_start..cross_len]) as u64;
        of += add_prim(&mut out[cross_high_len..], cross_of) as u64;
        of += add_prim(&mut out[cross_high_len + 1..], cross_of_hi) as u64;
    } else {
        of += add_prim(out, cross_of) as u64;
        of += add_prim(&mut out[1..], cross_of_hi) as u64;
    }

    return of;
}

//MIDDLE MULTIPLICATION
// Gets n middle limbs from a (2n-1) x n product.
// n: [0..n-1] x 2n-1: [0..2n-2] -> 3n-2: [0..3n-3] -> [n-1..2n-2]

#[inline]
fn debug_assert_mid_mul_operands(long: &[u64], short: &[u64]) {
    debug_assert!(!short.is_empty(), "short must not be empty");
    debug_assert_eq!(
        long.len(),
        short.len().saturating_mul(2).saturating_sub(1),
        "long must be exactly 2*short-1 limbs for middle product"
    );
}

#[inline]
fn debug_assert_mid_mul_shape(long: &[u64], short: &[u64], out: &[u64]) {
    debug_assert_mid_mul_operands(long, short);
    debug_assert_eq!(
        out.len(),
        short.len(),
        "size of out must be the same size as short"
    );
}

#[inline]
fn mul_column_parts(a: &[u64], b: &[u64], n: usize) -> (u64, u64, u64) {
    let (mut acc0, mut acc1, mut acc2) = (0, 0, 0);
    let out = mul_elem(a, b, n, &mut acc0, &mut acc1, &mut acc2);
    (out, acc0, acc1)
}

pub fn middle_correction(long: &[u64], short: &[u64]) -> (u64, u64) {
    debug_assert_mid_mul_operands(long, short);
    let n = short.len();
    if n < 2 {
        return (0, 0);
    }
    let (_, acc0, acc1) = mul_column_parts(long, short, n - 2);
    return (acc0, acc1);
}

pub fn mid_mul_buf(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    let (mut acc0, mut acc1) = middle_correction(long, short);
    let mut acc2: u64 = 0;
    let n = short.len();
    for (i, elem) in ((n - 1)..=(2 * n - 2)).zip(out) {
        *elem = mul_elem(long, short, i, &mut acc0, &mut acc1, &mut acc2);
    }
    return (acc0, acc1);
}

#[inline]
fn add_mid_overflow(of: &mut (u64, u64), carry: bool) {
    if carry {
        let (lo, hi_carry) = of.0.overflowing_add(1);
        of.0 = lo;
        of.1 = of.1.wrapping_add(hi_carry as u64);
    }
}

fn fft_accumulate_mid(
    x: &[Complex<f64>],
    out: &mut [u64],
    next_col: (u64, u64),
    next_next_col_lo: u64,
) -> (u64, u64) {
    let coefs = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const f64, x.len() * 2) };
    let mut chunks = coefs.chunks_exact(4);
    let mut carry: i128 = 0;

    for elem in out.iter_mut() {
        *elem = fft_accumulate_limb(&mut chunks, &mut carry);
    }

    let next_limb = fft_accumulate_limb(&mut chunks, &mut carry);
    let next_next_limb = fft_accumulate_limb(&mut chunks, &mut carry);

    let (lo, carry_into_next) = next_limb.overflowing_sub(next_col.0);
    let hi = next_next_limb
        .wrapping_sub(next_next_col_lo)
        .wrapping_sub(next_col.1)
        .wrapping_sub(carry_into_next as u64);
    (lo, hi)
}

/// The middle product long[2n-1] × short[n] → out[n] by the 16-bit FFT, redone on the NTT
/// ([`ntt_mid_mul_dyn`], within the same documented error) when the fold check fails. The check
/// covers every coefficient of the transform, not only the band it reads. There is no residue
/// check, as the band omits an unknown part of the product. The band holds the product's value to
/// about 2^34 units of its lowest limb in either sign, which can flip every limb of a run of zeros
/// or all ones, so compare two middle products by value.
pub fn fft_mid_mul(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    match fft_mid_mul_impl(long, short, out, true).0 {
        Some(of) => of,
        None => {
            note_reroute();
            ntt_mid_mul_dyn(long, short, out)
        }
    }
}

/// [`fft_mid_mul`] without the fold check's redo, returning the call's rounding beside the FFT's own
/// result. For the precision probe and the tests.
#[doc(hidden)]
pub fn fft_mid_mul_raw(long: &[u64], short: &[u64], out: &mut [u64]) -> ((u64, u64), FftRounding) {
    let (of, rounding) = fft_mid_mul_impl(long, short, out, false);
    (of.expect("the raw entry never trips"), rounding)
}

fn fft_mid_mul_impl(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    checked: bool,
) -> (Option<(u64, u64)>, FftRounding) {
    debug_assert_mid_mul_shape(long, short, out);
    let sz = short.len();
    // Inputs may carry zero top limbs (quotient-refinement operands are not
    // normalized); treating them as one 16-bit digit only over-sizes the fft.
    let (l_len, s_len, w) = (
        bit16_length(long.len(), long.last().copied().unwrap().max(1)),
        bit16_length(short.len(), short.last().copied().unwrap().max(1)),
        4,
    );
    let start_coef = (sz - 1) * w;
    let end_coef = (2 * sz + 1) * w;
    let n = find_fft_size((l_len + s_len - start_coef - 1).max(end_coef));
    if checked && n > FFT_MID_MAX_SIZE {
        return (None, FftRounding::default());
    }
    let (next_col_lo, next_col_hi, _) = mul_column_parts(long, short, 2 * sz - 1);
    let (next_next_col_lo, _, _) = mul_column_parts(long, short, 2 * sz);
    let next_col = (next_col_lo, next_col_hi);
    // Balanced coefficients below the band sum to under about 2^34 units of its lowest limb, in
    // either sign, so the band already holds the product's value and no column needs adding back.
    fft_mul_coefs(long, short, n, true, checked, |x| {
        fft_accumulate_mid(
            &x[start_coef / 2..end_coef / 2],
            out,
            next_col,
            next_next_col_lo,
        )
    })
}

// out[0] is coefficient lo = s - 1 of the convolution. It reads the coefficients
// from lo - 2 up, which no wrapped column may reach: every prime's transform
// covers at least 2s + 1 of them (mid_ntt_size).
fn ntt_mid_accumulate_scaled(
    res1: &mut [u64],
    res2: &mut [u64],
    res3: &mut [u64],
    out: &mut [u64], // len == s
    n1: usize,
    n2: usize,
    n3: usize,
) -> (u64, u64) {
    let crt = CRT.scaled(n1, n2, n3);

    let lo = out.len() - 1;
    let hi = lo + out.len();
    for i in lo - 2..hi {
        crt.crt(&mut res1[i], &mut res2[i], &mut res3[i]);
    }

    out.copy_from_slice(&res1[lo..hi]);
    let of1 = add_buf(out, &res2[lo - 1..hi - 1]) as u64;
    let of2 = add_buf(out, &res3[lo - 2..hi - 2]) as u64;

    let top = res2[hi - 1] as u128 + res3[hi - 2] as u128 + of1 as u128 + of2 as u128;
    (top as u64, res3[hi - 1].wrapping_add((top >> 64) as u64))
}

// A middle product's transform size for prime P. The product's columns run to 3s - 3
// and wrap past the size, so at 2s or less they land on the coefficients the
// accumulation reads below the band; the three primes pick different sizes, so the
// CRT would then combine residues that disagree.
pub(crate) fn mid_ntt_size<P: NTTPrime>(s: usize) -> usize {
    find_ntt_size::<P>(2 * s + 1)
}

pub fn ntt_mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    let sz = short.len();
    let n1 = mid_ntt_size::<P1>(sz);
    let n2 = mid_ntt_size::<P2>(sz);
    let n3 = mid_ntt_size::<P3>(sz);
    let mut scratch_gaurd = DynScratch::acquire();
    let [res1, res2, res3] = scratch_gaurd.get_splits([n1, n2, n3]);

    let par = 2 * sz - 1 > k::mul::ntt_par_conv();
    dyn_convolutions(long, Some(short), [&mut *res1, &mut *res2, &mut *res3], par);
    let mut of = ntt_mid_accumulate_scaled(res1, res2, res3, out, n1, n2, n3);
    let (c0, c1) = middle_correction(long, short);
    add_mid_overflow(&mut of, add_prim(out, c0));
    add_mid_overflow(&mut of, add_prim(&mut out[1..], c1));
    return of;
}

// ntt_mid_mul_dyn on stack scratch, for the shapes whose transforms fit it: a short operand to
// about N / 2 limbs, which covers a long one of N limbs and the few past N that Newton's divisor
// windows reach. Longer ones, and those too short for the two coefficients read below the band,
// are schoolbook.
pub fn ntt_mid_mul_static<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    debug_assert!(short.len() <= N);
    debug_assert!(out.len() <= N);

    let sz = short.len();
    let sizes @ [n1, n2, n3] = [
        mid_ntt_size::<P1>(sz),
        mid_ntt_size::<P2>(sz),
        mid_ntt_size::<P3>(sz),
    ];
    if sz < 3 || !static_ntt_fits::<N>(sizes) {
        return mid_mul_buf(long, short, out);
    }

    let mut res = NttScratch::<N>::new();
    // SAFETY: each convolution writes all of its residue buffer.
    let [res1, res2, res3] = unsafe { res.get_splits(sizes) };
    let par = 2 * sz - 1 > k::mul::ntt_par_conv();
    static_convolutions::<N>(long, Some(short), [&mut *res1, &mut *res2, &mut *res3], par);
    let mut of = ntt_mid_accumulate_scaled(res1, res2, res3, out, n1, n2, n3);
    let (c0, c1) = middle_correction(long, short);
    add_mid_overflow(&mut of, add_prim(out, c0));
    add_mid_overflow(&mut of, add_prim(&mut out[1..], c1));
    of
}

pub(crate) enum DynMidDispatch {
    School,
    FFT,
    NTT,
}

// mid_mul_dyn's choice for a short operand of n limbs at an explicit `mul.fft_mid` (invariant 6).
pub(crate) fn dyn_mid_dispatch_at(n: usize, fft_mid: usize) -> DynMidDispatch {
    return if n < fft_mid {
        DynMidDispatch::School
    } else if n <= FFT_MID_16BIT_CUTOFF {
        DynMidDispatch::FFT
    } else {
        DynMidDispatch::NTT
    };
}

pub fn mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    match dyn_mid_dispatch_at(short.len(), k::mul::fft_mid()) {
        DynMidDispatch::School => mid_mul_buf(long, short, out),
        DynMidDispatch::FFT => fft_mid_mul(long, short, out),
        DynMidDispatch::NTT => ntt_mid_mul_dyn(long, short, out),
    }
}

pub fn mid_mul_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    if static_mid_ntt(short.len(), k::mul::ntt_mid()) {
        ntt_mid_mul_static::<N>(long, short, out)
    } else {
        mid_mul_buf(long, short, out)
    }
}

// Whether mid_mul_static takes the NTT for a short operand of n limbs at an explicit `mul.ntt_mid`
// (invariant 6).
pub fn static_mid_ntt(n: usize, ntt_mid: usize) -> bool {
    n >= ntt_mid
}

// FAST EXPONENTIATION: integer powers by log(n) squarings.
// pow in binary is `1 r_{k-1} ... r_0`. reverse_pow packs those k rest bits in reverse (bit i
// holds r_{k-1-i}, the order powi_core takes them in by `& 1` then `>> 1`) under a sentinel 1 at
// bit k, so powi_core's `reverse_pow != 1` ends once all are consumed.
fn reverse_pow(pow: usize) -> usize {
    let k = pow.ilog2() as usize;
    if k == 0 {
        return 1;
    }
    let rest = pow - (1 << k);
    let reversed_rest = rest.reverse_bits() >> (usize::BITS as usize - k);
    reversed_rest | (1 << k)
}

pub fn powi_sz(buf: &[u64], pow: usize) -> (usize, usize) {
    if pow == 0 {
        // x^0 = 1 always needs exactly one limb, independent of buf's size.
        return (1, 1);
    }
    let len = buf_len(buf);
    if len == 0 {
        return (0, 0);
    }
    let bit_length = (len - 1) * 64 + buf[len - 1].ilog2() as usize;
    (
        bit_length.saturating_mul(pow).div_ceil(64),
        bit_length
            .saturating_add(1)
            .saturating_mul(pow)
            .div_ceil(64),
    )
}

// One square a rest-bit of reverse_pow, and a product by buf on a 1: a 0 bit swaps src and dst, a
// 1 bit keeps them. The running result is in `src` once the bits are consumed.
fn powi_core<'a>(
    buf: &[u64],
    mut reverse_pow: usize,
    mut src: &'a mut [u64],
    mut dst: &'a mut [u64],
    sqr: impl Fn(&[u64], &mut [u64]) -> u64,
    mul: impl Fn(&[u64], &[u64], &mut [u64]) -> u64,
) {
    while reverse_pow != 1 {
        sqr(&src[..buf_len(src)], dst);
        if reverse_pow & 1 == 1 {
            mul(&dst[..buf_len(dst)], buf, src);
        } else {
            std::mem::swap(&mut src, &mut dst);
        }
        reverse_pow >>= 1;
    }
}

pub fn powi_dyn_entry(buf: &[u64], pow: usize, out: &mut [u64]) {
    out.fill(0);
    if pow == 0 {
        assert!(!out.is_empty(), "output is not large enough for x^0");
        out[0] = 1;
        return;
    }
    let buf = &buf[..buf_len(buf)];
    if buf.is_empty() {
        return;
    }
    let reverse_pow = reverse_pow(pow);
    let mut scratch = DynScratch::acquire();
    let tmp = scratch.get(out.len());
    tmp.fill(0);
    // powi_*_core leaves the running result in its `src` argument once
    // reverse_pow's k rest-bits are consumed (each 0 bit swaps src/dst, each
    // 1 bit keeps the same src). The number of swaps is
    // k - rest.count_ones() = pow.ilog2() - (pow.count_ones() - 1), which is
    // even iff pow.ilog2() + pow.count_ones() is odd — that's when `out`
    // needs to start in the src slot for the result to land back in `out`.
    if (pow.ilog2() + pow.count_ones()) % 2 == 1 {
        out[..buf.len()].copy_from_slice(buf);
        powi_core(buf, reverse_pow, out, tmp, sqr_dyn, mul_dyn);
    } else {
        tmp[..buf.len()].copy_from_slice(buf);
        powi_core(buf, reverse_pow, tmp, out, sqr_dyn, mul_dyn);
    }
}

pub fn powi_static_entry<const N: usize>(buf: &[u64], pow: usize, out: &mut [u64]) {
    let (min, _) = powi_sz(buf, pow);
    let capacity = N.min(out.len());
    debug_assert!(
        capacity >= min,
        "power exceeds output capacity: {}",
        capacity
    );
    out.fill(0);
    if pow == 0 {
        debug_assert!(!out.is_empty(), "output is not large enough for x^0");
        out[0] = 1;
        return;
    }
    let buf = &buf[..buf_len(buf)];
    if buf.is_empty() {
        return;
    }
    let reverse_pow = reverse_pow(pow);
    let mut tmp = StaticScratch::<N>::new();
    // SAFETY: zeroed here, as powi_dyn_entry's is: the core reads each buffer's length from its
    // top nonzero limb.
    let tmp = unsafe { tmp.get(N) };
    tmp.fill(0);
    // See the parity comment in powi_dyn_entry.
    if (pow.ilog2() + pow.count_ones()) % 2 == 1 {
        out[..buf.len()].copy_from_slice(buf);
        powi_core(
            buf,
            reverse_pow,
            out,
            tmp,
            sqr_static::<N>,
            mul_static::<N>,
        )
    } else {
        tmp[..buf.len()].copy_from_slice(buf);
        powi_core(
            buf,
            reverse_pow,
            tmp,
            out,
            sqr_static::<N>,
            mul_static::<N>,
        )
    }
}

// BATCHED MULTIPLICATION
//
// O outputs, each a signed sum of shifted products of pairs of I inputs (a quadratic form), on
// shared transforms: one an input, one an output. Engines: fft_batch_mul, ntt_batch_mul_dyn,
// ntt_batch_mul_static. Dispatchers: batch_mul_dyn, batch_mul_static.
//
// FFT layout: a packed transform is unpacked in place to the operand's spectrum A over n = 2m
// digits. Slot k holds A[k] and slot m - k holds A[m + k] for 0 < k < m/2; slot 0 the reals A[0]
// and A[m]; slot m/2 A[m/2]. A term is one product a slot, twiddled by w^(d j) for d digits of
// shift. docs/mul.md has the contract, docs/fft_precision.md the FFT's soundness.

/// One term's coefficient in a [`Form`]: ±2^sh.
#[derive(Clone, Copy, PartialEq)]
pub struct Coef {
    pub sh: u64,
    pub neg: bool,
}

impl Coef {
    pub const ONE: Coef = Coef { sh: 0, neg: false };
    pub const NEG_ONE: Coef = Coef { sh: 0, neg: true };
}

/// A quadratic form over I inputs: the sum of c·x_a·x_b over its set cells (a ≤ b).
#[derive(Clone, Copy)]
pub struct Form<const I: usize>([[Option<Coef>; I]; I]);

impl<const I: usize> Form<I> {
    pub const fn zero() -> Self {
        Form([[None; I]; I])
    }
    pub const fn with<const A: usize, const B: usize>(mut self, c: Coef) -> Self {
        const { assert!(A < I && B < I, "form index out of range") };
        self.set(A, B, c);
        self
    }
    /// `with` for a cell known only at run time: adds c·x_a·x_b, the inputs in either order.
    pub const fn set(&mut self, a: usize, b: usize, c: Coef) {
        assert!(a < I && b < I, "form index out of range");
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        assert!(self.0[a][b].is_none(), "cell set twice");
        self.0[a][b] = Some(c);
    }
    pub fn terms(&self) -> impl Iterator<Item = (usize, usize, Coef)> + '_ {
        (0..I).flat_map(move |a| (a..I).filter_map(move |b| self.0[a][b].map(|c| (a, b, c))))
    }
}

fn bit_len(x: &[u64]) -> u64 {
    let n = buf_len(x);
    if n == 0 {
        return 0;
    }
    64 * n as u64 - x[n - 1].leading_zeros() as u64
}

/// The limbs each output of a batch has in full, from its inputs' lengths as given: the top of
/// its largest shifted term, every input counted as full to its top limb, and a guard bit for
/// each doubling of its terms. A dispatcher writes this many limbs or more exactly and takes a
/// shorter buffer as a window, that many of these limbs from the top. No limb is read.
pub fn batch_out_lens<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> [usize; O] {
    batch_lens_of(&inputs.map(|x| x.len()), forms)
}

// batch_out_lens for inputs of these lengths.
fn batch_lens_of<const I: usize, const O: usize>(
    lens: &[usize; I],
    forms: &[Form<I>; O],
) -> [usize; O] {
    let bits = lens.map(|l| 64 * l as u64);
    std::array::from_fn(|k| batch_form_limbs(&bits, &forms[k]))
}

// The limbs a form's value can take for inputs of these bits (0: an input that is zero).
fn batch_form_limbs<const I: usize>(bits: &[u64; I], form: &Form<I>) -> usize {
    let (mut top, mut live) = (0u64, 0u32);
    for (a, b, c) in form.terms() {
        if bits[a] != 0 && bits[b] != 0 {
            top = top.max(bits[a] + bits[b] + c.sh);
            live += 1;
        }
    }
    batch_sum_limbs(top, live)
}

// The limbs a sum of `live` terms can take, the largest reaching `top` bits: a guard bit for each
// doubling of the terms, however their signs fall.
fn batch_sum_limbs(top: u64, live: u32) -> usize {
    if live == 0 {
        return 0;
    }
    let guard = (live - 1).checked_ilog2().map_or(0, |b| b + 1) as u64;
    (top + guard).div_ceil(64) as usize
}

/// The limbs each output's value can take by its inputs' own bits, which is `batch_out_lens` or a
/// limb under it: what an engine called alone, which takes no window, needs of a buffer
/// (doc-hidden).
#[doc(hidden)]
pub fn batch_tight_lens<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> [usize; O] {
    let bits = inputs.map(bit_len);
    std::array::from_fn(|k| batch_form_limbs(&bits, &forms[k]))
}

/// Whether every output can hold its form's whole value ([`batch_tight_lens`]).
pub fn batch_outs_fit<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    outputs: &[&mut [u64]; O],
) -> bool {
    batch_tight_lens(inputs, forms)
        .iter()
        .zip(outputs)
        .all(|(&n, out)| out.len() >= n)
}

// An entry's inputs, trimmed, once every output is seen to have the limbs its form needs.
fn batch_trimmed<'a, const I: usize, const O: usize>(
    inputs: [&'a [u64]; I],
    forms: &[Form<I>; O],
    outputs: &[&mut [u64]; O],
) -> [&'a [u64]; I] {
    debug_assert!(
        batch_outs_fit(&inputs, forms, outputs),
        "outputs are not sized correctly"
    );
    inputs.map(|x| &x[..buf_len(x)])
}

// One live term of an output, ±2^sh x_a x_b: (a, b, its coefficient).
type LiveTerm = (usize, usize, Coef);

// A batch's live terms, those whose inputs are both nonzero, an output after another in its
// form's order. A call reads its forms once, into this: the shape, the solver and an engine walk
// the terms dozens of times between them.
#[derive(Clone, Copy)]
struct BatchLive<const I: usize, const O: usize> {
    // The inputs' trimmed lengths.
    lens: [usize; I],
    // Output k's terms are the first count[k] of terms[k].
    terms: [[[LiveTerm; I]; I]; O],
    count: [usize; O],
}

impl<const I: usize, const O: usize> BatchLive<I, O> {
    fn new(forms: &[Form<I>; O], lens: &[usize; I]) -> Self {
        let mut live = BatchLive {
            lens: *lens,
            terms: [[[(0, 0, Coef::ONE); I]; I]; O],
            count: [0; O],
        };
        for k in 0..O {
            let terms = live.terms[k].as_flattened_mut();
            for a in (0..I).filter(|&a| lens[a] != 0) {
                for b in (a..I).filter(|&b| lens[b] != 0) {
                    if let Some(c) = forms[k].0[a][b] {
                        terms[live.count[k]] = (a, b, c);
                        live.count[k] += 1;
                    }
                }
            }
        }
        live
    }

    // For inputs that may not be trimmed.
    fn of_inputs(inputs: &[&[u64]; I], forms: &[Form<I>; O]) -> Self {
        Self::new(forms, &inputs.map(buf_len))
    }

    // batch_out_lens for inputs of these lengths, from the live terms: they are the cells it
    // counts.
    fn out_lens(&self) -> [usize; O] {
        std::array::from_fn(|k| {
            let of = self.of(k);
            let top = of.iter().map(|&(a, b, c)| 64 * (self.lens[a] + self.lens[b]) as u64 + c.sh);
            batch_sum_limbs(top.max().unwrap_or(0), of.len() as u32)
        })
    }

    // Output k's live terms.
    #[inline(always)]
    fn of(&self, k: usize) -> &[LiveTerm] {
        &self.terms[k].as_flattened()[..self.count[k]]
    }

    // The batch of the outputs `member` selects, the others left with no term: a component, or
    // the outputs a check sends back. The batch itself where that is all of it.
    fn only(&self, member: &[bool; O]) -> std::borrow::Cow<'_, Self> {
        if (0..O).all(|k| member[k] || self.count[k] == 0) {
            return std::borrow::Cow::Borrowed(self);
        }
        let mut part = *self;
        for k in (0..O).filter(|&k| !member[k]) {
            part.count[k] = 0;
        }
        std::borrow::Cow::Owned(part)
    }
}

// What an engine's transform is to the split of a term's shift (BatchShape).
struct BatchDigits {
    // A digit's bits, a power of two: a pre-shift is under it, and a term's twiddle is whole
    // digits.
    width: u8,
    // What an output's terms may weigh together, each counted 2^rho times.
    room: u64,
    // A term's weight in the bound: weight.0 a limb of its shorter operand, plus weight.1.
    weight: (u64, u64),
}

// 16-bit digits, weighed by the digit products a coefficient sums, as mod.rs counts a product's.
const FFT_DIGITS: BatchDigits = BatchDigits {
    width: 16,
    room: FFT_COEF_ROOM,
    weight: (4, 8),
};

// Whole limbs, weighed by the limb products a coefficient sums; a size a prime.
const NTT_DIGITS: BatchDigits = BatchDigits {
    width: 64,
    room: NTT_COEF_ROOM,
    weight: (1, 0),
};

// The remainders below are masks, and a shift's whole digits a shift.
const _: () = assert!(FFT_DIGITS.width.is_power_of_two() && NTT_DIGITS.width.is_power_of_two());

impl BatchDigits {
    // What a term leaves its transform, w d + rho, as (d, rho).
    #[inline(always)]
    fn split(&self, rest: u64) -> (u64, u32) {
        let (log, mask) = (self.width.trailing_zeros(), self.width as u64 - 1);
        (rest >> log, (rest & mask) as u32)
    }

    // A term's weight in the bound, from the limbs of its shorter operand.
    #[inline(always)]
    fn weigh(&self, short: usize) -> u128 {
        (self.weight.0 * short as u64 + self.weight.1) as u128
    }
}

/// A batch on a shared transform (doc-hidden: for the tests and the probes). A term's shift is
/// spent in four places, sh = pre[a] + pre[b] + w d + rho + base - down for a digit of w bits (16
/// on the FFT, 64 on the NTT): on its two inputs before their transforms, as d digits of twiddle,
/// as rho bits of scale, and on its output as it is written. Only rho costs the transform: the
/// FFT precision, the NTT range.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BatchShape<const I: usize, const O: usize> {
    /// The digits the transform must hold, which is the longest shifted term of any form; 0 when
    /// no form has a live term.
    pub digits: u64,
    /// The bits each input is shifted up by before its transform, under a digit's. A shift that
    /// carries into a new limb makes the input that limb longer in its transform.
    pub pre: [u8; I],
    /// Each output's shift up as it is written. None: no live term, and the output is zero.
    pub base: [Option<u64>; O],
    /// Each output's shift down as it is written, where its terms' pre-shifts pass their own
    /// shifts: exact, as every term then carries that factor. Zero wherever base isn't.
    pub down: [u8; O],
    /// Whether the engine can vouch for the batch: see [`fft_batch_sound`], [`ntt_batch_sound`].
    pub sound: bool,
}

impl<const I: usize, const O: usize> BatchShape<I, O> {
    // What a term of output k leaves to its transform, w d + rho: d digits and rho bits.
    pub(crate) fn rest(&self, k: usize, a: usize, b: usize, c: Coef) -> u64 {
        let spent = self.pre[a] as u64 + self.pre[b] as u64 + self.base[k].unwrap_or(0);
        c.sh.wrapping_add(self.down[k] as u64).wrapping_sub(spent)
    }

    // The outputs with a live term: an inverse transform each.
    fn outs(&self) -> usize {
        self.base.iter().flatten().count()
    }
}

// Output k's live terms as its transform fuses them: (a, b, negative, w d + rho).
fn batch_fused<'a, const I: usize, const O: usize>(
    shape: &'a BatchShape<I, O>,
    live: &'a BatchLive<I, O>,
    k: usize,
) -> impl Iterator<Item = (usize, usize, bool, u64)> + 'a {
    live.of(k)
        .iter()
        .map(move |&(a, b, c)| (a, b, c.neg, shape.rest(k, a, b, c)))
}

/// How a batch splits its terms' shifts (doc-hidden: the tests and the probe force it).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BatchSplit<const I: usize> {
    /// The solver's pre-shifts: what the engines do.
    Solved,
    /// These pre-shifts, each under a digit's bits. Any are valid: they are another split of the
    /// same shifts.
    Pre([u8; I]),
    /// No pre-shifts, and each output based at its least-shifted term, so that every leftover bit
    /// of a term's shift is scale: the way to walk a batch's coefficients past the bound.
    Scaled,
}

// A term's shift less its inputs' pre-shifts: what its output and its transform share.
#[inline(always)]
fn batch_left<const I: usize>(&(a, b, c): &LiveTerm, pre: &[u8; I]) -> i128 {
    c.sh as i128 - pre[a] as i128 - pre[b] as i128
}

// What an output's terms are left to scale, as the bound counts it, when the output takes the
// residue of u mod the digit's width w. x & mask is x's remainder mod w, never negative, as w is
// a power of two.
fn batch_out_cost<const I: usize>(
    e: &BatchDigits,
    terms: &[LiveTerm],
    lens: &[usize; I],
    pre: &[u8; I],
    u: i128,
) -> u128 {
    let mask = e.width as i128 - 1;
    terms
        .iter()
        .map(|t| e.weigh(lens[t.0].min(lens[t.1])) << ((batch_left(t, pre) - u) & mask) as u32)
        .fold(0u128, u128::saturating_add)
}

// The residue mod w an output takes for all its terms under the pre-shifts: the first of its
// terms' to leave the least to scale. Returns that term's place and what it leaves; None with no
// live term. A residue met before costs what it did then, so each is costed once.
fn batch_out_residue<const I: usize>(
    e: &BatchDigits,
    terms: &[LiveTerm],
    lens: &[usize; I],
    pre: &[u8; I],
) -> Option<(usize, u128)> {
    let mask = e.width as i128 - 1;
    let (mut best, mut met) = (None::<(usize, u128)>, 0u64);
    for (at, t) in terms.iter().enumerate() {
        let u = batch_left(t, pre) & mask;
        if met >> u & 1 == 1 {
            continue;
        }
        met |= 1 << u;
        let cost = batch_out_cost(e, terms, lens, pre, u);
        if best.map_or(true, |(_, least)| cost < least) {
            best = Some((at, cost));
        }
    }
    best
}

// An output's shift once it takes the residue of u mod w: the most that leaves every term's
// digits nonnegative. A negative shift moves the output down.
fn batch_out_shift_at<const I: usize>(
    e: &BatchDigits,
    terms: &[LiveTerm],
    pre: &[u8; I],
    u: i128,
) -> Option<i128> {
    let mask = e.width as i128 - 1;
    let left = |t| batch_left(t, pre);
    terms.iter().map(|t| left(t) - ((left(t) - u) & mask)).min()
}

// An output's own shift under the pre-shifts, and what that leaves its terms to scale as the bound
// counts it; None with no live term. The output takes one residue mod the digit's width for all
// its terms (batch_out_residue's, which leaves the least to scale, rho; or its least-shifted
// term's when `scaled`), and then the most that leaves every term's digits nonnegative.
fn batch_out_shift<const I: usize>(
    e: &BatchDigits,
    terms: &[LiveTerm],
    lens: &[usize; I],
    pre: &[u8; I],
    scaled: bool,
) -> Option<(i128, u128)> {
    let (u, left_to_scale) = match scaled {
        true => {
            let u = terms.iter().map(|t| batch_left(t, pre)).min()?;
            (u, batch_out_cost(e, terms, lens, pre, u))
        }
        false => {
            let (at, cost) = batch_out_residue(e, terms, lens, pre)?;
            (batch_left(&terms[at], pre), cost)
        }
    };
    Some((batch_out_shift_at(e, terms, pre, u)?, left_to_scale))
}

// tie[i]: the least input tied to i by a term, or by two terms of one output, however far.
fn batch_ties<const I: usize, const O: usize>(live: &BatchLive<I, O>) -> [usize; I] {
    let mut tie: [usize; I] = std::array::from_fn(|i| i);
    loop {
        let before = tie;
        for k in 0..O {
            let terms = live.of(k);
            let Some(least) = terms.iter().map(|&(a, b, _)| tie[a].min(tie[b])).min() else {
                continue;
            };
            for &(a, b, _) in terms {
                (tie[a], tie[b]) = (least, least);
            }
        }
        if tie == before {
            return tie;
        }
    }
}

// Each output's component, named by the least input tied to its own (None with no live term).
// Outputs of different components share no input, so each component is a batch of its own.
fn batch_components<const I: usize, const O: usize>(live: &BatchLive<I, O>) -> [Option<usize>; O] {
    let tie = batch_ties(live);
    std::array::from_fn(|k| live.of(k).first().map(|&(a, _, _)| tie[a]))
}

// The most bits an output moves down: its terms' two pre-shifts and the residue it takes, each
// under a digit's bits. The working sum's spare limbs are counted from it (batch_acc_len).
const fn batch_max_down(width: u8) -> usize {
    3 * width as usize - 3
}

// u^-1 mod w for an odd u and w a power of two up to 64: u is its own inverse mod 8, and each
// Newton step doubles the bits that hold.
fn inv_odd(u: u8, w: u8) -> u8 {
    let u = u as u32;
    let x = u.wrapping_mul(2u32.wrapping_sub(u.wrapping_mul(u)));
    (x & (w as u32 - 1)) as u8
}

// One s with s . coef = rhs mod w for each row, as far as the rows allow, w the digit's width. w
// is not a prime, so the elimination takes as its pivot the entry divisible by the fewest twos:
// every other entry is then a multiple of it and comes out exactly, which is what finds a solution
// whenever there is one. A row whose right side its pivot can't reach takes the nearest it can,
// below it or (`up`) above: either way one of the row's terms is left the difference to scale.
// The rows are the caller's scratch, and are reduced in place.
fn batch_solve<const I: usize>(rows: &mut [([u8; I], u8)], up: bool, w: u8) -> [u8; I] {
    let (mask, w) = (w as i32 - 1, w as i32);
    // Each pivot's row and column, a column pivoting once.
    let (mut pivots, mut count) = ([(0usize, 0usize); I], 0);
    let mut pivoted = [false; I];
    loop {
        let used = |r: usize| pivots[..count].iter().any(|&(row, _)| row == r);
        let mut best: Option<(u32, usize, usize)> = None;
        for (r, (coef, _)) in rows.iter().enumerate() {
            for col in (0..I).filter(|&col| !used(r) && !pivoted[col] && coef[col] != 0) {
                let twos = coef[col].trailing_zeros();
                if best.map_or(true, |(least, _, _)| twos < least) {
                    best = Some((twos, r, col));
                }
            }
        }
        let Some((twos, r, col)) = best else {
            break;
        };
        // The pivot reaches multiples of 2^twos only.
        let short = rows[r].1 % (1 << twos);
        if short != 0 {
            let near = rows[r].1 - short + if up { 1 << twos } else { 0 };
            rows[r].1 = (near as i32 & mask) as u8;
        }
        let (pivot, right) = rows[r];
        let unit = inv_odd(pivot[col] >> twos, w as u8) as i32;
        for (j, (coef, rhs)) in rows.iter_mut().enumerate() {
            let q = ((coef[col] >> twos) as i32 * unit) & mask;
            if used(j) || j == r || q == 0 {
                continue;
            }
            for (x, &p) in coef.iter_mut().zip(&pivot) {
                *x = (*x as i32 - q * p as i32).rem_euclid(w) as u8;
            }
            *rhs = (*rhs as i32 - q * right as i32).rem_euclid(w) as u8;
        }
        pivoted[col] = true;
        pivots[count] = (r, col);
        count += 1;
    }
    // Back from the last pivot: a row's other entries are its later pivots' columns, solved by
    // now, and columns never pivoted, which are free and stay 0. All are multiples of its pivot.
    let mut s = [0u8; I];
    for &(r, col) in pivots[..count].iter().rev() {
        let (coef, rhs) = rows[r];
        let twos = coef[col].trailing_zeros();
        let others: i32 = (0..I)
            .filter(|&i| i != col)
            .map(|i| coef[i] as i32 * s[i] as i32)
            .sum();
        let left = (rhs as i32 - others).rem_euclid(w);
        let unit = inv_odd(coef[col] >> twos, w as u8) as i32;
        s[col] = (((left >> twos) * unit) & ((w >> twos) - 1)) as u8;
    }
    s
}

// The inputs' pre-shifts: s with s_a + s_b equal to the term's shift mod w, up to one constant an
// output, wherever the forms allow it. It depends on the forms and on which inputs are zero, never
// on their values.
//
// Each term past its output's heaviest gives one row, sigma(t) - sigma(t0) = sh_t - sh_t0 mod w,
// sigma = s_a + s_b (2 s_a for a square). Of the rows' many solutions it takes the best of: no
// pre-shifts, and one for each way of rounding a row that can't be met, each searched over what
// the rows can't tell apart. Best leaves the least to scale, then moves the fewest outputs down,
// then shifts the fewest inputs by the fewest bits.
fn batch_pre_shifts<const I: usize, const O: usize>(
    e: &BatchDigits,
    live: &BatchLive<I, O>,
) -> [u8; I] {
    let (w, lens) = (e.width, &live.lens);
    // Terms that already agree mod w need no pre-shift.
    let aligned = (0..O).all(|k| {
        let mut rests = live.of(k).iter().map(|&(_, _, c)| c.sh % w as u64);
        rests.next().map_or(true, |first| rests.all(|r| r == first))
    });
    if aligned {
        return [0; I];
    }
    // A row a term at most, on the stack: the static engine comes through here too.
    let mut store = [[[([0u8; I], 0u8); I]; I]; O];
    let mut count = 0;
    for k in 0..O {
        let terms = live.of(k);
        let heaviest = terms.iter().max_by_key(|&&(a, b, _)| lens[a].min(lens[b]));
        let Some(&(a0, b0, c0)) = heaviest else {
            continue;
        };
        for &(a, b, c) in terms {
            if (a, b) == (a0, b0) {
                continue;
            }
            let mut coef = [0u8; I];
            coef[a] += 1;
            coef[b] += 1;
            coef[a0] = coef[a0].wrapping_sub(1) & (w - 1);
            coef[b0] = coef[b0].wrapping_sub(1) & (w - 1);
            let rhs = (c.sh.wrapping_sub(c0.sh) % w as u64) as u8;
            store.as_flattened_mut().as_flattened_mut()[count] = (coef, rhs);
            count += 1;
        }
    }
    let rows = &store.as_flattened().as_flattened()[..count];
    // What is left to scale, as the bound counts it; outputs moved down; inputs shifted; bits.
    let score = |s: &[u8; I]| {
        let (mut scale, mut downs) = (0u128, 0usize);
        for k in 0..O {
            if let Some((shift, cost)) = batch_out_shift(e, live.of(k), lens, s, false) {
                scale = scale.saturating_add(cost);
                downs += (shift < 0) as usize;
            }
        }
        let bits: usize = s.iter().map(|&x| x as usize).sum();
        (scale, downs, s.iter().filter(|&&x| x != 0).count(), bits)
    };
    // What the rows can't tell apart. Every row's entries sum to zero, so one constant on all the
    // inputs that terms tie together changes no row; nor does w/2 on an input whose entries are
    // even.
    let even: [bool; I] = std::array::from_fn(|i| rows.iter().all(|(coef, _)| coef[i] % 2 == 0));
    let tie = batch_ties(live);
    // Each candidate with its score.
    let scored = |s: [u8; I]| (score(&s), s);
    let mut best = scored([0; I]);
    let mut solved = None;
    for up in [false, true] {
        let mut work = store;
        let start = batch_solve(
            &mut work.as_flattened_mut().as_flattened_mut()[..count],
            up,
            w,
        );
        // The search below depends on its start alone: one both roundings give is searched once.
        if solved.replace(start) == Some(start) {
            continue;
        }
        let mut s = scored(start);
        // The search moves an output's terms together mod w: a constant on a group's inputs takes
        // twice itself off every term of the group's outputs, and w/2 on an input whose entries
        // are even comes off all of an output's terms or none (they hold that input an odd
        // number of times together, or an even one). So each candidate leaves what the start
        // leaves to scale, every output on the residue of the same term, and is scored again
        // only by the outputs it moves down and by its own size.
        let taken: [Option<usize>; O] = std::array::from_fn(|k| {
            batch_out_residue(e, live.of(k), lens, &start).map(|(at, _)| at)
        });
        let scale = s.0 .0;
        let rescored = |s: [u8; I]| {
            let down = |&k: &usize| {
                let (terms, Some(at)) = (live.of(k), taken[k]) else {
                    return false;
                };
                let u = batch_left(&terms[at], &s);
                batch_out_shift_at(e, terms, &s, u).is_some_and(|shift| shift < 0)
            };
            let bits: usize = s.iter().map(|&x| x as usize).sum();
            let inputs = s.iter().filter(|&&x| x != 0).count();
            let fast = (scale, (0..O).filter(down).count(), inputs, bits);
            debug_assert_eq!(fast, score(&s), "the search keeps what is left to scale");
            (fast, s)
        };
        for group in (0..I).filter(|&i| tie[i] == i && lens[i] != 0) {
            let mut near = s;
            for constant in 0..w {
                let mut tried = s.1;
                for i in (0..I).filter(|&i| tie[i] == group) {
                    tried[i] = (tried[i] + constant) & (w - 1);
                }
                let mut tried = rescored(tried);
                for i in (0..I).filter(|&i| tie[i] == group && even[i]) {
                    let mut other = tried.1;
                    other[i] ^= w / 2;
                    let other = rescored(other);
                    if other.0 < tried.0 {
                        tried = other;
                    }
                }
                if tried.0 < near.0 {
                    near = tried;
                }
            }
            s = near;
        }
        if s.0 < best.0 {
            best = s;
        }
    }
    best.1
}

// A batch's shape on engine E's transform, under a given split of its shifts. `max` is the most
// digits the engine has a transform for (a static engine's N): a batch past it is not sound. A
// limb a pre-shift carries into is part of its input, and of the transform's size.
fn batch_shape_for<const I: usize, const O: usize>(
    e: &BatchDigits,
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    split: BatchSplit<I>,
    max: u64,
) -> BatchShape<I, O> {
    batch_shape_tops(e, &batch_tops(inputs, &live.lens), live, split, max)
}

// Each trimmed input's top limb (0 for an empty one): with its length, all a shape reads of it.
fn batch_tops<const I: usize>(inputs: &[&[u64]; I], lens: &[usize; I]) -> [u64; I] {
    std::array::from_fn(|i| match lens[i] {
        0 => 0,
        n => inputs[i][n - 1],
    })
}

// batch_shape_for from the inputs' lengths (in `live`) and top limbs: a caller with no operands
// yet prices a batch at top limbs of its own choosing (`batch_forms_ns`).
fn batch_shape_tops<const I: usize, const O: usize>(
    e: &BatchDigits,
    tops: &[u64; I],
    live: &BatchLive<I, O>,
    split: BatchSplit<I>,
    max: u64,
) -> BatchShape<I, O> {
    let (w, lens) = (e.width as u64, &live.lens);
    let (pre, scaled) = match split {
        BatchSplit::Solved => (batch_pre_shifts(e, live), false),
        BatchSplit::Pre(pre) => (pre, false),
        BatchSplit::Scaled => ([0; I], true),
    };
    assert!(
        pre.iter().all(|&s| s < e.width),
        "a pre-shift is under a digit's bits"
    );
    // Each input as transformed, x << pre: whether the shift carries into a new limb, and its
    // digits, that limb's among them.
    let carries: [bool; I] = std::array::from_fn(|i| lens[i] != 0 && batch_carry(tops[i], pre[i]));
    let len: [u64; I] = std::array::from_fn(|i| match lens[i] {
        0 => 0,
        n => {
            let bits = 64 * n as u64 - tops[i].leading_zeros() as u64 + pre[i] as u64;
            bits.div_ceil(w)
        }
    });

    let (mut base, mut down) = ([None; O], [0u8; O]);
    for k in 0..O {
        match batch_out_shift(e, live.of(k), lens, &pre, scaled) {
            Some((shift, _)) if shift >= 0 => base[k] = Some(shift as u64),
            Some((shift, _)) => {
                debug_assert!(-shift <= batch_max_down(e.width) as i128);
                (base[k], down[k]) = (Some(0), (-shift) as u8);
            }
            None => {}
        }
    }
    let mut shape = BatchShape {
        digits: 0,
        pre,
        base,
        down,
        sound: false,
    };

    // The transform's digits: the longest of the terms' products as shifted, each past its
    // twiddle's digits. And what one coefficient of an output can sum, as the engine weighs a
    // term, one scaled by 2^rho counting 2^rho times; an operand's limbs are its copy's
    // (batch_copy_lens).
    let limbs = |i: usize| lens[i] + carries[i] as usize;
    let (mut digits, mut sound) = (0u64, true);
    for k in 0..O {
        let mut weighed = 0u128;
        for (a, b, _, rest) in batch_fused(&shape, live, k) {
            let (d, rho) = e.split(rest);
            digits = digits.max((len[a] + len[b] - 1).saturating_add(d));
            weighed = weighed.saturating_add(e.weigh(limbs(a).min(limbs(b))) << rho);
        }
        sound &= weighed < e.room as u128;
    }
    (shape.digits, shape.sound) = (digits, sound && digits <= max);
    shape
}

// A batch's shape on the FFT under a given split of its shifts: fft_batch_shape's is the solver's,
// and the tests and the probe force the others.
#[doc(hidden)]
pub fn fft_batch_shape_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    fft_shape(inputs, &BatchLive::of_inputs(inputs, forms), split)
}

// fft_batch_shape_at on a batch's live terms, which a call that has them needn't read again.
fn fft_shape<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    batch_shape_for(&FFT_DIGITS, inputs, live, split, FFT_BATCH_MAX_SIZE as u64)
}

// The shape of a batch on the FFT, under the pre-shifts that leave its terms the least to scale.
#[doc(hidden)]
pub fn fft_batch_shape<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> BatchShape<I, O> {
    fft_batch_shape_at(inputs, forms, BatchSplit::Solved)
}

/// Whether [`fft_batch_mul`] runs a batch on the shared transform: its transform is at most the
/// largest a square's takes, and every output's coefficients stay under 2^48, counting a term's
/// digit products 2^rho times for the rho bits of shift its inputs' pre-shifts couldn't take
/// (`FFT_COEF_ROOM`). A soundness limit, like the four in `utils/mod.rs`, and never a knob. A
/// batch outside it goes term by term.
#[doc(hidden)]
pub fn fft_batch_sound<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> bool {
    fft_batch_shape(inputs, forms).sound
}

// A component's distinct products, the pairs of inputs a live term multiplies: each one's number
// in the grid's order (usize::MAX: no term has it), how many there are, and their limbs together.
type BatchPairs<const I: usize> = ([[usize; I]; I], usize, usize);

fn batch_pairs<const I: usize, const O: usize>(live: &BatchLive<I, O>) -> BatchPairs<I> {
    let mut index = [[usize::MAX; I]; I];
    for k in 0..O {
        for &(a, b, _) in live.of(k) {
            index[a][b] = 0;
        }
    }
    let (mut count, mut limbs) = (0, 0);
    for a in 0..I {
        for b in a..I {
            if index[a][b] != usize::MAX {
                index[a][b] = count;
                (count, limbs) = (count + 1, limbs + live.lens[a] + live.lens[b]);
            }
        }
    }
    (index, count, limbs)
}

// A component's shape on the FFT with each of its distinct products on an inverse transform of
// its own (fft_batch_apart), from the inputs' lengths and top limbs. No shift reaches a
// transform: a product's is spent where its output sums it. So nothing is split, the transform
// holds the longest product and not the longest shifted sum, and the bound is a single
// product's, each one alone in its coefficients.
fn fft_shape_apart<const I: usize, const O: usize>(
    tops: &[u64; I],
    live: &BatchLive<I, O>,
) -> BatchShape<I, O> {
    let (e, lens) = (&FFT_DIGITS, &live.lens);
    let len: [u64; I] = std::array::from_fn(|i| match lens[i] {
        0 => 0,
        n => (64 * n as u64 - tops[i].leading_zeros() as u64).div_ceil(e.width as u64),
    });
    let (mut base, mut digits, mut sound) = ([None; O], 0u64, true);
    for k in 0..O {
        for &(a, b, _) in live.of(k) {
            base[k] = Some(0);
            digits = digits.max(len[a] + len[b] - 1);
            sound &= e.weigh(lens[a].min(lens[b])) < e.room as u128;
        }
    }
    BatchShape {
        digits,
        pre: [0; I],
        base,
        down: [0; O],
        sound: sound && digits <= FFT_BATCH_MAX_SIZE as u64,
    }
}

// A packed operand's transform (m points) to its own spectrum over its 2m digits, in place, in the
// layout above: A[k] = E[k] + w^k O[k] and A[m + k] = E[k] - w^k O[k], for E and O the spectra of
// its even and odd digits and w^k = conj(tw[k]).
pub(crate) fn fft_batch_unpack(x: &mut [Complex<f64>], tw: &[Complex<f64>]) {
    fft_batch_unpack_ends(x);
    let from = simd_pairs!(fft_batch_unpack_pairs_aarch, fft_batch_unpack_pairs_x86; x, tw);
    fft_batch_unpack_pairs(x, tw, from);
}

// fft_batch_unpack on its scalar loops alone, for the tests.
#[cfg(test)]
pub(crate) fn fft_batch_unpack_standard(x: &mut [Complex<f64>], tw: &[Complex<f64>]) {
    fft_batch_unpack_ends(x);
    fft_batch_unpack_pairs(x, tw, 1);
}

// Slots 0 and m/2, which no pair reads or writes: E and O are real there, and w^(m/2) = -i.
#[inline(always)]
fn fft_batch_unpack_ends(x: &mut [Complex<f64>]) {
    let m = x.len();
    x[0] = Complex::new(x[0].re + x[0].im, x[0].re - x[0].im);
    x[m / 2] = x[m / 2].conj();
}

// The pairs k..m/2 of fft_batch_unpack, one at a time.
#[inline]
fn fft_batch_unpack_pairs(x: &mut [Complex<f64>], tw: &[Complex<f64>], from: usize) {
    let m = x.len();
    for k in from..m / 2 {
        let (e, o) = separate(x[k], x[m - k]);
        let ow = tw[k].conj() * o;
        x[k] = e + ow;
        x[m - k] = e - ow;
    }
}

// fft_batch_unpack_pairs two pairs at a time, returning the first k it left. Fused products, so its
// rounding differs slightly from the scalar loop's.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_batch_unpack_pairs_aarch(x: &mut [Complex<f64>], tw: &[Complex<f64>]) -> usize {
    let m = x.len();
    debug_assert!(tw.len() >= m / 2);
    let p = x.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    // separate's halvings come off at the end: scaling by a power of two is exact.
    let half = vdupq_n_f64(0.5);
    let mut k = 1;
    while k + 1 < m / 2 {
        let (xr, xi) = load_complex2(p.add(2 * k));
        let (yr, yi) = load_complex2_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex2(t.add(2 * k));
        // (e, o) = separate(x[k], x[m - k]), both doubled
        let (er, ei) = (vaddq_f64(xr, yr), vsubq_f64(xi, yi));
        let (or, oi) = (vaddq_f64(xi, yi), vsubq_f64(yr, xr));
        // ow = conj(tw[k]) * o, doubled
        let owr = vfmaq_f64(vmulq_f64(wr, or), wi, oi);
        let owi = vfmsq_f64(vmulq_f64(wr, oi), wi, or);
        store_complex2(
            p.add(2 * k),
            vmulq_f64(vaddq_f64(er, owr), half),
            vmulq_f64(vaddq_f64(ei, owi), half),
        );
        store_complex2_rev(
            p.add(2 * (m - k)),
            vmulq_f64(vsubq_f64(er, owr), half),
            vmulq_f64(vsubq_f64(ei, owi), half),
        );
        k += 2;
    }
    k
}

// fft_batch_unpack_pairs four pairs at a time, returning the first k it left. Unfused, each element
// taking the scalar loop's own operations in its order, so the two agree exactly.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fft_batch_unpack_pairs_x86(x: &mut [Complex<f64>], tw: &[Complex<f64>]) -> usize {
    let m = x.len();
    debug_assert!(tw.len() >= m / 2);
    let p = x.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    let half = _mm256_set1_pd(0.5);
    let mut k = 1;
    while k + 3 < m / 2 {
        let (xr, xi) = load_complex4(p.add(2 * k));
        let (yr, yi) = load_complex4_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex4(t.add(2 * k));
        // (e, o) = separate(x[k], x[m - k])
        let er = _mm256_mul_pd(_mm256_add_pd(xr, yr), half);
        let ei = _mm256_mul_pd(_mm256_sub_pd(xi, yi), half);
        let or = _mm256_mul_pd(_mm256_add_pd(xi, yi), half);
        let oi = _mm256_mul_pd(_mm256_sub_pd(yr, xr), half);
        // ow = conj(tw[k]) * o
        let owr = _mm256_add_pd(_mm256_mul_pd(wr, or), _mm256_mul_pd(wi, oi));
        let owi = _mm256_sub_pd(_mm256_mul_pd(wr, oi), _mm256_mul_pd(wi, or));
        store_complex4(p.add(2 * k), _mm256_add_pd(er, owr), _mm256_add_pd(ei, owi));
        store_complex4_rev(
            p.add(2 * (m - k)),
            _mm256_sub_pd(er, owr),
            _mm256_sub_pd(ei, owi),
        );
        k += 4;
    }
    k
}

// e^(-2 pi i q / n) for q < n, from the quarter table tw[j] = e^(2 pi i j / n), j <= n / 4. A
// quarter turn is a swap and a sign, so the table's values are all it rounds.
#[inline(always)]
pub(crate) fn fft_batch_twiddle(tw: &[Complex<f64>], n: usize, q: usize) -> Complex<f64> {
    fft_batch_quarter_turns(tw[q % (n / 4)], q / (n / 4))
}

// A table entry, the conjugate of w^r for r under a quarter turn, to w^r turned by `quads` quarter
// turns.
#[inline(always)]
fn fft_batch_quarter_turns(w: Complex<f64>, quads: usize) -> Complex<f64> {
    match quads {
        0 => Complex::new(w.re, -w.im),
        1 => Complex::new(-w.im, -w.re),
        2 => Complex::new(-w.re, w.im),
        _ => Complex::new(w.im, w.re),
    }
}

// The twiddles w^(d (k + 1)), w^(d (k + 2)), ... in turn, as fft_batch_twiddle reads each. The
// kernels take one a pair, so the quarter turns and the place in the table are stepped, not
// divided out of d k each time.
#[inline(always)]
fn fft_batch_turns(
    tw: &[Complex<f64>],
    n: usize,
    d: usize,
    k: usize,
) -> impl FnMut() -> Complex<f64> + '_ {
    let (quarter, q) = (n / 4, d * k % n);
    // d k mod n as quads * quarter + at, and d the same way.
    let (mut quads, mut at, by) = (q / quarter, q % quarter, (d / quarter, d % quarter));
    move || {
        (quads, at) = (quads + by.0, at + by.1);
        if at >= quarter {
            (quads, at) = (quads + 1, at - quarter);
        }
        quads &= 3;
        fft_batch_quarter_turns(tw[at], quads)
    }
}

// y += scale w^(d j) a[j] b[j] over the layout's slots, j the slot's index into the spectrum: the
// product of two unpacked operands, shifted up d < n digits, times scale (a term's sign and its
// leftover bits, a power of two, so exact).
pub(crate) fn fft_batch_add_term(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    d: usize,
    scale: f64,
    tw: &[Complex<f64>],
) {
    let mirror = fft_batch_term_slot0(y, a, b, d, scale);
    if d == 0 {
        let from = simd_pairs!(
            fft_batch_products_aarch, fft_batch_products_x86;
            y, a, b, scale
        );
        return fft_batch_products(y, a, b, scale, from);
    }
    fft_batch_term_middle(y, a, b, d, scale);
    let from = simd_pairs!(
        fft_batch_shifted_pairs_aarch, fft_batch_shifted_pairs_x86;
        y, a, b, d, scale, mirror, tw
    );
    fft_batch_shifted_pairs(y, a, b, d, scale, mirror, tw, from);
}

// fft_batch_add_term on its scalar loops alone, for the tests.
#[cfg(test)]
pub(crate) fn fft_batch_add_term_standard(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    d: usize,
    scale: f64,
    tw: &[Complex<f64>],
) {
    let mirror = fft_batch_term_slot0(y, a, b, d, scale);
    if d == 0 {
        return fft_batch_products(y, a, b, scale, 1);
    }
    fft_batch_term_middle(y, a, b, d, scale);
    fft_batch_shifted_pairs(y, a, b, d, scale, mirror, tw, 1);
}

// Slot 0, the reals at indices 0 and m. Returns the scale of the mirror slots m - k, which hold
// index m + k: w^(d m) = (-1)^d times slot k's.
#[inline(always)]
fn fft_batch_term_slot0(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    d: usize,
    scale: f64,
) -> f64 {
    let m = y.len();
    debug_assert!(a.len() == m && b.len() == m && d < 2 * m);
    let mirror = if d % 2 == 0 { scale } else { -scale };
    y[0].re += scale * (a[0].re * b[0].re);
    y[0].im += mirror * (a[0].im * b[0].im);
    mirror
}

// Slot m/2 of a shifted term: w^(d m / 2) = (-i)^d.
#[inline(always)]
fn fft_batch_term_middle(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    d: usize,
    scale: f64,
) {
    let h = y.len() / 2;
    let p = a[h] * b[h];
    let p = match d % 4 {
        0 => p,
        1 => Complex::new(p.im, -p.re),
        2 => -p,
        _ => Complex::new(-p.im, p.re),
    };
    y[h] += p.scale(scale);
}

// An unshifted term's slots from..m, one at a time: every twiddle is 1.
#[inline]
fn fft_batch_products(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    scale: f64,
    from: usize,
) {
    for ((y, a), b) in y[from..].iter_mut().zip(&a[from..]).zip(&b[from..]) {
        *y += (a * b).scale(scale);
    }
}

// fft_batch_products two slots at a time, returning the first it left.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_batch_products_aarch(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    scale: f64,
) -> usize {
    let m = y.len();
    let (py, pa, pb) = (
        y.as_mut_ptr() as *mut f64,
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
    );
    let s = vdupq_n_f64(scale);
    let mut j = 1;
    while j + 1 < m {
        let (ar, ai) = load_complex2(pa.add(2 * j));
        let (br, bi) = load_complex2(pb.add(2 * j));
        let (yr, yi) = load_complex2(py.add(2 * j));
        let pr = vfmsq_f64(vmulq_f64(ar, br), ai, bi);
        let pi = vfmaq_f64(vmulq_f64(ar, bi), ai, br);
        // The scale is a power of two, so fusing it rounds as the scalar loop does.
        store_complex2(py.add(2 * j), vfmaq_f64(yr, pr, s), vfmaq_f64(yi, pi, s));
        j += 2;
    }
    j
}

// fft_batch_products four slots at a time, returning the first it left; exact against the scalar loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fft_batch_products_x86(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    scale: f64,
) -> usize {
    let m = y.len();
    let (py, pa, pb) = (
        y.as_mut_ptr() as *mut f64,
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
    );
    let s = _mm256_set1_pd(scale);
    let mut j = 1;
    while j + 3 < m {
        let (ar, ai) = load_complex4(pa.add(2 * j));
        let (br, bi) = load_complex4(pb.add(2 * j));
        let (yr, yi) = load_complex4(py.add(2 * j));
        let pr = _mm256_sub_pd(_mm256_mul_pd(ar, br), _mm256_mul_pd(ai, bi));
        let pi = _mm256_add_pd(_mm256_mul_pd(ar, bi), _mm256_mul_pd(ai, br));
        store_complex4(
            py.add(2 * j),
            _mm256_add_pd(yr, _mm256_mul_pd(pr, s)),
            _mm256_add_pd(yi, _mm256_mul_pd(pi, s)),
        );
        j += 4;
    }
    j
}

// A shifted term's pairs from..m/2, one at a time: slot k takes w^(d k), stepped by d a slot.
#[inline]
fn fft_batch_shifted_pairs(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    d: usize,
    scale: f64,
    mirror: f64,
    tw: &[Complex<f64>],
    from: usize,
) {
    let m = y.len();
    let mut turn = fft_batch_turns(tw, 2 * m, d, from - 1);
    for k in from..m / 2 {
        let w = turn();
        y[k] += (w * (a[k] * b[k])).scale(scale);
        y[m - k] += (w * (a[m - k] * b[m - k])).scale(mirror);
    }
}

// fft_batch_shifted_pairs two pairs at a time, returning the first k it left.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_batch_shifted_pairs_aarch(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    d: usize,
    scale: f64,
    mirror: f64,
    tw: &[Complex<f64>],
) -> usize {
    let m = y.len();
    let n = 2 * m;
    let (py, pa, pb) = (
        y.as_mut_ptr() as *mut f64,
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
    );
    let (s, sm) = (vdupq_n_f64(scale), vdupq_n_f64(mirror));
    let mut turn = fft_batch_turns(tw, n, d, 0);
    let mut k = 1;
    while k + 1 < m / 2 {
        let (w0, w1) = (turn(), turn());
        let wr = vcombine_f64(vdup_n_f64(w0.re), vdup_n_f64(w1.re));
        let wi = vcombine_f64(vdup_n_f64(w0.im), vdup_n_f64(w1.im));
        // Slots k and k + 1: y += scale w (a b).
        let (ar, ai) = load_complex2(pa.add(2 * k));
        let (br, bi) = load_complex2(pb.add(2 * k));
        let (yr, yi) = load_complex2(py.add(2 * k));
        let pr = vfmsq_f64(vmulq_f64(ar, br), ai, bi);
        let pi = vfmaq_f64(vmulq_f64(ar, bi), ai, br);
        let tr = vfmsq_f64(vmulq_f64(wr, pr), wi, pi);
        let ti = vfmaq_f64(vmulq_f64(wr, pi), wi, pr);
        store_complex2(py.add(2 * k), vfmaq_f64(yr, tr, s), vfmaq_f64(yi, ti, s));
        // Their mirrors m - k and m - k - 1, under the same twiddles.
        let (ar, ai) = load_complex2_rev(pa.add(2 * (m - k)));
        let (br, bi) = load_complex2_rev(pb.add(2 * (m - k)));
        let (yr, yi) = load_complex2_rev(py.add(2 * (m - k)));
        let pr = vfmsq_f64(vmulq_f64(ar, br), ai, bi);
        let pi = vfmaq_f64(vmulq_f64(ar, bi), ai, br);
        let tr = vfmsq_f64(vmulq_f64(wr, pr), wi, pi);
        let ti = vfmaq_f64(vmulq_f64(wr, pi), wi, pr);
        store_complex2_rev(
            py.add(2 * (m - k)),
            vfmaq_f64(yr, tr, sm),
            vfmaq_f64(yi, ti, sm),
        );
        k += 2;
    }
    k
}

// fft_batch_shifted_pairs four pairs at a time, returning the first k it left; exact against the scalar
// loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fft_batch_shifted_pairs_x86(
    y: &mut [Complex<f64>],
    a: &[Complex<f64>],
    b: &[Complex<f64>],
    d: usize,
    scale: f64,
    mirror: f64,
    tw: &[Complex<f64>],
) -> usize {
    let m = y.len();
    let n = 2 * m;
    let (py, pa, pb) = (
        y.as_mut_ptr() as *mut f64,
        a.as_ptr() as *const f64,
        b.as_ptr() as *const f64,
    );
    let (s, sm) = (_mm256_set1_pd(scale), _mm256_set1_pd(mirror));
    let mut turn = fft_batch_turns(tw, n, d, 0);
    let mut k = 1;
    while k + 3 < m / 2 {
        let w = [turn(), turn(), turn(), turn()];
        // In the registers' order, 0, 2, 1, 3.
        let wr = _mm256_setr_pd(w[0].re, w[2].re, w[1].re, w[3].re);
        let wi = _mm256_setr_pd(w[0].im, w[2].im, w[1].im, w[3].im);
        // Slots k to k + 3: y += scale w (a b).
        let (ar, ai) = load_complex4(pa.add(2 * k));
        let (br, bi) = load_complex4(pb.add(2 * k));
        let (yr, yi) = load_complex4(py.add(2 * k));
        let pr = _mm256_sub_pd(_mm256_mul_pd(ar, br), _mm256_mul_pd(ai, bi));
        let pi = _mm256_add_pd(_mm256_mul_pd(ar, bi), _mm256_mul_pd(ai, br));
        let tr = _mm256_sub_pd(_mm256_mul_pd(wr, pr), _mm256_mul_pd(wi, pi));
        let ti = _mm256_add_pd(_mm256_mul_pd(wr, pi), _mm256_mul_pd(wi, pr));
        store_complex4(
            py.add(2 * k),
            _mm256_add_pd(yr, _mm256_mul_pd(tr, s)),
            _mm256_add_pd(yi, _mm256_mul_pd(ti, s)),
        );
        // Their mirrors m - k down to m - k - 3, under the same twiddles.
        let (ar, ai) = load_complex4_rev(pa.add(2 * (m - k)));
        let (br, bi) = load_complex4_rev(pb.add(2 * (m - k)));
        let (yr, yi) = load_complex4_rev(py.add(2 * (m - k)));
        let pr = _mm256_sub_pd(_mm256_mul_pd(ar, br), _mm256_mul_pd(ai, bi));
        let pi = _mm256_add_pd(_mm256_mul_pd(ar, bi), _mm256_mul_pd(ai, br));
        let tr = _mm256_sub_pd(_mm256_mul_pd(wr, pr), _mm256_mul_pd(wi, pi));
        let ti = _mm256_add_pd(_mm256_mul_pd(wr, pi), _mm256_mul_pd(wi, pr));
        store_complex4_rev(
            py.add(2 * (m - k)),
            _mm256_add_pd(yr, _mm256_mul_pd(tr, sm)),
            _mm256_add_pd(yi, _mm256_mul_pd(ti, sm)),
        );
        k += 4;
    }
    k
}

// An output's spectrum in the layout back to a packed transform, times 2: fft_batch_unpack undone on a
// product, as recombine does for one. The inverse transform's scale is then n = 2m, as fft_core's.
pub(crate) fn fft_batch_repack(y: &mut [Complex<f64>], tw: &[Complex<f64>]) {
    fft_batch_repack_ends(y);
    let from = simd_pairs!(fft_batch_repack_pairs_aarch, fft_batch_repack_pairs_x86; y, tw);
    fft_batch_repack_pairs(y, tw, from);
}

// fft_batch_repack on its scalar loops alone, for the tests.
#[cfg(test)]
pub(crate) fn fft_batch_repack_standard(y: &mut [Complex<f64>], tw: &[Complex<f64>]) {
    fft_batch_repack_ends(y);
    fft_batch_repack_pairs(y, tw, 1);
}

#[inline(always)]
fn fft_batch_repack_ends(y: &mut [Complex<f64>]) {
    let m = y.len();
    y[0] = Complex::new(y[0].re + y[0].im, y[0].re - y[0].im);
    y[m / 2] = y[m / 2].conj().scale(2.0);
}

// The pairs k..m/2 of fft_batch_repack, one at a time.
#[inline]
fn fft_batch_repack_pairs(y: &mut [Complex<f64>], tw: &[Complex<f64>], from: usize) {
    let m = y.len();
    for k in from..m / 2 {
        let (lo, hi) = repack_pair(y[k], y[m - k], tw[k]);
        y[k] = lo;
        y[m - k] = hi;
    }
}

// fft_batch_repack_pairs two pairs at a time, as recombine_pairs_aarch's second half.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn fft_batch_repack_pairs_aarch(y: &mut [Complex<f64>], tw: &[Complex<f64>]) -> usize {
    let m = y.len();
    debug_assert!(tw.len() >= m / 2);
    let p = y.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    let mut k = 1;
    while k + 1 < m / 2 {
        let (pkr, pki) = load_complex2(p.add(2 * k));
        let (pjr, pji) = load_complex2_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex2(t.add(2 * k));
        let (sr, si) = (vaddq_f64(pkr, pjr), vaddq_f64(pki, pji));
        let (dr, di) = (vsubq_f64(pkr, pjr), vsubq_f64(pki, pji));
        let dwr = vfmsq_f64(vmulq_f64(dr, wr), di, wi);
        let dwi = vfmaq_f64(vmulq_f64(dr, wi), di, wr);
        store_complex2(p.add(2 * k), vsubq_f64(sr, dwi), vaddq_f64(si, dwr));
        store_complex2_rev(p.add(2 * (m - k)), vaddq_f64(sr, dwi), vsubq_f64(dwr, si));
        k += 2;
    }
    k
}

// fft_batch_repack_pairs four pairs at a time, returning the first k it left; exact against the scalar
// loop.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn fft_batch_repack_pairs_x86(y: &mut [Complex<f64>], tw: &[Complex<f64>]) -> usize {
    let m = y.len();
    debug_assert!(tw.len() >= m / 2);
    let p = y.as_mut_ptr() as *mut f64;
    let t = tw.as_ptr() as *const f64;
    let mut k = 1;
    while k + 3 < m / 2 {
        let (pkr, pki) = load_complex4(p.add(2 * k));
        let (pjr, pji) = load_complex4_rev(p.add(2 * (m - k)));
        let (wr, wi) = load_complex4(t.add(2 * k));
        let (sr, si) = (_mm256_add_pd(pkr, pjr), _mm256_add_pd(pki, pji));
        let (dr, di) = (_mm256_sub_pd(pkr, pjr), _mm256_sub_pd(pki, pji));
        let dwr = _mm256_sub_pd(_mm256_mul_pd(dr, wr), _mm256_mul_pd(di, wi));
        let dwi = _mm256_add_pd(_mm256_mul_pd(dr, wi), _mm256_mul_pd(di, wr));
        store_complex4(p.add(2 * k), _mm256_sub_pd(sr, dwi), _mm256_add_pd(si, dwr));
        store_complex4_rev(
            p.add(2 * (m - k)),
            _mm256_add_pd(sr, dwi),
            _mm256_sub_pd(dwr, si),
        );
        k += 4;
    }
    k
}

// Whether an output's rounded coefficients y hold what its transform fused, mod the fold's prime:
// the sum of ±2^rest ya yb over its terms, on the operands as transformed (ys). Nothing wraps in
// a batch, so any prime holds. It tests the transform alone: the move down afterwards is the
// residue check's. rems keeps the operands' remainders for the call's other outputs.
fn fft_batch_fold_agrees<const I: usize>(
    y: &[Complex<f64>],
    ys: &[&[u64]; I],
    fused: impl Iterator<Item = (usize, usize, bool, u64)>,
    fold: &FftFold,
    rems: &mut [Option<u64>; I],
) -> bool {
    let p = fold.p;
    let mut want = 0;
    for (a, b, neg, rest) in fused {
        let ra = *rems[a].get_or_insert_with(|| fold.rem(ys[a]));
        let rb = *rems[b].get_or_insert_with(|| fold.rem(ys[b]));
        let term = fold_mul(fold_mul(ra, rb, p), fold_pow(2, rest, p), p);
        want = if neg {
            sub_mod(want, term, p)
        } else {
            add_mod(want, term, p)
        };
    }
    fft_fold_value(y, fold) == want
}

// The value of an output's n rounded coefficients, times 2^base, into out as a magnitude; returns
// whether it is negative. A term's coefficients stop below its value's top bit, which out has room
// for (batch_out_lens), so the coefficients out's limbs don't reach are zero, as a product's are.
fn fft_batch_write(y: &[Complex<f64>], out: &mut [u64], base: u64) -> bool {
    let (off, bit) = split_sh(base);
    let (low, region) = out.split_at_mut(off);
    low.fill(0);
    let neg = fft_batch_accumulate(y, region) < 0;
    if neg {
        twos_comp(region);
    }
    shl_buf(region, bit);
    neg
}

// An output's rounded coefficients summed into buf as two's complement: the limbs the transform
// reaches, and the signed carry extended over the rest. Returns the carry past buf, whose sign is
// the sum's.
fn fft_batch_accumulate(y: &[Complex<f64>], buf: &mut [u64]) -> i128 {
    let (body, tail) = buf.split_at_mut(buf.len().min(y.len() / 2));
    let mut carry = fft_accumulate_signed(y, body);
    for limb in tail {
        *limb = carry as u64;
        carry >>= 64;
    }
    carry
}

// fft_batch_write for an output that is shifted down: what the transform fused goes into scratch
// as two's complement, and batch_finish writes it.
fn fft_batch_write_shifted(y: &[Complex<f64>], out: &mut [u64], moves: (u64, u8)) -> bool {
    let mut guard = DynScratch::acquire();
    let acc = guard.get(batch_acc_len(out, moves));
    fft_batch_accumulate(y, acc);
    batch_finish(acc, out, moves)
}

// The limbs of an output's working sum (batch_finish's acc): out's above its base, two more, and
// one for each whole limb it moves down. The sum is the output times 2^down, with a sign, so two
// limbs hold it while down is under 127 bits: always on the FFT, where an output moves down 45
// bits at most (batch_max_down), and not on the NTT, where that is 189.
fn batch_acc_len(out: &[u64], (base, down): (u64, u8)) -> usize {
    out.len() - split_sh(base).0 + 2 + down as usize / 64
}

// The end of an output's write, for any engine; returns whether the output is negative. acc holds
// what the transform fused, W, in two's complement mod B^acc.len(), batch_acc_len limbs: W can be
// `down` bits longer than out, and has a sign. The sign comes off and W moves into place: down,
// which is exact, as every term carries that factor, or up to its base.
fn batch_finish(acc: &mut [u64], out: &mut [u64], (base, down): (u64, u8)) -> bool {
    debug_assert_eq!(acc.len(), batch_acc_len(out, (base, down)));
    let (off, bit) = split_sh(base);
    let (low, region) = out.split_at_mut(off);
    low.fill(0);
    let neg = acc[acc.len() - 1] >> 63 == 1;
    if neg {
        twos_comp(acc);
    }
    // Down by whole limbs too on the NTT: those are the limbs acc has past its two spare ones.
    let (limbs, bits) = split_sh(down as u64);
    if down != 0 {
        shr_buf(acc, bits);
    } else {
        shl_buf(acc, bit);
    }
    region.copy_from_slice(&acc[limbs..limbs + region.len()]);
    neg
}

// The inputs a live term reads, numbered in their own order (usize::MAX: none reads it), and how
// many.
fn batch_slots<const I: usize, const O: usize>(live: &BatchLive<I, O>) -> ([usize; I], usize) {
    let mut read = [false; I];
    for k in 0..O {
        for &(a, b, _) in live.of(k) {
            (read[a], read[b]) = (true, true);
        }
    }
    let mut used = 0;
    let slot = read.map(|read| if read { used += 1; used - 1 } else { usize::MAX });
    (slot, used)
}

// The inputs with a slot, in their slots' order.
fn batch_read<const I: usize>(slot: &[usize; I]) -> impl Iterator<Item = usize> + Send + '_ {
    (0..I).filter(|&i| slot[i] != usize::MAX)
}

// Whether a pre-shift carries a trimmed input into a limb past its own, from its top limb: the
// bits it shifts out of that limb aren't all zero. The shape counts the limb and the copy holds
// it, by this one test.
fn batch_carry(top: u64, pre: u8) -> bool {
    pre != 0 && top >> (64 - pre) != 0
}

// The limbs each input's shifted copy takes (batch_operands): none for an input no live term
// reads or one without a pre-shift, and one past its own where the shift carries into a new limb.
fn batch_copy_lens<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    slot: &[usize; I],
    shape: &BatchShape<I, O>,
) -> [usize; I] {
    std::array::from_fn(|i| {
        let (x, pre) = (inputs[i], shape.pre[i]);
        match slot[i] == usize::MAX || pre == 0 || x.is_empty() {
            true => 0,
            false => x.len() + x.last().is_some_and(|&top| batch_carry(top, pre)) as usize,
        }
    })
}

// The operands as transformed. An input with a copy (of batch_copy_lens limbs) is shifted up into
// it by its pre-shift, the limb the shift carries into at its top; one without is read as it is.
fn batch_operands<'a, const I: usize>(
    inputs: &[&'a [u64]; I],
    copies: [&'a mut [u64]; I],
    pre: &[u8; I],
) -> [&'a [u64]; I] {
    let mut next = 0;
    copies.map(|copy| {
        let i = next;
        next += 1;
        if copy.is_empty() {
            return inputs[i];
        }
        let len = inputs[i].len();
        copy[..len].copy_from_slice(inputs[i]);
        let carry = shl_buf(&mut copy[..len], pre[i]);
        // The copy is a limb longer exactly where the shift carries (batch_copy_lens).
        match copy.get_mut(len) {
            Some(top) => *top = carry,
            None => debug_assert_eq!(carry, 0),
        }
        &*copy
    })
}

// The tasks a batch with these many inputs transformed and outputs hands to the pool when its
// stages run side by side: every transform past the first of its stage, a helper asked for each
// (each_task).
pub(crate) fn batch_handed(used: usize, outs: usize) -> usize {
    used.saturating_sub(1) + outs.saturating_sub(1)
}

// Whether the FFT batch runs its transforms side by side, at an explicit `batch.fft_par`
// (invariant 6): when the transforms it would hand to the pool hold more points than that. What
// the pool saves grows with those points, and what it costs is paid a call.
pub(crate) fn fft_batch_par_at(handed_points: usize, fft_par: usize) -> bool {
    handed_points > fft_par
}

// Whether the FFT batch runs a stage side by side: past its gate, on a pool with a thread to hand
// a task to (each_task). The engines' rule and their price's. The pool is asked only past the
// gate, so a small batch never starts it.
fn fft_batch_runs_par(handed_points: usize, fft_par: usize) -> bool {
    fft_batch_par_at(handed_points, fft_par) && rayon::current_num_threads() > 1
}

// The first stage of a batch on the FFT: each operand a live term reads (ys, as transformed), to
// its spectrum in its slot of `spectra`, m points each, with that many helpers from the pool
// (each_task).
fn fft_batch_forward<const I: usize>(
    ys: &[&[u64]; I],
    slot: &[usize; I],
    spectra: &mut [Complex<f64>],
    m: usize,
    (fwd, tw, fft_scratch): (&dyn Fft<f64>, &[Complex<f64>], usize),
    helpers: usize,
) {
    each_task(helpers, spectra.chunks_exact_mut(m).zip(batch_read(slot)), |(x, i), guard| {
        debug_assert!(2 * ys[i].len() <= m);
        decompose_packed(ys[i], x);
        fwd.process_with_scratch(x, as_points(guard.get(2 * fft_scratch)));
        fft_batch_unpack(x, tw);
    });
}

// The fold check's state through a stage's inverses: its prime, and the operands' remainders,
// each built by the first inverse to need it.
type FftBatchFold<const I: usize> = (Option<FftFold>, [Option<u64>; I]);

// What the second stage of a batch on the FFT reads: the operands as transformed, their slots in
// the spectra (m points each), the inverse of n digits with its twiddles and rustfft's scratch,
// and whether the fold check can refuse a result.
struct FftBatchInverse<'a, const I: usize> {
    ys: &'a [&'a [u64]; I],
    slot: &'a [usize; I],
    spectra: &'a [Complex<f64>],
    m: usize,
    n: usize,
    bwd: &'a dyn Fft<f64>,
    tw: &'a [Complex<f64>],
    fft_scratch: usize,
    checked: bool,
}

impl<const I: usize> FftBatchInverse<'_, I> {
    // One sum of terms (a, b, negative, the shift left to the transform), whole: summed from the
    // spectra, one inverse, its rounding, and the fold check where that is due. The digits, in
    // `work`'s first m points, or None when `checked` and the check refused them.
    fn sum<'w, It: Iterator<Item = (usize, usize, bool, u64)>>(
        &self,
        terms: impl Fn() -> It,
        work: &'w mut [Complex<f64>],
        fold: &mut FftBatchFold<I>,
    ) -> (Option<&'w [Complex<f64>]>, FftRounding) {
        let (m, tw) = (self.m, self.tw);
        let spectrum = |i: usize| &self.spectra[self.slot[i] * m..][..m];
        let (y, scratch) = work.split_at_mut(m);
        y.fill(Complex::zero());
        for (a, b, neg, rest) in terms() {
            let (d, rho) = FFT_DIGITS.split(rest);
            let scale = (1u64 << rho) as f64;
            let scale = if neg { -scale } else { scale };
            fft_batch_add_term(y, spectrum(a), spectrum(b), d as usize, scale, tw);
        }
        fft_batch_repack(y, tw);
        self.bwd.process_with_scratch(y, scratch);
        let err = scale_and_round(y, self.n as f64);
        let rounding = fft_fold_judge_with(err, self.checked, || {
            let prime = fold.0.get_or_insert_with(|| FftFold::new(FFT_FOLD_PLAIN));
            fft_batch_fold_agrees(y, self.ys, terms(), prime, &mut fold.1)
        });
        let refused = self.checked && rounding.fold_failed;
        ((!refused).then_some(&*y), rounding)
    }

    // The stage's tasks: with `helpers`, side by side, each with scratch and a fold check's state
    // of its own; with none, in turn on one of each. A task does what the loop does, so the bits
    // are the same either way.
    fn each<T: Send>(
        &self,
        helpers: Option<usize>,
        tasks: impl Iterator<Item = T> + Send,
        run: impl Fn(T, &mut [Complex<f64>], &mut FftBatchFold<I>) + Sync,
    ) {
        let limbs = 2 * (self.m + self.fft_scratch);
        match helpers {
            Some(helpers) => each_task(helpers, tasks, |task, guard| {
                run(task, as_points(guard.get(limbs)), &mut (None, [None; I]))
            }),
            None => {
                let mut guard = DynScratch::acquire();
                let work = as_points(guard.get(limbs));
                let mut fold = (None, [None; I]);
                tasks.for_each(|task| run(task, work, &mut fold));
            }
        }
    }
}

// A component on the FFT with each of its distinct products on an inverse transform of its own,
// from the spectra every product shares (BatchPick::Apart): then term by term's sums, over
// products it copies where it would have multiplied (batch_terms). The transforms are the
// longest product's and not the longest shifted sum's, which is what a fused output costs on a
// pool, where a stage lasts as long as its longest transform; and each product meets the FFT's
// bound alone. For trimmed inputs, outputs in full and a shape from fft_shape_apart. Per output
// as fft_batch gives it: its sign, or None (out untouched) when `checked` and one of its
// products fails the fold check; and the worst of its products' roundings.
fn fft_batch_apart<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    checked: bool,
    fft_par: usize,
) -> [(Option<bool>, FftRounding); O] {
    assert!(shape.digits <= 1 << 28, "a batch of 2^28 digits or more");
    let (slot, used) = batch_slots(live);
    let (index, products, limbs) = batch_pairs(live);
    let n = find_fft_size(shape.digits as usize);
    let m = n / 2;
    let (fwd, bwd, tw, fft_scratch) = FFT_CACHE.with(|cell| cell.borrow_mut().prep_shared(m));
    let (fwd, bwd, tw) = (&*fwd, &*bwd, &*tw);
    let par = fft_batch_runs_par(batch_handed(used, products) * m, fft_par);
    let helpers = |tasks: usize| if par { tasks - 1 } else { 0 };

    let mut guard = DynScratch::acquire();
    let spectra = as_points(guard.get(2 * m * used));
    fft_batch_forward(inputs, &slot, spectra, m, (fwd, tw, fft_scratch), helpers(used));

    // Each product from its two spectra, whole, into a buffer of its own: one inverse, the fold
    // check and the write. `got` is whether it passed, and its rounding, by its number.
    let pairs = || (0..I).flat_map(|a| (a..I).map(move |b| (a, b))).filter(|&(a, b)| index[a][b] != usize::MAX);
    let mut made = DynScratch::acquire();
    let mut bufs = made.get_split_vec(pairs().map(|(a, b)| inputs[a].len() + inputs[b].len()));
    debug_assert_eq!(bufs.iter().map(|buf| buf.len()).sum::<usize>(), limbs);
    let stage = FftBatchInverse { ys: inputs, slot: &slot, spectra: &*spectra, m, n, bwd, tw, fft_scratch, checked };
    let mut got = [[(false, FftRounding::default()); I]; I];
    let tasks = pairs().zip(bufs.iter_mut().map(|buf| &mut **buf)).zip(got.as_flattened_mut());
    stage.each(par.then(|| helpers(products)), tasks, |(((a, b), buf), cell), work, fold| {
        let (y, rounding) = stage.sum(|| std::iter::once((a, b, false, 0)), work, fold);
        if let Some(y) = y {
            let neg = fft_batch_write(y, buf, 0);
            debug_assert!(!neg, "a product is no sum");
        }
        *cell = (y.is_some(), rounding);
    });
    let got = |a: usize, b: usize| got.as_flattened()[index[a][b]];

    // The outputs whose products all passed, summed as term by term sums them.
    let passed = |k: usize| live.of(k).iter().all(|&(a, b, _)| got(a, b).0);
    let whole: [bool; O] = std::array::from_fn(|k| !live.of(k).is_empty() && passed(k));
    let most = 2 * inputs.iter().map(|x| x.len()).max().unwrap_or(0);
    let mut sums = DynScratch::acquire();
    let copy = |a: usize, b: usize, from: usize, prod: &mut [u64]| {
        debug_assert_eq!(from, 0, "an output in full reads its products whole");
        prod.copy_from_slice(&bufs[index[a][b]][..prod.len()]);
    };
    let signs = batch_terms(inputs, forms, outputs, &whole, &[0; O], sums.get(most), copy);
    std::array::from_fn(|k| {
        let worst = live.of(k).iter().map(|&(a, b, _)| got(a, b).1).fold(FftRounding::default(), |w, r| {
            FftRounding {
                err: w.err.max(r.err),
                fold_failed: w.fold_failed || r.fold_failed,
            }
        });
        // (An output with no live term passes, and term by term left it alone.)
        (passed(k).then_some(signs[k]), worst)
    })
}

// The batch on shared transforms, for trimmed inputs and a shape with a live term. Per output: its
// sign, or None (out untouched) when `checked` and its rounding fails the fold check, which the
// caller redoes; and its rounding. Past `fft_par` points handed to the pool (fft_batch_par_at)
// the inputs' transforms run side by side, then the outputs' sums, inverses and writes
// (each_task): a task does what the loop does, so the bits are the same either way.
fn fft_batch<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    checked: bool,
    fft_par: usize,
) -> [(Option<bool>, FftRounding); O] {
    // The raw entries run past the limits, but not past memory.
    assert!(shape.digits <= 1 << 28, "a batch of 2^28 digits or more");
    // A buffer for each input a live term reads.
    let (slot, used) = batch_slots(live);
    // The operands as transformed, the shifted ones in scratch.
    let mut copies = DynScratch::acquire();
    let bufs = copies.get_splits(batch_copy_lens(inputs, &slot, shape));
    let ys = batch_operands(inputs, bufs, &shape.pre);
    let n = find_fft_size(shape.digits as usize);
    let m = n / 2;
    let (fwd, bwd, tw, fft_scratch) = FFT_CACHE.with(|cell| cell.borrow_mut().prep_shared(m));
    let (fwd, bwd, tw) = (&*fwd, &*bwd, &*tw);
    let outs = shape.outs();
    let par = fft_batch_runs_par(batch_handed(used, outs) * m, fft_par);

    // Each input a live term reads, to its spectrum in its slot.
    let mut guard = DynScratch::acquire();
    let spectra = as_points(guard.get(2 * m * used));
    let helpers = |tasks: usize| if par { tasks - 1 } else { 0 };
    fft_batch_forward(&ys, &slot, spectra, m, (fwd, tw, fft_scratch), helpers(used));

    // Each output from the spectra: its terms' sum, one inverse, the checks and the write.
    let stage = FftBatchInverse { ys: &ys, slot: &slot, spectra: &*spectra, m, n, bwd, tw, fft_scratch, checked };
    let mut done = [(Some(false), FftRounding::default()); O];
    let tasks = outputs
        .iter_mut()
        .zip(&mut done)
        .zip(shape.base)
        .enumerate()
        .filter_map(|(k, ((out, done), base))| base.map(|base| (k, base, &mut **out, done)));
    stage.each(par.then(|| helpers(outs)), tasks, |(k, base, out, done), work, fold| {
        let (y, rounding) = stage.sum(|| batch_fused(shape, live, k), work, fold);
        // Written in place unless the output moves down.
        let neg = y.map(|y| match shape.down[k] {
            0 => fft_batch_write(y, out, base),
            down => fft_batch_write_shifted(y, out, (base, down)),
        });
        *done = (neg, rounding);
    });
    done
}

// Where an output computed from its limb `floor` up reads a term's product of `full` limbs: from
// the product's limb that the term's whole limbs of shift put at the floor. None for a term that
// lies under the floor but for the bits of its shift, which is dropped: it is under 2^64 B^floor.
fn batch_term_from(full: usize, c: Coef, floor: usize) -> Option<usize> {
    let from = floor.saturating_sub(split_sh(c.sh).0);
    (from < full).then_some(from)
}

// Each output's use of the product x_a x_b, of `full` limbs, among the outputs `which` selects,
// each computed from its limb `floor` up: its coefficient, and the product's limb it reads from.
// With them the lowest of those limbs, which the product is made from. None where no output
// reads it.
type BatchUses<const O: usize> = ([Option<(Coef, usize)>; O], usize);

fn batch_uses<const I: usize, const O: usize>(
    forms: &[Form<I>; O],
    (a, b): (usize, usize),
    full: usize,
    which: &[bool; O],
    floor: &[usize; O],
) -> Option<BatchUses<O>> {
    let uses: [Option<(Coef, usize)>; O] = std::array::from_fn(|k| {
        let c = forms[k].0[a][b].filter(|_| which[k])?;
        Some((c, batch_term_from(full, c, floor[k])?))
    });
    let from = uses.iter().flatten().map(|&(_, from)| from).min()?;
    Some((uses, from))
}

// The output a product is made in (batch_terms): the first that has no term yet, has the product
// at a whole-limb shift and reads it from the limb it is made from. The product's limbs are then
// that output's, with no pass to put them there. `fresh` marks the outputs with no term yet.
fn batch_direct<const O: usize>(
    uses: &[Option<(Coef, usize)>; O],
    fresh: &[bool; O],
    from: usize,
) -> Option<usize> {
    (0..O).find(|&k| fresh[k] && matches!(uses[k], Some((c, at)) if c.sh % 64 == 0 && at == from))
}

// The outputs `which` selects, term by term: each product once, made in the first output that
// can take it as its own limbs (batch_direct) or in `prod`, and added into or taken from every
// other output that has it, at its shift. An output is two's complement under a signed top word
// until its last term, then a magnitude. Exact where every floor is 0.
//
// `floor[k]` is the limb output k is computed from (BatchWindows); its limbs under it are left
// alone. `product(a, b, from, buf)` gives x_a x_b from its limb `from` up, the lowest an output
// reads (buf those limbs, or prod's where that is less: a static product's cap), within a few
// units of that limb. A use that starts higher skips the limbs under its own floor.
fn batch_terms<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    outputs: &mut [&mut [u64]; O],
    which: &[bool; O],
    floor: &[usize; O],
    prod: &mut [u64],
    product: impl Fn(usize, usize, usize, &mut [u64]),
) -> [bool; O] {
    // An output whose first product went in under a minus sign holds its sum negated (`flip`),
    // which spares that product a pass: its later terms go in with their signs turned.
    let (mut top, mut fresh, mut flip) = ([0i64; O], *which, [false; O]);
    for a in 0..I {
        for b in a..I {
            if inputs[a].is_empty() || inputs[b].is_empty() {
                continue;
            }
            let full = inputs[a].len() + inputs[b].len();
            let Some((uses, from)) = batch_uses(forms, (a, b), full, which, floor) else {
                continue;
            };
            let len = (full - from).min(prod.len());
            // Made in an output where its buffer has the product's limbs (an engine called alone
            // may be handed a limb less, the product's top limb being zero), at the output's
            // limb `at`.
            let direct = batch_direct(&uses, &fresh, from).and_then(|k| {
                let (c, _) = uses[k]?;
                let at = from + split_sh(c.sh).0;
                (outputs[k].len() >= at + len).then_some((k, at, c.neg))
            });
            match direct {
                Some((k, at, neg)) => {
                    let out = &mut *outputs[k];
                    out[floor[k]..at].fill(0);
                    out[at + len..].fill(0);
                    product(a, b, from, &mut out[at..at + len]);
                    (fresh[k], flip[k]) = (false, neg);
                }
                None => product(a, b, from, &mut prod[..len]),
            }
            for k in 0..O {
                let Some((c, _)) = uses[k].filter(|_| direct.map(|d| d.0) != Some(k)) else {
                    continue;
                };
                let (made, out) = match direct {
                    Some((d, at, _)) => {
                        let [made, out] = outputs.get_disjoint_mut([d, k]).expect("two outputs");
                        (&made[at..at + len], &mut **out)
                    }
                    None => (&prod[..len], &mut *outputs[k]),
                };
                if std::mem::take(&mut fresh[k]) {
                    out[floor[k]..].fill(0);
                }
                // made[0] is the output's limb `at`: past its floor, or `skip` limbs under it.
                let (limbs, bit) = split_sh(c.sh);
                let at = from + limbs;
                let (skip, off) = (floor[k].saturating_sub(at), at.max(floor[k]));
                let made = &made[..buf_len(made)];
                let made = &made[skip.min(made.len())..];
                let region = &mut out[off..];
                top[k] += match (c.neg != flip[k], bit) {
                    (false, 0) => add_buf(region, made) as i64,
                    (true, 0) => -(sub_buf(region, made) as i64),
                    (false, _) => add_mul(region, made, 1 << bit) as i64,
                    (true, _) => -(sub_mul(region, made, 1 << bit) as i64),
                };
            }
        }
    }
    std::array::from_fn(|k| {
        if !which[k] {
            return false;
        }
        let above = floor[k].min(outputs[k].len());
        let out = &mut outputs[k][above..];
        // No term reached it.
        if fresh[k] {
            out.fill(0);
            return false;
        }
        debug_assert!(
            top[k] == 0 || top[k] == -1,
            "an output too short for its form"
        );
        if top[k] < 0 {
            twos_comp(out);
        }
        // What it held is minus its value where it is flipped.
        match top[k] < 0 {
            true => !flip[k],
            false => flip[k] && buf_len(out) != 0,
        }
    })
}

// batch_terms on the dynamic products: where a batch a dynamic engine can't vouch for goes, and
// what redoes an output that fails a check. A product read from limb 0 is sqr_dyn's or mul_dyn's;
// one from higher is hi_sqr_dyn's or hi_mul_dyn's window and top limb (`hi_alg`).
fn batch_terms_dyn<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    outputs: &mut [&mut [u64]; O],
    which: &[bool; O],
    floor: &[usize; O],
) -> [bool; O] {
    let most = 2 * inputs.iter().map(|x| x.len()).max().unwrap_or(0);
    let mut guard = DynScratch::acquire();
    let product = |a: usize, b: usize, from: usize, prod: &mut [u64]| {
        let (x, y) = (inputs[a], inputs[b]);
        if from == 0 {
            match a == b {
                true => sqr_dyn(x, prod),
                false => mul_dyn(x, y, prod),
            };
        } else {
            let (window, top) = prod.split_at_mut(prod.len() - 1);
            top[0] = match a == b {
                true => hi_sqr_dyn(x, window),
                false => hi_mul_dyn(x, y, window),
            };
        }
    };
    batch_terms(inputs, forms, outputs, which, floor, guard.get(most), product)
}

// batch_terms on sqr_static and mul_static, a product made in its output or in a buffer of N
// limbs: where a batch the static engine can't run on its transforms goes. A product's limbs
// past N are zero for outputs within N, as it is no longer than the output it goes into.
fn batch_terms_static<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    outputs: &mut [&mut [u64]; O],
    which: &[bool; O],
) -> [bool; O] {
    let mut prod = StaticScratch::<N>::new();
    let product = |a: usize, b: usize, _: usize, prod: &mut [u64]| {
        let top = if a == b {
            sqr_static::<N>(inputs[a], prod)
        } else {
            mul_static::<N>(inputs[a], inputs[b], prod)
        };
        debug_assert_eq!(top, 0, "a product longer than N limbs");
    };
    // SAFETY: a product is written whole before batch_terms reads it.
    batch_terms(inputs, forms, outputs, which, &[0; O], unsafe { prod.get(N) }, product)
}

// Whether a written output (its magnitude, and its sign) holds its form's value mod the NTT
// primes: the residue check of fft_entry for a sum of products.
fn batch_residues_agree<const I: usize>(
    residues: &[Residues; I],
    terms: &[LiveTerm],
    out: &[u64],
    neg: bool,
) -> bool {
    let mut want = Residues::ZERO;
    for &(a, b, c) in terms {
        let term = residues[a].mul(residues[b]).shl_bits(c.sh);
        want = if c.neg {
            want.sub(term)
        } else {
            want.add(term)
        };
    }
    let got = Residues::of(out);
    want == if neg { Residues::ZERO.sub(got) } else { got }
}

/// The dynamic batch entry: every output k = its form's value, the sum of ±2^sh·x_a·x_b over
/// `forms[k]`'s terms. Returns each output's sign (true: negative); the buffer holds its
/// magnitude. Inputs need not be trimmed.
///
/// An output of [`batch_out_lens`] limbs or more is exact, zero above its value. A shorter one
/// is a **window**, a high product: the top `out.len()` of those limbs, within one unit of its
/// lowest (a value within a unit of zero may read either sign), placed by the inputs' lengths as
/// given, never by their limbs.
///
/// Outputs that share no input are done apart. A single product goes to `mul_dyn` or `sqr_dyn`
/// (`hi_mul_dyn`, `hi_sqr_dyn` for a window); any other group to the shared transforms of
/// [`fft_batch_mul`] or [`ntt_batch_mul_dyn`], or term by term.
pub fn batch_mul_dyn<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> [bool; O] {
    batch_mul_dyn_at(inputs, forms, outputs, None, &BatchKnobs::read()).map(|(neg, _)| neg)
}

// batch_mul_dyn at explicit knobs, with each output's route beside its sign. `forced` sends every
// component that isn't one product to the FFT under that split, sound or not: the tests' way to
// a wrong FFT output and its redo. A call with a window runs its cut inputs' batch
// (BatchWindows), a window's output made in scratch and its top limbs copied out.
pub(crate) fn batch_mul_dyn_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    forced: Option<BatchSplit<I>>,
    kn: &BatchKnobs,
) -> [(bool, BatchRoute); O] {
    let given = inputs.map(|x| x.len());
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let cut = batch_call_cuts(&given, &live, forms, &outputs.each_ref().map(|out| out.len()));
    if cut == [0; O] {
        return batch_run(&inputs, forms, &live, &[0; O], &mut outputs, forced, kn);
    }
    let (win, cut_inputs, cut_live) = batch_cut(&inputs, &live.lens, forms, &cut);
    let cut_lens = cut_live.out_lens();
    let mut guard = DynScratch::acquire();
    let sizes: [usize; O] = std::array::from_fn(|k| if cut[k] == 0 { 0 } else { cut_lens[k] });
    let mut scratch = guard.get_splits(sizes);
    let done = {
        let mut bufs = scratch.each_mut().into_iter().zip(outputs.each_mut());
        let mut work: [&mut [u64]; O] = std::array::from_fn(|k| {
            let (scratch, out) = bufs.next().unwrap();
            match cut[k] {
                0 => &mut **out,
                _ => &mut **scratch,
            }
        });
        batch_run(&cut_inputs, &win.forms, &cut_live, &win.floor, &mut work, forced, kn)
    };
    for k in (0..O).filter(|&k| cut[k] != 0) {
        let window = scratch[k].get(cut[k] - win.base[k]..).unwrap_or(&[]);
        let n = window.len().min(outputs[k].len());
        outputs[k][..n].copy_from_slice(&window[..n]);
        outputs[k][n..].fill(0);
    }
    done
}

// A call with an output shorter than its full length (batch_out_lens): a window, its top limbs,
// computed only from its floor, HI_MUL_GUARD_LIMBS under the window's lowest limb. A term under
// an output's floor is dropped, and an input loses the low limbs no term needs to reach its
// output's floor. Each loses under 2^64 B^floor of a term, so a window is off by a unit at most.
//
// What is left is an exact batch of its own, the cut inputs under `forms` (each term's shift
// less the limbs cut from it), which every way runs as any other: the transforms in full, term
// by term from each output's floor. Shifts move by whole limbs, so the solver's system is the
// call's.
pub(crate) struct BatchWindows<const I: usize, const O: usize> {
    // The low limbs each input loses: all of them where no term reads it.
    pub(crate) drop: [usize; I],
    // The cut inputs' batch, and the limb of each of the call's outputs its limb 0 is, at or
    // under the lowest limb of the window.
    pub(crate) forms: [Form<I>; O],
    pub(crate) base: [usize; O],
    // The limb of that batch's output it is computed from: 0 for an output in full.
    pub(crate) floor: [usize; O],
}

impl<const I: usize, const O: usize> BatchWindows<I, O> {
    // For inputs of `lens` limbs, trimmed, and outputs whose buffers leave out their low `cut`
    // limbs.
    pub(crate) fn new(lens: &[usize; I], forms: &[Form<I>; O], cut: &[usize; O]) -> Self {
        let floor = cut.map(|c| c.saturating_sub(HI_MUL_GUARD_LIMBS));
        // Output k's terms that reach its floor, with their shifts' whole limbs.
        let kept = |k: usize| {
            forms[k].terms().filter_map(move |(a, b, c)| {
                let live = lens[a] != 0 && lens[b] != 0;
                batch_term_from(lens[a] + lens[b], c, floor[k]).filter(|_| live)?;
                Some((a, b, c, split_sh(c.sh).0))
            })
        };
        // An input keeps what the term that reads lowest needs: cutting z limbs of x_a loses under
        // B^(z + l_b) of x_a x_b.
        let mut drop = *lens;
        for k in 0..O {
            for (a, b, _, limbs) in kept(k) {
                drop[a] = drop[a].min(floor[k].saturating_sub(lens[b] + limbs));
                drop[b] = drop[b].min(floor[k].saturating_sub(lens[a] + limbs));
            }
        }
        let (mut cut_forms, mut base) = ([Form::<I>::zero(); O], *cut);
        for k in 0..O {
            for (a, b, _, limbs) in kept(k) {
                base[k] = base[k].min(limbs + drop[a] + drop[b]);
            }
            for (a, b, c, limbs) in kept(k) {
                let up = (limbs + drop[a] + drop[b] - base[k]) as u64;
                cut_forms[k].0[a][b] = Some(Coef { sh: 64 * up + c.sh % 64, neg: c.neg });
            }
        }
        let floor = std::array::from_fn(|k| floor[k].saturating_sub(base[k]));
        BatchWindows { drop, forms: cut_forms, base, floor }
    }
}

// The low limbs each output's buffer leaves out of its full length, for inputs of the lengths
// given: 0 for an output in full, more for a window.
pub(crate) fn batch_cuts<const I: usize, const O: usize>(
    given: &[usize; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
) -> [usize; O] {
    let full = batch_lens_of(given, forms);
    std::array::from_fn(|k| full[k].saturating_sub(out_lens[k]))
}

// batch_cuts for a call whose trimmed inputs' live terms are `live`, which give the full lengths
// with no walk of the forms unless an input came with zero limbs on top: its windows go by its
// length as given.
fn batch_call_cuts<const I: usize, const O: usize>(
    given: &[usize; I],
    live: &BatchLive<I, O>,
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
) -> [usize; O] {
    if *given != live.lens {
        return batch_cuts(given, forms, out_lens);
    }
    let full = live.out_lens();
    std::array::from_fn(|k| full[k].saturating_sub(out_lens[k]))
}

// A call with windows as it is run: the windows, the cut inputs (each trimmed input's limbs above
// those it loses) and their live terms under the cut forms.
type BatchCut<'a, const I: usize, const O: usize> =
    (BatchWindows<I, O>, [&'a [u64]; I], BatchLive<I, O>);

fn batch_cut<'a, const I: usize, const O: usize>(
    inputs: &[&'a [u64]; I],
    lens: &[usize; I],
    forms: &[Form<I>; O],
    cut: &[usize; O],
) -> BatchCut<'a, I, O> {
    let (win, live) = batch_cut_lens(lens, forms, cut);
    let cut_inputs: [&[u64]; I] = std::array::from_fn(|i| &inputs[i][win.drop[i]..]);
    (win, cut_inputs, live)
}

// batch_cut from the inputs' lengths alone, which are all a price has: the windows, and the cut
// inputs' live terms (with their lengths) under the cut forms.
#[inline]
fn batch_cut_lens<const I: usize, const O: usize>(
    lens: &[usize; I],
    forms: &[Form<I>; O],
    cut: &[usize; O],
) -> (BatchWindows<I, O>, BatchLive<I, O>) {
    let win = BatchWindows::new(lens, forms, cut);
    let live = BatchLive::new(&win.forms, &std::array::from_fn(|i| lens[i] - win.drop[i]));
    (win, live)
}

// A batch's components: for each c, its outputs, the first of them and whether it is one product.
type BatchGroup<const O: usize> = ([bool; O], usize, bool);

fn batch_group<const I: usize, const O: usize>(
    live: &BatchLive<I, O>,
    group: &[Option<usize>; O],
    c: usize,
) -> Option<BatchGroup<O>> {
    let member = group.map(|g| g == Some(c));
    let first = member.iter().position(|&m| m)?;
    let single = member.iter().filter(|&&m| m).count() == 1 && live.of(first).len() == 1;
    Some((member, first, single))
}

// A batch's components, each on its way: the call's own batch, or its cut inputs' under windows,
// where `floor` is the limb each output is computed from (BatchWindows; 0 for one in full).
// Returns each output's sign and route.
fn batch_run<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    floor: &[usize; O],
    outputs: &mut [&mut [u64]; O],
    forced: Option<BatchSplit<I>>,
    kn: &BatchKnobs,
) -> [(bool, BatchRoute); O] {
    let group = batch_components(live);
    let mut done = [(false, BatchRoute::Terms); O];
    for k in (0..O).filter(|&k| group[k].is_none()) {
        outputs[k].fill(0);
    }
    for c in 0..I {
        let Some((member, first, single)) = batch_group(live, &group, c) else {
            continue;
        };
        // One product in full: straight from the product's entry.
        if single && floor[first] == 0 {
            let term = live.of(first)[0];
            let neg = batch_single(inputs, term, outputs[first], mul_dyn, sqr_dyn);
            done[first] = (neg, BatchRoute::Single);
            continue;
        }
        let part = &*live.only(&member);
        // One product as a window is its high product, which term by term makes.
        let pick = match (single, forced) {
            (true, _) => BatchPick::Terms,
            (_, Some(split)) => BatchPick::Fft(fft_shape(inputs, part, split)),
            (_, None) => batch_pick(inputs, forms, &member, part, kn, floor),
        };
        let ran = match pick {
            BatchPick::Terms => {
                let route = if single { BatchRoute::Single } else { BatchRoute::Terms };
                batch_terms_dyn(inputs, forms, outputs, &member, floor).map(|neg| (neg, route))
            }
            BatchPick::Ntt(ntt) => {
                ntt_batch_dyn(inputs, part, outputs, &ntt, kn.par.1).map(|neg| (neg, BatchRoute::Ntt))
            }
            BatchPick::Fft(fft) => {
                fft_batch_checked(inputs, forms, part, outputs, &fft, BatchRoute::Fft, true, kn.par.0, Some(kn.par.1))
            }
            BatchPick::Apart(fft) => {
                fft_batch_checked(inputs, forms, part, outputs, &fft, BatchRoute::Apart, true, kn.par.0, Some(kn.par.1))
            }
        };
        for k in (0..O).filter(|&k| member[k]) {
            done[k] = ran[k];
        }
    }
    done
}

/// Whether a batch of one component goes term by term unpriced, by the dispatcher's own floors
/// (`batch_terms_at` at `batch.terms_to` and `batch.sparse_to`): its longest input, its terms and
/// its transforms (its inputs and its outputs). For a caller with products of its own under the
/// floor, where the dispatcher's entry costs more than it can save: two knobs and no operand
/// are read.
pub fn batch_floored(longest: usize, terms: usize, transforms: usize) -> bool {
    batch_terms_at(longest, terms, transforms, (k::batch::terms_to(), k::batch::sparse_to()))
}

/// `batch_mul_dyn`'s predicted ns for a batch of inputs of these lengths, each full to its top
/// limb, into outputs of `out_lens` limbs (usize::MAX: in full; under an output's
/// [`batch_out_lens`], a window): a single product at its entry's price, or its high product's
/// as a window; any other component at its pick's, which is the dispatcher's own up to the top
/// limbs' bits, on the cut inputs where there is a window. For a cost model with no operands yet
/// (binary splitting's merges, rect's powers).
pub fn batch_forms_ns<const I: usize, const O: usize>(
    lens: &[usize; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
    kn: &BatchKnobs,
) -> f64 {
    // A batch as it is run: its components, each output computed from its limb `floor`.
    let price = |forms: &[Form<I>; O], live: &BatchLive<I, O>, floor: &[usize; O]| {
        let (group, lens) = (batch_components(live), &live.lens);
        let mut ns = 0.0;
        for c in 0..I {
            match batch_group(live, &group, c) {
                None => {}
                Some((_, first, true)) if floor[first] == 0 => {
                    let (a, b, _) = live.of(first)[0];
                    ns += match a == b {
                        true => kn.sqr_ns(lens[a]),
                        false => kn.mul_ns(lens[a], lens[b]),
                    };
                }
                // One product as a window is its high product, which term by term makes.
                Some((member, _, true)) => ns += kn.terms_ns_of(forms, lens, &member, floor),
                Some((member, _, false)) => {
                    let part = &*live.only(&member);
                    ns += batch_decide(&[u64::MAX; I], forms, &member, part, kn, true, floor).1;
                }
            }
        }
        ns
    };
    let live = BatchLive::new(forms, lens);
    let cut = batch_call_cuts(lens, &live, forms, out_lens);
    if cut == [0; O] {
        return price(forms, &live, &[0; O]);
    }
    let (win, cut_live) = batch_cut_lens(lens, forms, &cut);
    price(&win.forms, &cut_live, &win.floor)
}

// A component that is one product: ±2^sh x_a x_b from the product or square entry, straight into
// out above the shift's limbs. Returns its sign, which is the term's, as the product isn't zero.
fn batch_single<const I: usize>(
    inputs: &[&[u64]; I],
    (a, b, c): (usize, usize, Coef),
    out: &mut [u64],
    mul: impl Fn(&[u64], &[u64], &mut [u64]) -> u64,
    sqr: impl Fn(&[u64], &mut [u64]) -> u64,
) -> bool {
    let (off, bit) = split_sh(c.sh);
    let (low, region) = out.split_at_mut(off);
    low.fill(0);
    let top = match a == b {
        true => sqr(inputs[a], region),
        false => mul(inputs[a], inputs[b], region),
    };
    let carry = shl_buf(region, bit);
    debug_assert!(top == 0 && carry == 0, "an output too short for its form");
    c.neg
}

/// The FFT batch engine: every output k = its form's value on transforms the outputs share.
/// Returns each output's sign (true: negative); the buffer holds its magnitude, zero above it,
/// and must have [`batch_out_lens`] limbs or more. Inputs need not be trimmed.
///
/// It runs on the 16-bit FFT while [`fft_batch_sound`] holds, with [`fft_entry`]'s checks; an
/// output that fails one is redone term by term, as is any other batch (`mul_dyn`, `sqr_dyn`).
pub fn fft_batch_mul<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> [bool; O] {
    let fft_par = k::batch::fft_par();
    fft_batch_mul_at(inputs, forms, outputs, BatchSplit::Solved, true, true, fft_par)
        .map(|(neg, _)| neg)
}

// How an output was come by: a single product's own entry; a shared transform's own (the FFT's;
// the FFT's with each product on its own inverse, Apart; the NTT's); term by term from the
// start; or redone after the fold check or the residue check refused the FFT's, term by term,
// or on the NTT (NttRedo).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchRoute {
    Single,
    Fft,
    Apart,
    Ntt,
    Terms,
    FoldRedo,
    ResidueRedo,
    NttRedo,
}

// The FFT batch with its checks and its redo, for trimmed inputs and a shape with a live term,
// `live` holding the batch's live terms and no others': each output's sign and route. `good`
// names the engine by the route it gives: Fft, the outputs' terms fused, or Apart, each product
// on its own inverse (fft_batch_apart, under a shape of fft_shape_apart's). An output the fold
// check or the residue check
// refuses is redone, on the NTT batch where `ntt_par` (`mul.ntt_par`) is given and that is
// sound (NttRedo), else term by term, its route then the check that refused it. An output with
// no live term is left alone and reads as the way's own route.
fn fft_batch_checked<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    good: BatchRoute,
    fold: bool,
    fft_par: usize,
    ntt_par: Option<usize>,
) -> [(bool, BatchRoute); O] {
    let done = match good {
        BatchRoute::Apart => fft_batch_apart(inputs, forms, live, outputs, shape, fold, fft_par),
        BatchRoute::Fft => fft_batch(inputs, live, outputs, shape, fold, fft_par),
        _ => unreachable!("the FFT's two engines give Fft and Apart"),
    };
    let residues = FFT_RESIDUES.then(|| inputs.map(Residues::of));
    let mut ran: [(bool, BatchRoute); O] = std::array::from_fn(|k| match done[k].0 {
        _ if shape.base[k].is_none() => (false, good),
        None => (false, BatchRoute::FoldRedo),
        Some(neg) => {
            let right = residues.as_ref().map_or(true, |r| {
                batch_residues_agree(r, live.of(k), outputs[k], neg)
            });
            if !right {
                note_residue_reroute();
            }
            match right {
                true => (neg, good),
                false => (neg, BatchRoute::ResidueRedo),
            }
        }
    });
    let redo = ran.map(|(_, route)| route != good);
    if redo.contains(&true) {
        let again = &*live.only(&redo);
        let ntt = ntt_par
            .map(|par| (ntt_shape(inputs, again, BatchSplit::Solved), par))
            .filter(|(ntt, _)| ntt.sound);
        let signs = match &ntt {
            Some((ntt, par)) => ntt_batch_dyn(inputs, again, outputs, ntt, *par),
            None => batch_terms_dyn(inputs, forms, outputs, &redo, &[0; O]),
        };
        for k in (0..O).filter(|&k| redo[k]) {
            note_reroute();
            ran[k].0 = signs[k];
            if ntt.is_some() {
                ran[k].1 = BatchRoute::NttRedo;
            }
        }
    }
    ran
}

// fft_batch_mul with its two guards optional and each output's route, for the tests: without
// `gate` a batch outside fft_batch_sound takes the FFT too, and without `fold` the fold check
// redoes nothing, leaving the residue check alone. `split` forces how the shifts are split
// (BatchSplit::Scaled is the way past the bound at a size schoolbook still checks). `fft_par` is
// an explicit `batch.fft_par`: 0 puts every transform on the pool, usize::MAX none.
pub(crate) fn fft_batch_mul_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    gate: bool,
    fold: bool,
    fft_par: usize,
) -> [(bool, BatchRoute); O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = fft_shape(&inputs, &live, split);
    if shape.digits == 0 || (gate && !shape.sound) {
        let signs = batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    fft_batch_checked(&inputs, forms, &live, &mut outputs, &shape, BatchRoute::Fft, fold, fft_par, None)
}

// fft_batch_mul_at with each product on an inverse transform of its own (fft_batch_apart), for
// the tests: the engine alone, with its checks and its redo term by term, where each product is
// within the FFT's bound.
pub(crate) fn fft_batch_apart_mul_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    fft_par: usize,
) -> [(bool, BatchRoute); O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = fft_shape_apart(&batch_tops(&inputs, &live.lens), &live);
    if shape.digits == 0 || !shape.sound {
        let signs = batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    fft_batch_checked(&inputs, forms, &live, &mut outputs, &shape, BatchRoute::Apart, true, fft_par, None)
}

/// [`fft_batch_mul`] without any check or redo, at any size the memory holds: the FFT's own
/// outputs, which may be wrong outside [`fft_batch_sound`], and each one's rounding. For the
/// precision probe and the tests.
#[doc(hidden)]
pub fn fft_batch_mul_raw<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> ([bool; O], [FftRounding; O]) {
    fft_batch_mul_raw_at(inputs, forms, outputs, BatchSplit::Solved)
}

/// [`fft_batch_mul_raw`] under a given split of the shifts ([`fft_batch_shape_at`]).
/// [`BatchSplit::Scaled`] leaves every leftover bit of a term's shift as scale, which is how the
/// probe and the tests walk a batch's coefficients past the bound.
#[doc(hidden)]
pub fn fft_batch_mul_raw_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
) -> ([bool; O], [FftRounding; O]) {
    fft_batch_mul_raw_par_at(inputs, forms, outputs, split, k::batch::fft_par())
}

// fft_batch_mul_raw_at at an explicit `batch.fft_par`, for the tests: the pool's outputs and
// roundings are the loop's.
pub(crate) fn fft_batch_mul_raw_par_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    fft_par: usize,
) -> ([bool; O], [FftRounding; O]) {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = fft_shape(&inputs, &live, split);
    if shape.digits == 0 {
        outputs.iter_mut().for_each(|out| out.fill(0));
        return ([false; O], [FftRounding::default(); O]);
    }
    batch_clear_empty(&mut outputs, &shape);
    let done = fft_batch(&inputs, &live, &mut outputs, &shape, false, fft_par);
    (
        done.map(|(neg, _)| neg.expect("the raw entry never trips")),
        done.map(|(_, rounding)| rounding),
    )
}

/// A batch term by term at any shape, with no transform shared, on the dynamic products: the path
/// a batch outside [`fft_batch_sound`] takes. For the tests and the probes.
#[doc(hidden)]
pub fn batch_mul_terms_dyn<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
) -> [bool; O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], &[0; O])
}

/// [`batch_mul_terms_dyn`] from a floor: output k is computed only from its limb `floor[k]` up,
/// its limbs under that left alone, a product read as its high product from the lowest limb an
/// output reads. What the dispatcher runs on the cut inputs of a call with windows, alone: off
/// by under a limb of its two lowest, in a buffer of [`batch_out_lens`] limbs. For the tests
/// and the tuner.
#[doc(hidden)]
pub fn batch_mul_terms_from_dyn<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    floor: &[usize; O],
) -> [bool; O] {
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], floor)
}

// The NTT batch engines: the same batch on the three primes' transforms, exact inside
// ntt_batch_sound. A digit is a whole limb, so a term's shift splits as on the FFT with 64 for
// 16 (BatchShape), and what is left is the constant 2^rho mod p. An output's coefficients are
// signed sums, which a bias keeps inside what the primes' product tells apart
// (ntt_batch_accumulate).

// NTT_COEF_ROOM's claim on the primes: their product is past 2^187.
const _: () = assert!(
    ((<P1 as NTTPrime>::P as u128 * <P2 as NTTPrime>::P as u128) >> 125) != 0
        && (<P3 as NTTPrime>::P >> 62) != 0
);

// The most limbs a batch's coefficients span on the NTT: the largest transform all three primes
// have, so find_ntt_size has an answer for each up to it.
pub(crate) const NTT_BATCH_MAX_SIZE: u64 = {
    let (a, b, c) = (
        <P1 as NTTPrime>::MAX_SIZE,
        <P2 as NTTPrime>::MAX_SIZE,
        <P3 as NTTPrime>::MAX_SIZE,
    );
    let least = if a < b { a } else { b };
    if least < c {
        least
    } else {
        c
    }
};

// A batch's shape on the NTT under a given split of its shifts: `digits` is the limbs its
// coefficients span.
#[doc(hidden)]
pub fn ntt_batch_shape_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    ntt_shape(inputs, &BatchLive::of_inputs(inputs, forms), split)
}

// ntt_batch_shape_at on a batch's live terms.
fn ntt_shape<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    batch_shape_for(&NTT_DIGITS, inputs, live, split, NTT_BATCH_MAX_SIZE)
}

// The shape of a batch on the NTT, under the pre-shifts that leave its terms the least to scale.
#[doc(hidden)]
pub fn ntt_batch_shape<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> BatchShape<I, O> {
    ntt_batch_shape_at(inputs, forms, BatchSplit::Solved)
}

/// Whether the NTT engines run a batch on shared transforms: every output's coefficients stay
/// under 2^186 either side of zero, counting a term's limb products (the limbs of the shorter of
/// its operands) 2^rho times for the rho bits of shift its inputs' pre-shifts couldn't take
/// (`NTT_COEF_ROOM`). A soundness limit, never a knob. A batch outside it goes term by term.
#[doc(hidden)]
pub fn ntt_batch_sound<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> bool {
    ntt_batch_shape(inputs, forms).sound
}

// A term as a prime's transform fuses it: (a, b, negative, d limbs of twiddle, rho bits of scale).
type NttTerm = (usize, usize, bool, usize, u32);

// Output k's live terms as the NTT fuses them.
fn ntt_batch_fused<'a, const I: usize, const O: usize>(
    shape: &'a BatchShape<I, O>,
    live: &'a BatchLive<I, O>,
    k: usize,
) -> impl Iterator<Item = NttTerm> + 'a {
    batch_fused(shape, live, k).map(|(a, b, neg, rest)| {
        let (d, rho) = split_sh(rest);
        (a, b, neg, d, rho as u32)
    })
}

// One operand forward at x's points, into x: its limbs, and zeros past them. A transform holds
// the batch's span, which no operand passes.
fn ntt_batch_spectrum<P: NTTPrime>(
    tw: &impl NTTTwidles<P>,
    y: &[u64],
    x: &mut [u64],
    scratch: &mut [u64],
) {
    let x: &mut [Montgomery<P>] = unsafe { std::mem::transmute(x) };
    let scratch: &mut [Montgomery<P>] = unsafe { std::mem::transmute(scratch) };
    for (x, &limb) in x.iter_mut().zip(y) {
        *x = Montgomery::to(limb);
    }
    x[y.len()..].fill(Montgomery::ZERO);
    ntt::<P, NTTForward>(x, 1, tw, scratch);
}

// One output's cyclic coefficients mod P, into res, n of them: its terms' products summed in the
// spectrum, A_a[j] A_b[j] w^(d j) (±2^rho), and one inverse. The spectrum is in natural order and
// the table holds every power of w, so the twiddle is the table read at a stride of d. The
// coefficients are left times n, in Montgomery form, as a product's convolution leaves them.
fn ntt_batch_output<P: NTTPrime, const I: usize>(
    tw: &impl NTTTwidles<P>,
    slot: &[usize; I],
    spectra: &[u64],
    terms: impl Iterator<Item = NttTerm>,
    res: &mut [u64],
    scratch: &mut [u64],
) {
    let spectra: &[Montgomery<P>] = unsafe { std::mem::transmute(spectra) };
    let scratch: &mut [Montgomery<P>] = unsafe { std::mem::transmute(scratch) };
    let n = res.len();
    let y: &mut [Montgomery<P>] = unsafe { std::mem::transmute(res) };
    y.fill(Montgomery::ZERO);
    let mut any = false;
    for (a, b, neg, d, rho) in terms {
        any = true;
        let (sa, sb) = (&spectra[slot[a] * n..][..n], &spectra[slot[b] * n..][..n]);
        let pairs = y.iter_mut().zip(sa.iter().zip(sb));
        let scale = Montgomery::<P>::to(1 << rho);
        let scale = if neg { -scale } else { scale };
        debug_assert!(d < n, "a term's shift is inside the batch's span");
        match (d, rho) {
            (0, 0) if neg => pairs.for_each(|(y, (&a, &b))| *y -= a * b),
            (0, 0) => pairs.for_each(|(y, (&a, &b))| *y += a * b),
            (0, _) => pairs.for_each(|(y, (&a, &b))| *y += a * b * scale),
            (d, _) => {
                let [turn] = tw.twidles_iter::<1, NTTForward>(d);
                let turned = pairs.zip(turn);
                match (rho, neg) {
                    (0, false) => turned.for_each(|((y, (&a, &b)), w)| *y += a * b * w),
                    (0, true) => turned.for_each(|((y, (&a, &b)), w)| *y -= a * b * w),
                    _ => turned.for_each(|((y, (&a, &b)), w)| *y += a * b * (w * scale)),
                }
            }
        }
    }
    if any {
        ntt::<P, NTTBackward>(y, 1, tw, scratch);
    }
}

// An output's residues, each prime's times the size its transform declares, to the output's
// working sum (batch_finish's acc), in two's complement mod B^acc.len(). A coefficient is a
// signed sum, which the CRT can't return, so each gets 2^186 = NTT_COEF_ROOM B^2 first (it is
// under that either side of zero), the limbs are summed as a product's are, and the 2^186s come
// off together.
fn ntt_batch_accumulate(res: [&mut [u64]; 3], sizes: [usize; 3], span: usize, acc: &mut [u64]) {
    // 2^186 as a prime's residue carries it: times the transform's size, in Montgomery form.
    fn bias<P: NTTPrime>(n: usize) -> u64 {
        (Montgomery::<P>::to(2).pow(186) * Montgomery::to(n as u64)).val
    }
    // A coefficient at or past acc's top adds nothing to it. What a lower one carries past the
    // top is dropped, with its share of the bias.
    let live = span.min(acc.len());
    let [r1, r2, r3] = res;
    let (r1, r2, r3) = (&mut r1[..live], &mut r2[..live], &mut r3[..live]);
    // The bias goes on as each coefficient is read for the CRT, in the same pass.
    let crt = CRT.scaled(sizes[0], sizes[1], sizes[2]);
    let (b1, b2, b3) = (bias::<P1>(sizes[0]), bias::<P2>(sizes[1]), bias::<P3>(sizes[2]));
    for ((r1, r2), r3) in r1.iter_mut().zip(&mut *r2).zip(&mut *r3) {
        [*r1, *r2, *r3] = crt.limbs(
            add_mod(*r1, b1, P1::P),
            add_mod(*r2, b2, P2::P),
            add_mod(*r3, b3, P3::P),
        );
    }
    acc[live..].fill(0);
    ntt_sum_limbs(r1, r2, r3, acc);
    let mut borrow = false;
    for (j, limb) in acc.iter_mut().enumerate().skip(2) {
        let bias = if j < live + 2 { NTT_COEF_ROOM } else { 0 };
        let (d, b1) = limb.overflowing_sub(bias);
        let (d, b2) = d.overflowing_sub(borrow as u64);
        (*limb, borrow) = (d, b1 | b2);
    }
}

// One prime's share of a dynamic batch at n points: each output's coefficients mod P into its n
// limbs of res, an output after another, on this thread's table. Past `ntt_par` points
// (`mul.ntt_par`, the gate of a product's two forward transforms) each operand's transform is a
// task on the pool, and then each output's sum and inverse.
fn ntt_batch_dyn_prime<P: NTTPrime, It, const I: usize>(
    cache: &'static LocalKey<DynNTTCache<P>>,
    n: usize,
    ys: &[&[u64]; I],
    slot: &[usize; I],
    used: usize,
    terms: &(impl Fn(usize) -> It + Sync),
    res: &mut [u64],
    ntt_par: usize,
) where
    It: Iterator<Item = NttTerm>,
{
    let tw = &dyn_ntt_table(cache, n);
    let par = n > ntt_par;
    let mut guard = DynScratch::acquire();
    let spectra = guard.get(used * n);
    let helpers = |tasks: usize| if par { tasks.saturating_sub(1) } else { 0 };
    each_task(helpers(used), spectra.chunks_exact_mut(n).zip(batch_read(slot)), |(x, i), guard| {
        ntt_batch_spectrum(tw, ys[i], x, guard.get(ntt_scratch_len(n)))
    });
    let spectra = &*spectra;
    let outs = res.chunks_exact_mut(n).enumerate();
    each_task(helpers(outs.len()), outs, |(k, res), guard| {
        ntt_batch_output(tw, slot, spectra, terms(k), res, guard.get(ntt_scratch_len(n)))
    });
}

// The batch on shared NTTs, for trimmed inputs and a sound shape with a live term: each output's
// sign. Each prime's transform is its own size for the span, as a product's is. `ntt_par` is
// `mul.ntt_par`: past it a prime's transforms are tasks on the pool (ntt_batch_dyn_prime), and
// past it in limbs of span each output's CRT, working sum and write is one.
fn ntt_batch_dyn<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    ntt_par: usize,
) -> [bool; O] {
    let (slot, used) = batch_slots(live);
    let mut copies = DynScratch::acquire();
    let bufs = copies.get_splits(batch_copy_lens(inputs, &slot, shape));
    let ys = batch_operands(inputs, bufs, &shape.pre);

    let span = shape.digits as usize;
    let ns = ntt_sizes(span);
    let terms = |k: usize| ntt_batch_fused(shape, live, k);
    // Each prime's residues, an output after another.
    let mut res_guard = DynScratch::acquire();
    let [r1, r2, r3] = res_guard.get_splits(ns.map(|n| O * n));
    join3(
        span > k::mul::ntt_par_conv(),
        || ntt_batch_dyn_prime(&DYN_NTT_CACHE_P1, ns[0], &ys, &slot, used, &terms, r1, ntt_par),
        || ntt_batch_dyn_prime(&DYN_NTT_CACHE_P2, ns[1], &ys, &slot, used, &terms, r2, ntt_par),
        || ntt_batch_dyn_prime(&DYN_NTT_CACHE_P3, ns[2], &ys, &slot, used, &terms, r3, ntt_par),
    );

    let mut negs = [false; O];
    let tasks = outputs
        .iter_mut()
        .zip(&mut negs)
        .zip(r1.chunks_exact_mut(ns[0]))
        .zip(r2.chunks_exact_mut(ns[1]))
        .zip(r3.chunks_exact_mut(ns[2]))
        .zip(shape.base)
        .enumerate()
        .filter_map(|(k, (((((out, neg), c1), c2), c3), base))| {
            base.map(|base| (k, base, &mut **out, neg, [c1, c2, c3]))
        });
    let helpers = if span > ntt_par { shape.outs().saturating_sub(1) } else { 0 };
    // Each output's residues to its limbs: the CRT, the working sum and the write.
    each_task(helpers, tasks, |(k, base, out, neg, res), guard| {
        let moves = (base, shape.down[k]);
        let acc = guard.get(batch_acc_len(out, moves));
        ntt_batch_accumulate(res, ns, span, acc);
        *neg = batch_finish(acc, out, moves);
    });
    // Debug builds check each output by its residues mod the NTT primes, as mul_dyn checks an NTT
    // product.
    #[cfg(debug_assertions)]
    {
        let residues = inputs.map(Residues::of);
        for k in (0..O).filter(|&k| shape.base[k].is_some()) {
            assert!(
                batch_residues_agree(&residues, live.of(k), outputs[k], negs[k]),
                "the NTT batch's output {k} fails its residue check"
            );
        }
    }
    negs
}

// An output with no live term is zero. The cores leave such an output alone, as it may be another
// component's, so an entry that runs one core over a whole call clears them.
fn batch_clear_empty<const I: usize, const O: usize>(
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
) {
    for (out, base) in outputs.iter_mut().zip(&shape.base) {
        if base.is_none() {
            out.fill(0);
        }
    }
}

/// The dynamic NTT batch engine: [`fft_batch_mul`]'s contract on the three primes' transforms,
/// exact, with nothing to redo. It runs on the NTT while [`ntt_batch_sound`] holds, and term by
/// term otherwise (`mul_dyn`, `sqr_dyn`). Debug builds assert each NTT output against the residue
/// verifier, as `mul_dyn` does an NTT product.
pub fn ntt_batch_mul_dyn<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> [bool; O] {
    let ntt_par = k::mul::ntt_par();
    ntt_batch_mul_dyn_at(inputs, forms, outputs, BatchSplit::Solved, ntt_par).map(|(neg, _)| neg)
}

// ntt_batch_mul_dyn under a given split of the shifts (ntt_batch_shape_at) and at an explicit
// `mul.ntt_par` (0: every transform and output a task on the pool; usize::MAX: none), with each
// output's route beside its sign, for the tests.
pub(crate) fn ntt_batch_mul_dyn_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    ntt_par: usize,
) -> [(bool, BatchRoute); O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = ntt_shape(&inputs, &live, split);
    if shape.digits == 0 || !shape.sound {
        let signs = batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    ntt_batch_dyn(&inputs, &live, &mut outputs, &shape, ntt_par).map(|neg| (neg, BatchRoute::Ntt))
}

// The static NTT batch's guards: a prime's spectra, 2 N limbs an input, and its table with its
// transforms' scratch; and a call's residues of the three primes, 4 N limbs an output.
type NttBatchSpectra<const N: usize, const I: usize> = StaticScratch<N, I, 0, 2>;
type NttBatchTable<const N: usize> = StaticScratch<N, 3>;
type NttBatchResidues<const N: usize, const O: usize> = StaticScratch<N, O, 0, 4>;

// Whether those guards hold these three transform sizes: the three primes' residues an output, a
// spectrum, and a table with its transforms' scratch (at most 4/5 of a size). A size is at most 15/13 of its target, so they do for any span
// within N; checked all the same, as the static products check theirs (static_ntt_fits).
pub(crate) fn ntt_batch_static_fits<const N: usize>(sizes: [usize; 3]) -> bool {
    let held = |&n: &usize| n <= NttBatchSpectra::<N, 1>::LEN && n + ntt_scratch_len(n) <= NttBatchTable::<N>::LEN;
    sizes.iter().sum::<usize>() <= NttBatchResidues::<N, 1>::LEN && sizes.iter().all(held)
}

// The primes' sizes for a static batch's shape where the NTT batch runs it, None where it goes
// term by term: sound with a live term (its span is then within N), an N that holds the working
// sum's spare limbs, and sizes its guards hold.
fn ntt_batch_static_sizes<const N: usize, const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
) -> Option<[usize; 3]> {
    let spare = 2 + batch_max_down(NTT_DIGITS.width) / 64;
    if shape.digits == 0 || !shape.sound || N < spare {
        return None;
    }
    Some(ntt_sizes(shape.digits as usize)).filter(|&sizes| ntt_batch_static_fits::<N>(sizes))
}

// One prime's share of a static batch at n points, its size for the span: each output's
// coefficients mod P into its n limbs of res, an output after another, as ntt_batch_dyn_prime's
// on one thread. On stack scratch, in a frame of its own, so three in a row don't hold three
// sets of guards: the spectra in 2 I N limbs, and the table with the transforms' scratch in 3 N.
#[inline(never)]
fn ntt_batch_static_prime<const N: usize, P: NTTPrime, It, const I: usize>(
    n: usize,
    ys: &[&[u64]; I],
    slot: &[usize; I],
    terms: &impl Fn(usize) -> It,
    res: &mut [u64],
) where
    It: Iterator<Item = NttTerm>,
{
    let (mut spectra, mut work) = (NttBatchSpectra::<N, I>::new(), NttBatchTable::<N>::new());
    // SAFETY: a spectrum is written whole before a term reads it, the table by its build, and the
    // transforms write their scratch before reading it, as the pooled scratch needs too.
    let spectra = unsafe { spectra.get(I * n) };
    let [tw, scratch] = unsafe { work.get_splits([n, ntt_scratch_len(n)]) };
    let tw = SliceNTTTwidles::<P>::build(tw);
    for (i, x) in batch_read(slot).zip(spectra.chunks_exact_mut(n)) {
        ntt_batch_spectrum(&tw, ys[i], x, scratch);
    }
    for (k, res) in res.chunks_exact_mut(n).enumerate() {
        ntt_batch_output(&tw, slot, spectra, terms(k), res, scratch);
    }
}

// The batch on shared NTTs on stack scratch, for trimmed inputs, outputs within N and a shape
// the guards hold at `sizes` (ntt_batch_static_sizes): each output's sign. ntt_batch_dyn with
// its stages in turn; the three primes are joined. A frame of its own, so a dispatcher that
// goes term by term doesn't hold, or probe, these guards.
#[inline(never)]
fn ntt_batch_static<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    out_lens: &[usize; O],
    sizes: [usize; 3],
) -> [bool; O] {
    let (slot, _) = batch_slots(live);
    // A copy is within N: an input a term reads is no longer than the span, which is.
    let (mut copies, mut res) = (StaticScratch::<N, I>::new(), NttBatchResidues::<N, O>::new());
    // SAFETY: batch_operands writes a copy whole; a prime writes all of its residues; and the
    // working sum is written by ntt_batch_accumulate.
    let mut left = unsafe { copies.rows() }.into_iter();
    let bufs = batch_copy_lens(inputs, &slot, shape).map(|len| &mut left.next().unwrap()[..len]);
    let ys = batch_operands(inputs, bufs, &shape.pre);

    let span = shape.digits as usize;
    let terms = |k: usize| ntt_batch_fused(shape, live, k);
    // Each prime's residues, an output after another.
    let [r1, r2, r3] = unsafe { res.get_splits(sizes.map(|n| O * n)) };
    join3(
        span > k::mul::ntt_par_conv(),
        || ntt_batch_static_prime::<N, P1, _, I>(sizes[0], &ys, &slot, &terms, r1),
        || ntt_batch_static_prime::<N, P2, _, I>(sizes[1], &ys, &slot, &terms, r2),
        || ntt_batch_static_prime::<N, P3, _, I>(sizes[2], &ys, &slot, &terms, r3),
    );
    // The working sum is up to four limbs longer than an output, which two rows hold from N = 4.
    let mut acc = StaticScratch::<N, 2>::new();
    std::array::from_fn(|k| {
        let Some(base) = shape.base[k] else {
            return false;
        };
        // Past what its form can reach, an output is zero.
        let (out, tail) = outputs[k].split_at_mut(out_lens[k]);
        tail.fill(0);
        let acc = unsafe { acc.get(batch_acc_len(out, (base, shape.down[k]))) };
        let [n1, n2, n3] = sizes;
        let res = [&mut r1[k * n1..][..n1], &mut r2[k * n2..][..n2], &mut r3[k * n3..][..n3]];
        ntt_batch_accumulate(res, sizes, span, acc);
        batch_finish(acc, out, (base, shape.down[k]))
    })
}

/// The static NTT batch engine: [`ntt_batch_mul_dyn`] on stack scratch, for inputs and outputs
/// of at most N limbs. Returns `CapacityError { min_n }` before touching an output when one's
/// [`batch_out_lens`] limbs are more than N. A batch outside [`ntt_batch_sound`], or spanning
/// more than N limbs, goes term by term (`mul_static`, `sqr_static`).
pub fn ntt_batch_mul_static<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> Result<[bool; O], CapacityError> {
    let done = ntt_batch_mul_static_at::<N, I, O>(inputs, forms, outputs, BatchSplit::Solved)?;
    Ok(done.map(|(neg, _)| neg))
}

// ntt_batch_mul_static under a given split of the shifts, with each output's route beside its
// sign, for the tests.
pub(crate) fn ntt_batch_mul_static_at<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
) -> Result<[(bool, BatchRoute); O], CapacityError> {
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let out_lens = batch_tight_lens(&inputs, forms);
    let longest = out_lens.into_iter().max().unwrap_or(0);
    if longest > N {
        return Err(CapacityError { min_n: longest });
    }
    debug_assert!(
        batch_outs_fit(&inputs, forms, &outputs),
        "outputs are not sized correctly"
    );
    // Sound only with a span inside N, the limbs the pre-shifts carry into counted.
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = batch_shape_for(&NTT_DIGITS, &inputs, &live, split, N as u64);
    let Some(sizes) = ntt_batch_static_sizes::<N, I, O>(&shape) else {
        let signs = batch_terms_static::<N, I, O>(&inputs, forms, &mut outputs, &[true; O]);
        return Ok(signs.map(|neg| (neg, BatchRoute::Terms)));
    };
    batch_clear_empty(&mut outputs, &shape);
    let signs = ntt_batch_static::<N, I, O>(&inputs, &live, &mut outputs, &shape, &out_lens, sizes);
    Ok(signs.map(|neg| (neg, BatchRoute::Ntt)))
}

/// The static batch entry: [`batch_mul_dyn`] in buffers of N limbs, for inputs and outputs of at
/// most N limbs. Returns `CapacityError { min_n }` before touching an output when one's
/// [`batch_out_lens`] limbs are more than N. A single product goes to `mul_static` or
/// `sqr_static`; any other group to [`ntt_batch_mul_static`]'s transforms from a span of
/// `batch.static_ntt` limbs, and term by term below it.
pub fn batch_mul_static<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> Result<[bool; O], CapacityError> {
    let done = batch_mul_static_at::<N, I, O>(inputs, forms, outputs, k::batch::static_ntt())?;
    Ok(done.map(|(neg, _)| neg))
}

// Whether a static component that spans `span` limbs takes the NTT batch at an explicit
// `batch.static_ntt` (invariant 6).
pub(crate) fn batch_static_ntt_at(span: u64, static_ntt: usize) -> bool {
    span >= static_ntt as u64
}

// batch_mul_static at an explicit `batch.static_ntt`, with each output's route beside its sign.
pub(crate) fn batch_mul_static_at<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    static_ntt: usize,
) -> Result<[(bool, BatchRoute); O], CapacityError> {
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let out_lens = batch_tight_lens(&inputs, forms);
    let longest = out_lens.into_iter().max().unwrap_or(0);
    if longest > N {
        return Err(CapacityError { min_n: longest });
    }
    debug_assert!(
        batch_outs_fit(&inputs, forms, &outputs),
        "outputs are not sized correctly"
    );
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let group = batch_components(&live);
    let mut done = [(false, BatchRoute::Terms); O];
    for k in (0..O).filter(|&k| group[k].is_none()) {
        outputs[k].fill(0);
    }
    for c in 0..I {
        let Some((member, first, single)) = batch_group(&live, &group, c) else {
            continue;
        };
        if single {
            let (term, mul, sqr) = (live.of(first)[0], mul_static::<N>, sqr_static::<N>);
            let neg = batch_single(&inputs, term, outputs[first], mul, sqr);
            done[first] = (neg, BatchRoute::Single);
            continue;
        }
        let part = &*live.only(&member);
        let shape = batch_shape_for(&NTT_DIGITS, &inputs, part, BatchSplit::Solved, N as u64);
        // The cutoff first: under it no size is looked up.
        let sizes = match batch_static_ntt_at(shape.digits, static_ntt) {
            true => ntt_batch_static_sizes::<N, I, O>(&shape),
            false => None,
        };
        let ran = match sizes {
            Some(sizes) => ntt_batch_static::<N, I, O>(&inputs, part, &mut outputs, &shape, &out_lens, sizes)
                .map(|neg| (neg, BatchRoute::Ntt)),
            None => batch_terms_static::<N, I, O>(&inputs, forms, &mut outputs, &member)
                .map(|neg| (neg, BatchRoute::Terms)),
        };
        for k in (0..O).filter(|&k| member[k]) {
            done[k] = ran[k];
        }
    }
    Ok(done)
}

/// The fitted runtime equations the dynamic batch dispatcher compares (knobs `batch.*`): each
/// path's time in ns, in its own form, with constants fitted to its own timings by `cargo tune`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchEq {
    /// sqr_buf: scale n^2 + row n + shift.
    pub sqr_school: [f64; 3],
    /// karatsuba_sqr_entry_dyn: scale n^log2(3) + school n^2.
    pub sqr_kara: [f64; 2],
    /// fft_sqr_entry: ns per unit of fft_transform_work at its transform size.
    pub sqr_fft: f64,
    /// hi_sqr_buf by rows, then by columns: scale W + row r + shift and scale W + col l + shift,
    /// for W its multiplications (`hi_sqr_products`), r the rows that reach the window and l the
    /// window's limbs.
    pub hi_sqr: [[f64; 3]; 2],
    /// ntt_entry_dyn and ntt_sqr_entry_dyn: ns a point a stage, as ntt_stages counts them (radix
    /// 2, 3 and 5, and radix 2 in a power-of-two size).
    pub ntt: [[f64; 4]; 2],
    /// Term by term, past its products: ns a limb of a product used at a whole-limb shift, and at
    /// one with bits; a distinct product; and a call.
    pub terms: [f64; 4],
    /// The FFT batch on one thread: ns per unit of a transform's n log2 n at each odd part of its
    /// size (FFT_ODD_PARTS, in order), a point of an input's transform and of an output's
    /// outside the transform, a point more a shifted term, a term, and a call.
    pub fft: [f64; 10],
    /// The FFT batch with its stages side by side: ns per unit of work of a stage's first
    /// transform, a point of an input's transform handed to the pool, a point a term, a task
    /// handed over, and a call.
    pub fft_pool: [f64; 5],
    /// What the pool adds to a batch it doesn't speed up: ns over the one-thread price
    /// (batch_fft_pool_ns).
    pub fft_pool_wait: f64,
    /// The NTT batch: ns a point a stage of a transform the call waits for in turn, as ntt_stages
    /// counts them, and of one that runs beside another; a point a term, a point more a shifted
    /// term, a coefficient an output, and a call.
    pub ntt_batch: [f64; 12],
}

/// Everything the dynamic batch dispatcher reads, once a call: its own equations, the products'
/// (`MulEq`, `mul.kara`, and `HiEq` for a product read as a window), the square's cutoffs
/// (`mul.karatsuba_sqr`, `mul.fft_sqr`), the high products' (`hi_alg`'s), and its engines' pool
/// gates.
#[derive(Debug, Clone, Copy)]
pub struct BatchKnobs<'a> {
    pub eq: BatchEq,
    pub mul: MulEq,
    pub kara: &'a crate::tuning::table::Table2,
    pub sqr: (usize, usize),
    /// hi_mul_buf's equation.
    pub hi: HiEq,
    /// `mul.hi_sqr_row`: hi_sqr_buf's windows of up to this many limbs go by columns.
    pub hi_sqr_row: usize,
    /// `mul.dyn_partial_mul` and `mul.dyn_partial_sqr`: a window past it is a guarded product.
    pub partial: (usize, usize),
    /// The engines' pool gates: `batch.fft_par` (points handed to the pool) and `mul.ntt_par`.
    pub par: (usize, usize),
    /// `batch.terms_to`: the floor under which a component goes term by term unpriced
    /// (batch_terms_at).
    pub terms_to: usize,
    /// `batch.sparse_to`: that floor for a component with at most half as many terms as
    /// transforms.
    pub sparse_to: usize,
    /// `batch_pick.net`: the network that picks a component's way past the floors.
    pub net: &'a [f32],
}

/// The three primes' transforms for n coefficients as points times stages: of radix 2, 3 and 5,
/// and last of radix 2 in a power-of-two size, priced apart: `ntt` has no odd split to hand
/// such a size's parts to the pool, and `ntt_2` runs every stage over the whole buffer.
pub fn ntt_stages(n: usize) -> [f64; 4] {
    let mut stages = [0.0; 4];
    for size in ntt_sizes(n) {
        let mut rest = size;
        for (i, radix) in NTT_RADIX.iter().enumerate() {
            let sum = &mut stages[if size.is_power_of_two() { 3 } else { i }];
            while rest % radix == 0 {
                rest /= radix;
                *sum += size as f64;
            }
        }
    }
    stages
}

/// What a component's shape gives its transform equations: the inputs transformed, the outputs,
/// the terms, and the terms shifted by whole digits.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BatchCounts {
    pub used: usize,
    pub outs: usize,
    pub terms: usize,
    pub shifted: usize,
}

impl BatchCounts {
    fn of<const I: usize, const O: usize>(
        shape: &BatchShape<I, O>,
        live: &BatchLive<I, O>,
        used: usize,
        e: &BatchDigits,
    ) -> Self {
        let (mut terms, mut shifted) = (0, 0);
        for k in 0..O {
            for (_, _, _, rest) in batch_fused(shape, live, k) {
                terms += 1;
                shifted += (e.split(rest).0 != 0) as usize;
            }
        }
        BatchCounts {
            used,
            outs: shape.outs(),
            terms,
            shifted,
        }
    }

    /// The transforms: one an input, one an output.
    pub fn transforms(&self) -> usize {
        self.used + self.outs
    }

    /// The transforms handed to the pool when the stages run side by side ([`batch_handed`]).
    pub fn handed(&self) -> usize {
        batch_handed(self.used, self.outs)
    }
}

fn dot<const K: usize>(prices: &[f64; K], work: [f64; K]) -> f64 {
    prices.iter().zip(work).map(|(c, w)| c * w).sum()
}

impl BatchKnobs<'static> {
    pub fn read() -> Self {
        use k::batch as b;
        BatchKnobs {
            eq: BatchEq {
                sqr_school: [
                    b::sqr_school_scale(),
                    b::sqr_school_row(),
                    b::sqr_school_shift(),
                ],
                sqr_kara: [b::sqr_kara_scale(), b::sqr_kara_school()],
                sqr_fft: b::sqr_fft_scale(),
                hi_sqr: [
                    [b::hi_sqr_rows_scale(), b::hi_sqr_rows_row(), b::hi_sqr_rows_shift()],
                    [b::hi_sqr_cols_scale(), b::hi_sqr_cols_col(), b::hi_sqr_cols_shift()],
                ],
                ntt: [
                    [b::ntt_mul_r2(), b::ntt_mul_r3(), b::ntt_mul_r5(), b::ntt_mul_pow2()],
                    [b::ntt_sqr_r2(), b::ntt_sqr_r3(), b::ntt_sqr_r5(), b::ntt_sqr_pow2()],
                ],
                terms: [b::terms_add(), b::terms_add_mul(), b::terms_product(), b::terms_call()],
                fft: [
                    b::fft_transform_o1(),
                    b::fft_transform_o3(),
                    b::fft_transform_o5(),
                    b::fft_transform_o7(),
                    b::fft_transform_o9(),
                    b::fft_point_in(),
                    b::fft_point_out(),
                    b::fft_shifted(),
                    b::fft_term(),
                    b::fft_call(),
                ],
                fft_pool: [
                    b::fft_pool_lead(),
                    b::fft_pool_in(),
                    b::fft_pool_term(),
                    b::fft_pool_handed(),
                    b::fft_pool_call(),
                ],
                fft_pool_wait: b::fft_pool_wait(),
                ntt_batch: [
                    b::ntt_transform_r2(),
                    b::ntt_transform_r3(),
                    b::ntt_transform_r5(),
                    b::ntt_transform_pow2(),
                    b::ntt_side_r2(),
                    b::ntt_side_r3(),
                    b::ntt_side_r5(),
                    b::ntt_side_pow2(),
                    b::ntt_term(),
                    b::ntt_shifted(),
                    b::ntt_coef(),
                    b::ntt_call(),
                ],
            },
            mul: MulEq::read(),
            kara: k::mul::kara(),
            sqr: (k::mul::karatsuba_sqr(), k::mul::fft_sqr()),
            hi: HiEq::read(),
            hi_sqr_row: k::mul::hi_sqr_row(),
            partial: (k::mul::dyn_partial_mul(), k::mul::dyn_partial_sqr()),
            par: (b::fft_par(), k::mul::ntt_par()),
            terms_to: b::terms_to(),
            sparse_to: b::sparse_to(),
            net: k::batch_pick::net(),
        }
    }
}

impl BatchKnobs<'_> {
    /// sqr_dyn's predicted ns for n limbs: the equation of the tier it takes.
    pub fn sqr_ns(&self, n: usize) -> f64 {
        let (nf, eq) = (n as f64, &self.eq);
        match dyn_sqr_dispatch_at(n, self.sqr.0, self.sqr.1) {
            DynSqrDispatch::School => dot(&eq.sqr_school, [nf * nf, nf, 1.0]),
            DynSqrDispatch::Karatsuba => {
                eq.sqr_kara[0] * karatsuba_cost(n, n) + eq.sqr_kara[1] * nf * nf
            }
            DynSqrDispatch::FFT => eq.sqr_fft * fft_transform_work(fft_sqr_size(n)),
            DynSqrDispatch::NTT => dot(&eq.ntt[1], ntt_stages(2 * n - 1)),
        }
    }

    /// mul_dyn's predicted ns for l x s, either order: the equation of the algorithm it takes,
    /// which is the NTT's past the FFT's limit, where `MulEq` has no price.
    pub fn mul_ns(&self, l: usize, s: usize) -> f64 {
        let (l, s) = if l >= s { (l, s) } else { (s, l) };
        if s == 0 {
            return 0.0;
        }
        // (`MulEq::mul_ns` by mul_dyn's own tiers, each equation read once.)
        match dyn_small_dispatch(l, s, self.kara) {
            Some(_) => self.mul.school_ns(l, s),
            None => match dyn_large_priced(l, s, &self.mul) {
                (MulDynDispatch::NTT, _) => dot(&self.eq.ntt[0], ntt_stages(l + s - 1)),
                (_, ns) => ns,
            },
        }
    }

    /// hi_mul_dyn's predicted ns for l x s read from the product's limb `from` up (0: the whole
    /// product, mul_dyn's): the equation of the algorithm it takes (`hi_alg`). hi_mul_buf's is
    /// its own, at the limb products it makes for this window (`hi_products`); the guarded
    /// product's is mul_dyn's for the operands' top limbs, and a pass for each guard limb.
    pub fn hi_mul_ns(&self, l: usize, s: usize, from: usize) -> f64 {
        let (ns, guards) = self.hi_mul_parts(l, s, from);
        ns + self.eq.terms[1] * guards
    }

    // hi_mul_ns as term by term's equation takes it: its ns but for the guard limbs' passes, and
    // the limbs those passes cover, which are priced with the passes that have bits.
    fn hi_mul_parts(&self, l: usize, s: usize, from: usize) -> (f64, f64) {
        let (l, s) = if l >= s { (l, s) } else { (s, l) };
        let window = (l + s - 1).saturating_sub(from);
        match hi_alg(l + s - 1, window, self.partial.0) {
            HiAlg::Full => (self.mul_ns(l, s), 0.0),
            HiAlg::School => {
                let rows = self.hi.by_rows(window as f64);
                let [scale, each, shift] = if rows { self.hi.rows } else { self.hi.cols };
                let count = if rows { s.min(window) } else { window };
                (scale * hi_products(l, s, from) + each * count as f64 + shift, 0.0)
            }
            HiAlg::Guarded => {
                let (lc, sc) = (l.min(window), s.min(window));
                let guards = (l - lc).min(HI_MUL_GUARD_LIMBS) * sc + (s - sc).min(HI_MUL_GUARD_LIMBS) * lc;
                (self.mul_ns(lc, sc), guards as f64)
            }
        }
    }

    /// hi_sqr_dyn's predicted ns for an n-limb square read from its limb `from` up, as
    /// [`BatchKnobs::hi_mul_ns`] for a product.
    pub fn hi_sqr_ns(&self, n: usize, from: usize) -> f64 {
        let (ns, guards) = self.hi_sqr_parts(n, from);
        ns + self.eq.terms[1] * guards
    }

    // hi_sqr_ns in hi_mul_parts' two parts.
    fn hi_sqr_parts(&self, n: usize, from: usize) -> (f64, f64) {
        let window = (2 * n - 1).saturating_sub(from);
        match hi_alg(2 * n - 1, window, self.partial.1) {
            HiAlg::Full => (self.sqr_ns(n), 0.0),
            HiAlg::School => {
                let rows = window > self.hi_sqr_row;
                let [scale, each, shift] = self.eq.hi_sqr[!rows as usize];
                let count = if rows { n.min(window) } else { window };
                (scale * hi_sqr_products(n, from) + each * count as f64 + shift, 0.0)
            }
            HiAlg::Guarded => {
                let core = n.min(window);
                let guards = 2 * (n - core).min(HI_MUL_GUARD_LIMBS) * core;
                (self.sqr_ns(core), guards as f64)
            }
        }
    }

    // Term by term as its equation counts it, for the outputs `which` selects, each computed from
    // its limb `floor` up (batch_terms): the ns of its distinct products, each once at its high
    // product's price, and what `BatchEq::terms` prices: the limbs of the passes at whole-limb
    // shifts and at shifts with bits, the products, and the call. A pass covers the limbs its
    // output reads; the output a product is made in (batch_direct) has none. A guarded high
    // product's guard limbs are counted with the passes that have bits.
    pub(crate) fn terms_parts_of<const I: usize, const O: usize>(
        &self,
        forms: &[Form<I>; O],
        lens: &[usize; I],
        which: &[bool; O],
        floor: &[usize; O],
    ) -> (f64, [f64; 4]) {
        let (mut products, mut passes, mut fresh) = (0.0, [0.0; 4], *which);
        for a in (0..I).filter(|&a| lens[a] != 0) {
            for b in (a..I).filter(|&b| lens[b] != 0) {
                let full = lens[a] + lens[b];
                let Some((uses, from)) = batch_uses(forms, (a, b), full, which, floor) else {
                    continue;
                };
                let (ns, guards) = match (a == b, from) {
                    (true, 0) => (self.sqr_ns(lens[a]), 0.0),
                    (false, 0) => (self.mul_ns(lens[a], lens[b]), 0.0),
                    (true, _) => self.hi_sqr_parts(lens[a], from),
                    (false, _) => self.hi_mul_parts(lens[a], lens[b], from),
                };
                products += ns;
                passes[1] += guards;
                (passes[2], passes[3]) = (passes[2] + 1.0, 1.0);
                let direct = batch_direct(&uses, &fresh, from);
                for k in 0..O {
                    let Some((c, at)) = uses[k] else {
                        continue;
                    };
                    fresh[k] = false;
                    if direct != Some(k) {
                        passes[(c.sh % 64 != 0) as usize] += (full - at) as f64;
                    }
                }
            }
        }
        (products, passes)
    }

    /// Term by term's predicted ns for a batch in full.
    pub fn terms_ns<const I: usize, const O: usize>(
        &self,
        forms: &[Form<I>; O],
        lens: &[usize; I],
    ) -> f64 {
        self.terms_ns_of(forms, lens, &[true; O], &[0; O])
    }

    // terms_ns for the outputs `which` selects, from their floors: terms_parts_of at the
    // equation's prices.
    fn terms_ns_of<const I: usize, const O: usize>(
        &self,
        forms: &[Form<I>; O],
        lens: &[usize; I],
        which: &[bool; O],
        floor: &[usize; O],
    ) -> f64 {
        self.terms_ns_from(self.terms_parts_of(forms, lens, which, floor))
    }

    // Term by term's ns from terms_parts_of's products' price and passes.
    fn terms_ns_from(&self, (products, passes): (f64, [f64; 4])) -> f64 {
        products + dot(&self.eq.terms, passes)
    }
}

/// A shape's transform on the FFT: its points (m, half its digits) and the batch's counts.
pub fn batch_fft_counts<const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
    forms: &[Form<I>; O],
    lens: &[usize; I],
) -> (usize, BatchCounts) {
    let (m, live) = (find_fft_size(shape.digits as usize) / 2, BatchLive::new(forms, lens));
    (m, BatchCounts::of(shape, &live, batch_slots(&live).1, &FFT_DIGITS))
}

/// The FFT batch's work on one thread, as `BatchEq::fft` prices it: its transforms' n log2 n
/// under the price of their size's odd part (not FFT_ODD_COST's ratios: a batch's transforms
/// under its gate are small, where an odd factor costs more); the points of the inputs'
/// transforms and of the outputs'; a point a shifted term; its terms; and the call.
pub fn batch_fft_parts(m: usize, c: &BatchCounts) -> [f64; 10] {
    let points = m as f64;
    let odd = m >> m.trailing_zeros();
    let mut parts = [0.0; 10];
    // (A size of another odd part is not one find_fft_size gives.)
    parts[FFT_ODD_PARTS.iter().position(|&o| o == odd).unwrap_or(0)] =
        c.transforms() as f64 * points * points.log2();
    parts[5] = c.used as f64 * points;
    parts[6] = c.outs as f64 * points;
    parts[7] = c.shifted as f64 * points;
    parts[8] = c.terms as f64;
    parts[9] = 1.0;
    parts
}

/// The FFT batch's work with its stages side by side, as `BatchEq::fft_pool` prices it: the two
/// stages' first transforms (a stage lasts as long as its first), a point of each input's
/// transform handed to the pool (its spectrum is read on other cores), a point a term, the tasks
/// handed over, and the call.
pub fn batch_fft_pool_parts(m: usize, c: &BatchCounts) -> [f64; 5] {
    let (points, work) = (m as f64, fft_transform_work(m));
    [
        2.0 * work,
        c.used.saturating_sub(1) as f64 * points,
        c.terms as f64 * points,
        c.handed() as f64,
        1.0,
    ]
}

/// The FFT batch's predicted ns past its pool gate: the lesser of its one-thread price and
/// `fft_pool_wait`, and its side-by-side price. The calling thread takes tasks until none is
/// left (each_task), so a batch its helpers wake too late for runs as on one thread and then
/// waits for them to have run; the side-by-side equation alone prices such a batch high.
pub fn batch_fft_pool_ns(eq: &BatchEq, m: usize, c: &BatchCounts) -> f64 {
    let alone = dot(&eq.fft, batch_fft_parts(m, c)) + eq.fft_pool_wait;
    alone.min(dot(&eq.fft_pool, batch_fft_pool_parts(m, c)))
}

/// A shape's batch on the NTT: its counts.
pub fn batch_ntt_counts<const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
    forms: &[Form<I>; O],
    lens: &[usize; I],
) -> BatchCounts {
    let live = BatchLive::new(forms, lens);
    BatchCounts::of(shape, &live, batch_slots(&live).1, &NTT_DIGITS)
}

/// The NTT batch's work over `span` limbs, as `BatchEq::ntt_batch` prices it: the stages
/// (ntt_stages) of the transforms the call waits for in turn and of those beside them (past
/// `ntt_par` it waits for one a stage; under it, for every one), a point a term, a point a
/// shifted term, a coefficient an output, and the call.
pub fn batch_ntt_parts(span: usize, c: &BatchCounts, ntt_par: usize) -> [f64; 12] {
    let points = ntt_sizes(span).into_iter().sum::<usize>() as f64;
    let (path, side) = match span > ntt_par {
        true => (2, c.handed()),
        false => (c.transforms(), 0),
    };
    let stages = ntt_stages(span);
    let [p2, p3, p5, pp] = stages.map(|s| path as f64 * s);
    let [s2, s3, s5, sp] = stages.map(|s| side as f64 * s);
    [
        p2,
        p3,
        p5,
        pp,
        s2,
        s3,
        s5,
        sp,
        c.terms as f64 * points,
        c.shifted as f64 * points,
        (c.outs * span) as f64,
        1.0,
    ]
}

/// What the dynamic dispatcher does with a component that isn't one product, and the shape its
/// transform runs under. `Apart` is the FFT with each of the component's products on an inverse
/// transform of its own, which term by term's sums then add up.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BatchPick<const I: usize, const O: usize> {
    Terms,
    Fft(BatchShape<I, O>),
    Ntt(BatchShape<I, O>),
    Apart(BatchShape<I, O>),
}

/// The dynamic dispatcher's choice for a component at explicit knobs (invariant 6): under the
/// floors term by term; past them the network's (`kn.net`) among term by term, the shared
/// transform (the FFT batch while the FFT's shape is sound, else the NTT batch while the NTT's
/// is) and, for a component in full with an output of two terms or more, its products apart on
/// the FFT (`BatchPick::Apart`). An output buffer (`out_lens`) under its [`batch_out_lens`] is a
/// window: the pick is then the cut inputs' batch's, against term by term through their high
/// products.
pub fn batch_pick_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
    kn: &BatchKnobs,
) -> BatchPick<I, O> {
    let given = inputs.map(|x| x.len());
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let cut = batch_call_cuts(&given, &live, forms, out_lens);
    if cut == [0; O] {
        return batch_pick(&inputs, forms, &[true; O], &live, kn, &[0; O]);
    }
    let (win, cut_inputs, cut_live) = batch_cut(&inputs, &live.lens, forms, &cut);
    batch_pick(&cut_inputs, &win.forms, &[true; O], &cut_live, kn, &win.floor)
}

/// Whether a component goes term by term with no shape worked out and no price read, at an
/// explicit `batch.terms_to` and `batch.sparse_to` (invariant 6): its longest input is within
/// the first floor and it has no more terms than transforms (the inputs it reads, and its
/// outputs), or within the second and it has at most half as many (sharing then spares a third
/// of a product's transforms at most). Under its floor a transform loses on every such batch,
/// and deciding so costs over 5% of the call. A denser batch can win lower: it is priced.
pub fn batch_terms_at(
    longest: usize,
    terms: usize,
    transforms: usize,
    (terms_to, sparse_to): (usize, usize),
) -> bool {
    (terms <= transforms && longest <= terms_to) || (2 * terms <= transforms && longest <= sparse_to)
}

// batch_pick_at for the outputs `which` selects of a batch whose inputs are trimmed, `live`
// holding their live terms and no others': a component's. `floor` is the limb each output is
// computed from, term by term (BatchWindows).
fn batch_pick<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    kn: &BatchKnobs,
    floor: &[usize; O],
) -> BatchPick<I, O> {
    batch_decide(&batch_tops(inputs, &live.lens), forms, which, live, kn, false, floor).0
}

// batch_pick from the inputs' lengths and top limbs, with the equations' price of what it picks
// (`priced`, for a cost model: batch_forms_ns). Under the floors term by term is taken unpriced
// unless `priced` asks: the floor is there to spare that. Past them the pick is the network's
// (`batch_pick.net`) among the ways that can run, whatever its weights are.
fn batch_decide<const I: usize, const O: usize>(
    tops: &[u64; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    kn: &BatchKnobs,
    priced: bool,
    floor: &[usize; O],
) -> (BatchPick<I, O>, f64) {
    let ways = batch_ways(tops, forms, which, live, kn, floor);
    if ways.floored {
        let ns = if priced { kn.terms_ns_from(kn.terms_parts_of(forms, &live.lens, which, floor)) } else { 0.0 };
        return (BatchPick::Terms, ns);
    }
    let x = batch_net_inputs(&ways, live, floor, kn, rayon::current_num_threads);
    let k = crate::utils::net::pick::<BATCH_NET_IN, BATCH_NET_HIDDEN, BATCH_NET_OUT, 3>(kn.net, &x, ways.can());
    let ns = if priced { batch_way_ns(&ways, kn, k) } else { 0.0 };
    let pick = match (k, &ways.shared, &ways.apart) {
        (1, Some((shared, _)), _) => *shared,
        (2, _, Some((apart, _, _))) => BatchPick::Apart(*apart),
        _ => BatchPick::Terms,
    };
    (pick, ns)
}

// What a component's ways need, worked out once: its counts as the floors read them, and past the
// floors term by term's counts and the shapes of the shared transform (the FFT's while sound, else
// the NTT's while sound: soundness, not a choice) and of its products apart (in full, with a sum
// to split, on the FFT while sound). Both the pick and its price read it.
struct BatchWays<const I: usize, const O: usize> {
    longest: usize,
    used: usize,
    outs: usize,
    count: usize,
    floored: bool,
    // Term by term: its products' price and its passes (terms_parts_of).
    terms: (f64, [f64; 4]),
    // The shared transform's pick and its counts.
    shared: Option<(BatchPick<I, O>, BatchCounts)>,
    // Products apart: its shape, the distinct products made and their limbs.
    apart: Option<(BatchShape<I, O>, usize, usize)>,
}

impl<const I: usize, const O: usize> BatchWays<I, O> {
    // The ways that can run: term by term, the shared transform, products apart.
    fn can(&self) -> [bool; 3] {
        [true, self.shared.is_some(), self.apart.is_some()]
    }
}

fn batch_ways<const I: usize, const O: usize>(
    tops: &[u64; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    kn: &BatchKnobs,
    floor: &[usize; O],
) -> BatchWays<I, O> {
    // The component as its floors read it: its longest input in use, its terms and its transforms.
    let (mut read, mut count, mut outs) = ([false; I], 0, 0);
    for k in 0..O {
        let of = live.of(k);
        (count, outs) = (count + of.len(), outs + !of.is_empty() as usize);
        for &(a, b, _) in of {
            (read[a], read[b]) = (true, true);
        }
    }
    let longest = (0..I).filter(|&i| read[i]).map(|i| live.lens[i]).max().unwrap_or(0);
    let used = read.iter().filter(|&&read| read).count();
    let floored = batch_terms_at(longest, count, used + outs, (kn.terms_to, kn.sparse_to));
    let mut ways = BatchWays { longest, used, outs, count, floored, terms: (0.0, [0.0; 4]), shared: None, apart: None };
    if floored {
        return ways;
    }
    ways.terms = kn.terms_parts_of(forms, &live.lens, which, floor);
    let fft = batch_shape_tops(&FFT_DIGITS, tops, live, BatchSplit::Solved, FFT_BATCH_MAX_SIZE as u64);
    if fft.sound {
        ways.shared = Some((BatchPick::Fft(fft), BatchCounts::of(&fft, live, used, &FFT_DIGITS)));
    } else {
        let ntt = batch_shape_tops(&NTT_DIGITS, tops, live, BatchSplit::Solved, NTT_BATCH_MAX_SIZE);
        if ntt.sound {
            ways.shared = Some((BatchPick::Ntt(ntt), BatchCounts::of(&ntt, live, used, &NTT_DIGITS)));
        }
    }
    // Its products apart, for a component in full with a sum to split (an output of two terms or
    // more, so more terms than outputs).
    if count > outs && (0..O).all(|k| !which[k] || floor[k] == 0) {
        let apart = fft_shape_apart(tops, live);
        if apart.sound {
            let (_, made, limbs) = batch_pairs(live);
            ways.apart = Some((apart, made, limbs));
        }
    }
    ways
}

// The FFT batch's price at a shape's digits and counts, as the engine will run it: on one thread
// or side by side (fft_batch_runs_par).
fn batch_fft_ns(kn: &BatchKnobs, digits: u64, counts: &BatchCounts) -> f64 {
    let m = find_fft_size(digits as usize) / 2;
    match fft_batch_runs_par(counts.handed() * m, kn.par.0) {
        true => batch_fft_pool_ns(&kn.eq, m, counts),
        false => dot(&kn.eq.fft, batch_fft_parts(m, counts)),
    }
}

// Way k's price by its equation (NaN where it can't run): term by term's, the shared transform's
// on the pool the call is on, and products apart's, which has no equation of its own: the FFT's
// at that shape (an output a product, none shifted) and term by term's passes for the sums, with
// one more over each product, which is copied where term by term makes it in place.
fn batch_way_ns<const I: usize, const O: usize>(ways: &BatchWays<I, O>, kn: &BatchKnobs, k: usize) -> f64 {
    let passes = ways.terms.1;
    match (k, &ways.shared, &ways.apart) {
        (0, _, _) => kn.terms_ns_from(ways.terms),
        (1, Some((BatchPick::Fft(fft), counts)), _) => batch_fft_ns(kn, fft.digits, counts),
        (1, Some((BatchPick::Ntt(ntt), counts)), _) => {
            let (span, gate) = (ntt.digits as usize, kn.par.1);
            // In turn on a pool of one thread, whatever its gate (each_task): asked past it alone.
            let gate = if span > gate && rayon::current_num_threads() == 1 { usize::MAX } else { gate };
            dot(&kn.eq.ntt_batch, batch_ntt_parts(span, counts, gate))
        }
        (2, _, Some((apart, made, limbs))) => {
            let counts = BatchCounts { used: ways.used, outs: *made, terms: *made, shifted: 0 };
            batch_fft_ns(kn, apart.digits, &counts) + kn.eq.terms[0] * (passes[0] + *limbs as f64) + kn.eq.terms[1] * passes[1]
        }
        _ => f64::NAN,
    }
}

/// The batch's pick network's inputs (`batch_pick.net`, docs/nn_dispatch.md, "The batch"), in
/// groups: what a component's decision has worked out already, as `plog2` of sizes, counts as
/// they are, flags 0 or 1. A large set to be pruned after a tune's analysis (the user's way).
pub const BATCH_NET_INPUTS: [&str; 51] = [
    "longest", "shortest", "mean", // size
    "inputs", "outputs", "terms", "products", // counts
    "pass_whole", "pass_bits", // passes
    "shared", "ntt", "digits", "digits_octave", "shifted", // shared
    "apart", "apart_digits", "apart_octave", // apart
    "windowed", "floor", // window
    "shift", // shift
    "in0", "in1", "in2", "in3", "in4", "in5", // each input
    "t0_long", "t0_ratio", "t0_shift", "t1_long", "t1_ratio", "t1_shift", "t2_long", "t2_ratio", "t2_shift", "t3_long", "t3_ratio",
    "t3_shift", "t4_long", "t4_ratio", "t4_shift", "t5_long", "t5_ratio", "t5_shift", "t6_long", "t6_ratio", "t6_shift", "t7_long",
    "t7_ratio", "t7_shift", // each term
    "threads", // pool
];
pub const BATCH_NET_GROUPS: [(&str, usize); 10] = [
    ("size", 3),
    ("counts", 4),
    ("passes", 2),
    ("shared", 5),
    ("apart", 3),
    ("window", 2),
    ("shift", 1),
    ("each input", 6),
    ("each term", 24),
    ("pool", 1),
];
const BATCH_NET_IN: usize = BATCH_NET_INPUTS.len();
const BATCH_NET_HIDDEN: usize = crate::tuning::schema::BATCH_NET.1 as usize;
const BATCH_NET_OUT: usize = crate::tuning::schema::BATCH_NET.2 as usize;
const _: () = assert!(BATCH_NET_IN == crate::tuning::schema::BATCH_NET.0 as usize);
// The inputs and the terms a network reads one by one, the longest first.
const BATCH_NET_EACH: (usize, usize) = (6, 8);

// Whether a way of the component can pass a pool gate: the FFT's handed points past
// `batch.fft_par`, or the NTT's span or a product's past `mul.ntt_par`. Only then is the pool's
// size read, so a small batch never starts the pool, and its thread-count input is one thread's.
fn batch_net_pool<const I: usize, const O: usize>(ways: &BatchWays<I, O>, kn: &BatchKnobs) -> bool {
    let fft = |digits: u64, handed: usize| fft_batch_par_at(handed * (find_fft_size(digits as usize) / 2), kn.par.0);
    let shared = match &ways.shared {
        Some((BatchPick::Fft(fft_shape), counts)) => fft(fft_shape.digits, counts.handed()),
        Some((BatchPick::Ntt(ntt), _)) => ntt.digits as usize > kn.par.1,
        _ => false,
    };
    let apart = ways.apart.as_ref().is_some_and(|(shape, made, _)| fft(shape.digits, batch_handed(ways.used, *made)));
    shared || apart || 2 * ways.longest > kn.par.1
}

// The network's inputs for a component (BATCH_NET_INPUTS), `threads` asked only where the pool
// can matter (batch_net_pool).
fn batch_net_inputs<const I: usize, const O: usize>(
    ways: &BatchWays<I, O>,
    live: &BatchLive<I, O>,
    floor: &[usize; O],
    kn: &BatchKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; BATCH_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let mut x = [0.0f32; BATCH_NET_IN];
    let (mut lens, mut n, mut sum, mut shortest, mut shift) = ([0usize; I], 0, 0usize, usize::MAX, 0u64);
    let mut read = [false; I];
    for k in 0..O {
        for &(a, b, c) in live.of(k) {
            (read[a], read[b], shift) = (true, true, shift.max(c.sh));
        }
    }
    for i in (0..I).filter(|&i| read[i]) {
        (lens[n], n, sum, shortest) = (live.lens[i], n + 1, sum + live.lens[i], shortest.min(live.lens[i]));
    }
    let lens = &mut lens[..n];
    lens.sort_unstable_by(|a, b| b.cmp(a));
    let size = |v: usize| plog2(v as u64);
    let more = |v: f64| plog2(v as u64 + 1);
    x[0..3].copy_from_slice(&[size(ways.longest), size(shortest), size(sum / n.max(1))]);
    x[3..7].copy_from_slice(&[ways.used as f32, ways.outs as f32, ways.count as f32, ways.terms.1[2] as f32]);
    x[7..9].copy_from_slice(&[more(ways.terms.1[0]), more(ways.terms.1[1])]);
    if let Some((pick, counts)) = &ways.shared {
        let (ntt, digits) = match pick {
            BatchPick::Ntt(s) => (1.0, s.digits),
            BatchPick::Fft(s) | BatchPick::Apart(s) => (0.0, s.digits),
            BatchPick::Terms => (0.0, 0),
        };
        x[9..14].copy_from_slice(&[1.0, ntt, plog2(digits), octave(digits), counts.shifted as f32]);
    }
    if let Some((apart, _, _)) = &ways.apart {
        x[14..17].copy_from_slice(&[1.0, plog2(apart.digits), octave(apart.digits)]);
    }
    let low = floor.iter().copied().max().unwrap_or(0);
    x[17..20].copy_from_slice(&[(low > 0) as u8 as f32, more(low as f64), more(shift as f64 / 64.0)]);
    for (j, &l) in lens.iter().take(BATCH_NET_EACH.0).enumerate() {
        x[20 + j] = more(l as f64);
    }
    // Each term: its longer operand, the two's ratio and its shift in limbs, the largest first.
    let mut terms = [(0usize, 0usize, 0u64); 64];
    let mut t = 0;
    for k in 0..O {
        for &(a, b, c) in live.of(k) {
            if t < terms.len() {
                let (la, lb) = (live.lens[a], live.lens[b]);
                (terms[t], t) = ((la.max(lb), la.min(lb), c.sh), t + 1);
            }
        }
    }
    let terms = &mut terms[..t];
    terms.sort_unstable_by(|p, q| (q.0 + q.1).cmp(&(p.0 + p.1)));
    for (j, &(hi, lo, sh)) in terms.iter().take(BATCH_NET_EACH.1).enumerate() {
        x[26 + 3 * j..29 + 3 * j].copy_from_slice(&[size(hi), size(hi) - size(lo), more(sh as f64 / 64.0)]);
    }
    x[BATCH_NET_IN - 1] = if batch_net_pool(ways, kn) { plog2(threads() as u64) } else { 0.0 };
    x
}

/// What the dynamic dispatcher reads of a component past its floors: the batch network's inputs
/// and ways, which its tuner trains on (docs/nn_dispatch.md, "The batch"). For tests and tune
/// builds only.
#[cfg(any(test, feature = "tune"))]
#[derive(Debug, Clone)]
pub(crate) struct BatchFacts {
    /// The network's inputs with one thread's count (BATCH_NET_INPUTS).
    pub x: Vec<f32>,
    /// Whether the pool can matter, and the thread count is read (batch_net_pool).
    pub pool: bool,
    /// The ways that can run: term by term, the shared transform, products apart.
    pub can: [bool; 3],
    /// Within a floor: term by term, unpriced, and nothing else is set.
    pub floored: bool,
    /// Whether the shared transform is the NTT's.
    pub ntt: bool,
    /// The longest input the component reads.
    pub longest: usize,
    /// Each way's price by its equation, on the pool the call is on (NaN where it can't run).
    pub ns: [f64; 3],
}

#[cfg(any(test, feature = "tune"))]
impl BatchFacts {
    /// The equations' pick: the least price, the earlier way on a tie.
    pub fn eq_pick(&self) -> usize {
        (1..3).fold(0, |best, k| if self.ns[k] < self.ns[best] { k } else { best })
    }

    /// The network's pick on a pool of `threads`.
    pub fn net_pick(&self, net: &[f32], threads: usize) -> usize {
        let mut x: [f32; BATCH_NET_IN] = self.x.as_slice().try_into().expect("the network's inputs");
        if self.pool {
            x[BATCH_NET_IN - 1] = crate::utils::net::plog2(threads as u64);
        }
        crate::utils::net::pick::<BATCH_NET_IN, BATCH_NET_HIDDEN, BATCH_NET_OUT, 3>(net, &x, self.can)
    }
}

/// `batch_pick_at`'s components at explicit knobs, each that isn't one product with what its
/// decision reads (`batch_ways`, which the dispatcher reads too), on the cut inputs under windows.
#[cfg(any(test, feature = "tune"))]
pub(crate) fn batch_facts_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
    kn: &BatchKnobs,
) -> Vec<BatchFacts> {
    let given = inputs.map(|x| x.len());
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let cut = batch_call_cuts(&given, &live, forms, out_lens);
    if cut == [0; O] {
        return batch_facts(&inputs, forms, &live, &[0; O], kn);
    }
    let (win, cut_inputs, cut_live) = batch_cut(&inputs, &live.lens, forms, &cut);
    batch_facts(&cut_inputs, &win.forms, &cut_live, &win.floor, kn)
}

#[cfg(any(test, feature = "tune"))]
fn batch_facts<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    floor: &[usize; O],
    kn: &BatchKnobs,
) -> Vec<BatchFacts> {
    let group = batch_components(live);
    let mut all = Vec::new();
    for c in 0..I {
        let Some((member, _, single)) = batch_group(live, &group, c) else {
            continue;
        };
        if single {
            continue;
        }
        let part = &*live.only(&member);
        let ways = batch_ways(&batch_tops(inputs, &part.lens), forms, &member, part, kn, floor);
        let floored = ways.floored;
        let ntt = matches!(ways.shared, Some((BatchPick::Ntt(_), _)));
        let x = if floored { Vec::new() } else { batch_net_inputs(&ways, part, floor, kn, || 1).to_vec() };
        let ns = if floored { [f64::NAN; 3] } else { [0, 1, 2].map(|k| batch_way_ns(&ways, kn, k)) };
        all.push(BatchFacts { x, pool: !floored && batch_net_pool(&ways, kn), can: ways.can(), floored, ntt, longest: ways.longest, ns });
    }
    all
}
