#![allow(dead_code)]
use crate::tuning::k;
use crate::utils::verify::Residues;
use crate::utils::{utils::*, *};
use bigbits_fft::{limb as fft_limb, FftError, Product as FftProduct, Tuning as FftTuning};
#[cfg(feature = "gpu")]
use bigbits_ntt::DeviceStorage;
use bigbits_ntt::{
    Bound, Convolution, NttError, Product, Shape as NttShape, Sign, Spectrum, SpectrumPlan, Tuning,
};
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
use core::arch::asm;
use core::ops::*;

#[cfg(target_arch = "x86_64")]
use core::arch::x86_64::*;

#[cfg(target_arch = "aarch64")]
use core::arch::aarch64::*;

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
// Adx's set row (utils.rs), with buf as both the row and its output.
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
        if out.len() > len + 1 {
            out[len + 1..].fill(0);
        }
        return 0;
    }
    top
}

rows_dispatch!(pub fn mul_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 = mul_buf_rows);

//KARATSUBA MULTIPLICATION
// Mid tier complexity overhead is still relatively small, Mid tier algorithm. Each level cuts the
// long side (karatsuba_split): a short side that reaches past the cut makes a Karatsuba level, and
// one that does not is multiplied whole by each part of the long side, so the recursion chunks
// unbalanced inputs. The cut follows from the buffer arithmetic and doesn't need to be determined
// through testing.
// Time:
// Karatsuba: O(l^a - (l-s)^a)
// Unbalanced (s <= l/2 + 1): O(ls^(a-1))
// where a = log_2(3) = 1.586...
// Space (find_karatsuba_scratch):
// Karatsuba: about 2l
// Unbalanced: about s log_2(l/s) + 2s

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

// long + short into sum (long no shorter, sum a limb longer): the sum, a limb longer if it carries.
#[inline(always)]
fn sum_into<'a>(sum: &'a mut [u64], long: &[u64], short: &[u64]) -> &'a [u64] {
    let n = long.len();
    let carry = add_into(&mut sum[..n], long, short) as usize;
    sum[n] = carry as u64;
    &sum[..n + carry]
}

// a0 b + a1 b B^split (a split at split, b no longer than split), into out (>= a + b - 1 limbs):
// a0 b into out[..split + s] (a limb wide, so nothing above is written), the s limbs a1 b overlaps
// kept in keep (at least s limbs), a1 b into out[split..], and the kept limbs added back.
#[inline(always)]
fn split_mul(
    a: &[u64],
    b: &[u64],
    split: usize,
    out: &mut [u64],
    keep: &mut [u64],
    tmp: &mut [u64],
    mut mul: impl FnMut(&[u64], &[u64], &mut [u64], &mut [u64]) -> u64,
) -> u64 {
    let s = b.len();
    let (a0, a1) = a.split_at(split);
    mul(a0, b, &mut out[..split + s], tmp);
    let overlap = &mut keep[..s];
    overlap.copy_from_slice(&out[split..split + s]);
    let of = mul(a1, b, &mut out[split..], tmp);
    of + add_buf(&mut out[split..], overlap) as u64
}

// a x b (a no shorter) cut at karatsuba_split's split, into out (>= a + b - 1 limbs); cross is
// at least karatsuba_split's length.
pub fn karatsuba_core(
    a: &[u64],
    b: &[u64],
    split: usize,
    out: &mut [u64],
    cross: &mut [u64],
    scratch: &mut [u64],
) -> u64 {
    if b.len() <= split {
        return split_mul(a, b, split, out, cross, scratch, karatsuba_mul);
    }
    let (a0, a1) = a.split_at(split);
    // z0 + (cx - z0 - z2) B^split + z2 B^(2 split) for z0 = a0 b0, z2 = a1 b1 and
    // cx = (a0 + a1)(b0 + b1). Each sum starts from its longer part (b1 passes b0 only at an odd
    // l = s). cx is under 4 B^(a1 + b_long): it fits cross, and out[split..] of an exact out as
    // b >= split + 2.
    let (b0, b1) = b.split_at(split);
    let (b_long, b_short) = if b1.len() > split { (b1, b0) } else { (b0, b1) };
    let cross = &mut cross[..a1.len() + b_long.len() + 1];
    let (a_sum, b_sum) = out[..cross.len() + 1].split_at_mut(a1.len() + 1);
    karatsuba_mul(
        sum_into(a_sum, a1, a0),
        sum_into(b_sum, b_long, b_short),
        cross,
        scratch,
    );

    let (z0, z2) = out.split_at_mut(2 * split);
    karatsuba_mul(a0, b0, z0, scratch);
    let of = karatsuba_mul(a1, b1, z2, scratch);
    sub_buf(cross, z0);
    sub_buf(cross, &z2[..buf_len(z2)]);
    // z2's top limb, at z2.len() and not at its trimmed length.
    if of > 0 {
        sub_prim(&mut cross[z2.len()..], of);
    }
    of + add_buf(&mut out[split..], cross) as u64
}

// karatsuba_core's split of l x s (l >= s, l >= 4) and its cross buffer's length. A short side two
// limbs past half = l / 2 makes a Karatsuba level (one limb past, its cross term would reach the
// top limb an exact out returns); a shorter one leaves the long side cut at max(half, s), and
// cross holds the s limbs where its two products overlap.
#[inline(always)]
pub fn karatsuba_split(l: usize, s: usize) -> (usize, usize) {
    let half = l / 2;
    if s >= half + 2 {
        return (half, l - half + half.max(s - half) + 1);
    }
    (half.max(s), s)
}

// is_school's boundary at explicit cutoffs: s <= chunk to half of l, then the parabola
// s <= 1.125 c - (l - 1.5 c)^2 / (2 c), expanded to 1.5 l - l^2 / (2 c) so a huge c (the
// random-knob test's) reads as 1.5 l and not as never. c >= 3 keeps 3 x 3, whose cross product is
// 3 x 3 again, on schoolbook.
#[inline(always)]
pub fn is_school_at(l: usize, s: usize, chunk: usize, c: f64) -> bool {
    if s <= (l + 1) / 2 {
        return s <= chunk;
    }
    let l = l as f64;
    s <= fmath::ceil(1.5 * l - l * l / (2.0 * c)) as usize
}

// Schoolbook for l x s (l >= s) by `mul.kara`'s table, which Karatsuba's levels, its scratch sizing
// and the product dispatchers all ask, so they agree. Its default is is_school_at(l, s, 63, 52.0).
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
    if s == 1 || s == 2 {
        // In place on out[..l] (past l, a wider out's limbs would join the product), then out's
        // contract for the top limb.
        out[..l].copy_from_slice(long);
        let top = if s == 1 {
            mul_prim(&mut out[..l], short[0])
        } else {
            let of = mul_prim2(&mut out[..l], combine_u64(short[0], short[1]));
            out[l] = of as u64;
            (of >> 64) as u64
        };
        let n = l + s - 1;
        if out.len() == n {
            return top;
        }
        out[n] = top;
        out[n + 1..].fill(0);
        return 0;
    }
    if is_school(l, s) {
        return mul_buf(long, short, out);
    }
    let (split, cross_len) = karatsuba_split(l, s);
    let (cross, rest) = scratch.split_at_mut(cross_len);
    karatsuba_core(long, short, split, out, cross, rest)
}

// The scratch karatsuba_mul needs for l x s, either order: none where it takes no Karatsuba level.
pub fn find_karatsuba_scratch(l: usize, s: usize) -> usize {
    let (l, s) = (l.max(s), l.min(s));
    if s <= 2 || is_school(l, s) {
        return 0;
    }
    karatsuba_level_scratch(l, s)
}

// A karatsuba_core level's scratch at l x s (l >= s, l >= 4) and the most its products ask, under
// any `mul.kara`: a table can only make a product schoolbook, which asks nothing, so this bounds
// the need with every product of s >= 4 Karatsuba (the table's least for Karatsuba), a few limbs
// over it and never under. It reads no table. Levels that cut the long side alone keep s limbs
// each and leave long sides within a limb of each other (lo..=hi); a long side under 2 s - 2 takes
// a Karatsuba level, which kara_long_bound bounds.
pub fn karatsuba_level_scratch(l: usize, s: usize) -> usize {
    if s <= 3 {
        return s;
    }
    let (mut lo, mut hi, mut kept, mut need) = (l, l, 0, 0);
    loop {
        for c in lo..=hi.min(2 * s - 3) {
            need = need.max(kept + kara_long_bound(c));
        }
        if hi < 2 * s - 2 {
            return need;
        }
        kept += s;
        (lo, hi) = ((lo.max(2 * s - 2) / 2).max(s), hi.div_ceil(2).max(s));
    }
}

// The most scratch any product of a long side of at most l limbs asks of karatsuba_mul, under any
// table, non-decreasing in l: a level on a long side of L keeps at most 2 ⌈L/2⌉ + 1 limbs (its
// cross buffer, or the s <= ⌊L/2⌋ + 1 a cut keeps) and leaves products of at most ⌈L/2⌉ + 1 limbs
// a side; under 4 limbs nothing is Karatsuba.
fn kara_long_bound(mut l: usize) -> usize {
    let mut need = 0;
    while l >= 4 {
        need += 2 * l.div_ceil(2) + 1;
        l = l.div_ceil(2) + 1;
    }
    need
}

#[cfg(feature = "std")]
pub fn karatsuba_entry_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    let n = find_karatsuba_scratch(long.len(), short.len());
    karatsuba_mul(long, short, out, DynScratch::acquire().get(n))
}

// karatsuba_entry_dyn on stack scratch. The sizing asks under 2 N for a product that fits N, under
// any table; operands past N can run short, where karatsuba_mul panics (out of contract: it has no
// scratch-short fallback).
pub fn karatsuba_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    let n = find_karatsuba_scratch(long.len(), short.len()).min(StaticScratch::<N, 2>::LEN);
    let mut scratch = StaticScratch::<N, 2>::new();
    // SAFETY: karatsuba_mul writes each scratch limb it reads, as the pooled scratch needs too.
    karatsuba_mul(long, short, out, unsafe { scratch.get(n) })
}

//TOOM-3 LIMB KERNELS
// Toom-3's own helpers, for its products and its square: buffers cut into named pieces, and the
// interpolation's fused passes, asm on both architectures (the exact ÷3, the rsh1s, x - 2y).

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
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        const D: u128 = (u64::MAX / 3) as u128;
        let (mut c, mut h) = (false, 0u64);
        for i in 0..len {
            let (a, b) = (*x.add(i), *y.add(i));
            let s = if ADD {
                let (s1, c1) = a.overflowing_add(b);
                let (s2, c2) = s1.overflowing_add(c as u64);
                c = c1 | c2;
                s2
            } else {
                let (s1, b1) = a.overflowing_sub(b);
                let (s2, b2) = s1.overflowing_sub(c as u64);
                c = b1 | b2;
                s2
            };
            let prod = s as u128 * D;
            let (q, borrow) = h.overflowing_sub(prod as u64);
            h = q.wrapping_sub((prod >> 64) as u64).wrapping_sub(borrow as u64);
            *x.add(i) = q;
        }
        (c, h)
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
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let step = |a: u64, b: u64, c: &mut bool| -> u64 {
            match MODE {
                RSH1_ADD => {
                    let (s1, c1) = a.overflowing_add(b);
                    let (s2, c2) = s1.overflowing_add(*c as u64);
                    *c = c1 | c2;
                    s2
                }
                RSH1_SUB => {
                    let (s1, b1) = a.overflowing_sub(b);
                    let (s2, b2) = s1.overflowing_sub(*c as u64);
                    *c = b1 | b2;
                    s2
                }
                _ => {
                    let (s1, b1) = b.overflowing_sub(a);
                    let (s2, b2) = s1.overflowing_sub(*c as u64);
                    *c = b1 | b2;
                    s2
                }
            }
        };
        let mut c = false;
        let mut prev = step(*x, *y, &mut c);
        for i in 1..len {
            let cur = step(*x.add(i), *y.add(i), &mut c);
            *x.add(i - 1) = (prev >> 1) | (cur << 63);
            prev = cur;
        }
        *x.add(len - 1) = (prev >> 1) | ((c as u64) << 63);
        c
    }
}

// x - 2 y into x (x.len() >= y.len()), borrowing through x's upper limbs, and the borrow owed by
// the limb above x: sub_mul(x, y, 2) to the limb (GMP's sublsh1_n), with 2 y made by shifts and
// one borrow chain, where sub_mul's row multiplies (on AArch64 that row is one limb a pass, about
// 3.3 cycles a limb, its product carry and its borrow sharing C; this is about 1.1. On x86-64 the
// mulx row is about 2.3 and this about 1.5).
pub fn sub_twice(x: &mut [u64], y: &[u64]) -> u64 {
    assert!(x.len() >= y.len(), "x must be at least as long as y");
    if y.is_empty() {
        return 0;
    }
    let (lo, hi) = x.split_at_mut(y.len());
    // SAFETY: lo and y are valid for y.len() limbs, and each limb of lo is read before it is
    // written.
    let owed = unsafe { sub_twice_asm(lo.as_mut_ptr(), y.as_ptr(), y.len()) };
    if hi.is_empty() {
        owed
    } else {
        sub_prim(hi, owed) as u64
    }
}

// x86-64: shld makes each limb of 2 y (y's limb and the top bit of the one below, p) but writes
// CF, so the borrow waits in cb (0 or all ones) while a block's limbs are made, and add cb, cb puts
// it back for the sbb chain. The head is len's low bits (a limb, a pair, 4 limbs), then 8 limbs a
// block, the most the 13 registers hold: a block's first x limb goes through cb (free from add
// cb, cb to sbb cb, cb), each later one through the t the sbb before it freed. y is read at x + d,
// so one pointer moves. Both streams are prefetched 4 lines ahead: off line alignment, the
// hardware prefetchers fall behind on 8 limbs a block once x and y come from L2. mov, lea and
// prefetcht0 leave CF alone.
#[cfg(target_arch = "x86_64")]
#[inline(never)]
unsafe fn sub_twice_x86(x: *mut u64, y: *const u64, len: usize) -> u64 {
    let owed: u64;
    asm!(
        "test {n:e}, 1",
        "jz 2f",
        "mov {p}, [{x} + {d}]",
        "lea {t0}, [{p} + {p}]",
        "mov {t1}, [{x}]",
        "sub {t1}, {t0}",
        "mov [{x}], {t1}",
        "sbb {cb}, {cb}",
        "lea {x}, [{x} + 8]",
        "2:",
        "test {n:e}, 2",
        "jz 3f",
        "mov {t0}, [{x} + {d}]",
        "mov {t1}, [{x} + {d} + 8]",
        // Top down, so each shld reads the limb below before it is shifted.
        "shld {t1}, {t0}, 1",
        "shld {t0}, {p}, 1",
        "mov {p}, [{x} + {d} + 8]",
        "add {cb}, {cb}",
        "mov {t2}, [{x}]",
        "sbb {t2}, {t0}",
        "mov [{x}], {t2}",
        "mov {t2}, [{x} + 8]",
        "sbb {t2}, {t1}",
        "mov [{x} + 8], {t2}",
        "sbb {cb}, {cb}",
        "lea {x}, [{x} + 16]",
        "3:",
        "test {n:e}, 4",
        "jz 4f",
        "mov {t0}, [{x} + {d}]",
        "mov {t1}, [{x} + {d} + 8]",
        "mov {t2}, [{x} + {d} + 16]",
        "mov {t3}, [{x} + {d} + 24]",
        "shld {t3}, {t2}, 1",
        "shld {t2}, {t1}, 1",
        "shld {t1}, {t0}, 1",
        "shld {t0}, {p}, 1",
        "mov {p}, [{x} + {d} + 24]",
        "add {cb}, {cb}",
        "mov {t4}, [{x}]",
        "sbb {t4}, {t0}",
        "mov [{x}], {t4}",
        "mov {t4}, [{x} + 8]",
        "sbb {t4}, {t1}",
        "mov [{x} + 8], {t4}",
        "mov {t4}, [{x} + 16]",
        "sbb {t4}, {t2}",
        "mov [{x} + 16], {t4}",
        "mov {t4}, [{x} + 24]",
        "sbb {t4}, {t3}",
        "mov [{x} + 24], {t4}",
        "sbb {cb}, {cb}",
        "lea {x}, [{x} + 32]",
        "4:",
        "shr {n}, 3",
        "jz 6f",
        "5:",
        "prefetcht0 [{x} + {d} + 256]",
        "prefetcht0 [{x} + 256]",
        "mov {t0}, [{x} + {d}]",
        "mov {t1}, [{x} + {d} + 8]",
        "mov {t2}, [{x} + {d} + 16]",
        "mov {t3}, [{x} + {d} + 24]",
        "mov {t4}, [{x} + {d} + 32]",
        "mov {t5}, [{x} + {d} + 40]",
        "mov {t6}, [{x} + {d} + 48]",
        "mov {t7}, [{x} + {d} + 56]",
        "shld {t7}, {t6}, 1",
        "shld {t6}, {t5}, 1",
        "shld {t5}, {t4}, 1",
        "shld {t4}, {t3}, 1",
        "shld {t3}, {t2}, 1",
        "shld {t2}, {t1}, 1",
        "shld {t1}, {t0}, 1",
        "shld {t0}, {p}, 1",
        "mov {p}, [{x} + {d} + 56]",
        "add {cb}, {cb}",
        "mov {cb}, [{x}]",
        "sbb {cb}, {t0}",
        "mov [{x}], {cb}",
        "mov {t0}, [{x} + 8]",
        "sbb {t0}, {t1}",
        "mov [{x} + 8], {t0}",
        "mov {t1}, [{x} + 16]",
        "sbb {t1}, {t2}",
        "mov [{x} + 16], {t1}",
        "mov {t2}, [{x} + 24]",
        "sbb {t2}, {t3}",
        "mov [{x} + 24], {t2}",
        "mov {t3}, [{x} + 32]",
        "sbb {t3}, {t4}",
        "mov [{x} + 32], {t3}",
        "mov {t4}, [{x} + 40]",
        "sbb {t4}, {t5}",
        "mov [{x} + 40], {t4}",
        "mov {t5}, [{x} + 48]",
        "sbb {t5}, {t6}",
        "mov [{x} + 48], {t5}",
        "mov {t6}, [{x} + 56]",
        "sbb {t6}, {t7}",
        "mov [{x} + 56], {t6}",
        "sbb {cb}, {cb}",
        "lea {x}, [{x} + 64]",
        "dec {n}",
        "jnz 5b",
        "6:",
        // y's top bit plus the borrow (cb is minus it).
        "shr {p}, 63",
        "sub {p}, {cb}",
        x = inout(reg) x => _,
        d = in(reg) (y as usize).wrapping_sub(x as usize),
        n = inout(reg) len => _,
        p = inout(reg) 0u64 => owed,
        cb = inout(reg) 0u64 => _,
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
    owed
}

// x[..len] -= 2 y[..len] (len >= 1), returning y's top bit plus the borrow (0 to 2). p is the y
// limb below, whose top bit extr shifts in; a limb, then a pair, by tbz on len's low bits, then
// 4 limbs a block, as aors_aarch. extr, mov, lsr, sub, tbz and cbz leave C alone.
#[cfg(target_arch = "aarch64")]
#[inline(never)]
unsafe fn sub_twice_aarch(x: *mut u64, y: *const u64, len: usize) -> u64 {
    let owed: u64;
    asm!(
        "cmp xzr, xzr",                         // C = 1: no borrow
        "mov {p}, xzr",
        "tbz {n}, #0, 2f",
        "ldr {b0}, [{y}], #8",
        "ldr {a0}, [{x}]",
        "extr {p}, {b0}, {p}, #63",
        "sbcs {a0}, {a0}, {p}",
        "str {a0}, [{x}], #8",
        "mov {p}, {b0}",
        "2:",
        "tbz {n}, #1, 3f",
        "ldp {b0}, {b1}, [{y}], #16",
        "ldp {a0}, {a1}, [{x}]",
        "extr {p}, {b0}, {p}, #63",
        "extr {b0}, {b1}, {b0}, #63",
        "sbcs {a0}, {a0}, {p}",
        "sbcs {a1}, {a1}, {b0}",
        "stp {a0}, {a1}, [{x}], #16",
        "mov {p}, {b1}",
        "3:",
        "lsr {n}, {n}, #2",
        "cbz {n}, 5f",
        "4:",
        "ldp {b0}, {b1}, [{y}], #16",
        "ldp {b2}, {b3}, [{y}], #16",
        "ldp {a0}, {a1}, [{x}]",
        "ldp {a2}, {a3}, [{x}, #16]",
        "extr {p}, {b0}, {p}, #63",
        "extr {b0}, {b1}, {b0}, #63",
        "extr {b1}, {b2}, {b1}, #63",
        "extr {b2}, {b3}, {b2}, #63",
        "sbcs {a0}, {a0}, {p}",
        "sbcs {a1}, {a1}, {b0}",
        "sbcs {a2}, {a2}, {b1}",
        "sbcs {a3}, {a3}, {b2}",
        "stp {a0}, {a1}, [{x}], #16",
        "stp {a2}, {a3}, [{x}], #16",
        "mov {p}, {b3}",
        "sub {n}, {n}, #1",
        "cbnz {n}, 4b",
        "5:",
        "cset {o}, cc",
        "add {o}, {o}, {p}, lsr #63",
        x = inout(reg) x => _,
        y = inout(reg) y => _,
        n = inout(reg) len => _,
        o = out(reg) owed,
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
    owed
}

// len >= 1.
#[inline(always)]
unsafe fn sub_twice_asm(x: *mut u64, y: *const u64, len: usize) -> u64 {
    #[cfg(target_arch = "aarch64")]
    {
        sub_twice_aarch(x, y, len)
    }
    #[cfg(target_arch = "x86_64")]
    {
        sub_twice_x86(x, y, len)
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        let (mut prev, mut borrow) = (0u64, false);
        for i in 0..len {
            let yi = *y.add(i);
            let two_y = (yi << 1) | (prev >> 63);
            prev = yi;
            let (d1, b1) = (*x.add(i)).overflowing_sub(two_y);
            let (d2, b2) = d1.overflowing_sub(borrow as u64);
            *x.add(i) = d2;
            borrow = b1 | b2;
        }
        (prev >> 63) + borrow as u64
    }
}

//TOOM-3 MULTIPLICATION
// Above Karatsuba. Each level cuts the long side into three pieces of k = ceil(l/3) limbs and,
// by how many pieces of k the short side has, evaluates at 0, 1, -1, 2 and infinity (Toom-(3,3)),
// at 0, 1, -1 and infinity (Toom-(3,2)), or cuts the long side alone (Toom-(3,1)). Under the cut,
// karatsuba_mul. Reached by its entries only.
// Time: O(l^b), b = log_3(5) = 1.465
// Space (find_toom_3_scratch): about 2.5 l balanced; a level 5k + 4, 4k + 2 or s.

// Toom-3's minimum leaf cut: a Toom level needs 5 limbs (under that a's last piece is empty).
pub const TOOM_3_MIN_LEAF: usize = 5;

// Whether toom_3_mul takes a Toom level at l x s (l >= s) under leaf cut `leaf`.
#[inline(always)]
pub fn is_toom_3_at(_l: usize, s: usize, leaf: usize) -> bool {
    s >= leaf.max(TOOM_3_MIN_LEAF)
}

#[inline(always)]
pub fn is_toom_3(l: usize, s: usize) -> bool {
    is_toom_3_at(l, s, k::mul::toom3_leaf())
}

// x less a zero top limb: an evaluated sum is k + 1 limbs only where it carries.
#[inline(always)]
fn trim_top(x: &[u64]) -> &[u64] {
    &x[..x.len() - (x[x.len() - 1] == 0) as usize]
}

// |x - y| into d, zero past it (d no shorter than x, x than y), and whether x < y (x's limbs past
// y's are then zero).
#[inline(always)]
fn abs_diff_into(d: &mut [u64], x: &[u64], y: &[u64]) -> bool {
    let neg = cmp_buf(x, y) == core::cmp::Ordering::Less;
    let (hi, lo) = if neg { (y, &x[..y.len()]) } else { (x, y) };
    sub_into(&mut d[..hi.len()], hi, lo);
    if hi.len() < d.len() {
        d[hi.len()..].fill(0);
    }
    neg
}

// src B^at into out, the limbs that fit; returns what lands past out's end (the carry and src's
// limb at out.len()), owed to the top limb. src's limbs past that are zero.
#[inline(always)]
fn add_at(out: &mut [u64], at: usize, src: &[u64]) -> u64 {
    let fit = (out.len() - at).min(src.len());
    let carry = add_buf(&mut out[at..], &src[..fit]) as u64;
    debug_assert!(src[fit..].iter().skip(1).all(|&x| x == 0));
    carry + src.get(fit).copied().unwrap_or(0)
}

// x0 + x1 X + x2 X^2 (x0, x1 of k limbs, x2 at most k; g of k limbs) at 1 and -1, into k + 1
// limbs by way of g = x0 + x2 (tops at most 2 and 1), and whether the value at -1 is negative.
fn toom_3_eval([x0, x1, x2]: [&[u64]; 3], g: &mut [u64], s1: &mut [u64], sm1: &mut [u64]) -> bool {
    let k = x0.len();
    let (g, x1) = (&mut g[..k], &x1[..k]);
    let gk = add_into(g, x0, x2) as u64;
    s1[k] = gk + add_into(&mut s1[..k], g, x1) as u64;
    let neg = gk == 0 && cmp_buf(g, x1) == core::cmp::Ordering::Less;
    let (hi, lo) = if neg { (x1, &*g) } else { (&*g, x1) };
    let borrow = sub_into(&mut sm1[..k], hi, lo) as u64;
    sm1[k] = if neg { 0 } else { gk - borrow };
    neg
}

// Toom-(3,3): a = a0 + a1 X + a2 X^2, b likewise, X = B^k, s > 2k. vm1 and v2 in scratch; v0, v1
// and vinf in out, v1's top limb under vinf's first. Never inlined, nor toom_32: inlined in
// toom_3_mul, their asm add and sub loops ran up to half again as long.
#[inline(never)]
fn toom_33(a: &[u64], b: &[u64], k: usize, out: &mut [u64], tmp: &mut [u64], leaf: usize) -> u64 {
    let (kk, w) = (k + 1, 2 * k + 1);
    let ([a0, a1], a2) = split_buf(a, [k, k]);
    let ([b0, b1], b2) = split_buf(b, [k, k]);
    // Scratch: vm1 (g before it), v2 (asm1 and bsm1 before it, a limb past its end), as1. Out: bs1,
    // as2 and bs2 until the products land on them.
    let ([wm, mid, as1], rest) = split_buf_mut(tmp, [w, w + 1, kk]);
    let ([bs1, as2, bs2], _) = split_buf_mut(&mut *out, [kk, kk, kk]);
    let (asm1, bsm1) = mid.split_at_mut(kk);
    let sa = toom_3_eval([a0, a1, a2], &mut wm[..k], as1, asm1);
    as2[k] = as1[k] + add_into(&mut as2[..k], &as1[..k], a1) as u64; // at 2: s1 + x1 + 3 x2, its top at most 6
    add_mul(as2, a2, 3);
    let neg = sa != toom_3_eval([b0, b1, b2], &mut wm[..k], bs1, bsm1);
    bs2[k] = bs1[k] + add_into(&mut bs2[..k], &bs1[..k], b1) as u64;
    add_mul(bs2, b2, 3);
    // Each product of evaluations fits its 2k + 1 limbs, so returns 0.
    toom_3_mul_at(trim_top(asm1), trim_top(bsm1), wm, rest, leaf);
    toom_3_mul_at(trim_top(as2), trim_top(bs2), &mut mid[..w], rest, leaf);
    // v1 into out[2k..4k + 1] over as2 and bs2, then v0.
    let ([bs1, _, w1], _) = split_buf_mut(&mut *out, [kk, k - 1, w]);
    toom_3_mul_at(trim_top(as1), trim_top(bs1), w1, rest, leaf);
    let ([v0, w1], _) = split_buf_mut(&mut *out, [2 * k, w]);
    toom_3_mul_at(a0, b0, v0, rest, leaf);

    // The interpolation. In brackets, a value's coefficients of (c4, c3, c2, c1, c0).
    let w2 = &mut mid[..w];
    addsub_divexact_by3(w2, wm, neg); // (v2 - vm1) / 3 [5 3 1 1 0], from [15 9 3 3 0]
    if neg {
        add_rsh1(wm, w1);
    } else {
        rsub_rsh1(wm, w1);
    } // (v1 - vm1) / 2 [0 1 0 1 0]
    sub_buf(w1, v0); // [1 1 1 1 0]
    sub_rsh1(w2, w1); // [2 1 0 0 0]
    sub_buf(w1, wm); // [1 0 1 0 0]

    // vinf = a2 b2 into out[4k..] over v1's top limb, kept in top1; it is out[4k..4k + lv] and of.
    let top1 = out[4 * k];
    let lv = (a2.len() + b2.len()).min(out.len() - 4 * k);
    let mut of = toom_3_mul_at(a2, b2, &mut out[4 * k..], rest, leaf);
    let (lo, hi) = out.split_at_mut(4 * k);
    let vinf = &hi[..lv];
    // c3 = t2 - 2 vinf.
    sub_twice(w2, vinf);
    if of != 0 {
        sub_prim(&mut w2[lv..], of << 1);
        sub_prim(&mut w2[lv + 1..], of >> 63);
    }
    // c2 = t1 - vinf: out[2k..4k], and top1 less what borrows past it (of is 0 where lv = 2k).
    let w1 = &mut lo[2 * k..];
    let borrow = sub_buf(w1, vinf) as u64 + sub_prim(&mut w1[lv..], of) as u64;
    sub_buf(wm, w2); // c1 = tm1 - c3
    of += add_prim(&mut out[4 * k..], top1 - borrow) as u64;
    of += add_at(out, k, wm);
    of + add_at(out, 3 * k, w2)
}

// Toom-(3,2): a = a0 + a1 X + a2 X^2, b = b0 + b1 X, X = B^k, l / 2 < s <= 2k (so s > k for l >= 5).
// v1 and vm1 in scratch, v0 and vinf in out with the gap between them filled from c2.
#[inline(never)]
fn toom_32(a: &[u64], b: &[u64], k: usize, out: &mut [u64], scratch: &mut [u64], leaf: usize) -> u64 {
    let (kk, w) = (k + 1, 2 * k + 1);
    let ([a0, a1], a2) = split_buf(a, [k, k]);
    let ([b0], b1) = split_buf(b, [k]);
    // Scratch: v1 (asm1 and bsm1 before it) and vm1 (g before it). Out: as1 and bs1.
    let ([w1, wm], rest) = split_buf_mut(scratch, [w, w]);
    let ([as1, bs1], _) = split_buf_mut(&mut *out, [kk, kk]);
    let (asm1, bsm1) = w1.split_at_mut(kk);
    let sa = toom_3_eval([a0, a1, a2], &mut wm[..k], as1, asm1);
    bs1[k] = add_into(&mut bs1[..k], b0, b1) as u64;
    let neg = sa != abs_diff_into(bsm1, b0, b1);
    toom_3_mul_at(trim_top(asm1), bsm1, wm, rest, leaf);
    toom_3_mul_at(trim_top(as1), trim_top(bs1), w1, rest, leaf);
    toom_3_mul_at(a0, b0, &mut out[..2 * k], rest, leaf);
    // vinf = a2 b1: out[3k..3k + lv] and of.
    let lv = (a2.len() + b1.len()).min(out.len() - 3 * k);
    let mut of = toom_3_mul_at(a2, b1, &mut out[3 * k..], rest, leaf);

    // (v1 - |vm1|) / 2 and |vm1| plus it are c0 + c2 and c1 + c3 where vm1 < 0, and the other way
    // round where it is not.
    sub_rsh1(w1, wm);
    add_buf(wm, w1);
    let (c02, c13) = if neg { (w1, wm) } else { (wm, w1) };
    // c2 = c02 - v0: its low k limbs straight into the gap out[2k..3k], the rest in place.
    let (v0, gap) = out[..3 * k].split_at_mut(2 * k);
    let borrow = sub_into(gap, &c02[..k], &v0[..k]);
    sub_buf(&mut c02[k..], &v0[k..]);
    sub_prim(&mut c02[k..], borrow as u64);
    sub_buf(c13, &out[3 * k..3 * k + lv]);
    sub_prim(&mut c13[lv..], of); // c1
    of += add_at(out, 3 * k, &c02[k..]);
    of + add_at(out, k, c13)
}

// a x b, either order, into out (>= a + b - 1 limbs): under `leaf` karatsuba_mul, for s <= l / 2
// a 2-way half-cut on the long side, else Toom-(3,3) or Toom-(3,2) at k = ceil(l / 3).
fn toom_3_mul_at(a: &[u64], b: &[u64], out: &mut [u64], scratch: &mut [u64], leaf: usize) -> u64 {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let (l, s) = (a.len(), b.len());
    if !is_toom_3_at(l, s, leaf) {
        return karatsuba_mul(a, b, out, scratch);
    }
    if s <= l / 2 {
        let (keep, rest) = scratch.split_at_mut(s);
        return split_mul(a, b, l / 2, out, keep, rest, |x, y, o, t| {
            toom_3_mul_at(x, y, o, t, leaf)
        });
    }
    let k = l.div_ceil(3);
    if s > 2 * k {
        toom_33(a, b, k, out, scratch, leaf)
    } else {
        toom_32(a, b, k, out, scratch, leaf)
    }
}

// Knob-independent upper bound on `toom_3_mul_at`'s scratch for l x s over every valid `leaf >= 5`
// (and every Karatsuba table): invariant 1 holds for static Toom-3 under all knob vectors.
pub fn find_toom_3_scratch(l: usize, s: usize) -> usize {
    let (l, s) = (l.max(s), l.min(s));
    let kara = find_karatsuba_scratch(l, s);
    if s < TOOM_3_MIN_LEAF {
        return kara;
    }
    let f = find_toom_3_scratch;
    let toom = if s <= l / 2 {
        let half = l / 2;
        let lo = f(half, s);
        let hi = if l - half == half { lo } else { f(l - half, s) };
        s + lo.max(hi)
    } else {
        let k = l.div_ceil(3);
        let la2 = l - 2 * k;
        let (level, t) = if s > 2 * k {
            (5 * k + 4, s - 2 * k)
        } else {
            (4 * k + 2, s - k)
        };
        let mut sub = f(k, k).max(f(k + 1, k)).max(f(k + 1, k + 1));
        if la2 != k || t != k {
            sub = sub.max(f(la2, t));
        }
        level + sub
    };
    kara.max(toom)
}

#[cfg(feature = "std")]
pub fn toom_3_entry_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    toom_3_entry_dyn_at(long, short, out, k::mul::toom3_leaf())
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn toom_3_entry_dyn_at(long: &[u64], short: &[u64], out: &mut [u64], leaf: usize) -> u64 {
    let n = find_toom_3_scratch(long.len(), short.len());
    toom_3_mul_at(long, short, out, DynScratch::acquire().get(n), leaf)
}

// toom_3_entry_dyn on stack scratch: up to 2N limbs.
pub fn toom_3_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    toom_3_entry_static_at::<N>(long, short, out, k::mul::toom3_leaf())
}

#[doc(hidden)]
pub fn toom_3_entry_static_at<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    leaf: usize,
) -> u64 {
    let n = find_toom_3_scratch(long.len(), short.len());
    if n > StaticScratch::<N, 2>::LEN {
        return karatsuba_entry_static::<N>(long, short, out);
    }
    let mut scratch = StaticScratch::<N, 2>::new();
    // SAFETY: toom_3_mul_at writes each scratch limb it reads, as the pooled scratch needs too.
    toom_3_mul_at(long, short, out, unsafe { scratch.get(n) }, leaf)
}

//FFT MULTIPLICATION
//
// The transforms, balanced 16-bit digit decomposition, half-length real-FFT packing, formal
// rounding bounds, and optional prime verification are the `bigbits-fft` crate (pinned in
// Cargo.toml), behind `bigbits_fft::Product` (full products & squares) and
// `bigbits_fft::limb::SpectrumPlan` (middle products, cyclic squares mod B^m - 1, and batched
// quadratic forms). Both `std` (cached tables, rayon pool via `utils::fft_tuning`) and `no_std`
// (caller-lent stack scratch via `*_in` and `FFT_ONE`) are supported. Any `Err(_)` (`Unproven`,
// `VerificationFailed`, `Imprecise`, `TooLarge`) reroutes transparently to the exact NTT engine.

static FFT_REROUTES: core::sync::atomic::AtomicU64 = core::sync::atomic::AtomicU64::new(0);

#[inline]
fn note_reroute() {
    FFT_REROUTES.fetch_add(1, core::sync::atomic::Ordering::Relaxed);
}

/// How many FFT calls the entries have rerouted to the NTT in this process (a diagnostic).
#[doc(hidden)]
pub fn fft_reroutes() -> u64 {
    FFT_REROUTES.load(core::sync::atomic::Ordering::Relaxed)
}

/// The smallest `bigbits-fft` digit count at or above `n` digits (`4 * o * 2^a` with `o` in
/// `bigbits-fft`'s odd parts).
pub fn find_fft_size(n: usize) -> usize {
    let min_limbs = n.div_ceil(4).max(1);
    fft_limb::SpectrumPlan::cyclic_len(min_limbs)
        .map(|m| 4 * m)
        .unwrap_or_else(|_| 4 * min_limbs.next_power_of_two())
}

#[cfg(feature = "std")]
fn fft_dyn(a: &[u64], b: Option<&[u64]>, out: &mut [u64], t: &FftTuning) -> u64 {
    let la = buf_len(a);
    let lb = b.map_or(la, buf_len);
    if la == 0 || lb == 0 {
        out.fill(0);
        return 0;
    }
    let a = &a[..la];
    let b = b.map(|x| &x[..lb]);
    assert!(
        out.len() >= la + lb - 1,
        "out is not large enough for multiplication"
    );
    let res = FftProduct::new(la, lb, t).and_then(|plan| {
        let plan = plan.with_verification(FFT_VERIFICATION);
        let mut guard = DynScratch::acquire();
        let scratch = guard.get(plan.scratch_len());
        match b {
            Some(b) => plan.mul(a, b, out, scratch),
            None => plan.sqr(a, out, scratch),
        }
    });
    match res {
        Ok(top) => {
            #[cfg(debug_assertions)]
            {
                let ra = Residues::of(a);
                let rb = b.map_or(ra, Residues::of);
                assert_eq!(
                    Residues::of_with_top(out, top),
                    ra.mul(rb),
                    "fft_dyn: the {la}x{lb} FFT product fails its residue check"
                );
            }
            top
        }
        Err(_) => {
            note_reroute();
            ntt_dyn(a, b, out, &ntt_tuning(la + lb))
        }
    }
}

/// `long * short` into `out` via `bigbits_fft::Product` under this build's [`FFT_VERIFICATION`]
/// policy, falling back transparently to [`ntt_entry_dyn`] when unproven or out of reach.
#[cfg(feature = "std")]
pub fn fft_entry_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    let pts = 2usize.saturating_mul(long.len().saturating_add(short.len()));
    fft_entry_dyn_at(long, short, out, &fft_tuning(pts))
}

/// Alias of [`fft_entry_dyn`].
#[cfg(feature = "std")]
pub fn fft_entry(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    fft_entry_dyn(long, short, out)
}

/// [`fft_entry_dyn`] under an explicit [`bigbits_fft::Tuning`], for tests and the `fft` tuner.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_entry_dyn_at(long: &[u64], short: &[u64], out: &mut [u64], t: &FftTuning) -> u64 {
    fft_dyn(long, Some(short), out, t)
}

// The static FFT's stack guard, by `bigbits_fft::Product`'s compile-time-proved lines:
// tables <= TABLE_SLOPE / 2 * (la + lb) + TABLE_EXTRA,
// scratch <= SCRATCH_SLOPE / 2 * (la + lb) + SCRATCH_EXTRA.
// For a product fitting N limbs, la + lb <= N + 1, so 17 N + 577 words hold every product.
const FFT_ROWS: usize = FftProduct::TABLE_SLOPE / 2 + FftProduct::SCRATCH_SLOPE / 2;
const FFT_EXTRA: usize = FftProduct::TABLE_SLOPE / 2
    + FftProduct::TABLE_EXTRA
    + FftProduct::SCRATCH_SLOPE / 2
    + FftProduct::SCRATCH_EXTRA;
const _: () = assert!(FftProduct::TABLE_SLOPE % 2 == 0 && FftProduct::SCRATCH_SLOPE % 2 == 0);
pub(crate) type FftScratch<const N: usize> = StaticScratch<N, FFT_ROWS, FFT_EXTRA>;

/// `long * short` into `out` on stack scratch (`no_std`-clean) via `bigbits_fft::Product::new_in`,
/// falling back transparently to [`ntt_entry_static`] when unproven or out of reach.
pub fn fft_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    fft_entry_static_at::<N>(long, short, out, &fft_tuning_static())
}

/// [`fft_entry_static`] under an explicit `bigbits_fft::Tuning` (clamped off-pool via
/// [`fft_off_pool`]), for tests and the tuner.
#[doc(hidden)]
pub fn fft_entry_static_at<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    t: &FftTuning,
) -> u64 {
    fft_static::<N>(long, Some(short), out, t)
}

// `fft_dyn` on stack scratch, strictly single-threaded (`fft_off_pool`): a frame of its own so a
// dispatcher that takes another algorithm (or NTT) never holds both guards simultaneously.
#[inline(never)]
fn fft_static<const N: usize>(
    a: &[u64],
    b: Option<&[u64]>,
    out: &mut [u64],
    t: &FftTuning,
) -> u64 {
    let t = &fft_off_pool(t);
    let la = buf_len(a);
    let lb = b.map_or(la, buf_len);
    if la == 0 || lb == 0 {
        out.fill(0);
        return 0;
    }
    assert!(
        la + lb - 1 <= N && out.len() >= la + lb - 1,
        "inputs exceed static capacity"
    );
    let a = &a[..la];
    let b = b.map(|x| &x[..lb]);
    let Ok(table_len) = FftProduct::table_len(la, lb, t) else {
        note_reroute();
        return ntt_static::<N>(a, b, out, &ntt_tuning_static());
    };
    let work = FftProduct::SCRATCH_SLOPE / 2 * (la + lb) + FftProduct::SCRATCH_EXTRA;
    let res = {
        let mut guard = FftScratch::<N>::new();
        // SAFETY: `new_in` writes `tables` before reading; `mul`/`sqr` writes `scratch` before reading.
        let [tables, scratch] = unsafe { guard.get_splits([table_len, work]) };
        FftProduct::new_in(la, lb, tables, t).and_then(|plan| {
            let plan = plan.with_verification(FFT_VERIFICATION);
            let need = plan.scratch_len();
            match b {
                Some(b) => plan.mul(a, b, out, &mut scratch[..need]),
                None => plan.sqr(a, out, &mut scratch[..need]),
            }
        })
    };
    match res {
        Ok(top) => top,
        Err(_) => {
            note_reroute();
            ntt_static::<N>(a, b, out, &ntt_tuning_static())
        }
    }
}

//NTT MULTIPLICATION
//
// The transforms, their tables, the primes and the CRT are the bigbits-ntt crate (its own
// repository, pinned in Cargo.toml), behind its plans: a `Product` for a product or a square, a
// `SpectrumPlan` for a middle product and a batch. What is here lends a plan its buffers (pooled
// scratch, or a static entry's stack, the twiddle tables included), passes it the NTT's tuning
// (`utils::ntt_tuning`) and fits its limbs to the entries' contracts.

// A stage of a batch: `task` once for each of `items`, with scratch. With no helpers, or on a pool
// of one thread, in turn on this thread. Otherwise this thread and that many jobs on the pool
// each take the next item until none is left, each as a branch of a section (docs/parallel.md),
// so a stage whose helpers are slow to wake is done by those awake. The scope still waits for
// every helper to have run: the floor under a pooled call. A stage of n tasks asks for n - 1
// helpers.
#[cfg(feature = "std")]
fn each_task<T: Send>(
    helpers: usize,
    items: impl Iterator<Item = T> + Send,
    task: impl Fn(T, &mut DynScratch) + Sync,
) {
    if helpers == 0 || pool_width() == 1 {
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

// A GPU spectrum plan when `gpu` is enabled and `t` requests GPU offload (30-bit under
// `device_wide`, else 60-bit); returns `None` if no GPU is available or the device declines.
#[cfg(feature = "gpu")]
fn ntt_gpu_spectrum_plan(len: usize, bound: Bound, t: &Tuning) -> Option<SpectrumPlan<'static>> {
    let want64 = t.device_wide().is_some_and(|w| len >= w);
    if want64 {
        SpectrumPlan::gpu64(len, bound, t)
            .or_else(|_| SpectrumPlan::gpu32(len, bound, t))
            .ok()
    } else {
        SpectrumPlan::gpu32(len, bound, t)
            .or_else(|_| SpectrumPlan::gpu64(len, bound, t))
            .ok()
    }
}

// Whether a dynamic NTT spectrum/cyclic call should try the GPU under `t`: enabled in `gpu`
// builds when `t.device_from()` reaches `len` (for `_at` tests/tuner) or `ntt_spec_uses_gpu(len)`.
#[cfg(feature = "gpu")]
fn ntt_want_gpu_spec(len: usize, t: &Tuning, explicit: bool) -> bool {
    if explicit {
        t.device_from().is_some_and(|from| len >= from)
    } else {
        ntt_spec_uses_gpu(len)
    }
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

const NTT_REACH: &str = "operands this long fit no address space";

#[cfg(feature = "std")]
pub fn ntt_entry_dyn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    ntt_entry_dyn_at(a, b, out, &ntt_tuning(a.len() + b.len()))
}

/// [`ntt_entry_dyn`] under an explicit tuning of the NTT, for the tests and the tuner.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_entry_dyn_at(a: &[u64], b: &[u64], out: &mut [u64], t: &Tuning) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    ntt_dyn(a, Some(b), out, t)
}

// a b, or a's square with no b, for nonempty operands: the crate's `Product`, on the process's
// tables and pooled scratch (uses halved squaring scratch when `b` is `None`).
#[cfg(feature = "std")]
fn ntt_dyn(a: &[u64], b: Option<&[u64]>, out: &mut [u64], t: &Tuning) -> u64 {
    let (la, lb) = (a.len(), b.unwrap_or(a).len());
    assert!(
        out.len() >= la + lb - 1,
        "out is not large enough for multiplication"
    );
    let product = Product::new(la, lb, t).expect(NTT_REACH);
    let need = if b.is_none() {
        product.sqr_scratch_len()
    } else {
        product.scratch_len()
    };
    let mut guard = DynScratch::acquire();
    ntt_product(&product, a, b, out, guard.get(need))
}

// A plan's product into out, of la + lb - 1 limbs or more. The crate's contract for out is the
// entries' own: the top limb is returned from an output just that long, and written, with zeros
// after it, into a longer one.
fn ntt_product(
    product: &Product,
    a: &[u64],
    b: Option<&[u64]>,
    out: &mut [u64],
    scratch: &mut [u64],
) -> u64 {
    match b {
        Some(b) => product.mul(a, b, out, scratch),
        None => product.sqr(a, out, scratch),
    }
}

// The static NTT's guard, by the crate's serial (`ntt_off_pool`) lines: a product's twiddle
// tables are within TABLE_SLOPE (la + lb) / 2 + TABLE_EXTRA, and its serial scratch (primes run
// in turn sharing one second buffer) is within SCRATCH_TURN_SLOPE (la + lb) / 2 + SCRATCH_TURN_EXTRA.
// For a product fitting N limbs, la + lb <= N + 1, so 13 N + 380 words on x86-64 (13 N + 188 on
// AArch64) hold every product within N.
const NTT_ROWS: usize = Product::TABLE_SLOPE / 2 + Product::SCRATCH_TURN_SLOPE / 2;
const NTT_EXTRA: usize = Product::TABLE_SLOPE / 2
    + Product::TABLE_EXTRA
    + Product::SCRATCH_TURN_SLOPE / 2
    + Product::SCRATCH_TURN_EXTRA;
const _: () = assert!(Product::TABLE_SLOPE % 2 == 0 && Product::SCRATCH_TURN_SLOPE % 2 == 0);
pub(crate) type NttScratch<const N: usize> = StaticScratch<N, NTT_ROWS, NTT_EXTRA>;

// ntt_entry_dyn on stack scratch.
pub fn ntt_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    ntt_entry_static_at::<N>(long, short, out, &ntt_tuning_static())
}

/// [`ntt_entry_static`] under an explicit tuning of the NTT, for the tests and the tuner. As every
/// static entry it runs where it is called: the tuning's pool floors are not read.
#[doc(hidden)]
pub fn ntt_entry_static_at<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    t: &Tuning,
) -> u64 {
    if long.is_empty() || short.is_empty() {
        return 0;
    }
    ntt_static::<N>(long, Some(short), out, t)
}

// ntt_dyn on stack scratch, on the thread it is called on (ntt_off_pool: no tuning takes a static
// call to the pool or GPU): `Product::lens` sizes tables and serial scratch in one pass, and
// `Product::new_in` builds the tables in the guard. A frame of its own, so a dispatcher that takes
// another algorithm doesn't hold, or probe, the guard.
#[inline(never)]
fn ntt_static<const N: usize>(a: &[u64], b: Option<&[u64]>, out: &mut [u64], t: &Tuning) -> u64 {
    let t = &ntt_off_pool(t);
    let (la, lb) = (a.len(), b.unwrap_or(a).len());
    assert!(
        la + lb - 1 <= N && out.len() >= la + lb - 1,
        "inputs exceed static capacity"
    );
    let (tables, work) = Product::lens(la, lb, t).expect(NTT_REACH);
    let mut guard = NttScratch::<N>::new();
    // SAFETY: the plan builds its tables before a call reads them, and a product writes its
    // scratch before reading it, as the pooled scratch needs too.
    let [tables, scratch] = unsafe { guard.get_splits([tables, work]) };
    let product = Product::new_in(la, lb, tables, t).expect(NTT_REACH);
    let need = if b.is_none() {
        product.sqr_scratch_len()
    } else {
        product.scratch_len()
    };
    ntt_product(&product, a, b, out, &mut scratch[..need])
}

//END NTT MULTIPLICATION

pub fn fft_cost(l: usize, s: usize) -> f64 {
    let sum = (l + s) as f64;
    sum * fmath::ln(sum)
}

// Karatsuba's theoretical work, chunking (s at most half of l) and not. P is whose power it is
// read with (fmath::Pow): Own for the static models, Std for the fitted equations (MulEq).
pub fn chunking_karatsuba_cost<P: fmath::Pow>(l: usize, s: usize) -> f64 {
    const LOG_2_3: f64 = 1.584962501;
    let s_pow = P::powf(s as f64, LOG_2_3 - 1.0);
    (l as f64) * s_pow
}

pub fn karatsuba_cost<P: fmath::Pow>(l: usize, s: usize) -> f64 {
    const LOG_2_3: f64 = 1.584962501;
    let l_pow = P::powf(l as f64, LOG_2_3);
    let sum_pow = P::powf((l - s) as f64, LOG_2_3);
    l_pow - sum_pow
}

pub fn is_karatsuba(l: usize, s: usize, chunk: f64, reg: f64) -> bool {
    let fft_cost = fft_cost(l, s);
    let half = (l + 1) / 2;
    if s <= half {
        chunking_karatsuba_cost::<fmath::Own>(l, s) < chunk * fft_cost
    } else {
        karatsuba_cost::<fmath::Own>(l, s) < reg * fft_cost
    }
}

// The work of an l x s product in schoolbook limb products, for the static series nodes'
// analytical cost model. Each tier's scale comes from the crossover that selects it, where both
// sides cost the same: Karatsuba's cost is scaled to l s at the school boundary, and the
// transform's is a constant ratio times fft_cost. A two-limb short side counts four limb products
// a limb, as mul_prim2's 128-bit carries cost about four mul_prim passes.
pub fn mul_work(l: usize, s: usize) -> f64 {
    let (l, s) = if l >= s { (l, s) } else { (s, l) };
    if s <= 2 {
        return (l * s * s) as f64;
    }
    if is_school_at(l, s, k::mul::chunking_karatsuba(), k::mul::karatsuba()) {
        return l as f64 * s as f64;
    }
    const SCALE: f64 = 2.0 - 1.584962501;
    let (kara, cut, ratio) = if s <= (l + 1) / 2 {
        (
            chunking_karatsuba_cost::<fmath::Own>(l, s),
            k::mul::chunking_karatsuba() as f64,
            5.9,
        )
    } else {
        (
            karatsuba_cost::<fmath::Own>(l, s),
            k::mul::karatsuba(),
            5.7,
        )
    };
    fmath::powf(cut, SCALE) * kara.min(ratio * fft_cost(l, s))
}

#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MulDynDispatch {
    Prim,
    Prim2,
    School,
    Karatsuba,
    Toom3,
    FFT,
    NTT,
}

/// The five engines `mul_pick.net` picks among, in its logits' order.
#[cfg(feature = "std")]
#[doc(hidden)]
pub const MUL_WAYS: [MulDynDispatch; 5] = [
    MulDynDispatch::School,
    MulDynDispatch::Karatsuba,
    MulDynDispatch::Toom3,
    MulDynDispatch::FFT,
    MulDynDispatch::NTT,
];

/// The dynamic product/square pick network's inputs (`mul_pick.net`), in groups.
#[cfg(feature = "std")]
pub const MUL_NET_INPUTS: [&str; 12] = [
    "log2_l",
    "log2_s",
    "log2_sum", // size
    "ratio",
    "is_sqr", // shape
    "fft_can",
    "fft_verify", // fft
    "gpu_can",    // gpu
    "octave_l",
    "octave_sum",      // transform position
    "log2_toom3_leaf", // toom3
    "log2_threads",    // pool
];
#[cfg(feature = "std")]
pub const MUL_NET_GROUPS: [(&str, usize); 7] = [
    ("size", 3),
    ("shape", 2),
    ("fft", 2),
    ("gpu", 1),
    ("transform position", 2),
    ("toom3", 1),
    ("pool", 1),
];
#[cfg(feature = "std")]
const MUL_NET_IN: usize = MUL_NET_INPUTS.len();
#[cfg(feature = "std")]
const MUL_NET_HIDDEN: usize = crate::tuning::schema::MUL_NET.1 as usize;
#[cfg(feature = "std")]
const MUL_NET_OUT: usize = crate::tuning::schema::MUL_NET.2 as usize;
#[cfg(feature = "std")]
const _: () = assert!(MUL_NET_IN == crate::tuning::schema::MUL_NET.0 as usize);

/// Everything `mul_dyn`'s and `sqr_dyn`'s dispatcher reads, once per call (invariant 6).
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct MulPickKnobs<'a> {
    pub kara: &'static crate::tuning::table::Table2,
    pub kara_sqr: usize,
    pub toom3_leaf: usize,
    pub toom3_sqr_leaf: usize,
    pub fft_calm: usize,
    pub ntt_calm: usize,
    pub ntt_threads: usize,
    pub gpu_from: Option<usize>,
    pub net: &'a [f32],
}

#[cfg(feature = "std")]
impl MulPickKnobs<'static> {
    pub fn read() -> Self {
        let ntt = NttKnobs::read();
        MulPickKnobs {
            kara: k::mul::kara(),
            kara_sqr: k::mul::karatsuba_sqr(),
            toom3_leaf: k::mul::toom3_leaf(),
            toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
            fft_calm: fft_calm_points(),
            ntt_calm: ntt.calm(),
            ntt_threads: ntt.threads,
            gpu_from: ntt.gpu_product_from(),
            net: k::mul_pick::net(),
        }
    }
}

/// Whether `mul_dyn`/`sqr_dyn` at `(l, s)` can reach rayon's pool or GPU offload. Only then is
/// `pool_width()` queried, so small products never initialize rayon's global pool.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn mul_net_pool(l: usize, s: usize, kn: &MulPickKnobs) -> bool {
    let sum = l.saturating_add(s);
    4usize.saturating_mul(sum) >= kn.fft_calm
        || sum > kn.ntt_calm
        || kn.gpu_from.is_some_and(|from| sum >= from)
}

/// Eligible engines in `MUL_WAYS` order for an `l x s` product (`l >= s`, or `l == s` when `is_sqr`).
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn mul_ways(l: usize, s: usize, is_sqr: bool, kn: &MulPickKnobs) -> [bool; 5] {
    let toom = if is_sqr {
        is_toom_3_sqr_at(l, kn.toom3_sqr_leaf)
    } else {
        is_toom_3_at(l, s, kn.toom3_leaf)
    };
    [true, s >= 4, toom, fft_product_allowed(l, s), true]
}

/// Input feature vector for `mul_pick.net` (`MUL_NET_INPUTS`). `threads` is called only when
/// `mul_net_pool(l, s, kn)` is true.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn mul_net_inputs(
    l: usize,
    s: usize,
    is_sqr: bool,
    kn: &MulPickKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; MUL_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let sum = l.saturating_add(s);
    let fft_can = fft_product_allowed(l, s);
    let leaf = if is_sqr {
        kn.toom3_sqr_leaf
    } else {
        kn.toom3_leaf
    }
    .max(TOOM_3_MIN_LEAF);
    let (gpu_can, log_t) = if mul_net_pool(l, s, kn) {
        let thr = threads();
        let gpu = kn
            .gpu_from
            .is_some_and(|from| sum >= from && kn.ntt_threads == thr);
        (gpu, plog2(thr as u64))
    } else {
        (false, 0.0)
    };
    [
        plog2(l as u64),
        plog2(s as u64),
        plog2(sum as u64),
        s as f32 / l.max(1) as f32,
        is_sqr as u8 as f32,
        fft_can as u8 as f32,
        FFT_VERIFY_NORM,
        gpu_can as u8 as f32,
        octave(l as u64),
        octave(sum as u64),
        plog2(leaf as u64),
        log_t,
    ]
}

/// `mul_pick.net`'s pick for `(l, s)` past the pre-NN floor, at explicit knobs and thread query.
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn dyn_mul_pick_at(
    l: usize,
    s: usize,
    is_sqr: bool,
    kn: &MulPickKnobs,
    threads: impl FnOnce() -> usize,
) -> MulDynDispatch {
    let x = mul_net_inputs(l, s, is_sqr, kn, threads);
    let can = mul_ways(l, s, is_sqr, kn);
    MUL_WAYS[crate::utils::net::pick::<MUL_NET_IN, MUL_NET_HIDDEN, MUL_NET_OUT, 5>(
        kn.net, &x, can,
    )]
}

/// `mul_dyn`'s choice for `l >= s` at the live knobs: `mul.kara` decides small products, and
/// `mul_pick.net` decides past it.
#[cfg(feature = "std")]
pub fn dyn_dispatch(l: usize, s: usize) -> MulDynDispatch {
    dyn_dispatch_at(l, s, &MulPickKnobs::read())
}

/// `mul_dyn`'s choice for `l >= s` at explicit knobs (invariant 6).
#[cfg(feature = "std")]
pub fn dyn_dispatch_at(l: usize, s: usize, kn: &MulPickKnobs) -> MulDynDispatch {
    if s == 1 {
        MulDynDispatch::Prim
    } else if s == 2 {
        MulDynDispatch::Prim2
    } else if school_at(kn.kara, l, s) {
        MulDynDispatch::School
    } else {
        dyn_mul_pick_at(l, s, false, kn, pool_width)
    }
}

#[cfg(feature = "std")]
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
    let kn = MulPickKnobs::read();
    let alg = dyn_dispatch_at(long.len(), short.len(), &kn);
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
        MulDynDispatch::Toom3 => toom_3_entry_dyn_at(long, short, out_core, kn.toom3_leaf),
        MulDynDispatch::FFT => fft_entry(long, short, out_core),
        MulDynDispatch::NTT => ntt_entry_dyn(long, short, out_core),
    };
    // Debug builds check every NTT product by its residues mod the verifier's primes (linear); FFT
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

#[cfg(feature = "std")]
pub fn mul_vec(a: &[u64], b: &[u64]) -> (Vec<u64>, u64) {
    if a.is_empty() || b.is_empty() {
        return (Vec::new(), 0);
    }
    let mut out = vec![0; a.len() + b.len() - 1];
    let of = mul_dyn(a, b, &mut out);
    (out, of)
}

#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StaticDispatch {
    Prim,
    Prim2,
    School,
    Karatsuba,
    Toom3,
    FFT,
    NTT,
}

/// The five engines `mul_static_pick.net` picks among, in its logits' order (`no_std`-clean).
#[doc(hidden)]
pub const MUL_STATIC_WAYS: [StaticDispatch; 5] = [
    StaticDispatch::School,
    StaticDispatch::Karatsuba,
    StaticDispatch::Toom3,
    StaticDispatch::FFT,
    StaticDispatch::NTT,
];

/// The static (`no_std`) product/square pick network's inputs (`mul_static_pick.net`), in groups.
pub const MUL_STATIC_NET_INPUTS: [&str; 10] = [
    "log2_l",
    "log2_s",
    "log2_sum", // size
    "ratio",
    "is_sqr", // shape
    "fft_can",
    "fft_verify", // fft
    "octave_l",
    "octave_sum",      // transform position
    "log2_toom3_leaf", // toom3
];
pub const MUL_STATIC_NET_GROUPS: [(&str, usize); 5] = [
    ("size", 3),
    ("shape", 2),
    ("fft", 2),
    ("transform position", 2),
    ("toom3", 1),
];
pub(crate) const MUL_STATIC_NET_IN: usize = MUL_STATIC_NET_INPUTS.len();
pub(crate) const MUL_STATIC_NET_HIDDEN: usize = 32;
pub(crate) const MUL_STATIC_NET_OUT: usize = 8;

/// Everything `mul_static`'s and `sqr_static`'s dispatcher reads, once per call (pure `core`).
#[derive(Debug, Clone, Copy)]
pub struct MulStaticPickKnobs<'a> {
    pub kara: &'static crate::tuning::table::Table2,
    pub kara_sqr: usize,
    pub toom3_leaf: usize,
    pub toom3_sqr_leaf: usize,
    pub net: &'a [f32],
}

impl MulStaticPickKnobs<'static> {
    pub fn read() -> Self {
        MulStaticPickKnobs {
            kara: k::mul::kara(),
            kara_sqr: k::mul::karatsuba_sqr(),
            toom3_leaf: k::mul::toom3_leaf(),
            toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
            net: k::mul_static_pick::net(),
        }
    }
}

/// Eligible engines in `MUL_STATIC_WAYS` order for static `l x s` (`l >= s`, or `l == s` when `is_sqr`).
#[doc(hidden)]
#[inline]
pub fn mul_static_ways(l: usize, s: usize, is_sqr: bool, kn: &MulStaticPickKnobs) -> [bool; 5] {
    let toom = if is_sqr {
        is_toom_3_sqr_at(l, kn.toom3_sqr_leaf)
    } else {
        is_toom_3_at(l, s, kn.toom3_leaf)
    };
    [true, s >= 4, toom, fft_product_allowed(l, s), true]
}

/// Input feature vector for `mul_static_pick.net` (`MUL_STATIC_NET_INPUTS`, pure `core`).
#[doc(hidden)]
#[inline]
pub fn mul_static_net_inputs(
    l: usize,
    s: usize,
    is_sqr: bool,
    kn: &MulStaticPickKnobs,
) -> [f32; MUL_STATIC_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let sum = l.saturating_add(s);
    let fft_can = fft_product_allowed(l, s);
    let leaf = if is_sqr {
        kn.toom3_sqr_leaf
    } else {
        kn.toom3_leaf
    }
    .max(TOOM_3_MIN_LEAF);
    [
        plog2(l as u64),
        plog2(s as u64),
        plog2(sum as u64),
        s as f32 / l.max(1) as f32,
        is_sqr as u8 as f32,
        fft_can as u8 as f32,
        FFT_VERIFY_NORM,
        octave(l as u64),
        octave(sum as u64),
        plog2(leaf as u64),
    ]
}

/// `mul_static_pick.net`'s pick for `(l, s)` past the pre-NN floor (pure `core`).
#[doc(hidden)]
#[inline]
pub fn static_mul_pick_at(
    l: usize,
    s: usize,
    is_sqr: bool,
    kn: &MulStaticPickKnobs,
) -> StaticDispatch {
    let x = mul_static_net_inputs(l, s, is_sqr, kn);
    let can = mul_static_ways(l, s, is_sqr, kn);
    MUL_STATIC_WAYS[crate::utils::net::pick::<
        MUL_STATIC_NET_IN,
        MUL_STATIC_NET_HIDDEN,
        MUL_STATIC_NET_OUT,
        5,
    >(kn.net, &x, can)]
}

/// `mul_static`'s choice for `l >= s` at the live knobs (pure `core`).
#[doc(hidden)]
pub fn static_dispatch(l: usize, s: usize) -> StaticDispatch {
    static_dispatch_at(l, s, &MulStaticPickKnobs::read())
}

/// `mul_static`'s choice for `l >= s` at explicit knobs (invariant 6, pure `core`).
#[doc(hidden)]
pub fn static_dispatch_at(l: usize, s: usize, kn: &MulStaticPickKnobs) -> StaticDispatch {
    if s == 1 {
        StaticDispatch::Prim
    } else if s == 2 {
        StaticDispatch::Prim2
    } else if school_at(kn.kara, l, s) {
        StaticDispatch::School
    } else {
        static_mul_pick_at(l, s, false, kn)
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
    let kn = MulStaticPickKnobs::read();
    let overflow = match static_dispatch_at(long.len(), short.len(), &kn) {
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
        StaticDispatch::Toom3 => toom_3_entry_static_at::<N>(long, short, out_core, kn.toom3_leaf),
        StaticDispatch::FFT => fft_entry_static::<N>(long, short, out_core),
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
    let top = unsafe { K::diag(buf, &mut out[..len], 0) };
    if out.len() > len {
        out[len] = top;
        if out.len() > len + 1 {
            out[len + 1..].fill(0);
        }
        return 0;
    }
    top
}

rows_dispatch!(pub fn sqr_buf(buf: &[u64], out: &mut [u64]) -> u64 = sqr_buf_rows);

//KARATSUBA SQUARE
// karatsuba_core's balanced level on one operand, split at n / 2 (karatsuba_split(n, n)): the
// cross term fits out[split..] of an exact output from n = 4. A level's sizing asks for its
// largest sub-square, the cross square.

// x² cut at split into out (>= 2n - 1 limbs), cross of karatsuba_split's length (n >= 4).
// pub(crate): the tuner times one level.
pub(crate) fn karatsuba_sqr_core(
    buf: &[u64],
    split: usize,
    out: &mut [u64],
    cross: &mut [u64],
    scratch: &mut [u64],
) -> u64 {
    let (x0, x1) = buf.split_at(split);
    // z0 + ((x0 + x1)² - z0 - z2) B^split + z2 B^(2 split); z0 = x0² and z2 = x1² tile out.
    karatsuba_sqr_mul(sum_into(&mut out[..=x1.len()], x1, x0), cross, scratch);
    let (z0, z2) = out.split_at_mut(2 * split);
    karatsuba_sqr_mul(x0, z0, scratch);
    let of = karatsuba_sqr_mul(x1, z2, scratch);
    sub_buf(cross, z0);
    sub_buf(cross, &z2[..buf_len(z2)]);
    // z2's top limb, past z2 (nonzero only where out is exact).
    if of > 0 {
        sub_prim(&mut cross[z2.len()..], of);
    }
    of + add_buf(&mut out[split..], cross) as u64
}

fn karatsuba_sqr_mul(buf: &[u64], out: &mut [u64], scratch: &mut [u64]) -> u64 {
    let n = buf.len();
    if n <= k::mul::karatsuba_sqr() {
        return sqr_buf(buf, out);
    }
    let (split, cross_len) = karatsuba_split(n, n);
    let (cross, rest) = scratch.split_at_mut(cross_len);
    karatsuba_sqr_core(buf, split, out, cross, rest)
}

// The scratch karatsuba_sqr_mul needs for n limbs.
pub fn find_karatsuba_sqr_scratch_sz(n: usize) -> usize {
    if n <= k::mul::karatsuba_sqr() {
        return 0;
    }
    karatsuba_sqr_level_scratch(n)
}

// One level's scratch at n >= 4, whatever the cutoff: its cross buffer and its cross square's,
// the sum carried.
pub fn karatsuba_sqr_level_scratch(n: usize) -> usize {
    karatsuba_split(n, n).1 + find_karatsuba_sqr_scratch_sz(n - n / 2 + 1)
}

// One Karatsuba level at the top, at any buf.len() from 4.
#[cfg(feature = "std")]
pub fn karatsuba_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    let n = buf.len();
    let (split, cross_len) = karatsuba_split(n, n);
    let mut scratch_guard = DynScratch::acquire();
    let scratch = scratch_guard.get(karatsuba_sqr_level_scratch(n));
    let (cross, rest) = scratch.split_at_mut(cross_len);
    karatsuba_sqr_core(buf, split, out, cross, rest)
}

// karatsuba_sqr_entry_dyn on stack scratch: N and about three limbs a level; schoolbook past the
// guard (out of contract).
pub fn karatsuba_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    type Scratch<const N: usize> = StaticScratch<N, 1, 192>;
    let n = buf.len();
    let (split, cross_len) = karatsuba_split(n, n);
    let scratch_sz = karatsuba_sqr_level_scratch(n);
    if scratch_sz > Scratch::<N>::LEN {
        return sqr_buf(buf, out);
    }
    let mut scratch = Scratch::<N>::new();
    // SAFETY: karatsuba_sqr_core writes each scratch limb it reads, as the pooled scratch needs.
    let (cross, rest) = unsafe { scratch.get(scratch_sz) }.split_at_mut(cross_len);
    karatsuba_sqr_core(buf, split, out, cross, rest)
}

//TOOM-3 SQUARE
// x = a0 + a1 X + a2 X², X = B^k, k = ⌈n/3⌉ (a2 of k - 2 to k limbs), squared at 0, 1, -1, 2 and
// ∞ and put together by toom_33's interpolation with vm1 >= 0; karatsuba_sqr_mul under the cut.
// Reached by its entries only. O(n^1.465); scratch 4k + 2 a level.

#[inline(always)]
pub fn is_toom_3_sqr_at(n: usize, leaf: usize) -> bool {
    n >= leaf.max(TOOM_3_MIN_LEAF)
}

#[inline(always)]
pub fn is_toom_3_sqr(n: usize) -> bool {
    is_toom_3_sqr_at(n, k::mul::toom3_sqr_leaf())
}

// x² at k (n >= 5) into out (>= 2n - 1 limbs). Scratch: vm1 and v2. Out: v0, v1 (its top limb
// under vinf's first) and vinf; a(1) and a(2) wait in out[..k + 1] and out[2k..3k + 1] until
// squared. Never inlined, as toom_33 is not.
#[inline(never)]
fn toom_3_sqr_core(x: &[u64], k: usize, out: &mut [u64], scratch: &mut [u64], leaf: usize) -> u64 {
    let (kk, w) = (k + 1, 2 * k + 1);
    let ([a0, a1], a2) = split_buf(x, [k, k]);
    let ([wm, w2], rest) = split_buf_mut(scratch, [w, w]);
    let (v0, w1) = out.split_at_mut(2 * k);
    // a(1), |a(-1)| and a(2) = a(1) + a1 + 3 a2: k + 1 limbs, tops at most 2, 1 and 6. Each square
    // fits its 2k + 1 limbs, so returns 0.
    toom_3_eval([a0, a1, a2], wm, &mut v0[..kk], &mut w2[..kk]);
    w1[k] = v0[k] + add_into(&mut w1[..k], &v0[..k], a1) as u64;
    add_mul(&mut w1[..kk], a2, 3);
    toom_3_sqr_at(trim_top(&w2[..kk]), wm, rest, leaf);
    toom_3_sqr_at(trim_top(&w1[..kk]), w2, rest, leaf);
    let w1 = &mut w1[..w];
    toom_3_sqr_at(trim_top(&v0[..kk]), w1, rest, leaf);
    toom_3_sqr_at(a0, v0, rest, leaf);
    // In brackets, a value's coefficients of (c4..c0).
    addsub_divexact_by3(w2, wm, false); // (v2 - vm1) / 3 [5 3 1 1 0]
    rsub_rsh1(wm, w1); // (v1 - vm1) / 2 [0 1 0 1 0]
    sub_buf(w1, v0); // [1 1 1 1 0]
    sub_rsh1(w2, w1); // [2 1 0 0 0]
    sub_buf(w1, wm); // [1 0 1 0 0]
    // vinf = a2² into out[4k..] over v1's top limb, kept in top1; it is out[4k..4k + lv] and of.
    let top1 = out[4 * k];
    let lv = (2 * a2.len()).min(out.len() - 4 * k);
    let mut of = toom_3_sqr_at(a2, &mut out[4 * k..], rest, leaf);
    let (lo, hi) = out.split_at_mut(4 * k);
    let vinf = &hi[..lv];
    // c3 = t2 - 2 vinf.
    sub_twice(w2, vinf);
    sub_prim(&mut w2[lv..], of << 1);
    sub_prim(&mut w2[lv + 1..], of >> 63);
    // c2 = t1 - vinf: out[2k..4k], and top1 less what borrows past it (of is 0 where lv = 2k).
    let c2 = &mut lo[2 * k..];
    let borrow = sub_buf(c2, vinf) as u64 + sub_prim(&mut c2[lv..], of) as u64;
    sub_buf(wm, w2); // c1 = tm1 - c3
    of += add_prim(&mut out[4 * k..], top1 - borrow) as u64;
    of += add_at(out, k, wm);
    of + add_at(out, 3 * k, w2)
}

// x² into out (>= 2n - 1 limbs).
fn toom_3_sqr_at(x: &[u64], out: &mut [u64], scratch: &mut [u64], leaf: usize) -> u64 {
    if !is_toom_3_sqr_at(x.len(), leaf) {
        return karatsuba_sqr_mul(x, out, scratch);
    }
    toom_3_sqr_core(x, x.len().div_ceil(3), out, scratch, leaf)
}

// Knob-independent upper bound on `toom_3_sqr_at`'s scratch over every valid `leaf >= 5`.
pub fn find_toom_3_sqr_scratch(n: usize) -> usize {
    let kara = find_karatsuba_sqr_scratch_sz(n);
    if n < TOOM_3_MIN_LEAF {
        return kara;
    }
    let k = n.div_ceil(3);
    let r = n - 2 * k;
    let mut sub = find_toom_3_sqr_scratch(k + 1).max(find_toom_3_sqr_scratch(k));
    if r != k {
        sub = sub.max(find_toom_3_sqr_scratch(r));
    }
    kara.max(4 * k + 2 + sub)
}

#[cfg(feature = "std")]
pub fn toom_3_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    toom_3_sqr_entry_dyn_at(buf, out, k::mul::toom3_sqr_leaf())
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn toom_3_sqr_entry_dyn_at(buf: &[u64], out: &mut [u64], leaf: usize) -> u64 {
    let n = find_toom_3_sqr_scratch(buf.len());
    toom_3_sqr_at(buf, out, DynScratch::acquire().get(n), leaf)
}

// toom_3_sqr_entry_dyn on stack scratch: up to 2N limbs.
pub fn toom_3_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    toom_3_sqr_entry_static_at::<N>(buf, out, k::mul::toom3_sqr_leaf())
}

#[doc(hidden)]
pub fn toom_3_sqr_entry_static_at<const N: usize>(buf: &[u64], out: &mut [u64], leaf: usize) -> u64 {
    let n = find_toom_3_sqr_scratch(buf.len());
    if n > StaticScratch::<N, 2>::LEN {
        return karatsuba_sqr_entry_static::<N>(buf, out);
    }
    let mut scratch = StaticScratch::<N, 2>::new();
    // SAFETY: toom_3_sqr_at writes each scratch limb it reads, as the pooled scratch needs too.
    toom_3_sqr_at(buf, out, unsafe { scratch.get(n) }, leaf)
}

//FFT SQUARE

/// `buf^2` into `out` via `bigbits_fft::Product::sqr` under [`FFT_VERIFICATION`], falling back
/// transparently to [`ntt_sqr_entry_dyn`] when unproven or out of reach.
#[cfg(feature = "std")]
pub fn fft_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    let pts = 4usize.saturating_mul(buf.len());
    fft_sqr_entry_dyn_at(buf, out, &fft_tuning(pts))
}

/// Alias of [`fft_sqr_entry_dyn`].
#[cfg(feature = "std")]
pub fn fft_sqr_entry(buf: &[u64], out: &mut [u64]) -> u64 {
    fft_sqr_entry_dyn(buf, out)
}

/// [`fft_sqr_entry_dyn`] under an explicit [`bigbits_fft::Tuning`], for tests and the `fft` tuner.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_sqr_entry_dyn_at(buf: &[u64], out: &mut [u64], t: &FftTuning) -> u64 {
    fft_dyn(buf, None, out, t)
}

/// `buf^2` into `out` on stack scratch (`no_std`-clean) via `bigbits_fft::Product::new_in`,
/// falling back transparently to [`ntt_sqr_entry_static`] when unproven or out of reach.
pub fn fft_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    fft_sqr_entry_static_at::<N>(buf, out, &fft_tuning_static())
}

/// [`fft_sqr_entry_static`] under an explicit `bigbits_fft::Tuning` (clamped off-pool), for tests.
#[doc(hidden)]
pub fn fft_sqr_entry_static_at<const N: usize>(
    buf: &[u64],
    out: &mut [u64],
    t: &FftTuning,
) -> u64 {
    fft_static::<N>(buf, None, out, t)
}

// WRAPPED SQUARE (mod B^m - 1)

/// The smallest `m >= min` whose cyclic square mod `B^m - 1` runs directly on a cyclic transform:
/// `bigbits_fft::limb::SpectrumPlan::cyclic_len` up to [`FFT_BNM1_16BIT_CUTOFF`] (`14_336`),
/// and `bigbits_ntt::Convolution::cyclic_len32` / `cyclic_len64` past it.
pub fn bnm1_size(min: usize) -> usize {
    let min = min.max(1);
    if min <= FFT_BNM1_16BIT_CUTOFF {
        if let Ok(m) = fft_limb::SpectrumPlan::cyclic_len(min) {
            if m <= FFT_BNM1_16BIT_CUTOFF {
                return m;
            }
        }
    }
    Convolution::cyclic_len32(min)
        .or_else(|_| Convolution::cyclic_len64(min))
        .expect(NTT_REACH)
}

/// Whether `m` is a valid cyclic square size for `bigbits_fft::limb::SpectrumPlan::cyclic`.
pub(crate) fn bnm1_fft_can(m: usize) -> bool {
    m > 0
        && m <= FFT_BNM1_16BIT_CUTOFF
        && fft_limb::SpectrumPlan::cyclic_table_len(m, fft_limb::SpectrumPlan::term_weight(m, m))
            .is_ok()
}

/// `sqr_mod_bnm1_dyn`'s three ways, in `bnm1_pick.net`'s logits' order.
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Bnm1Pick {
    SqrFold,
    CyclicFft,
    CyclicNtt,
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub const BNM1_WAYS: [Bnm1Pick; 3] = [
    Bnm1Pick::SqrFold,
    Bnm1Pick::CyclicFft,
    Bnm1Pick::CyclicNtt,
];

/// Dynamic cyclic-square pick network's inputs (`bnm1_pick.net`), in groups.
#[cfg(feature = "std")]
pub const BNM1_NET_INPUTS: [&str; 8] = [
    "log2_a",
    "log2_m",
    "fill",
    "octave_m", // size
    "fft_can",
    "ntt_can",      // cyclic
    "gpu_can",      // gpu
    "log2_threads", // pool
];
#[cfg(feature = "std")]
pub const BNM1_NET_GROUPS: [(&str, usize); 4] = [
    ("size", 4),
    ("cyclic", 2),
    ("gpu", 1),
    ("pool", 1),
];
#[cfg(feature = "std")]
const BNM1_NET_IN: usize = BNM1_NET_INPUTS.len();
#[cfg(feature = "std")]
const BNM1_NET_HIDDEN: usize = crate::tuning::schema::BNM1_NET.1 as usize;
#[cfg(feature = "std")]
const BNM1_NET_OUT: usize = crate::tuning::schema::BNM1_NET.2 as usize;
#[cfg(feature = "std")]
const _: () = assert!(BNM1_NET_IN == crate::tuning::schema::BNM1_NET.0 as usize);

/// Everything `sqr_mod_bnm1_dyn`'s dispatcher reads, once per call (invariant 6).
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct Bnm1PickKnobs<'a> {
    pub floor: usize,
    pub fft_calm: usize,
    pub ntt_calm: usize,
    pub ntt_threads: usize,
    pub gpu_spec_from: Option<usize>,
    pub net: &'a [f32],
}

#[cfg(feature = "std")]
impl Bnm1PickKnobs<'static> {
    pub fn read() -> Self {
        let ntt = NttKnobs::read();
        Bnm1PickKnobs {
            floor: k::mul::bnm1_floor(),
            fft_calm: fft_calm_points(),
            ntt_calm: ntt.calm(),
            ntt_threads: ntt.threads,
            gpu_spec_from: ntt.gpu_spec_from(),
            net: k::bnm1_pick::net(),
        }
    }
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bnm1_net_pool(a_len: usize, m: usize, ntt_can: bool, kn: &Bnm1PickKnobs) -> bool {
    4usize.saturating_mul(m) >= kn.fft_calm
        || 2usize.saturating_mul(a_len) > kn.ntt_calm
        || (ntt_can && kn.gpu_spec_from.is_some_and(|from| m >= from))
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bnm1_ways(m: usize) -> [bool; 3] {
    [true, bnm1_fft_can(m), bnm1_ntt_can(m)]
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bnm1_net_inputs(
    a_len: usize,
    m: usize,
    kn: &Bnm1PickKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; BNM1_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let fft_can = bnm1_fft_can(m);
    let ntt_can = bnm1_ntt_can(m);
    let (gpu_can, log_t) = if bnm1_net_pool(a_len, m, ntt_can, kn) {
        let thr = threads();
        let gpu = ntt_can
            && kn
                .gpu_spec_from
                .is_some_and(|from| m >= from && kn.ntt_threads == thr);
        (gpu, plog2(thr as u64))
    } else {
        (false, 0.0)
    };
    [
        plog2(a_len.max(1) as u64),
        plog2(m.max(1) as u64),
        a_len as f32 / m.max(1) as f32,
        octave(m.max(1) as u64),
        fft_can as u8 as f32,
        ntt_can as u8 as f32,
        gpu_can as u8 as f32,
        log_t,
    ]
}

/// `sqr_mod_bnm1_dyn`'s choice for `(a_len, m)` at explicit knobs (invariant 6).
#[cfg(feature = "std")]
pub fn bnm1_pick_at(
    a_len: usize,
    m: usize,
    kn: &Bnm1PickKnobs,
    threads: impl FnOnce() -> usize,
) -> Bnm1Pick {
    if a_len < kn.floor {
        return Bnm1Pick::SqrFold;
    }
    let can = bnm1_ways(m);
    if !can[1] && !can[2] {
        return Bnm1Pick::SqrFold;
    }
    let x = bnm1_net_inputs(a_len, m, kn, threads);
    BNM1_WAYS[crate::utils::net::pick::<BNM1_NET_IN, BNM1_NET_HIDDEN, BNM1_NET_OUT, 3>(
        kn.net, &x, can,
    )]
}

/// `sqr_mod_bnm1_dyn`'s choice for `(a_len, m)` at the live knobs.
#[cfg(feature = "std")]
pub fn bnm1_pick(a_len: usize, m: usize) -> Bnm1Pick {
    bnm1_pick_at(a_len, m, &Bnm1PickKnobs::read(), pool_width)
}

#[inline]
fn fft_cyclic_wrap(out: &mut [u64], carry: i64) {
    if carry >= 0 {
        if add_prim(out, carry as u64) {
            inc_buf(out);
        }
    } else if sub_prim(out, carry.unsigned_abs()) {
        dec_buf(out);
    }
    canon_mod_bnm1(out);
}

/// `a^2 mod (B^m - 1)` (canonical, `m = out.len()`, `a.len() <= m`) using
/// `bigbits_fft::limb::SpectrumPlan::cyclic`. Reroutes to [`ntt_sqr_mod_bnm1_dyn`] if unproven or
/// outside FFT cyclic reach.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_sqr_mod_bnm1_dyn(a: &[u64], out: &mut [u64]) {
    let t = fft_tuning(2usize.saturating_mul(out.len()));
    fft_sqr_mod_bnm1_dyn_at(a, out, &t);
}

/// Alias of [`fft_sqr_mod_bnm1_dyn`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_sqr_mod_bnm1(a: &[u64], out: &mut [u64]) {
    fft_sqr_mod_bnm1_dyn(a, out);
}

/// [`fft_sqr_mod_bnm1_dyn`] under an explicit [`bigbits_fft::Tuning`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_sqr_mod_bnm1_dyn_at(a: &[u64], out: &mut [u64], t: &FftTuning) {
    let a = &a[..buf_len(a)];
    let m = out.len();
    assert!(a.len() <= m, "a must fit the modulus's m limbs");
    if a.is_empty() {
        out.fill(0);
        return;
    }
    let terms = fft_limb::SpectrumPlan::term_weight(a.len(), a.len());
    let res = fft_limb::SpectrumPlan::cyclic(m, terms, t).and_then(|plan| {
        let mut guard = DynScratch::acquire();
        let mut x = plan.forward(a, guard.get(plan.spectrum_len()));
        x.square();
        plan.invert_carried(x, 0, out)
    });
    match res {
        Ok(carry) => fft_cyclic_wrap(out, carry),
        Err(_) => {
            note_reroute();
            ntt_sqr_mod_bnm1_dyn(a, out);
        }
    }
}

// Static cyclic FFT guard: tables + 1 spectrum for modulus m <= N (`12 N + 68` words).
const FFT_CYCLIC_ROWS: usize =
    fft_limb::SpectrumPlan::TABLE_SLOPE / 2 + fft_limb::SpectrumPlan::SPECTRUM_SLOPE / 2;
const FFT_CYCLIC_EXTRA: usize =
    fft_limb::SpectrumPlan::TABLE_EXTRA + fft_limb::SpectrumPlan::SPECTRUM_EXTRA;
pub(crate) type FftCyclicScratch<const N: usize> =
    StaticScratch<N, FFT_CYCLIC_ROWS, FFT_CYCLIC_EXTRA>;

/// `a^2 mod (B^m - 1)` (canonical, `m = out.len() <= N`, `a.len() <= m`) on stack scratch
/// (`no_std`-clean) via `bigbits_fft::limb::SpectrumPlan::cyclic_in`. Falls back to `sqr_static`
/// + `fold_mod_bnm1` when unproven or out of cyclic FFT reach (requires `2 * a.len() <= N` on
/// fallback).
pub fn fft_sqr_mod_bnm1_static<const N: usize>(a: &[u64], out: &mut [u64]) {
    fft_sqr_mod_bnm1_static_at::<N>(a, out, &fft_tuning_static());
}

#[doc(hidden)]
pub fn fft_sqr_mod_bnm1_static_at<const N: usize>(a: &[u64], out: &mut [u64], t: &FftTuning) {
    let a = &a[..buf_len(a)];
    let m = out.len();
    assert!(m <= N && a.len() <= m, "cyclic square exceeds static capacity");
    if a.is_empty() {
        out.fill(0);
        return;
    }
    let t = &fft_off_pool(t);
    let terms = fft_limb::SpectrumPlan::term_weight(a.len(), a.len());
    let res = fft_limb::SpectrumPlan::cyclic_table_len(m, terms).and_then(|table_len| {
        let spec_max = fft_limb::SpectrumPlan::SPECTRUM_SLOPE / 2 * m
            + fft_limb::SpectrumPlan::SPECTRUM_EXTRA;
        let mut guard = FftCyclicScratch::<N>::new();
        // SAFETY: `cyclic_in` initializes tables; `forward` writes spectrum.
        let [tables, spec] = unsafe { guard.get_splits([table_len, spec_max]) };
        let plan = fft_limb::SpectrumPlan::cyclic_in(m, terms, tables, t)?;
        let mut x = plan.forward(a, &mut spec[..plan.spectrum_len()]);
        x.square();
        plan.invert_carried(x, 0, out)
    });
    match res {
        Ok(carry) => fft_cyclic_wrap(out, carry),
        Err(_) => {
            note_reroute();
            let mut scratch = StaticScratch::<N, 2>::new();
            // SAFETY: `sqr_static` writes `2 * a.len()` limbs (or 2a-1 + top).
            let full = unsafe { scratch.get(2 * a.len()) };
            if 2 * a.len() <= N {
                sqr_static::<N>(a, full);
            } else {
                // Square via schoolbook if 2 * a.len() exceeds N (cyclic fallback).
                let top = sqr_buf(a, &mut full[..2 * a.len() - 1]);
                full[2 * a.len() - 1] = top;
            }
            fold_mod_bnm1(full, out);
        }
    }
}

/// Computes `a² mod (B^m − 1)`, `m = out.len()`, `B = 2^64`, as the canonical residue in
/// `[0, B^m − 1)`. Requires `a`'s trimmed length to be at most `m`. Dispatches via
/// `bnm1_pick.net` (past `mul.bnm1_floor`) among `sqr_dyn` + fold, cyclic FFT, and cyclic NTT.
#[cfg(feature = "std")]
pub fn sqr_mod_bnm1_dyn(a: &[u64], out: &mut [u64]) {
    let a = &a[..buf_len(a)];
    let m = out.len();
    assert!(a.len() <= m, "a must fit the modulus's m limbs");
    if a.is_empty() {
        out.fill(0);
        return;
    }
    match bnm1_pick(a.len(), m) {
        Bnm1Pick::CyclicFft => fft_sqr_mod_bnm1_dyn(a, out),
        Bnm1Pick::CyclicNtt => ntt_sqr_mod_bnm1_dyn(a, out),
        Bnm1Pick::SqrFold => {
            let mut guard = DynScratch::acquire();
            let square = guard.get(2 * a.len());
            sqr_dyn(a, square);
            fold_mod_bnm1(square, out);
        }
    }
}

//NTT SQUARE

#[cfg(feature = "std")]
pub fn ntt_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    ntt_sqr_entry_dyn_at(buf, out, &ntt_tuning(2 * buf.len()))
}

/// [`ntt_sqr_entry_dyn`] under an explicit tuning of the NTT, for the tests and the tuner.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_sqr_entry_dyn_at(buf: &[u64], out: &mut [u64], t: &Tuning) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    ntt_dyn(buf, None, out, t)
}

// ntt_sqr_entry_dyn on stack scratch.
pub fn ntt_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    ntt_sqr_entry_static_at::<N>(buf, out, &ntt_tuning_static())
}

/// [`ntt_sqr_entry_static`] under an explicit tuning of the NTT, off the pool as
/// [`ntt_entry_static_at`], for the tests and the tuner.
#[doc(hidden)]
pub fn ntt_sqr_entry_static_at<const N: usize>(buf: &[u64], out: &mut [u64], t: &Tuning) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    ntt_static::<N>(buf, None, out, t)
}

// Cyclic fold of an unsigned 192-bit convolution mod (B^m - 1), canonical: coefficient k is
// lo[k] + mid[k] B + hi[k] B^2 at position B^k with B^m = 1.
fn ntt_cyclic_fold(lo: &[u64], mid: &[u64], hi: &[u64], out: &mut [u64]) {
    let m = out.len();
    debug_assert!(m > 0 && lo.len() == m && mid.len() == m && hi.len() == m);
    if m == 1 {
        let sum = lo[0] as u128 + mid[0] as u128 + hi[0] as u128;
        let folded = (sum & u64::MAX as u128) + (sum >> 64);
        let folded = (folded & u64::MAX as u128) + (folded >> 64);
        out[0] = folded as u64;
        canon_mod_bnm1(out);
        return;
    }
    out.copy_from_slice(lo);
    let mut wrap = add_buf(&mut out[1..], &mid[..m - 1]) as u64;
    wrap += add_prim(out, mid[m - 1]) as u64;
    if m >= 3 {
        wrap += add_buf(&mut out[2..], &hi[..m - 2]) as u64;
    }
    wrap += add_prim(out, hi[m - 2]) as u64;
    wrap += add_prim(&mut out[1..], hi[m - 1]) as u64;
    if wrap != 0 && add_prim(out, wrap) {
        inc_buf(out);
    }
    canon_mod_bnm1(out);
}

/// Whether `m` is a valid cyclic convolution size for `bigbits_ntt::Convolution` (30-bit or
/// 60-bit tier).
pub(crate) fn bnm1_ntt_can(m: usize) -> bool {
    m > 0
        && (Convolution::cyclic_len32(m).ok() == Some(m)
            || Convolution::cyclic_len64(m).ok() == Some(m))
}

#[cfg(feature = "gpu")]
fn ntt_sqr_mod_bnm1_gpu(a: &[u64], out: &mut [u64], t: &Tuning) -> bool {
    let m = out.len();
    let shape = NttShape::Cyclic { n: m };
    let want64 = t.device_wide().is_some_and(|w| m >= w);
    let conv = if want64 {
        Convolution::gpu64(shape, t).or_else(|_| Convolution::gpu32(shape, t))
    } else {
        Convolution::gpu32(shape, t).or_else(|_| Convolution::gpu64(shape, t))
    };
    let Ok(conv) = conv else {
        return false;
    };
    let mut guard = DynScratch::acquire();
    let [lo, mid, hi, scratch] = guard.get_splits([m, m, m, conv.sqr_scratch_len()]);
    if conv.sqr(a, lo, mid, hi, scratch).is_err() {
        return false;
    }
    ntt_cyclic_fold(lo, mid, hi, out);
    true
}

/// `a^2 mod (B^m - 1)` (canonical, `m = out.len()`, `a.len() <= m`) using `bigbits_ntt::Convolution`
/// on `Shape::Cyclic { n: m }` (30-bit or 60-bit CPU, or GPU when `gpu` is enabled and `m`
/// reaches `ntt.device_spec_from`). Falls back to a full NTT square + fold if `m` is not a valid
/// NTT cyclic size.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_sqr_mod_bnm1_dyn(a: &[u64], out: &mut [u64]) {
    let t = ntt_tuning(out.len());
    ntt_sqr_mod_bnm1_dyn_impl(a, out, &t, false);
}

/// [`ntt_sqr_mod_bnm1_dyn`] under an explicit tuning of the NTT, for tests and the tuner.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_sqr_mod_bnm1_dyn_at(a: &[u64], out: &mut [u64], t: &Tuning) {
    ntt_sqr_mod_bnm1_dyn_impl(a, out, t, true);
}

#[cfg(feature = "std")]
fn ntt_sqr_mod_bnm1_dyn_impl(a: &[u64], out: &mut [u64], t: &Tuning, explicit: bool) {
    let a = &a[..buf_len(a)];
    let m = out.len();
    assert!(a.len() <= m, "a must fit the modulus's m limbs");
    if a.is_empty() {
        out.fill(0);
        return;
    }
    #[cfg(feature = "gpu")]
    if ntt_want_gpu_spec(m, t, explicit) && ntt_sqr_mod_bnm1_gpu(a, out, t) {
        return;
    }
    #[cfg(not(feature = "gpu"))]
    let _ = explicit;
    let shape = NttShape::Cyclic { n: m };
    let want64 = t.wide().is_some_and(|w| m >= w);
    let conv = if want64 {
        Convolution::cpu64(shape, t).or_else(|_| Convolution::cpu32(shape, t))
    } else {
        Convolution::cpu32(shape, t).or_else(|_| Convolution::cpu64(shape, t))
    };
    if let Ok(conv) = conv {
        let mut guard = DynScratch::acquire();
        let [lo, mid, hi, scratch] = guard.get_splits([m, m, m, conv.sqr_scratch_len()]);
        conv.sqr(a, lo, mid, hi, scratch)
            .expect("a CPU convolution has no device to fault");
        ntt_cyclic_fold(lo, mid, hi, out);
        return;
    }
    let mut guard = DynScratch::acquire();
    let full = guard.get(2 * a.len());
    let top = ntt_sqr_entry_dyn_at(a, &mut full[..2 * a.len() - 1], t);
    full[2 * a.len() - 1] = top;
    fold_mod_bnm1(full, out);
}

//END NTT SQUARE

/// `sqr_dyn`'s choice at explicit knobs (invariant 6): `sqr_buf` up to `mul.karatsuba_sqr`,
/// `mul_pick.net` past it.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_sqr_dispatch_at(n: usize, kn: &MulPickKnobs) -> MulDynDispatch {
    if n <= kn.kara_sqr {
        MulDynDispatch::School
    } else {
        dyn_mul_pick_at(n, n, true, kn, pool_width)
    }
}

/// `sqr_dyn`'s choice at the live knobs.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_sqr_dispatch(n: usize) -> MulDynDispatch {
    dyn_sqr_dispatch_at(n, &MulPickKnobs::read())
}

#[cfg(feature = "std")]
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
    let kn = MulPickKnobs::read();
    let alg = dyn_sqr_dispatch_at(buf.len(), &kn);
    let overflow = match alg {
        MulDynDispatch::Prim | MulDynDispatch::Prim2 | MulDynDispatch::School => {
            sqr_buf(buf, out_core)
        }
        MulDynDispatch::Karatsuba => karatsuba_sqr_entry_dyn(buf, out_core),
        MulDynDispatch::Toom3 => toom_3_sqr_entry_dyn_at(buf, out_core, kn.toom3_sqr_leaf),
        MulDynDispatch::FFT => fft_sqr_entry(buf, out_core),
        MulDynDispatch::NTT => ntt_sqr_entry_dyn(buf, out_core),
    };
    // Debug builds check every NTT square by its residues mod the verifier's primes (linear); FFT squares
    // check themselves in fft_sqr_entry and redo a mismatch.
    #[cfg(debug_assertions)]
    if matches!(alg, MulDynDispatch::NTT) {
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

#[cfg(feature = "std")]
pub fn sqr_vec(buf: &[u64]) -> (Vec<u64>, u64) {
    if buf.is_empty() {
        return (Vec::new(), 0);
    }
    let mut out = vec![0; 2 * buf.len() - 1];
    let of = sqr_dyn(buf, &mut out);
    (out, of)
}

/// `sqr_static`'s choice at explicit knobs (invariant 6, pure `core`).
#[doc(hidden)]
pub fn static_sqr_dispatch_at(n: usize, kn: &MulStaticPickKnobs) -> StaticDispatch {
    if n <= kn.kara_sqr {
        StaticDispatch::School
    } else {
        static_mul_pick_at(n, n, true, kn)
    }
}

/// `sqr_static`'s choice at the live knobs (pure `core`).
#[doc(hidden)]
pub fn static_sqr_dispatch(n: usize) -> StaticDispatch {
    static_sqr_dispatch_at(n, &MulStaticPickKnobs::read())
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
    let kn = MulStaticPickKnobs::read();
    let overflow = match static_sqr_dispatch_at(buf.len(), &kn) {
        StaticDispatch::Prim | StaticDispatch::Prim2 | StaticDispatch::School => {
            sqr_buf(buf, out_core)
        }
        StaticDispatch::Karatsuba => karatsuba_sqr_entry_static::<N>(buf, out_core),
        StaticDispatch::Toom3 => toom_3_sqr_entry_static_at::<N>(buf, out_core, kn.toom3_sqr_leaf),
        StaticDispatch::FFT => fft_sqr_entry_static::<N>(buf, out_core),
        StaticDispatch::NTT => ntt_sqr_entry_static::<N>(buf, out_core),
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

#[cfg(feature = "std")]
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
#[cfg(feature = "std")]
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
    let top = unsafe { K::diag(&buf[i0..], &mut out[q0..], bit) };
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

#[cfg(feature = "std")]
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
#[cfg(feature = "std")]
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

#[inline]
fn fft_mid_tail(long: &[u64], short: &[u64], tmp: &[u64]) -> (u64, u64) {
    let s = short.len();
    let (next_col_lo, next_col_hi, _) = mul_column_parts(long, short, 2 * s - 1);
    let (next_next_col_lo, _, _) = mul_column_parts(long, short, 2 * s);
    let (lo, carry_into_next) = tmp[s].overflowing_sub(next_col_lo);
    let hi = tmp[s + 1]
        .wrapping_sub(next_next_col_lo)
        .wrapping_sub(next_col_hi)
        .wrapping_sub(carry_into_next as u64);
    (lo, hi)
}

/// The middle product `long[2n-1] * short[n] -> out[n]` using `bigbits_fft::limb::SpectrumPlan`,
/// rerouting to [`ntt_mid_mul_dyn`] if unproven or past [`FFT_MID_16BIT_CUTOFF`].
#[cfg(feature = "std")]
pub fn fft_mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    let t = fft_tuning(4usize.saturating_mul(short.len()));
    fft_mid_mul_dyn_at(long, short, out, &t)
}

/// Alias of [`fft_mid_mul_dyn`].
#[cfg(feature = "std")]
pub fn fft_mid_mul(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    fft_mid_mul_dyn(long, short, out)
}

/// [`fft_mid_mul_dyn`] under an explicit [`bigbits_fft::Tuning`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_mid_mul_dyn_at(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    t: &FftTuning,
) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    let s = short.len();
    let terms = fft_limb::SpectrumPlan::term_weight(2 * s - 1, s);
    let Ok(plan) = fft_limb::SpectrumPlan::new(2 * s, terms, t) else {
        note_reroute();
        return ntt_mid_mul_dyn(long, short, out);
    };
    let words = plan.spectrum_len();
    let mut guard = DynScratch::acquire();
    let [s0, s1, tmp] = guard.get_splits([words, words, s + 2]);
    let mut x = plan.forward(long, s0);
    let y = plan.forward(short, s1);
    x.mul_assign(&y);
    if plan.invert_carried(x, s - 1, tmp).is_err() {
        note_reroute();
        return ntt_mid_mul_dyn(long, short, out);
    }
    out.copy_from_slice(&tmp[..s]);
    fft_mid_tail(long, short, tmp)
}

// The static FFT middle product's guard: tables + 2 spectra + (s + 2) limbs for s <= N / 2 + 3
// (len = 2 * s <= N + 6, matching NttMidScratch<N>).
const FFT_MID_ROWS: usize =
    fft_limb::SpectrumPlan::TABLE_SLOPE / 2 + fft_limb::SpectrumPlan::SPECTRUM_SLOPE + 1;
const FFT_MID_EXTRA: usize = 6
    * (fft_limb::SpectrumPlan::TABLE_SLOPE / 2 + fft_limb::SpectrumPlan::SPECTRUM_SLOPE)
    + fft_limb::SpectrumPlan::TABLE_EXTRA
    + 2 * fft_limb::SpectrumPlan::SPECTRUM_EXTRA
    + 16;
pub(crate) type FftMidScratch<const N: usize> = StaticScratch<N, FFT_MID_ROWS, FFT_MID_EXTRA>;

// The words of tables and of one spectrum (upper bound) the static FFT middle product takes for
// short operand length `s`, where `FftMidScratch<N>` holds them with `s + 2` output limbs.
pub(crate) fn static_mid_fft_lens<const N: usize>(s: usize) -> Option<(usize, usize)> {
    if s == 0 || s > FFT_MID_16BIT_CUTOFF {
        return None;
    }
    let len = 2 * s;
    let terms = fft_limb::SpectrumPlan::term_weight(len - 1, s);
    let tables = fft_limb::SpectrumPlan::table_len(len, terms).ok()?;
    let words = fft_limb::SpectrumPlan::SPECTRUM_SLOPE / 2 * len
        + fft_limb::SpectrumPlan::SPECTRUM_EXTRA;
    let held = tables + 2 * words + (s + 2) <= FftMidScratch::<N>::LEN;
    held.then_some((tables, words))
}

/// Static (`no_std`-clean) middle product using `bigbits_fft::limb::SpectrumPlan::new_in`. Falls
/// back to [`ntt_mid_mul_static`] if unproven or not held by `FftMidScratch<N>`.
pub fn fft_mid_mul_static<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
) -> (u64, u64) {
    fft_mid_mul_static_at::<N>(long, short, out, &fft_tuning_static())
}

/// [`fft_mid_mul_static`] under an explicit `bigbits_fft::Tuning` (clamped off-pool).
#[doc(hidden)]
pub fn fft_mid_mul_static_at<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    t: &FftTuning,
) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    debug_assert!(short.len() <= N && out.len() <= N);
    match static_mid_fft_lens::<N>(short.len()) {
        Some(lens) => fft_mid_static::<N>(long, short, out, lens, t),
        None => ntt_mid_mul_static::<N>(long, short, out),
    }
}

#[inline(never)]
fn fft_mid_static<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    (tables, words): (usize, usize),
    t: &FftTuning,
) -> (u64, u64) {
    let s = short.len();
    let len = 2 * s;
    let terms = fft_limb::SpectrumPlan::term_weight(len - 1, s);
    let ok = {
        let mut guard = FftMidScratch::<N>::new();
        // SAFETY: `new_in` writes `tables`; `forward` writes spectra; `invert_carried` writes `tmp`.
        let [tables, s0, s1, tmp] = unsafe { guard.get_splits([tables, words, words, s + 2]) };
        let plan = fft_limb::SpectrumPlan::new_in(len, terms, tables, &fft_off_pool(t))
            .expect("static_mid_fft_lens found this plan");
        let w = plan.spectrum_len();
        let mut x = plan.forward(long, &mut s0[..w]);
        let y = plan.forward(short, &mut s1[..w]);
        x.mul_assign(&y);
        if plan.invert_carried(x, s - 1, tmp).is_ok() {
            out.copy_from_slice(&tmp[..s]);
            Some(fft_mid_tail(long, short, tmp))
        } else {
            None
        }
    };
    match ok {
        Some(of) => of,
        None => {
            note_reroute();
            ntt_mid_mul_static::<N>(long, short, out)
        }
    }
}

// A middle product's plan: 2 s + 1 coefficients, each a sum of at most s limb products. The
// product's columns run to 3 s - 3 and wrap past the plan's length, so at 2 s or less they would
// land on the two coefficients the band reads below it (s - 3 and s - 2). The crate asserts the
// same of the band it is asked for (`SpectrumPlan::invert_band`).
pub(crate) fn mid_ntt_len(s: usize) -> usize {
    2 * s + 1
}

// The band of a middle product on `plan` (mid_ntt_len coefficients, for s >= 3): long and short
// forward into `spectra` (two spectra's words), their product there, and coefficients s - 3 to
// 2 s - 2 back into `band`'s three runs of s + 2 limbs.
fn ntt_mid_band(
    plan: &SpectrumPlan,
    long: &[u64],
    short: &[u64],
    spectra: &mut [u64],
    [lo, mid, hi]: [&mut [u64]; 3],
) {
    let (of_long, of_short) = spectra.split_at_mut(plan.spectrum_len());
    let mut product = plan.forward(long, of_long);
    product.mul_assign(&plan.forward(short, of_short));
    plan.invert_band(product, short.len() - 3, lo, mid, hi)
        .expect("a plan on the CPU has no device to fault");
}

// The band's limbs to out. `lo`, `mid` and `hi` hold coefficients s - 3 to 2 s - 2 (s + 2 of
// them) and out[0] is coefficient s - 1, so a coefficient's mid limb lands a limb above its lo
// and its hi two above: the two coefficients under the band reach it by those. Returns the two
// limbs past out's top.
fn ntt_mid_accumulate(lo: &[u64], mid: &[u64], hi: &[u64], out: &mut [u64]) -> (u64, u64) {
    let s = out.len();
    out.copy_from_slice(&lo[2..s + 2]);
    let of1 = add_buf(out, &mid[1..s + 1]) as u64;
    let of2 = add_buf(out, &hi[..s]) as u64;

    let top = mid[s + 1] as u128 + hi[s] as u128 + of1 as u128 + of2 as u128;
    (top as u64, hi[s + 1].wrapping_add((top >> 64) as u64))
}

// A middle product from its band: the band's sum, and the columns below it.
fn ntt_mid_finish(
    long: &[u64],
    short: &[u64],
    [lo, mid, hi]: [&[u64]; 3],
    out: &mut [u64],
) -> (u64, u64) {
    let mut of = ntt_mid_accumulate(lo, mid, hi, out);
    let (c0, c1) = middle_correction(long, short);
    add_mid_overflow(&mut of, add_prim(out, c0));
    add_mid_overflow(&mut of, add_prim(&mut out[1..], c1));
    of
}

#[cfg(feature = "gpu")]
fn ntt_mid_gpu(long: &[u64], short: &[u64], out: &mut [u64], t: &Tuning) -> Option<(u64, u64)> {
    let s = short.len();
    let plan = ntt_gpu_spectrum_plan(mid_ntt_len(s), Bound::Terms(s as u64), t)?;
    let mut sl = plan.device_storage().ok()?;
    let mut ss = plan.device_storage().ok()?;
    let mut product = plan.forward(long, &mut sl);
    let b = plan.forward(short, &mut ss);
    product.mul_assign(&b);
    let mut guard = DynScratch::acquire();
    let [lo, mid, hi] = guard.get_splits([s + 2, s + 2, s + 2]);
    plan.invert_band(product, s - 3, lo, mid, hi).ok()?;
    Some(ntt_mid_finish(long, short, [lo, mid, hi], out))
}

#[cfg(feature = "std")]
pub fn ntt_mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    let t = ntt_tuning(mid_ntt_len(short.len()));
    ntt_mid_mul_dyn_impl(long, short, out, &t, false)
}

/// [`ntt_mid_mul_dyn`] under an explicit tuning of the NTT, for the tests and the tuner. A short
/// operand under 3 limbs, too short for the two coefficients read below the band, is schoolbook.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_mid_mul_dyn_at(long: &[u64], short: &[u64], out: &mut [u64], t: &Tuning) -> (u64, u64) {
    ntt_mid_mul_dyn_impl(long, short, out, t, true)
}

#[cfg(feature = "std")]
fn ntt_mid_mul_dyn_impl(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    t: &Tuning,
    explicit: bool,
) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    let s = short.len();
    if s < 3 {
        return mid_mul_buf(long, short, out);
    }
    let len = mid_ntt_len(s);
    #[cfg(feature = "gpu")]
    if ntt_want_gpu_spec(len, t, explicit) {
        if let Some(of) = ntt_mid_gpu(long, short, out, t) {
            return of;
        }
    }
    #[cfg(not(feature = "gpu"))]
    let _ = explicit;
    let Ok(plan) = SpectrumPlan::cpu(len, Bound::Terms(s as u64), t) else {
        return mid_mul_buf(long, short, out);
    };
    let words = plan.spectrum_len();
    let mut guard = DynScratch::acquire();
    let [spectra, lo, mid, hi] = guard.get_splits([2 * words, s + 2, s + 2, s + 2]);
    plan.scope(3, |scoped| {
        ntt_mid_band(scoped, long, short, spectra, [&mut *lo, &mut *mid, &mut *hi]);
    });
    ntt_mid_finish(long, short, [lo, mid, hi], out)
}

// The static middle product's guard: a plan's twiddle tables, two spectra and the band's three
// runs of s + 2 limbs, by the crate's lines at a plan of N + 8 coefficients. That is a short
// operand of N / 2 + 3 limbs: a long one of N limbs and the few past N that Newton's divisor
// windows reach. A plan is under its lines at most lengths, so the guard holds longer ones too,
// and static_mid_ntt_lens asks the plan itself.
const NTT_MID_ROWS: usize = SpectrumPlan::TABLE_SLOPE32 / 2 + SpectrumPlan::SPECTRUM_SLOPE32 + 2;
const NTT_MID_EXTRA: usize = 8 * (SpectrumPlan::TABLE_SLOPE32 / 2 + SpectrumPlan::SPECTRUM_SLOPE32)
    + SpectrumPlan::TABLE_EXTRA32
    + 2 * SpectrumPlan::SPECTRUM_EXTRA32
    + 24;
pub(crate) type NttMidScratch<const N: usize> = StaticScratch<N, NTT_MID_ROWS, NTT_MID_EXTRA>;

// The words of tables and of one spectrum the static middle product takes for a short operand of
// s limbs, where its guard holds them with the band. None where it doesn't, for an operand too
// short for the two coefficients read below the band, and past the 30-bit primes' reach: those
// are schoolbook.
pub(crate) fn static_mid_ntt_lens<const N: usize>(s: usize) -> Option<(usize, usize)> {
    if s < 3 {
        return None;
    }
    let (tables, words) = SpectrumPlan::lens32(mid_ntt_len(s), Bound::Terms(s as u64)).ok()?;
    let held = tables + 2 * words + 3 * (s + 2) <= NttMidScratch::<N>::LEN;
    held.then_some((tables, words))
}

// ntt_mid_mul_dyn on stack scratch, for the shapes its guard holds (static_mid_ntt_lens): a short
// operand to N / 2 + 3 limbs at the least. Longer ones, and those under 3 limbs, are schoolbook.
pub fn ntt_mid_mul_static<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
) -> (u64, u64) {
    ntt_mid_mul_static_at::<N>(long, short, out, &ntt_tuning_static())
}

/// [`ntt_mid_mul_static`] under an explicit tuning of the NTT, off the pool as
/// [`ntt_entry_static_at`], for the tests and the tuner.
#[doc(hidden)]
pub fn ntt_mid_mul_static_at<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    t: &Tuning,
) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    debug_assert!(short.len() <= N);
    debug_assert!(out.len() <= N);
    match static_mid_ntt_lens::<N>(short.len()) {
        Some(lens) => ntt_mid_static::<N>(long, short, out, lens, t),
        None => mid_mul_buf(long, short, out),
    }
}

// The static middle product on its guard, the plan's tables built there for this one call
// (`SpectrumPlan::cpu32_in`), on the thread it is called on (ntt_off_pool). A frame of its own,
// so a schoolbook call doesn't hold, or probe, the guard.
#[inline(never)]
fn ntt_mid_static<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    (tables, words): (usize, usize),
    t: &Tuning,
) -> (u64, u64) {
    let s = short.len();
    let mut guard = NttMidScratch::<N>::new();
    // SAFETY: the plan builds its tables before a call reads them, a forward transform writes its
    // spectrum whole, and the band is written before the sum reads it.
    let [tables, spectra, lo, mid, hi] =
        unsafe { guard.get_splits([tables, 2 * words, s + 2, s + 2, s + 2]) };
    let (len, bound) = (mid_ntt_len(s), Bound::Terms(s as u64));
    let plan = SpectrumPlan::cpu32_in(len, bound, tables, &ntt_off_pool(t))
        .expect("static_mid_ntt_lens found this plan");
    debug_assert_eq!(plan.spectrum_len(), words);
    ntt_mid_band(&plan, long, short, spectra, [&mut *lo, &mut *mid, &mut *hi]);
    ntt_mid_finish(long, short, [lo, mid, hi], out)
}

/// Middle-product engines in `mid_pick.net` and `mid_static_pick.net` logits' order.
#[doc(hidden)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MidPick {
    School,
    Fft,
    Ntt,
}

#[doc(hidden)]
pub const MID_WAYS: [MidPick; 3] = [MidPick::School, MidPick::Fft, MidPick::Ntt];

// Guaranteed (unconditionally exact) middle-product reach of `bigbits_fft::limb::SpectrumPlan`.
const FFT_MID_GUARANTEED: usize = 2_990;

/// Dynamic middle-product pick network's inputs (`mid_pick.net`), in groups.
#[cfg(feature = "std")]
pub const MID_NET_INPUTS: [&str; 8] = [
    "log2_s",
    "octave_s", // size
    "fft_can",
    "fft_guaranteed", // fft
    "gpu_can",        // gpu
    "log2_s_sq",
    "fft_headroom", // shape
    "log2_threads", // pool
];
#[cfg(feature = "std")]
pub const MID_NET_GROUPS: [(&str, usize); 5] = [
    ("size", 2),
    ("fft", 2),
    ("gpu", 1),
    ("shape", 2),
    ("pool", 1),
];
#[cfg(feature = "std")]
const MID_NET_IN: usize = MID_NET_INPUTS.len();
#[cfg(feature = "std")]
const MID_NET_HIDDEN: usize = crate::tuning::schema::MID_NET.1 as usize;
#[cfg(feature = "std")]
const MID_NET_OUT: usize = crate::tuning::schema::MID_NET.2 as usize;
#[cfg(feature = "std")]
const _: () = assert!(MID_NET_IN == crate::tuning::schema::MID_NET.0 as usize);

/// Everything `mid_mul_dyn`'s dispatcher reads, once per call (invariant 6).
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct MidPickKnobs<'a> {
    pub floor: usize,
    pub fft_calm: usize,
    pub ntt_calm: usize,
    pub ntt_threads: usize,
    pub gpu_spec_from: Option<usize>,
    pub net: &'a [f32],
}

#[cfg(feature = "std")]
impl MidPickKnobs<'static> {
    pub fn read() -> Self {
        let ntt = NttKnobs::read();
        MidPickKnobs {
            floor: k::mul::mid_floor(),
            fft_calm: fft_calm_points(),
            ntt_calm: ntt.calm(),
            ntt_threads: ntt.threads,
            gpu_spec_from: ntt.gpu_spec_from(),
            net: k::mid_pick::net(),
        }
    }
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn mid_net_pool(s: usize, kn: &MidPickKnobs) -> bool {
    let coefs = 2usize.saturating_mul(s);
    4usize.saturating_mul(coefs) >= kn.fft_calm
        || coefs > kn.ntt_calm
        || kn.gpu_spec_from.is_some_and(|from| coefs >= from)
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn mid_ways(s: usize) -> [bool; 3] {
    [true, s <= FFT_MID_16BIT_CUTOFF, true]
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn mid_net_inputs(
    s: usize,
    kn: &MidPickKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; MID_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let fft_can = s <= FFT_MID_16BIT_CUTOFF;
    let ls = plog2(s.max(1) as u64);
    let coefs = 2usize.saturating_mul(s);
    let (gpu_can, log_t) = if mid_net_pool(s, kn) {
        let thr = threads();
        let gpu = kn
            .gpu_spec_from
            .is_some_and(|from| coefs >= from && kn.ntt_threads == thr);
        (gpu, plog2(thr as u64))
    } else {
        (false, 0.0)
    };
    let headroom = if fft_can {
        plog2(FFT_MID_16BIT_CUTOFF as u64) - ls
    } else {
        0.0
    };
    [
        ls,
        octave(s.max(1) as u64),
        fft_can as u8 as f32,
        (s <= FFT_MID_GUARANTEED) as u8 as f32,
        gpu_can as u8 as f32,
        plog2((s as u64).saturating_mul(s as u64).max(1)),
        headroom,
        log_t,
    ]
}

/// `mid_mul_dyn`'s choice for a short operand of `s` limbs at explicit knobs (invariant 6).
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_mid_pick_at(s: usize, kn: &MidPickKnobs, threads: impl FnOnce() -> usize) -> MidPick {
    if s < kn.floor {
        return MidPick::School;
    }
    let x = mid_net_inputs(s, kn, threads);
    let can = mid_ways(s);
    MID_WAYS[crate::utils::net::pick::<MID_NET_IN, MID_NET_HIDDEN, MID_NET_OUT, 3>(
        kn.net, &x, can,
    )]
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_mid_dispatch(s: usize) -> MidPick {
    dyn_mid_pick_at(s, &MidPickKnobs::read(), pool_width)
}

#[cfg(feature = "std")]
pub fn mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    match dyn_mid_dispatch(short.len()) {
        MidPick::School => mid_mul_buf(long, short, out),
        MidPick::Fft => fft_mid_mul_dyn(long, short, out),
        MidPick::Ntt => ntt_mid_mul_dyn(long, short, out),
    }
}

/// Static (`no_std`) middle-product pick network's inputs (`mid_static_pick.net`), in groups.
pub const MID_STATIC_NET_INPUTS: [&str; 6] = [
    "log2_s",
    "octave_s", // size
    "fft_fits",
    "ntt_fits", // capacity
    "fft_guaranteed",
    "ratio_n", // shape
];
pub const MID_STATIC_NET_GROUPS: [(&str, usize); 3] = [
    ("size", 2),
    ("capacity", 2),
    ("shape", 2),
];
pub(crate) const MID_STATIC_NET_IN: usize = MID_STATIC_NET_INPUTS.len();
pub(crate) const MID_STATIC_NET_HIDDEN: usize = 24;
pub(crate) const MID_STATIC_NET_OUT: usize = 4;

/// Everything `mid_mul_static`'s dispatcher reads, once per call (pure `core`).
#[derive(Debug, Clone, Copy)]
pub struct MidStaticPickKnobs<'a> {
    pub floor: usize,
    pub net: &'a [f32],
}

impl MidStaticPickKnobs<'static> {
    pub fn read() -> Self {
        MidStaticPickKnobs {
            floor: k::mul::mid_static_floor(),
            net: k::mid_static_pick::net(),
        }
    }
}

#[doc(hidden)]
#[inline]
pub fn mid_static_ways<const N: usize>(s: usize) -> [bool; 3] {
    [
        true,
        static_mid_fft_lens::<N>(s).is_some(),
        static_mid_ntt_lens::<N>(s).is_some(),
    ]
}

#[doc(hidden)]
#[inline]
pub fn mid_static_net_inputs<const N: usize>(s: usize) -> [f32; MID_STATIC_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let [_, fft_fits, ntt_fits] = mid_static_ways::<N>(s);
    [
        plog2(s.max(1) as u64),
        octave(s.max(1) as u64),
        fft_fits as u8 as f32,
        ntt_fits as u8 as f32,
        (s <= FFT_MID_GUARANTEED) as u8 as f32,
        s as f32 / N.max(1) as f32,
    ]
}

/// `mid_mul_static`'s choice for a short operand of `s` limbs at explicit knobs (pure `core`).
#[doc(hidden)]
pub fn mid_static_pick_at<const N: usize>(s: usize, kn: &MidStaticPickKnobs) -> MidPick {
    if s < kn.floor {
        return MidPick::School;
    }
    let can = mid_static_ways::<N>(s);
    if !can[1] && !can[2] {
        return MidPick::School;
    }
    let x = mid_static_net_inputs::<N>(s);
    MID_WAYS[crate::utils::net::pick::<
        MID_STATIC_NET_IN,
        MID_STATIC_NET_HIDDEN,
        MID_STATIC_NET_OUT,
        3,
    >(kn.net, &x, can)]
}

#[doc(hidden)]
pub fn static_mid_dispatch<const N: usize>(s: usize) -> MidPick {
    mid_static_pick_at::<N>(s, &MidStaticPickKnobs::read())
}

pub fn mid_mul_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    debug_assert_mid_mul_shape(long, short, out);
    match static_mid_dispatch::<N>(short.len()) {
        MidPick::School => mid_mul_buf(long, short, out),
        MidPick::Fft => fft_mid_mul_static::<N>(long, short, out),
        MidPick::Ntt => ntt_mid_mul_static::<N>(long, short, out),
    }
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
            core::mem::swap(&mut src, &mut dst);
        }
        reverse_pow >>= 1;
    }
}

#[cfg(feature = "std")]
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
        powi_core(buf, reverse_pow, out, tmp, sqr_static::<N>, mul_static::<N>)
    } else {
        tmp[..buf.len()].copy_from_slice(buf);
        powi_core(buf, reverse_pow, tmp, out, sqr_static::<N>, mul_static::<N>)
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
    core::array::from_fn(|k| batch_form_limbs(&bits, &forms[k]))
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
    core::array::from_fn(|k| batch_form_limbs(&bits, &forms[k]))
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
#[cfg(feature = "std")]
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
    #[cfg(feature = "std")]
    fn out_lens(&self) -> [usize; O] {
        core::array::from_fn(|k| {
            let of = self.of(k);
            let top = of
                .iter()
                .map(|&(a, b, c)| 64 * (self.lens[a] + self.lens[b]) as u64 + c.sh);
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
    fn only(&self, member: &[bool; O]) -> Part<'_, Self> {
        if (0..O).all(|k| member[k] || self.count[k] == 0) {
            return Part::Whole(self);
        }
        let mut part = *self;
        for k in (0..O).filter(|&k| !member[k]) {
            part.count[k] = 0;
        }
        Part::Cut(part)
    }
}

// A batch, or its own copy with some outputs left out (BatchLive::only): no copy is made where
// nothing is left out.
enum Part<'a, T> {
    Whole(&'a T),
    Cut(T),
}

impl<T> core::ops::Deref for Part<'_, T> {
    type Target = T;

    #[inline(always)]
    fn deref(&self) -> &T {
        match self {
            Part::Whole(whole) => whole,
            Part::Cut(cut) => cut,
        }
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

// 16-bit digits for pre-shift solving (`bigbits_fft::limb::SpectrumPlan` decides exact soundness
// via `fft_batch_weight` + `SpectrumPlan::table_len`).
const FFT_DIGITS: BatchDigits = BatchDigits {
    width: 16,
    room: u64::MAX,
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
    let mut tie: [usize; I] = core::array::from_fn(|i| i);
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
    core::array::from_fn(|k| live.of(k).first().map(|&(a, _, _)| tie[a]))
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
    let even: [bool; I] = core::array::from_fn(|i| rows.iter().all(|(coef, _)| coef[i] % 2 == 0));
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
        let taken: [Option<usize>; O] = core::array::from_fn(|k| {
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
    core::array::from_fn(|i| match lens[i] {
        0 => 0,
        n => inputs[i][n - 1],
    })
}

// batch_shape_for from the inputs' lengths (in `live`) and top limbs.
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
    let carries: [bool; I] = core::array::from_fn(|i| lens[i] != 0 && batch_carry(tops[i], pre[i]));
    let len: [u64; I] = core::array::from_fn(|i| match lens[i] {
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

// Maximum 16-bit digits for a dynamic FFT batch (64M limbs = 2^28 digits, well inside memory).
const FFT_BATCH_MAX_DIGITS: u64 = 1u64 << 28;

// The `bigbits_fft::limb::SpectrumPlan` weight budget for a batch shape over pre-shifted operand
// limb lengths `limbs`: sum of `term_weight(la, lb) << (rest % 16)` per output, max over outputs.
fn fft_batch_weight<const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
    live: &BatchLive<I, O>,
    limbs: &[usize; I],
) -> u64 {
    let mut max_w = 0u64;
    for k in 0..O {
        let mut sum = 0u64;
        for (a, b, _, rest) in batch_fused(shape, live, k) {
            let w = fft_limb::SpectrumPlan::term_weight(limbs[a], limbs[b])
                .saturating_mul(1u64 << (rest % 16) as u32);
            sum = sum.saturating_add(w);
        }
        max_w = max_w.max(sum);
    }
    max_w
}

// The linear `SpectrumPlan` limb span for a batch of `digits` 16-bit digits.
#[inline(always)]
fn fft_batch_plan_span(digits: u64) -> Option<usize> {
    usize::try_from(digits).ok().map(|d| d.div_ceil(4).max(1))
}

// FFT batch shape from top limbs and `live`, with exact `bigbits_fft::limb::SpectrumPlan`
// soundness check (`table_len(plan_span, weight).is_ok()`).
fn fft_shape_tops<const I: usize, const O: usize>(
    tops: &[u64; I],
    live: &BatchLive<I, O>,
    split: BatchSplit<I>,
    max: u64,
) -> BatchShape<I, O> {
    let mut shape = batch_shape_tops(&FFT_DIGITS, tops, live, split, max);
    if !shape.sound || shape.digits == 0 {
        return shape;
    }
    let limbs: [usize; I] = core::array::from_fn(|i| {
        live.lens[i] + (live.lens[i] != 0 && batch_carry(tops[i], shape.pre[i])) as usize
    });
    let weight = fft_batch_weight(&shape, live, &limbs);
    shape.sound = fft_batch_plan_span(shape.digits)
        .is_some_and(|span| fft_limb::SpectrumPlan::table_len(span, weight).is_ok());
    shape
}

// A batch's shape on the FFT under a given split of its shifts: fft_batch_shape's is the solver's,
// and tests force the others.
#[doc(hidden)]
pub fn fft_batch_shape_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    fft_shape(inputs, &BatchLive::of_inputs(inputs, forms), split)
}

// fft_batch_shape_at on a batch's live terms.
fn fft_shape<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    fft_shape_tops(
        &batch_tops(inputs, &live.lens),
        live,
        split,
        FFT_BATCH_MAX_DIGITS,
    )
}

// The shape of a batch on the FFT, under the pre-shifts that leave its terms the least to scale.
#[doc(hidden)]
pub fn fft_batch_shape<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> BatchShape<I, O> {
    fft_batch_shape_at(inputs, forms, BatchSplit::Solved)
}

/// Whether [`fft_batch_mul`] runs a batch on `bigbits_fft::limb::SpectrumPlan`: its span and
/// term weights fit a checked limb spectrum plan. A soundness limit, never a knob.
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
// its own (`fft_batch_apart`): each product meets the FFT's weight bound alone.
#[cfg(feature = "std")]
fn fft_shape_apart<const I: usize, const O: usize>(
    tops: &[u64; I],
    live: &BatchLive<I, O>,
) -> BatchShape<I, O> {
    let (e, lens) = (&FFT_DIGITS, &live.lens);
    let len: [u64; I] = core::array::from_fn(|i| match lens[i] {
        0 => 0,
        n => (64 * n as u64 - tops[i].leading_zeros() as u64).div_ceil(e.width as u64),
    });
    let (mut base, mut digits, mut max_w) = ([None; O], 0u64, 0u64);
    for k in 0..O {
        for &(a, b, _) in live.of(k) {
            base[k] = Some(0);
            digits = digits.max(len[a] + len[b] - 1);
            max_w = max_w.max(fft_limb::SpectrumPlan::term_weight(lens[a], lens[b]));
        }
    }
    let sound = digits <= FFT_BATCH_MAX_DIGITS
        && (digits == 0
            || fft_batch_plan_span(digits)
                .is_some_and(|span| fft_limb::SpectrumPlan::table_len(span, max_w).is_ok()));
    BatchShape {
        digits,
        pre: [0; I],
        base,
        down: [0; O],
        sound,
    }
}

// The limbs of an output's working sum (batch_finish's acc): out's above its base, two more, and
// one for each whole limb it moves down.
fn batch_acc_len(out: &[u64], (base, down): (u64, u8)) -> usize {
    out.len() - split_sh(base).0 + 2 + down as usize / 64
}

// The end of an output's write, for any engine; returns whether the output is negative.
fn batch_finish(acc: &mut [u64], out: &mut [u64], (base, down): (u64, u8)) -> bool {
    debug_assert_eq!(acc.len(), batch_acc_len(out, (base, down)));
    let (off, bit) = split_sh(base);
    let (low, region) = out.split_at_mut(off);
    low.fill(0);
    let neg = acc[acc.len() - 1] >> 63 == 1;
    if neg {
        twos_comp(acc);
    }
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
    let slot = read.map(|read| {
        if read {
            used += 1;
            used - 1
        } else {
            usize::MAX
        }
    });
    (slot, used)
}

// The inputs with a slot, in their slots' order.
fn batch_read<const I: usize>(slot: &[usize; I]) -> impl Iterator<Item = usize> + Send + '_ {
    (0..I).filter(|&i| slot[i] != usize::MAX)
}

// Whether a pre-shift carries a trimmed input into a limb past its own, from its top limb.
fn batch_carry(top: u64, pre: u8) -> bool {
    pre != 0 && top >> (64 - pre) != 0
}

// The limbs each input's shifted copy takes (`batch_operands`).
fn batch_copy_lens<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    slot: &[usize; I],
    shape: &BatchShape<I, O>,
) -> [usize; I] {
    core::array::from_fn(|i| {
        let (x, pre) = (inputs[i], shape.pre[i]);
        match slot[i] == usize::MAX || pre == 0 || x.is_empty() {
            true => 0,
            false => x.len() + x.last().is_some_and(|&top| batch_carry(top, pre)) as usize,
        }
    })
}

// The operands as transformed: shifted copies where `pre != 0`, raw slices otherwise.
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
        match copy.get_mut(len) {
            Some(top) => *top = carry,
            None => debug_assert_eq!(carry, 0),
        }
        &*copy
    })
}

// The tasks a batch with these many inputs transformed and outputs hands to the pool when its
// stages run side by side (`each_task`).
pub(crate) fn batch_handed(used: usize, outs: usize) -> usize {
    used.saturating_sub(1) + outs.saturating_sub(1)
}

// Sub-tuning for a worker task when a batch stage runs `tasks` independent transforms in parallel:
// splits the pool width across `tasks` so inner FFT parallelism never oversubscribes.
#[cfg(feature = "std")]
fn fft_batch_worker_tuning(t: &FftTuning, tasks: usize) -> FftTuning {
    let sub_w = (pool_width() / tasks.max(1)).max(1);
    if sub_w <= 1 {
        return FFT_ONE;
    }
    FftTuning::preset(sub_w)
        .with_par_fft_grain(t.par_fft_grain())
        .with_par_fft_from(t.par_fft_from())
        .with_par_pair_from(t.par_pair_from())
        .with_par_chunk_from(t.par_chunk_from())
        .with_par_linear_from(t.par_linear_from())
}

// Output k's terms fused via `bigbits_fft::limb::Spectrum::mul_add_terms`, then inverted carried
// straight into `acc` (two's complement mod B^acc.len()).
fn fft_batch_output_carried<const I: usize, const O: usize>(
    plan: &fft_limb::SpectrumPlan,
    spectra: &[Option<fft_limb::Spectrum>; I],
    slot: &[usize; I],
    shape: &BatchShape<I, O>,
    live: &BatchLive<I, O>,
    k: usize,
    sum: &mut [u64],
    acc: &mut [u64],
) -> Result<(), FftError> {
    let of = |i: usize| {
        spectra[slot[i]]
            .as_ref()
            .expect("a live term's input has a spectrum")
    };
    let mut fused = plan.zeroed(sum);
    let mut iter = batch_fused(shape, live, k);
    if let Some((a0, b0, neg0, rest0)) = iter.next() {
        let sign = |neg: bool| {
            if neg {
                fft_limb::Sign::Minus
            } else {
                fft_limb::Sign::Plus
            }
        };
        let first = (of(a0), of(b0), rest0, sign(neg0));
        let mut chunk = [first; 16];
        let mut count = 1usize;
        for (a, b, neg, rest) in iter {
            if count == chunk.len() {
                fused.mul_add_terms(&chunk);
                count = 0;
            }
            chunk[count] = (of(a), of(b), rest, sign(neg));
            count += 1;
        }
        fused.mul_add_terms(&chunk[..count]);
    }
    let reach = acc.len().min(plan.len() + 1);
    let carry = plan.invert_carried(fused, 0, &mut acc[..reach])?;
    if reach < acc.len() {
        acc[reach] = carry as u64;
        acc[reach + 1..].fill(if carry < 0 { u64::MAX } else { 0 });
    }
    Ok(())
}

// Dynamic FFT batch with each distinct product on its own inverse transform (`BatchPick::Apart`),
// using `bigbits_fft::limb::SpectrumPlan`. Returns `Some(neg)` for each proven output, or `None`
// if a product could not be proven (the caller redoes those outputs).
#[cfg(feature = "std")]
fn fft_batch_apart<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    t: &FftTuning,
) -> [Option<bool>; O] {
    assert!(shape.digits <= FFT_BATCH_MAX_DIGITS, "a batch of 2^28 digits or more");
    let Some(plan_span) = fft_batch_plan_span(shape.digits) else {
        return core::array::from_fn(|k| shape.base[k].is_none().then_some(false));
    };
    let (slot, used) = batch_slots(live);
    let (index, products, limbs) = batch_pairs(live);
    let mut max_w = 0u64;
    for a in 0..I {
        for b in a..I {
            if index[a][b] != usize::MAX {
                max_w = max_w.max(fft_limb::SpectrumPlan::term_weight(
                    inputs[a].len(),
                    inputs[b].len(),
                ));
            }
        }
    }
    let Ok(plan) = fft_limb::SpectrumPlan::new(plan_span, max_w, t) else {
        return core::array::from_fn(|k| shape.base[k].is_none().then_some(false));
    };
    let words = plan.spectrum_len();
    let m = plan.transform_len();
    let par_stage = t.par_pair_from().is_some_and(|from| m >= from);
    let fwd_helpers = if par_stage && used > 1 { used - 1 } else { 0 };
    let prod_helpers = if par_stage && products > 1 {
        products - 1
    } else {
        0
    };
    let fwd_plan = if fwd_helpers > 0 {
        let sub_t = fft_batch_worker_tuning(t, used);
        fft_limb::SpectrumPlan::new(plan_span, max_w, &sub_t).expect("same plan")
    } else {
        plan
    };
    let prod_plan = if prod_helpers > 0 {
        let sub_t = fft_batch_worker_tuning(t, products);
        fft_limb::SpectrumPlan::new(plan_span, max_w, &sub_t).expect("same plan")
    } else {
        plan
    };

    let mut store = DynScratch::acquire();
    let store = store.get(used * words);
    let mut spectra: [Option<fft_limb::Spectrum>; I] = core::array::from_fn(|_| None);
    let forwards = spectra
        .iter_mut()
        .zip(store.chunks_exact_mut(words))
        .zip(batch_read(&slot));
    each_task(fwd_helpers, forwards, |((spec, buf), i), _| {
        *spec = Some(fwd_plan.forward(inputs[i], buf));
    });
    let spectra = &spectra;

    let pairs = || {
        (0..I)
            .flat_map(|a| (a..I).map(move |b| (a, b)))
            .filter(|&(a, b)| index[a][b] != usize::MAX)
    };
    let mut made = DynScratch::acquire();
    let mut bufs = made.get_split_vec(pairs().map(|(a, b)| inputs[a].len() + inputs[b].len()));
    debug_assert_eq!(bufs.iter().map(|buf| buf.len()).sum::<usize>(), limbs);
    let mut passed_pair = [[false; I]; I];
    let tasks = pairs()
        .zip(bufs.iter_mut().map(|buf| &mut **buf))
        .zip(passed_pair.as_flattened_mut());
    each_task(prod_helpers, tasks, |(((a, b), buf), ok), guard| {
        let sa = spectra[slot[a]].as_ref().expect("input spectrum");
        let sb = spectra[slot[b]].as_ref().expect("input spectrum");
        let mut prod = prod_plan.zeroed(guard.get(words));
        prod.mul_add(sa, sb);
        match prod_plan.invert_carried(prod, 0, buf) {
            Ok(carry) => {
                debug_assert_eq!(carry, 0, "exact product overflowed la + lb limbs");
                *ok = true;
            }
            Err(_) => *ok = false,
        }
    });
    let pair_ok = |a: usize, b: usize| passed_pair.as_flattened()[index[a][b]];
    let passed = |k: usize| live.of(k).iter().all(|&(a, b, _)| pair_ok(a, b));
    let whole: [bool; O] = core::array::from_fn(|k| !live.of(k).is_empty() && passed(k));
    let most = 2 * inputs.iter().map(|x| x.len()).max().unwrap_or(0);
    let mut sums = DynScratch::acquire();
    let copy = |a: usize, b: usize, from: usize, prod: &mut [u64]| {
        debug_assert_eq!(from, 0, "an output in full reads its products whole");
        prod.copy_from_slice(&bufs[index[a][b]][..prod.len()]);
    };
    let signs = batch_terms(
        inputs,
        forms,
        outputs,
        &whole,
        &[0; O],
        sums.get(most),
        copy,
    );
    core::array::from_fn(|k| passed(k).then_some(signs[k]))
}

// Dynamic FFT batch on shared `bigbits_fft::limb::SpectrumPlan` spectra. Returns `Some(neg)` for
// every proven output (and empty outputs), or `None` for any output that could not be proven
// (which the caller redoes on NTT or term by term).
#[cfg(feature = "std")]
fn fft_batch_dyn<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    t: &FftTuning,
) -> [Option<bool>; O] {
    assert!(shape.digits <= FFT_BATCH_MAX_DIGITS, "a batch of 2^28 digits or more");
    let Some(plan_span) = fft_batch_plan_span(shape.digits) else {
        return core::array::from_fn(|k| shape.base[k].is_none().then_some(false));
    };
    let (slot, used) = batch_slots(live);
    let mut copies = DynScratch::acquire();
    let bufs = copies.get_splits(batch_copy_lens(inputs, &slot, shape));
    let ys = batch_operands(inputs, bufs, &shape.pre);
    let limbs: [usize; I] = core::array::from_fn(|i| ys[i].len());
    let weight = fft_batch_weight(shape, live, &limbs);
    let Ok(plan) = fft_limb::SpectrumPlan::new(plan_span, weight, t) else {
        return core::array::from_fn(|k| shape.base[k].is_none().then_some(false));
    };
    let words = plan.spectrum_len();
    let m = plan.transform_len();
    let outs = shape.outs();
    let par_stage = t.par_pair_from().is_some_and(|from| m >= from);
    let fwd_helpers = if par_stage && used > 1 { used - 1 } else { 0 };
    let out_helpers = if par_stage && outs > 1 { outs - 1 } else { 0 };
    let fwd_plan = if fwd_helpers > 0 {
        let sub_t = fft_batch_worker_tuning(t, used);
        fft_limb::SpectrumPlan::new(plan_span, weight, &sub_t).expect("same plan")
    } else {
        plan
    };
    let out_plan = if out_helpers > 0 {
        let sub_t = fft_batch_worker_tuning(t, outs);
        fft_limb::SpectrumPlan::new(plan_span, weight, &sub_t).expect("same plan")
    } else {
        plan
    };

    let mut store = DynScratch::acquire();
    let store = store.get(used * words);
    let mut spectra: [Option<fft_limb::Spectrum>; I] = core::array::from_fn(|_| None);
    let forwards = spectra
        .iter_mut()
        .zip(store.chunks_exact_mut(words))
        .zip(batch_read(&slot));
    each_task(fwd_helpers, forwards, |((spec, buf), i), _| {
        *spec = Some(fwd_plan.forward(ys[i], buf));
    });
    let spectra = &spectra;

    let mut done: [Option<bool>; O] = [Some(false); O];
    let tasks = outputs
        .iter_mut()
        .zip(&mut done)
        .zip(shape.base)
        .enumerate()
        .filter_map(|(k, ((out, done), base))| base.map(|base| (k, base, &mut **out, done)));
    each_task(out_helpers, tasks, |(k, base, out, done), guard| {
        let moves = (base, shape.down[k]);
        let acc_len = batch_acc_len(out, moves);
        let [sum, acc] = guard.get_splits([words, acc_len]);
        *done = match fft_batch_output_carried(&out_plan, spectra, &slot, shape, live, k, sum, acc)
        {
            Ok(()) => Some(batch_finish(acc, out, moves)),
            Err(_) => None,
        };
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
    let uses: [Option<(Coef, usize)>; O] = core::array::from_fn(|k| {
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
                if core::mem::take(&mut fresh[k]) {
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
    core::array::from_fn(|k| {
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
#[cfg(feature = "std")]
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
    batch_terms(
        inputs,
        forms,
        outputs,
        which,
        floor,
        guard.get(most),
        product,
    )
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
    batch_terms(
        inputs,
        forms,
        outputs,
        which,
        &[0; O],
        unsafe { prod.get(N) },
        product,
    )
}

// Whether a written output (its magnitude, and its sign) holds its form's value mod the
// verifier's primes: the residue check of fft_entry for a sum of products.
#[cfg(feature = "std")]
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
#[cfg(feature = "std")]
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
#[cfg(feature = "std")]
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
    let cut = batch_call_cuts(
        &given,
        &live,
        forms,
        &outputs.each_ref().map(|out| out.len()),
    );
    if cut == [0; O] {
        return batch_run(&inputs, forms, &live, &[0; O], &mut outputs, forced, kn);
    }
    let (win, cut_inputs, cut_live) = batch_cut(&inputs, &live.lens, forms, &cut);
    let cut_lens = cut_live.out_lens();
    let mut guard = DynScratch::acquire();
    let sizes: [usize; O] = core::array::from_fn(|k| if cut[k] == 0 { 0 } else { cut_lens[k] });
    let mut scratch = guard.get_splits(sizes);
    let done = {
        let mut bufs = scratch.each_mut().into_iter().zip(outputs.each_mut());
        let mut work: [&mut [u64]; O] = core::array::from_fn(|k| {
            let (scratch, out) = bufs.next().unwrap();
            match cut[k] {
                0 => &mut **out,
                _ => &mut **scratch,
            }
        });
        batch_run(
            &cut_inputs,
            &win.forms,
            &cut_live,
            &win.floor,
            &mut work,
            forced,
            kn,
        )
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
#[cfg(feature = "std")]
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

#[cfg(feature = "std")]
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
                cut_forms[k].0[a][b] = Some(Coef {
                    sh: 64 * up + c.sh % 64,
                    neg: c.neg,
                });
            }
        }
        let floor = core::array::from_fn(|k| floor[k].saturating_sub(base[k]));
        BatchWindows {
            drop,
            forms: cut_forms,
            base,
            floor,
        }
    }
}

// The low limbs each output's buffer leaves out of its full length, for inputs of the lengths
// given: 0 for an output in full, more for a window.
#[cfg(feature = "std")]
pub(crate) fn batch_cuts<const I: usize, const O: usize>(
    given: &[usize; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
) -> [usize; O] {
    let full = batch_lens_of(given, forms);
    core::array::from_fn(|k| full[k].saturating_sub(out_lens[k]))
}

// batch_cuts for a call whose trimmed inputs' live terms are `live`, which give the full lengths
// with no walk of the forms unless an input came with zero limbs on top: its windows go by its
// length as given.
#[cfg(feature = "std")]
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
    core::array::from_fn(|k| full[k].saturating_sub(out_lens[k]))
}

// A call with windows as it is run: the windows, the cut inputs (each trimmed input's limbs above
// those it loses) and their live terms under the cut forms.
#[cfg(feature = "std")]
type BatchCut<'a, const I: usize, const O: usize> =
    (BatchWindows<I, O>, [&'a [u64]; I], BatchLive<I, O>);

#[cfg(feature = "std")]
fn batch_cut<'a, const I: usize, const O: usize>(
    inputs: &[&'a [u64]; I],
    lens: &[usize; I],
    forms: &[Form<I>; O],
    cut: &[usize; O],
) -> BatchCut<'a, I, O> {
    let (win, live) = batch_cut_lens(lens, forms, cut);
    let cut_inputs: [&[u64]; I] = core::array::from_fn(|i| &inputs[i][win.drop[i]..]);
    (win, cut_inputs, live)
}

// batch_cut from the inputs' lengths alone, which are all a price has: the windows, and the cut
// inputs' live terms (with their lengths) under the cut forms.
#[cfg(feature = "std")]
#[inline]
fn batch_cut_lens<const I: usize, const O: usize>(
    lens: &[usize; I],
    forms: &[Form<I>; O],
    cut: &[usize; O],
) -> (BatchWindows<I, O>, BatchLive<I, O>) {
    let win = BatchWindows::new(lens, forms, cut);
    let live = BatchLive::new(&win.forms, &core::array::from_fn(|i| lens[i] - win.drop[i]));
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
#[cfg(feature = "std")]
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
                let route = if single {
                    BatchRoute::Single
                } else {
                    BatchRoute::Terms
                };
                batch_terms_dyn(inputs, forms, outputs, &member, floor).map(|neg| (neg, route))
            }
            BatchPick::Ntt(ntt) => {
                let (_, used) = batch_slots(part);
                let work = (ntt.digits as usize)
                    .saturating_mul((used + ntt.outs()).max(3))
                    / 3;
                ntt_batch_dyn(inputs, part, outputs, &ntt, &ntt_tuning(work), false)
                    .map(|neg| (neg, BatchRoute::Ntt))
            }
            BatchPick::Fft(fft) => {
                let t = fft_tuning(fft.digits as usize / 2);
                fft_batch_checked(inputs, forms, part, outputs, &fft, BatchRoute::Fft, &t, true)
            }
            BatchPick::Apart(fft) => {
                let t = fft_tuning(fft.digits as usize / 2);
                fft_batch_checked(inputs, forms, part, outputs, &fft, BatchRoute::Apart, &t, true)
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
    batch_terms_at(
        longest,
        terms,
        transforms,
        (k::batch::terms_to(), k::batch::sparse_to()),
    )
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

/// The dynamic FFT batch engine: every output `k` = its form's value on shared
/// `bigbits_fft::limb::SpectrumPlan` spectra. Returns each output's sign (`true`: negative);
/// unproven outputs are redone cleanly term by term (or via NTT in `batch_mul_dyn`).
#[cfg(feature = "std")]
pub fn fft_batch_mul<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> [bool; O] {
    fft_batch_mul_at(inputs, forms, outputs, BatchSplit::Solved, true, None).map(|(neg, _)| neg)
}

// How an output was come by: a single product's own entry; a shared transform's own (FFT, Apart,
// or NTT); term by term from the start; or redone after FFT could not prove the output (`FftRedo`
// term by term, or `NttRedo` on the NTT batch).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum BatchRoute {
    Single,
    Fft,
    #[cfg(feature = "std")]
    Apart,
    Ntt,
    Terms,
    FftRedo,
    NttRedo,
}

#[cfg(feature = "std")]
fn fft_batch_checked<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    good: BatchRoute,
    t: &FftTuning,
    ntt: bool,
) -> [(bool, BatchRoute); O] {
    let done = match good {
        BatchRoute::Apart => fft_batch_apart(inputs, forms, live, outputs, shape, t),
        BatchRoute::Fft => fft_batch_dyn(inputs, live, outputs, shape, t),
        _ => unreachable!("the FFT's two engines give Fft and Apart"),
    };
    let mut ran: [(bool, BatchRoute); O] = core::array::from_fn(|k| match done[k] {
        _ if shape.base[k].is_none() => (false, good),
        None => (false, BatchRoute::FftRedo),
        Some(neg) => (neg, good),
    });
    let redo = ran.map(|(_, route)| route != good);
    if redo.contains(&true) {
        let again = &*live.only(&redo);
        let ntt = ntt
            .then(|| ntt_shape(inputs, again, BatchSplit::Solved))
            .filter(|ntt| ntt.sound);
        let signs = match &ntt {
            Some(ntt) => {
                let (_, used) = batch_slots(again);
                let work = (ntt.digits as usize)
                    .saturating_mul((used + ntt.outs()).max(3))
                    / 3;
                let nt = ntt_tuning(work);
                ntt_batch_dyn(inputs, again, outputs, ntt, &nt, false)
            }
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
    #[cfg(debug_assertions)]
    {
        let residues = inputs.map(Residues::of);
        for k in (0..O).filter(|&k| shape.base[k].is_some()) {
            assert!(
                batch_residues_agree(&residues, live.of(k), outputs[k], ran[k].0),
                "the FFT batch's output {k} fails its residue check"
            );
        }
    }
    ran
}

/// [`fft_batch_mul`] under a forced shift split, optional soundness gate, and optional explicit
/// [`bigbits_fft::Tuning`], returning each output's route beside its sign (for tests and tuner).
#[cfg(feature = "std")]
pub(crate) fn fft_batch_mul_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    gate: bool,
    t: Option<&FftTuning>,
) -> [(bool, BatchRoute); O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = fft_shape(&inputs, &live, split);
    if shape.digits == 0 || (gate && !shape.sound) {
        let signs = batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    let t = t
        .copied()
        .unwrap_or_else(|| fft_tuning(shape.digits as usize / 2));
    fft_batch_checked(
        &inputs,
        forms,
        &live,
        &mut outputs,
        &shape,
        BatchRoute::Fft,
        &t,
        false,
    )
}

/// [`fft_batch_apart`] alone with its redo, returning each output's route beside its sign.
#[cfg(feature = "std")]
pub(crate) fn fft_batch_apart_mul_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    t: Option<&FftTuning>,
) -> [(bool, BatchRoute); O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = fft_shape_apart(&batch_tops(&inputs, &live.lens), &live);
    if shape.digits == 0 || !shape.sound {
        let signs = batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    let t = t
        .copied()
        .unwrap_or_else(|| fft_tuning(shape.digits as usize / 2));
    fft_batch_checked(
        &inputs,
        forms,
        &live,
        &mut outputs,
        &shape,
        BatchRoute::Apart,
        &t,
        false,
    )
}

// Static (`no_std`-clean) FFT batch guards: tables (`7 N + 56`) and spectra (`5 N + 12`) for a
// linear `bigbits_fft::limb::SpectrumPlan` of span `<= N`.
const FFT_BATCH_TABLE_ROWS: usize = fft_limb::SpectrumPlan::TABLE_SLOPE / 2;
const FFT_BATCH_SPECTRUM_ROWS: usize = fft_limb::SpectrumPlan::SPECTRUM_SLOPE / 2;
const _: () = {
    assert!(
        fft_limb::SpectrumPlan::TABLE_SLOPE % 2 == 0
            && fft_limb::SpectrumPlan::SPECTRUM_SLOPE % 2 == 0
    );
};
pub(crate) type FftBatchTables<const N: usize> =
    StaticScratch<N, FFT_BATCH_TABLE_ROWS, { fft_limb::SpectrumPlan::TABLE_EXTRA }>;
pub(crate) type FftBatchSpectrum<const N: usize> =
    StaticScratch<N, FFT_BATCH_SPECTRUM_ROWS, { fft_limb::SpectrumPlan::SPECTRUM_EXTRA }>;

// Whether the static FFT batch runs a shape (computed with max = 4 * N digits, so span <= N).
fn fft_batch_static_runs<const N: usize, const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
) -> bool {
    shape.digits != 0 && shape.sound && N >= 1
}

// The static FFT batch on stack scratch (`no_std`-clean, strictly off-pool via `fft_off_pool`).
// Unproven outputs reroute cleanly to `ntt_batch_static` or `batch_terms_static`.
#[inline(never)]
fn fft_batch_static<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    out_lens: &[usize; O],
    t: &FftTuning,
    ntt_redo: bool,
) -> [(bool, BatchRoute); O] {
    let t = &fft_off_pool(t);
    let mut ran: [(bool, BatchRoute); O] = [(false, BatchRoute::Fft); O];
    let mut redo = [false; O];
    {
        let (slot, _) = batch_slots(live);
        let mut copies = StaticScratch::<N, I>::new();
        // SAFETY: `batch_operands` writes each copy whole before reading it.
        let mut left = unsafe { copies.rows() }.into_iter();
        let bufs =
            batch_copy_lens(inputs, &slot, shape).map(|len| &mut left.next().unwrap()[..len]);
        let ys = batch_operands(inputs, bufs, &shape.pre);
        let limbs: [usize; I] = core::array::from_fn(|i| ys[i].len());
        let plan_span = fft_batch_plan_span(shape.digits).expect("static span fits N");
        let weight = fft_batch_weight(shape, live, &limbs);
        if let Ok(table_len) = fft_limb::SpectrumPlan::table_len(plan_span, weight) {
            let (mut tables, mut sum) = (FftBatchTables::<N>::new(), FftBatchSpectrum::<N>::new());
            // SAFETY: uninitialized limbs array of static scratch guards.
            let mut stores: [FftBatchSpectrum<N>; I] =
                unsafe { MaybeUninit::uninit().assume_init() };
            // On 16-bit digits `down <= 45 < 64`, so `batch_acc_len <= N + 2`.
            let mut acc = StaticScratch::<N, 1, 2>::new();
            let tables = unsafe { tables.get(table_len) };
            let plan = fft_limb::SpectrumPlan::new_in(plan_span, weight, tables, t)
                .expect("table_len succeeded");
            let words = plan.spectrum_len();
            let mut spectra: [Option<fft_limb::Spectrum>; I] = core::array::from_fn(|_| None);
            for ((spec, store), i) in spectra.iter_mut().zip(&mut stores).zip(batch_read(&slot)) {
                *spec = Some(plan.forward(ys[i], unsafe { store.get(words) }));
            }
            for k in 0..O {
                let Some(base) = shape.base[k] else {
                    continue;
                };
                let (out, tail) = outputs[k].split_at_mut(out_lens[k]);
                tail.fill(0);
                let moves = (base, shape.down[k]);
                let acc_len = batch_acc_len(out, moves);
                let sum = unsafe { sum.get(words) };
                let acc = unsafe { acc.get(acc_len) };
                match fft_batch_output_carried(&plan, &spectra, &slot, shape, live, k, sum, acc) {
                    Ok(()) => ran[k] = (batch_finish(acc, out, moves), BatchRoute::Fft),
                    Err(_) => redo[k] = true,
                }
            }
        } else {
            for k in 0..O {
                if shape.base[k].is_some() {
                    redo[k] = true;
                }
            }
        }
    }
    if redo.contains(&true) {
        let again = &*live.only(&redo);
        let ntt = ntt_redo
            .then(|| batch_shape_for(&NTT_DIGITS, inputs, again, BatchSplit::Solved, N as u64))
            .filter(|s| ntt_batch_static_runs::<N, I, O>(s));
        let signs = match &ntt {
            Some(ntt) => {
                let nt = ntt_tuning_static();
                ntt_batch_static::<N, I, O>(inputs, again, outputs, ntt, out_lens, &nt)
            }
            None => batch_terms_static::<N, I, O>(inputs, forms, outputs, &redo),
        };
        for k in (0..O).filter(|&k| redo[k]) {
            note_reroute();
            ran[k] = (
                signs[k],
                if ntt.is_some() {
                    BatchRoute::NttRedo
                } else {
                    BatchRoute::FftRedo
                },
            );
        }
    }
    ran
}

/// The static (`no_std`-clean) FFT batch engine on stack scratch, for inputs and outputs of at
/// most `N` limbs. Returns `CapacityError { min_n }` before touching an output when one's tight
/// length exceeds `N`. Unproven outputs reroute cleanly to term-by-term (or NTT).
pub fn fft_batch_mul_static<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> Result<[bool; O], CapacityError> {
    let done =
        fft_batch_mul_static_routed::<N, I, O>(inputs, forms, outputs, BatchSplit::Solved, None)?;
    Ok(done.map(|(neg, _)| neg))
}

/// [`fft_batch_mul_static`] under an explicit [`bigbits_fft::Tuning`] (clamped off-pool).
#[doc(hidden)]
pub fn fft_batch_mul_static_at<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
    t: &FftTuning,
) -> Result<[bool; O], CapacityError> {
    let done = fft_batch_mul_static_routed::<N, I, O>(
        inputs,
        forms,
        outputs,
        BatchSplit::Solved,
        Some(t),
    )?;
    Ok(done.map(|(neg, _)| neg))
}

pub(crate) fn fft_batch_mul_static_routed<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    t: Option<&FftTuning>,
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
    let shape = fft_shape_tops(
        &batch_tops(&inputs, &live.lens),
        &live,
        split,
        (4 * N) as u64,
    );
    if !fft_batch_static_runs::<N, I, O>(&shape) {
        let signs = batch_terms_static::<N, I, O>(&inputs, forms, &mut outputs, &[true; O]);
        return Ok(signs.map(|neg| (neg, BatchRoute::Terms)));
    }
    batch_clear_empty(&mut outputs, &shape);
    let t = t.copied().unwrap_or_else(fft_tuning_static);
    Ok(fft_batch_static::<N, I, O>(
        &inputs,
        forms,
        &live,
        &mut outputs,
        &shape,
        &out_lens,
        &t,
        false,
    ))
}

/// A batch term by term at any shape, with no transform shared, on the dynamic products: the path
/// a batch outside [`fft_batch_sound`] takes. For the tests and the probes.
#[cfg(feature = "std")]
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
#[cfg(feature = "std")]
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

// The NTT batch engines: the same batch on the NTT crate's spectra (`SpectrumPlan`), exact inside
// ntt_batch_sound. A digit is a whole limb, so a term's shift splits as on the FFT with 64 for
// 16 (BatchShape), and what is left, 64 d + rho, is the shift the crate's term takes: d limbs
// move its product up and 2^rho multiplies it. An output's coefficients are signed sums, which a
// plan made for a signed bound returns in two's complement (ntt_batch_accumulate).

// The most limbs a batch's coefficients span on the NTT: the crate's 60-bit tier maximum.
// A soundness limit, never a knob.
pub(crate) const NTT_BATCH_MAX_SIZE: u64 = SpectrumPlan::MAX_LEN64 as u64;

// The widest bound a sound batch asks of a plan: NTT_COEF_ROOM limb products, each under 2^128.
pub(crate) const NTT_BATCH_WIDEST: Bound = Bound::Signed(128 + NTT_COEF_ROOM.trailing_zeros());
const _: () = assert!(NTT_COEF_ROOM.is_power_of_two());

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
/// under 2^176 either side of zero, counting a term's limb products (the limbs of the shorter of
/// its operands) 2^rho times for the rho bits of shift its inputs' pre-shifts couldn't take
/// (`NTT_COEF_ROOM`). A soundness limit, never a knob. A batch outside it goes term by term.
#[doc(hidden)]
pub fn ntt_batch_sound<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> bool {
    ntt_batch_shape(inputs, forms).sound
}

// What a batch's coefficients are under, for its plan. A term sums the limb products of its
// shorter operand as transformed, each under 2^128, 2^rho times, so an output's coefficients are
// under its terms' weights together times 2^128 either side of zero: the shape's own count
// (batch_shape_tops), which ntt_batch_sound keeps under NTT_COEF_ROOM. The plan takes the bits
// of the heaviest output, and with them the fewest primes that hold it.
fn ntt_batch_bound<const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
    live: &BatchLive<I, O>,
    ys: &[&[u64]; I],
) -> Bound {
    let mut most = 1u128;
    for k in 0..O {
        let mut weighed = 0u128;
        for (a, b, _, rest) in batch_fused(shape, live, k) {
            let (_, rho) = NTT_DIGITS.split(rest);
            let weight = NTT_DIGITS.weigh(ys[a].len().min(ys[b].len()));
            weighed = weighed.saturating_add(weight << rho);
        }
        most = most.max(weighed);
    }
    // Under `most` 2^128, and `most` is at most 2 to its bits.
    Bound::Signed(128 + (u128::BITS - (most - 1).leading_zeros()))
}

// Output k's terms fused in a spectrum of `sum`'s words, and its coefficients that reach its
// working sum back from it: lo, mid and hi are as long, the plan's span or acc's limbs if fewer.
fn ntt_batch_output<const I: usize, const O: usize>(
    plan: &SpectrumPlan,
    spectra: &[Option<Spectrum>; I],
    slot: &[usize; I],
    shape: &BatchShape<I, O>,
    live: &BatchLive<I, O>,
    k: usize,
    sum: &mut [u64],
    [lo, mid, hi]: [&mut [u64]; 3],
) {
    let of = |i: usize| {
        spectra[slot[i]]
            .as_ref()
            .expect("a live term's input has a spectrum")
    };
    let mut fused = plan.zeroed(sum);
    let mut iter = batch_fused(shape, live, k);
    if let Some((a0, b0, neg0, rest0)) = iter.next() {
        let sign = |neg: bool| if neg { Sign::Minus } else { Sign::Plus };
        let first = (of(a0), of(b0), rest0, sign(neg0));
        let mut chunk = [first; 16];
        let mut count = 1usize;
        for (a, b, neg, rest) in iter {
            if count == chunk.len() {
                fused.mul_add_terms(&chunk);
                count = 0;
            }
            chunk[count] = (of(a), of(b), rest, sign(neg));
            count += 1;
        }
        fused.mul_add_terms(&chunk[..count]);
    }
    plan.invert(fused, lo, mid, hi)
        .expect("a plan on the CPU has no device to fault");
}

// An output's coefficients to its working sum (batch_finish's acc), in two's complement mod
// B^acc.len(). `lo`, `mid` and `hi` hold the coefficients that reach acc, each 192 bits in two's
// complement (a signed plan's `invert`). Their limbs are summed as a product's are, each
// coefficient a limb past the one before; a negative one's sign then runs on from its fourth
// limb, which is one borrow there. What passes acc's top is dropped.
fn ntt_batch_accumulate(lo: &[u64], mid: &[u64], hi: &[u64], acc: &mut [u64]) {
    let (low, high) = acc.split_at_mut(lo.len());
    low.copy_from_slice(lo);
    high.fill(0);
    for (from, limbs) in [(1, mid), (2, hi)] {
        if let Some(top) = acc.get_mut(from..) {
            let held = limbs.len().min(top.len());
            add_buf(top, &limbs[..held]);
        }
    }
    let mut borrow = false;
    for (j, limb) in acc.iter_mut().enumerate().skip(3) {
        let sign = hi.get(j - 3).map_or(0, |hi| hi >> 63);
        let (d, b1) = limb.overflowing_sub(sign);
        let (d, b2) = d.overflowing_sub(borrow as u64);
        (*limb, borrow) = (d, b1 | b2);
    }
}

#[cfg(feature = "gpu")]
fn ntt_batch_gpu<const I: usize, const O: usize>(
    ys: &[&[u64]; I],
    slot: &[usize; I],
    used: usize,
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    bound: Bound,
    t: &Tuning,
) -> Option<[bool; O]> {
    let span = shape.digits as usize;
    let plan = ntt_gpu_spectrum_plan(span, bound, t)?;
    let mut dev_in: Vec<DeviceStorage> = Vec::with_capacity(used);
    for _ in 0..used {
        dev_in.push(plan.device_storage().ok()?);
    }
    let mut dev_acc = plan.device_storage().ok()?;
    let mut spectra: [Option<Spectrum>; I] = core::array::from_fn(|_| None);
    for ((spec, store), i) in spectra.iter_mut().zip(&mut dev_in).zip(batch_read(slot)) {
        let s = plan.forward(ys[i], store);
        if s.error().is_some() {
            return None;
        }
        *spec = Some(s);
    }
    let of = |i: usize| {
        spectra[slot[i]]
            .as_ref()
            .expect("a live term's input has a spectrum")
    };
    let mut guard = DynScratch::acquire();
    let mut negs = [false; O];
    for k in 0..O {
        let Some(base) = shape.base[k] else {
            continue;
        };
        let moves = (base, shape.down[k]);
        let acc_len = batch_acc_len(outputs[k], moves);
        let reach = span.min(acc_len);
        let [lo, mid, hi, acc] = guard.get_splits([reach, reach, reach, acc_len]);
        let mut fused = plan.zeroed(&mut dev_acc);
        let mut terms = Vec::with_capacity(live.of(k).len());
        for (a, b, neg, rest) in batch_fused(shape, live, k) {
            let sign = if neg { Sign::Minus } else { Sign::Plus };
            terms.push((of(a), of(b), rest, sign));
        }
        fused.mul_add_terms(&terms);
        if plan.invert(fused, lo, mid, hi).is_err() {
            return None;
        }
        ntt_batch_accumulate(lo, mid, hi, acc);
        negs[k] = batch_finish(acc, outputs[k], moves);
    }
    Some(negs)
}

// The batch on the crate's spectra, for trimmed inputs and a sound shape with a live term: each
// output's sign. One plan of the span, each operand forward once, and each output's terms fused
// via `mul_add_terms` and inverted once. Uses GPU `SpectrumPlan::gpu32`/`gpu64` + `DeviceStorage`
// when `gpu` is enabled and `span` reaches `device_spec_from` (or explicit `t.device_from()`),
// falling back silently to CPU on `NoDevice`/`Device`. On CPU, runs inside one `plan.scope`.
#[cfg(feature = "std")]
fn ntt_batch_dyn<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    t: &Tuning,
    explicit: bool,
) -> [bool; O] {
    let (slot, used) = batch_slots(live);
    let mut copies = DynScratch::acquire();
    let bufs = copies.get_splits(batch_copy_lens(inputs, &slot, shape));
    let ys = batch_operands(inputs, bufs, &shape.pre);

    let span = shape.digits as usize;
    let bound = ntt_batch_bound(shape, live, &ys);
    #[cfg(feature = "gpu")]
    let gpu_negs = if ntt_want_gpu_spec(span, t, explicit) {
        ntt_batch_gpu(&ys, &slot, used, live, outputs, shape, bound, t)
    } else {
        None
    };
    #[cfg(not(feature = "gpu"))]
    let gpu_negs: Option<[bool; O]> = {
        let _ = explicit;
        None
    };
    let negs = match gpu_negs {
        Some(negs) => negs,
        None => {
            let plan = SpectrumPlan::cpu(span, bound, t)
                .expect("a sound batch is within the NTT's reach");
            let words = plan.spectrum_len();
            let ops = used + shape.outs();
            let pooled = {
                let wide =
                    t.wide().is_some_and(|w| span >= w) || span > SpectrumPlan::MAX_LEN32_FIVE;
                let (work, from) = match wide {
                    true => (words.saturating_mul(ops), t.pool_from64()),
                    false => (words.saturating_mul(2).saturating_mul(ops), t.pool_from()),
                };
                from.is_some_and(|from| work >= from)
            };
            let helpers = |tasks: usize| if pooled { tasks.saturating_sub(1) } else { 0 };
            let mut store = DynScratch::acquire();
            let store = store.get(used * words);
            let mut negs = [false; O];
            plan.scope(ops, |scoped| {
                let mut spectra: [Option<Spectrum>; I] = core::array::from_fn(|_| None);
                let forwards = spectra
                    .iter_mut()
                    .zip(store.chunks_exact_mut(words))
                    .zip(batch_read(&slot));
                each_task(helpers(used), forwards, |((spectrum, words), i), _| {
                    *spectrum = Some(scoped.forward(ys[i], words))
                });
                let spectra = &spectra;
                let tasks = outputs
                    .iter_mut()
                    .zip(&mut negs)
                    .zip(shape.base)
                    .enumerate()
                    .filter_map(|(k, ((out, neg), base))| {
                        base.map(|base| (k, base, &mut **out, neg))
                    });
                each_task(
                    helpers(shape.outs()),
                    tasks,
                    |(k, base, out, neg), guard| {
                        let moves = (base, shape.down[k]);
                        let acc_len = batch_acc_len(out, moves);
                        // A coefficient at or past acc's top adds nothing to it.
                        let reach = span.min(acc_len);
                        let [sum, lo, mid, hi, acc] =
                            guard.get_splits([words, reach, reach, reach, acc_len]);
                        let band = [&mut *lo, &mut *mid, &mut *hi];
                        ntt_batch_output(scoped, spectra, &slot, shape, live, k, sum, band);
                        ntt_batch_accumulate(lo, mid, hi, acc);
                        *neg = batch_finish(acc, out, moves);
                    },
                );
            });
            negs
        }
    };
    // Debug builds check each output by its residues mod the verifier's primes, as mul_dyn checks
    // an NTT product.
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

/// The dynamic NTT batch engine: [`fft_batch_mul`]'s contract on the NTT crate's spectra, exact,
/// with nothing to redo. It runs on the NTT while [`ntt_batch_sound`] holds, and term by term
/// otherwise (`mul_dyn`, `sqr_dyn`). Debug builds assert each NTT output against the residue
/// verifier, as `mul_dyn` does an NTT product.
#[cfg(feature = "std")]
pub fn ntt_batch_mul_dyn<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> [bool; O] {
    ntt_batch_mul_dyn_at(inputs, forms, outputs, BatchSplit::Solved, None).map(|(neg, _)| neg)
}

// ntt_batch_mul_dyn under a given split of the shifts (ntt_batch_shape_at) and, where `t` is
// given, an explicit tuning of the NTT (`pool_from` at Some(0): every transform and output a task
// on the pool; `utils::NTT_ONE`: none), with each output's route beside its sign, for the tests.
#[cfg(feature = "std")]
pub(crate) fn ntt_batch_mul_dyn_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    t: Option<&Tuning>,
) -> [(bool, BatchRoute); O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = ntt_shape(&inputs, &live, split);
    if shape.digits == 0 || !shape.sound {
        let signs = batch_terms_dyn(&inputs, forms, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    let explicit = t.is_some();
    let t = t.copied().unwrap_or_else(|| {
        let (_, used) = batch_slots(&live);
        let work = (shape.digits as usize)
            .saturating_mul((used + shape.outs()).max(3))
            / 3;
        ntt_tuning(work)
    });
    ntt_batch_dyn(&inputs, &live, &mut outputs, &shape, &t, explicit)
        .map(|neg| (neg, BatchRoute::Ntt))
}

// The static NTT batch's guards, by the crate's lines for a plan of a span within N: its twiddle
// tables (SLOPE / 2 words a coefficient), and a spectrum, one an input and one more for an
// output's terms. Beside them a call holds its inputs' copies (N limbs each), an output's
// coefficients (3 N) and its working sum (2 N).
const NTT_BATCH_TABLE_ROWS: usize = SpectrumPlan::TABLE_SLOPE32 / 2;
const NTT_BATCH_SPECTRUM_ROWS: usize = SpectrumPlan::SPECTRUM_SLOPE32 / 2;
const _: () = {
    assert!(SpectrumPlan::TABLE_SLOPE32 % 2 == 0 && SpectrumPlan::SPECTRUM_SLOPE32 % 2 == 0);
};
pub(crate) type NttBatchTables<const N: usize> =
    StaticScratch<N, NTT_BATCH_TABLE_ROWS, { SpectrumPlan::TABLE_EXTRA32 }>;
pub(crate) type NttBatchSpectrum<const N: usize> =
    StaticScratch<N, NTT_BATCH_SPECTRUM_ROWS, { SpectrumPlan::SPECTRUM_EXTRA32 }>;

// Whether the static NTT batch runs a shape, term by term otherwise: sound with a live term (its
// span is then within N, which its guards hold whatever the plan), an N that holds the working
// sum's spare limbs, and a span the 30-bit primes have a plan for under the widest sound bound
// (they do for any N a stack holds; asked all the same, as no N is turned away).
fn ntt_batch_static_runs<const N: usize, const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
) -> bool {
    let spare = 2 + batch_max_down(NTT_DIGITS.width) / 64;
    shape.digits != 0
        && shape.sound
        && N >= spare
        && SpectrumPlan::table_len32(shape.digits as usize, NTT_BATCH_WIDEST).is_ok()
}

// The batch on the crate's spectra on stack scratch, for trimmed inputs, outputs within N and a
// shape ntt_batch_static_runs takes: each output's sign. ntt_batch_dyn with its stages in turn on
// the thread it is called on (ntt_off_pool), the plan's tables built in its guard for this one
// call (`SpectrumPlan::cpu32_in`). A frame of its own, so a dispatcher that goes term by term
// doesn't hold, or probe, these guards.
#[inline(never)]
fn ntt_batch_static<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    out_lens: &[usize; O],
    t: &Tuning,
) -> [bool; O] {
    let (slot, _) = batch_slots(live);
    // A copy is within N: an input a term reads is no longer than the span, which is.
    let mut copies = StaticScratch::<N, I>::new();
    // SAFETY: batch_operands writes a copy whole.
    let mut left = unsafe { copies.rows() }.into_iter();
    let bufs = batch_copy_lens(inputs, &slot, shape).map(|len| &mut left.next().unwrap()[..len]);
    let ys = batch_operands(inputs, bufs, &shape.pre);

    let span = shape.digits as usize;
    let bound = ntt_batch_bound(shape, live, &ys);
    let found = "ntt_batch_static_runs found a plan under a wider bound";
    let (table_len, words) = SpectrumPlan::lens32(span, bound).expect(found);

    let (mut tables, mut sum) = (NttBatchTables::<N>::new(), NttBatchSpectrum::<N>::new());
    // SAFETY: a guard is uninitialised limbs, and so is an array of them.
    let mut stores: [NttBatchSpectrum<N>; I] = unsafe { MaybeUninit::uninit().assume_init() };
    // The working sum is up to four limbs longer than an output, which two rows hold from N = 4.
    let (mut band, mut acc) = (StaticScratch::<N, 3>::new(), StaticScratch::<N, 2>::new());
    // SAFETY: the plan builds its tables before a call reads them; a forward transform writes its
    // spectrum whole and an output's first term its sum; the coefficients are written by the
    // plan's way back and the working sum by ntt_batch_accumulate.
    let tables = unsafe { tables.get(table_len) };
    let mut negs = [false; O];
    let plan = SpectrumPlan::cpu32_in(span, bound, tables, &ntt_off_pool(t)).expect(found);
    debug_assert_eq!(plan.spectrum_len(), words);
    let mut spectra: [Option<Spectrum>; I] = core::array::from_fn(|_| None);
    for ((spectrum, store), i) in spectra.iter_mut().zip(&mut stores).zip(batch_read(&slot)) {
        *spectrum = Some(plan.forward(ys[i], unsafe { store.get(words) }));
    }
    for k in 0..O {
        let Some(base) = shape.base[k] else {
            continue;
        };
        // Past what its form can reach, an output is zero.
        let (out, tail) = outputs[k].split_at_mut(out_lens[k]);
        tail.fill(0);
        let moves = (base, shape.down[k]);
        let acc_len = batch_acc_len(out, moves);
        let reach = span.min(acc_len);
        let sum = unsafe { sum.get(words) };
        let [lo, mid, hi] = unsafe { band.get_splits([reach; 3]) };
        let acc = unsafe { acc.get(acc_len) };
        let limbs = [&mut *lo, &mut *mid, &mut *hi];
        ntt_batch_output(&plan, &spectra, &slot, shape, live, k, sum, limbs);
        ntt_batch_accumulate(lo, mid, hi, acc);
        negs[k] = batch_finish(acc, out, moves);
    }
    negs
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
    let split = BatchSplit::Solved;
    let done = ntt_batch_mul_static_at::<N, I, O>(inputs, forms, outputs, split, None)?;
    Ok(done.map(|(neg, _)| neg))
}

// ntt_batch_mul_static under a given split of the shifts and, where `t` is given, an explicit
// tuning of the NTT (off the pool whatever it holds), with each output's route beside its sign,
// for the tests.
pub(crate) fn ntt_batch_mul_static_at<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    t: Option<&Tuning>,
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
    if !ntt_batch_static_runs::<N, I, O>(&shape) {
        let signs = batch_terms_static::<N, I, O>(&inputs, forms, &mut outputs, &[true; O]);
        return Ok(signs.map(|neg| (neg, BatchRoute::Terms)));
    }
    batch_clear_empty(&mut outputs, &shape);
    let t = t.copied().unwrap_or_else(ntt_tuning_static);
    let signs = ntt_batch_static::<N, I, O>(&inputs, &live, &mut outputs, &shape, &out_lens, &t);
    Ok(signs.map(|neg| (neg, BatchRoute::Ntt)))
}

/// Static (`no_std`) batch pick network's inputs (`batch_static_pick.net`), in groups.
pub const BATCH_STATIC_NET_INPUTS: [&str; 16] = [
    "longest",
    "shortest",
    "mean", // size
    "inputs",
    "outputs",
    "terms",
    "products", // counts
    "fft_can",
    "fft_digits",
    "fft_octave",
    "fft_shifted", // fft
    "ntt_can",
    "ntt_digits",
    "ntt_octave",
    "ntt_shifted", // ntt
    "shift",       // shift
];
pub const BATCH_STATIC_NET_GROUPS: [(&str, usize); 5] = [
    ("size", 3),
    ("counts", 4),
    ("fft", 4),
    ("ntt", 4),
    ("shift", 1),
];
pub(crate) const BATCH_STATIC_NET_IN: usize = BATCH_STATIC_NET_INPUTS.len();
pub(crate) const BATCH_STATIC_NET_HIDDEN: usize = 32;
pub(crate) const BATCH_STATIC_NET_OUT: usize = 4;

/// Everything `batch_mul_static`'s dispatcher reads, once per call (pure `core`).
#[derive(Debug, Clone, Copy)]
pub struct BatchStaticKnobs<'a> {
    pub terms_to: usize,
    pub net: &'a [f32],
}

impl BatchStaticKnobs<'static> {
    pub fn read() -> Self {
        BatchStaticKnobs {
            terms_to: k::batch::static_terms_to(),
            net: k::batch_static_pick::net(),
        }
    }
}

/// What the static batch dispatcher chooses for a multi-product component (`no_std`-clean).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BatchStaticPick<const I: usize, const O: usize> {
    Terms,
    Fft(BatchShape<I, O>),
    Ntt(BatchShape<I, O>),
}

struct BatchStaticWays<const I: usize, const O: usize> {
    longest: usize,
    used: usize,
    outs: usize,
    count: usize,
    products: usize,
    floored: bool,
    fft: Option<(BatchShape<I, O>, BatchCounts)>,
    ntt: Option<(BatchShape<I, O>, BatchCounts)>,
}

impl<const I: usize, const O: usize> BatchStaticWays<I, O> {
    fn can(&self) -> [bool; 3] {
        [true, self.fft.is_some(), self.ntt.is_some()]
    }
}

fn batch_static_ways<const N: usize, const I: usize, const O: usize>(
    tops: &[u64; I],
    live: &BatchLive<I, O>,
    kn: &BatchStaticKnobs,
) -> BatchStaticWays<I, O> {
    let (mut read, mut count, mut outs) = ([false; I], 0, 0);
    for k in 0..O {
        let of = live.of(k);
        (count, outs) = (count + of.len(), outs + !of.is_empty() as usize);
        for &(a, b, _) in of {
            (read[a], read[b]) = (true, true);
        }
    }
    let longest = (0..I)
        .filter(|&i| read[i])
        .map(|i| live.lens[i])
        .max()
        .unwrap_or(0);
    let used = read.iter().filter(|&&r| r).count();
    let floored = longest <= kn.terms_to;
    let mut ways = BatchStaticWays {
        longest,
        used,
        outs,
        count,
        products: 0,
        floored,
        fft: None,
        ntt: None,
    };
    if floored {
        return ways;
    }
    ways.products = batch_pairs(live).1;
    let fft = fft_shape_tops(tops, live, BatchSplit::Solved, (4 * N) as u64);
    if fft_batch_static_runs::<N, I, O>(&fft) {
        ways.fft = Some((fft, BatchCounts::of(&fft, live, used, &FFT_DIGITS)));
    }
    let ntt = batch_shape_tops(&NTT_DIGITS, tops, live, BatchSplit::Solved, N as u64);
    if ntt_batch_static_runs::<N, I, O>(&ntt) {
        ways.ntt = Some((ntt, BatchCounts::of(&ntt, live, used, &NTT_DIGITS)));
    }
    ways
}

fn batch_static_net_inputs<const I: usize, const O: usize>(
    ways: &BatchStaticWays<I, O>,
    live: &BatchLive<I, O>,
) -> [f32; BATCH_STATIC_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let mut x = [0.0f32; BATCH_STATIC_NET_IN];
    let (mut read, mut shift) = ([false; I], 0u64);
    for k in 0..O {
        for &(a, b, c) in live.of(k) {
            (read[a], read[b], shift) = (true, true, shift.max(c.sh));
        }
    }
    let (mut n, mut sum, mut shortest) = (0, 0usize, usize::MAX);
    for i in (0..I).filter(|&i| read[i]) {
        (n, sum, shortest) = (n + 1, sum + live.lens[i], shortest.min(live.lens[i]));
    }
    let size = |v: usize| plog2(v.max(1) as u64);
    x[0..3].copy_from_slice(&[size(ways.longest), size(shortest), size(sum / n.max(1))]);
    x[3..7].copy_from_slice(&[
        ways.used as f32,
        ways.outs as f32,
        ways.count as f32,
        ways.products as f32,
    ]);
    if let Some((fft, counts)) = &ways.fft {
        x[7..11].copy_from_slice(&[
            1.0,
            plog2(fft.digits),
            octave(fft.digits),
            counts.shifted as f32,
        ]);
    }
    if let Some((ntt, counts)) = &ways.ntt {
        x[11..15].copy_from_slice(&[
            1.0,
            plog2(ntt.digits),
            octave(ntt.digits),
            counts.shifted as f32,
        ]);
    }
    x[15] = plog2((shift / 64) + 1);
    x
}

fn batch_static_pick<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    kn: &BatchStaticKnobs,
) -> BatchStaticPick<I, O> {
    let ways = batch_static_ways::<N, I, O>(&batch_tops(inputs, &live.lens), live, kn);
    if ways.floored || (ways.fft.is_none() && ways.ntt.is_none()) {
        return BatchStaticPick::Terms;
    }
    let x = batch_static_net_inputs(&ways, live);
    match (
        crate::utils::net::pick::<
            BATCH_STATIC_NET_IN,
            BATCH_STATIC_NET_HIDDEN,
            BATCH_STATIC_NET_OUT,
            3,
        >(kn.net, &x, ways.can()),
        &ways.fft,
        &ways.ntt,
    ) {
        (1, Some((fft, _)), _) => BatchStaticPick::Fft(*fft),
        (2, _, Some((ntt, _))) => BatchStaticPick::Ntt(*ntt),
        _ => BatchStaticPick::Terms,
    }
}

/// Static batch choice for a single-component batch at explicit knobs (pure `core`).
#[doc(hidden)]
pub fn batch_static_pick_at<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    kn: &BatchStaticKnobs,
) -> BatchStaticPick<I, O> {
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    batch_static_pick::<N, I, O>(&inputs, &live, kn)
}

/// The static batch entry: [`batch_mul_dyn`] in buffers of N limbs, for inputs and outputs of at
/// most N limbs. Returns `CapacityError { min_n }` before touching an output when one's
/// [`batch_out_lens`] limbs are more than N. A single product goes to `mul_static` or
/// `sqr_static`; any other group is picked by `batch_static_pick.net` (past `batch.static_terms_to`)
/// among term by term, shared FFT, and shared NTT.
pub fn batch_mul_static<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> Result<[bool; O], CapacityError> {
    let done = batch_mul_static_at::<N, I, O>(inputs, forms, outputs, &BatchStaticKnobs::read())?;
    Ok(done.map(|(neg, _)| neg))
}

// batch_mul_static at explicit knobs, with each output's route beside its sign.
pub(crate) fn batch_mul_static_at<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    kn: &BatchStaticKnobs,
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
        let ran = match batch_static_pick::<N, I, O>(&inputs, part, kn) {
            BatchStaticPick::Fft(shape) => {
                let t = fft_tuning_static();
                fft_batch_static::<N, I, O>(&inputs, forms, part, &mut outputs, &shape, &out_lens, &t, true)
            }
            BatchStaticPick::Ntt(shape) => {
                let t = ntt_tuning_static();
                ntt_batch_static::<N, I, O>(&inputs, part, &mut outputs, &shape, &out_lens, &t)
                    .map(|neg| (neg, BatchRoute::Ntt))
            }
            BatchStaticPick::Terms => batch_terms_static::<N, I, O>(&inputs, forms, &mut outputs, &member)
                .map(|neg| (neg, BatchRoute::Terms)),
        };
        for k in (0..O).filter(|&k| member[k]) {
            done[k] = ran[k];
        }
    }
    Ok(done)
}

#[cfg(all(feature = "std", any(test, feature = "tune")))]
#[derive(Debug, Clone)]
pub(crate) struct BatchStaticFacts {
    pub x: Vec<f32>,
    pub can: [bool; 3],
    pub floored: bool,
    pub longest: usize,
}

#[cfg(all(feature = "std", any(test, feature = "tune")))]
impl BatchStaticFacts {
    pub fn net_pick(&self, net: &[f32]) -> usize {
        let x: [f32; BATCH_STATIC_NET_IN] = self.x.as_slice().try_into().expect("static batch inputs");
        crate::utils::net::pick::<
            BATCH_STATIC_NET_IN,
            BATCH_STATIC_NET_HIDDEN,
            BATCH_STATIC_NET_OUT,
            3,
        >(net, &x, self.can)
    }
}

#[cfg(all(feature = "std", any(test, feature = "tune")))]
pub(crate) fn batch_static_facts_at<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    kn: &BatchStaticKnobs,
) -> Vec<BatchStaticFacts> {
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let group = batch_components(&live);
    let mut all = Vec::new();
    for c in 0..I {
        let Some((member, _, single)) = batch_group(&live, &group, c) else {
            continue;
        };
        if single {
            continue;
        }
        let part = &*live.only(&member);
        let ways = batch_static_ways::<N, I, O>(&batch_tops(&inputs, &part.lens), part, kn);
        let floored = ways.floored;
        let x = if floored {
            Vec::new()
        } else {
            batch_static_net_inputs(&ways, part).to_vec()
        };
        all.push(BatchStaticFacts {
            x,
            can: ways.can(),
            floored,
            longest: ways.longest,
        });
    }
    all
}

/// Everything the dynamic batch dispatcher reads, once a call: the high products' window
/// cutoffs (a guarded product's guard limbs are term by term's passes), its engines' calm pool
/// ceilings, its floors and its 4-way network.
#[derive(Debug, Clone, Copy)]
pub struct BatchKnobs<'a> {
    /// `mul.dyn_partial_mul` and `mul.dyn_partial_sqr`: a window past it is a guarded product.
    pub partial: (usize, usize),
    /// The engines' calm ceilings: `fft_calm_points()` (complex points) and `ntt_calm()`
    /// (coefficients) below which neither engine reaches rayon's pool.
    pub par: (usize, usize),
    /// `batch.terms_to`: the floor under which a component goes term by term undecided
    /// (batch_terms_at).
    pub terms_to: usize,
    /// `batch.sparse_to`: that floor for a component with at most half as many terms as
    /// transforms.
    pub sparse_to: usize,
    /// `batch_pick.net`: the 4-way network that picks a component's way past the floors.
    pub net: &'a [f32],
}

/// What a component's shape gives its transform: the inputs transformed, the outputs, the terms,
/// and the terms shifted by whole digits.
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

    /// The transforms handed to the pool when the stages run side by side (`batch_handed`).
    pub fn handed(&self) -> usize {
        batch_handed(self.used, self.outs)
    }
}

impl BatchKnobs<'static> {
    pub fn read() -> Self {
        BatchKnobs {
            partial: (k::mul::dyn_partial_mul(), k::mul::dyn_partial_sqr()),
            par: (fft_calm_points(), ntt_calm()),
            terms_to: k::batch::terms_to(),
            sparse_to: k::batch::sparse_to(),
            net: k::batch_pick::net(),
        }
    }
}

impl BatchKnobs<'_> {
    // Term by term's work as the network counts it, for the outputs `which` selects, each
    // computed from its limb `floor` up (batch_terms): the limbs of the passes at whole-limb
    // shifts and at shifts with bits, the distinct products, and the call. A pass covers the
    // limbs its output reads; the output a product is made in (batch_direct) has none. A guarded
    // high product's guard limbs are counted with the passes that have bits.
    #[cfg(feature = "std")]
    pub(crate) fn terms_counts_of<const I: usize, const O: usize>(
        &self,
        forms: &[Form<I>; O],
        lens: &[usize; I],
        which: &[bool; O],
        floor: &[usize; O],
    ) -> [f64; 4] {
        let (mut passes, mut fresh) = ([0.0; 4], *which);
        for a in (0..I).filter(|&a| lens[a] != 0) {
            for b in (a..I).filter(|&b| lens[b] != 0) {
                let full = lens[a] + lens[b];
                let Some((uses, from)) = batch_uses(forms, (a, b), full, which, floor) else {
                    continue;
                };
                passes[1] += self.guards(a == b, (lens[a], lens[b]), from);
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
        passes
    }

    // The guard limbs of an la x lb product (a square of la limbs where `square`) read from its
    // limb `from` up: a guarded high product's (`hi_alg`), none for a product in full or a
    // schoolbook window.
    #[cfg(feature = "std")]
    fn guards(&self, square: bool, (la, lb): (usize, usize), from: usize) -> f64 {
        if from == 0 {
            return 0.0;
        }
        if square {
            let window = (2 * la - 1).saturating_sub(from);
            return match hi_alg(2 * la - 1, window, self.partial.1) {
                HiAlg::Guarded => {
                    (2 * (la - la.min(window)).min(HI_MUL_GUARD_LIMBS) * la.min(window)) as f64
                }
                _ => 0.0,
            };
        }
        let (l, s) = if la >= lb { (la, lb) } else { (lb, la) };
        let window = (l + s - 1).saturating_sub(from);
        match hi_alg(l + s - 1, window, self.partial.0) {
            HiAlg::Guarded => {
                let (lc, sc) = (l.min(window), s.min(window));
                ((l - lc).min(HI_MUL_GUARD_LIMBS) * sc + (s - sc).min(HI_MUL_GUARD_LIMBS) * lc)
                    as f64
            }
            _ => 0.0,
        }
    }
}

/// A shape's transform on the FFT: its points (m, half its digits) and the batch's counts.
#[cfg(feature = "std")]
pub fn batch_fft_counts<const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
    forms: &[Form<I>; O],
    lens: &[usize; I],
) -> (usize, BatchCounts) {
    let (m, live) = (
        find_fft_size(shape.digits as usize) / 2,
        BatchLive::new(forms, lens),
    );
    (
        m,
        BatchCounts::of(shape, &live, batch_slots(&live).1, &FFT_DIGITS),
    )
}

/// What the dynamic dispatcher does with a component that isn't one product, and the shape its
/// transform runs under. `Apart` is the FFT with each of the component's products on an inverse
/// transform of its own, which term by term's sums then add up.
#[cfg(feature = "std")]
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
#[cfg(feature = "std")]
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
    batch_pick(
        &cut_inputs,
        &win.forms,
        &[true; O],
        &cut_live,
        kn,
        &win.floor,
    )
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
    (terms <= transforms && longest <= terms_to)
        || (2 * terms <= transforms && longest <= sparse_to)
}

// batch_pick_at for the outputs `which` selects of a batch whose inputs are trimmed, `live`
// holding their live terms and no others': a component's. `floor` is the limb each output is
// computed from, term by term (BatchWindows).
#[cfg(feature = "std")]
fn batch_pick<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    kn: &BatchKnobs,
    floor: &[usize; O],
) -> BatchPick<I, O> {
    let ways = batch_ways(
        &batch_tops(inputs, &live.lens),
        forms,
        which,
        live,
        kn,
        floor,
    );
    if ways.floored {
        return BatchPick::Terms;
    }
    let x = batch_net_inputs(&ways, live, floor, kn, pool_width);
    match (
        crate::utils::net::pick::<BATCH_NET_IN, BATCH_NET_HIDDEN, BATCH_NET_OUT, 4>(
            kn.net,
            &x,
            ways.can(),
        ),
        &ways.fft,
        &ways.ntt,
        &ways.apart,
    ) {
        (1, Some((fft, _)), _, _) => BatchPick::Fft(*fft),
        (2, _, Some((ntt, _)), _) => BatchPick::Ntt(*ntt),
        (3, _, _, Some((apart, _, _))) => BatchPick::Apart(*apart),
        _ => BatchPick::Terms,
    }
}

// What a component's ways need, worked out once: its counts as the floors read them, and past the
// floors term by term's counts and the shapes of shared FFT, shared NTT, and products apart.
#[cfg(feature = "std")]
struct BatchWays<const I: usize, const O: usize> {
    longest: usize,
    used: usize,
    outs: usize,
    count: usize,
    floored: bool,
    // Term by term's passes and products (terms_counts_of).
    terms: [f64; 4],
    // Shared FFT and its counts.
    fft: Option<(BatchShape<I, O>, BatchCounts)>,
    // Shared NTT and its counts.
    ntt: Option<(BatchShape<I, O>, BatchCounts)>,
    // Products apart: its shape, the distinct products made and their limbs.
    apart: Option<(BatchShape<I, O>, usize, usize)>,
}

#[cfg(feature = "std")]
impl<const I: usize, const O: usize> BatchWays<I, O> {
    // The four ways that can run: Terms, FftShared, NttShared, Apart.
    fn can(&self) -> [bool; 4] {
        [true, self.fft.is_some(), self.ntt.is_some(), self.apart.is_some()]
    }
}

#[cfg(feature = "std")]
fn batch_ways<const I: usize, const O: usize>(
    tops: &[u64; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    kn: &BatchKnobs,
    floor: &[usize; O],
) -> BatchWays<I, O> {
    let (mut read, mut count, mut outs) = ([false; I], 0, 0);
    for k in 0..O {
        let of = live.of(k);
        (count, outs) = (count + of.len(), outs + !of.is_empty() as usize);
        for &(a, b, _) in of {
            (read[a], read[b]) = (true, true);
        }
    }
    let longest = (0..I)
        .filter(|&i| read[i])
        .map(|i| live.lens[i])
        .max()
        .unwrap_or(0);
    let used = read.iter().filter(|&&read| read).count();
    let floored = batch_terms_at(longest, count, used + outs, (kn.terms_to, kn.sparse_to));
    let mut ways = BatchWays {
        longest,
        used,
        outs,
        count,
        floored,
        terms: [0.0; 4],
        fft: None,
        ntt: None,
        apart: None,
    };
    if floored {
        return ways;
    }
    ways.terms = kn.terms_counts_of(forms, &live.lens, which, floor);
    let fft = fft_shape_tops(tops, live, BatchSplit::Solved, FFT_BATCH_MAX_DIGITS);
    if fft.sound {
        ways.fft = Some((fft, BatchCounts::of(&fft, live, used, &FFT_DIGITS)));
    }
    let ntt = batch_shape_tops(
        &NTT_DIGITS,
        tops,
        live,
        BatchSplit::Solved,
        NTT_BATCH_MAX_SIZE,
    );
    if ntt.sound {
        ways.ntt = Some((ntt, BatchCounts::of(&ntt, live, used, &NTT_DIGITS)));
    }
    if count > outs && (0..O).all(|k| !which[k] || floor[k] == 0) {
        let apart = fft_shape_apart(tops, live);
        if apart.sound {
            let (_, made, limbs) = batch_pairs(live);
            ways.apart = Some((apart, made, limbs));
        }
    }
    ways
}

/// The dynamic batch's 4-way pick network's inputs (`batch_pick.net`), in groups.
#[cfg(feature = "std")]
pub const BATCH_NET_INPUTS: [&str; 24] = [
    "longest",
    "shortest",
    "mean", // size
    "inputs",
    "outputs",
    "terms",
    "products", // counts
    "pass_whole",
    "pass_bits", // passes
    "fft_can",
    "fft_digits",
    "fft_octave",
    "fft_shifted", // fft
    "ntt_can",
    "ntt_digits",
    "ntt_octave",
    "ntt_shifted", // ntt
    "apart",
    "apart_digits",
    "apart_octave", // apart
    "windowed",
    "floor",   // window
    "shift",   // shift
    "threads", // pool
];
#[cfg(feature = "std")]
pub const BATCH_NET_GROUPS: [(&str, usize); 9] = [
    ("size", 3),
    ("counts", 4),
    ("passes", 2),
    ("fft", 4),
    ("ntt", 4),
    ("apart", 3),
    ("window", 2),
    ("shift", 1),
    ("pool", 1),
];
#[cfg(feature = "std")]
const BATCH_NET_IN: usize = BATCH_NET_INPUTS.len();
#[cfg(feature = "std")]
const BATCH_NET_HIDDEN: usize = crate::tuning::schema::BATCH_NET.1 as usize;
#[cfg(feature = "std")]
const BATCH_NET_OUT: usize = crate::tuning::schema::BATCH_NET.2 as usize;
#[cfg(feature = "std")]
const _: () = assert!(BATCH_NET_IN == crate::tuning::schema::BATCH_NET.0 as usize);

// Whether any way of the component can reach rayon's pool: FFT complex points past
// `fft_calm_points()`, or NTT coefficients or product span past `ntt_calm()`. Only then is the
// pool width queried, so small batches never initialize rayon's global pool.
#[cfg(feature = "std")]
fn batch_net_pool<const I: usize, const O: usize>(ways: &BatchWays<I, O>, kn: &BatchKnobs) -> bool {
    let fft_par = ways
        .fft
        .as_ref()
        .is_some_and(|(s, _)| (s.digits as usize / 2) >= kn.par.0);
    let ntt_par = ways
        .ntt
        .as_ref()
        .is_some_and(|(s, _)| s.digits as usize > kn.par.1);
    let apart_par = ways
        .apart
        .as_ref()
        .is_some_and(|(s, _, _)| (s.digits as usize / 2) >= kn.par.0);
    fft_par
        || ntt_par
        || apart_par
        || 4usize.saturating_mul(ways.longest) >= kn.par.0
        || 2usize.saturating_mul(ways.longest) > kn.par.1
}

// The 4-way network's inputs for a component (`BATCH_NET_INPUTS`), `threads` asked only where
// the pool can matter (`batch_net_pool`).
#[cfg(feature = "std")]
fn batch_net_inputs<const I: usize, const O: usize>(
    ways: &BatchWays<I, O>,
    live: &BatchLive<I, O>,
    floor: &[usize; O],
    kn: &BatchKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; BATCH_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let mut x = [0.0f32; BATCH_NET_IN];
    let (mut read, mut shift) = ([false; I], 0u64);
    for k in 0..O {
        for &(a, b, c) in live.of(k) {
            (read[a], read[b], shift) = (true, true, shift.max(c.sh));
        }
    }
    let (mut n, mut sum, mut shortest) = (0, 0usize, usize::MAX);
    for i in (0..I).filter(|&i| read[i]) {
        (n, sum, shortest) = (n + 1, sum + live.lens[i], shortest.min(live.lens[i]));
    }
    let size = |v: usize| plog2(v.max(1) as u64);
    let more = |v: f64| plog2(v as u64 + 1);
    x[0..3].copy_from_slice(&[size(ways.longest), size(shortest), size(sum / n.max(1))]);
    x[3..7].copy_from_slice(&[
        ways.used as f32,
        ways.outs as f32,
        ways.count as f32,
        ways.terms[2] as f32,
    ]);
    x[7..9].copy_from_slice(&[more(ways.terms[0]), more(ways.terms[1])]);
    if let Some((fft, counts)) = &ways.fft {
        x[9..13].copy_from_slice(&[
            1.0,
            plog2(fft.digits),
            octave(fft.digits),
            counts.shifted as f32,
        ]);
    }
    if let Some((ntt, counts)) = &ways.ntt {
        x[13..17].copy_from_slice(&[
            1.0,
            plog2(ntt.digits),
            octave(ntt.digits),
            counts.shifted as f32,
        ]);
    }
    if let Some((apart, _, _)) = &ways.apart {
        x[17..20].copy_from_slice(&[1.0, plog2(apart.digits), octave(apart.digits)]);
    }
    let low = floor.iter().copied().max().unwrap_or(0);
    x[20..23].copy_from_slice(&[
        (low > 0) as u8 as f32,
        more(low as f64),
        more(shift as f64 / 64.0),
    ]);
    x[BATCH_NET_IN - 1] = if batch_net_pool(ways, kn) {
        plog2(threads() as u64)
    } else {
        0.0
    };
    x
}

/// What the dynamic dispatcher reads of a component past its floors: the 4-way batch network's
/// inputs and ways, which its tuner trains on. For tests and tune builds only.
#[cfg(any(test, feature = "tune"))]
#[derive(Debug, Clone)]
pub(crate) struct BatchFacts {
    /// The network's inputs with one thread's count (`BATCH_NET_INPUTS`).
    pub x: Vec<f32>,
    /// Whether the pool can matter, and the thread count is read (`batch_net_pool`).
    pub pool: bool,
    /// The four ways that can run: Terms, FftShared, NttShared, Apart.
    pub can: [bool; 4],
    /// Within a floor: term by term, unpriced, and nothing else is set.
    pub floored: bool,
    /// The longest input the component reads.
    pub longest: usize,
}

#[cfg(any(test, feature = "tune"))]
impl BatchFacts {
    /// The network's pick on a pool of `threads`.
    #[cfg(feature = "std")]
    pub fn net_pick(&self, net: &[f32], threads: usize) -> usize {
        let mut x: [f32; BATCH_NET_IN] =
            self.x.as_slice().try_into().expect("the network's inputs");
        if self.pool {
            x[BATCH_NET_IN - 1] = crate::utils::net::plog2(threads as u64);
        }
        crate::utils::net::pick::<BATCH_NET_IN, BATCH_NET_HIDDEN, BATCH_NET_OUT, 4>(
            net, &x, self.can,
        )
    }
}

/// `batch_pick_at`'s components at explicit knobs, each that isn't one product with what its
/// decision reads (`batch_ways`, which the dispatcher reads too), on the cut inputs under windows.
#[cfg(feature = "std")]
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

#[cfg(feature = "std")]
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
        let ways = batch_ways(
            &batch_tops(inputs, &part.lens),
            forms,
            &member,
            part,
            kn,
            floor,
        );
        let floored = ways.floored;
        let x = if floored {
            Vec::new()
        } else {
            batch_net_inputs(&ways, part, floor, kn, || 1).to_vec()
        };
        all.push(BatchFacts {
            x,
            pool: !floored && batch_net_pool(&ways, kn),
            can: ways.can(),
            floored,
            longest: ways.longest,
        });
    }
    all
}
