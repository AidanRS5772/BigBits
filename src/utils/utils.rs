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
    lhs[..n] == rhs[..n] && lhs[n..].iter().all(|&x| x == 0) && rhs[n..].iter().all(|&x| x == 0)
}

pub fn cmp_buf(lhs: &[u64], rhs: &[u64]) -> core::cmp::Ordering {
    let n = lhs.len().min(rhs.len());
    if lhs[n..].iter().any(|&x| x != 0) {
        return core::cmp::Ordering::Greater;
    }
    if rhs[n..].iter().any(|&x| x != 0) {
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

#[inline]
pub fn add_buf(lhs: &mut [u64], rhs: &[u64]) -> bool {
    let (lhs_len, rhs_len) = (lhs.len(), rhs.len());
    assert!(lhs_len >= rhs_len, "lhs must be longer then rhs");
    if rhs_len == 0 {
        return false;
    }
    let lp = lhs.as_mut_ptr();
    unsafe {
        let c = add_asm(lp, lp, rhs.as_ptr(), rhs_len);
        if c && lhs_len > rhs_len {
            carry_asm::<true>(lp.add(rhs_len), lhs_len - rhs_len)
        } else {
            c
        }
    }
}

#[inline]
pub fn sub_buf(lhs: &mut [u64], rhs: &[u64]) -> bool {
    let (lhs_len, rhs_len) = (lhs.len(), rhs.len());
    assert!(lhs_len >= rhs_len, "lhs must be longer then rhs");
    if rhs_len == 0 {
        return false;
    }
    let lp = lhs.as_mut_ptr();
    unsafe {
        let c = sub_asm(lp, lp, rhs.as_ptr(), rhs_len);
        if c && lhs_len > rhs_len {
            carry_asm::<false>(lp.add(rhs_len), lhs_len - rhs_len)
        } else {
            c
        }
    }
}

#[inline]
pub fn inc_buf(buf: &mut [u64]) -> bool {
    if buf.is_empty() {
        return true;
    }
    unsafe { carry_asm::<true>(buf.as_mut_ptr(), buf.len()) }
}

#[inline]
pub fn dec_buf(buf: &mut [u64]) -> bool {
    if buf.is_empty() {
        return true;
    }
    unsafe { carry_asm::<false>(buf.as_mut_ptr(), buf.len()) }
}

#[inline]
pub fn add_prim(buf: &mut [u64], prim: u64) -> bool {
    if prim == 0 {
        return false;
    }
    if buf.is_empty() {
        return true;
    }
    let (res, c) = buf[0].overflowing_add(prim);
    buf[0] = res;
    if c && buf.len() > 1 {
        unsafe { carry_asm::<true>(buf.as_mut_ptr().add(1), buf.len() - 1) }
    } else {
        c
    }
}

#[inline]
pub fn sub_prim(buf: &mut [u64], prim: u64) -> bool {
    if prim == 0 {
        return false;
    }
    if buf.is_empty() {
        return true;
    }
    let (res, c) = buf[0].overflowing_sub(prim);
    buf[0] = res;
    if c && buf.len() > 1 {
        unsafe { carry_asm::<false>(buf.as_mut_ptr().add(1), buf.len() - 1) }
    } else {
        c
    }
}

// The row kernels behind Rows (mod.rs), shared by mul_buf, sqr_buf and the high products
// (mul.rs), Knuth's division (div.rs), add_mul and sub_mul below, and the tuner.

// Rows (mod.rs) for mul_buf and its kin; callers check out.len() >= l.len() once per
// product. mulx/adcx/adox rows, run inside rows_dispatch!'s bmi2/adx copies.
// Each 8-limb block uses macro-fused `dec rcx; jnz` by folding the OF chain into the fresh
// high product word (clearing OF while preserving CF across `dec rcx`).

#[cfg(all(not(miri), target_arch = "x86_64"))]
macro_rules! adx_row4_impl {
    (add, $a:expr, $b:expr, $out:expr, $init:expr) => {
        adx_row4_impl!(@body "adox {w0}, [{o}]", "adox {w1}, [{o} + 8]", "adox {w2}, [{o} + 16]", "adox {w3}, [{o} + 24]", $a, $b, $out, $init)
    };
    (set, $a:expr, $b:expr, $out:expr, $init:expr) => {
        adx_row4_impl!(@body "", "", "", "", $a, $b, $out, $init)
    };
    (@body $rd0:literal, $rd1:literal, $rd2:literal, $rd3:literal, $a:expr, $b:expr, $out:expr, $init:expr) => {{
        debug_assert!($out.len() >= $a.len());
        let (len, a, b, out) = ($a.len(), $a.as_ptr(), $b.as_ptr(), $out.as_mut_ptr());
        let (mut w0, mut w1, mut w2, mut w3) = ($init[0], $init[1], $init[2], $init[3]);
        asm!(
            "xor {z:e}, {z:e}",
            "test rcx, rcx",                        // CF = OF = 0
            "jz 3f",
            ".p2align 4",
            "2:",
            // Step 0: (w0, w1, w2, w3) -> (w1, w2, w3, w0)
            "mov rdx, [{a}]",
            $rd0,
            "mulx {hi}, {lo}, [{b}]",
            "adcx {w0}, {lo}",
            "mov [{o}], {w0}",
            "adox {w1}, {hi}",
            "mulx {hi}, {lo}, [{b} + 8]",
            "adcx {w1}, {lo}",
            "adox {w2}, {hi}",
            "mulx {hi}, {lo}, [{b} + 16]",
            "adcx {w2}, {lo}",
            "adox {w3}, {hi}",
            "mulx {w0}, {lo}, [{b} + 24]",
            "adcx {w3}, {lo}",
            "adox {w0}, {z}",
            "adcx {w0}, {z}",
            // Step 1: (w1, w2, w3, w0) -> (w2, w3, w0, w1)
            "mov rdx, [{a} + 8]",
            $rd1,
            "mulx {hi}, {lo}, [{b}]",
            "adcx {w1}, {lo}",
            "mov [{o} + 8], {w1}",
            "adox {w2}, {hi}",
            "mulx {hi}, {lo}, [{b} + 8]",
            "adcx {w2}, {lo}",
            "adox {w3}, {hi}",
            "mulx {hi}, {lo}, [{b} + 16]",
            "adcx {w3}, {lo}",
            "adox {w0}, {hi}",
            "mulx {w1}, {lo}, [{b} + 24]",
            "adcx {w0}, {lo}",
            "adox {w1}, {z}",
            "adcx {w1}, {z}",
            // Step 2: (w2, w3, w0, w1) -> (w3, w0, w1, w2)
            "mov rdx, [{a} + 16]",
            $rd2,
            "mulx {hi}, {lo}, [{b}]",
            "adcx {w2}, {lo}",
            "mov [{o} + 16], {w2}",
            "adox {w3}, {hi}",
            "mulx {hi}, {lo}, [{b} + 8]",
            "adcx {w3}, {lo}",
            "adox {w0}, {hi}",
            "mulx {hi}, {lo}, [{b} + 16]",
            "adcx {w0}, {lo}",
            "adox {w1}, {hi}",
            "mulx {w2}, {lo}, [{b} + 24]",
            "adcx {w1}, {lo}",
            "adox {w2}, {z}",
            "adcx {w2}, {z}",
            // Step 3: (w3, w0, w1, w2) -> (w0, w1, w2, w3)
            "mov rdx, [{a} + 24]",
            $rd3,
            "mulx {hi}, {lo}, [{b}]",
            "adcx {w3}, {lo}",
            "mov [{o} + 24], {w3}",
            "adox {w0}, {hi}",
            "mulx {hi}, {lo}, [{b} + 8]",
            "adcx {w0}, {lo}",
            "adox {w1}, {hi}",
            "mulx {hi}, {lo}, [{b} + 16]",
            "adcx {w1}, {lo}",
            "adox {w2}, {hi}",
            "mulx {w3}, {lo}, [{b} + 24]",
            "adcx {w2}, {lo}",
            "adox {w3}, {z}",
            "adcx {w3}, {z}",
            "lea {a}, [{a} + 32]",
            "lea {o}, [{o} + 32]",
            "dec rcx",
            "jnz 2b",
            "3:",
            "mov rcx, {rem}",
            "test rcx, rcx",                        // CF = OF = 0
            "jz 5f",
            "4:",
            "mov rdx, [{a}]",
            $rd0,
            "mulx {hi}, {lo}, [{b}]",
            "adcx {w0}, {lo}",
            "mov [{o}], {w0}",
            "adox {w1}, {hi}",
            "mulx {hi}, {lo}, [{b} + 8]",
            "adcx {w1}, {lo}",
            "adox {w2}, {hi}",
            "mulx {hi}, {lo}, [{b} + 16]",
            "adcx {w2}, {lo}",
            "adox {w3}, {hi}",
            "mulx {w0}, {lo}, [{b} + 24]",
            "adcx {w3}, {lo}",
            "adox {w0}, {z}",
            "adcx {w0}, {z}",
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
            b = in(reg) b,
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

#[cfg(all(not(miri), target_arch = "x86_64"))]
impl Rows for Adx {
    #[inline(always)]
    unsafe fn add_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
            "xor {z:e}, {z:e}",
            "test rcx, rcx",                        // CF = OF = 0
            "jz 3f",
            ".p2align 4",
            "2:",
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
            "mulx {h1}, {lo}, [{l} + 32]",
            "adcx {lo}, {h0}",
            "adox {lo}, [{o} + 32]",
            "mov [{o} + 32], {lo}",
            "mulx {h0}, {lo}, [{l} + 40]",
            "adcx {lo}, {h1}",
            "adox {lo}, [{o} + 40]",
            "mov [{o} + 40], {lo}",
            "mulx {h1}, {lo}, [{l} + 48]",
            "adcx {lo}, {h0}",
            "adox {lo}, [{o} + 48]",
            "mov [{o} + 48], {lo}",
            "mulx {h0}, {lo}, [{l} + 56]",
            "adcx {lo}, {h1}",
            "adox {lo}, [{o} + 56]",
            "mov [{o} + 56], {lo}",
            "adox {h0}, {z}",                       // OF = 0; h0 <= B - 1; CF still live
            "lea {l}, [{l} + 64]",
            "lea {o}, [{o} + 64]",
            "dec rcx",                              // preserves CF, clears OF
            "jnz 2b",
            "3:",
            // Fold remaining CF into h0 (rcx == 0): out + c + s*l < B^(len+1) so h0 + CF <= B - 1
            // and CF clears to 0 on both paths (0 blocks => CF == 0 already).
            "adcx {h0}, rcx",
            "mov rcx, {rem}",
            "test rcx, rcx",                        // CF = OF = 0
            "jz 5f",
            "4:",
            "mulx {h1}, {lo}, [{l}]",
            "adcx {lo}, {h0}",
            "adox {lo}, [{o}]",
            "mov [{o}], {lo}",
            "adox {h1}, {z}",                       // OF = 0
            "mov {h0}, {h1}",
            "lea {l}, [{l} + 8]",
            "lea {o}, [{o} + 8]",
            "dec rcx",                              // preserves CF, clears OF
            "jnz 4b",
            "5:",
            "adcx {h0}, rcx",                       // rcx == 0, folds final CF into h0
            inout("rdx") s => _,
            inout("rcx") len / 8 => _,
            rem = in(reg) len % 8,
            l = inout(reg) l => _,
            o = inout(reg) out => _,
            h0 = inout(reg) c => top,
            h1 = out(reg) _,
            lo = out(reg) _,
            z = out(reg) _,
            options(nostack),
        );
        top
    }

    #[inline(always)]
    unsafe fn set_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        debug_assert!(out.len() >= l.len());
        adx_set_row(s, l.as_ptr(), out.as_mut_ptr(), l.len(), c)
    }

    #[inline(always)]
    unsafe fn set_c_in_place(s: u64, buf: &mut [u64], c: u64) -> u64 {
        adx_set_row(s, buf.as_ptr(), buf.as_mut_ptr(), buf.len(), c)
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
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let borrow: u64;
        asm!(
            "xor {h0:e}, {h0:e}",
            "xor {z:e}, {z:e}",
            "test rcx, rcx",                        // OF = 0, ZF = (rcx == 0)
            "stc",                                  // CF = 1, ZF & OF untouched
            "jz 3f",
            ".p2align 4",
            "2:",
            "mulx {h1}, {lo}, [{l}]",
            "adox {lo}, {h0}",
            "not {lo}",
            "adcx {lo}, [{o}]",
            "mov [{o}], {lo}",
            "mulx {h0}, {lo}, [{l} + 8]",
            "adox {lo}, {h1}",
            "not {lo}",
            "adcx {lo}, [{o} + 8]",
            "mov [{o} + 8], {lo}",
            "mulx {h1}, {lo}, [{l} + 16]",
            "adox {lo}, {h0}",
            "not {lo}",
            "adcx {lo}, [{o} + 16]",
            "mov [{o} + 16], {lo}",
            "mulx {h0}, {lo}, [{l} + 24]",
            "adox {lo}, {h1}",
            "not {lo}",
            "adcx {lo}, [{o} + 24]",
            "mov [{o} + 24], {lo}",
            "mulx {h1}, {lo}, [{l} + 32]",
            "adox {lo}, {h0}",
            "not {lo}",
            "adcx {lo}, [{o} + 32]",
            "mov [{o} + 32], {lo}",
            "mulx {h0}, {lo}, [{l} + 40]",
            "adox {lo}, {h1}",
            "not {lo}",
            "adcx {lo}, [{o} + 40]",
            "mov [{o} + 40], {lo}",
            "mulx {h1}, {lo}, [{l} + 48]",
            "adox {lo}, {h0}",
            "not {lo}",
            "adcx {lo}, [{o} + 48]",
            "mov [{o} + 48], {lo}",
            "mulx {h0}, {lo}, [{l} + 56]",
            "adox {lo}, {h1}",
            "not {lo}",
            "adcx {lo}, [{o} + 56]",
            "mov [{o} + 56], {lo}",
            "adox {h0}, {z}",                       // fold product OF into h0 <= B - 1; OF = 0
            "lea {l}, [{l} + 64]",
            "lea {o}, [{o} + 64]",
            "dec rcx",                              // preserves CF (no-borrow), clears OF
            "jnz 2b",
            "3:",
            // Tail len % 8 limbs: CF is live (no-borrow), OF is 0, h0 has product OF folded.
            "mov rcx, {rem}",
            "jrcxz 5f",
            "4:",
            "mulx {h1}, {lo}, [{l}]",
            "adox {lo}, {h0}",
            "not {lo}",
            "adcx {lo}, [{o}]",
            "mov [{o}], {lo}",
            "adox {h1}, {z}",                       // OF = 0
            "mov {h0}, {h1}",
            "lea {l}, [{l} + 8]",
            "lea {o}, [{o} + 8]",
            "dec rcx",                              // preserves CF, clears OF
            "jnz 4b",
            "5:",
            // h0 is the exact top limb of s * l (<= B - 2), CF is 1 - borrow_out.
            "lea {lo}, [{h0} + 1]",
            "cmovc {lo}, {h0}",
            inout("rdx") s => _,
            inout("rcx") len / 8 => _,
            rem = in(reg) len % 8,
            l = inout(reg) l => _,
            o = inout(reg) out => _,
            h0 = out(reg) _,
            h1 = out(reg) _,
            z = out(reg) _,
            lo = out(reg) borrow,
            options(nostack),
        );
        borrow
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
        let (n, x, out) = (x.len(), x.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
            // Test n8 before `neg {b}` sets CF/OF so we avoid `jrcxz` inside the hot loop.
            "test rcx, rcx",
            "jz 3f",
            "neg {b}",                              // CF = bit, OF = 0
            ".p2align 4",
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
            "mov rdx, [{x} + 32]",
            "mulx {h}, {l}, rdx",
            "mov {o0}, [{o} + 64]",
            "mov {o1}, [{o} + 72]",
            "adox {o0}, {o0}",
            "adcx {o0}, {l}",
            "adox {o1}, {o1}",
            "adcx {o1}, {h}",
            "mov [{o} + 64], {o0}",
            "mov [{o} + 72], {o1}",
            "mov rdx, [{x} + 40]",
            "mulx {h}, {l}, rdx",
            "mov {o0}, [{o} + 80]",
            "mov {o1}, [{o} + 88]",
            "adox {o0}, {o0}",
            "adcx {o0}, {l}",
            "adox {o1}, {o1}",
            "adcx {o1}, {h}",
            "mov [{o} + 80], {o0}",
            "mov [{o} + 88], {o1}",
            "mov rdx, [{x} + 48]",
            "mulx {h}, {l}, rdx",
            "mov {o0}, [{o} + 96]",
            "mov {o1}, [{o} + 104]",
            "adox {o0}, {o0}",
            "adcx {o0}, {l}",
            "adox {o1}, {o1}",
            "adcx {o1}, {h}",
            "mov [{o} + 96], {o0}",
            "mov [{o} + 104], {o1}",
            "mov rdx, [{x} + 56]",
            "mulx {h}, {l}, rdx",
            "mov {o0}, [{o} + 112]",
            "mov {o1}, [{o} + 120]",
            // Save pre-doubled o1 in dead `{b}`: `adox {b}, {b}` after `dec rcx` restores
            // OF = msb(o1) regardless of OF_in without touching CF or ZF.
            "mov {b}, {o1}",
            "adox {o0}, {o0}",
            "adcx {o0}, {l}",
            "adox {o1}, {o1}",
            "adcx {o1}, {h}",
            "mov [{o} + 112], {o0}",
            "mov [{o} + 120], {o1}",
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
            "mov rdx, [{x}]",
            "mulx {h}, {l}, rdx",
            "mov {o0}, [{o}]",
            "mov {o1}, [{o} + 8]",
            "mov {b}, {o1}",
            "adox {o0}, {o0}",
            "adcx {o0}, {l}",
            "adox {o1}, {o1}",
            "adcx {o1}, {h}",
            "mov [{o}], {o0}",
            "mov [{o} + 8], {o1}",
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

// out[..len] = s * l[..len] + c, returning the top limb. out may be l itself:
// each limb is read before it is stored. Eight limbs per block with macro-fused `dec rcx; jnz`
// (CF survives `dec rcx`).
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
unsafe fn adx_set_row(s: u64, l: *const u64, out: *mut u64, len: usize, c: u64) -> u64 {
    let top: u64;
    asm!(
        "test rcx, rcx",                        // CF = 0
        "jz 3f",
        ".p2align 4",
        "2:",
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
        "mulx {h1}, {lo}, [{l} + 32]",
        "adcx {lo}, {h0}",
        "mov [{o} + 32], {lo}",
        "mulx {h0}, {lo}, [{l} + 40]",
        "adcx {lo}, {h1}",
        "mov [{o} + 40], {lo}",
        "mulx {h1}, {lo}, [{l} + 48]",
        "adcx {lo}, {h0}",
        "mov [{o} + 48], {lo}",
        "mulx {h0}, {lo}, [{l} + 56]",
        "adcx {lo}, {h1}",
        "mov [{o} + 56], {lo}",
        "lea {l}, [{l} + 64]",
        "lea {o}, [{o} + 64]",
        "dec rcx",                              // preserves CF
        "jnz 2b",
        "3:",
        // Fold CF into h0 (rcx == 0): safe on both paths (0 blocks => CF == 0; >=1 blocks => h0 <= B - 2).
        "adcx {h0}, rcx",
        "mov rcx, {rem}",
        "test rcx, rcx",                        // CF = 0
        "jz 5f",
        "4:",
        "mulx {h1}, {lo}, [{l}]",
        "adcx {lo}, {h0}",
        "mov [{o}], {lo}",
        "mov {h0}, {h1}",
        "lea {l}, [{l} + 8]",
        "lea {o}, [{o} + 8]",
        "dec rcx",                              // preserves CF
        "jnz 4b",
        "5:",
        "adcx {h0}, rcx",                       // rcx == 0
        inout("rdx") s => _,
        inout("rcx") len / 8 => _,
        rem = in(reg) len % 8,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        h0 = inout(reg) c => top,
        h1 = out(reg) _,
        lo = out(reg) _,
        options(nostack),
    );
    top
}

// out[..len] = l[..len] * (p1 B + p0), returning the top two limbs as u128.
// Single-pass rolling 2-row kernel: loads each `l[j]` once into `rdx` before storing `out[j]`, so
// it works both out-of-place (`Adx::set2`) and in-place (`Adx::set2_in_place`, `l == out`). Uses
// 12 GPRs (zero XMM spills) and macro-fused `dec rcx; jnz`. By induction `w1*B + w0 <= B^2 - 2`,
// so at every step `T <= B^3 - B - 1` and the final `adox`/`adcx` folds both clear CF and OF.
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
unsafe fn adx_set2_row(
    l: *const u64,
    out: *mut u64,
    len: usize,
    p0: u64,
    p1: u64,
) -> u128 {
    let (w0, w1): (u64, u64);
    asm!(
        "xor {w0:e}, {w0:e}",
        "xor {w1:e}, {w1:e}",
        "test rcx, rcx",
        "jz 3f",
        ".p2align 4",
        "2:",
        // Step 0: (w0, w1) -> (w1, w0)
        "xor {z:e}, {z:e}",                     // z = 0, CF = OF = 0 (breaks flag dep)
        "mov rdx, [{l}]",
        "mulx {hi}, {lo}, {p0}",
        "adcx {w0}, {lo}",
        "mov [{o}], {w0}",
        "adox {w1}, {hi}",
        "mulx {w0}, {lo}, {p1}",
        "adcx {w1}, {lo}",
        "adox {w0}, {z}",
        "adcx {w0}, {z}",
        // Step 1: (w1, w0) -> (w0, w1)
        "xor {z:e}, {z:e}",
        "mov rdx, [{l} + 8]",
        "mulx {hi}, {lo}, {p0}",
        "adcx {w1}, {lo}",
        "mov [{o} + 8], {w1}",
        "adox {w0}, {hi}",
        "mulx {w1}, {lo}, {p1}",
        "adcx {w0}, {lo}",
        "adox {w1}, {z}",
        "adcx {w1}, {z}",
        // Step 2: (w0, w1) -> (w1, w0)
        "xor {z:e}, {z:e}",
        "mov rdx, [{l} + 16]",
        "mulx {hi}, {lo}, {p0}",
        "adcx {w0}, {lo}",
        "mov [{o} + 16], {w0}",
        "adox {w1}, {hi}",
        "mulx {w0}, {lo}, {p1}",
        "adcx {w1}, {lo}",
        "adox {w0}, {z}",
        "adcx {w0}, {z}",
        // Step 3: (w1, w0) -> (w0, w1)
        "xor {z:e}, {z:e}",
        "mov rdx, [{l} + 24]",
        "mulx {hi}, {lo}, {p0}",
        "adcx {w1}, {lo}",
        "mov [{o} + 24], {w1}",
        "adox {w0}, {hi}",
        "mulx {w1}, {lo}, {p1}",
        "adcx {w0}, {lo}",
        "adox {w1}, {z}",
        "adcx {w1}, {z}",
        "lea {l}, [{l} + 32]",
        "lea {o}, [{o} + 32]",
        "dec rcx",
        "jnz 2b",
        "3:",
        "mov rcx, {rem}",
        "test rcx, rcx",
        "jz 5f",
        "4:",
        "xor {z:e}, {z:e}",
        "mov rdx, [{l}]",
        "mulx {hi}, {lo}, {p0}",
        "adcx {w0}, {lo}",
        "mov [{o}], {w0}",
        "adox {w1}, {hi}",
        "mulx {w0}, {lo}, {p1}",
        "adcx {w1}, {lo}",
        "adox {w0}, {z}",
        "adcx {w0}, {z}",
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
unsafe fn aarch64_set_row(
    s: u64,
    l: *const u64,
    out: *mut u64,
    len: usize,
    c: u64,
) -> u64 {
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
unsafe fn aarch64_set2_row(
    l: *const u64,
    out: *mut u64,
    len: usize,
    p0: u64,
    p1: u64,
) -> u128 {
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
impl Rows for Base {
    #[inline(always)]
    unsafe fn add_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let top: u64;
        asm!(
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
            c = inout(reg) c => top,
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

    // Four limbs a pass: first subtract the four product low limbs (`subs`/`sbcs`/`cinc cc`),
    // then subtract incoming borrow + three shifted high limbs (`subs`/`sbcs`/`cinc cc`).
    // Outgoing borrow is <= ceil(((B - 1)(B^4 - 1) + B - 1) / B^4) = B - 1, so neither
    // `cinc` can overflow.
    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        debug_assert!(out.len() >= l.len());
        let (len, l, out) = (l.len(), l.as_ptr(), out.as_mut_ptr());
        let borrow: u64;
        asm!(
            "mov {b}, xzr",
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
            "subs {w0}, {w0}, {a0}",
            "sbcs {w1}, {w1}, {a1}",
            "sbcs {w2}, {w2}, {a2}",
            "sbcs {w3}, {w3}, {a3}",
            "cinc {h3}, {h3}, cc",
            "subs {w0}, {w0}, {b}",
            "sbcs {w1}, {w1}, {h0}",
            "sbcs {w2}, {w2}, {h1}",
            "sbcs {w3}, {w3}, {h2}",
            "cinc {b}, {h3}, cc",
            "stp {w0}, {w1}, [{o}]",
            "stp {w2}, {w3}, [{o}, #16]",
            "add {l}, {l}, #32",
            "add {o}, {o}, #32",
            "sub {n}, {n}, #1",
            "cbnz {n}, 2b",
            "3:",
            "cbz {rem}, 5f",
            "4:",
            "ldr {w0}, [{o}]",
            "ldr {a0}, [{l}], #8",
            "mul {a1}, {a0}, {s}",
            "umulh {h0}, {a0}, {s}",
            "adds {a1}, {a1}, {b}",
            "adc {b}, {h0}, xzr",
            "subs {w0}, {w0}, {a1}",
            "cinc {b}, {b}, cc",
            "str {w0}, [{o}], #8",
            "sub {rem}, {rem}, #1",
            "cbnz {rem}, 4b",
            "5:",
            s = in(reg) s,
            l = inout(reg) l => _,
            o = inout(reg) out => _,
            n = inout(reg) len / 4 => _,
            rem = inout(reg) len % 4 => _,
            b = out(reg) borrow,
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
        borrow
    }

    // Four-row fused pass on AArch64: keeps rolling four-limb carry W in (w0, w1, w2, w3) and
    // rotates register names across four steps per block (zero `mov`s in the hot loop).
    #[inline(always)]
    unsafe fn add4(a: &[u64], b: [u64; 4], out: &mut [u64], init: [u64; 4]) -> [u64; 4] {
        debug_assert!(out.len() >= a.len());
        let (len, ap, op) = (a.len(), a.as_ptr(), out.as_mut_ptr());
        let (mut w0, mut w1, mut w2, mut w3) = (init[0], init[1], init[2], init[3]);
        asm!(
            "cbz {n}, 3f",
            "2:",
            // Step 0: (w0, w1, w2, w3) -> (w1, w2, w3, w0)
            "ldr {a}, [{ap}]",
            "ldr {d}, [{op}]",
            "umulh {h0}, {a}, {v0}",
            "mul {l0}, {a}, {v0}",
            "umulh {h1}, {a}, {v1}",
            "mul {l1}, {a}, {v1}",
            "umulh {h2}, {a}, {v2}",
            "mul {l2}, {a}, {v2}",
            "umulh {h3}, {a}, {v3}",
            "mul {l3}, {a}, {v3}",
            "adds {w0}, {w0}, {l0}",
            "adcs {w1}, {w1}, {l1}",
            "adcs {w2}, {w2}, {l2}",
            "adcs {w3}, {w3}, {l3}",
            "adc {h3}, {h3}, xzr",
            "adds {w0}, {w0}, {d}",
            "adcs {w1}, {w1}, {h0}",
            "adcs {w2}, {w2}, {h1}",
            "adcs {w3}, {w3}, {h2}",
            "str {w0}, [{op}]",
            "adc {w0}, {h3}, xzr",
            // Step 1: (w1, w2, w3, w0) -> (w2, w3, w0, w1)
            "ldr {a}, [{ap}, #8]",
            "ldr {d}, [{op}, #8]",
            "umulh {h0}, {a}, {v0}",
            "mul {l0}, {a}, {v0}",
            "umulh {h1}, {a}, {v1}",
            "mul {l1}, {a}, {v1}",
            "umulh {h2}, {a}, {v2}",
            "mul {l2}, {a}, {v2}",
            "umulh {h3}, {a}, {v3}",
            "mul {l3}, {a}, {v3}",
            "adds {w1}, {w1}, {l0}",
            "adcs {w2}, {w2}, {l1}",
            "adcs {w3}, {w3}, {l2}",
            "adcs {w0}, {w0}, {l3}",
            "adc {h3}, {h3}, xzr",
            "adds {w1}, {w1}, {d}",
            "adcs {w2}, {w2}, {h0}",
            "adcs {w3}, {w3}, {h1}",
            "adcs {w0}, {w0}, {h2}",
            "str {w1}, [{op}, #8]",
            "adc {w1}, {h3}, xzr",
            // Step 2: (w2, w3, w0, w1) -> (w3, w0, w1, w2)
            "ldr {a}, [{ap}, #16]",
            "ldr {d}, [{op}, #16]",
            "umulh {h0}, {a}, {v0}",
            "mul {l0}, {a}, {v0}",
            "umulh {h1}, {a}, {v1}",
            "mul {l1}, {a}, {v1}",
            "umulh {h2}, {a}, {v2}",
            "mul {l2}, {a}, {v2}",
            "umulh {h3}, {a}, {v3}",
            "mul {l3}, {a}, {v3}",
            "adds {w2}, {w2}, {l0}",
            "adcs {w3}, {w3}, {l1}",
            "adcs {w0}, {w0}, {l2}",
            "adcs {w1}, {w1}, {l3}",
            "adc {h3}, {h3}, xzr",
            "adds {w2}, {w2}, {d}",
            "adcs {w3}, {w3}, {h0}",
            "adcs {w0}, {w0}, {h1}",
            "adcs {w1}, {w1}, {h2}",
            "str {w2}, [{op}, #16]",
            "adc {w2}, {h3}, xzr",
            // Step 3: (w3, w0, w1, w2) -> (w0, w1, w2, w3)
            "ldr {a}, [{ap}, #24]",
            "ldr {d}, [{op}, #24]",
            "umulh {h0}, {a}, {v0}",
            "mul {l0}, {a}, {v0}",
            "umulh {h1}, {a}, {v1}",
            "mul {l1}, {a}, {v1}",
            "umulh {h2}, {a}, {v2}",
            "mul {l2}, {a}, {v2}",
            "umulh {h3}, {a}, {v3}",
            "mul {l3}, {a}, {v3}",
            "adds {w3}, {w3}, {l0}",
            "adcs {w0}, {w0}, {l1}",
            "adcs {w1}, {w1}, {l2}",
            "adcs {w2}, {w2}, {l3}",
            "adc {h3}, {h3}, xzr",
            "adds {w3}, {w3}, {d}",
            "adcs {w0}, {w0}, {h0}",
            "adcs {w1}, {w1}, {h1}",
            "adcs {w2}, {w2}, {h2}",
            "str {w3}, [{op}, #24]",
            "adc {w3}, {h3}, xzr",
            "add {ap}, {ap}, #32",
            "add {op}, {op}, #32",
            "sub {n}, {n}, #1",
            "cbnz {n}, 2b",
            "3:",
            "cbz {rem}, 5f",
            "4:",
            "ldr {a}, [{ap}], #8",
            "ldr {d}, [{op}]",
            "umulh {h0}, {a}, {v0}",
            "mul {l0}, {a}, {v0}",
            "umulh {h1}, {a}, {v1}",
            "mul {l1}, {a}, {v1}",
            "umulh {h2}, {a}, {v2}",
            "mul {l2}, {a}, {v2}",
            "umulh {h3}, {a}, {v3}",
            "mul {l3}, {a}, {v3}",
            "adds {w0}, {w0}, {l0}",
            "adcs {w1}, {w1}, {l1}",
            "adcs {w2}, {w2}, {l2}",
            "adcs {w3}, {w3}, {l3}",
            "adc {h3}, {h3}, xzr",
            "adds {w0}, {w0}, {d}",
            "adcs {w1}, {w1}, {h0}",
            "adcs {w2}, {w2}, {h1}",
            "adcs {w3}, {w3}, {h2}",
            "str {w0}, [{op}], #8",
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
            d = out(reg) _,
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

// x86 without ADX: four-limb staged `mul` + `add`/`adc`/`sub`/`sbb` blocks using 13 GPRs.
// Because `mul` clobbers CF/OF, staging 4 products into registers amortizes carry propagation
// into one chain (set) or two chains (add/sub) per 4 limbs instead of 2 chains per limb.

// out[..len] = s * l[..len] + c, returning the top limb. Alias-safe (`l == out`) because all 4
// input limbs are multiplied before any store.
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(always)]
unsafe fn x86_base_set_row(
    s: u64,
    l: *const u64,
    out: *mut u64,
    len: usize,
    c: u64,
) -> u64 {
    let top: u64;
    asm!(
        "cmp {len}, 4",
        "jb 3f",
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
        "mov [{o}], {l0}",
        "mov [{o} + 8], {l1}",
        "mov [{o} + 16], {l2}",
        "mov [{o} + 24], rax",
        "mov {c}, rdx",
        "add {l}, 32",
        "add {o}, 32",
        "sub {len}, 4",
        "cmp {len}, 4",
        "jae 2b",
        "3:",
        "test {len}, {len}",
        "jz 5f",
        "4:",
        "mov rax, [{l}]",
        "mul {s}",
        "add rax, {c}",
        "adc rdx, 0",
        "mov [{o}], rax",
        "mov {c}, rdx",
        "add {l}, 8",
        "add {o}, 8",
        "dec {len}",
        "jnz 4b",
        "5:",
        s = in(reg) s,
        l = inout(reg) l => _,
        o = inout(reg) out => _,
        len = inout(reg) len => _,
        c = inout(reg) c => top,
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
    top
}

// 4-limb staged x86-64 non-ADX row: out[..len] {+=, -=} s * l[..len] + c.
#[cfg(all(not(miri), target_arch = "x86_64"))]
macro_rules! x86_base_aors_row {
    ($op:literal, $opc:literal, $s:expr, $l:expr, $out:expr, $c:expr) => {{
        debug_assert!($out.len() >= $l.len());
        let carry: u64;
        asm!(
            "cmp {len}, 4",
            "jb 3f",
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
            concat!($op, " QWORD PTR [{o}], {l0}"),
            concat!($opc, " QWORD PTR [{o} + 8], {l1}"),
            concat!($opc, " QWORD PTR [{o} + 16], {l2}"),
            concat!($opc, " QWORD PTR [{o} + 24], rax"),
            "adc rdx, 0",
            "mov {c}, rdx",
            "add {l}, 32",
            "add {o}, 32",
            "sub {len}, 4",
            "cmp {len}, 4",
            "jae 2b",
            "3:",
            "test {len}, {len}",
            "jz 5f",
            "4:",
            "mov rax, [{l}]",
            "mul {s}",
            "add rax, {c}",
            "adc rdx, 0",
            concat!($op, " QWORD PTR [{o}], rax"),
            "adc rdx, 0",
            "mov {c}, rdx",
            "add {l}, 8",
            "add {o}, 8",
            "dec {len}",
            "jnz 4b",
            "5:",
            s = in(reg) $s,
            l = inout(reg) $l.as_ptr() => _,
            o = inout(reg) $out.as_mut_ptr() => _,
            len = inout(reg) $l.len() => _,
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
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
impl Rows for Base {
    #[inline(always)]
    unsafe fn add_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        x86_base_aors_row!("add", "adc", s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        debug_assert!(out.len() >= l.len());
        x86_base_set_row(s, l.as_ptr(), out.as_mut_ptr(), l.len(), c)
    }

    #[inline(always)]
    unsafe fn set_c_in_place(s: u64, buf: &mut [u64], c: u64) -> u64 {
        x86_base_set_row(s, buf.as_ptr(), buf.as_mut_ptr(), buf.len(), c)
    }

    #[inline(always)]
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        x86_base_aors_row!("sub", "sbb", s, l, out, 0u64)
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

// Adds/subtracts `s * d` into/from equal-length `x`, returning the carry/borrow limb.
rows_dispatch!(#[inline(always)]
    pub fn add_mul_limb(x: &mut [u64], s: &[u64], d: u64) -> u64 = add_mul_rows
    if !s.is_empty() && s.len() >= k::base::limb_adx());
rows_dispatch!(#[inline(always)]
    pub fn sub_mul_limb(x: &mut [u64], s: &[u64], d: u64) -> u64 = sub_mul_rows
    if !s.is_empty() && s.len() >= k::base::limb_adx());

#[inline(always)]
fn add_mul_rows<K: Rows>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() == s.len(), "x and s must have equal length");
    if s.is_empty() {
        return 0;
    }
    unsafe { K::add(d, s, x) }
}

#[inline(always)]
fn sub_mul_rows<K: Rows>(x: &mut [u64], s: &[u64], d: u64) -> u64 {
    assert!(x.len() == s.len(), "x and s must have equal length");
    if s.is_empty() {
        return 0;
    }
    unsafe { K::sub(d, s, x) }
}

// Adds `s * d` into `x` (`x.len() >= s.len()`), rippling carry through upper limbs.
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

// Subtracts `s * d` from `x` (`x.len() >= s.len()`), rippling borrow through upper limbs.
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
    let first = x.len().min(m);
    out[..first].copy_from_slice(&x[..first]);
    out[first..].fill(0);
    for chunk in x[first..].chunks(m) {
        if add_buf(out, chunk) {
            inc_buf(out);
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

// Writes floor(x * 2^sh) into an already-zeroed `out`, which must fit the result.
pub(crate) fn shifted_zeroed(x: &[u64], sh: i64, out: &mut [u64]) {
    let x = &x[..buf_len(x)];
    if x.is_empty() {
        return;
    }
    let abs = sh.unsigned_abs();
    let v = (abs % 64) as u8;
    if sh >= 0 {
        let w = usize::try_from(abs / 64).expect("shifted result does not fit output buffer");
        let end = w
            .checked_add(x.len())
            .expect("shifted result does not fit output buffer");
        assert!(
            end <= out.len(),
            "shifted result does not fit output buffer"
        );
        out[w..end].copy_from_slice(x);
        let c = shl_buf(&mut out[w..], v);
        assert_eq!(c, 0, "shifted result does not fit output buffer");
    } else {
        let Ok(w) = usize::try_from(abs / 64) else {
            return;
        };
        if w < x.len() {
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
                out[..n].copy_from_slice(&x[..n]);
                shr_buf(&mut out[..n], v);
                out[n - 1] |= hi << (64 - v);
            } else {
                out[..n].copy_from_slice(&x[..n]);
                shr_buf(&mut out[..n], v);
            }
        }
    }
}

// out <- floor(x * 2^sh), which must fit out.
pub(crate) fn shifted(x: &[u64], sh: i64, out: &mut [u64]) {
    out.fill(0);
    shifted_zeroed(x, sh, out);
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
        if t != t {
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
        if y != y {
            return y;
        }
        if x == 0.0 {
            return if y > 0.0 { 0.0 } else { f64::INFINITY };
        }
        if !(x > 0.0) {
            return f64::NAN;
        }
        exp2(y * log2(x))
    }

    /// Correctly rounded `sqrt(x)` via `u128::isqrt` + round-to-nearest-even.
    pub fn sqrt(x: f64) -> f64 {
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
}
