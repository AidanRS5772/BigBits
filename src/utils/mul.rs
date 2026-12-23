use crate::tuning::{dims, k};
use crate::utils::{utils::*, *};
use bigbits_fft::{limb as fft_limb, FftError, Product as FftProduct, Tuning as FftTuning};
#[cfg(feature = "gpu")]
use bigbits_ntt::DeviceStorage;
#[cfg(feature = "std")]
use bigbits_ntt::Shape as NttShape;
use bigbits_ntt::{Bound, Convolution, Product, Sign, Spectrum, SpectrumPlan, Tuning};
#[cfg(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64")))]
use core::arch::asm;
use core::mem::MaybeUninit;

/// Sentinel at or above which an optional `base` SIMD threshold knob disables strips.
#[doc(hidden)]
pub const BASE_NEVER: usize = 1 << 30;

#[inline(always)]
fn absorb_top(out: &mut [u64], len: usize, top: u64) -> u64 {
    if out.len() > len {
        out[len] = top;
        if out.len() > len + 1 {
            out[len + 1..].fill(0);
        }
        0
    } else {
        top
    }
}

// Reinterprets an initialized `&mut [u64]` as `&mut [MaybeUninit<u64>]`.
// SAFETY: caller must never write uninitialized bytes through the returned slice.
#[inline(always)]
unsafe fn as_uninit_mut(buf: &mut [u64]) -> &mut [MaybeUninit<u64>] {
    // SAFETY: `MaybeUninit<u64>` has identical layout to `u64`.
    unsafe {
        core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<MaybeUninit<u64>>(), buf.len())
    }
}

#[inline(always)]
fn split_uninit_buf<const N: usize>(
    mut buf: &mut [MaybeUninit<u64>],
    sizes: [usize; N],
) -> ([&mut [MaybeUninit<u64>]; N], &mut [MaybeUninit<u64>]) {
    let pieces = sizes.map(|sz| split_uninit_off(&mut buf, sz));
    (pieces, buf)
}

// SCHOOLBOOK MULTIPLICATION: O(ls) general, O(l) primitive passes.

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

// buf = buf * prim + add in place, returning the top carry limb.
rows_dispatch!(#[inline]
    pub fn mul_add_prim(buf: &mut [u64], prim: u64, add: u64) -> u64 = mul_add_prim_rows
    if !buf.is_empty() && buf.len() >= k::base::prim_adx());

#[inline(always)]
fn mul_add_prim_rows<K: Rows>(buf: &mut [u64], prim: u64, add: u64) -> u64 {
    if buf.is_empty() {
        return add;
    }
    unsafe { K::set_c_in_place(prim, buf, add) }
}

#[inline(always)]
unsafe fn mul_asm(a_val: u64, b_val: u64, acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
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
    #[cfg(all(not(miri), target_arch = "aarch64"))]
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
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let lo = (*acc1 as u128) << 64 | *acc0 as u128;
        let (lo, carry) = lo.overflowing_add(a_val as u128 * b_val as u128);
        *acc0 = lo as u64;
        *acc1 = (lo >> 64) as u64;
        *acc2 += carry as u64;
    }
}

rows_dispatch!(
    fn mul_prim2_dispatch(buf: &mut [u64], p0: u64, p1: u64) -> u128 = mul_prim2_rows
);

#[inline(always)]
fn mul_prim2_rows<K: Rows>(buf: &mut [u64], p0: u64, p1: u64) -> u128 {
    unsafe { K::set2_in_place(p0, p1, buf) }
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
    mul_prim2_dispatch(buf, p0, p1)
}

// Dual-chain ADX column dot product: accumulates even terms on CF (`adcx`) and odd terms on OF
// (`adox`) in 8-limb (4-pair) blocks, merging once at exit before handling the `len % 8` tail.
#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
unsafe fn mul_col_adx(mut a: *const u64, mut b: *const u64, len: usize, acc: &mut [u64; 3]) {
    debug_assert!(len >= 8 && acc[2] <= (u64::MAX >> 1));
    let (mut e0, mut e1, mut e2) = (acc[0], acc[1], acc[2]);
    let n8 = len / 8;
    asm!(
        "xor {z:e}, {z:e}",
        "xor {o0:e}, {o0:e}",
        "xor {o1:e}, {o1:e}",
        "xor {o2:e}, {o2:e}",
        ".p2align 4",
        "2:",
        "mov rdx, [{a}]",
        "mulx {h}, {l}, [{b}]",
        "adcx {e0}, {l}",
        "adcx {e1}, {h}",
        "adcx {e2}, {z}",
        "mov rdx, [{a} + 8]",
        "mulx {h}, {l}, [{b} - 8]",
        "adox {o0}, {l}",
        "adox {o1}, {h}",
        "adox {o2}, {z}",
        "mov rdx, [{a} + 16]",
        "mulx {h}, {l}, [{b} - 16]",
        "adcx {e0}, {l}",
        "adcx {e1}, {h}",
        "adcx {e2}, {z}",
        "mov rdx, [{a} + 24]",
        "mulx {h}, {l}, [{b} - 24]",
        "adox {o0}, {l}",
        "adox {o1}, {h}",
        "adox {o2}, {z}",
        "mov rdx, [{a} + 32]",
        "mulx {h}, {l}, [{b} - 32]",
        "adcx {e0}, {l}",
        "adcx {e1}, {h}",
        "adcx {e2}, {z}",
        "mov rdx, [{a} + 40]",
        "mulx {h}, {l}, [{b} - 40]",
        "adox {o0}, {l}",
        "adox {o1}, {h}",
        "adox {o2}, {z}",
        "mov rdx, [{a} + 48]",
        "mulx {h}, {l}, [{b} - 48]",
        "adcx {e0}, {l}",
        "adcx {e1}, {h}",
        "adcx {e2}, {z}",
        "mov rdx, [{a} + 56]",
        "mulx {h}, {l}, [{b} - 56]",
        "adox {o0}, {l}",
        "adox {o1}, {h}",
        "adox {o2}, {z}",
        "lea {a}, [{a} + 64]",
        "lea {b}, [{b} - 64]",
        "dec rcx",
        "jnz 2b",
        "add {e0}, {o0}",
        "adc {e1}, {o1}",
        "adc {e2}, {o2}",
        a = inout(reg) a,
        b = inout(reg) b,
        inout("rcx") n8 => _,
        e0 = inout(reg) e0,
        e1 = inout(reg) e1,
        e2 = inout(reg) e2,
        o0 = out(reg) _,
        o1 = out(reg) _,
        o2 = out(reg) _,
        h = out(reg) _,
        l = out(reg) _,
        z = out(reg) _,
        out("rdx") _,
        options(nostack, readonly),
    );
    let rem = len & 7;
    if rem != 0 {
        for k in 0..rem {
            let p = (*a.add(k) as u128) * (*b.sub(k) as u128);
            let (s0, c0) = e0.overflowing_add(p as u64);
            let (s1, c1) = e1.overflowing_add((p >> 64) as u64);
            let (s1, c2) = s1.overflowing_add(c0 as u64);
            e0 = s0;
            e1 = s1;
            e2 += (c1 as u64) + (c2 as u64);
        }
    }
    *acc = [e0, e1, e2];
}

// acc2:acc1:acc0 += Σ a[k] * b[-k] over k < len (b read descending).
#[inline(always)]
unsafe fn mul_col<const ADX: bool>(
    a: *const u64,
    b: *const u64,
    len: usize,
    acc0: &mut u64,
    acc1: &mut u64,
    acc2: &mut u64,
) {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        if ADX && len >= 24 && adx_available() {
            let mut acc = [*acc0, *acc1, *acc2];
            mul_col_adx(a, b, len, &mut acc);
            (*acc0, *acc1, *acc2) = (acc[0], acc[1], acc[2]);
            return;
        }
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
    #[cfg(all(not(miri), target_arch = "aarch64"))]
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
        "adds {x0}, {x0}, {x1}",
        "adcs {h0}, {h0}, {h1}",
        "cset {y0}, cs",
        "adds {x2}, {x2}, {x3}",
        "adcs {h2}, {h2}, {h3}",
        "cset {y2}, cs",
        "adds {x0}, {x0}, {x2}",
        "adcs {h0}, {h0}, {h2}",
        "adc {y0}, {y0}, {y2}",
        "adds {acc0}, {acc0}, {x0}",
        "adcs {acc1}, {acc1}, {h0}",
        "adc {acc2}, {acc2}, {y0}",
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
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    for k in 0..len {
        let lo = (*acc1 as u128) << 64 | *acc0 as u128;
        let (lo, carry) = lo.overflowing_add(*a.add(k) as u128 * *b.sub(k) as u128);
        *acc0 = lo as u64;
        *acc1 = (lo >> 64) as u64;
        *acc2 += carry as u64;
    }
}

#[inline(always)]
fn mul_elem_with<const ADX: bool>(
    a: &[u64],
    b: &[u64],
    n: usize,
    acc0: &mut u64,
    acc1: &mut u64,
    acc2: &mut u64,
) -> u64 {
    if !a.is_empty() && !b.is_empty() {
        let mi = n.saturating_sub(b.len() - 1);
        let mf = n.min(a.len() - 1);
        if mi <= mf {
            unsafe {
                mul_col::<ADX>(
                    a.as_ptr().add(mi),
                    b.as_ptr().add(n - mi),
                    mf - mi + 1,
                    acc0,
                    acc1,
                    acc2,
                );
            }
        }
    }
    let out = *acc0;
    (*acc0, *acc1, *acc2) = (*acc1, *acc2, 0);
    out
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
    mul_elem_with::<true>(a, b, n, acc0, acc1, acc2)
}

// Fixed-size unrolled equal-length product a[..N] * b[..N] -> out[..2N - 1], returning top limb.
#[inline(always)]
fn mul_fixed_eq<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let mut aa = [0u64; N];
    let mut bb = [0u64; N];
    aa.copy_from_slice(&a[..N]);
    bb.copy_from_slice(&b[..N]);
    let mut acc = [0u64; N];
    let mut c = 0u64;
    let b0 = bb[0] as u128;
    for j in 0..N {
        let t = aa[j] as u128 * b0 + c as u128;
        if j == 0 {
            out[0] = t as u64;
        } else {
            acc[j - 1] = t as u64;
        }
        c = (t >> 64) as u64;
    }
    acc[N - 1] = c;
    let mut top = c;
    for i in 1..N {
        let bi = bb[i] as u128;
        let mut c = 0u64;
        for j in 0..N {
            let t = acc[j] as u128 + aa[j] as u128 * bi + c as u128;
            if j == 0 {
                out[i] = t as u64;
            } else {
                acc[j - 1] = t as u64;
            }
            c = (t >> 64) as u64;
        }
        acc[N - 1] = c;
        top = c;
    }
    for j in 0..N - 1 {
        out[N + j] = acc[j];
    }
    top
}

#[inline(never)]
fn mul_fixed_3_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let top = mul_fixed_eq::<3>(a, b, out);
    absorb_top(out, 5, top)
}

#[cfg(all(not(miri), target_arch = "x86_64"))]
#[inline(never)]
#[target_feature(enable = "bmi2,adx")]
unsafe fn mul_fixed_4_adx(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let top = mul_fixed_eq::<4>(a, b, out);
    absorb_top(out, 7, top)
}

#[inline(never)]
fn mul_fixed_4_base(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let top = mul_fixed_eq::<4>(a, b, out);
    absorb_top(out, 7, top)
}

#[inline(always)]
fn mul_fixed_4_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    if adx_available() {
        return unsafe { mul_fixed_4_adx(a, b, out) };
    }
    mul_fixed_4_base(a, b, out)
}

// Four-row schoolbook pass: `b.len() % 4` single rows (or write-only `K::set4` when `rem == 0`),
// then 4-row `K::add4` groups.
#[inline(always)]
fn mul_buf_four_rows<K: Rows>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let (al, bl) = (a.len(), b.len());
    let rem = bl % 4;
    let (mut top, mut i) = if rem == 0 {
        let [w0, w1, w2, w3] =
            unsafe { K::set4(a, [b[0], b[1], b[2], b[3]], &mut out[..al], [0; 4]) };
        out[al] = w0;
        out[al + 1] = w1;
        out[al + 2] = w2;
        (w3, 4)
    } else {
        let mut t = unsafe { K::set(b[0], a, out) };
        for r in 1..rem {
            out[r - 1 + al] = t;
            t = unsafe { K::add(b[r], a, &mut out[r..]) };
        }
        (t, rem)
    };
    while i < bl {
        out[i - 1 + al] = top;
        let [w0, w1, w2, w3] = unsafe {
            K::add4(
                a,
                [b[i], b[i + 1], b[i + 2], b[i + 3]],
                &mut out[i..i + al],
                [0; 4],
            )
        };
        out[i + al] = w0;
        out[i + al + 1] = w1;
        out[i + al + 2] = w2;
        top = w3;
        i += 4;
    }
    top
}

#[inline(always)]
fn mul_buf_four_entry<K: Rows>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let top = mul_buf_four_rows::<K>(a, b, out);
    absorb_top(out, a.len() + b.len() - 1, top)
}

#[inline(always)]
fn mul_buf_single_rows<K: Rows>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let (al, bl) = (a.len(), b.len());
    let (&first, rows) = b.split_first().unwrap();
    let mut top = unsafe { K::set(first, a, out) };
    for (i, &s) in rows.iter().enumerate() {
        out[i + al] = top;
        top = unsafe { K::add(s, a, &mut out[i + 1..]) };
    }
    absorb_top(out, al + bl - 1, top)
}

rows_dispatch!(fn mul_buf_four(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 = mul_buf_four_entry);
rows_dispatch!(fn mul_buf_single(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 = mul_buf_single_rows);

#[cfg_attr(miri, allow(dead_code, unused_imports))]
pub(crate) mod strips {
    //! Pure-`core` output-strip SIMD engines (`#![no_std]`-clean, `#[inline(never)]` ~3–4.6 KB frames):
    //! - AArch64 NEON 28-bit (`STRIP28_MAX_S = 112`, 16 columns = 7 limbs)
    //! - x86-64 AVX2 28-bit (`STRIP28_MAX_S = 112`, 16 columns = 7 limbs)
    //! - x86-64 AVX2+FMA 48-bit 5-op split (`STRIP48_MAX_S = 114`, 8 columns = 6 limbs; exact under
    //!   all four IEEE 754 FP rounding modes)

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    use super::absorb_top;
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    use core::mem::MaybeUninit;

    /// Exact 28-bit column-sum headroom: `112 * 64 / 28 = 256` digits (`256 * (2^28 - 1)^2 + carry < 2^64`).
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    pub(crate) const STRIP28_MAX_S: usize = 112;

    /// Panel width for 48-bit FMA split strips (`114 * 64 / 48 = 152` exact digits; covers all
    /// `STRIP28_MAX_S = 112` windows plus `HI_MUL_GUARD_LIMBS = 2`, well below 16,383-digit headroom).
    #[cfg(target_arch = "x86_64")]
    pub(crate) const STRIP48_MAX_S: usize = 114;

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[repr(C, align(32))]
    struct AlignedBuf<T, const N: usize>([T; N]);

    // Subtract columns `2n - 1` (128 bits) and `2n` (low 64 bits) from strip-computed middle top limbs.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline(always)]
    fn mid_strip_top(long: &[u64], short: &[u64], t_lo: u64, t_hi: u64) -> (u64, u64) {
        let n = short.len();
        let (mut c0, mut c1, mut prev) = (0u128, 0u128, 0u64);
        for (&l, &s) in long[n..2 * n - 1].iter().rev().zip(&short[1..]) {
            let s = s as u128;
            c0 = c0.wrapping_add(l as u128 * s);
            c1 = c1.wrapping_add(prev as u128 * s);
            prev = l;
        }
        let top = (t_lo as u128 | ((t_hi as u128) << 64))
            .wrapping_sub(c0)
            .wrapping_sub(c1 << 64);
        (top as u64, (top >> 64) as u64)
    }

    // 16 28-bit columns + carry_in -> 7 output limbs + carry_out (3 classes, 2 carry chains).
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn pack28(c: [u64; 16], carry: u64, out: *mut u64) -> u64 {
        let [c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, ca, cb, cc, cd, ce, cf] = c;
        let mut r = [
            c0 + carry,
            c3 << 20,
            c3 >> 44 | c6 << 40,
            c6 >> 24 | c9 << 60,
            c9 >> 4,
            cc << 16,
            cc >> 48 | cf << 36,
            cf >> 28,
        ];
        let y = [
            c1 << 28,
            c1 >> 36 | c4 << 48,
            c4 >> 16,
            c7 << 4,
            c7 >> 60 | ca << 24,
            ca >> 40 | cd << 44,
            cd >> 20,
            0,
        ];
        let z = [
            c2 << 56,
            c2 >> 8,
            c5 << 12,
            c5 >> 52 | c8 << 32,
            c8 >> 32 | cb << 52,
            cb >> 12,
            ce << 8,
            ce >> 56,
        ];
        #[cfg(target_arch = "aarch64")]
        for add in [y, z] {
            core::arch::asm!(
                "adds {0}, {0}, {8}",
                "adcs {1}, {1}, {9}",
                "adcs {2}, {2}, {10}",
                "adcs {3}, {3}, {11}",
                "adcs {4}, {4}, {12}",
                "adcs {5}, {5}, {13}",
                "adcs {6}, {6}, {14}",
                "adc {7}, {7}, {15}",
                inout(reg) r[0], inout(reg) r[1], inout(reg) r[2], inout(reg) r[3],
                inout(reg) r[4], inout(reg) r[5], inout(reg) r[6], inout(reg) r[7],
                in(reg) add[0], in(reg) add[1], in(reg) add[2], in(reg) add[3],
                in(reg) add[4], in(reg) add[5], in(reg) add[6], in(reg) add[7],
                options(nomem, nostack),
            );
        }
        #[cfg(target_arch = "x86_64")]
        for add in [y, z] {
            let mut cf = 0u8;
            for i in 0..8 {
                cf = core::arch::x86_64::_addcarry_u64(cf, r[i], add[i], &mut r[i]);
            }
            debug_assert_eq!(cf, 0);
        }
        (out as *mut [u64; 7]).write([r[0], r[1], r[2], r[3], r[4], r[5], r[6]]);
        r[7]
    }

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    #[inline(always)]
    unsafe fn store_tail(out: *mut u64, at: usize, len: usize, vals: &[u64], top: &mut u64) {
        if at < len {
            core::ptr::copy_nonoverlapping(vals.as_ptr(), out.add(at), len - at);
        }
        if len >= at && len < at + vals.len() {
            *top = vals[len - at];
        }
    }

    // Expands inside `#[target_feature]` callers to avoid cross-feature call / vzeroupper boundaries.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    macro_rules! unpack_padded_body {
        ($z:expr, $x:expr, $d:expr, $g_limbs:expr, $g_digs:expr, $step_b:expr, $min_b:expr, $tail_b:expr, |$p:ident, $o:ident| $four:expr, $pad:ident) => {{
            debug_assert!($z < $g_limbs);
            macro_rules! unpack_core {
                ($s:expr, $dst:expr) => {{
                    let (src, dst) = ($s, $dst);
                    let (ptr, bytes) = (src.as_ptr() as *const u8, 8 * src.len());
                    let steps = bytes.div_ceil($step_b);
                    let whole = if bytes < $min_b {
                        0
                    } else {
                        (bytes - $min_b) / $step_b + 1
                    };
                    for i in 0..whole {
                        let ($p, $o) = (ptr.add($step_b * i), dst.add(4 * i));
                        $four
                    }
                    let mut t = [0u8; $tail_b];
                    let rem = bytes - $step_b * whole;
                    let (src_t, dst_t) = (ptr.add($step_b * whole), t.as_mut_ptr());
                    let mut off = 0usize;
                    while off + 8 <= rem {
                        (dst_t.add(off) as *mut u64)
                            .write_unaligned((src_t.add(off) as *const u64).read_unaligned());
                        off += 8;
                    }
                    if off + 4 <= rem {
                        (dst_t.add(off) as *mut u32)
                            .write_unaligned((src_t.add(off) as *const u32).read_unaligned());
                        off += 4;
                    }
                    if off + 2 <= rem {
                        (dst_t.add(off) as *mut u16)
                            .write_unaligned((src_t.add(off) as *const u16).read_unaligned());
                        off += 2;
                    }
                    if off < rem {
                        *dst_t.add(off) = *src_t.add(off);
                    }
                    for i in whole..steps {
                        let ($p, $o) = (t.as_ptr().add($step_b * (i - whole)), dst.add(4 * i));
                        $four
                    }
                    4 * steps
                }};
            }
            let count = if $z == 0 {
                unpack_core!($x, $d)
            } else if $z + $x.len() <= $g_limbs {
                let mut head = [0u64; $g_limbs];
                head[$z..$z + $x.len()].copy_from_slice($x);
                unpack_core!(&head[..$z + $x.len()], $d)
            } else {
                let take = $g_limbs - $z;
                let mut head = [0u64; $g_limbs];
                head[$z..$g_limbs].copy_from_slice(&$x[..take]);
                let c0 = unpack_core!(&head, $d);
                debug_assert_eq!(c0, $g_digs);
                $g_digs + unpack_core!(&$x[take..], $d.add($g_digs))
            };
            $pad($d, count);
            count
        }};
    }

    // Defines `mul_*_strips`, `mid_*_strips`, `hi_*_strips`, `sqr_*_strips`, and `hi_sqr_*_strips`
    // for an engine inside its target_feature.
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    macro_rules! define_strip_entries {
        (
            attrs = [$($attr:meta)*],
            unsafe = [$($uns:tt)*],
            mul = $mul_fn:ident,
            mid = $mid_fn:ident,
            hi = $hi_fn:ident,
            sqr = $sqr_fn:ident,
            hi_sqr = $hi_sqr_fn:ident,
            elem = $elem:ty,
            max_s = $max_s:expr,
            w_limbs = $w_limbs:expr,
            w_digs = $w_digs:expr,
            pad = $pad:expr,
            dig = $dig:expr,
            hi_dig = $hi_dig:expr,
            mid_dig = $mid_dig:expr,
            panel = $panel:ident,
            stream = $stream:ident,
            window = $window:ident,
            sqr_strip = $sqr_strip:ident,
        ) => {
            #[inline(never)]
            $(#[$attr])*
            pub(crate) $($uns)* fn $mul_fn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
                let (al, bl) = (a.len(), b.len());
                let len = al + bl - 1;
                debug_assert!(al >= 1 && (1..=$max_s).contains(&bl));
                assert!(out.len() >= len, "out is not large enough for multiplication");
                #[allow(unused_unsafe)]
                let top = unsafe {
                    let mut db_buf = MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                    let db = (db_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let q = unpack_padded(0, b, db);
                    if al <= $max_s {
                        let mut da_buf =
                            MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                        let da = (da_buf.as_mut_ptr() as *mut $elem).add($pad);
                        $panel(a, da, db, q, al + bl, out.as_mut_ptr())
                    } else {
                        $stream(a, db, q, al + bl, out.as_mut_ptr())
                    }
                };
                absorb_top(out, len, top)
            }

            #[inline(never)]
            $(#[$attr])*
            pub(crate) $($uns)* fn $mid_fn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
                let n = short.len();
                debug_assert!((2..=$max_s).contains(&n) && long.len() == 2 * n - 1 && out.len() == n);
                let z = ($w_limbs - (n - 2) % $w_limbs) % $w_limbs;
                #[allow(unused_unsafe)]
                unsafe {
                    let mut t_buf = MaybeUninit::<[u64; $max_s + $w_limbs + 3]>::uninit();
                    let mut da_buf = MaybeUninit::<AlignedBuf<$elem, { $mid_dig + 2 * $pad }>>::uninit();
                    let mut db_buf = MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                    let t = t_buf.as_mut_ptr() as *mut u64;
                    let da = (da_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let db = (db_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let (p, q) = (unpack_padded(z, long, da), unpack_padded(0, short, db));
                    $window(da, db, p, q, (z + n - 2) / $w_limbs * $w_digs, n + 3, t);
                    let ts = core::slice::from_raw_parts(t, n + 3);
                    out.copy_from_slice(&ts[1..n + 1]);
                    mid_strip_top(long, short, ts[n + 1], ts[n + 2])
                }
            }

            #[inline(never)]
            $(#[$attr])*
            pub(crate) $($uns)* fn $hi_fn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
                let (al, bl, w) = (a.len(), b.len(), out.len());
                let d = (al + bl - 1) - w;
                debug_assert!(d >= 1 && (1..=$max_s).contains(&bl) && (1..=$max_s).contains(&w));
                let skip = d.saturating_sub(bl + 1);
                let (a_eff, d_eff) = (&a[skip..], d - skip);
                let z = ($w_limbs - (d_eff - 1) % $w_limbs) % $w_limbs;
                #[allow(unused_unsafe)]
                unsafe {
                    let mut t_buf = MaybeUninit::<[u64; $max_s + $w_limbs + 3]>::uninit();
                    let mut da_buf = MaybeUninit::<AlignedBuf<$elem, { $hi_dig + 2 * $pad }>>::uninit();
                    let mut db_buf = MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                    let t = t_buf.as_mut_ptr() as *mut u64;
                    let da = (da_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let db = (db_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let (p, q) = (unpack_padded(z, a_eff, da), unpack_padded(0, b, db));
                    $window(da, db, p, q, (z + d_eff - 1) / $w_limbs * $w_digs, w + 2, t);
                    let ts = core::slice::from_raw_parts(t, w + 2);
                    out.copy_from_slice(&ts[1..w + 1]);
                    ts[w + 1]
                }
            }

            #[inline(never)]
            $(#[$attr])*
            pub(crate) $($uns)* fn $sqr_fn(x: &[u64], out: &mut [u64]) -> u64 {
                let n = x.len();
                let len = 2 * n - 1;
                debug_assert!((1..=$max_s).contains(&n));
                assert!(out.len() >= len, "out is not large enough for multiplication");
                #[allow(unused_unsafe)]
                let top = unsafe {
                    let mut da_buf = MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                    let mut db2_buf = MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                    let da = (da_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let db2 = (db2_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let p = sqr_setup(x, da, db2);
                    let mut st = sqr_state();
                    let mut top = 0u64;
                    let mut t = MaybeUninit::<[u64; $w_limbs]>::uninit();
                    let t_ptr = t.as_mut_ptr() as *mut u64;
                    for (i, at) in (0..2 * n).step_by($w_limbs).enumerate() {
                        let tail = at + $w_limbs > len;
                        let dst = if tail {
                            t_ptr
                        } else {
                            out.as_mut_ptr().add(at)
                        };
                        $sqr_strip!(da, db2, p, i, st, dst);
                        if tail {
                            // SAFETY: `$sqr_strip!` writes all `$w_limbs` limbs into `t`.
                            store_tail(out.as_mut_ptr(), at, len, &t.assume_init(), &mut top);
                        }
                    }
                    top
                };
                absorb_top(out, len, top)
            }

            #[inline(never)]
            $(#[$attr])*
            pub(crate) $($uns)* fn $hi_sqr_fn(x: &[u64], out: &mut [u64]) -> u64 {
                let (n, w) = (x.len(), out.len());
                let d = (2 * n - 1) - w;
                debug_assert!(d >= 1 && (1..=$max_s).contains(&n) && (1..=$max_s).contains(&w));
                let i0 = (d - 1) / $w_limbs;
                let at0 = $w_limbs * i0;
                let off = (d - 1) - at0;
                let total = 2 * n - at0;
                #[allow(unused_unsafe)]
                unsafe {
                    let mut t_buf = MaybeUninit::<[u64; $max_s + 2 * $w_limbs + 1]>::uninit();
                    let mut da_buf = MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                    let mut db2_buf = MaybeUninit::<AlignedBuf<$elem, { $dig + 2 * $pad }>>::uninit();
                    let t = t_buf.as_mut_ptr() as *mut u64;
                    let da = (da_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let db2 = (db2_buf.as_mut_ptr() as *mut $elem).add($pad);
                    let p = sqr_setup(x, da, db2);
                    let mut st = sqr_state();
                    let (mut out_at, mut i) = (0usize, i0);
                    while out_at < total {
                        $sqr_strip!(da, db2, p, i, st, t.add(out_at));
                        out_at += $w_limbs;
                        i += 1;
                    }
                    let ts = core::slice::from_raw_parts(t, total);
                    out.copy_from_slice(&ts[off + 1..off + 1 + w]);
                    ts[off + 1 + w]
                }
            }
        };
    }

    // ─── AArch64 NEON 28-bit Output Strips ──────────────────────────────────────

    #[cfg(target_arch = "aarch64")]
    mod neon28 {
        use super::*;
        use core::arch::aarch64::*;

        const PAD: usize = 24;
        const D_CHUNK: usize = STRIP28_MAX_S * 64 / 28;
        const DIG: usize = D_CHUNK + 8;
        const HI_DIG: usize = (STRIP28_MAX_S + 8) * 64 / 28 + 8;
        const MID_DIG: usize = (2 * STRIP28_MAX_S + 6) * 64 / 28 + 8;

        #[inline(always)]
        unsafe fn pad_right(d: *mut u32, count: usize) {
            let zero = vdupq_n_u32(0);
            for i in 0..PAD / 4 {
                vst1q_u32(d.add(count + 4 * i), zero);
            }
        }

        #[inline(always)]
        unsafe fn pad_zeros(d: *mut u32, count: usize) {
            let zero = vdupq_n_u32(0);
            for i in 0..PAD / 4 {
                vst1q_u32(d.sub(PAD).add(4 * i), zero);
                vst1q_u32(d.add(count + 4 * i), zero);
            }
        }

        #[inline(always)]
        unsafe fn unpack_padded(z: usize, x: &[u64], d: *mut u32) -> usize {
            let idx = vld1q_u8([0u8, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13].as_ptr());
            let sh = vld1q_s32([0, -4, 0, -4].as_ptr());
            let mask = vdupq_n_u32((1 << 28) - 1);
            unpack_padded_body!(
                z,
                x,
                d,
                7,
                16,
                14,
                16,
                48,
                |p, o| {
                    let v = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(p), idx));
                    vst1q_u32(o, vandq_u32(vshlq_u32(v, sh), mask));
                },
                pad_zeros
            )
        }

        #[inline(always)]
        unsafe fn unpack_right(x: &[u64], d: *mut u32) -> usize {
            let idx = vld1q_u8([0u8, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13].as_ptr());
            let sh = vld1q_s32([0, -4, 0, -4].as_ptr());
            let mask = vdupq_n_u32((1 << 28) - 1);
            unpack_padded_body!(
                0,
                x,
                d,
                7,
                16,
                14,
                16,
                48,
                |p, o| {
                    let v = vreinterpretq_u32_u8(vqtbl1q_u8(vld1q_u8(p), idx));
                    vst1q_u32(o, vandq_u32(vshlq_u32(v, sh), mask));
                },
                pad_right
            )
        }

        // Columns k..k + 16 over j in j0..j1 (multiples of 4), split into 16 independent `umlal` chains.
        #[inline(always)]
        unsafe fn strip(
            a: *const u32,
            b: *const u32,
            k: usize,
            j0: usize,
            j1: usize,
            lo: bool,
            hi: bool,
        ) -> [uint64x2_t; 8] {
            let (mut e, mut o) = ([vdupq_n_u64(0); 8], [vdupq_n_u64(0); 8]);
            macro_rules! mac {
                ($s:ident, $v:literal, $l:literal, $a:ident, $b:ident) => {
                    let x = vld1q_u32($a.offset(4 * $v - $l));
                    $s[2 * $v] = vmlal_laneq_u32::<$l>($s[2 * $v], vget_low_u32(x), $b);
                    $s[2 * $v + 1] = vmlal_high_laneq_u32::<$l>($s[2 * $v + 1], x, $b);
                };
            }
            macro_rules! group {
                ($j:expr, $($v:literal)*) => {{
                    let (x, y) = (a.offset(k as isize - $j as isize), vld1q_u32(b.add($j)));
                    $(mac!(e, $v, 0, x, y); mac!(o, $v, 1, x, y); mac!(e, $v, 2, x, y); mac!(o, $v, 3, x, y);)*
                }};
            }
            let (mut j, end) = (j0, if hi { j1 - 12 } else { j1 });
            if lo {
                group!(j, 0);
                group!(j + 4, 0 1);
                group!(j + 8, 0 1 2);
                j += 12;
            }
            while j < end {
                group!(j, 0 1 2 3);
                j += 4;
            }
            if hi {
                group!(end, 1 2 3);
                group!(end + 4, 2 3);
                group!(end + 8, 3);
            }
            core::array::from_fn(|i| vaddq_u64(e[i], o[i]))
        }

        #[inline(always)]
        unsafe fn pack(c: &[uint64x2_t; 8], carry: u64, out: *mut u64) -> u64 {
            macro_rules! at {
                ($($i:literal)*) => { [$(vgetq_lane_u64::<{ $i % 2 }>(c[$i / 2])),*] };
            }
            pack28(at!(0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15), carry, out)
        }

        #[inline(always)]
        unsafe fn panel(
            a: &[u64],
            da: *mut u32,
            db: *const u32,
            q: usize,
            n: usize,
            out: *mut u64,
        ) -> u64 {
            let p = unpack_padded(0, a, da);
            let (len, mut carry, mut top) = (n - 1, 0u64, 0u64);
            for (i, at) in (0..n).step_by(7).enumerate() {
                let k = 16 * i;
                let j0 = k.saturating_sub(p);
                let j1 = (k + 16).min(q).max(j0);
                let lo = k >= p && j0 + 12 <= j1;
                let hi = k + 16 <= q && j1 - j0 >= if lo { 24 } else { 12 };
                let c = strip(da, db, k, j0, j1, lo, hi);
                if at + 7 <= len {
                    carry = pack(&c, carry, out.add(at));
                } else {
                    let mut t = [0u64; 7];
                    carry = pack(&c, carry, t.as_mut_ptr());
                    store_tail(out, at, len, &t, &mut top);
                }
            }
            top
        }

        // Continuous streaming loop for `a.len() > STRIP28_MAX_S`: slides a 2-chunk `a`-digit
        // window across `a`, keeping `carry` intact without overlap `add_buf` or panel copies.
        #[inline(never)]
        unsafe fn stream(a: &[u64], db: *const u32, q: usize, n: usize, out: *mut u64) -> u64 {
            let (al, len) = (a.len(), n - 1);
            let mut da_buf = MaybeUninit::<AlignedBuf<u32, { 2 * D_CHUNK + 2 * PAD }>>::uninit();
            let da = (da_buf.as_mut_ptr() as *mut u32).add(PAD);
            let p0 = unpack_padded(0, &a[..STRIP28_MAX_S], da);
            debug_assert_eq!(p0, D_CHUNK);
            let (mut carry, mut top) = (0u64, 0u64);
            for (i, at) in (0..STRIP28_MAX_S).step_by(7).enumerate() {
                let k = 16 * i;
                let j1 = (k + 16).min(q);
                let hi = k + 16 <= q && j1 >= 12;
                let c = strip(da, db, k, 0, j1, false, hi);
                carry = pack(&c, carry, out.add(at));
            }
            let mut off = STRIP28_MAX_S;
            while off < al {
                if off > STRIP28_MAX_S {
                    core::ptr::copy(da.add(D_CHUNK), da, D_CHUNK);
                }
                let pl = (al - off).min(STRIP28_MAX_S);
                let p_cur = unpack_right(&a[off..off + pl], da.add(D_CHUNK));
                let p = D_CHUNK + p_cur;
                let end_at = if off + pl < al {
                    off + STRIP28_MAX_S
                } else {
                    n
                };
                for (i, at) in (off..end_at).step_by(7).enumerate() {
                    let k = D_CHUNK + 16 * i;
                    let j0 = k.saturating_sub(p);
                    let j1 = (k + 16).min(q).max(j0);
                    let lo = k >= p && j0 + 12 <= j1;
                    let c = strip(da, db, k, j0, j1, lo, false);
                    if at + 7 <= len {
                        carry = pack(&c, carry, out.add(at));
                    } else {
                        let mut t = [0u64; 7];
                        carry = pack(&c, carry, t.as_mut_ptr());
                        store_tail(out, at, len, &t, &mut top);
                    }
                }
                off += STRIP28_MAX_S;
            }
            top
        }

        #[inline(always)]
        unsafe fn window(
            da: *const u32,
            db: *const u32,
            p: usize,
            q: usize,
            mut k: usize,
            limbs: usize,
            t: *mut u64,
        ) {
            let mut carry = 0u64;
            for at in (0..limbs).step_by(7) {
                let j0 = k.saturating_sub(p);
                let j1 = (k + 16).min(q).max(j0);
                let lo = k >= p && j0 + 12 <= j1;
                let hi = k + 16 <= q && j1 - j0 >= if lo { 24 } else { 12 };
                carry = pack(&strip(da, db, k, j0, j1, lo, hi), carry, t.add(at));
                k += 16;
            }
        }

        struct SqrState {
            diag: [u32; 32],
            carry: u64,
        }

        #[inline(always)]
        unsafe fn sqr_setup(x: &[u64], da: *mut u32, db2: *mut u32) -> usize {
            let p = unpack_padded(0, x, da);
            for i in (0..p).step_by(4) {
                vst1q_u32(db2.add(i), vshlq_n_u32::<1>(vld1q_u32(da.add(i))));
            }
            pad_zeros(db2, p);
            p
        }

        #[inline(always)]
        fn sqr_state() -> SqrState {
            SqrState {
                diag: [0u32; 32],
                carry: 0,
            }
        }

        macro_rules! sqr_strip {
            ($da:expr, $db2:expr, $p:expr, $i:expr, $st:expr, $dst:expr) => {{
                let (da, db2, p, i, dst) = ($da, $db2, $p, $i, $dst);
                let (k, h) = (16 * i, 8 * i);
                let j0 = k.saturating_sub(p);
                let j1 = h.min(p).max(j0);
                let mut c = strip(da, db2, k, j0, j1, k >= p && j0 + 12 <= j1, false);
                if h < p {
                    let diag_ptr = $st.diag.as_mut_ptr().add(16);
                    core::ptr::copy_nonoverlapping(da.add(h), diag_ptr, 16);
                    let dc = strip(diag_ptr, da.add(h), 0, 0, 16, false, true);
                    for m in 0..8 {
                        c[m] = vaddq_u64(c[m], dc[m]);
                    }
                }
                $st.carry = pack(&c, $st.carry, dst);
            }};
        }

        define_strip_entries!(
            attrs = [],
            unsafe = [],
            mul = mul_neon_strips,
            mid = mid_neon_strips,
            hi = hi_neon_strips,
            sqr = sqr_neon_strips,
            hi_sqr = hi_sqr_neon_strips,
            elem = u32,
            max_s = STRIP28_MAX_S,
            w_limbs = 7,
            w_digs = 16,
            pad = PAD,
            dig = DIG,
            hi_dig = HI_DIG,
            mid_dig = MID_DIG,
            panel = panel,
            stream = stream,
            window = window,
            sqr_strip = sqr_strip,
        );
    }

    #[cfg(target_arch = "aarch64")]
    pub(crate) use neon28::{
        hi_neon_strips, hi_sqr_neon_strips, mid_neon_strips, mul_neon_strips, sqr_neon_strips,
    };

    // ─── x86-64 AVX2 28-bit Output Strips ───────────────────────────────────────

    #[cfg(target_arch = "x86_64")]
    mod avx2_28 {
        use super::*;
        use core::arch::x86_64::*;

        const PAD: usize = 24;
        const D_CHUNK: usize = STRIP28_MAX_S * 64 / 28;
        const DIG: usize = D_CHUNK + 8;
        const HI_DIG: usize = (STRIP28_MAX_S + 8) * 64 / 28 + 8;
        const MID_DIG: usize = (2 * STRIP28_MAX_S + 6) * 64 / 28 + 8;

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn pad_right(d: *mut u32, count: usize) {
            let zero = _mm_setzero_si128();
            for i in 0..PAD / 4 {
                _mm_storeu_si128(d.add(count + 4 * i) as *mut __m128i, zero);
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn pad_zeros(d: *mut u32, count: usize) {
            let zero = _mm_setzero_si128();
            for i in 0..PAD / 4 {
                _mm_storeu_si128(d.sub(PAD).add(4 * i) as *mut __m128i, zero);
                _mm_storeu_si128(d.add(count + 4 * i) as *mut __m128i, zero);
            }
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn unpack_padded(z: usize, x: &[u64], d: *mut u32) -> usize {
            let idx = _mm_setr_epi8(0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13);
            let sh = _mm_setr_epi32(0, 4, 0, 4);
            let mask = _mm_set1_epi32((1 << 28) - 1);
            unpack_padded_body!(
                z,
                x,
                d,
                7,
                16,
                14,
                16,
                48,
                |p, o| {
                    let v = _mm_shuffle_epi8(_mm_loadu_si128(p as *const __m128i), idx);
                    _mm_storeu_si128(
                        o as *mut __m128i,
                        _mm_and_si128(_mm_srlv_epi32(v, sh), mask),
                    );
                },
                pad_zeros
            )
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn unpack_right(x: &[u64], d: *mut u32) -> usize {
            let idx = _mm_setr_epi8(0, 1, 2, 3, 3, 4, 5, 6, 7, 8, 9, 10, 10, 11, 12, 13);
            let sh = _mm_setr_epi32(0, 4, 0, 4);
            let mask = _mm_set1_epi32((1 << 28) - 1);
            unpack_padded_body!(
                0,
                x,
                d,
                7,
                16,
                14,
                16,
                48,
                |p, o| {
                    let v = _mm_shuffle_epi8(_mm_loadu_si128(p as *const __m128i), idx);
                    _mm_storeu_si128(
                        o as *mut __m128i,
                        _mm_and_si128(_mm_srlv_epi32(v, sh), mask),
                    );
                },
                pad_right
            )
        }

        // s[0..2] = even columns, s[2..4] = odd columns; 2x unrolled over `b` so each `vmovdqu`
        // feeds both halves via `vpmuludq` with halved loop overhead and zero spills (11 YMM live).
        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn strip_add(
            mut a: *const u32,
            mut b: *const u32,
            steps: usize,
            s: &mut [__m256i; 4],
        ) {
            if steps == 0 {
                return;
            }
            let [mut s0, mut s1, mut s2, mut s3] = *s;
            let mut d = _mm256_set1_epi32(*b as i32);
            let mut rem = steps;
            while rem >= 2 {
                let e = _mm256_set1_epi32(*b.add(1) as i32);
                let f = _mm256_set1_epi32(*b.add(2) as i32);
                let x0 = _mm256_loadu_si256(a as *const __m256i);
                let y0 = _mm256_loadu_si256(a.add(8) as *const __m256i);
                s0 = _mm256_add_epi64(s0, _mm256_mul_epu32(x0, d));
                s1 = _mm256_add_epi64(s1, _mm256_mul_epu32(y0, d));
                s2 = _mm256_add_epi64(s2, _mm256_mul_epu32(x0, e));
                s3 = _mm256_add_epi64(s3, _mm256_mul_epu32(y0, e));
                let x1 = _mm256_loadu_si256(a.sub(1) as *const __m256i);
                let y1 = _mm256_loadu_si256(a.add(7) as *const __m256i);
                s0 = _mm256_add_epi64(s0, _mm256_mul_epu32(x1, e));
                s1 = _mm256_add_epi64(s1, _mm256_mul_epu32(y1, e));
                s2 = _mm256_add_epi64(s2, _mm256_mul_epu32(x1, f));
                s3 = _mm256_add_epi64(s3, _mm256_mul_epu32(y1, f));
                a = a.sub(2);
                b = b.add(2);
                d = f;
                rem -= 2;
            }
            if rem != 0 {
                let e = _mm256_set1_epi32(*b.add(1) as i32);
                let x = _mm256_loadu_si256(a as *const __m256i);
                let y = _mm256_loadu_si256(a.add(8) as *const __m256i);
                s0 = _mm256_add_epi64(s0, _mm256_mul_epu32(x, d));
                s1 = _mm256_add_epi64(s1, _mm256_mul_epu32(y, d));
                s2 = _mm256_add_epi64(s2, _mm256_mul_epu32(x, e));
                s3 = _mm256_add_epi64(s3, _mm256_mul_epu32(y, e));
            }
            *s = [s0, s1, s2, s3];
        }

        macro_rules! pack {
            ($s:expr, $carry:expr, $out:expr) => {{
                let mut v = [[0u64; 4]; 4];
                for i in 0..4 {
                    _mm256_storeu_si256(v[i].as_mut_ptr() as *mut __m256i, $s[i]);
                }
                let ([c0, c2, c4, c6], [c8, ca, cc, ce]) = (v[0], v[1]);
                let ([c1, c3, c5, c7], [c9, cb, cd, cf]) = (v[2], v[3]);
                pack28(
                    [
                        c0, c1, c2, c3, c4, c5, c6, c7, c8, c9, ca, cb, cc, cd, ce, cf,
                    ],
                    $carry,
                    $out,
                )
            }};
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn panel(
            a: &[u64],
            da: *mut u32,
            db: *const u32,
            q: usize,
            n: usize,
            out: *mut u64,
        ) -> u64 {
            let p = unpack_padded(0, a, da);
            let (len, mut carry, mut top) = (n - 1, 0u64, 0u64);
            for (i, at) in (0..n).step_by(7).enumerate() {
                let k = (16 * i) as isize;
                let j0 = (k + 1 - p as isize).max(-1);
                let j1 = (k + 16).min(q as isize).max(j0);
                let mut s = [_mm256_setzero_si256(); 4];
                strip_add(da.offset(k - j0), db.offset(j0), (j1 - j0) as usize, &mut s);
                if at + 7 <= len {
                    carry = pack!(s, carry, out.add(at));
                } else {
                    let mut t = [0u64; 7];
                    carry = pack!(s, carry, t.as_mut_ptr());
                    store_tail(out, at, len, &t, &mut top);
                }
            }
            top
        }

        #[inline(never)]
        #[target_feature(enable = "avx2")]
        unsafe fn stream(a: &[u64], db: *const u32, q: usize, n: usize, out: *mut u64) -> u64 {
            let (al, len) = (a.len(), n - 1);
            let mut da_buf = MaybeUninit::<AlignedBuf<u32, { 2 * D_CHUNK + 2 * PAD }>>::uninit();
            let da = (da_buf.as_mut_ptr() as *mut u32).add(PAD);
            let p0 = unpack_padded(0, &a[..STRIP28_MAX_S], da);
            debug_assert_eq!(p0, D_CHUNK);
            let (mut carry, mut top) = (0u64, 0u64);
            for (i, at) in (0..STRIP28_MAX_S).step_by(7).enumerate() {
                let k = (16 * i) as isize;
                let j0 = -1isize;
                let j1 = (k + 16).min(q as isize).max(j0);
                let mut s = [_mm256_setzero_si256(); 4];
                strip_add(da.offset(k - j0), db.offset(j0), (j1 - j0) as usize, &mut s);
                carry = pack!(s, carry, out.add(at));
            }
            let mut off = STRIP28_MAX_S;
            while off < al {
                if off > STRIP28_MAX_S {
                    core::ptr::copy(da.add(D_CHUNK), da, D_CHUNK);
                }
                let pl = (al - off).min(STRIP28_MAX_S);
                let p_cur = unpack_right(&a[off..off + pl], da.add(D_CHUNK));
                let p = (D_CHUNK + p_cur) as isize;
                let end_at = if off + pl < al {
                    off + STRIP28_MAX_S
                } else {
                    n
                };
                for (i, at) in (off..end_at).step_by(7).enumerate() {
                    let k = (D_CHUNK + 16 * i) as isize;
                    let j0 = (k + 1 - p).max(-1);
                    let j1 = (k + 16).min(q as isize).max(j0);
                    let mut s = [_mm256_setzero_si256(); 4];
                    strip_add(da.offset(k - j0), db.offset(j0), (j1 - j0) as usize, &mut s);
                    if at + 7 <= len {
                        carry = pack!(s, carry, out.add(at));
                    } else {
                        let mut t = [0u64; 7];
                        carry = pack!(s, carry, t.as_mut_ptr());
                        store_tail(out, at, len, &t, &mut top);
                    }
                }
                off += STRIP28_MAX_S;
            }
            top
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn window(
            da: *const u32,
            db: *const u32,
            p: usize,
            q: usize,
            k0: usize,
            limbs: usize,
            t: *mut u64,
        ) {
            let (mut k, mut carry) = (k0 as isize, 0u64);
            for at in (0..limbs).step_by(7) {
                let j0 = (k + 1 - p as isize).max(-1);
                let j1 = (k + 16).min(q as isize).max(j0);
                let mut s = [_mm256_setzero_si256(); 4];
                strip_add(da.offset(k - j0), db.offset(j0), (j1 - j0) as usize, &mut s);
                carry = pack!(s, carry, t.add(at));
                k += 16;
            }
        }

        struct SqrState {
            ta: [u32; 48],
            tb: [u32; 18],
            carry: u64,
        }

        #[inline]
        #[target_feature(enable = "avx2")]
        unsafe fn sqr_setup(x: &[u64], da: *mut u32, db2: *mut u32) -> usize {
            let p = unpack_padded(0, x, da);
            for i in (0..p).step_by(4) {
                let v = _mm_loadu_si128(da.add(i) as *const __m128i);
                _mm_storeu_si128(db2.add(i) as *mut __m128i, _mm_slli_epi32::<1>(v));
            }
            pad_zeros(db2, p);
            p
        }

        #[inline(always)]
        fn sqr_state() -> SqrState {
            SqrState {
                ta: [0u32; 48],
                tb: [0u32; 18],
                carry: 0,
            }
        }

        macro_rules! sqr_strip {
            ($da:expr, $db2:expr, $p:expr, $i:expr, $st:expr, $dst:expr) => {{
                let (da, db2, p, i, dst) = ($da, $db2, $p, $i, $dst);
                let (k, h) = ((16 * i) as isize, 8 * i);
                let j0 = (k + 1 - p as isize).max(-1);
                let j1 = (h.min(p) as isize).max(j0);
                let mut s = [_mm256_setzero_si256(); 4];
                if j1 > j0 {
                    // Zero db2[h] briefly so odd-column lookahead `b[j + 1]` at `j = h - 1` stays < h.
                    let saved = *db2.add(h);
                    *db2.add(h) = 0;
                    strip_add(
                        da.offset(k - j0),
                        db2.offset(j0),
                        (j1 - j0) as usize,
                        &mut s,
                    );
                    *db2.add(h) = saved;
                }
                if h < p {
                    core::ptr::copy_nonoverlapping(da.add(h), $st.ta.as_mut_ptr().add(16), 16);
                    core::ptr::copy_nonoverlapping(da.add(h), $st.tb.as_mut_ptr().add(1), 16);
                    strip_add($st.ta.as_ptr().add(17), $st.tb.as_ptr(), 16, &mut s);
                }
                $st.carry = pack!(s, $st.carry, dst);
            }};
        }

        define_strip_entries!(
            attrs = [target_feature(enable = "avx2")],
            unsafe = [unsafe],
            mul = mul_avx2_strips,
            mid = mid_avx2_strips,
            hi = hi_avx2_strips,
            sqr = sqr_avx2_strips,
            hi_sqr = hi_sqr_avx2_strips,
            elem = u32,
            max_s = STRIP28_MAX_S,
            w_limbs = 7,
            w_digs = 16,
            pad = PAD,
            dig = DIG,
            hi_dig = HI_DIG,
            mid_dig = MID_DIG,
            panel = panel,
            stream = stream,
            window = window,
            sqr_strip = sqr_strip,
        );
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) use avx2_28::{
        hi_avx2_strips, hi_sqr_avx2_strips, mid_avx2_strips, mul_avx2_strips, sqr_avx2_strips,
    };

    // ─── x86-64 AVX2 + FMA 48-bit 5-op Split Output Strips ──────────────────────

    #[cfg(target_arch = "x86_64")]
    mod fma48 {
        use super::*;
        use core::arch::x86_64::*;

        const PAD: usize = 8;
        const D_CHUNK: usize = STRIP48_MAX_S * 4 / 3;
        const DIG: usize = D_CHUNK + 8;
        const HI_DIG: usize = (STRIP48_MAX_S + 7) * 4 / 3 + 8;
        const MID_DIG: usize = (2 * STRIP48_MAX_S + 6) * 4 / 3 + 8;

        const ONE: f64 = (1u64 << 52) as f64;
        const C: f64 = (1u128 << 100) as f64;
        const D: f64 = (3u64 << 51) as f64;
        const Q: u64 = 1 << 13;
        const INIT_L: i64 = ((Q << 48) - Q) as i64;

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn pad_right(d: *mut f64, count: usize) {
            let zero = _mm256_setzero_pd();
            for i in (0..PAD).step_by(4) {
                _mm256_storeu_pd(d.add(count + i), zero);
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn pad_zeros(d: *mut f64, count: usize) {
            let zero = _mm256_setzero_pd();
            for i in (0..PAD).step_by(4) {
                _mm256_storeu_pd(d.sub(PAD).add(i), zero);
                _mm256_storeu_pd(d.add(count + i), zero);
            }
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack_padded(z: usize, x: &[u64], d: *mut f64) -> usize {
            let idx = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                0, 1, 2, 3, 4, 5, -1, -1, 6, 7, 8, 9, 10, 11, -1, -1,
            ));
            let one = _mm256_set1_pd(ONE);
            unpack_padded_body!(
                z,
                x,
                d,
                6,
                8,
                24,
                28,
                80,
                |p, o| {
                    let v = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(p as *const __m128i)),
                        _mm_loadu_si128(p.add(12) as *const __m128i),
                    );
                    let v = _mm256_castsi256_pd(_mm256_shuffle_epi8(v, idx));
                    _mm256_storeu_pd(o, _mm256_sub_pd(_mm256_or_pd(v, one), one));
                },
                pad_zeros
            )
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn unpack_right(x: &[u64], d: *mut f64) -> usize {
            let idx = _mm256_broadcastsi128_si256(_mm_setr_epi8(
                0, 1, 2, 3, 4, 5, -1, -1, 6, 7, 8, 9, 10, 11, -1, -1,
            ));
            let one = _mm256_set1_pd(ONE);
            unpack_padded_body!(
                0,
                x,
                d,
                6,
                8,
                24,
                28,
                80,
                |p, o| {
                    let v = _mm256_inserti128_si256::<1>(
                        _mm256_castsi128_si256(_mm_loadu_si128(p as *const __m128i)),
                        _mm_loadu_si128(p.add(12) as *const __m128i),
                    );
                    let v = _mm256_castsi256_pd(_mm256_shuffle_epi8(v, idx));
                    _mm256_storeu_pd(o, _mm256_sub_pd(_mm256_or_pd(v, one), one));
                },
                pad_right
            )
        }

        // 5-op FMA split accumulation; exact under all four IEEE 754 FP rounding modes.
        // 2x unrolled over `b` with direct pointer increments to eliminate indexed broadcasts
        // and amortize loop control.
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn strip_acc(
            mut a: *const f64,
            mut b: *const f64,
            mut steps: usize,
            acc: &mut [__m256i; 4],
        ) {
            if steps == 0 {
                return;
            }
            let n = steps as u64;
            let dl = _mm256_set1_epi64x(n.wrapping_mul(D.to_bits()).wrapping_neg() as i64);
            let dh = _mm256_set1_epi64x(n.wrapping_mul(C.to_bits()).wrapping_neg() as i64);
            let mut l0 = _mm256_add_epi64(acc[0], dl);
            let mut l1 = _mm256_add_epi64(acc[1], dl);
            let mut h0 = _mm256_add_epi64(acc[2], dh);
            let mut h1 = _mm256_add_epi64(acc[3], dh);
            let (c, k) = (_mm256_set1_pd(C), _mm256_set1_pd(C + D));
            while steps >= 2 {
                let x0 = _mm256_loadu_pd(a);
                let y0 = _mm256_loadu_pd(a.add(4));
                let d0 = _mm256_broadcast_sd(&*b);
                let u0 = _mm256_fmadd_pd(x0, d0, c);
                let v0 = _mm256_fmadd_pd(y0, d0, c);
                let x1 = _mm256_loadu_pd(a.sub(1));
                let y1 = _mm256_loadu_pd(a.add(3));
                let d1 = _mm256_broadcast_sd(&*b.add(1));
                h0 = _mm256_add_epi64(h0, _mm256_castpd_si256(u0));
                h1 = _mm256_add_epi64(h1, _mm256_castpd_si256(v0));
                l0 = _mm256_add_epi64(
                    l0,
                    _mm256_castpd_si256(_mm256_fmadd_pd(x0, d0, _mm256_sub_pd(k, u0))),
                );
                l1 = _mm256_add_epi64(
                    l1,
                    _mm256_castpd_si256(_mm256_fmadd_pd(y0, d0, _mm256_sub_pd(k, v0))),
                );
                let u1 = _mm256_fmadd_pd(x1, d1, c);
                let v1 = _mm256_fmadd_pd(y1, d1, c);
                h0 = _mm256_add_epi64(h0, _mm256_castpd_si256(u1));
                h1 = _mm256_add_epi64(h1, _mm256_castpd_si256(v1));
                l0 = _mm256_add_epi64(
                    l0,
                    _mm256_castpd_si256(_mm256_fmadd_pd(x1, d1, _mm256_sub_pd(k, u1))),
                );
                l1 = _mm256_add_epi64(
                    l1,
                    _mm256_castpd_si256(_mm256_fmadd_pd(y1, d1, _mm256_sub_pd(k, v1))),
                );
                a = a.sub(2);
                b = b.add(2);
                steps -= 2;
            }
            if steps != 0 {
                let (x, y, d) = (
                    _mm256_loadu_pd(a),
                    _mm256_loadu_pd(a.add(4)),
                    _mm256_broadcast_sd(&*b),
                );
                let (u, v) = (_mm256_fmadd_pd(x, d, c), _mm256_fmadd_pd(y, d, c));
                h0 = _mm256_add_epi64(h0, _mm256_castpd_si256(u));
                h1 = _mm256_add_epi64(h1, _mm256_castpd_si256(v));
                l0 = _mm256_add_epi64(
                    l0,
                    _mm256_castpd_si256(_mm256_fmadd_pd(x, d, _mm256_sub_pd(k, u))),
                );
                l1 = _mm256_add_epi64(
                    l1,
                    _mm256_castpd_si256(_mm256_fmadd_pd(y, d, _mm256_sub_pd(k, v))),
                );
            }
            *acc = [l0, l1, h0, h1];
        }

        // Shifts `h` by one lane in YMM (`[prev_h1[3], h0[0..3], h1[0..3]]`) and adds `l + h_shifted`
        // before extracting to GPRs, halving cross-domain XMM->GPR Port-5 transfers from 16 to 8.
        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn pack(
            acc: &[__m256i; 4],
            prev_h1: __m256i,
            carry_in: u64,
        ) -> ([u64; 6], __m256i, u64) {
            let hs0 =
                _mm256_alignr_epi8::<8>(acc[2], _mm256_permute2x128_si256::<0x03>(acc[2], prev_h1));
            let hs1 =
                _mm256_alignr_epi8::<8>(acc[3], _mm256_permute2x128_si256::<0x21>(acc[2], acc[3]));
            let mut c = [0u64; 8];
            _mm256_storeu_si256(
                c.as_mut_ptr() as *mut __m256i,
                _mm256_add_epi64(acc[0], hs0),
            );
            _mm256_storeu_si256(
                c.as_mut_ptr().add(4) as *mut __m256i,
                _mm256_add_epi64(acc[1], hs1),
            );
            let x = [
                c[0] + carry_in,
                c[2] << 32,
                c[2] >> 32,
                c[4],
                c[6] << 32,
                c[6] >> 32,
            ];
            let y = [
                c[1] << 48,
                c[1] >> 16,
                c[3] << 16,
                c[3] >> 48 | c[5] << 48,
                c[5] >> 16,
                c[7] << 16,
            ];
            let (mut r, mut f) = ([0u64; 6], 0u8);
            for i in 0..6 {
                f = _addcarry_u64(f, x[i], y[i], &mut r[i]);
            }
            (r, acc[3], (c[7] >> 48) + f as u64)
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn panel(
            a: &[u64],
            da: *mut f64,
            db: *const f64,
            q: usize,
            n: usize,
            out: *mut u64,
        ) -> u64 {
            let p = unpack_padded(0, a, da);
            let (len, mut carry, mut top) = (n - 1, Q, 0u64);
            let (init_l, zero) = (_mm256_set1_epi64x(INIT_L), _mm256_setzero_si256());
            let mut prev_h1 = zero;
            for (i, at) in (0..n).step_by(6).enumerate() {
                let k = 8 * i;
                let j0 = (k + 1).saturating_sub(p);
                let j1 = (k + 8).min(q).max(j0);
                let mut acc = [init_l, init_l, zero, zero];
                strip_acc(
                    da.offset(k as isize - j0 as isize),
                    db.add(j0),
                    j1 - j0,
                    &mut acc,
                );
                let (r, nh, nc) = pack(&acc, prev_h1, carry);
                (prev_h1, carry) = (nh, nc);
                if at + 6 <= len {
                    (out.add(at) as *mut [u64; 6]).write(r);
                } else {
                    store_tail(out, at, len, &r, &mut top);
                }
            }
            top
        }

        #[inline(never)]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn stream(a: &[u64], db: *const f64, q: usize, n: usize, out: *mut u64) -> u64 {
            let (al, len) = (a.len(), n - 1);
            let mut da_buf = MaybeUninit::<AlignedBuf<f64, { 2 * D_CHUNK + 2 * PAD }>>::uninit();
            let da = (da_buf.as_mut_ptr() as *mut f64).add(PAD);
            let p0 = unpack_padded(0, &a[..STRIP48_MAX_S], da);
            debug_assert_eq!(p0, D_CHUNK);
            let (mut carry, mut top) = (Q, 0u64);
            let (init_l, zero) = (_mm256_set1_epi64x(INIT_L), _mm256_setzero_si256());
            let mut prev_h1 = zero;
            for (i, at) in (0..STRIP48_MAX_S).step_by(6).enumerate() {
                let k = 8 * i;
                let j1 = (k + 8).min(q);
                let mut acc = [init_l, init_l, zero, zero];
                strip_acc(da.add(k), db, j1, &mut acc);
                let (r, nh, nc) = pack(&acc, prev_h1, carry);
                (prev_h1, carry) = (nh, nc);
                (out.add(at) as *mut [u64; 6]).write(r);
            }
            let mut off = STRIP48_MAX_S;
            while off < al {
                if off > STRIP48_MAX_S {
                    core::ptr::copy(da.add(D_CHUNK), da, D_CHUNK);
                }
                let pl = (al - off).min(STRIP48_MAX_S);
                let p_cur = unpack_right(&a[off..off + pl], da.add(D_CHUNK));
                let p = D_CHUNK + p_cur;
                let end_at = if off + pl < al {
                    off + STRIP48_MAX_S
                } else {
                    n
                };
                for (i, at) in (off..end_at).step_by(6).enumerate() {
                    let k = D_CHUNK + 8 * i;
                    let j0 = (k + 1).saturating_sub(p);
                    let j1 = (k + 8).min(q).max(j0);
                    let mut acc = [init_l, init_l, zero, zero];
                    strip_acc(
                        da.offset(k as isize - j0 as isize),
                        db.add(j0),
                        j1 - j0,
                        &mut acc,
                    );
                    let (r, nh, nc) = pack(&acc, prev_h1, carry);
                    (prev_h1, carry) = (nh, nc);
                    if at + 6 <= len {
                        (out.add(at) as *mut [u64; 6]).write(r);
                    } else {
                        store_tail(out, at, len, &r, &mut top);
                    }
                }
                off += STRIP48_MAX_S;
            }
            top
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn window(
            da: *const f64,
            db: *const f64,
            p: usize,
            q: usize,
            mut k: usize,
            limbs: usize,
            t: *mut u64,
        ) {
            let mut carry = Q;
            let (init_l, zero) = (_mm256_set1_epi64x(INIT_L), _mm256_setzero_si256());
            let mut prev_h1 = zero;
            for at in (0..limbs).step_by(6) {
                let j0 = (k + 1).saturating_sub(p);
                let j1 = (k + 8).min(q).max(j0);
                let mut acc = [init_l, init_l, zero, zero];
                strip_acc(
                    da.offset(k as isize - j0 as isize),
                    db.add(j0),
                    j1 - j0,
                    &mut acc,
                );
                let (r, nh, nc) = pack(&acc, prev_h1, carry);
                (prev_h1, carry) = (nh, nc);
                (t.add(at) as *mut [u64; 6]).write(r);
                k += 8;
            }
        }

        struct SqrState {
            ta: AlignedBuf<f64, 24>,
            prev_h1: __m256i,
            carry: u64,
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn sqr_setup(x: &[u64], da: *mut f64, db2: *mut f64) -> usize {
            let p = unpack_padded(0, x, da);
            let two = _mm256_set1_pd(2.0);
            for i in (0..p).step_by(4) {
                _mm256_storeu_pd(db2.add(i), _mm256_mul_pd(_mm256_loadu_pd(da.add(i)), two));
            }
            pad_zeros(db2, p);
            p
        }

        #[inline]
        #[target_feature(enable = "avx2,fma")]
        unsafe fn sqr_state() -> SqrState {
            SqrState {
                ta: AlignedBuf([0.0f64; 24]),
                prev_h1: _mm256_setzero_si256(),
                carry: Q,
            }
        }

        macro_rules! sqr_strip {
            ($da:expr, $db2:expr, $p:expr, $i:expr, $st:expr, $dst:expr) => {{
                let (da, db2, p, i, dst) = ($da, $db2, $p, $i, $dst);
                let (init_l, zero) = (_mm256_set1_epi64x(INIT_L), _mm256_setzero_si256());
                let (k, h) = (8 * i, 4 * i);
                let j0 = (k + 1).saturating_sub(p);
                let j1 = h.min(p).max(j0);
                let mut acc = [init_l, init_l, zero, zero];
                strip_acc(
                    da.offset(k as isize - j0 as isize),
                    db2.add(j0),
                    j1 - j0,
                    &mut acc,
                );
                if h < p {
                    core::ptr::copy_nonoverlapping(da.add(h), $st.ta.0.as_mut_ptr().add(8), 8);
                    strip_acc($st.ta.0.as_ptr().add(8), da.add(h), 8, &mut acc);
                }
                let (r, nh, nc) = pack(&acc, $st.prev_h1, $st.carry);
                ($st.prev_h1, $st.carry) = (nh, nc);
                (dst as *mut [u64; 6]).write(r);
            }};
        }

        define_strip_entries!(
            attrs = [target_feature(enable = "avx2,fma")],
            unsafe = [unsafe],
            mul = mul_fma48_strips,
            mid = mid_fma48_strips,
            hi = hi_fma48_strips,
            sqr = sqr_fma48_strips,
            hi_sqr = hi_sqr_fma48_strips,
            elem = f64,
            max_s = STRIP48_MAX_S,
            w_limbs = 6,
            w_digs = 8,
            pad = PAD,
            dig = DIG,
            hi_dig = HI_DIG,
            mid_dig = MID_DIG,
            panel = panel,
            stream = stream,
            window = window,
            sqr_strip = sqr_strip,
        );
    }

    #[cfg(target_arch = "x86_64")]
    pub(crate) use fma48::{
        hi_fma48_strips, hi_sqr_fma48_strips, mid_fma48_strips, mul_fma48_strips, sqr_fma48_strips,
    };
}

// Harmonic-mean gate `2*a*b/(a+b) >= min` in u128 so arbitrary knob values never overflow.
#[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
fn harmonic_gate(a: usize, b: usize, min: usize) -> bool {
    min < BASE_NEVER && b >= 4 && 2 * (a as u128) * (b as u128) >= (min as u128) * ((a + b) as u128)
}

#[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
macro_rules! try_simd_strip {
    ($cond:expr, $fits:expr, $neon:ident, $fma:ident, $avx2:ident, ($($arg:expr),+)) => {{
        if $cond {
            #[cfg(target_arch = "aarch64")]
            if $fits(strips::STRIP28_MAX_S) {
                return strips::$neon($($arg),+);
            }
            #[cfg(target_arch = "x86_64")]
            {
                if k::base::x86_fma_strips() && avx2_fma_available() {
                    if $fits(strips::STRIP48_MAX_S) {
                        return unsafe { strips::$fma($($arg),+) };
                    }
                } else if $fits(strips::STRIP28_MAX_S) && avx2_available() {
                    return unsafe { strips::$avx2($($arg),+) };
                }
            }
        }
    }};
}

pub fn mul_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let (a, b) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let (al, bl) = (a.len(), b.len());
    let len = al + bl - 1;
    assert!(
        out.len() >= len,
        "out is not large enough for multiplication"
    );
    if al == bl && al <= 4 {
        return match al {
            1 => {
                let t = a[0] as u128 * b[0] as u128;
                out[0] = t as u64;
                absorb_top(out, 1, (t >> 64) as u64)
            }
            2 => {
                let top = mul_fixed_eq::<2>(a, b, out);
                absorb_top(out, 3, top)
            }
            3 => mul_fixed_3_buf(a, b, out),
            4 => mul_fixed_4_buf(a, b, out),
            _ => unreachable!(),
        };
    }
    if bl == 1 {
        return mul_set1_buf(a, b[0], out);
    }
    if bl == 2 {
        return mul_set2_buf(a, b[0], b[1], out);
    }
    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    try_simd_strip!(
        harmonic_gate(al, bl, k::base::simd_mul_min()),
        |cap| bl <= cap,
        mul_neon_strips,
        mul_fma48_strips,
        mul_avx2_strips,
        (a, b, out)
    );
    if bl >= 4 && al <= k::base::four_row_max() {
        return mul_buf_four(a, b, out);
    }
    mul_buf_single(a, b, out)
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn mul_buf_by_four_rows(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    let (a, b) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let len = a.len() + b.len() - 1;
    assert!(out.len() >= len && b.len() >= 4);
    mul_buf_four(a, b, out)
}

// Copy-free thin products (s = 1, 2): write out[..l + s - 1] directly from `long` and return the
// top limb (or absorb it into `out[l + s - 1]` if `out` is wider) without copying `long` into
// `out` first.
#[inline(always)]
fn mul_set1_buf(long: &[u64], s0: u64, out: &mut [u64]) -> u64 {
    assert!(
        out.len() >= long.len(),
        "out is not large enough for multiplication"
    );
    mul_set(out, long, s0)
}

#[inline(always)]
fn mul_set2_rows<K: Rows>(long: &[u64], p0: u64, p1: u64, out: &mut [u64]) -> u64 {
    let l = long.len();
    assert!(
        out.len() >= l + 1,
        "out is not large enough for multiplication"
    );
    let top = if p1 == 0 {
        out[l] = if p0 == 0 {
            out[..l].fill(0);
            0
        } else {
            unsafe { K::set(p0, long, out) }
        };
        0
    } else {
        let top = unsafe { K::set2(p0, p1, long, out) };
        out[l] = top as u64;
        (top >> 64) as u64
    };
    absorb_top(out, l + 1, top)
}

rows_dispatch!(
    fn mul_set2_buf(long: &[u64], p0: u64, p1: u64, out: &mut [u64]) -> u64 = mul_set2_rows
);

// KARATSUBA MULTIPLICATION: O(l^a - (l-s)^a), unbalanced O(l s^(a-1)), a = log2(3).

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

#[inline(always)]
fn addsub_into_uninit<'a, const ADD: bool>(
    d: &'a mut [MaybeUninit<u64>],
    x: &[u64],
    y: &[u64],
) -> (&'a mut [u64], bool) {
    assert!(d.len() == x.len() && x.len() >= y.len());
    let n = y.len();
    if n == 0 {
        return (init_copy(d, x), false);
    }
    let mut c = unsafe {
        if ADD {
            add_asm(d.as_mut_ptr().cast::<u64>(), x.as_ptr(), y.as_ptr(), n)
        } else {
            sub_asm(d.as_mut_ptr().cast::<u64>(), x.as_ptr(), y.as_ptr(), n)
        }
    };
    if n < x.len() {
        let (xh, dh) = (&x[n..], &mut d[n..]);
        let mut i = 0;
        while c && i < xh.len() {
            let v;
            (v, c) = if ADD {
                xh[i].overflowing_add(1)
            } else {
                xh[i].overflowing_sub(1)
            };
            dh[i].write(v);
            i += 1;
        }
        if i < xh.len() {
            init_copy(&mut dh[i..], &xh[i..]);
        }
    }
    // SAFETY: `d[..n]` was written by `add_asm`/`sub_asm`, `d[n..n + i]` by `.write`, and
    // `d[n + i..]` by `init_copy`. Every limb of `d` is initialized.
    (unsafe { assume_init_mut(d) }, c)
}

// long + short into sum (long no shorter, sum a limb longer): the sum, a limb longer if it carries.
#[inline(always)]
fn sum_into<'a>(sum: &'a mut [u64], long: &[u64], short: &[u64]) -> &'a [u64] {
    let n = long.len();
    let carry = add_into(&mut sum[..n], long, short) as usize;
    sum[n] = carry as u64;
    &sum[..n + carry]
}

// Trims leading zeros on both operands, calls `mul` on the minimal prefix of `out`, and zeroes any
// unused tail of `out` (or all of `out` when either operand trims to empty) so callers using
// unzeroed/reused scratch buffers never observe stale or poisoned limbs.
#[inline(always)]
fn mul_trimmed_into(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    mul: impl FnOnce(&[u64], &[u64], &mut [u64]) -> u64,
) -> u64 {
    let a = &a[..buf_len(a)];
    let b = &b[..buf_len(b)];
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return 0;
    }
    let full = a.len() + b.len();
    if full <= out.len() {
        let of = mul(a, b, &mut out[..full]);
        debug_assert_eq!(of, 0);
        out[full..].fill(0);
        0
    } else {
        mul(a, b, out)
    }
}

// Squaring counterpart of `mul_trimmed_into`.
#[inline(always)]
fn sqr_trimmed_into(
    a: &[u64],
    out: &mut [u64],
    sqr: impl FnOnce(&[u64], &mut [u64]) -> u64,
) -> u64 {
    let a = &a[..buf_len(a)];
    if a.is_empty() {
        out.fill(0);
        return 0;
    }
    let full = 2 * a.len();
    if full <= out.len() {
        let of = sqr(a, &mut out[..full]);
        debug_assert_eq!(of, 0);
        out[full..].fill(0);
        0
    } else {
        sqr(a, out)
    }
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
    keep: &mut [MaybeUninit<u64>],
    tmp: &mut [MaybeUninit<u64>],
    mut mul: impl FnMut(&[u64], &[u64], &mut [u64], &mut [MaybeUninit<u64>]) -> u64,
) -> u64 {
    let s = b.len();
    let (a0, a1) = a.split_at(split);
    if buf_len(a0) == 0 {
        out[..split].fill(0);
        if buf_len(a1) == 0 {
            out[split..].fill(0);
            return 0;
        }
        return mul(a1, b, &mut out[split..], tmp);
    }
    if buf_len(a1) == 0 {
        mul(a0, b, &mut out[..split + s], tmp);
        out[split + s..].fill(0);
        return 0;
    }
    mul(a0, b, &mut out[..split + s], tmp);
    let overlap = init_copy(&mut keep[..s], &out[split..split + s]);
    let of = mul(a1, b, &mut out[split..], tmp);
    of + add_buf(&mut out[split..], overlap) as u64
}

fn karatsuba_core_balanced(
    a: &[u64],
    b: &[u64],
    split: usize,
    out: &mut [u64],
    cross: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    kara: &crate::tuning::table::Table2,
) -> u64 {
    let (a0, a1) = a.split_at(split);
    // z0 + (cx - z0 - z2) B^split + z2 B^(2 split) for z0 = a0 b0, z2 = a1 b1 and
    // cx = (a0 + a1)(b0 + b1). Each sum starts from its longer part (b1 passes b0 only at an odd
    // l = s). cx is under 4 B^(a1 + b_long): it fits cross, and out[split..] of an exact out as
    // b >= split + 2.
    let (b0, b1) = b.split_at(split);
    let (b_long, b_short) = if b1.len() > split { (b1, b0) } else { (b0, b1) };
    let cross = &mut cross[..a1.len() + b_long.len() + 1];
    let (a_sum, b_sum) = out[..cross.len() + 1].split_at_mut(a1.len() + 1);
    let a_s = sum_into(a_sum, a1, a0);
    let b_s = sum_into(b_sum, b_long, b_short);
    mul_trimmed_into(a_s, b_s, cross, |x, y, o| {
        karatsuba_mul(x, y, o, scratch, kara)
    });

    let (z0, z2) = out.split_at_mut(2 * split);
    mul_trimmed_into(a0, b0, z0, |x, y, o| karatsuba_mul(x, y, o, scratch, kara));
    let of = mul_trimmed_into(a1, b1, z2, |x, y, o| karatsuba_mul(x, y, o, scratch, kara));
    sub_buf(cross, &z0[..buf_len(z0)]);
    sub_buf(cross, &z2[..buf_len(z2)]);
    // z2's top limb, at z2.len() and not at its trimmed length.
    if of > 0 {
        sub_prim(&mut cross[z2.len()..], of);
    }
    of + add_buf(&mut out[split..], &cross[..buf_len(cross)]) as u64
}

fn karatsuba_core_uninit(
    a: &[u64],
    b: &[u64],
    split: usize,
    out: &mut [u64],
    cross: &mut [MaybeUninit<u64>],
    scratch: &mut [MaybeUninit<u64>],
    kara: &crate::tuning::table::Table2,
) -> u64 {
    if b.len() <= split {
        return split_mul(a, b, split, out, cross, scratch, |x, y, o, t| {
            karatsuba_mul(x, y, o, t, kara)
        });
    }
    let a1_len = a.len() - split;
    let b_long_len = (b.len() - split).max(split);
    let cross = init_zero(&mut cross[..a1_len + b_long_len + 1]);
    karatsuba_core_balanced(a, b, split, out, cross, scratch, kara)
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
    let kara = k::mul::kara();
    // SAFETY: `karatsuba_mul` and `split_mul` only write initialized limbs into `cross`/`scratch`.
    let scratch_u = unsafe { as_uninit_mut(scratch) };
    if b.len() <= split {
        let cross_u = unsafe { as_uninit_mut(cross) };
        return split_mul(a, b, split, out, cross_u, scratch_u, |x, y, o, t| {
            karatsuba_mul(x, y, o, t, kara)
        });
    }
    karatsuba_core_balanced(a, b, split, out, cross, scratch_u, kara)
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

fn karatsuba_mul(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    kara: &crate::tuning::table::Table2,
) -> u64 {
    let (long, short) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let (l, s) = (long.len(), short.len());
    if s == 0 {
        return 0;
    }
    if s == 1 {
        return mul_set1_buf(long, short[0], out);
    }
    if s == 2 {
        return mul_set2_buf(long, short[0], short[1], out);
    }
    if school_at(kara, l, s) {
        return mul_buf(long, short, out);
    }
    let (split, cross_len) = karatsuba_split(l, s);
    let (cross, rest) = scratch.split_at_mut(cross_len);
    karatsuba_core_uninit(long, short, split, out, cross, rest, kara)
}

#[inline(always)]
fn find_karatsuba_scratch_with(l: usize, s: usize, kara: &crate::tuning::table::Table2) -> usize {
    let (l, s) = (l.max(s), l.min(s));
    if s <= 2 || school_at(kara, l, s) {
        return 0;
    }
    karatsuba_level_scratch(l, s)
}

// The scratch karatsuba_mul needs for l x s, either order: none where it takes no Karatsuba level.
pub fn find_karatsuba_scratch(l: usize, s: usize) -> usize {
    find_karatsuba_scratch_with(l, s, k::mul::kara())
}

// Table-independent upper bound on a karatsuba_core level's scratch at l x s (l >= s, l >= 4).
pub fn karatsuba_level_scratch(l: usize, s: usize) -> usize {
    if s <= 3 {
        return s;
    }
    let (mut lo, mut hi, mut kept, mut need) = (l, l, 0, 0);
    loop {
        let top = hi.min(2 * s - 3);
        if lo <= top {
            // Monotone bound on scratch for any product with long side <= top.
            let (mut c, mut bound) = (top, 0);
            while c >= 4 {
                bound += 2 * c.div_ceil(2) + 1;
                c = c.div_ceil(2) + 1;
            }
            need = need.max(kept + bound);
        }
        if hi < 2 * s - 2 {
            return need;
        }
        kept += s;
        (lo, hi) = ((lo.max(2 * s - 2) / 2).max(s), hi.div_ceil(2).max(s));
    }
}

#[cfg(feature = "std")]
#[inline]
fn karatsuba_entry_dyn_with(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    kara: &crate::tuning::table::Table2,
) -> u64 {
    if long.is_empty() || short.is_empty() {
        return 0;
    }
    assert!(
        out.len() >= long.len() + short.len() - 1,
        "out is not large enough for multiplication"
    );
    let n = find_karatsuba_scratch_with(long.len(), short.len(), kara);
    let mut scratch = DynScratch::acquire_for(n);
    karatsuba_mul(long, short, out, scratch.get_uninit(n), kara)
}

#[cfg(feature = "std")]
pub fn karatsuba_entry_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    karatsuba_entry_dyn_with(long, short, out, k::mul::kara())
}

#[inline]
fn karatsuba_entry_static_with<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    kara: &crate::tuning::table::Table2,
) -> u64 {
    if long.is_empty() || short.is_empty() {
        return 0;
    }
    assert!(
        out.len() >= long.len() + short.len() - 1,
        "out is not large enough for multiplication"
    );
    let n =
        find_karatsuba_scratch_with(long.len(), short.len(), kara).min(StaticScratch::<N, 2>::LEN);
    let mut scratch = StaticScratch::<N, 2>::new();
    karatsuba_mul(long, short, out, scratch.get_uninit(n), kara)
}

// karatsuba_entry_dyn on stack scratch (under 2 N for any product fitting N).
pub fn karatsuba_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    karatsuba_entry_static_with::<N>(long, short, out, k::mul::kara())
}

// TOOM-3 LIMB KERNELS

#[inline(always)]
pub fn split_buf<const N: usize>(buf: &[u64], sizes: [usize; N]) -> ([&[u64]; N], &[u64]) {
    let mut rest = buf;
    let pieces = sizes.map(|sz| {
        let (piece, tail) = rest.split_at(sz);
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
    let pieces = sizes.map(|sz| {
        let (piece, tail) = core::mem::take(&mut rest).split_at_mut(sz);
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
#[cfg(all(not(miri), target_arch = "x86_64"))]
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
#[cfg(all(not(miri), target_arch = "aarch64"))]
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

// len >= 1.
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), inline(never))]
unsafe fn by3_asm<const ADD: bool>(x: *mut u64, y: *const u64, len: usize) -> (bool, u64) {
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        if ADD {
            by3_aarch!("adcs", 0u64, x, y, len)
        } else {
            by3_aarch!("sbcs", 1u64, x, y, len)
        }
    }
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        if ADD {
            by3_x86!("adc", x, y, len)
        } else {
            by3_x86!("sbb", x, y, len)
        }
    }
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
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
            h = q
                .wrapping_sub((prod >> 64) as u64)
                .wrapping_sub(borrow as u64);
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
#[cfg(all(not(miri), target_arch = "x86_64"))]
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
#[cfg(all(not(miri), target_arch = "aarch64"))]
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

// len >= 1.
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), inline(never))]
unsafe fn rsh1_asm<const MODE: u8>(x: *mut u64, y: *const u64, len: usize) -> bool {
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
        match MODE {
            RSH1_ADD => rsh1_aarch!("adcs", "x", "y", 0u64, x, y, len),
            RSH1_SUB => rsh1_aarch!("sbcs", "x", "y", 1u64, x, y, len),
            _ => rsh1_aarch!("sbcs", "y", "x", 1u64, x, y, len),
        }
    }
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
        match MODE {
            RSH1_ADD => rsh1_x86!("adc", "x", "y", x, y, len),
            RSH1_SUB => rsh1_x86!("sbb", "x", "y", x, y, len),
            _ => rsh1_x86!("sbb", "y", "x", x, y, len),
        }
    }
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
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

// x -= 2y (x.len() >= y.len()), returning the borrow owed past x (0..=2).
pub fn sub_twice(x: &mut [u64], y: &[u64]) -> u64 {
    assert!(x.len() >= y.len(), "x must be at least as long as y");
    if y.is_empty() {
        return 0;
    }
    let (lo, hi) = x.split_at_mut(y.len());
    // SAFETY: lo and y are valid for y.len() limbs; each limb of lo is read before written.
    let owed = unsafe { sub_twice_asm(lo.as_mut_ptr(), y.as_ptr(), y.len()) };
    if hi.is_empty() {
        owed
    } else {
        sub_prim(hi, owed) as u64
    }
}

// x[..len] -= 2 y[..len] (len >= 1), returning y's top bit plus the borrow (0..=2).
#[cfg_attr(any(target_arch = "x86_64", target_arch = "aarch64"), inline(never))]
unsafe fn sub_twice_asm(x: *mut u64, y: *const u64, len: usize) -> u64 {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
    {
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
    #[cfg(all(not(miri), target_arch = "aarch64"))]
    {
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
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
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

// TOOM-3 MULTIPLICATION: O(l^log3(5)), scratch ~2.5 l balanced.

pub const TOOM_3_MIN_LEAF: usize = 5;

#[inline(always)]
pub fn is_toom_3_at(_l: usize, s: usize, leaf: usize) -> bool {
    s >= leaf.max(TOOM_3_MIN_LEAF)
}

#[inline(always)]
pub fn is_toom_3(l: usize, s: usize) -> bool {
    is_toom_3_at(l, s, k::mul::toom3_leaf())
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
// Initializes `g[..k]`, `s1[..=k]`, and `sm1[..=k]`.
fn toom_3_eval(
    [x0, x1, x2]: [&[u64]; 3],
    g: &mut [MaybeUninit<u64>],
    s1: &mut [MaybeUninit<u64>],
    sm1: &mut [MaybeUninit<u64>],
) -> bool {
    let k = x0.len();
    let x1 = &x1[..k];
    let (g, gk) = addsub_into_uninit::<true>(&mut g[..k], x0, x2);
    let gk = gk as u64;
    let (_, c1) = addsub_into_uninit::<true>(&mut s1[..k], g, x1);
    s1[k].write(gk + c1 as u64);
    let neg = gk == 0 && cmp_buf(g, x1) == core::cmp::Ordering::Less;
    let (hi, lo) = if neg { (x1, &*g) } else { (&*g, x1) };
    let (_, borrow) = addsub_into_uninit::<false>(&mut sm1[..k], hi, lo);
    sm1[k].write(if neg { 0 } else { gk - borrow as u64 });
    neg
}

// x(2) = x(1) + x1 + 3 x2 into s2[..k + 1] (top at most 6).
#[inline(always)]
fn toom_3_eval2(s1: &[u64], x1: &[u64], x2: &[u64], s2: &mut [u64]) {
    let k = x1.len();
    debug_assert!(s1.len() == k + 1 && s2.len() == k + 1);
    s2[k] = s1[k] + add_into(&mut s2[..k], &s1[..k], x1) as u64;
    add_mul(s2, x2, 3);
}

// Toom-3 interpolation shared by `toom_33` and `toom_3_sqr_core`: given `v0` in `out[..2k]`,
// `v1` in `out[2k..4k + 1]`, `|vm1|` in `wm` (negative iff `neg`), and `v2` in `w2`, evaluates
// `vinf` into `out[4k..]` via `vinf_mul` and recombines all five coefficients into `out`.
#[inline(always)]
fn toom_3_interpolate(
    out: &mut [u64],
    k: usize,
    wm: &mut [u64],
    w2: &mut [u64],
    vinf_len: usize,
    neg: bool,
    vinf_mul: impl FnOnce(&mut [u64]) -> u64,
) -> u64 {
    let ([v0, w1], _) = split_buf_mut(&mut *out, [2 * k, 2 * k + 1]);
    // The interpolation. In brackets, a value's coefficients of (c4, c3, c2, c1, c0).
    addsub_divexact_by3(w2, wm, neg); // (v2 - vm1) / 3 [5 3 1 1 0], from [15 9 3 3 0]
    if neg {
        add_rsh1(wm, w1);
    } else {
        rsub_rsh1(wm, w1);
    } // (v1 - vm1) / 2 [0 1 0 1 0]
    sub_buf(w1, &v0[..buf_len(v0)]); // [1 1 1 1 0]
    sub_rsh1(w2, w1); // [2 1 0 0 0]
    sub_buf(w1, wm); // [1 0 1 0 0]

    // vinf into out[4k..] over v1's top limb, kept in top1; it is out[4k..4k + lv] and of.
    let top1 = out[4 * k];
    let lv = vinf_len.min(out.len() - 4 * k);
    let mut of = vinf_mul(&mut out[4 * k..]);
    let (lo, hi) = out.split_at_mut(4 * k);
    let vinf = &hi[..buf_len(&hi[..lv])];
    // c3 = t2 - 2 vinf.
    sub_twice(w2, vinf);
    if of != 0 {
        sub_prim(&mut w2[lv..], of << 1);
        sub_prim(&mut w2[lv + 1..], of >> 63);
    }
    // c2 = t1 - vinf: out[2k..4k], and top1 less what borrows past it (of is 0 where lv = 2k).
    let c2 = &mut lo[2 * k..];
    let borrow = sub_buf(c2, vinf) as u64 + sub_prim(&mut c2[lv..], of) as u64;
    sub_buf(wm, w2); // c1 = tm1 - c3
    of += add_prim(&mut out[4 * k..], top1 - borrow) as u64;
    of += add_at(out, k, &wm[..buf_len(wm)]);
    of + add_at(out, 3 * k, &w2[..buf_len(w2)])
}

// Toom-(3,3): a = a0 + a1 X + a2 X^2, b likewise, X = B^k, s > 2k. vm1 and v2 in scratch; v0, v1
// and vinf in out, v1's top limb under vinf's first. Never inlined, nor toom_32: inlined in
// toom_3_mul, their asm add and sub loops ran up to half again as long.
#[inline(never)]
fn toom_33(
    a: &[u64],
    b: &[u64],
    k: usize,
    out: &mut [u64],
    tmp: &mut [MaybeUninit<u64>],
    leaf: usize,
    kara: &crate::tuning::table::Table2,
) -> u64 {
    let (kk, w) = (k + 1, 2 * k + 1);
    let ([a0, a1], a2) = split_buf(a, [k, k]);
    let ([b0, b1], b2) = split_buf(b, [k, k]);
    // Scratch: vm1 (g before it), v2 (asm1 and bsm1 before it, a limb past its end), as1. Out: bs1,
    // as2 and bs2 until the products land on them.
    let ([wm, mid, as1], rest) = split_uninit_buf(tmp, [w, w + 1, kk]);
    let ([bs1, as2, bs2], _) = split_buf_mut(&mut *out, [kk, kk, kk]);
    let (asm1, bsm1) = mid.split_at_mut(kk);
    let sa = toom_3_eval([a0, a1, a2], &mut wm[..k], as1, asm1);
    // SAFETY: `toom_3_eval` initialized all `kk` limbs of `as1`.
    let as1 = unsafe { assume_init_ref(as1) };
    toom_3_eval2(as1, a1, a2, as2);
    // SAFETY: `toom_3_eval` only writes initialized limbs into `bs1`.
    let neg = sa
        != toom_3_eval(
            [b0, b1, b2],
            &mut wm[..k],
            unsafe { as_uninit_mut(bs1) },
            bsm1,
        );
    toom_3_eval2(bs1, b1, b2, bs2);
    init_zero(&mut wm[k..]);
    // SAFETY: `wm[..k]` initialized by `toom_3_eval`, `wm[k..]` by `init_zero`.
    let wm = unsafe { assume_init_mut(wm) };
    // SAFETY: `asm1` (`mid[..kk]`) and `bsm1` (`mid[kk..2*kk]`) cover all `w + 1 == 2*kk` limbs
    // of `mid` and were initialized by `toom_3_eval`.
    let mid = unsafe { assume_init_mut(mid) };
    let (asm1, bsm1) = mid.split_at(kk);
    // Each product of evaluations fits its 2k + 1 limbs, so returns 0.
    mul_trimmed_into(asm1, bsm1, wm, |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });
    mul_trimmed_into(as2, bs2, &mut mid[..w], |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });
    // v1 into out[2k..4k + 1] over as2 and bs2, then v0.
    let ([bs1, _, w1], _) = split_buf_mut(&mut *out, [kk, k - 1, w]);
    mul_trimmed_into(as1, bs1, w1, |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });
    mul_trimmed_into(a0, b0, &mut out[..2 * k], |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });
    toom_3_interpolate(out, k, wm, &mut mid[..w], a2.len() + b2.len(), neg, |o| {
        mul_trimmed_into(a2, b2, o, |x, y, dst| {
            toom_3_mul_at(x, y, dst, rest, leaf, kara)
        })
    })
}

// Toom-(3,2): a = a0 + a1 X + a2 X^2, b = b0 + b1 X, X = B^k, l / 2 < s <= 2k (so s > k for l >= 5).
// v1 and vm1 in scratch, v0 and vinf in out with the gap between them filled from c2.
#[inline(never)]
fn toom_32(
    a: &[u64],
    b: &[u64],
    k: usize,
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    leaf: usize,
    kara: &crate::tuning::table::Table2,
) -> u64 {
    let (kk, w) = (k + 1, 2 * k + 1);
    let ([a0, a1], a2) = split_buf(a, [k, k]);
    let ([b0], b1) = split_buf(b, [k]);
    // Scratch: v1 (asm1 and bsm1 before it) and vm1 (g before it). Out: as1 and bs1.
    let ([w1, wm], rest) = split_uninit_buf(scratch, [w, w]);
    let ([as1, bs1], _) = split_buf_mut(&mut *out, [kk, kk]);
    let (asm1, bsm1) = w1.split_at_mut(kk);
    // SAFETY: `toom_3_eval` only writes initialized limbs into `as1`.
    let sa = toom_3_eval(
        [a0, a1, a2],
        &mut wm[..k],
        unsafe { as_uninit_mut(as1) },
        asm1,
    );
    bs1[k] = add_into(&mut bs1[..k], b0, b1) as u64;
    let sb = cmp_buf(b0, b1) == core::cmp::Ordering::Less;
    let (hi, lo) = if sb { (b1, &b0[..b1.len()]) } else { (b0, b1) };
    let hi_len = hi.len();
    addsub_into_uninit::<false>(&mut bsm1[..hi_len], hi, lo);
    init_zero(&mut bsm1[hi_len..]);
    let neg = sa != sb;
    init_zero(&mut wm[k..]);
    // SAFETY: `wm[..k]` initialized by `toom_3_eval`, `wm[k..]` by `init_zero`.
    let wm = unsafe { assume_init_mut(wm) };
    // SAFETY: `w1[..kk]` (`asm1`) initialized by `toom_3_eval`, `w1[kk..]` (`bsm1`) by
    // `addsub_into_uninit` + `init_zero`.
    let w1 = unsafe { assume_init_mut(w1) };
    let (asm1, bsm1) = w1.split_at(kk);
    mul_trimmed_into(asm1, &bsm1[..hi_len], wm, |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });
    mul_trimmed_into(as1, bs1, w1, |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });
    mul_trimmed_into(a0, b0, &mut out[..2 * k], |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });
    // vinf = a2 b1: out[3k..3k + lv] and of.
    let lv = (a2.len() + b1.len()).min(out.len() - 3 * k);
    let mut of = mul_trimmed_into(a2, b1, &mut out[3 * k..], |x, y, o| {
        toom_3_mul_at(x, y, o, rest, leaf, kara)
    });

    // (v1 - |vm1|) / 2 and |vm1| plus it are c0 + c2 and c1 + c3 where vm1 < 0, and the other way
    // round where it is not.
    sub_rsh1(w1, wm);
    add_buf(wm, w1);
    let (c02, c13) = if neg { (w1, wm) } else { (wm, w1) };
    // c2 = c02 - v0: its low k limbs straight into the gap out[2k..3k], the rest in place.
    let (v0, gap) = out[..3 * k].split_at_mut(2 * k);
    let borrow = sub_into(gap, &c02[..k], &v0[..k]);
    sub_buf(&mut c02[k..], &v0[k..k + buf_len(&v0[k..])]);
    sub_prim(&mut c02[k..], borrow as u64);
    let vinf_len = buf_len(&out[3 * k..3 * k + lv]);
    sub_buf(c13, &out[3 * k..3 * k + vinf_len]);
    sub_prim(&mut c13[lv..], of); // c1
    of += add_at(out, 3 * k, &c02[k..k + buf_len(&c02[k..])]);
    of + add_at(out, k, &c13[..buf_len(c13)])
}

// a x b, either order, into out (>= a + b - 1 limbs): under `leaf` karatsuba_mul, for s <= l / 2
// a 2-way half-cut on the long side, else Toom-(3,3) or Toom-(3,2) at k = ceil(l / 3).
fn toom_3_mul_at(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    leaf: usize,
    kara: &crate::tuning::table::Table2,
) -> u64 {
    let (a, b) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let (l, s) = (a.len(), b.len());
    if !is_toom_3_at(l, s, leaf) {
        return karatsuba_mul(a, b, out, scratch, kara);
    }
    if s <= l / 2 {
        let (keep, rest) = scratch.split_at_mut(s);
        return split_mul(a, b, l / 2, out, keep, rest, |x, y, o, t| {
            toom_3_mul_at(x, y, o, t, leaf, kara)
        });
    }
    let k = l.div_ceil(3);
    if s > 2 * k {
        toom_33(a, b, k, out, scratch, leaf, kara)
    } else {
        toom_32(a, b, k, out, scratch, leaf, kara)
    }
}

// Knob-independent upper bound on `toom_3_mul_at`'s scratch over every valid `leaf >= 5`.
pub fn find_toom_3_scratch(l: usize, s: usize) -> usize {
    fn go(l: usize, s: usize, cache: &mut [(usize, usize, usize); 128]) -> usize {
        let (l, s) = (l.max(s), l.min(s));
        if s < TOOM_3_MIN_LEAF {
            return find_karatsuba_scratch(l, s);
        }
        let h = (l.wrapping_mul(0x9e37_79b9) ^ s) & 127;
        for d in 0..4 {
            let (cl, cs, cv) = cache[(h + d) & 127];
            if cl == l && cs == s {
                return cv;
            }
            if cl == 0 {
                break;
            }
        }
        let kara = find_karatsuba_scratch(l, s);
        let toom = if s <= l / 2 {
            let half = l / 2;
            let lo = go(half, s, cache);
            let hi = if l - half == half {
                lo
            } else {
                go(l - half, s, cache)
            };
            s + lo.max(hi)
        } else {
            let k = l.div_ceil(3);
            let la2 = l - 2 * k;
            let (level, t) = if s > 2 * k {
                (5 * k + 4, s - 2 * k)
            } else {
                (4 * k + 2, s - k)
            };
            let mut sub = go(k, k, cache)
                .max(go(k + 1, k, cache))
                .max(go(k + 1, k + 1, cache));
            if la2 != k || t != k {
                sub = sub.max(go(la2, t, cache));
            }
            level + sub
        };
        let res = kara.max(toom);
        let slot = (0..4)
            .map(|d| (h + d) & 127)
            .find(|&i| cache[i].0 == 0)
            .unwrap_or(h);
        cache[slot] = (l, s, res);
        res
    }
    if l.min(s) < TOOM_3_MIN_LEAF {
        return find_karatsuba_scratch(l, s);
    }
    go(l, s, &mut [(0, 0, 0); 128])
}

fn find_toom_3_scratch_with(
    l: usize,
    s: usize,
    leaf: usize,
    kara: &crate::tuning::table::Table2,
) -> usize {
    fn go(
        l: usize,
        s: usize,
        leaf: usize,
        kara: &crate::tuning::table::Table2,
        cache: &mut [(usize, usize, usize); 128],
    ) -> usize {
        let (l, s) = (l.max(s), l.min(s));
        if s < leaf {
            let k = find_karatsuba_scratch_with(l, s, kara);
            if k != 0 || s <= 3 {
                return k;
            }
            // Guard against a non-monotone `mul.kara` table when trimmed sub-products shrink below (l, s).
            if kara
                .t
                .chunks_exact(3)
                .any(|c| c[2] != 0 && (c[0] as usize) <= s && (c[1] as usize) <= l)
            {
                return karatsuba_level_scratch(l, s);
            }
            return 0;
        }
        let h = (l.wrapping_mul(0x9e37_79b9) ^ s) & 127;
        for d in 0..4 {
            let (cl, cs, cv) = cache[(h + d) & 127];
            if cl == l && cs == s {
                return cv;
            }
            if cl == 0 {
                break;
            }
        }
        let res = if s <= l / 2 {
            let half = l / 2;
            let lo = go(half, s, leaf, kara, cache);
            let hi = if l - half == half {
                lo
            } else {
                go(l - half, s, leaf, kara, cache)
            };
            s + lo.max(hi)
        } else {
            let k = l.div_ceil(3);
            let la2 = l - 2 * k;
            let (level, t) = if s > 2 * k {
                (5 * k + 4, s - 2 * k)
            } else {
                (4 * k + 2, s - k)
            };
            let mut sub = go(k, k, leaf, kara, cache)
                .max(go(k + 1, k, leaf, kara, cache))
                .max(go(k + 1, k + 1, leaf, kara, cache));
            if la2 != k || t != k {
                sub = sub.max(go(la2, t, leaf, kara, cache));
            }
            level + sub
        };
        let slot = (0..4)
            .map(|d| (h + d) & 127)
            .find(|&i| cache[i].0 == 0)
            .unwrap_or(h);
        cache[slot] = (l, s, res);
        res
    }
    let leaf = leaf.max(TOOM_3_MIN_LEAF);
    if l.min(s) < leaf {
        return find_karatsuba_scratch_with(l, s, kara);
    }
    go(l, s, leaf, kara, &mut [(0, 0, 0); 128])
}

/// Scratch required by `toom_3_mul_at` for an `l x s` product stopping Toom-3 recursion at
/// `leaf.max(TOOM_3_MIN_LEAF)` (pure `core`, table-independent Karatsuba leaves).
pub fn find_toom_3_scratch_at(l: usize, s: usize, leaf: usize) -> usize {
    find_toom_3_scratch_with(l, s, leaf, k::mul::kara())
}

#[cfg(feature = "std")]
#[inline]
fn toom_3_entry_dyn_with(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    leaf: usize,
    kara: &crate::tuning::table::Table2,
) -> u64 {
    if long.is_empty() || short.is_empty() {
        return 0;
    }
    assert!(
        out.len() >= long.len() + short.len() - 1,
        "out is not large enough for multiplication"
    );
    let n = find_toom_3_scratch_with(long.len(), short.len(), leaf, kara);
    let mut scratch = DynScratch::acquire_for(n);
    toom_3_mul_at(long, short, out, scratch.get_uninit(n), leaf, kara)
}

#[cfg(feature = "std")]
pub fn toom_3_entry_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    toom_3_entry_dyn_with(long, short, out, k::mul::toom3_leaf(), k::mul::kara())
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn toom_3_entry_dyn_at(long: &[u64], short: &[u64], out: &mut [u64], leaf: usize) -> u64 {
    toom_3_entry_dyn_with(long, short, out, leaf, k::mul::kara())
}

#[inline]
fn toom_3_entry_static_with<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    leaf: usize,
    kara: &crate::tuning::table::Table2,
) -> u64 {
    if long.is_empty() || short.is_empty() {
        return 0;
    }
    assert!(
        out.len() >= long.len() + short.len() - 1,
        "out is not large enough for multiplication"
    );
    let n = find_toom_3_scratch_with(long.len(), short.len(), leaf, kara);
    if n > StaticScratch::<N, 2>::LEN {
        return karatsuba_entry_static_with::<N>(long, short, out, kara);
    }
    let mut scratch = StaticScratch::<N, 2>::new();
    toom_3_mul_at(long, short, out, scratch.get_uninit(n), leaf, kara)
}

// toom_3_entry_dyn on stack scratch: up to 2N limbs.
pub fn toom_3_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    toom_3_entry_static_with::<N>(long, short, out, k::mul::toom3_leaf(), k::mul::kara())
}

#[doc(hidden)]
pub fn toom_3_entry_static_at<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    leaf: usize,
) -> u64 {
    toom_3_entry_static_with::<N>(long, short, out, leaf, k::mul::kara())
}

// FFT MULTIPLICATION (delegated to `bigbits-fft`; unproven/out-of-reach calls reroute to NTT).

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

#[inline(always)]
fn fft_product_run(
    plan: &FftProduct<'_>,
    a: &[u64],
    b: Option<&[u64]>,
    out: &mut [u64],
    scratch: &mut [u64],
) -> Result<u64, FftError> {
    let scratch = &mut scratch[..plan.scratch_len()];
    match b {
        Some(b) => plan.mul(a, b, out, scratch),
        None => plan.sqr(a, out, scratch),
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn mul_fft_points(l: usize, s: usize) -> usize {
    2usize.saturating_mul(l.saturating_add(s))
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn mul_ntt_coefs(l: usize, s: usize) -> usize {
    l.saturating_add(s)
}

#[cfg(feature = "std")]
#[inline(always)]
fn fft_tuning_from(kn: &FftKnobs, calm: usize, points: usize) -> FftTuning {
    if points < calm {
        return FFT_ONE;
    }
    kn.at(pool_width())
}

#[cfg(feature = "std")]
#[inline(always)]
fn ntt_tuning_from(kn: &NttKnobs, calm: usize, coefs: usize) -> Tuning {
    let gpu_near = kn.gpu_product_from().is_some_and(|from| coefs >= from);
    let width = if !gpu_near && coefs <= calm {
        1
    } else {
        pool_width()
    };
    kn.at(width)
}

#[cfg(feature = "std")]
fn fft_dyn_with_plan(
    a: &[u64],
    b: Option<&[u64]>,
    out: &mut [u64],
    t: &FftTuning,
    preplanned: Option<FftProduct<'static>>,
    ntt: Option<(&NttKnobs, usize)>,
) -> u64 {
    let (orig_la, orig_lb) = (a.len(), b.map_or(a.len(), |x| x.len()));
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
    let plan_res = match preplanned {
        Some(plan) if la == orig_la && lb == orig_lb => Ok(plan),
        _ => FftProduct::new(la, lb, t),
    };
    let res = plan_res.and_then(|plan| {
        let plan = plan.with_verification(FFT_VERIFICATION);
        let need = plan.scratch_len();
        let mut guard = DynScratch::acquire_for(need);
        fft_product_run(&plan, a, b, out, guard.get_init(need))
    });
    match res {
        Ok(top) => top,
        Err(_) => {
            note_reroute();
            let coefs = mul_ntt_coefs(la, lb);
            let nt = match ntt {
                Some((kn, calm)) => ntt_tuning_from(kn, calm, coefs),
                None => ntt_tuning(coefs),
            };
            ntt_dyn(a, b, out, &nt)
        }
    }
}

#[cfg(feature = "std")]
fn fft_dyn(a: &[u64], b: Option<&[u64]>, out: &mut [u64], t: &FftTuning) -> u64 {
    fft_dyn_with_plan(a, b, out, t, None, None)
}

/// `long * short` into `out` via `bigbits_fft::Product` under this build's [`FFT_VERIFICATION`]
/// policy, falling back transparently to [`ntt_entry_dyn`] when unproven or out of reach.
#[cfg(feature = "std")]
pub fn fft_entry_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    let pts = mul_fft_points(long.len(), short.len());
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
fn fft_static<const N: usize>(a: &[u64], b: Option<&[u64]>, out: &mut [u64], t: &FftTuning) -> u64 {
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
        let [tables, scratch] = guard.get_splits_uninit([table_len, work]);
        FftProduct::new_in(la, lb, init_zero(tables), t).and_then(|plan| {
            let plan = plan.with_verification(FFT_VERIFICATION);
            let scratch = init_zero(&mut scratch[..plan.scratch_len()]);
            fft_product_run(&plan, a, b, out, scratch)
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

// NTT MULTIPLICATION (delegated to `bigbits-ntt`).

// Runs `task` over `items` with per-worker DynScratch; uses `helpers` rayon tasks when > 0 and pooled.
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
                // Drop MutexGuard before running task (Rust 2021 while-let keeps scrutinee temporaries).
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

#[cfg(feature = "std")]
#[inline(always)]
fn pick_wide_or_narrow<T, E>(
    wide_at: Option<usize>,
    len: usize,
    wide: impl FnOnce() -> Result<T, E>,
    narrow: impl FnOnce() -> Result<T, E>,
) -> Result<T, E> {
    if wide_at.is_some_and(|w| len >= w) {
        wide().or_else(|_| narrow())
    } else {
        narrow().or_else(|_| wide())
    }
}

#[cfg(feature = "gpu")]
fn ntt_gpu_spectrum_plan(len: usize, bound: Bound, t: &Tuning) -> Option<SpectrumPlan<'static>> {
    pick_wide_or_narrow(
        t.device_wide(),
        len,
        || SpectrumPlan::gpu64(len, bound, t),
        || SpectrumPlan::gpu32(len, bound, t),
    )
    .ok()
}

#[cfg(feature = "gpu")]
fn ntt_want_gpu_spec(len: usize, t: &Tuning, explicit: bool) -> bool {
    if explicit {
        t.device_from().is_some_and(|from| len >= from)
    } else {
        ntt_spec_uses_gpu(len)
    }
}

const NTT_REACH: &str = "operands this long fit no address space";

#[cfg(feature = "std")]
pub fn ntt_entry_dyn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    ntt_entry_dyn_at(a, b, out, &ntt_tuning(mul_ntt_coefs(a.len(), b.len())))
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

#[inline(always)]
fn ntt_product_run(
    product: &Product<'_>,
    a: &[u64],
    b: Option<&[u64]>,
    out: &mut [u64],
    scratch: &mut [u64],
) -> u64 {
    match b {
        Some(b) => product.mul(a, b, out, &mut scratch[..product.scratch_len()]),
        None => product.sqr(a, out, &mut scratch[..product.sqr_scratch_len()]),
    }
}

#[cfg(feature = "std")]
fn ntt_dyn(a: &[u64], b: Option<&[u64]>, out: &mut [u64], t: &Tuning) -> u64 {
    let (la, lb) = (a.len(), b.unwrap_or(a).len());
    assert!(
        out.len() >= la + lb - 1,
        "out is not large enough for multiplication"
    );
    let product = Product::new(la, lb, t).expect(NTT_REACH);
    let need = match b {
        Some(_) => product.scratch_len(),
        None => product.sqr_scratch_len(),
    };
    let mut guard = DynScratch::acquire_for(need);
    ntt_product_run(&product, a, b, out, guard.get_init(need))
}

// Static NTT scratch: tables + serial turn scratch for la + lb <= N + 1.
const NTT_ROWS: usize = Product::TABLE_SLOPE / 2 + Product::SCRATCH_TURN_SLOPE / 2;
const NTT_EXTRA: usize = Product::TABLE_SLOPE / 2
    + Product::TABLE_EXTRA
    + Product::SCRATCH_TURN_SLOPE / 2
    + Product::SCRATCH_TURN_EXTRA;
const _: () = assert!(Product::TABLE_SLOPE % 2 == 0 && Product::SCRATCH_TURN_SLOPE % 2 == 0);
pub(crate) type NttScratch<const N: usize> = StaticScratch<N, NTT_ROWS, NTT_EXTRA>;

pub fn ntt_entry_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> u64 {
    ntt_entry_static_at::<N>(long, short, out, &ntt_tuning_static())
}

/// [`ntt_entry_static`] under an explicit tuning of the NTT (clamped off-pool).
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

// Own frame so callers taking another algorithm don't reserve/probe NttScratch.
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
    let [tables, scratch] = guard.get_splits_uninit([tables, work]);
    let product = Product::new_in(la, lb, init_zero(tables), t).expect(NTT_REACH);
    let need = match b {
        Some(_) => product.scratch_len(),
        None => product.sqr_scratch_len(),
    };
    ntt_product_run(&product, a, b, out, init_zero(&mut scratch[..need]))
}

//END NTT MULTIPLICATION

pub fn fft_cost(l: usize, s: usize) -> f64 {
    let sum = (l + s) as f64;
    sum * fmath::ln(sum)
}

// Karatsuba's theoretical work, chunking (s at most half of l) and not.
pub fn chunking_karatsuba_cost(l: usize, s: usize) -> f64 {
    const LOG_2_3: f64 = 1.584962501;
    let s_pow = fmath::powf(s as f64, LOG_2_3 - 1.0);
    (l as f64) * s_pow
}

pub fn karatsuba_cost(l: usize, s: usize) -> f64 {
    const LOG_2_3: f64 = 1.584962501;
    let l_pow = fmath::powf(l as f64, LOG_2_3);
    let sum_pow = fmath::powf((l - s) as f64, LOG_2_3);
    l_pow - sum_pow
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
            chunking_karatsuba_cost(l, s),
            k::mul::chunking_karatsuba() as f64,
            5.9,
        )
    } else {
        (karatsuba_cost(l, s), k::mul::karatsuba(), 5.7)
    };
    fmath::powf(cut, SCALE) * kara.min(ratio * fft_cost(l, s))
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

#[cfg(feature = "std")]
pub type MulDynDispatch = StaticDispatch;

/// The five engines `mul_static_pick.net` (and `mul_pick.net`) pick among, in logits' order (`no_std`-clean).
#[doc(hidden)]
pub const MUL_STATIC_WAYS: [StaticDispatch; 5] = [
    StaticDispatch::School,
    StaticDispatch::Karatsuba,
    StaticDispatch::Toom3,
    StaticDispatch::FFT,
    StaticDispatch::NTT,
];

/// The five engines `mul_pick.net` picks among, in its logits' order.
#[cfg(feature = "std")]
#[doc(hidden)]
pub const MUL_WAYS: [MulDynDispatch; 5] = MUL_STATIC_WAYS;

#[inline(always)]
fn mul_ways_core(
    l: usize,
    s: usize,
    is_sqr: bool,
    toom3_leaf: usize,
    toom3_sqr_leaf: usize,
) -> [bool; 5] {
    let toom = if is_sqr {
        is_toom_3_sqr_at(l, toom3_sqr_leaf)
    } else {
        is_toom_3_at(l, s, toom3_leaf)
    };
    [true, s >= 4, toom, fft_product_allowed(l, s), true]
}

#[inline(always)]
fn mul_fast_dispatch(
    l: usize,
    s: usize,
    kara: &crate::tuning::table::Table2,
    pick: impl FnOnce() -> StaticDispatch,
) -> StaticDispatch {
    if s == 1 {
        StaticDispatch::Prim
    } else if s == 2 {
        StaticDispatch::Prim2
    } else if school_at(kara, l, s) {
        StaticDispatch::School
    } else {
        pick()
    }
}

#[inline(always)]
fn sqr_small_pick(
    n: usize,
    sqr_small: &[u32],
    model: impl FnOnce() -> StaticDispatch,
) -> StaticDispatch {
    match crate::tuning::table::pick1(sqr_small, n as u64) {
        0 => StaticDispatch::School,
        1 if n >= 6 => StaticDispatch::Karatsuba,
        2 if n >= TOOM_3_MIN_LEAF => StaticDispatch::Toom3,
        3 => model(),
        _ => StaticDispatch::School,
    }
}

#[cfg(feature = "std")]
#[inline(always)]
fn net_pool_gpu(
    pooled: bool,
    ntt_can: bool,
    gpu_from: Option<usize>,
    size: usize,
    ntt_threads: usize,
    threads: impl FnOnce() -> usize,
) -> (bool, f32) {
    if !pooled {
        return (false, 0.0);
    }
    let thr = threads();
    let gpu = ntt_can && gpu_from.is_some_and(|from| size >= from && ntt_threads == thr);
    (gpu, crate::utils::net::plog2(thr as u64))
}

/// The dynamic product/square pick network's inputs (`mul_pick.net`), in groups.
#[cfg(feature = "std")]
pub const MUL_NET_INPUTS: [&str; 15] = [
    "log2_l",
    "log2_s",
    "log2_sum", // size
    "ratio",
    "is_sqr",  // shape
    "fft_can", // fft
    "gpu_can", // gpu
    "octave_l",
    "octave_sum", // transform position
    "fft_pad",
    "fft_odd",
    "ntt_pad",
    "ntt_has5",        // smooth padding (pool-gated)
    "log2_toom3_leaf", // toom3
    "log2_threads",    // pool
];
#[cfg(feature = "std")]
pub const MUL_NET_GROUPS: [(&str, usize); 8] = [
    ("size", 3),
    ("shape", 2),
    ("fft", 1),
    ("gpu", 1),
    ("transform position", 2),
    ("smooth padding", 4),
    ("toom3", 1),
    ("pool", 1),
];
#[cfg(feature = "std")]
const MUL_NET_IN: usize = dims::mul_pick::NET_IN;
#[cfg(feature = "std")]
const MUL_NET_HIDDEN: usize = dims::mul_pick::NET_HIDDEN;
#[cfg(feature = "std")]
const MUL_NET_OUT: usize = dims::mul_pick::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(MUL_NET_INPUTS.len() == MUL_NET_IN);

/// Everything `mul_dyn`'s and `sqr_dyn`'s dispatcher reads, once per call (invariant 6).
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct MulPickKnobs<'a> {
    pub kara: &'static crate::tuning::table::Table2,
    pub sqr_small: &'a [u32],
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
            sqr_small: k::mul::sqr_small(),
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
    let fft_pts = mul_fft_points(l, s);
    let ntt_coefs = mul_ntt_coefs(l, s);
    fft_pts >= kn.fft_calm
        || ntt_coefs > kn.ntt_calm
        || kn.gpu_from.is_some_and(|from| ntt_coefs >= from)
}

#[cfg(feature = "std")]
#[inline(always)]
fn next_smooth_ntt(n: usize) -> usize {
    let n = n.max(1);
    let mut best = n.next_power_of_two();
    for odd in [3usize, 5, 9, 15, 27] {
        let k = n.div_ceil(odd);
        let cand = odd.saturating_mul(k.next_power_of_two());
        if cand < best {
            best = cand;
        }
    }
    best
}

/// Eligible engines in `MUL_WAYS` order for an `l x s` product (`l >= s`, or `l == s` when `is_sqr`).
#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn mul_ways(l: usize, s: usize, is_sqr: bool, kn: &MulPickKnobs) -> [bool; 5] {
    mul_ways_core(l, s, is_sqr, kn.toom3_leaf, kn.toom3_sqr_leaf)
}

#[cfg(feature = "std")]
#[inline(always)]
fn mul_net_inputs_with_plan(
    l: usize,
    s: usize,
    is_sqr: bool,
    kn: &MulPickKnobs,
    threads: impl FnOnce() -> usize,
    fft_plan_out: Option<(&FftTuning, &mut Option<FftProduct<'static>>)>,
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
    let pooled = mul_net_pool(l, s, kn);
    // `bigbits-ntt::Product` checks GPU offload (`on_device`) and smooth transform padding against
    // the product's `l + s - 1` output coefficients (distinct from `mul_ntt_coefs(l, s) = l + s`
    // passed to `ntt_tuning` for pool wakeup).
    let prod_coefs = sum.saturating_sub(1).max(1);
    let (gpu_can, log_t) = net_pool_gpu(
        pooled,
        true,
        kn.gpu_from,
        prod_coefs,
        kn.ntt_threads,
        threads,
    );
    let (fft_pad, fft_odd, ntt_pad, ntt_has5) = if pooled {
        let (fp, fo) = if fft_can {
            let base = mul_fft_points(l, s).max(1);
            let fft_pts = match fft_plan_out {
                Some((ft, slot)) => {
                    let plan = FftProduct::new(l, s, ft).ok();
                    let pts = plan.as_ref().map(|p| p.transform_len());
                    *slot = plan;
                    pts
                }
                None => FftProduct::new(l, s, &FFT_ONE)
                    .ok()
                    .map(|p| p.transform_len()),
            }
            .unwrap_or_else(|| base.next_power_of_two());
            let odd = fft_pts >> fft_pts.trailing_zeros();
            ((fft_pts as f32 / base as f32) - 1.0, plog2(odd as u64))
        } else {
            (0.0, 0.0)
        };
        let ntt_len = next_smooth_ntt(prod_coefs);
        let ntt_odd = ntt_len >> ntt_len.trailing_zeros();
        let np = (ntt_len as f32 / prod_coefs as f32) - 1.0;
        let nh5 = (ntt_odd % 5 == 0) as u8 as f32;
        (fp, fo, np, nh5)
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };
    [
        plog2(l as u64),
        plog2(s as u64),
        plog2(sum as u64),
        s as f32 / l.max(1) as f32,
        is_sqr as u8 as f32,
        fft_can as u8 as f32,
        gpu_can as u8 as f32,
        octave(l as u64),
        octave(sum as u64),
        fft_pad,
        fft_odd,
        ntt_pad,
        ntt_has5,
        plog2(leaf as u64),
        log_t,
    ]
}

/// Input feature vector for `mul_pick.net` (`MUL_NET_INPUTS`). `threads` and smooth-transform
/// features are computed only when `mul_net_pool(l, s, kn)` is true.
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
    mul_net_inputs_with_plan(l, s, is_sqr, kn, threads, None)
}

#[cfg(feature = "std")]
#[inline(always)]
fn dyn_mul_pick_with_plan(
    l: usize,
    s: usize,
    is_sqr: bool,
    kn: &MulPickKnobs,
    threads: impl FnOnce() -> usize,
    fft_plan_out: Option<(&FftTuning, &mut Option<FftProduct<'static>>)>,
) -> MulDynDispatch {
    let x = mul_net_inputs_with_plan(l, s, is_sqr, kn, threads, fft_plan_out);
    let can = mul_ways(l, s, is_sqr, kn);
    MUL_WAYS[crate::utils::net::pick::<MUL_NET_IN, MUL_NET_HIDDEN, MUL_NET_OUT, 5>(kn.net, &x, can)]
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
    dyn_mul_pick_with_plan(l, s, is_sqr, kn, threads, None)
}

#[cfg(feature = "std")]
#[inline(never)]
fn dyn_mul_pick_live(l: usize, s: usize, is_sqr: bool) -> MulDynDispatch {
    let kn = MulPickKnobs::read();
    dyn_mul_pick_at(l, s, is_sqr, &kn, pool_width)
}

/// `mul_dyn`'s choice for `l >= s` at the live knobs: `mul.kara` decides small products, and
/// `mul_pick.net` decides past it.
#[cfg(feature = "std")]
pub fn dyn_dispatch(l: usize, s: usize) -> MulDynDispatch {
    mul_fast_dispatch(l, s, k::mul::kara(), || dyn_mul_pick_live(l, s, false))
}

/// `mul_dyn`'s choice for `l >= s` at explicit knobs (invariant 6).
#[cfg(feature = "std")]
pub fn dyn_dispatch_at(l: usize, s: usize, kn: &MulPickKnobs) -> MulDynDispatch {
    mul_fast_dispatch(l, s, kn.kara, || {
        dyn_mul_pick_at(l, s, false, kn, pool_width)
    })
}

#[cfg(feature = "std")]
#[inline(never)]
fn mul_dyn_large(
    long: &[u64],
    short: &[u64],
    out_core: &mut [u64],
    kara: &'static crate::tuning::table::Table2,
) -> u64 {
    let (l, s) = (long.len(), short.len());
    let fft_kn = FftKnobs::read();
    let ntt_kn = NttKnobs::read();
    let fft_calm = fft_kn.calm_points();
    let ntt_calm = ntt_kn.calm();
    let kn = MulPickKnobs {
        kara,
        sqr_small: k::mul::sqr_small(),
        toom3_leaf: k::mul::toom3_leaf(),
        toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
        fft_calm,
        ntt_calm,
        ntt_threads: ntt_kn.threads,
        gpu_from: ntt_kn.gpu_product_from(),
        net: k::mul_pick::net(),
    };
    let pts = mul_fft_points(l, s);
    let ft = fft_tuning_from(&fft_kn, fft_calm, pts);
    let mut fft_plan = None;
    let alg = dyn_mul_pick_with_plan(l, s, false, &kn, pool_width, Some((&ft, &mut fft_plan)));
    match alg {
        MulDynDispatch::Prim => mul_set1_buf(long, short[0], out_core),
        MulDynDispatch::Prim2 => mul_set2_buf(long, short[0], short[1], out_core),
        MulDynDispatch::School => mul_buf(long, short, out_core),
        MulDynDispatch::Karatsuba => karatsuba_entry_dyn_with(long, short, out_core, kara),
        MulDynDispatch::Toom3 => toom_3_entry_dyn_with(long, short, out_core, kn.toom3_leaf, kara),
        MulDynDispatch::FFT => fft_dyn_with_plan(
            long,
            Some(short),
            out_core,
            &ft,
            fft_plan,
            Some((&ntt_kn, ntt_calm)),
        ),
        MulDynDispatch::NTT => {
            let nt = ntt_tuning_from(&ntt_kn, ntt_calm, mul_ntt_coefs(l, s));
            ntt_dyn(long, Some(short), out_core, &nt)
        }
    }
}

#[cfg(feature = "std")]
pub fn mul_dyn(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let out_len = a.len() + b.len() - 1;
    assert!(
        out.len() >= out_len,
        "out is not large enough for multiplication"
    );
    let (long, short) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let out_core = &mut out[..out_len];
    let (l, s) = (long.len(), short.len());
    let overflow = if s == 1 {
        mul_set1_buf(long, short[0], out_core)
    } else if s == 2 {
        mul_set2_buf(long, short[0], short[1], out_core)
    } else {
        let kara = k::mul::kara();
        if school_at(kara, l, s) {
            mul_buf(long, short, out_core)
        } else {
            mul_dyn_large(long, short, out_core, kara)
        }
    };
    absorb_top(out, out_len, overflow)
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

/// The static (`no_std`) product/square pick network's inputs (`mul_static_pick.net`), in groups.
pub const MUL_STATIC_NET_INPUTS: [&str; 8] = [
    "log2_l",
    "log2_s",
    "log2_sum", // size
    "ratio",
    "is_sqr", // shape
    "octave_l",
    "octave_sum",      // transform position
    "log2_toom3_leaf", // toom3
];
pub const MUL_STATIC_NET_GROUPS: [(&str, usize); 4] = [
    ("size", 3),
    ("shape", 2),
    ("transform position", 2),
    ("toom3", 1),
];
pub(crate) const MUL_STATIC_NET_IN: usize = dims::mul_static_pick::NET_IN;
pub(crate) const MUL_STATIC_NET_HIDDEN: usize = dims::mul_static_pick::NET_HIDDEN;
pub(crate) const MUL_STATIC_NET_OUT: usize = dims::mul_static_pick::NET_OUT;
const _: () = assert!(MUL_STATIC_NET_INPUTS.len() == MUL_STATIC_NET_IN);

/// Everything `mul_static`'s and `sqr_static`'s dispatcher reads, once per call (pure `core`).
#[derive(Debug, Clone, Copy)]
pub struct MulStaticPickKnobs<'a> {
    pub kara: &'static crate::tuning::table::Table2,
    pub sqr_small: &'a [u32],
    pub toom3_leaf: usize,
    pub toom3_sqr_leaf: usize,
    pub net: &'a [f32],
}

impl MulStaticPickKnobs<'static> {
    pub fn read() -> Self {
        MulStaticPickKnobs {
            kara: k::mul::kara(),
            sqr_small: k::mul::sqr_small(),
            toom3_leaf: k::mul::toom3_leaf(),
            toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
            net: k::mul_static_pick::net(),
        }
    }
}

/// From this short side up the static networks choose among the transforms alone. They are timed to
/// 8192 limbs (products) and 4096 (middle products), and past that may name any engine left to
/// them; schoolbook, Karatsuba and Toom-3 lose to a transform long before this size.
#[doc(hidden)]
pub const STATIC_TRANSFORMS_FROM: usize = 2048;

/// Eligible engines in `MUL_STATIC_WAYS` order for static `l x s` (`l >= s`, or `l == s` when `is_sqr`).
#[doc(hidden)]
#[inline]
pub fn mul_static_ways(l: usize, s: usize, is_sqr: bool, kn: &MulStaticPickKnobs) -> [bool; 5] {
    let [school, kara, toom, fft, ntt] =
        mul_ways_core(l, s, is_sqr, kn.toom3_leaf, kn.toom3_sqr_leaf);
    let small = s < STATIC_TRANSFORMS_FROM;
    [school && small, kara && small, toom && small, fft, ntt]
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

#[inline(never)]
fn static_mul_pick_live(l: usize, s: usize, is_sqr: bool) -> StaticDispatch {
    let kn = MulStaticPickKnobs::read();
    static_mul_pick_at(l, s, is_sqr, &kn)
}

/// `mul_static`'s choice for `l >= s` at the live knobs (pure `core`).
#[doc(hidden)]
pub fn static_dispatch(l: usize, s: usize) -> StaticDispatch {
    mul_fast_dispatch(l, s, k::mul::kara(), || static_mul_pick_live(l, s, false))
}

/// `mul_static`'s choice for `l >= s` at explicit knobs (invariant 6, pure `core`).
#[doc(hidden)]
pub fn static_dispatch_at(l: usize, s: usize, kn: &MulStaticPickKnobs) -> StaticDispatch {
    mul_fast_dispatch(l, s, kn.kara, || static_mul_pick_at(l, s, false, kn))
}

#[inline(never)]
fn mul_static_large<const N: usize>(
    long: &[u64],
    short: &[u64],
    out_core: &mut [u64],
    kara: &'static crate::tuning::table::Table2,
) -> u64 {
    let kn = MulStaticPickKnobs {
        kara,
        sqr_small: k::mul::sqr_small(),
        toom3_leaf: k::mul::toom3_leaf(),
        toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
        net: k::mul_static_pick::net(),
    };
    match static_mul_pick_at(long.len(), short.len(), false, &kn) {
        StaticDispatch::Prim => mul_set1_buf(long, short[0], out_core),
        StaticDispatch::Prim2 => mul_set2_buf(long, short[0], short[1], out_core),
        StaticDispatch::School => mul_buf(long, short, out_core),
        StaticDispatch::Karatsuba => karatsuba_entry_static_with::<N>(long, short, out_core, kara),
        StaticDispatch::Toom3 => {
            toom_3_entry_static_with::<N>(long, short, out_core, kn.toom3_leaf, kara)
        }
        StaticDispatch::FFT => fft_entry_static::<N>(long, short, out_core),
        StaticDispatch::NTT => ntt_entry_static::<N>(long, short, out_core),
    }
}

pub fn mul_static<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let out_len = a.len() + b.len() - 1;
    assert!(
        out_len <= out.len(),
        "out is not large enough for multiplication"
    );
    debug_assert!(
        out_len <= N,
        "multiplication exceeds static capacity N: {N}"
    );
    let (long, short) = if a.len() > b.len() { (a, b) } else { (b, a) };
    let out_core = &mut out[..out_len];
    let (l, s) = (long.len(), short.len());
    let overflow = if s == 1 {
        mul_set1_buf(long, short[0], out_core)
    } else if s == 2 {
        mul_set2_buf(long, short[0], short[1], out_core)
    } else {
        let kara = k::mul::kara();
        if school_at(kara, l, s) {
            mul_buf(long, short, out_core)
        } else {
            mul_static_large::<N>(long, short, out_core, kara)
        }
    };
    absorb_top(out, out_len, overflow)
}

pub fn mul_arr<const N: usize>(a: &[u64], b: &[u64]) -> ([u64; N], u64) {
    let mut out = [0; N];
    let of = mul_static::<N>(a, b, &mut out);
    (out, of)
}

// SQUARE MULTIPLICATION

// acc2:acc1:acc0 += 2 * s2:s1:s0.
#[inline(always)]
fn add_twice(s: [u64; 3], acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) {
    #[cfg(all(not(miri), target_arch = "x86_64"))]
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
        );
    }
    #[cfg(all(not(miri), target_arch = "aarch64"))]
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
        );
    }
    #[cfg(not(all(not(miri), any(target_arch = "x86_64", target_arch = "aarch64"))))]
    {
        let lo = (*acc1 as u128) << 64 | *acc0 as u128;
        let (lo, carry) = lo.overflowing_add(((s[1] as u128) << 64 | s[0] as u128) << 1);
        *acc0 = lo as u64;
        *acc1 = (lo >> 64) as u64;
        *acc2 += (s[2] << 1 | s[1] >> 63) + carry as u64;
    }
}

#[inline(always)]
fn sqr_elem_with<const ADX: bool>(
    buf: &[u64],
    n: usize,
    acc0: &mut u64,
    acc1: &mut u64,
    acc2: &mut u64,
) -> u64 {
    let mi = n.saturating_sub(buf.len() - 1);
    let mf = ((n + 1) / 2).min(buf.len());
    if mi < mf {
        let (mut s0, mut s1, mut s2) = (0, 0, 0);
        unsafe {
            let p = buf.as_ptr();
            mul_col::<ADX>(p.add(mi), p.add(n - mi), mf - mi, &mut s0, &mut s1, &mut s2);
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
    (*acc0, *acc1, *acc2) = (*acc1, *acc2, 0);
    out
}

#[inline(always)]
fn sqr_elem(buf: &[u64], n: usize, acc0: &mut u64, acc1: &mut u64, acc2: &mut u64) -> u64 {
    sqr_elem_with::<true>(buf, n, acc0, acc1, acc2)
}

// 4x4 corner of a doubled-multiplier square: 8 limbs of x^2 + below_bit * x + o, where
// v[k] = (x[k] << 1) | top_bit(prev). Low 4 limbs go to out[2i..2i+4]; high 4 seed K::add4.
#[inline(always)]
fn sqr_corner(x: [u64; 4], v: [u64; 4], below_bit: u64, o: [u64; 4]) -> [u64; 8] {
    let mac = |o: u64, a: u64, b: u64, c: u64| -> (u64, u64) {
        let t = o as u128 + a as u128 * b as u128 + c as u128;
        (t as u64, (t >> 64) as u64)
    };
    let (r0, c) = mac(o[0], x[0], x[0], below_bit * x[0]);
    let (r1, c) = mac(o[1], v[0], x[1], c);
    let (r2, c) = mac(o[2], v[0], x[2], c);
    let (r3, r4) = mac(o[3], v[0], x[3], c);
    let (r2, c) = mac(r2, x[1], x[1], (x[0] >> 63) * x[1]);
    let (r3, c) = mac(r3, v[1], x[2], c);
    let (r4, r5) = mac(r4, v[1], x[3], c);
    let (r4, c) = mac(r4, x[2], x[2], (x[1] >> 63) * x[2]);
    let (r5, r6) = mac(r5, v[2], x[3], c);
    let (r6, r7) = mac(r6, x[3], x[3], (x[2] >> 63) * x[3]);
    [r0, r1, r2, r3, r4, r5, r6, r7]
}

// Doubled-multiplier square without a separate `diag` pass: single rows (`K::set_c`/`K::add_c`)
// for the first `n - tail4` limbs where rows are long, and 4-row corners + `K::add4` over the
// last `tail4` (<= 16) limbs. Writes `out[..2n - 1]` and returns the top limb.
#[inline(always)]
fn sqr_doubled_rows<K: Rows>(x: &[u64], out: &mut [u64]) -> u64 {
    let n = x.len();
    debug_assert!(n >= 1 && out.len() >= 2 * n - 1);
    let tail4 = n.min(k::base::four_row_max().max(16)) & !3;
    let split = n - tail4;
    let mut below = 0u64;

    for i in 0..split {
        let xi = x[i];
        let o0 = if i == 0 { 0 } else { out[2 * i] };
        let d = xi as u128 * xi as u128 + (below * xi) as u128 + o0 as u128;
        out[2 * i] = d as u64;
        let carry = (d >> 64) as u64;
        if i + 1 == n {
            return carry;
        }
        let v = (xi << 1) | below;
        out[n + i] = if i == 0 {
            unsafe { K::set_c(v, &x[1..], &mut out[1..n], carry) }
        } else {
            unsafe { K::add_c(v, &x[i + 1..], &mut out[2 * i + 1..n + i], carry) }
        };
        below = xi >> 63;
    }

    let mut i = split;
    while i < n {
        let x4 = [x[i], x[i + 1], x[i + 2], x[i + 3]];
        let v4 = [
            (x4[0] << 1) | below,
            (x4[1] << 1) | (x4[0] >> 63),
            (x4[2] << 1) | (x4[1] >> 63),
            (x4[3] << 1) | (x4[2] >> 63),
        ];
        let o4 = if i == 0 {
            [0; 4]
        } else {
            [out[2 * i], out[2 * i + 1], out[2 * i + 2], out[2 * i + 3]]
        };
        let r = sqr_corner(x4, v4, below, o4);
        out[2 * i..2 * i + 4].copy_from_slice(&r[..4]);
        if i + 4 == n {
            out[2 * i + 4..2 * i + 7].copy_from_slice(&r[4..7]);
            return r[7];
        }
        let w = if i == 0 {
            unsafe { K::set4(&x[4..], v4, &mut out[4..n], [r[4], r[5], r[6], r[7]]) }
        } else {
            unsafe {
                K::add4(
                    &x[i + 4..],
                    v4,
                    &mut out[2 * i + 4..n + i],
                    [r[4], r[5], r[6], r[7]],
                )
            }
        };
        out[n + i..n + i + 4].copy_from_slice(&w);
        below = x4[3] >> 63;
        i += 4;
    }
    unreachable!()
}

#[inline(always)]
fn sqr_buf_doubled_rows<K: Rows>(buf: &[u64], out: &mut [u64]) -> u64 {
    let len = 2 * buf.len() - 1;
    let top = sqr_doubled_rows::<K>(buf, &mut out[..len]);
    absorb_top(out, len, top)
}

#[inline(always)]
fn sqr_buf_diag_rows<K: Rows>(buf: &[u64], out: &mut [u64]) -> u64 {
    let n = buf.len();
    let len = 2 * n - 1;
    out[0] = 0;
    out[n] = unsafe { K::set(buf[0], &buf[1..], &mut out[1..]) };
    for i in 1..n - 1 {
        out[n + i] = unsafe { K::add(buf[i], &buf[i + 1..], &mut out[2 * i + 1..]) };
    }
    let top = unsafe { K::diag(buf, &mut out[..len], 0) };
    absorb_top(out, len, top)
}

rows_dispatch!(fn sqr_buf_doubled_scalar(buf: &[u64], out: &mut [u64]) -> u64 = sqr_buf_doubled_rows);
rows_dispatch!(fn sqr_buf_diag_scalar(buf: &[u64], out: &mut [u64]) -> u64 = sqr_buf_diag_rows);

#[inline(always)]
fn sqr_fixed_2(x: &[u64], out: &mut [u64]) -> u64 {
    let (x0, x1) = (x[0] as u128, x[1] as u128);
    let p00 = x0 * x0;
    let p01 = x0 * x1;
    let p11 = x1 * x1;
    out[0] = p00 as u64;
    let (s1, c1) = (p00 >> 64).overflowing_add(p01);
    let (s1, c2) = s1.overflowing_add(p01);
    out[1] = s1 as u64;
    let s2 = (s1 >> 64) + (((c1 as u128) + (c2 as u128)) << 64) + p11;
    out[2] = s2 as u64;
    (s2 >> 64) as u64
}

#[inline(always)]
fn sqr_fixed_3(x: &[u64], out: &mut [u64]) -> u64 {
    let (x0, x1, x2) = (x[0] as u128, x[1] as u128, x[2] as u128);
    let p01 = x0 * x1;
    let p02 = x0 * x2;
    let p12 = x1 * x2;
    let o1 = p01 as u64;
    let t = (p01 >> 64) + p02;
    let o2 = t as u64;
    let t = (t >> 64) + p12;
    let o3 = t as u64;
    let o4 = (t >> 64) as u64;
    let d0 = x0 * x0;
    let d1 = x1 * x1;
    let d2 = x2 * x2;
    out[0] = d0 as u64;
    let s = (d0 >> 64) + ((o1 as u128) << 1);
    out[1] = s as u64;
    let s = (s >> 64) + (d1 as u64 as u128) + ((o2 as u128) << 1);
    out[2] = s as u64;
    let s = (s >> 64) + (d1 >> 64) + ((o3 as u128) << 1);
    out[3] = s as u64;
    let s = (s >> 64) + (d2 as u64 as u128) + ((o4 as u128) << 1);
    out[4] = s as u64;
    ((s >> 64) + (d2 >> 64)) as u64
}

pub fn sqr_buf(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    let len = 2 * n - 1;
    assert!(
        out.len() >= len,
        "out is not large enough for multiplication"
    );
    if n <= 3 {
        let top = match n {
            1 => {
                let t = buf[0] as u128 * buf[0] as u128;
                out[0] = t as u64;
                (t >> 64) as u64
            }
            2 => sqr_fixed_2(buf, out),
            3 => sqr_fixed_3(buf, out),
            _ => unreachable!(),
        };
        return absorb_top(out, len, top);
    }
    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    try_simd_strip!(
        {
            let min = k::base::simd_sqr_min();
            min < BASE_NEVER && n >= min
        },
        |cap| n <= cap,
        sqr_neon_strips,
        sqr_fma48_strips,
        sqr_avx2_strips,
        (buf, out)
    );
    if n <= k::base::sqr_doubled_max() {
        return sqr_buf_doubled_scalar(buf, out);
    }
    sqr_buf_diag_scalar(buf, out)
}

#[cfg(all(test, feature = "std"))]
pub(crate) fn sqr_buf_doubled(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let len = 2 * buf.len() - 1;
    assert!(out.len() >= len);
    sqr_buf_doubled_scalar(buf, out)
}

//KARATSUBA SQUARE
// karatsuba_core's balanced level on one operand, split at n / 2 (karatsuba_split(n, n)): the
// cross term fits out[split..] of an exact output from n = 4. A level's sizing asks for its
// largest sub-square, the cross square.

#[derive(Clone, Copy)]
struct SqrCuts<'a> {
    sqr_small: &'a [u32],
    kara_sqr: usize,
    toom3_sqr_leaf: usize,
}

impl SqrCuts<'static> {
    #[inline(always)]
    fn read_kara() -> Self {
        SqrCuts {
            sqr_small: k::mul::sqr_small(),
            kara_sqr: k::mul::karatsuba_sqr(),
            toom3_sqr_leaf: 0,
        }
    }

    #[inline(always)]
    fn read_toom() -> Self {
        SqrCuts {
            sqr_small: k::mul::sqr_small(),
            kara_sqr: k::mul::karatsuba_sqr(),
            toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
        }
    }
}

fn karatsuba_sqr_core_impl(
    buf: &[u64],
    split: usize,
    out: &mut [u64],
    cross: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    cuts: SqrCuts<'_>,
) -> u64 {
    let (x0, x1) = buf.split_at(split);
    // z0 + ((x0 + x1)² - z0 - z2) B^split + z2 B^(2 split); z0 = x0² and z2 = x1² tile out.
    let s = sum_into(&mut out[..=x1.len()], x1, x0);
    sqr_trimmed_into(s, cross, |x, o| karatsuba_sqr_mul(x, o, scratch, cuts));
    let (z0, z2) = out.split_at_mut(2 * split);
    sqr_trimmed_into(x0, z0, |x, o| karatsuba_sqr_mul(x, o, scratch, cuts));
    let of = sqr_trimmed_into(x1, z2, |x, o| karatsuba_sqr_mul(x, o, scratch, cuts));
    sub_buf(cross, &z0[..buf_len(z0)]);
    sub_buf(cross, &z2[..buf_len(z2)]);
    // z2's top limb, past z2 (nonzero only where out is exact).
    if of > 0 {
        sub_prim(&mut cross[z2.len()..], of);
    }
    of + add_buf(&mut out[split..], &cross[..buf_len(cross)]) as u64
}

// x² cut at split into out (>= 2n - 1 limbs), cross of karatsuba_split's length (n >= 4).
// pub(crate): the tuner times one level.
#[cfg(feature = "tune")]
pub(crate) fn karatsuba_sqr_core(
    buf: &[u64],
    split: usize,
    out: &mut [u64],
    cross: &mut [u64],
    scratch: &mut [u64],
) -> u64 {
    let cuts = SqrCuts::read_kara();
    // SAFETY: `karatsuba_sqr_core_impl` only writes initialized limbs into `scratch`.
    karatsuba_sqr_core_impl(
        buf,
        split,
        out,
        cross,
        unsafe { as_uninit_mut(scratch) },
        cuts,
    )
}

#[inline(always)]
fn karatsuba_sqr_is_school_with(n: usize, cuts: SqrCuts<'_>) -> bool {
    if n <= 5 {
        return true;
    }
    match crate::tuning::table::pick1(cuts.sqr_small, n as u64) {
        0 => true,
        3 => n <= cuts.kara_sqr,
        _ => false,
    }
}

#[inline(always)]
fn karatsuba_sqr_is_school(n: usize) -> bool {
    karatsuba_sqr_is_school_with(n, SqrCuts::read_kara())
}

fn karatsuba_sqr_mul(
    buf: &[u64],
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    cuts: SqrCuts<'_>,
) -> u64 {
    let n = buf.len();
    if karatsuba_sqr_is_school_with(n, cuts) {
        return sqr_buf(buf, out);
    }
    let (split, cross_len) = karatsuba_split(n, n);
    let (cross, rest) = scratch.split_at_mut(cross_len);
    karatsuba_sqr_core_impl(buf, split, out, init_zero(cross), rest, cuts)
}

// Knob-independent upper bound on `karatsuba_sqr_mul`'s scratch for n limbs over every valid
// `mul.sqr_small` table and `mul.karatsuba_sqr` cutoff.
fn karatsuba_sqr_bound(n: usize) -> usize {
    if n <= 5 {
        return 0;
    }
    karatsuba_sqr_level_scratch(n)
}

// The scratch karatsuba_sqr_mul needs for n limbs: none when it drops straight to sqr_buf,
// otherwise the table-independent recursive upper bound.
pub fn find_karatsuba_sqr_scratch_sz(n: usize) -> usize {
    if karatsuba_sqr_is_school(n) {
        return 0;
    }
    karatsuba_sqr_level_scratch(n)
}

// One level's scratch at n >= 4, whatever the table or cutoff: its cross buffer and the
// table-independent upper bound for its cross square (the sum carried).
pub fn karatsuba_sqr_level_scratch(n: usize) -> usize {
    karatsuba_split(n, n).1 + karatsuba_sqr_bound(n - n / 2 + 1)
}

// One Karatsuba level at the top, at any buf.len() from 4.
#[cfg(feature = "std")]
pub fn karatsuba_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    assert!(
        out.len() >= 2 * n - 1,
        "out is not large enough for multiplication"
    );
    if n < 4 {
        return sqr_buf(buf, out);
    }
    let (split, cross_len) = karatsuba_split(n, n);
    let need = karatsuba_sqr_level_scratch(n);
    let cuts = SqrCuts::read_kara();
    let mut scratch_guard = DynScratch::acquire_for(need);
    let (cross, rest) = scratch_guard.get_uninit(need).split_at_mut(cross_len);
    karatsuba_sqr_core_impl(buf, split, out, init_zero(cross), rest, cuts)
}

// karatsuba_sqr_entry_dyn on stack scratch: N and about three limbs a level; schoolbook past the
// guard (out of contract).
pub fn karatsuba_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    type Scratch<const N: usize> = StaticScratch<N, 1, 192>;
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    assert!(
        out.len() >= 2 * n - 1,
        "out is not large enough for multiplication"
    );
    if n < 4 {
        return sqr_buf(buf, out);
    }
    let (split, cross_len) = karatsuba_split(n, n);
    let scratch_sz = karatsuba_sqr_level_scratch(n);
    if scratch_sz > Scratch::<N>::LEN {
        return sqr_buf(buf, out);
    }
    let cuts = SqrCuts::read_kara();
    let mut scratch = Scratch::<N>::new();
    let (cross, rest) = scratch.get_uninit(scratch_sz).split_at_mut(cross_len);
    karatsuba_sqr_core_impl(buf, split, out, init_zero(cross), rest, cuts)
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
// squared. Never inlined, as toom_33 is not. When `TABLE` is true, recursive sub-squares dispatch
// through `mul.sqr_small` (`toom_3_sqr_sub`); otherwise through `toom_3_sqr_at(..., leaf)`.
#[inline(never)]
fn toom_3_sqr_core<const TABLE: bool>(
    x: &[u64],
    k: usize,
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    cuts: SqrCuts<'_>,
) -> u64 {
    let (kk, w) = (k + 1, 2 * k + 1);
    let ([a0, a1], a2) = split_buf(x, [k, k]);
    let ([wm, w2], rest) = split_uninit_buf(scratch, [w, w]);
    let (v0, w1) = out.split_at_mut(2 * k);
    // a(1), |a(-1)| and a(2) = a(1) + a1 + 3 a2: k + 1 limbs, tops at most 2, 1 and 6. Each square
    // fits its 2k + 1 limbs, so returns 0.
    // SAFETY: `toom_3_eval` only writes initialized limbs into `v0[..kk]`.
    toom_3_eval(
        [a0, a1, a2],
        &mut wm[..k],
        unsafe { as_uninit_mut(&mut v0[..kk]) },
        &mut w2[..kk],
    );
    init_zero(&mut wm[k..]);
    init_zero(&mut w2[kk..]);
    // SAFETY: `wm[..k]` and `w2[..kk]` initialized by `toom_3_eval`; tails by `init_zero`.
    let wm = unsafe { assume_init_mut(wm) };
    let w2 = unsafe { assume_init_mut(w2) };
    toom_3_eval2(&v0[..kk], a1, a2, &mut w1[..kk]);
    sqr_trimmed_into(&w2[..kk], wm, |x, o| {
        toom_3_sqr_step::<TABLE>(x, o, rest, cuts)
    });
    sqr_trimmed_into(&w1[..kk], w2, |x, o| {
        toom_3_sqr_step::<TABLE>(x, o, rest, cuts)
    });
    sqr_trimmed_into(&v0[..kk], &mut w1[..w], |x, o| {
        toom_3_sqr_step::<TABLE>(x, o, rest, cuts)
    });
    sqr_trimmed_into(a0, v0, |x, o| toom_3_sqr_step::<TABLE>(x, o, rest, cuts));
    toom_3_interpolate(out, k, wm, w2, 2 * a2.len(), false, |o| {
        sqr_trimmed_into(a2, o, |x, dst| toom_3_sqr_step::<TABLE>(x, dst, rest, cuts))
    })
}

#[inline(always)]
fn toom_3_sqr_step<const TABLE: bool>(
    x: &[u64],
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    cuts: SqrCuts<'_>,
) -> u64 {
    if TABLE {
        toom_3_sqr_sub(x, out, scratch, cuts)
    } else {
        toom_3_sqr_at(x, out, scratch, cuts)
    }
}

// Recursive sub-square dispatch for Toom-3 squaring: reads `mul.sqr_small` directly so small
// sub-squares pick School, Karatsuba, or Toom-3 in one scan; past the table (`model`), falls back
// to `mul.toom3_sqr_leaf` without reading the neural network inside recursion.
fn toom_3_sqr_sub(
    x: &[u64],
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    cuts: SqrCuts<'_>,
) -> u64 {
    let n = x.len();
    if n < TOOM_3_MIN_LEAF {
        return sqr_buf(x, out);
    }
    match crate::tuning::table::pick1(cuts.sqr_small, n as u64) {
        0 => sqr_buf(x, out),
        1 => karatsuba_sqr_mul(x, out, scratch, cuts),
        2 => toom_3_sqr_core::<true>(x, n.div_ceil(3), out, scratch, cuts),
        _ => {
            if is_toom_3_sqr_at(n, cuts.toom3_sqr_leaf) {
                toom_3_sqr_core::<true>(x, n.div_ceil(3), out, scratch, cuts)
            } else {
                karatsuba_sqr_mul(x, out, scratch, cuts)
            }
        }
    }
}

// x² into out (>= 2n - 1 limbs) at an explicit Toom-3 leaf cutoff.
fn toom_3_sqr_at(
    x: &[u64],
    out: &mut [u64],
    scratch: &mut [MaybeUninit<u64>],
    cuts: SqrCuts<'_>,
) -> u64 {
    if !is_toom_3_sqr_at(x.len(), cuts.toom3_sqr_leaf) {
        return karatsuba_sqr_mul(x, out, scratch, cuts);
    }
    toom_3_sqr_core::<false>(x, x.len().div_ceil(3), out, scratch, cuts)
}

// Knob-independent upper bound on `toom_3_sqr_core`'s scratch over every valid `mul.sqr_small`
// table, `mul.karatsuba_sqr`, and `leaf >= 5`. Monotone in n, so k + 1 dominates k and n - 2k.
pub fn find_toom_3_sqr_scratch(n: usize) -> usize {
    let kara = karatsuba_sqr_bound(n);
    if n < TOOM_3_MIN_LEAF {
        return kara;
    }
    let k = n.div_ceil(3);
    kara.max(4 * k + 2 + find_toom_3_sqr_scratch(k + 1))
}

/// Scratch required by `toom_3_sqr_at` stopping Toom-3 recursion at `leaf.max(TOOM_3_MIN_LEAF)`
/// (pure `core`).
pub fn find_toom_3_sqr_scratch_at(n: usize, leaf: usize) -> usize {
    let leaf = leaf.max(TOOM_3_MIN_LEAF);
    let kara = karatsuba_sqr_bound(n);
    if n < leaf {
        return kara;
    }
    let k = n.div_ceil(3);
    kara.max(4 * k + 2 + find_toom_3_sqr_scratch_at(k + 1, leaf))
}

#[cfg(feature = "std")]
#[inline(always)]
fn toom_3_sqr_dyn_with<const TABLE: bool>(buf: &[u64], out: &mut [u64], cuts: SqrCuts<'_>) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    assert!(
        out.len() >= 2 * n - 1,
        "out is not large enough for multiplication"
    );
    if TABLE && n < TOOM_3_MIN_LEAF {
        return sqr_buf(buf, out);
    }
    let need = if TABLE {
        find_toom_3_sqr_scratch(n)
    } else {
        find_toom_3_sqr_scratch_at(n, cuts.toom3_sqr_leaf)
    };
    let mut scratch = DynScratch::acquire_for(need);
    if TABLE {
        toom_3_sqr_core::<true>(buf, n.div_ceil(3), out, scratch.get_uninit(need), cuts)
    } else {
        toom_3_sqr_at(buf, out, scratch.get_uninit(need), cuts)
    }
}

#[cfg(feature = "std")]
pub fn toom_3_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    toom_3_sqr_dyn_with::<true>(buf, out, SqrCuts::read_toom())
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn toom_3_sqr_entry_dyn_at(buf: &[u64], out: &mut [u64], leaf: usize) -> u64 {
    let mut cuts = SqrCuts::read_kara();
    cuts.toom3_sqr_leaf = leaf;
    toom_3_sqr_dyn_with::<false>(buf, out, cuts)
}

#[inline(always)]
fn toom_3_sqr_static_with<const N: usize, const TABLE: bool>(
    buf: &[u64],
    out: &mut [u64],
    cuts: SqrCuts<'_>,
) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    assert!(
        out.len() >= 2 * n - 1,
        "out is not large enough for multiplication"
    );
    if TABLE && n < TOOM_3_MIN_LEAF {
        return sqr_buf(buf, out);
    }
    let need = if TABLE {
        find_toom_3_sqr_scratch(n)
    } else {
        find_toom_3_sqr_scratch_at(n, cuts.toom3_sqr_leaf)
    };
    if need > StaticScratch::<N, 2>::LEN {
        return karatsuba_sqr_entry_static::<N>(buf, out);
    }
    let mut scratch = StaticScratch::<N, 2>::new();
    if TABLE {
        toom_3_sqr_core::<true>(buf, n.div_ceil(3), out, scratch.get_uninit(need), cuts)
    } else {
        toom_3_sqr_at(buf, out, scratch.get_uninit(need), cuts)
    }
}

// toom_3_sqr_entry_dyn on stack scratch: up to 2N limbs.
pub fn toom_3_sqr_entry_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    toom_3_sqr_static_with::<N, true>(buf, out, SqrCuts::read_toom())
}

#[doc(hidden)]
pub fn toom_3_sqr_entry_static_at<const N: usize>(
    buf: &[u64],
    out: &mut [u64],
    leaf: usize,
) -> u64 {
    let mut cuts = SqrCuts::read_kara();
    cuts.toom3_sqr_leaf = leaf;
    toom_3_sqr_static_with::<N, false>(buf, out, cuts)
}

//FFT SQUARE

/// `buf^2` into `out` via `bigbits_fft::Product::sqr` under [`FFT_VERIFICATION`], falling back
/// transparently to [`ntt_sqr_entry_dyn`] when unproven or out of reach.
#[cfg(feature = "std")]
pub fn fft_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    let pts = mul_fft_points(buf.len(), buf.len());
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
pub fn fft_sqr_entry_static_at<const N: usize>(buf: &[u64], out: &mut [u64], t: &FftTuning) -> u64 {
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
#[cfg(feature = "std")]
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
pub const BNM1_WAYS: [Bnm1Pick; 3] = [Bnm1Pick::SqrFold, Bnm1Pick::CyclicFft, Bnm1Pick::CyclicNtt];

/// Dynamic cyclic-square pick network's inputs (`bnm1_pick.net`), in groups.
#[cfg(feature = "std")]
pub const BNM1_NET_INPUTS: [&str; 7] = [
    "log2_a",
    "log2_m",
    "fill",
    "octave_m",     // size
    "fft_can",      // cyclic
    "gpu_can",      // gpu
    "log2_threads", // pool
];
#[cfg(feature = "std")]
pub const BNM1_NET_GROUPS: [(&str, usize); 4] =
    [("size", 4), ("cyclic", 1), ("gpu", 1), ("pool", 1)];
#[cfg(feature = "std")]
const BNM1_NET_IN: usize = dims::bnm1_pick::NET_IN;
#[cfg(feature = "std")]
const BNM1_NET_HIDDEN: usize = dims::bnm1_pick::NET_HIDDEN;
#[cfg(feature = "std")]
const BNM1_NET_OUT: usize = dims::bnm1_pick::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(BNM1_NET_INPUTS.len() == BNM1_NET_IN);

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
            floor: k::mul_floors::bnm1_floor(),
            fft_calm: fft_calm_points(),
            ntt_calm: ntt.calm(),
            ntt_threads: ntt.threads,
            gpu_spec_from: ntt.gpu_spec_from(),
            net: k::bnm1_pick::net(),
        }
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn bnm1_fft_points(m: usize) -> usize {
    2usize.saturating_mul(m)
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bnm1_net_pool(a_len: usize, m: usize, ntt_can: bool, kn: &Bnm1PickKnobs) -> bool {
    let fft_pts = bnm1_fft_points(m).max(mul_fft_points(a_len, a_len));
    let ntt_coefs = if ntt_can {
        mul_ntt_coefs(a_len, a_len).max(m)
    } else {
        mul_ntt_coefs(a_len, a_len)
    };
    fft_pts >= kn.fft_calm
        || ntt_coefs > kn.ntt_calm
        || (ntt_can && kn.gpu_spec_from.is_some_and(|from| m >= from))
}

#[cfg(feature = "std")]
#[doc(hidden)]
#[inline]
pub fn bnm1_ways(m: usize) -> [bool; 3] {
    [true, bnm1_fft_can(m), bnm1_ntt_can(m)]
}

#[cfg(feature = "std")]
#[inline(always)]
fn bnm1_net_inputs_for(
    a_len: usize,
    m: usize,
    fft_can: bool,
    ntt_can: bool,
    kn: &Bnm1PickKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; BNM1_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let (gpu_can, log_t) = net_pool_gpu(
        bnm1_net_pool(a_len, m, ntt_can, kn),
        ntt_can,
        kn.gpu_spec_from,
        m,
        kn.ntt_threads,
        threads,
    );
    [
        plog2(a_len.max(1) as u64),
        plog2(m.max(1) as u64),
        a_len as f32 / m.max(1) as f32,
        octave(m.max(1) as u64),
        fft_can as u8 as f32,
        gpu_can as u8 as f32,
        log_t,
    ]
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
    bnm1_net_inputs_for(a_len, m, bnm1_fft_can(m), bnm1_ntt_can(m), kn, threads)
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
    let x = bnm1_net_inputs_for(a_len, m, can[1], can[2], kn, threads);
    BNM1_WAYS
        [crate::utils::net::pick::<BNM1_NET_IN, BNM1_NET_HIDDEN, BNM1_NET_OUT, 3>(kn.net, &x, can)]
}

#[cfg(feature = "std")]
#[inline(never)]
fn bnm1_pick_live(a_len: usize, m: usize) -> Bnm1Pick {
    let can = bnm1_ways(m);
    if !can[1] && !can[2] {
        return Bnm1Pick::SqrFold;
    }
    let kn = Bnm1PickKnobs::read();
    let x = bnm1_net_inputs_for(a_len, m, can[1], can[2], &kn, pool_width);
    BNM1_WAYS
        [crate::utils::net::pick::<BNM1_NET_IN, BNM1_NET_HIDDEN, BNM1_NET_OUT, 3>(kn.net, &x, can)]
}

/// `sqr_mod_bnm1_dyn`'s choice for `(a_len, m)` at the live knobs.
#[cfg(feature = "std")]
pub fn bnm1_pick(a_len: usize, m: usize) -> Bnm1Pick {
    if a_len < k::mul_floors::bnm1_floor() {
        return Bnm1Pick::SqrFold;
    }
    bnm1_pick_live(a_len, m)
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
    let t = fft_tuning(bnm1_fft_points(out.len()));
    fft_sqr_mod_bnm1_dyn_at(a, out, &t);
}

/// Alias of [`fft_sqr_mod_bnm1_dyn`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_sqr_mod_bnm1(a: &[u64], out: &mut [u64]) {
    fft_sqr_mod_bnm1_dyn(a, out);
}

#[inline(always)]
fn fft_cyclic_run(
    plan: &fft_limb::SpectrumPlan<'_>,
    a: &[u64],
    spec: &mut [u64],
    out: &mut [u64],
) -> Result<i64, FftError> {
    let mut x = plan.forward(a, &mut spec[..plan.spectrum_len()]);
    x.square();
    plan.invert_carried(x, 0, out)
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
        let spec_len = plan.spectrum_len();
        let mut guard = DynScratch::acquire_for(spec_len);
        fft_cyclic_run(&plan, a, guard.get_init(spec_len), out)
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
    assert!(
        m <= N && a.len() <= m,
        "cyclic square exceeds static capacity"
    );
    if a.is_empty() {
        out.fill(0);
        return;
    }
    let t = &fft_off_pool(t);
    let terms = fft_limb::SpectrumPlan::term_weight(a.len(), a.len());
    let res = fft_limb::SpectrumPlan::cyclic_table_len(m, terms).and_then(|table_len| {
        let spec_max =
            fft_limb::SpectrumPlan::SPECTRUM_SLOPE / 2 * m + fft_limb::SpectrumPlan::SPECTRUM_EXTRA;
        let mut guard = FftCyclicScratch::<N>::new();
        let [tables, spec] = guard.get_splits_uninit([table_len, spec_max]);
        let plan = fft_limb::SpectrumPlan::cyclic_in(m, terms, init_zero(tables), t)?;
        let spec = init_zero(&mut spec[..plan.spectrum_len()]);
        fft_cyclic_run(&plan, a, spec, out)
    });
    match res {
        Ok(carry) => fft_cyclic_wrap(out, carry),
        Err(_) => {
            note_reroute();
            let mut scratch = StaticScratch::<N, 2>::new();
            let full = init_zero(scratch.get_uninit(2 * a.len()));
            if 2 * a.len() <= N {
                sqr_static::<N>(a, full);
            } else {
                sqr_buf(a, full);
            }
            fold_mod_bnm1(full, out);
        }
    }
}

#[cfg(feature = "std")]
#[inline(never)]
fn sqr_mod_bnm1_dyn_large(a: &[u64], out: &mut [u64]) {
    let m = out.len();
    let can = bnm1_ways(m);
    let pick = if !can[1] && !can[2] {
        Bnm1Pick::SqrFold
    } else {
        let fft_kn = FftKnobs::read();
        let ntt_kn = NttKnobs::read();
        let fft_calm = fft_kn.calm_points();
        let ntt_calm = ntt_kn.calm();
        let kn = Bnm1PickKnobs {
            floor: 0,
            fft_calm,
            ntt_calm,
            ntt_threads: ntt_kn.threads,
            gpu_spec_from: ntt_kn.gpu_spec_from(),
            net: k::bnm1_pick::net(),
        };
        let x = bnm1_net_inputs_for(a.len(), m, can[1], can[2], &kn, pool_width);
        let p = BNM1_WAYS[crate::utils::net::pick::<BNM1_NET_IN, BNM1_NET_HIDDEN, BNM1_NET_OUT, 3>(
            kn.net, &x, can,
        )];
        match p {
            Bnm1Pick::CyclicFft => {
                let ft = fft_tuning_from(&fft_kn, fft_calm, bnm1_fft_points(m));
                fft_sqr_mod_bnm1_dyn_at(a, out, &ft);
                return;
            }
            Bnm1Pick::CyclicNtt => {
                let nt = ntt_tuning_from(&ntt_kn, ntt_calm, m);
                ntt_sqr_mod_bnm1_dyn_impl(a, out, &nt, false);
                return;
            }
            Bnm1Pick::SqrFold => Bnm1Pick::SqrFold,
        }
    };
    debug_assert_eq!(pick, Bnm1Pick::SqrFold);
    let mut guard = DynScratch::acquire_for(2 * a.len());
    let square = guard.get_init(2 * a.len());
    sqr_dyn(a, square);
    fold_mod_bnm1(square, out);
}

/// Computes `a² mod (B^m − 1)`, `m = out.len()`, `B = 2^64`, as the canonical residue in
/// `[0, B^m − 1)`. Requires `a`'s trimmed length to be at most `m`. Dispatches via
/// `bnm1_pick.net` (past `mul_floors.bnm1_floor`) among `sqr_dyn` + fold, cyclic FFT, and cyclic NTT.
#[cfg(feature = "std")]
pub fn sqr_mod_bnm1_dyn(a: &[u64], out: &mut [u64]) {
    let a = &a[..buf_len(a)];
    let m = out.len();
    assert!(a.len() <= m, "a must fit the modulus's m limbs");
    if a.is_empty() {
        out.fill(0);
        return;
    }
    if a.len() < k::mul_floors::bnm1_floor() {
        let mut guard = DynScratch::acquire_for(2 * a.len());
        let square = guard.get_init(2 * a.len());
        sqr_dyn(a, square);
        fold_mod_bnm1(square, out);
        return;
    }
    sqr_mod_bnm1_dyn_large(a, out);
}

//NTT SQUARE

#[cfg(feature = "std")]
pub fn ntt_sqr_entry_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    ntt_sqr_entry_dyn_at(buf, out, &ntt_tuning(mul_ntt_coefs(buf.len(), buf.len())))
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
#[cfg(feature = "std")]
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
#[cfg(feature = "std")]
pub(crate) fn bnm1_ntt_can(m: usize) -> bool {
    m > 0
        && (Convolution::cyclic_len32(m).ok() == Some(m)
            || Convolution::cyclic_len64(m).ok() == Some(m))
}

/// `a^2 mod (B^m - 1)` (canonical, `m = out.len()`, `a.len() <= m`) using `bigbits_ntt::Convolution`
/// on `Shape::Cyclic { n: m }`, falling back to a full NTT square + fold if `m` is not a valid NTT cyclic size.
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
fn ntt_bnm1_dyn_impl(a: &[u64], b: Option<&[u64]>, out: &mut [u64], t: &Tuning, explicit: bool) {
    let a = &a[..buf_len(a)];
    let b = b.map(|x| &x[..buf_len(x)]);
    let m = out.len();
    assert!(
        m > 0 && a.len() <= m && b.is_none_or(|x| x.len() <= m),
        "operands must fit the modulus's m limbs"
    );
    if a.is_empty() || b.is_some_and(|x| x.is_empty()) {
        out.fill(0);
        return;
    }
    let run = |conv: Convolution, out: &mut [u64]| -> bool {
        let work = match b {
            Some(_) => conv.scratch_len(),
            None => conv.sqr_scratch_len(),
        };
        let mut guard = DynScratch::acquire_for(3 * m + work);
        let [lo, mid, hi, scratch] = guard.get_splits_init([m, m, m, work]);
        let ok = match b {
            Some(b) => conv.mul(a, b, lo, mid, hi, scratch).is_ok(),
            None => conv.sqr(a, lo, mid, hi, scratch).is_ok(),
        };
        if !ok {
            return false;
        }
        ntt_cyclic_fold(lo, mid, hi, out);
        true
    };
    let shape = NttShape::Cyclic { n: m };
    #[cfg(feature = "gpu")]
    if ntt_want_gpu_spec(m, t, explicit) {
        let conv = pick_wide_or_narrow(
            t.device_wide(),
            m,
            || Convolution::gpu64(shape, t),
            || Convolution::gpu32(shape, t),
        );
        if let Ok(conv) = conv {
            if run(conv, out) {
                return;
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    let _ = explicit;
    let conv = pick_wide_or_narrow(
        t.wide(),
        m,
        || Convolution::cpu64(shape, t),
        || Convolution::cpu32(shape, t),
    );
    if let Ok(conv) = conv {
        assert!(run(conv, out), "a CPU convolution has no device to fault");
        return;
    }
    let full_len = a.len() + b.map_or(a.len(), |x| x.len());
    let mut guard = DynScratch::acquire_for(full_len);
    let full = guard.get_init(full_len);
    match b {
        Some(b) => {
            ntt_entry_dyn_at(a, b, full, t);
        }
        None => {
            ntt_sqr_entry_dyn_at(a, full, t);
        }
    }
    fold_mod_bnm1(full, out);
}

#[cfg(feature = "std")]
fn ntt_sqr_mod_bnm1_dyn_impl(a: &[u64], out: &mut [u64], t: &Tuning, explicit: bool) {
    ntt_bnm1_dyn_impl(a, None, out, t, explicit);
}

// WRAPPED PRODUCT (mod B^m - 1) — Wave 3B `OPT-DIV-01` provider.

#[inline(always)]
fn fft_cyclic_mul_run(
    plan: &fft_limb::SpectrumPlan<'_>,
    a: &[u64],
    b: &[u64],
    s0: &mut [u64],
    s1: &mut [u64],
    out: &mut [u64],
) -> Result<i64, FftError> {
    let w = plan.spectrum_len();
    let mut x = plan.forward(a, &mut s0[..w]);
    let y = plan.forward(b, &mut s1[..w]);
    x.mul_assign(&y);
    plan.invert_carried(x, 0, out)
}

/// `a * b mod (B^m - 1)` (canonical, `m = out.len()`, trimmed lengths `<= m`) using
/// `bigbits_fft::limb::SpectrumPlan::cyclic`, rerouting to [`ntt_mul_mod_bnm1_dyn`] if unproven
/// or outside FFT cyclic reach.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_mul_mod_bnm1_dyn(a: &[u64], b: &[u64], out: &mut [u64]) {
    let t = fft_tuning(bnm1_fft_points(out.len()));
    fft_mul_mod_bnm1_dyn_at(a, b, out, &t);
}

/// [`fft_mul_mod_bnm1_dyn`] under an explicit [`bigbits_fft::Tuning`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_mul_mod_bnm1_dyn_at(a: &[u64], b: &[u64], out: &mut [u64], t: &FftTuning) {
    let a = &a[..buf_len(a)];
    let b = &b[..buf_len(b)];
    let m = out.len();
    assert!(
        m > 0 && a.len() <= m && b.len() <= m,
        "operands must fit the modulus's m limbs"
    );
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return;
    }
    let terms = fft_limb::SpectrumPlan::term_weight(a.len(), b.len());
    let res = fft_limb::SpectrumPlan::cyclic(m, terms, t).and_then(|plan| {
        let spec_len = plan.spectrum_len();
        let mut guard = DynScratch::acquire_for(2 * spec_len);
        let [s0, s1] = guard.get_splits_init([spec_len, spec_len]);
        fft_cyclic_mul_run(&plan, a, b, s0, s1, out)
    });
    match res {
        Ok(carry) => fft_cyclic_wrap(out, carry),
        Err(_) => {
            note_reroute();
            ntt_mul_mod_bnm1_dyn(a, b, out);
        }
    }
}

/// `a * b mod (B^m - 1)` (canonical, `m = out.len()`, trimmed lengths `<= m`) using
/// `bigbits_ntt::Convolution` on `Shape::Cyclic { n: m }`, falling back to full NTT + fold if
/// `m` is not a valid NTT cyclic size.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_mul_mod_bnm1_dyn(a: &[u64], b: &[u64], out: &mut [u64]) {
    let t = ntt_tuning(out.len());
    ntt_bnm1_dyn_impl(a, Some(b), out, &t, false);
}

/// [`ntt_mul_mod_bnm1_dyn`] under an explicit tuning of the NTT.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_mul_mod_bnm1_dyn_at(a: &[u64], b: &[u64], out: &mut [u64], t: &Tuning) {
    ntt_bnm1_dyn_impl(a, Some(b), out, t, true);
}

#[cfg(feature = "std")]
#[inline(never)]
fn mul_mod_bnm1_dyn_large(long: &[u64], short: &[u64], out: &mut [u64]) {
    let m = out.len();
    let can = bnm1_ways(m);
    if can[1] || can[2] {
        let fft_kn = FftKnobs::read();
        let ntt_kn = NttKnobs::read();
        let fft_calm = fft_kn.calm_points();
        let ntt_calm = ntt_kn.calm();
        let kn = Bnm1PickKnobs {
            floor: 0,
            fft_calm,
            ntt_calm,
            ntt_threads: ntt_kn.threads,
            gpu_spec_from: ntt_kn.gpu_spec_from(),
            net: k::bnm1_pick::net(),
        };
        let x = bnm1_net_inputs_for(short.len(), m, can[1], can[2], &kn, pool_width);
        match BNM1_WAYS[crate::utils::net::pick::<BNM1_NET_IN, BNM1_NET_HIDDEN, BNM1_NET_OUT, 3>(
            kn.net, &x, can,
        )] {
            Bnm1Pick::CyclicFft => {
                let ft = fft_tuning_from(&fft_kn, fft_calm, bnm1_fft_points(m));
                fft_mul_mod_bnm1_dyn_at(long, short, out, &ft);
                return;
            }
            Bnm1Pick::CyclicNtt => {
                let nt = ntt_tuning_from(&ntt_kn, ntt_calm, m);
                ntt_bnm1_dyn_impl(long, Some(short), out, &nt, false);
                return;
            }
            Bnm1Pick::SqrFold => {}
        }
    }
    let full_len = long.len() + short.len();
    let mut guard = DynScratch::acquire_for(full_len);
    let full = guard.get_init(full_len);
    mul_dyn(long, short, full);
    fold_mod_bnm1(full, out);
}

/// Computes `a * b mod (B^m - 1)`, `m = out.len()`, `B = 2^64`, as the canonical residue in
/// `[0, B^m - 1)`. Requires trimmed lengths of `a` and `b` to be at most `m`.
///
/// Uses cyclic FFT (`SpectrumPlan::cyclic`) or cyclic NTT (`Convolution` `Shape::Cyclic`) when
/// `min(|a|, |b|)` reaches `mul_floors.bnm1_floor` and `m` is a cyclic transform size (e.g. from
/// [`bnm1_size`]); otherwise multiplies via [`mul_dyn`] and folds with `fold_mod_bnm1`.
#[cfg(feature = "std")]
pub fn mul_mod_bnm1_dyn(a: &[u64], b: &[u64], out: &mut [u64]) {
    let a = &a[..buf_len(a)];
    let b = &b[..buf_len(b)];
    let m = out.len();
    assert!(
        m > 0 && a.len() <= m && b.len() <= m,
        "operands must fit the modulus's m limbs"
    );
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return;
    }
    if a.len() + b.len() <= m {
        mul_dyn(a, b, out);
        canon_mod_bnm1(out);
        return;
    }
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if short.len() < k::mul_floors::bnm1_floor() {
        let full_len = long.len() + short.len();
        let mut guard = DynScratch::acquire_for(full_len);
        let full = guard.get_init(full_len);
        mul_dyn(long, short, full);
        fold_mod_bnm1(full, out);
        return;
    }
    mul_mod_bnm1_dyn_large(long, short, out);
}

// Static cyclic FFT product guard: tables + 2 spectra for modulus m <= N.
const FFT_CYCLIC_MUL_ROWS: usize =
    fft_limb::SpectrumPlan::TABLE_SLOPE / 2 + fft_limb::SpectrumPlan::SPECTRUM_SLOPE;
const FFT_CYCLIC_MUL_EXTRA: usize =
    fft_limb::SpectrumPlan::TABLE_EXTRA + 2 * fft_limb::SpectrumPlan::SPECTRUM_EXTRA;
type FftCyclicMulScratch<const N: usize> =
    StaticScratch<N, FFT_CYCLIC_MUL_ROWS, FFT_CYCLIC_MUL_EXTRA>;

#[inline(never)]
fn fft_mul_mod_bnm1_static_try<const N: usize>(
    a: &[u64],
    b: &[u64],
    out: &mut [u64],
    t: &FftTuning,
) -> bool {
    let m = out.len();
    let t = &fft_off_pool(t);
    let terms = fft_limb::SpectrumPlan::term_weight(a.len(), b.len());
    let Ok(table_len) = fft_limb::SpectrumPlan::cyclic_table_len(m, terms) else {
        return false;
    };
    let spec_max =
        fft_limb::SpectrumPlan::SPECTRUM_SLOPE / 2 * m + fft_limb::SpectrumPlan::SPECTRUM_EXTRA;
    if table_len + 2 * spec_max > FftCyclicMulScratch::<N>::LEN {
        return false;
    }
    let mut guard = FftCyclicMulScratch::<N>::new();
    let [tables, s0, s1] = guard.get_splits_uninit([table_len, spec_max, spec_max]);
    let Ok(plan) = fft_limb::SpectrumPlan::cyclic_in(m, terms, init_zero(tables), t) else {
        return false;
    };
    let w = plan.spectrum_len();
    match fft_cyclic_mul_run(
        &plan,
        a,
        b,
        init_zero(&mut s0[..w]),
        init_zero(&mut s1[..w]),
        out,
    ) {
        Ok(carry) => {
            fft_cyclic_wrap(out, carry);
            true
        }
        Err(_) => {
            note_reroute();
            false
        }
    }
}

#[inline(never)]
fn mul_mod_bnm1_static_fold_fit<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) {
    let full_len = a.len() + b.len();
    let mut guard = StaticScratch::<N, 1>::new();
    let full = init_zero(guard.get_uninit(full_len));
    mul_static::<N>(a, b, full);
    fold_mod_bnm1(full, out);
}

// Fallback when `a.len() + b.len() > N` (`a.len() <= m <= N`, `b.len() <= m <= N`): splits each
// operand in half so every sub-product has `<= N` limbs and runs through `mul_static::<N>`.
#[inline(never)]
fn mul_mod_bnm1_static_fold_wide<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) {
    let full_len = a.len() + b.len();
    let h = a.len() / 2;
    let k = b.len() / 2;
    let (a0, a1) = a.split_at(h);
    let (b0, b1) = b.split_at(k);
    let mut guard = StaticScratch::<N, 3>::new();
    let [full_u, tmp_u] = guard.get_splits_uninit([full_len, N]);
    let full = init_zero(full_u);
    if !a0.is_empty() && !b0.is_empty() {
        let of = mul_static::<N>(a0, b0, &mut full[..h + k]);
        debug_assert_eq!(of, 0);
    }
    if !a1.is_empty() && !b1.is_empty() {
        let of = mul_static::<N>(a1, b1, &mut full[h + k..]);
        debug_assert_eq!(of, 0);
    }
    if !a0.is_empty() && !b1.is_empty() {
        let tlen = a0.len() + b1.len();
        let tmp = init_zero(&mut tmp_u[..tlen]);
        let of = mul_static::<N>(a0, b1, tmp);
        debug_assert_eq!(of, 0);
        let c = add_buf(&mut full[k..], tmp);
        debug_assert!(!c);
    }
    if !a1.is_empty() && !b0.is_empty() {
        let tlen = a1.len() + b0.len();
        let tmp = init_zero(&mut tmp_u[..tlen]);
        let of = mul_static::<N>(a1, b0, tmp);
        debug_assert_eq!(of, 0);
        let c = add_buf(&mut full[h..], tmp);
        debug_assert!(!c);
    }
    fold_mod_bnm1(full, out);
}

/// Static (`#![no_std]`) counterpart of [`mul_mod_bnm1_dyn`]: computes canonical
/// `a * b mod (B^m - 1)` in `[0, B^m - 1)` for `m = out.len() <= N` and trimmed `a, b` of at most
/// `m` limbs. Uses cyclic FFT on stack scratch when `m` is cyclic-FFT smooth and `min(|a|, |b|)`
/// reaches `mul_floors.bnm1_floor`; otherwise falls back to `mul_static` + `fold_mod_bnm1`.
pub fn mul_mod_bnm1_static<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) {
    let a = &a[..buf_len(a)];
    let b = &b[..buf_len(b)];
    let m = out.len();
    assert!(
        m > 0 && m <= N && a.len() <= m && b.len() <= m,
        "cyclic product exceeds static capacity"
    );
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return;
    }
    if a.len() + b.len() <= m {
        mul_static::<N>(a, b, out);
        canon_mod_bnm1(out);
        return;
    }
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    if short.len() >= k::mul_floors::bnm1_floor()
        && m <= FFT_BNM1_16BIT_CUTOFF
        && fft_mul_mod_bnm1_static_try::<N>(long, short, out, &fft_tuning_static())
    {
        return;
    }
    if long.len() + short.len() <= N {
        mul_mod_bnm1_static_fold_fit::<N>(long, short, out);
    } else {
        mul_mod_bnm1_static_fold_wide::<N>(long, short, out);
    }
}

//END NTT SQUARE

/// `sqr_dyn`'s choice at explicit knobs (invariant 6): `mul.sqr_small` decides small squares
/// directly (School, Karatsuba, Toom-3) and hands larger sizes (`model`) to `mul_pick.net`.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_sqr_dispatch_at(n: usize, kn: &MulPickKnobs) -> MulDynDispatch {
    sqr_small_pick(n, kn.sqr_small, || {
        dyn_mul_pick_at(n, n, true, kn, pool_width)
    })
}

/// `sqr_dyn`'s choice at the live knobs.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_sqr_dispatch(n: usize) -> MulDynDispatch {
    sqr_small_pick(n, k::mul::sqr_small(), || dyn_mul_pick_live(n, n, true))
}

#[cfg(feature = "std")]
#[inline(never)]
fn sqr_dyn_large(buf: &[u64], out_core: &mut [u64], sqr_small: &'static [u32]) -> u64 {
    let n = buf.len();
    let fft_kn = FftKnobs::read();
    let ntt_kn = NttKnobs::read();
    let fft_calm = fft_kn.calm_points();
    let ntt_calm = ntt_kn.calm();
    let kn = MulPickKnobs {
        kara: k::mul::kara(),
        sqr_small,
        toom3_leaf: k::mul::toom3_leaf(),
        toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
        fft_calm,
        ntt_calm,
        ntt_threads: ntt_kn.threads,
        gpu_from: ntt_kn.gpu_product_from(),
        net: k::mul_pick::net(),
    };
    let ft = fft_tuning_from(&fft_kn, fft_calm, mul_fft_points(n, n));
    let mut fft_plan = None;
    match dyn_mul_pick_with_plan(n, n, true, &kn, pool_width, Some((&ft, &mut fft_plan))) {
        MulDynDispatch::Prim | MulDynDispatch::Prim2 | MulDynDispatch::School => {
            sqr_buf(buf, out_core)
        }
        MulDynDispatch::Karatsuba => karatsuba_sqr_entry_dyn(buf, out_core),
        MulDynDispatch::Toom3 => {
            let cuts = SqrCuts {
                sqr_small,
                kara_sqr: k::mul::karatsuba_sqr(),
                toom3_sqr_leaf: kn.toom3_sqr_leaf,
            };
            toom_3_sqr_dyn_with::<true>(buf, out_core, cuts)
        }
        MulDynDispatch::FFT => fft_dyn_with_plan(
            buf,
            None,
            out_core,
            &ft,
            fft_plan,
            Some((&ntt_kn, ntt_calm)),
        ),
        MulDynDispatch::NTT => {
            let nt = ntt_tuning_from(&ntt_kn, ntt_calm, mul_ntt_coefs(n, n));
            ntt_dyn(buf, None, out_core, &nt)
        }
    }
}

#[cfg(feature = "std")]
pub fn sqr_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    let out_len = 2 * n - 1;
    assert!(
        out_len <= out.len(),
        "out is not large enough for multiplication"
    );
    let out_core = &mut out[..out_len];
    let sqr_small = k::mul::sqr_small();
    let overflow = match crate::tuning::table::pick1(sqr_small, n as u64) {
        0 => sqr_buf(buf, out_core),
        1 if n >= 6 => karatsuba_sqr_entry_dyn(buf, out_core),
        2 if n >= TOOM_3_MIN_LEAF => toom_3_sqr_entry_dyn(buf, out_core),
        3 => sqr_dyn_large(buf, out_core, sqr_small),
        _ => sqr_buf(buf, out_core),
    };
    absorb_top(out, out_len, overflow)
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
    sqr_small_pick(n, kn.sqr_small, || static_mul_pick_at(n, n, true, kn))
}

/// `sqr_static`'s choice at the live knobs (pure `core`).
#[doc(hidden)]
pub fn static_sqr_dispatch(n: usize) -> StaticDispatch {
    sqr_small_pick(n, k::mul::sqr_small(), || static_mul_pick_live(n, n, true))
}

#[inline(never)]
fn sqr_static_large<const N: usize>(
    buf: &[u64],
    out_core: &mut [u64],
    sqr_small: &'static [u32],
) -> u64 {
    let n = buf.len();
    let kn = MulStaticPickKnobs {
        kara: k::mul::kara(),
        sqr_small,
        toom3_leaf: k::mul::toom3_leaf(),
        toom3_sqr_leaf: k::mul::toom3_sqr_leaf(),
        net: k::mul_static_pick::net(),
    };
    match static_mul_pick_at(n, n, true, &kn) {
        StaticDispatch::Prim | StaticDispatch::Prim2 | StaticDispatch::School => {
            sqr_buf(buf, out_core)
        }
        StaticDispatch::Karatsuba => karatsuba_sqr_entry_static::<N>(buf, out_core),
        StaticDispatch::Toom3 => {
            let cuts = SqrCuts {
                sqr_small,
                kara_sqr: k::mul::karatsuba_sqr(),
                toom3_sqr_leaf: kn.toom3_sqr_leaf,
            };
            toom_3_sqr_static_with::<N, true>(buf, out_core, cuts)
        }
        StaticDispatch::FFT => fft_sqr_entry_static::<N>(buf, out_core),
        StaticDispatch::NTT => ntt_sqr_entry_static::<N>(buf, out_core),
    }
}

pub fn sqr_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let n = buf.len();
    let out_len = 2 * n - 1;
    debug_assert!(
        out_len <= N,
        "multiplication exceeds static capacity N: {N}"
    );
    assert!(
        out_len <= out.len(),
        "out is not large enough for multiplication"
    );
    let out_core = &mut out[..out_len];
    let sqr_small = k::mul::sqr_small();
    let overflow = match crate::tuning::table::pick1(sqr_small, n as u64) {
        0 => sqr_buf(buf, out_core),
        1 if n >= 6 => karatsuba_sqr_entry_static::<N>(buf, out_core),
        2 if n >= TOOM_3_MIN_LEAF => toom_3_sqr_entry_static::<N>(buf, out_core),
        3 => sqr_static_large::<N>(buf, out_core, sqr_small),
        _ => sqr_buf(buf, out_core),
    };
    absorb_top(out, out_len, overflow)
}

pub fn sqr_arr<const N: usize>(buf: &[u64]) -> ([u64; N], u64) {
    let mut out = [0; N];
    let of = sqr_static::<N>(buf, &mut out);
    (out, of)
}

// LOW MULTIPLICATION — Wave 3B `OPT-DIV-01` provider.
// Computes the low `out.len()` limbs of `a * b` (`a * b mod B^(out.len())`), discarding everything
// at or above `B^(out.len())`.

#[inline(always)]
fn lo_mul_buf_rows<K: Rows>(a: &[u64], b: &[u64], out: &mut [u64]) {
    let w = out.len();
    if w == 0 {
        return;
    }
    let a = &a[..buf_len(&a[..a.len().min(w)])];
    let b = &b[..buf_len(&b[..b.len().min(w)])];
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return;
    }
    if a.len() + b.len() <= w {
        mul_buf(a, b, out);
        return;
    }
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let r0 = long.len();
    let top0 = unsafe { K::set(short[0], &long[..r0], &mut out[..r0]) };
    if r0 < w {
        out[r0] = top0;
        out[r0 + 1..].fill(0);
    }
    for (i, &bi) in short.iter().enumerate().skip(1) {
        let r = (w - i).min(long.len());
        let top = unsafe { K::add(bi, &long[..r], &mut out[i..i + r]) };
        if i + r < w {
            out[i + r] = top;
        }
    }
}

rows_dispatch!(
    /// Schoolbook low product: writes `(a * b) mod B^(out.len())` into `out` (pure `core`, zero scratch).
    pub fn lo_mul_buf(a: &[u64], b: &[u64], out: &mut [u64]) = lo_mul_buf_rows
);

/// Computes the low `out.len()` limbs of `a * b` (`(a * b) mod B^(out.len())`).
///
/// Uses [`lo_mul_buf`] (zero scratch, ~50% fewer MACs) at schoolbook widths, a Mulders split
/// (`k ≈ 0.70 w`) for Karatsuba/Toom-3 balanced shapes, and [`mul_dyn`] when the full product fits
/// `out` or reaches SIMD-strip / transform sizes.
#[cfg(feature = "std")]
pub fn lo_mul_dyn(a: &[u64], b: &[u64], out: &mut [u64]) {
    let w = out.len();
    if w == 0 {
        return;
    }
    let a = &a[..buf_len(&a[..a.len().min(w)])];
    let b = &b[..buf_len(&b[..b.len().min(w)])];
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return;
    }
    if a.len() + b.len() <= w {
        mul_dyn(a, b, out);
        return;
    }
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let (l, s) = (long.len(), short.len());
    if s <= 2 {
        lo_mul_buf(long, short, out);
        return;
    }
    let kara = k::mul::kara();
    if school_at(kara, l, s) {
        // Below SIMD strip activation (or wider than strip panel cap), triangular rows win cleanly.
        #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
        let prefer_strips = {
            let min = k::base::simd_mul_min();
            min < BASE_NEVER && s >= min && s <= strips::STRIP28_MAX_S && l <= strips::STRIP28_MAX_S
        };
        #[cfg(not(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64"))))]
        let prefer_strips = false;
        if !prefer_strips {
            lo_mul_buf(long, short, out);
            return;
        }
    } else {
        // Mulders short-product split (`k = 7w/10`, `r = w - k`): profitable in Karatsuba/Toom-3
        // when both operands exceed `k` and the full product is not in the FFT/NTT regime.
        let k = (w * 7) / 10;
        let r = w - k;
        if r >= 4
            && 2 * k >= w
            && l > k
            && s > k
            && matches!(
                dyn_dispatch(l, s),
                MulDynDispatch::Karatsuba | MulDynDispatch::Toom3
            )
        {
            let a0 = &long[..k];
            let a1 = &long[k..];
            let b0 = &short[..k];
            let b1 = &short[k..];
            {
                let full_len = 2 * k;
                let mut guard = DynScratch::acquire_for(full_len);
                let full = guard.get_init(full_len);
                mul_dyn(a0, b0, full);
                out.copy_from_slice(&full[..w]);
            }
            let mut guard = DynScratch::acquire_for(r);
            let tmp = guard.get_init(r);
            lo_mul_dyn(&a0[..r], b1, tmp);
            add_buf(&mut out[k..], tmp);
            lo_mul_dyn(a1, &b0[..r], tmp);
            add_buf(&mut out[k..], tmp);
            return;
        }
    }
    let full_len = l + s - 1;
    let mut guard = DynScratch::acquire_for(full_len);
    let full = guard.get_init(full_len);
    mul_dyn(long, short, full);
    out.copy_from_slice(&full[..w]);
}

#[inline(never)]
fn lo_mul_static_full<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) {
    let full_len = long.len() + short.len() - 1;
    let mut guard = StaticScratch::<N, 1>::new();
    let full = init_zero(guard.get_uninit(full_len));
    mul_static::<N>(long, short, full);
    out.copy_from_slice(&full[..out.len()]);
}

#[inline(never)]
fn lo_mul_static_split<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) {
    let w = out.len();
    let k = w.div_ceil(2);
    let r = w - k;
    let a0 = &long[..long.len().min(k)];
    let a1 = &long[a0.len()..];
    let b0 = &short[..short.len().min(k)];
    let b1 = &short[b0.len()..];
    // `a0.len() + b0.len() - 1 <= 2k - 1 <= w <= N`: fits directly in `out` with zero scratch.
    mul_static::<N>(a0, b0, out);
    if r == 0 || (a1.is_empty() && b1.is_empty()) {
        return;
    }
    let kara = k::mul::kara();
    let mut guard = StaticScratch::<N, 1>::new();
    let tmp = init_zero(guard.get_uninit((2 * r).min(N)));
    let mut add_cross = |x: &[u64], y: &[u64]| {
        if x.is_empty() || y.is_empty() {
            return;
        }
        let (xl, xs) = if x.len() >= y.len() { (x, y) } else { (y, x) };
        if xs.len() <= 2 || school_at(kara, xl.len(), xs.len()) {
            lo_mul_buf(xl, xs, &mut tmp[..r]);
        } else {
            let need = (xl.len() + xs.len() - 1).max(r);
            mul_static::<N>(xl, xs, &mut tmp[..need]);
        }
        add_buf(&mut out[k..], &tmp[..r]);
    };
    add_cross(&a0[..a0.len().min(r)], b1);
    add_cross(a1, &b0[..b0.len().min(r)]);
}

/// Static (`#![no_std]`) counterpart of [`lo_mul_dyn`]: writes `(a * b) mod B^(out.len())` into
/// `out` without heap allocation. Uses zero-scratch [`lo_mul_buf`] below Karatsuba and a single
/// non-recursive `StaticScratch::<N, 1>` frame when `a.len() + b.len() > N` (`out.len() <= N`).
pub fn lo_mul_static<const N: usize>(a: &[u64], b: &[u64], out: &mut [u64]) {
    let w = out.len();
    if w == 0 {
        return;
    }
    let a = &a[..buf_len(&a[..a.len().min(w)])];
    let b = &b[..buf_len(&b[..b.len().min(w)])];
    if a.is_empty() || b.is_empty() {
        out.fill(0);
        return;
    }
    let (long, short) = if a.len() >= b.len() { (a, b) } else { (b, a) };
    let (l, s) = (long.len(), short.len());
    if w > N {
        lo_mul_buf(long, short, out);
        return;
    }
    if l + s <= w {
        mul_static::<N>(long, short, out);
        return;
    }
    if s <= 2 || school_at(k::mul::kara(), l, s) {
        lo_mul_buf(long, short, out);
        return;
    }
    if l + s - 1 <= N {
        lo_mul_static_full::<N>(long, short, out);
    } else {
        lo_mul_static_split::<N>(long, short, out);
    }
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
    full: &mut [MaybeUninit<u64>],
    (a_g, a_t): (&[u64], &[u64]),
    (b_g, b_t): (&[u64], &[u64]),
    out: &mut [u64],
    core: impl FnOnce(&mut [u64]),
) -> u64 {
    assert!(
        full.len() >= out.len() + 1,
        "guarded window buffer too short for output"
    );
    let low = a_g.len() + b_g.len();
    let full = init_zero(full);
    core(&mut full[low..]);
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

// Specialized squaring guarded window: `(x_t B^g + x_g)^2 = x_t^2 B^(2g) + 2 x_g x_t B^g + x_g^2`.
// Computes `2 x_g x_t` in `g` `add_mul` passes (plus an optional MSB carry `add_buf`) and `x_g^2`
// directly via `sqr_fixed_2` for `g == 2`, halving the guard work vs `hi_guarded_window`.
fn hi_sqr_guarded_window(
    full: &mut [MaybeUninit<u64>],
    (x_g, x_t): (&[u64], &[u64]),
    out: &mut [u64],
    core: impl FnOnce(&mut [u64]),
) -> u64 {
    assert!(
        full.len() >= out.len() + 1,
        "guarded window buffer too short for output"
    );
    let g = x_g.len();
    let full = init_zero(full);
    core(&mut full[2 * g..]);
    let mut carry_bit = 0u64;
    for (i, &limb) in x_g.iter().enumerate() {
        let doubled = (limb << 1) | carry_bit;
        carry_bit = limb >> 63;
        let c = add_mul(&mut full[g + i..], x_t, doubled);
        debug_assert_eq!(c, 0);
    }
    if carry_bit != 0 {
        let c = add_buf(&mut full[2 * g..], x_t);
        debug_assert!(!c);
    }
    match g {
        0 => {}
        1 => {
            let sq = x_g[0] as u128 * x_g[0] as u128;
            full[0] = sq as u64;
            let c = add_prim(&mut full[1..], (sq >> 64) as u64);
            debug_assert!(!c);
        }
        2 => {
            let mut sq = [0u64; 4];
            sq[3] = sqr_fixed_2(x_g, &mut sq[..3]);
            full[0] = sq[0];
            full[1] = sq[1];
            let c = add_buf(&mut full[2..], &sq[2..]);
            debug_assert!(!c);
        }
        _ => {
            for (i, &limb) in x_g.iter().enumerate() {
                let c = add_mul(&mut full[i..], x_g, limb);
                debug_assert_eq!(c, 0);
            }
        }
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

// The two guard columns below a high-product window (d - 2 if d >= 2, then d - 1).
#[inline(always)]
fn hi_guard_cols(
    d: usize,
    mut elem: impl FnMut(usize, &mut u64, &mut u64, &mut u64) -> u64,
) -> (u64, u64, u64) {
    let (mut acc0, mut acc1, mut acc2) = (0, 0, 0);
    if d >= 2 {
        elem(d - 2, &mut acc0, &mut acc1, &mut acc2);
    }
    elem(d - 1, &mut acc0, &mut acc1, &mut acc2);
    (acc0, acc1, acc2)
}

// Column-wise schoolbook entry: cold `#[inline(never)]` ADX path above cutoff, inline non-ADX below.
macro_rules! cols_dispatch {
    (
        $vis:vis fn $name:ident ($($arg:ident : $ty:ty),+) -> $ret:ty = $inner:ident,
        long = $long_fn:ident,
        if $cond:expr $(; pre = $pre:expr)?
    ) => {
        #[cold]
        #[inline(never)]
        fn $long_fn($($arg: $ty),+) -> $ret {
            $inner::<true>($($arg),+)
        }

        $vis fn $name($($arg: $ty),+) -> $ret {
            $($pre;)?
            if $cond {
                return $long_fn($($arg),+);
            }
            $inner::<false>($($arg),+)
        }
    };
}

// Single-product static guarded high-window path: checks release bounds unconditionally (even
// when falling through to the split path) and runs `hi_guarded_window` when `full_len <= N`.
#[inline(always)]
fn hi_guarded_static_single<const N: usize>(
    (a_g, a_t): (&[u64], &[u64]),
    (b_g, b_t): (&[u64], &[u64]),
    out: &mut [u64],
    core: impl FnOnce(&mut [u64]),
) -> Option<u64> {
    let full_len = a_g.len() + a_t.len() + b_g.len() + b_t.len();
    assert!(
        full_len >= out.len() + 1,
        "guarded window buffer too short for output"
    );
    if full_len > N {
        return None;
    }
    let mut full = StaticScratch::<N>::new();
    Some(hi_guarded_window(
        full.get_uninit(full_len),
        (a_g, a_t),
        (b_g, b_t),
        out,
        core,
    ))
}

#[inline(always)]
fn hi_sqr_guarded_static_single<const N: usize>(
    (x_g, x_t): (&[u64], &[u64]),
    out: &mut [u64],
    core: impl FnOnce(&mut [u64]),
) -> Option<u64> {
    let full_len = 2 * (x_g.len() + x_t.len());
    assert!(
        full_len >= out.len() + 1,
        "guarded window buffer too short for output"
    );
    if full_len > N {
        return None;
    }
    let mut full = StaticScratch::<N>::new();
    Some(hi_sqr_guarded_window(
        full.get_uninit(full_len),
        (x_g, x_t),
        out,
        core,
    ))
}

#[inline(always)]
fn hi_mul_buf_rows<K: Rows>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let d = (a.len() + b.len() - 1).saturating_sub(out.len());
    if d == 0 {
        return mul_buf(a, b, out);
    }
    let (a, b) = if a.len() > b.len() { (a, b) } else { (b, a) };

    // The two columns below the window give the carry into it.
    let (acc0, acc1, _) = hi_guard_cols(d, |n, a0, a1, a2| mul_elem(a, b, n, a0, a1, a2));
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

#[inline(always)]
fn hi_mul_buf_cols_inner<const ADX: bool>(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let d = (a.len() + b.len() - 1).saturating_sub(out.len());
    if d == 0 {
        return mul_buf(a, b, out);
    }
    let (mut acc0, mut acc1, mut acc2) =
        hi_guard_cols(d, |n, a0, a1, a2| mul_elem_with::<ADX>(a, b, n, a0, a1, a2));
    for (n, o) in (d..).zip(out.iter_mut()) {
        *o = mul_elem_with::<ADX>(a, b, n, &mut acc0, &mut acc1, &mut acc2);
    }
    acc0
}

// The window by columns: the two guard columns, then one column per limb.
cols_dispatch!(
    pub fn hi_mul_buf_cols(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 = hi_mul_buf_cols_inner,
    long = hi_mul_buf_cols_long,
    if out.len() >= 22
);

pub fn hi_mul_buf(a: &[u64], b: &[u64], out: &mut [u64]) -> u64 {
    if a.is_empty() || b.is_empty() {
        return 0;
    }
    let d = (a.len() + b.len() - 1).saturating_sub(out.len());
    if d == 0 {
        return mul_buf(a, b, out);
    }
    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let (min, w) = (k::base::simd_hi_min(), out.len());
        if min < BASE_NEVER && w >= min.max(4) {
            let a_eff = &a[a.len().saturating_sub(w + HI_MUL_GUARD_LIMBS)..];
            let b_eff = &b[b.len().saturating_sub(w + HI_MUL_GUARD_LIMBS)..];
            let (long, short) = if a_eff.len() >= b_eff.len() {
                (a_eff, b_eff)
            } else {
                (b_eff, a_eff)
            };
            let s = short.len();
            try_simd_strip!(
                harmonic_gate(w, s, min),
                |cap| s <= cap && w <= cap,
                hi_neon_strips,
                hi_fma48_strips,
                hi_avx2_strips,
                (long, short, out)
            );
        }
    }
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
    match hi_alg(
        a.len() + b.len() - 1,
        out.len(),
        k::mul_floors::dyn_partial_mul(),
    ) {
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
    let mut scratch = DynScratch::acquire_for(full_len);
    hi_guarded_window(
        scratch.get_uninit(full_len),
        (a_g, a_t),
        (b_g, b_t),
        out,
        |p| {
            mul_dyn(a_t, b_t, p);
        },
    )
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
        k::mul_floors::static_partial_mul(),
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
    if let Some(of) = hi_guarded_static_single::<N>((a_g, a_t), (b_g, b_t), out, |p| {
        mul_static::<N>(a_t, b_t, p);
    }) {
        return of;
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
    let [low_u, tmp_u] = scratch.rows_uninit();
    let low = init_zero(&mut low_u[..low_len]);

    if !l0.is_empty() && !s0.is_empty() {
        let low_of = mul_static::<N>(l0, s0, low);
        debug_assert_eq!(low_of, 0);
    }

    for (lo_p, hi_p, low_off) in [(l0, s1, s0.len()), (s0, l1, l0.len())] {
        if !lo_p.is_empty() {
            let tlen = lo_p.len() + hi_p.len() - 1;
            let t = init_zero(&mut tmp_u[..tlen]);
            let t_of = mul_static::<N>(lo_p, hi_p, t);
            low_carry += add_buf(&mut low[low_off..], &t[..lo_p.len()]) as u64;
            of += add_buf(out, &t[lo_p.len()..]) as u64;
            of += add_prim(&mut out[tlen - lo_p.len()..], t_of) as u64;
        }
    }

    of + add_prim(out, low_carry) as u64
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
        return sqr_buf(buf, out);
    }

    // The two columns below the window give the carry into it.
    let (acc0, acc1, _) = hi_guard_cols(d, |n, a0, a1, a2| sqr_elem(buf, n, a0, a1, a2));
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
#[inline(always)]
fn hi_sqr_buf_cols_inner<const ADX: bool>(buf: &[u64], out: &mut [u64]) -> u64 {
    if buf.is_empty() {
        return 0;
    }
    let d = (2 * buf.len() - 1).saturating_sub(out.len());
    if d == 0 {
        return sqr_buf(buf, out);
    }
    let (mut acc0, mut acc1, mut acc2) =
        hi_guard_cols(d, |n, a0, a1, a2| sqr_elem_with::<ADX>(buf, n, a0, a1, a2));
    for (n, o) in (d..).zip(out.iter_mut()) {
        *o = sqr_elem_with::<ADX>(buf, n, &mut acc0, &mut acc1, &mut acc2);
    }
    acc0
}

cols_dispatch!(
    pub fn hi_sqr_buf_cols(buf: &[u64], out: &mut [u64]) -> u64 = hi_sqr_buf_cols_inner,
    long = hi_sqr_buf_cols_long,
    if out.len() >= 44
);

pub fn hi_sqr_buf(buf: &[u64], out: &mut [u64]) -> u64 {
    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let (min, w) = (k::base::simd_hi_min(), out.len());
        if min < BASE_NEVER && !buf.is_empty() {
            let sqr_min = (min + ((min as u64 * 7) / 8) as usize).max(4);
            if w >= sqr_min {
                let d = (2 * buf.len() - 1).saturating_sub(w);
                if d > 0 {
                    let x_eff = &buf[buf.len().saturating_sub(w + HI_MUL_GUARD_LIMBS)..];
                    let n = x_eff.len();
                    try_simd_strip!(
                        harmonic_gate(w, n, sqr_min),
                        |cap| n <= cap && w <= cap,
                        hi_sqr_neon_strips,
                        hi_sqr_fma48_strips,
                        hi_sqr_avx2_strips,
                        (x_eff, out)
                    );
                }
            }
        }
    }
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
    match hi_alg(
        2 * buf.len() - 1,
        out.len(),
        k::mul_floors::dyn_partial_sqr(),
    ) {
        HiAlg::Full => sqr_dyn(buf, out),
        HiAlg::School => hi_sqr_buf(buf, out),
        HiAlg::Guarded => hi_sqr_guarded_dyn(buf, out),
    }
}

// hi_sqr_dyn's counterpart of hi_mul_guarded_dyn.
#[cfg(feature = "std")]
pub fn hi_sqr_guarded_dyn(buf: &[u64], out: &mut [u64]) -> u64 {
    let (x_g, x_t) = hi_guard_split(buf, out.len(), HI_MUL_GUARD_LIMBS);
    let full_len = 2 * (x_g.len() + x_t.len());
    let mut scratch = DynScratch::acquire_for(full_len);
    let full = scratch.get_uninit(full_len);
    hi_sqr_guarded_window(full, (x_g, x_t), out, |p| {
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
    match hi_alg(
        2 * buf.len() - 1,
        out.len(),
        k::mul_floors::static_partial_sqr(),
    ) {
        HiAlg::Full => sqr_static::<N>(buf, out),
        HiAlg::School => hi_sqr_buf(buf, out),
        HiAlg::Guarded => hi_sqr_guarded_static::<N>(buf, out),
    }
}

// hi_sqr_static's counterpart of hi_mul_guarded_dyn.
pub fn hi_sqr_guarded_static<const N: usize>(buf: &[u64], out: &mut [u64]) -> u64 {
    let out_len = out.len();
    let (x_g, x_t) = hi_guard_split(buf, out_len, hi_mul_static_guard::<N>(out_len));
    if let Some(of) = hi_sqr_guarded_static_single::<N>((x_g, x_t), out, |p| {
        sqr_static::<N>(x_t, p);
    }) {
        return of;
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
    if x0.is_empty() {
        return of;
    }

    // x0's square to d limbs (d is its length or one more), and the cross product.
    let mut scratch = StaticScratch::<N, 2>::new();
    let [low_u, cross_u] = scratch.rows_uninit();
    let low = init_zero(&mut low_u[..d]);
    let x0_sqr_len = 2 * x0.len() - 1;
    let x0_sqr_of = sqr_static::<N>(x0, &mut low[..x0_sqr_len]);
    let x0_high = if x0_sqr_len < d {
        low[x0_sqr_len] = x0_sqr_of;
        0
    } else {
        x0_sqr_of
    };

    let cross_len = x0.len() + x1.len() - 1;
    let cross = init_zero(&mut cross_u[..cross_len]);
    let mut cross_of = mul_static::<N>(x0, x1, cross);
    let shl_of = shl_buf(cross, 1);
    let cross_of_hi = cross_of >> 63;
    cross_of = (cross_of << 1) | shl_of;

    let cross_start = d - x0.len();
    let mut low_carry = 0u64;
    if cross_start > 0 {
        low_carry += add_buf(&mut low[x0.len()..d], &cross[..cross_start]) as u64;
    }

    of += add_prim(out, x0_high) as u64;
    of += add_prim(out, low_carry) as u64;
    let cross_high_len = cross_len - cross_start;
    of += add_buf(out, &cross[cross_start..cross_len]) as u64;
    of += add_prim(&mut out[cross_high_len..], cross_of) as u64;
    of + add_prim(&mut out[cross_high_len + 1..], cross_of_hi) as u64
}

//MIDDLE MULTIPLICATION
// Gets n middle limbs from a (2n-1) x n product.
// n: [0..n-1] x 2n-1: [0..2n-2] -> 3n-2: [0..3n-3] -> [n-1..2n-2]

#[inline]
fn assert_mid_mul_operands(long: &[u64], short: &[u64]) {
    assert!(!short.is_empty(), "short must not be empty");
    assert!(
        short.len() <= (usize::MAX / 2) + 1 && long.len() == 2 * short.len() - 1,
        "long must be exactly 2*short-1 limbs for middle product"
    );
}

#[inline]
fn assert_mid_mul_shape(long: &[u64], short: &[u64], out: &[u64]) {
    assert_mid_mul_operands(long, short);
    assert_eq!(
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
    assert_mid_mul_operands(long, short);
    let n = short.len();
    if n < 2 {
        return (0, 0);
    }
    let (_, acc0, acc1) = mul_column_parts(long, short, n - 2);
    (acc0, acc1)
}

// Bit-identical row formulation of `mid_mul_buf`: row j adds `long[n - 1 - j .. 2n - 1 - j] *
// short[j]` into `out[..n]`, summing all carries out of `out[n - 1]` at weight B^n in `upper`.
#[inline(always)]
fn mid_mul_buf_rows<K: Rows>(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    assert_mid_mul_shape(long, short, out);
    let n = short.len();
    let (lo, hi) = middle_correction(long, short);
    let mut upper = unsafe { K::set_c(short[0], &long[n - 1..2 * n - 1], out, lo) } as u128;
    if hi != 0 && add_prim(&mut out[1..], hi) {
        upper += 1;
    }
    for j in 1..n {
        let start = n - 1 - j;
        upper += unsafe { K::add(short[j], &long[start..start + n], out) } as u128;
    }
    (upper as u64, (upper >> 64) as u64)
}

rows_dispatch!(
    pub(crate) fn mid_mul_buf_by_rows(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64)
    = mid_mul_buf_rows
);

// Bit-identical four-row formulation of `mid_mul_buf`: runs row 0 and `(n - 1) % 4` single rows,
// then 4-row groups via `Rows::add4` over `long[base..base + n - 3]` with 6-MAC lower/upper
// triangles folded into `add4`'s 4-limb initial carry and `out[n - 3..n]` / `upper`.
#[inline(always)]
fn mid_mul_buf_four_rows<K: Rows>(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    assert_mid_mul_shape(long, short, out);
    let n = short.len();
    debug_assert!(n >= 4);
    let (lo, hi) = middle_correction(long, short);
    let mut upper = unsafe { K::set_c(short[0], &long[n - 1..2 * n - 1], out, lo) } as u128;
    if hi != 0 && add_prim(&mut out[1..], hi) {
        upper += 1;
    }
    let rem = 1 + (n - 1) % 4;
    for j in 1..rem {
        let start = n - 1 - j;
        upper += unsafe { K::add(short[j], &long[start..start + n], out) } as u128;
    }
    let m = n - 3;
    let mut j = rem;
    while j < n {
        let base = n - 1 - j;
        let s0 = short[j] as u128;
        let s1 = short[j + 1] as u128;
        let s2 = short[j + 2] as u128;
        let s3 = short[j + 3] as u128;
        let l1 = long[base - 1] as u128;
        let l2 = long[base - 2] as u128;
        let l3 = long[base - 3] as u128;

        // 6-MAC lower triangle (`t < r`), bounded by B^4 - 4B + 3 < B^4, so exact in [u64; 4].
        let (p0a, p0b, p0c) = (l1 * s1, l2 * s2, l3 * s3);
        let (sum0, c0a) = (p0a as u64).overflowing_add(p0b as u64);
        let (w0, c0b) = sum0.overflowing_add(p0c as u64);
        let carry0 = (p0a >> 64) + (p0b >> 64) + (p0c >> 64) + c0a as u128 + c0b as u128;
        let (p1a, p1b) = (l1 * s2, l2 * s3);
        let (sum1, c1a) = (carry0 as u64).overflowing_add(p1a as u64);
        let (w1, c1b) = sum1.overflowing_add(p1b as u64);
        let carry1 = (carry0 >> 64) + (p1a >> 64) + (p1b >> 64) + c1a as u128 + c1b as u128;
        let p2 = l1 * s3;
        let (w2, c2) = (carry1 as u64).overflowing_add(p2 as u64);
        let carry2 = (carry1 >> 64) + (p2 >> 64) + c2 as u128;
        debug_assert_eq!(carry2 >> 64, 0);
        let lo_corner = [w0, w1, w2, carry2 as u64];

        let w = unsafe {
            K::add4(
                &long[base..base + m],
                [short[j], short[j + 1], short[j + 2], short[j + 3]],
                &mut out[..m],
                lo_corner,
            )
        };

        // 6-MAC upper triangle (`u >= n - 3`, `t < n`) + `w[0..4]` into `out[n - 3..n]` and `upper`.
        let hi_base = base + m;
        let h0 = long[hi_base] as u128;
        let h1 = long[hi_base + 1] as u128;
        let h2 = long[hi_base + 2] as u128;

        let t0 = out[m] as u128 + w[0] as u128 + h0 * s0;
        out[m] = t0 as u64;
        let u0 = t0 >> 64;

        let (q1a, q1b) = (h0 * s1, h1 * s0);
        let t1 =
            out[m + 1] as u128 + w[1] as u128 + u0 + (q1a as u64) as u128 + (q1b as u64) as u128;
        out[m + 1] = t1 as u64;
        let u1 = (t1 >> 64) + (q1a >> 64) + (q1b >> 64);

        let (q2a, q2b, q2c) = (h0 * s2, h1 * s1, h2 * s0);
        let t2 = out[m + 2] as u128
            + w[2] as u128
            + (u1 as u64) as u128
            + (q2a as u64) as u128
            + (q2b as u64) as u128
            + (q2c as u64) as u128;
        out[m + 2] = t2 as u64;
        let u2 = (u1 >> 64) + (t2 >> 64) + (q2a >> 64) + (q2b >> 64) + (q2c >> 64);
        upper += w[3] as u128 + u2;

        j += 4;
    }
    (upper as u64, (upper >> 64) as u64)
}

rows_dispatch!(
    pub(crate) fn mid_mul_buf_by_four_rows(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64)
    = mid_mul_buf_four_rows
);

#[inline(always)]
fn mid_mul_buf_cols_inner<const ADX: bool>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
) -> (u64, u64) {
    let (mut acc0, mut acc1) = middle_correction(long, short);
    let mut acc2: u64 = 0;
    let n = short.len();
    for (i, elem) in ((n - 1)..=(2 * n - 2)).zip(out) {
        *elem = mul_elem_with::<ADX>(long, short, i, &mut acc0, &mut acc1, &mut acc2);
    }
    (acc0, acc1)
}

cols_dispatch!(
    pub(crate) fn mid_mul_buf_cols(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64)
        = mid_mul_buf_cols_inner,
    long = mid_mul_buf_cols_long,
    if short.len() >= 24;
    pre = assert_mid_mul_shape(long, short, out)
);

pub fn mid_mul_buf(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    assert_mid_mul_shape(long, short, out);
    let n = short.len();
    #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
    try_simd_strip!(
        {
            let min = k::base::simd_mid_min();
            min < BASE_NEVER && n >= min && n >= 2
        },
        |cap| n <= cap,
        mid_neon_strips,
        mid_fma48_strips,
        mid_avx2_strips,
        (long, short, out)
    );
    let row_min = k::base::mid_row_min();
    if n >= row_min {
        if n >= 5 && n <= k::base::four_row_max() {
            return mid_mul_buf_by_four_rows(long, short, out);
        }
        return mid_mul_buf_by_rows(long, short, out);
    }
    mid_mul_buf_cols(long, short, out)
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

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn mid_fft_points(s: usize) -> usize {
    4usize.saturating_mul(s)
}

/// The middle product `long[2n-1] * short[n] -> out[n]` using `bigbits_fft::limb::SpectrumPlan`,
/// rerouting to [`ntt_mid_mul_dyn`] if unproven or past [`FFT_MID_16BIT_CUTOFF`].
#[cfg(feature = "std")]
pub fn fft_mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    assert_mid_mul_shape(long, short, out);
    let t = fft_tuning(mid_fft_points(short.len()));
    fft_mid_mul_dyn_at(long, short, out, &t)
}

/// Alias of [`fft_mid_mul_dyn`].
#[cfg(feature = "std")]
pub fn fft_mid_mul(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    fft_mid_mul_dyn(long, short, out)
}

#[inline(always)]
fn fft_mid_run(
    plan: &fft_limb::SpectrumPlan<'_>,
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
    s0: &mut [u64],
    s1: &mut [u64],
    tmp: &mut [u64],
) -> Option<(u64, u64)> {
    let (s, w) = (short.len(), plan.spectrum_len());
    let mut x = plan.forward(long, &mut s0[..w]);
    let y = plan.forward(short, &mut s1[..w]);
    x.mul_assign(&y);
    plan.invert_carried(x, s - 1, tmp).ok()?;
    out.copy_from_slice(&tmp[..s]);
    Some(fft_mid_tail(long, short, tmp))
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
    assert_mid_mul_shape(long, short, out);
    let s = short.len();
    let terms = fft_limb::SpectrumPlan::term_weight(2 * s - 1, s);
    let Ok(plan) = fft_limb::SpectrumPlan::new(2 * s, terms, t) else {
        note_reroute();
        return ntt_mid_mul_dyn(long, short, out);
    };
    let words = plan.spectrum_len();
    let res = {
        let mut guard = DynScratch::acquire_for(2 * words + s + 2);
        let [s0, s1, tmp] = guard.get_splits_init([words, words, s + 2]);
        fft_mid_run(&plan, long, short, out, s0, s1, tmp)
    };
    match res {
        Some(of) => of,
        None => {
            note_reroute();
            ntt_mid_mul_dyn(long, short, out)
        }
    }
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
    let words =
        fft_limb::SpectrumPlan::SPECTRUM_SLOPE / 2 * len + fft_limb::SpectrumPlan::SPECTRUM_EXTRA;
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
    assert_mid_mul_shape(long, short, out);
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
        let [tables, s0, s1, tmp] = guard.get_splits_uninit([tables, words, words, s + 2]);
        let plan = fft_limb::SpectrumPlan::new_in(len, terms, init_zero(tables), &fft_off_pool(t))
            .expect("static_mid_fft_lens found this plan");
        let w = plan.spectrum_len();
        fft_mid_run(
            &plan,
            long,
            short,
            out,
            init_zero(&mut s0[..w]),
            init_zero(&mut s1[..w]),
            init_zero(tmp),
        )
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
    2usize.saturating_mul(s).saturating_add(1)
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

// Sums band coefficients s - 3..=2s - 2 into out[..s] with lower-column correction; returns the 2 top limbs.
fn ntt_mid_finish(
    long: &[u64],
    short: &[u64],
    [lo, mid, hi]: [&[u64]; 3],
    out: &mut [u64],
) -> (u64, u64) {
    let s = out.len();
    out.copy_from_slice(&lo[2..s + 2]);
    let (c0, c1) = middle_correction(long, short);
    let top = mid[s + 1] as u128
        + hi[s] as u128
        + add_buf(out, &mid[1..s + 1]) as u128
        + add_buf(out, &hi[..s]) as u128
        + add_prim(out, c0) as u128
        + add_prim(&mut out[1..], c1) as u128;
    (top as u64, hi[s + 1].wrapping_add((top >> 64) as u64))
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
    let mut guard = DynScratch::acquire_for(3 * (s + 2));
    let [lo, mid, hi] = guard.get_splits_init([s + 2, s + 2, s + 2]);
    plan.invert_band(product, s - 3, lo, mid, hi).ok()?;
    Some(ntt_mid_finish(long, short, [lo, mid, hi], out))
}

#[cfg(feature = "std")]
pub fn ntt_mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    assert_mid_mul_shape(long, short, out);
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
    assert_mid_mul_shape(long, short, out);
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
    let mut guard = DynScratch::acquire_for(2 * words + 3 * (s + 2));
    let [spectra, lo, mid, hi] = guard.get_splits_init([2 * words, s + 2, s + 2, s + 2]);
    plan.scope(3, |scoped| {
        ntt_mid_band(
            scoped,
            long,
            short,
            spectra,
            [&mut *lo, &mut *mid, &mut *hi],
        );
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
    assert_mid_mul_shape(long, short, out);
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
    let [tables, spectra, lo, mid, hi] =
        guard.get_splits_uninit([tables, 2 * words, s + 2, s + 2, s + 2]);
    let (tables, spectra, lo, mid, hi) = (
        init_zero(tables),
        init_zero(spectra),
        init_zero(lo),
        init_zero(mid),
        init_zero(hi),
    );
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
const MID_NET_IN: usize = dims::mid_pick::NET_IN;
#[cfg(feature = "std")]
const MID_NET_HIDDEN: usize = dims::mid_pick::NET_HIDDEN;
#[cfg(feature = "std")]
const MID_NET_OUT: usize = dims::mid_pick::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(MID_NET_INPUTS.len() == MID_NET_IN);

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
    let ntt_coefs = mid_ntt_len(s);
    mid_fft_points(s) >= kn.fft_calm
        || ntt_coefs > kn.ntt_calm
        || kn.gpu_spec_from.is_some_and(|from| ntt_coefs >= from)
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
    let (gpu_can, log_t) = net_pool_gpu(
        mid_net_pool(s, kn),
        true,
        kn.gpu_spec_from,
        mid_ntt_len(s),
        kn.ntt_threads,
        threads,
    );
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
    MID_WAYS[crate::utils::net::pick::<MID_NET_IN, MID_NET_HIDDEN, MID_NET_OUT, 3>(kn.net, &x, can)]
}

#[cfg(feature = "std")]
#[inline(never)]
fn dyn_mid_pick_live(s: usize) -> MidPick {
    let kn = MidPickKnobs::read();
    let x = mid_net_inputs(s, &kn, pool_width);
    let can = mid_ways(s);
    MID_WAYS[crate::utils::net::pick::<MID_NET_IN, MID_NET_HIDDEN, MID_NET_OUT, 3>(kn.net, &x, can)]
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn dyn_mid_dispatch(s: usize) -> MidPick {
    if s < k::mul::mid_floor() {
        return MidPick::School;
    }
    dyn_mid_pick_live(s)
}

#[cfg(feature = "std")]
#[inline(never)]
fn mid_mul_dyn_large(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    let s = short.len();
    let fft_kn = FftKnobs::read();
    let ntt_kn = NttKnobs::read();
    let fft_calm = fft_kn.calm_points();
    let ntt_calm = ntt_kn.calm();
    let kn = MidPickKnobs {
        floor: 0,
        fft_calm,
        ntt_calm,
        ntt_threads: ntt_kn.threads,
        gpu_spec_from: ntt_kn.gpu_spec_from(),
        net: k::mid_pick::net(),
    };
    let x = mid_net_inputs(s, &kn, pool_width);
    let can = mid_ways(s);
    match MID_WAYS
        [crate::utils::net::pick::<MID_NET_IN, MID_NET_HIDDEN, MID_NET_OUT, 3>(kn.net, &x, can)]
    {
        MidPick::School => mid_mul_buf(long, short, out),
        MidPick::Fft => {
            let ft = fft_tuning_from(&fft_kn, fft_calm, mid_fft_points(s));
            fft_mid_mul_dyn_at(long, short, out, &ft)
        }
        MidPick::Ntt => {
            let nt = ntt_tuning_from(&ntt_kn, ntt_calm, mid_ntt_len(s));
            ntt_mid_mul_dyn_impl(long, short, out, &nt, false)
        }
    }
}

#[cfg(feature = "std")]
pub fn mid_mul_dyn(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    assert_mid_mul_shape(long, short, out);
    if short.len() < k::mul::mid_floor() {
        return mid_mul_buf(long, short, out);
    }
    mid_mul_dyn_large(long, short, out)
}

/// Static (`no_std`) middle-product pick network's inputs (`mid_static_pick.net`), in groups.
pub const MID_STATIC_NET_INPUTS: [&str; 4] = [
    "log2_s",
    "octave_s", // size
    "fft_guaranteed",
    "ratio_n", // shape
];
pub const MID_STATIC_NET_GROUPS: [(&str, usize); 2] = [("size", 2), ("shape", 2)];
pub(crate) const MID_STATIC_NET_IN: usize = dims::mid_static_pick::NET_IN;
pub(crate) const MID_STATIC_NET_HIDDEN: usize = dims::mid_static_pick::NET_HIDDEN;
pub(crate) const MID_STATIC_NET_OUT: usize = dims::mid_static_pick::NET_OUT;
const _: () = assert!(MID_STATIC_NET_INPUTS.len() == MID_STATIC_NET_IN);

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
    let fft = static_mid_fft_lens::<N>(s).is_some();
    let ntt = static_mid_ntt_lens::<N>(s).is_some();
    [s < STATIC_TRANSFORMS_FROM || !(fft || ntt), fft, ntt]
}

#[doc(hidden)]
#[inline]
pub fn mid_static_net_inputs<const N: usize>(s: usize) -> [f32; MID_STATIC_NET_IN] {
    use crate::utils::net::{octave, plog2};
    [
        plog2(s.max(1) as u64),
        octave(s.max(1) as u64),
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

#[inline(never)]
fn static_mid_pick_live<const N: usize>(s: usize) -> MidPick {
    let can = mid_static_ways::<N>(s);
    if !can[1] && !can[2] {
        return MidPick::School;
    }
    let net = k::mid_static_pick::net();
    let x = mid_static_net_inputs::<N>(s);
    MID_WAYS[crate::utils::net::pick::<
        MID_STATIC_NET_IN,
        MID_STATIC_NET_HIDDEN,
        MID_STATIC_NET_OUT,
        3,
    >(net, &x, can)]
}

#[doc(hidden)]
pub fn static_mid_dispatch<const N: usize>(s: usize) -> MidPick {
    if s < k::mul::mid_static_floor() {
        return MidPick::School;
    }
    static_mid_pick_live::<N>(s)
}

#[inline(never)]
fn mid_mul_static_large<const N: usize>(
    long: &[u64],
    short: &[u64],
    out: &mut [u64],
) -> (u64, u64) {
    match static_mid_pick_live::<N>(short.len()) {
        MidPick::School => mid_mul_buf(long, short, out),
        MidPick::Fft => fft_mid_mul_static::<N>(long, short, out),
        MidPick::Ntt => ntt_mid_mul_static::<N>(long, short, out),
    }
}

pub fn mid_mul_static<const N: usize>(long: &[u64], short: &[u64], out: &mut [u64]) -> (u64, u64) {
    assert_mid_mul_shape(long, short, out);
    if short.len() < k::mul::mid_static_floor() {
        return mid_mul_buf(long, short, out);
    }
    mid_mul_static_large::<N>(long, short, out)
}

// PAIRED SHARED-SPECTRUM NEWTON-RAPHSON PROVIDERS — Wave 3B `OPT-DIV-04` (`std`-only).
// Forward-transforms the shared reciprocal operand (`x` in `nr_refine_rcp`, `x_norm` in
// `nr_refine_quo`) once per Newton step and reuses its spectrum for the second product, cutting
// transform count from 6 -> 5 in `nr_refine_rcp` and 9 -> 8 in `nr_refine_quo`.

// Exact unsigned 192-bit NTT polynomial coefficient carry-fold extracting limbs `d_start..n_coef`
// into `out` and returning the top limb `n_coef`.
#[cfg(feature = "std")]
#[inline]
fn ntt_carry_hi_window(
    lo: &[u64],
    mid: &[u64],
    hi: &[u64],
    d_start: usize,
    out: &mut [u64],
) -> u64 {
    let n_coef = lo.len();
    debug_assert_eq!(mid.len(), n_coef);
    debug_assert_eq!(hi.len(), n_coef);
    debug_assert_eq!(d_start + out.len(), n_coef);
    let (mut c0, mut c1) = (0u128, 0u64);
    for i in 0..d_start {
        let t0 = c0 + lo[i] as u128;
        c0 = (t0 >> 64) + c1 as u128 + mid[i] as u128;
        c1 = hi[i];
    }
    for (dst, i) in out.iter_mut().zip(d_start..n_coef) {
        let t0 = c0 + lo[i] as u128;
        *dst = t0 as u64;
        c0 = (t0 >> 64) + c1 as u128 + mid[i] as u128;
        c1 = hi[i];
    }
    debug_assert!(c1 == 0 && (c0 >> 64) == 0);
    c0 as u64
}

// Computes exact high window `(x * y)` into `out` (returning top limb) reusing `sx` on an FFT
// linear `SpectrumPlan`. Returns `None` if `y` exceeds plan reach, full product fits `out`, or
// the FFT error bound is unproven (caller falls back to `hi_mul_dyn`).
#[cfg(feature = "std")]
#[inline]
fn fft_hi_from_spectrum(
    plan: &fft_limb::SpectrumPlan<'_>,
    sx: &fft_limb::Spectrum<'_>,
    x_len: usize,
    y: &[u64],
    sy_buf: &mut [u64],
    out: &mut [u64],
) -> Option<u64> {
    let y_len = y.len();
    if y_len == 0 {
        out.fill(0);
        return Some(0);
    }
    let full_len = x_len + y_len;
    let w = out.len();
    if full_len - 1 <= w || y_len > plan.len() || full_len > plan.len() + 1 {
        return None;
    }
    let mut prod = plan.forward(y, &mut sy_buf[..plan.spectrum_len()]);
    prod.mul_assign(sx);
    let mut guard = DynScratch::acquire_for(full_len);
    let full = guard.get_init(full_len);
    let carry = plan.invert_carried(prod, 0, full).ok()?;
    debug_assert_eq!(carry, 0);
    let d_start = full_len - 1 - w;
    out.copy_from_slice(&full[d_start..full_len - 1]);
    Some(full[full_len - 1])
}

// Exact high window `(x * y)` into `out` (returning top limb) reusing `sx` on an NTT `SpectrumPlan`.
#[cfg(feature = "std")]
#[inline]
fn ntt_hi_from_spectrum(
    plan: &SpectrumPlan<'_>,
    sx: &Spectrum<'_>,
    x_len: usize,
    y: &[u64],
    sy_buf: &mut [u64],
    out: &mut [u64],
) -> Option<u64> {
    let y_len = y.len();
    if y_len == 0 {
        out.fill(0);
        return Some(0);
    }
    let n_coef = x_len + y_len - 1;
    let w = out.len();
    if n_coef <= w || n_coef > plan.len() {
        return None;
    }
    let mut prod = plan.forward(y, &mut sy_buf[..plan.spectrum_len()]);
    prod.mul_assign(sx);
    let mut guard = DynScratch::acquire_for(3 * n_coef);
    let [lo, mid, hi] = guard.get_splits_init([n_coef, n_coef, n_coef]);
    plan.invert(prod, lo, mid, hi).ok()?;
    Some(ntt_carry_hi_window(lo, mid, hi, n_coef - w, out))
}

#[cfg(feature = "std")]
pub(crate) fn nr_rcp_shared_fft<T, F>(
    d: &[u64],
    x: &[u64],
    err: &mut [u64],
    cor: &mut [u64],
    ft: &FftTuning,
    finish_band: F,
) -> Result<Option<(u64, T)>, F>
where
    F: FnOnce(&mut [u64], (u64, u64)) -> Option<(usize, usize, T)>,
{
    let s = x.len();
    let terms = fft_limb::SpectrumPlan::term_weight(2 * s - 1, s);
    let Ok(plan) = fft_limb::SpectrumPlan::new(2 * s, terms, ft) else {
        return Err(finish_band);
    };
    let words = plan.spectrum_len();
    let mut guard = DynScratch::acquire_for(2 * words + s + 2);
    let [sx_buf, sy_buf, tmp] = guard.get_splits_init([words, words, s + 2]);
    let sx = plan.forward(x, &mut *sx_buf);
    let mut prod = plan.forward(d, &mut *sy_buf);
    prod.mul_assign(&sx);
    if plan.invert_carried(prod, s - 1, tmp).is_err() {
        return Err(finish_band);
    }
    err[..s].copy_from_slice(&tmp[..s]);
    let carry = fft_mid_tail(d, x, tmp);
    let Some((e_len, out_len, meta)) = finish_band(err, carry) else {
        return Ok(None);
    };
    let top = fft_hi_from_spectrum(&plan, &sx, s, &err[..e_len], sy_buf, &mut cor[..out_len])
        .unwrap_or_else(|| {
            note_reroute();
            hi_mul_dyn(x, &err[..e_len], &mut cor[..out_len])
        });
    Ok(Some((top, meta)))
}

#[cfg(feature = "std")]
pub(crate) fn nr_rcp_shared_ntt<T>(
    d: &[u64],
    x: &[u64],
    err: &mut [u64],
    cor: &mut [u64],
    nt: &Tuning,
    finish_band: impl FnOnce(&mut [u64], (u64, u64)) -> Option<(usize, usize, T)>,
) -> Option<(u64, T)> {
    let s = x.len();
    if s < 3 {
        let carry = mid_mul_buf(d, x, &mut err[..s]);
        let (e_len, out_len, meta) = finish_band(err, carry)?;
        let top = hi_mul_dyn(x, &err[..e_len], &mut cor[..out_len]);
        return Some((top, meta));
    }
    let len = mid_ntt_len(s);
    #[cfg(feature = "gpu")]
    if ntt_want_gpu_spec(len, nt, false) {
        if let Some(plan) = ntt_gpu_spectrum_plan(len, Bound::Terms(s as u64), nt) {
            if let (Ok(mut sx_dev), Ok(mut sy_dev)) = (plan.device_storage(), plan.device_storage())
            {
                let sx = plan.forward(x, &mut sx_dev);
                let mut prod = plan.forward(d, &mut sy_dev);
                prod.mul_assign(&sx);
                let ok = {
                    let mut guard = DynScratch::acquire_for(3 * (s + 2));
                    let [lo, mid, hi] = guard.get_splits_init([s + 2, s + 2, s + 2]);
                    plan.invert_band(prod, s - 3, lo, mid, hi)
                        .ok()
                        .map(|()| ntt_mid_finish(d, x, [lo, mid, hi], &mut err[..s]))
                };
                if let Some(carry) = ok {
                    let (e_len, out_len, meta) = finish_band(err, carry)?;
                    let top = (|| -> Option<u64> {
                        if e_len == 0 {
                            cor[..out_len].fill(0);
                            return Some(0);
                        }
                        let n_coef = s + e_len - 1;
                        if n_coef <= out_len || n_coef > plan.len() {
                            return None;
                        }
                        let mut prod2 = plan.forward(&err[..e_len], &mut sy_dev);
                        prod2.mul_assign(&sx);
                        let mut guard = DynScratch::acquire_for(3 * n_coef);
                        let [lo, mid, hi] = guard.get_splits_init([n_coef, n_coef, n_coef]);
                        plan.invert(prod2, lo, mid, hi).ok()?;
                        Some(ntt_carry_hi_window(
                            lo,
                            mid,
                            hi,
                            n_coef - out_len,
                            &mut cor[..out_len],
                        ))
                    })()
                    .unwrap_or_else(|| hi_mul_dyn(x, &err[..e_len], &mut cor[..out_len]));
                    return Some((top, meta));
                }
            }
        }
    }
    let Ok(plan) = SpectrumPlan::cpu(len, Bound::Terms(s as u64), nt) else {
        let carry = mid_mul_buf(d, x, &mut err[..s]);
        let (e_len, out_len, meta) = finish_band(err, carry)?;
        let top = hi_mul_dyn(x, &err[..e_len], &mut cor[..out_len]);
        return Some((top, meta));
    };
    let words = plan.spectrum_len();
    let mut guard = DynScratch::acquire_for(2 * words + 3 * (s + 2));
    let [sx_buf, sy_buf, lo, mid, hi] = guard.get_splits_init([words, words, s + 2, s + 2, s + 2]);
    let sx = plan.forward(x, &mut *sx_buf);
    let mut prod = plan.forward(d, &mut *sy_buf);
    prod.mul_assign(&sx);
    plan.invert_band(prod, s - 3, lo, mid, hi)
        .expect("a CPU plan has no device to fault");
    let carry = ntt_mid_finish(d, x, [lo, mid, hi], &mut err[..s]);
    let (e_len, out_len, meta) = finish_band(err, carry)?;
    let top = ntt_hi_from_spectrum(&plan, &sx, s, &err[..e_len], sy_buf, &mut cor[..out_len])
        .unwrap_or_else(|| hi_mul_dyn(x, &err[..e_len], &mut cor[..out_len]));
    Some((top, meta))
}

/// Shared-spectrum Newton-Raphson reciprocal step helper (`OPT-DIV-04`, `std`-only).
///
/// For `d` (`2s - 1` limbs) and `x` (`s` limbs), when `dyn_mid_dispatch(s)` picks FFT or NTT,
/// forward-transforms `x` **once**, computes `mid_mul(d, x, &mut err[..s]) -> (acc0, acc1)`,
/// passes `(err, (acc0, acc1))` to `finish_band` (which extends `err[..e_len]` and returns
/// `Some((e_len, out_len, meta))` or `None` to bail), and then reuses `x`'s spectrum to compute
/// `hi_mul(x, &err[..e_len], &mut cor[..out_len]) -> top`.
///
/// Below `mul.mid_floor` (or on `MidPick::School`), runs `mid_mul_buf` + `hi_mul_dyn` directly.
#[cfg(feature = "std")]
pub fn nr_rcp_shared_dyn<T>(
    d: &[u64],
    x: &[u64],
    err: &mut [u64],
    cor: &mut [u64],
    finish_band: impl FnOnce(&mut [u64], (u64, u64)) -> Option<(usize, usize, T)>,
) -> Option<(u64, T)> {
    assert!(!x.is_empty(), "x must not be empty");
    let s = x.len();
    assert_eq!(d.len(), 2 * s - 1, "d must have 2 * x.len() - 1 limbs");
    assert!(err.len() >= s, "err must have at least x.len() limbs");
    if s < k::mul::mid_floor() || s < 3 {
        let carry = mid_mul_buf(d, x, &mut err[..s]);
        let (e_len, out_len, meta) = finish_band(err, carry)?;
        let top = hi_mul_dyn(x, &err[..e_len], &mut cor[..out_len]);
        return Some((top, meta));
    }
    let fft_kn = FftKnobs::read();
    let ntt_kn = NttKnobs::read();
    let fft_calm = fft_kn.calm_points();
    let ntt_calm = ntt_kn.calm();
    let kn = MidPickKnobs {
        floor: 0,
        fft_calm,
        ntt_calm,
        ntt_threads: ntt_kn.threads,
        gpu_spec_from: ntt_kn.gpu_spec_from(),
        net: k::mid_pick::net(),
    };
    let inp = mid_net_inputs(s, &kn, pool_width);
    let can = mid_ways(s);
    match MID_WAYS
        [crate::utils::net::pick::<MID_NET_IN, MID_NET_HIDDEN, MID_NET_OUT, 3>(kn.net, &inp, can)]
    {
        MidPick::School => {
            let carry = mid_mul_buf(d, x, &mut err[..s]);
            let (e_len, out_len, meta) = finish_band(err, carry)?;
            let top = hi_mul_dyn(x, &err[..e_len], &mut cor[..out_len]);
            Some((top, meta))
        }
        MidPick::Fft => {
            let ft = fft_tuning_from(&fft_kn, fft_calm, mid_fft_points(s));
            match nr_rcp_shared_fft(d, x, err, cor, &ft, finish_band) {
                Ok(res) => res,
                Err(finish_band) => {
                    note_reroute();
                    let nt = ntt_tuning_from(&ntt_kn, ntt_calm, mid_ntt_len(s));
                    nr_rcp_shared_ntt(d, x, err, cor, &nt, finish_band)
                }
            }
        }
        MidPick::Ntt => {
            let nt = ntt_tuning_from(&ntt_kn, ntt_calm, mid_ntt_len(s));
            nr_rcp_shared_ntt(d, x, err, cor, &nt, finish_band)
        }
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn nr_quo_shared_plan_len(n_eff_len: usize, x_len: usize) -> usize {
    n_eff_len
        .saturating_add(x_len)
        .max(2usize.saturating_mul(x_len).saturating_add(1))
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn nr_quo_shared_fft_points(plan_len: usize) -> usize {
    2usize.saturating_mul(plan_len)
}

#[cfg(feature = "std")]
pub(crate) fn nr_quo_shared_fft<T, F>(
    n_eff: &[u64],
    x_norm: &[u64],
    hq_lo: &mut [u64],
    err: &mut [u64],
    corr: &mut [u64],
    ft: &FftTuning,
    mid_step: F,
) -> Result<Option<(u64, u64, T)>, F>
where
    F: FnOnce(&[u64], u64, &mut [u64]) -> Option<(usize, usize, T)>,
{
    let x_len = x_norm.len();
    let plan_len = nr_quo_shared_plan_len(n_eff.len(), x_len);
    let terms = fft_limb::SpectrumPlan::term_weight(n_eff.len().max(x_len + 1), x_len);
    let Ok(plan) = fft_limb::SpectrumPlan::new(plan_len, terms, ft) else {
        return Err(mid_step);
    };
    let words = plan.spectrum_len();
    // Hold only `sx_guard` across `mid_step` so `mid_mul_dyn` inside `mid_step` can reuse the
    // thread-local scratch pool for `sy_guard` and `full_guard`.
    let mut sx_guard = DynScratch::acquire_for(words);
    let sx = plan.forward(x_norm, sx_guard.get_init(words));
    let hq_top = {
        let mut sy_guard = DynScratch::acquire_for(words);
        match fft_hi_from_spectrum(&plan, &sx, x_len, n_eff, sy_guard.get_init(words), hq_lo) {
            Some(top) => top,
            None => return Err(mid_step),
        }
    };
    let Some((e_len, corr_lo_len, meta)) = mid_step(hq_lo, hq_top, err) else {
        return Ok(None);
    };
    let corr_top = {
        let mut sy_guard = DynScratch::acquire_for(words);
        fft_hi_from_spectrum(
            &plan,
            &sx,
            x_len,
            &err[..e_len],
            sy_guard.get_init(words),
            &mut corr[..corr_lo_len],
        )
        .unwrap_or_else(|| {
            note_reroute();
            hi_mul_dyn(x_norm, &err[..e_len], &mut corr[..corr_lo_len])
        })
    };
    Ok(Some((hq_top, corr_top, meta)))
}

#[cfg(feature = "std")]
pub(crate) fn nr_quo_shared_ntt<T>(
    n_eff: &[u64],
    x_norm: &[u64],
    hq_lo: &mut [u64],
    err: &mut [u64],
    corr: &mut [u64],
    nt: &Tuning,
    mid_step: impl FnOnce(&[u64], u64, &mut [u64]) -> Option<(usize, usize, T)>,
) -> Option<(u64, u64, T)> {
    let x_len = x_norm.len();
    let plan_len = nr_quo_shared_plan_len(n_eff.len(), x_len);
    let Ok(plan) = SpectrumPlan::cpu(plan_len, Bound::Terms(x_len as u64), nt) else {
        let hq_top = hi_mul_dyn(n_eff, x_norm, hq_lo);
        let (e_len, corr_lo_len, meta) = mid_step(hq_lo, hq_top, err)?;
        let corr_top = hi_mul_dyn(x_norm, &err[..e_len], &mut corr[..corr_lo_len]);
        return Some((hq_top, corr_top, meta));
    };
    let words = plan.spectrum_len();
    let mut sx_guard = DynScratch::acquire_for(words);
    let sx = plan.forward(x_norm, sx_guard.get_init(words));
    let hq_top = {
        let mut sy_guard = DynScratch::acquire_for(words);
        ntt_hi_from_spectrum(&plan, &sx, x_len, n_eff, sy_guard.get_init(words), hq_lo)
            .unwrap_or_else(|| hi_mul_dyn(n_eff, x_norm, hq_lo))
    };
    let (e_len, corr_lo_len, meta) = mid_step(hq_lo, hq_top, err)?;
    let corr_top = {
        let mut sy_guard = DynScratch::acquire_for(words);
        ntt_hi_from_spectrum(
            &plan,
            &sx,
            x_len,
            &err[..e_len],
            sy_guard.get_init(words),
            &mut corr[..corr_lo_len],
        )
        .unwrap_or_else(|| hi_mul_dyn(x_norm, &err[..e_len], &mut corr[..corr_lo_len]))
    };
    Some((hq_top, corr_top, meta))
}

/// Shared-spectrum Newton-Raphson quotient refinement helper (`OPT-DIV-04`, `std`-only).
///
/// Forward-transforms `x_norm` **once** when the guarded `hi_mul(n_top, x_norm, hq_lo)` core is
/// dispatched to FFT or NTT, computes `hq_top = hi_mul(n_top, x_norm, hq_lo)`, invokes
/// `mid_step(hq_lo, hq_top, err)` so the caller computes the error band `err[..e_len]` and returns
/// `Some((e_len, corr_lo_len, meta))` (or `None` to bail), and then reuses `x_norm`'s spectrum to
/// compute `corr_top = hi_mul(x_norm, &err[..e_len], &mut corr[..corr_lo_len])`.
///
/// **Caller precondition (`OPT-DIV-04` Conflict B)**: `n_top` must represent the exact top of
/// `n << sh` without truncating high bits — callers MUST gate this path on
/// `n[n.len() - 1].leading_zeros() >= sh as u32` and use unshifted `(n, x)` otherwise.
#[cfg(feature = "std")]
pub fn nr_quo_shared_dyn<T>(
    n_top: &[u64],
    x_norm: &[u64],
    hq_lo: &mut [u64],
    err: &mut [u64],
    corr: &mut [u64],
    mid_step: impl FnOnce(&[u64], u64, &mut [u64]) -> Option<(usize, usize, T)>,
) -> Option<(u64, u64, T)> {
    let w1 = hq_lo.len();
    let x_len = x_norm.len();
    let n_eff = &n_top[n_top.len().saturating_sub(w1 + HI_MUL_GUARD_LIMBS)..];
    let can_share = !n_eff.is_empty()
        && x_len >= 3
        && x_len <= w1 + HI_MUL_GUARD_LIMBS
        && w1 > k::mul_floors::dyn_partial_mul()
        && n_eff.len() + x_len - 1 > w1;
    if !can_share {
        let hq_top = hi_mul_dyn(n_top, x_norm, hq_lo);
        let (e_len, corr_lo_len, meta) = mid_step(hq_lo, hq_top, err)?;
        let corr_top = hi_mul_dyn(x_norm, &err[..e_len], &mut corr[..corr_lo_len]);
        return Some((hq_top, corr_top, meta));
    }
    let (l, s) = (n_eff.len().max(x_len), n_eff.len().min(x_len));
    match dyn_dispatch(l, s) {
        MulDynDispatch::FFT => {
            let plan_len = nr_quo_shared_plan_len(n_eff.len(), x_len);
            let ft = fft_tuning(nr_quo_shared_fft_points(plan_len));
            match nr_quo_shared_fft(n_eff, x_norm, hq_lo, err, corr, &ft, mid_step) {
                Ok(res) => res,
                Err(mid_step) => {
                    note_reroute();
                    let nt = ntt_tuning(plan_len);
                    nr_quo_shared_ntt(n_eff, x_norm, hq_lo, err, corr, &nt, mid_step)
                }
            }
        }
        MulDynDispatch::NTT => {
            let plan_len = nr_quo_shared_plan_len(n_eff.len(), x_len);
            let nt = ntt_tuning(plan_len);
            nr_quo_shared_ntt(n_eff, x_norm, hq_lo, err, corr, &nt, mid_step)
        }
        _ => {
            let hq_top = hi_mul_dyn(n_top, x_norm, hq_lo);
            let (e_len, corr_lo_len, meta) = mid_step(hq_lo, hq_top, err)?;
            let corr_top = hi_mul_dyn(x_norm, &err[..e_len], &mut corr[..corr_lo_len]);
            Some((hq_top, corr_top, meta))
        }
    }
}

// FAST EXPONENTIATION: binary exponentiation by O(log pow) squarings.

/// Returns `(min, max)` limb counts for `buf^pow`. Callers needing a guaranteed fit must size
/// their output buffer to `max`.
pub fn powi_sz(buf: &[u64], pow: usize) -> (usize, usize) {
    if pow == 0 {
        return (1, 1);
    }
    let len = buf_len(buf);
    if len == 0 {
        return (0, 0);
    }
    let bit_length = ((len - 1) as u128) * 64 + buf[len - 1].ilog2() as u128;
    let min_bits = bit_length.saturating_mul(pow as u128).saturating_add(1);
    let min_limbs = usize::try_from(min_bits.div_ceil(64)).unwrap_or(usize::MAX);
    // Exact power of two: `buf == 2^bit_length`, so `buf^pow == 2^(bit_length * pow)` has
    // exact bit length `min_bits` and exact limb count `min_limbs`.
    if buf[len - 1].is_power_of_two() && buf[..len - 1].iter().all(|&x| x == 0) {
        return (min_limbs, min_limbs);
    }
    let max_bits = (bit_length + 1).saturating_mul(pow as u128);
    let max_limbs = usize::try_from(max_bits.div_ceil(64)).unwrap_or(usize::MAX);
    (min_limbs, max_limbs)
}

// Reverses pow's low k = ilog2(pow) bits under a sentinel 1 at bit k and squares/multiplies into `out`.
fn powi_core<'a>(
    buf: &[u64],
    pow: usize,
    out: &'a mut [u64],
    tmp: &'a mut [MaybeUninit<u64>],
    sqr: impl Fn(&[u64], &mut [u64]) -> u64,
    mul: impl Fn(&[u64], &[u64], &mut [u64]) -> u64,
) {
    let k = pow.ilog2() as usize;
    let mut rpow = if k == 0 {
        1
    } else {
        ((pow - (1 << k)).reverse_bits() >> (usize::BITS as usize - k)) | (1 << k)
    };
    let tmp = init_zero(tmp);
    // Each 0 rest-bit swaps src/dst; result lands in `out` when swap count is even.
    let (mut src, mut dst) = if (pow.ilog2() + pow.count_ones()) % 2 == 1 {
        (out, tmp)
    } else {
        (tmp, out)
    };
    src[..buf.len()].copy_from_slice(buf);
    while rpow != 1 {
        sqr(&src[..buf_len(src)], dst);
        if rpow & 1 == 1 {
            mul(&dst[..buf_len(dst)], buf, src);
        } else {
            core::mem::swap(&mut src, &mut dst);
        }
        rpow >>= 1;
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
    let mut scratch = DynScratch::acquire_for(out.len());
    let tmp = scratch.get_uninit(out.len());
    powi_core(buf, pow, out, tmp, sqr_dyn, mul_dyn);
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
        assert!(!out.is_empty(), "output is not large enough for x^0");
        out[0] = 1;
        return;
    }
    let buf = &buf[..buf_len(buf)];
    if buf.is_empty() {
        return;
    }
    let mut tmp = StaticScratch::<N>::new();
    powi_core(
        buf,
        pow,
        out,
        tmp.get_uninit(capacity),
        sqr_static::<N>,
        mul_static::<N>,
    );
}

// BATCHED MULTIPLICATION: O outputs, each a signed sum of shifted products of I inputs on shared transforms.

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

/// Full limb length per output from inputs' given lengths; shorter outputs are treated as top windows.
pub fn batch_out_lens<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> [usize; O] {
    batch_lens_of(&inputs.map(|x| x.len()), forms)
}

fn batch_lens_of<const I: usize, const O: usize>(
    lens: &[usize; I],
    forms: &[Form<I>; O],
) -> [usize; O] {
    let bits = lens.map(|l| 64 * l as u64);
    core::array::from_fn(|k| batch_form_limbs(&bits, forms[k].terms()))
}

fn batch_form_limbs<const I: usize>(
    bits: &[u64; I],
    terms: impl Iterator<Item = (usize, usize, Coef)>,
) -> usize {
    let (mut top, mut live) = (0u64, 0u32);
    for (a, b, c) in terms {
        if bits[a] != 0 && bits[b] != 0 {
            top = top.max(bits[a] + bits[b] + c.sh);
            live += 1;
        }
    }
    if live == 0 {
        return 0;
    }
    let guard = (live - 1).checked_ilog2().map_or(0, |b| b + 1) as u64;
    (top + guard).div_ceil(64) as usize
}

/// Tight limb length per output from inputs' actual bit lengths (doc-hidden).
#[doc(hidden)]
pub fn batch_tight_lens<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
) -> [usize; O] {
    let bits = inputs.map(|x| {
        let n = buf_len(x);
        if n == 0 {
            0
        } else {
            64 * n as u64 - x[n - 1].leading_zeros() as u64
        }
    });
    core::array::from_fn(|k| batch_form_limbs(&bits, forms[k].terms()))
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

// One live term of an output, ±2^sh x_a x_b: flat 16-byte layout (vs 24B for `(u8, u8, Coef)`).
#[derive(Clone, Copy)]
struct LiveTerm {
    sh: u64,
    neg: bool,
    a: u8,
    b: u8,
}
const _: () = assert!(core::mem::size_of::<LiveTerm>() == 16);

impl LiveTerm {
    const ZERO: Self = LiveTerm {
        sh: 0,
        neg: false,
        a: 0,
        b: 0,
    };

    #[inline(always)]
    const fn new(a: usize, b: usize, c: Coef) -> Self {
        LiveTerm {
            sh: c.sh,
            neg: c.neg,
            a: a as u8,
            b: b as u8,
        }
    }

    #[inline(always)]
    const fn coef(self) -> Coef {
        Coef {
            sh: self.sh,
            neg: self.neg,
        }
    }

    #[inline(always)]
    const fn unpack(self) -> (usize, usize, Coef) {
        (self.a as usize, self.b as usize, self.coef())
    }
}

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
        const { assert!(I <= u8::MAX as usize, "batch input count exceeds u8") };
        let mut live = BatchLive {
            lens: *lens,
            terms: [[[LiveTerm::ZERO; I]; I]; O],
            count: [0; O],
        };
        for k in 0..O {
            let terms = live.terms[k].as_flattened_mut();
            for a in (0..I).filter(|&a| lens[a] != 0) {
                for b in (a..I).filter(|&b| lens[b] != 0) {
                    if let Some(c) = forms[k].0[a][b] {
                        terms[live.count[k]] = LiveTerm::new(a, b, c);
                        live.count[k] += 1;
                    }
                }
            }
        }
        live
    }

    #[cfg(feature = "std")]
    fn out_lens(&self) -> [usize; O] {
        let bits = self.lens.map(|l| 64 * l as u64);
        core::array::from_fn(|k| batch_form_limbs(&bits, self.of(k).iter().map(|t| t.unpack())))
    }

    #[inline(always)]
    fn of(&self, k: usize) -> &[LiveTerm] {
        &self.terms[k].as_flattened()[..self.count[k]]
    }

    // Runs `f` on `self` restricted to outputs in `member`, avoiding a copy when all live outputs match.
    fn with_only<R>(&self, member: &[bool; O], f: impl FnOnce(&Self) -> R) -> R {
        if (0..O).all(|k| member[k] || self.count[k] == 0) {
            return f(self);
        }
        let mut part = *self;
        for k in (0..O).filter(|&k| !member[k]) {
            part.count[k] = 0;
        }
        f(&part)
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

    #[cfg(feature = "std")]
    fn ntt_tuning(&self, live: &BatchLive<I, O>) -> Tuning {
        let (_, used) = batch_slots(live);
        ntt_tuning(batch_ntt_work(self.digits, used, self.outs()))
    }
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn batch_fft_points(digits: u64) -> usize {
    (digits as usize) / 2
}

#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn batch_ntt_work(digits: u64, used: usize, outs: usize) -> usize {
    (digits as usize).saturating_mul(used.saturating_add(outs).max(3)) / 3
}

// Output k's live terms as its transform fuses them: (a, b, negative, w d + rho).
fn batch_fused<'a, const I: usize, const O: usize>(
    shape: &'a BatchShape<I, O>,
    live: &'a BatchLive<I, O>,
    k: usize,
) -> impl Iterator<Item = (usize, usize, bool, u64)> + 'a {
    live.of(k).iter().map(move |&t| {
        let (a, b, c) = t.unpack();
        (a, b, c.neg, shape.rest(k, a, b, c))
    })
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
fn batch_left<const I: usize>(t: &LiveTerm, pre: &[u8; I]) -> i128 {
    t.sh as i128 - pre[t.a as usize] as i128 - pre[t.b as usize] as i128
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
        .map(|t| {
            e.weigh(lens[t.a as usize].min(lens[t.b as usize]))
                << ((batch_left(t, pre) - u) & mask) as u32
        })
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
            let Some(least) = terms
                .iter()
                .map(|t| tie[t.a as usize].min(tie[t.b as usize]))
                .min()
            else {
                continue;
            };
            for t in terms {
                (tie[t.a as usize], tie[t.b as usize]) = (least, least);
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
    core::array::from_fn(|k| live.of(k).first().map(|t| tie[t.a as usize]))
}

// Solves s . coef = rhs (mod w, w power of 2 <= 64) by pivoting on the least 2-adic valuation.
fn batch_solve<const I: usize>(rows: &mut [([u8; I], u8)], up: bool, w: u8) -> [u8; I] {
    let inv_odd = |u: u8| -> i32 {
        let u = u as u32;
        (u.wrapping_mul(2u32.wrapping_sub(u.wrapping_mul(u))) & (w as u32 - 1)) as i32
    };
    let (mask, w) = (w as i32 - 1, w as i32);
    let (mut pivots, mut count) = ([(0usize, 0usize); I], 0);
    let mut used_rows = 0u64;
    let mut pivoted = [false; I];
    loop {
        let used = |r: usize, mask64: u64, pivs: &[(usize, usize)]| -> bool {
            if r < 64 {
                (mask64 >> r) & 1 != 0
            } else {
                pivs.iter().any(|&(row, _)| row == r)
            }
        };
        let mut best: Option<(u32, usize, usize)> = None;
        for (r, (coef, _)) in rows.iter().enumerate() {
            if used(r, used_rows, &pivots[..count]) {
                continue;
            }
            for col in (0..I).filter(|&col| !pivoted[col] && coef[col] != 0) {
                let twos = coef[col].trailing_zeros();
                if best.map_or(true, |(least, _, _)| twos < least) {
                    best = Some((twos, r, col));
                }
            }
        }
        let Some((twos, r, col)) = best else {
            break;
        };
        let short = rows[r].1 % (1 << twos);
        if short != 0 {
            let near = rows[r].1 - short + if up { 1 << twos } else { 0 };
            rows[r].1 = (near as i32 & mask) as u8;
        }
        let (pivot, right) = rows[r];
        let unit = inv_odd(pivot[col] >> twos);
        if r < 64 {
            used_rows |= 1u64 << r;
        }
        for (j, (coef, rhs)) in rows.iter_mut().enumerate() {
            if j == r || used(j, used_rows, &pivots[..count]) {
                continue;
            }
            let q = ((coef[col] >> twos) as i32 * unit) & mask;
            if q == 0 {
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
    let mut s = [0u8; I];
    for &(r, col) in pivots[..count].iter().rev() {
        let (coef, rhs) = rows[r];
        let twos = coef[col].trailing_zeros();
        let others: i32 = (0..I)
            .filter(|&i| i != col)
            .map(|i| coef[i] as i32 * s[i] as i32)
            .sum();
        let left = (rhs as i32 - others).rem_euclid(w);
        let unit = inv_odd(coef[col] >> twos);
        s[col] = (((left >> twos) * unit) & ((w >> twos) - 1)) as u8;
    }
    s
}

// Solves input pre-shifts s (s_a + s_b ≡ sh mod w up to one per-output constant), minimizing scale, downs, shifted inputs, and bits.
fn batch_pre_shifts<const I: usize, const O: usize>(
    e: &BatchDigits,
    live: &BatchLive<I, O>,
) -> [u8; I] {
    let (w, lens) = (e.width, &live.lens);
    // Terms that already agree mod w need no pre-shift.
    let aligned = (0..O).all(|k| {
        let mut rests = live.of(k).iter().map(|t| t.sh % w as u64);
        rests.next().map_or(true, |first| rests.all(|r| r == first))
    });
    if aligned {
        return [0; I];
    }
    // A row a term at most, on the stack: only the `count` written rows are initialized/copied.
    let mut store = [[[MaybeUninit::<([u8; I], u8)>::uninit(); I]; I]; O];
    let mut count = 0;
    {
        let flat = store.as_flattened_mut().as_flattened_mut();
        for k in 0..O {
            let terms = live.of(k);
            let heaviest = terms
                .iter()
                .max_by_key(|t| lens[t.a as usize].min(lens[t.b as usize]));
            let Some(&t0) = heaviest else {
                continue;
            };
            let (a0i, b0i) = (t0.a as usize, t0.b as usize);
            for t in terms {
                if (t.a, t.b) == (t0.a, t0.b) {
                    continue;
                }
                let mut coef = [0u8; I];
                coef[t.a as usize] += 1;
                coef[t.b as usize] += 1;
                coef[a0i] = coef[a0i].wrapping_sub(1) & (w - 1);
                coef[b0i] = coef[b0i].wrapping_sub(1) & (w - 1);
                let rhs = (t.sh.wrapping_sub(t0.sh) % w as u64) as u8;
                flat[count].write((coef, rhs));
                count += 1;
            }
        }
    }
    // SAFETY: `0..count` in `store` were just initialized above.
    let rows: &[([u8; I], u8)] = unsafe {
        core::slice::from_raw_parts(store.as_flattened().as_flattened().as_ptr().cast(), count)
    };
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
    let mut work_buf = [[[MaybeUninit::<([u8; I], u8)>::uninit(); I]; I]; O];
    let mask = w as i128 - 1;
    let max_sum = 2 * (w as i128 - 1);
    for up in [false, true] {
        let work_ptr = work_buf
            .as_flattened_mut()
            .as_flattened_mut()
            .as_mut_ptr()
            .cast::<([u8; I], u8)>();
        // SAFETY: `rows` has `count` initialized entries and does not overlap `work_buf`.
        let work: &mut [([u8; I], u8)] = unsafe {
            core::ptr::copy_nonoverlapping(rows.as_ptr(), work_ptr, count);
            core::slice::from_raw_parts_mut(work_ptr, count)
        };
        let start = batch_solve(work, up, w);
        // The search below depends on its start alone: one both roundings give is searched once.
        if solved.replace(start) == Some(start) {
            continue;
        }
        let mut s = scored(start);
        // Null-space shifts (`constant` per tied group, `^ (w/2)` on `even[i]`) preserve every
        // term's `(left(t) - u) & mask`. Hoist `adj = c.sh - ((left(t, start) - u_start) & mask)`
        // once per `start`; only terms with `adj < 2*(w - 1)` can ever drive `shift < 0`.
        let mut down_checks = [[[(0u8, 0u8, 0i16); I]; I]; O];
        let mut down_len = [0usize; O];
        for k in 0..O {
            let terms = live.of(k);
            let Some((at, _)) = batch_out_residue(e, terms, lens, &start) else {
                continue;
            };
            let u0 = batch_left(&terms[at], &start);
            let dst = down_checks[k].as_flattened_mut();
            for t in terms {
                let rem = (batch_left(t, &start) - u0) & mask;
                let adj = t.sh as i128 - rem;
                if adj < max_sum {
                    dst[down_len[k]] = (t.a, t.b, adj as i16);
                    down_len[k] += 1;
                }
            }
        }
        let scale = s.0 .0;
        let rescored = |s: [u8; I]| {
            let mut downs = 0usize;
            for k in 0..O {
                let checks = &down_checks[k].as_flattened()[..down_len[k]];
                if checks
                    .iter()
                    .any(|&(a, b, adj)| adj < (s[a as usize] + s[b as usize]) as i16)
                {
                    downs += 1;
                }
            }
            let bits: usize = s.iter().map(|&x| x as usize).sum();
            let inputs = s.iter().filter(|&&x| x != 0).count();
            let fast = (scale, downs, inputs, bits);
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

// Each trimmed input's top limb (0 for an empty one): with its length, all a shape reads of it.
fn batch_tops<const I: usize>(inputs: &[&[u64]; I], lens: &[usize; I]) -> [u64; I] {
    core::array::from_fn(|i| match lens[i] {
        0 => 0,
        n => inputs[i][n - 1],
    })
}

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
                debug_assert!(-shift <= (3 * e.width as usize - 3) as i128);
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

#[doc(hidden)]
pub fn fft_batch_shape_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    fft_shape(inputs, &BatchLive::new(forms, &inputs.map(buf_len)), split)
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

// Walks every distinct live `(a, b)` pair referenced by any output `k` with `which[k]`, in
// canonical `(a, b)` order (`a <= b`), avoiding full `I x I` grid scans on sparse batches.
#[inline(always)]
fn batch_for_each_pair<const I: usize, const O: usize>(
    live: &BatchLive<I, O>,
    which: &[bool; O],
    mut f: impl FnMut(usize, usize),
) {
    if I <= 64 {
        let mut mask = [0u64; I];
        for k in (0..O).filter(|&k| which[k]) {
            for t in live.of(k) {
                mask[t.a as usize] |= 1u64 << t.b;
            }
        }
        for (a, &row) in mask.iter().enumerate() {
            let mut m = row;
            while m != 0 {
                let b = m.trailing_zeros() as usize;
                m &= m - 1;
                f(a, b);
            }
        }
    } else {
        let mut seen = [[false; I]; I];
        for k in (0..O).filter(|&k| which[k]) {
            for t in live.of(k) {
                seen[t.a as usize][t.b as usize] = true;
            }
        }
        for a in 0..I {
            for b in a..I {
                if seen[a][b] {
                    f(a, b);
                }
            }
        }
    }
}

fn batch_pairs<const I: usize, const O: usize>(live: &BatchLive<I, O>) -> BatchPairs<I> {
    let mut index = [[usize::MAX; I]; I];
    let (mut count, mut limbs) = (0, 0);
    batch_for_each_pair(live, &[true; O], |a, b| {
        index[a][b] = count;
        count += 1;
        limbs += live.lens[a] + live.lens[b];
    });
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
        for t in live.of(k) {
            let (a, b) = (t.a as usize, t.b as usize);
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
        for t in live.of(k) {
            (read[t.a as usize], read[t.b as usize]) = (true, true);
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
pub(crate) fn batch_operands<'a, const I: usize>(
    inputs: &[&'a [u64]; I],
    copies: [&'a mut [MaybeUninit<u64>]; I],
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
        let (lo, hi) = copy.split_at_mut(len);
        assert!(hi.len() <= 1, "batch_copy_lens returns len or len + 1");
        let lo = init_copy(lo, inputs[i]);
        let carry = shl_buf(lo, pre[i]);
        match hi.first_mut() {
            Some(top) => {
                top.write(carry);
            }
            None => debug_assert_eq!(carry, 0),
        }
        // SAFETY: `lo` was initialized by `init_copy` and `hi` (length 0 or 1) by `.write`.
        unsafe { assume_init_ref(copy) }
    })
}

// The tasks a batch with these many inputs transformed and outputs hands to the pool when its
// stages run side by side (`each_task`).
pub(crate) fn batch_handed(used: usize, outs: usize) -> usize {
    used.saturating_sub(1) + outs.saturating_sub(1)
}

// Helper count and worker plan for a parallel FFT batch stage (`tasks` independent transforms).
#[cfg(feature = "std")]
fn fft_batch_stage_plan(
    plan: fft_limb::SpectrumPlan<'static>,
    plan_span: usize,
    weight: u64,
    t: &FftTuning,
    tasks: usize,
    par_stage: bool,
) -> (usize, fft_limb::SpectrumPlan<'static>) {
    if !par_stage || tasks <= 1 {
        return (0, plan);
    }
    let sub_w = (pool_width() / tasks).max(1);
    let sub_t = if sub_w <= 1 {
        FFT_ONE
    } else {
        FftTuning::preset(sub_w)
            .with_par_fft_grain(t.par_fft_grain())
            .with_par_fft_from(t.par_fft_from())
            .with_par_pair_from(t.par_pair_from())
            .with_par_chunk_from(t.par_chunk_from())
            .with_par_linear_from(t.par_linear_from())
    };
    (
        tasks - 1,
        fft_limb::SpectrumPlan::new(plan_span, weight, &sub_t).expect("same plan"),
    )
}

// Feeds output k's live terms into a fused spectrum in 16-term chunks (shared by FFT and NTT).
macro_rules! batch_fuse_terms {
    ($fused:expr, $spectra:expr, $slot:expr, $shape:expr, $live:expr, $k:expr, $plus:expr, $minus:expr) => {{
        let of = |i: usize| {
            $spectra[$slot[i]]
                .as_ref()
                .expect("a live term's input has a spectrum")
        };
        let mut iter = batch_fused($shape, $live, $k);
        if let Some((a0, b0, neg0, rest0)) = iter.next() {
            let sign = |neg: bool| if neg { $minus } else { $plus };
            let mut chunk = [(of(a0), of(b0), rest0, sign(neg0)); 16];
            let mut count = 1usize;
            for (a, b, neg, rest) in iter {
                if count == chunk.len() {
                    $fused.mul_add_terms(&chunk);
                    count = 0;
                }
                chunk[count] = (of(a), of(b), rest, sign(neg));
                count += 1;
            }
            $fused.mul_add_terms(&chunk[..count]);
        }
    }};
}

// Output k's terms fused via `bigbits_fft::limb::Spectrum::mul_add_terms`, inverted carried into `acc`.
fn fft_batch_output_carried<'a, const I: usize, const O: usize>(
    plan: &fft_limb::SpectrumPlan,
    spectra: &[Option<fft_limb::Spectrum>; I],
    slot: &[usize; I],
    shape: &BatchShape<I, O>,
    live: &BatchLive<I, O>,
    k: usize,
    sum: &mut [MaybeUninit<u64>],
    acc: &'a mut [MaybeUninit<u64>],
) -> Result<&'a mut [u64], FftError> {
    let mut fused = plan.zeroed(init_zero(sum));
    batch_fuse_terms!(
        fused,
        spectra,
        slot,
        shape,
        live,
        k,
        fft_limb::Sign::Plus,
        fft_limb::Sign::Minus
    );
    let reach = acc.len().min(plan.len() + 1);
    let (head, tail) = acc.split_at_mut(reach);
    let carry = plan.invert_carried(fused, 0, init_zero(head))?;
    if let Some((first, rest)) = tail.split_first_mut() {
        first.write(carry as u64);
        init_fill(rest, if carry < 0 { u64::MAX } else { 0 });
    }
    // SAFETY: `head` was initialized by `init_zero` + `invert_carried`, and `tail` by `.write` + `init_fill`.
    Ok(unsafe { assume_init_mut(acc) })
}

#[cfg(feature = "std")]
fn fft_batch_output_carried_init<const I: usize, const O: usize>(
    plan: &fft_limb::SpectrumPlan,
    spectra: &[Option<fft_limb::Spectrum>; I],
    slot: &[usize; I],
    shape: &BatchShape<I, O>,
    live: &BatchLive<I, O>,
    k: usize,
    sum: &mut [u64],
    acc: &mut [u64],
) -> Result<(), FftError> {
    let mut fused = plan.zeroed(sum);
    batch_fuse_terms!(
        fused,
        spectra,
        slot,
        shape,
        live,
        k,
        fft_limb::Sign::Plus,
        fft_limb::Sign::Minus
    );
    let reach = acc.len().min(plan.len() + 1);
    let (head, tail) = acc.split_at_mut(reach);
    let carry = plan.invert_carried(fused, 0, head)?;
    if let Some((first, rest)) = tail.split_first_mut() {
        *first = carry as u64;
        rest.fill(if carry < 0 { u64::MAX } else { 0 });
    }
    Ok(())
}

#[cfg(feature = "std")]
fn fft_batch_forward<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    shape: &BatchShape<I, O>,
    out_tasks: usize,
    t: &FftTuning,
    weight: impl FnOnce(&[usize; I]) -> u64,
    run: impl FnOnce(
        &fft_limb::SpectrumPlan<'static>,
        usize,
        usize,
        &[usize; I],
        &[Option<fft_limb::Spectrum<'_>>; I],
    ) -> [Option<bool>; O],
) -> [Option<bool>; O] {
    assert!(
        shape.digits <= FFT_BATCH_MAX_DIGITS,
        "a batch of 2^28 digits or more"
    );
    let fallback = || core::array::from_fn(|k| shape.base[k].is_none().then_some(false));
    let Some(plan_span) = fft_batch_plan_span(shape.digits) else {
        return fallback();
    };
    let (slot, used) = batch_slots(live);
    let copy_lens = batch_copy_lens(inputs, &slot, shape);
    let need_copy: usize = copy_lens.iter().sum();
    let mut copies = (need_copy > 0).then(|| DynScratch::acquire_for(need_copy));
    let ys = match copies.as_mut() {
        Some(copies) => batch_operands(inputs, copies.get_splits_uninit(copy_lens), &shape.pre),
        None => *inputs,
    };
    let limbs: [usize; I] = core::array::from_fn(|i| ys[i].len());
    let weight = weight(&limbs);
    let Ok(plan) = fft_limb::SpectrumPlan::new(plan_span, weight, t) else {
        return fallback();
    };
    let words = plan.spectrum_len();
    let par = t
        .par_pair_from()
        .is_some_and(|from| plan.transform_len() >= from);
    let (fwd_helpers, fwd_plan) = fft_batch_stage_plan(plan, plan_span, weight, t, used, par);
    let (out_helpers, out_plan) = fft_batch_stage_plan(plan, plan_span, weight, t, out_tasks, par);
    let mut store = DynScratch::acquire_for(used * words);
    let mut spectra: [Option<fft_limb::Spectrum>; I] = core::array::from_fn(|_| None);
    let forwards = spectra
        .iter_mut()
        .zip(store.get_init(used * words).chunks_exact_mut(words))
        .zip(batch_read(&slot));
    each_task(fwd_helpers, forwards, |((spec, buf), i), _| {
        *spec = Some(fwd_plan.forward(ys[i], buf));
    });
    drop(copies);
    run(&out_plan, words, out_helpers, &slot, &spectra)
}

// Dynamic FFT batch with each distinct product on its own inverse transform (`BatchPick::Apart`).
#[cfg(feature = "std")]
fn fft_batch_apart<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    t: &FftTuning,
) -> [Option<bool>; O] {
    let (index, products, limbs) = batch_pairs(live);
    fft_batch_forward(
        inputs,
        live,
        shape,
        products,
        t,
        |_| {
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
            max_w
        },
        |prod_plan, words, prod_helpers, slot, spectra| {
            let pairs = || {
                (0..I)
                    .flat_map(|a| (a..I).map(move |b| (a, b)))
                    .filter(|&(a, b)| index[a][b] != usize::MAX)
            };
            let mut made = DynScratch::acquire_for(limbs);
            let mut bufs =
                made.get_split_vec_init(pairs().map(|(a, b)| inputs[a].len() + inputs[b].len()));
            debug_assert_eq!(bufs.iter().map(|buf| buf.len()).sum::<usize>(), limbs);
            let mut passed_pair = [[false; I]; I];
            let tasks = pairs()
                .zip(bufs.iter_mut().map(|buf| &mut **buf))
                .zip(passed_pair.as_flattened_mut());
            each_task(prod_helpers, tasks, |(((a, b), buf), ok), guard| {
                let sa = spectra[slot[a]].as_ref().expect("input spectrum");
                let sb = spectra[slot[b]].as_ref().expect("input spectrum");
                let mut prod = prod_plan.zeroed(guard.get_init(words));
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
            let passed = |k: usize| {
                live.of(k)
                    .iter()
                    .all(|t| pair_ok(t.a as usize, t.b as usize))
            };
            let whole: [bool; O] = core::array::from_fn(|k| !live.of(k).is_empty() && passed(k));
            let (mut top, mut fresh, mut flip) = ([0i64; O], whole, [false; O]);
            batch_for_each_pair(live, &whole, |a, b| {
                let made = &bufs[index[a][b]];
                let trimmed = &made[..buf_len(made)];
                for k in 0..O {
                    if !whole[k] {
                        continue;
                    }
                    let Some(c) = forms[k].0[a][b] else {
                        continue;
                    };
                    if fresh[k] && c.sh % 64 == 0 {
                        let at = split_sh(c.sh).0;
                        let out = &mut *outputs[k];
                        if out.len() >= at + trimmed.len() {
                            out[..at].fill(0);
                            out[at..at + trimmed.len()].copy_from_slice(trimmed);
                            out[at + trimmed.len()..].fill(0);
                            (fresh[k], flip[k]) = (false, c.neg);
                            continue;
                        }
                    }
                    batch_accumulate_into(
                        outputs[k],
                        trimmed,
                        c,
                        0,
                        0,
                        &mut fresh[k],
                        flip[k],
                        &mut top[k],
                    );
                }
            });
            let signs = batch_finalize_outputs(outputs, &whole, &[0; O], &fresh, &flip, &top);
            core::array::from_fn(|k| passed(k).then_some(signs[k]))
        },
    )
}

// Dynamic FFT batch on shared `bigbits_fft::limb::SpectrumPlan` spectra.
#[cfg(feature = "std")]
fn fft_batch_dyn<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    t: &FftTuning,
) -> [Option<bool>; O] {
    fft_batch_forward(
        inputs,
        live,
        shape,
        shape.outs(),
        t,
        |limbs| fft_batch_weight(shape, live, limbs),
        |out_plan, words, out_helpers, slot, spectra| {
            let mut done: [Option<bool>; O] = [Some(false); O];
            let tasks = outputs
                .iter_mut()
                .zip(&mut done)
                .zip(shape.base)
                .enumerate()
                .filter_map(|(k, ((out, done), base))| {
                    base.map(|base| (k, base, &mut **out, done))
                });
            each_task(out_helpers, tasks, |(k, base, out, done), guard| {
                let moves = (base, shape.down[k]);
                let acc_len = batch_acc_len(out, moves);
                let [sum, acc] = guard.get_splits_init([words, acc_len]);
                *done = match fft_batch_output_carried_init(
                    out_plan, spectra, slot, shape, live, k, sum, acc,
                ) {
                    Ok(()) => Some(batch_finish(acc, out, moves)),
                    Err(_) => None,
                };
            });
            done
        },
    )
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

#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn batch_accumulate_into(
    out: &mut [u64],
    made: &[u64],
    c: Coef,
    floor_k: usize,
    from: usize,
    fresh_k: &mut bool,
    flip_k: bool,
    top_k: &mut i64,
) {
    if core::mem::take(fresh_k) {
        out[floor_k..].fill(0);
    }
    // made[0] is the output's limb `at`: past its floor, or `skip` limbs under it.
    let (limbs, bit) = split_sh(c.sh);
    let at = from + limbs;
    let (skip, off) = (floor_k.saturating_sub(at), at.max(floor_k));
    let made = &made[..buf_len(made)];
    let made = &made[skip.min(made.len())..];
    let region = &mut out[off..];
    *top_k += match (c.neg != flip_k, bit) {
        (false, 0) => add_buf(region, made) as i64,
        (true, 0) => -(sub_buf(region, made) as i64),
        (false, _) => add_mul(region, made, 1 << bit) as i64,
        (true, _) => -(sub_mul(region, made, 1 << bit) as i64),
    };
}

#[inline(always)]
fn batch_finalize_outputs<const O: usize>(
    outputs: &mut [&mut [u64]; O],
    which: &[bool; O],
    floor: &[usize; O],
    fresh: &[bool; O],
    flip: &[bool; O],
    top: &[i64; O],
) -> [bool; O] {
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

// Extends `batch_direct` for `batch_terms`: prefers a whole-limb fresh output, then allows a
// bit-shifted fresh output when `from == 0` (peer outputs read before `shl_buf`).
#[inline(always)]
fn batch_direct_in_terms<const O: usize>(
    uses: &[Option<(Coef, usize)>; O],
    fresh: &[bool; O],
    from: usize,
) -> Option<usize> {
    batch_direct(uses, fresh, from).or_else(|| {
        if from == 0 {
            (0..O).find(|&k| fresh[k] && matches!(uses[k], Some((_, 0))))
        } else {
            None
        }
    })
}

trait BatchProdBuf {
    fn cap(&self) -> usize;
    fn ensure(&mut self, len: usize) -> &mut [u64];
}

#[cfg(feature = "std")]
struct DynProdBuf {
    cap: usize,
    guard: Option<DynScratch>,
}

#[cfg(feature = "std")]
impl BatchProdBuf for DynProdBuf {
    #[inline(always)]
    fn cap(&self) -> usize {
        self.cap
    }

    #[inline(always)]
    fn ensure(&mut self, len: usize) -> &mut [u64] {
        let cap = self.cap;
        let guard = self
            .guard
            .get_or_insert_with(|| DynScratch::acquire_for(cap));
        guard.get_init(len)
    }
}

struct StaticProdBuf<'a> {
    buf: &'a mut [MaybeUninit<u64>],
    inited: usize,
}

impl BatchProdBuf for StaticProdBuf<'_> {
    #[inline(always)]
    fn cap(&self) -> usize {
        self.buf.len()
    }

    #[inline(always)]
    fn ensure(&mut self, len: usize) -> &mut [u64] {
        if len > self.inited {
            init_zero(&mut self.buf[self.inited..len]);
            self.inited = len;
        }
        // SAFETY: `0..self.inited` is initialized and `len <= self.inited`.
        unsafe { assume_init_mut(&mut self.buf[..len]) }
    }
}

// The outputs `which` selects, term by term: each product once, made in the first output that
// can take it as its own limbs (batch_direct_in_terms) or in `prod`, and added into or taken from
// every other output that has it, at its shift. An output is two's complement under a signed top
// word until its last term, then a magnitude. Exact where every floor is 0.
//
// `floor[k]` is the limb output k is computed from (BatchWindows); its limbs under it are left
// alone. `product(a, b, from, buf)` gives x_a x_b from its limb `from` up, the lowest an output
// reads (buf those limbs, or prod's cap where that is less: a static product's cap), within a few
// units of that limb. A use that starts higher skips the limbs under its own floor.
fn batch_terms<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    which: &[bool; O],
    floor: &[usize; O],
    mut prod: impl BatchProdBuf,
    product: impl Fn(usize, usize, usize, &mut [u64]),
) -> [bool; O] {
    // An output whose first product went in under a minus sign holds its sum negated (`flip`),
    // which spares that product a pass: its later terms go in with their signs turned.
    let (mut top, mut fresh, mut flip) = ([0i64; O], *which, [false; O]);
    let prod_cap = prod.cap();
    batch_for_each_pair(live, which, |a, b| {
        let full = inputs[a].len() + inputs[b].len();
        let Some((uses, from)) = batch_uses(forms, (a, b), full, which, floor) else {
            return;
        };
        let len = (full - from).min(prod_cap);
        // Made in an output where its buffer has the product's limbs (an engine called alone
        // may be handed a limb less, the product's top limb being zero), at the output's
        // limb `at`.
        let direct = batch_direct_in_terms(&uses, &fresh, from).and_then(|k| {
            let (c, _) = uses[k]?;
            let (limbs, bit) = split_sh(c.sh);
            let at = from + limbs;
            (outputs[k].len() >= at + len).then_some((k, at, bit, c.neg))
        });
        match direct {
            Some((d, at, bit, neg)) => {
                let out = &mut *outputs[d];
                out[floor[d]..at].fill(0);
                out[at + len..].fill(0);
                product(a, b, from, &mut out[at..at + len]);
                (fresh[d], flip[d]) = (false, neg);
                // Peer outputs `k != d` read the unshifted product before any in-place `shl_buf`.
                for k in 0..O {
                    if k == d {
                        continue;
                    }
                    let Some((c, _)) = uses[k] else {
                        continue;
                    };
                    let [made, out] = outputs.get_disjoint_mut([d, k]).expect("two outputs");
                    batch_accumulate_into(
                        out,
                        &made[at..at + len],
                        c,
                        floor[k],
                        from,
                        &mut fresh[k],
                        flip[k],
                        &mut top[k],
                    );
                }
                if bit != 0 {
                    let end = (at + len + 1).min(outputs[d].len());
                    top[d] += shl_buf(&mut outputs[d][at..end], bit) as i64;
                }
            }
            None => {
                let buf = prod.ensure(len);
                product(a, b, from, buf);
                for k in 0..O {
                    let Some((c, _)) = uses[k] else {
                        continue;
                    };
                    batch_accumulate_into(
                        outputs[k],
                        buf,
                        c,
                        floor[k],
                        from,
                        &mut fresh[k],
                        flip[k],
                        &mut top[k],
                    );
                }
            }
        }
    });
    batch_finalize_outputs(outputs, which, floor, &fresh, &flip, &top)
}

// batch_terms on the dynamic products: where a batch a dynamic engine can't vouch for goes, and
// what redoes an output that fails a check. A product read from limb 0 is sqr_dyn's or mul_dyn's;
// one from higher is hi_sqr_dyn's or hi_mul_dyn's window and top limb (`hi_alg`).
#[cfg(feature = "std")]
fn batch_terms_dyn<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    which: &[bool; O],
    floor: &[usize; O],
) -> [bool; O] {
    let most = 2 * inputs.iter().map(|x| x.len()).max().unwrap_or(0);
    let prod = DynProdBuf {
        cap: most,
        guard: None,
    };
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
    batch_terms(inputs, forms, live, outputs, which, floor, prod, product)
}

// batch_terms on sqr_static and mul_static, a product made in its output or in a buffer of N
// limbs: where a batch the static engine can't run on its transforms goes. A product's limbs
// past N are zero for outputs within N, as it is no longer than the output it goes into.
fn batch_terms_static<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    live: &BatchLive<I, O>,
    outputs: &mut [&mut [u64]; O],
    which: &[bool; O],
) -> [bool; O] {
    let mut scratch = StaticScratch::<N>::new();
    let prod = StaticProdBuf {
        buf: scratch.get_uninit(N),
        inited: 0,
    };
    let product = |a: usize, b: usize, _: usize, prod: &mut [u64]| {
        let top = if a == b {
            sqr_static::<N>(inputs[a], prod)
        } else {
            mul_static::<N>(inputs[a], inputs[b], prod)
        };
        debug_assert_eq!(top, 0, "a product longer than N limbs");
    };
    batch_terms(inputs, forms, live, outputs, which, &[0; O], prod, product)
}

/// Dynamic batch entry: `outputs[k] = |forms[k](inputs)|`, returning each output's sign (`true` = negative).
/// Outputs >= [`batch_out_lens`] are exact; shorter buffers compute top windows within 1 ULP.
#[cfg(feature = "std")]
pub fn batch_mul_dyn<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> [bool; O] {
    batch_mul_dyn_impl(inputs, forms, outputs, None, None).map(|(neg, _)| neg)
}

// Runs `f` on the call's trimmed batch, or on its truncated exact sub-batch when outputs are windowed.
#[cfg(feature = "std")]
fn batch_with_windows<const I: usize, const O: usize, R>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
    f: impl FnOnce(
        &[&[u64]; I],
        &[Form<I>; O],
        &BatchLive<I, O>,
        &[usize; O],
        Option<(&[usize; O], &BatchWindows<I, O>)>,
    ) -> R,
) -> R {
    let given = inputs.map(|x| x.len());
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let cut = batch_call_cuts(&given, &live, forms, out_lens);
    if cut == [0; O] {
        return f(&inputs, forms, &live, &[0; O], None);
    }
    let (win, cut_inputs, cut_live) = batch_cut(&inputs, &live.lens, forms, &cut);
    f(
        &cut_inputs,
        &win.forms,
        &cut_live,
        &win.floor,
        Some((&cut, &win)),
    )
}

// batch_mul_dyn at explicit knobs with per-output route; `forced` routes multi-term components to FFT.
#[cfg(all(feature = "std", any(test, feature = "tune")))]
pub(crate) fn batch_mul_dyn_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
    forced: Option<BatchSplit<I>>,
    kn: &BatchKnobs,
) -> [(bool, BatchRoute); O] {
    batch_mul_dyn_impl(inputs, forms, outputs, forced, Some(kn))
}

#[cfg(feature = "std")]
fn batch_mul_dyn_impl<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    forced: Option<BatchSplit<I>>,
    kn: Option<&BatchKnobs>,
) -> [(bool, BatchRoute); O] {
    let out_lens = outputs.each_ref().map(|out| out.len());
    batch_with_windows(
        &inputs,
        forms,
        &out_lens,
        |ins, fms, live, floor, windowed| {
            let Some((cut, win)) = windowed else {
                return batch_run(ins, fms, live, floor, &mut outputs, forced, kn);
            };
            let cut_lens = live.out_lens();
            let sizes: [usize; O] =
                core::array::from_fn(|k| if cut[k] == 0 { 0 } else { cut_lens[k] });
            let mut guard = DynScratch::acquire_for(sizes.iter().sum());
            let mut scratch = guard.get_splits_init(sizes);
            let done = {
                let mut bufs = scratch.each_mut().into_iter().zip(outputs.each_mut());
                let mut work: [&mut [u64]; O] = core::array::from_fn(|k| {
                    let (scratch, out) = bufs.next().unwrap();
                    match cut[k] {
                        0 => &mut **out,
                        _ => &mut **scratch,
                    }
                });
                batch_run(ins, fms, live, floor, &mut work, forced, kn)
            };
            for k in (0..O).filter(|&k| cut[k] != 0) {
                let window = scratch[k].get(cut[k] - win.base[k]..).unwrap_or(&[]);
                let n = window.len().min(outputs[k].len());
                outputs[k][..n].copy_from_slice(&window[..n]);
                outputs[k][n..].fill(0);
            }
            done
        },
    )
}

// Truncated exact sub-batch for calls with windowed outputs (floor = cut - HI_MUL_GUARD_LIMBS).
#[cfg(feature = "std")]
pub(crate) struct BatchWindows<const I: usize, const O: usize> {
    pub(crate) drop: [usize; I],
    pub(crate) forms: [Form<I>; O],
    pub(crate) base: [usize; O],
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
    let win = BatchWindows::new(lens, forms, cut);
    let live = BatchLive::new(&win.forms, &core::array::from_fn(|i| lens[i] - win.drop[i]));
    let cut_inputs: [&[u64]; I] = core::array::from_fn(|i| &inputs[i][win.drop[i]..]);
    (win, cut_inputs, live)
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

fn batch_for_each_component<const I: usize, const O: usize>(
    live: &BatchLive<I, O>,
    mut f: impl FnMut([bool; O], usize, bool),
) {
    let group = batch_components(live);
    for c in 0..I {
        if let Some((member, first, single)) = batch_group(live, &group, c) {
            f(member, first, single);
        }
    }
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
    kn: Option<&BatchKnobs>,
) -> [(bool, BatchRoute); O] {
    let mut done = [(false, BatchRoute::Terms); O];
    for k in (0..O).filter(|&k| live.of(k).is_empty()) {
        outputs[k].fill(0);
    }
    batch_for_each_component(live, |member, first, single| {
        // One product in full: straight from the product's entry.
        if single && floor[first] == 0 {
            let neg = batch_single(
                inputs,
                live.of(first)[0].unpack(),
                outputs[first],
                mul_dyn,
                sqr_dyn,
            );
            done[first] = (neg, BatchRoute::Single);
            return;
        }
        let ran = live.with_only(&member, |part| {
            let pick = match (single, forced, kn) {
                (true, _, _) => BatchPick::Terms,
                (_, Some(split), _) => BatchPick::Fft(fft_shape(inputs, part, split)),
                (_, None, Some(kn)) => batch_pick(inputs, forms, &member, part, kn, floor),
                (_, None, None) => batch_pick_live(inputs, forms, &member, part, floor),
            };
            match pick {
                BatchPick::Terms => {
                    let route = if single {
                        BatchRoute::Single
                    } else {
                        BatchRoute::Terms
                    };
                    batch_terms_dyn(inputs, forms, part, outputs, &member, floor)
                        .map(|neg| (neg, route))
                }
                BatchPick::Ntt(ntt) => {
                    ntt_batch_dyn(inputs, part, outputs, &ntt, &ntt.ntt_tuning(part), false)
                        .map(|neg| (neg, BatchRoute::Ntt))
                }
                BatchPick::Fft(fft) | BatchPick::Apart(fft) => {
                    let route = if matches!(pick, BatchPick::Apart(_)) {
                        BatchRoute::Apart
                    } else {
                        BatchRoute::Fft
                    };
                    let t = fft_tuning(batch_fft_points(fft.digits));
                    fft_batch_checked(inputs, forms, part, outputs, &fft, route, &t, true)
                }
            }
        });
        for k in (0..O).filter(|&k| member[k]) {
            done[k] = ran[k];
        }
    });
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

fn batch_redo_outputs<const I: usize, const O: usize>(
    live: &BatchLive<I, O>,
    redo: &[bool; O],
    outputs: &mut [&mut [u64]; O],
    ran: &mut [(bool, BatchRoute); O],
    try_ntt: impl FnOnce(&BatchLive<I, O>, &mut [&mut [u64]; O]) -> Option<[bool; O]>,
    terms: impl FnOnce(&mut [&mut [u64]; O]) -> [bool; O],
) {
    if !redo.contains(&true) {
        return;
    }
    live.with_only(redo, |again| {
        let (signs, route) = match try_ntt(again, outputs) {
            Some(signs) => (signs, BatchRoute::NttRedo),
            None => (terms(outputs), BatchRoute::FftRedo),
        };
        for k in (0..O).filter(|&k| redo[k]) {
            note_reroute();
            ran[k] = (signs[k], route);
        }
    });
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
    batch_redo_outputs(
        live,
        &redo,
        outputs,
        &mut ran,
        |again, outs| {
            let ntt = ntt
                .then(|| ntt_shape(inputs, again, BatchSplit::Solved))
                .filter(|s| s.sound)?;
            let nt = ntt.ntt_tuning(again);
            Some(ntt_batch_dyn(inputs, again, outs, &ntt, &nt, false))
        },
        |outs| batch_terms_dyn(inputs, forms, live, outs, &redo, &[0; O]),
    );
    ran
}

#[cfg(feature = "std")]
fn fft_batch_mul_at_mode<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    gate: bool,
    t: Option<&FftTuning>,
    apart: bool,
) -> [(bool, BatchRoute); O] {
    let inputs = batch_trimmed(inputs, forms, &outputs);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let shape = if apart {
        fft_shape_apart(&batch_tops(&inputs, &live.lens), &live)
    } else {
        fft_shape(&inputs, &live, split)
    };
    if shape.digits == 0 || (gate && !shape.sound) {
        let signs = batch_terms_dyn(&inputs, forms, &live, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    let t = t
        .copied()
        .unwrap_or_else(|| fft_tuning(batch_fft_points(shape.digits)));
    let route = if apart {
        BatchRoute::Apart
    } else {
        BatchRoute::Fft
    };
    fft_batch_checked(
        &inputs,
        forms,
        &live,
        &mut outputs,
        &shape,
        route,
        &t,
        false,
    )
}

/// [`fft_batch_mul`] under a forced shift split, optional soundness gate, and optional explicit
/// [`bigbits_fft::Tuning`], returning each output's route beside its sign (for tests and tuner).
#[cfg(feature = "std")]
pub(crate) fn fft_batch_mul_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
    split: BatchSplit<I>,
    gate: bool,
    t: Option<&FftTuning>,
) -> [(bool, BatchRoute); O] {
    fft_batch_mul_at_mode(inputs, forms, outputs, split, gate, t, false)
}

/// [`fft_batch_apart`] alone with its redo, returning each output's route beside its sign.
#[cfg(all(feature = "std", any(test, feature = "tune")))]
pub(crate) fn fft_batch_apart_mul_at<const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
    t: Option<&FftTuning>,
) -> [(bool, BatchRoute); O] {
    fft_batch_mul_at_mode(inputs, forms, outputs, BatchSplit::Solved, true, t, true)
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

// Trims static batch inputs, verifies tight output lengths fit N, and builds `BatchLive`.
fn batch_static_prep<'a, const N: usize, const I: usize, const O: usize>(
    inputs: [&'a [u64]; I],
    forms: &[Form<I>; O],
    outputs: &[&mut [u64]; O],
) -> Result<([&'a [u64]; I], [usize; O], BatchLive<I, O>), CapacityError> {
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let out_lens = batch_tight_lens(&inputs, forms);
    let longest = out_lens.into_iter().max().unwrap_or(0);
    if longest > N {
        return Err(CapacityError { min_n: longest });
    }
    debug_assert!(
        out_lens.iter().zip(outputs).all(|(&n, out)| out.len() >= n),
        "outputs are not sized correctly"
    );
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    Ok((inputs, out_lens, live))
}

#[inline(always)]
fn batch_static_prepare_operands<'a, const N: usize, const I: usize, const O: usize>(
    inputs: &[&'a [u64]; I],
    live: &BatchLive<I, O>,
    shape: &BatchShape<I, O>,
    copies: &'a mut StaticScratch<N, I>,
) -> ([usize; I], [&'a [u64]; I]) {
    let (slot, _) = batch_slots(live);
    let mut left = copies.rows_uninit().into_iter();
    let bufs = batch_copy_lens(inputs, &slot, shape).map(|len| &mut left.next().unwrap()[..len]);
    let ys = batch_operands(inputs, bufs, &shape.pre);
    (slot, ys)
}

#[inline(always)]
fn batch_static_outputs_loop<const I: usize, const O: usize>(
    outputs: &mut [&mut [u64]; O],
    shape: &BatchShape<I, O>,
    out_lens: &[usize; O],
    mut f: impl FnMut(usize, &mut [u64], (u64, u8), usize),
) {
    for k in 0..O {
        let Some(base) = shape.base[k] else {
            continue;
        };
        // Past what its form can reach, an output is zero.
        let (out, tail) = outputs[k].split_at_mut(out_lens[k]);
        tail.fill(0);
        let moves = (base, shape.down[k]);
        let acc_len = batch_acc_len(out, moves);
        f(k, out, moves, acc_len);
    }
}

// Static FFT batch on stack scratch (`no_std`-clean, off-pool); unproven outputs reroute to NTT or terms.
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
        let mut copies = StaticScratch::<N, I>::new();
        let (slot, ys) = batch_static_prepare_operands(inputs, live, shape, &mut copies);
        let limbs: [usize; I] = core::array::from_fn(|i| ys[i].len());
        let plan_span = fft_batch_plan_span(shape.digits).expect("static span fits N");
        let weight = fft_batch_weight(shape, live, &limbs);
        if let Ok(table_len) = fft_limb::SpectrumPlan::table_len(plan_span, weight) {
            let (mut tables, mut sum) = (FftBatchTables::<N>::new(), FftBatchSpectrum::<N>::new());
            let mut stores: [FftBatchSpectrum<N>; I] = [const { FftBatchSpectrum::<N>::new() }; I];
            // On 16-bit digits `down <= 45 < 64`, so `batch_acc_len <= N + 2`.
            let mut acc = StaticScratch::<N, 1, 2>::new();
            let tables = init_zero(tables.get_uninit(table_len));
            let plan = fft_limb::SpectrumPlan::new_in(plan_span, weight, tables, t)
                .expect("table_len succeeded");
            let words = plan.spectrum_len();
            let mut spectra: [Option<fft_limb::Spectrum>; I] = core::array::from_fn(|_| None);
            for ((spec, store), i) in spectra.iter_mut().zip(&mut stores).zip(batch_read(&slot)) {
                *spec = Some(plan.forward(ys[i], init_zero(store.get_uninit(words))));
            }
            batch_static_outputs_loop(outputs, shape, out_lens, |k, out, moves, acc_len| {
                let sum = sum.get_uninit(words);
                let acc = acc.get_uninit(acc_len);
                match fft_batch_output_carried(&plan, &spectra, &slot, shape, live, k, sum, acc) {
                    Ok(acc) => ran[k] = (batch_finish(acc, out, moves), BatchRoute::Fft),
                    Err(_) => redo[k] = true,
                }
            });
        } else {
            for k in 0..O {
                if shape.base[k].is_some() {
                    redo[k] = true;
                }
            }
        }
    }
    batch_redo_outputs(
        live,
        &redo,
        outputs,
        &mut ran,
        |again, outs| {
            let ntt = ntt_redo
                .then(|| {
                    batch_shape_tops(
                        &NTT_DIGITS,
                        &batch_tops(inputs, &again.lens),
                        again,
                        BatchSplit::Solved,
                        N as u64,
                    )
                })
                .filter(|s| ntt_batch_static_runs::<N, I, O>(s))?;
            let nt = ntt_tuning_static();
            Some(ntt_batch_static::<N, I, O>(
                inputs, again, outs, &ntt, out_lens, &nt,
            ))
        },
        |outs| batch_terms_static::<N, I, O>(inputs, forms, live, outs, &redo),
    );
    ran
}

/// Static (`no_std`-clean) FFT batch engine on stack scratch, for inputs and outputs of at most `N` limbs.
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
    let (inputs, out_lens, live) = batch_static_prep::<N, I, O>(inputs, forms, &outputs)?;
    let shape = fft_shape_tops(
        &batch_tops(&inputs, &live.lens),
        &live,
        split,
        (4 * N) as u64,
    );
    if shape.digits == 0 || !shape.sound {
        let signs = batch_terms_static::<N, I, O>(&inputs, forms, &live, &mut outputs, &[true; O]);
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
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    batch_terms_dyn(&inputs, forms, &live, &mut outputs, &[true; O], &[0; O])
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
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    batch_terms_dyn(&inputs, forms, &live, &mut outputs, &[true; O], floor)
}

// NTT BATCH ENGINES (64-bit digits, signed two's-complement SpectrumPlan).

pub(crate) const NTT_BATCH_MAX_SIZE: u64 = SpectrumPlan::MAX_LEN64 as u64;
pub(crate) const NTT_BATCH_WIDEST: Bound = Bound::Signed(128 + NTT_COEF_ROOM.trailing_zeros());
const _: () = assert!(NTT_COEF_ROOM.is_power_of_two());

#[doc(hidden)]
pub fn ntt_batch_shape_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    ntt_shape(inputs, &BatchLive::new(forms, &inputs.map(buf_len)), split)
}

fn ntt_shape<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
    split: BatchSplit<I>,
) -> BatchShape<I, O> {
    batch_shape_tops(
        &NTT_DIGITS,
        &batch_tops(inputs, &live.lens),
        live,
        split,
        NTT_BATCH_MAX_SIZE,
    )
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

// Signed coefficient bound for the NTT plan (max output weighed sum * 2^128).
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
    let mut fused = plan.zeroed(sum);
    batch_fuse_terms!(
        fused,
        spectra,
        slot,
        shape,
        live,
        k,
        Sign::Plus,
        Sign::Minus
    );
    plan.invert(fused, lo, mid, hi)
        .expect("a plan on the CPU has no device to fault");
}

// Fused single-pass `i128` accumulation of signed 192-bit coefficients `(lo, mid, hi)` into
// two's-complement `acc` mod `B^acc.len()`. Each step's sum stays in `[-2, 3*B - 1]` with carry
// in `[-1, 2]`, so arithmetic `>> 64` carries exact signed floor division.
pub(crate) fn ntt_batch_accumulate<'a>(
    lo: &[u64],
    mid: &[u64],
    hi: &[u64],
    acc: &'a mut [MaybeUninit<u64>],
) -> &'a mut [u64] {
    let (r, m) = (lo.len(), acc.len());
    debug_assert!(mid.len() == r && hi.len() == r && m >= r);
    if r == 0 {
        return init_zero(acc);
    }
    let mut c = 0i128;
    let head = 3.min(m);
    for (j, slot) in acc[..head].iter_mut().enumerate() {
        let mut s = c;
        if j < r {
            s += lo[j] as i128;
        }
        if j >= 1 && j - 1 < r {
            s += mid[j - 1] as i128;
        }
        if j >= 2 && j - 2 < r {
            s += hi[j - 2] as i128;
        }
        slot.write(s as u64);
        c = s >> 64;
    }
    if r > 3 {
        for (slot, (((&l, &md), &h2), &h3)) in acc[3..r].iter_mut().zip(
            lo[3..r]
                .iter()
                .zip(&mid[2..r - 1])
                .zip(&hi[1..r - 2])
                .zip(&hi[..r - 3]),
        ) {
            let s = c + l as i128 + md as i128 + h2 as i128 - (h3 >> 63) as i128;
            slot.write(s as u64);
            c = s >> 64;
        }
    }
    let tail_from = r.max(head);
    let tail_to = (r + 3).min(m);
    for (j, slot) in acc[tail_from..tail_to].iter_mut().enumerate() {
        let j = tail_from + j;
        let mut s = c;
        if j >= 1 && j - 1 < r {
            s += mid[j - 1] as i128;
        }
        if j >= 2 && j - 2 < r {
            s += hi[j - 2] as i128;
        }
        if j >= 3 && j - 3 < r {
            s -= (hi[j - 3] >> 63) as i128;
        }
        slot.write(s as u64);
        c = s >> 64;
    }
    if let Some((first, rest)) = acc[tail_to..].split_first_mut() {
        first.write(c as u64);
        init_fill(rest, (c >> 64) as u64);
    }
    // SAFETY: every index in `0..head`, `head..r` (when `r > 3`), `tail_from..tail_to`, and
    // `tail_to..m` was written via `.write` or `init_fill`.
    unsafe { assume_init_mut(acc) }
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
    let max_need = (0..O)
        .filter_map(|k| {
            let base = shape.base[k]?;
            let acc_len = batch_acc_len(outputs[k], (base, shape.down[k]));
            let reach = span.min(acc_len);
            Some(3 * reach + acc_len)
        })
        .max()
        .unwrap_or(0);
    let mut guard = DynScratch::acquire_for(max_need);
    let mut negs = [false; O];
    for k in 0..O {
        let Some(base) = shape.base[k] else {
            continue;
        };
        let moves = (base, shape.down[k]);
        let acc_len = batch_acc_len(outputs[k], moves);
        let reach = span.min(acc_len);
        let [lo, mid, hi, acc] = guard.get_splits_init([reach, reach, reach, acc_len]);
        let mut fused = plan.zeroed(&mut dev_acc);
        batch_fuse_terms!(
            fused,
            spectra,
            slot,
            shape,
            live,
            k,
            Sign::Plus,
            Sign::Minus
        );
        if plan.invert(fused, lo, mid, hi).is_err() {
            return None;
        }
        // SAFETY: `ntt_batch_accumulate` writes initialized `u64` limbs to every element of `acc`.
        let acc = ntt_batch_accumulate(lo, mid, hi, unsafe { as_uninit_mut(acc) });
        negs[k] = batch_finish(acc, outputs[k], moves);
    }
    Some(negs)
}

// Dynamic NTT batch on shared SpectrumPlan (GPU when enabled and above threshold, else CPU).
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
    let copy_lens = batch_copy_lens(inputs, &slot, shape);
    let mut copies = DynScratch::acquire_for(copy_lens.iter().sum());
    let bufs = copies.get_splits_uninit(copy_lens);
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
            let plan =
                SpectrumPlan::cpu(span, bound, t).expect("a sound batch is within the NTT's reach");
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
            let mut store = DynScratch::acquire_for(used * words);
            let store = store.get_init(used * words);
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
                            guard.get_splits_init([words, reach, reach, reach, acc_len]);
                        let band = [&mut *lo, &mut *mid, &mut *hi];
                        ntt_batch_output(scoped, spectra, &slot, shape, live, k, sum, band);
                        // SAFETY: `ntt_batch_accumulate` writes initialized `u64` limbs to every element of `acc`.
                        let acc = ntt_batch_accumulate(lo, mid, hi, unsafe { as_uninit_mut(acc) });
                        *neg = batch_finish(acc, out, moves);
                    },
                );
            });
            negs
        }
    };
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
/// otherwise (`mul_dyn`, `sqr_dyn`).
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
        let signs = batch_terms_dyn(&inputs, forms, &live, &mut outputs, &[true; O], &[0; O]);
        return signs.map(|neg| (neg, BatchRoute::Terms));
    }
    batch_clear_empty(&mut outputs, &shape);
    let explicit = t.is_some();
    let t = t.copied().unwrap_or_else(|| shape.ntt_tuning(&live));
    ntt_batch_dyn(&inputs, &live, &mut outputs, &shape, &t, explicit)
        .map(|neg| (neg, BatchRoute::Ntt))
}

const NTT_BATCH_TABLE_ROWS: usize = SpectrumPlan::TABLE_SLOPE32 / 2;
const NTT_BATCH_SPECTRUM_ROWS: usize = SpectrumPlan::SPECTRUM_SLOPE32 / 2;
const _: () = {
    assert!(SpectrumPlan::TABLE_SLOPE32 % 2 == 0 && SpectrumPlan::SPECTRUM_SLOPE32 % 2 == 0);
};
pub(crate) type NttBatchTables<const N: usize> =
    StaticScratch<N, NTT_BATCH_TABLE_ROWS, { SpectrumPlan::TABLE_EXTRA32 }>;
pub(crate) type NttBatchSpectrum<const N: usize> =
    StaticScratch<N, NTT_BATCH_SPECTRUM_ROWS, { SpectrumPlan::SPECTRUM_EXTRA32 }>;

fn ntt_batch_static_runs<const N: usize, const I: usize, const O: usize>(
    shape: &BatchShape<I, O>,
) -> bool {
    const SPARE: usize = 2 + (3 * NTT_DIGITS.width as usize - 3) / 64;
    shape.digits != 0
        && shape.sound
        && N >= SPARE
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
    // A copy is within N: an input a term reads is no longer than the span, which is.
    let mut copies = StaticScratch::<N, I>::new();
    let (slot, ys) = batch_static_prepare_operands(inputs, live, shape, &mut copies);

    let span = shape.digits as usize;
    let bound = ntt_batch_bound(shape, live, &ys);
    let found = "ntt_batch_static_runs found a plan under a wider bound";
    let (table_len, words) = SpectrumPlan::lens32(span, bound).expect(found);

    let (mut tables, mut sum) = (NttBatchTables::<N>::new(), NttBatchSpectrum::<N>::new());
    let mut stores: [NttBatchSpectrum<N>; I] = [const { NttBatchSpectrum::<N>::new() }; I];
    // The working sum is up to four limbs longer than an output, which two rows hold from N = 4.
    let (mut band, mut acc) = (StaticScratch::<N, 3>::new(), StaticScratch::<N, 2>::new());
    let tables = init_zero(tables.get_uninit(table_len));
    let mut negs = [false; O];
    let plan = SpectrumPlan::cpu32_in(span, bound, tables, &ntt_off_pool(t)).expect(found);
    debug_assert_eq!(plan.spectrum_len(), words);
    let mut spectra: [Option<Spectrum>; I] = core::array::from_fn(|_| None);
    for ((spectrum, store), i) in spectra.iter_mut().zip(&mut stores).zip(batch_read(&slot)) {
        *spectrum = Some(plan.forward(ys[i], init_zero(store.get_uninit(words))));
    }
    batch_static_outputs_loop(outputs, shape, out_lens, |k, out, moves, acc_len| {
        let reach = span.min(acc_len);
        let sum = init_zero(sum.get_uninit(words));
        let [lo, mid, hi] = band.get_splits_uninit([reach; 3]);
        let (lo, mid, hi) = (init_zero(lo), init_zero(mid), init_zero(hi));
        let acc = acc.get_uninit(acc_len);
        let limbs = [&mut *lo, &mut *mid, &mut *hi];
        ntt_batch_output(&plan, &spectra, &slot, shape, live, k, sum, limbs);
        let acc = ntt_batch_accumulate(lo, mid, hi, acc);
        negs[k] = batch_finish(acc, out, moves);
    });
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
    let (inputs, out_lens, live) = batch_static_prep::<N, I, O>(inputs, forms, &outputs)?;
    let shape = batch_shape_tops(
        &NTT_DIGITS,
        &batch_tops(&inputs, &live.lens),
        &live,
        split,
        N as u64,
    );
    if !ntt_batch_static_runs::<N, I, O>(&shape) {
        let signs = batch_terms_static::<N, I, O>(&inputs, forms, &live, &mut outputs, &[true; O]);
        return Ok(signs.map(|neg| (neg, BatchRoute::Terms)));
    }
    batch_clear_empty(&mut outputs, &shape);
    let t = t.copied().unwrap_or_else(ntt_tuning_static);
    let signs = ntt_batch_static::<N, I, O>(&inputs, &live, &mut outputs, &shape, &out_lens, &t);
    Ok(signs.map(|neg| (neg, BatchRoute::Ntt)))
}

/// Static (`no_std`) batch pick network's inputs (`batch_static_pick.net`), in groups.
pub const BATCH_STATIC_NET_INPUTS: [&str; 14] = [
    "longest",
    "shortest",
    "mean", // size
    "inputs",
    "outputs",
    "terms",
    "products", // counts
    "fft_digits",
    "fft_octave",
    "fft_shifted", // fft
    "ntt_digits",
    "ntt_octave",
    "ntt_shifted", // ntt
    "shift",       // shift
];
pub const BATCH_STATIC_NET_GROUPS: [(&str, usize); 5] = [
    ("size", 3),
    ("counts", 4),
    ("fft", 3),
    ("ntt", 3),
    ("shift", 1),
];
pub(crate) const BATCH_STATIC_NET_IN: usize = dims::batch_static_pick::NET_IN;
pub(crate) const BATCH_STATIC_NET_HIDDEN: usize = dims::batch_static_pick::NET_HIDDEN;
pub(crate) const BATCH_STATIC_NET_OUT: usize = dims::batch_static_pick::NET_OUT;
const _: () = assert!(BATCH_STATIC_NET_INPUTS.len() == BATCH_STATIC_NET_IN);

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

// Unified component summary and candidate shapes shared by static and dynamic batch pickers.
struct BatchWays<const I: usize, const O: usize> {
    longest: usize,
    shortest: usize,
    mean: usize,
    used: usize,
    outs: usize,
    count: usize,
    products: usize,
    shift: u64,
    floored: bool,
    #[cfg(feature = "std")]
    terms: [f64; 4],
    fft: Option<(BatchShape<I, O>, BatchCounts)>,
    ntt: Option<(BatchShape<I, O>, BatchCounts)>,
    #[cfg(feature = "std")]
    apart: Option<(BatchShape<I, O>, usize, usize)>,
}

impl<const I: usize, const O: usize> BatchWays<I, O> {
    fn base(live: &BatchLive<I, O>) -> Self {
        let (mut read, mut count, mut outs, mut shift) = ([false; I], 0, 0, 0u64);
        for k in 0..O {
            let of = live.of(k);
            (count, outs) = (count + of.len(), outs + !of.is_empty() as usize);
            for t in of {
                (read[t.a as usize], read[t.b as usize], shift) = (true, true, shift.max(t.sh));
            }
        }
        let (mut longest, mut shortest, mut sum, mut used) = (0usize, usize::MAX, 0usize, 0usize);
        for i in (0..I).filter(|&i| read[i]) {
            let l = live.lens[i];
            (longest, shortest, sum, used) = (longest.max(l), shortest.min(l), sum + l, used + 1);
        }
        BatchWays {
            longest,
            shortest,
            mean: sum / used.max(1),
            used,
            outs,
            count,
            products: 0,
            shift,
            floored: false,
            #[cfg(feature = "std")]
            terms: [0.0; 4],
            fft: None,
            ntt: None,
            #[cfg(feature = "std")]
            apart: None,
        }
    }
}

fn batch_static_ways<const N: usize, const I: usize, const O: usize>(
    tops: &[u64; I],
    live: &BatchLive<I, O>,
    kn: &BatchStaticKnobs,
) -> BatchWays<I, O> {
    let mut ways = BatchWays::base(live);
    ways.floored = ways.longest <= kn.terms_to;
    if ways.floored {
        return ways;
    }
    ways.products = batch_pairs(live).1;
    let fft = fft_shape_tops(tops, live, BatchSplit::Solved, (4 * N) as u64);
    if fft.digits != 0 && fft.sound {
        ways.fft = Some((fft, BatchCounts::of(&fft, live, ways.used, &FFT_DIGITS)));
    }
    let ntt = batch_shape_tops(&NTT_DIGITS, tops, live, BatchSplit::Solved, N as u64);
    if ntt_batch_static_runs::<N, I, O>(&ntt) {
        ways.ntt = Some((ntt, BatchCounts::of(&ntt, live, ways.used, &NTT_DIGITS)));
    }
    ways
}

fn batch_static_net_inputs<const I: usize, const O: usize>(
    ways: &BatchWays<I, O>,
) -> [f32; BATCH_STATIC_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let mut x = [0.0f32; BATCH_STATIC_NET_IN];
    let size = |v: usize| plog2(v.max(1) as u64);
    x[0..3].copy_from_slice(&[size(ways.longest), size(ways.shortest), size(ways.mean)]);
    x[3..7].copy_from_slice(&[
        ways.used as f32,
        ways.outs as f32,
        ways.count as f32,
        ways.products as f32,
    ]);
    if let Some((fft, counts)) = &ways.fft {
        x[7..10].copy_from_slice(&[plog2(fft.digits), octave(fft.digits), counts.shifted as f32]);
    }
    if let Some((ntt, counts)) = &ways.ntt {
        x[10..13].copy_from_slice(&[plog2(ntt.digits), octave(ntt.digits), counts.shifted as f32]);
    }
    x[13] = plog2((ways.shift / 64) + 1);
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
    let x = batch_static_net_inputs(&ways);
    let can = [true, ways.fft.is_some(), ways.ntt.is_some()];
    match (
        crate::utils::net::pick::<
            BATCH_STATIC_NET_IN,
            BATCH_STATIC_NET_HIDDEN,
            BATCH_STATIC_NET_OUT,
            3,
        >(kn.net, &x, can),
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

/// Static batch entry in stack buffers of `N` limbs (`no_std`-clean).
pub fn batch_mul_static<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
) -> Result<[bool; O], CapacityError> {
    let done = batch_mul_static_impl::<N, I, O>(inputs, forms, outputs, None)?;
    Ok(done.map(|(neg, _)| neg))
}

// batch_mul_static at explicit knobs, with each output's route beside its sign.
#[cfg(any(test, feature = "tune"))]
pub(crate) fn batch_mul_static_at<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    outputs: [&mut [u64]; O],
    kn: &BatchStaticKnobs,
) -> Result<[(bool, BatchRoute); O], CapacityError> {
    batch_mul_static_impl::<N, I, O>(inputs, forms, outputs, Some(kn))
}

fn batch_static_pick_live<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
) -> BatchStaticPick<I, O> {
    let ways = BatchWays::base(live);
    if ways.longest <= k::batch::static_terms_to() {
        return BatchStaticPick::Terms;
    }
    batch_static_pick_live_slow::<N, I, O>(inputs, live)
}

#[inline(never)]
fn batch_static_pick_live_slow<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    live: &BatchLive<I, O>,
) -> BatchStaticPick<I, O> {
    let kn = BatchStaticKnobs {
        terms_to: 0,
        net: k::batch_static_pick::net(),
    };
    batch_static_pick::<N, I, O>(inputs, live, &kn)
}

fn batch_mul_static_impl<const N: usize, const I: usize, const O: usize>(
    inputs: [&[u64]; I],
    forms: &[Form<I>; O],
    mut outputs: [&mut [u64]; O],
    kn: Option<&BatchStaticKnobs>,
) -> Result<[(bool, BatchRoute); O], CapacityError> {
    let (inputs, out_lens, live) = batch_static_prep::<N, I, O>(inputs, forms, &outputs)?;
    let mut done = [(false, BatchRoute::Terms); O];
    for k in (0..O).filter(|&k| live.of(k).is_empty()) {
        outputs[k].fill(0);
    }
    batch_for_each_component(&live, |member, first, single| {
        if single {
            let (term, mul, sqr) = (live.of(first)[0].unpack(), mul_static::<N>, sqr_static::<N>);
            let neg = batch_single(&inputs, term, outputs[first], mul, sqr);
            done[first] = (neg, BatchRoute::Single);
            return;
        }
        let ran = live.with_only(&member, |part| {
            let pick = match kn {
                Some(kn) => batch_static_pick::<N, I, O>(&inputs, part, kn),
                None => batch_static_pick_live::<N, I, O>(&inputs, part),
            };
            match pick {
                BatchStaticPick::Fft(shape) => {
                    let t = fft_tuning_static();
                    fft_batch_static::<N, I, O>(
                        &inputs,
                        forms,
                        part,
                        &mut outputs,
                        &shape,
                        &out_lens,
                        &t,
                        true,
                    )
                }
                BatchStaticPick::Ntt(shape) => {
                    let t = ntt_tuning_static();
                    ntt_batch_static::<N, I, O>(&inputs, part, &mut outputs, &shape, &out_lens, &t)
                        .map(|neg| (neg, BatchRoute::Ntt))
                }
                BatchStaticPick::Terms => {
                    batch_terms_static::<N, I, O>(&inputs, forms, part, &mut outputs, &member)
                        .map(|neg| (neg, BatchRoute::Terms))
                }
            }
        });
        for k in (0..O).filter(|&k| member[k]) {
            done[k] = ran[k];
        }
    });
    Ok(done)
}

#[cfg(feature = "tune")]
#[derive(Debug, Clone)]
pub(crate) struct BatchStaticFacts {
    pub x: Vec<f32>,
    pub can: [bool; 3],
    pub floored: bool,
    pub longest: usize,
}

#[cfg(feature = "tune")]
impl BatchStaticFacts {
    pub fn net_pick(&self, net: &[f32]) -> usize {
        let x: [f32; BATCH_STATIC_NET_IN] =
            self.x.as_slice().try_into().expect("static batch inputs");
        crate::utils::net::pick::<
            BATCH_STATIC_NET_IN,
            BATCH_STATIC_NET_HIDDEN,
            BATCH_STATIC_NET_OUT,
            3,
        >(net, &x, self.can)
    }
}

#[cfg(feature = "tune")]
pub(crate) fn batch_static_facts_at<const N: usize, const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    kn: &BatchStaticKnobs,
) -> Vec<BatchStaticFacts> {
    let inputs = inputs.map(|x| &x[..buf_len(x)]);
    let live = BatchLive::new(forms, &inputs.map(|x| x.len()));
    let mut all = Vec::new();
    batch_for_each_component(&live, |member, _, single| {
        if single {
            return;
        }
        live.with_only(&member, |part| {
            let ways = batch_static_ways::<N, I, O>(&batch_tops(&inputs, &part.lens), part, kn);
            let x = if ways.floored {
                Vec::new()
            } else {
                batch_static_net_inputs(&ways).to_vec()
            };
            all.push(BatchStaticFacts {
                x,
                can: [true, ways.fft.is_some(), ways.ntt.is_some()],
                floored: ways.floored,
                longest: ways.longest,
            });
        });
    });
    all
}

/// Everything the dynamic batch dispatcher reads, once a call: the high products' window
/// cutoffs (a guarded product's guard limbs are term by term's passes), its engines' calm pool
/// ceilings, its floors and its 4-way network.
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy)]
pub struct BatchKnobs<'a> {
    /// `mul_floors.dyn_partial_mul` and `mul_floors.dyn_partial_sqr`: a window past it is a guarded product.
    pub partial: (usize, usize),
    /// The engines' calm ceilings: `fft_calm_points()` (complex points) and `ntt_calm()`
    /// (coefficients) below which neither engine reaches rayon's pool.
    pub par: (usize, usize),
    /// `ntt.device_from` (product GPU threshold checked by `ntt_tuning` and term-by-term products).
    pub gpu_from: Option<usize>,
    /// `ntt.device_spec_from` (spectrum GPU threshold checked by `ntt_batch_dyn`).
    pub gpu_spec_from: Option<usize>,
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

#[cfg(feature = "std")]
impl BatchKnobs<'static> {
    pub fn read() -> Self {
        let ntt = NttKnobs::read();
        BatchKnobs {
            partial: (
                k::mul_floors::dyn_partial_mul(),
                k::mul_floors::dyn_partial_sqr(),
            ),
            par: (fft_calm_points(), ntt.calm()),
            gpu_from: ntt.gpu_product_from(),
            gpu_spec_from: ntt.gpu_spec_from(),
            terms_to: k::batch::terms_to(),
            sparse_to: k::batch::sparse_to(),
            net: k::batch_pick::net(),
        }
    }
}

#[cfg(feature = "std")]
impl BatchKnobs<'_> {
    // Term-by-term work counts: [whole-limb pass limbs, bit-shifted + guard limbs, products, active].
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

    fn guards(&self, square: bool, (la, lb): (usize, usize), from: usize) -> f64 {
        if from == 0 {
            return 0.0;
        }
        let (l, s) = (la.max(lb), la.min(lb));
        let full = l + s - 1;
        let window = full.saturating_sub(from);
        let cut = if square {
            self.partial.1
        } else {
            self.partial.0
        };
        if hi_alg(full, window, cut) != HiAlg::Guarded {
            return 0.0;
        }
        let (lc, sc) = (l.min(window), s.min(window));
        ((l - lc).min(HI_MUL_GUARD_LIMBS) * sc + (s - sc).min(HI_MUL_GUARD_LIMBS) * lc) as f64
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

/// Dynamic dispatcher choice for a multi-product component (`Apart`: per-product inverse FFTs).
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BatchPick<const I: usize, const O: usize> {
    Terms,
    Fft(BatchShape<I, O>),
    Ntt(BatchShape<I, O>),
    Apart(BatchShape<I, O>),
}

/// Dynamic batch dispatcher choice at explicit knobs (invariant 6); shorter `out_lens` pick on the cut batch.
#[cfg(feature = "std")]
pub fn batch_pick_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
    kn: &BatchKnobs,
) -> BatchPick<I, O> {
    batch_with_windows(inputs, forms, out_lens, |ins, fms, live, floor, _| {
        batch_pick(ins, fms, &[true; O], live, kn, floor)
    })
}

/// True when a component goes term-by-term unpriced under explicit `(terms_to, sparse_to)` floors.
pub fn batch_terms_at(
    longest: usize,
    terms: usize,
    transforms: usize,
    (terms_to, sparse_to): (usize, usize),
) -> bool {
    (terms <= transforms && longest <= terms_to)
        || (2 * terms <= transforms && longest <= sparse_to)
}

#[cfg(feature = "std")]
fn batch_pick_live<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    floor: &[usize; O],
) -> BatchPick<I, O> {
    let ways = BatchWays::base(live);
    if batch_terms_at(
        ways.longest,
        ways.count,
        ways.used + ways.outs,
        (k::batch::terms_to(), k::batch::sparse_to()),
    ) {
        return BatchPick::Terms;
    }
    batch_pick_live_slow(inputs, forms, which, live, ways, floor)
}

#[cfg(feature = "std")]
#[inline(never)]
fn batch_pick_live_slow<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    mut ways: BatchWays<I, O>,
    floor: &[usize; O],
) -> BatchPick<I, O> {
    let kn = BatchKnobs::read();
    let tops = batch_tops(inputs, &live.lens);
    batch_ways_fill(&tops, forms, which, live, &kn, floor, &mut ways);
    batch_pick_from_ways(&ways, floor, &kn)
}

#[cfg(feature = "std")]
fn batch_pick_from_ways<const I: usize, const O: usize>(
    ways: &BatchWays<I, O>,
    floor: &[usize; O],
    kn: &BatchKnobs,
) -> BatchPick<I, O> {
    let x = batch_net_inputs(ways, floor, kn, pool_width);
    let can = [
        true,
        ways.fft.is_some(),
        ways.ntt.is_some(),
        ways.apart.is_some(),
    ];
    match (
        crate::utils::net::pick::<BATCH_NET_IN, BATCH_NET_HIDDEN, BATCH_NET_OUT, 4>(
            kn.net, &x, can,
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
    batch_pick_from_ways(&ways, floor, kn)
}

#[cfg(feature = "std")]
fn batch_ways_fill<const I: usize, const O: usize>(
    tops: &[u64; I],
    forms: &[Form<I>; O],
    which: &[bool; O],
    live: &BatchLive<I, O>,
    kn: &BatchKnobs,
    floor: &[usize; O],
    ways: &mut BatchWays<I, O>,
) {
    ways.terms = kn.terms_counts_of(forms, &live.lens, which, floor);
    let fft = fft_shape_tops(tops, live, BatchSplit::Solved, FFT_BATCH_MAX_DIGITS);
    if fft.sound {
        ways.fft = Some((fft, BatchCounts::of(&fft, live, ways.used, &FFT_DIGITS)));
    }
    let ntt = batch_shape_tops(
        &NTT_DIGITS,
        tops,
        live,
        BatchSplit::Solved,
        NTT_BATCH_MAX_SIZE,
    );
    if ntt.sound {
        ways.ntt = Some((ntt, BatchCounts::of(&ntt, live, ways.used, &NTT_DIGITS)));
    }
    if ways.count > ways.outs && (0..O).all(|k| !which[k] || floor[k] == 0) {
        let apart = fft_shape_apart(tops, live);
        if apart.sound {
            let (_, made, limbs) = batch_pairs(live);
            ways.apart = Some((apart, made, limbs));
        }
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
    let mut ways = BatchWays::base(live);
    ways.floored = batch_terms_at(
        ways.longest,
        ways.count,
        ways.used + ways.outs,
        (kn.terms_to, kn.sparse_to),
    );
    if ways.floored {
        return ways;
    }
    batch_ways_fill(tops, forms, which, live, kn, floor, &mut ways);
    ways
}

/// The dynamic batch's 4-way pick network's inputs (`batch_pick.net`), in groups.
#[cfg(feature = "std")]
pub const BATCH_NET_INPUTS: [&str; 23] = [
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
    ("ntt", 3),
    ("apart", 3),
    ("window", 2),
    ("shift", 1),
    ("pool", 1),
];
#[cfg(feature = "std")]
const BATCH_NET_IN: usize = dims::batch_pick::NET_IN;
#[cfg(feature = "std")]
const BATCH_NET_HIDDEN: usize = dims::batch_pick::NET_HIDDEN;
#[cfg(feature = "std")]
const BATCH_NET_OUT: usize = dims::batch_pick::NET_OUT;
#[cfg(feature = "std")]
const _: () = assert!(BATCH_NET_INPUTS.len() == BATCH_NET_IN);

// Whether any way of the component can reach rayon's pool or GPU offload: FFT complex points past
// `fft_calm_points()`, NTT work (`digits * max(used + outs, 3) / 3`) past `ntt_calm()` or
// `gpu_from`, NTT span (`digits`) past `gpu_spec_from`, or term-by-term products past `mul_net_pool`.
// Only then is the pool width queried, so small batches never initialize rayon's global pool.
#[cfg(feature = "std")]
fn batch_net_pool<const I: usize, const O: usize>(ways: &BatchWays<I, O>, kn: &BatchKnobs) -> bool {
    let fft_par = ways
        .fft
        .as_ref()
        .is_some_and(|(s, _)| batch_fft_points(s.digits) >= kn.par.0);
    let ntt_par = ways.ntt.as_ref().is_some_and(|(s, c)| {
        let work = batch_ntt_work(s.digits, c.used, c.outs);
        work > kn.par.1
            || kn.gpu_from.is_some_and(|from| work >= from)
            || kn
                .gpu_spec_from
                .is_some_and(|from| (s.digits as usize) >= from)
    });
    let apart_par = ways
        .apart
        .as_ref()
        .is_some_and(|(s, _, _)| batch_fft_points(s.digits) >= kn.par.0);
    let term_fft = mul_fft_points(ways.longest, ways.longest);
    let term_ntt = mul_ntt_coefs(ways.longest, ways.longest);
    fft_par
        || ntt_par
        || apart_par
        || term_fft >= kn.par.0
        || term_ntt > kn.par.1
        || kn.gpu_from.is_some_and(|from| term_ntt >= from)
}

#[cfg(feature = "std")]
fn batch_net_inputs<const I: usize, const O: usize>(
    ways: &BatchWays<I, O>,
    floor: &[usize; O],
    kn: &BatchKnobs,
    threads: impl FnOnce() -> usize,
) -> [f32; BATCH_NET_IN] {
    use crate::utils::net::{octave, plog2};
    let mut x = [0.0f32; BATCH_NET_IN];
    let size = |v: usize| plog2(v.max(1) as u64);
    let more = |v: f64| plog2(v as u64 + 1);
    x[0..3].copy_from_slice(&[size(ways.longest), size(ways.shortest), size(ways.mean)]);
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
        x[13..16].copy_from_slice(&[plog2(ntt.digits), octave(ntt.digits), counts.shifted as f32]);
    }
    if let Some((apart, _, _)) = &ways.apart {
        x[16..19].copy_from_slice(&[1.0, plog2(apart.digits), octave(apart.digits)]);
    }
    let low = floor.iter().copied().max().unwrap_or(0);
    x[19..22].copy_from_slice(&[
        (low > 0) as u8 as f32,
        more(low as f64),
        more(ways.shift as f64 / 64.0),
    ]);
    x[BATCH_NET_IN - 1] = if batch_net_pool(ways, kn) {
        plog2(threads() as u64)
    } else {
        0.0
    };
    x
}

/// Dynamic batch component facts for tuner training and tests.
#[cfg(all(feature = "std", any(test, feature = "tune")))]
#[derive(Debug, Clone)]
pub(crate) struct BatchFacts {
    pub x: Vec<f32>,
    pub pool: bool,
    pub can: [bool; 4],
    pub floored: bool,
    pub longest: usize,
}

#[cfg(all(feature = "std", any(test, feature = "tune")))]
impl BatchFacts {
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

#[cfg(all(feature = "std", any(test, feature = "tune")))]
pub(crate) fn batch_facts_at<const I: usize, const O: usize>(
    inputs: &[&[u64]; I],
    forms: &[Form<I>; O],
    out_lens: &[usize; O],
    kn: &BatchKnobs,
) -> Vec<BatchFacts> {
    batch_with_windows(inputs, forms, out_lens, |ins, fms, live, floor, _| {
        let mut all = Vec::new();
        batch_for_each_component(live, |member, _, single| {
            if single {
                return;
            }
            live.with_only(&member, |part| {
                let ways = batch_ways(&batch_tops(ins, &part.lens), fms, &member, part, kn, floor);
                let x = if ways.floored {
                    Vec::new()
                } else {
                    batch_net_inputs(&ways, floor, kn, || 1).to_vec()
                };
                all.push(BatchFacts {
                    x,
                    pool: !ways.floored && batch_net_pool(&ways, kn),
                    can: [
                        true,
                        ways.fft.is_some(),
                        ways.ntt.is_some(),
                        ways.apart.is_some(),
                    ],
                    floored: ways.floored,
                    longest: ways.longest,
                });
            });
        });
        all
    })
}
