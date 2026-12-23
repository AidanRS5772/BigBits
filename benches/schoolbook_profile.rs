//! Schoolbook multiplication and linear-pass timing, oracle, and profiling harness.
//!
//!   schoolbook_profile time [FILTER]       min, median, max ns, est cycles, and cyc/l (or cyc/l^2)
//!   schoolbook_profile check [FILTER]      verify every case against an independent 32-bit oracle
//!   schoolbook_profile loop CASE SECONDS   run one case in a loop for a sampling profiler
//!   schoolbook_profile list                list all benchmark cases
//!
//! Standard buffers sit 1 KiB into dedicated 16 KiB pages to avoid Apple Silicon's 31-cycle
//! 16 KiB page-cross penalty; `pagecross/*` cases deliberately straddle a 16 KiB boundary.

use big_bits::utils::div::div_buf_body;
use big_bits::utils::mul::{
    dyn_mid_dispatch, hi_mul_buf, hi_mul_dyn, hi_sqr_buf, hi_sqr_dyn, mid_mul_buf, mid_mul_dyn,
    mul_add_prim, mul_buf, mul_dyn, mul_elem, mul_prim2, sqr_buf, sqr_dyn, MidPick,
};
use big_bits::utils::utils::{
    add_buf, add_mul, add_mul_limb, add_shl1_buf, avg_buf, cmp_buf, eq_buf, fmath, fold_mod_bnm1,
    shl_buf, shr_buf, sub_buf, sub_mul, sub_mul_limb, twos_comp,
};
use std::{cmp::Ordering, env, hint::black_box, time::Instant};

const PAGE_BYTES: usize = 16 * 1024;
const PAGE_LIMBS: usize = PAGE_BYTES / 8;

#[derive(Clone, Copy)]
enum Alg {
    LinAdd,
    LinSub,
    LinPrim,
    LinPrim2,
    LinCol,
    MulBuf,
    MulDyn,
    SqrBuf,
    SqrDyn,
    MidBuf,
    MidDyn,
    HiBuf,
    HiDyn,
    HiSqrBuf,
    HiSqrDyn,
    DivKnuth,
    UtilsFoldBnm1,
    UtilsTwosComp {
        trailing_zeros: bool,
    },
    UtilsAddBuf1,
    UtilsSubBuf1,
    UtilsAddMulD {
        d: u64,
    },
    UtilsSubMulD1,
    UtilsCmpUnequal,
    UtilsEqUnequal,
    UtilsFmathSqrt,
    UtilsAddShl1,
    UtilsAddShl1Ref,
    UtilsAvg,
    UtilsAvgRef,
    Drawn {
        lo: usize,
        hi: usize,
        sorted: bool,
        sqr: bool,
    },
}

#[derive(Clone)]
struct Case {
    name: String,
    alg: Alg,
    l: usize,
    s: usize,
    page_cross: bool,
}

fn cases() -> Vec<Case> {
    let mut v = Vec::new();
    let mut add = |name: String, alg: Alg, l: usize, s: usize, page_cross: bool| {
        v.push(Case {
            name,
            alg,
            l,
            s,
            page_cross,
        });
    };

    for &n in &[1, 2, 3, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256, 512] {
        for (p, a, s) in [
            ("add", Alg::LinAdd, 1),
            ("sub", Alg::LinSub, 1),
            ("prim", Alg::LinPrim, 1),
            ("prim2", Alg::LinPrim2, 2),
            ("col", Alg::LinCol, n),
        ] {
            add(format!("lin/{p}/{n}"), a, n, s, false);
        }
    }

    for &n in &[
        2, 3, 4, 6, 8, 10, 12, 16, 20, 24, 28, 32, 40, 48, 56, 64, 80, 96, 112,
    ] {
        for (p, a) in [
            ("mul_buf", Alg::MulBuf),
            ("mul_dyn", Alg::MulDyn),
            ("sqr_buf", Alg::SqrBuf),
            ("sqr_dyn", Alg::SqrDyn),
            ("mid_buf", Alg::MidBuf),
            ("mid_dyn", Alg::MidDyn),
            ("hi_buf", Alg::HiBuf),
            ("hi_dyn", Alg::HiDyn),
            ("hisqr_buf", Alg::HiSqrBuf),
            ("hisqr_dyn", Alg::HiSqrDyn),
        ] {
            add(format!("{p}/{n}"), a, n, n, false);
        }
    }

    for &(l, s) in &[
        (48, 4),
        (48, 8),
        (48, 12),
        (48, 16),
        (48, 24),
        (96, 12),
        (96, 24),
        (96, 48),
        (256, 16),
        (256, 32),
        (256, 64),
        (256, 96),
        (384, 64),
        (512, 96),
    ] {
        add(format!("unbal/mul_buf/{l}x{s}"), Alg::MulBuf, l, s, false);
        add(format!("unbal/mul_dyn/{l}x{s}"), Alg::MulDyn, l, s, false);
    }

    for &(l, s) in &[(16, 1), (64, 1), (256, 1), (16, 2), (64, 2), (256, 2)] {
        add(format!("thin/mul_buf/{l}x{s}"), Alg::MulBuf, l, s, false);
        add(format!("thin/mul_dyn/{l}x{s}"), Alg::MulDyn, l, s, false);
    }

    for &(lo, hi, sqr) in &[
        (4, 16, false),
        (17, 32, false),
        (33, 64, false),
        (65, 96, false),
        (4, 28, true),
        (29, 64, true),
    ] {
        let kind = if sqr { "sqr" } else { "mul" };
        for sorted in [false, true] {
            let dir = if sorted { "drawn_sorted" } else { "drawn" };
            add(
                format!("{dir}/{kind}_{lo}_{hi}"),
                Alg::Drawn {
                    lo,
                    hi,
                    sorted,
                    sqr,
                },
                hi,
                hi,
                false,
            );
        }
    }

    for &d in &[8, 16, 32, 48] {
        add(
            format!("div/knuth/{}x{d}", 2 * d),
            Alg::DivKnuth,
            2 * d,
            d,
            false,
        );
    }

    for &n in &[32, 64] {
        add(format!("pagecross/mul_buf/{n}"), Alg::MulBuf, n, n, true);
        add(format!("pagecross/sqr_buf/{n}"), Alg::SqrBuf, n, n, true);
    }

    for &(m, len) in &[(8, 16), (32, 48), (32, 64), (128, 256), (512, 1024)] {
        add(
            format!("utils/fold_bnm1/{m}x{len}"),
            Alg::UtilsFoldBnm1,
            len,
            m,
            false,
        );
    }
    for &n in &[8, 32, 128, 512] {
        add(
            format!("utils/twos_comp_tz/{n}"),
            Alg::UtilsTwosComp {
                trailing_zeros: true,
            },
            n,
            1,
            false,
        );
        add(
            format!("utils/twos_comp_nz/{n}"),
            Alg::UtilsTwosComp {
                trailing_zeros: false,
            },
            n,
            1,
            false,
        );
    }
    for &n in &[4, 16, 64] {
        add(
            format!("utils/add_buf_1/{n}"),
            Alg::UtilsAddBuf1,
            n,
            1,
            false,
        );
        add(
            format!("utils/sub_buf_1/{n}"),
            Alg::UtilsSubBuf1,
            n,
            1,
            false,
        );
    }
    for &n in &[8, 32, 128] {
        add(
            format!("utils/add_mul_d0/{n}"),
            Alg::UtilsAddMulD { d: 0 },
            n,
            n,
            false,
        );
        add(
            format!("utils/add_mul_d1/{n}"),
            Alg::UtilsAddMulD { d: 1 },
            n,
            n,
            false,
        );
        add(
            format!("utils/sub_mul_d1/{n}"),
            Alg::UtilsSubMulD1,
            n,
            n,
            false,
        );
    }
    for &n in &[16, 64, 256] {
        add(
            format!("utils/cmp_buf_unequal/{n}"),
            Alg::UtilsCmpUnequal,
            n + 16,
            n,
            false,
        );
        add(
            format!("utils/eq_buf_unequal/{n}"),
            Alg::UtilsEqUnequal,
            n + 16,
            n,
            false,
        );
    }
    add(
        "utils/fmath_sqrt/64".into(),
        Alg::UtilsFmathSqrt,
        64,
        1,
        false,
    );
    for &n in &[5, 6, 7, 9, 13, 14, 15] {
        add(format!("utils/sub_tail/{n}"), Alg::LinSub, n, 1, false);
    }
    for &n in &[4, 8, 16, 32, 64, 256, 1024] {
        add(
            format!("utils/add_shl1/{n}"),
            Alg::UtilsAddShl1,
            n,
            n,
            false,
        );
        add(
            format!("utils/add_shl1_ref/{n}"),
            Alg::UtilsAddShl1Ref,
            n,
            n,
            false,
        );
        add(format!("utils/avg/{n}"), Alg::UtilsAvg, n, n, false);
        add(format!("utils/avg_ref/{n}"), Alg::UtilsAvgRef, n, n, false);
    }

    v
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    fn fill(&mut self, dst: &mut [u64]) {
        for x in dst.iter_mut() {
            *x = self.next();
        }
        if let Some(last) = dst.last_mut() {
            *last |= 1;
        }
    }
}

struct PlacedBuf {
    raw: Vec<u64>,
    offset: usize,
    len: usize,
}

impl PlacedBuf {
    fn new(len: usize, page_cross: bool) -> Self {
        let raw = vec![0u64; len + 2 * PAGE_LIMBS + 256];
        let rem = (raw.as_ptr() as usize) % PAGE_BYTES;
        let to_page = ((PAGE_BYTES - rem) % PAGE_BYTES) / 8;
        let offset = if page_cross {
            to_page + PAGE_LIMBS - (len / 2).min(PAGE_LIMBS - 1)
        } else {
            to_page + 128
        };
        assert!(offset + len <= raw.len());
        Self { raw, offset, len }
    }

    fn as_slice(&self) -> &[u64] {
        &self.raw[self.offset..self.offset + self.len]
    }

    fn as_mut_slice(&mut self) -> &mut [u64] {
        &mut self.raw[self.offset..self.offset + self.len]
    }
}

// Independent 32-bit-digit schoolbook oracle (zero shared code with BigBits).
fn oracle_mul(a: &[u64], b: &[u64]) -> Vec<u64> {
    if a.is_empty() || b.is_empty() {
        return Vec::new();
    }
    let to_u32 = |s: &[u64]| -> Vec<u32> {
        s.iter()
            .flat_map(|&x| [x as u32, (x >> 32) as u32])
            .collect()
    };
    let (a32, b32) = (to_u32(a), to_u32(b));
    let mut c32 = vec![0u32; a32.len() + b32.len()];
    for (i, &av) in a32.iter().enumerate() {
        let mut carry = 0u64;
        for (j, &bv) in b32.iter().enumerate() {
            let sum = c32[i + j] as u64 + av as u64 * bv as u64 + carry;
            c32[i + j] = sum as u32;
            carry = sum >> 32;
        }
        c32[i + b32.len()] = carry as u32;
    }
    c32.chunks_exact(2)
        .map(|p| p[0] as u64 | ((p[1] as u64) << 32))
        .collect()
}

fn oracle_add_term(dst: &mut Vec<u64>, pos: usize, mut val: u128) {
    let mut i = pos;
    while val != 0 {
        if i >= dst.len() {
            dst.resize(i + 1, 0);
        }
        let s = dst[i] as u128 + (val & u64::MAX as u128);
        dst[i] = s as u64;
        val = (val >> 64) + (s >> 64);
        i += 1;
    }
}

fn oracle_add(a: &[u64], b: &[u64]) -> Vec<u64> {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n + 1);
    let mut c = 0u128;
    for i in 0..n {
        let s = *a.get(i).unwrap_or(&0) as u128 + *b.get(i).unwrap_or(&0) as u128 + c;
        out.push(s as u64);
        c = s >> 64;
    }
    if c != 0 {
        out.push(c as u64);
    }
    out
}

fn oracle_sub(a: &[u64], b: &[u64]) -> (Vec<u64>, bool) {
    let n = a.len().max(b.len());
    let mut out = Vec::with_capacity(n);
    let mut borrow = 0i128;
    for i in 0..n {
        let d = *a.get(i).unwrap_or(&0) as i128 - *b.get(i).unwrap_or(&0) as i128 - borrow;
        if d < 0 {
            out.push((d + (1i128 << 64)) as u64);
            borrow = 1;
        } else {
            out.push(d as u64);
            borrow = 0;
        }
    }
    (out, borrow != 0)
}

fn oracle_cmp(a: &[u64], b: &[u64]) -> Ordering {
    for i in (0..a.len().max(b.len())).rev() {
        let (av, bv) = (*a.get(i).unwrap_or(&0), *b.get(i).unwrap_or(&0));
        if av != bv {
            return av.cmp(&bv);
        }
    }
    Ordering::Equal
}

// Calibrate core frequency using a 1-cycle-latency dependent integer `add` chain.
fn calibrate_ghz() -> f64 {
    const ITERS: u64 = 20_000_000;
    let mut best = f64::INFINITY;
    for _ in 0..5 {
        let t = Instant::now();
        let mut x = black_box(1u64);
        #[cfg(target_arch = "aarch64")]
        unsafe {
            core::arch::asm!(
                "2:",
                "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1",
                "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1", "add {x}, {x}, #1",
                "subs {n}, {n}, #1",
                "b.ne 2b",
                x = inout(reg) x,
                n = inout(reg) ITERS / 8 => _,
                options(nostack, nomem),
            );
        }
        #[cfg(target_arch = "x86_64")]
        unsafe {
            core::arch::asm!(
                "2:",
                "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1",
                "add {x}, 1", "add {x}, 1", "add {x}, 1", "add {x}, 1",
                "dec {n}",
                "jnz 2b",
                x = inout(reg) x,
                n = inout(reg) ITERS / 8 => _,
                options(nostack, nomem),
            );
        }
        #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
        for _ in 0..ITERS {
            x = black_box(x.wrapping_add(1));
        }
        black_box(x);
        best = best.min(t.elapsed().as_secs_f64() * 1e9);
    }
    ITERS as f64 / best
}

struct Fixture {
    a: PlacedBuf,
    b: PlacedBuf,
    out: PlacedBuf,
    backup: Vec<u64>,
    s0: u64,
    s1: u64,
    drawn: Vec<usize>,
}

impl Fixture {
    fn for_case(c: &Case) -> Self {
        let mut rng = Rng((c.l as u64).wrapping_mul(0x9e37_79b9)
            ^ (c.s as u64).wrapping_mul(0x517c_c1b7)
            ^ 1);
        let a_len = if matches!(c.alg, Alg::MidBuf | Alg::MidDyn) {
            2 * c.l - 1
        } else {
            c.l
        };
        let b_len = match c.alg {
            Alg::SqrBuf
            | Alg::SqrDyn
            | Alg::HiSqrBuf
            | Alg::HiSqrDyn
            | Alg::Drawn { sqr: true, .. } => c.l,
            _ => c.s,
        };
        let out_len = match c.alg {
            Alg::LinAdd
            | Alg::LinSub
            | Alg::LinPrim
            | Alg::LinPrim2
            | Alg::LinCol
            | Alg::MidBuf
            | Alg::MidDyn
            | Alg::HiBuf
            | Alg::HiDyn
            | Alg::HiSqrBuf
            | Alg::HiSqrDyn
            | Alg::UtilsTwosComp { .. }
            | Alg::UtilsAddBuf1
            | Alg::UtilsSubBuf1
            | Alg::UtilsAddMulD { .. }
            | Alg::UtilsSubMulD1
            | Alg::UtilsCmpUnequal
            | Alg::UtilsEqUnequal
            | Alg::UtilsFmathSqrt
            | Alg::UtilsAddShl1
            | Alg::UtilsAddShl1Ref
            | Alg::UtilsAvg
            | Alg::UtilsAvgRef => c.l,
            Alg::UtilsFoldBnm1 => c.s,
            Alg::DivKnuth => c.l - c.s,
            _ => a_len + b_len - 1,
        };
        let mut a = PlacedBuf::new(a_len.max(1), c.page_cross);
        let mut b = PlacedBuf::new(b_len.max(1), c.page_cross);
        let mut out = PlacedBuf::new(out_len.max(1), c.page_cross);
        rng.fill(a.as_mut_slice());
        rng.fill(b.as_mut_slice());
        rng.fill(out.as_mut_slice());
        if matches!(c.alg, Alg::DivKnuth) {
            b.as_mut_slice()[c.s - 1] |= 1u64 << 63;
            a.as_mut_slice()[c.l - 1] = b.as_slice()[c.s - 1] - 1;
        }
        if let Alg::UtilsTwosComp { trailing_zeros } = c.alg {
            if trailing_zeros {
                out.as_mut_slice()[..c.l / 2].fill(0);
                out.as_mut_slice()[c.l / 2] |= 1;
            } else {
                out.as_mut_slice()[0] |= 1;
            }
        }
        if matches!(c.alg, Alg::UtilsCmpUnequal | Alg::UtilsEqUnequal) {
            // Matching lower `s` limbs and nonzero top limb in `a[s..]`.
            let b_slice = b.as_slice().to_vec();
            a.as_mut_slice()[..c.s].copy_from_slice(&b_slice);
            a.as_mut_slice()[c.s..c.l - 1].fill(0);
            a.as_mut_slice()[c.l - 1] = 1;
        }
        if matches!(c.alg, Alg::UtilsFmathSqrt) {
            // Diverse positive finite IEEE-754 floats (normals + subnormals).
            for (i, slot) in a.as_mut_slice().iter_mut().enumerate() {
                let x = if i % 8 == 0 {
                    f64::from_bits(1 + (i as u64) * 0x0001_0000_0001)
                } else {
                    (i as f64 + 1.25) * 2.0f64.powi((i as i32 % 40) - 20)
                };
                *slot = x.to_bits();
            }
        }
        let (s0, s1) = (rng.next() | 1, rng.next() | 1);
        let drawn = match c.alg {
            Alg::Drawn { lo, hi, sorted, .. } => {
                let mut sizes: Vec<usize> = (0..4096)
                    .map(|_| lo + (rng.next() as usize % (hi - lo + 1)))
                    .collect();
                if sorted {
                    sizes.sort_unstable();
                }
                sizes
            }
            _ => Vec::new(),
        };
        let backup = if matches!(c.alg, Alg::DivKnuth) {
            a.as_slice()
        } else {
            out.as_slice()
        }
        .to_vec();
        Self {
            a,
            b,
            out,
            backup,
            s0,
            s1,
            drawn,
        }
    }

    #[inline(never)]
    fn run_once(&mut self, c: &Case) -> u64 {
        match c.alg {
            Alg::LinAdd => add_mul_limb(
                black_box(self.out.as_mut_slice()),
                black_box(self.a.as_slice()),
                black_box(self.s0),
            ),
            Alg::LinSub => sub_mul_limb(
                black_box(self.out.as_mut_slice()),
                black_box(self.a.as_slice()),
                black_box(self.s0),
            ),
            Alg::LinPrim => mul_add_prim(
                black_box(self.out.as_mut_slice()),
                black_box(self.s0),
                black_box(self.s1),
            ),
            Alg::LinPrim2 => mul_prim2(
                black_box(self.out.as_mut_slice()),
                black_box((self.s1 as u128) << 64 | self.s0 as u128),
            ) as u64,
            Alg::LinCol => {
                let (mut a0, mut a1, mut a2) = (0u64, 0u64, 0u64);
                let lo = mul_elem(
                    black_box(self.a.as_slice()),
                    black_box(self.b.as_slice()),
                    black_box(c.l - 1),
                    &mut a0,
                    &mut a1,
                    &mut a2,
                );
                lo ^ a0 ^ a1 ^ a2
            }
            Alg::MulBuf => mul_buf(
                black_box(self.a.as_slice()),
                black_box(self.b.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::MulDyn => mul_dyn(
                black_box(self.a.as_slice()),
                black_box(self.b.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::SqrBuf => sqr_buf(
                black_box(self.a.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::SqrDyn => sqr_dyn(
                black_box(self.a.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::MidBuf => {
                let (lo, hi) = mid_mul_buf(
                    black_box(self.a.as_slice()),
                    black_box(self.b.as_slice()),
                    black_box(self.out.as_mut_slice()),
                );
                lo ^ hi
            }
            Alg::MidDyn => {
                let (lo, hi) = mid_mul_dyn(
                    black_box(self.a.as_slice()),
                    black_box(self.b.as_slice()),
                    black_box(self.out.as_mut_slice()),
                );
                lo ^ hi
            }
            Alg::HiBuf => hi_mul_buf(
                black_box(self.a.as_slice()),
                black_box(self.b.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::HiDyn => hi_mul_dyn(
                black_box(self.a.as_slice()),
                black_box(self.b.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::HiSqrBuf => hi_sqr_buf(
                black_box(self.a.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::HiSqrDyn => hi_sqr_dyn(
                black_box(self.a.as_slice()),
                black_box(self.out.as_mut_slice()),
            ),
            Alg::DivKnuth => {
                self.a.as_mut_slice().copy_from_slice(&self.backup);
                div_buf_body(
                    black_box(self.a.as_mut_slice()),
                    black_box(self.b.as_slice()),
                    black_box(self.out.as_mut_slice()),
                );
                self.out.as_slice()[0]
            }
            Alg::UtilsFoldBnm1 => {
                fold_mod_bnm1(
                    black_box(self.a.as_slice()),
                    black_box(self.out.as_mut_slice()),
                );
                self.out.as_slice()[0]
            }
            Alg::UtilsTwosComp { .. } => {
                twos_comp(black_box(self.out.as_mut_slice()));
                self.out.as_slice()[self.out.len - 1]
            }
            Alg::UtilsAddBuf1 => add_buf(
                black_box(self.out.as_mut_slice()),
                black_box(&self.b.as_slice()[..1]),
            ) as u64,
            Alg::UtilsSubBuf1 => sub_buf(
                black_box(self.out.as_mut_slice()),
                black_box(&self.b.as_slice()[..1]),
            ) as u64,
            Alg::UtilsAddMulD { d } => add_mul(
                black_box(self.out.as_mut_slice()),
                black_box(self.a.as_slice()),
                black_box(d),
            ),
            Alg::UtilsSubMulD1 => sub_mul(
                black_box(self.out.as_mut_slice()),
                black_box(self.a.as_slice()),
                black_box(1),
            ),
            Alg::UtilsCmpUnequal => {
                cmp_buf(black_box(self.a.as_slice()), black_box(self.b.as_slice())) as u64
            }
            Alg::UtilsEqUnequal => {
                eq_buf(black_box(self.a.as_slice()), black_box(self.b.as_slice())) as u64
            }
            Alg::UtilsFmathSqrt => {
                let mut acc = 0u64;
                for &bits in self.a.as_slice() {
                    acc ^= fmath::sqrt(black_box(f64::from_bits(bits))).to_bits();
                }
                acc
            }
            Alg::UtilsAddShl1 => add_shl1_buf(
                black_box(self.out.as_mut_slice()),
                black_box(self.a.as_slice()),
            ),
            Alg::UtilsAddShl1Ref => {
                let out = black_box(self.out.as_mut_slice());
                let c1 = shl_buf(out, 1);
                c1 + add_buf(out, black_box(self.a.as_slice())) as u64
            }
            Alg::UtilsAvg => {
                avg_buf(
                    black_box(self.a.as_slice()),
                    black_box(self.b.as_slice()),
                    black_box(self.out.as_mut_slice()),
                );
                self.out.as_slice()[0]
            }
            Alg::UtilsAvgRef => {
                let out = black_box(self.out.as_mut_slice());
                out.copy_from_slice(black_box(self.a.as_slice()));
                let carry = add_buf(out, black_box(self.b.as_slice()));
                shr_buf(out, 1);
                if carry {
                    out[out.len() - 1] |= 1u64 << 63;
                }
                out[0]
            }
            Alg::Drawn { sqr: false, .. } => {
                let (a, b, out) = (
                    self.a.as_slice(),
                    self.b.as_slice(),
                    self.out.as_mut_slice(),
                );
                self.drawn.iter().fold(0u64, |acc, &n| {
                    acc ^ mul_buf(
                        black_box(&a[..n]),
                        black_box(&b[..n]),
                        black_box(&mut out[..2 * n - 1]),
                    )
                })
            }
            Alg::Drawn { sqr: true, .. } => {
                let (a, out) = (self.a.as_slice(), self.out.as_mut_slice());
                self.drawn.iter().fold(0u64, |acc, &n| {
                    acc ^ sqr_buf(black_box(&a[..n]), black_box(&mut out[..2 * n - 1]))
                })
            }
        }
    }
}

fn time_case(c: &Case) -> (f64, f64, f64, f64, &'static str) {
    let mut f = Fixture::for_case(c);
    let (units, unit_label) = match c.alg {
        Alg::LinAdd
        | Alg::LinSub
        | Alg::LinPrim
        | Alg::LinPrim2
        | Alg::LinCol
        | Alg::UtilsFoldBnm1
        | Alg::UtilsTwosComp { .. }
        | Alg::UtilsAddBuf1
        | Alg::UtilsSubBuf1
        | Alg::UtilsAddMulD { .. }
        | Alg::UtilsSubMulD1
        | Alg::UtilsCmpUnequal
        | Alg::UtilsEqUnequal
        | Alg::UtilsAddShl1
        | Alg::UtilsAddShl1Ref
        | Alg::UtilsAvg
        | Alg::UtilsAvgRef => (c.l as f64, "cyc/l"),
        Alg::UtilsFmathSqrt => (c.l as f64, "cyc/op"),
        Alg::MulBuf | Alg::MulDyn => ((c.l * c.s) as f64, "cyc/ls"),
        Alg::DivKnuth => ((c.s * (c.l - c.s)) as f64, "cyc/qd"),
        Alg::Drawn { .. } => (
            f.drawn.iter().map(|&n| n * n).sum::<usize>() as f64,
            "cyc/n2",
        ),
        _ => ((c.l * c.l) as f64, "cyc/n2"),
    };
    let mut batch = 1u64;
    loop {
        let t = Instant::now();
        for _ in 0..batch {
            black_box(f.run_once(c));
        }
        if t.elapsed().as_secs_f64() > 0.015 {
            break;
        }
        batch *= 2;
    }
    let mut ns: Vec<f64> = (0..15)
        .map(|_| {
            let t = Instant::now();
            for _ in 0..batch {
                black_box(f.run_once(c));
            }
            t.elapsed().as_secs_f64() * 1e9 / batch as f64
        })
        .collect();
    ns.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (ns[0], ns[ns.len() / 2], ns[ns.len() - 1], units, unit_label)
}

fn check_case(c: &Case) -> u64 {
    let mut f = Fixture::for_case(c);
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mix = |h: &mut u64, x: u64| {
        *h = (*h ^ x).wrapping_mul(0x0000_0100_0000_01b3);
    };

    match c.alg {
        Alg::LinAdd => {
            let before = f.out.as_slice().to_vec();
            let carry = add_mul_limb(f.out.as_mut_slice(), f.a.as_slice(), f.s0);
            let mut want = oracle_add(&before, &oracle_mul(f.a.as_slice(), &[f.s0]));
            want.resize(c.l + 1, 0);
            assert_eq!(
                (f.out.as_slice(), carry),
                (&want[..c.l], want[c.l]),
                "{}",
                c.name
            );
            mix(&mut h, carry);
        }
        Alg::LinSub => {
            let mut lhs = f.out.as_slice().to_vec();
            let borrow = sub_mul_limb(f.out.as_mut_slice(), f.a.as_slice(), f.s0);
            lhs.push(borrow);
            let rhs = oracle_add(f.out.as_slice(), &oracle_mul(f.a.as_slice(), &[f.s0]));
            assert_eq!(oracle_cmp(&lhs, &rhs), Ordering::Equal, "{}", c.name);
            mix(&mut h, borrow);
        }
        Alg::LinPrim => {
            let before = f.out.as_slice().to_vec();
            let top = mul_add_prim(f.out.as_mut_slice(), f.s0, f.s1);
            let mut want = oracle_add(&oracle_mul(&before, &[f.s0]), &[f.s1]);
            want.resize(c.l + 1, 0);
            assert_eq!(
                (f.out.as_slice(), top),
                (&want[..c.l], want[c.l]),
                "{}",
                c.name
            );
            mix(&mut h, top);
        }
        Alg::LinPrim2 => {
            let before = f.out.as_slice().to_vec();
            let top = mul_prim2(f.out.as_mut_slice(), (f.s1 as u128) << 64 | f.s0 as u128);
            let mut want = oracle_mul(&before, &[f.s0, f.s1]);
            want.resize(c.l + 2, 0);
            let want_top = want[c.l] as u128 | ((want[c.l + 1] as u128) << 64);
            assert_eq!(
                (f.out.as_slice(), top),
                (&want[..c.l], want_top),
                "{}",
                c.name
            );
            mix(&mut h, top as u64);
        }
        Alg::LinCol => {
            let (mut a0, mut a1, mut a2) = (0u64, 0u64, 0u64);
            let lo = mul_elem(
                f.a.as_slice(),
                f.b.as_slice(),
                c.l - 1,
                &mut a0,
                &mut a1,
                &mut a2,
            );
            let mut sum = vec![0u64; 3];
            for k in 0..c.l {
                oracle_add_term(
                    &mut sum,
                    0,
                    f.a.as_slice()[k] as u128 * f.b.as_slice()[c.l - 1 - k] as u128,
                );
            }
            assert_eq!(
                ([lo, a0, a1], a2),
                ([sum[0], sum[1], sum[2]], 0),
                "{}",
                c.name
            );
            mix(&mut h, lo ^ a0 ^ a1);
        }
        Alg::MulBuf | Alg::MulDyn | Alg::SqrBuf | Alg::SqrDyn => {
            let top = f.run_once(c);
            let is_sqr = matches!(c.alg, Alg::SqrBuf | Alg::SqrDyn);
            let want = oracle_mul(
                f.a.as_slice(),
                if is_sqr {
                    f.a.as_slice()
                } else {
                    f.b.as_slice()
                },
            );
            let n = if is_sqr { 2 * c.l - 1 } else { c.l + c.s - 1 };
            assert_eq!((f.out.as_slice(), top), (&want[..n], want[n]), "{}", c.name);
            mix(&mut h, top);
        }
        Alg::MidBuf | Alg::MidDyn => {
            let (of0, of1) = if matches!(c.alg, Alg::MidBuf) {
                mid_mul_buf(f.a.as_slice(), f.b.as_slice(), f.out.as_mut_slice())
            } else {
                mid_mul_dyn(f.a.as_slice(), f.b.as_slice(), f.out.as_mut_slice())
            };
            let n = c.l;
            let (a, b) = (f.a.as_slice(), f.b.as_slice());
            let full = oracle_mul(a, b);
            let mut got = f.out.as_slice().to_vec();
            got.extend_from_slice(&[of0, of1]);
            let (mut band, mut upper) = (vec![0u64; n + 2], vec![0u64; n + 2]);
            for (i, &ai) in a.iter().enumerate() {
                for (j, &bj) in b.iter().enumerate() {
                    let col = i + j;
                    if col >= n - 1 {
                        let dst = if col <= 2 * n - 2 {
                            &mut band
                        } else {
                            &mut upper
                        };
                        oracle_add_term(dst, col - (n - 1), ai as u128 * bj as u128);
                    }
                }
            }
            let (true_mid, u) = oracle_sub(&full[n - 1..], &upper);
            // The transforms land off schoolbook's band by up to 2^34 units (FFT) or n of limb 1
            // (NTT): docs/mul.md, "Middle products".
            let slack = if matches!(c.alg, Alg::MidDyn) && dyn_mid_dispatch(n) != MidPick::School {
                [1 << 34, n as u64]
            } else {
                [0, 0]
            };
            let most = oracle_add(&true_mid, &slack);
            assert!(
                !u && oracle_cmp(&oracle_add(&got, &slack), &band) != Ordering::Less
                    && oracle_cmp(&got, &most) != Ordering::Greater,
                "{}",
                c.name
            );
            let (gap, u) = oracle_sub(&most, &got);
            let widest = oracle_add(&[u64::MAX, (n as u64) + 2], &oracle_add(&slack, &slack));
            assert!(
                !u && oracle_cmp(&gap, &widest) != Ordering::Greater,
                "{}: gap {gap:?}",
                c.name
            );
            mix(&mut h, of0 ^ of1);
        }
        Alg::HiBuf | Alg::HiDyn | Alg::HiSqrBuf | Alg::HiSqrDyn => {
            let top = f.run_once(c);
            let is_sqr = matches!(c.alg, Alg::HiSqrBuf | Alg::HiSqrDyn);
            let want = oracle_mul(
                f.a.as_slice(),
                if is_sqr {
                    f.a.as_slice()
                } else {
                    f.b.as_slice()
                },
            );
            let hi_want = &want[c.l - 1..];
            let mut got = f.out.as_slice().to_vec();
            got.push(top);
            let (gap, u) = oracle_sub(hi_want, &got);
            assert!(
                !u && oracle_cmp(&got, hi_want) != Ordering::Greater
                    && oracle_cmp(&gap, &[2]) != Ordering::Greater,
                "{}: gap {gap:?}",
                c.name
            );
            mix(&mut h, top);
        }
        Alg::DivKnuth => {
            let orig_n = f.backup.clone();
            f.run_once(c);
            let (q, r) = (f.out.as_slice(), &f.a.as_slice()[..c.s]);
            assert!(
                oracle_cmp(r, f.b.as_slice()) == Ordering::Less,
                "{}: r >= d",
                c.name
            );
            let prod = oracle_add(&oracle_mul(q, f.b.as_slice()), r);
            assert_eq!(oracle_cmp(&prod, &orig_n), Ordering::Equal, "{}", c.name);
            mix(&mut h, q[0] ^ r[0]);
        }
        Alg::UtilsFoldBnm1 => {
            fold_mod_bnm1(f.a.as_slice(), f.out.as_mut_slice());
            let mut want = vec![0u64; c.s];
            for ch in f.a.as_slice().chunks(c.s) {
                let mut sum = oracle_add(&want, ch);
                if sum.len() > c.s {
                    sum.truncate(c.s);
                    sum = oracle_add(&sum, &[1]);
                }
                sum.resize(c.s, 0);
                want = sum;
            }
            if want.iter().all(|&x| x == u64::MAX) {
                want.fill(0);
            }
            assert_eq!(f.out.as_slice(), want.as_slice(), "{}", c.name);
        }
        Alg::UtilsTwosComp { .. } => {
            let orig = f.out.as_slice().to_vec();
            twos_comp(f.out.as_mut_slice());
            let sum = oracle_add(&orig, f.out.as_slice());
            assert!(sum[..c.l].iter().all(|&x| x == 0), "{}", c.name);
            assert_eq!(sum.get(c.l).copied().unwrap_or(0), 1, "{}", c.name);
        }
        Alg::UtilsAddBuf1 => {
            let before = f.out.as_slice().to_vec();
            let carry = add_buf(f.out.as_mut_slice(), &f.b.as_slice()[..1]);
            let mut want = oracle_add(&before, &f.b.as_slice()[..1]);
            want.resize(c.l + 1, 0);
            assert_eq!(
                (f.out.as_slice(), carry),
                (&want[..c.l], want[c.l] != 0),
                "{}",
                c.name
            );
        }
        Alg::UtilsSubBuf1 => {
            let before = f.out.as_slice().to_vec();
            let borrow = sub_buf(f.out.as_mut_slice(), &f.b.as_slice()[..1]);
            let (want, wb) = oracle_sub(&before, &f.b.as_slice()[..1]);
            assert_eq!(
                (f.out.as_slice(), borrow),
                (want.as_slice(), wb),
                "{}",
                c.name
            );
        }
        Alg::UtilsAddMulD { d } => {
            let before = f.out.as_slice().to_vec();
            let carry = add_mul(f.out.as_mut_slice(), f.a.as_slice(), d);
            let mut want = if d == 0 {
                before
            } else {
                oracle_add(&before, f.a.as_slice())
            };
            want.resize(c.l + 1, 0);
            assert_eq!(
                (f.out.as_slice(), carry),
                (&want[..c.l], want[c.l]),
                "{}",
                c.name
            );
        }
        Alg::UtilsSubMulD1 => {
            let before = f.out.as_slice().to_vec();
            let borrow = sub_mul(f.out.as_mut_slice(), f.a.as_slice(), 1);
            let (want, wb) = oracle_sub(&before, f.a.as_slice());
            assert_eq!(
                (f.out.as_slice(), borrow),
                (want.as_slice(), wb as u64),
                "{}",
                c.name
            );
        }
        Alg::UtilsCmpUnequal => {
            assert_eq!(
                cmp_buf(f.a.as_slice(), f.b.as_slice()),
                Ordering::Greater,
                "{}",
                c.name
            );
        }
        Alg::UtilsEqUnequal => {
            assert!(!eq_buf(f.a.as_slice(), f.b.as_slice()), "{}", c.name);
        }
        Alg::UtilsFmathSqrt => {
            for &bits in f.a.as_slice() {
                let x = f64::from_bits(bits);
                assert_eq!(
                    fmath::sqrt(x).to_bits(),
                    x.sqrt().to_bits(),
                    "{} x={x:e}",
                    c.name
                );
            }
        }
        Alg::UtilsAddShl1 | Alg::UtilsAddShl1Ref => {
            let orig = f.out.as_slice().to_vec();
            let carry = f.run_once(c);
            let mut want = oracle_add(&oracle_add(&orig, &orig), f.a.as_slice());
            want.resize(c.l + 1, 0);
            assert_eq!(
                (f.out.as_slice(), carry),
                (&want[..c.l], want[c.l]),
                "{}",
                c.name
            );
        }
        Alg::UtilsAvg | Alg::UtilsAvgRef => {
            f.run_once(c);
            let mut sum = oracle_add(f.a.as_slice(), f.b.as_slice());
            sum.resize(c.l + 1, 0);
            let mut want = vec![0u64; c.l];
            for i in 0..c.l {
                want[i] = (sum[i] >> 1) | (sum[i + 1] << 63);
            }
            assert_eq!(f.out.as_slice(), want.as_slice(), "{}", c.name);
        }
        Alg::Drawn { sqr, .. } => {
            for &n in f.drawn.iter().take(64) {
                let (a, b) = (
                    &f.a.as_slice()[..n],
                    if sqr {
                        &f.a.as_slice()[..n]
                    } else {
                        &f.b.as_slice()[..n]
                    },
                );
                let mut out = vec![0u64; 2 * n - 1];
                let top = if sqr {
                    sqr_buf(a, &mut out)
                } else {
                    mul_buf(a, b, &mut out)
                };
                let want = oracle_mul(a, b);
                assert_eq!(
                    (&out[..], top),
                    (&want[..2 * n - 1], want[2 * n - 1]),
                    "{} n={n}",
                    c.name
                );
                mix(&mut h, top);
            }
        }
    }
    for &x in f.out.as_slice() {
        mix(&mut h, x);
    }
    h
}

fn main() {
    let args: Vec<String> = env::args().skip(1).filter(|a| a != "--bench").collect();
    let all = cases();
    match args.first().map(String::as_str) {
        Some("time") => {
            let filter = args.get(1).map(String::as_str).unwrap_or("");
            let ghz = calibrate_ghz();
            println!("# calibrated_ghz={ghz:.3}");
            println!("case\tmin_ns\tmed_ns\tmax_ns\tmed_cyc\trate\tunit");
            for c in all.iter().filter(|c| c.name.contains(filter)) {
                let (lo, med, hi, units, label) = time_case(c);
                let cyc = med * ghz;
                println!(
                    "{}\t{lo:.1}\t{med:.1}\t{hi:.1}\t{cyc:.1}\t{:.3}\t{label}",
                    c.name,
                    cyc / units
                );
            }
        }
        Some("check") => {
            let filter = args.get(1).map(String::as_str).unwrap_or("");
            let mut digest = 0xcbf2_9ce4_8422_2325u64;
            let mut count = 0usize;
            for c in all.iter().filter(|c| c.name.contains(filter)) {
                digest = (digest ^ check_case(c)).wrapping_mul(0x0000_0100_0000_01b3);
                count += 1;
            }
            println!("{count} cases checked ok  digest {digest:016x}");
        }
        Some("loop") => {
            let name = args.get(1).expect("loop CASE SECONDS");
            let secs: f64 = args
                .get(2)
                .expect("loop CASE SECONDS")
                .parse()
                .expect("SECONDS");
            let c = all.iter().find(|c| &c.name == name).expect("unknown case");
            let mut f = Fixture::for_case(c);
            let (start, mut calls, mut acc) = (Instant::now(), 0u64, 0u64);
            while start.elapsed().as_secs_f64() < secs {
                acc ^= f.run_once(c);
                calls += 1;
            }
            black_box(acc);
            println!(
                "{}: {calls} calls in {:.2}s",
                c.name,
                start.elapsed().as_secs_f64()
            );
        }
        Some("list") => {
            for c in &all {
                println!("{}", c.name);
            }
        }
        _ => {
            eprintln!("usage: schoolbook_profile <time [FILTER] | check [FILTER] | loop CASE SECONDS | list>");
            std::process::exit(2);
        }
    }
}
