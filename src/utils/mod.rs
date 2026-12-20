#[cfg(feature = "std")]
use core::cell::{Cell, UnsafeCell};
use core::mem::MaybeUninit;
#[cfg(debug_assertions)]
use core::sync::atomic::AtomicU64;
#[cfg(feature = "std")]
use core::sync::atomic::AtomicUsize;
#[cfg(any(debug_assertions, feature = "std"))]
use core::sync::atomic::Ordering;

pub mod consts;
pub mod div;
pub mod mul;
pub mod series;
pub mod sqrt;
pub mod trans;
pub mod utils;

// A static entry's request needs more limbs than its N provides: a limit of the stack buffers,
// not an arithmetic failure. The same call succeeds once N >= min_n.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CapacityError {
    pub min_n: usize,
}

impl core::fmt::Display for CapacityError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "request needs a static capacity of N >= {}", self.min_n)
    }
}

impl core::error::Error for CapacityError {}

#[inline(always)]
unsafe fn row_mul_c<const ADD: bool>(s: u64, l: &[u64], out: &mut [u64], mut c: u64) -> u64 {
    debug_assert!(out.len() >= l.len());
    let (lp, op) = (l.as_ptr(), out.as_mut_ptr());
    for i in 0..l.len() {
        let mut t = (*lp.add(i) as u128) * (s as u128) + (c as u128);
        if ADD {
            t += *op.add(i) as u128;
        }
        *op.add(i) = t as u64;
        c = (t >> 64) as u64;
    }
    c
}

// Row kernels on out[..l.len()]: add/set (+= / = s*l + c), set2 (= l*(p1*B + p0)), sub (-= s*l),
// set_c_in_place / set2_in_place (in-place variants), add4 (four fused rows), diag (square
// diagonal pass). Impls live in utils.rs.
pub(crate) trait Rows {
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64;

    #[inline(always)]
    unsafe fn add(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        Self::add_c(s, l, out, 0)
    }

    #[inline(always)]
    unsafe fn set(s: u64, l: &[u64], out: &mut [u64]) -> u64 {
        Self::set_c(s, l, out, 0)
    }

    #[inline(always)]
    unsafe fn add_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        row_mul_c::<true>(s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c(s: u64, l: &[u64], out: &mut [u64], c: u64) -> u64 {
        row_mul_c::<false>(s, l, out, c)
    }

    #[inline(always)]
    unsafe fn set_c_in_place(s: u64, buf: &mut [u64], mut c: u64) -> u64 {
        for e in buf {
            let t = (*e as u128) * (s as u128) + (c as u128);
            *e = t as u64;
            c = (t >> 64) as u64;
        }
        c
    }

    #[inline(always)]
    unsafe fn set2(p0: u64, p1: u64, l: &[u64], out: &mut [u64]) -> u128 {
        let n = l.len();
        if n == 0 {
            return 0;
        }
        let top0 = Self::set(p0, l, out);
        let top1 = if n > 1 {
            Self::add(p1, &l[..n - 1], &mut out[1..n])
        } else {
            0
        };
        top0 as u128 + top1 as u128 + (*l.get_unchecked(n - 1) as u128) * (p1 as u128)
    }

    #[inline(always)]
    unsafe fn set2_in_place(p0: u64, p1: u64, buf: &mut [u64]) -> u128 {
        let (mut w0, mut w1) = (0u64, 0u64);
        let (p0, p1) = (p0 as u128, p1 as u128);
        for e in buf {
            let a = *e as u128;
            let t0 = a * p0 + w0 as u128;
            *e = t0 as u64;
            // t1 <= (B - 1)^2 + (B - 1) + (B - 1) = B^2 - 1 = u128::MAX.
            let t1 = a * p1 + w1 as u128 + (t0 >> 64);
            w0 = t1 as u64;
            w1 = (t1 >> 64) as u64;
        }
        ((w1 as u128) << 64) | (w0 as u128)
    }

    #[inline(always)]
    unsafe fn set4(a: &[u64], b: [u64; 4], out: &mut [u64], init: [u64; 4]) -> [u64; 4] {
        out[..a.len()].fill(0);
        Self::add4(a, b, out, init)
    }

    #[inline(always)]
    unsafe fn add4(a: &[u64], b: [u64; 4], out: &mut [u64], mut w: [u64; 4]) -> [u64; 4] {
        let (ap, op) = (a.as_ptr(), out.as_mut_ptr());
        for j in 0..a.len() {
            let aj = *ap.add(j) as u128;
            let t0 = w[0] as u128 + *op.add(j) as u128 + aj * b[0] as u128;
            *op.add(j) = t0 as u64;
            let t1 = w[1] as u128 + (t0 >> 64) + aj * b[1] as u128;
            w[0] = t1 as u64;
            let t2 = w[2] as u128 + (t1 >> 64) + aj * b[2] as u128;
            w[1] = t2 as u64;
            let t3 = w[3] as u128 + (t2 >> 64) + aj * b[3] as u128;
            w[2] = t3 as u64;
            w[3] = (t3 >> 64) as u64;
        }
        w
    }

    #[inline(always)]
    unsafe fn diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        utils::double_add_sqr_diag(x, out, bit)
    }
}

pub(crate) struct Base;

#[cfg(target_arch = "x86_64")]
#[cfg_attr(miri, allow(dead_code))]
pub(crate) struct Adx;

// `div_prim2_asm` parks values in xmm registers on x86-64 (static code included), and a target
// with no operating system has SSE off (x86_64-unknown-none).
#[cfg(all(target_arch = "x86_64", not(target_feature = "sse2")))]
compile_error!(
    "BigBits' x86-64 kernels need SSE2, which this target has off: build with \
     RUSTFLAGS=\"-C target-feature=+sse2\""
);

#[cfg(any(target_arch = "x86_64", test))]
#[allow(dead_code)]
mod x86_caps {
    // Bitmask of x86-64 ISA extensions detected via CPUID + XGETBV(0) in `core` alone (no `std`, so
    // static / `#![no_std]` entries share the exact same runtime dispatch).
    pub(crate) const X86_FEAT_ADX_BMI2: u32 = 1 << 0;
    pub(crate) const X86_FEAT_AVX2: u32 = 1 << 1;
    pub(crate) const X86_FEAT_FMA: u32 = 1 << 2;
    pub(crate) const X86_FEAT_F16C: u32 = 1 << 3;
    pub(crate) const X86_FEAT_AVX512F: u32 = 1 << 4;
    pub(crate) const X86_FEAT_AVX512VL: u32 = 1 << 5;
    pub(crate) const X86_FEAT_AVX512IFMA: u32 = 1 << 6;
    pub(crate) const X86_FEAT_AVX_IFMA: u32 = 1 << 7;

    // Pure CPUID + XCR0 feature decoder (compiled on x86-64 and tests so every gate is tested on all hosts).
    // `xcr0` is XGETBV(0) when XSAVE+OSXSAVE are set in `leaf1_ecx`, else 0.
    pub(crate) const fn decode_x86_features(
        max_leaf: u32,
        leaf1_ecx: u32,
        xcr0: u64,
        leaf7_0_ebx: u32,
        leaf7_1_eax: u32,
    ) -> u32 {
        const XSAVE_OSXSAVE_AVX: u32 = (1 << 26) | (1 << 27) | (1 << 28);
        const ADX_BMI2: u32 = (1 << 8) | (1 << 19);
        const XCR0_YMM: u64 = 0x6;
        const XCR0_ZMM: u64 = 0xe6;

        let has7 = max_leaf >= 7;
        let mut bits = if has7 && (leaf7_0_ebx & ADX_BMI2) == ADX_BMI2 {
            X86_FEAT_ADX_BMI2
        } else {
            0
        };
        if (leaf1_ecx & XSAVE_OSXSAVE_AVX) == XSAVE_OSXSAVE_AVX && (xcr0 & XCR0_YMM) == XCR0_YMM {
            if has7 && (leaf7_0_ebx & (1 << 5)) != 0 {
                bits |= X86_FEAT_AVX2;
            }
            if (leaf1_ecx & (1 << 12)) != 0 {
                bits |= X86_FEAT_FMA;
            }
            if (leaf1_ecx & (1 << 29)) != 0 {
                bits |= X86_FEAT_F16C;
            }
            if has7 && (leaf7_1_eax & (1 << 23)) != 0 {
                bits |= X86_FEAT_AVX_IFMA;
            }
            if has7 && (xcr0 & XCR0_ZMM) == XCR0_ZMM && (leaf7_0_ebx & (1 << 16)) != 0 {
                bits |= X86_FEAT_AVX512F;
                if (leaf7_0_ebx & (1 << 31)) != 0 {
                    bits |= X86_FEAT_AVX512VL;
                }
                if (leaf7_0_ebx & (1 << 21)) != 0 {
                    bits |= X86_FEAT_AVX512IFMA;
                }
            }
        }
        bits
    }
}

#[cfg(any(target_arch = "x86_64", test))]
#[allow(unused_imports)]
pub(crate) use x86_caps::*;

#[cfg(target_arch = "x86_64")]
mod x86_probe {
    // Queries CPUID and XGETBV(0) directly; returns 0 under SGX (CPUID faults inside enclaves) or Miri.
    #[allow(dead_code, unused_unsafe)]
    pub(crate) fn x86_features_on_cpu() -> u32 {
        #[cfg(miri)]
        {
            0
        }
        #[cfg(not(miri))]
        {
            use core::arch::x86_64::{__cpuid, __cpuid_count};
            if cfg!(target_env = "sgx") {
                return 0;
            }
            // SAFETY: every x86-64 CPU has CPUID, and XGETBV is guarded by XSAVE + OSXSAVE.
            unsafe {
                let max_leaf = __cpuid(0).eax;
                if max_leaf < 1 {
                    return 0;
                }
                let leaf1_ecx = __cpuid(1).ecx;
                const XSAVE_OSXSAVE: u32 = (1 << 26) | (1 << 27);
                let xcr0 = if (leaf1_ecx & XSAVE_OSXSAVE) == XSAVE_OSXSAVE {
                    let (lo, hi): (u32, u32);
                    core::arch::asm!(
                        "xgetbv",
                        in("ecx") 0u32,
                        out("eax") lo,
                        out("edx") hi,
                        options(nomem, nostack, preserves_flags),
                    );
                    ((hi as u64) << 32) | (lo as u64)
                } else {
                    0
                };
                let (l7_0_ebx, l7_1_eax) = if max_leaf >= 7 {
                    let l7_0 = __cpuid_count(7, 0);
                    (
                        l7_0.ebx,
                        if l7_0.eax >= 1 {
                            __cpuid_count(7, 1).eax
                        } else {
                            0
                        },
                    )
                } else {
                    (0, 0)
                };
                super::x86_caps::decode_x86_features(max_leaf, leaf1_ecx, xcr0, l7_0_ebx, l7_1_eax)
            }
        }
    }

    // Cached x86-64 feature mask: asked of the CPU once, then a single relaxed atomic load.
    #[allow(dead_code)]
    #[inline(always)]
    pub(crate) fn cpu_features() -> u32 {
        #[cfg(miri)]
        {
            0
        }
        #[cfg(not(miri))]
        {
            use core::sync::atomic::{AtomicU32, Ordering};
            const INIT: u32 = 1 << 31;
            static CACHED: AtomicU32 = AtomicU32::new(0);
            #[cold]
            #[inline(never)]
            fn ask() -> u32 {
                let bits = x86_features_on_cpu();
                CACHED.store(bits | INIT, Ordering::Relaxed);
                bits
            }
            let v = CACHED.load(Ordering::Relaxed);
            if v != 0 {
                v & !INIT
            } else {
                ask()
            }
        }
    }

    macro_rules! x86_has {
        ($name:ident, $cfg:meta, $mask:expr) => {
            #[cfg_attr(miri, allow(dead_code))]
            #[inline(always)]
            pub(crate) fn $name() -> bool {
                #[cfg(miri)]
                {
                    false
                }
                #[cfg(all(not(miri), $cfg))]
                {
                    true
                }
                #[cfg(all(not(miri), not($cfg)))]
                {
                    (cpu_features() & ($mask)) == ($mask)
                }
            }
        };
    }

    x86_has!(
        adx_available,
        all(target_feature = "bmi2", target_feature = "adx"),
        super::x86_caps::X86_FEAT_ADX_BMI2
    );
    x86_has!(
        avx2_available,
        target_feature = "avx2",
        super::x86_caps::X86_FEAT_AVX2
    );
    x86_has!(
        avx2_fma_available,
        all(target_feature = "avx2", target_feature = "fma"),
        super::x86_caps::X86_FEAT_AVX2 | super::x86_caps::X86_FEAT_FMA
    );
}

#[cfg(target_arch = "x86_64")]
#[cfg_attr(miri, allow(unused_imports))]
pub(crate) use x86_probe::*;

// Dispatches `name` to `body::<Adx>` (bmi2,adx) when available (and `cond` holds), else `body::<Base>`.
// Non-inlined entries keep `base` out-of-line on x86-64 so dispatch tail-calls without saving Base's regs.
macro_rules! rows_dispatch {
    (@emit [$($outer:meta)*] [$($base_attr:meta)*] $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty
        = $body:ident $(if $cond:expr)?) => {
        $(#[$outer])*
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[cfg(all(target_arch = "x86_64", not(miri)))]
            {
                #[target_feature(enable = "bmi2,adx")]
                fn adx($($arg: $ty),*) -> $ret {
                    $body::<$crate::utils::Adx>($($arg),*)
                }
                if true $(&& $cond)? && $crate::utils::adx_available() {
                    return unsafe { adx($($arg),*) };
                }
            }
            $(#[$base_attr])*
            fn base($($arg: $ty),*) -> $ret {
                $body::<$crate::utils::Base>($($arg),*)
            }
            base($($arg),*)
        }
    };
    ($(#[$attr:meta])+ $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty
        = $body:ident $(if $cond:expr)?) => {
        $crate::utils::rows_dispatch!(
            @emit [$($attr)+] [$($attr)+] $vis fn $name($($arg: $ty),*) -> $ret = $body $(if $cond)?
        );
    };
    ($vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty
        = $body:ident $(if $cond:expr)?) => {
        $crate::utils::rows_dispatch!(
            @emit [] [cfg_attr(target_arch = "x86_64", inline(never))] $vis fn $name($($arg: $ty),*) -> $ret = $body $(if $cond)?
        );
    };
    ($(#[$attr:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?)
        = $body:ident $(if $cond:expr)?) => {
        $crate::utils::rows_dispatch!(
            $(#[$attr])* $vis fn $name($($arg: $ty),*) -> () = $body $(if $cond)?
        );
    };
}
pub(crate) use rows_dispatch;

// Soundness limits of `bigbits_fft::limb::SpectrumPlan` (checked reach, proved at compile time
// in `bigbits-fft/src/limb.rs`; never knobs). Full products and squares use `fft_product_allowed`.
// Middle products: short limbs s (guaranteed to 2,990; checked to 10,642).
pub const FFT_MID_16BIT_CUTOFF: usize = 10_642;
// Squares mod B^m − 1: modulus limbs m (guaranteed to 4,096; checked to 14,336).
pub const FFT_BNM1_16BIT_CUTOFF: usize = 14_336;
// The limb products one coefficient of a batch on the NTT has room for (mul.rs's ntt_batch_shape),
// a term scaled by 2^rho counting 2^rho times. A limb product is under 2^128, so a coefficient
// stays under 2^176 either side of zero, inside the crate's `SpectrumPlan::MAX_SIGNED_BITS32` (177).
// A soundness limit, never a knob.
pub const NTT_COEF_ROOM: u64 = 1u64 << (bigbits_ntt::SpectrumPlan::MAX_SIGNED_BITS32 - 128 - 1);

/// Compile-time FFT verification policy (`fft-verify-{40,80,120,160,200}`; strongest wins, default `Exact`).
pub const FFT_VERIFICATION: bigbits_fft::Verification = {
    use bigbits_fft::Verification::*;
    if cfg!(feature = "fft-verify-200") {
        Bits200
    } else if cfg!(feature = "fft-verify-160") {
        Bits160
    } else if cfg!(feature = "fft-verify-120") {
        Bits120
    } else if cfg!(feature = "fft-verify-80") {
        Bits80
    } else if cfg!(feature = "fft-verify-40") {
        Bits40
    } else {
        Exact
    }
};

/// Normalized security tier for neural-network inputs (`0.0` for `Exact`, `0.2..=1.0` for `Bits40..=Bits200`).
pub const FFT_VERIFY_NORM: f32 = {
    use bigbits_fft::Verification::*;
    match FFT_VERIFICATION {
        Exact => 0.0,
        Bits40 => 0.2,
        Bits80 => 0.4,
        Bits120 => 0.6,
        Bits160 => 0.8,
        Bits200 => 1.0,
    }
};

/// Whether this build was compiled with opt-in GPU acceleration (`--features gpu`).
pub const GPU_ENABLED: bool = cfg!(feature = "gpu");

/// Whether `bigbits_fft::Product` allows `(la, lb)` under `FFT_VERIFICATION`.
#[inline(always)]
pub const fn fft_product_allowed(la: usize, lb: usize) -> bool {
    bigbits_fft::Product::is_guaranteed(la, lb)
        || bigbits_fft::Product::is_checked(la, lb)
        || (!matches!(FFT_VERIFICATION, bigbits_fft::Verification::Exact)
            && bigbits_fft::Product::is_verifiable(la, lb))
}

// Stack slots `theta_static` reserves for powers (fits SERIAL to T = 9, PARALLEL to T = 6).
pub const THETA_STATIC_SLOTS: usize = 8;

// Dynamic parallel sections run on rayon's global pool (`join`, `section`).

#[cfg(feature = "std")]
static CONFIGURED_THREADS: AtomicUsize = AtomicUsize::new(0);

#[cfg(feature = "std")]
thread_local! {
    static MEMBER: Cell<bool> = const { Cell::new(false) };
    static SECTION: Cell<bool> = const { Cell::new(false) };
}

/// [`set_threads`] came after the pool had started.
#[cfg(feature = "std")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadsError {
    /// The threads the pool is running with.
    pub threads: usize,
}

#[cfg(feature = "std")]
impl core::fmt::Display for ThreadsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(
            f,
            "the pool is already running with {} thread(s)",
            self.threads
        )
    }
}

#[cfg(feature = "std")]
impl core::error::Error for ThreadsError {}

/// Starts rayon's global pool with `threads` threads (including the calling thread; `1` = single-threaded,
/// `0` = all CPUs / `RAYON_NUM_THREADS`). Must be called before the pool initializes, else returns `ThreadsError`.
#[cfg(feature = "std")]
pub fn set_threads(threads: usize) -> Result<(), ThreadsError> {
    match rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .use_current_thread()
        .build_global()
    {
        Ok(()) => {
            MEMBER.set(true);
            let actual = if threads == 1 {
                1
            } else {
                rayon::current_num_threads()
            };
            CONFIGURED_THREADS.store(actual, Ordering::Relaxed);
            Ok(())
        }
        Err(_) => Err(ThreadsError {
            threads: rayon::current_num_threads(),
        }),
    }
}

// Active thread pool width. Fast-paths `set_threads(1)` without querying rayon.
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn pool_width() -> usize {
    if CONFIGURED_THREADS.load(Ordering::Relaxed) == 1 {
        return 1;
    }
    rayon::current_num_threads()
}

// Runs `f` marked as a parallel-section branch.
#[cfg(feature = "std")]
pub(crate) fn section<R>(f: impl FnOnce() -> R) -> R {
    struct Leave(bool);
    impl Drop for Leave {
        fn drop(&mut self) {
            SECTION.set(self.0);
        }
    }
    let _leave = Leave(SECTION.replace(true));
    f()
}

#[cfg(feature = "std")]
pub(crate) fn nested(section: bool, member: bool, on_pool: bool) -> bool {
    section || (!member && on_pool)
}

/// True if running inside a parallel section or on a rayon worker not owned by [`set_threads`].
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn in_section() -> bool {
    nested(
        SECTION.get(),
        MEMBER.get(),
        rayon::current_thread_index().is_some(),
    )
}

#[cfg(feature = "std")]
pub(crate) fn join<A, B, RA, RB>(a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    join_at(pool_width(), a, b)
}

// On 1 thread runs sequentially in place (avoids rayon handing off to its lone worker).
#[cfg(feature = "std")]
pub(crate) fn join_at<A, B, RA, RB>(threads: usize, a: A, b: B) -> (RA, RB)
where
    A: FnOnce() -> RA + Send,
    B: FnOnce() -> RB + Send,
    RA: Send,
    RB: Send,
{
    if threads == 1 {
        return (section(a), section(b));
    }
    rayon::join(|| section(a), || section(b))
}

#[cfg(feature = "std")]
pub(crate) fn join2<A: Send, B: Send>(
    par: bool,
    a: impl FnOnce() -> A + Send,
    b: impl FnOnce() -> B + Send,
) -> (A, B) {
    if par {
        join(a, b)
    } else {
        (a(), b())
    }
}

// NTT and FFT tuning adapters (`section ntt`, `section fft`).

/// Sentinel at or above which an optional NTT threshold knob maps to `None`.
#[doc(hidden)]
pub const NTT_NEVER: u64 = 1u64 << 40;

#[inline(always)]
const fn opt_ntt(v: u64) -> Option<usize> {
    if v >= NTT_NEVER || v > usize::MAX as u64 {
        None
    } else {
        Some(v as usize)
    }
}

/// One-thread NTT preset (never touches the pool).
#[doc(hidden)]
pub const NTT_ONE: bigbits_ntt::Tuning = bigbits_ntt::Tuning::preset(1);

#[cfg(feature = "std")]
#[inline(always)]
const fn unwrap_or_max(v: Option<usize>) -> usize {
    match v {
        Some(x) => x,
        None => usize::MAX,
    }
}

#[cfg(feature = "std")]
const NTT_POOL_LEAST: usize = unwrap_or_max(bigbits_ntt::Tuning::min_preset_pool_from());

#[cfg(feature = "std")]
const NTT_POOL_LEAST64: usize = unwrap_or_max(bigbits_ntt::Tuning::min_preset_pool_from64());

/// Section `ntt` knobs, read once per call.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttKnobs {
    /// Pool width tuned at; `0` means untuned.
    pub threads: usize,
    pub pool_from: usize,
    pub pool_from64: u64,
    pub split_from: usize,
    pub cut_light: (usize, usize),
    pub load_top_from: usize,
    pub chunk_from: u64,
    pub wide: u64,
    pub trip: u64,
    pub device_from: u64,
    pub device_group: u32,
    pub device_wide: u64,
    pub device_native64: u32,
    pub device_spec_from: u64,
}

impl NttKnobs {
    pub fn read() -> Self {
        use crate::tuning::k::ntt;
        NttKnobs {
            threads: ntt::threads(),
            pool_from: ntt::pool_from(),
            pool_from64: ntt::pool_from64(),
            split_from: ntt::split_from(),
            cut_light: (ntt::cut_light_least(), ntt::cut_light_count()),
            load_top_from: ntt::load_top_from(),
            chunk_from: ntt::chunk_from(),
            wide: ntt::wide(),
            trip: ntt::trip(),
            device_from: ntt::device_from(),
            device_group: ntt::device_group() as u32,
            device_wide: ntt::device_wide(),
            device_native64: ntt::device_native64() as u32,
            device_spec_from: ntt::device_spec_from(),
        }
    }

    /// `bigbits_ntt::Tuning` for `width` threads; falls back to crate preset when untuned.
    pub fn at(&self, width: usize) -> bigbits_ntt::Tuning {
        let preset = bigbits_ntt::Tuning::preset(width);
        if self.threads == 0 {
            return preset;
        }
        let mut tuned = preset
            .with_load_top_from(opt_ntt(self.load_top_from as u64))
            .with_chunk_from(opt_ntt(self.chunk_from))
            .with_wide(opt_ntt(self.wide));
        if width == self.threads && width > 1 {
            tuned = tuned
                .with_pool_from(opt_ntt(self.pool_from as u64))
                .with_pool_from64(opt_ntt(self.pool_from64))
                .with_split_from(opt_ntt(self.split_from as u64))
                .with_cut_light(bigbits_ntt::Cut {
                    least: self.cut_light.0,
                    count: self.cut_light.1,
                })
                .with_trip(opt_ntt(self.trip));
        }
        if GPU_ENABLED {
            tuned = tuned
                .with_device_group(self.device_group)
                .with_device_wide(opt_ntt(self.device_wide))
                .with_device_native64(self.device_native64);
            if width == self.threads {
                tuned = tuned.with_device_from(opt_ntt(self.device_from));
            }
        }
        tuned
    }

    /// Max coefficients an NTT call can take without reaching any pool floor (30-bit `27/8 * points < from`,
    /// and 60-bit `3/2 * points < from64` once `wide` enables the 60-bit tier).
    #[cfg(feature = "std")]
    pub fn calm(&self) -> usize {
        #[inline(always)]
        const fn tier_calm(
            preset_least: usize,
            tuned_raw: u64,
            threads: usize,
            slope: usize,
            extra: usize,
            num: usize,
            den: usize,
        ) -> usize {
            let tuned = if threads > 1 {
                unwrap_or_max(opt_ntt(tuned_raw))
            } else {
                usize::MAX
            };
            let from = if preset_least < tuned {
                preset_least
            } else {
                tuned
            };
            let max_points = (from / den) * num + ((from % den) * num) / den;
            max_points.saturating_sub(extra + 1) / slope
        }

        let calm32 = tier_calm(
            NTT_POOL_LEAST,
            self.pool_from as u64,
            self.threads,
            bigbits_ntt::SpectrumPlan::TABLE_SLOPE32 / 2,
            bigbits_ntt::SpectrumPlan::TABLE_EXTRA32,
            8,
            27,
        );
        if self.threads != 0 {
            if let Some(w) = opt_ntt(self.wide) {
                let calm64 = tier_calm(
                    NTT_POOL_LEAST64,
                    self.pool_from64,
                    self.threads,
                    bigbits_ntt::SpectrumPlan::TABLE_SLOPE64 / 2,
                    bigbits_ntt::SpectrumPlan::TABLE_EXTRA64,
                    2,
                    3,
                );
                return calm32.min(calm64.max(w.saturating_sub(1)));
            }
        }
        calm32
    }

    #[cfg(feature = "std")]
    #[inline(always)]
    fn gpu_from(&self, raw: u64) -> Option<usize> {
        if GPU_ENABLED && self.threads != 0 {
            opt_ntt(raw)
        } else {
            None
        }
    }

    #[cfg(feature = "std")]
    pub fn gpu_product_from(&self) -> Option<usize> {
        self.gpu_from(self.device_from)
    }

    #[cfg(feature = "std")]
    pub fn gpu_spec_from(&self) -> Option<usize> {
        self.gpu_from(self.device_spec_from)
    }
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_calm() -> usize {
    NttKnobs::read().calm()
}

/// Dynamic NTT tuning for `coefs` coefficients; stays on 1 thread without starting rayon when calm.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_tuning(coefs: usize) -> bigbits_ntt::Tuning {
    let knobs = NttKnobs::read();
    let gpu_near = knobs.gpu_product_from().is_some_and(|from| coefs >= from);
    let width = if !gpu_near && coefs <= knobs.calm() {
        1
    } else {
        pool_width()
    };
    knobs.at(width)
}

/// Whether a dynamic NTT spectrum/cyclic call of `coefs` coefficients should try GPU offload.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_spec_uses_gpu(coefs: usize) -> bool {
    if !GPU_ENABLED {
        return false;
    }
    let knobs = NttKnobs::read();
    knobs.gpu_spec_from().is_some_and(|from| coefs >= from) && pool_width() == knobs.threads
}

/// Static NTT tuning: single-threaded, off pool and GPU.
#[doc(hidden)]
pub fn ntt_tuning_static() -> bigbits_ntt::Tuning {
    ntt_off_pool(&NttKnobs::read().at(1))
}

/// Strips pool and GPU dispatch from an NTT tuning (for static single-threaded entries).
#[doc(hidden)]
pub const fn ntt_off_pool(t: &bigbits_ntt::Tuning) -> bigbits_ntt::Tuning {
    t.with_pool_from(None)
        .with_pool_from64(None)
        .with_device_from(None)
}

/// Sentinel above `bigbits_fft::Tuning`'s 2^30 ceiling: maps to `None`.
#[cfg(feature = "std")]
#[doc(hidden)]
pub const FFT_NEVER: usize = 1 << 31;

/// One-thread FFT preset (zero rayon calls).
#[doc(hidden)]
pub const FFT_ONE: bigbits_fft::Tuning = bigbits_fft::Tuning::preset(1);

#[cfg(feature = "std")]
#[inline(always)]
const fn opt_fft(v: usize) -> Option<usize> {
    if v > (1 << 30) {
        None
    } else {
        Some(v)
    }
}

#[cfg(feature = "std")]
const fn min_opts(opts: [Option<usize>; 4]) -> usize {
    let (mut best, mut i) = (usize::MAX, 0);
    while i < 4 {
        if let Some(v) = opts[i] {
            if v < best {
                best = v;
            }
        }
        i += 1;
    }
    best
}

#[cfg(feature = "std")]
const FFT_PRESET_POOL_LEAST: usize = {
    let p = bigbits_fft::Tuning::preset(2);
    min_opts([
        p.par_pair_from(),
        p.par_fft_from(),
        p.par_chunk_from(),
        match p.par_linear_from() {
            Some(v) => Some(v / 4),
            None => None,
        },
    ])
};

/// Section `fft` knobs, read once per call.
#[cfg(feature = "std")]
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FftKnobs {
    pub enabled: bool,
    pub par_fft_grain: usize,
    pub par_fft_from: usize,
    pub par_pair_from: usize,
    pub par_chunk_from: usize,
    pub par_linear_from: usize,
}

#[cfg(feature = "std")]
impl FftKnobs {
    pub fn read() -> Self {
        use crate::tuning::k::fft;
        FftKnobs {
            enabled: fft::enabled(),
            par_fft_grain: fft::par_fft_grain(),
            par_fft_from: fft::par_fft_from(),
            par_pair_from: fft::par_pair_from(),
            par_chunk_from: fft::par_chunk_from(),
            par_linear_from: fft::par_linear_from(),
        }
    }

    /// `bigbits_fft::Tuning` for `width` threads (`width <= 1` always returns `FFT_ONE`).
    pub fn at(&self, width: usize) -> bigbits_fft::Tuning {
        if width <= 1 {
            return FFT_ONE;
        }
        let preset = bigbits_fft::Tuning::preset(width);
        if !self.enabled {
            return preset;
        }
        preset
            .with_par_fft_grain(self.par_fft_grain)
            .with_par_fft_from(opt_fft(self.par_fft_from))
            .with_par_pair_from(opt_fft(self.par_pair_from))
            .with_par_chunk_from(opt_fft(self.par_chunk_from))
            .with_par_linear_from(opt_fft(self.par_linear_from))
    }

    /// Complex-point count below which `bigbits-fft` never touches rayon (`par_linear_from` scaled by 1/4).
    pub fn calm_points(&self) -> usize {
        if !self.enabled {
            return FFT_PRESET_POOL_LEAST;
        }
        min_opts([
            opt_fft(self.par_pair_from),
            opt_fft(self.par_fft_from),
            opt_fft(self.par_chunk_from),
            opt_fft(self.par_linear_from).map(|v| v / 4),
        ])
    }
}

#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_calm_points() -> usize {
    FftKnobs::read().calm_points()
}

/// Dynamic FFT tuning for `points` complex points; stays on `FFT_ONE` without querying rayon when calm.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_tuning(points: usize) -> bigbits_fft::Tuning {
    let knobs = FftKnobs::read();
    if points < knobs.calm_points() {
        return FFT_ONE;
    }
    knobs.at(pool_width())
}

#[doc(hidden)]
pub const fn fft_tuning_static() -> bigbits_fft::Tuning {
    FFT_ONE
}

#[doc(hidden)]
pub const fn fft_off_pool(_t: &bigbits_fft::Tuning) -> bigbits_fft::Tuning {
    FFT_ONE
}

#[cfg(feature = "std")]
#[derive(Default)]
struct PoolBuf {
    // Invariant: `buf.len() == 0`, `init_len <= buf.capacity()`, and the first `init_len`
    // limbs of `buf`'s backing allocation hold initialized `u64` values.
    buf: Vec<MaybeUninit<u64>>,
    init_len: usize,
}

#[cfg(feature = "std")]
impl PoolBuf {
    #[inline]
    fn with_capacity(n: usize) -> Self {
        Self {
            buf: Vec::with_capacity(n),
            init_len: 0,
        }
    }

    // Grows an empty (`len == 0`) scratch vector to at least `n` limbs without `realloc`-copying
    // dead elements, preserving amortized doubling and overflow panic behavior. Resets `init_len`
    // before mutating `buf` so the invariant holds even if `reserve_exact` panics on overflow.
    #[inline]
    fn reserve_empty(&mut self, n: usize) {
        debug_assert_eq!(self.buf.len(), 0);
        if self.buf.capacity() >= n {
            return;
        }
        self.init_len = 0;
        if self.buf.capacity() > 0 {
            const MAX_CAP: usize = isize::MAX as usize / core::mem::size_of::<MaybeUninit<u64>>();
            let target = n.max(self.buf.capacity().saturating_mul(2).min(MAX_CAP));
            self.buf = Vec::new();
            self.buf.reserve_exact(target);
        } else {
            self.buf.reserve(n);
        }
    }
}

#[cfg(feature = "std")]
thread_local! {
    static SCRATCH_POOL: UnsafeCell<Vec<PoolBuf>> =
        const { UnsafeCell::new(Vec::new()) };
}

// Smallest pooled buffer whose capacity covers `n` limbs (best fit; ties favor higher `init_len`).
#[cfg(feature = "std")]
#[inline]
fn best_fit_index(pool: &[PoolBuf], n: usize) -> Option<usize> {
    let mut best: Option<(usize, usize, usize)> = None;
    for (i, pb) in pool.iter().enumerate() {
        let cap = pb.buf.capacity();
        if cap >= n
            && best.is_none_or(|(_, best_cap, best_init)| {
                cap < best_cap || (cap == best_cap && pb.init_len > best_init)
            })
        {
            best = Some((i, cap, pb.init_len));
            if cap == n && pb.init_len >= n {
                break;
            }
        }
    }
    best.map(|(i, _, _)| i)
}

// Best-fit index (smallest capacity >= n; ties favor higher `init_len`), falling back to the
// largest pooled buffer when none fits so small cache-hot buffers are preserved and pool RSS
// stays bounded.
#[cfg(feature = "std")]
#[inline]
fn select_pool_index(pool: &[PoolBuf], n: usize) -> Option<usize> {
    let mut best_fit: Option<(usize, usize, usize)> = None;
    let mut largest: Option<(usize, usize)> = None;
    for (i, pb) in pool.iter().enumerate() {
        let cap = pb.buf.capacity();
        if cap >= n {
            if best_fit.is_none_or(|(_, best_cap, best_init)| {
                cap < best_cap || (cap == best_cap && pb.init_len > best_init)
            }) {
                best_fit = Some((i, cap, pb.init_len));
                if cap == n && pb.init_len >= n {
                    return Some(i);
                }
            }
        } else if best_fit.is_none() && largest.is_none_or(|(_, max_cap)| cap > max_cap) {
            largest = Some((i, cap));
        }
    }
    best_fit.map(|(i, _, _)| i).or(largest.map(|(i, _)| i))
}

#[cfg(feature = "std")]
#[inline(always)]
fn split_init_off<'a>(rest: &mut &'a mut [u64], n: usize) -> &'a mut [u64] {
    let (head, tail) = core::mem::take(rest).split_at_mut(n);
    *rest = tail;
    head
}

// Thread-local pooled scratch vectors (len == 0; storage handed out via spare capacity and returned on drop).
#[cfg(feature = "std")]
pub struct DynScratch {
    buf: PoolBuf,
}

#[cfg(feature = "std")]
impl DynScratch {
    pub fn acquire() -> Self {
        let buf = SCRATCH_POOL
            .try_with(|cell| {
                // SAFETY: thread-local; no user code or re-entrant call runs while `pool` is borrowed.
                let pool = unsafe { &mut *cell.get() };
                pool.pop().unwrap_or_default()
            })
            .unwrap_or_default();
        debug_assert_eq!(buf.buf.len(), 0);
        debug_assert!(buf.init_len <= buf.buf.capacity());
        Self { buf }
    }

    /// Acquires a pooled buffer with capacity for at least `n` limbs (best-fit pop, else
    /// replaces the largest pooled buffer or allocates fresh).
    pub fn acquire_for(n: usize) -> Self {
        if n == 0 {
            return Self {
                buf: PoolBuf::default(),
            };
        }
        let popped = SCRATCH_POOL
            .try_with(|cell| {
                // SAFETY: thread-local; no user code or re-entrant call runs while `pool` is borrowed.
                let pool = unsafe { &mut *cell.get() };
                select_pool_index(pool, n).map(|idx| pool.swap_remove(idx))
            })
            .ok()
            .flatten();
        let mut buf = match popped {
            Some(b) => b,
            None => PoolBuf::with_capacity(n),
        };
        debug_assert_eq!(buf.buf.len(), 0);
        debug_assert!(buf.init_len <= buf.buf.capacity());
        if buf.buf.capacity() < n {
            buf.reserve_empty(n);
        }
        Self { buf }
    }

    #[inline]
    fn ensure_cap(&mut self, n: usize) {
        debug_assert_eq!(self.buf.buf.len(), 0);
        if self.buf.buf.capacity() < n {
            let _ = SCRATCH_POOL.try_with(|cell| {
                // SAFETY: thread-local; no user code or re-entrant call runs while `pool` is borrowed.
                let pool = unsafe { &mut *cell.get() };
                if let Some(idx) = best_fit_index(pool, n) {
                    if self.buf.buf.capacity() > 0 {
                        core::mem::swap(&mut self.buf, &mut pool[idx]);
                    } else {
                        self.buf = pool.swap_remove(idx);
                    }
                }
            });
            if self.buf.buf.capacity() < n {
                self.buf.reserve_empty(n);
            }
        }
    }

    /// First `n` limbs as uninitialized storage (filled with poison under `debug_assertions`).
    /// Does not preserve contents from previous requests on this guard.
    pub fn get_uninit(&mut self, n: usize) -> &mut [MaybeUninit<u64>] {
        self.ensure_cap(n);
        if n > 0 {
            // Caller may write `MaybeUninit::uninit()` into the returned slice, so invalidate
            // the initialized high-water mark before handing out uninit access.
            self.buf.init_len = 0;
        }
        let spare = &mut self.buf.buf.spare_capacity_mut()[..n];
        // SAFETY: `MaybeUninit<MaybeUninit<u64>>` is `#[repr(transparent)]` over
        // `MaybeUninit<u64>` with identical layout and validity.
        let slice = unsafe {
            core::slice::from_raw_parts_mut(spare.as_mut_ptr().cast::<MaybeUninit<u64>>(), n)
        };
        #[cfg(debug_assertions)]
        slice.fill(MaybeUninit::new(
            STATIC_SCRATCH_POISON.load(Ordering::Relaxed),
        ));
        slice
    }

    /// Consecutive uninitialized slices of the requested sizes.
    pub fn get_splits_uninit<const M: usize>(
        &mut self,
        sizes: [usize; M],
    ) -> [&mut [MaybeUninit<u64>]; M] {
        let mut rest = self.get_uninit(total(sizes.iter().copied()));
        sizes.map(|size| split_uninit_off(&mut rest, size))
    }

    // get_splits_uninit for a count known only at run time.
    pub fn get_split_vec_uninit(
        &mut self,
        sizes: impl Iterator<Item = usize> + Clone,
    ) -> Vec<&mut [MaybeUninit<u64>]> {
        let mut rest = self.get_uninit(total(sizes.clone()));
        sizes
            .map(|size| split_uninit_off(&mut rest, size))
            .collect()
    }

    /// First `n` limbs as initialized `&mut [u64]` with unspecified contents (filled with
    /// poison under `debug_assertions`). Warm pooled reuse (`n <= init_len`) runs in O(1)
    /// with zero writes in release builds; growing initializes only `[init_len..n]`.
    #[inline]
    pub fn get_init(&mut self, n: usize) -> &mut [u64] {
        #[cfg(not(debug_assertions))]
        if n <= self.buf.init_len {
            debug_assert_eq!(self.buf.buf.len(), 0);
            debug_assert!(self.buf.init_len <= self.buf.buf.capacity());
            let ptr = self.buf.buf.spare_capacity_mut().as_mut_ptr().cast::<u64>();
            // SAFETY: `n <= self.buf.init_len <= self.buf.buf.capacity()`, `buf.len() == 0`,
            // and `0..self.buf.init_len` holds initialized `u64` values across reuse.
            return unsafe { core::slice::from_raw_parts_mut(ptr, n) };
        }
        self.get_init_cold(n)
    }

    #[cfg_attr(not(debug_assertions), cold)]
    #[inline(never)]
    fn get_init_cold(&mut self, n: usize) -> &mut [u64] {
        self.ensure_cap(n);
        #[cfg(debug_assertions)]
        {
            let spare = &mut self.buf.buf.spare_capacity_mut()[..n];
            // SAFETY: `MaybeUninit<MaybeUninit<u64>>` has identical layout to `MaybeUninit<u64>`.
            let slice = unsafe {
                core::slice::from_raw_parts_mut(spare.as_mut_ptr().cast::<MaybeUninit<u64>>(), n)
            };
            slice.fill(MaybeUninit::new(
                STATIC_SCRATCH_POISON.load(Ordering::Relaxed),
            ));
            if n > self.buf.init_len {
                self.buf.init_len = n;
            }
            // SAFETY: every element of `slice` was just initialized with poison.
            unsafe { assume_init_mut(slice) }
        }
        #[cfg(not(debug_assertions))]
        {
            let ptr = self.buf.buf.spare_capacity_mut().as_mut_ptr().cast::<u64>();
            if n > self.buf.init_len {
                // SAFETY: `self.buf.init_len < n <= self.buf.buf.capacity()`, `ptr` is valid for
                // `n` `u64` limbs, and zero bytes are a valid `u64`.
                unsafe {
                    core::ptr::write_bytes(ptr.add(self.buf.init_len), 0, n - self.buf.init_len);
                }
                self.buf.init_len = n;
            }
            // SAFETY: `n <= self.buf.init_len <= self.buf.buf.capacity()`, and `0..self.buf.init_len`
            // holds initialized `u64` values across reuse.
            unsafe { core::slice::from_raw_parts_mut(ptr, n) }
        }
    }

    /// Consecutive initialized slices of the requested sizes (unspecified contents;
    /// filled with poison under `debug_assertions`).
    #[inline]
    pub fn get_splits_init<const M: usize>(&mut self, sizes: [usize; M]) -> [&mut [u64]; M] {
        let mut rest = self.get_init(total(sizes.iter().copied()));
        sizes.map(|size| split_init_off(&mut rest, size))
    }

    /// `get_splits_init` for a count known only at run time.
    pub fn get_split_vec_init(
        &mut self,
        sizes: impl Iterator<Item = usize> + Clone,
    ) -> Vec<&mut [u64]> {
        let mut rest = self.get_init(total(sizes.clone()));
        sizes.map(|size| split_init_off(&mut rest, size)).collect()
    }
}

/// Zero-initializes `buf` and returns it as `&mut [u64]`.
#[inline(always)]
pub fn init_zero(buf: &mut [MaybeUninit<u64>]) -> &mut [u64] {
    // SAFETY: zero bytes are a valid `u64` (0) and `buf.as_mut_ptr()` is valid for `buf.len()` limbs.
    unsafe {
        core::ptr::write_bytes(buf.as_mut_ptr(), 0, buf.len());
        assume_init_mut(buf)
    }
}

/// Fills `buf` with `val` and returns it as `&mut [u64]`.
#[inline(always)]
pub fn init_fill(buf: &mut [MaybeUninit<u64>], val: u64) -> &mut [u64] {
    buf.fill(MaybeUninit::new(val));
    // SAFETY: every element of `buf` was just initialized with `val`.
    unsafe { assume_init_mut(buf) }
}

/// Copies `src` into `dst` (panicking if lengths differ) and returns `dst` as `&mut [u64]`.
#[inline(always)]
pub fn init_copy<'a>(dst: &'a mut [MaybeUninit<u64>], src: &[u64]) -> &'a mut [u64] {
    assert_eq!(
        dst.len(),
        src.len(),
        "init_copy length mismatch: dst has {} limbs, src has {}",
        dst.len(),
        src.len()
    );
    // SAFETY: `dst` and `src` have equal length and cannot overlap (`&mut` vs `&`); copying
    // initializes every element of `dst`.
    unsafe {
        core::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u64>(), src.len());
        assume_init_mut(dst)
    }
}

/// Splits the first `n` uninitialized limbs off `rest`, leaving the remainder in `rest`.
#[inline(always)]
pub fn split_uninit_off<'a>(
    rest: &mut &'a mut [MaybeUninit<u64>],
    n: usize,
) -> &'a mut [MaybeUninit<u64>] {
    assert!(
        n <= rest.len(),
        "split_uninit_off request of {n} limbs exceeds remaining {} limbs",
        rest.len()
    );
    let (head, tail) = core::mem::take(rest).split_at_mut(n);
    *rest = tail;
    head
}

/// Reinterprets `buf` as an initialized `&mut [u64]`.
///
/// # Safety
/// Every element of `buf` must have been initialized.
#[inline(always)]
pub unsafe fn assume_init_mut(buf: &mut [MaybeUninit<u64>]) -> &mut [u64] {
    // SAFETY: `MaybeUninit<u64>` has the exact same layout as `u64`, and the caller guarantees
    // every element is initialized.
    unsafe { core::slice::from_raw_parts_mut(buf.as_mut_ptr().cast::<u64>(), buf.len()) }
}

/// Reinterprets `buf` as an initialized `&[u64]`.
///
/// # Safety
/// Every element of `buf` must have been initialized.
#[inline(always)]
pub unsafe fn assume_init_ref(buf: &[MaybeUninit<u64>]) -> &[u64] {
    // SAFETY: `MaybeUninit<u64>` has the exact same layout as `u64`, and the caller guarantees
    // every element is initialized.
    unsafe { core::slice::from_raw_parts(buf.as_ptr().cast::<u64>(), buf.len()) }
}

// The limbs a split's sizes ask for together.
#[inline(always)]
fn total(mut sizes: impl Iterator<Item = usize>) -> usize {
    sizes
        .try_fold(0usize, |sum, size| sum.checked_add(size))
        .expect("scratch split size overflow")
}

#[cfg(feature = "std")]
impl Drop for DynScratch {
    fn drop(&mut self) {
        let mut pb = core::mem::take(&mut self.buf);
        if pb.buf.capacity() == 0 {
            return;
        }
        pb.buf.clear();
        debug_assert!(pb.init_len <= pb.buf.capacity());
        let _ = SCRATCH_POOL.try_with(|cell| {
            // SAFETY: thread-local; no user code or re-entrant call runs while `pool` is borrowed.
            let pool = unsafe { &mut *cell.get() };
            pool.push(pb);
        });
    }
}

#[cfg(debug_assertions)]
static STATIC_SCRATCH_POISON: AtomicU64 = AtomicU64::new(0x5CA7_C4ED_5CA7_C4ED);

#[cfg(debug_assertions)]
#[doc(hidden)]
pub fn static_scratch_poison(pattern: u64) -> u64 {
    STATIC_SCRATCH_POISON.swap(pattern, Ordering::Relaxed)
}

// Uninitialized stack scratch of `C * K * N + E` contiguous limbs (`repr(C)` places `tail` after `body`).
#[repr(C)]
pub struct StaticScratch<const N: usize, const K: usize = 1, const E: usize = 0, const C: usize = 1>
{
    body: [[[MaybeUninit<u64>; N]; K]; C],
    tail: [MaybeUninit<u64>; E],
}

impl<const N: usize, const K: usize, const E: usize, const C: usize> StaticScratch<N, K, E, C> {
    pub const LEN: usize = N * K * C + E;

    // SAFETY: every field is MaybeUninit.
    const UNINIT: Self = unsafe { MaybeUninit::<Self>::uninit().assume_init() };

    #[inline(always)]
    pub const fn new() -> Self {
        Self::UNINIT
    }

    /// First `n` limbs as uninitialized storage (filled with poison under `debug_assertions`).
    #[inline(always)]
    pub fn get_uninit(&mut self, n: usize) -> &mut [MaybeUninit<u64>] {
        const {
            assert!(
                core::mem::size_of::<Self>()
                    == Self::LEN * core::mem::size_of::<MaybeUninit<u64>>()
            );
            assert!(core::mem::align_of::<Self>() == core::mem::align_of::<MaybeUninit<u64>>());
        }
        assert!(
            n <= Self::LEN,
            "static scratch request of {n} limbs exceeds its {} limbs",
            Self::LEN
        );
        // SAFETY: `body` + `tail` are `LEN` contiguous `MaybeUninit<u64>` limbs with no padding,
        // `self` is properly aligned for `u64`, and `n <= LEN`.
        let limbs = unsafe {
            core::slice::from_raw_parts_mut((self as *mut Self).cast::<MaybeUninit<u64>>(), n)
        };
        #[cfg(debug_assertions)]
        limbs.fill(MaybeUninit::new(
            STATIC_SCRATCH_POISON.load(Ordering::Relaxed),
        ));
        limbs
    }

    /// Consecutive uninitialized slices of the requested sizes.
    #[inline(always)]
    pub fn get_splits_uninit<const M: usize>(
        &mut self,
        sizes: [usize; M],
    ) -> [&mut [MaybeUninit<u64>]; M] {
        let mut rest = self.get_uninit(total(sizes.iter().copied()));
        sizes.map(|size| split_uninit_off(&mut rest, size))
    }

    /// `K` uninitialized buffers of `N` limbs each.
    #[inline(always)]
    pub fn rows_uninit(&mut self) -> [&mut [MaybeUninit<u64>]; K] {
        self.get_splits_uninit([N; K])
    }
}

pub mod net {
    //! Runtime dispatch MLP (`f32`, 1 ReLU hidden layer, `core`-only, NEON/SSE2 4-wide dense layer).

    /// Position in its power-of-two octave `[0, 1)` to 23 bits; `0.0` for `0`.
    #[inline(always)]
    pub fn octave(x: u64) -> f32 {
        let x = x.max(1);
        ((x << x.leading_zeros() << 1) >> 41) as f32 * (1.0 / (1u64 << 23) as f32)
    }

    /// Piecewise-linear log2 (exponent + `octave`, within 0.086 of `log2`); `0.0` for `0`.
    #[inline(always)]
    pub fn plog2(x: u64) -> f32 {
        (63 - x.max(1).leading_zeros()) as f32 + octave(x)
    }

    /// Flat weight count for an `i`-`h`-`o` MLP (`W1`, `b1`, `W2`, `b2`).
    pub const fn len(i: usize, h: usize, o: usize) -> usize {
        i * h + h + h * o + o
    }

    // Dense layer `b + x * w` (O a multiple of 4): 4-wide SIMD with 4 accumulators on AArch64/x86-64.
    #[inline(always)]
    fn layer<const I: usize, const O: usize>(
        w: &[[f32; O]; I],
        b: &[f32; O],
        x: &[f32; I],
    ) -> [f32; O] {
        #[cfg(all(not(miri), any(target_arch = "aarch64", target_arch = "x86_64")))]
        {
            const { assert!(O % 4 == 0) };
            macro_rules! simd_layer {
                ($load:ident, $zero:expr, |$acc:ident, $wv:ident, $xv:ident| $fma:expr, $add:ident, $store:ident) => {{
                    let mut out = [0f32; O];
                    let mut c = 0;
                    while c < O {
                        // SAFETY: c + 4 <= O (every row of w, b, and out); x86-64 mandates SSE2.
                        unsafe {
                            let mut a = [$load(b.as_ptr().add(c)), $zero, $zero, $zero];
                            macro_rules! mac {
                                ($lane:expr, $idx:expr) => {{
                                    let ($acc, $wv, $xv) =
                                        (a[$lane], $load(w[$idx].as_ptr().add(c)), x[$idx]);
                                    a[$lane] = $fma;
                                }};
                            }
                            let mut i = 0;
                            while i + 4 <= I {
                                mac!(0, i);
                                mac!(1, i + 1);
                                mac!(2, i + 2);
                                mac!(3, i + 3);
                                i += 4;
                            }
                            let mut k = 0;
                            while i < I {
                                mac!(k, i);
                                i += 1;
                                k += 1;
                            }
                            $store(
                                out.as_mut_ptr().add(c),
                                $add($add(a[0], a[1]), $add(a[2], a[3])),
                            );
                        }
                        c += 4;
                    }
                    out
                }};
            }
            #[cfg(target_arch = "aarch64")]
            {
                use core::arch::aarch64::{
                    vaddq_f32, vdupq_n_f32, vfmaq_n_f32, vld1q_f32, vst1q_f32,
                };
                simd_layer!(
                    vld1q_f32,
                    vdupq_n_f32(0.0),
                    |acc, wv, xv| vfmaq_n_f32(acc, wv, xv),
                    vaddq_f32,
                    vst1q_f32
                )
            }
            #[cfg(target_arch = "x86_64")]
            {
                use core::arch::x86_64::{
                    _mm_add_ps, _mm_loadu_ps, _mm_mul_ps, _mm_set1_ps, _mm_setzero_ps,
                    _mm_storeu_ps,
                };
                simd_layer!(
                    _mm_loadu_ps,
                    _mm_setzero_ps(),
                    |acc, wv, xv| _mm_add_ps(acc, _mm_mul_ps(wv, _mm_set1_ps(xv))),
                    _mm_add_ps,
                    _mm_storeu_ps
                )
            }
        }
        #[cfg(any(miri, not(any(target_arch = "aarch64", target_arch = "x86_64"))))]
        {
            let mut out = *b;
            for i in 0..I {
                for o in 0..O {
                    out[o] += w[i][o] * x[i];
                }
            }
            out
        }
    }

    /// Evaluates `w` (`len(I, H, O)` flat weights) on `x` and returns the `O` output logits.
    #[inline]
    pub fn logits<const I: usize, const H: usize, const O: usize>(
        w: &[f32],
        x: &[f32; I],
    ) -> [f32; O] {
        assert_eq!(w.len(), len(I, H, O), "a network of {I}-{H}-{O}");
        // SAFETY: `w.len() == I*H + H + H*O + O` (asserted) and nested arrays are contiguous `f32`s.
        let (w1, b1, w2, b2) = unsafe {
            let p = w.as_ptr();
            (
                &*(p as *const [[f32; H]; I]),
                &*(p.add(I * H) as *const [f32; H]),
                &*(p.add(I * H + H) as *const [[f32; O]; H]),
                &*(p.add(I * H + H + H * O) as *const [f32; O]),
            )
        };
        let mut hidden = layer(w1, b1, x);
        for v in &mut hidden {
            *v = v.max(0.0);
        }
        layer(w2, b2, &hidden)
    }

    /// Returns the index `< K` with the largest logit among entries where `can[k]` is true.
    #[inline]
    pub fn pick<const I: usize, const H: usize, const O: usize, const K: usize>(
        w: &[f32],
        x: &[f32; I],
        can: [bool; K],
    ) -> usize {
        const { assert!(K > 0 && K <= O) };
        let z = logits::<I, H, O>(w, x);
        let mut best = usize::MAX;
        for k in 0..K {
            if can[k]
                && (best == usize::MAX || (z[best].is_nan() && !z[k].is_nan()) || z[k] > z[best])
            {
                best = k;
            }
        }
        assert!(best != usize::MAX, "no algorithm is allowed");
        best
    }
}
