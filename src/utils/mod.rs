use core::cell::{Cell, RefCell};
use core::mem::MaybeUninit;
#[cfg(debug_assertions)]
use core::sync::atomic::{AtomicU64, Ordering};

pub mod consts;
pub mod div;
#[doc(hidden)]
pub mod fmath;
pub mod mul;
pub mod net;
pub mod series;
pub mod sqrt;
pub mod theta_plan;
pub mod trans;
pub mod utils;
pub mod verify;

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

// Row kernels on out[..l.len()]: += s l (add) and = s l (set) return the limb that belongs at
// out[l.len()], -= s l (sub) the borrow owed by it. diag is a square's last pass: out[..2n - 1] =
// 2 out + bit + Σ x[k]² B^(2k) for x of n >= 1 limbs and bit 0 or 1, returning the limb that
// belongs at out[2n - 1]; plain Rust by default. Base runs on every CPU of the architecture
// (AArch64 asm, plain Rust elsewhere); Adx's mulx/adcx/adox rows (x86) assemble only inside
// bmi2/adx functions, which can't inline into others. The impls live in utils.rs with the asm.
pub(crate) trait Rows {
    unsafe fn add(s: u64, l: &[u64], out: &mut [u64]) -> u64;
    unsafe fn set(s: u64, l: &[u64], out: &mut [u64]) -> u64;
    unsafe fn sub(s: u64, l: &[u64], out: &mut [u64]) -> u64;

    #[inline(always)]
    unsafe fn diag(x: &[u64], out: &mut [u64], bit: u64) -> u64 {
        utils::double_add_sqr_diag(x, out, bit)
    }
}

pub(crate) struct Base;

#[cfg(target_arch = "x86_64")]
pub(crate) struct Adx;

// Two x86-64 kernels park values in xmm registers (mul_prim2_adx, div_prim2_asm), static code's
// among them, and a target with no operating system has SSE off (x86_64-unknown-none).
#[cfg(all(target_arch = "x86_64", not(target_feature = "sse2")))]
compile_error!(
    "BigBits' x86-64 kernels need SSE2, which this target has off: build with \
     RUSTFLAGS=\"-C target-feature=+sse2\""
);

// Whether the CPU has BMI2 and ADX, which the Adx rows need: known where the build turns both
// on, and asked of the CPU once otherwise (a byte's load after the first call). In `core`
// alone, as static code has no `std` to ask: `test_adx_is_found_as_std_finds_it` holds it to
// `is_x86_feature_detected!`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub(crate) fn adx_available() -> bool {
    #[cfg(all(target_feature = "bmi2", target_feature = "adx"))]
    {
        true
    }
    #[cfg(not(all(target_feature = "bmi2", target_feature = "adx")))]
    {
        use core::sync::atomic::{AtomicU8, Ordering};
        // 0 before the CPU is asked, then 1 (neither, or one alone) or 2 (both). Two threads
        // that both ask first store the same byte.
        static FOUND: AtomicU8 = AtomicU8::new(0);
        #[cold]
        #[inline(never)]
        fn ask() -> bool {
            let found = adx_on_cpu();
            FOUND.store(1 + found as u8, Ordering::Relaxed);
            found
        }
        match FOUND.load(Ordering::Relaxed) {
            0 => ask(),
            found => found == 2,
        }
    }
}

// CPUID leaf 7's BMI2 and ADX bits. Both are instructions on the general registers, so nothing
// of the system's is asked (no XGETBV, where a wider register's lanes need it). Under SGX
// nothing is asked at all (CPUID faults in an enclave) and the base rows run.
//
// `__cpuid` is a safe fn on newer toolchains and was an unsafe one: the block builds on either.
#[cfg(target_arch = "x86_64")]
#[cfg_attr(all(target_feature = "bmi2", target_feature = "adx", not(test)), allow(dead_code))]
#[allow(unused_unsafe)]
pub(crate) fn adx_on_cpu() -> bool {
    use core::arch::x86_64::{__cpuid, __cpuid_count};
    if cfg!(target_env = "sgx") {
        return false;
    }
    // SAFETY: every x86-64 CPU has CPUID.
    let seven = unsafe {
        if __cpuid(0).eax < 7 {
            return false;
        }
        __cpuid_count(7, 0).ebx
    };
    const BMI2: u32 = 1 << 8;
    const ADX: u32 = 1 << 19;
    seven & (BMI2 | ADX) == BMI2 | ADX
}

// rows_dispatch!(fn name(args) -> ret = body) defines name, which runs body::<Adx> inside a
// bmi2/adx copy when the CPU has both (and the optional `if cond` holds), else body::<Base>.
// body is a safe function generic over K: Rows, written once; each copy fixes its rows at
// compile time, so the asm inlines into the whole operation and only the CPU check runs per
// call of name.
macro_rules! rows_dispatch {
    ($(#[$attr:meta])* $vis:vis fn $name:ident($($arg:ident: $ty:ty),* $(,)?) -> $ret:ty
        = $body:ident $(if $cond:expr)?) => {
        $(#[$attr])*
        $vis fn $name($($arg: $ty),*) -> $ret {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "bmi2,adx")]
                fn adx($($arg: $ty),*) -> $ret {
                    $body::<$crate::utils::Adx>($($arg),*)
                }
                if true $(&& $cond)? && $crate::utils::adx_available() {
                    return unsafe { adx($($arg),*) };
                }
            }
            // The rows every CPU runs, optimized on their own before being inlined, with name's
            // attributes, so an #[inline(always)] name inlines this copy into its callers too.
            $(#[$attr])*
            fn base($($arg: $ty),*) -> $ret {
                $body::<$crate::utils::Base>($($arg),*)
            }
            base($($arg),*)
        }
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

/// Compile-time FFT verification policy selected via Cargo features (`fft-verify-{40,80,120,160,200}`).
/// Default (no `fft-verify-*` feature enabled) is `Verification::Exact`. Under Cargo's additive
/// feature unification, the strongest enabled security tier wins. Works in both `std` and `no_std`.
pub const FFT_VERIFICATION: bigbits_fft::Verification = {
    if cfg!(feature = "fft-verify-200") {
        bigbits_fft::Verification::Bits200
    } else if cfg!(feature = "fft-verify-160") {
        bigbits_fft::Verification::Bits160
    } else if cfg!(feature = "fft-verify-120") {
        bigbits_fft::Verification::Bits120
    } else if cfg!(feature = "fft-verify-80") {
        bigbits_fft::Verification::Bits80
    } else if cfg!(feature = "fft-verify-40") {
        bigbits_fft::Verification::Bits40
    } else {
        bigbits_fft::Verification::Exact
    }
};

/// Normalized security tier for neural-network inputs (`0.0` for `Exact`, `0.2..=1.0` for
/// `Bits40..=Bits200`).
pub const FFT_VERIFY_NORM: f32 = {
    if cfg!(feature = "fft-verify-200") {
        1.0
    } else if cfg!(feature = "fft-verify-160") {
        0.8
    } else if cfg!(feature = "fft-verify-120") {
        0.6
    } else if cfg!(feature = "fft-verify-80") {
        0.4
    } else if cfg!(feature = "fft-verify-40") {
        0.2
    } else {
        0.0
    }
};

/// Whether this build was compiled with opt-in GPU acceleration (`--features gpu`).
pub const GPU_ENABLED: bool = cfg!(feature = "gpu");

/// Whether `bigbits_fft::Product` can run an operand pair `(la, lb)` under this build's
/// `FFT_VERIFICATION` policy: guaranteed or formally checked under `Exact`, plus verifiable under
/// any probabilistic `fft-verify-*` tier.
#[inline(always)]
pub const fn fft_product_allowed(la: usize, lb: usize) -> bool {
    if matches!(FFT_VERIFICATION, bigbits_fft::Verification::Exact) {
        bigbits_fft::Product::is_guaranteed(la, lb) || bigbits_fft::Product::is_checked(la, lb)
    } else {
        bigbits_fft::Product::is_guaranteed(la, lb)
            || bigbits_fft::Product::is_checked(la, lb)
            || bigbits_fft::Product::is_verifiable(la, lb)
    }
}

// [u64; N] slots theta_static keeps for its powers, a capacity. Its least-work plan must fit (to
// T = 9) and its parallel plan runs only if it fits too (to T = 6).
pub const THETA_STATIC_SLOTS: usize = 8;

// The dynamic entries' parallel sections run on rayon's global pool (docs/parallel.md). Every
// two-way split goes through `join`, and every branch of a section through `section`.

#[cfg(feature = "std")]
static CONFIGURED_THREADS: core::sync::atomic::AtomicUsize = core::sync::atomic::AtomicUsize::new(0);

#[cfg(feature = "std")]
thread_local! {
    // Whether set_threads made this thread one of the pool's.
    static MEMBER: Cell<bool> = const { Cell::new(false) };
    // Whether the running code is a branch of a parallel section.
    static SECTION: Cell<bool> = const { Cell::new(false) };
}

/// [`set_threads`] came after the pool had started.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ThreadsError {
    /// The threads the pool is running with.
    pub threads: usize,
}

impl core::fmt::Display for ThreadsError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        write!(f, "the pool is already running with {} thread(s)", self.threads)
    }
}

impl core::error::Error for ThreadsError {}

/// Starts the pool the parallel sections run on with `threads` threads, the calling thread
/// among them. 1 is single-threaded: nothing is spawned and every call stays on its caller.
/// 0 is every CPU (or `RAYON_NUM_THREADS`, as rayon reads it).
///
/// Call it once, before anything else, from the thread that will call the library. The pool is
/// rayon's global one, which starts once: at this call, at the library's first parallel section,
/// or at the program's own first use of rayon, whichever comes first. After that this returns
/// the count in force and changes nothing.
///
/// Without this call the library still runs in parallel, on rayon's pool as rayon starts it, but
/// a parallel section started on your thread is handed to a pool thread while yours waits: about
/// 12 us a section on an M1. A member starts its sections in place. Only the calling thread
/// becomes a member; other threads calling the library work as they would without the call.
#[cfg(feature = "std")]
pub fn set_threads(threads: usize) -> Result<(), ThreadsError> {
    match rayon::ThreadPoolBuilder::new().num_threads(threads).use_current_thread().build_global() {
        Ok(()) => {
            MEMBER.set(true);
            let actual = if threads == 1 { 1 } else { rayon::current_num_threads() };
            CONFIGURED_THREADS.store(actual, core::sync::atomic::Ordering::Relaxed);
            Ok(())
        }
        Err(_) => Err(ThreadsError { threads: rayon::current_num_threads() }),
    }
}

// Active thread pool width. Fast-paths `set_threads(1)` without querying rayon.
#[cfg(feature = "std")]
#[inline(always)]
pub(crate) fn pool_width() -> usize {
    let configured = CONFIGURED_THREADS.load(core::sync::atomic::Ordering::Relaxed);
    if configured == 1 {
        return 1;
    }
    rayon::current_num_threads()
}

// Runs f as a branch of a parallel section, on whichever thread takes it.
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

// in_section from its parts: in a section's branch, or anywhere on a pool's own worker.
#[cfg(feature = "std")]
pub(crate) fn nested(section: bool, member: bool, on_pool: bool) -> bool {
    section || (!member && on_pool)
}

/// Whether a parallel section started here would be nested in another. False at a caller's top
/// level, whether the caller is outside the pool or a member through [`set_threads`]: the gates
/// and the series' equation treat the two alike, as they were tuned from outside.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn in_section() -> bool {
    nested(SECTION.get(), MEMBER.get(), rayon::current_thread_index().is_some())
}

// a and b, in parallel on the pool.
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

// join on a pool of `threads` threads. On one they run in turn where they are: rayon would hand
// a join started outside the pool to its lone worker and wait for it.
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

// The NTT's tuning: what every plan of the bigbits-ntt crate is made under (docs/mul.md, "The
// NTT"). The crate has measured rows by pool width (`Tuning::preset`), and where its work goes to
// the pool is the tuning's `pool_from`, in the points its transforms go over. The `ntt` section's
// knobs go over the row where it was tuned (NttKnobs).

/// Sentinel threshold at or above which an optional NTT threshold knob maps to `None` ("never").
#[doc(hidden)]
pub const NTT_NEVER: u64 = 1u64 << 40;

#[inline(always)]
const fn opt_ntt_u64(v: u64) -> Option<usize> {
    if v >= NTT_NEVER {
        None
    } else if v > usize::MAX as u64 {
        None
    } else {
        Some(v as usize)
    }
}

#[inline(always)]
const fn opt_ntt_usize(v: usize) -> Option<usize> {
    if (v as u64) >= NTT_NEVER {
        None
    } else {
        Some(v)
    }
}

/// The crate's preset for one thread, which never touches the pool: the `ntt` section left out.
#[doc(hidden)]
pub const NTT_ONE: bigbits_ntt::Tuning = bigbits_ntt::Tuning::preset(1);

// The least work at which any pool width's preset takes a call to the pool, directly from the crate.
const NTT_POOL_LEAST: usize = match bigbits_ntt::Tuning::min_preset_pool_from() {
    Some(v) => v,
    None => usize::MAX,
};

// The most coefficients a plan can have with no call on it reaching a pool floor of `from` points
// of work: a 30-bit product's work is 3n + 3/8 n = 27/8 n (the convolutions plus the CRT pass),
// and a plan of n coefficients has at most SLOPE / 2 n + EXTRA points.
const fn ntt_calm_under(from: usize) -> usize {
    let (slope, extra) = (bigbits_ntt::SpectrumPlan::TABLE_SLOPE32 / 2, bigbits_ntt::SpectrumPlan::TABLE_EXTRA32);
    // `27 * points / 8 < from` => `points <= (from * 8) / 27`.
    let max_points = ((from as u128).saturating_mul(8) / 27) as usize;
    max_points.saturating_sub(extra + 1) / slope
}

/// The `ntt` section's knobs, read once a call: the crate's `Tuning` fields a tune here times
/// (`src/tuning/schema.rs`, section `ntt`).
#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NttKnobs {
    /// The pool's width the section was tuned at; 0 is untuned, and the rest is then unread.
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

    /// The tuning of every NTT plan on a pool of `width` threads. Untuned it is the crate's
    /// preset for the width (GPU disabled). Tuned, `load_top_from` applies at every width,
    /// width-tuned CPU fields (`chunk_from`, `wide`, and on multi-thread pools `pool_from`,
    /// `pool_from64`, `split_from`, `cut_light`, `trip`) apply at the width they were swept at,
    /// and GPU fields apply only in `gpu` builds (`device_from` at the tuned width; hardware shape
    /// knobs `device_group`, `device_wide`, `device_native64` at every width).
    pub fn at(&self, width: usize) -> bigbits_ntt::Tuning {
        let preset = bigbits_ntt::Tuning::preset(width);
        if self.threads == 0 {
            return preset;
        }
        let mut tuned = preset.with_load_top_from(opt_ntt_usize(self.load_top_from));
        if width == self.threads {
            tuned = tuned
                .with_chunk_from(opt_ntt_u64(self.chunk_from))
                .with_wide(opt_ntt_u64(self.wide));
            if width > 1 {
                let (least, count) = self.cut_light;
                tuned = tuned
                    .with_pool_from(opt_ntt_usize(self.pool_from))
                    .with_pool_from64(opt_ntt_u64(self.pool_from64))
                    .with_split_from(opt_ntt_usize(self.split_from))
                    .with_cut_light(bigbits_ntt::Cut { least, count })
                    .with_trip(opt_ntt_u64(self.trip));
            }
        }
        if GPU_ENABLED {
            tuned = tuned
                .with_device_group(self.device_group)
                .with_device_wide(opt_ntt_u64(self.device_wide))
                .with_device_native64(self.device_native64);
            if width == self.threads {
                tuned = tuned.with_device_from(opt_ntt_u64(self.device_from));
            }
        }
        tuned
    }

    /// The most coefficients an NTT call can have and never reach the pool, on a pool of any
    /// width: under the least floor of the crate's rows and of the section's own.
    pub fn calm(&self) -> usize {
        let tuned = if self.threads > 1 {
            opt_ntt_usize(self.pool_from).unwrap_or(usize::MAX)
        } else {
            usize::MAX
        };
        ntt_calm_under(NTT_POOL_LEAST.min(tuned))
    }

    /// Whether a dynamic NTT product/square of `coefs` coefficients should try the GPU.
    /// Always false without the `gpu` feature or when `threads == 0` (untuned).
    #[cfg(feature = "std")]
    pub fn product_uses_gpu(&self, coefs: usize, width: usize) -> bool {
        if !GPU_ENABLED || self.threads == 0 || width != self.threads {
            return false;
        }
        opt_ntt_u64(self.device_from).is_some_and(|from| coefs >= from)
    }

    /// The `device_from` threshold in coefficients when GPU is compiled in and `ntt` is tuned.
    #[cfg(feature = "std")]
    pub fn gpu_product_from(&self) -> Option<usize> {
        if !GPU_ENABLED || self.threads == 0 {
            return None;
        }
        opt_ntt_u64(self.device_from)
    }

    /// The `device_spec_from` threshold in coefficients when GPU is compiled in and `ntt` is tuned.
    #[cfg(feature = "std")]
    pub fn gpu_spec_from(&self) -> Option<usize> {
        if !GPU_ENABLED || self.threads == 0 {
            return None;
        }
        opt_ntt_u64(self.device_spec_from)
    }

    /// Whether a dynamic NTT spectrum/cyclic call of `coefs` coefficients should try the GPU.
    /// Always false without the `gpu` feature or when `threads == 0` (untuned).
    #[cfg(feature = "std")]
    pub fn spec_uses_gpu(&self, coefs: usize, width: usize) -> bool {
        if !GPU_ENABLED || self.threads == 0 || width != self.threads {
            return false;
        }
        opt_ntt_u64(self.device_spec_from).is_some_and(|from| coefs >= from)
    }
}

/// [`NttKnobs::calm`] at this build's knobs.
#[doc(hidden)]
pub fn ntt_calm() -> usize {
    NttKnobs::read().calm()
}

/// The tuning an NTT call over `coefs` coefficients (a product's la + lb, a spectrum plan's
/// length) passes its plan: [`NttKnobs::at`] the pool's width, or at one thread where no width
/// could take the call to the pool. Such a call is not asked the pool's width, so it never
/// starts the pool.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn ntt_tuning(coefs: usize) -> bigbits_ntt::Tuning {
    let knobs = NttKnobs::read();
    let gpu_near = GPU_ENABLED
        && knobs.threads > 0
        && opt_ntt_u64(knobs.device_from).is_some_and(|from| coefs >= from);
    let width = if !gpu_near && coefs <= knobs.calm() { 1 } else { pool_width() };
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
    if knobs.threads == 0 {
        return false;
    }
    if !opt_ntt_u64(knobs.device_spec_from).is_some_and(|from| coefs >= from) {
        return false;
    }
    knobs.spec_uses_gpu(coefs, pool_width())
}

/// The tuning of a static NTT call: one thread's, off the pool and off the GPU. It never asks
/// rayon its width.
#[doc(hidden)]
pub fn ntt_tuning_static() -> bigbits_ntt::Tuning {
    ntt_off_pool(&NttKnobs::read().at(1))
}

/// `t` with nothing in it that takes a call off the thread it is on: no pool floor, no device.
/// What a static entry runs under whatever tuning it is handed, as static code is one thread's.
#[doc(hidden)]
pub const fn ntt_off_pool(t: &bigbits_ntt::Tuning) -> bigbits_ntt::Tuning {
    t.with_pool_from(None).with_pool_from64(None).with_device_from(None)
}

// The FFT's tuning: what every plan of the bigbits-fft crate is made under. Its five parallel
// knobs are grain-based (scale-invariant across thread counts >= 2), while `Tuning::preset(1)`
// stays strictly single-threaded with zero rayon interaction.

/// Sentinel threshold above `bigbits_fft::Tuning`'s 2^30 ceiling: maps to `None` ("never").
#[doc(hidden)]
pub const FFT_NEVER: usize = 1 << 31;

/// The FFT crate's one-thread preset, which never touches rayon.
#[doc(hidden)]
pub const FFT_ONE: bigbits_fft::Tuning = bigbits_fft::Tuning::preset(1);

#[inline(always)]
const fn opt_fft(v: usize) -> Option<usize> {
    if v > (1 << 30) {
        None
    } else {
        Some(v)
    }
}

const fn min_opt(a: Option<usize>, b: Option<usize>) -> usize {
    let va = match a {
        Some(x) => x,
        None => usize::MAX,
    };
    let vb = match b {
        Some(x) => x,
        None => usize::MAX,
    };
    if va < vb { va } else { vb }
}

// Least point threshold in `bigbits_fft::Tuning::preset(2)` (all widths >= 2 share the same
// grain-based thresholds in `bigbits-fft`).
const FFT_PRESET_POOL_LEAST: usize = {
    let p = bigbits_fft::Tuning::preset(2);
    let a = min_opt(p.par_pair_from(), p.par_fft_from());
    let b = min_opt(p.par_chunk_from(), p.par_linear_from());
    if a < b { a } else { b }
};

/// The `fft` section's knobs, read once per call (`src/tuning/schema.rs`, section `fft`).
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

    /// The `bigbits_fft::Tuning` for a pool of `width` threads. `width <= 1` always returns
    /// `FFT_ONE` (zero rayon calls). Untuned (`enabled == false`), returns `Tuning::preset(width)`.
    /// Tuned, applies all five parallel thresholds on top of `Tuning::preset(width)`.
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

    /// Complex-point count below which no `bigbits-fft` call can touch rayon on any pool width.
    /// `par_linear_from` can trigger inside a pool at `from / 4`, so we scale it conservatively.
    pub fn calm_points(&self) -> usize {
        if !self.enabled {
            return FFT_PRESET_POOL_LEAST / 4;
        }
        let a = min_opt(opt_fft(self.par_pair_from), opt_fft(self.par_fft_from));
        let lin = opt_fft(self.par_linear_from).map(|v| v / 4);
        let b = min_opt(opt_fft(self.par_chunk_from), lin);
        if a < b { a } else { b }
    }
}

/// [`FftKnobs::calm_points`] at this build's knobs.
#[doc(hidden)]
pub fn fft_calm_points() -> usize {
    FftKnobs::read().calm_points()
}

/// The tuning a dynamic FFT call over `points` complex points passes its plan: `FFT_ONE` without
/// asking rayon its width when `points < calm_points()`, else `FftKnobs::at(pool_width())`.
#[cfg(feature = "std")]
#[doc(hidden)]
pub fn fft_tuning(points: usize) -> bigbits_fft::Tuning {
    let knobs = FftKnobs::read();
    if points < knobs.calm_points() {
        return FFT_ONE;
    }
    knobs.at(pool_width())
}

/// The tuning of a static FFT call: always `FFT_ONE` (`Tuning::preset(1)`), zero rayon.
#[doc(hidden)]
pub const fn fft_tuning_static() -> bigbits_fft::Tuning {
    FFT_ONE
}

/// Strips all parallelism from an FFT tuning (static entries always run single-threaded).
#[doc(hidden)]
pub const fn fft_off_pool(_t: &bigbits_fft::Tuning) -> bigbits_fft::Tuning {
    FFT_ONE
}

#[cfg(feature = "std")]
thread_local! {
    static SCRATCH_POOL: RefCell<Vec<Vec<u64>>> = RefCell::new(Vec::new());
}

// Pooled scratch for the dynamic path: a thread-local stack of vectors, one taken per guard and
// returned on drop. A buffer comes back with whatever its last user left in it.
#[cfg(feature = "std")]
pub struct DynScratch {
    buf: Vec<u64>,
}

#[cfg(feature = "std")]
impl DynScratch {
    pub fn acquire() -> Self {
        let buf = SCRATCH_POOL.with(|p| p.borrow_mut().pop().unwrap_or_default());
        Self { buf }
    }

    pub fn get(&mut self, n: usize) -> &mut [u64] {
        if self.buf.len() < n {
            self.buf.resize(n, 0);
        }
        &mut self.buf[..n]
    }

    pub fn get_splits<const N: usize>(&mut self, sizes: [usize; N]) -> [&mut [u64]; N] {
        let mut rest = self.get(total(sizes.iter().copied()));
        sizes.map(|size| split_off(&mut rest, size))
    }

    // get_splits for a count known only at run time.
    pub fn get_split_vec(&mut self, sizes: impl Iterator<Item = usize> + Clone) -> Vec<&mut [u64]> {
        let mut rest = self.get(total(sizes.clone()));
        sizes.map(|size| split_off(&mut rest, size)).collect()
    }
}

// The limbs a split's sizes ask for together.
#[inline(always)]
fn total(mut sizes: impl Iterator<Item = usize>) -> usize {
    sizes.try_fold(0usize, |sum, size| sum.checked_add(size)).expect("scratch split size overflow")
}

// The next `size` limbs of `rest`, which keeps what follows them.
#[inline(always)]
fn split_off<'a>(rest: &mut &'a mut [u64], size: usize) -> &'a mut [u64] {
    let (s, r) = core::mem::take(rest).split_at_mut(size);
    *rest = r;
    s
}

#[cfg(feature = "std")]
impl Drop for DynScratch {
    fn drop(&mut self) {
        let buf = core::mem::take(&mut self.buf);
        SCRATCH_POOL.with(|p| p.borrow_mut().push(buf));
    }
}

// What a debug build fills a StaticScratch request with: neither 0 nor all ones, so code that
// counted on a zeroed buffer fails the debug suite the same way every run.
#[cfg(debug_assertions)]
static STATIC_SCRATCH_POISON: AtomicU64 = AtomicU64::new(0x5CA7_C4ED_5CA7_C4ED);

// Swaps the debug fill pattern, returning the old one: a test runs a static entry under two
// patterns and compares outputs, which a read of unwritten scratch would make differ.
#[cfg(debug_assertions)]
#[doc(hidden)]
pub fn static_scratch_poison(pattern: u64) -> u64 {
    STATIC_SCRATCH_POISON.swap(pattern, Ordering::Relaxed)
}

// Scratch for the static path: C K N + E limbs in the frame that declares the guard, never
// initialised, so a call pays for the limbs it writes and not for N. K and E give the multiples and
// the few limbs past N that `[u64; N]` can't: `[[u64; N]; K]` is contiguous, and repr(C) puts the
// tail straight after it. K, E and C must be literals, constants or bare parameters (stable Rust
// has no `{ 2 * N }`), so a product of two of them is C copies of the K rows: `<N, I, 0, 2>` is
// 2 I N limbs for a function generic over I.
//
// The guard is the storage, so a slice it hands out lives no longer than the guard does: declare
// it in the function whose frame should hold the limbs. Nothing is freed, so there's no Drop.
#[repr(C)]
pub struct StaticScratch<const N: usize, const K: usize = 1, const E: usize = 0, const C: usize = 1> {
    body: [[[MaybeUninit<u64>; N]; K]; C],
    tail: [MaybeUninit<u64>; E],
}

impl<const N: usize, const K: usize, const E: usize, const C: usize> StaticScratch<N, K, E, C> {
    pub const LEN: usize = N * K * C + E;

    // A constant rather than an array-repeat expression: unoptimized builds write a repeat's
    // elements one at a time, which costs more than the zeroing this replaces.
    // SAFETY: every field is MaybeUninit, which has no invalid values.
    const UNINIT: Self = unsafe { MaybeUninit::<Self>::uninit().assume_init() };

    #[inline(always)]
    pub const fn new() -> Self {
        Self::UNINIT
    }

    /// The first `n` limbs, with unspecified contents on every call.
    ///
    /// # Safety
    /// The caller writes each limb before reading it.
    #[inline(always)]
    pub unsafe fn get(&mut self, n: usize) -> &mut [u64] {
        // Checked in release builds too: past LEN is past the frame's storage.
        assert!(
            n <= Self::LEN,
            "static scratch request of {n} limbs exceeds its {} limbs",
            Self::LEN
        );
        // SAFETY: body and tail are LEN contiguous limbs with u64's alignment and no padding, and
        // n <= LEN.
        let limbs = unsafe { core::slice::from_raw_parts_mut((self as *mut Self).cast::<u64>(), n) };
        #[cfg(debug_assertions)]
        limbs.fill(STATIC_SCRATCH_POISON.load(Ordering::Relaxed));
        limbs
    }

    /// DynScratch::get_splits' twin: consecutive buffers of the given sizes.
    ///
    /// # Safety
    /// As [`Self::get`].
    #[inline(always)]
    pub unsafe fn get_splits<const M: usize>(&mut self, sizes: [usize; M]) -> [&mut [u64]; M] {
        let mut rest = unsafe { self.get(total(sizes.iter().copied())) };
        sizes.map(|size| split_off(&mut rest, size))
    }

    /// K buffers of N limbs each (the tail isn't handed out, nor the rows past the first K).
    ///
    /// # Safety
    /// As [`Self::get`].
    #[inline(always)]
    pub unsafe fn rows(&mut self) -> [&mut [u64]; K] {
        unsafe { self.get_splits([N; K]) }
    }
}
