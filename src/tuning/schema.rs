// Every performance knob, declared once (docs/tuning_system.md, "The schema"). build.rs reads
// this file to generate the accessors, the `resolved::` constants and the live store; the crate
// reads it at run time for `tuning::get`/`set` and the tuner. Uses only `super::schema_types`.
// `Interim` knobs are old `mod.rs` constants under their own names. Keep sections in dependency
// order (base, fft, ntt, mul, mul_pick, mul_static_pick, mul_floors, mid_pick, mid_static_pick,
// bnm1_pick, batch_pick, batch_static_pick, batch, div, bz_top_pick, div_pick, div_small, sqrt,
// bin_split, rect_len, series, consts, theta, agm, exp, ln, ln_pick).

use super::schema_types::{Alg, DefaultValue, Kind, Knob, Range, Section, Threads, Ty};

// mul.kara's algorithms: schoolbook, and Karatsuba (chunking for s <= ceil(l / 2), a level above).
// Karatsuba needs s >= 4: on 3 x 3 a level's cross product is 3 x 3 again.
// series.small's picks, in `utils::series::SMALL_PICKS`' order: the last hands the range to the
// equations.
const SERIES_SMALL_ALGS: &[Alg] = &[
    Alg {
        name: "horner",
        min: 0,
    },
    Alg {
        name: "rect",
        min: 0,
    },
    Alg {
        name: "bin_split",
        min: 0,
    },
    Alg {
        name: "model",
        min: 0,
    },
];

/// The dynamic product/square pick network's widths: its inputs (`utils::mul::MUL_NET_INPUTS`),
/// its hidden units, and its logits (School, Karatsuba, Toom-3, FFT, NTT and three unused, so
/// the last layer is two 4-wide vectors).
pub const MUL_NET: (u16, u16, u16) = (15, 32, 8);
const MUL_PICK_NET: &[f32] = &include!("mul_pick_net.in");

/// The static (`no_std`) product/square pick network's widths: its inputs
/// (`utils::mul::MUL_STATIC_NET_INPUTS`), its hidden units, and its logits (School, Karatsuba,
/// Toom-3, FFT, NTT and three unused).
pub const MUL_STATIC_NET: (u16, u16, u16) = (8, 32, 8);
const MUL_STATIC_PICK_NET: &[f32] = &include!("mul_static_pick_net.in");

/// The dynamic middle-product pick network's widths: its inputs (`utils::mul::MID_NET_INPUTS`),
/// its hidden units, and its logits (School, FFT, NTT and one unused).
pub const MID_NET: (u16, u16, u16) = (8, 24, 4);
const MID_PICK_NET: &[f32] = &include!("mid_pick_net.in");

/// The static (`no_std`) middle-product pick network's widths: its inputs
/// (`utils::mul::MID_STATIC_NET_INPUTS`), its hidden units, and its logits (School, FFT, NTT and
/// one unused).
pub const MID_STATIC_NET: (u16, u16, u16) = (4, 24, 4);
const MID_STATIC_PICK_NET: &[f32] = &include!("mid_static_pick_net.in");

/// The dynamic cyclic-square (mod B^m - 1) pick network's widths: its inputs
/// (`utils::mul::BNM1_NET_INPUTS`), its hidden units, and its logits (SqrFold, CyclicFft,
/// CyclicNtt and one unused).
pub const BNM1_NET: (u16, u16, u16) = (7, 24, 4);
const BNM1_PICK_NET: &[f32] = &include!("bnm1_pick_net.in");

/// The series' pick network's widths: its inputs (`utils::series::Shape::INPUTS`, which asserts
/// it), its hidden units, and its logits (Horner, rect, binary splitting and one unused, so the
/// last layer is a whole vector).
pub const SERIES_NET: (u16, u16, u16) = (26, 32, 4);
const SERIES_PICK_NET: &[f32] = &include!("series_pick_net.in");

/// The dynamic batch's pick network's widths: its inputs (`utils::mul::BATCH_NET_INPUTS`, which
/// asserts it), its hidden units, and its logits (term by term, shared FFT, shared NTT, products
/// apart).
pub const BATCH_NET: (u16, u16, u16) = (23, 32, 4);
const BATCH_PICK_NET: &[f32] = &include!("batch_pick_net.in");

/// The static (`no_std`) batch's pick network's widths: its inputs
/// (`utils::mul::BATCH_STATIC_NET_INPUTS`), its hidden units, and its logits (term by term,
/// shared FFT, shared NTT and one unused).
pub const BATCH_STATIC_NET: (u16, u16, u16) = (14, 32, 4);
const BATCH_STATIC_PICK_NET: &[f32] = &include!("batch_static_pick_net.in");

/// Dynamic BZ's top-block pick network's widths: its inputs (`utils::div::BZ_TOP_NET_INPUTS`),
/// its hidden units, and its logits (Knuth, Padded, and two unused).
pub const BZ_TOP_NET: (u16, u16, u16) = (6, 24, 4);
const BZ_TOP_PICK_NET: &[f32] = &include!("bz_top_pick_net.in");

/// The division's pick network's widths: its inputs (`utils::div::DIV_NET_INPUTS`, which asserts
/// it), its hidden units, and its logits (Knuth, BZ, NR and one unused, so the last layer is a
/// whole vector).
pub const DIV_NET: (u16, u16, u16) = (13, 32, 4);
const DIV_PICK_NET: &[f32] = &include!("div_pick_net.in");

/// Rect's block length network's widths: its inputs (`utils::series::Shape::RECT_INPUTS`,
/// dropping the three constant family flags), its hidden units, and its logits (a rung of
/// `utils::series::RECT_LADDER` each, which asserts it).
pub const RECT_LEN_NET: (u16, u16, u16) = (23, 32, 20);
const RECT_LEN_NET_DEFAULT: &[f32] = &include!("rect_len_net.in");

/// Dynamic `ln_dyn`'s pick network's widths: its inputs (`utils::trans::LN_NET_INPUTS`),
/// its hidden units, and its logits (Series, AGM, and two unused, so the last layer is one
/// 4-wide vector).
pub const LN_NET: (u16, u16, u16) = (10, 24, 4);
const LN_PICK_NET: &[f32] = &include!("ln_pick_net.in");

const KARA_ALGS: &[Alg] = &[
    Alg {
        name: "school",
        min: 1,
    },
    Alg {
        name: "karatsuba",
        min: 4,
    },
];

// mul.sqr_small's picks: schoolbook, Karatsuba, Toom-3, or model (mul_pick / mul_static_pick).
const SQR_SMALL_ALGS: &[Alg] = &[
    Alg {
        name: "school",
        min: 1,
    },
    Alg {
        name: "kara",
        min: 6,
    },
    Alg {
        name: "toom3",
        min: 5,
    },
    Alg {
        name: "model",
        min: 6,
    },
];

// mul.sqr_small's default: schoolbook through 71 limbs, mul_pick.net / mul_static_pick.net above.
const SQR_SMALL_DEFAULT: &[u32] = &[1, 0, 72, 3];

// div_small.dyn_small's and div_small.dyn_rem_small's picks, in `utils::div::DIV_SMALL_PICKS`'
// order: the last ("model") hands the division to its network (div_pick.net).
const DIV_SMALL_ALGS: &[Alg] = &[
    Alg {
        name: "knuth",
        min: 0,
    },
    Alg { name: "bz", min: 0 },
    Alg { name: "nr", min: 0 },
    Alg {
        name: "model",
        min: 0,
    },
];

// mul.kara's default: today's is_school_at(l, s, 63, 52.0) exactly, as change points over (s, l)
// (rows s = 1..64; every row from 64 on is Karatsuba). test_kara_default_is_todays_boundary checks it
// at every shape.
const KARA_DEFAULT: &[u32] = &[
    1, 1, 0, 2, 2, 0, 3, 3, 0, 4, 4, 0, 5, 5, 0, 6, 6, 0, 7, 7, 0, 8, 8, 0, 9, 9, 0, 10, 10, 0, 11,
    11, 0, 12, 12, 0, 13, 13, 0, 14, 14, 0, 15, 15, 0, 16, 16, 0, 17, 17, 0, 18, 18, 0, 19, 19, 0,
    20, 20, 0, 21, 21, 0, 22, 22, 0, 23, 23, 0, 24, 24, 0, 25, 25, 0, 26, 26, 0, 27, 27, 0, 28, 28,
    0, 29, 29, 0, 30, 30, 0, 31, 31, 0, 32, 32, 0, 33, 33, 0, 34, 34, 0, 35, 35, 0, 36, 36, 0, 37,
    37, 0, 38, 38, 0, 39, 39, 0, 40, 40, 0, 41, 41, 0, 42, 42, 0, 43, 43, 0, 44, 44, 0, 45, 45, 0,
    46, 46, 0, 47, 47, 0, 48, 48, 0, 49, 49, 0, 50, 50, 0, 51, 51, 0, 52, 52, 0, 53, 53, 0, 53,
    104, 1, 53, 105, 0, 54, 54, 1, 54, 55, 0, 54, 102, 1, 54, 107, 0, 55, 55, 1, 55, 57, 0, 55,
    100, 1, 55, 109, 0, 56, 56, 1, 56, 59, 0, 56, 98, 1, 56, 111, 0, 57, 57, 1, 57, 62, 0, 57, 95,
    1, 57, 113, 0, 58, 58, 1, 58, 66, 0, 58, 91, 1, 58, 115, 0, 59, 59, 1, 59, 71, 0, 59, 86, 1,
    59, 117, 0, 60, 60, 1, 60, 119, 0, 61, 61, 1, 61, 121, 0, 62, 62, 1, 62, 123, 0, 63, 63, 1, 63,
    125, 0, 64, 64, 1,
];

/// Sentinel threshold at or above which an optional `base` SIMD strip threshold knob disables the
/// strip engine ("never"). Defaults for SIMD strip thresholds use this so unmeasured targets
/// (e.g., Neoverse AArch64 or untimed x86-64 CPUs) stay on scalar rows until tuned.
pub const BASE_NEVER: usize = 1 << 30;

pub const SCHEMA: &[Section] = &[
    Section {
        name: "base",
        // 5: added cross-arch schoolbook basecase knobs (mid_row_min, four_row_max,
        // sqr_doubled_max, simd_*_min) and x86_fma_strips.
        version: 5,
        derive: 1,
        after: &[],
        doc: "Schoolbook basecase crossovers: x86 ADX linear loops, row-based middle product, \
              four-row and doubled-multiplier small basecases, and output-strip SIMD engines \
              (disabled by default until tuned for the host microarchitecture).",
        knobs: &[
            Knob::usize("prim_adx", "MUL_PRIM_ADX_CUTOFF", 20).arch("x86_64").kind(Kind::Sweep).doc(
                "Limbs from which mul_add_prim takes its mulx/adcx loop rather than the plain \
                 one, behind the ADX feature check (x86_64).",
            ),
            Knob::usize("limb_adx", "MUL_LIMB_ADX_CUTOFF", 10).arch("x86_64").kind(Kind::Sweep).doc(
                "Limbs from which add_mul_limb and sub_mul_limb take the ADX rows rather than \
                 their one-limb loops (x86_64).",
            ),
            Knob::usize("mid_row_min", "", 16).min(1).kind(Kind::Sweep).doc(
                "Short-operand limbs from which scalar mid_mul_buf uses row accumulation instead \
                 of columns (bit-identical; values >= BASE_NEVER stay on columns).",
            ),
            Knob::usize("four_row_max", "", 0).kind(Kind::Sweep).doc(
                "Maximum long-operand limbs for which mul_buf uses the four-row scalar pass \
                 (0 disables the four-row pass).",
            ),
            Knob::usize("sqr_doubled_max", "", 0).kind(Kind::Sweep).doc(
                "Maximum limbs for which sqr_buf uses the doubled-multiplier square without a \
                 separate diagonal pass (0 disables it).",
            ),
            Knob::usize("simd_mul_min", "", BASE_NEVER).min(4).kind(Kind::Sweep).doc(
                "Harmonic-mean threshold 2*l*s/(l+s) (with s >= 4) from which mul_buf uses \
                 output-strip SIMD (values >= BASE_NEVER disable SIMD strips).",
            ),
            Knob::usize("simd_sqr_min", "", BASE_NEVER).min(4).kind(Kind::Sweep).doc(
                "Limbs from which sqr_buf uses output-strip SIMD (values >= BASE_NEVER disable \
                 SIMD strips).",
            ),
            Knob::usize("simd_mid_min", "", BASE_NEVER).min(4).kind(Kind::Sweep).doc(
                "Short-operand limbs from which mid_mul_buf uses output-strip SIMD \
                 (values >= BASE_NEVER disable SIMD strips).",
            ),
            Knob::usize("simd_hi_min", "", BASE_NEVER).min(4).kind(Kind::Sweep).doc(
                "Window limbs from which hi_mul_buf (and scaled hi_sqr_buf) uses output-strip SIMD \
                 (values >= BASE_NEVER disable SIMD strips).",
            ),
            Knob::bool("x86_fma_strips", "", true).arch("x86_64").kind(Kind::Sweep).doc(
                "On x86-64 CPUs with both AVX2 and FMA, true selects 48-bit FMA split strips and \
                 false selects 28-bit AVX2 integer strips.",
            ),
        ],
    },
    Section {
        name: "fft",
        version: 1,
        derive: 1,
        after: &[],
        doc: "The bigbits-fft crate's tuning (`bigbits_fft::Tuning`): its five multithreading \
              thresholds on rayon's pool. Untuned (`enabled` false), every dynamic FFT call runs on \
              the crate's own preset for the pool's width (`utils::FftKnobs`). Static calls always \
              run `Tuning::preset(1)` off the pool. `line` is unread by plans.",
        knobs: &[
            Knob::bool("enabled", "", false).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "Whether this section has been tuned for this machine; false runs the crate's own \
                 preset for the pool's width and leaves the other fields unread.",
            ),
            Knob::usize("par_fft_grain", "", 8192).int_range(256, 1 << 24).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::par_fft_grain`: target minimum complex points per worker thread (256 to 2^24).",
            ),
            Knob::usize("par_fft_from", "", 24576).min(256).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::par_fft_from`: minimum complex points to parallelize a single FFT. Values \
                 above 2^30 disable single-FFT splitting (`None`).",
            ),
            Knob::usize("par_pair_from", "", 24576).min(64).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::par_pair_from`: minimum complex points to pair two forward FFTs on the \
                 pool. Values above 2^30 disable pairing (`None`).",
            ),
            Knob::usize("par_chunk_from", "", 6144).min(256).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::par_chunk_from`: minimum total complex points across chunks for \
                 band-parallel lopsided products. Values above 2^30 disable chunk parallelism (`None`).",
            ),
            Knob::usize("par_linear_from", "", 32768).min(256).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::par_linear_from`: minimum normalized work units for parallel linear \
                 passes (decompose, recombine, carry, verify, spectrum ops). Values above 2^30 \
                 disable linear parallelism (`None`).",
            ),
        ],
    },
    Section {
        name: "ntt",
        // 2: added pool_from64, chunk_from, wide, trip, and GPU device_* fields for bigbits-ntt e9df366.
        version: 2,
        derive: 1,
        after: &[],
        doc: "The bigbits-ntt crate's tuning (`bigbits_ntt::Tuning`), covering CPU pool floors, \
              cuts, tier/chunk thresholds, and optional GPU offload (`gpu` feature). Untuned \
              (`threads` 0), CPU calls run on the crate's own preset for the pool's width and GPU \
              remains off (`utils::NttKnobs`). `turn64`, `leaf_roots64`, `line`, and \
              `device_memory64` stay the crate's preset.",
        knobs: &[
            Knob::usize("threads", "", 0).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "The pool's width this section was tuned at, which the tuner records; 0 is \
                 untuned, and nothing else here is then read. Pool-width-specific fields apply on \
                 a pool of this width; width-independent CPU fields apply on every width.",
            ),
            Knob::usize("pool_from", "", 49152).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::pool_from`: 30-bit work in points from which a call runs on rayon's pool. \
                 Values >= 2^40 mean `None` (never).",
            ),
            Knob::u64("pool_from64", "", 25920).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::pool_from64`: 60-bit work in points from which a call runs on rayon's pool. \
                 Values >= 2^40 mean `None` (never).",
            ),
            Knob::usize("split_from", "", 4096).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::split_from`: on the pool, points from which one transform block splits. \
                 Values >= 2^40 mean `None` (never).",
            ),
            Knob::usize("cut_light_least", "", 4096).min(1).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::cut_light.least`: fewest points of a stretch on the pool (min `Tuning::CUT_MIN` = 1).",
            ),
            Knob::usize("cut_light_count", "", 4).min(1).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::cut_light.count`: fewest stretches on the pool (min `Tuning::CUT_MIN` = 1).",
            ),
            Knob::usize("load_top_from", "", 512).min(2).kind(Kind::Sweep).doc(
                "`Tuning::load_top_from`: points from which a 30-bit convolution fuses load and \
                 top layer (min `Tuning::LOAD_TOP_FROM_MIN` = 2). Read on every pool width.",
            ),
            Knob::u64("chunk_from", "", 16384).kind(Kind::Sweep).doc(
                "`Tuning::chunk_from`: coefficients from which unbalanced `Product` runs 1D \
                 overlap-add chunking. Values >= 2^40 mean `None` (never).",
            ),
            Knob::u64("wide", "", 1 << 40).kind(Kind::Sweep).doc(
                "`Tuning::wide`: coefficients from which `Product`/`SpectrumPlan::cpu` switches \
                 to the 60-bit tier while the 30-bit tier still reaches. Values >= 2^40 mean `None`.",
            ),
            Knob::u64("trip", "", 1 << 40).min(16).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::trip`: least 60-bit core block fusing two layers per trip (min \
                 `Tuning::TRIP_MIN` = 16). Values >= 2^40 mean `None` (never).",
            ),
            Knob::u64("device_from", "", 1 << 40).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::device_from`: coefficients from which `Product` offloads to GPU when \
                 built with `gpu` feature. Values >= 2^40 mean `None` (GPU disabled).",
            ),
            Knob::usize("device_group", "", 128).int_range(1, 256).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::device_group`: GPU 30-bit workgroup threads (power of two in 1..=256).",
            ),
            Knob::u64("device_wide", "", 1 << 40).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::device_wide`: coefficients from which GPU products switch to 60-bit tier. \
                 Values >= 2^40 mean `None`.",
            ),
            Knob::usize("device_native64", "", 0).int_range(0, 1).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "`Tuning::device_native64`: whether 60-bit GPU kernels use native u64 (0 or 1).",
            ),
            Knob::u64("device_spec_from", "", 1 << 40).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "Coefficients from which BigBits routes `ntt_mid_mul_dyn`, `ntt_batch_mul_dyn`, \
                 and `ntt_sqr_mod_bnm1_dyn` to GPU `SpectrumPlan`/`Convolution` (with CPU fallback) \
                 when built with `gpu`. Values >= 2^40 mean never.",
            ),
        ],
    },
    Section {
        name: "mul",
        // 23: added mul.sqr_small measured 1D dispatch table for small squares and recursive
        // Karatsuba/Toom-3 squares.
        version: 23,
        derive: 12,
        after: &["base", "fft", "ntt"],
        doc: "Multiplication leaves, tables (`mul.kara` and `mul.sqr_small`), high-product row \
              cutoffs, and middle-product pre-NN floors. Past `mul.kara`, `mul.sqr_small`, and \
              these floors, dispatch is by neural networks (mul_pick, mul_static_pick, mid_pick, \
              mid_static_pick, bnm1_pick); cutoffs that time mul_dyn / sqr_dyn live downstream in \
              mul_floors.",
        knobs: &[
            // Karatsuba's schoolbook boundary, measured an index at a time.
            Knob::new(
                "kara",
                "",
                Ty::Table { algs: KARA_ALGS, measure: "short limbs s, long limbs l", inputs: 2 },
                DefaultValue::Table(KARA_DEFAULT),
            )
            .kind(Kind::Table)
            .doc(
                "Schoolbook or Karatsuba for an l x s product (l >= s), by change points over \
                 (s, l): Karatsuba's sub-products, its scratch sizing and the product dispatchers' \
                 schoolbook tier all read it. Measured: mul_buf against karatsuba_entry_dyn at \
                 each index, a row at a time under the rows before it (tuner/sections/mul.rs, \
                 kara_table). The default is the old is_school boundary (chunking_karatsuba 63, \
                 karatsuba 52.0).",
            ),
            // Small-square dispatch table, measured bottom-up so Karatsuba/Toom-3 recursion reads it.
            Knob::new(
                "sqr_small",
                "",
                Ty::Table { algs: SQR_SMALL_ALGS, measure: "limbs n", inputs: 1 },
                DefaultValue::Table(SQR_SMALL_DEFAULT),
            )
            .kind(Kind::Table)
            .doc(
                "Schoolbook, Karatsuba, Toom-3, or model (mul_pick / mul_static_pick) for an \
                 n-limb square, by change points over n: sqr_dyn, sqr_static, karatsuba_sqr_mul, \
                 and toom_3_sqr's recursive sub-squares all read it. Measured bottom-up \
                 (tuner/sections/mul.rs, sqr_small_table) until mul_pick's decision is within the \
                 dispatch share.",
            ),
            Knob::usize("chunking_karatsuba", "CHUNKING_KARATSUBA_CUTOFF", 63).doc(
                "The old is_school's short length for s <= half. Dispatch reads mul.kara now; this \
                 only scales mul_work's chunking tier (the static series cost model).",
            ),
            Knob::f64("karatsuba", "KARATSUBA_CUTOFF", 52.0).float_range(3.0, f64::MAX).doc(
                "The old is_school's parabola parameter c (schoolbook up to ceil(1.5 l - l^2 / \
                 (2 c)) for s > half). Dispatch reads mul.kara now; this only scales mul_work's \
                 Karatsuba tier (the static series cost model). At least 3.",
            ),
            Knob::usize("karatsuba_sqr", "KARATSUBA_SQR_CUTOFF", 71)
                .min(5)
                .kind(Kind::Sweep)
                .doc(
                    "sqr_buf leaf cutoff used by karatsuba_sqr_mul for sizes past mul.sqr_small's \
                     explicit entries (model tier). At least 5: a Karatsuba square level needs 6 \
                     limbs.",
                ),
            Knob::usize("toom3_leaf", "", 20)
                .min(5)
                .kind(Kind::Sweep)
                .doc(
                    "Short operand width below which toom_3_mul drops to karatsuba_mul (shared by \
                     dyn and static Toom-3 products). At least 5.",
                ),
            Knob::usize("toom3_sqr_leaf", "", 24)
                .min(5)
                .kind(Kind::Sweep)
                .doc(
                    "Operand width below which toom_3_sqr drops to karatsuba_sqr_mul (shared by \
                     dyn and static Toom-3 squares). At least 5.",
                ),
            Knob::usize("hi_mul_row", "HI_MUL_ROW_CUTOFF", 24)
                .kind(Kind::Sweep)
                .doc("hi_mul_buf uses columns for windows up to this many limbs, rows above."),
            Knob::usize("hi_sqr_row", "HI_SQR_ROW_CUTOFF", 90)
                .kind(Kind::Sweep)
                .doc("hi_sqr_buf uses columns for windows up to this many limbs, rows above."),
            Knob::usize("mid_floor", "", 64)
                .min(3)
                .kind(Kind::Sweep)
                .doc(
                    "Short operand width below which mid_mul_dyn goes straight to mid_mul_buf \
                     without reading mid_pick.net.",
                ),
            Knob::usize("mid_static_floor", "", 64)
                .min(3)
                .kind(Kind::Sweep)
                .doc(
                    "Short operand width below which mid_mul_static goes straight to mid_mul_buf \
                     without reading mid_static_pick.net.",
                ),
        ],
    },
    Section {
        name: "mul_pick",
        version: 1,
        // 3: fft_pad/fft_odd read bigbits_fft::Product::transform_len() instead of SpectrumPlan::cyclic_len.
        derive: 3,
        after: &["mul"],
        doc: "mul_dyn's and sqr_dyn's pick past mul.kara / mul.sqr_small: a small network \
              among School, Karatsuba, Toom-3, FFT, and NTT, trained on measured times.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: MUL_NET.0, hidden: MUL_NET.1, outputs: MUL_NET.2 },
            DefaultValue::Net(MUL_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks mul_dyn's and sqr_dyn's engine past mul.kara / \
             mul.sqr_small (`utils::mul::MUL_NET_INPUTS`). Five active logits (School, \
             Karatsuba, Toom-3, FFT, NTT) masked to eligible engines, so any finite weights are \
             valid.",
        )],
    },
    Section {
        name: "mul_static_pick",
        version: 1,
        // 2: pruned constant fft_can and fft_verify inputs (10 -> 8 inputs).
        derive: 2,
        after: &["mul"],
        doc: "mul_static's and sqr_static's (`no_std`) pick past mul.kara / mul.sqr_small: a \
              small network among School, Karatsuba, Toom-3, FFT, and NTT, trained on measured \
              single-thread static times.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: MUL_STATIC_NET.0, hidden: MUL_STATIC_NET.1, outputs: MUL_STATIC_NET.2 },
            DefaultValue::Net(MUL_STATIC_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks mul_static's and sqr_static's engine past mul.kara / \
             mul.sqr_small (`utils::mul::MUL_STATIC_NET_INPUTS`). Pure core, zero threads.",
        )],
    },
    Section {
        name: "mul_floors",
        version: 1,
        derive: 1,
        after: &["mul", "mul_pick", "mul_static_pick"],
        doc: "High-product guarded cutoffs and cyclic-square pre-NN floor, swept after `mul_pick` \
              and `mul_static_pick` are tuned so their guarded-product and full-square probes use \
              the tuned product dispatchers.",
        knobs: &[
            Knob::usize("dyn_partial_mul", "DYN_PARTIAL_MUL_CUTOFF", 312)
                .kind(Kind::Sweep)
                .doc("hi_mul_dyn takes hi_mul_buf for windows up to this many limbs, the guarded product above."),
            Knob::usize("static_partial_mul", "STATIC_PARTIAL_MUL_CUTOFF", 408)
                .kind(Kind::Sweep)
                .doc("hi_mul_static's counterpart of dyn_partial_mul."),
            Knob::usize("dyn_partial_sqr", "DYN_PARTIAL_SQR_CUTOFF", 464)
                .kind(Kind::Sweep)
                .doc("hi_sqr_dyn's counterpart of dyn_partial_mul."),
            Knob::usize("static_partial_sqr", "STATIC_PARTIAL_SQR_CUTOFF", 640)
                .kind(Kind::Sweep)
                .doc("hi_sqr_static's counterpart of dyn_partial_mul."),
            Knob::usize("bnm1_floor", "", 128)
                .min(4)
                .kind(Kind::Sweep)
                .doc(
                    "Operand width below which sqr_mod_bnm1_dyn goes straight to sqr_dyn + fold \
                     without reading bnm1_pick.net.",
                ),
        ],
    },
    Section {
        name: "mid_pick",
        version: 1,
        derive: 1,
        after: &["mul"],
        doc: "mid_mul_dyn's pick from mul.mid_floor: a small network among School, FFT, and NTT, \
              trained on measured times.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: MID_NET.0, hidden: MID_NET.1, outputs: MID_NET.2 },
            DefaultValue::Net(MID_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks mid_mul_dyn's engine from mul.mid_floor \
             (`utils::mul::MID_NET_INPUTS`). Three active logits (School, FFT, NTT).",
        )],
    },
    Section {
        name: "mid_static_pick",
        version: 1,
        // 2: pruned always-1 fft_fits and ntt_fits inputs (6 -> 4 inputs).
        derive: 2,
        after: &["mul"],
        doc: "mid_mul_static's (`no_std`) pick from mul.mid_static_floor: a small network among \
              School, FFT, and NTT, trained on measured single-thread static times.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: MID_STATIC_NET.0, hidden: MID_STATIC_NET.1, outputs: MID_STATIC_NET.2 },
            DefaultValue::Net(MID_STATIC_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks mid_mul_static's engine from mul.mid_static_floor \
             (`utils::mul::MID_STATIC_NET_INPUTS`). Pure core, zero threads.",
        )],
    },
    Section {
        name: "bnm1_pick",
        version: 1,
        // 2: pruned constant ntt_can input (8 -> 7 inputs; gpu_can kept).
        derive: 2,
        after: &["mul", "mul_pick", "mul_floors"],
        doc: "sqr_mod_bnm1_dyn's pick from mul_floors.bnm1_floor: a small network among full \
              square + fold, cyclic FFT, and cyclic NTT, trained on measured times.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: BNM1_NET.0, hidden: BNM1_NET.1, outputs: BNM1_NET.2 },
            DefaultValue::Net(BNM1_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks sqr_mod_bnm1_dyn's engine from mul_floors.bnm1_floor \
             (`utils::mul::BNM1_NET_INPUTS`). Three active logits (SqrFold, CyclicFft, CyclicNtt).",
        )],
    },
    Section {
        name: "batch_pick",
        version: 1,
        // 4: pruned constant ntt_can input (24 -> 23 inputs).
        derive: 4,
        after: &["mul", "mul_pick", "mul_floors"],
        doc: "batch_mul_dyn's pick for a component past batch's floors: a small 4-way network \
              among term by term, shared FFT, shared NTT, and products apart, trained on measured \
              times (with floors zeroed during training).",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: BATCH_NET.0, hidden: BATCH_NET.1, outputs: BATCH_NET.2 },
            DefaultValue::Net(BATCH_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The 4-way network that picks a component's way past batch.terms_to and \
             batch.sparse_to (`utils::mul::BATCH_NET_INPUTS`). Four logits (Terms, FftShared, \
             NttShared, Apart) masked to sound ways, so any finite weights are valid.",
        )],
    },
    Section {
        name: "batch_static_pick",
        version: 1,
        // 2: pruned constant fft_can and ntt_can inputs (16 -> 14 inputs).
        derive: 2,
        after: &["mul", "mul_static_pick", "mul_floors"],
        doc: "batch_mul_static's (`no_std`) pick for a component past batch.static_terms_to: a \
              small 3-way network among term by term, shared FFT, and shared NTT, trained on \
              measured static times (with floor zeroed during training).",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: BATCH_STATIC_NET.0, hidden: BATCH_STATIC_NET.1, outputs: BATCH_STATIC_NET.2 },
            DefaultValue::Net(BATCH_STATIC_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The 3-way network that picks a static component's way past batch.static_terms_to \
             (`utils::mul::BATCH_STATIC_NET_INPUTS`). Pure core, zero threads.",
        )],
    },
    Section {
        name: "batch",
        // 11: purged fft_par (owned by `fft` crate tuning) and static_ntt (replaced by
        // batch_static_pick); added static_terms_to floor. Moved downstream of batch_pick and
        // batch_static_pick so floors sweep and gate against the tuned pick networks.
        version: 11,
        derive: 2,
        after: &["mul", "mul_pick", "mul_static_pick", "mul_floors", "batch_pick", "batch_static_pick"],
        doc: "The batch dispatchers' pre-NN floors under which a component goes term by term \
              undecided. Swept after batch_pick and batch_static_pick against the tuned networks.",
        knobs: &[
            Knob::usize("terms_to", "", 91).kind(Kind::Sweep).threads(Threads::One).doc(
                "batch_mul_dyn sends a component that isn't one product term by term, with no \
                 shape worked out and no network read, when its longest input has at most this many \
                 limbs and it has no more terms than transforms. Under it a transform never wins \
                 on such a batch, and deciding so costs more than 5% of the call.",
            ),
            Knob::usize("sparse_to", "", 129).kind(Kind::Sweep).threads(Threads::One).doc(
                "The same floor for a sparser component: one with at most half as many terms as \
                 transforms (two products with an operand in common), where sharing spares a \
                 third of a product's transforms at most and a transform wins later.",
            ),
            Knob::usize("static_terms_to", "", 64).kind(Kind::Sweep).threads(Threads::One).doc(
                "batch_mul_static sends a component that isn't one product term by term without \
                 reading batch_static_pick.net when its longest input has at most this many limbs.",
            ),
        ],
    },
    Section {
        name: "div",
        // 12: split dyn_small and dyn_rem_small tables into section `div_small` (after
        // `bz_top_pick` and `div_pick`) so the small-division tables measure tuned networks.
        version: 12,
        derive: 1,
        after: &[
            "base",
            "mul",
            "mul_pick",
            "mul_static_pick",
            "mul_floors",
            "mid_pick",
            "mid_static_pick",
        ],
        doc: "Division and reciprocals: Knuth, Burnikel-Ziegler and Newton-Raphson. BZ's leaf, \
              static BZ top-block scale, reciprocal crossover, and the static BZ-vs-NR cost \
              models. Dynamic BZ's top block is bz_top_pick, dynamic dispatch is div_pick, and \
              the small-division tables live downstream in div_small.",
        knobs: &[
            Knob::usize("knuth", "DIV_KNUTH_CUTOFF", 68).doc(
                "Divisor width up to which every division (and every one-limb quotient) is Knuth; \
                 NR and BZ become eligible above it.",
            ),
            Knob::usize("bz", "BZ_CUTOFF", 140).min(3).kind(Kind::Sweep).doc(
                "BZ's recursive Knuth leaf: blocks with divisors of at most this many limbs are \
                 Knuth, and a non-NR choice below it skips BZ's block setup. At least 3: the 2/1 \
                 step halves the divisor, and Knuth needs at least 2 limbs (found by the \
                 random-knob test).",
            ),
            Knob::f64("bz_top_padded_cost_scale", "BZ_TOP_PADDED_COST_SCALE", 1.80).kind(Kind::Sweep).doc(
                "Static BZ's top block runs the padded 2/1 block when this times bz_2_1_cost is at \
                 most the Knuth top block's work (use_bz_for_top_block). Dynamic BZ uses \
                 bz_top_pick.net instead; this is swept directly on static BZ forced top-block timings.",
            ),
            Knob::f64("bz_2_1_school_to_karatsuba", "BZ_2_1_SCHOOL_TO_KARATSUBA", 3.394147384)
                .doc("bz_2_1_cost's scale on d^log2(3) where the block's products are Karatsuba."),
            Knob::f64("bz_2_1_karatsuba_to_fft", "BZ_2_1_KARATSUBA_TO_FFT", 2.733850808)
                .doc("bz_2_1_cost's scale on d log2^2 d where the block's products are transforms."),
            Knob::usize("dyn_rcp_knuth_nr", "DYN_RCP_KNUTH_NR_CUTOFF", 36).kind(Kind::Sweep)
                .doc("rcp_dyn is Knuth up to this precision and NR above."),
            Knob::usize("static_div_karatsuba_ntt_nr_bz", "STATIC_DIV_KARATSUBA_NTT_NR_BZ_CUTOFF", 842)
                .doc("div_static's BZ-vs-NR rule (static entries keep the cutoff rule; approximate): max(q, d) from which it uses the transform ratio (NTT products)."),
            Knob::f64("static_div_karatsuba_nr_bz", "STATIC_DIV_KARATSUBA_NR_BZ_CUTOFF", 0.75)
                .doc("div_static: BZ when q times this exceeds d (Karatsuba-sized products)."),
            Knob::f64("static_div_ntt_nr_bz", "STATIC_DIV_NTT_NR_BZ_CUTOFF", 11.66)
                .doc("div_static: BZ when log2 q times this exceeds log2^2 d (transform-sized products)."),
            Knob::usize("static_div_rem_karatsuba_ntt_nr_bz", "STATIC_DIV_REM_KARATSUBA_NTT_NR_BZ_CUTOFF", 112)
                .doc("div_rem_static's counterpart of static_div_karatsuba_ntt_nr_bz."),
            Knob::f64("static_div_rem_karatsuba_nr_bz", "STATIC_DIV_REM_KARATSUBA_NR_BZ_CUTOFF", 4.4)
                .doc("div_rem_static's counterpart of static_div_karatsuba_nr_bz."),
            Knob::f64("static_div_rem_ntt_nr_bz", "STATIC_DIV_REM_NTT_NR_BZ_CUTOFF", 11.66)
                .doc("div_rem_static's counterpart of static_div_ntt_nr_bz."),
            Knob::usize("static_rcp_knuth_nr", "STATIC_RCP_KNUTH_NR_CUTOFF", 36)
                .doc("rcp_static is Knuth up to this precision and NR above."),
        ],
    },
    Section {
        name: "bz_top_pick",
        version: 1,
        // 2: pruned constant log2_bz_leaf and fft_can inputs (8 -> 6 inputs).
        derive: 2,
        after: &["mul", "mul_pick", "div"],
        doc: "Dynamic Burnikel-Ziegler's top-block choice past div.bz: a small 2-way network \
              between Knuth and a padded 2/1 block, trained on forced BZ timings.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: BZ_TOP_NET.0, hidden: BZ_TOP_NET.1, outputs: BZ_TOP_NET.2 },
            DefaultValue::Net(BZ_TOP_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks whether dynamic BZ runs its top block via Knuth (0) or as a \
             padded 2/1 block (1) (`utils::div::BZ_TOP_NET_INPUTS`).",
        )],
    },
    Section {
        name: "div_pick",
        version: 1,
        // 2: added pool-gated log2_threads input (12 -> 13 inputs).
        derive: 2,
        after: &["mul", "mul_pick", "mul_floors", "mid_pick", "div", "bz_top_pick"],
        doc: "div_dyn's and div_rem_dyn's pick past their tables: a small network among Knuth, \
              Burnikel-Ziegler and Newton-Raphson, trained on measured times.",
        knobs: &[Knob::new("net", "", Ty::Net { inputs: DIV_NET.0, hidden: DIV_NET.1, outputs: DIV_NET.2 }, DefaultValue::Net(DIV_PICK_NET))
            .kind(Kind::Net)
            .doc(
                "The network that picks a dynamic division's algorithm past div_small.dyn_small \
                 and div_small.dyn_rem_small. The shape (the quotient's and the divisor's widths, \
                 the remainder, BZ's blocks, NR's products against mul's tiers, where the widths \
                 sit in their octaves: utils::div::DIV_NET_INPUTS) goes to 32 ReLU units and those \
                 to a logit an algorithm; the pick is the greatest logit among the algorithms that \
                 can take the shape, so any finite weights are valid. Trained by the tuner on \
                 forced divisions' measured times: a council of networks from fixed seeds, the \
                 timed set grown where they pick differently, and this one trained to copy their \
                 vote (tuner/sections/div_net.rs).",
            )],
    },
    Section {
        name: "div_small",
        version: 1,
        derive: 1,
        after: &["div", "bz_top_pick", "div_pick"],
        doc: "Small-division dispatch tables for div_dyn and div_rem_dyn, measured after \
              `bz_top_pick` and `div_pick` are tuned so BZ and decision-overhead timings reflect \
              the tuned networks.",
        knobs: &[
            Knob::new(
                "dyn_small",
                "",
                Ty::Table { algs: DIV_SMALL_ALGS, measure: "divisor limbs d, quotient limbs q", inputs: 2 },
                DefaultValue::Table(&[1, 1, 0, 33, 1, 3]),
            )
            .kind(Kind::Table)
            .doc(
                "div_dyn's choice for a division so small that its network's decision \
                 (div_pick.net) would be past the tuning system's share of it, by change points \
                 over (d, q): Knuth, BZ, NR, or the network. Measured: each algorithm that can \
                 take the shape timed forced at each index, and the decision beside them \
                 (tuner/sections/div.rs, small_table). The default keeps Knuth at divisors to 32 \
                 limbs and reads the network past them.",
            ),
            Knob::new(
                "dyn_rem_small",
                "",
                Ty::Table { algs: DIV_SMALL_ALGS, measure: "divisor limbs d, quotient limbs q", inputs: 2 },
                DefaultValue::Table(&[1, 1, 0, 65, 1, 3]),
            )
            .kind(Kind::Table)
            .doc("div_rem_dyn's counterpart of dyn_small (the default: Knuth at divisors to 64 limbs)."),
        ],
    },
    Section {
        name: "sqrt",
        // 3: added dyn_only_wrapped_rem for top-stage wrapped remainder on SqrtOutput::Root (OPT-SQRT-02).
        version: 3,
        derive: 1,
        after: &["base", "mul", "bnm1_pick", "div", "div_small"],
        doc: "Square roots: the binomial root or Zimmermann's recursion per output mode, the \
              recursion's leaf, the wrapped remainder and the carried reciprocal.",
        knobs: &[
            Knob::usize("leaf", "ZIMMERMAN_SQRT_LEAF_CUTOFF", 11).min(3).kind(Kind::Sweep).doc(
                "Root width below which a Zimmermann stage is the binomial root: the recursion's \
                 leaf, shared by dyn and static. At least 3, as a full stage of 2 root limbs would \
                 recurse on itself.",
            ),
            Knob::usize("dyn_rem", "DYN_SQRT_REM_ZIMMERMAN_CUTOFF", 16).min(3).kind(Kind::Sweep).doc(
                "Root width from which sqrt_dyn (root and remainder) runs Zimmermann rather than \
                 the binomial root. Every top-level cutoff is at least 3: Zimmermann's first stage \
                 needs a low half, and a full x under a root of 1 or 2 limbs has none (found by \
                 the random-knob test).",
            ),
            Knob::usize("dyn_only", "DYN_SQRT_ONLY_ZIMMERMAN_CUTOFF", 11).min(3).kind(Kind::Sweep).doc(
                "Root width from which sqrt_only_dyn runs Zimmermann.",
            ),
            Knob::usize("dyn_approx", "DYN_SQRT_APPROX_ZIMMERMAN_CUTOFF", 11).min(3).kind(Kind::Sweep).doc(
                "Root width from which sqrt_approx_dyn runs Zimmermann.",
            ),
            Knob::usize("static_rem", "STATIC_SQRT_REM_ZIMMERMAN_CUTOFF", 16).min(3).kind(Kind::Sweep).doc(
                "Root width from which sqrt_static runs Zimmermann (measured with N close to \
                 x.len()).",
            ),
            Knob::usize("static_only", "STATIC_SQRT_ONLY_ZIMMERMAN_CUTOFF", 11).min(3).kind(Kind::Sweep).doc(
                "Root width from which sqrt_only_static runs Zimmermann.",
            ),
            Knob::usize("static_approx", "STATIC_SQRT_APPROX_ZIMMERMAN_CUTOFF", 11).min(3).kind(Kind::Sweep).doc(
                "Root width from which sqrt_approx_static runs Zimmermann.",
            ),
            Knob::usize("dyn_wrapped_rem", "DYN_SQRT_WRAPPED_REM_CUTOFF", 341).kind(Kind::Sweep).doc(
                "Root width from which a dynamic Zimmermann stage forms its remainder from one \
                 square mod B^m - 1 and divides quotient-only. GUESS (341). It used to follow \
                 mul.sqr_bnm1_fft + 1, but that is another decision: when the cyclic square's own \
                 cutoff was measured at 80, following it made sqrt_dyn 40% slower at 200 limbs.",
            ),
            Knob::usize("dyn_only_wrapped_rem", "", 341).kind(Kind::Sweep).doc(
                "Root width from which sqrt_only_dyn (SqrtOutput::Root top stage) forms its \
                 rounding check from one square mod B^m - 1 and divides quotient-only, skipping \
                 remainder materialization in finish_wrap.",
            ),
            Knob::usize("dyn_rcp_carry", "DYN_SQRT_RCP_CARRY_CUTOFF", 256).doc(
                "Root width from which a dynamic root keeps one reciprocal between its stages' \
                 divisions. Not a crossover: a reciprocal is first read two NR stages up (about \
                 680 root limbs), so smaller roots just skip its scratch acquisition.",
            ),
        ],
    },
    Section {
        name: "bin_split",
        // 5: dyn_wake_ns gone (2026-11-30), read by nothing since binary splitting's equation.
        version: 5,
        derive: 1,
        after: &["base", "mul", "batch", "div", "div_small"],
        doc: "Binary splitting: where a tree stops splitting into leaves (per node kind, dyn and \
              static), and when a dynamic tree builds its halves and a merge its products in \
              parallel.",
        knobs: &[
            Knob::u64("dyn_bbp_leaf_limbs", "DYN_BBP_LEAF_LIMBS", 64).kind(Kind::Sweep)
                .doc("A dynamic BBP tree splits while a node's estimated limbs reach this."),
            Knob::u64("static_bbp_leaf_limbs", "STATIC_BBP_LEAF_LIMBS", 512).kind(Kind::Sweep)
                .doc("A static BBP tree splits while a node's estimated limbs reach this."),
            Knob::u64("dyn_engel_leaf_limbs", "DYN_ENGEL_LEAF_LIMBS", 96).kind(Kind::Sweep)
                .doc("A dynamic Engel tree splits while a node's estimated limbs reach this."),
            Knob::u64("static_engel_leaf_limbs", "STATIC_ENGEL_LEAF_LIMBS", 128).kind(Kind::Sweep)
                .doc("A static Engel tree splits while a node's estimated limbs reach this."),
            Knob::u64("dyn_hyper_leaf_limbs", "DYN_HYPER_LEAF_LIMBS", 48).kind(Kind::Sweep)
                .doc("A dynamic Hyper tree splits while a node's estimated limbs reach this."),
            Knob::u64("dyn_hyper_leaf_terms", "DYN_HYPER_LEAF_TERMS", 8).kind(Kind::Sweep).doc(
                "A dynamic Hyper tree never splits a node of this many terms or fewer (a wide x \
                 makes each leaf step a full product).",
            ),
            Knob::u64("static_hyper_leaf_limbs", "STATIC_HYPER_LEAF_LIMBS", 64)
                .doc("A static Hyper tree splits while a node's estimated limbs reach this."),
            Knob::u64("static_hyper_leaf_terms", "STATIC_HYPER_LEAF_TERMS", 8).kind(Kind::Sweep)
                .doc("A static Hyper tree never splits a node of this many terms or fewer."),
            Knob::u64("dyn_par", "DYN_BIN_SPLIT_PAR_CUTOFF", 256).kind(Kind::Sweep).threads(Threads::Pool).doc(
                "A dynamic tree builds a split's halves in parallel (on a pool of two or more \
                 threads) from this many estimated limbs; also read by the series cost model.",
            ),
            Knob::u64("dyn_par_work", "", 0).kind(Kind::Sweep).threads(Threads::Pool).doc(
                "A dynamic tree started off the pool (on its caller's own thread) builds a split's \
                 halves in parallel only from this many limbs times terms at the node, as well as \
                 dyn_par limbs: the split has to wake the pool. On a pool worker dyn_par alone \
                 decides. 0 (the default) is the behaviour before 2026-11-10.",
            ),
        ],
    },
    Section {
        name: "rect_len",
        version: 1,
        // 2: pruned constant bbp/engel/hyper family flags (26 -> 23 inputs, Shape::RECT_INPUTS).
        derive: 2,
        // Rect's products and its powers' rounds on the batch. Apart from `series`, as the other
        // networks are from their sections, and like them upstream of none.
        after: &["base", "mul", "batch"],
        doc: "Rect's block length for a dynamic series: a small network over a ladder of lengths \
              about sqrt 2 apart, trained on measured times.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: RECT_LEN_NET.0, hidden: RECT_LEN_NET.1, outputs: RECT_LEN_NET.2 },
            DefaultValue::Net(RECT_LEN_NET_DEFAULT),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks a dynamic rect's block length, wherever rect runs without one \
             given (the series' network's pick, series.small's, a forced rect). The shape's \
             inputs (utils::series::Shape::inputs, the series' pick network's, the thread count \
             among them) go to 32 ReLU units and those to a logit a rung of \
             utils::series::RECT_LADDER (1, 2, 3, 4, 6, 8, 11, ... 1,024: round(sqrt 2^i)); the \
             length is the rung of the greatest logit among those the range allows, the last of \
             them clamped to its terms (one block), so any finite weights are valid. Trained by \
             the tuner on rect forced at each rung near its best on the synthetic family: a \
             council of networks from fixed seeds, the timed set grown where they pick further \
             apart than neighbouring rungs, and this one trained to copy their vote \
             (tuner/sections/rect_len.rs). The default is the M1's.",
        )],
    },
    Section {
        name: "series",
        // 12: Horner's and rect's equations purged (rect's block length is rect_len's network
        // since 2026-12-01).
        version: 12,
        // 5: the small-series table's layout (octave frames, eight kinds, rows of 16 to a kind). A
        // table of another layout would be misread, so it falls through.
        derive: 5,
        // The table and the network time the dynamic kernels on mul's products and the batch;
        // the static model's mul_work follows mul's dispatch, and the finalize divides.
        after: &["base", "mul", "batch", "div", "div_small", "bin_split", "rect_len"],
        doc: "series_eval's dispatch among reverse Horner, rectangular splitting and binary \
              splitting. A dynamic node reads a measured table for the series short enough that \
              a decision is past the tuning system's share of the call (series.small), and past \
              it a small network picks among the algorithms that can sum the range \
              (series.pick_net), trained on measured times; rect's block length is rect_len's \
              network. Static nodes keep the shared ns per unit of work \
              (approximate), and the small ranges that go to Horner without it. Everything is \
              measured on a synthetic family of series scattered over frame, terms, x's width \
              and the coefficients' size (tuner/synth.rs, tuner/sections/series_net.rs): the \
              evaluators are general, and nothing here is fitted to a caller's series.",
        knobs: &[
            Knob::f64("ns_div", "SERIES_NS_DIV", 3.574)
                .doc("Static nodes: ns per limb of div_prim/div_prim2 passes and reciprocal limbs."),
            Knob::f64("ns_scalar", "SERIES_NS_SCALAR", 0.1574)
                .doc("Static nodes: ns per limb times scalar limbs of linear passes."),
            Knob::f64("ns_product", "SERIES_NS_PRODUCT", 0.3847)
                .doc("Static nodes: ns per schoolbook limb product of mul_work's product estimate."),
            Knob::f64("ns_term", "SERIES_NS_TERM", 9.334)
                .doc("Static nodes: ns per Horner or rect term, for group and weight bookkeeping."),
            Knob::f64("ns_call", "SERIES_NS_CALL", 0.9307).doc("Static nodes: ns per kernel call."),
            Knob::f64("ns_fill", "SERIES_NS_FILL", 0.09114)
                .doc("ns per limb of static [u64; N] arrays zero-filled or moved."),
            Knob::new(
                "small",
                "",
                Ty::Table { algs: SERIES_SMALL_ALGS, measure: "kind x 16 + the frame's bucket, terms", inputs: 2 },
                DefaultValue::Table(&[0, 0, 3]),
            )
            .kind(Kind::Table)
            .doc(
                "Dynamic nodes: what a short series runs, read ahead of everything else, by \
                 change points over (kind x 16 + the frame's bucket, terms): Horner, rect, binary \
                 splitting, or the network (every index where its decision is within the \
                 tuning system's share of the call). A bucket is the octave of the frame's \
                 limbs; a kind is the family and x's width, eight of them \
                 (utils::series::small_class). Measured: at each index a spread of synthetic \
                 series of the kind is timed under every algorithm that can sum each, with the \
                 decision beside them, and the cell is the pick that costs them least together \
                 (tuner/sections/series.rs, small_table). The default hands every range to the \
                 network.",
            ),
            Knob::new(
                "pick_net",
                "",
                Ty::Net { inputs: SERIES_NET.0, hidden: SERIES_NET.1, outputs: SERIES_NET.2 },
                DefaultValue::Net(SERIES_PICK_NET),
            )
            .kind(Kind::Net)
            .doc(
                "Dynamic nodes: the network that picks among Horner, rect and binary splitting \
                 where series.small names none. The shape's inputs \
                 (utils::series::Shape::inputs, the thread count among them) go to 32 ReLU \
                 units and those to a logit an algorithm; the pick is the greatest logit among \
                 the algorithms that can sum the range, so any finite weights are valid. \
                 Trained by the tuner on the synthetic family's measured times: a council of \
                 networks from fixed seeds, the timed set grown where they pick differently, \
                 and this one trained to copy their vote (tuner/sections/series_net.rs). The \
                 default is the M1's.",
            ),
            Knob::usize("horner_limbs", "SERIES_HORNER_LIMBS", 28).doc(
                "Output limbs up to which a small range goes to Horner without the cost model \
                 (its extent: at 1-4 limbs the model costs about as much as the sum).",
            ),
            Knob::u64("horner_terms", "SERIES_HORNER_TERMS", 12).doc(
                "Terms up to which a BBP or Engel range within horner_limbs goes to Horner \
                 without the model, which wrongly favors bin_split there.",
            ),
        ],
    },
    Section {
        name: "consts",
        // 3: 3-Hyper Machin-like ln 2 (OPT-CONSTS-01) and ratio_to_fraction_dyn + hi_mul_dyn pi_build (OPT-CONSTS-05).
        version: 3,
        derive: 1,
        after: &["base", "mul", "batch", "div", "sqrt", "bin_split", "series"],
        doc: "The ln 2 and pi caches past their 1024-limb tables: when an extension builds in \
              parallel on the pool, from new * (cached^2 + half^2) >= cutoff * half^2 output \
              limbs. The static constants sum on the caller's thread.",
        knobs: &[
            Knob::u64("dyn_ln2_par", "DYN_LN2_PAR_CUTOFF", 32).threads(Threads::Pool)
                .doc("ln2_dyn's cache_par cutoff, in new output limbs at a cold cache."),
            Knob::u64("dyn_ln2_par_half", "DYN_LN2_PAR_HALF", 30).threads(Threads::Pool)
                .doc("ln2_dyn's cache_par half: the cached limbs at which the cutoff halves."),
            Knob::u64("dyn_pi_par", "DYN_PI_PAR_CUTOFF", 104).threads(Threads::Pool)
                .doc("pi_dyn's cache_par cutoff, in new output limbs at a cold cache."),
            Knob::u64("dyn_pi_par_half", "DYN_PI_PAR_HALF", 256).threads(Threads::Pool)
                .doc("pi_dyn's cache_par half."),
        ],
    },
    Section {
        name: "theta",
        // 4: added dyn_levels_limbs gating Theta::levels batching (OPT-TRANS-14).
        version: 4,
        derive: 1,
        after: &["base", "mul", "batch"],
        doc: "Theta's powers: the frame limbs from which dynamic theta takes the PARALLEL plan \
              (threaded on two or more workers) rather than SERIAL, and the frame limbs from which \
              serial dynamic theta activates batched level evaluation (`by_levels`). Static theta \
              is one thread's: SERIAL, in order.",
        knobs: &[
            Knob::usize("dyn_par_limbs", "DYN_THETA_PAR_LIMBS", 256).kind(Kind::Sweep).threads(Threads::Pool)
                .doc("theta_dyn takes the PARALLEL plan from this many frame limbs. GUESS."),
            Knob::usize("dyn_levels_limbs", "", 480).kind(Kind::Sweep)
                .doc("theta_dyn activates batched level evaluation (by_levels) from this many frame limbs."),
        ],
    },
    Section {
        name: "agm",
        version: 2,
        derive: 1,
        after: &["base", "mul", "div", "div_small", "sqrt"],
        doc: "The AGM: how many terms of its closed-form tail may replace its last steps.",
        knobs: &[
            Knob::usize("dyn_tail_terms", "DYN_AGM_TAIL_TERMS", 10).kind(Kind::Sweep)
                .search(Range::Int { min: 0, max: 19 })
                .doc("agm_dyn's tail cap (any value is valid: it is clamped to AGM_TAIL's 19)."),
            Knob::usize("static_tail_terms", "STATIC_AGM_TAIL_TERMS", 4).kind(Kind::Sweep)
                .search(Range::Int { min: 0, max: 19 })
                .doc("agm_static's tail cap."),
        ],
    },
    Section {
        name: "exp",
        // 5: added small_taylor_max (OPT-TRANS-02) and dyn_chunk_par_min_bits (OPT-TRANS-05).
        version: 5,
        derive: 1,
        after: &["base", "mul", "batch", "div", "div_small", "series", "consts"],
        doc: "exp: small-output node-free Taylor cutoff, bit-burst chunks (serial/parallel first \
              chunk width, when the dynamic ones run in parallel), and the squares that shorten \
              the series.",
        knobs: &[
            Knob::usize("small_taylor_max", "", 4).int_range(0, 16).kind(Kind::Sweep)
                .doc("Output limbs up to which exp_reduced evaluates e^u - 1 via a node-free \
                      fixed-point Taylor loop (0 disables the fast path; max 16)."),
            Knob::usize("dyn_chunk_par_work", "DYN_EXP_CHUNK_PAR_WORK", 1280).threads(Threads::Pool).kind(Kind::Sweep)
                .doc("exp_dyn_entry sums its chunks in parallel from chunks * working limbs this large."),
            Knob::u64("dyn_chunk_min_bits", "DYN_EXP_CHUNK_MIN_BITS", 16).kind(Kind::Sweep)
                .doc("exp_dyn_entry's serial first chunk is at least this many bits wide."),
            Knob::u64("dyn_chunk_par_min_bits", "", 16).int_range(1, 256).threads(Threads::Pool).kind(Kind::Sweep)
                .doc("exp_dyn_entry's parallel first chunk is at least this many bits wide when \
                      running on a pool of two or more threads past dyn_chunk_par_work."),
            Knob::u64("static_chunk_min_bits", "STATIC_EXP_CHUNK_MIN_BITS", 16).kind(Kind::Sweep)
                .doc("exp_static_entry's counterpart of dyn_chunk_min_bits."),
            Knob::u64("dyn_sqr_bits", "DYN_EXP_SQR_BITS", 24).kind(Kind::Sweep).int_range(0, 256).doc(
                "exp_dyn scales r by 2^-j and squares j times, j this less r's leading zeros. At \
                 most 256: each square is a full product, so the range bounds the work.",
            ),
            Knob::u64("static_sqr_bits", "STATIC_EXP_SQR_BITS", 24).kind(Kind::Sweep).int_range(0, 256)
                .doc("exp_static's counterpart of dyn_sqr_bits. GUESS."),
        ],
    },
    Section {
        name: "ln",
        // 9: added dyn_agm_first_batch (OPT-TRANS-11) and stronger ln argument reduction (OPT-TRANS-09).
        version: 9,
        derive: 1,
        after: &["base", "mul", "batch", "div", "div_small", "sqrt", "series", "consts", "theta", "agm"],
        doc: "ln: the square roots before the series, its chunk parallel gate, theta's AGM term \
              counts, and static ln's serial AGM cutoff. Dynamic series-vs-AGM dispatch lives \
              downstream in `ln_pick`.",
        knobs: &[
            Knob::f64("dyn_sqrt_a", "DYN_LN_SQRT_A", 0.25).float_range(0.0, 3.0).doc(
                "ln_dyn takes floor(A log2(64 out.len())) square roots before the series. At most \
                 3, the largest scale the tests cover.",
            ),
            Knob::f64("static_sqrt_a", "STATIC_LN_SQRT_A", 0.25).float_range(0.0, 3.0)
                .doc("ln_static's counterpart of dyn_sqrt_a. GUESS."),
            Knob::u64("dyn_chunk_min_bits", "DYN_LN_CHUNK_MIN_BITS", 2)
                .doc("ln_dyn_entry's first chunk is at least this many bits wide. GUESS."),
            Knob::u64("static_chunk_min_bits", "STATIC_LN_CHUNK_MIN_BITS", 2)
                .doc("ln_static_entry's counterpart of dyn_chunk_min_bits. GUESS."),
            Knob::usize("dyn_chunk_par_work", "DYN_LN_CHUNK_PAR_WORK", 512).threads(Threads::Pool).kind(Kind::Sweep)
                .doc("ln_dyn_entry sums its chunks in parallel from chunks * working limbs this large. GUESS."),
            Knob::usize("static_agm_limbs", "STATIC_LN_AGM_LIMBS", 1024)
                .doc("ln_static's serial AGM anchor (agm_wins): static code is one thread's."),
            Knob::usize("dyn_agm_terms", "DYN_LN_AGM_TERMS", 5).kind(Kind::Sweep).int_range(0, 16).doc(
                "Theta's term count T in ln_dyn's AGM when theta runs serial (1 thread or below \
                 theta.dyn_par_limbs): 0..=16, THETA_MAX_TERMS.",
            ),
            Knob::usize("dyn_agm_par_terms", "", 10).kind(Kind::Sweep).threads(Threads::Pool).int_range(0, 16).doc(
                "Theta's term count T in ln_dyn's AGM when theta runs parallel on a pool of two or \
                 more threads (from theta.dyn_par_limbs): 0..=16.",
            ),
            Knob::usize("static_agm_terms", "STATIC_LN_AGM_TERMS", 6).int_range(0, 9).doc(
                "Theta's term count T in ln_static's AGM: 0..=9, the T whose least-work plan fits \
                 THETA_STATIC_SLOTS.",
            ),
            Knob::usize("dyn_agm_first_batch", "", 224).kind(Kind::Sweep).doc(
                "Frame limbs from which agm_first_dyn routes (th2 + th3)^2 and th2 * th3 through \
                 batch_mul_dyn instead of separate hi_sqr/hi_mul calls.",
            ),
        ],
    },
    Section {
        name: "ln_pick",
        version: 1,
        derive: 1,
        after: &["ln"],
        doc: "ln_dyn's pick between the argument-reduced series and the theta-AGM logarithm: a \
              small 2-way network trained on measured times over output precision, distance from a \
              power of two, cancellation, and thread count.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: LN_NET.0, hidden: LN_NET.1, outputs: LN_NET.2 },
            DefaultValue::Net(LN_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The 2-way network that picks ln_dyn's algorithm (`utils::trans::LN_NET_INPUTS`). Two \
             active logits (Series, AGM) masked to eligible algorithms (exact powers of two and \
             lead >= P/3 stay on Series), so any finite weights are valid.",
        )],
    },
];
