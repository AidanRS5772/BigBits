// Every performance knob, declared once (docs/tuning_system.md, "The schema"). build.rs reads
// this file to generate the accessors, the `resolved::` constants and the live store; the crate
// reads it at run time for `tuning::get`/`set` and the tuner. Uses only `super::schema_types`.
// `Interim` knobs are old `mod.rs` constants under their own names. Keep sections in dependency
// order (base, mul, div, sqrt, bin_split, series, consts, theta, agm, exp, ln).

use super::schema_types::{Alg, DefaultValue, Kind, Knob, Range, Section, Threads, Ty};

// mul.kara's algorithms: schoolbook, and Karatsuba (chunking for s <= ceil(l / 2), a level above).
// Karatsuba needs s >= 4: on 3 x 3 a level's cross product is 3 x 3 again.
// series.small's picks, in `utils::series::SMALL_PICKS`' order: the last hands the range to the
// equations.
const SERIES_SMALL_ALGS: &[Alg] =
    &[Alg { name: "horner", min: 0 }, Alg { name: "rect", min: 0 }, Alg { name: "bin_split", min: 0 }, Alg { name: "model", min: 0 }];

/// The series' pick network's widths: its inputs (`utils::series::Shape::INPUTS`, which asserts
/// it), its hidden units, and its logits (Horner, rect, binary splitting and one unused, so the
/// last layer is a whole vector).
pub const SERIES_NET: (u16, u16, u16) = (26, 32, 4);
const SERIES_PICK_NET: &[f32] = &include!("series_pick_net.in");

/// The batch's pick network's widths: its inputs (`utils::mul::BATCH_NET_INPUTS`, which asserts
/// it), its hidden units, and its logits (term by term, the shared transform, products apart and
/// one unused, so the last layer is a whole vector).
pub const BATCH_NET: (u16, u16, u16) = (21, 32, 4);
const BATCH_PICK_NET: &[f32] = &include!("batch_pick_net.in");

/// The division's pick network's widths: its inputs (`utils::div::DIV_NET_INPUTS`, which asserts
/// it), its hidden units, and its logits (Knuth, BZ, NR and one unused, so the last layer is a
/// whole vector).
pub const DIV_NET: (u16, u16, u16) = (12, 32, 4);
const DIV_PICK_NET: &[f32] = &include!("div_pick_net.in");

const KARA_ALGS: &[Alg] = &[Alg { name: "school", min: 1 }, Alg { name: "karatsuba", min: 4 }];

// div.dyn_small's and div.dyn_rem_small's picks, in `utils::div::DIV_SMALL_PICKS`' order: the
// last hands the division to the equations.
const DIV_SMALL_ALGS: &[Alg] =
    &[Alg { name: "knuth", min: 0 }, Alg { name: "bz", min: 0 }, Alg { name: "nr", min: 0 }, Alg { name: "model", min: 0 }];

// mul.kara's default: today's is_school_at(l, s, 63, 52.0) exactly, as change points over (s, l)
// (rows s = 1..64; every row from 64 on is Karatsuba). test_kara_default_is_todays_boundary checks it
// at every shape.
const KARA_DEFAULT: &[u32] = &[
    1, 1, 0, 2, 2, 0, 3, 3, 0, 4, 4, 0, 5, 5, 0, 6, 6, 0, 7, 7, 0, 8, 8, 0,
    9, 9, 0, 10, 10, 0, 11, 11, 0, 12, 12, 0, 13, 13, 0, 14, 14, 0, 15, 15, 0, 16, 16, 0,
    17, 17, 0, 18, 18, 0, 19, 19, 0, 20, 20, 0, 21, 21, 0, 22, 22, 0, 23, 23, 0, 24, 24, 0,
    25, 25, 0, 26, 26, 0, 27, 27, 0, 28, 28, 0, 29, 29, 0, 30, 30, 0, 31, 31, 0, 32, 32, 0,
    33, 33, 0, 34, 34, 0, 35, 35, 0, 36, 36, 0, 37, 37, 0, 38, 38, 0, 39, 39, 0, 40, 40, 0,
    41, 41, 0, 42, 42, 0, 43, 43, 0, 44, 44, 0, 45, 45, 0, 46, 46, 0, 47, 47, 0, 48, 48, 0,
    49, 49, 0, 50, 50, 0, 51, 51, 0, 52, 52, 0, 53, 53, 0, 53, 104, 1, 53, 105, 0, 54, 54, 1,
    54, 55, 0, 54, 102, 1, 54, 107, 0, 55, 55, 1, 55, 57, 0, 55, 100, 1, 55, 109, 0, 56, 56, 1,
    56, 59, 0, 56, 98, 1, 56, 111, 0, 57, 57, 1, 57, 62, 0, 57, 95, 1, 57, 113, 0, 58, 58, 1,
    58, 66, 0, 58, 91, 1, 58, 115, 0, 59, 59, 1, 59, 71, 0, 59, 86, 1, 59, 117, 0, 60, 60, 1,
    60, 119, 0, 61, 61, 1, 61, 121, 0, 62, 62, 1, 62, 123, 0, 63, 63, 1, 63, 125, 0, 64, 64, 1,
];

pub const SCHEMA: &[Section] = &[
    Section {
        name: "base",
        version: 4,
        derive: 1,
        after: &[],
        doc: "The x86 ADX loops' crossovers. (Its cost units, pass, call, fill and the rest, were \
              removed 2026-11-10: nothing a dispatcher depends on read them.)",
        knobs: &[
            Knob::usize("prim_adx", "MUL_PRIM_ADX_CUTOFF", 20).arch("x86_64").kind(Kind::Sweep).doc(
                "Limbs from which mul_add_prim takes its mulx/adcx loop rather than the plain \
                 one, behind the ADX feature check (x86_64).",
            ),
            Knob::usize("limb_adx", "MUL_LIMB_ADX_CUTOFF", 10).arch("x86_64").kind(Kind::Sweep).doc(
                "Limbs from which add_mul_limb and sub_mul_limb take the ADX rows rather than \
                 their one-limb loops (x86_64).",
            ),
        ],
    },
    Section {
        name: "mul",
        version: 18,
        derive: 10,
        after: &["base"],
        doc: "Multiplication: schoolbook, Karatsuba, FFT and NTT for products, squares, high and \
              middle products and squares mod B^m - 1, and the NTT's parallel gates.",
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
            // Leaf kernels' cost models (Phase 2's pilot): t = scale W + shift, in ns.
            Knob::f64("school_scale", "SERIES_NS_PRODUCT", 0.3567)
                .kind(Kind::Model { work: "mul_buf: l s limb products" })
                .doc("ns per limb product of mul_buf."),
            Knob::f64("school_shift", "", 20.4)
                .kind(Kind::Model { work: "mul_buf's fixed cost" })
                .doc("ns of mul_buf's fixed cost."),
            // hi_mul_buf's own equation: its window's limb products, a term a row or a column, and a
            // shift, for each of its two kernels.
            Knob::f64("hi_rows_scale", "", 0.3819)
                .kind(Kind::Model { work: "hi_mul_buf_by_rows: its limb products, l s - (s - 2)(s - 3) / 2 for a window of l limbs by s" })
                .doc("ns per limb product of hi_mul_buf's rows kernel."),
            Knob::f64("hi_rows_row", "", 2.867)
                .kind(Kind::Model { work: "hi_mul_buf_by_rows: its rows, a limb of the shorter operand each" })
                .doc("ns per row of hi_mul_buf's rows kernel."),
            Knob::f64("hi_rows_shift", "", 5.599)
                .kind(Kind::Model { work: "hi_mul_buf_by_rows' fixed cost" })
                .doc("ns of the rows kernel's fixed cost."),
            Knob::f64("hi_cols_scale", "", 0.4562)
                .kind(Kind::Model { work: "hi_mul_buf_cols: its limb products, l s - (s - 2)(s - 3) / 2 for a window of l limbs by s" })
                .doc("ns per limb product of hi_mul_buf's columns kernel."),
            Knob::f64("hi_cols_col", "", 1.54)
                .kind(Kind::Model { work: "hi_mul_buf_cols: its columns, a limb of the window each" })
                .doc("ns per column of hi_mul_buf's columns kernel."),
            Knob::f64("hi_cols_shift", "", 5.874)
                .kind(Kind::Model { work: "hi_mul_buf_cols' fixed cost" })
                .doc("ns of the columns kernel's fixed cost."),
            // Recursive Karatsuba's and the FFT's fitted equations, which mul_dyn compares per call
            // (`MulEq`). Their defaults matter on a target with no preset: Karatsuba's are the M1's fit, and
            // fft_scale puts the crossing where the old x86-tuned ratio did, near 230 limbs.
            Knob::f64("kara_rec_scale", "", 1.838)
                .kind(Kind::Model { work: "karatsuba_entry_dyn, s above half of l: karatsuba_cost(l, s) = l^1.585 - (l - s)^1.585" })
                .doc("Recursive Karatsuba's fitted form (karatsuba_entry_dyn, s above half of l): ns per unit of karatsuba_cost(l, s) = l^1.585 - (l - s)^1.585."),
            Knob::f64("kara_rec_school", "", 0.02337)
                .kind(Kind::Model { work: "karatsuba_entry_dyn, s above half of l: l s limb products" })
                .doc(
                    "Its ns per limb product l s: schoolbook's share of the time, which the \
                     recursion's leaves still do. With the scale it stands where a fitted exponent \
                     stood until 2026-11-11 (the user's decision: every fit linear in its constants).",
                ),
            Knob::f64("chunk_rec_scale", "", 1.856)
                .kind(Kind::Model { work: "karatsuba_entry_dyn, s at most half of l (chunking): chunking_karatsuba_cost(l, s) = l s^0.585" })
                .doc("Recursive Karatsuba's fitted form (karatsuba_entry_dyn, s at most half of l (chunking)): ns per unit of chunking_karatsuba_cost(l, s) = l s^0.585."),
            Knob::f64("chunk_rec_school", "", 0.0275)
                .kind(Kind::Model { work: "karatsuba_entry_dyn, s at most half of l (chunking): l s limb products" })
                .doc("Its ns per limb product l s: schoolbook's share of the time, as mul.kara_rec_school."),
            Knob::f64("fft_scale", "", 0.49)
                .kind(Kind::Model { work: "fft_entry: fft_transform_work(N) = rho(o) N log2 N at its transform size N" })
                .doc("fft_entry's ns per unit of transform work."),
            // The old boundary's two parameters, which only scale the static series model's product work,
            // and is_karatsuba's ratios against the NTT: the static products' dispatch, swept at N = 8192.
            Knob::usize("chunking_karatsuba", "CHUNKING_KARATSUBA_CUTOFF", 63).doc(
                "The old is_school's short length for s <= half. Dispatch reads mul.kara now; this \
                 only scales mul_work's chunking tier (the series cost model) until mul_ns \
                 replaces mul_work.",
            ),
            Knob::f64("karatsuba", "KARATSUBA_CUTOFF", 52.0).float_range(3.0, f64::MAX).doc(
                "The old is_school's parabola parameter c (schoolbook up to ceil(1.5 l - l^2 / \
                 (2 c)) for s > half). Dispatch reads mul.kara now; this only scales mul_work's \
                 Karatsuba tier until mul_ns replaces it. At least 3, as is_school_at with a \
                 smaller c would recurse on 3 x 3.",
            ),
            Knob::f64("ntt_chunking_karatsuba", "NTT_CHUNKING_KARATSUBA_CUTOFF", 5.9)
                .kind(Kind::Sweep)
                .threads(Threads::Pool)
                .doc(
                    "is_karatsuba's ratio for chunking Karatsuba against ntt_entry_static \
                     (mul_static). A sweep like mul.fft_chunking_karatsuba, at the tuner's pool size.",
                ),
            Knob::f64("ntt_karatsuba", "NTT_KARATSUBA_CUTOFF", 5.7)
                .kind(Kind::Sweep)
                .threads(Threads::Pool)
                .doc(
                    "is_karatsuba's ratio for Karatsuba against ntt_entry_static (mul_static). \
                     A sweep like mul.fft_karatsuba, at the tuner's pool size.",
                ),
            Knob::usize("ntt_par_conv", "NTT_PAR_CUTOFF_NTT_CONV", 512).threads(Threads::Pool).kind(Kind::Sweep)
                .doc("Transform length from which the NTT runs its three primes' convolutions in parallel."),
            Knob::usize("ntt_par", "NTT_PAR_CUTOFF_NTT", 3600).threads(Threads::Pool).kind(Kind::Sweep)
                .doc("Transform length from which a convolution runs its two forward transforms in parallel."),
            Knob::usize("ntt_par_radix3", "NTT_PAR_CUTOFF_NTT_3", 27648).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "Length from which a radix-3 step runs its sub-transforms in parallel; scratch \
                 sizing reads it too.",
            ),
            Knob::usize("ntt_par_radix5", "NTT_PAR_CUTOFF_NTT_5", 25600).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "Length from which a radix-5 step runs its sub-transforms in parallel; scratch \
                 sizing reads it too.",
            ),
            Knob::usize("karatsuba_sqr", "KARATSUBA_SQR_CUTOFF", 71)
                .min(5)
                .kind(Kind::Sweep)
                .doc(
                    "sqr_buf up to this many limbs, a Karatsuba square level above (a one-input \
                     table with one change point). A sweep: sqr_buf against a level over sqr_buf \
                     leaves at every size from 40 to 140, as the two are tied over a wide range. At least 5: a Karatsuba square level needs 6 limbs.",
                ),
            Knob::usize("fft_sqr", "FFT_SQR_CUTOFF", 340)
                .kind(Kind::Sweep)
                .doc(
                    "sqr_dyn squares by Karatsuba up to this many limbs and by the FFT above. \
                     A sweep: the single cutoff with the least measured time lost (the FFT's time \
                     steps with its transform size, so the two cross more than once).",
                ),
            Knob::usize("static_ntt_sqr", "STATIC_NTT_SQR_CUTOFF", 3884)
                .kind(Kind::Sweep)
                .threads(Threads::Pool)
                .doc(
                    "sqr_static squares by Karatsuba up to this many limbs and by the NTT above. \
                     A sweep like mul.fft_sqr, at the tuner's pool size.",
                ),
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
            Knob::usize("hi_mul_row", "HI_MUL_ROW_CUTOFF", 24)
                .kind(Kind::Sweep)
                .doc("hi_mul_buf uses columns for windows up to this many limbs, rows above."),
            Knob::usize("hi_sqr_row", "HI_SQR_ROW_CUTOFF", 90)
                .kind(Kind::Sweep)
                .doc("hi_sqr_buf uses columns for windows up to this many limbs, rows above."),
            Knob::usize("fft_mid", "FFT_MID_CUTOFF", 125)
                .kind(Kind::Sweep)
                .doc("mid_mul_dyn uses mid_mul_buf below this short length and fft_mid_mul from it."),
            Knob::usize("ntt_mid", "NTT_MID_CUTOFF", 672).threads(Threads::Pool).kind(Kind::Sweep).doc(
                "mid_mul_static uses mid_mul_buf below this short length and ntt_mid_mul_static \
                 from it.",
            ),
            Knob::usize("sqr_bnm1_fft", "DYN_SQR_BNM1_FFT_CUTOFF", 0).follows("mul.fft_sqr", 0).kind(Kind::Sweep).doc(
                "sqr_mod_bnm1_dyn runs its cyclic FFT on operands above this many limbs. GUESS: a \
                 full square's FFT crossover (it follows mul.fft_sqr); the wrapped transform is \
                 half as long, so the true crossover is probably lower.",
            ),
        ],
    },
    Section {
        name: "batch",
        version: 9,
        derive: 1,
        after: &["mul"],
        doc: "The batch dispatcher: the prices of the kernels mul's equations don't cover (squares, \
              NTT products), and each path's equation for a component that isn't one product. Its \
              defaults are the M1's fit.",
        knobs: &[
            Knob::f64("sqr_school_scale", "", 0.1738)
                .kind(Kind::Model { work: "sqr_buf: n^2 limb products" })
                .doc("sqr_buf's ns per n^2."),
            Knob::f64("sqr_school_row", "", 2.854)
                .kind(Kind::Model { work: "sqr_buf: n rows" })
                .doc("sqr_buf's ns a row: its diagonal and its doubling pass."),
            Knob::f64("sqr_school_shift", "", 0.0)
                .kind(Kind::Model { work: "sqr_buf: a call" })
                .doc("sqr_buf's ns a call."),
            Knob::f64("sqr_kara_scale", "", 1.135)
                .kind(Kind::Model { work: "karatsuba_sqr_entry_dyn: n^1.585" })
                .doc("The Karatsuba square's ns per n^log2(3)."),
            Knob::f64("sqr_kara_school", "", 0.02385)
                .kind(Kind::Model { work: "karatsuba_sqr_entry_dyn: n^2 limb products" })
                .doc("Its ns per n^2: its leaves' schoolbook share, as mul.kara_rec_school."),
            Knob::f64("sqr_fft_scale", "", 0.3878)
                .kind(Kind::Model { work: "fft_sqr_entry: fft_transform_work at fft_sqr_size(n)" })
                .doc("fft_sqr_entry's ns per unit of transform work."),
            Knob::f64("hi_sqr_rows_scale", "", 0.4063)
                .kind(Kind::Model { work: "hi_sqr_buf_by_rows: the window's multiplications" })
                .doc("hi_sqr_buf by rows: ns a multiplication of the window (hi_sqr_products)."),
            Knob::f64("hi_sqr_rows_row", "", 3.793)
                .kind(Kind::Model { work: "hi_sqr_buf_by_rows: rows that reach the window" })
                .doc("Its ns a row."),
            Knob::f64("hi_sqr_rows_shift", "", 3.207)
                .kind(Kind::Model { work: "hi_sqr_buf_by_rows: a call" })
                .doc("Its ns a call."),
            Knob::f64("hi_sqr_cols_scale", "", 0.4657)
                .kind(Kind::Model { work: "hi_sqr_buf_cols: the window's multiplications" })
                .doc("hi_sqr_buf by columns: ns a multiplication of the window."),
            Knob::f64("hi_sqr_cols_col", "", 2.379)
                .kind(Kind::Model { work: "hi_sqr_buf_cols: the window's limbs" })
                .doc("Its ns a column."),
            Knob::f64("hi_sqr_cols_shift", "", 5.925)
                .kind(Kind::Model { work: "hi_sqr_buf_cols: a call" })
                .doc("Its ns a call."),
            Knob::f64("ntt_mul_r2", "", 1.039)
                .kind(Kind::Model { work: "ntt_entry_dyn: points x stages of radix 2" })
                .doc("ntt_entry_dyn's ns a point a stage of radix 2."),
            Knob::f64("ntt_mul_r3", "", 1.834)
                .kind(Kind::Model { work: "ntt_entry_dyn: points x stages of radix 3" })
                .doc("ntt_entry_dyn's ns a point a stage of radix 3."),
            Knob::f64("ntt_mul_r5", "", 4.103)
                .kind(Kind::Model { work: "ntt_entry_dyn: points x stages of radix 5" })
                .doc("ntt_entry_dyn's ns a point a stage of radix 5."),
            Knob::f64("ntt_mul_pow2", "", 1.343)
                .kind(Kind::Model { work: "ntt_entry_dyn: points x stages of radix 2 in a power-of-two size" })
                .doc("ntt_entry_dyn's ns a point a stage in a power-of-two size, which has no odd split for the pool."),
            Knob::f64("ntt_sqr_r2", "", 0.7609)
                .kind(Kind::Model { work: "ntt_sqr_entry_dyn: points x stages of radix 2" })
                .doc("ntt_sqr_entry_dyn's ns a point a stage of radix 2."),
            Knob::f64("ntt_sqr_r3", "", 1.263)
                .kind(Kind::Model { work: "ntt_sqr_entry_dyn: points x stages of radix 3" })
                .doc("ntt_sqr_entry_dyn's ns a point a stage of radix 3."),
            Knob::f64("ntt_sqr_r5", "", 2.948)
                .kind(Kind::Model { work: "ntt_sqr_entry_dyn: points x stages of radix 5" })
                .doc("ntt_sqr_entry_dyn's ns a point a stage of radix 5."),
            Knob::f64("ntt_sqr_pow2", "", 1.1)
                .kind(Kind::Model { work: "ntt_sqr_entry_dyn: points x stages of radix 2 in a power-of-two size" })
                .doc("ntt_sqr_entry_dyn's ns a point a stage in a power-of-two size."),
            Knob::f64("terms_add", "", 0.2729)
                .kind(Kind::Model { work: "batch_terms_dyn: limbs of a product added limb-aligned" })
                .doc("Term by term, past its products: ns a limb of a product added or taken at a whole-limb shift. The output a product is made in has no such pass."),
            Knob::f64("terms_add_mul", "", 0.6386)
                .kind(Kind::Model { work: "batch_terms_dyn: limbs of a product added bit-shifted" })
                .doc("And a limb of one at a shift with bits, an add_mul pass."),
            Knob::f64("terms_product", "", 18.97)
                .kind(Kind::Model { work: "batch_terms_dyn: distinct products" })
                .doc("Its ns a distinct product, whatever the size: the product's entry and its uses' set-up."),
            Knob::f64("terms_call", "", 43.82)
                .kind(Kind::Model { work: "batch_terms_dyn: a call" })
                .doc("Its ns a call."),
            Knob::f64("fft_transform_o1", "", 0.3482)
                .kind(Kind::Model { work: "fft_batch_mul on one thread: (inputs + outputs) m log2 m, m a power of two" })
                .doc("The FFT batch on one thread: ns per unit of a transform's n log2 n, a transform an input and an output, at a size that is a power of two. The odd parts have prices of their own, not FFT_ODD_COST's ratios: a batch's transforms under its gate are small."),
            Knob::f64("fft_transform_o3", "", 0.3378)
                .kind(Kind::Model { work: "fft_batch_mul on one thread: (inputs + outputs) m log2 m, m of odd part 3" })
                .doc("The same at a size of odd part 3."),
            Knob::f64("fft_transform_o5", "", 0.4928)
                .kind(Kind::Model { work: "fft_batch_mul on one thread: (inputs + outputs) m log2 m, m of odd part 5" })
                .doc("The same at a size of odd part 5."),
            Knob::f64("fft_transform_o7", "", 0.4507)
                .kind(Kind::Model { work: "fft_batch_mul on one thread: (inputs + outputs) m log2 m, m of odd part 7" })
                .doc("The same at a size of odd part 7."),
            Knob::f64("fft_transform_o9", "", 0.4603)
                .kind(Kind::Model { work: "fft_batch_mul on one thread: (inputs + outputs) m log2 m, m of odd part 9" })
                .doc("The same at a size of odd part 9."),
            Knob::f64("fft_point_in", "", 0.7485)
                .kind(Kind::Model { work: "fft_batch_mul on one thread: inputs transformed x m points" })
                .doc("Its ns a point of an input's transform outside the transform: the split into digits and the packing."),
            Knob::f64("fft_point_out", "", 1.597)
                .kind(Kind::Model { work: "fft_batch_mul on one thread: outputs x m points" })
                .doc("Its ns a point of an output's outside the transform: the sum over its terms, the unpacking, the check and the write."),
            Knob::f64("fft_shifted", "", 0.8258)
                .kind(Kind::Model { work: "fft_batch_mul: digit-shifted terms x m points" })
                .doc("Its ns more a point for a term shifted by whole digits."),
            Knob::f64("fft_term", "", 51.35)
                .kind(Kind::Model { work: "fft_batch_mul: terms" })
                .doc("Its ns a term, whatever the size: the term's split, its turn and its share of the fold check."),
            Knob::f64("fft_call", "", 155.7)
                .kind(Kind::Model { work: "fft_batch_mul: a call" })
                .doc("Its ns a call: the shape, the plan and the scratch."),
            Knob::f64("fft_pool_lead", "", 0.3813)
                .kind(Kind::Model { work: "fft_batch_mul, its stages side by side: fft_transform_work(m) of a stage's first transform, two stages" })
                .doc("The FFT batch with its stages side by side: ns per unit of work of the transform a stage waits for."),
            Knob::f64("fft_pool_in", "", 1.162)
                .kind(Kind::Model { work: "fft_batch_mul, side by side: m points of each input's transform handed to the pool" })
                .doc("Its ns a point of an input's transform handed to the pool: what that adds to the wait, its spectrum being read on other cores."),
            Knob::f64("fft_pool_term", "", 0.6643)
                .kind(Kind::Model { work: "fft_batch_mul, side by side: terms x m points" })
                .doc("Its ns a point a term."),
            Knob::f64("fft_pool_handed", "", 3940.0)
                .kind(Kind::Model { work: "fft_batch_mul, side by side: tasks handed to the pool" })
                .doc("Its ns a task handed to the pool."),
            Knob::f64("fft_pool_call", "", 36100.0)
                .kind(Kind::Model { work: "fft_batch_mul, side by side: a call" })
                .doc("Its ns a call."),
            Knob::f64("fft_pool_wait", "", 4278.0)
                .kind(Kind::Model { work: "fft_batch_mul past its gate, where its one-thread price is the lesser: a call" })
                .doc("What the pool adds to a batch it doesn't speed up, in ns over the one-thread price: a pooled batch is priced at the lesser of that and the side-by-side equation."),
            Knob::f64("ntt_transform_r2", "", 0.4227)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform the call waits for in turn, a prime: points x stages of radix 2" })
                .doc("ntt_batch_mul_dyn's ns a point a stage of radix 2 of a transform the call waits for in turn: a stage's first where its stages run side by side, every one otherwise."),
            Knob::f64("ntt_transform_r3", "", 0.7565)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform the call waits for in turn, a prime: points x stages of radix 3" })
                .doc("And of radix 3."),
            Knob::f64("ntt_transform_r5", "", 1.316)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform the call waits for in turn, a prime: points x stages of radix 5" })
                .doc("And of radix 5."),
            Knob::f64("ntt_transform_pow2", "", 0.5542)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform the call waits for in turn, a prime: points x stages of radix 2 in a power-of-two size" })
                .doc("And its ns a point a stage in a power-of-two size."),
            Knob::f64("ntt_side_r2", "", 0.2214)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform beside another, a prime: points x stages of radix 2" })
                .doc("ntt_batch_mul_dyn's ns a point a stage of radix 2 of a transform that runs beside another: what it adds to the wait."),
            Knob::f64("ntt_side_r3", "", 0.3847)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform beside another, a prime: points x stages of radix 3" })
                .doc("And of radix 3."),
            Knob::f64("ntt_side_r5", "", 1.125)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform beside another, a prime: points x stages of radix 5" })
                .doc("And of radix 5."),
            Knob::f64("ntt_side_pow2", "", 0.2456)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn, a transform beside another, a prime: points x stages of radix 2 in a power-of-two size" })
                .doc("And in a power-of-two size."),
            Knob::f64("ntt_term", "", 0.4157)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn: terms x sum over the primes of N" })
                .doc("Its ns a point a term."),
            Knob::f64("ntt_shifted", "", 0.2013)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn: limb-shifted terms x sum over the primes of N" })
                .doc("Its ns more a point for a term shifted by whole limbs."),
            Knob::f64("ntt_coef", "", 0.2354)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn: outputs x span" })
                .doc("Its ns a coefficient an output: the CRT and the working sum."),
            Knob::f64("ntt_call", "", 486800.0)
                .kind(Kind::Model { work: "ntt_batch_mul_dyn: a call" })
                .doc("Its ns a call."),
            Knob::usize("fft_par", "", 6912).kind(Kind::Sweep).threads(Threads::Pool).doc(
                "fft_batch_mul runs its stages side by side when the transforms it would hand to \
                 the pool (all but the first of each stage) hold more points than this.",
            ),
            Knob::usize("terms_to", "", 91).kind(Kind::Sweep).threads(Threads::One).doc(
                "batch_mul_dyn sends a component that isn't one product term by term, with no \
                 shape worked out and no price read, when its longest input has at most this many \
                 limbs and it has no more terms than transforms. Under it a transform never wins \
                 on such a batch, and deciding so costs more than 5% of the call.",
            ),
            Knob::usize("sparse_to", "", 129).kind(Kind::Sweep).threads(Threads::One).doc(
                "The same floor for a sparser component: one with at most half as many terms as \
                 transforms (two products with an operand in common), where sharing spares a \
                 third of a product's transforms at most and a transform wins later.",
            ),
            Knob::usize("static_ntt", "", 3074).kind(Kind::Sweep).threads(Threads::Pool).doc(
                "batch_mul_static sends a component that isn't one product to the NTT batch from \
                 this many limbs of span, and term by term below. A static decision: one cutoff, \
                 swept at one N.",
            ),
        ],
    },
    Section {
        name: "batch_pick",
        version: 1,
        // 2: the network's inputs (utils::mul::BATCH_NET_INPUTS, 21 since 2026-12-01) and widths.
        // A network of other inputs would be misread, so it falls through.
        derive: 2,
        // Apart from `batch` so that a change to the network leaves its prices and floors, which
        // rect's block length reads, where they are.
        after: &["mul", "batch"],
        doc: "batch_mul_dyn's pick for a component past batch's floors: a small network among \
              term by term, the shared transform and products apart, trained on measured times.",
        knobs: &[Knob::new(
            "net",
            "",
            Ty::Net { inputs: BATCH_NET.0, hidden: BATCH_NET.1, outputs: BATCH_NET.2 },
            DefaultValue::Net(BATCH_PICK_NET),
        )
        .kind(Kind::Net)
        .doc(
            "The network that picks a component's way past batch.terms_to and batch.sparse_to. \
             What the decision has worked out (sizes, counts, passes, the shared transform's and \
             products apart's shapes, windows, the largest shift, the thread count where the pool \
             can matter: utils::mul::BATCH_NET_INPUTS) goes to 32 ReLU units and those to a logit a \
             way; the pick is the greatest logit among the ways that can run, so any finite \
             weights are valid. Trained by the tuner on the batch section's form sets' measured \
             times: a council of networks from fixed seeds, the timed set grown where they pick \
             differently, and this one trained to copy their vote \
             (tuner/sections/batch_net.rs). batch's equations still price a pick for a cost \
             model (batch_forms_ns: rect's block length).",
        )],
    },
    Section {
        name: "div",
        version: 9,
        derive: 1,
        after: &["base", "mul"],
        doc: "Division and reciprocals: Knuth, Burnikel-Ziegler and Newton-Raphson, with \
              separate BZ-vs-NR cost models for dyn/static and div/div_rem, and BZ's top block.",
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
                 most the Knuth top block's work (use_bz_for_top_block). Dynamic BZ compares its \
                 fitted equations instead (DivEq::bz_top_padded) since 2026-11-11; this and \
                 bz_2_1_cost's two scales are the static rule's, approximate: the scale is swept \
                 on dynamic BZ's forced top-block timings, not on static divisions.",
            ),
            Knob::f64("bz_2_1_school_to_karatsuba", "BZ_2_1_SCHOOL_TO_KARATSUBA", 3.394147384)
                .doc("bz_2_1_cost's scale on d^log2(3) where the block's products are Karatsuba."),
            Knob::f64("bz_2_1_karatsuba_to_fft", "BZ_2_1_KARATSUBA_TO_FFT", 2.733850808)
                .doc("bz_2_1_cost's scale on d log2^2 d where the block's products are transforms."),
            Knob::new(
                "dyn_small",
                "",
                Ty::Table { algs: DIV_SMALL_ALGS, measure: "divisor limbs d, quotient limbs q", inputs: 2 },
                DefaultValue::Table(&[1, 1, 0, 33, 1, 3]),
            )
            .kind(Kind::Table)
            .doc(
                "div_dyn's choice for a division so small that reading its equations would be \
                 past the tuning system's share of it, by change points over (d, q): Knuth, BZ, \
                 NR, or the equations. Measured: each algorithm that can take the shape timed \
                 forced at each index, and the decision beside them (tuner/sections/div.rs, \
                 small_table). The default keeps Knuth at divisors to 32 limbs and reads the \
                 equations past them.",
            ),
            Knob::new(
                "dyn_rem_small",
                "",
                Ty::Table { algs: DIV_SMALL_ALGS, measure: "divisor limbs d, quotient limbs q", inputs: 2 },
                DefaultValue::Table(&[1, 1, 0, 65, 1, 3]),
            )
            .kind(Kind::Table)
            .doc("div_rem_dyn's counterpart of dyn_small (the default: Knuth at divisors to 64 limbs)."),
            // The dynamic division algorithms' fitted equations (`DivEq`), compared per call by div_dyn and
            // div_rem_dyn. Their defaults are the M1's fit.
            Knob::f64("knuth_ns_qd", "", 0.405)
                .kind(Kind::Model { work: "Knuth division (div_prepared_dyn forced): q d limb products" })
                .doc("Knuth's ns per quotient limb times divisor limb."),
            Knob::f64("knuth_ns_q", "", 9.5)
                .kind(Kind::Model { work: "Knuth division: q quotient digits" })
                .doc("Knuth's ns per quotient limb."),
            Knob::f64("knuth_ns_d", "", 0.44)
                .kind(Kind::Model { work: "Knuth division: d divisor limbs" })
                .doc("Knuth's ns per divisor limb."),
            Knob::f64("knuth_ns_shift", "", 22.0)
                .kind(Kind::Model { work: "Knuth division: fixed cost" })
                .doc("Knuth's fixed cost in ns."),
            // NR's products are priced one by one, by tier (`DivEq::nr_parts`).
            Knob::f64("nr_ns_mid_school", "", 2.329)
                .kind(Kind::Model { work: "NR division, quotient only: its schoolbook middle products, each schoolbook's n x n time (short side below mul.fft_mid)" })
                .doc("NR's (quotient only) multiple of its schoolbook middle products' predicted time."),
            Knob::f64("nr_ns_mid_fft", "", 1.66)
                .kind(Kind::Model { work: "NR division, quotient only: its FFT middle products, each the FFT's time at fft_mid_size(n)" })
                .doc("Its multiple of its FFT middle products' predicted time."),
            Knob::f64("nr_ns_hi_school", "", 0.4061)
                .kind(Kind::Model { work: "NR division, quotient only: its schoolbook high products, each half a schoolbook product of its window (to mul.dyn_partial_mul limbs)" })
                .doc("Its multiple of its schoolbook high products' predicted time."),
            Knob::f64("nr_ns_hi_guarded", "", 0.5862)
                .kind(Kind::Model { work: "NR division, quotient only: its guarded high products, each mul's prediction for its operands' tops" })
                .doc("Its multiple of its guarded high products' predicted time."),
            Knob::f64("nr_ns_q", "", 3.231)
                .kind(Kind::Model { work: "NR division, quotient only: q" })
                .doc("Its ns per quotient limb."),
            Knob::f64("nr_rem_ns_mid_school", "", 2.096)
                .kind(Kind::Model { work: "NR division with remainder: its schoolbook middle products" })
                .doc("NR's (with remainder) multiple of its schoolbook middle products' predicted time."),
            Knob::f64("nr_rem_ns_mid_fft", "", 1.476)
                .kind(Kind::Model { work: "NR division with remainder: its FFT middle products" })
                .doc("Its multiple of its FFT middle products' predicted time."),
            Knob::f64("nr_rem_ns_hi_school", "", 0.622)
                .kind(Kind::Model { work: "NR division with remainder: its schoolbook high products" })
                .doc("Its multiple of its schoolbook high products' predicted time."),
            Knob::f64("nr_rem_ns_hi_guarded", "", 0.7064)
                .kind(Kind::Model { work: "NR division with remainder: its guarded high products" })
                .doc("Its multiple of its guarded high products' predicted time."),
            Knob::f64("nr_rem_ns_prod", "", 1.004)
                .kind(Kind::Model { work: "NR division with remainder: Mul(d, min(q - 1, d + 1)), nr_rem_finish's product" })
                .doc("Its multiple of the remainder's predicted product."),
            Knob::f64("nr_rem_ns_q", "", 3.61)
                .kind(Kind::Model { work: "NR division with remainder: q" })
                .doc("Its ns per quotient limb."),
            Knob::f64("nr_rem_ns_d", "", 1.512)
                .kind(Kind::Model { work: "NR division with remainder: d" })
                .doc("Its ns per divisor limb."),
            // BZ's constants: the recurrence over mul's and Knuth's equations is nearly exact (about 1.04
            // and 0.98 on the M1).
            Knob::f64("bz_ns_block", "", 1.031)
                .kind(Kind::Model {
                    work: "BZ: its 2/1 blocks, each the recursion's products sum 2^k M(d / 2^k) and its Knuth leaves, and a padded top block by its quotient's significant pieces",
                })
                .doc("BZ's multiple of its 2/1 blocks' predicted time, a padded top block included."),
            Knob::f64("bz_ns_top", "", 0.9764)
                .kind(Kind::Model { work: "BZ: a Knuth top block, Knuth's equation at (top, d)" })
                .doc("BZ's multiple of a Knuth top block's predicted time."),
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
        name: "div_pick",
        version: 1,
        // 1: the network's inputs (utils::div::DIV_NET_INPUTS) and widths. A network of other
        // inputs would be misread, so it falls through.
        derive: 1,
        // Apart from `div` so that a change to the network leaves the tables, the sweeps and the
        // equations BZ's top block reads where they are.
        after: &["mul", "div"],
        doc: "div_dyn's and div_rem_dyn's pick past their tables: a small network among Knuth, \
              Burnikel-Ziegler and Newton-Raphson, trained on measured times.",
        knobs: &[Knob::new("net", "", Ty::Net { inputs: DIV_NET.0, hidden: DIV_NET.1, outputs: DIV_NET.2 }, DefaultValue::Net(DIV_PICK_NET))
            .kind(Kind::Net)
            .doc(
                "The network that picks a dynamic division's algorithm past div.dyn_small and \
                 div.dyn_rem_small. The shape (the quotient's and the divisor's widths, the \
                 remainder, BZ's blocks, NR's products against mul's tiers, where the widths sit \
                 in their octaves: utils::div::DIV_NET_INPUTS) goes to 32 ReLU units and those to \
                 a logit an algorithm; the pick is the greatest logit among the algorithms that \
                 can take the shape, so any finite weights are valid. Trained by the tuner on \
                 forced divisions' measured times: a council of networks from fixed seeds, the \
                 timed set grown where they pick differently, and this one trained to copy their \
                 vote (tuner/sections/div_net.rs).",
            )],
    },
    Section {
        name: "sqrt",
        version: 2,
        derive: 1,
        after: &["base", "mul", "div"],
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
        after: &["base", "mul", "batch", "div"],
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
        name: "series",
        version: 11,
        // 5: the small-series table's layout (octave frames, eight kinds, rows of 16 to a kind). A
        // table of another layout would be misread, so it falls through.
        derive: 5,
        // The dynamic equations are built on mul's and division's; the static model's mul_work
        // follows mul's dispatch.
        after: &["base", "mul", "batch", "div", "bin_split"],
        doc: "series_eval's dispatch among reverse Horner, rectangular splitting and binary \
              splitting. A dynamic node reads a measured table for the series short enough that \
              a decision is past the tuning system's share of the call (series.small), and past \
              it a small network picks among the algorithms that can sum the range \
              (series.pick_net), trained on measured times. Horner's and rect's fitted runtime \
              equations (SeriesEq over Parts, products priced by mul's equations) stay for one \
              thing: rect's block length. Static nodes keep the shared ns per unit of work \
              (approximate), and the small ranges that go to Horner without it. Everything is \
              measured on a synthetic family of series scattered over frame, terms, x's width \
              and the coefficients' size (tuner/synth.rs, tuner/sections/series_net.rs): the \
              evaluators are general, and nothing here is fitted to a caller's series.",
        knobs: &[
            Knob::f64("horner_ns_product", "", 1.034)
                .kind(Kind::Model { work: "Horner (series_eval_dyn_at forced, the entry's own work taken off): its high products by a multi-limb x, by mul's equations" })
                .doc("Horner's multiple of its high products' predicted time (x of 3 limbs or more)."),
            Knob::f64("horner_ns_div1", "", 2.987)
                .kind(Kind::Model { work: "Horner: limbs of div_prim passes" })
                .doc("Horner's ns per limb of a division by a one-limb Q."),
            Knob::f64("horner_ns_div2", "", 3.891)
                .kind(Kind::Model { work: "Horner: limbs of div_prim2 passes" })
                .doc("Horner's ns per limb of a division by a two-limb Q."),
            Knob::f64("horner_ns_mul1", "", 0.3928)
                .kind(Kind::Model { work: "Horner: limbs of mul_prim and add_mul passes" })
                .doc("Horner's ns per limb of a pass by a one-limb multiplier."),
            Knob::f64("horner_ns_light", "", 0.1579)
                .kind(Kind::Model { work: "Horner: limbs zero-filled or copied" })
                .doc("Horner's ns per limb zero-filled or copied."),
            Knob::f64("horner_ns_term", "", 9.349)
                .kind(Kind::Model { work: "Horner: terms" })
                .doc("Horner's ns per term, for its coefficients and weights."),
            Knob::f64("horner_ns_call", "", 2.753)
                .kind(Kind::Model { work: "Horner: calls of its linear kernels" })
                .doc("Horner's ns per call of a linear kernel."),
            Knob::f64("horner_ns_step", "", 17.82)
                .kind(Kind::Model { work: "Horner: groups" })
                .doc("Horner's ns per group: its division's fixed cost and the scan that forms it."),
            Knob::f64("horner_pass2", "", 3.463)
                .float_range(1.0, 16.0)
                .kind(Kind::Model { work: "mul_prim2's ns a limb over mul_prim's, each timed in place over 64-1024 limbs and fitted as a L + c" })
                .doc("What a limb of a pass by a two-limb multiplier costs in Horner's kernels, in limbs of a pass by a one-limb one: Horner's price for such passes is this times horner_ns_mul1."),
            Knob::f64("rect_ns_product", "", 1.019)
                .kind(Kind::Model { work: "rect (forced, on Horner's prices for the kernels they share): its powers' and blocks' high products, by mul's equations (hi_mul_buf's own within mul.dyn_partial_mul limbs)" })
                .doc("Rect's multiple of its high products' predicted time."),
            Knob::f64("rect_ns_div1", "", 3.404)
                .kind(Kind::Model { work: "rect: limbs of div_prim passes (its groups end at its blocks, so it makes them in every range; Horner's long series hardly make one)" })
                .doc("Rect's ns per limb of a division by a one-limb Q."),
            Knob::f64("rect_ns_add", "", 0.3965)
                .kind(Kind::Model { work: "rect: limbs of its term adds (each term's weight times its power, an add_mul pass into the frame)" })
                .doc("Rect's ns per limb of a term's weighted power added into the accumulator."),
            Knob::f64("rect_ns_term", "", 17.55)
                .kind(Kind::Model { work: "rect: terms" })
                .doc("Rect's ns per term, for its coefficients, its weight and its adds' calls."),
            Knob::f64("rect_ns_one", "", 657.5)
                .kind(Kind::Model { work: "rect: 1" })
                .doc("Rect's fixed ns a call (its three scratch acquisitions among it)."),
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
        version: 1,
        derive: 1,
        after: &["base", "mul", "batch", "div", "sqrt", "bin_split", "series"],
        doc: "The ln 2 and pi caches past their 1024-limb tables: when an extension builds in \
              parallel (dyn: rayon, from new * (cached^2 + half^2) >= cutoff * half^2 output \
              limbs; static: scoped threads, from a size).",
        knobs: &[
            Knob::u64("dyn_ln2_par", "DYN_LN2_PAR_CUTOFF", 32).threads(Threads::Pool)
                .doc("ln2_dyn's cache_par cutoff, in new output limbs at a cold cache."),
            Knob::u64("dyn_ln2_par_half", "DYN_LN2_PAR_HALF", 30).threads(Threads::Pool)
                .doc("ln2_dyn's cache_par half: the cached limbs at which the cutoff halves."),
            Knob::u64("dyn_pi_par", "DYN_PI_PAR_CUTOFF", 104).threads(Threads::Pool)
                .doc("pi_dyn's cache_par cutoff, in new output limbs at a cold cache."),
            Knob::u64("dyn_pi_par_half", "DYN_PI_PAR_HALF", 256).threads(Threads::Pool)
                .doc("pi_dyn's cache_par half."),
            Knob::usize("static_ln2_par", "STATIC_LN2_PAR_CUTOFF", 40).threads(Threads::Cpus)
                .doc("ln2_static sums its four series on scoped threads from this many limbs."),
            Knob::usize("static_pi_par", "STATIC_PI_PAR_CUTOFF", 480).threads(Threads::Cpus).doc(
                "pi_static sums its series on a scoped thread beside the root from this many \
                 limbs.",
            ),
        ],
    },
    Section {
        name: "theta",
        version: 2,
        derive: 1,
        after: &["base", "mul", "batch"],
        doc: "Theta's powers: the frame limbs from which it takes the PARALLEL plan (threaded on \
              two or more workers) rather than SERIAL.",
        knobs: &[
            Knob::usize("dyn_par_limbs", "DYN_THETA_PAR_LIMBS", 256).kind(Kind::Sweep).threads(Threads::Pool)
                .doc("theta_dyn takes the PARALLEL plan from this many frame limbs. GUESS."),
            Knob::usize("static_par_limbs", "STATIC_THETA_PAR_LIMBS", 1024).kind(Kind::Sweep).threads(Threads::Cpus)
                .doc("theta_static takes the PARALLEL plan from this many frame limbs. GUESS."),
        ],
    },
    Section {
        name: "agm",
        version: 2,
        derive: 1,
        after: &["base", "mul", "div", "sqrt"],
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
        version: 3,
        derive: 1,
        after: &["base", "mul", "batch", "div", "series", "consts"],
        doc: "exp: its bit-burst chunks (the first's width, when they run in parallel) and the \
              squares that shorten the series.",
        knobs: &[
            Knob::usize("dyn_chunk_par_work", "DYN_EXP_CHUNK_PAR_WORK", 1280).threads(Threads::Pool).kind(Kind::Sweep)
                .doc("exp_dyn_entry sums its chunks in parallel from chunks * working limbs this large."),
            Knob::u64("dyn_chunk_min_bits", "DYN_EXP_CHUNK_MIN_BITS", 16).kind(Kind::Sweep)
                .doc("exp_dyn_entry's first chunk is at least this many bits wide."),
            Knob::usize("static_chunk_par_work", "STATIC_EXP_CHUNK_PAR_WORK", 768).threads(Threads::Cpus)
                .doc("exp_static_entry's counterpart of dyn_chunk_par_work (scoped threads)."),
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
        version: 6,
        derive: 1,
        after: &["base", "mul", "batch", "div", "sqrt", "series", "consts", "theta", "agm"],
        doc: "ln: the square roots before the series, its chunks, and the series-vs-AGM choice \
              (agm_wins' one-thread cutoff and its bound on a pool, theta's term count).",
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
            Knob::usize("static_chunk_par_work", "STATIC_LN_CHUNK_PAR_WORK", 768).threads(Threads::Cpus)
                .doc("ln_static_entry's counterpart of dyn_chunk_par_work. GUESS."),
            Knob::usize("dyn_agm_limbs", "DYN_LN_AGM_LIMBS", 1024).kind(Kind::Sweep)
                .doc("agm_wins' anchor: ln_dyn never takes the AGM below this many output limbs."),
            Knob::usize("static_agm_limbs", "STATIC_LN_AGM_LIMBS", 1024)
                .doc("ln_static's counterpart of dyn_agm_limbs."),
            Knob::usize("dyn_agm_par_until", "", 0)
                .threads(Threads::Pool)
                .kind(Kind::Sweep)
                .doc(
                    "On a pool of two or more threads ln_dyn takes the AGM only below this many \
                     output limbs (and from dyn_agm_limbs): the series' chunks split across threads \
                     from some size and win from there. The parallel half of the serial/parallel \
                     pair, swept on the tune's pool; it replaced the series' Amdahl fraction \
                     (DYN_LN_SERIES_PAR_FRACTION, 0.85), which scaled the serial cutoff. Default 0: \
                     the series on every pool, as before.",
                ),
            Knob::usize("static_agm_par_until", "", 0)
                .threads(Threads::Cpus)
                .doc("ln_static's counterpart of dyn_agm_par_until, on two or more CPUs. Approximate (unswept)."),
            Knob::usize("dyn_agm_terms", "DYN_LN_AGM_TERMS", 5).kind(Kind::Sweep).int_range(0, 16).doc(
                "Theta's term count T in ln_dyn's AGM on one thread (a const generic): 0..=16, \
                 THETA_MAX_TERMS.",
            ),
            Knob::usize("dyn_agm_par_terms", "", 5).kind(Kind::Sweep).threads(Threads::Pool).int_range(0, 16).doc(
                "Theta's term count T in ln_dyn's AGM on a pool of two or more threads: the \
                 parallel half of the pair with dyn_agm_terms, swept on the tune's pool at the \
                 sizes ln_dyn takes the AGM at there. 0..=16.",
            ),
            Knob::usize("static_agm_terms", "STATIC_LN_AGM_TERMS", 6).int_range(0, 9).doc(
                "Theta's term count T in ln_static's AGM: 0..=9, the T whose least-work plan fits \
                 THETA_STATIC_SLOTS.",
            ),
        ],
    },
];
