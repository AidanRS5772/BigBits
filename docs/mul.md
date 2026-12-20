# Multiplication (`src/utils/mul.rs`, `bigbits-fft`, `bigbits-ntt`)

Entries, contracts, dispatch and the transform machinery. `bigbits-fft` soundness and compile-time
`fft-verify-*` tiers are in `fft_precision.md`; GPU NTT integration is in `ntt_integration.md`;
neural-network dispatchers are in `nn_dispatch.md`; how the knobs are measured is in
`tuning_system.md`. Numbers are the M1's unless noted.

## Entries and contracts

Buffers are little-endian `u64` limbs. Dynamic entries take pooled scratch (`DynScratch`); static
entries take stack scratch (`StaticScratch<N, K, E>`, `scratch.md`) and assume every input and
output has at most N limbs. The dynamic column needs the `std` feature (a default); the static
one is what a build without it has, on `core` and one thread (`parallel.md`, "Without std").

| Operation | Dynamic | Static |
|---|---|---|
| Product | `mul_dyn` (`mul_vec`) | `mul_static<N>` (`mul_arr<N>`) |
| Square | `sqr_dyn` (`sqr_vec`) | `sqr_static<N>` (`sqr_arr<N>`) |
| High product | `hi_mul_dyn`, `hi_sqr_dyn` | `hi_mul_static`, `hi_sqr_static` |
| Middle product | `mid_mul_dyn` (`fft_mid_mul_dyn`, `ntt_mid_mul_dyn`) | `mid_mul_static` (`fft_mid_mul_static`, `ntt_mid_mul_static`) |
| Square mod B^m − 1 | `sqr_mod_bnm1_dyn` (`fft_sqr_mod_bnm1_dyn`, `ntt_sqr_mod_bnm1_dyn`) | none |
| Batch of quadratic forms | `batch_mul_dyn` (`fft_batch_mul`, `ntt_batch_mul_dyn`) | `batch_mul_static<N>` (`fft_batch_mul_static<N>`, `ntt_batch_mul_static<N>`) |

- **Overflow.** A product into `out` of l + s − 1 limbs returns the top limb. A wider `out` stores
  it and zero-fills the tail, and the call returns 0. Division follows the same convention.
- **High products** compute a limb window of the product. `hi_mul_buf`/`hi_sqr_buf` are within a few
  ulps. Above `mul.<dyn|static>_partial_<mul|sqr>` the guarded truncated product takes the operands'
  top `out.len()` limbs plus `HI_MUL_GUARD_LIMBS` = 2 below them (error at most 1 ulp; with no guard
  the whole low limb is wrong, which broke NR's reciprocal from R = 727). The guard limbs' terms are
  linear `add_mul` passes (`hi_guarded_window`), so the core product keeps its unguarded size: one
  limb past a transform size can cost 2×. The static guard is clamped so the split paths' low
  buffers fit N; windows from `out.len() = N − 1` are exact, which static `series` merges rely on.
- **Middle products** take exactly `long[2n−1] × short[n] → out[n]`; callers materialize any low zero
  padding. `ntt_mid_mul_static` is `ntt_mid_mul_dyn` on stack scratch, bit-identical to it, while
  its plan fits the guard (`static_mid_ntt_lens`): a short operand to N / 2 + 3 limbs by the
  crate's lines, which covers a `long` of N limbs and the three past N that Newton's divisor
  windows reach, and to about 0.73 N as the plans' lengths really are. Past that, and below three
  limbs, it is `mid_mul_buf`. Both NTT middle products run on a spectrum plan of 2n + 1
  coefficients (`mid_ntt_len`), because the accumulation reads two coefficients below the band.
  Those two coefficients bring column n − 2's carry into the band, and `middle_correction` adds
  the same carry again: the NTT middle product sits up to n − 1 units of limb 1 above
  `mid_mul_buf`'s (n − 2 of them on all ones), inside the bound its callers take but more than
  the band needs. It did on the first NTT too; reported 2026-12-03, left as it is. The FFT band
  holds the value to about 2^34 units of its lowest limb, which can flip a run of zeros or ones:
  compare middle products by value, never limb by limb.
- **`sqr_mod_bnm1_dyn(a, out)`** squares mod B^m − 1 (m = `out.len()`, `a.len() ≤ m`) into the
  canonical residue in [0, B^m − 1). Above `mul_floors.bnm1_floor`, `bnm1_pick.net` chooses among
  `SqrFold` (`sqr_dyn` + fold), `CyclicFft` (`fft_sqr_mod_bnm1_dyn` via `bigbits_fft::limb::SpectrumPlan`
  up to `FFT_BNM1_16BIT_CUTOFF` = 14,336), and `CyclicNtt` (`ntt_sqr_mod_bnm1_dyn` via
  `bigbits_ntt::Convolution` on `Shape::Cyclic`, CPU or optional `--features gpu`).
- **A batch entry, `(inputs, forms, outputs)`,** computes O outputs from I inputs, output k the
  value of `forms[k]`: the sum of ±2^sh·x_a·x_b over its set cells (a ≤ b;
  `Form::zero().with::<A, B>(Coef)`). It returns each output's sign (true: negative) and writes its
  magnitude. Inputs need not be trimmed; a term with a zero input is dropped, and a form left with
  none gives zero. `batch_mul_dyn` and `batch_mul_static<N>` are the dispatchers; behind them are
  three engines that can also be called alone: `fft_batch_mul`, `ntt_batch_mul_dyn` and
  `ntt_batch_mul_static<N>`. See [Batched products](#batched-products).
  - **An output's length says how much of it is wanted** (`batch_mul_dyn`; the user's design of
    2026-11-18). `batch_out_lens` is an output's length in full: the top of its largest shifted
    term with every input counted as full to its top limb, plus a guard bit per doubling of the
    term count. It is taken from the inputs' lengths as given and reads no limb. A buffer of that
    many limbs or more gets the exact value, zero-filled above. A shorter one is a **window**, a
    high product: the top `out.len()` of those limbs, within one unit of its lowest (the floor of
    the magnitude; the sign is the computed value's, so a value within a unit of zero may read
    either). See [Windows](#windows).
  - The engines called alone and `batch_mul_static<N>` take no window yet: they need
    `batch_tight_lens` limbs, the value's own (by the inputs' bits, `batch_out_lens` or a limb
    under it; `batch_outs_fit` checks it), and the static dispatcher returns
    `CapacityError { min_n }` before touching an output when one needs more than N.

## Dispatch

Every dispatcher has a pure predicate at explicit knobs (invariant 6 of `tuning_system.md`):
`dyn_dispatch_at`, `static_dispatch_at`, `dyn_sqr_dispatch_at`, `static_sqr_dispatch_at`,
`hi_alg`, `dyn_mid_dispatch_at`, `static_mid_dispatch_at`, `bnm1_dispatch_at`, `batch_pick_at`,
`batch_static_pick_at`. Since 2026-12-15, `MulEq` is purged and all multi-input / thread-dependent
multiplication-stack dispatchers are small neural networks (`utils::net::pick`, pure `core`, with
x86-64 SSE2 4-wide evaluation; `nn_dispatch.md`).

**Dynamic products and squares** (`mul_dyn`, `sqr_dyn`):
1. `mul_dyn`: s = 1 → copy-free `mul_set1_buf` (`Rows::set`); s = 2 → copy-free `mul_set2_buf`
   (`Rows::set2`); small shapes read `mul.kara` (`is_school`).
   `sqr_dyn`: reads `mul.sqr_small` (1D measured bottom-up table of School / Kara / Toom3 / model,
   also read by `karatsuba_sqr_mul` and `toom_3_sqr`'s recursive sub-squares).
2. Past the table (`mul.kara` or `mul.sqr_small`'s `model` tier), `mul_pick.net` (15-32-5:
   School / Kara / Toom3 / FFT / NTT) picks among the eligible algorithms (`MulAlg`: `Toom3` when
   `s >= mul.toom3_leaf` / `n >= mul.toom3_sqr_leaf`, `Fft` when `utils::fft_product_allowed(la, lb)`
   holds under `FFT_VERIFICATION`, `Ntt` always eligible past small floor). Inputs (`MUL_NET_INPUTS`)
   are `log2_l`, `log2_s`, `log2_sum`, `ratio`, `is_sqr`, `fft_can`, `gpu_can`, `octave_l`,
   `octave_sum`, four pool-gated smooth-radix transform inputs (`fft_pad`, `fft_odd` from exact
   `bigbits_fft::Product::transform_len()`, plus `ntt_pad`, `ntt_has5`, zero below calm floors),
   `log2_toom3_leaf`, and `log2_threads` (only querying `pool_width()` past calm floors).

**Static products and squares** (`mul_static<N>`, `sqr_static<N>`, `#![no_std]`):
`mul.kara` / `mul.sqr_small` → `mul_static_pick.net` (8-32-5: School / Kara / Toom3 / FFT / NTT),
masking `Toom3` by `mul.toom3_leaf` / `mul.toom3_sqr_leaf` and `StaticScratch::<N, 2>::LEN`, and
masking `Fft` by `fft_product_allowed` and `FftScratch<N>` capacity. Identical in `std` and `no_std`
(zero threads, zero `cfg(feature = "std")`).

**Middle products** (`mid_mul_dyn`, `mid_mul_static<N>`):
- Dynamic: `mid_mul_buf` below `mul.mid_floor`, then `mid_pick.net` (8-24-3: School / FFT / NTT),
  masking FFT by `s <= FFT_MID_16BIT_CUTOFF` (10,642).
- Static: `mid_mul_buf` below `mul.mid_static_floor`, then `mid_static_pick.net` (4-24-3: School /
  FFT / NTT), masking FFT by `FFT_MID_16BIT_CUTOFF` + `FftMidScratch<N>` and NTT by `static_mid_ntt_lens`.

**Cyclic squares mod B^m − 1** (`sqr_mod_bnm1_dyn`):
`SqrFold` below `mul_floors.bnm1_floor`, then `bnm1_pick.net` (7-24-3: SqrFold / CyclicFft / CyclicNtt),
masking `CyclicFft` by `m <= FFT_BNM1_16BIT_CUTOFF` (14,336).

**Batches** (`batch_mul_dyn`, `batch_mul_static<N>`):
- Dynamic: under `batch.terms_to` / `batch.sparse_to`, term by term; past them, `batch_pick.net`
  (23-32-4: Terms / FftShared / NttShared / Apart), masking `FftShared`/`Apart` by `fft_batch_sound`
  and `NttShared` by `ntt_batch_sound`.
- Static: under `batch.static_terms_to`, term by term; past it, `batch_static_pick.net` (14-32-3:
  Terms / FftShared / NttShared), masking `FftShared` by `fft_batch_sound` + `FftBatchTables`/`Spectrum`
  capacity and `NttShared` by `ntt_batch_sound` + `ntt_batch_static_runs`.

`mul.kara` on the M1: Karatsuba from 44 limbs for squares and 49 at l = 4s; every row from s = 61
is Karatsuba. The schema default is the old `is_school_at(l, s, 63, 52.0)` boundary. A preset
replaces it, so **tests must find boundaries with `is_school`, never from default values**.
`karatsuba_mul` has no fallback where its scratch is too short (since `c73c96d`, 2026-12-07).
`mul.chunking_karatsuba` and `mul.karatsuba` scale `mul_work` (the static series model's product count).

**Schoolbook basecase and linear rows (`utils.rs`, `mul::strips`, section `base` v5).** Every scalar
row kernel behind `Rows` (`add`, `add_c`, `set`, `set_c`, `set_c_in_place`, `set2`,
`set2_in_place`, `sub`, `set4`, `add4`, `diag`) lives in `utils.rs`, since Knuth's division and
`add_mul`/`sub_mul`/`mul_set` run them too (`mul.rs` depends on `utils.rs`, never the other way):
- **x86-64 with ADX (`Adx`):** 8-limb `mulx`/`adcx`/`adox` loops for `add_c`, `set_c`/`set_c_in_place`,
  and `sub` (with swapped CF/OF chains in `sub`), 4-limb rolling 2-row `set2`/`set2_in_place`
  (private `adx_set2_row`, zero-spill 12-GPR single-pass, backing `mul_prim2` and `mul_buf` `s = 2`),
  four-row write-only `set4` and accumulating `add4` (`adx_row4_impl!`), and 8-limb `diag` (using
  `dec rcx; adox {b}, {b}; jnz` to restore `OF` without `jrcxz` in the hot loop). `mul_col` uses an
  8-limb dual-chain `mulx`/`adcx`/`adox` dot product (`mul_col_adx`, `len >= 24`) while short-window
  column loops keep a leaf `mul`/`add`/`adc` fast path. Runtime detection in `utils/mod.rs` uses
  `#![no_std]` `CPUID` + `XGETBV(0)` cached in an `AtomicU32` (covering ADX/BMI2, AVX2, and AVX2+FMA).
- **x86-64 without ADX (`Base`):** 4-limb staged `mul`/`add`/`adc` loops for `add_c`,
  `set_c`/`set_c_in_place` (private `x86_base_set_row`), and `sub`; Rust defaults for
  `set2`/`set2_in_place` and `diag` (`double_add_sqr_diag`).
- **AArch64 (`Base`):** 4-limb `mul`/`umulh` loops for `add_c`, live-`C` `set_c`/`set_c_in_place`
  (private `aarch64_set_row`), `set2`/`set2_in_place` (private `aarch64_set2_row`), `sub`
  (`subs`/`sbcs`/`cinc cc`), register-rotating four-row `add4`, and `diag` (`adcs` + `extr`/`orr`).
  `mul_col` uses a 4-limb tree reduction.

Above the scalar rows, `mul_buf`, `sqr_buf`, `mid_mul_buf`, `hi_mul_buf`, and `hi_sqr_buf` implement
the [schoolbook optimization plan](schoolbook_optimization_plan.md) behind section `base` v5 knobs:
- Fixed unrolled tiny paths: `mul_fixed_eq::<2/3/4>` in `mul_buf` (with `3×3` and ADX `4×4` split
  out of line so `mul_buf` keeps a lean prologue; `bl == 1, 2` route directly to `mul_set1_buf` /
  `mul_set2_buf`) and `sqr_fixed_2`/`sqr_fixed_3` in `sqr_buf`.
- Four-row products (`mul_buf_four_rows` via `Rows::set4`/`add4`, gated by `bl >= 4 && al <=
  base.four_row_max`, split into its own `rows_dispatch!` frame from single-row `mul_buf_single`)
  and doubled-multiplier squares (`sqr_doubled_rows` using `Rows::set4`/`add4` up to
  `four_row_max.max(16)`, gated by `4 <= n <= base.sqr_doubled_max`, split from `sqr_buf_diag_scalar`).
- Bit-identical row-based middle product (`mid_mul_buf_by_rows`, gated by `n >= base.mid_row_min`,
  default 16).
- **`mul::strips` in `src/utils/mul.rs`** (pure `core`, `#[inline(never)]` ~3–4.6 KB 32-byte-aligned
  frames, gated off by default via `BASE_NEVER = 1 << 30` until tuned by `cargo tune tune base`):
  AArch64 NEON 28-bit strips (`STRIP28_MAX_S = 112`), x86-64 AVX2 28-bit strips (`STRIP28_MAX_S =
  112`), and x86-64 AVX2+FMA 48-bit 5-op split strips (`STRIP48_MAX_S = 114`, selected when
  `base.x86_fma_strips` is true, with 2× unrolled `strip_acc`, YMM-vectorized `pack`, and explicit
  unaligned tail copies; exact under all four IEEE 754 rounding modes). Full products and high
  products gate strips by harmonic mean (`2*l*s/(l+s) >= base.simd_mul_min` and
  `2*w*s/(w+s) >= base.simd_hi_min` after trimming operands to `w + HI_MUL_GUARD_LIMBS` (`w + 2`)
  limbs); `hi_sqr_buf` runs half-triangle `hi_sqr_*_strips` above a scaled threshold
  `min + min * 7 / 8`; full squares and middle products gate by `n >= base.simd_sqr_min` /
  `base.simd_mid_min`. Arbitrary long lengths `l` run in fixed-size panels (`112` / `114` limbs).

**High products.** `hi_mul_buf` and `hi_sqr_buf` run output strips when their harmonic-mean gate
fires, otherwise their columns kernel up to `mul.hi_mul_row` / `mul.hi_sqr_row` limbs of window and
their rows kernel above; the guarded product takes over above the partial cutoffs.

**Harness:** `benches/schoolbook_profile.rs` (`cargo bench --bench schoolbook_profile -- time
[FILTER] | check | list`) times 319 cases across linear rows, balanced/unbalanced/thin schoolbook
and dynamic entries, drawn-size loops (branch predictor), Knuth division, and 16 KiB page-cross
scenarios, checking every case against an independent 32-bit oracle. On the M1 with `cargo tune
tune base --level normal` (`presets/local.toml`: `mid_row_min = 4`, `four_row_max = 20`,
`sqr_doubled_max = 56`, `simd_mul_min = 19`, `simd_sqr_min = 41`, `simd_mid_min = 23`,
`simd_hi_min = 15`), `schoolbook_profile` reads 0.58× on `lin/sub`, 0.71× on `lin/prim2`, 0.78×
on `mul_buf`, 0.87× on `sqr_buf`, 0.67× on `mid_buf`, 0.77× on `hi_buf`, and 0.48× on 16 KiB
page-crosses; `tuning_bias --compare` reads 0.902× across `mul` (0.456× on `mid_mul_dyn 100`),
0.934× across `div`, and 0.939× across `series` against `167224d`. See
[schoolbook_optimization_plan.md](schoolbook_optimization_plan.md) for full numbers and x86 status.

## Karatsuba

`karatsuba_mul` is the dispatcher at every node: a short side of one or two limbs is
`mul_prim`'s or `mul_prim2`'s, the table's schoolbook shapes are `mul_buf`'s, and every other
shape is one level of `karatsuba_core` at the cut `karatsuba_split` gives (l ≥ s, l ≥ 4,
half = ⌊l/2⌋):

- **s ≥ half + 2: a Karatsuba level at half.** z0 = a0·b0 and z2 = a1·b1 are made in place and
  (a0 + a1)(b0 + b1) in the cross buffer. The high parts are the longer ones (a1 by a limb for an
  odd l; b1 only in an odd square shape), so each sum starts from its longer part (`sum_into`).
  The cross buffer is l − half + max(half, s − half) + 1 limbs, the cross product is under
  4 B^(that − 1), and all of it fits `out[half..]` of an exactly sized output: the last step is
  one add. A limb closer, at s = half + 1, it has no room: for an even l the middle term's top
  limb is the product's own top limb, which an exactly sized output returns, and for an odd l
  the cross product is a limb longer than `out[half..]`. (Until 2026-12-04 the core split at
  ⌈l/2⌉ and folded what did not fit into its returned limb.)
- **s ≤ half + 1: the long side alone is cut, at max(half, s)** (`split_mul`, shared with Toom-3),
  the first point from half that leaves the short side whole. a0·b goes to `out[..cut + s]`, a limb
  wider than it, so nothing above it is filled; the s limbs of it that a1·b overlaps are kept in the
  cross buffer (s limbs); a1·b goes to `out[cut..]` under the output's own contract (an exactly
  sized output returns its top limb, a wider one holds it), and the kept limbs are added back. The
  recursion is what chunks an unbalanced product: there is no chunking kernel since 2026-12-04
  (`chunking_karatsuba` cut the long side into pieces of s limbs).

`find_karatsuba_scratch` is 0 where `karatsuba_mul` takes no Karatsuba level (the table read once,
at the top) and `karatsuba_level_scratch` elsewhere: **a bound on the need under every valid
table** (2026-12-08), which reads no table. A table can only make a product schoolbook, which asks
nothing, so the need with every product of s ≥ 4 Karatsuba (the table's least for Karatsuba)
bounds every table's. The bound follows the levels that cut the long side alone (each keeps s
limbs; the long sides of a depth are within a limb of each other, so it walks those two), and
bounds a long side under 2s − 2, a Karatsuba level, by `kara_long_bound`: a level on a long side
of L keeps at most 2⌈L/2⌉ + 1 limbs and leaves products of at most ⌈L/2⌉ + 1 limbs a side. That
is the worst case over every table plus at most 16 limbs at every shape to l = 3000 (1 on
average; 19 at most on shapes sampled to 2^20), and on the default table asks 54 limbs past what
the stand-in sizing before it asked on average (124 at most). A product that fits N is asked
under 2N (at most 1.89 times its length, at the smallest shapes), so the static guard of 2N,
which caps the request, is never short within contract. A balanced product asks about 2l and an unbalanced one about
s·log2(l/s) + 2s.

Before, the sizing read the live table through a stand-in for a level's low and cross products
(the cross product with both sums carried; a schoolbook stand-in reserving its own cross buffer
from 2026-12-05). Every table is non-monotone at its boundary (on the default, 54 × 54 is
Karatsuba and 55 × 54 schoolbook), so a stand-in could miss a Karatsuba product a limb smaller:
it covered the default table and the M1's to l = 3000, and `random_knobs` found a table it ran
short on, in `rcp_static` at N = 1024, a panic once the fallback had gone. An exact walk over
every product under the live table was built and dropped on 2026-12-05 (1.0-1.5% of a call at the
smallest Karatsuba shapes: `tuning_implementation.md`, "Karatsuba's scratch sizing").
`examples/nn_collect.rs` sizes a forced level by `karatsuba_level_scratch`.
`test_karatsuba_scratch_covers_every_table` holds it to the worst case over every table, at every
shape to 700 limbs and scattered to 2^22, and `test_karatsuba_scratch_covers_need` the entry's
sizing to a walk under the live table.

The knobs and equations still say chunking for s ≤ ⌈l/2⌉ (`mul.chunk_rec_*`,
`mul.chunking_karatsuba`, `mul.ntt_chunking_karatsuba`, `chunking_karatsuba_cost`): the form
l·s^(e−1) is the recursion's too, but `mul.kara` and both Karatsuba fits were measured on the
kernel that went, and nothing was retuned.

Three silent wrong-result bugs lived here (`fixed_bugs.md`); random operands reach none of them.
Any change near this buffer arithmetic needs structured operands (zero halves, powers of two,
all-ones) against schoolbook `mul_buf`, into an exact output and a wider one
(`test_karatsuba_split_boundary_shapes`).

**The square** (`karatsuba_sqr_core`) is the product's balanced level on one operand, at
`karatsuba_split(n, n)`'s split and cross length (⌊n/2⌋, 2⌈n/2⌉ + 1): the high half is the
longer at an odd n, the sum starts from it (`sum_into`), the cross term fits `out[split..]` of an
exactly sized output from n = 4, and the last step is one add. z0 and z2 tile the output and each
is written whole, so nothing is zeroed first. Recursive sub-squares read `mul.sqr_small` (falling
back to `mul.karatsuba_sqr` past the table's `model` tier), while `karatsuba_sqr_level_scratch`
bounds scratch knob-independently down to `n <= 5` so every valid table fits `StaticScratch<N, 1, 192>`.
(Until 2026-12-07 it split at ⌈n/2⌉, built its sum by a copy and an add, and zeroed its output
first; the entries then took no level at 3 or 5.) `test_karatsuba_sqr_split_shapes` holds it to
schoolbook on structured operands.

The static entries are the dynamic ones on stack scratch: `karatsuba_entry_static` gives
`karatsuba_mul` up to 2N limbs (a product that fits N asks for under 2N), and
`karatsuba_sqr_entry_static` N + 192. Until 2026-11-17 their scratch stopped at N and static-only
variants covered the shapes that needed more.

## Toom-3

Built 2026-12-05 and **dispatched since 2026-12-15**: `mul_pick.net` (dynamic) and
`mul_static_pick.net` (static) choose `Toom3` alongside School, Karatsuba, FFT, and NTT, with
swept leaf thresholds `mul.toom3_leaf` and `mul.toom3_sqr_leaf` (replacing `TOOM_3_GUESS` and
`TOOM_3_SQR_GUESS`; `toom_3_entry_*` and `toom_3_sqr_entry_*` remain directly callable). Static
dispatch guards `Toom3` against `StaticScratch::<N, 2>::LEN`.

`toom_3_mul` is the dispatcher at every node: a short side under the cut (`is_toom_3`:
`TOOM_3_GUESS`, 200 limbs, a GUESS nothing tuned, well above the M1's crossover (below, "The
cuts on the M1"); a compile-time assert keeps it at least 5, so
l ≥ 5 and a's last piece is nonempty) goes to `karatsuba_mul`; for s ≤ ⌊l/2⌋ it cuts the long side in two (`split_mul`,
shared with `karatsuba_core`), and past half it takes `toom_33` or `toom_32` at k = ⌈l/3⌉:
a = a0 + a1 X + a2 X², X = B^k, a2 of la2 = l − 2k limbs (k − 2 to k). By shape:

- **s > 2k: Toom-(3,3)**, at 0, 1, −1, 2 and ∞. The evaluations (`toom_3_eval`, from
  g = x0 + x2: s1 = g + x1, |sm1| = |g − x1| and its sign; then, in `toom_33`, s2 = s1 + x1 + 3 x2
  by `add_mul`'s row, which costs less than a shift and a subtraction) take k + 1 limbs
  with tops of at most 2, 1 and 6, and are multiplied **as they are**: a sum is a limb longer
  than k only where it carries (`trim_top`, Karatsuba's `sum_into` likewise), so each of v1, vm1
  and v2 is k × k, (k + 1) × k or (k + 1) × (k + 1) by its operands, into a slot of 2k + 1 limbs
  that holds any of them. GMP's layout: bs1, as2 and bs2 sit in `out[..3k + 3]` until the
  products overwrite them; scratch holds vm1 (`[0, 2k + 1)`, g before it), v2 (`[2k + 1, 4k + 2)`,
  asm1 and bsm1 before it) and as1 (`[4k + 3, 5k + 4)`), and the recursion past 5k + 4. The
  products run vm1, v2, v1 (into `out[2k..4k + 1]`), v0 (`out[..2k]`), so each one's inputs are
  read before anything lands on them. The interpolation is GMP's sequence (in coefficients of
  c4..c0): v2 − vm1 [15 9 3 3 0], ÷ 3 [5 3 1 1 0] (one pass, `addsub_divexact_by3`: GMP's
  `bdiv_dbm1`, the product by (B − 1)/3 off the carry chain), (v1 − vm1)/2 [0 1 0 1 0] (`add_rsh1`
  where vm1 < 0, `rsub_rsh1` where vm1 ≥ 0), v1 − v0 [1 1 1 1 0], (t − t1)/2 [2 1 0 0 0]
  (`sub_rsh1`), t1 − tm1 [1 0 1 0 0]; then vinf = a2 b2 goes to `out[4k..]` over v1's top limb,
  which is kept aside, and c3 = t2 − 2 vinf, c2 = t1 − vinf, c1 = tm1 − c3. vinf is
  `out[4k..4k + lv]` and the limb the product returned. The three rsh1 kernels and
  `addsub_divexact_by3` are asm on both architectures (`mul.rs`, "TOOM-3 LIMB KERNELS", with
  `split_buf` and `split_buf_mut`; in `utils.rs` until 2026-12-07), each one pass with its carry
  chain in CF (C on AArch64), kept in a register across what clobbers it: x86-64's `shrd` and the
  step's `sub`/`sbb`; AArch64's `extr` leaves C alone. t2 − 2 vinf is `sub_twice` (GMP's
  `sublsh1_n`, `sub_mul(x, y, 2)` to the limb), one borrow chain with 2 vinf made by shifts: on
  AArch64 by `extr`, about 1.1 cycles a limb where `Base::sub`'s row (its product carry and its
  borrow sharing C, one limb a pass) takes about 3.3; on x86-64 by `shld`, which writes CF, so the
  borrow waits in a register across a block's shifts as in the rsh1s, 8 limbs a block with y read
  at x + d and both streams prefetched 4 lines ahead (the hardware prefetchers fall behind on 8
  limbs a block from L2 off line alignment): about 1.45 to 1.5 cycles a limb on the i7 from L1 or
  L2, where the 4-limb kernel before it took 1.6 to 1.7 and the ADX sub row about 2.3
  (`tuning_implementation.md`, "`sub_twice` on the i7").
- **⌊l/2⌋ < s ≤ 2k: Toom-(3,2)**, at 0, 1, −1 and ∞ (b = b0 + b1 X, b1 of t = s − k limbs; since
  l ≥ 5, s > ⌊l/2⌋ implies s > k so b1 is at least about l/6 limbs): as1 and
  bs1 in `out[..2k + 2]`; v1 (asm1 and bsm1 before it) and vm1 (g before it) in scratch, 4k + 2
  limbs; v0 at `out[..2k]` and vinf = a2 b1 at `out[3k..]`. (v1 − |vm1|)/2 (`sub_rsh1`) and |vm1|
  plus it are c0 + c2 and c1 + c3 where vm1 is negative and the other way round where it is not, so
  no sign is a reverse subtraction; c2's low k limbs fill the gap `out[2k..3k]`.
- **s ≤ ⌊l/2⌋: 2-way half-cut** (`split_mul` at ⌊l/2⌋, shared with `karatsuba_core`): a0 b and a1 b
  at 0 and ⌊l/2⌋, keeping the s overlap limbs in scratch and adding them back. Beats Toom-(3,2) in
  both recursive work and linear overhead up to s = ⌊l/2⌋ and replaces Toom-(3,1).

Every coefficient is added in by `add_at`, which adds what fits and hands back what lands past
the output's end: c3 (in Toom-(3,2), c2) can put a unit into the limb an exactly sized output
returns, when b's last piece is one limb (checked in a Python model over every shape to l = 59
before it was built). The returned limb is a wrapping sum of the vinf product's own and those.

**Scratch** (`find_toom_3_scratch`): a level's slots (5k + 4, 4k + 2 or s) and the most its
products ask, recursing. As a sum's length follows its carries, the sizing reads **all three
shapes an evaluated product can take** (the user's choice of 2026-12-05: no stand-in and no
fallback), about 3^depth calls (depth log3(l / cut)) with Karatsuba's sizing at the leaves. On
the default table (k + 1) × (k + 1) alone always asks the most of the three, to k = 1500 at cuts
5, 9, 13 and 200 (measured 2026-12-05, while the cut was an argument); on the M1's, at the cut of 200, a smaller shape asks more at 22 values of k
(by up to 77 limbs at k = 48, by up to 24 at sizes a Toom level reaches, from k = 88), where
Karatsuba's own boundary puts (k + 1) × (k + 1) on schoolbook and (k + 1) × k on Karatsuba. A
balanced product asks about 2.5 l; one that fits N, about 1.25 N; the static entry gives 2N.

**The square** (`toom_3_sqr`, built 2026-12-07; recursive sub-squares read `mul.sqr_small` for
direct School / Karatsuba / Toom-3 dispatch, falling back to `mul.toom3_sqr_leaf` past the table's
`model` tier without invoking `mul_pick.net` inside recursion) cuts x of n limbs as a product's long
side is cut: a = a0 + a1 X + a2 X², X = B^k, k = ⌈n/3⌉, a2 of r = n − 2k limbs (k − 2 to k), and takes
**five squares** at 0, 1, −1, 2 and ∞, as GMP's `mpn_toom3_sqr` does:

- p1 = a(1) and |pm1| = |a(−1)| by `toom_3_eval` (the sign ignored: it squares away), and
  p2 = a(2) = p1 + a1 + 3 a2 as `toom_33` makes it (`add_mul`'s row); k + 1 limbs with tops of at
  most 2, 1 and 6, squared as they are (`trim_top`) into slots of 2k + 1.
- The interpolation is `toom_33`'s with vm1 ≥ 0: the ÷3 subtracts (`addsub_divexact_by3` with
  `add` false) and (v1 − vm1)/2 is `rsub_rsh1`, so no step depends on a sign. vinf = a2² goes to
  `out[4k..]` over v1's top limb, kept aside, and c3, c2 and c1 follow as in `toom_33`.
- **Layout.** Scratch: vm1 (`[0, 2k + 1)`, g before it) and v2 (`[2k + 1, 4k + 2)`, |pm1| before
  it), 4k + 2 a level, then the recursion. Out: p1 in `out[..k + 1]` and p2 in
  `out[2k..3k + 1]`; the squares run vm1, v2, v1 (into `out[2k..4k + 1]`), v0 (`out[..2k]`), so
  each one's input is read before anything lands on it.
- **Scratch** (`find_toom_3_sqr_scratch`): the level's 4k + 2 and the most its squares ask over
  every length one takes (k and k + 1, and r), the Karatsuba square's sizing under the cut. Every
  square that fits N asks under 2N at N of 513, 1,024, 4,200 and 16,600
  (`test_static_toom_3_guard_holds_every_product`); the static entry gives 2N.

Four squares and one product (Chung and Hasan's asymmetric SQR3: S3 = 2 a1 a2 in place of the
square at 2, no ÷3 and fewer passes) was built first the same day and replaced on an estimate,
not a timing: a product costs more than a square at k by (1 − σ) M(k), σ = S/M about 0.6 to 0.7
here, which grows as k^1.58, while the passes it saves are about 11 to 15 cycles a limb of k
(`tuning_implementation.md`, "Toom-3's square").

**Harness:** `benches/toom3_profile.rs` (`cargo bench --bench toom3_profile -- time [FILTER] |
check | loop CASE SECONDS | list`): the entries and Karatsuba's at the same shapes, each
variant at the top level, the square's entries against the Karatsuba square's
(`toomsqr/*`, `staticsqr/*`, `karasqr/*`; the filter `sqr` takes them all), both sizings alone,
and the limb kernels the interpolation calls (`kern/*`: the rsh1s, the ÷3 and `sub_twice` at
2k + 1 limbs, inc and dec); `loop` is for samply.

**The cuts on the M1** (measured 2026-12-07, not acted on: both are still GUESSes, shared with
x86): one Toom level over Karatsuba against Karatsuba alone ties at about 90 limbs for the square
and wins from about 110 (0.87 at 140), and for a balanced product wins from 60 to 80 limbs. Whole
squares at a cut of 100 to 120 read 0.90 to 1.00 of their time at 200, never worse
(`tuning_implementation.md`, "Toom-3's square on the M1").

## The 16-bit FFT

Real FFT through `rustfft` on 16-bit digits. Details and evidence: `fft_precision.md`.

- **Sizes.** `find_fft_size(n)` is the smallest 4·o·2^a ≥ n with o in {1, 3, 5, 7, 9}. rustfft's
  NEON planner runs only 2^k and 3·2^k through radix-4; other odd parts cost 1.2–1.9× per point, and
  sizes outside this set lose to a slightly longer cheap one.
- **Per-thread cache.** `FFT_CACHE` holds the plans and `fft_twidles(n)`, one exact `cis` table per
  transform size. A product keeps the cache borrowed while it runs. A batch doesn't: it takes the
  plans and the table out as handles of their own (`FFTCache::prep_shared`), as its transforms can
  be tasks on the pool, and a thread that waits there may run another FFT.
- **Two layouts.** A product's operands go in as a pair, one in each component of a point
  (`decompose`, `FFTCache::prep_mul`): one forward transform of n points for both. A single operand
  goes in **packed**, two digits a point (`decompose_packed`, `FFTCache::prep_packed`): a forward
  transform of n/2 points. Squares and batches take the packed layout. Either way the inverse
  transform has n/2 points.
- **Stages.** `decompose`/`decompose_packed` write balanced digits in [−2^15, 2^15) (`balance_limb`; an
  operand's top digit stays unsigned, `fft_absorb_top_carry`, so no transform grows). `recombine`
  and `sqr_recombine` turn the operands' spectra into the product's, a conjugate pair at a time.
  `scale_and_round` multiplies by 1/n at power-of-two lengths, bit-identical to the division other
  lengths keep, and returns the call's `FftRounding`. `fft_accumulate_signed` carries the signed
  coefficients.
- **SIMD forms.** The pair loops of `recombine`, `sqr_recombine` and the batch's three kernels each
  have a scalar loop, which is also the tail of the others and the `*_standard` form the tests
  compare against:

  | Target | Step | Agreement with the scalar loop |
  |---|---|---|
  | AArch64 (`*_aarch`, NEON) | two conjugate pairs | a few ulps: its products are fused |
  | x86-64 with AVX2 (`*_x86`, picked by `is_x86_feature_detected!("avx2")`) | four conjugate pairs | exact: the same operations in the same order, unfused |
  | anything else | one pair | it is the scalar loop |

  The AVX2 forms hold four values a register in the order 0, 2, 1, 3 (`load_complex4`,
  `store_complex4` and their `_rev` forms for the descending half), since `unpack` works inside
  each 128-bit half. They take no FMA: nothing else here asks for more than AVX2, and it keeps an
  x86 result the same whichever of the two paths ran. `recombine`'s and `sqr_recombine`'s were
  added 2026-11-15 (they had been scalar on x86), with every `tuning_bias` output hash of the x86
  build unchanged by it. `decompose`, `decompose_packed` and `scale_and_round` have AVX2 forms of
  their own.
- **Checks.** A call whose rounding distance passes `FFT_FOLD_TRIGGER` (0.25) runs the fold check
  (`fft_fold_agrees`) and is redone on the NTT only if that fails, outside the `FFT_CACHE` borrow.
  Products and squares also check residues (`verify.rs`) in debug builds, and in release when
  `FFT_RESIDUE_CHECK` is set (off: 2.55 ns per limb, 5.6–20% of the FFT). Counters:
  `fft_reroutes()`, `fft_fold_checks()`, `fft_fold_reroutes()`, `fft_residue_reroutes()` (should
  stay 0).
- **Entries.** `fft_entry`, `fft_sqr_entry`, `fft_mid_mul`, `fft_sqr_mod_bnm1` are checked. The
  crate-internal `fft_entry_checked`/`fft_sqr_entry_checked` take the fold check as a flag. The
  doc-hidden `*_raw` entries redo nothing and return the `FftRounding` beside the result. A checked
  entry just redoes a wrong FFT, so tests of FFT arithmetic must go through the raw entries.
- **Limits** (`mod.rs`): `FFT_16BIT_CUTOFF` 131066 output limbs, `FFT_SQR_16BIT_CUTOFF` and
  `FFT_MID_16BIT_CUTOFF` 65533, all on the 2^19-digit transform and the largest a compile-time
  assert allows (a balanced coefficient stays under 2^48); `FFT_BNM1_16BIT_CUTOFF` 57344 modulus
  limbs. They bound soundness, not only speed, and are never knobs.

## Batched products

A batch engine shares transforms across the products of a batch: each input is transformed once
and each output once, I + O transforms, where separate calls take two a square and three a product
(a complex product, 4 inputs and 2 outputs: 6 against 12). Three engines do it, and the
dispatchers choose between them and the term-by-term path:

| Engine | Transform | Sound while | Otherwise |
|---|---|---|---|
| `fft_batch_mul` | the 16-bit FFT, checked as `fft_entry` is | `fft_batch_sound` | term by term (`mul_dyn`, `sqr_dyn`) |
| `ntt_batch_mul_dyn` | the NTT crate's spectra (`SpectrumPlan`), exact | `ntt_batch_sound` | term by term (`mul_dyn`, `sqr_dyn`) |
| `ntt_batch_mul_static<N>` | the same on stack scratch (`StaticScratch`) | `ntt_batch_sound`, and a span within N | term by term (`mul_static`, `sqr_static`) |

They share the forms, the split of a term's shift, the pre-shift solver, the write of an output and
the term-by-term path. What differs is the digit a transform works in (`BatchDigits`: 16 bits on the
FFT, a limb on the NTT) and how its soundness limit counts a term.

**Live terms** (`BatchLive`). A call reads its forms once, into each output's live terms (both
inputs nonzero) in the form's order, beside the inputs' trimmed lengths. The components, the shape,
the solver, the equations' counts and the engines walk those few terms: a form is a grid of I²
cells, and a call walks its terms dozens of times. A component, or the outputs a failed check
sends back, is the same list with the other outputs left without a term (`BatchLive::only`). Term
by term and its equation go product by product, so they read the grids, once, under a mask of
outputs.

### The dispatchers

(The user's design of 2026-11-16.)

**Components.** Outputs are grouped when live terms of theirs read one input, directly or through
other outputs (`batch_components`, a fixed point over the inputs' ties, O(O·I²)). Each component
is a batch of its own: it gets its own shape, so a 40-limb group beside a 300-limb one no longer
rides on the larger group's transform. A component reaches an engine as the call's live terms
without the other outputs' (and the term-by-term path as the forms under a mask of its outputs);
the engines' cores leave an output with no live term alone (the entries clear such outputs), so a
core writes its own component's outputs and nothing else.

**Singles.** A component of one output with one live term is one product. It goes to `mul_dyn` or
`sqr_dyn` (`mul_static`, `sqr_static`) straight into the output above the shift's limbs, then the
bit shift (`batch_single`); its sign is the term's. `[a, b, c, d] → [ab, cd]` is two singles. One
output of two products is not: it shares an inverse transform. A single that is a window is its
high product, which term by term makes (`BatchRoute::Single` still).

**What runs side by side** (2026-11-18; asked, the user added nothing to it). In both dynamic
engines the inputs' transforms run side by side, and then each output's algebra, inverse
transform, checks and write as one task (inputs → transforms → sums in the spectrum → transforms
→ outputs), behind the engines' gates ("On the pool", below, for each); on the NTT the crate
runs a transform's primes beside one another as well. In turn, on the calling thread: the
components of one call, term by term's products and its sums, a window's last copy, and
everything under a gate. The static NTT engine's stages run in turn on the thread it is called
on, at every size: static code never reaches the pool.

**The cost model went on 2026-12-01.** Each path had a fitted equation (`BatchEq`, 52 knobs of
section `batch`: term by term past its products, the FFT batch on one thread and past its pool
gate, the NTT batch, and the kernels `mul`'s equations didn't cover, squares and NTT products,
`hi_sqr_buf`), and the dispatcher took the least price until 2026-11-30, when a network took the
pick ("The pick", below). After that they priced each way for rect's block length
(`batch_forms_ns`) and for the network's tuner's baseline (`--teach`, its live line); rect's
length became a network's on 2026-12-01 and the user had them removed the same day ("remove
the equation"), with `hi_mul_buf`'s, which only they read (`batch` version 10, `mul` 19; the
preset's two sections moved by hand, values kept). What the dispatcher still works out of a
component is counts, not prices: its ways and their shapes, and term by term's passes and
products (`BatchKnobs::terms_counts_of`), which the network reads. The forms, their fits and
what was learned fitting them (the pool in the equations, the FFT batch's two sides of its gate,
the NTT's stages a radix, term by term's constants) are in git history at `e73e409` and in
`tuning_implementation.md`.

**The floor** (`batch.terms_to`, swept; `batch_terms_at`; the user's say, 2026-11-17, in place
of a table). A component goes term by term with no shape worked out and no network read when its
longest input in use has at most `batch.terms_to` limbs and it has no more terms than transforms
(the inputs it reads, and its outputs). Under it a transform never wins on such a batch, and
working that out was most of a small call. The second condition is what makes the first true: a
batch shares its transforms among its products, so a denser one wins lower.

The FFT batch's time over term by term's, equal inputs, both forced (M1, 2026-11-17):

| Batch (terms, transforms) | 32 limbs | 48 | 64 | 80 | 96 | 128 | The FFT batch first wins at |
|---|---|---|---|---|---|---|---|
| a², ab, b² (3, 5) | 2.40 | 2.01 | 1.65 | 1.93 | 1.23 | 1.09 | past 200 |
| complex product (4, 6) | 1.76 | 1.25 | 1.23 | 1.12 | 0.84 | 0.72 | 96 |
| a² + ab + b² (3, 3) | 1.76 | 1.26 | 1.02 | 1.18 | 0.79 | 0.66 | 96 |
| four squares + ab (5, 5) | 1.49 | 1.25 | 1.02 | 1.20 | 0.80 | 0.68 | 96 |
| six products in two outputs (6, 6) | 1.56 | 1.19 | 0.99 | 1.19 | 0.77 | 0.68 | 96 (and by 1% at 64) |
| seven products in one output (7, 5) | 1.12 | 0.89 | 0.70 | 0.81 | 0.58 | 0.46 | 48 |
| all ten products of four inputs in one output (10, 5) | 0.86 | 0.59 | 0.52 | 0.53 | 0.43 | 0.32 | 32 |

With no more terms than transforms a transform first wins at 96 limbs (at 64 its size is a power
of two and three sets come within 2%); with more it wins from 32 to 48, and such a batch is
priced at every size. The floor's sweep (`floor_sweep_whole`) takes the fits' five form sets
that aren't one product and two with as many terms as transforms, by the longest input, with
inputs of half to all of that (a shorter second input only moves the crossing up), and half as
many batches again with windows, by the longest input of the cut batch, which is what the floor
reads then. It times the dispatcher with its floor past every size against the dispatcher with
none. The floor is the
largest size up to which the first never loses by more than the tie band: **91 limbs** on the
M1 (2026-11-18, the same in four thorough runs with windowed batches in the sweep; 90 in the
four of 2026-11-17, in full only). The first loss is at 92, six products in two outputs, 8%.
The cut that loses least over the 132 batches is 110, which takes that loss to save the
decision on the batches around it; the user's words were "always faster".

**The second floor** (`batch.sparse_to`, swept; version 9, 2026-11-18, proposed by the review
of that day). A component with at most half as many terms as transforms goes term by term
unpriced up to `batch.sparse_to` limbs of its longest input, whatever the first floor is. Such
a batch saves a third of its products' transforms at most (two products with an operand in
common make five transforms for six), so a transform wins later on it, and until its own floor
it paid for the decision from 92 limbs. It is the kind the library's one caller has: a merge of
binary splitting was two or three plain products that share operands when the floor was
swept, and since 2026-11-19 is two to four products on five to nine transforms, P's two fused
in one output (`series.md`). None of the first floor's form sets is that sparse, so its sweep
never saw one.

The sweep is the first floor's on three such sets (a b and a c; a d, b c and b d, a BBP
merge's products apart; a b + c d in one output), to 1,200 limbs, each floor swept with the other at 0. It
reads **129 limbs** on the M1 (2026-11-18; 129 in both thorough runs, 129 and 121 on the two
measurements of one), over 203 batches:

- *Under it* the floor spares the decision: over the twelve batches in full from 92 to 129
  limbs the dispatcher with no floor takes 3.3% longer. End to end, against the same build
  with this floor at 91: a b and a c at 110 limbs 0.976 [0.971, 0.980].
- *What cuts it at 129 is a window.* In full, term by term first loses at 224 limbs (a b + c d,
  12%). The loss at 130 is a b + c d under a window of 92% of its limbs, 17%: nothing is cut
  for such a window, and each product is read from limb 18 as a high product, which
  `hi_mul_dyn` makes by `hi_mul_buf` for any window up to `mul_floors.dyn_partial_mul` limbs:
  a schoolbook window of nearly the whole 130 × 117 product, where the product in full is
  Karatsuba's. That choice is `mul`'s (`hi_alg` reads the window's limbs alone) and is left
  there.
- *Past it* the pick is scored by the same sweep, on its 152 batches from 130 limbs: the
  priced side loses 0.9% of the better side's time on average. It takes a transform where
  term by term is over 3% faster at 4 of them, the same four in both runs and all the chain of
  three with unequal operands: 408 × 338 limbs (15% and 10% in the two runs), 416 × 290 (13%
  and 16%), 451 × 284 (19% and 12%), and 582 × 358 under a window of 38% (22% and 23%). Neither
  equation is fitted on a batch that sparse: the fits' six form sets all have more than half
  as many terms as transforms. Left for the user: `tuning_implementation.md`, "What is left",
  16.

*Since the retune of 2026-11-20 it reads **181 limbs*** (181 on each measurement of the two
thorough runs kept, over 502 batches; the preset's value, the schema's default staying 129). Two things changed under it. The fits behind the priced
side take the callers' batches (below), five of whose six sets are this sparse; and the sweep
takes those five sets beside the three, as many batches a set as before (a floor is the first
loss among the batches sampled: on the same number shared among eight sets it read 181 too).
Term by term now first loses at 182 limbs (a BBP merge with P fused, 182 × 165, 5%), then at
190 (a b + c d, 6%) and 206 (ln's chain pair, 2%). The batch that cut it at 129 no longer does:
a b + c d under a window of 92% reads 1.6% faster term by term at 193 × 145 limbs. That is
the priced side no longer taking a transform there; whether one would still win forced was
not timed. Past the floor the priced side loses 0.5% on average and 20% at worst, the chain
of three with unequal operands as before.

**The pick** (`batch_pick_at`, a pure predicate at explicit knobs and output lengths), past the
floors, is a network's (`batch_pick.net`, section `batch_pick`; `nn_dispatch.md`, "The batch"):
among term by term, the shared transform (the FFT batch while its shape is sound, else the NTT
batch while its is: soundness, not a choice) and, for a component in full with an output of two
terms or more, its products apart ("Products apart"). `batch_ways` works out what each way needs
once (the counts the floors read, term by term's counts, the shared and apart shapes); the
network's 21 inputs are drawn from it (`BATCH_NET_INPUTS`: sizes, counts, passes, the shared and
apart shapes' digits, windows, the largest shift, and the thread count, read only where a way can
pass a pool gate, so a small batch never starts the pool; each input's and each term's lengths
were pruned on the user's word, 2026-12-01), and the pick is the greatest logit among the ways that can run, whatever the weights. The
shape computed for the pick is the one the engine runs under. With a window, the floors, the
shapes and the inputs are the cut inputs' batch's. The default network is the M1's thorough tune of
2026-12-01, ln's chain with a short multiplier (`CHAIN_SHORT`) among its candidates (accepted at
0.43% on unseen shapes, the equations 0.24%; held out the equations lose 1.06% of the time, from
the NTT batch's one-thread price past 18,000 limbs; `nn_dispatch.md`, "The re-A/B"). A network
picks well only for form sets it was timed on (the batch section's family and callers, which
the section's own fits share since 2026-12-01, `CHAIN_SHORT` among them); for other forms the
user accepted that risk.

**Products apart** (`BatchPick::Apart`, `fft_batch_apart`; 2026-11-19, the user's say: "add an
unfused route to the dispatcher but dont attempt to tune it"). A fused output puts every
transform of its component at the length of its longest shifted sum. That is the right trade
on one thread while the sum is not much longer than its products, and the wrong one on a pool,
where a stage lasts as long as its longest transform and the inverse a fused sum saves would
have run beside another; and a sum of T terms passes the FFT's bound at about a T-th of a
product's length (`series.md`, "A dynamic merge is one batch", has a merge's P timed each way).
So a component can also run with **each of its distinct products on an inverse transform of
its own**, from the inputs' spectra, which every product still shares:

- *The engine* is the FFT batch's first stage (`fft_batch_forward`, the inputs side by side past
  the gate), then a task a product (its two spectra multiplied, one inverse, the fold check,
  the product written whole into pooled scratch), then term by term's own sums
  (`batch_terms`), handed a closure that copies a product where term by term would have
  multiplied it. A product two outputs read is made once.
- *The shape* (`fft_shape_apart`) has nothing to split: a product's shift is spent where its
  output sums it, so there are no pre-shifts, no scale and no solver. The transform holds the
  longest product; the bound is a single product's, each one alone in its coefficients.
- *The checks and the redo* are the fused way's (`fft_batch_checked`): an output with a
  product the fold check refuses is left untouched and redone on the NTT batch or term by
  term, and the residue check reads the summed outputs. Its route reads `BatchRoute::Apart`.
- *No price* since the batch's equations went (2026-12-01): a network picks among the three
  ("The pick"). The equations had priced it under the fused way and term by term only where a
  far-shifted term makes the fused transform the longer one.
- *Not offered:* under a window (the cut batch has the fused way and term by term), on the
  NTT (past the FFT's reach a component has the fused NTT batch or term by term, as before),
  and in the static dispatcher.

On the root merges of `series.md` (ms; the M1 in use, 2026-11-19; the last column is the
products as plain forms through the dispatcher, less a merge's sum, which is what a merge ran
before it was fused):

| Root merge | Threads | Fused or term by term only | With the third way (the pick) | Plain forms |
|---|---|---|---|---|
| BBP shift 64, P of 30,000 limbs | 1 | 2.67 | 1.88 (term by term) | 1.99 |
| | 8 | 1.23 | 0.74 (apart) | 0.68 |
| Hyper, a 4-limb x at shift 512, P of 30,000 | 1 | 3.97 | 2.19 (term by term) | 2.75 |
| | 8 | 1.62 | 1.22 (apart) | 1.40 |
| BBP shift 6, P of 112,000 | 1 | 51.4 (the NTT batch) | 14.8 (apart) | 14.7 |
| | 8 | 13.0 | 10.0 (apart) | 9.0 |
| BBP shift 6, P of 30,000 | 1 | 2.73 | 2.78 (fused) | 3.20 |
| | 8 | 1.31 | 1.19 (fused) | 1.09 |
| BBP of a 40-bit q, shift 4, P of 30,000 | 1 | 2.73 | 2.78 (fused) | 3.21 |
| | 8 | not timed | 1.22 (fused) | 1.18 |

**The pick prices an engine as the pool will run it** (the same day, with the third way; it
had been left open at the merge onto master). Past a gate an engine runs its stages side by
side only on a pool with a thread to hand a task to, so `batch_decide` reads the pooled
equation there and the one-thread one on a pool of one thread: it asks
`rayon::current_num_threads()` only when a shape is past a gate, as the engines do (the FFT's
rule is one function for both, `fft_batch_runs_par`), so a batch under the gates never starts
the pool. Until then a one-thread pick
read the pooled prices. That cost the fused batch little, as its long transforms were seldom
priced under term by term; the third way's short ones nearly always were, and on one thread
it was taken on the Hyper merge above at 3.42 ms, where term by term is 2.19. The one-thread
column above is with the pick as it is now. (`batch_pick_at` at explicit knobs therefore
answers for the pool it is called on: a test that wants the pooled prices runs on more than
one thread, which every suite does.)

**Left, with the third way untuned (the user's say):** its price borrows two equations fitted
on other shapes. (Those two take the callers' sparse and far-shifted forms since the retune
of 2026-11-20: `tuning_implementation.md`, "The retune".) On eight threads the two fused picks at the
foot are 3 and 9% over the plain forms, and the 112,000-limb merge 11% (its sums and copies
run in turn after transforms that ran side by side). In a pool its callers already fill, as
under exp's and ln's chunks, a batch priced side by side may run in turn: not measured.

**A failed FFT check** in the dispatcher redoes that output on the NTT batch where that is sound
(`BatchRoute::NttRedo`), else term by term, as a product's failed FFT goes to the NTT. The FFT
engine called alone still redoes term by term.

**Static.** No fitted equations (static dispatch gets approximate values only). A component that
isn't a single takes the NTT batch when it is sound, its span fits N and the working sum fits,
and the span is at least `batch.static_ntt` limbs; otherwise `batch_terms_static`.

| Entry | Role |
|---|---|
| `batch_mul_dyn`, `batch_mul_static<N>` | the dispatchers |
| `batch_mul_dyn_at(.., forced, kn)` (crate) | explicit knobs, each output's `BatchRoute`, and for the tests the FFT forced under a split |
| `batch_mul_static_at<N>(.., static_ntt)` (crate) | an explicit cutoff, and each output's route |
| `fft_batch_apart_mul_at(.., fft_par)` (crate) | the FFT with each product on its own inverse, alone, with its checks and redo: for the tests |
| `batch_pick_at(inputs, forms, out_lens, kn)`, `batch_static_ntt_at`, `batch_terms_at(longest, terms, transforms, (terms_to, sparse_to))` | the predicates |
| `batch_facts_at(inputs, forms, out_lens, kn)` (crate; tests and tune builds) | each component past the floors as the dispatcher sees it (`batch_ways`, which the dispatcher reads too): the network's inputs on one thread, whether the pool can matter, and the ways that can run: what the network's tuner trains on (`nn_dispatch.md`, "The batch") |
| `batch_floored(longest, terms, transforms)` | `batch_terms_at` at the build's two floors, for a caller with products of its own under the floor: the entry's fixed work (below) is then never paid. A merge of binary splitting asks it before it builds its forms |

**The dispatcher's own cost** (M1, 2026-11-17; five form sets of four inputs; the dispatcher's
time less its path's, called directly). Under the floor it trims the inputs, reads the forms
into `BatchLive`, finds the components and asks the floor: 0.12-0.15 µs a call, which is 31-47%
of a batch of 8 limbs, 17-27% at 16, 7-13% at 32, 3-7% at 48, 2-4% at 64 and 1-3% at 90. Past
the floor it works out a shape and reads the equations: 0.29-0.54 µs, which is 4.0-5.8% at 96
limbs (two sets of five over `tables::SHARE`'s 5%), 2.7-3.5% at 128 and under 2% from 192. One
product alone costs 0.04-0.07 µs. Before the floor every batch paid for the shape and the
equations, 0.26-0.33 µs under 64 limbs: over 5% under about 64-96 limbs and 55-66% at 8. What
is left over 5%, under about 48 limbs, is the entry's fixed work and no decision; a table would
not have removed it either. End to end (`tuning_bias --compare`), the floor took `triple 24`
to 0.87 of its time and `complex 60` to 0.93; a product made in its output (2026-11-18) took
them to 0.93 and 0.98 of what they were then, and `triple 100` to 0.96. The static
dispatcher's is 0.24 µs, and 1.8-2.2 with the solver, which works in 64-bit digits there. Until
the forms were read once into `BatchLive` (2026-11-16) these were 1.0-1.2 µs, 6.8 with the solver
and 21 on the static side: the shape walked the forms' grids for every count, and the solver took
a 128-bit remainder a term a candidate.

### Windows

(The user's design of 2026-11-18: "I want the batch multiplier to function ineherently as a high
product".) An output shorter than `batch_out_lens` is a window: its top `out.len()` limbs, within
one unit. `batch_mul_dyn` then computes less of every product, and decides per component, as it
does for outputs in full, between shared transforms and term by term.

**The anchor is the lengths'.** `batch_out_lens` counts every input as full to its top limb, on
its length as given, so a window of o limbs is the same limbs of the output whatever the inputs
hold: 5 × 7 in two limbs is [35, 0], and its window of one limb is the top limb, zero. (The
value's own length, `batch_tight_lens`, moves by a limb with the top limbs' bits.) A sum's top
limb can hold only its guard bits: a b + c d of l-limb inputs has 2l + 1 limbs in full.

**What is cut** (`BatchWindows`, built once a call that has a window). With c the limbs an
output's buffer leaves out, the output is computed from its **floor**, c less
`HI_MUL_GUARD_LIMBS` = 2 (0 for an output in full), up:

- a term that lies under its output's floor, but for the bits of its shift, is dropped;
- an input keeps its top limbs down to what the term that reads it lowest needs: for x_a·x_b in
  an output of floor f, x_a loses its low f − l_b − (the shift's whole limbs) limbs. It is cut
  **once**, so every term reads at least the limbs it needs alone, and an input an output in full
  reads stays whole.

A cut or a dropped term loses under 2^64·B^f of a term, so an output with T terms is off by
under 2T·2^64·B^(c − 2), which is 2T/2^64 of a unit of its window, and the window, the floor of
that magnitude, by one unit at most. What is left is an exact batch of its own, the cut inputs
under forms whose shifts are less the limbs cut (`BatchWindows::forms`; limb 0 of its output k
is the call's limb `base[k]`, at or under the window's lowest). Shifts move by whole limbs, so
the pre-shift solver's system is the call's own, mod 16 and mod 64.

**One batch, every way** (2026-11-18; until then term by term multiplied the call's own inputs,
which took a second description of the call beside the cut one). The cut batch is what a call
with windows runs, on shared transforms and term by term alike, and what its pick prices. A
window's output is made in pooled scratch as that batch has it and its top limbs are copied out;
an output in full beside a window is written straight to its buffer, and is exact.

**On shared transforms** the engines run that batch as they run any other: the guard limbs are
transformed, and nothing is put back after a transform. A window's output is then exact for the
cut inputs, so the fold check, the residue check and the redo vouch for it as for an output in
full.

**Term by term** runs it from each output's floor, which is the cut batch's limb
`BatchWindows::floor[k]` (the call's floor less `base[k]`): it makes each distinct product of the
cut inputs once, from the lowest limb an output reads of it (the output's floor less the term's
whole limbs of shift), by `hi_mul_dyn` or `hi_sqr_dyn`, which choose the whole product, the
schoolbook window or the guarded product themselves (`hi_alg`); a use that starts higher skips
the limbs under its own floor, and nothing is written under an output's floor. A high product is
within a few units of its lowest limb, which is two limbs under the window, so with the cuts an
output is still off by under a limb of its guard, and its window by a unit at most. An input is
cut to the limbs its lowest reader needs with the guard, one more than that reader's high
product returns under its top limb, so a guarded product of two cut inputs is the two whole, a
guard limb a side where the call's own inputs gave it two: exact for the cut inputs, at half
the guard limbs' passes.

**The pick** is the tree of outputs in full, on the cut batch: the floors (`batch.terms_to`,
`batch.sparse_to`) and the soundness predicates read the cut inputs' lengths, and the network
reads the cut batch's shapes and term by term's counts from its floors
(`BatchKnobs::terms_counts_of`): a pass over the limbs each use reads, but for the use a product
is made in, and a guarded high product's guard limbs among the passes that have bits.

(Until 2026-12-01 term by term was priced there too: each product at its high product's price,
`hi_mul_buf`'s and `hi_sqr_buf`'s own equations for a schoolbook window, `mul_dyn`'s of the
operands' top limbs and a pass a guard limb for a guarded one.)

**The pick on windows, timed** (M1 in use, 2026-11-18, outside the tuner, on one thread: both
pool gates shut; taken while term by term still multiplied the call's own inputs, and again
since it runs the cut batch, on that day's second tune: the slower of the two at 5 of the 240,
each within 3.3%, 0.04% of the time lost on average): 240 batches of three form sets (a square and a product; a complex product; ten
products in two outputs), inputs of 100 to 5,000 limbs with the second pair as long or half as
long, every output a window of 15% to 95% of itself, term by term and the FFT batch each forced
through the dispatcher. The pick takes the slower of the two at 3 batches and loses 0.01% of
the time on average, 1.8% at worst. (With the pool as it ships, before the tune of that day:
the slower at 2, 0.04% and 6.4%.) A window of half an output or more of inputs of one length
cuts nothing, so its transforms are the full batch's, while term by term skips the low
triangle of each schoolbook product: windows of short inputs go term by term well past the
sizes where a batch in full takes a transform.

**One way a component: not built, a split by outputs.** A component goes whole to its
transforms or whole term by term, and each input is cut once, to what its widest reader
needs. So a narrow window beside an output in full still costs an inverse transform of the
full size, where its own high products would cost next to nothing. Timed the same day on one
thread (a complex product and the ten products in two outputs, four inputs of 150 to 1,500
limbs, one output in full and the other a window), against the better of the two ways the
call has now: the output in full on its own pick and the window term by term, each in a call
of its own, takes 0.79 to 0.93 of the time at a window of 5% from 250 limbs up, 0.88 to 1.05
at 15%, and 1.15 to 3.3 times at 30% and 50%. The gain is one inverse transform in the five
or six the batch makes, less the window's own products, and no caller has such a batch yet.
Left as it is (the user's say, 2026-11-18).

**Not windowed:** the engines called alone and the static dispatcher (until it takes the same
layer). (`batch_mul_terms_from_dyn` is term by term from given floors, for the tests and the
tuner: it places no window.)

### Shifts

(`BatchShape`; the user's designs of 2026-11-15 for the FFT and 2026-11-16 for the NTT.) A term's
shift is spent in four places, and only one of them costs the transform anything. With w the bits of
the engine's digit:

    sh = pre_a + pre_b + w·d + ρ + base − down

| Part | Range | Where | Cost |
|---|---|---|---|
| pre_a, pre_b | 0 to w − 1, one an input | the input's limbs are shifted up before its transform | a shifted copy, a limb longer where the shift carries |
| d | ≥ 0 | a twiddle, ω^(d·j) on point j of the spectrum | none; it widens the transform |
| ρ | 0 to w − 1; 0 when the shifts fit | a scale by 2^ρ in the spectrum (exact) | ρ bits of the bound: precision on the FFT, range on the NTT |
| base, down | either, never both | the output is shifted up or down as it is written | a linear pass |

- **`down`**: an input's pre-shift is set by all the terms it is in, so it can pass what one term
  needs. That output then leaves its transform with bits to spare below and is shifted right,
  exactly, as each of its terms carries the factor. Up to two pre-shifts and the residue the
  output takes, 3w − 3 bits: 45 on the FFT, 189 (two limbs and 61 bits) on the NTT.
- **Choosing the pre-shifts** (`batch_pre_shifts`; it depends on the forms and on which inputs are
  zero, never on their values). Forms whose terms already agree mod w take none, and no solver
  runs. Otherwise each term past its output's heaviest gives one row mod w in the pre-shifts,
  σ(t) − σ(t0) ≡ sh_t − sh_t0 with σ = pre_a + pre_b, or 2·pre_a for a square. `batch_solve`
  eliminates on the entry divisible by the fewest twos (w is not a prime), which finds a solution
  whenever there is one. Passing shifts along from term to term does not: on `ab + cd` beside
  `ac + bd` it fixes two freedoms where the system has one.
- **Which solution.** The rows have many, and where a row can't be met, more than one nearest
  miss. Three candidates are scored: no pre-shifts at all, and a solution for each way of rounding
  an unmet row, each searched over what the rows can't tell apart (one constant on every input that
  terms tie together; w/2 more on an input whose entries are all even). The best leaves the least
  to scale, then moves the fewest outputs down, then shifts the fewest inputs by the fewest bits.
- **Each output's residue.** Under the pre-shifts, an output takes for all its terms the residue
  mod w that leaves the least to scale (`batch_out_shift`), which may be the one that moves it
  down: on the FFT two terms fifteen bits apart cost one bit on the other term, not fifteen.

| Form (one output) | Left to scale |
|---|---|
| shifts e_a + e_b − E_k: an exponent an input and one an output, as fixed-point alignment gives | nothing |
| a² + 2ab + 4b²; ab + 2⁵·a² | nothing (a square's pre-shift counts twice, and still fits) |
| a² + 2^r·b², r odd | one bit, on the lighter term |
| shifts at odds across outputs | the least the system allows |

**The limb a pre-shift carries into** is part of its input: the shifted copy is a limb longer, and
the transform is sized for it (the user's say, 2026-11-18). Nothing is put back after the
transform. It costs a size at the common lengths: with l a power of two and full top limbs, a
square of a pre-shifted input needs one digit more than a transform holds and takes the next, a
ninth to a fifth more points on the FFT (a square of 49,152 limbs pre-shifted goes from 3·2^17
digits to 7·2^16). The shape prices it, as the size is the shape's. Until then such a limb was
left out of the transform where it changed the size, and put back as the output was written, in
three `add_mul` passes a term (`d37862e` has that code).

**Writing an output** (`batch_finish`, both engines). What the transform fused goes into a working
sum as two's complement, since it can be `down` bits longer than the output and carries a sign. It
is the output's limbs above its base, two more, and one for each whole limb of `down`
(`batch_acc_len`): two spare limbs hold a sign and 127 bits, which covers the FFT's 45 and not the
NTT's 189. The sign comes off and it is shifted into place. A term's coefficients stop below its
value's top bit, which `batch_out_lens` leaves room for, so nothing is cut off.

**Term by term** (`batch_terms`): each distinct product once, added into or taken from every output
that has it (`add_buf`/`sub_buf` when limb-aligned, `add_mul`/`sub_mul` by 2^bit otherwise) under a
signed top word. Exact at any size and shift. `batch_terms_dyn` takes its products from `sqr_dyn`
and `mul_dyn`, `batch_terms_static` from `sqr_static` and `mul_static` in one buffer of N limbs.
For a window's output it reads each product only from the limb that output is computed from
("Windows"), and writes nothing under it.

*A product is made in an output where one can take it* (`batch_direct`; 2026-11-18, proposed by
the review of that day): the first output that has no term yet, has the product at a whole-limb
shift and reads it from the limb it is made from. The product's limbs are then that output's own,
with no fill and no pass to put them there, and the other outputs that have it add it from that
buffer. Until then every product was made in scratch and added into a cleared output, which cost
a batch of plain products a fill and an `add_buf` pass each over a call of `mul_dyn`. A first
product under a minus sign goes in as it is and its output holds its sum negated to the end
(`flip`): its later terms go in with their signs turned, and the sign comes out turned. An output
whose first term has bits is cleared and takes an `add_mul` pass, as before, and so does one
whose buffer is a limb short of the product (an engine called alone may be handed
`batch_tight_lens`). The counts take no pass for the use a product is made in
(`terms_counts_of` and `batch_terms` find it by the one rule).

`BatchSplit` forces how the shifts are split: `Solved` is the solver's and what the engines do;
`Pre(..)` takes the pre-shifts as given (any under a digit's bits are valid, being another split of
the same shifts); `Scaled` takes none and bases each output at its least-shifted term, so every
leftover bit is scale. That last one is the only way to walk a batch's coefficients past a bound at
a size schoolbook can still check.

The solver runs on every call whose shifts don't agree mod w: about 0.5 µs on the FFT's digits
and 1.6-1.9 on the NTT's, where it tries four times the constants (M1, two outputs of two terms
over four inputs). Forms are usually constants, so it could run once at compile time; it doesn't
yet. A start both roundings give is searched once. A start is costed in full; the candidates
searched from it are not. The search moves an output's terms together mod w (a constant on a
group's inputs takes twice itself off every term of the group's outputs; w/2 on an input whose
entries are even comes off all of an output's terms or none), so a candidate leaves what its start
leaves to scale, each output on the residue of the same term, and is scored by the outputs it moves
down and its own size alone: a pass over the terms, with no weights. Debug builds assert that
short score against the full one for every candidate. w is a power of two, so a remainder mod w
is a mask (`batch_out_cost`, `batch_out_residue`, `batch_out_shift_at`), and a residue two terms
share is costed once. Its rows and pivots are on the stack (a row a term at most), so the static
engine allocates nothing.

An engine's largest transform is one number handed to the shape builder (`batch_shape_for`'s
`max`: `FFT_BATCH_MAX_SIZE`, `NTT_BATCH_MAX_SIZE`, or a static engine's N). A batch past it is not
sound, the limbs its pre-shifts carry into counted. `NTT_BATCH_MAX_SIZE` is the NTT crate's
reach: the largest transform of its 60-bit primes, 135·2^41 points. The crate exports no such
constant, so BigBits mirrors it, and `test_ntt_batch_max_size_is_the_crates` holds it to the
crate's own answer: a plan at that length under the widest bound a batch asks, `TooLarge` a
limb past it.

### The FFT engine

Soundness and the sweep are in `fft_precision.md`.

**One transform size** n = 2m for the whole batch: `find_fft_size` of the most digits any output's
coefficients span, the longest of its terms' len16_a + len16_b − 1 + d.

**The layout in frequency space.** A packed transform is Z = E + iO, E and O the spectra of the
operand's even and odd digits. `fft_batch_unpack` turns it, in place, into the operand's own
spectrum A over its n digits (ω = e^(−2πi/n)):

| Slot | Holds | From Z |
|---|---|---|
| 0 | the reals A[0], A[m] | E[0] + O[0], E[0] − O[0] |
| k and m − k, 0 < k < m/2 | A[k], A[m + k] | E[k] ± ω^k·O[k] (`separate`, then one twiddle) |
| m/2 | A[m/2] | conj Z[m/2] |

A term is then one complex product a slot (`fft_batch_add_term`), summed into the output's buffer.
`fft_batch_repack` takes the sum back to the packed layout, times 2 (`repack_pair`, the second half
of `recombine`), for one inverse transform scaled by n as `fft_core`'s is. The twiddle of a digit
shift is read from the quarter table `fft_twidles(n)` by quadrant (`fft_batch_twiddle`; a quarter
turn is a swap and a sign, so nothing rounds twice). The kernels take one a pair, so they step the
quadrant and the place in the table (`fft_batch_turns`) where dividing them out each time would cost
a division a pair; the values are the same.

The three kernels' pair loops have NEON and AVX2 forms beside their scalar loops, as `recombine`'s
do ([The 16-bit FFT](#the-16-bit-fft), "SIMD forms").

**The bound** (`fft_batch_sound`, a soundness limit, never a knob): the transform is at most the
square's largest (`FFT_BATCH_MAX_SIZE` = 524288 digits), and for every output the sum over its terms
of (4·min(l_a, l_b) + 8)·2^ρ stays under `FFT_COEF_ROOM` = 2^18, on the limbs as transformed, so a
coefficient stays under 2^48 as at the four fixed limits. T equal terms with nothing to scale stop
near 65533/T limbs in one output; a² + 2b² near 21843. A batch outside it goes term by term whole.

**Checks**, as `fft_entry`'s and per output. Past `FFT_FOLD_TRIGGER` the fold check tests the
output's coefficients against Σ ±2^(16d + ρ)·y_a·y_b mod `FFT_FOLD_PLAIN`, on the operands as they
were transformed, shifted and with their carried limbs (nothing wraps in a batch; `fft_fold_value`
is the half it shares with `fft_fold_agrees`). It vouches for the transform, not for the move
down afterwards. Debug builds or `FFT_RESIDUE_CHECK` check the written output's residues against
the form's true shifts, which covers the move down. An output that fails either is redone
alone, term by term, after the transforms' borrow of `FFT_CACHE` ends. A wrong output redone is
still a right answer, so the tests assert routes, not only results.

**Writing an output.** With no move down (`fft_batch_write`, every batch whose shifts agree mod
16) the working sum is skipped: `fft_accumulate_signed` gives the limbs and a
signed carry straight into the output; the carry extends over any limbs the transform doesn't reach,
a negative total is negated into a magnitude, and the base's bit part shifts it into place.
Otherwise `fft_batch_write_shifted` fills the working sum for `batch_finish`.

**On the pool** (the user's say, 2026-11-16). rustfft runs a transform on one thread, and a
batch has several that don't wait on one another. Where the gate opens, the inputs' digits,
forward transforms and unpackings run side by side, and then the outputs' sums, inverses, checks
and writes do (`each_task`). A stage of n tasks asks the pool for n − 1 helpers, and the calling
thread and each helper take the next task until none is left, each on scratch of its own. The
calling thread works from the start, where it would otherwise wait for a thread to wake, and
keeps taking, so a helper that is slow to wake costs the stage a task done in turn; a helper
that wakes to nothing leaves. The stage still ends only when every helper it asked for has run,
if only to find the queue empty: that wait is the floor under a pooled call (the gate, below). A
stage with one input or one output asks for none. A task does what the loop does for its input
or output, so the outputs and their `FftRounding` are the same bits either way and in any order,
and the fold check, the residue check and the redo are unchanged. Each thread's share of a stage
is a branch of a parallel section (`utils::section`), and on a pool of one thread the stages run
in turn on the caller (`parallel.md`; since the merge onto that interface, 2026-11-19).

**The gate** (`batch.fft_par`, swept; `fft_batch_par_at`) is on the points handed to the pool:
the transforms beyond each stage's first, H = (U − 1) + (O − 1), times the m points of one. What
the pool saves grows with that, and what it costs doesn't: waking its threads puts a floor of
about 48 µs under a pooled call on the M1, which batches of 150 to 250 limbs finish in 23-29 on
one thread. The sweep (52 batches of the tuner's six form sets, 2,048 to 57,344 points handed
over, each timed both ways, twice) read 6,912 in six thorough runs, and in the two on the driver
above no batch sits on the wrong side of it: the nearest under it in each form set is 2% to 71%
slower on the pool, the nearest over it 2% to 14% faster. With equal inputs that opens the gate
from about 350 limbs (four inputs, three outputs) to about 1,700 (two and one). Points a
transform alone, the gate's first form, put the cut in the wrong place for most batches: two
inputs and one output break even near 4,000 points and four and three near 1,500, and on the
driver before this one a cut over m lost 0.55% on the mean and 31% at worst over 192 shapes,
where one over H·m lost 0.1% and 7%.

On the M1 the engine as it ships, against itself on one thread (six form sets, inputs of n and
3n/4 limbs, the least of several samples): 1.0-1.6 times its speed at 512 limbs, 1.2-1.7 at
1,024, 1.4-2.1 at 2,048, 1.6-2.6 at 4,096, 1.8-3.0 at 8,192 and 1.9-2.9 at 16,384.

| Entry | Role |
|---|---|
| `fft_batch_mul` | the checked engine |
| `fft_batch_mul_at(.., split, gate, fold, fft_par)` (crate) | a forced split, either guard off, an explicit `batch.fft_par` (0: every stage side by side; `usize::MAX`: none), and each output's `BatchRoute` (`Fft`, `Terms`, `FoldRedo`, `ResidueRedo`), for the tests |
| `fft_batch_mul_raw`, `fft_batch_mul_raw_at(.., split)` (doc-hidden), `fft_batch_mul_raw_par_at(.., split, fft_par)` (crate) | the FFT's own outputs and each one's `FftRounding`, no check or redo |
| `fft_batch_shape`, `fft_batch_shape_at(.., split)`, `fft_batch_sound` (doc-hidden) | the transform's digits, the split of the shifts, and the bound |
| `batch_mul_terms_dyn` (doc-hidden) | term by term at any shape |
| `batch_mul_terms_from_dyn(.., floor)` (doc-hidden) | term by term with each output computed from its limb `floor[k]` up, in a buffer of `batch_out_lens` limbs whose limbs under the floor are left alone, its products read as high products: what a call with windows runs on its cut inputs when it goes term by term, without the dispatcher around it (the tests, and the tuner's fit of that price) |

### The NTT engines

The same batch on the NTT crate's spectra (`bigbits_ntt::SpectrumPlan`): one plan of the span,
every operand forward once (`forward`), then for each output its terms fused in a spectrum of
its own (`zeroed`, `mul_add_shifted`) and one way back (`invert`), as `ntt_batch_output` does.
The primes, their sizes and the CRT are the crate's: a plan takes the fewest of its 30-bit
primes that hold the batch's bound, or its three 60-bit primes past the 30-bit ones' reach
(`ntt_spectrum_plan`, by the tuning's `wide`, as a product chooses its tier).

**On the pool** (the dynamic engine; the user's say, 2026-11-16). Where one forward transform's
work reaches the tuning's pool floor (`ntt_spectra_pooled`: the plan's points against
`pool_from`, or `pool_from64` on the 60-bit primes), the whole batch is entered on the pool
once (`utils::on_pool`: the crate would hand each call over on its own from outside it), its
operands' transforms run side by side, and then its outputs' fused sums, ways back, working sums
and writes. Each stage is `each_task`'s, as the FFT batch's are: the thread that starts it and a
helper for each task past the first take tasks until none is left, and inside a task the crate
splits a transform by its own tuning. The arithmetic is exact, so the outputs are the same. The
static engine runs its stages in turn where it is called, under one thread's tuning
(`utils::ntt_tuning_static`), whatever its size. Under the floor nothing dynamic touches the
pool either, and a batch `utils::ntt_tuning` knows to be under every width's floor is not asked
the pool's width.

**Shifts.** A digit is a whole limb, so w = 64:

| Part | On the NTT |
|---|---|
| pre (0–63 bits an input) | a shifted copy; the limb it carries into is nearly a whole one, and in the transform |
| d limbs and ρ (0–63 bits) | the term's shift, 64 d + ρ bits, with its sign (`Spectrum::mul_add_shifted`): d limbs move the product up a coefficient each, and 2^ρ multiplies it, exactly |
| base, down | the output shifted as it is written |

**The bound** (`ntt_batch_sound`, a soundness limit, never a knob): for every output the sum over
its terms of min(l_a, l_b)·2^ρ stays under `NTT_COEF_ROOM` = 2^48, on the limbs as transformed. A
limb product is under 2^128, so a coefficient stays under 2^176 either side of zero, and the
crate's primes hold 2^177 either side on either tier (`Bound::Signed(177)`; 178 is `TooLarge`,
which a test asks). With nothing to scale that is 2^48 limb products, which no memory holds;
what the bound really limits is ρ, to 48 − log2(limbs) bits. A batch outside it goes term by term
whole. It was 2^58 on the first NTT, whose three 63-bit primes held 2^186: batches with ρ in the
ten bits between go term by term now. A plan is asked for the bound of the call's heaviest
output, not the widest (`ntt_batch_bound`), so a batch with little to scale runs on five primes
where the widest takes six.

**Signed sums.** A coefficient can be negative, which a product's never is. A plan made for a
signed bound returns each coefficient as 192 bits in two's complement, so the working sum is the
limbs' sum as a product's is, each coefficient a limb past the one before, and then one borrow
at the fourth limb of every negative coefficient, where its sign would run on
(`ntt_batch_accumulate`). What is left is the two's-complement sum `batch_finish` takes. (The
first NTT's CRT returned a residue in [0, P1·P2·P3), so each coefficient had 2^186 added before
it and taken off after.)

**`ntt_batch_mul_dyn`.** The plan is on the process's twiddle tables, which the crate caches by
prime and size. Its buffers are pooled scratch: a spectrum an input, and for each output a
spectrum, its coefficients and its working sum. Debug builds assert each output against the
residue verifier, as `mul_dyn` does an NTT product.

**`ntt_batch_mul_static<N>`.** Every buffer is a `StaticScratch` guard (`scratch.md`), the plan's
twiddle tables among them (`SpectrumPlan::cpu32_in`: built in the guard for the one call, so the
engine takes nothing from the heap while it stays off the pool). Nothing is cleared, so a call
pays for the limbs it writes. Its capacity is its outputs': `CapacityError { min_n }` when one's
`batch_out_lens` passes N. A batch whose coefficients span more than N limbs while its outputs
fit goes term by term: an output moved down by its inputs' pre-shifts can span a limb or two
more than it holds, the limbs they carry into among them. N under 4 goes term by term too (the
working sum, up to N + 4 limbs, sits on two buffers), and so does a span the 30-bit primes have
no plan for under the widest bound (`ntt_batch_static_runs`; none that a stack holds).

The guards are sized by the crate's lines and no number of BigBits' own: a plan of n
coefficients has its tables within `TABLE_SLOPE32 / 2` words a coefficient and `TABLE_EXTRA32`
more, and a spectrum within `SPECTRUM_SLOPE32 / 2` and `SPECTRUM_EXTRA32`, whatever the bound,
which the crate proves at build for every length. A span is within N, so a guard of that many
rows of N holds either (`NttBatchTables`, `NttBatchSpectrum`): 8 N + 248 and 4 N + 124 limbs on
x86-64, 8 N + 120 and 4 N + 60 on AArch64. The spectra number the batch's inputs, and a guard's
row count has to be a literal or a bare const parameter, so they are an array of I guards.

Until 2026-11-19 the buffers stopped at N, and a prime with no size between the span and N ran
the batch **wrapped** at its largest size M inside N and unwrapped it (`ntt_batch_unwrap`,
`BatchRoute::NttWrapped`; in git at `3ddf9bb`). From then to 2026-12-03 each of the three
63-bit primes ran whole in guards of 15/13 of N, on residues an output.

Stack, in rows of N limbs, none of them cleared, the engine in a frame of its own
(`#[inline(never)]`, so the dispatcher's term-by-term calls don't hold it): I shifted inputs,
8 for the tables, 4 a spectrum for the I inputs and one output at a time, three for an output's
coefficients and two for the working sum: 5·I + 17, which is 1.2 MB at N = 4200 with four
inputs and three outputs. It was 3·I + 4·O + 5 on the first NTT (1.0 MB there): the crate's
primes are held all at once, where each of the three was held in turn. Measured at N = 8192
on x86-64 with two inputs and three outputs: 29.2 N limbs of stack from 27.1 N. The tests run
it on a thread with room.

| Entry | Role |
|---|---|
| `ntt_batch_mul_dyn` | the dynamic engine |
| `ntt_batch_mul_dyn_at(.., split, tuning)` (crate) | a forced split, an explicit tuning of the NTT (`pool_from` at `Some(0)`: every transform and output a task; `utils::NTT_ONE`: none; `wide` at `Some(0)`: the 60-bit primes), and each output's `BatchRoute` (`Ntt`, `Terms`) |
| `ntt_batch_mul_static<N>` | the static engine |
| `ntt_batch_mul_static_at<N>(.., split, tuning)` (crate) | the same for the static engine, off the pool whatever the tuning holds (`utils::ntt_off_pool`) |
| `ntt_batch_shape`, `ntt_batch_shape_at(.., split)`, `ntt_batch_sound` (doc-hidden) | the span in limbs, the split of the shifts, and the bound |

## The NTT

The transforms are the `bigbits-ntt` crate's (its own repository,
github.com/AidanRS5772/bigbits-ntt, pinned in `Cargo.toml` at `e9df366`, depended on with
`default-features = false`, its `std` turned on by BigBits' `std`, and its `wgpu` turned on by
BigBits' opt-in `gpu` feature). Since 2026-12-03 BigBits uses its plan API: a pool of primes under
2^30 in SIMD lanes, five or six to a product, and three primes under 2^60 past their reach (up to
`SpectrumPlan::MAX_LEN64`), with optional GPU plans under `--features gpu` (`ntt_integration.md`):

| BigBits entry | The crate's plan |
|---|---|
| `ntt_entry_dyn`, `ntt_sqr_entry_dyn` | `Product::new(la, lb, tuning)` (CPU or GPU via `Tuning::device_from` with silent CPU fallback), then `mul` or `sqr`; scratch from `DynScratch` |
| `ntt_entry_static<N>`, `ntt_sqr_entry_static<N>` | `Product::new_in(la, lb, tables, tuning)` in `NttScratch<N>` (13 N + 160 on x86-64, 13 N + 128 on AArch64) |
| `ntt_mid_mul_dyn`, `ntt_mid_mul_static<N>` | `SpectrumPlan` of 2n + 1 coefficients under `Bound::Terms(n)` (dynamic tries `gpu32`/`gpu64` past `ntt.device_spec_from` under `--features gpu` with silent CPU fallback) |
| `ntt_sqr_mod_bnm1_dyn` | `Convolution` on `Shape::Cyclic { n: m }` (`gpu32`/`gpu64` past `ntt.device_spec_from` under `--features gpu` with silent CPU fallback) |
| `ntt_batch_mul_dyn`, `ntt_batch_mul_static<N>` | `SpectrumPlan` of the span under `Bound::Signed` (dynamic tries `gpu32`/`gpu64` past `ntt.device_spec_from` under `--features gpu`) |

What `mul.rs` keeps is the glue: it lends a plan its buffers, passes it the NTT's tuning, and
fits the limbs to the entries' contracts. A `Product`'s output contract is the entries' own
since `ce3e1e2`: the top limb is returned from an output of la + lb − 1 limbs, and written,
with zeros after it, into a longer one, so `ntt_product` hands its output straight on (it made
an exactly sized one in la + lb limbs of scratch and copied it before). The middle product keeps its band sum and `middle_correction`
(`ntt_mid_accumulate`), the batch its working sum (`ntt_batch_accumulate`). In debug builds
`mul_dyn`, `sqr_dyn` and `ntt_batch_mul_dyn` assert every NTT result against the residue
verifier, whose primes are its own and none of the crate's.

**The tuning** (`utils::ntt_tuning`, `utils::NttKnobs`). Every plan takes a
`bigbits_ntt::Tuning`: where its work goes to rayon's pool (`pool_from`, in the points its
transforms go over), how the pool cuts it, the tier boundary and the rest. The crate has
measured rows by pool width (`Tuning::preset(threads)`: the M1's on AArch64, an i7-8750H's on
x86-64), and an untuned BigBits passes the row for the pool's width as it is (the user's
choice, 2026-12-03). Section `ntt` of the tuning schema sets the fields a tune here can time
over that row (`tuning_system.md`, "The NTT's tuning"). A call that no width's floor could take
to the pool gets one thread's tuning without rayon being asked its width (`NttKnobs::calm`: on
x86-64 a plan to 3,424 coefficients), so a small NTT call never starts the pool. **A static
call takes `utils::ntt_tuning_static`**: one thread's row under the section's one-pass load
(`load_top_from`), with no pool floor, so it never asks rayon its width, in a build that has
rayon as in one that does not. A static `*_at` entry handed a tuning runs under
`ntt_off_pool` of it (no pool floor, no device). The four knobs
the first NTT's pool gates were (`mul.ntt_par_conv`, `mul.ntt_par`, `mul.ntt_par_radix3`,
`mul.ntt_par_radix5`) went with it: the crate places its own work.

**On the pool.** A plan's call over its floor runs on the pool: where it is from one of the
pool's threads, handed there and waited for from outside. A product is one call. A middle
product is four and a batch more, so those are entered once (`utils::on_pool`) where a
transform's work reaches the floor, and the calls inside run where they are. `on_pool` is not a
parallel section and sets no mark (`parallel.md`). All of it is dynamic: a static product,
middle product or batch runs where it is called, and `tests/static_no_pool.rs` holds that the
pool is not even started.

**Static entries.** The guards are sized from the crate's lines, constants that bound a plan's
buffers by a slope a coefficient and an extra (`Product::TABLE_SLOPE`, `SCRATCH_SLOPE`,
`SpectrumPlan::TABLE_SLOPE32`, `SPECTRUM_SLOPE32` and their `EXTRA`s), each the target's own and
proved at every length when the crate is built. So a product or square that fits N limbs
always has its tables and scratch inside `NttScratch<N>` (16 N + 512 limbs on x86-64,
16 N + 256 on AArch64; a row and a limb less since the plan writes an exactly sized output
itself) and none is turned away: `static_ntt_fits` and its schoolbook fallback
are gone. A product's plan really takes about 5 N words of tables and 5 N of scratch; the lines
are what the crate guarantees, and the guard is their size. The static middle product's guard
(`NttMidScratch<N>`, 18 N + 648 on x86-64, 18 N + 392 on AArch64) holds a plan of N + 8 coefficients by the lines and
asks the plan itself past that (`static_mid_ntt_lens`), schoolbook where it doesn't fit. Static
plans take the 30-bit primes only (`cpu32_in`), which reach far past any stack. Each entry's
guard is in a frame of its own (`#[inline(never)]`), so a dispatcher that takes another
algorithm does not hold it. These frames are larger than the first NTT's (8 N + 16 limbs of
guard for a product): the crate holds five or six primes' tables and residues at once, where
each of the three was held in turn. Measured at N = 8192 on x86-64, operands of N / 2 limbs,
the stack an entry takes: a product or square 16.6 N limbs (12.2 N on the first NTT), a middle
product 19.0 N (8.2 N), `mul_static` 18.6 N (14.2 N) (`scratch.md`, "Stack depth").

**The boundary.** The crate names nothing of BigBits', and BigBits imports eight names of it
(`Bound`, `NttError`, `Product`, `Sign`, `Spectrum`, `SpectrumPlan`, `Tuning`, and `Cut` in
`utils`). Three things it does not export are mirrored here under tests that ask the crate:
the 60-bit primes' reach (`NTT_BATCH_MAX_SIZE`), the widest signed bound (`NTT_COEF_ROOM`'s
2^176 against the crate's 2^177), and the least pool floor of its preset rows (a `const` scan
of `Tuning::preset(2..=1024)` in `utils`). Scratch is the caller's slices; the crate allocates
only the process's twiddle cache, which is shared by every thread and never freed (the first
NTT's was a thread's), and a plan on lent tables neither reads nor grows it. Without its `std`
the crate has no cache and no pool: plans on lent tables alone (`Product::new_in`,
`SpectrumPlan::cpu32_in`), which are the static entries'.

Its tests (`cargo test` in its repository) are its own: the fields, the transforms at every
radix, the CRT, the plans against schoolbook, and the lines. BigBits' are the entries' on
structured operands under both tiers and on the pool (`tests.md`).

**Changing it.** The dependency is `git` with a `rev`, and `Cargo.lock` holds the same hash, so
a commit here names the crate it was built with, and cargo builds its own fetched copy, not the
checkout at `../bigbits-ntt`. A change to the crate reaches this tree in three steps: commit
and push it there, move the `rev` here, build. To build this tree against the checkout
before that (both being changed at once), override the source for the one command,

    cargo check --config 'patch."https://github.com/AidanRS5772/bigbits-ntt".bigbits-ntt.path="../bigbits-ntt"'

or put the same `[patch]` table in `Cargo.toml` for a session. Either drops the crate's
`source` line from `Cargo.lock`; the next build without the override puts it back. Commit
neither the table nor that lock.

**The first NTT** (to 2026-12-03, `fe508c3` of the crate; `mul.rs` held all of it before
2026-11-20). Three 63-bit primes with radix-2, -3 and -5 butterflies, so 5-smooth sizes, a size
a prime; `mul.rs` ran the three convolutions side by side (`join3`), read the transforms' pool
gates from four knobs into a `Gates` value, and ended every entry in the crate's CRT
(`ScaledCrt`, Garner's digits with the sizes' inverses folded into six constants, 2026-11-16)
and its own carried sum (`ntt_accumulate`). The static entries held three residue buffers and a
convolution's tables in 4 N + 8 limbs each (a size was at most 15/13 of its target), and until
2026-11-17 emulated a transform past N in chunks. All of it is in git at `8a5180b`.

## The residue verifier (`src/tests/verify.rs`)

Linear-time checks of products mod three 63-bit primes of the verifier's own (together about
2^188; the three the first NTT ran on, kept as literals since 2026-12-03, when the NTT crate
moved to primes of its own and exported none, with `test_verify_constants` deriving their
Montgomery constants). The NTT shares none of them, so a product it gets wrong mod one of its
primes is not hidden here. `Residues::of(x)` folds x
from its low limb with one Montgomery reduction per limb per prime; from 128 limbs it splits x into
four segments per prime (12 independent chains) recombined by Horner. `of_with_top`, `of_limb`,
`add`, `sub`, `mul` and `shl_limbs` compose identities such as n = q·d + r; `verify_mul` and
`verify_sqr` check c = a·b. Any error 2^s·E with 0 < |E| < P fails for certain; errors don't cancel
periodically as they do mod B − 1. 2.55 ns per limb. It can't check a middle product's band or a
residue mod B^m − 1; tests compare those with the NTT.

## Other

- `powi_dyn_entry`/`powi_static_entry`: `powi_sz` returns (1, 1) for exponent 0; `reverse_pow` holds
  the exponent's rest-bits reversed under a sentinel bit, and the entries' parity check that picks
  the starting buffer depends on it. Change both together.
- Assembly: `mul_asm_x86`/`mul_asm_aarch` are the 64 × 64 → 128 primitives. On x86-64 the row
  kernels have ADX copies behind `rows_dispatch!` (`utils/mod.rs`) and the `base.prim_adx` and
  `base.limb_adx` crossovers. Whether the CPU has them is `utils::adx_available`: true at compile
  time in a build with `bmi2` and `adx` (`-C target-cpu=native`, or the two features), else
  CPUID leaf 7, asked once and kept in an atomic, since `std`'s detection macro is not in
  `core` and the kernels are static code. Two of the schoolbook kernels park values in `xmm`
  registers, so x86-64 needs SSE2 (a `compile_error!` where a target turns it off).

## Findings not acted on

- **`s == 1` and `s == 2` tiers (i7-8750H, 2026-10-27).** `mul_buf`'s ADX rows beat `mul_prim` from
  l = 15 and `mul_prim2` from l = 7, by up to 37% at 256 limbs. Moving those fixed tiers is a
  dispatch change, not made.
- **A chunking FFT (2026-11-12, emulated).** Cutting the long operand into chunks of 4 to 15 times
  the short side is 1.1–1.6× faster than `mul_dyn` from a short side of 192 limbs under a long side
  8 times it. Nothing at 96 limbs and under; a loss under 4 times. The user's call.
- **Batched products, not built (2026-11-15).** For the shifts one pre-shift an input can't fit (a
  bit of scale between squares of opposite parity, more where outputs are at odds): a second
  transform of that input, or a second inverse transform for that output, would take the scale out
  at a transform's cost. (One output's terms across inverse transforms, which keeps a many-term
  output on the shared FFT up to a single product's limit, is built: "Products apart". On the
  NTT it is not.) The inputs' forward
  transforms on the pool, and the pre-shift solver at compile time. Components of one call run
  one after another, not on the pool, and so do term by term's products (asked on 2026-11-18,
  the user left both as they are: "What runs side by side").
- **Transform sharing elsewhere (surveyed 2026-11-17, nothing built).** The batch engine takes
  products that one call holds together, in full or, since 2026-11-18, as windows. Its one caller
  is binary splitting's dynamic merges (`series.md`), in full, with P fused since 2026-11-19. What else in the
  crate multiplies one operand more than once, and what each would need:
  - *Fits as it is, once written:* a rational type's a/b ± c/d (ad ± cb and bd: the BBP merge's
    shape, with the sum inside the batch); a complex product; the matrix merges of a holonomic
    layer (`holonomic_series.md`: r³ products on 3r² transforms).
  - *High products of one step.* theta's plan reads a value in several ops (`trans.md`, "Plans"),
    and ln's chain multiplies one chunk by two residuals. The dispatcher's windows are the entry
    for these (an input cut once, each output's window taken); no caller uses them yet, and
    theta's dataflow would have to run a level at a time.
  - *A kept transform*, for an operand multiplied again once a result is known, which no single
    call can hold: Newton's reciprocal and quotient steps (d·x, then x·e), Burnikel-Ziegler's
    quotient pieces by the divisor's low half (exact and full: `div_3_2`), Horner's steps by x
    and rect's by x and its powers, ln's a² and then a·s (`ln_chunk_sum`), `powi`.
  - *Wrapped and middle products* (`mid_mul_dyn` in Newton division, `sqr_mod_bnm1_dyn` in the
    square root): a shared transform would have to be of their length and wrap as they do.
  - *Static nodes' merges*: the dynamic merges' pairs, each product cut at an exponent, on the
    stack (`product_at`, `hi_mul_norm`); `batch_mul_static` has full products only, until it
    takes the windows' layer.
- **Thread-aware FFT/NTT dispatch.** The FFT runs on one thread and the NTT's transforms on the pool.
  Past 2^19 digits the 8-thread NTT ties or wins at some sizes, so raising a limit needs this as
  well as a new answer to the 2^48 bound.
- **Middle and high products against a full product (2026-08-09).** A middle product costs
  0.57–0.65 of the full product of its own operands in the schoolbook and NTT ranges, but 1.2–2.3×
  an n × n product in the transform range. A high product saves only in the schoolbook range (0.66–0.69
  of a full product at 16–32 limbs); the guarded path costs one full product.
- **A batch against its products one at a time (2026-11-16, M1).** `batch_mul_dyn` against
  `batch_mul_terms_dyn` on the tuner's form sets, four equal inputs of 16 to 262,144 limbs, two
  runs within 5% of each other. Gain is term by term's time over the dispatcher's:

  | Form set | Transforms, singly → shared | The FFT batch wins from | Gain from there to 404 limbs | Singles and batch on the FFT | Singles and batch on the NTT |
  |---|---|---|---|---|---|
  | a², ab, b² | 7 → 5 | 228 | 1.1-1.3 | 1.28 | 1.20 |
  | (a + ib)(c + id) | 12 → 6 | 114 | 1.0-1.8 | 1.88 | 1.89 |
  | a² + b² + c² + d² | 8 → 5 | 228 | 1.3-1.5 | 1.56 | 1.89 |
  | six products, limb shifts | 15 → 7 | 161 | 1.1-1.7 | 1.88 | 1.95 |
  | four products, bit shifts | 11 → 7 | 287 | 1.2-1.4 | 1.47 | 1.42 |

  One product alone is on Karatsuba from 50 limbs to 247 and on the FFT from 404 (it alternates
  between), a square from 72 to 316, so the batch takes the transform down to a quarter to
  three quarters of the size a single product needs. Under about 90 limbs the shared transform
  never wins (2-5 times slower at schoolbook sizes). With both sides on the FFT a batch gets
  88-97% of what its transform count promises. Between the FFT batch's limit (16,428, 32,923 or
  65,754 limbs by form set) and 65,533, single products are still on the FFT and the batch has
  only the NTT: 0.85-1.8, and the dispatcher went term by term at 6 of 30 sizes timed where the
  NTT batch was 6-23% faster. The NTT batch then gained 8-20% from the shorter CRT ("The NTT")
  and 1.2-1.6 times more from its pool stages, and the section was fitted again (version 4):
  from 18,000 to 60,000 limbs the dispatcher had gone term by term at 6 of 36 points where the
  NTT batch was 13-68% faster, and goes so at one, a² + b² + c² + d² at 32,000, where the NTT
  batch is 9% faster (the median of 60 calls). Its equation (gone since 2026-12-01) priced the NTT batch 12-27% over
  what a rested machine takes, as its fit runs last in a tune that heats this machine
  (`tuning_implementation.md`, "What is left", 16). Where it picks the FFT batch in that range
  (21 points) the call took 0.37-0.56 of what it did on one thread on the stage driver before
  this one, which this one beats there by 1-6%. At an exact power of two the
  sets with shifts gain 1.0-1.3: a single product fills a power-of-two transform and the batch's
  shifts need the next size.
- The schema's defaults for mul's sweeps are the i7's 2026-10-27 values, measured at
  `find_fft_size`'s old sizes. Any target without a preset runs on them until it is tuned.

The reports these came from (`mul_cutoff_tuning.md`, `multiplication_band_benchmark_report.md`) are
in git history at `fee4f90`, with their harnesses at `faa9971`.
