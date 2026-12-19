# CLAUDE.md

BigBits is a big-integer library (floats and rationals planned) built on inline assembly (x86-64,
AArch64) and adaptive algorithm selection. This file is the map and the rules. The detail is in
`docs/`: read the doc for an area before changing it.

## Commands

```bash
cargo build
cargo test --lib                              # debug; never judge by --release (see Testing)
cargo test --lib --features tune              # adds the tuner's tests and the random-knob test
cargo test test_mul                           # one module; test_mul::<name> for one test
cargo test --manifest-path ../bigbits-fft/Cargo.toml   # the FFT crate's own tests, on its checkout
cargo test --manifest-path ../bigbits-ntt/Cargo.toml   # the NTT crate's own tests, on its checkout
cargo test --lib --features fft-verify-120 test_fft    # probabilistic FFT verification tier (40..200)
cargo test --lib --features gpu test_ntt_gpu           # opt-in GPU NTT paths (with silent CPU fallback)
cargo test --target x86_64-apple-darwin --lib # under the schema's defaults (Rosetta)
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin --lib   # the same, with AVX2 on
cargo test --test threads --test one_thread   # set_threads, a process for each mode
cargo test --test static_no_pool              # no static entry starts rayon's pool
cargo test --test cargo_bigbits               # Phase 3 `cargo-bigbits` driver end-to-end tests
cargo test --bin cargo-bigbits --no-default-features   # pure-std driver unit tests
scripts/no_std.sh [--release]                 # the build without std (warnings denied), its
                                              # dependencies, tests/no_std.rs on both builds
cargo no-std                                  # tests/no_std.rs against the build without std alone

cargo tune tune [SECTION...] [--level quick|normal|thorough] [--write-preset] [--tables] [--analyze]
cargo tune-gpu tune [SECTION...] [--level quick|normal|thorough]   # tuner built with `tune,gpu`
cargo tune check | dispatch | equations | division | series --net | list | status
cargo tune mul --net | mul-static --net | mid --net | mid-static --net | bnm1 --net | bz-top --net
cargo tune batch --net | batch-static --net | division --net | series --net | rect --net
#   all `--net` commands take [--level L] [--analyze] [--timings FILE] | [--collect FILE]
#   the tuner: release profile, `tune` feature. Full reference: docs/tuning_system.md

cargo bench-utils                             # Criterion (needs _bench_internals)
cargo bench --bench tuning_bias --no-run [--features tune]
#   <exe> --hash [--section S] | --compare A B [--procs 6]   end-to-end A/B and output hashes
#   --b-set-threads N runs B as a member of the pool; RAYON_NUM_THREADS=1 runs both on one thread

cargo build --profile prof                    # symbols for samply (release and bench are stripped)
cargo run --release --example gen_ln2 [-- <limbs>]   # regenerate consts/ln2.bin; gen_pi likewise
scripts/coverage.sh                           # needs cargo-llvm-cov
```

## Layout

```
src/utils/       raw limb-buffer arithmetic: mul, div, sqrt, series, trans, consts, verify, net
../bigbits-fft/  the FFT crate's checkout; a build here uses the commit Cargo.toml pins, not this folder
../bigbits-ntt/  the NTT crate's checkout; a build here uses the commit Cargo.toml pins, not this folder
src/tuning/      performance knobs: schema, resolver, file format; tuner/ (tune builds only)
src/bin/         `cargo-bigbits`: pure-std user-facing tuning driver for downstream projects (Phase 3)
build.rs         generates knob accessors from the schema, the target's preset and the machine's file
presets/         aarch64.toml (the M1's tune, for every aarch64 target); local.toml (gitignored)
src/bit_nums/    number types over utils
src/tests/       the suite (cfg(all(test, feature = "std")))
tests/           one test a file where a process is the unit (set_threads fixes the pool;
                 static_no_pool.rs: no static entry starts it; cargo_bigbits.rs: Phase 3 driver
                 end-to-end tests); no_std.rs, the static family through public names, run against
                 the builds with std and without
benches/         utils_bench (Criterion), tuning_bias, profiles, probes/
docs/            the reference for each area
scripts/nn_tuner the neural-network dispatch exploration (Python); its collectors are
                 examples/nn_collect.rs (tune builds) and examples/nn_infer.rs, and
                 examples/nn_check.rs holds the tuner's trainer to it; batch.py reads
                 the batch network's timed rows (target/tuning/batch_net_timed.tsv); rect.py
                 the test of rect's block length on a classifier, and (`council`) its timings
                 as rect_len's collection, which the default network was replayed from
scripts/no_std.sh   the three checks that hold static code to no_std (docs/parallel.md, "Without std")
scripts/fmath_fit.py   fits the polynomials in fmath's log2 and exp2; prints each degree's error
scripts/net_batch.sh   a pick network's unattended timing steps (mul, mul-static, mid, mid-static,
                 bnm1, batch, batch-static, div, bz-top, series, rect: collect, analyze, final):
                 docs/nn_dispatch.md, "The end batch"
```

| Doc | Read it for |
|---|---|
| `docs/mul.md` | products, squares, high/middle products, batched products, Karatsuba, FFT, NTT, the residue verifier |
| `docs/fft_precision.md` | `bigbits-fft` soundness, build-time `fft-verify-{40..200}` tiers (default `Exact`), `SpectrumPlan` limits, historical rustfft notes |
| `docs/div.md` | division and reciprocal contracts, Knuth/BZ/NR, the reciprocal carry, dispatch (tables, `div_pick.net`, `bz_top_pick.net`) |
| `docs/sqrt.md` | binomial and Zimmermann roots, the wrapped remainder |
| `docs/series.md` | series kinds, binary splitting, Horner, rect, the series dispatcher: its table, its pick network, and rect's block length network |
| `docs/trans.md` | exp, ln, theta, the AGM, the constant caches |
| `docs/ln_agm.md` | the theta–AGM logarithm's mathematics |
| `docs/tuning_system.md` | knobs, accessors, `build.rs`, `[meta] features`, the tuner, invariants, validation; `fft` and `ntt` (CPU+GPU) crate tuning sections |
| `docs/tuning_implementation.md` | status, what is left, the x86 handoff, everything already tried |
| `docs/scratch.md` | `DynScratch` and `StaticScratch`: contracts, guard sizes (`Fft*Scratch`, 13-row `NttScratch`), zero-reliant code, the debug fill, static stack depth |
| `docs/parallel.md` | the pool (rayon): `set_threads`, `pool_width`, `join` and its one-thread rule, `in_section`, `FftKnobs`/`NttKnobs`, **"Without std"** (`core` static family, `bigbits-fft` + `bigbits-ntt`, static NNs) |
| `docs/tests.md` | what each test file covers and its oracle |
| `docs/fixed_bugs.md` | root causes of past wrong-result bugs and their regression tests |
| `docs/ntt_integration.md` | `bigbits-ntt` integration (`e9df366`), resolved API gaps, opt-in `gpu` feature (`Product` + `SpectrumPlan` + `Convolution` GPU paths with silent CPU fallback), `NttKnobs` v2 |
| `docs/holonomic_series.md` | a design sketch for joint sin/cos (nothing built) |
| `docs/schoolbook_optimization_plan.md` | schoolbook and row optimization plan and implementation record: scalar 4-limb (AArch64, x86 non-ADX) and 8-limb (x86 ADX) `Rows` kernels, copy-free `s = 1, 2` thin products, row-based `mid_mul_buf`, fixed `N = 1..=4` / `N = 1..=3` tiny products and squares, four-row pass (`Rows::add4`), doubled-multiplier squares, `#![no_std]` output-strip SIMD engines (`mul::strips` in `src/utils/mul.rs`: AArch64 NEON 28-bit, x86-64 AVX2 28-bit and FMA 48-bit), `base` v5 tuner, `benches/schoolbook_profile.rs`, measured M1 results, and deferred ISA extensions (IFMA, `ummla`, SVE2) |
| `docs/nn_dispatch.md` | small neural networks in place of the fitted equations: what was measured, the verdict, the recipe, how to rerun; and the build, series first: the user's decisions, what is built (the dynamic series entry picks by `series.pick_net`; binary splitting's equation and the rect guard are gone), the runs so far (the series' preset written 2026-11-30, then 2026-12-02 under rect's lengths); one tune for every stack (`tuner/council.rs`), and the batch's network (21 inputs, kept at parity with its equations); rules 1-4 for networks (the user's, 2026-12-01); the user's word of 2026-12-01 on what was waiting; division's network (built 2026-12-01, the equations' copy as default; timed 2026-12-02: 0.21% on the unseen, ACCEPTED, parity end to end; in the preset with its tables); rect's block length tested on the standard classifier, then built on it on the user's word (2026-12-01: 1.46% lost on the unseen against the equations' 5.7%, short of 1%; the council takes a stack's own number of ways; the series' equations purged; timed 2026-12-02: 1.57%, REJECTED at parity with its default, where its loss sits; the series retuned under it, 0.955 end to end; both in the preset, the six sections' stale-hash warnings left for the end, `nn_div` merged into master) |

Reports removed in the 2026-11-13 condensation are in git history at `fee4f90`; the pre-tuner
harnesses still run in a worktree at `faa9971`.

## Conventions that hold everywhere

- Buffers are little-endian `u64` limbs. Operands are trimmed; divisors nonzero.
- **Dynamic** entries (`*_dyn`) take pooled scratch from `DynScratch` (`utils/mod.rs`, a
  thread-local RAII pool). **Static** entries (`*_static<N>`) take `StaticScratch<N, K, E, C>` (C·K·N + E
  uninitialised limbs in the caller's frame) and assume every input and output has at most N limbs:
  behaviour past that is out of contract, not a bug. A static entry whose N is too small returns
  `CapacityError { min_n }` before touching its output.
- **Static code is `core` alone, on one thread** (the user, 2026-12-03: it exists for callers
  without `std`). A static entry and everything it calls names nothing from `std`, rayon or
  `DynScratch`, starts no thread, and holds no `cfg(feature = "std")`: it is the same code, and
  gives the same limbs, in a build with the `std` feature and in one without. All of its depth
  is on its caller's stack. An item only the dynamic family uses carries
  `#[cfg(feature = "std")]` where it stands; where shared code must part the two it does so by
  a type or a trait's default (`Node::fork`, `SeriesNode::decide`, `sqrt::Wrap`, `fmath::Pow`),
  never by a `cfg` or a run-time test. Speed is given up where this needs it
  (`docs/parallel.md`, "Without std").
- **Neither scratch is zeroed.** A kernel writes a scratch limb before reading it; a static function
  fills wherever its dynamic twin does. Debug builds fill static scratch with a pattern, and
  `test_static_scratch.rs` requires every static entry's output to ignore it (`docs/scratch.md`).
- **Dynamic parallel sections run on rayon's global pool**, and a two-way split is `utils::join`,
  never `rayon::join`: it runs in turn on one thread and marks its branches. Any other construct
  (`par_iter`, a scope's spawn) wraps each task in `utils::section` and checks the thread count
  itself. A gate asks `utils::in_section()`, never `rayon::current_thread_index()`
  (`docs/parallel.md`). `bigbits-ntt` alone places its own work: a dynamic plan's call past its
  tuning's floor runs on the pool and splits there by a `join` of its own, with the one-thread
  rule and no mark. A run of its calls (a middle product, a batch) is entered on the pool once
  by `utils::on_pool`, which is no section. A static entry's plan gets a tuning with no pool
  floor (`utils::ntt_tuning_static`; `ntt_off_pool` for one a test passes) and runs where it
  is called.
- A product or quotient into an exactly sized output returns its overflow limb; a wider output
  stores it and returns 0.
- Exact operations give the same bits under every tuning. Approximate ones (series, exp, ln, AGM,
  theta, reciprocals, high and middle products) guarantee an error bound only: compare them by
  value against an oracle.
- `exp`/`ln` take X = 2^(64m)·x with x's **top** limb the integer part: m = −1 is a full-precision X
  in [0, 1).
- Doc-hidden `*_at` and `*_raw` entries force an algorithm or a knob's value, for tests and the
  tuner.
- Avoid `u128` arithmetic in `const fn`: it lengthens compile times badly.
- **Exactness comes before speed.** A dispatcher that silently returns wrong limbs is worse than a
  slower tier.
- **No asm kernel belongs to one architecture alone** (the user, 2026-12-07): a kernel in x86-64
  asm has an AArch64 one, and the other way round. (`aarch64_set2_row` now pairs with `adx_set2_row`
  for `Rows::set2` and `mul_prim2`, closing the earlier parity gap.)
- **A helper only one module uses lives in that module**, beside its first user (the user,
  2026-12-07); `utils.rs` holds what several share. **`mul.rs` depends on `utils.rs`, never the
  other way** (the user, 2026-12-07): nothing in `utils.rs` or `mod.rs` (but its `mod` line) names
  `mul.rs`.

## The utils layer

- **`mul.rs`** — schoolbook (the asm rows in `utils.rs` and `#![no_std]` output-strip SIMD engines
  in inline `mod strips`: AArch64 NEON 28-bit `STRIP28_MAX_S = 112`, x86-64 AVX2 28-bit `STRIP28_MAX_S = 112`,
  and AVX2+FMA 48-bit 5-op split `STRIP48_MAX_S = 96`, exact under all 4 IEEE 754 rounding modes,
  `#[inline(never)]` ~3–4.6 KB panel frames, off by default via `BASE_NEVER = 1 << 30` until tuned; fixed tiny
  `N = 1..=4` products and `N = 1..=3` squares, copy-free `s = 1, 2` thin products, four-row
  `Rows::add4` pass, doubled-multiplier squares, row-based `mid_mul_buf`, all governed by section
  `base` v5) → Karatsuba → Toom-3 (`mul.toom3_leaf`,
  `mul.toom3_sqr_leaf`) → FFT (`bigbits-fft`, both dynamic and static `no_std`; `rustfft` removed)
  → NTT (`bigbits-ntt`, CPU and optional `--features gpu`). All multi-input / thread-dependent
  dispatchers are neural networks (`mul_pick`, `mul_static_pick`, `mid_pick`, `mid_static_pick`,
  `bnm1_pick`, `batch_pick`, `batch_static_pick`; `MulEq` purged). Also squares, high products
  (`hi_*`), middle products (`long[2n−1] × short[n] → out[n]`, FFT and NTT in both dynamic and
  static), squares mod B^m − 1 (`sqr_mod_bnm1_dyn`: SqrFold, cyclic FFT, or cyclic NTT via
  `bigbits_ntt::Convolution`), and batched quadratic forms (`batch_mul_dyn`, `batch_mul_static<N>`,
  with FFT and NTT engines in both dynamic and static). FFT full products/squares run under
  compile-time `utils::FFT_VERIFICATION` (`Verification::Exact` by default, or `fft-verify-{40..200}`)
  and transparently reroute to the NTT if verification fails (`FftError::VerificationFailed`) or an
  operand exceeds `fft_product_allowed`; middle/cyclic/batch FFTs use `bigbits_fft::limb::SpectrumPlan`
  with its soundness limits (`FFT_MID_16BIT_CUTOFF = 10_642`, `FFT_BNM1_16BIT_CUTOFF = 14_336`,
  `SpectrumPlan::is_sound`). Helpers only `mul.rs` uses live in it beside their first user
  (`add_into`/`sub_into`, `//TOOM-3 LIMB KERNELS`).
- **`bigbits-fft`** (github.com/AidanRS5772/bigbits-fft, pinned at `043f171`) — floating-point FFT
  limb multiplication (`Product`, `limb::SpectrumPlan`/`Spectrum`, `Verification`, `Tuning`),
  `default-features = false` with its `std` turned on by BigBits' `std`. Static entries use
  `Product::new_in` and `SpectrumPlan::new_in` on stack guards (`FftScratch`, `FftMidScratch`,
  `FftCyclicScratch`, `FftBatchTables`/`FftBatchSpectrum`) under `utils::fft_tuning_static()`
  (`Tuning::preset(1)`). Dynamic entries use cached plans under `utils::fft_tuning(points)` (section
  `fft` via `utils::FftKnobs`). `../bigbits-fft` is the user's checkout: read it, don't edit it.
- **`bigbits-ntt`** (github.com/AidanRS5772/bigbits-ntt, pinned at `e9df366`) — transforms modulo
  30-bit SIMD primes and 60-bit primes past their reach, with `Product`, `Convolution` (used by
  `ntt_sqr_mod_bnm1_dyn`), and `SpectrumPlan`/`Spectrum` (middle products and batches), plus opt-in
  GPU plans (`wgpu`, wired to BigBits' `gpu` feature) for `Product` (`Tuning::device_from`) and
  `SpectrumPlan::gpu32`/`gpu64` / `Convolution::gpu32`/`gpu64` (`ntt.device_spec_from`) with silent
  CPU fallback. Without `std` it has no pool, no cache, no dependency, and lent-table plans only.
  BigBits tunes it through section `ntt` v2 (`utils::NttKnobs`). `../bigbits-ntt` is read-only.
- **`div.rs`** — quotient, quotient with remainder, high quotient and reciprocal over Knuth,
  Burnikel–Ziegler and Newton–Raphson. A call is preflight, dispatch, then a prepared driver; NR
  falls back to BZ and the reciprocal to Knuth for correctness. `RcpCarry` shares a reciprocal
  across divisions by growing prefixes of one divisor.
- **`sqrt.rs`** — binomial below each output mode's cutoff, Zimmermann's recursion above; exact
  root and remainder, exact root only, and approximate. Large dynamic stages form their remainder
  from one square mod B^m − 1 and carry a reciprocal up the recursion.
- **`series.rs`** — general evaluators for BBP, Engel and Hyper series: reverse Horner, rectangular
  splitting, binary splitting (a dynamic merge past the batch dispatcher's floor is one batch, P's
  two products fused in one output beside Q and R; under it, its own products). Rect's powers
  skip their zero low limbs, and the dynamic ones past that floor come in rounds of up to four
  on the batch. Public entries `series_eval_dyn`/`series_eval_static` take a typed
  context (`Bbp`, `Engel`, `Hyper`); `bin_split*` builds exact (dynamic) or truncated (static) nodes.
  A static tree is built in turn (`Node::fork`'s default; the dynamic nodes fork on the pool).
- **`trans.rs`** — `exp` (reduction by ln 2, bit-burst chunks, squares) and
  `ln` (square roots, atanh chunks; or theta and the AGM — `ln_dyn` dispatches between them
  through `ln_pick.net` in `ln_pick`), `theta_*`, `agm_*`, and inline
  `mod theta_plan` (compile-time plans for theta's powers, placed with the logarithm/theta code).
  The static entries sum their chunks in turn, run theta's serial plan and
  take the AGM by the one-thread rule (`ln_agm_serial`).
- **`consts/`** — ln 2 and π: compile-time tables to 1024 limbs, a growable cache past them.
- **`utils.rs`** — `trim_lz`, `add_buf`, `sub_buf`, `cmp_buf`, shifts, residues mod B^m − 1:
  the helpers more than one module uses, plus inline `#[doc(hidden)] pub mod fmath` (the float
  functions `core` lacks — `ln`, `log2`, `powf`, `sqrt`, `floor`, `ceil`, `round` — on `core` alone,
  each held to `std`'s by `test_fmath.rs`: `sqrt` and rounding give `std`'s bits; `log2`, `ln`, and
  `powf` are quick, good to 16 bits, no table, `log2` exact at powers of two and never over except by
  rounding; `Pow` (`Own`, `Std`) selects `powf` in shared cost forms). Its limb loops are asm: inc and dec one loop
  (`carry_asm`), add and sub one template an architecture (`aors_x86`, `aors_aarch`; 4 limbs a
  block; `add_asm`/`sub_asm` are `pub(crate)` for `mul.rs`'s `add_into`/`sub_into`), and the
  row kernels behind `Rows` (`mod.rs`, alongside `#![no_std]` `CPUID`+`XGETBV(0)` feature detection):
  `Base` (4-limb AArch64 asm `add_c`/`set_c`/`set2`/`sub`/`add4`/`diag`, 4-limb staged x86-64
  non-ADX asm `add_c`/`set_c`/`sub`) and `Adx` (8-limb x86-64 `mulx`/`adcx`/`adox` `add_c`/`set_c`/`sub`,
  4-limb `set2`, `add4`, and `diag`; `double_add_sqr_diag` the Rust default). Schoolbook, the high
  and middle products, Knuth's division, `add_mul`/`sub_mul` and the tuner run them (in `mul.rs`
  until 2026-12-07).
- **`mod.rs`** — `CapacityError`, `Rows` trait + `rows_dispatch!`, `#![no_std]` x86-64 CPUID/XGETBV
  feature detection, `DynScratch`/`StaticScratch`, FFT/NTT tuning helpers, and inline `pub mod net`
  (pure `core`, available in both `std` and `no_std`: runtime dispatch network — `plog2`, `octave`,
  `logits`, and `pick` over one hidden ReLU layer with NEON/SSE2 4-wide `layer`, picking the greatest
  logit among allowed algorithms so any finite weights are valid). Used by dynamic and static
  multiplication-stack dispatchers (`mul_pick`, `mul_static_pick`, `mid_pick`, `mid_static_pick`,
  `bnm1_pick`,
  `batch_pick`, `batch_static_pick`), `div_pick`, `bz_top_pick`, `series.pick_net`, and `rect_len`.

`src/bit_nums/` compiles `UBitInt`, `BitInt` (both with `std` only), `UBitIntStatic<N>`,
`BitIntStatic<N>` (whose `Display` writes from stack rows) and
`traits.rs` (`Sqr`, `DivRem`, `PowI`, `LogI`, `Abs`, the `impl_commutative*` macros).
`bitfloat.rs`, `bitfloat_static.rs` and `bitfrac.rs` are on disk but **not compiled** (absent from
`bit_nums/mod.rs`, broken since a 2024 refactor): reviving them is a rewrite against the current
utils API. Left as they are: the user is getting to them (2026-12-01).

## Dispatch

- **A decision over one number** (a cutoff, a gate, an algorithm parameter) is a swept knob.
- **The FFT and NTT crates' own values are set by sections `fft` and `ntt`** (upstream of `mul`).
  - `fft` (`utils::FftKnobs`, `fft.enabled` false by default): runs `bigbits_fft::Tuning::preset(width)`
    when untuned, or applies the five swept parallel thresholds (`par_fft_grain`, `par_fft_from`,
    `par_pair_from`, `par_chunk_from`, `par_linear_from`) when `fft.enabled` is true. All CPU
    threading cutoffs are swept under the warm least-mean-loss policy (`cutoff_sweep_whole`). Calm
    calls below `FftKnobs::calm_points()` use `FFT_ONE` without querying rayon; static calls always
    use `fft_tuning_static()` (`FFT_ONE`).
  - `ntt` v2 (`utils::NttKnobs`, `ntt.threads` 0 by default): untuned, runs `bigbits_ntt::Tuning::preset(width)`;
    tuned, overrides CPU fields (`load_top_from`, `pool_from`, `pool_from64`, `split_from`, `cut_light`,
    `chunk_from`, `wide`, `trip`) and, under `--features gpu`, GPU fields (`device_from`, `device_group`,
    `device_wide`, `device_native64`, `device_spec_from`). CPU pool cutoffs (`pool_from`, `pool_from64`)
    are swept under the same warm least-mean-loss policy (`cutoff_sweep_whole`). Calm calls below
    `NttKnobs::calm()` never query rayon; static calls always use `ntt_tuning_static()`.
- **Small-size dispatch tables** (`dispatch::TABLES`, checked by `cargo tune dispatch` at 5% decision
  share): `mul.kara` (2D product schoolbook vs Karatsuba), `mul.sqr_small` (1D bottom-up table of
  School/Kara/Toom3/model shared by `sqr_dyn`, `sqr_static`, `karatsuba_sqr_mul`, and `toom_3_sqr`'s
  recursive sub-squares), `div_small.dyn_small` / `dyn_rem_small`, and `series.small`.
- **Multi-input and thread-dependent dispatchers use small neural networks** (`utils::net::pick`, pure
  `core`, trained by `tuner/council.rs`; `MulEq` and `DivEq` are completely purged):
  - **Multiplication stack (dynamic)**: `mul_pick.net` (15-32-5: School/Kara/Toom3/FFT/NTT for both
    `mul_dyn` and `sqr_dyn` past `mul.kara` / `mul.sqr_small`, with 4 pool-gated smooth-radix
    FFT/NTT inputs using exact `bigbits_fft::Product::transform_len()`), `mid_pick.net` (8-24-3:
    School/FFT/NTT past `mul.mid_floor`), `bnm1_pick.net` (7-24-3: SqrFold/CyclicFft/CyclicNtt past
    `mul_floors.bnm1_floor`), `batch_pick.net` (23-32-4: Terms/FftShared/NttShared/Apart, trained
    ahead of `batch` with floors zeroed; `batch.terms_to`/`sparse_to` are swept downstream against
    the tuned `batch_pick.net`).
  - **Multiplication stack (static, `#![no_std]`)**: `mul_static_pick.net` (8-32-5: School/Kara/Toom3/FFT/NTT
    for `mul_static`/`sqr_static` past `mul.kara` / `mul.sqr_small`), `mid_static_pick.net` (4-24-3:
    School/FFT/NTT past `mul.mid_static_floor`), `batch_static_pick.net` (14-32-3: Terms/FftShared/NttShared,
    trained ahead of `batch` with floor zeroed; `batch.static_terms_to` is swept downstream against it).
  - **Division**: `div_pick.net` (13-32-3: Knuth/BZ/NR past `div_small.dyn_small`/`dyn_rem_small`,
    with pool-gated `log2_threads`) and `bz_top_pick.net` (6-24-2: Knuth/Padded for dynamic BZ's
    top block, replacing `DivEq`).
  - **Series**: `series.pick_net` (26-32-3 past `series.small`) and `rect_len.net` (23-32-20;
    three constant family flags pruned; `RectStack::ACCEPT_MEAN = 0.015`).
- **Other static dispatchers** (`div_static`, `series_eval_static`) keep cutoff rules and the `fmath`
  cost model. Static BZ's top block classes its d × d product via `mul::static_dispatch_at`.
- Every dispatcher has a pure predicate at explicit knob values (`*_at`), which tests and the tuner
  call. Knobs are read once per call and passed down.
- Tests must find a boundary with the dispatcher's predicate (`is_school`, `dyn_div_alg`), never
  from a default value: the M1 preset moves every boundary.

## Tuning rules (the user's decisions)

Full statement and reasons: `docs/tuning_system.md`. History and what was tried:
`docs/tuning_implementation.md`.

1. **One input: a sweep. Several inputs: fitted runtime equations**, each in its algorithm's
   theoretical form with constants fitted to that algorithm's own timings. Never derive a runtime
   purely from other algorithms' models.
2. **A dispatcher's table is measured at each index, never derived from fits**, and exists only
   where reading the equations costs more than 5% of the call (`tables::SHARE`, the user's number).
   Tables stay small (about 200 change points; mean loss under 2%, time-weighted under 3%). Don't
   add a guard, table or shortcut computed from the equations: propose it.
3. **A fit is accepted at a held-out relative rms ≤ 5% at the thorough level**, on the shapes its
   equation is read for, and a form that meets it there is final. Quick and normal fit fewer
   shapes and aren't the standard. Effort goes into more shapes scattered over the area, not
   tighter samples. A term that solves negative is dropped, not a rejection. Which terms a form
   needs is developer analysis (`--analyze`), never part of a tune.
4. **A rejected fit: stop and ask, once.** Report the fit, its equation and its rms, propose a form,
   wait. Changing an equation's terms is the user's call. A model already revised once that still
   misses is accepted, marked NOISY and recorded under "Marked problems".
5. **When a count-based fit won't conform**, fit the times to the kernel's own counts first
   (counters in a scratch copy), then compare counts before touching prices. Judge the new form at
   the thorough level (rule 3). A kernel's price belongs in the kernel's own section.
6. **Only what a decision reads is measured.** Purge a fit or benchmark nothing reads, from the
   tuner, the schema and the docs.
7. **Tune a helper through its callers**, and give a sweep workloads that span every caller's shape.
8. **Static algorithms get approximate values only**: no fitted equations or two-input work.
9. **The series evaluators are general evaluators.** Their section is tuned on the synthetic family
   (`tuner/synth.rs`) and on no caller's series: never put `Exp` or `ATanh` into its fits, sweeps or
   gate items, and don't special-case an evaluator on exp's or ln's evidence.
10. **Every section ends with the end-to-end gate.** Read its list of slower workloads. The gate
    can't see a loss against the previous design: for that, A/B a normal build against the tree
    before with `tuning_bias`, item by item. A dispatcher's own cost is part of the result and a
    tune build hides it.
11. **Before quoting a simulated loss** for a table layout or dispatch rule, replay the real builder
    and lookup, check the replay against the live picks, and score every call the candidate touches.
12. **A tune needs a steady machine**: mains power, nothing else running, a fixed workload timed
    first. When several unrelated fits fail at once, suspect the machine. Don't retune the M1 or
    write the preset unprompted.
13. **Every exp workload takes `check_items::EXP_FRACTION`**; m = −(n) times a no-op.
14. **Knob changes** follow `docs/tuning_system.md`'s invariants: every value in a valid range is
    correct; soundness limits and capacities are never knobs; bump a section's `version` when its
    knobs or an equation's form change and its `derive` number when its table's layout changes.
15. **Comments in `src/tuning` are terse**: what a thing is and the one reason that would stop a
    wrong change. History and numbers go in the docs.

Rules 1 to 4 are worded for equations and hold for every fit still read (the stacks not yet on
a network, and the prices a network leaves standing). **For a dispatcher on a network they read
as follows** (the user's word, 2026-12-01; `docs/nn_dispatch.md`, "Rules 1 to 4 for networks"):

- **1.** One input: a sweep. **Several inputs: a pick network** (one hidden layer of 32, on every
  machine) trained on the stack's own measured times: a council of eight from fixed seeds, the
  timed set grown where it splits, and one network copying its vote, which is what ships. An
  equation stays only where something needs a price (BZ's top block reads Knuth's and BZ's),
  fitted as rule 3 says.
- **2.** A table is measured at each index and exists only where the network's decision costs
  more than 5% of the call; the network decides past it. The floors under it are swept knobs.
- **3.** A network is accepted when its copy loses **at most 1% of the time on unseen shapes**,
  as a mean and weighted by time, at the thorough level; the worst pick is reported, never
  judged. The level sets the range and the stop (the council splits on under 3%, 2% or 1% of
  the untimed in range; 120, 360 or 1,200 s of timing as caps), nothing else. Which inputs a
  network needs is developer analysis (`--analyze`); pruning is the user's word.
- **4.** A rejected network is written and marked, the gate decides whether the section stays,
  and the developer stops and asks once, saying where the loss sits and whether the machine
  was steady.

## Testing

- Verify with the debug suite. `cargo test --release` fails 7 `should_panic` tests by design
  (they expect `debug_assert!` messages).
- `test_ntt_sqr_entry_dyn_parallel_branch` was a known flake in full-suite runs on the first
  NTT; not seen since the move to the crate's plans (2026-12-03, few runs): rerun it alone
  before suspecting a diff.
- `set_threads` fixes rayon's global pool for the process, so no test in `src/tests/` may call
  it: its tests are `tests/threads.rs` and `tests/one_thread.rs`, one test each.
- **After any change to static code, to shared code a static entry reaches, or to a
  `cfg(feature = "std")` fence, run `scripts/no_std.sh`.** It builds the crate without `std`
  with warnings denied (a dynamic-only item left unfenced shows as dead code there), requires
  `bigbits-fft` and `bigbits-ntt` to be its only dependencies, and runs `tests/no_std.rs` against
  both builds: the exact entries' digest is pinned in the test, the approximate entries' is printed
  and must be equal between the two. `tests/static_no_pool.rs` holds that no static entry starts
  rayon's pool in a build that has it. The unit suite itself needs `std`.
- A static entry's depth is on its caller's stack, and a debug build takes two to three times
  a release build's (`exp_static`, `ln_static` at N = 1100: 1.8 MB of a test thread's 2 MiB).
  A test of a large static entry runs on a thread with a stack of its own.
- Oracles for big-number tests are schoolbook `mul_buf` and forced Knuth, never `mul_dyn`.
- **Random operands hide the worst bugs here.** Every wrong-result bug in `docs/fixed_bugs.md`
  passed the random suite. Near Karatsuba's buffer arithmetic, NR's corrections, high-product
  truncation or the FFT, test structured operands (zero halves, powers of two, all-ones runs,
  sparse divisors, worst-case digit patterns).
- After any change to a dispatcher or a knob, run `cargo test --lib --features tune`.
- After adding a test that reads live knobs, and before handing the tree to another machine, run
  the suite under the schema's defaults (the Rosetta line above). A count-style test pins what it
  depends on.

## Known issues

- **Static code is `no_std` since 2026-12-03, single-threaded, and nothing static was retuned
  for it.** What it changed in a static entry's working: `ln_static` takes the AGM by the
  one-thread rule on every machine, static theta runs its serial plan, static exp, ln and the
  constants past their tables sum in turn, and a static NTT call never pools. No output of
  the gate's 282 items moved. What it cost on the i7 against the tree before (reported, not
  judged): `ln_static<1100>` 0.20 to 0.68 of its time to 120 limbs (a thread cost more than it
  saved) and 1.54 at 500, 3.17 at 1040; `exp_static<1100>` 0.22 at 120, 2.31 at 1040;
  `ln2_static` past its table 3.1 to 3.2; `ntt_entry_static<8192>` 4000 by 4000 1.32. The
  static values measured with threads running are stale with the first NTT's (below): the
  static NTT cutoffs, `mul.ntt_mid`, `batch.static_ntt`, division's static knobs
  (`div.bz_2_1_*` and `bz_top_padded_cost_scale` now scale a block classed by the static
  dispatcher; `div`'s version was not moved for it), exp's and ln's static chunk values. Six
  knobs went with their threads (`consts.static_ln2_par`, `consts.static_pi_par`,
  `theta.static_par_limbs`, `exp.static_chunk_par_work`, `ln.static_chunk_par_work`,
  `ln.static_agm_par_until`; `consts` 2, `theta` 3, `exp` 4, `ln` 7, the preset moved by hand,
  values kept). On the i7 `theta_dyn`'s threaded plan loses to its in-order run past
  the gate's untuned default (`theta.dyn_par_limbs` 256: at 300 limbs 0.43 ms on the pool
  against 0.25 on one thread, in the tree before too), so that item reads by the pool's
  hand-off and not by its arithmetic: for the x86 tune. Not built for a target with no operating
  system, and not checked on the M1 (`docs/tuning_implementation.md`, "Static code without
  std").
- **The static number types are wrong past N = 1 in several operators** (found 2026-12-03 by
  `tests/no_std.rs`; older than the `no_std` work, not fixed: the test they should pass is its
  ignored `number_types_products_sums_and_parsing`). `UBitIntStatic` and `BitIntStatic` `*`,
  `*=` and `sqr()` hand all N limbs of each operand to `mul_static`/`sqr_static` untrimmed,
  which refuses every product for N of 2 or more; `UBitIntStatic` times a `u64` or `u128`
  asserts the carry is nonzero (inverted); `from_str` and `UBitIntStatic::ilog` are built on
  those, and `from_str`'s size test refuses a value with the most digits N holds;
  `u64::try_from` and `u128::try_from` read all N limbs and fail for N of 3 or more;
  `BitIntStatic`'s `add_sub` adds magnitudes where the signs differ and subtracts where they
  agree. Sums, differences, quotients, `powi`, shifts, order and `Display` are held by the
  suite.
- A static entry's stack is its caller's: `exp_static` and `ln_static` take about 80 N to 120 N
  limbs in a release build (15.7 MB at N = 16600) and two to three times that in a debug build
  (`docs/scratch.md`, "Stack depth"). `ln_static_at::<16600>`, `ln_agm_static_at::<16600, 6>`
  at 16384 output limbs and `exp_static::<16600>` at 16592, which overflowed a forked worker's
  stack whatever the caller's, run on a stack that holds 16 MB (no workers now).
- Static Hyper binary splitting can panic in `hi_mul_shifted` when an R product is zero.
- `ln_dyn_at` (the series path) trips `ratio_to_fraction_dyn`'s "finalize expects S < 1" debug
  assertion for X = 1 + δ with a multi-bit δ far below 1, from about 150 output limbs.
- Products and squares haven't been swept with worst-case operands on the 2^19-digit FFT transform;
  AVX2 is unmeasured for FFT soundness on a real CPU (the batch alone has been swept under
  Rosetta's AVX2: `docs/fft_precision.md`).
- **Karatsuba cuts an unbalanced product by its own recursion since 2026-12-04** (the user's
  rewrite of `karatsuba_core`: a split at ⌊l/2⌋, a Karatsuba level from s = half + 2, the long
  side alone cut under it; `chunking_karatsuba` is gone), **and nothing was retuned or timed
  for it**: `mul.kara`, both Karatsuba fits, the static ratios against the NTT and every table
  and network over shapes that reach Karatsuba were measured on the kernel that went. An
  unbalanced product's scratch is about s·log2(l/s) + 2s (chunking's about 4s).
  **`karatsuba_mul` has no scratch-short fallback since 2026-12-07**, and since 2026-12-08 its
  sizing bounds the need under every valid `mul.kara` (it reads no table: every product of
  s ≥ 4 taken as Karatsuba), so only a static entry's operands past N panic there.
  `docs/mul.md`, "Karatsuba"; `docs/tuning_implementation.md`, "Karatsuba's unbalanced products
  by its own recursion", "Karatsuba's scratch sizing", "Karatsuba's scratch-short fallback
  removed" and "Karatsuba's scratch sized for every table". The square
  (`karatsuba_sqr_core`) takes the product's balanced split since 2026-12-07 ("Karatsuba's
  square in line with the product").
- **Multiplication-stack integration & NN dispatchers (2026-12-15; tuner fix passes 2026-12-18)**:
  `bigbits-fft` (`043f171`, removing `rustfft`), upgraded `bigbits-ntt` (`e9df366`, with opt-in `gpu`),
  static `no_std` FFT, Toom-3 dispatch, and all 12 NN dispatchers (`mul_pick`, `mul_static_pick`,
  `mid_pick`, `mid_static_pick`, `bnm1_pick`, `batch_pick` 4-way, `batch_static_pick`, `bz_top_pick`,
  `div_pick`, `series.pick_net`, `rect_len`, `ln_pick`) are live with `MulEq` and `DivEq` purged
  (`mul` v23 with `sqr_small`, `mul_floors` v1, `batch` v11, `div` v12, `div_small` v1, `ln` v8;
  see `docs/tuning_implementation.md` for the 2026-12-18 tuner audit, DAG split, feature updates,
  and Phase 1 stabilization pass). `presets/aarch64.toml` is untouched and its old
  `[mul]`/`[batch]`/`[div]`/`[ln]` sections fall through by version bump until retuned.
- The preset carries the retune of 2026-11-20: `batch` (its pool and static sides too, on its
  callers' batches as well as its family; the preset's first section of that name),
  `bin_split`, `series` (replaced 2026-11-30 and 2026-12-02, below), `theta`, `exp` and `ln`, each thorough, written into
  `presets/aarch64.toml` by hand from the machine's file on the user's word. Two of
  `bin_split`'s values were put back by hand to the M1's of 2026-11-17
  (`dyn_hyper_leaf_terms` 32, `dyn_par_work` 524288: its version bump had started its tune from
  the schema's defaults, which the sweeps kept). There is to be no full retune before the fits
  are replaced (the user, 2026-11-20; `docs/tuning_implementation.md`, "The retune").
- **The preset's `[series]` is the thorough tune of 2026-12-02** under rect's block length
  network (its table and pick network; accepted at 0.48% on the unseen), written on the user's
  word with `[rect_len]` and division's sections (below). It replaced the tune of 2026-11-30
  (accepted at 0.37%, A/B'd at 0.986 on the pool and 0.989 on one thread: `docs/nn_dispatch.md`,
  "The final tune"), which was timed at the equations' lengths. The schema's default
  `series.pick_net` (`src/tuning/series_pick_net.in`) is still the clean `collect` run's copy of
  2026-11-30, every input kept.
- **Six preset sections warn that they were tuned on other upstream values**: `[exp]` and `[ln]`
  on the older series, and with them `[sqrt]`, `[agm]`, `[bin_split]` and `[series]` on division
  before its tables were measured against its network (2026-12-02). They stay that way: the
  user saves the retunes for the end (2026-12-02), and exp and ln get networks of their own once
  the other stacks are on networks (2026-12-01).
- **Rect's block length is a network's** (`rect_len.net`, built 2026-12-01 on the user's word
  after the test): it loses 1.46% on unseen series (0.92% of their time) where the equations'
  length lost 5.7%, REJECTED by rule 3 on the mean and kept. Its default is a thorough tune
  replayed on the test's timings (`rect.py council`): nothing was timed for it. Its own thorough
  runs (2026-12-02, `scripts/net_batch.sh rect ...`) read the same: the tune's copy 1.57% on the
  unseen, 0.97% by time, REJECTED, no better than the default (1.51%); it loses 1.34% on its own
  training rows, so the 32 units, not the timing, hold it over 1%. The series retuned under its
  lengths (accepted at 0.48%), the two A/B'd against `316339c`: the series 0.955 on the pool and
  0.961 on one thread, `trans` 0.997 (`exp_dyn` 16 1.019). Both are in the preset (the user,
  2026-12-02: `[rect_len]`, marked REJECTED, and `[series]`); the schema's default stays the
  replay. The series' equations went with it
  (`series` version 12), and then, on the user's word, the batch's and `hi_mul_buf`'s (`batch`
  version 10, `mul` 19; the preset's sections moved by hand, values kept, and every recorded
  `mul:` and `batch:` hash with them) (`docs/nn_dispatch.md`, "Rect's block length").
- **The batch's network** (`src/tuning/batch_pick_net.in`, 21 inputs) is the M1's thorough tune
  of 2026-12-01, kept on the user's word at parity with the equations end to end (against
  `74a5884`: the batch's items 1.008 on the pool and 1.003 on one thread, the series' 0.999,
  exp/ln 1.001). Known losses, both its pick in a near tie of the equations' prices: `batch
  window complex 150 top [150, 150]` 1.09, `batch_mul_dyn merge of four 6000` on the pool 1.05.
  It picks well only for the form sets it was timed on (the batch section's, and ln's chain
  with a short multiplier, `CHAIN_SHORT`, which the section's fits take too since 2026-12-01,
  from its next tune); for others the user accepted the risk. The preset has
  no `[batch_pick]`: the default is the tune's (`docs/nn_dispatch.md`, "The batch").
- The schema's defaults for `batch` are still the M1's tunes of 2026-11-17 and 11-18, which
  x86 runs on. `batch_mul_dyn`
  spends about 0.13 µs a call under its floor (`batch.terms_to`, 91 limbs) and 0.3-0.5 past
  it, over 5% of a batch under about 48 limbs (`cargo tune dispatch` does not check it). A
  sparse batch goes unpriced to `batch.sparse_to` (181 limbs in the preset, 129 by default), and
  past it the pick still takes a transform at a few (three products in a chain, unequal
  operands) where term by term is 10-20% faster. `batch_mul_static` and the engines called
  alone take no window. `batch.static_ntt` (3074) was swept on the static batch while it
  still wrapped its transforms inside N; it runs them whole since the merge of 2026-11-20 and
  the cutoff was not swept again, nor since the NTT under it changed (2026-12-03). The section is its sweeps alone since its equations went
  (2026-12-01): the FFT batch's pool gate, the two floors and the static cutoff. It rests before
  each sweep after the first until its reference probe reads within 5% of its first (at most
  300 s at thorough, 60 s otherwise; the user's word of 2026-12-01, for the heat a pooled run
  leaves on this fanless machine); no thorough tune has run with it yet
  (`docs/tuning_implementation.md`, "What is left", 16).
- No fit is marked NOISY now: the two that were, the FFT batch's price past its pool gate (5.6%)
  and rect's equation (6.3%), went with their equations on 2026-12-01. The user is replacing the
  fitted equations with small neural networks, stack by stack, and has said to leave fits and
  wrong picks as they are until then (2026-11-20). The series is the first and is built
  (2026-11-23): `docs/nn_dispatch.md`, "The build"; the batch (2026-11-30), division and rect's
  block length (2026-12-01) followed. Multiplication is still on its equations.
- The batch in its callers (2026-11-19/20: a dynamic merge with P fused, a route with a
  component's products apart, ln's chain pair, the AGM's first step, theta a level a batch,
  rect's powers in rounds), tuned, against master: the gate's series 0.98, `exp_dyn` 0.88 to
  0.93 on one thread, BBP and balanced Hyper trees 0.76 to 0.96, `ln2_dyn` 0.92 to 1.01,
  nothing changed in any output. **What is slower is listed with its cause and a proposed
  fix in `docs/tuning_implementation.md`, "What is left", 19**: rect with a short x on a
  frame to 1,000 limbs (1.04 to 1.16, its rounds), `pi_dyn` at 1,500 limbs on one thread
  (1.10), and the AGM's first step and theta's levels at 100 to 300 limbs (1 to 3% of `ln`).
  None of it is being built (the user, 2026-11-20).
- On a frame past the batch's floor dynamic theta's and rect's last bits follow the pool: a
  window's low bits are the engine's the dispatcher picks, which reads the thread count
  (`docs/trans.md`, `docs/series.md`).
- The series' decision past its table is its network's (and, where it picks rect, its length's
  network, from the same inputs). The thorough tune of 2026-11-30 read it at 2.6%
  of a call on average, past 5% at 12 indices, BBP series in frames of 2 to 4 limbs that the
  table hands on (`docs/series.md`).
- `ln_dyn` dispatches between the argument-reduced series and the theta–AGM logarithm through
  neural network `ln_pick.net` (section `ln_pick`, `(10, 24, 4)` over size, octave, `lead`,
  cancellation, estimated work, and pool-gated thread count; exact powers of two and `lead >= P/3`
  stay on Series). When AGM is picked, it selects `ln.dyn_agm_par_terms` where `theta_dyn` runs
  its parallel plan (`threads > 1` and `agm_g + 1 >= theta.dyn_par_limbs`) and `ln.dyn_agm_terms`
  otherwise (`docs/ln_agm.md`, `docs/nn_dispatch.md`). `ln_static` keeps its single-thread
  `ln_agm_serial` (`ln.static_agm_limbs`) rule.
- **Division's network** (2026-12-01): `src/tuning/div_pick_net.in` is the equations'
  copy (`--teach` before NR's equations were purged: it picks as they did on 97.6% of held-out
  shapes, 0.09% of their price lost), and x86 runs on it. Its thorough runs
  (2026-12-02, `scripts/net_batch.sh div ...`): the tune's copy 0.21% on the unseen, 0.15% by
  time, ACCEPTED (the default 0.26%); against `c147896`, `div` 0.992 on the pool and 0.996 on one
  thread, `sqrt` 1.001. The network's decision costs the same at every shape where the
  equations' was nearly free at short quotients, so `div`'s tables grow against it (to divisors
  of 558 and 664 limbs, from 38 and 108), and `div_dyn` still reads past 5% at 12 indices the
  table hands on (q 8 and 9, 9.4%). The preset holds the tables and `[div_pick]` (the user,
  2026-12-02; `[div]`'s other values are the 2026-11-13 tune's). The preset's `[div]` was moved from version 9
  to 10 by hand when NR's 12 knobs went (values kept), and the six sections downstream of it had
  their recorded `div:` hash moved with it (`docs/nn_dispatch.md`, "Division").
- No x86 preset yet: x86 builds run on the schema's defaults, the M1's four networks among them,
  until the i7 is tuned, which waits until the system is done on aarch64 (the user, 2026-12-01).

## Features and build

- `std` (default) — the dynamic family: `*_dyn`, `DynScratch`, `UBitInt`, `BitInt`, the pool
  (rayon), the growable constants, the tuning's file reader and schema. Without it
  (`--no-default-features`) the crate is `#![no_std]`: the static family alone (including static
  `bigbits-fft`, static `bigbits-ntt`, and `utils::net` static NN dispatchers), with `bigbits-fft`
  and `bigbits-ntt` (both built without `std`) its only dependencies. `gpu`, `tune`,
  `_bench_internals` and `_fft_cutoffs` imply `std`; the benches, examples and process tests require
  it. A build without `std` resolves the same knob values: `build.rs` runs on the host. No
  `cfg(feature)` may sit inside a file `build.rs` includes by path: the fence is on the `mod` lines
  in `src/tuning/mod.rs`.
- `gpu` (off by default, implies `std` + `bigbits-ntt/wgpu`) — enables opt-in GPU acceleration in
  `bigbits-ntt` for `Product` (`mul_dyn`/`sqr_dyn` via `Tuning::device_from`) and for `SpectrumPlan`
  / `Convolution` (`ntt_mid_mul_dyn`, `ntt_batch_mul_dyn`, `ntt_sqr_mod_bnm1_dyn` via
  `ntt.device_spec_from`), silently falling back to CPU when no adapter is available or a plan is
  rejected.
- `fft-verify-40`, `fft-verify-80`, `fft-verify-120`, `fft-verify-160`, `fft-verify-200` (all off
  by default) — compile-time `bigbits_fft::Verification` tier for FFT products and squares in both
  `std` and `no_std`. Default is `Verification::Exact` (guaranteed + formally checked). Under Cargo's
  additive feature unification, the strongest enabled tier wins.
- Static x86-64 kernels need SSE2 (a `compile_error!` names the flag on a target without it)
  and find BMI2 and ADX by CPUID once (`utils::adx_available`; at compile time when the build
  has both).
- `tune` — the tuner, and knob accessors that read live atomics (constants in normal builds). For
  the tuner and the random-knob test only. Never change a knob while a library call runs.
- `_bench_internals` — exposes utils internals to Criterion. Not for non-bench code.
- `_fft_cutoffs` — enables the long FFT soundness test.
- `bigbits-fft` and `bigbits-ntt` are git dependencies pinned to one commit each (`rev` in
  `Cargo.toml`), with `default-features = false` (their `std` comes with BigBits' own): cargo builds
  its own fetched copy, never the checkouts at `../bigbits-fft` or `../bigbits-ntt`. Building against
  a local checkout while working on both uses an uncommitted `[patch]` (`docs/mul.md`, "The NTT").
- `build.rs` layers the schema's defaults, then `presets/<arch>-<os>.toml` (else `<arch>.toml`),
  then the file `BIGBITS_TUNING` names (`presets/local.toml` through `.cargo/config.toml`), checking
  `[meta] target` and `[meta] features` (`gpu`/`cpu` + FFT verification tier). Delete
  `presets/local.toml` to build with the preset again.

## Working here

- **With any change, update every reference to what changed**: this file, `docs/`, comments,
  scripts, probes. Search the whole repo for each removed or renamed name.
- Keep this file a map. New detail goes in the area's doc; a dated record of what was tried goes in
  `docs/tuning_implementation.md`.
- Benchmark-only wrappers and forced-algorithm harnesses live in `benches/` and `src/tests/`, never
  in the algorithm modules.
- New static code follows the convention above (`core` only, one thread, no `cfg(feature = "std")`),
  and a new dynamic-only item is fenced where it stands; `scripts/no_std.sh` says which was
  missed.
