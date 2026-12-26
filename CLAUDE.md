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
cargo test --target x86_64-apple-darwin --lib # the x86 build under its preset, on a Mac (Rosetta)
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin --lib   # the same, with AVX2 on
cargo test --test threads --test one_thread   # set_threads, a process for each mode
cargo test --test static_no_pool              # no static entry starts rayon's pool
cargo test --test pi_serial_no_pool --test theta_serial_no_pool   # serial dynamic pi/theta stay off pool
cargo test --test cargo_bigbits               # Phase 3 `cargo-bigbits` driver end-to-end tests
cargo test --bin cargo-bigbits --no-default-features   # pure-std driver unit tests
scripts/no_std.sh [--release]                 # the build without std (warnings denied), its
                                              # dependencies, tests/no_std.rs on both builds
cargo no-std                                  # tests/no_std.rs against the build without std alone

cargo tune tune [SECTION...] [--level quick|normal|thorough] [--write-preset] [--tables]
cargo tune-gpu tune [SECTION...] [--level quick|normal|thorough]   # tuner built with `tune,gpu`
cargo tune check | dispatch | division | list | status
cargo tune mul --net | mul-static --net | mid --net | mid-static --net | bnm1 --net | bz-top --net
cargo tune batch --net | batch-static --net | division --net | series --net | rect --net | ln --net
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
presets/         aarch64.toml (the M1's tune, for every aarch64 target); x86_64.toml (the i7-8750H's,
                 for every x86-64 target); local.toml (gitignored)
src/bit_nums/    number types over utils
src/tests/       the suite (cfg(all(test, feature = "std")))
tests/           one test a file where a process is the unit (set_threads fixes the pool;
                 static_no_pool.rs: no static entry starts it; pi_serial_no_pool.rs and
                 theta_serial_no_pool.rs: serial/small dynamic pi and theta stay off it;
                 cargo_bigbits.rs: Phase 3 driver end-to-end tests); no_std.rs, the static
                 family through public names, run against the builds with std and without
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
| `docs/sqrt.md` | binomial and Zimmermann roots, balanced split, wrapped remainder, reciprocal carry |
| `docs/series.md` | series kinds, binary splitting, Horner, rect, the series dispatcher: its table, its pick network, and rect's block length network |
| `docs/trans.md` | exp, ln, theta, the AGM, the constant caches |
| `docs/ln_agm.md` | the theta–AGM logarithm's mathematics |
| `docs/tuning_system.md` | knobs, accessors, `build.rs`, `[meta] features`, the tuner, invariants, validation; `fft` and `ntt` (CPU+GPU) crate tuning sections |
| `docs/tuning_implementation.md` | status, what is left, the x86 handoff, everything already tried |
| `docs/x86_native_handoff.md` | the native x86-64 pass, done 2026-12-22: each x86 optimization's verdict on the i7, and the runbook for benchmarking and tuning a next x86 machine |
| `docs/scratch.md` | `DynScratch` (`get_uninit` / high-water `get_init`) and `StaticScratch` (`MaybeUninit<u64>`): contracts, guard sizes (`Fft*Scratch`, 13-row `NttScratch`), zero-reliant code, debug poison, Miri checks, static stack depth |
| `docs/parallel.md` | the pool (rayon): `set_threads`, `pool_width`, `THREAD_FLAGS`, `join` and its one-thread rule, `in_section`, `FftKnobs`/`NttKnobs`, aligned `*_net_pool`, **"Without std"** (`core` static family, portable/`not(miri)` fallbacks, `bigbits-fft` + `bigbits-ntt`, static NNs) |
| `docs/tests.md` | what each test file covers and its oracle |
| `docs/fixed_bugs.md` | root causes of past wrong-result bugs and their regression tests |
| `docs/ntt_integration.md` | `bigbits-ntt` integration (`e9df366`), resolved API gaps, opt-in `gpu` feature (`Product` + `SpectrumPlan` + `Convolution` GPU paths with silent CPU fallback), `NttKnobs` v2 |
| `docs/holonomic_series.md` | a design sketch for joint sin/cos (nothing built) |
| `docs/nn_outside_range.md` | a proposal, out for review (nothing built): why the dispatch networks pick badly past their training shapes, and four changes to the tuner and `mul.kara` |
| `docs/schoolbook_optimization_plan.md` | schoolbook and row optimization plan and implementation record: scalar 4-limb (AArch64, x86 non-ADX) and 8-limb (x86 ADX) `Rows` kernels, copy-free `s = 1, 2` thin products, row-based `mid_mul_buf`, fixed `N = 1..=4` / `N = 1..=3` tiny products and squares, four-row pass (`Rows::add4`), doubled-multiplier squares, `#![no_std]` output-strip SIMD engines (`mul::strips` in `src/utils/mul.rs`: AArch64 NEON 28-bit, x86-64 AVX2 28-bit and FMA 48-bit), `base` v5 tuner, `benches/schoolbook_profile.rs`, measured M1 results, and deferred ISA extensions (IFMA, `ummla`, SVE2) |
| `docs/nn_dispatch.md` | small neural networks in place of the fitted equations: what was measured, the verdict, the recipe, how to rerun; and the build, series first: the user's decisions, what is built (the dynamic series entry picks by `series.pick_net`; binary splitting's equation and the rect guard are gone), the runs so far (the series' preset written 2026-11-30, then 2026-12-02 under rect's lengths); one tune for every stack (`tuner/council.rs`), and the batch's network (21 inputs, kept at parity with its equations); rules 1-4 for networks (the user's, 2026-12-01); the user's word of 2026-12-01 on what was waiting; division's network (built 2026-12-01, the equations' copy as default; timed 2026-12-02: 0.21% on the unseen, ACCEPTED, parity end to end; in the preset with its tables); rect's block length tested on the standard classifier, then built on it on the user's word (2026-12-01: 1.46% lost on the unseen against the equations' 5.7%, short of 1%; the council takes a stack's own number of ways; the series' equations purged; timed 2026-12-02: 1.57%, REJECTED at parity with its default, where its loss sits; the series retuned under it, 0.955 end to end; both in the preset, the six sections' stale-hash warnings left for the end, `nn_div` merged into master) |

Reports removed in the 2026-11-13 condensation are in git history at `fee4f90`; the pre-tuner
harnesses still run in a worktree at `faa9971`.

## Conventions that hold everywhere

- Buffers are little-endian `u64` limbs. Operands are trimmed; divisors nonzero.
- **Dynamic** entries (`*_dyn`) take pooled scratch from `DynScratch` (`utils/mod.rs`, a
  thread-local RAII pool of `MaybeUninit<u64>` buffers with high-water `init_len` tracking for O(1)
  warm `get_init`/`get_splits_init` reuse). **Static** entries (`*_static<N>`) take
  `StaticScratch<N, K, E, C>` (C·K·N + E `MaybeUninit<u64>` limbs in the caller's frame via
  `get_uninit`/`get_splits_uninit`/`rows_uninit`) and assume every input and output has at most N
  limbs: behaviour past that is out of contract, not a bug. A static entry whose N is too small
  returns `CapacityError { min_n }` before touching its output.
- **Static code is `core` alone, on one thread** (the user, 2026-12-03: it exists for callers
  without `std`). A static entry and everything it calls names nothing from `std`, rayon or
  `DynScratch`, starts no thread, and holds no `cfg(feature = "std")`: it is the same code, and
  gives the same limbs, in a build with the `std` feature and in one without. All of its depth
  is on its caller's stack. An item only the dynamic family uses carries
  `#[cfg(feature = "std")]` where it stands; where shared code must part the two it does so by
  a type or a trait's default (`Node::fork`, `SeriesNode::decide`, `div::DivBackend`,
  `sqrt::SqrtBackend`), never by a `cfg` or a run-time test. Speed is given up where this needs it
  (`docs/parallel.md`, "Without std"). Non-x86/non-AArch64 targets and Miri run portable
  `#[cfg(not(miri))]`-gated pure-Rust fallbacks (`wasm32-wasip1 --no-default-features` compiles
  cleanly; Miri Stacked & Tree Borrows verify the scratch and aliasing contracts).
- **Neither scratch is zeroed.** `get_uninit` returns `&mut [MaybeUninit<u64>]` and `DynScratch::get_init`
  returns `&mut [u64]` with unspecified contents (O(1) warm reuse in release when `n <= init_len`),
  so every kernel writes a scratch limb before reading it. Debug builds poison both `get_uninit` and
  `get_init` (`static_scratch_poison`), and `test_static_scratch.rs` requires every static entry's
  output to ignore it (`docs/scratch.md`).
- **Dynamic parallel sections run on rayon's global pool**, and a two-way split is `utils::join`,
  never `rayon::join`: it runs in turn on one thread and marks its branches. Any other construct
  (`par_iter`, a scope's spawn) wraps each task in `utils::section` and checks the thread count
  itself. A gate asks `utils::in_section()`, never `rayon::current_thread_index()`
  (`docs/parallel.md`); `THREAD_FLAGS: Cell<u8>` combines the member and section bits in one TLS
  slot and short-circuits nested `section()` calls. `bigbits-ntt` places its own work: a dynamic
  plan's call past its tuning's floor runs on the pool and splits there by a `join` of its own,
  with the one-thread rule and no mark; multi-call spectrum sequences (middle products and batches)
  enter the pool once via `bigbits_ntt::SpectrumPlan::scope(ops, ...)`. Pool-width proxies
  (`*_net_pool`, `SERIES_NET_POOL_FROM = 128`, `pi_serial_no_pool`, `theta_serial_no_pool`) align
  with the engines' calm floors so small dynamic calls never start rayon. A static entry's plan
  gets a tuning with no pool floor (`utils::ntt_tuning_static`; `ntt_off_pool` for one a test
  passes) and runs where it is called.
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
  and AVX2+FMA 48-bit 5-op split `STRIP48_MAX_S = 114` with continuous streaming for `al > max_s`,
  exact under all 4 IEEE 754 rounding modes, `#[inline(never)]` ~3–4.6 KB frames, off by default via
  `BASE_NEVER = 1 << 30` until tuned; fixed tiny `N = 1..=4` products and `N = 1..=3` squares,
  copy-free `s = 1, 2` thin products, four-row `Rows::add4` pass, doubled-multiplier squares,
  row-based and 4-row `mid_mul_buf_four_rows`, all governed by section `base` v5) → Karatsuba →
  Toom-3 (`mul.toom3_leaf`, `mul.toom3_sqr_leaf`, leaf-bounded `find_toom_3_scratch_at`) → FFT
  (`bigbits-fft`, both dynamic and static `no_std`; `rustfft` removed) → NTT (`bigbits-ntt`, CPU
  and optional `--features gpu`). All multi-input / thread-dependent dispatchers are neural networks
  (`mul_pick`, `mul_static_pick`, `mid_pick`, `mid_static_pick`, `bnm1_pick`, `batch_pick`,
  `batch_static_pick`; `MulEq` purged) with aligned `*_net_pool` proxies and lazy `*PickKnobs::read()`.
  Also squares, low products (`lo_mul_{buf,dyn,static}`), high products (`hi_*`), middle products
  (`long[2n−1] × short[n] → out[n]`, FFT and NTT in both dynamic and static), products/squares mod
  B^m − 1 (`mul_mod_bnm1_{dyn,static}`, `sqr_mod_bnm1_dyn`: SqrFold, cyclic FFT, or cyclic NTT via
  `bigbits_ntt::Convolution`), Spectrum-reusing NR helpers (`nr_{rcp,quo}_shared_dyn`), and batched
  quadratic forms (`batch_mul_dyn`, `batch_mul_static<N>`, compact 16 B `LiveTerm`, FFT and NTT
  engines in both dynamic and static). FFT full products/squares run under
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
- **`div.rs`** — quotient, quotient with remainder, high quotient and reciprocal over Knuth
  (including `div_prim2_into`, ring-buffer `knuth_rcp_rows`, `Rows::PREFER_COMP`, and x86-64 BMI2
  `mulx` 1-limb kernels), Burnikel–Ziegler (`div_2_1` `q_hi == 0` short-circuit) and
  Newton–Raphson (`lo_mul`/`mul_mod_bnm1` in `nr_rem_finish`, shared-spectrum `nr_{rcp,quo}_shared_dyn`).
  A call is preflight, dispatch (aligned `div_net_pool`/`bz_top_net_pool`), then a prepared driver
  over `DivBackend`; NR falls back to BZ and the reciprocal to Knuth for correctness. `RcpCarry`
  shares a reciprocal across divisions by growing prefixes of one divisor.
- **`sqrt.rs`** — binomial below each output mode's cutoff (register-only `reciprocal_2_1` seed
  with zero `__udivti3`), Zimmermann's recursion above (`SqrtBackend`, balanced split with
  zero-copy padded window, O(lo) saturated `s_lo = u64::MAX` subtraction); exact root and
  remainder, exact root only, and approximate. Large dynamic `RootRem`/`Stage` stages form their
  remainder from one square mod B^m − 1 (`sqrt` v2) and carry a reciprocal up the recursion.
- **`series.rs`** — general evaluators for BBP, Engel and Hyper series: reverse Horner (1/2-limb
  `mul_frac` fast paths, cached `(p, q)` pairs in `horner_bbp`), rectangular splitting (powers
  skip zero low limbs via `prev_z`; dynamic rounds up to `RECT_ROUND = 16` with short-`x` gate
  `p <= 1003 && p - z0 < p / 3` back to `rect_step`; static `rect_static_k` frame split for
  `K ∈ {4, 8, 16}`), binary splitting (dynamic merges past the batch floor fuse P in one batch;
  static `StaticPQ`/`StaticR`/`StaticHyperCtx` use `[MaybeUninit<u64>; N]` with prefix-only init).
  Public entries `series_eval_dyn`/`series_eval_static` take a typed context (`Bbp`, `Engel`,
  `Hyper`); `Shape` uses `u128` bit-packed `log2` and `SERIES_NET_POOL_FROM = 128` calm-pool
  gating. A static tree is built in turn (`Node::fork`'s default; dynamic nodes fork on the pool).
- **`trans.rs`** — `exp` (`exp` v5: `0 < X < ln 2` / `ln 2 < X < 1` fast paths, node-free
  `exp.small_taylor_max` loop, split serial/parallel `exp.dyn_chunk_min_bits` vs
  `exp.dyn_chunk_par_min_bits`, fused `add_shl1_buf` squaring) and `ln` (`ln` v9: stronger
  `u' * exp(z)` reduction via pure-`core` 52-bit `neg_ln_half_to_one`, 128-by-64 `chunk_quotient`,
  `ln.dyn_agm_first_batch` + `hi_sqr` in `agm_first_by`, `agm_core` carried `hi_sqr` + `avg_asm`,
  `agm_tail` Paterson–Stockmeyer `B = 3`; `ln_dyn` dispatches through `ln_pick.net`), `theta_*`
  (`theta` v4: `theta.dyn_levels_limbs`, 1-thread `Auto` → `SERIAL`, sound `SlotPool` aliasing,
  inline `mod theta_plan`), and `agm_*`. Static entries write into caller out-slices, sum chunks
  in turn, run `SERIAL` theta, and take `ln_agm_serial`.
- **`consts/`** (`src/utils/consts/mod.rs`, `consts` v3) — ln 2 (3-Hyper Machin-like
  `18 atanh(1/26) - 2 atanh(1/4801) + 8 atanh(1/8749)` with exact $n=0$ `29_100_567 / 42_003_949`)
  and π (Chudnovsky Hyper): compile-time tables to 1024 limbs, growable
  caches past them (`1.25×` geometric growth capped at `PI_MAX_CACHE_LEN`; one build at a time, for
  which a pool worker never waits), and zero-copy static out-slices (`ln2_static_sum`, `pi_static_sum`).
- **`utils.rs`** — `trim_lz`, `add_buf`, `sub_buf`, `cmp_buf`, shifts, fused `add_shl1_buf`,
  `avg_buf`/`avg_asm`, residues mod B^m − 1: the helpers more than one module uses, plus inline
  `#[doc(hidden)] pub mod fmath` (the float functions `core` lacks — `ln`, `log2`, `powf`, `sqrt`
  using hardware `fsqrt`/`sqrtsd` with bit-exact portable fallback, `floor`, `ceil`, `round` — on
  `core` alone, each held to `std`'s by `test_fmath.rs`). Its limb loops are asm on x86-64/AArch64
  with portable `#[cfg(not(miri))]` fallbacks: inc and dec one loop (`carry_asm`), add and sub one
  template an architecture (`aors_x86`, `aors_aarch`; 4 limbs a block; `add_asm`/`sub_asm` are
  `pub(crate)` for `mul.rs`'s `add_into`/`sub_into`), and the row kernels behind `Rows` (`mod.rs`,
  alongside `#![no_std]` `CPUID`+`XGETBV(0)` feature detection): `Base` (4-limb AArch64 asm
  `add_c`/`set_c`/`set_c_in_place`/`set2`/`set2_in_place`/`sub`/`set4`/`add4`/`diag`, 4-limb staged
  x86-64 non-ADX asm `add_c`/`set_c`/`set_c_in_place`/`sub`) and `Adx` (8-limb x86-64
  `mulx`/`adcx`/`adox` `add_c`/`set_c`/`set_c_in_place`/`sub` with 4-limb `sub` tail, 4-limb
  `set2`/`set2_in_place`, `set4`/`add4`, and `diag`; `double_add_sqr_diag` the Rust default).
  Schoolbook, the high and middle products, Knuth's division, `add_mul`/`sub_mul`/`mul_set` and
  the tuner run them (in `mul.rs` until 2026-12-07).
- **`mod.rs`** — `CapacityError`, `Rows` trait + `rows_dispatch!`, `#![no_std]` x86-64 CPUID/XGETBV
  feature detection, `THREAD_FLAGS`, `DynScratch`/`StaticScratch` (`MaybeUninit<u64>`), FFT/NTT
  tuning helpers, and inline `pub mod net` (pure `core`, available in both `std` and `no_std`:
  runtime dispatch network — `plog2`, `octave`, fused-ReLU SIMD `logits` with register-resident
  AArch64 NEON / x86-64 AVX2+FMA / SSE2 4-wide paths, and `pick` over one hidden ReLU layer,
  picking the greatest logit among allowed algorithms so any finite weights are valid). Used by
  all 12 dynamic and static dispatchers (`mul_pick`, `mul_static_pick`, `mid_pick`,
  `mid_static_pick`, `bnm1_pick`, `batch_pick`, `batch_static_pick`, `div_pick`, `bz_top_pick`,
  `series.pick_net`, `rect_len`, `ln_pick`).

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
3. **A fit is accepted at a held-out relative rms ≤ 5% at the thorough level** (historical rule
   for fitted equations; no fitted-equation sections remain since 2026-12-15), on the shapes its
   equation is read for, and a form that meets it there is final. Quick and normal fit fewer
   shapes and aren't the standard. Effort goes into more shapes scattered over the area, not
   tighter samples. A term that solves negative is dropped, not a rejection.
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

- Verify with the debug suite. `cargo test --release` fails 4 `should_panic` tests by design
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
  the suite under the schema's defaults (a worktree without the presets: `docs/tests.md`). A count-style test pins what it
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
- Products and squares haven't been swept with worst-case operands on the 2^19-digit FFT transform;
  AVX2 is unmeasured for FFT soundness on a real CPU (the batch alone has been swept under
  Rosetta's AVX2: `docs/fft_precision.md`).
- **Karatsuba cuts an unbalanced product by its own recursion since 2026-12-04** (the user's
  rewrite of `karatsuba_core`: a split at ⌊l/2⌋, a Karatsuba level from s = half + 2, the long
  side alone cut under it; `chunking_karatsuba` is gone). Retuned on AArch64 in `presets/aarch64.toml`
  and `presets/x86_64.toml`. An
  unbalanced product's scratch is about s·log2(l/s) + 2s (chunking's about 4s).
  **`karatsuba_mul` has no scratch-short fallback since 2026-12-07**, and since 2026-12-08 its
  sizing bounds the need under every valid `mul.kara` (it reads no table: every product of
  s ≥ 4 taken as Karatsuba), so only a static entry's operands past N panic there.
  `docs/mul.md`, "Karatsuba"; `docs/tuning_implementation.md`, "Karatsuba's unbalanced products
  by its own recursion", "Karatsuba's scratch sizing", "Karatsuba's scratch-short fallback
  removed" and "Karatsuba's scratch sized for every table". The square
  (`karatsuba_sqr_core`) takes the product's balanced split since 2026-12-07 ("Karatsuba's
  square in line with the product").
- **Audit implementation, NN dispatchers, & `presets/aarch64.toml` thorough tune
  (2026-12-15 to 2026-12-21)**:
  `bigbits-fft` (`043f171`, removing `rustfft`), upgraded `bigbits-ntt` (`e9df366`, with opt-in `gpu`),
  static `no_std` FFT, Toom-3 dispatch, all 12 NN dispatchers (`mul_pick`, `mul_static_pick`,
  `mid_pick`, `mid_static_pick`, `bnm1_pick`, `batch_pick` 4-way, `batch_static_pick`, `bz_top_pick`,
  `div_pick`, `series.pick_net`, `rect_len`, `ln_pick`) with `MulEq`/`DivEq` purged, plus Waves 1–4
  soundness (`MaybeUninit<u64>` scratch, Miri & portable fallbacks, `SlotPool`, Rayon-safe `consts`)
  and algorithmic optimizations are live (`base` v5, `fft` v1, `ntt` v2, `mul` v23, `mul_floors` v1,
  `batch` v11, `div` v12, `div_small` v1, `sqrt` v2, `consts` v3, `theta` v4, `exp` v5, `ln` v9,
  `ln_pick` v1).
  On 2026-12-21 `presets/aarch64.toml` was thoroughly retuned on the M1 (`cpu,exact`, 2h 06m 07s +
  3m 51s cool `ln_pick` rerun; 0/26 dropped, 0 rejected/noisy fits, 0 edges, 0.085% unsettled sweep
  samples, 0 `status` warnings; `cargo tune check`: `0.8613 [0.8581, 0.8644]` vs defaults; all 12
  `src/tuning/*_net.in` defaults synced; 9/12 NNs accepted, `rect_len` 1.52%/1.68%,
  `series.pick_net` 0.36%/1.53%, and `ln_pick` 0.54%/1.20% user-approved under Rule 4). Grand
  end-to-end `tuning_bias --compare` (`2f859fa` vs `893a8af`, 300 workloads): **`0.9187` (−8.13%)
  pooled / `0.9197` (−8.03%) 1-thread** (`docs/tuning_implementation.md`).
- **Remaining dispatch & x86 notes**:
  - `batch_mul_dyn` still spends ~0.13 µs under its floors (`batch.terms_to`, `batch.sparse_to`)
    and 0.3–0.5 µs past them (`cargo tune dispatch` does not check it), and `batch_pick.net` is
    only trained on the callers' form sets.
  - Non-net scalar/table schema defaults in `src/tuning/schema.rs` (used where a target has no
    preset) remain the older defaults while the 12 `*_net.in` defaults carry the 2026-12-21 M1
    `cpu,exact` weights.
  - A network asked past the sizes it was timed at may name any engine it is allowed. The static
    products' and middle products' may name a transform alone from `mul::STATIC_TRANSFORMS_FROM`
    (2048 limbs) up (the user, 2026-12-22); the dynamic ones are timed past the FFT's reach.
  - Where `mul.kara` says schoolbook the product network is not asked, so a long-by-short product
    never weighs the FFT: on the i7 short sides of 48 to 114 limbs lose up to 2.1 times
    (`docs/tuning_implementation.md`, "What is left", item 21; the fix proposed there waits on the user).
  - No fitted-equation sections remain (`MulEq`, `DivEq`, `fit.rs`, and `series`/`batch` equations
    are all purged and replaced by measured tables and the 12 NN dispatchers).
- Wave 4A (2026-12-21) resolved the batch-caller regressions previously listed in
  `docs/tuning_implementation.md`, "What is left", items 5, 16, 18, and 19 (`e`–`i`): short-`x`
  rect rounds are gated back to `rect_step` (`p <= 1003 && p - z0 < p / 3`), the AGM's first step
  is gated by `ln.dyn_agm_first_batch`, theta's batched levels are gated by `theta.dyn_levels_limbs`
  with 1-thread `Auto` taking `SERIAL`, and `exp`'s parallel chunk width is split behind
  `exp.dyn_chunk_par_min_bits`.
- On a frame past the batch's floor dynamic theta's and rect's last bits follow the pool: a
  window's low bits are the engine's the dispatcher picks, which reads the thread count
  (`docs/trans.md`, `docs/series.md`).
- `ln_dyn` dispatches between the argument-reduced series and the theta–AGM logarithm through
  neural network `ln_pick.net` (section `ln_pick`, `(10, 24, 4)` over size, octave, `lead`,
  cancellation, estimated work, and pool-gated thread count; exact powers of two and `lead >= P/3`
  stay on Series). When AGM is picked, it selects `ln.dyn_agm_par_terms` where `theta_dyn` runs
  its parallel plan (`threads > 1` and `agm_g + 1 >= theta.dyn_par_limbs`) and `ln.dyn_agm_terms`
  otherwise (`docs/ln_agm.md`, `docs/nn_dispatch.md`). `ln_static` keeps its single-thread
  `ln_agm_serial` (`ln.static_agm_limbs`) rule.
- **`presets/x86_64.toml` is the i7-8750H's thorough tune of 2026-12-22** (`cpu,exact`, 2h 38m, Turbo
  Boost off; 0/26 dropped, 0.7% unsettled sweep samples, 11/12 networks accepted, `rect_len`
  1.78%/1.45% user-approved under Rule 4; `cargo tune check`: `0.8499 [0.8463, 0.8535]` vs defaults). The branch
  against `2f859fa` on the i7, 300 workloads: **`0.801` pooled / `0.814` 1-thread**. Before a tune or
  a timing there, see that the desktop is idle: a stuck `cosmic-workspaces` spoiled the first tune
  (58% unsettled). `docs/tuning_implementation.md`, "The x86 preset".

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
