# Scratch memory

Both scratch systems are in `src/utils/mod.rs`. Neither hands out zeroed memory, so every kernel
that takes scratch writes a limb before it reads it.

## `DynScratch` (the dynamic path)

With the `std` feature only: static code names it nowhere. A thread-local pool of `PoolBuf`
(`Vec<MaybeUninit<u64>>` paired with a high-water `init_len: usize`). `DynScratch::acquire()` pops
one (or starts an empty one), `acquire_for(n)` pops the best-fit pooled buffer of capacity `>= n`
(falling back to the largest pooled buffer or fresh allocation), and its `Drop` clears the logical
length (`buf.clear()`, preserving `init_len`) and pushes it back (safely ignoring TLS teardown
via `try_with`). Two families of safe getters share the pool:

- **Uninitialized (`get_uninit(n)`, `get_splits_uninit([a, b, …])`, `get_split_vec_uninit(sizes)`)**:
  hands out `&mut [MaybeUninit<u64>]` from spare capacity and resets `init_len = 0` (since the
  caller may write uninitialized bytes). Callers initialize via `init_zero`, `init_fill`,
  `init_copy`, or explicit writes + `assume_init_mut` / `assume_init_ref`.
- **Initialized-unspecified (`get_init(n)`, `get_splits_init([a, b, …])`, `get_split_vec_init(sizes)`)**:
  hands out `&mut [u64]` with unspecified contents (`OPT-MOD-03`). In release builds, a warm
  request with `n <= init_len` runs in **O(1) with zero memory writes**; growing beyond `init_len`
  zero-initializes only `[init_len..n]` and advances `init_len = n`. Under `debug_assertions`,
  every `get_init` request is poisoned identically to `get_uninit` so no caller can depend on
  residual zeros or prior contents.

Named `ScratchGuard` until 2026-11-17; migrated from raw uninitialized `&mut [u64]` to sound
`MaybeUninit<u64>` (`BUG-MOD-04`) and high-water `init_len` (`OPT-MOD-03`) in December 2026,
verified under Miri Stacked & Tree Borrows.

## `StaticScratch<N, K, E, C>` (the static path)

C·K·N + E limbs of uninitialised storage in the frame that declares the guard. K and C default to
1 and E to 0.

```rust
let mut scratch = StaticScratch::<N, 2, 3>::new();        // 2N + 3 limbs, untouched
let [work, err] = scratch.get_splits_uninit([len, len + 1]);
```

- **The guard is the storage.** A slice it hands out borrows it, so it lives no longer than the
  guard, and the guard has no `Drop`: the frame frees the limbs. Declare it in the function whose
  frame should hold them. A function that would otherwise be inlined into a caller holding its own
  guards keeps `#[inline(never)]` (`ntt_static`, `ntt_mid_static`, `hi_mul_shifted`, the series
  leaves, `ntt_batch_static`).
- **`get_uninit(n)`, `get_splits_uninit([…])`, `rows_uninit()`** mirror `DynScratch`, so a static
  function reads like its dynamic twin. `rows_uninit()` is K buffers of N limbs. Each call hands
  out `&mut [MaybeUninit<u64>]`; nothing survives from one call to the next.
- **Getters are safe.** Because they return `&mut [MaybeUninit<u64>]`, callers initialize elements
  with `init_zero`, `init_fill`, `init_copy`, or write every element before calling
  `assume_init_mut` / `assume_init_ref`. A request past `LEN` panics in every build (it would be
  out of bounds).
- **K, E and C are literals, constants or bare const parameters.** Stable Rust has no
  `{ 2 * N }`. `[[u64; N]; K]` is contiguous, and `repr(C)` puts the E-limb tail straight after
  it, which is where the multiples and the few limbs past N come from. There is no N / 2: take a
  prefix, which costs nothing, since unused limbs are never touched.
- **A count that is a product of two parameters is C copies of the K rows**
  (`[[[u64; N]; K]; C]`, as contiguous as one array): `<N, I, 0, 2>` is 2·I·N limbs in a function
  generic over I, where `{ 2 * I }` can't be written. `get_uninit` and `get_splits_uninit` hand out
  limbs across the copies; `rows_uninit()` is the first K rows.
- **Cost.** A call pays for the limbs it writes, not for N. What remains is the frame's stack
  probe, one store a page. `new()` returns an associated constant: an array-repeat of
  `MaybeUninit::uninit()` is written element by element in unoptimized builds, five times slower
  than the zeroing it replaces.
- **Uninit static node storage & zero-copy out-slices.** Static binary-splitting nodes
  (`StaticPQ<N>`, `StaticR<N>`, `StaticHyperCtx<N>` in `series.rs`, `OPT-SERIES-05`) store
  `[MaybeUninit<u64>; N]` with prefix-only initialization (`0..len`) and manual `Clone`/`Debug`,
  avoiding full `[0; N]` zero-fills on every tree level. Similarly, `ln2_static_sum` /
  `pi_static_sum` (`OPT-CONSTS-04`) and `exp_chunk_static` / `ln_chunk_static` (`OPT-TRANS-04`)
  write directly into caller-provided `StaticScratch` out-slices instead of returning `[u64; N]` by
  value. Public number types (`UBitIntStatic<N>`, `BitIntStatic<N>`) stay `[u64; N]`.

### Zero-reliant code

A static function that replaced `[0; N]` gets no zeros. Size its buffers as the dynamic twin does
and fill where the twin fills. The fills that the zeroed arrays used to supply:

| Function | Buffer | Why it must start at zero |
|---|---|---|
| `powi_static_entry` | `tmp` | lengths are read from the top nonzero limb |
| `nr_quo_est_static` | `x` | the reciprocal is refined in place from its top |
| `nr_rcp_attempt_static` | `work` | as above |
| `hi_mul_guarded_static` | `low`, when a split half is empty | the cross terms add into it |
| `exp_static_entry` | `a` above the top series | the chunks combine into the whole frame |
| `ln_static_entry` | `acc` | the chunks add into it |
| `theta_static_at` | the two sums | terms add into them |
| `ln2_static_sum` | `buf` | the shares add into it |

### The debug fill

Under `debug_assertions` every `get_uninit` and `get_init` request (both `StaticScratch` and
`DynScratch`) is filled with a pattern (`static_scratch_poison` swaps it; the default
`0x5CA7_C4ED_5CA7_C4ED` is neither 0 nor all ones), with zero overhead in release builds, so code
that counted on zeros fails the debug suite the same way on every run instead of passing whenever
the stack or pool happened to hold zeros. `test_static_scratch.rs` runs every static entry under
four patterns and requires identical output, which also catches a read that an approximate
result's error bound would hide. Removing any fill in the table above fails it.

The debug fill cannot see a read that never changes an output, while nightly Miri (under both
Stacked Borrows and Tree Borrows, via the `#[cfg(not(miri))]` portable fallbacks) checks slice
validity, aliasing, and uninitialized reads directly across `StaticScratch`, `DynScratch`,
`StaticPQ`/`StaticR`/`StaticHyperCtx`, and the small-input scratch paths.

### Guard sizes

| Site | Guard | Why it holds |
|---|---|---|
| `karatsuba_entry_static` | `<N, 2>` | `find_karatsuba_scratch` bounds the need under every valid table (since 2026-12-08) and asks under 2N for a product that fits N, capped at the guard; `karatsuba_mul` has no fallback since 2026-12-07 and panics where scratch runs short, which within contract nothing reaches |
| `toom_3_entry_static` | `<N, 2>` | `find_toom_3_scratch_at(l, s, leaf.max(5))` (`OPT-MUL-08`), about 1.25N for a balanced product that fits N (a level's 5k + 4 and its parts'); `test_static_toom_3_guard_holds_every_product` holds every product that fits N under 2N. No fallback: the sizing reads every shape a level's products can take |
| `toom_3_sqr_entry_static` | `<N, 2>` | `find_toom_3_sqr_scratch`: a level's 4k + 2 and the most its five squares ask; `test_static_toom_3_guard_holds_every_product` holds every square that fits N under 2N at N of 513 to 16,600. No fallback |
| `karatsuba_sqr_entry_static` | `<N, 1, 192>` | N plus about three limbs a level; schoolbook past it |
| `ntt_static` (products and squares) | `NttScratch<N>`: 13 N + 160 limbs on x86-64, 13 N + 128 on AArch64 (via `Product::TABLE_SLOPE`/`SCRATCH_SLOPE` in `bigbits-ntt` `e9df366`) | the NTT crate's proved lines cover both twiddle tables and scratch for any `la + lb <= N + 1`. `test_static_ntt_guards_hold_every_product` asks its plans at every length to N |
| `fft_static` (products and squares) | `FftScratch<N>`: sized from `bigbits_fft::Product::TABLE_SLOPE`/`SCRATCH_SLOPE` + extras | pure-`core` stack tables and scratch for `bigbits_fft::Product::new_in`; `test_static_fft_guards_hold_every_product` verifies every shape |
| `fft_mid_static` | `FftMidScratch<N>`: sized from `bigbits_fft::limb::SpectrumPlan` lines | pure-`core` stack tables, two spectra, and scratch for `fft_mid_mul_static`; falls back to `ntt_mid_mul_static` / `mid_mul_buf` past reach or capacity |
| `fft_batch_static` | `<N, I>`, `FftBatchTables<N>`, `I + 1` of `FftBatchSpectrum<N>`, `<N, 2>` | pure-`core` stack tables and spectra for `fft_batch_mul_static<N>` via `bigbits_fft::limb::SpectrumPlan::new_in` |
| `ntt_mid_static` | `NttMidScratch<N>`: 18 N + 648 limbs on x86-64, 18 N + 392 on AArch64 | the tables, two spectra and the band of a plan of N + 8 coefficients by the lines (`SpectrumPlan::TABLE_SLOPE32`, `SPECTRUM_SLOPE32`): a short operand of N / 2 + 3 limbs. Longer ones run while the plan's own lengths fit (`static_mid_ntt_lens`, to about 0.73 N), schoolbook past that |
| `bz_div_core_static` | `<N, 1>`, `<N, 2>` or `<N, 4>` | by shape, each in its own frame (`bz_div_core_on`): dlen limbs of 2/1 scratch; with the padded top block 4·dlen, which fits 2N to a divisor of N / 2 limbs and 4N past it |
| `nr_quo_est_static` | `<N, 6, 64>` | the dynamic twin's eleven buffers: at most 12h + 38 limbs with 2h + 1 ≤ N |
| `nr_rcp_attempt_static` | `<N, 4, 16>` | work N + 2, the divisor window N + 3, two bands capped at N, the seed |
| `rect_static_m` (`rect_static_k`) | `<N, K>` (`K ∈ {4, 8, 16}`) and `<N, 3>` | `rect_static_m` dispatches to `#[inline(never)] rect_static_k<N, K, S>` (`OPT-SERIES-08`), shrinking stack frames by 63% (`K = 4`) and 42% (`K = 8`) when `m < RECT_MAX_M` (16), plus Horner's three buffers |
| `theta_static_at` | `<N, THETA_STATIC_SLOTS>` and `<N, 3>` | the plan's slots, and the two sums with a temporary |
| `ntt_batch_static` (I inputs, O outputs) | `<N, I>`, `NttBatchTables<N>` (8 N + 248 on x86-64, 8 N + 120 on AArch64), I + 1 of `NttBatchSpectrum<N>` (4 N + 124, 4 N + 60), `<N, 3>` and `<N, 2>` | the shifted operands' copies; the plan's twiddle tables and a spectrum by the crate's lines for a span within N, a spectrum an input and one for an output's terms; an output's coefficients; and the working sum (an output and four limbs). `test_static_batch_guards_hold_every_span` asks the plans at every span within N |
| `batch_terms_static` | `<N>` | a product that no output takes whole |

Everything else is one N-limb row for each array it replaced.

**Rows by a count that is a parameter.** The static batch's copies number its inputs, so that
guard takes I as K (`StaticScratch<N, I>`, `rows_uninit()`), which a bare const parameter can be. Its
spectra number them too, each longer than a row: they are an array of I guards
(`[NttBatchSpectrum<N>; I]`). Until 2026-12-03 they were C copies of the K rows, which nothing
uses now; the parameter stays on the guard. (The batch wrapped a transform past N inside N
until the guard had C: `mul.md`, "The NTT engines".)

**A route's guards stay out of its dispatcher's frame.** `batch_mul_static` goes term by term
under its cutoff, and with the NTT batch inlined into it every such call probed that route's
(I + 4·O + 2)·N limbs: a², a b, b² of 40 limbs at N = 4200 took 0.89 of that time once
`ntt_batch_static` had a frame of its own (its frame is (5·I + 17)·N limbs since 2026-12-03).

**Pick K by shape where the largest shape is rare.** A guard's frame is its full K·N + E limbs
whatever the request, so a function that needs 4N for one shape and N for the rest holds 4N on
every call. `bz_div_core_static` dispatches to a `#[inline(never)]` body generic over K instead,
so a division with no padded top block holds N limbs there and only a long divisor's holds 4N.

### Stack depth

**A static entry's whole depth is on the stack it is called on.** Nothing runs on a helper
thread (`parallel.md`, "Without std"; until 2026-12-03 exp's and ln's chunks, theta's ops and
the constants' shares each had a thread and a stack of their own), so what an entry takes is
part of its contract for a caller that sets its own stacks: a target with no operating system,
or a thread spawned with a size.

The stack each entry takes in buffers of N limbs, as a multiple of N limbs (8 N bytes).
x86-64, a release build under the crate's profile (fat LTO), measured 2026-12-03: the entry
runs on a fresh thread of a 3 GiB stack, and the deepest page of that stack the kernel then
holds (`mincore`) is where it reached. Checked against real overflows twice: `mul_static` at
N = 8192 reads 1.22 MB, runs on a stack of 1.24 MB and overflows on 1.20; the batch reads 1.84,
runs on 1.88 and overflows on 1.80. The probe is not in the tree. Operands: products of N / 2
by N / 2 limbs; a middle product's short operand N / 2; `hi_mul_static` N by N into N; the
batch a², a b, b² of N / 2 limbs; N / (N / 2) divisions; a reciprocal of N limbs to N; a root
of N limbs; the series, exp and ln to N − 8 limbs; theta, the AGM and the constants to N − 4.

| Entry | N = 1100 | 4200 | 8192 | 16600 |
|---|---|---|---|---|
| `karatsuba_entry_static` | 1.9 | 2.1 | 2.0 | 2.0 |
| `mul_static` | 1.9 | 2.1 | 18.6 | 18.3 |
| `sqr_static` | 0.9 | 1.0 | 17.6 | 17.3 |
| `ntt_entry_static`, `ntt_sqr_entry_static` | 20.0 | 17.1 | 16.6 | 16.3 |
| `ntt_mid_mul_static` | 25.6 | 20.0 | 19.0 | 18.5 |
| `mid_mul_static` | 0 | 20.0 | 19.0 | 18.5 |
| `hi_mul_static` | 4.2 | 4.0 | 20.6 | 20.3 |
| `batch_mul_static<N, 2, 3>` | 3.3 | 29.0 | 28.1 | 27.5 |
| `ntt_batch_mul_static<N, 2, 3>` | 34.4 | 29.0 | 28.0 | 27.5 |
| `div_static` | 10.7 | 6.1 | 28.1 | 29.3 |
| `div_rem_static` | 4.2 | 4.0 | 28.1 | 29.3 |
| `div_prepared_static`, BZ | 6.1 | 6.1 | 6.0 | 22.3 |
| `div_rem_prepared_static`, BZ | 4.2 | 4.0 | 4.0 | 20.3 |
| `div_prepared_static`, `div_rem_prepared_static`, NR | 10.7 | 29.0 | 28.1 | 29.3 |
| `rcp_static` | 8.4 | 24.0 | 23.0 | 24.3 |
| `sqrt_static` | 5.1 | 5.0 | 5.0 | 27.5 |
| `series_eval_static`, Hyper (`Exp`, a 3-limb x) | 12.1 | 12.1 | 86.0 | 95.0 |
| `series_eval_static`, BBP (`ATanh`) | 4.2 | 29.9 | 36.0 | 42.0 |
| `theta_static<N, 6>` | 15.4 | 15.1 | 31.6 | 31.3 |
| `agm_static` | 15.8 | 31.0 | 33.1 | 34.3 |
| `ln_agm_static_at<N, 6>` (N / 2 − 16 limbs) | 20.0 | 77.0 | 86.1 | 104.0 |
| `ln2_static` | 36.8 | 49.0 | 55.0 | 61.0 |
| `pi_static` | 64.2 | 91.1 | 100.1 | 109.0 |
| `exp_static` | 79.1 | 96.9 | 106.1 | 115.0 |
| `ln_static` | 81.9 | 100.0 | 109.1 | 118.0 |

- **What a caller provides.** For exp and ln about 120 N limbs, a kilobyte a limb of N: 0.72 MB
  at N = 1100, 3.4 MB at 4200, 7.2 MB at 8192, 15.7 MB at 16600. For π and ln 2 past their
  tables 110 N and 61 N. For everything else 35 N. A main thread's usual 8 MiB holds every
  entry to N = 8192; a spawned thread's default 2 MiB holds exp and ln to about N = 2500 and
  the products, divisions and roots to about N = 8192 (the batch at N = 8192 has 0.25 MB to
  spare).
- **Where a row jumps, an inner product took the NTT**, whose guard is 16 N limbs
  (`mul_static` between 4200 and 8192; BZ and the root past 8192; the Hyper series, whose
  merges' high products split, between 4200 and 8192). The rows follow the tuning for that
  reason: these are the schema's defaults.
- **A deeper tree, not a wider frame, is what grows with N** in the series, exp, ln and the
  constants: a static node is a value of two or three N-limb arrays, and a tree holds one for
  each level above the leaf it is on.
- **Debug builds take two to three times as much**: exp and ln 198 N and 209 N at N = 1100
  (1.74 and 1.84 MB, inside a test thread's 2 MiB by a quarter of a megabyte) and 245 N and
  255 N at 4200 (8.2 and 8.6 MB, past a main thread's 8 MiB); `pi_static` 170 N and 241 N; an
  NTT product 53 N at 1100 and 26 N at 4200. The suite's large static tests run on a thread
  with a stack of their own for that reason (`tests/no_std.rs`'s `on_stack`).
- **N = 16600.** `exp_static` at 16592 limbs, `ln_static_at` and `ln_agm_static_at::<16600, 6>`
  at 16384 take 15.3, 15.7 and 15.0 MB, and run on a stack that holds them. They overflowed
  the forks' worker stacks before (`CLAUDE.md`'s known issue until 2026-12-03, never
  investigated): the need is the caller's to meet now.

Before these: uninitialised scratch (2026-11-17) took 1 N to 4 N off each entry against zeroed
`[u64; N]` arrays, and the NTT crate's plans (2026-12-03) put a product's frame at 16 N limbs
where the first NTT's two came to 8 N, and a middle product's at 18 N: the crate holds five or
six primes' tables and residues at once, where each of the three 63-bit primes was held in
turn. At N = 8192 a product read 12.2 N on the first NTT and a middle product 8.2 N.

### What the guard did not lift

A static entry still assumes operands and outputs of at most N limbs, because the entries it calls
do: `foo::<N>` can't call `bar::<{ N + 3 }>`. So these stay as they were:

- `CapacityError` minimums (`exp`, `ln`, the constants: N ≥ out.len() + 3 or 4).
- `hi_mul_guarded_static`'s and `hi_sqr_guarded_static`'s split sub-products for a window whose core
  product passes N.
- `nr_rcp_attempt_static`'s cap of its error bands at N: they are `hi_mul_static`'s operands.
- `ratio_to_fraction_static`'s reciprocal in place of a 2·len-limb numerator.
- A middle product whose short operand passes about N / 2: its transforms need 2s + 1 coefficients a
  prime, so `ntt_mid_mul_static` takes schoolbook there. Division never asks for one.
