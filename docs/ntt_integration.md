# The NTT crate in BigBits: what is still open

Written 2026-12-03, on the user's word, to come back to after the static half is `no_std`. It
lists every problem met moving BigBits onto `bigbits-ntt`'s plans (`mul.md`, "The NTT"; the
dated record is `tuning_implementation.md`, "The NTT crate's second API"), with where it sits,
what would settle it, and what the `no_std` work does to it. Nothing here is being built
unless it says so.

**The static half is `no_std` since the same day** (`parallel.md`, "Without std"), so each
*After `no_std`* note below now says what is.

Where the two stand (updated 2026-12-15): BigBits pins `e9df366`, which resolves the major API
gaps listed below (`min_preset_pool_from`, `MAX_SIGNED_BITS32`, `MAX_LEN64`, `spectrum_len32`,
tighter 13-row `Product` guard lines, and `wgpu` GPU plans for `Product`, `SpectrumPlan`, and
`Convolution`). BigBits depends on `bigbits-ntt` with `default-features = false`, turns on
`bigbits-ntt/std` with its own `std`, and turns on `bigbits-ntt/wgpu` with its opt-in `gpu`
feature (`gpu = ["std", "bigbits-ntt/wgpu"]`, off by default).

## GPU acceleration (`--features gpu`)

When built with `--features gpu`:
- **Products and squares (`mul_dyn`, `sqr_dyn`, `ntt_entry_dyn`, `ntt_sqr_entry_dyn`)**: controlled
  by `Tuning::device_from` (plus `device_group`, `device_wide`, `device_native64`) inside
  `bigbits_ntt::Product`. If no GPU adapter is available or the plan returns `NttError::Device`,
  `Product` / BigBits silently retries on CPU (`utils::NttKnobs::cpu_only`).
- **Spectrum & cyclic plans (`ntt_mid_mul_dyn`, `ntt_batch_mul_dyn`, `ntt_sqr_mod_bnm1_dyn`)**:
  gated by `ntt.device_spec_from` (points threshold). Above the threshold, BigBits attempts
  `SpectrumPlan::gpu32`/`gpu64` (middle products and batches) or `Convolution::gpu32`/`gpu64`
  (cyclic squares mod B^m − 1), silently falling back to the CPU plan on `Err(_)` (including
  headless / no-adapter systems).
- **Section `ntt` v2 (`utils::NttKnobs`)**: exposes 15 knobs (`threads`, `load_top_from`,
  `pool_from`, `pool_from64`, `split_from`, `cut_light_num`, `cut_light_den`, `chunk_from`, `wide`,
  `trip`, plus the 5 GPU knobs `device_from`, `device_group`, `device_wide`, `device_native64`,
  `device_spec_from`). In non-GPU builds the GPU knobs stay at defaults and are never passed to
  `Product` or `SpectrumPlan`. Tuning with GPU uses `cargo tune-gpu tune ntt`.

## Settled

| Problem | How |
|---|---|
| `Product::mul` wanted exactly la + lb limbs, so an exactly sized BigBits output cost la + lb spare limbs, a copy, and a row of N in every static frame | The crate (`ce3e1e2`): `out` of at least a + b − 1 limbs, the top limb returned, or written with zeros after it into a longer one. The glue hands its output straight on (`ntt_product`), and `NttScratch<N>` is 16 N + 512 limbs on x86-64 where it was 17 N + 513 |
| The crate could not build without `std`: rayon a hard dependency; the twiddle caches (`RwLock`, `BTreeMap`, `Arc`) named by the lent path's table macros, by `cache()` on both prime traits and by `Tables64::leaves`; a `thread_local!` (`LEAF_ROOTS`) in the 60-bit path; `is_x86_feature_detected!`; `String` and `std::io::Error` in `NttError` and `Spectrum`; the root | The crate (`ce3e1e2`): a `std` feature. Without it rayon is gone and `join` runs in turn, the caches and the plans on them are not there, the lanes are found by CPUID and XGETBV from `core::arch`, `NttError` has no `Device` or `Io` |
| A static sizing call made a cache-backed plan only to read a length (`Product::new(..).scratch_len()`, `SpectrumPlan::cpu32(..).spectrum_len()`) | BigBits (2026-12-03) and crate `e9df366` (2026-12-15): `SpectrumPlan::spectrum_len32`, `MAX_SIGNED_BITS32`, `MAX_LEN64`, `Tuning::min_preset_pool_from()`, and tighter 13-row `Product` lines (`NttScratch<N>` = 13 N + 160 on x86-64 / 13 N + 128 on AArch64) are now exported directly |
| The pool's floor swept as the other gates are (back to back) came out too low | `sweep::roof_sweep_whole`: both readings, the pool awake and asleep, as the crate settles its own |
| Cyclic squares mod B^m − 1 had no NTT path past the FFT limit | `ntt_sqr_mod_bnm1_dyn` now uses `bigbits_ntt::Convolution` (`Shape::Cyclic`, CPU and optional `gpu32`/`gpu64`), dispatched alongside `SqrFold` and `fft_sqr_mod_bnm1_dyn` by `bnm1_pick.net` |
| Static/dynamic dispatchers still used old `MulEq` / cutoffs tuned on the first NTT | Replaced (2026-12-15) by NN dispatchers (`mul_pick`, `mul_static_pick`, `mid_pick`, `mid_static_pick`, `bnm1_pick`, `batch_pick` 4-way, `batch_static_pick`) |

## Open in the crate's API

Each is something BigBits works around today. None blocks.

1. **No pool floor that does not depend on the pool's width.** Whether a call can reach the pool
   is only answerable after asking rayon its width, which starts the pool. BigBits scans the
   preset rows in a `const` (`utils::NTT_POOL_LEAST`, `ntt_calm`). A public least floor would
   replace the scan. *After `no_std`:* static entries never ask; the dynamic ones still do.
2. **A hand-off a call from outside the pool.** A middle product is four calls on a spectrum
   plan and a batch more; each past the floor would be handed to the pool by itself, so BigBits
   enters once (`utils::on_pool`). *After `no_std`:* dynamic only.
3. **A spectrum's calls are counted one at a time against `pool_from`, a convolution's three
   transforms together.** So the same middle product reaches the pool at a third of the length
   as a `Convolution` (see "The middle product on the pool").
4. **No exported constants for a tier's reach** (the lengths each takes, 2^177). BigBits mirrors
   them under tests (`NTT_BATCH_MAX_SIZE`, `NTT_COEF_ROOM`,
   `test_ntt_batch_max_size_is_the_crates`).
5. **No `spectrum_len32(len, bound)` beside `table_len32`.** A static caller must know a
   spectrum's words before it has a plan. BigBits takes them as half the table's words,
   the crate's documented relation, asserts it against the plan made, and holds it by a test
   (`test_ntt_spectrum_words_are_the_plans`).
6. **Exact table sizing plans twice** (`table_len`, then `new_in`).
7. **Presets are a row a pool width; BigBits' knobs are one value each.** Hence `ntt.threads`:
   the pool's four fields hold only on a pool of the width they were swept at.
8. **Setters clamp where BigBits' schema rejects.** The ranges are mirrored in the schema and
   held by `test_ntt_knob_ranges_are_the_crates_clamps`.
9. **The twiddle cache is the process's and is never freed** (the first NTT's was a thread's).
10. **Stack inside a call, beyond what is lent:** `Twist32` about 8.5 KB, `Twist64` about
    17 KB, the CRT's block of `[[u32; 1024]; K]`. Nothing on a desktop thread; a number a
    caller on a small stack would want in the crate's docs.
11. **The crate's docs name the wrong state of BigBits**: `docs/plans/bigbits.md` says it is
    pinned to `fe508c3` and does not build against the crate.
12. **Not run on a target with no operating system** (the crate's own README says so):
    `x86_64-unknown-none` has no SSE unless the build turns it on. BigBits' static kernels
    need SSE2 there too and say so in a `compile_error!`; neither crate has been built for
    such a target.

## Open on BigBits' side

1. **Static frames are larger than the first NTT's.** Five or six primes are held at once where
   three were held in turn. Stacks at N = 8192, x86-64 (`scratch.md`, "Stack depth"; the
   middle column as first measured, the last after the spare row went and by that section's
   probe):

   | Entry | First NTT | The crate's plans | Now |
   |---|---|---|---|
   | `ntt_entry_static`, `ntt_sqr_entry_static` | 12.2 N | 18.7 N | 16.6 N |
   | `ntt_mid_mul_static` | 8.2 N | 20.1 N | 19.0 N |
   | `ntt_batch_mul_static<N, 2, 3>` | 27.1 N | 29.2 N | 28.0 N |
   | `mul_static` | 14.2 N | 20.7 N | 18.6 N |

   *After `no_std`:* it matters more: a static entry's whole depth is on its caller's stack,
   and a caller with no threads has only that one.
2. **Everything tuned through the first NTT is stale** until the retune at the end: `mul`'s
   static NTT cutoffs and the FFT/NTT boundary's prices, `mul.ntt_mid`, `batch.static_ntt`,
   division's static NTT knobs, the tables and networks over shapes that reach the NTT, and
   the batch pick network's thread-count input. The static cutoffs were measured on an NTT
   about a fifth as fast, so they very likely send to it too late. *After `no_std`:* the
   static ones are stale a second way, measured with a pooled NTT and forked series that
   static entries no longer have (`tuning_implementation.md`, "Static code without std").
3. **A batch scaled between 2^176 and 2^186 goes term by term** where it ran on the NTT
   (`NTT_COEF_ROOM` 2^48 from 2^58: the crate's primes hold 2^177 either side).
4. **A static plan is made a call.** The crate's plans now take every pair of lengths their
   tables hold (`takes`), so one plan made for N limbs could serve a whole division or series.
   Not built: it needs a place to keep the plan across calls.
5. **Static entries take the 30-bit tier only** (`cpu32_in`); an `Err` goes to schoolbook or
   term by term.
6. **A static middle product takes the NTT only where its tables and spectra fit N**
   (`static_mid_ntt_lens`: short operands to about 0.73 N), schoolbook past it.

## The middle product on the pool

The user's question of 2026-12-03 ("can't the middle product be done using a correctly sized
cyclic convolution?"), measured and not built. The spectrum plan the middle product runs on is
a cyclic convolution already (each prime wraps at its own size of at least 2 s + 1). The
crate's `Convolution` on `Shape::Cyclic { n }`, n = `cyclic_len32(2 s + 1)`, gives the same
band in one call (the same limbs at 22 lengths).

| | Spectrum plan (as built) | Cyclic `Convolution` |
|---|---|---|
| One thread | the reference | 5 to 12% slower; 25 to 35% at s = 100, 200, 400 (it takes the least length the primes share, where the plan's primes take their cheapest each) |
| Memory | 24 to 29 words a limb of s | 27 to 31 (all n coefficients come back, where the plan brings s + 2) |
| 12 threads, s = 3,500 to 8,192 | stays on one thread (its calls are counted alone) | 2.5 to 3.7 times as fast |
| 12 threads, s = 12,000 to 30,000 | | 10 to 30% faster |
| 12 threads, s = 65,536 and 131,072 | | 5 to 9% slower |

Three ways on were put to the user: (1) count the spectrum route as three transforms in BigBits
(a floor a third as high, the two forwards side by side; measured 1.9 to 3 times as fast as
now at s = 3,500 to 8,192); (2) the cyclic `Convolution`; (3) a band on the crate's
`Convolution`, which would be both.

*After `no_std`:* the question is nearly moot. The lengths where it matters were a static
entry's (`mul.ntt_mid`, 672 limbs and up), and static entries stop using the pool. A dynamic
middle product takes the NTT only from `FFT_MID_16BIT_CUTOFF` (65,533 limbs), where the three
are within 10% of each other.

## Found on the way, left as it is

- **The NTT middle product counts column n − 2's carry twice** (in the two coefficients read
  below the band, and in `middle_correction`): up to n − 1 units of limb 1 above
  `mid_mul_buf`'s. Inside the n + 2 units its callers allow, and the first NTT's did the same.
- **`div_dyn` and `div_rem_dyn 1000/60` read 1.10 to 1.15 slower** against the tree before the
  move, on both pairs of builds, and `120/60` 1.06 to 1.08. No source on a division's path
  changed. Not explained, not profiled.
- **The gate reads the item after a newly pooled one slow** (`hi_mul_dyn 20` 1.28 to 2.10 after
  `sqr_static<8192> 4000`): the pool's threads are still winding down. A property of the gate's
  order, not of those entries. *After `no_std`:* a static item no longer pools, so the two
  cases seen go; a dynamic one can still show it.

## Not checked

- Anything on the M1 or under Rosetta (a cross-compiled `cargo check` for AArch64 only).
- The 60-bit primes past a forced `wide`: no test can time a product that takes them by itself.
- Any tune of section `ntt` past the quick level; three quick tunes on the i7, in use, were not
  kept.
- A target with no operating system, for either crate. BigBits' build without `std` is held on
  x86-64 Linux (built, and `tests/no_std.rs` run against it) and cross-checked for AArch64
  Linux (`cargo check`).
