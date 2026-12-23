# Fixed bugs: root causes and regression tests

Kept because most of these returned **silently wrong results**, not panics, passed the whole random
suite, and are easy to reintroduce with a plausible-looking change. The common lesson: random
operands almost never reach a carry, zero or boundary case (probability about 2^-64 per
sub-product). Test near any of this code with structured operands (zero halves, powers of two,
all-ones runs, sparse divisors) against an independent oracle: schoolbook `mul_buf` or forced Knuth,
never `mul_dyn`.

## Multiplication

**`karatsuba_core`'s cross-term offset (wrong products).** `karatsuba_mul(a1, b1, z2)` returns the
product limb at index `z2.len()`, but the cross-term correction subtracted it at
`cross[buf_len(z2)..]`, which is lower whenever z2's top limb is zero. Triggers: both operands with
an all-zero low half from 19 limbs, and structured operands whose sub-products land a zero top limb
deep in the recursion. Tests: `test_karatsuba_core_overflow_offset_zero_top`,
`test_karatsuba_structured_operands`, `test_mul_structured_operand_fuzz` (limbs biased to zeros and
powers of two: 571 bad products in 6000 trials with the old offset).

**`karatsuba_entry_dyn`'s chunking panic, and what fixing it exposed.** `chunking_karatsuba`'s last
chunk can be up to 2s − 2 limbs, on the exact Chunking/Recurse boundary, where `karatsuba_core`
needed an output of 3·half + 1 limbs for its cross term. Now it adds the part of the cross term that
fits and folds the rest into the overflow limb. The fix exposed a latent second bug:
`karatsuba_mul`'s `Prim`/`Prim2` arms multiplied the *full* `out` slice, so a wider `out` fed stale
scratch into the product (silent corruption). They truncate to `long.len()` now. Tests:
`test_karatsuba_entry_unbalanced`, `test_karatsuba_core_recurse_boundary_sizing`,
`test_karatsuba_entry_unbalanced_random_sweep`,
`test_karatsuba_mul_prim_dispatch_ignores_stale_out_tail`. Verified first with an independent Python
differential-fuzz model: worth doing again for any change near this buffer arithmetic. Since
2026-12-04 there is neither a chunking kernel nor the fold: the core splits at ⌊l/2⌋, the
recursion cuts an unbalanced product, and the one shape whose cross term has no room
(s = ⌊l/2⌋ + 1) is cut at s (`karatsuba_split`; `docs/mul.md`, "Karatsuba"). The boundary's test
is `test_karatsuba_split_boundary_shapes`, which replaced
`test_karatsuba_core_recurse_boundary_sizing`.

**High products truncating without guard limbs (`rcp_*` breaking its < B contract from R = 727).**
Above the partial cutoff `hi_mul_*`/`hi_sqr_*` truncated each operand to exactly `out.len()` limbs;
the dropped partial products are worth up to about 2B ulps, the whole low limb. A Newton step
squares its input error, so one untruncated step injected about B ulps that grew 1 → 2 → 4 → 8 limbs
and outran the two guard limbs. Fixed with `HI_MUL_GUARD_LIMBS` = 2, the guard terms added by linear
passes. The old test tolerated a fully wrong low limb, which is how it slipped through. Tests:
`test_nr_reciprocal_high_precision_regressions`,
`test_nr_reciprocal_static_high_precision_regressions`,
`test_hi_mul_truncation_error_is_a_few_ulps`, `test_hi_mul_guard_terms_match_exact_window`.

**`hi_mul_static` panicking at `out.len() == N` with two N-limb operands, N even.** The split
path's l1·s0 cross term needed N + 1 limbs. Its top limb is now added into `out` separately, and the
guard clamp lost a term that had left `out.len() = N − 1` with no guard at all. Test:
`test_hi_mul_static_near_capacity` (exact windows at N − 1 and N).

**NTT middle products with limb 1 off by about 2^60.** `ntt_mid_accumulate_scaled` reads two
coefficients below the band, and each prime's transform was sized for 2n − 1 coefficients, which
wraps the product's top columns onto exactly those two. Where 2n − 1 was an NTT size for some primes
and not others (81, 125, 243, 375, 405, 625, 1125, 1215) the CRT combined residues that disagreed.
Transforms are sized for 2n + 1 now (`mid_ntt_size`; since 2026-12-03 one plan of 2n + 1
coefficients on every prime of the NTT crate's, `mid_ntt_len`, where sizes cannot differ a
prime). Test: `test_ntt_mid_mul_exact_size_transform`.

**The 16-bit FFT wrong inside its old bounds.** Precision, not arithmetic: `fft_precision.md`. Tests:
`test_fft_fold_check_catches_wrong_results`, `test_fft_checked_entries_stop_past_their_limits`,
`test_fft_residue_check_catches_wrong_results`, `test_dyn_dispatch_exact_around_fft_limits`,
`test_sqr_mod_bnm1_large_against_full_square`.

**`powi_dyn_entry`.** Exponent 0 indexed an empty output (`powi_sz` returned (0, 0); now (1, 1)).
Exponent 1 and others were wrong because bit 0 of `reverse_pow(pow)` was always 1; it is rebuilt
from the exponent's rest-bits under a sentinel, which flipped the parity check that picks the
starting buffer. The two changes only work together. Test:
`test_powi_dyn_entry_small_exponents_exhaustive`.

**`hi_sqr_buf(&[], ..)`** underflowed; it has `hi_mul_buf`'s empty-input guard now.

**`hi_mul_buf` SIMD strip truncation reaching 3 ulps (`hi_*_strips` reaching 2 ulps).** `hi_mul_buf`'s
strip path truncated both operands to `w + 1` limbs (one guard limb below the window) and
`define_strip_entries!` skipped `a` down to `w + 1` limbs (`d.saturating_sub(bl)`). Dropping both
low tails loses up to `2 - 2/B` units of `out[0]`, and the strip engine's low-digit cutoff drops
another `~2^-9` (`fma48`) or `~2^-28` (`avx2_28`/`neon28`), pushing `floor(exact) - floor(got)` to
3 ulps on crafted saturated operands (`A = B^(w+2) - 1 - 3B^2`, `B_num = B^(w+2) - 1 - B^w`,
reproduced on `avx2_28` at `w = 16`), violating the `<= 2` ulp check in `assert_hi_window_ulps` and
`schoolbook_profile.rs`. Fixed by keeping `w + HI_MUL_GUARD_LIMBS` (`w + 2`) limbs in `hi_mul_buf`,
changing `hi_*_strips` to `d.saturating_sub(bl + 1)`, and sizing `HI_DIG` for `max_s + w_limbs + 1`
limbs, holding every `hi_mul` path to `<= 1` ulp. Test:
`test_hi_mul_strips_two_sided_truncation_bound`.

## Division

**NR quotient one too small on an exact division.** `nr_refine_quo`'s error band used the raw top
window of d, so the middle product's dropped carry was scaled by B/(d's top limb); at an odd
quotient width the band's base lines up with the guard limb the `Exact` verdict trusts. Fixed by
forming the band from the normalized windows of d·2^sh and n·2^sh. `div_rem` was unaffected. Test:
`test_nr_exact_division_small_top_divisor` (divisor top limbs 1 to 2^20 at odd quotient widths).

**NR quotient one too large, and `div_rem` returning q·d + r ≠ n.** Both in how `nr_refine_quo`
applies its correction c. For err > 0 the floor of y − c is y − ⌈c⌉, but it subtracted ⌊c⌋: a true
quotient with an all-ones run just below the cut was wrong 73–88% of the time from 4 limbs. For
err < 0, subtracting x_norm's top limbs could leave a tiny positive c whose negation was nearly all
ones; `nr_rem_finish` reads only the low limbs, so it could accept that when d has zero limbs.
Fixed by reading c's sign after the subtraction and `dec_buf` on the positive branch. A structured
differential fuzz against forced Knuth gave 7646 wrong results in 40000 shapes before, none in
400000 after. Tests: `test_nr_quotient_floor_when_estimate_rounds_up`,
`test_nr_rem_scaled_multiple_of_sparse_divisor`.

## Series

**Static `bin_split` nodes panicking at large leaf cutoffs.** Static merges drop low limbs, but
leaves build some products exactly into `[u64; N]`, so a leaf whose range was too large for N
overflowed: whether a cutoff worked depended on N, the leaf's position and the series, though every
cutoff is mathematically valid. Each static leaf now checks a conservative bit-length bound
(`prod_fits`) and splits at its midpoint when it fails. This is invariant 1 of `tuning_system.md` in
its original form. Tests: `test_static_large_leaf_regressions`, `test_static_nodes_any_cutoff`,
`test_static_leaf_size_sweep`, `test_static_bbp_shift_past_n`.

## Found by the random-knob test

`is_school_at`'s parabola cancelling for a large cutoff (a 3 × 3 product then recursed forever);
`rect_best` returning block length 0 when every prediction was infinite; `cache_par` overflowing;
debug builds' static split stacks overflowing on one-term leaves. Each is fixed, and each narrowed a
knob's valid range or a computation (`tuning_system.md`, "Validation").

**Karatsuba's scratch short under a valid `mul.kara` (a panic).** `find_karatsuba_scratch` read the
live table through a stand-in for a level's low and cross products; a table is non-monotone at its
boundary, so a product a limb smaller than the stand-in could be Karatsuba where the stand-in was
not. It covered the default table and the M1's, and once `karatsuba_mul` lost its scratch-short
fallback (2026-12-07) a random table panicked (`mid > len`, `rcp_static` at N = 1024 through
`hi_mul_static` and `mul_static`). Since 2026-12-08 the sizing reads no table: it bounds the need
with every product of s ≥ 4 Karatsuba, which bounds every table's, since a schoolbook product
asks nothing. Test: `test_karatsuba_scratch_covers_every_table`; `random_knobs` passes every
vector again.

## Soundness, UB, and correctness audit fixes (2026-12-19 to 2026-12-21)

**Uninitialized `&mut [u64]` scratch UB (`BUG-MOD-04`, `BUG-MUL-05`, `BUG-SQRT-01`).** Both
`StaticScratch` and `DynScratch` previously cast uninitialized `MaybeUninit<u64>` backing storage
directly to `&mut [u64]` before initialization (instant UB under Rust's validity invariant), and
`mul::strips` held uninitialized `&mut [u64]` scratch. Fixed by migrating `StaticScratch` and
`DynScratch` to safe `get_uninit`/`get_splits_uninit` returning `&mut [MaybeUninit<u64>]`, adding
high-water `init_len` tracking for O(1) warm `DynScratch::get_init`/`get_splits_init`
(`OPT-MOD-03`), converting `DynBackend::with_stage` in `sqrt.rs` to CPS so both splits stay live
across recursive child stages (`BUG-SQRT-01`), and keeping all strip/mul scratch initialized before
forming `&mut [u64]`. Verified under Miri Stacked & Tree Borrows (`test_static_scratch.rs`,
`test_sound_scratch_small_mul_sqr_hi_mid_powi_miri`, `test_sqrt_nested_wrapped_stages_soundness`).

**`SlotPool` aliasing UB and eager rayon wakeup in `theta_dyn` (`BUG-TRANS-01`, `BUG-TRANS-02`).**
`Job::run` in `theta_flow_dyn` called `pool.get()` (`&mut [u64]`) for read-only operands, creating
aliasing `&mut` slices whenever sibling jobs read the same operand concurrently or a square had
`o.a == o.b`, and `SlotPool` had no lifetime tie to `buf`. Fixed with `SlotPool<'a>` holding
`base: *mut u64` + `PhantomData<&'a mut [u64]>`, shared `get_ref -> &[u64]` for operands,
exclusive `get -> &mut [u64]` for the output slot, and skipping operand reads for `v == 0`.
`theta_dyn` now queries `pool_width()` lazily only past `theta.dyn_par_limbs`. Tests:
`test_slot_pool_barrier_concurrent_aliasing_and_reuse`, `test_theta_slot_pool_miri_t0_t1_t4`,
`tests/theta_serial_no_pool.rs`.

**`mod.rs`, portable fallbacks, and `fmath::powf` (`BUG-MOD-01..03`, `BUG-UTILS-01..02`).**
Hardened `net::pick` (`K = 1`, all-false panic, NaN/Inf logits), made `DynScratch::drop` safe
during TLS teardown via `try_with`, completed `#[cfg(feature = "std")]` fencing, gated all inline
asm/SIMD with `#[cfg(not(miri))]` plus pure-Rust portable fallbacks (`wasm32-wasip1
--no-default-features` compiles cleanly), and fixed `fmath::powf(±0.0, NaN)` returning `+inf`
instead of `NaN`. Tests: `test_net_pick_nan_and_inf_handling`,
`test_dyn_scratch_drop_during_tls_teardown_no_panic`, `test_add_sub_carry_asm_portable_parity`,
`test_fmath_powf_special_cases`.

**Multiplication & division edge cases and pool-proxy alignment (`BUG-MUL-01..05`,
`BUG-DIV-01..04`).** Fixed exact limb boundary sizing in `powi_sz`, added release-safe shape
bounds checks on `mul_elem`/`mid_mul_*`/`mul`/`sqr` and static capacity debug assertions, handled
product overflow limbs in `nr_exact_correction` when overestimated `q` makes `d * q >= B^(n.len())`,
clamped zero inputs in `div_net_inputs`, and aligned all six `*_net_pool` proxies (`mul`, `mid`,
`bnm1`, `batch`, `div`, `bz_top`) to share the live engines' exact argument helpers. Tests:
`test_powi_sz_exact_limb_boundaries`, `test_mid_mul_entries_reject_invalid_shapes_in_release`,
`test_nr_exact_correction_handles_product_overflow_limb`, `test_div_net_inputs_zero_guard`,
`test_all_net_pool_helpers_match_engine_arguments`.

**Series static merges, `ratio_to_fraction`, and midpoint overflow (`BUG-SERIES-01..05`).** Fixed
signed `StaticNodeEngel` merges when a right child cancels to `p_len == 0` with large `ep`; fixed
truncation wrap in `ratio_to_fraction_{dyn,static}` (also resolving the old `ln_dyn_at` near-1
`"finalize expects S < 1"` debug assertion); fixed Hyper zero-`r` leaf panics in `hi_mul_shifted`;
prevented `shift` overflow in `StaticNodeBBP::leaf` / `est_limbs`; and replaced `(a + b) / 2` with
overflow-free midpoint arithmetic in `bin_split_tree_at` for indices `>= 2^63`. Tests:
`test_bug_series_01_static_engel_merge_zero_r_large_ep` through
`test_bug_series_05_bin_split_midpoint_overflow`, `test_adversarial_ln_dyn_at_near_one`.

**Constant cache deadlock on the pool (`BUG-CONSTS-07`, 2026-12-22).** The single-flight gate of
`BUG-CONSTS-01` let a rayon worker wait for a build in progress. A worker building ln 2 or pi waits
at a `join` and steals other tasks; when it stole another request past the 1024-limb table for the
same constant, that request waited for the build suspended under it on the same stack, for ever.
Parallel `ln2_dyn`, `pi_dyn`, `exp_dyn` and `ln_dyn` past 1024 limbs hung in 17 of 60 stress runs on
the i7. A pool worker no longer waits: it builds a private copy, and a build that starts under
another on one stack runs on a pool of one thread (`run_build`). Plain threads still share one
build. Test: `test_cached_request_stolen_by_its_own_builder_no_deadlock`, which hangs on the old
gate.

**Constant caches concurrency, unwind safety, and bounds (`BUG-CONSTS-01..06`).** Fixed duplicate
builds and panic state corruption in `cached` via a `Mutex`/`Condvar` build gate (its rayon side
replaced by `BUG-CONSTS-07` above) and the unwind-safe `BuildGuard`; added `bin_split_extend`
precondition assertions, `shifted` negative/overflow checks, `Pi::p`/`pi_end` `u128` overflow bounds,
and reused nonzero buffer / zero-len / shrink guards; kept serial `pi_dyn` off rayon. Tests:
`test_cached_rayon_workers_and_external_thread_no_deadlock`,
`test_cached_unwind_preserves_unmodified_nodes`, `test_pi_end_overflow_panics`,
`tests/pi_serial_no_pool.rs`.

**Tuner, resolver, CLI, and `cargo-bigbits` hardening (`BUG-TUNING-01..14`).** Hardened
`cargo-bigbits` harness manifest/array-table/multiline-patch/lockfile handling; enforced strict
CLI flag parsing (rejecting unknown options and `--threads 0`); aligned `Shape::{decide_net,
rect_net_len}` calm-pool gating (`SERIES_NET_POOL_FROM = 128`); validated `Follows` range overflow,
table implicit-first-interval eligibility, and O(last) `row_index` bounds; switched `Snapshot`
comparison to slice contents; populated `[meta]` and propagated I/O errors in `out::set_in_section`
and `council::Saved::load`; and fixed `check_items` exactness hashing (`sqrt_only`/`sqrt_approx`
excluding unspecified `x`) plus static NN gate coverage. Tests: `test_tuner_cli_strict_parser_and_threads_zero`,
`test_bug_tuning_04_series_and_rect_calm_pool_gating`, `test_council_replay_and_resume_hardening`,
`tests/cargo_bigbits.rs`.
