# The test suite (`src/tests/`)

What each file covers and which oracle it trusts. Tests are included from `lib.rs` under
`#[cfg(all(test, feature = "std"))]` (the unit suite names the dynamic family throughout, so it
is the build with `std`'s; what a build without it has is held by `tests/no_std.rs`, below); `test_div_nr.rs` is included from `div.rs` for private access (check that a
`#[path]`-included file still compiles after a large refactor: it was once orphaned for a week).

## Running

```bash
cargo test --lib                                   # debug; about 2 minutes
cargo test --lib --features tune                   # adds the tuner's tests and the random-knob test
cargo test --lib --features fft-verify-120 test_fft # probabilistic FFT verification tier (40..200)
cargo test --lib --features gpu test_ntt_gpu       # opt-in GPU NTT paths & silent CPU fallback
cargo test test_mul                                # one module
cargo test test_utils::test_trim_lz_empty          # one test
cargo test --target x86_64-apple-darwin --lib      # the x86 build and its preset, on a Mac (Rosetta)
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin --lib   # the same, with AVX2
cargo test --test threads --test one_thread        # set_threads: tests/, a process for each mode
cargo test --test static_no_pool                   # no static entry starts the pool
cargo test --test pi_serial_no_pool --test theta_serial_no_pool  # serial dynamic pi/theta stay off pool
cargo test --test cargo_bigbits                    # Phase 3 `cargo-bigbits` driver end-to-end tests
cargo test --bin cargo-bigbits --no-default-features  # pure-std driver unit tests
scripts/no_std.sh [--release]                      # the build without std and tests/no_std.rs on both builds
cargo no-std                                       # tests/no_std.rs against the build without std alone
```

- **Verify in debug, never `--release`**: 4 `should_panic` tests in `test_mul` expect
  `debug_assert!` messages that release compiles out, so a release run looks like a regression.
- `test_ntt_sqr_entry_dyn_parallel_branch` was a known flake under full-suite parallelism on the
  first NTT, its cause never found. It runs on the NTT crate's plans since 2026-12-03 and has not
  failed in the full-suite runs since, which are too few to say it is gone: rerun it alone
  before suspecting a diff.
- Tests read accessors, never literal knob values: a preset moves every boundary. Find a boundary
  with the dispatcher's own predicate (`is_school`, `dyn_div_alg`).
- A preset is in force for every native run, the M1's or the i7's, so a test that depends on tuned
  values passes here and fails on a machine with no preset. After adding a test that reads live
  knobs, and before a handoff, run the suite under the schema's defaults, in a worktree with the
  presets taken out (Rosetta did this until x86-64 had a preset, 2026-12-22):

  ```bash
  git worktree add --detach ../bigbits-defaults && cd ../bigbits-defaults
  rm presets/*.toml && cargo test --lib && cargo test --lib --features tune
  cd - && git worktree remove --force ../bigbits-defaults
  ```
- Rosetta hides AVX unless `ROSETTA_ADVERTISE_AVX=1` is set; with it, `is_x86_feature_detected!`
  reports avx, avx2, fma and bmi2 (never adx), so the second Rosetta line runs the `*_x86` AVX2
  kernels and rustfft's AVX path, which the first never reaches. To know a path ran, break it and
  see the test fail with the variable and pass without. Its rounding is Rosetta's, not shown to be
  a real CPU's, and its timings mean nothing.
- `--features _fft_cutoffs` adds the long FFT soundness test (128 worst-case operands per shape).

## Oracles

Big-number oracles use schoolbook `mul_buf` (`mul_ref`), never `mul_dyn`, and forced Knuth for
division. Shared helpers in `tests/mod.rs`: `rand_vec`, `rand_nonzero_vec`, `to_u128`,
`structured_vec` (limbs biased to zeros, ones and powers of two), `fft_worst_operand` (balanced
worst-case kinds), `mul_ref`, `verify_divmod`, `exact_fraction` (a dynamic node's exact P/Q),
`SCRATCH_POISON_LOCK` (held by a test that swaps the static scratch's debug fill).

Each section has a `random_knob_check` that the random-knob test runs under every knob vector
(`SECTION_CHECKS`); see `tuning_system.md`, "Validation".

## Files

**`test_utils.rs`** — every buffer helper, `utils.rs`'s and the ones only `mul.rs` uses that live
there (`add_into`, `sub_into`, the split helpers and Toom-3's limb kernels, since 2026-12-07)
(`trim_lz`, `add_buf`, `sub_buf`, `cmp_buf`, shifts, `shifted`, `bit_len`/`bits`, `mul_u64`, `mul_set`, `split_buf`,
and `split_buf_mut` against slicing by their sizes; `add_buf` and `sub_buf` against
a limb loop at every length to 40, so each head of the asm's 4-limb blocks (both architectures)
under up to nine blocks, lhs up to two limbs longer, with carries and borrows that run the whole
length (`test_add_buf_sub_buf_every_length`); `add_into` and `sub_into` against a copy then
`add_buf` / `sub_buf`, with y shorter and carries past its end; `add_rsh1`, `sub_rsh1` and
`rsub_rsh1` against `add_buf` / `sub_buf` then `shr_buf` at every length to 40, so
each remainder of the asm kernels' blocks (8 limbs on x86-64, 4 on AArch64) with up to four blocks;
`sub_twice` against a limb loop and `sub_mul(x, y, 2)` at every length to 40 (each head of the
asm's blocks, 4 limbs on AArch64 and 8 on x86-64), x up to three limbs longer, with guards (`test_sub_twice`); `inc_buf` and `dec_buf` stopping at each limb to 9, and carrying out), and
the residues mod B^m − 1 against division by the all-ones divisor. `test_plog2_and_octave`: a
network's two input functions (`utils::net` in `utils/mod.rs`) at known values, never falling, and within 0.0861
of log2. `test_net_logits_and_pick`: the run-time network against b2 + W2 relu(b1 + W1 x)
computed by hand from its flat weights; its pick the greatest logit among the allowed, under
every mask; a bias alone picks its algorithm where that may run and never where it may not; and
weights whose logits overflow still pick one that may run. `test_decode_x86_features_gates` tests the pure `#![no_std]` CPUID + XGETBV(0) decoder across
missing XSAVE/OSXSAVE, SGX-cleared XCR0, missing AVX2/FMA/AVX-512/IFMA/AVX-IFMA bits, and
leaf 7.1 `eax` gating. `test_adx_is_found_as_std_finds_it` (x86-64): verifies
`utils::adx_available`, `avx2_available`, `avx2_fma_available`, and `x86_features_on_cpu`
against `is_x86_feature_detected!`, which static code cannot name.
`test_rows_linear_kernels_against_u128_oracle`: tests `Rows::add_c`, `set_c`, `set2`, `sub`,
`set4`, and `add4` (on `Base`, and `Adx` where supported) at lengths `0..=33`, `47..=49`, `63..=65`,
`96`, `128`, `129` on structured, alternating, 8-limb block-boundary, all-ones, max-saturation
`set4`/`add4` (with poisoned output buffers for `set4`), exact-cancellation/`±1` borrow-ripple `sub`,
and random inputs with leading/trailing guard limbs and oversized `out` slices (`out.len() > l.len()`)
against a `u128` oracle.
`test_rows_inplace_aliasing_all_lengths`: tests `Rows::set_c_in_place` and `Rows::set2_in_place`
directly on `Base`, `PortableBase`, and (on x86-64) `Adx` across `0..=65, 96, 128, 129` with
surrounding guard limbs, independent of `k::base::prim_adx()`.

**`test_fmath.rs`** — the float functions static code uses in place of `std`'s
(`utils::utils::fmath` in `utils/utils.rs`), each against `std`'s: `trunc`, `floor`, `ceil` and `round` give its value
at halves, whole numbers, 2^52 and past it; `sqrt` its bits (it is correctly rounded) over
random mantissas, exact squares, the neighbours of squares and subnormals; `log2` a power of
two's exponent exactly, for every k from −1074 to 1023; **`log2` and `ln` under `std`'s by at
most 1.7e-5 and 1.2e-5 and over it by rounding alone** (the side a tail bound needs), never
falling over the integers to 3,000,000, and with no step an ulp either side of a power of
two; `exp2` (`powf`'s second half) exact at a whole t and within 1e-5 of the value, at a t
just under a whole number too; `powf` within 1.2e-5 |y| + 1e-5; over the models' ranges and
at the edges (0, 1, infinities, NaN). `test_mul`'s `test_dispatch_cost_helpers` holds
Karatsuba's cost forms under this power to the fitted equations' under `std`'s: within the
power's error, and the difference of two powers a few limbs apart within 0.5% (the error is
a smooth polynomial's, so it moves slowly with the argument).

**`test_bit_nums.rs`** — `test_static_display_is_the_decimal_digits`: `UBitIntStatic`'s and
`BitIntStatic`'s `Display` (on stack rows, no heap) against digits made by dividing the limbs
by 10, at N = 1, 2, 3, 71, 72 and 150 (each side of a 19-digit chunk and of the two rows'
room), with 10^19 and 10^38; plus unit tests for `bit_nums::traits::{signed_shl, signed_shr, lsb}`.
The static number types have no other unit test:
`tests/no_std.rs` holds the operators that work and names the ones that do not.

**`test_threads.rs`** — the pool's interface (`parallel.md`): `join` on one thread stays on its
caller, in order (a test thread is outside the pool, where rayon's own join would run both
branches on workers); `nested`'s truth table; `section` and `join` mark their branches and
restore the mark; a tree's parallel gate reads the mark (a node type that records where its
leaves ran).

**`tests/threads.rs`, `tests/one_thread.rs`** (outside `src/tests/`: `set_threads` fixes rayon's
global pool for a process, so each mode has a process and one test) — with three threads the
caller is the pool's thread 0, a second call reports the count in force, the member's top level
is a caller's (`in_section` false; a tree splits only with `par_work`), and the NTT against
schoolbook and exp's chunks against a one-thread pool give the same bits. With one thread a tree
free to split runs every leaf on the caller, and the sections whose gates don't read the thread
count (the NTT, the constants past their tables) are right in turn. In both modes the batch
engines (`batch_mul_dyn`, `fft_batch_mul`, `ntt_batch_mul_dyn`) give a², a b and b² by
schoolbook at 300 and 2,500 limbs, under their pool gates and past them, and a member is back
at its top level after each (`in_section` false).

**`tests/cargo_bigbits.rs`** (and unit tests in `src/bin/cargo-bigbits.rs`) — Phase 3 user-facing
tuning driver (`docs/tuning_system.md`, "Phase 3"). Unit tests cover the pure-`std` JSON parser,
comment-preserving `.cargo/config.toml` `[env]` upsert, `[profile.release]` extraction,
`.cargo/config.toml` target/`BIGBITS_TUNING` discovery, and feature forwarding. Integration tests
create temporary downstream Cargo workspaces (100% offline) to verify `init` creation/preservation/
updating, missing-`big_bits` diagnostics, cross-target refusal unless `--allow-cross`, `build.rs`
warning when `big_bits/tune` is enabled without `BIGBITS_TUNE_HARNESS=1` (and silence with it),
and a full downstream cycle (`status` with `fft-verify-120` auto-forwarding + `[profile.release]`
inheritance, `list fft`, `tune fft --level quick --no-gate`, `init`, clean `cargo check`, and
`--write-preset` refusal outside BigBits' own checkout).

**`tests/static_no_pool.rs`** (a process of its own, as above) — no static entry reaches rayon
in a build that has it. The large static entries run at the sizes their forks and pooled
transforms began at (products, squares, middle products and batches on the NTT, the three
forced NTT entries under a tuning with every floor at 0 on both tiers, division, the
reciprocal, the root, the series, exp, ln, the AGM logarithm, theta in each mode, the AGM, ln 2
and π past their tables), and the global pool can then still be built
(`ThreadPoolBuilder::build_global` fails once a pool exists, and one width asked would make
one). A second build must fail: the check's own check. Slipping one `ntt_tuning` call in fails
it.

**`tests/pi_serial_no_pool.rs`**, **`tests/theta_serial_no_pool.rs`** (each a process of its own,
`required-features = ["std"]`) — serial `pi_build` (below `consts.dyn_pi_par`) and non-threaded
or small `theta_dyn`/`theta_dyn_at` (plus calm `exp_dyn`, `ln_dyn`, `agm_dyn`) must leave rayon's
global pool unstarted so a subsequent `set_threads(2)` still succeeds.

**`tests/no_std.rs`** — the static family through public names alone, an ordinary test program
that `cargo test --no-default-features --test no_std` links against the crate built
`#![no_std]`, and the default features against the build with `std` (`scripts/no_std.sh` runs
both). Every body runs on a thread with a 512 MiB stack (`scratch.md`, "Stack depth"). Its
arithmetic is its own (schoolbook, add, subtract, shift, compare, a decimal reader), so no
oracle is the library's. Operands are dense, all ones, a power of two and limbs with runs of
zeros, each shape on all four.
- `exact_entries_are_exact_and_the_same_in_every_build`: `mul_static`, `sqr_static`, forced
  Karatsuba/Toom-3/`fft_entry_static`/`fft_sqr_entry_static`/`ntt_entry_static`/`ntt_sqr_entry_static`
  against schoolbook, into the least output (the top limb returned) and a
  limb more (stored), at N = 8192 from 1 by 1 to 4090 by 4090 limbs and at N = 407 and 23 (no
  transform's size), with `mul_static`'s tiers and `fft_mid_mul_static` / `fft_batch_mul_static` /
  `ntt_batch_mul_static` covered; `batch_mul_static` on three forms of four inputs
  (a product, a negated one, a shifted difference) against schoolbook, signs and all, at
  N = 23, 256, 407, 600 and 8192; `div_static`, `div_rem_static`, `hi_div_static` and the two
  prepared entries under each of Knuth, BZ and NR, one quotient and remainder with q d + r = n
  and r < d, at N = 64, 512 and 4096; the three roots (s² + r = X with r ≤ 2s; the root alone
  the same; the approximate one it or one more) from a 2-limb root to 1000 limbs, with the
  binomial and Zimmermann each seen by `sqrt`'s cutoffs; `powi_static_entry`; and the number
  types' sums, differences, quotients, powers, shifts, order and digits. Every limb written
  goes into one digest, **pinned** (`EXACT`): the same in both builds, on every target and
  under every tuning. `scripts/no_std.sh` also checks that `bigbits-fft` and `bigbits-ntt` are
  the only dependencies and compiles with `--no-default-features --features fft-verify-120`.
- `approximate_entries_hold_their_bounds`: the four high products within 4 units of the
  product's window, each side of the partial cutoffs and where the whole product fits;
  the two middle products from their band up, by at most what the columns under it carry
  (2n + 2 units of limb 1), each side of `mul.ntt_mid`; `rcp_static` and Newton's reciprocal
  within a limb of Knuth's; a series by every algorithm that can sum it within 4 units of the
  dispatcher's; e^(ln 2) = 2, ln(e^X) = X and ln 2 = the constant within 2^16 units, and the
  theta-AGM logarithm against the series'; theta at q = 2^−s, where every term is one bit,
  never above its truncated sum and within 2 units under; theta by each plan; the AGM against
  one step of its own recurrence taken in the test; the constants' first limbs, their tables
  (a pinned digest), a shorter read the table's top, and the sums past the tables the tables'
  continuation; and a request an N cannot hold refused with `out` untouched. Their digest is
  printed, not pinned (it follows the tuning: which tier ran), and the script requires the
  two builds to print the same one.
- `number_types_products_sums_and_parsing` is **ignored**: what `UBitIntStatic` and
  `BitIntStatic` get wrong today (`CLAUDE.md`, "Known issues"), written as the test they
  should pass.

**`test_static_scratch.rs`** — `StaticScratch` and what rests on it (`scratch.md`).
- *The guard:* its size and alignment, disjoint buffers in order (across the copies of its rows
  too, for a count that is a parameter), the panic past capacity, the debug fill.
- *Guard sizes:* the NTT's guards are the crate's lines, so the tests ask the crate's plans: at
  every pair of lengths a product of N limbs can have, down to N = 1 and under both tiers, the
  plan's tables and scratch are inside `NttScratch<N>`'s shares
  (`test_static_ntt_guards_hold_every_product`); every span within N has a 30-bit plan under the
  batch's widest bound whose tables and spectrum are inside the batch's
  (`test_static_batch_guards_hold_every_span`); Newton's middle products fit
  (`static_mid_ntt_lens`) and a short operand near N doesn't; `find_karatsuba_scratch` stays
  within 2N at the live table.
- *The entries the guards changed*, against schoolbook with random, structured and all-ones
  operands: static Karatsuba with scratch past N, the static NTT at products whose plans' points
  pass N, and `ntt_mid_mul_static` equal to `ntt_mid_mul_dyn` where its guard holds the plan and
  to `mid_mul_buf` past it.
- *Independence from the scratch's contents* (debug builds only): every static entry, forced
  algorithm and series evaluator runs under four fill patterns and must give identical output. No
  oracle: the test is that the patterns agree, so it covers approximate results limb for limb.
  Removing any of the eight fills listed in `scratch.md` fails it; `powi_static_entry`'s fails
  nothing else in the suite. The static batch is among them
  (`test_static_batches_ignore_scratch_contents`): its dispatcher sent to the NTT batch from any
  span and term by term, and the engine alone, at N = 600, 256, 23 and 407.

**`test_verify.rs`** (`tests/verify.rs`) — `Residues::of`/`of_with_top` against u128 Horner (every length to 40, and
around the four-lane path's 128-limb threshold with every leftover count); that
`verify_mul`/`verify_sqr` accept correct products and reject every single-bit flip of a small
product, ±2^(16k) coefficient errors alone, in pairs (including pairs one limb apart, which cancel
mod B − 1) and in clusters; `shl_limbs` and `shl_bits` against the shifted limbs.

**`test_batch.rs`** — the three batch engines against a schoolbook oracle kept in the test
(`mul_ref`, with shifts and separate positive and negative sums on plain vectors). `check` runs
`fft_batch_mul`, the term-by-term entry and, where the batch is sound, the raw FFT on poisoned
outputs; `check_at` does the same under a forced `BatchSplit`, since every split of the shifts must
give the same outputs. **Every case runs each dynamic engine twice, with none of its transforms
on the pool and with every one there** (`batch.fft_par` at its two ends and the NTT's tuning at
one thread and with its pool floor at 0, through `fft_batch_mul_at`, `fft_batch_mul_raw_par_at`,
`ntt_batch_mul_dyn_at` and the dispatcher's `BatchKnobs::par`): the outputs and routes must be
the same, and the raw FFT's roundings the same to the bit. Both end in `check_ntt`, so **every
case in the file also runs on both NTT engines**: `ntt_batch_mul_dyn_at`, with its route held to
its shape, on one thread, on the pool and on the 60-bit primes (`wide` at 0), which must agree,
and `ntt_batch_mul_static_at` at the least of nine Ns that holds the outputs (2, 5, 7, 23, 70,
127, 520, 1100, 4200), which must match the dynamic engine limb for limb. The static
engine runs on a thread with a 64 MB stack (`run_static_at`), which also checks that an error
leaves every output untouched.
- *Kernels (FFT):* unpack then repack is the identity times 2; unpack, a product a slot, repack is
  the square's own `sqr_recombine`; a digit shift's twiddle against the transform of the shifted
  digits; `fft_batch_twiddle` against `cis` and bit for bit across quarter turns; the SIMD kernels
  against their scalar loops at every tail length, shifted and scaled: NEON within a few ulps, AVX2
  exactly.
- *Arithmetic:* the raw batch exact and reading under the trigger at every odd part of the size set,
  on random, all-ones, structured and every worst-case kind; shifts by limbs, by odd and even digit
  counts, by leftover bits, over a base with a bit part, and outputs longer than the transform;
  negative results, an exact zero, near-total cancellation; zero, empty and untrimmed inputs, forms
  with no live term, one digit against many limbs.
- *Shifts:* the pre-shift solver on forms whose answer is known: 200 random forms with shifts from
  an exponent an input and one an output leave nothing to scale, including the pair of outputs
  that passing shifts from term to term gets wrong; squares an odd distance apart keep exactly one
  bit, on the lighter term; a² + 2⁹·b² takes the rounding that moves nothing down; forms at odds
  across outputs are exact whatever is left. Outputs moved down, at exactly `batch_out_lens` limbs.
  `test_batch_engines_on_the_pool_are_reentrant` starts 24 batches of about 600 limbs together
  from pool tasks, every transform a task, beside FFT products, ten times over: a thread waiting
  on its batch then runs another batch or another FFT, which panics if the batch still held the
  FFT's per-thread cache (checked by holding it on purpose: a round fails about one time in
  two). What each call must give is worked out first, one call at a time, against the oracle.
  An output's shift (`base`, `down`) on both engines' digits, under forced pre-shifts and under
  `Scaled`, against the rule written out with whole-number remainders
  (`test_batch_out_shift_is_the_cheapest_residue`: 3000 random forms with shifts either side of a
  digit, of a limb and of the most a move down takes, and at the top of a u64); the shape computes
  it by masks and costs a residue once. Debug builds also assert, inside the solver, each
  candidate's short score against its full one.
  The limb a pre-shift carries into is transformed (`test_batch_carried_limb_is_transformed`): a
  square of an input that carries takes 8l + 1 digits, which is a larger transform exactly where
  8l digits is one, on one input's, the other's, both, a lone top bit (shifted low limbs all
  zero), a top limb too small to carry, terms that subtract, and a carried limb under a term with
  digits of twiddle and bits of scale. The fold check on a pre-shifted operand with its carried
  limb, large enough to read past the trigger (45,000 limbs: on the M1 the two kinds read 0.26
  and 0.28, and one of them must pass 0.25). A 4096-limb batch with unaligned shifts
  that is past the bound with its bits as scale and inside it under the solver, by residues.
- *The bound:* its edge found with the predicate and both sides exact, with the bits left as scale
  (`BatchSplit::Scaled`); under the solver the same form's edge is two unscaled terms'; a² + 2b²
  at 21843; the transform's limit by shifting two digits 2^19 apart.
- *Checks:* a² − 2^r·b² on 256-limb worst cases, its bits left as scale, walks past the bound as r
  grows. While coefficients fit a double, every wrong raw output fails the fold check and each
  guard redoes it alone; past that a wrong output reads clean, which only the bound keeps out.
- *Routes:* a wrong output redone is still a right answer, so `check` asserts each output's
  `BatchRoute` from `fft_batch_mul_at`: `Fft` while sound (a right output is never redone), `Terms`
  otherwise, `FoldRedo`/`ResidueRedo` exactly where the raw output is wrong. The process-wide
  reroute counters can't pin this: other tests move them.
- *NTT shifts:* limb shifts at spans from one limb to a few hundred (the lengths the first
  NTT's radices were met at, kept), with 0 to 63 bits as scale (`Scaled`: up to 37 are inside
  the bound at these lengths and run, more go term by term) and under the solver, on all-ones
  operands;
  exponent-aligned forms leave nothing to scale mod 64 and are exact under any forced pre-shifts
  under a limb; squares an odd distance apart keep one bit; an output moved down 126 bits, and
  158, which is past what two spare limbs hold (a wrong working-sum length passes every other
  case); the carried limb, nearly a whole one, in the span at lengths where the plan's size is
  the same with it and where it grows.
- *The NTT's bound:* a² − 2^ρ·b² on 511 limbs of all ones is inside `NTT_COEF_ROOM` (2^48) at
  ρ = 39 and outside at 40, exact both sides and both signs, with coefficients within a part in
  500 of 2^176: the case a wrong sign pass over the 192-bit coefficients fails. A term weighs its
  shorter operand's limbs, and an output's terms add up. The room is held to the crate's:
  `NTT_BATCH_WIDEST` is `Bound::Signed(176)`, both tiers plan at 176 and 177 bits and refuse 178
  (`TooLarge`).
- *Transforms past N (static):* N = 23, 70, 127 and 4200 with spans to N, where the plan's
  points pass N and its tables and spectra sit in the guards' lines: a term at the transform's
  last points, one at its first, an input used twice, with and without bits. And each operand's
  carried limb in its transform with the output moved down 126 bits: on the transforms at
  N = 23, and term by term at N = 22, where the span is past N.
- *The NTT's largest batch:* `NTT_BATCH_MAX_SIZE` is the crate's reach, 135·2^41
  (`test_ntt_batch_max_size_is_the_crates`): the 60-bit primes have a plan's tables at exactly
  that under the widest bound and `TooLarge` a limb past it, and a span of it is sound where one
  limb more is not.
- *Static capacity:* an output a limb past N is `CapacityError { min_n }` with nothing written; one
  of exactly N limbs is computed; a batch whose coefficients span past N while its outputs fit goes
  term by term, as does N = 1.
- *The dispatchers:* every case in the file also runs through `batch_mul_dyn` (under the build's
  knobs, with its transforms free and with them past any price) and `batch_mul_static` (its NTT
  batch from any span and from none), all against the oracle and each other (`check_dispatch`).
  Components: two unrelated products are two singles; a single beside a shared group; a chain
  of outputs tied through inputs is one group; a zero input makes no term; a small group beside a
  large one keeps its own transform size. The pick at explicit networks (`batch_pick_at`,
  `test_batch_pick_and_its_shapes`), at sizes nothing is multiplied at: the FFT's shape while
  sound, the NTT's where only that is, term by term for a network that takes it. A merge of binary splitting as
  the batch takes it (`test_batch_merge_forms_match_the_oracle`: the series' own forms, P's two
  products fused and one shifted far past the other, beside Q and R): every engine and both
  dispatchers by the schoolbook oracle, at each sign of P's terms, shifts on each side of a
  digit and of a limb and far past the products, parts that are zero, all ones or a power of
  two, and a P that cancels to nothing or to one part's length.
  `test_batch_floored_is_the_floors_predicate`: `batch_floored` against `batch_terms_at` at the
  build's floors (a batch's price from lengths, `batch_forms_ns`, and its test went on
  2026-12-01 with rect's block length on a network). The products apart (`BatchPick::Apart`): the
  engine alone runs beside the others in every case the file's `check` helper takes (the same
  outputs as the fused FFT's, by its own route, with no transform on the pool and with every
  one there); `test_batch_pick_takes_products_apart` has the pick: apart for a merge's P with a
  term 300 limbs past the other, on a transform shorter than the fused one, on one thread and
  past the gate, with the route and the oracle's outputs through the dispatcher; for the same
  terms together on one no shorter; not for a batch with no sum; never under a window; and apart where three equal terms pass the
  FFT's bound in one output and each is within it alone. The floor
  (`test_batch_floor_is_its_predicate`): `batch_terms_at`, the pick at floors on either side of
  a batch's own length, the longest input a term reads and not an idle one, a batch of more
  terms than transforms priced under any floor, and the oracle's outputs under the floor and
  past it; and the second floor (`batch.sparse_to`), which two products with an operand in
  common go by, and a complex product doesn't. Term by term's direct write
  (`test_batch_terms_make_a_product_in_its_output`, on poisoned buffers by the oracle): a first
  term under a minus sign with the sum positive, negative and zero; a product two and three
  outputs have, at limb shifts and with bits; a first term with bits; buffers of
  `batch_tight_lens`, a limb short of a product whose top limb is zero, where the product goes
  by scratch; on each kind of operand, alone and through the dispatcher. The FFT batch's pool gate
  counts the points handed over (`batch_handed`, `fft_batch_par_at`, `BatchCounts` at a complex
  product). (The equations' counts and prices, and the pick by them, went with the batch's
  equations on 2026-12-01.) A refused FFT output is redone on the NTT (`NttRedo`). Route
  assertions pin the networks, never read the preset's.
- *Windows* (outputs shorter than `batch_out_lens`; `check_windows` runs the dispatcher under
  the build's knobs, with transforms free on the pool and off it, which must agree to the bit,
  and with them past any price, and `assert_window` holds each window to the oracle's top limbs
  within a unit, an output in full beside it exactly, and a window whose sign differs from the
  oracle's to zero). `test_batch_windows_match_the_oracle`: sums and differences, limb shifts
  and bits, a term far above the rest, on random, sparse, all-ones, lone-top-bit and worst-digit
  operands from 1 to 130 limbs, every output at 0, 1, 2, 3, half, the last three under full,
  full and past it, and each output in full beside the other's window; both the cut batch and
  term by term must have run over a thousand outputs. Singles
  (`test_batch_single_windows_are_high_products`): products and squares with shifts, schoolbook
  windows and guarded ones past `mul_floors.dyn_partial_mul` and `mul_floors.dyn_partial_sqr` (read live), all
  `Single`. The anchor (`test_batch_window_is_placed_by_lengths`): 5 × 7 in one limb is zero;
  inputs full to the top, with a top limb of 1 and with zero limbs on top have one
  `batch_out_lens` and the oracle's windows. The cut
  (`test_batch_windows_cut_each_input_once`): `BatchWindows`' cuts and bases, and its floors in
  the cut batch, written out for a complex product, an input two windows read cut once to the wider, an output in full
  keeping its inputs whole, a term under the floor dropped with its inputs, shifts moved by
  whole limbs. A cancelled sum (`test_batch_windows_of_a_cancelled_sum`): a c − b d equal to −a
  and to zero. The pick (`test_batch_pick_reads_the_cut_inputs`): the transform's digits are the
  cut inputs', the floor reads their lengths, and the route is the pick. The NTT (`test_batch_windows_on_the_ntt`): a form that leaves a term eight bits to
  scale, on the NTT at windows of 500 of its 1201 limbs and back on the FFT at 100. A wrong FFT
  (`test_batch_window_redone_after_a_wrong_fft`): `NttRedo` into a window's scratch. Term by
  term's counts, which the network reads (`test_batch_terms_counts`, `terms_counts_of`): a
  guarded product's guard limbs among the passes with bits and none for a product read whole or
  a schoolbook window; no pass for the output a product is made in, one over its limbs for every
  other use, and over what it reads for an output that reads from higher. Term by term from a floor, alone
  (`test_batch_terms_from_a_floor`, the entry the tuner times for a window's price,
  `batch_mul_terms_from_dyn`): each output's limbs from its floor up within two limbs of the
  oracle's and its limbs under the floor untouched, at floors that leave the products whole, read them as high products and drop a
  term, with an output from limb 0 beside another's floor, on each kind of operand.
  Twelve bugs planted in the windows' code (2026-11-18: the guard, a cut a limb too far, a
  term's sign and bits, the window's copy, base against floor, a use's skip, a high square's top
  limb, the anchor, a shift's limbs, term by term's price, the cut batch's base) each fail a
  test here.
- *Deliberate bugs (2026-11-16):* 29 planted in a scratch copy, in the twiddle, the scale, the
  signs, the bias, the unwrap (sign, cut, scale, slices; code removed 2026-11-19), the capacity checks, the weights, the
  working sum, the stripped limbs (code removed 2026-11-18) and the solver's inverse: every one
  fails a test here.
`test_batch_facts_are_the_pick` holds `batch_facts_at` (what the batch network's tuner trains on:
tests and tune builds only) to `batch_pick_at`: the network's pick from the facts' inputs is the
dispatcher's on six one-component form sets from 60 to 30,000 limbs, in full and under windows, at
the live knobs, with both floors at 0, and with forced networks (`forced_net`: every weight 0 but
the last biases, which `knobs(free)` sets); every way and the NTT's shape must be reached.

**`bigbits-ntt`'s own tests** (the NTT crate's repository: `cargo test` in its checkout, or
`cargo test --manifest-path ../bigbits-ntt/Cargo.toml` from here, which tests that checkout and
not the commit pinned here) — the crate on its own: its fields, its transforms, its CRT, its
plans against schoolbook and the lines its static callers size by. They are the crate's to
describe (its `README.md`). What BigBits tests is its entries on the crate, in `test_mul.rs`,
`test_batch.rs` and `test_static_scratch.rs`.

**`test_mul.rs`** — products, squares, high and middle products, dyn and static, against schoolbook;
boundary finders for algorithm transitions.
- *FFT machinery:* `find_fft_size` against a direct search; `fft_twidles` exact; `scale_and_round`
  bit for bit against its scalar path; `recombine`/`sqr_recombine` against their scalar loops
  (NEON within a few ulps, AVX2 exactly); `decompose`/`decompose_packed` against their operands'
  values and digit ranges.
- *FFT soundness:* the raw entries exact at every odd part of the size set (a wrong FFT in a checked
  entry just gets redone, so only raw entries test the arithmetic). The fold check on shapes whose
  raw transform is wrong for worst-case kinds, which on the M1 exist only past the limits (the
  98304-limb square, 98304 × 98304, the middle product at n = 98303, the cyclic square at
  m = 114688): the result must be exact, every wrong raw result must fail the fold check, and
  `fft_reroutes()` must grow. Also: a checked entry past its limit goes straight to the NTT; right
  results reading high keep the FFT's answer; the fold primes are prime, divide 2^(16N) − 1 and fit
  the kernel's bound; `fft_fold_agrees`'s two sparse blind spots are pinned. The residue test turns
  the fold check off and requires `fft_residue_reroutes()` to grow (it returns early in a release
  build without `FFT_RESIDUE_CHECK`).
- *Dispatch limits:* each dynamic entry runs a worst-case and a random operand at each limit and
  one past it.
- *Large static sizes* (`test_static_dispatch_takes_a_transform_at_large_sizes`): networks made to
  prefer each classical engine still name a transform from `STATIC_TRANSFORMS_FROM` up, for products,
  squares and middle products, and schoolbook below it and where N holds no transform.
- *The square's diagonal pass* (`test_rows_diag_carries_tails_and_guards`): `Rows::diag` for Base
  and (where the CPU has it) Adx, against plain `u128` arithmetic.
  - **Lengths:** 1 to 41 limbs, and 63 to 68 and 129, so every remainder of the four-limb block.
  - **out:** the off-diagonal half a square makes, or an arbitrary value whose total stays under
    B^(2n).
  - **x and out patterns:** all ones, zeros, powers of two, alternating, top bits set, and random,
    with bit 0 and 1.
  - **Guards:** limbs past out must not change.
  - **Faults it caught when planted in the ADX kernel:** the final OF fold dropped, and an `add`
    in place of the tail's `adcx`.
- *Schoolbook basecase extensions:*
  - `test_copy_free_thin_products_s1_s2`: copy-free `s = 1, 2` thin paths (`mul_dyn`, `mul_static`,
    `karatsuba_entry_dyn`) at lengths `1..=129` on all-ones, structured, and random operands into
    exact and wider dirty outputs against an independent 32-bit schoolbook oracle.
  - `test_mid_mul_buf_rows_matches_cols_bit_identically`: `mid_mul_buf_by_rows` vs `mid_mul_buf_cols`
    and an independent exact schoolbook middle-product oracle at `n = 1..=48, 63, 64, 65, 96` on
    all-ones, powers-of-two, zero, structured, and random operands (must be bit-identical).
  - `test_four_row_mul_and_doubled_sqr_exhaustive`: `mul_buf_by_four_rows`, `sqr_buf_doubled`
    (`n = 1..=64`), and tiny fixed `mul_buf` (`1..=4`) / `sqr_buf` (`1..=4`) paths into exact and
    dirty wider outputs against the independent 32-bit schoolbook oracle.
  - `test_simd_output_strips_exhaustive`: tests `mul::strips` directly against the independent 32-bit
    schoolbook oracle — AArch64 NEON 28-bit (`mul`, `sqr`, `mid`, `hi`, `hi_sqr`) on ARM64, and
    x86-64 AVX2 28-bit + AVX2+FMA 48-bit (`mul`, `sqr`, `mid`, `hi`, `hi_sqr`) on x86-64, covering
    all-`u64::MAX` headroom, `95..=98` / `111..=115` engine-cap and panel boundaries up to
    `231×112` / `235×114`, exact & dirty wide outputs, strict `<= 1` unit error bounds for
    `mid`/`hi`/`hi_sqr`, and all 4 IEEE 754 FP rounding modes plus FTZ+DAZ (via
    `stmxcsr`/`ldmxcsr`) on FMA 48-bit strips.
  - `test_mul_elem_col_dot_product_exhaustive`: tests `mul_elem` / `mul_col` (including the 8-limb
    dual-chain `mul_col_adx` path and `len % 8` tails) across lengths `1..=65, 96, 127..=129, 256`
    on zero, all-ones, alternating, and random operands with nonzero initial `(acc0, acc1, acc2)`
    carries against an exact `u128` oracle.
  - `test_hi_mul_strips_two_sided_truncation_bound`: adversarial saturated operands exercising
    `hi_mul_buf`'s two-sided `w + HI_MUL_GUARD_LIMBS` (`w + 2`) truncation and `hi_*_strips`'s
    internal `skip = d.saturating_sub(bl + 1)` across `w = 16..=112` (including `w == max_s`
    `HI_DIG` bounds), holding every strip engine to `<= 1` ulp.
  - `base_random_knob_check` (registered in `SECTION_CHECKS` as `"base"`): exercises live `base.*`
    knobs (`prim_adx`, `limb_adx`, `mid_row_min`, `four_row_max`, `sqr_doubled_max`,
    `simd_{mul,sqr,mid,hi}_min`, `x86_fma_strips`) across `mul_add_prim`, `mul_prim2`,
    `add_mul_limb`, `sub_mul_limb`, `mul_buf`, thin `mul_dyn`, `sqr_buf`, `mid_mul_buf`,
    `hi_mul_buf`, and `hi_sqr_buf` (including `112..=115` engine switches) against independent
    oracles.
- *Karatsuba's split* (`test_karatsuba_split_boundary_shapes`): every short length from two under
  half of the long side to three past it, on both parities, as the product itself and as what
  halving a longer one lands on, with all-ones and structured operands, into an exact output
  and wider ones. It fails if a Karatsuba level is taken a limb past half, or if the unbalanced
  cut returns its top limb from an output that should hold it. The static entry's scratch exactly
  what an unbalanced shape asks is `test_karatsuba_static_unbalanced_scratch_exact` (at the
  default table only; its cases a limb or two short went with `karatsuba_mul`'s scratch-short
  fallback, 2026-12-07). The sizing itself is `test_karatsuba_scratch_covers_every_table`:
  `karatsuba_level_scratch` at least the need with every product of s ≥ 4 Karatsuba (the worst
  case over every valid table, a memoised walk over every product a level can make) and within
  two limbs a level of it, at every shape to 700 limbs and at 3,000 scattered to 2^22. It fails
  if the sizing reads the live table (a table `random_knobs` drew ran the old stand-in short) or
  turns loose. And `test_karatsuba_scratch_covers_need`: `find_karatsuba_scratch` at every shape
  to 260 limbs, both orders, at least what a walk under the live table takes.
- *Karatsuba's square* (`test_karatsuba_sqr_split_shapes`): both square entries at every length
  from 4 to 40, around the live `mul.karatsuba_sqr` and around twice it, on all-ones operands,
  zero and all-ones halves, and structured ones, into an exact output and wider ones that start
  as garbage. It fails if the cross term is taken at a split it does not fit (the ceiling split
  panicked at 5), if a sum starts from the shorter half, or if part of the output is left
  unwritten now that nothing zeroes it.
- *Toom-3* (`test_toom_3_*`), against schoolbook through both entries, into an exact output and
  wider ones that start as garbage, the static entry on exactly the scratch `find_toom_3_scratch`
  asks (debug-filled, so a short sizing panics and a limb read before it is written shows). The
  cut is a constant since 2026-12-07, so they run at the GUESS: every shape from the cut to 24
  limbs past it, and balanced and near-balanced ones around three times it, where the products
  take a Toom level too (`_sweep_near_cut`; it replaced every shape to 72 limbs at forced cuts 5
  and 9); the shapes where a level changes variant (s at k, k + 1, 2k, 2k + 1) on each length of
  a's last piece, at k from a third of the cut to the cut, with operands built piece by piece so
  the value at −1 takes either sign, the sums carry or not, the tops are the most they hold,
  pieces are zero or a power of two (`_variant_boundaries_worst_operands`); each variant at the
  GUESS cut (`_entries_at_guess_cut`). They fail if a step's sign, the (3,1) overlap, a limb
  spilled past an exact output, vinf's top limb or a level's slots are wrong (each checked by
  breaking it, at the forced cuts). `test_addsub_divexact_by3` (`test_utils.rs`: the sum and the
  division by 3 of v2 ∓ vm1, either sign, random and structured quotients at every length to
  40), `test_sub_twice` (`test_utils.rs`: x − 2y against a limb-by-limb reference and against
  `sub_mul(x, y, 2)`, at every length of y to 40, x as long and up to three limbs longer with
  its tail zero or all ones, the owed limb 2 reached, guard limbs on both sides), and in `test_static_scratch.rs` the 2N guard over every product and every square that
  fits N, and both static entries among those that ignore their scratch's fill.
- *Toom-3's square* (`test_toom_3_sqr_*`), against schoolbook through both entries as the
  product's are: every length from the cut to 40 past it and around three times it, random,
  structured and all-ones (`_sweep_near_cut`); each length of a2 at k a third of the cut and at
  the cut, x built piece by piece so t = a0 + a2 carries or not, t is under a1 or over it, a1 is
  zero, a2 a unit, a(2)'s top limb is at its most, or a power of two tops each piece
  (`_worst_operands`); and the square against the product on the same operand
  (`_equals_toom_3_mul`). They fail if vinf's top limb is not doubled into c3 or not taken from
  c2, or if c2's borrow is not taken from v1's top limb (each checked by breaking it).
- *`sqr_mod_bnm1_dyn`* against the folded schoolbook square at every length up to m, and against the
  folded NTT square at and past the cyclic FFT's limit, each way that may run there (`bnm1_ways`)
  called directly as well: the network's own pick follows the pool's width.
- *The NTT entries* (`ntt_entry_*`, `ntt_sqr_entry_*`, `ntt_mid_mul_*`; the transforms are the
  `bigbits-ntt` crate's, so these are tests of the glue and of the crate through it). Random
  products and squares from one limb to a few thousand, unbalanced ones, outputs exactly sized
  and wider (the tail zeroed), lengths around the crate's odd parts. **Every tuning a call can
  run under** (`ntt_tunings`: one thread; the pool, with the floors at 0 and every cut as fine
  as it goes; the 60-bit primes, forced by `wide` at 0, which no product a test can time takes
  by itself; the 60-bit primes on the pool, side by side and in turn): the four `*_branch`
  tests on the `_at` twins, and `test_ntt_entries_structured_operands_on_both_tiers`, which runs
  all ones, a lone bit, a zero half at either end, zeros between two limbs and a run of ones in
  zeros (`ntt_structured`) through the dynamic product and square, and the static ones at
  N = la + lb − 1, la + lb and 4200, against schoolbook. Middle products:
  `test_ntt_mid_mul_structured_operands_on_both_tiers` holds the NTT's band to `mid_mul_buf`'s
  **by value**, within n + 2 units of limb 1 (it sits above schoolbook's by up to n − 1 of
  them: `mul.md`, "Entries and contracts"), to the same bits under every tuning, and the static entry
  to the dynamic one where its guard holds the plan and to schoolbook where it doesn't.

**`test_div.rs`, `test_div_nr.rs`** — `div_prim`/`div_buf_of`, `shl_top_copy`, `reciprocal_2_1`/
`reciprocal_3_2`/`reciprocal_3_2_from_2_1`, the forced dynamic/static entry
matrix, top-level dispatch, BZ blocks, NR's fallbacks, the reciprocal's < B bound.
- `test_div_2_1_short_quotients`: a 2/1 block at every count of significant quotient limbs.
- `test_dyn_div_small_table`: the table's lookup at a table made by hand (a pick, a pick that can't
  take the shape handed on, past a row's extent, below the first row). `test_dyn_div_table_and_entries`:
  live dispatch returns Knuth where nothing else can run, the table's algorithm where it names
  one and the network's past it, and the entries agree with forced Knuth.
- `test_dyn_div_pick_network`: the network's inputs by hand (q 700 over d 300), and at weights made
  by hand a pick only among the algorithms that can take the shape (the last layer's biases
  alone; a hidden unit reading the remainder).
- `test_bz_top_block_equations`: Knuth's and BZ's equations by hand at explicit constants (a 2/1
  block's products and leaves, a padded top block by its quotient's significant pieces), and the
  padded block taken where predicted cheaper, never at the leaf.
- `test_div_nr.rs`: static NR completes for every R ≤ N through both middle products; NR's outcomes
  and transactional remainder; the reciprocal carry (a chain resumed from one, several or no steps
  back lands as close as one from its one-limb seed; foreign, flipped and zero seeds cost a restart,
  not a wrong result).

**`test_sqrt.rs`** — binomial and Zimmermann roots in every output mode against a schoolbook oracle.
The wrapped-remainder tests run each mode at cutoffs from the leaf to the default and require
bit-identical roots (and `sqrt_dyn`'s remainder) against the classic stages at root lengths 24–1500
and every top-level shape. Edge inputs: perfect squares, Y² − 1, (Y + 1)² − 1, all-ones X (every
stage saturates), padded tops. The carried-reciprocal tests run across `sqrt.dyn_rcp_carry` and past
the first stage that reads the carry, on roots whose low limbs are zero (the final −1 borrows into a
lower stage's divisor).

**`test_bin_split.rs`** — any tree shape matches a single leaf (dynamic, exact); static nodes match
dynamic within one ulp at every cutoff and N up to finalize's N − 2 bound and keep all but a few
bits of 64N; wide twins (a narrow series scaled by a 70-bit K from some term on) sum what their
narrow series do, by cross-multiplication; a Chudnovsky-shaped wide series against a naive sum; the
constant caches; `bin_split_extend` preconditions and panic-safety; `Node::limbs` within 2× of real node sizes; the constants' series paths match the
tables. `test_split_work_gate_keeps_trees_exact` builds one tree under every setting of the off-pool
gate, from off the pool and from a worker.
`test_dyn_merges_are_exact_on_each_side_of_the_batch_floor` merges two leaves at the last range
under the batch dispatcher's floor and the first past it, found with `batch_floored`, and three
ranges beyond: every part the single leaf's, for BBP, signed BBP and Engel at shifts with bits and
of whole limbs, and signed Hyper with a one-limb and a two-limb x, with an R and without.

**`test_series.rs`** — every algorithm `series_eval_at` can force, and the dispatcher's own pick,
within one ulp of the exact sum, over BBP, Engel and Hyper with x = 1, a one-limb x and a multi-limb
x, zeros > 0, signed series, every rect block length, static N = 4–64 up to both capacity bounds,
u128 coefficient boundaries, exact cancellation, zero multipliers, and the eligibility edges.
- *Rect's powers:* `test_rect_powers_match_exact_powers` (x'^1..x'^m from the chain on the
  dynamic high product, the chain on the static one, and the rounds on the batch, each against
  schoolbook powers at the frame: never above, at most k units under power k, exact while short
  of the frame, the zero counts right; x short, a third of the frame, the frame's length and
  longer, all ones and a lone top bit; block lengths whose last round is of one, three and four;
  frames on each side of the batch dispatcher's floor, found with `batch_floored`);
  `test_rect_rounds_match_exact` (rect end to end against the exact sum on a frame past the
  floor, at block lengths whose rounds are of two, three and four powers: an x of the frame's
  length, a third of it and longer, with zero low limbs and a zero limb inside, all ones, a
  lone top bit; signed and not); `test_rect_zero_limb_powers` (an x with zero limbs, every
  block length, both kernels); `test_rect_ladder` (the block lengths a dynamic rect's network
  picks among: round(√2^i), and for every range from 1 to 1,100 terms and past them the rungs
  it allows, in order, each within 1 and its terms, the last its terms while the ladder
  reaches them).
- *Contexts:* each in-crate tail bound (`Exp`, `ATanh`, `Ln2S`, `Pi`) against the exact tail,
  `zeros()`, `Hyper::new`'s errors, the 2^40-term cap.
- *The equations' counts by hand* went with the equations: binary splitting's on 2026-11-23,
  Horner's and rect's on 2026-12-01 (their tests are in git history at `316339c`).
- *Dispatch:* over edge shapes a static node's every prediction finite and positive with an
  eligible pick, its decision its model's least (a dynamic node has no model), and a dynamic
  node's decision `decide_at` under the live networks on this pool; `test_small_series_table_layout` (buckets, kinds, a lookup
  at a table made by hand); `test_shape_inputs_and_the_networks_pick` (a shape's two ratios;
  `Shape::inputs`, a network's view of it: its names and groups, sizes as `plog2(v + 1)`, and
  the thread count the only input a pool changes; `decide_at` at weights made by hand: a bias
  alone picks its algorithm where that can sum the range and never where it can't, rect comes
  with a block length within the range, weights that overflow every logit still pick one that
  can run; `rect_len_at` at weights made by hand: a bias alone picks its rung where the range
  allows it and length 1 where it doesn't, and `decide_at`'s length is the same; the live
  dispatch is `decide_at` under the live networks past the table; and rect at the decision's
  block length sums the range).

**`test_trans.rs`** — `exp_dyn_entry` against a naive fixed-point Taylor oracle; `exp_dyn` against
`exp_full_oracle` (squares e^(X/2^j) j times; uses neither ln 2 nor division); `ln_*` against
`ln_oracle` and `ln_full_oracle` (e·ln 2 + ln u with ln 2 = 2 atanh(1/3), precision grown until
cancellation leaves 3 guard limbs). The cases are helpers taking the function as an `ExpFn`/`LnFn`,
so the static entries and the theta–AGM logarithm run all of them.
- `test_exp_tail_bound_is_under_the_factorial`: `exp_log2_fact`, `Exp`'s lower bound on
  log2 m! read with `fmath`'s quick `log2`, for every m under 300,000: never over the summed
  log2 m!, under it by less than two bits and what the 16 bits lose, never falling; and
  `Exp::tail_bits` is m s plus what the function gives when it runs here, each side of the
  end of the table of it that `tail_bits` reads (made at compile time).
- exp: top limbs at 2^-192 through 2^64, X near multiples of ln 2 (either neighbouring exponent
  accepted at the 2^(64k) boundary), the overflow bound (n = 2^69 − 1 is the case that catches too
  few reduction guard bits), square counts 0–130, both sides of the parallel gate, the capacity
  errors leaving `out` untouched. `test_exp_scale_is_the_top_limbs` pins what m scales.
- ln: X = 2^e, X = 1, X within 2^-64t of 1 from either side, X in [1/2, 1), m = ±2^60, X = 0,
  every square-root scale, sparse and tiny δ, parallel against serial.
- ln's chain: `test_ln_pair_is_two_floored_products` checks a chain step's two products by one
  chunk (`pair_shr_dyn`) against the exact floor(a·b·2^-sh) from schoolbook, never above it and
  at most a few units under, on each side of the batch dispatcher's floor (found with
  `batch_floored`), for chunks of a limb up to the residuals' length, shifts of whole limbs and
  with bits, and all-ones operands.
- The theta–AGM logarithm's first step: `test_agm_first_step_is_two_floored_outputs` checks
  `agm_first_dyn`'s b1 = θ2·θ3 and a1 = (θ2² + θ3²)/2 against both from schoolbook products:
  past the batch dispatcher's floor (found with `batch_floored`) each never above its value and
  within a unit under it, under the floor within a few units either side; θ3 = 1 exactly, θ2
  all ones, of one limb and below zero limbs.
- `test_agm_wins_shape` and `test_ln_pick_dispatch_and_invariants` check `ln_static`'s
  single-thread rule (`ln_agm_serial` / `agm_wins`) and `ln_dyn`'s neural dispatch
  (`ln_pick.net`: hard Series eligibility for powers of two and `lead >= P / 3`, biased-network
  selection, calm `ln_net_pool` thread guard, `ln_agm_uses_par_terms`, and `ln_norm_lead_cancels`);
  `test_ln_dyn_dispatch_by_threads` checks 1-thread vs. 2-thread agreement within 1 ulp against
  both forced paths.

**`test_theta.rs`, `test_theta_plan.rs`** — theta within one unit of `theta_oracle` (every power by
binary powering with schoolbook products, not theta's plans), in each `ThetaMode`, with the two
`PARALLEL` runs bit-identical and each plan a level a batch (`Levels`) held to the oracle alone,
exactly where q is a power of two; l at and around limb boundaries; very unequal output lengths;
`test_theta_agm_identity` checks π/(4·AGM(θ2², θ3²)) = ln(1/q) in f64. The plan tests check both
plans for every T from 0 to 16 (values are their operands' sums, every q^(n²) appears once, no slot
is overwritten while it has a reader, `slots` is the live peak); T = 3's sequences are golden.
`test_theta_plan_levels`: a value's level is one past the later of its operands', `by_level` is
every value once in level order, and a plan by levels takes no more transforms than op by op
(T = 3's serial plan: 24 and 21).

**`test_agm.rs`** — `agm_dyn_at`/`agm_static_at` at tail caps 0–40 against `agm_oracle` (exact floor
means two limbs past the frame, roots checked by schoolbook), with a first-order tolerance carried
back through each step's Jacobian. `test_agm_tail_every_term_count` starts pairs inside the tail at
every gap needing 0–19 terms; `test_agm_tail_coefficients` checks `AGM_TAIL` against K's series
exactly; `test_agm_theta_ln_identity` checks 4s·M·ln 2 = π against `pi_dyn` and `ln2_dyn`.

**`test_tuning.rs`** — the schema's checks; `test_accessors_match_resolved` (layering the machine's
own file as `build.rs` does); the file format; the resolver on a schema of its own (layers,
`Follows`, a version's fall-through, upstream hashes, a machine layer over a preset, a file tuned on
another target refused); that `src/utils` never names `resolved::`. **The NTT's section against
the crate** (no feature): every field `bigbits_ntt::Tuning` names is one section `ntt` sets or
one listed as left to the crate's preset, and `NttKnobs::at` sets exactly its fields on a pool
of the width it was tuned at, only the one-pass load at another, nothing while untuned
(`test_ntt_knobs_cover_the_crates_fields`); the schema's valid ranges are the crate's clamps
(`test_ntt_knob_ranges_are_the_crates_clamps`); a call `ntt_tuning` keeps off the pool without
asking its width reaches no floor, by the crate's own plans
(`test_ntt_calm_calls_reach_no_pool_floor`). With `tune`: a pool floor's rule on made-up
timings (`test_roof_sweep_rule`: one past the last size to lose in any reading, each less its
harness); the gate's verdicts
on made-up rounds (`test_check_gate_verdicts`); fit marks and recovered coefficients
(`test_fit_evidence_marks`, `test_fits_recover_coefficients`); fit designs
(`test_fit_designs_cover_their_area`); the synthetic family, with the members the pick
network's adds (a p of some size, alternating signs)
(`test_synthetic_series_converge_and_agree`); the table rule on made-up timings
(`test_table_rule_on_made_up_timings`); `test_every_table_is_a_dispatchers`;
`test_series_table_cells_are_of_their_class`; the
network trainer on a made-up boundary (`test_net_trainer_learns_repeats_and_folds`: it learns it,
the same seed gives the same weights, an input that never varies has none, the flat weights
computed by hand and through the run-time kernel give the trainer's logits and picks, a council
agrees away from the boundary and a copy picks as it votes); a network knob's values
(`test_network_knob_values`: its type's length and finite weights and nothing else, its text
reading back to the same bits for awkward and random weights, `series.pick_net` of its type and
returned by its accessor; and in `test_resolver_versions_fall_through` a stale `derive` number
dropping a network as it drops a table); and `random_knobs`, which draws networks too (all
zero, large of both signs, the largest finite values, and random ones). Section `ntt`'s
`random_knob_check` (`test_mul::ntt_random_knob_check`) runs products, squares, middle products
and batches on the NTT entries against schoolbook under each vector, through the live entries
and again with the vector's values put on the pool's row by hand (`NttKnobs { threads: width,
.. }`), so the pool's fields are read whatever `ntt.threads` drew.
