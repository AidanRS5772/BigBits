# The test suite (`src/tests/`)

What each file covers and which oracle it trusts. Tests are included from `lib.rs` under
`#[cfg(test)]`; `test_div_nr.rs` is included from `div.rs` for private access (check that a
`#[path]`-included file still compiles after a large refactor: it was once orphaned for a week).

## Running

```bash
cargo test --lib                                   # debug; about 2 minutes
cargo test --lib --features tune                   # adds the tuner's tests and the random-knob test
cargo test test_mul                                # one module
cargo test test_utils::test_trim_lz_empty          # one test
cargo test --target x86_64-apple-darwin --lib      # under the schema's defaults (Rosetta)
ROSETTA_ADVERTISE_AVX=1 cargo test --target x86_64-apple-darwin --lib   # the same, with AVX2
cargo test --test threads --test one_thread        # set_threads: tests/, a process for each mode
```

- **Verify in debug, never `--release`**: 7 `should_panic` tests in `test_mul` expect
  `debug_assert!` messages that release compiles out, so a release run looks like a regression.
- `test_ntt_sqr_entry_dyn_parallel_branch` is a known flake under full-suite parallelism. Rerun it
  alone before suspecting a diff.
- Tests read accessors, never literal knob values: a preset moves every boundary. Find a boundary
  with the dispatcher's own predicate (`is_school`, `dyn_div_alg`).
- The M1 preset is in force for every native run, so a test that depends on tuned values passes
  here and fails on a machine with no preset. Run the Rosetta line after adding a test that reads
  live knobs, and before a handoff.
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

**`test_utils.rs`** — every buffer helper (`trim_lz`, `add_buf`, `sub_buf`, `cmp_buf`, shifts), and
the residues mod B^m − 1 against division by the all-ones divisor. `test_plog2_and_octave`: a
network's two input functions (`utils/net.rs`) at known values, never falling, and within 0.0861
of log2. `test_net_logits_and_pick`: the run-time network against b2 + W2 relu(b1 + W1 x)
computed by hand from its flat weights; its pick the greatest logit among the allowed, under
every mask; a bias alone picks its algorithm where that may run and never where it may not; and
weights whose logits overflow still pick one that may run.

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

**`test_static_scratch.rs`** — `StaticScratch` and what rests on it (`scratch.md`).
- *The guard:* its size and alignment, disjoint buffers in order (across the copies of its rows
  too, for a count that is a parameter), the panic past capacity, the debug fill.
- *Guard sizes:* no prime's transform size passes 15/13 of its target (walked just past every size
  to 2^33); a product or square that fits N always fits the static NTT's guards, down to N = 1,
  and every span within N the static batch's (`test_static_batch_guards_hold_every_span`);
  Newton's middle products fit and a short operand near N doesn't; `find_karatsuba_scratch` stays
  within 2N at the live table.
- *The entries the guards changed*, against schoolbook with random, structured and all-ones
  operands: static Karatsuba with scratch past N, the static NTT with transforms past N, and
  `ntt_mid_mul_static` equal to `ntt_mid_mul_dyn` in range and to `mid_mul_buf` past it.
- *Independence from the scratch's contents* (debug builds only): every static entry, forced
  algorithm and series evaluator runs under four fill patterns and must give identical output. No
  oracle: the test is that the patterns agree, so it covers approximate results limb for limb.
  Removing any of the eight fills listed in `scratch.md` fails it; `powi_static_entry`'s fails
  nothing else in the suite. The static batch is among them
  (`test_static_batches_ignore_scratch_contents`): its dispatcher sent to the NTT batch from any
  span and term by term, and the engine alone, on shapes whose transforms are within N
  (N = 600, 256) and ones where a prime's passes it (N = 23, 407; asserted), which run in the
  limbs a guard has past its first rows.

**`test_verify.rs`** — `Residues::of`/`of_with_top` against u128 Horner (every length to 40, and
around the four-lane path's 128-limb threshold with every leftover count); that
`verify_mul`/`verify_sqr` accept correct products and reject every single-bit flip of a small
product, ±2^(16k) coefficient errors alone, in pairs (including pairs one limb apart, which cancel
mod B − 1) and in clusters; `shl_limbs` and `shl_bits` against the shifted limbs.

**`test_batch.rs`** — the three batch engines against a schoolbook oracle kept in the test
(`mul_ref`, with shifts and separate positive and negative sums on plain vectors). `check` runs
`fft_batch_mul`, the term-by-term entry and, where the batch is sound, the raw FFT on poisoned
outputs; `check_at` does the same under a forced `BatchSplit`, since every split of the shifts must
give the same outputs. **Every case runs each dynamic engine twice, with none of its transforms
on the pool and with every one there** (`batch.fft_par` and `mul.ntt_par` at their two ends,
through `fft_batch_mul_at`, `fft_batch_mul_raw_par_at`, `ntt_batch_mul_dyn_at` and the
dispatcher's `BatchKnobs::par`): the outputs and routes must be the same, and the raw FFT's
roundings the same to the bit. Both end in `check_ntt`, so **every case in the file also runs on
both NTT engines**: `ntt_batch_mul_dyn_at`, with its route held to its shape, and `ntt_batch_mul_static_at`
at the least of nine Ns that holds the outputs (2, 5, 7, 23, 70, 127, 520, 1100, 4200; four of them
sit just above a transform size), which must match the dynamic engine limb for limb. The static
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
- *NTT shifts:* limb shifts as twiddles at transform sizes of every radix and at spans where the
  three primes' sizes differ (81, 125), with 0 to 63 bits as scale (`Scaled`) and under the solver,
  on all-ones operands; exponent-aligned forms leave nothing to scale mod 64 and are exact under
  any forced pre-shifts under a limb; squares an odd distance apart keep one bit; an output moved
  down 126 bits, and 158, which is past what two spare limbs hold (a wrong working-sum length
  passes every other case); the carried limb, nearly a whole one, in the span at lengths where
  the primes' sizes are the same with it and where they grow, under a limb of twiddle and bits of
  scale.
- *The NTT's bound:* a² − 2^ρ·b² on 511 limbs of all ones is inside `NTT_COEF_ROOM` at ρ = 49 and
  outside at 50, exact both sides and both signs, with coefficients within a part in 500 of 2^186:
  the one case a bias of the wrong size fails. A term weighs its shorter operand's limbs, and an
  output's terms add up.
- *Transforms past N (static):* N = 23, 70, 127 and 4200 with spans from one past the largest
  size inside N to N, where a prime's transform passes N and runs whole in the guards (`Ntt`;
  wrapped and unwrapped until 2026-11-19): a term at the transform's last points, one at its
  first, an input used twice, with and without bits. And each operand's carried limb in its
  transform with the output moved down 126 bits: on the transforms at N = 23, and term by term
  at N = 22, where the span is past N. With the spectra's guard cut to one row an input the
  test panics in the guard (3 inputs at 24 points against 69 limbs).
- *The NTT's largest batch:* `NTT_BATCH_MAX_SIZE` is the least of the primes' largest transforms
  (the third's, 2^46·3^4·5^2): a span of exactly that is sound, one limb more is not, and past it
  the size search has no answer for that prime.
- *Static capacity:* an output a limb past N is `CapacityError { min_n }` with nothing written; one
  of exactly N limbs is computed; a batch whose coefficients span past N while its outputs fit goes
  term by term, as does N = 1.
- *The dispatchers:* every case in the file also runs through `batch_mul_dyn` (under the build's
  knobs, with its transforms free and with them past any price) and `batch_mul_static` (its NTT
  batch from any span and from none), all against the oracle and each other (`check_dispatch`).
  Components: two unrelated products are two singles; a single beside a shared group; a chain
  of outputs tied through inputs is one group; a zero input makes no term; a small group beside a
  large one keeps its own transform size. The pick at explicit equations (`batch_pick_at`), at
  sizes nothing is multiplied at: the FFT while sound, the NTT where only that is, term by term
  when transforms are dear; and what the term-by-term equation counts (a product once, no pass
  for the output it is made in, a pass for each other use). A merge of binary splitting as
  the batch takes it (`test_batch_merge_forms_match_the_oracle`: the series' own forms, P's two
  products fused and one shifted far past the other, beside Q and R): every engine and both
  dispatchers by the schoolbook oracle, at each sign of P's terms, shifts on each side of a
  digit and of a limb and far past the products, parts that are zero, all ones or a power of
  two, and a P that cancels to nothing or to one part's length. A batch's price from lengths
  (`test_batch_forms_ns_is_the_picks_price`): products that share nothing at their entries'
  prices, a component at a transform's price with transforms free and at term by term's with
  them dear or under a floor, a zero input's terms gone, a window under the batch in full and
  one product as a window under the product; and `batch_floored` against
  `batch_terms_at` at the build's floors. The products apart (`BatchPick::Apart`): the
  engine alone runs beside the others in every case the file's `check` helper takes (the same
  outputs as the fused FFT's, by its own route, with no transform on the pool and with every
  one there); `test_batch_pick_takes_products_apart_where_they_are_shorter` has the pick, with
  the transforms nearly free and the passes free so that sizes and counts decide: apart for
  a merge's P with a term 300 limbs past the other, on one thread and past the gate, with the
  route and the oracle's outputs through the dispatcher; fused for the same terms together and
  for a batch with no sum; never under a window; and apart where three equal terms pass the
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
  counts the points handed over (`batch_handed`, `fft_batch_par_at`); each transform equation's
  counts at a complex product (`BatchCounts`, `batch_fft_parts` with its transforms' work under
  the price of the size's odd part, one price for each of the five, and the inputs' points apart
  from the outputs', `batch_fft_pool_parts`,
  `batch_ntt_parts` under and past `mul.ntt_par`); a batch past the gate is priced at the lesser
  of its one-thread price and the wait, and its side-by-side price (`batch_fft_pool_ns`); and
  the pick reads the price of the way the engine will run: with the side-by-side equation and
  the wait past any price it takes the transform at a gate that keeps the batch on one thread
  and refuses it at a gate one point lower, and with the wait free takes it there too. A refused FFT output is
  redone on the NTT (`NttRedo`). Route assertions pin the equations, never read the preset's.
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
  windows and guarded ones past `mul.dyn_partial_mul` and `mul.dyn_partial_sqr` (read live), all
  `Single`. The anchor (`test_batch_window_is_placed_by_lengths`): 5 × 7 in one limb is zero;
  inputs full to the top, with a top limb of 1 and with zero limbs on top have one
  `batch_out_lens` and the oracle's windows. The cut
  (`test_batch_windows_cut_each_input_once`): `BatchWindows`' cuts and bases, and its floors in
  the cut batch, written out for a complex product, an input two windows read cut once to the wider, an output in full
  keeping its inputs whole, a term under the floor dropped with its inputs, shifts moved by
  whole limbs. A cancelled sum (`test_batch_windows_of_a_cancelled_sum`): a c − b d equal to −a
  and to zero. The pick (`test_batch_pick_reads_the_cut_inputs`): the transform's digits are the
  cut inputs', the floor reads their lengths, the route is the pick, and term by term is priced
  at the cut inputs' high products, less the pass of the output each is made in (a transform
  priced a part in a thousand either side of that flips the pick). The NTT (`test_batch_windows_on_the_ntt`): a form that leaves a term eight bits to
  scale, on the NTT at windows of 500 of its 1201 limbs and back on the FFT at 100. A wrong FFT
  (`test_batch_window_redone_after_a_wrong_fft`): `NttRedo` into a window's scratch. The prices'
  counts (`test_batch_window_prices_count_the_kernels`): `hi_products` and `hi_sqr_products`
  by counting, `hi_mul_ns` / `hi_sqr_ns` at each of `hi_alg`'s three, and the two parts
  `terms_parts_of` gives the tuner for a guarded product (the cores' product among the
  products, its guard limbs among the passes with bits), with its passes: none for the output
  a product is made in, one over its limbs for every other use, and over what it reads for an
  output that reads from higher. Term by term from a floor, alone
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
the last biases, which `knobs(transform)` sets to match its prices); every way and the NTT's shape
must be reached. The equations still price each way for `batch_forms_ns` and the tuner's
baseline: `eq_way` reads their pick, which `test_batch_pick_and_its_prices` (the pool gate),
`test_batch_pick_takes_products_apart_where_they_are_shorter` and
`test_batch_pick_reads_the_cut_inputs` hold to what each way runs.

**`src/tests.rs` of `bigbits-ntt`** (the NTT crate's own repository: `cargo test` in its
checkout, or `cargo test --manifest-path ../bigbits-ntt/Cargo.toml` from here, which tests that
checkout and not the commit pinned here; in `test_mul.rs` until 2026-11-20) — the NTT crate on its own. Its transforms' structured-operand tests are the NTT
entries', in `test_mul.rs`.
- *The field:* the portable reductions mod 17 against `%`; `exp_cnt`, `neg_inv_mod_2_64`,
  `split_mul` and `mod_mul` against u128; `Montgomery`'s operators and `acc_convolution`.
- *The CRT:* `test_ntt_crt_returns_the_coefficient` picks a coefficient by its Garner digits
  (each at 0, 1, its prime's two largest and at random, so from 0 to the primes' product less
  one), hands its remainders in as convolutions of several sizes leave them (`crt_limbs`), and
  wants its three limbs back, worked out here in u128. The digits' six constants fold the sizes'
  and the primes' inverses together: a wrong one fails every case.
- *The convolutions:* `test_convolutions_match_the_cyclic_sum` runs `ntt_convolution` and
  `ntt_sqr_convolution` for each prime at every size it has to 2,000 points (each radix alone
  and every mix) against the cyclic sum in u128, on limbs that run past the prime and scratch
  that comes filled, with no gate open (`Gates::SERIAL`) and with every one at 0, where each
  step that can split does, on scratch of its own a part.
- *`find_max_ntt_size`* at sizes that are and aren't 5-smooth.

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
- *`sqr_mod_bnm1_dyn`* against the folded schoolbook square at every length up to m, and against the
  folded NTT square at and past its limit.
- *Equations:* `test_hi_window_products_counts_the_kernels` counts the limb products directly;
  `test_hi_equation_polynomial_is_the_equation` checks `HiEq::poly` against `HiEq::ns`.

**`test_div.rs`, `test_div_nr.rs`** — `div_prim`/`div_buf_of`, the forced dynamic/static entry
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
constant caches; `Node::limbs` within 2× of real node sizes; the constants' series paths match the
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
  block length, both kernels).
- *Contexts:* each in-crate tail bound (`Exp`, `ATanh`, `Ln2S`, `Pi`) against the exact tail,
  `zeros()`, `Hyper::new`'s errors, the 2^40-term cap.
- *The two equations' counts by hand* (Horner's and rect's: binary splitting's equation and
  its tests went on 2026-11-23): `test_horner_products_closed_form`; `test_horner_groups_are_whole` and
  `test_horner_groups_of_a_growing_q` (the kernel's grouping rule walked term by term, the model
  within one group of it); `test_horner_products_by_r_run_over_what_the_group_below_left`;
  `test_rect_groups_divide_at_their_own_frames`, `test_rect_powers_are_as_wide_as_x_bits`,
  `test_rect_adds_closed_form`; `test_rect_powers_are_priced_as_the_kernel_makes_them` (one
  block, so the products are the powers': the chain's steps at their mean length under the
  batch dispatcher's floor, and past it a step, a round of two and three of four at
  `batch_forms_ns` of the kernel's own forms and windows);
  `test_series_equations_share_horners_kernel_prices`.
- *Dispatch:* every prediction finite and positive with an eligible pick over edge shapes (a
  static node's three, a dynamic node's two: it has none for binary splitting), and over the
  same shapes a dynamic node's decision is `decide_at` under the live network on this pool and
  a static node's its model's least; `test_small_series_table_layout` (buckets, kinds, a lookup
  at a table made by hand); `test_shape_inputs_and_the_networks_pick` (a shape's two ratios;
  `Shape::inputs`, a network's view of it: its names and groups, sizes as `plog2(v + 1)`, and
  the thread count the only input a pool changes; `decide_at` at weights made by hand: a bias
  alone picks its algorithm where that can sum the range and never where it can't, rect comes
  with a block length within the range, weights that overflow every logit still pick one that
  can run; the live dispatch is `decide_at` under the live network past the table; and rect at
  the decision's block length sums the range).

**`test_trans.rs`** — `exp_dyn_entry` against a naive fixed-point Taylor oracle; `exp_dyn` against
`exp_full_oracle` (squares e^(X/2^j) j times; uses neither ln 2 nor division); `ln_*` against
`ln_oracle` and `ln_full_oracle` (e·ln 2 + ln u with ln 2 = 2 atanh(1/3), precision grown until
cancellation leaves 3 guard limbs). The cases are helpers taking the function as an `ExpFn`/`LnFn`,
so the static entries and the theta–AGM logarithm run all of them.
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
- `test_agm_wins_shape` and `test_ln_takes_agm_reads_the_bound_for_its_threads` check the dispatch
  rule at explicit cutoffs; `test_ln_dyn_dispatch_by_threads` on 1, 2 and 8 threads.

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
another target refused); that `src/utils` never names `resolved::`. With `tune`: the gate's verdicts
on made-up rounds (`test_check_gate_verdicts`); fit marks and recovered coefficients
(`test_fit_evidence_marks`, `test_fits_recover_coefficients`); fit designs
(`test_fit_designs_cover_their_area`); the synthetic family, with the members the pick
network's adds (a p of some size, alternating signs)
(`test_synthetic_series_converge_and_agree`); the table rule on made-up timings
(`test_table_rule_on_made_up_timings`); `test_every_table_is_a_dispatchers`;
`test_fits_leave_out_what_tables_decide`; `test_series_table_cells_are_of_their_class`; the
network trainer on a made-up boundary (`test_net_trainer_learns_repeats_and_folds`: it learns it,
the same seed gives the same weights, an input that never varies has none, the flat weights
computed by hand and through the run-time kernel give the trainer's logits and picks, a council
agrees away from the boundary and a copy picks as it votes); a network knob's values
(`test_network_knob_values`: its type's length and finite weights and nothing else, its text
reading back to the same bits for awkward and random weights, `series.pick_net` of its type and
returned by its accessor; and in `test_resolver_versions_fall_through` a stale `derive` number
dropping a network as it drops a table); and `random_knobs`, which draws networks too (all
zero, large of both signs, the largest finite values, and random ones).
