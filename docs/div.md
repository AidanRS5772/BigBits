# Division (`src/utils/div.rs`)

Quotient, quotient with remainder, high quotient and reciprocal, in dynamic and static allocation
models, over Knuth, Burnikel–Ziegler (BZ) and Newton–Raphson (NR). How the knobs are measured is in
`tuning_system.md`. Numbers are the M1's unless noted.

## Contracts

Operands must be trimmed and `d` nonzero. Let M = `div_quotient_len(n.len(), d.len())` =
`n.len().saturating_sub(d.len())`.

- **`div_*`, `div_rem_*`** require `q.len() ≥ M`, write the low M-limb quotient body and return the
  possible structural limb at index M. When `q.len() > M` that limb is stored in `q[M]`, the tail is
  zero-filled and the call returns 0 (multiplication's overflow convention). Equal-width operands
  allow an empty body and return their single-limb quotient. Quotient-only entries preserve both
  operands; `div_rem` leaves the exact remainder in `n`.
- **`hi_div_dyn`, `hi_div_static<N>`** (no remainder variant): for `q.len() = K < M` they return
  the same overflow and write body digits M−K..M−1; for K ≥ M they delegate to standard division.
  Preflight drops irrelevant low numerator limbs and exact whole-limb divisor factors.
- **`rcp_*`** preserve `d`; `rcp.len()` = R is the requested precision. With D = `d.len()` and
  X = min(⌊B^(D+R−1) / d⌋, B^R − 1), the result's error is strictly below B: the lowest output limb
  is not guaranteed exact. Drivers remove exact low-zero limb factors and keep only the top R + 1
  divisor limbs, so work doesn't scale with irrelevant low limbs.
- **Static entries** assert that operands fit N once exact low-zero factors are removed
  (`rcp_static` asserts `d` and `rcp` each fit N). Behaviour reachable only with longer inputs is out
  of contract.
- Number-type callers allocate the output and call an entry directly; there are no allocating
  adapters.

## Structure

Each standard call validates and prepares operands (`division_preflight`), dispatches on the logical
quotient width q = M + 1 and the effective divisor width d (after its exact low-zero limb factor),
then runs a prepared driver (`div_prepared_*`, `div_rem_prepared_*`; reciprocals:
`reciprocal_preflight`, `rcp_prepared_*`). Prepared dynamic and static drivers share one generic
implementation over `DivBackend` (`DynBackend` using `DynScratch::get_init`/`get_splits_init`,
`RcpCarry`, and shared-spectrum NR; `StaticBackend<N>` using `StaticScratch` on pure `core`,
`CLN-DIV-01..06`). Prepared drivers apply operand windows, fuse single-pass shift-copy for
normalized numerators (`OPT-UTILS-01`/`OPT-DIV-05p3`), attempt NR, and retry through BZ on failure
before preparing classical storage; two reciprocal drivers own the NR/Knuth choice and retry.
Tests and benches force `DivAlg`/`RcpAlg` through the same preflight and drivers; the forced-entry
harnesses live in `src/tests/test_div.rs` and `benches/`, never in the algorithm module.

Building blocks: `div_prim`/`div_prim2_into`/`div_buf_of` (normalized Knuth), `div_2_1`/`div_3_2`
(BZ recursion), and NR's `nr_err_band`/`nr_refine_rcp`/`nr_rcp_chain`/`nr_refine_quo`.

- **Knuth** returns its initial top estimate directly. Two-limb divisors take `div_prim2_into`
  directly in prepared division (`OPT-DIV-02`, 2.01×–2.10× faster). On x86-64 with BMI2, the
  1-limb kernel (`div_prim_asm_bmi2`) and the 3/2 step (`div_3_2_limb_bmi2`) use `mulx`, and the
  1-limb one has an unshifted `s == 0` loop (`OPT-DIV-09`/`OPT-DIV-10`; the `mulx` 2-limb kernel was
  6 to 9% slower on the i7 and was removed 2026-12-22). `div_buf_of` gates
  complementation on `Rows::PREFER_COMP` (`Adx` only), keeps top `(r1, r0)` in registers, and skips
  remainder restoration when `div` discards the remainder (`OPT-DIV-06`, +11.1% on `small_16`).
  `knuth_rcp_rows` uses a ring-buffer rotating cursor instead of `O(d)` memmoves per digit
  (`OPT-DIV-03`, +5.0%), and NR's upward-biased seed reuses `knuth_rcp_normalized`.
- **BZ** uses Knuth for its recursive base cases (divisors up to `div.bz`, at least 3: the 2/1 step
  halves the divisor and Knuth needs two limbs); `bz_depth` is closed-form via `leading_zeros`
  (`OPT-DIV-08`). `div_2_1` short-circuits the upper `div_3_2` when `q_hi == 0` (`OPT-DIV-07`,
  +12.4%–38.1%), and `div_3_2` multiplies each quotient piece by the divisor's low half at its
  significant width (`buf_len`) and skips a zero piece.
- **NR** keeps a contiguous K + 1-limb internal quotient and bridges exact-width and high-window
  callers through temporary storage; an output with an overflow slot is a direct fast path.
  `nr_quo_est` shares `d_top` between reciprocal and refinement and borrows unshifted operands when
  `sh == 0` (`OPT-DIV-05`), uses zero-init-free `MaybeUninit` low-half reciprocal steps
  (`OPT-DIV-08`), routes `DynBackend` refinement through shared-spectrum `nr_rcp_shared_dyn` and
  guarded `nr_quo_shared_dyn` (`OPT-DIV-04`, +4.9%–6.6% on transform NR), and computes
  `nr_rem_finish` via `lo_mul` (shrunk `w`-limb scratch) or cyclic `mul_mod_bnm1` at transform
  sizes where `bnm1_size(d + 1) < d + q_low` (`OPT-DIV-01`, +3.0%–11.3% on `div_rem` NR).
  Attempts report success or failure (`NrEstimate`: proven, needs exact correction, failed) and
  preserve the numerator on failure; remainder correction commits only after success. The
  reciprocal attempt uses two internal guard limbs and omits the full `d·rcp` verification product.
  Its work buffer and last divisor window run up to 3 limbs past R; the static attempt holds them
  in a 4N + 16-limb guard and caps its error bands at N (they are `hi_mul_static`'s operands), so
  static NR completes for every R ≤ N (only N ≤ 3 leaves no room and retries Knuth). Static BZ
  pads its top block at any divisor length (to N / 2 only, until 2026-11-17).
- **Correctness fallbacks** (not performance dispatch): NR division → BZ when estimation or bounded
  correction fails; the reciprocal driver → Knuth when refinement or normalization can't produce a
  usable approximation.

`nr_refine_quo` forms its error band from the normalized windows of d·2^sh and n·2^sh, and the
correction from the reciprocal before its shift, which bounds the middle product's dropped carry at
about 2(h + 1) ulps of the second guard limb. It reads the correction's sign after the subtraction
and decrements after a positive one (floor of y − c is y − ⌈c⌉). Both were wrong-result bugs that
random operands never reach (`fixed_bugs.md`): test NR changes with structured operands (all-ones
quotient runs, sparse divisors, small top limbs) against forced Knuth.

### The reciprocal carry

`RcpCarry` lets successive dynamic divisions by growing prefixes of one divisor share a reciprocal
(sqrt's stages). `div_carry_dyn`/`div_rem_carry_dyn` are the plain entries plus a carry that
`nr_quo_est_dyn` reads and leaves; BZ and Knuth ignore it. `nr_rcp_resume` restarts the chain
(`nr_rcp_steps`) from the widest step the carried precision reaches, truncating the seed to that
step's p + 1 limbs, so usually only the last refinement runs. A seed without a limb to spare is
rejected and the chain starts from its one-limb seed: a bad seed costs a restart, not a wrong
result. A zero seed is the one its own band can't see; the quotient's band fails it and the driver
retries through BZ. `keep` stores the normalized reciprocal only when the quotient didn't fail.
Static division has no carry.

## Dispatch

**Dynamic quotient entries** (`div_dyn`, `div_rem_dyn`, `hi_div_dyn` and the carry entries;
`dyn_div_alg`, by the logical quotient width q and the divisor's d):

1. Knuth, reading nothing, where nothing else can run. NR needs `nr_split`'s room (q ≥ 8); BZ
   needs a divisor past `div.bz`; Knuth always can (`dyn_div_can`, `dyn_div_ways`).
2. The measured tables `div_small.dyn_small` and `div_small.dyn_rem_small` (section `div_small`,
   `after: &["div", "bz_top_pick", "div_pick"]`; rows by the divisor's limbs, change points over
   the quotient's; a cell is Knuth, BZ, NR or "the network"; `dyn_div_small`), where the network's
   decision would be past 5% of the call. A pick that can't take the shape is handed on. For
   quotient-only `dyn_small`, `SmallSpec::min_end() = 8` prevents premature row termination before
   NR activates at `q = 8`, reaching 0 dispatch-rule breaches on both tables (2026-12-18).
3. **The network** `div_pick.net` (its own section, `div_pick`, since 2026-12-01): the greatest
   logit among the algorithms that can take the shape (`dyn_div_pick_at`, `utils::net::pick`), so
   any weights are correct. One network for both entries, the remainder an input.

**The network's inputs** (`DIV_NET_INPUTS`, 13 in seven groups): q, d and the numerator as `plog2`
(clamped to at least 1, `BUG-DIV-04`); log q − log d; the remainder; BZ's shape (whole 2/1 blocks,
the top block's share of d, the levels from d to the leaf); NR's shape (its reciprocal's precision
h + 2 against `mul.mid_floor` and `mul_floors.dyn_partial_mul`, where its middle and high products
leave schoolbook); where q and d sit in their octaves; and pool-gated `log2_threads` (querying
`pool_width()` only when `div_net_pool(q, d, kn)` holds, aligned with the live engine argument
helpers under `BUG-DIV-01/02` so small divisions never start rayon). `dyn_div_live` performs
single-pass eligibility checking (`OPT-DIV-08`). Its tune, its range by level and its default are
in `nn_dispatch.md`, "Division".

**BZ's top block** uses its own neural network (`bz_top_pick.net`, 6-24-2: Knuth vs Padded,
section `bz_top_pick`, `derive: 2`, replacing `DivEq` on 2026-12-15; `div` v12). Dynamic BZ runs a
top block of `(q - 1) % d + 1` quotient limbs padded when `dyn_bz_top_padded` picks Padded (the
tune-only `BZ_TOP_FORCE` overrides it for forced timings during `cargo tune bz-top --net`). The 6
inputs are `log2_d`, `log2_top`, `fill` (`top / d`), `depth`, `octave_d`, and `log2_threads`
(gated by aligned `bz_top_net_pool(d, kn)`; `log2_bz_leaf` and `fft_can` were pruned on
2026-12-18). `DivEq`, `div.knuth_ns_*`, and `div.bz_ns_*` are purged.
- **NR's equations** (`div.nr_ns_*`, `div.nr_rem_ns_*`, 12 knobs, `DivEq::nr_parts`: NR's
  products priced by tier), the second fit after the tables and `dyn_div_best` were purged on
  2026-12-01: nothing reads them once the network picks. They are in git history before `nn_div`.
- **What the table rule cost under the equations.** An index just past a table pays up to 5% for
  its decision. The tables replaced guards computed from the equations (`div.dyn_knuth_d`), and 12
  of the division grid's 40 shapes ran 2.8% slower as a group for it (0.9–7.3%), accepted for one
  rule everywhere.
- `cargo tune division` times every algorithm and the entries on shapes no tune takes: what
  `div_pick.net`'s picks lose where the tables leave it, what the entries lose, and BZ's top block
  under `bz_top_pick.net` and the static rule.

**Static quotient entries** keep the cutoff rule (approximate, like every static decision):
`div.knuth` is the mandatory Knuth width; a two-regime NR-vs-BZ cost model per family
(`div.static_div_*`, `div.static_div_rem_*`) picks; when it picks BZ, or the shape can't enter NR,
they call Knuth up to `div.bz` and BZ above. Each reads its knobs once into a `DivCutoffs`
(`DivCutoffs::static_div()`, `static_div_rem()`), so `div_alg_dispatch` is a pure predicate. Static
BZ's top block uses `use_bz_for_top_block` with `div.bz_top_padded_cost_scale`: a 2/1 block's
work (`bz_2_1_cost`) against Knuth's on the top block, the block's work in the form of the tier
`mul_static` runs d × d on (`mul::static_dispatch_at`: d², `div.bz_2_1_school_to_karatsuba`·d^1.585
or `div.bz_2_1_karatsuba_to_fft`·d·log2²d). Until 2026-12-03 it classed d × d by `mul_dyn`'s
dispatcher, which a static build does not hold and `mul_static` never ran; the three static
values were swept under that classing and are stale with the other static knobs
(`tuning_implementation.md`, "Static code without std"). The models' logarithms and powers are
`utils::utils::fmath`'s (in `utils/utils.rs`), on `core`.

**Reciprocals** depend only on R: Knuth up to `div.dyn_rcp_knuth_nr` / `div.static_rcp_knuth_nr`,
NR above. There is no BZ reciprocal.

## Facts to know when measuring

- **Buffer placement.** Knuth by a 1024-limb divisor runs up to 2.45× slower with the divisor 1 to 7
  limbs past a 4096-byte alignment against its working buffer (its loads alias the numerator's
  stores; not looked into). Division's probes are therefore timed at two placements, and the
  tuner's probe builders (`numerator`, `placed_divisor`, `copy_probe`) must keep their order of
  allocation.
- **Static N.** Static drivers take uninitialised stack scratch, so a call pays for the limbs it
  uses and its frame's stack probes, not for N. Until 2026-11-17 they zero-filled `[u64; N]`
  buffers (about eight for NR, three for BZ) and a small division at a large N mostly timed
  memsets: static NR read 3–10× slower than BZ below 400 limbs at N = 16384. The static values were
  measured then, with N sized to the operands, and haven't been remeasured. One leaf knob is shared
  with the dynamic path: `div_rem_static<2048>` at 200/100 is 10% slower at the M1's `div.bz` of 99
  than at the default 140.
- `div_prim2`/`div_prim` are data-dependent: 11–17% slower on fresh data for some divisors, and a
  repeated buffer hides it (the predictor memorises the correction branch).
- A near tie flips between retunes: `div_rem_dyn` 1030/1000 (NR with remainder against BZ at a
  quotient of 31 limbs) is 6% apart on the clock.

## Findings not acted on

- **Where NR's time goes** (profiles, 2026-07-25 and 2026-11-04): 92–99.9% multiplication at every
  size past the smallest; wrappers, closures, scratch and copies are all under 1%. Don't chase
  wrapper overhead. The three algorithmic wins previously listed here are now built:
  `lo_mul`/`mul_mod_bnm1` in `nr_rem_finish` (`OPT-DIV-01`), row-based & 4-row middle products
  (`base.mid_row_min`, `OPT-MUL-03`), and shared-spectrum NR refinement (`nr_{rcp,quo}_shared_dyn`,
  `OPT-DIV-04`).
- Knuth-seeding the NR chain gains nothing. Forcing NR below where dispatch takes it doesn't pay:
  NR with a remainder costs 1.2–1.6× BZ/Knuth below about 1536 limbs.

Harnesses that still run: `benches/div_profile.rs` with `scripts/profile_division.sh` and
`scripts/python/analyze_div_profiles.py` (samply attribution of the six public dispatchers), and
the `division_flow` group of `cargo bench-utils` (`benches/probes/division_flow.rs`). The reports
and CSVs behind the old cutoff rule (`division_*.md`, `division_*.csv`, `nr_transform_sharing.md`)
are in git history at `fee4f90`; their harness (`cargo bench-cutoffs`) is at `faa9971`.
