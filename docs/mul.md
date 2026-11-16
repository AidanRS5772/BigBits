# Multiplication (`src/utils/mul.rs`, `verify.rs`)

Entries, contracts, dispatch and the transform machinery. The 16-bit FFT's soundness (balanced
digits, the fold check, the limits) is in `fft_precision.md`; how the knobs are measured is in
`tuning_system.md`. Numbers are the M1's unless noted.

## Entries and contracts

Buffers are little-endian `u64` limbs. Dynamic entries take pooled scratch (`ScratchGuard`); static
entries take `[u64; N]` and assume every input and output has at most N limbs.

| Operation | Dynamic | Static |
|---|---|---|
| Product | `mul_dyn` (`mul_vec`) | `mul_static<N>` (`mul_arr<N>`) |
| Square | `sqr_dyn` (`sqr_vec`) | `sqr_static<N>` (`sqr_arr<N>`) |
| High product | `hi_mul_dyn`, `hi_sqr_dyn` | `hi_mul_static`, `hi_sqr_static` |
| Middle product | `mid_mul_dyn` | `mid_mul_static` |
| Square mod B^m − 1 | `sqr_mod_bnm1_dyn` | none |
| Batch of quadratic forms | `fft_batch_mul`, `ntt_batch_mul_dyn` | `ntt_batch_mul_static<N>` |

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
  padding. `ntt_mid_mul_static` also accepts a `long` that passes N by low zero limbs
  (`long = T·B^z`): it convolves T at the unchanged transform size and reads the band z coefficients
  lower, bit-identical to the dynamic product. Both NTT middle products size each prime's transform
  for 2n + 1 coefficients (`mid_ntt_size`), because the accumulation reads two coefficients below
  the band. The FFT band holds the value to about 2^34 units of its lowest limb, which can flip a
  run of zeros or ones: compare middle products by value, never limb by limb.
- **`sqr_mod_bnm1_dyn(a, out)`** squares mod B^m − 1 (m = `out.len()`, `a.len() ≤ m`) into the
  canonical residue in [0, B^m − 1). With m from `bnm1_size(min)` (the smallest m ≥ min whose 4m
  digits are an FFT length), a longer than `mul.sqr_bnm1_fft` and m at most `FFT_BNM1_16BIT_CUTOFF`,
  it is one cyclic FFT (`fft_sqr_mod_bnm1`), half the transform of a full square; otherwise
  `sqr_dyn` and a fold.
- **A batch engine, `(inputs, forms, outputs)`,** computes O outputs from I inputs, output k the
  value of `forms[k]`: the sum of ±2^sh·x_a·x_b over its set cells (a ≤ b;
  `Form::zero().with::<A, B>(Coef)`). It returns each output's sign (true: negative) and writes its
  magnitude, zero-filled above. An output needs `batch_out_lens` limbs or more (the largest shifted
  term's bits plus a guard bit per doubling of the term count; `batch_outs_fit` checks it). Inputs
  need not be trimmed; a term with a zero input is dropped, and a form left with none gives zero.
  There are three engines, each standing alone: `fft_batch_mul`, `ntt_batch_mul_dyn` and
  `ntt_batch_mul_static<N>`, which returns `CapacityError { min_n }` before touching an output when
  one needs more than N limbs. `batch_mul` is the name their dispatcher will take, and is
  `unimplemented!()` until it is written. See [Batched products](#batched-products).

## Dispatch

Every dispatcher has a pure predicate at explicit knobs (invariant 6 of `tuning_system.md`):
`dyn_dispatch_at`, `static_dispatch_at` (a `MulKnobs`), `dyn_sqr_dispatch_at`,
`static_sqr_dispatch_at`, `hi_alg`, `dyn_mid_dispatch_at`, `static_mid_ntt`, `bnm1_fft_at`.

**Dynamic products** (`mul_dyn`):

1. s = 1 → `mul_prim`; s = 2 → `mul_prim2`.
2. `is_school` reads the measured table `mul.kara` (change points over (s, l) with a row index,
   `tuning::table::Table2`, `school_at`): schoolbook `mul_buf` or Karatsuba.
3. Past the table, fitted runtime equations are compared per call (`MulEq`, read once;
   `dyn_dispatch` → `dyn_large_dispatch`): recursive Karatsuba against the FFT at the transform size
   it really uses. Past `FFT_16BIT_CUTOFF` (131066 output limbs) the NTT takes the FFT's place in the
   same comparison.

| Equation | Form | Knobs |
|---|---|---|
| Schoolbook | `scale·l·s + shift` | `mul.school_*` |
| Karatsuba, near-square | `a(l^e − (l − s)^e) + q·l·s`, e = log2 3 | `mul.kara_rec_*` |
| Karatsuba, chunking (s ≤ l/2) | `a·l·s^(e−1) + q·l·s` | `mul.chunk_rec_*` |
| FFT | `a·ρ(o)·N·log2 N` at `fft_mul_size` | `mul.fft_scale` |
| `hi_mul_buf`, rows kernel | `scale·W + row·s + shift` | `mul.hi_rows_*` |
| `hi_mul_buf`, columns kernel | `scale·W + col·l + shift` | `mul.hi_cols_*` |

ρ(o) is `FFT_ODD_COST`, the per-point cost of the transform's odd part, hard-coded per architecture
(x86's is unmeasured). W = `hi_window_products(l, s)` = l·s − (s − 2)(s − 3)/2, the limb products of
the window's columns and its two guard columns. `HiEq::poly` gives the high product's equation as a
polynomial in the window for closed-form sums; its readers are the series' equations. Schoolbook's
and `hi_mul_buf`'s equations are prices inside other equations, so their fits keep every shape;
Karatsuba's and the FFT's are fitted on the shapes the table doesn't give to schoolbook.

`mul.kara` on the M1: Karatsuba from 44 limbs for squares and 49 at l = 4s; every row from s = 61
is Karatsuba. The schema default is the old `is_school_at(l, s, 63, 52.0)` boundary. A preset
replaces it, so **tests must find boundaries with `is_school`, never from default values**.
`karatsuba_mul` falls back to schoolbook where its scratch is too short, so any valid table is
correct. `mul.chunking_karatsuba` and `mul.karatsuba` only scale `mul_work` now (the static series
model's product count); `mul.karatsuba` ≥ 3 keeps 3 × 3 on schoolbook, as a Karatsuba level's cross
product there is 3 × 3 again.

**Static products** (`mul_static`): schoolbook → Karatsuba → NTT, no FFT. Karatsuba against the NTT
is `is_karatsuba`'s two ratios (`mul.ntt_karatsuba`, `mul.ntt_chunking_karatsuba`), swept at one N:
approximate, like every static decision.

**Squares.** `sqr_dyn`: `sqr_buf` (≤ `mul.karatsuba_sqr`) → `karatsuba_sqr_entry_dyn`
(≤ `mul.fft_sqr`) → FFT (≤ `FFT_SQR_16BIT_CUTOFF`, 65533 operand limbs) → NTT. `sqr_static`: school →
Karatsuba (≤ `mul.static_ntt_sqr`) → NTT. A square has one input, so its crossovers are sweeps. Both
Karatsuba square entries take one level at any length from 6: at 3 and 5 `karatsuba_sqr_core`'s
cross term doesn't fit `out[half..]`.

**High products.** `hi_mul_buf` runs its columns kernel up to `mul.hi_mul_row` limbs of window and
its rows kernel above (`mul.hi_sqr_row` for squares); the guarded product takes over above the
partial cutoffs.

**Middle products.** Dynamic: `mid_mul_buf` below `mul.fft_mid`, the FFT to `FFT_MID_16BIT_CUTOFF`
(65533 short limbs), then the NTT. Static: `mid_mul_buf` below `mul.ntt_mid`, then the NTT.

**Batches.** There is **no dispatcher yet** (`batch_mul` is `unimplemented!()`), and no knob or
equation: each engine takes its shared transform whenever its own predicate holds
(`fft_batch_sound`, `ntt_batch_sound`), at any size, and otherwise goes term by term. Those
predicates are soundness limits, not speed choices, so a small sound batch runs a transform where
schoolbook would win. The engines do not call each other. Timing and tuning are left for later
(`tuning_implementation.md`, "What is left").

## Karatsuba

`karatsuba_core`'s Recurse path adds the part of the cross term that fits `out[half..]` and folds
its carry and the first omitted limb into the one overflow limb (higher omitted limbs are provably
zero), so `find_karatsuba_scratch` reserves nothing for it. `chunking_karatsuba`'s last chunk can be
up to 2s − 2 limbs, which lands on the Chunking/Recurse boundary. Three silent wrong-result bugs
lived here (`fixed_bugs.md`); random operands reach none of them. Any change near this buffer
arithmetic needs structured operands (zero halves, powers of two) against schoolbook `mul_buf`.

## The 16-bit FFT

Real FFT through `rustfft` on 16-bit digits. Details and evidence: `fft_precision.md`.

- **Sizes.** `find_fft_size(n)` is the smallest 4·o·2^a ≥ n with o in {1, 3, 5, 7, 9}. rustfft's
  NEON planner runs only 2^k and 3·2^k through radix-4; other odd parts cost 1.2–1.9× per point, and
  sizes outside this set lose to a slightly longer cheap one.
- **Per-thread cache.** `FFT_CACHE` holds the plans and `fft_twidles(n)`, one exact `cis` table per
  transform size.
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
(a complex product, 4 inputs and 2 outputs: 6 against 12). Three engines do it, and nothing chooses
between them yet:

| Engine | Transform | Sound while | Otherwise |
|---|---|---|---|
| `fft_batch_mul` | the 16-bit FFT, checked as `fft_entry` is | `fft_batch_sound` | term by term (`mul_dyn`, `sqr_dyn`) |
| `ntt_batch_mul_dyn` | the three primes' NTTs, exact | `ntt_batch_sound` | term by term (`mul_dyn`, `sqr_dyn`) |
| `ntt_batch_mul_static<N>` | the same in `[u64; N]`, wrapped where a size doesn't fit | `ntt_batch_sound`, and a span within N | term by term (`mul_static`, `sqr_static`) |

They share the forms, the split of a term's shift, the pre-shift solver, the write of an output and
the term-by-term path. What differs is the digit a transform works in (`BatchDigits`: 16 bits on the
FFT, a limb on the NTT) and how its soundness limit counts a term.

### Shifts

(`BatchShape`; the user's designs of 2026-11-15 for the FFT and 2026-11-16 for the NTT.) A term's
shift is spent in four places, and only one of them costs the transform anything. With w the bits of
the engine's digit:

    sh = pre_a + pre_b + w·d + ρ + base − down

| Part | Range | Where | Cost |
|---|---|---|---|
| pre_a, pre_b | 0 to w − 1, one an input | the input's limbs are shifted up before its transform | a shifted copy |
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

**The limb a pre-shift carries into.** A pre-shifted input can be a limb longer. Its batch is sized
both ways: if the carried limbs change the transform's size (any of the three, on the NTT) they are
**stripped** (`strip`), each input transformed at its own length; otherwise they stay in. It matters
at the common lengths: with l a power of two and full top limbs, a square of a pre-shifted input
needs one digit more than a transform holds. Stripped limbs go back as the output is written
(`batch_finish`), with y = y′ + o·β^l for the operand and its limb (β = 2^64, o < 2^w):

    y_a·y_b = y′_a·y′_b + o_a·y′_b·β^(l_a) + o_b·y′_a·β^(l_b) + o_a·o_b·β^(l_a + l_b)

each times the term's own 2^(w·d + ρ) and sign: an `add_mul` or `sub_mul` pass apiece
(`batch_acc_mul`), two where the multiplier passes a limb. The last is o_b times the multiplier
o_a·2^bits, as the two limbs' product with a shift can pass 128 bits on the NTT.

**Writing an output** (`batch_finish`, both engines). What the transform fused goes into a working
sum as two's complement, since it can be `down` bits longer than the output and carries a sign. It
is the output's limbs above its base, two more, and one for each whole limb of `down`
(`batch_acc_len`): two spare limbs hold a sign and 127 bits, which covers the FFT's 45 and not the
NTT's 189. The stripped limbs' parts are added there; then the sign comes off and it is shifted
into place. A term's coefficients stop below its value's top bit, which `batch_out_lens` leaves
room for, so nothing is cut off.

**Term by term** (`batch_terms`): each distinct product once, added into or taken from every output
that has it (`add_buf`/`sub_buf` when limb-aligned, `add_mul`/`sub_mul` by 2^bit otherwise) under a
signed top word. Exact at any size and shift. `batch_terms_dyn` takes its products from `sqr_dyn`
and `mul_dyn`, `batch_terms_static` from `sqr_static` and `mul_static` in one buffer of N limbs.

`BatchSplit` forces how the shifts are split: `Solved` is the solver's and what the engines do;
`Pre(..)` takes the pre-shifts as given (any under a digit's bits are valid, being another split of
the same shifts); `Scaled` takes none and bases each output at its least-shifted term, so every
leftover bit is scale. That last one is the only way to walk a batch's coefficients past a bound at
a size schoolbook can still check.

The solver runs on every call whose shifts don't agree mod w, and costs a few dozen evaluations of
the forms on the FFT and about four times that on the NTT (it tries each constant under w). Forms
are usually constants, so it could run once at compile time; it doesn't yet. Each candidate is
scored once, and a start both roundings give is searched once. Its rows and pivots are on the
stack (a row a term at most), so the static engine allocates nothing.

An engine's largest transform is one number handed to the shape builder (`batch_shape_for`'s
`max`: `FFT_BATCH_MAX_SIZE`, `NTT_BATCH_MAX_SIZE`, or a static engine's N). A batch past it is not
sound, and a carried limb is stripped where keeping it would pass it. `NTT_BATCH_MAX_SIZE` is read
from the primes, not assumed: each prime's largest transform is the radices to the powers they
divide P − 1 by (`NTTPrime::MAX_SIZE`), and the batch's limit is the least of the three, the third
prime's 2^46·3^4·5^2 limbs. Up to it `find_ntt_size` has an answer for every prime; one limb past
it, it has none for that prime.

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
were transformed, shifted and stripped (nothing wraps in a batch; `fft_fold_value` is the half it
shares with `fft_fold_agrees`). It vouches for the transform, not for what is put back afterwards.
Debug builds or `FFT_RESIDUE_CHECK` check the written output's residues against the form's true
shifts, which covers the stripped limbs and the move down. An output that fails either is redone
alone, term by term, after the transforms' borrow of `FFT_CACHE` ends. A wrong output redone is
still a right answer, so the tests assert routes, not only results.

**Writing an output.** With no move down and no stripped limb (`fft_batch_write`, every batch whose
shifts agree mod 16) the working sum is skipped: `fft_accumulate_signed` gives the limbs and a
signed carry straight into the output; the carry extends over any limbs the transform doesn't reach,
a negative total is negated into a magnitude, and the base's bit part shifts it into place.
Otherwise `fft_batch_write_shifted` fills the working sum for `batch_finish`.

| Entry | Role |
|---|---|
| `fft_batch_mul` | the checked engine |
| `fft_batch_mul_at(.., split, gate, fold)` (crate) | a forced split, either guard off, and each output's `BatchRoute` (`Fft`, `Terms`, `FoldRedo`, `ResidueRedo`), for the tests |
| `fft_batch_mul_raw`, `fft_batch_mul_raw_at(.., split)` (doc-hidden) | the FFT's own outputs and each one's `FftRounding`, no check or redo |
| `fft_batch_shape`, `fft_batch_shape_at(.., split)`, `fft_batch_sound` (doc-hidden) | the transform's digits, the split of the shifts, and the bound |
| `batch_mul_terms_dyn` (doc-hidden) | term by term at any shape |

### The NTT engines

The same batch on the three primes' transforms, each prime's share run alone (on rayon behind
`mul.ntt_par_conv`, as a product's three convolutions are): every operand to Montgomery form and
forward once (`ntt_batch_spectra`), then for each output the sum of its terms' products in the
spectrum and one inverse (`ntt_batch_output`).

**Shifts.** A digit is a whole limb, so w = 64:

| Part | On the NTT |
|---|---|
| pre (0–63 bits an input) | a shifted copy; the limb it carries into is nearly a whole one, kept or stripped by the rule above |
| d limbs | the twiddle w^(d·j). The spectrum is in natural order and the table holds every power of the root, so it is the table read at a stride of d (`twidles_iter::<1, NTTForward>(d)`) |
| ρ (0–63 bits) | the constant ±2^ρ mod p, folded into the twiddle: exact |
| base, down | the output shifted as it is written |

**The bound** (`ntt_batch_sound`, a soundness limit, never a knob): for every output the sum over
its terms of min(l_a, l_b)·2^ρ stays under `NTT_COEF_ROOM` = 2^58, on the limbs as transformed. A
limb product is under 2^128, so a coefficient stays under 2^186 either side of zero. With nothing to
scale that is 2^58 limb products, which no memory holds; what the bound really limits is ρ, to
58 − log2(limbs) bits. A batch outside it goes term by term whole.

**Signed sums.** A coefficient can be negative, which a product's never is, and the CRT returns a
value in [0, P1·P2·P3). So each coefficient gets 2^186 added mod p before the CRT, which puts it in
(0, 2^187), under the primes' product (over 2^187, asserted at compile time). `ntt_accumulate`,
unchanged, then sums the three-limb values into the working sum, and the 2^186s come off together:
2^58 at limb j + 2 for coefficient j (`ntt_batch_accumulate`). What is left is the two's-complement
sum `batch_finish` takes.

**`ntt_batch_mul_dyn`.** Each prime's transform is its own `find_ntt_size` of the span, on the
per-thread table a product uses (`dyn_ntt_table`). Debug builds assert each output against the
residue verifier, as `mul_dyn` does an NTT product.

**`ntt_batch_mul_static<N>`.** Every buffer is `[u64; N]` on the stack. Its capacity is its
outputs': `CapacityError { min_n }` when one's `batch_out_lens` passes N. A batch whose coefficients
span more than N limbs while its outputs fit goes term by term: an output moved down by its inputs'
pre-shifts can span a limb or two more than it holds. Where keeping the carried limbs would pass N
they are stripped. N under 4 goes term by term too (the working sum, up to N + 4 limbs, sits on
two buffers).

Each prime decides for itself, as their sizes differ. One with a size for the span inside N runs
as the dynamic engine does. One without **wraps, then unwraps**, in its own residues
(`ntt_batch_unwrap`). The product's chunking doesn't carry over: it transforms the short operand
again for every chunk, and splitting every input in two would cost 2·I forward and 3·O inverse
transforms. With M that prime's largest size inside N (`find_ntt_size_for_split`; the span S is
under 2M, as powers of two are sizes):

1. **Wrap.** The whole batch at cyclic length M: an input longer than M folds onto itself, limb
   shifts are twiddles of the M-th root. With c_j the true coefficients it gives
   w_i = c_i + c_(i+M) mod p. Every input is transformed once.
2. **Unwrap.** The coefficients at M and above depend only on each operand's top limbs: a term
   spanning s limbs reaches them through the top s − M of each operand. A second, small batch runs
   on those top slices (each input's is the longest a term needs of it, transformed once), each
   term twiddled so that its own cut, where index M falls in the product of its slices, lands on one
   index. Its coefficients from there up are c_M, c_(M+1), … mod p, exactly; those below are
   discarded.
3. **Fix.** c_(M+u) is written at M + u and taken off w_u, rescaled to M's scale as
   `acc_scaled_cyclic_convolution` rescales a chunk. The residues are then the true ones at a
   declared size M, so the bound, the bias and `ntt_accumulate` are as in the fitting case.

The small batch takes between 2 and 3 times S − M points. It always fits N: checked for all three
primes at every N to 40,000 (`test_ntt_batch_unwrap_fits_every_n`; computed to 200,000), where it is
40% of the main transform at worst (N = 23) and a fifth at most past 4096 limbs, a prime's sizes
there being at most 6.7% apart. The engine asserts it.

Stack, in arrays of N limbs: 3·O residues, I shifted inputs, two for the working sum, and for each
prime I spectra, a table, scratch and one more when it wraps: 3·O + 2·I + 5 on one thread with the
primes in turn, which is 0.7 MB at N = 4200 with four inputs and three outputs. With the primes on
rayon each one's share is on its worker's stack. Not reduced, and the tests run it on a thread with
room.

| Entry | Role |
|---|---|
| `ntt_batch_mul_dyn` | the dynamic engine |
| `ntt_batch_mul_dyn_at(.., split)` (crate) | a forced split, and each output's `BatchRoute` (`Ntt`, `Terms`) |
| `ntt_batch_mul_static<N>` | the static engine |
| `ntt_batch_mul_static_at<N>(.., split)` (crate) | a forced split, and each output's `BatchRoute` (`Ntt`, `NttWrapped` when any prime wrapped, `Terms`) |
| `ntt_batch_shape`, `ntt_batch_shape_at(.., split)`, `ntt_batch_sound` (doc-hidden) | the span in limbs, the split of the shifts, and the bound |
| `batch_mul_terms_static<N>` (doc-hidden) | term by term on the static products |

## The NTT

Montgomery arithmetic over three NTT-friendly primes (P1, P2, P3), recombined by CRT. Radix-2, -3
and -5 butterflies, so transform sizes are 5-smooth. Twiddles: `StaticNTTTwidles<N, P>` at compile
time; `DynNTTTwidles<P>` computed at run time and cached per thread by size. Static entries handle
transforms larger than N (N not 5-smooth) through `ntt_chunked_convolution`, which emulates the
declared size with rescaled sub-transforms clamped to N. The three primes' convolutions and the
transforms' internal splits run on rayon behind `mul.ntt_par_conv`, `mul.ntt_par`,
`mul.ntt_par_radix3` and `mul.ntt_par_radix5`, swept through the NTT entries. In debug builds
`mul_dyn`, `sqr_dyn` and `ntt_batch_mul_dyn` assert every NTT result against the residue verifier.
A static batch whose transform passes N does not chunk: it wraps and unwraps
([The NTT engines](#the-ntt-engines)).

## The residue verifier (`verify.rs`)

Linear-time checks of products mod the NTT primes (together about 2^188). `Residues::of(x)` folds x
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
  `base.limb_adx` crossovers.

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
  at a transform's cost. Splitting one output's terms across inverse transforms would also keep a
  many-term output on the shared FFT up to a single product's limit. The inputs' forward
  transforms on the pool, and the pre-shift solver at compile time. The engines stand alone
  (2026-11-16): no dispatcher, the FFT engine's redo still goes term by term and not to the NTT
  engine, and nothing is timed or tuned (`tuning_implementation.md`).
- **Thread-aware FFT/NTT dispatch.** The FFT runs on one thread and the NTT's primes on the pool.
  Past 2^19 digits the 8-thread NTT ties or wins at some sizes, so raising a limit needs this as
  well as a new answer to the 2^48 bound.
- **Middle and high products against a full product (2026-08-09).** A middle product costs
  0.57–0.65 of the full product of its own operands in the schoolbook and NTT ranges, but 1.2–2.3×
  an n × n product in the transform range. A high product saves only in the schoolbook range (0.66–0.69
  of a full product at 16–32 limbs); the guarded path costs one full product.
- The schema's defaults for mul's sweeps are the i7's 2026-10-27 values, measured at
  `find_fft_size`'s old sizes. Any target without a preset runs on them until it is tuned.

The reports these came from (`mul_cutoff_tuning.md`, `multiplication_band_benchmark_report.md`) are
in git history at `fee4f90`, with their harnesses at `faa9971`.
