# exp, ln, theta, the AGM and the constant caches

`src/utils/trans.rs` (including inline `theta_plan`) and `consts/`. Their knobs are sections `exp`, `ln`, `agm`,
`theta` and `consts`. The theta–AGM logarithm's mathematics is in `ln_agm.md`; the series
evaluators under exp and ln are in `series.md`. Numbers are the M1's unless noted.

## Conventions

- A fixed-point argument `x` with scale `m: i64` means X = 2^(64m)·x with x's **top** limb its
  integer part: m = 0 is X in [0, 2^64), m = −1 a full-precision X in [0, 1). m = −(x.len()) puts X
  below an output of x's length. Top zero limbs fold into m (in i128).
- Results are o·2^(64k) with o in [1, 2^64), `out`'s top limb the integer part, and k returned.
- Each public function is a thin wrapper over a `*_reduced` routine that takes its ln 2, division,
  core and high-product functions as `fn` pointers, with pooled scratch (dynamic) or stack scratch
  (static: `StaticScratch`, `scratch.md`). The dynamic entries' serial and parallel paths give
  bit-identical output: slots are filled independently and combined in a fixed order. **A
  static entry has one path**: it runs on the thread it is called on and forks nothing, in a
  build with `std` as in one without (`parallel.md`, "Without std").
- A static entry whose N is too small returns `Err(CapacityError { min_n })` before reading any
  input and leaves `out` untouched. It is a limit of the stack buffers, not an arithmetic failure.
- `*_at` entries (doc-hidden) take a knob's value explicitly, for tests and the tuner.

## exp

`exp_dyn(x, m, out) -> Result<i64, ExpError>` writes o = e^X / 2^(64k). x = 0 gives 1.
`ExpError::Overflow` once k = n/64 would pass i64::MAX (returned early when X ≥ 23·2^64).
`exp_static::<N>` needs N ≥ out.len() + 3 (out.len() + 4 once ln 2's out.len() + 2 limbs pass the
1024-limb table, where it sums them through `ln2_static_unguarded`).

**Reduction** (`exp_reduced`): fast-paths `0 < X < ln 2` and `ln 2 < X < 1` directly without
general division (`OPT-TRANS-01`, −3.0% to −9.8% on small `exp`). For larger X, one exact division
with remainder of ⌊X·2^(64F)⌋·2^g by ⌊ln 2·2^(64F + g)⌋, F = out.len() + 1,
g = `EXP_RED_GUARD_BITS` = 58. The quotient n has at most 3 limbs, so the division is linear in F;
the remainder shifted down by g is r in [0, ln 2), and out = e^r << (n mod 64). r's error is up
to n times ln 2's truncation error, so ln 2 needs about 7 bits past F limbs for n < 2^69: a whole
guard limb is not enough, and guard bits rather than a second limb keep the numerator in
out.len() + 3 limbs. When X is within the error of a multiple of 64·ln 2 either neighbouring k is
valid.

**Small-output Taylor fast path (`exp` v5, `OPT-TRANS-02`).** When `0 < out.len() <= exp.small_taylor_max`
(`0..=16`, tuned to `8` on M1; pure `core` `[u64; 24]` stack buffers) and `r·2^-j < 2^-4`,
`exp_reduced` evaluates `e^u - 1` via a node-free fixed-point Taylor loop (`exp_taylor_small`),
bypassing bit-burst chunk extraction and `series_eval` (−42.7% to −56.3% for `o = 1..4`).

**Squares.** r is scaled to r·2^-j (exactly, by a shift), the core gives u = e^(r·2^-j) − 1 in a
frame of fs = out.len() + ⌈(j + 4)/64⌉ limbs, and `exp_reduced` squares back j times as
u ← 2u + u² through `hi_sqr_*` and fused `add_shl1_buf` (`OPT-TRANS-17`), never forming 1 + u. j
is `exp.<dyn|static>_sqr_bits` (tuned to `12` dynamic / `24` static on M1) less r's own leading
zero bits (`exp_sqr`), and **0 when the core would sum its chunks in parallel**: the squares run
serially while the series they shorten would overlap. The entry tells the reduction whether it
would (`par`, a function: the dynamic one `chunks_par`, the static one never, so a static call
takes the squares at every size). The static entry takes the squares only when N has room
(N ≥ fs + 3).

**The core** `exp_dyn_entry(x, m: u64, out)` is bit-burst e^x − 1 for a fraction
x·2^(−64(m + x.len())) < ln 2; it returns the zero limbs above `out`. It takes x's top bit, then
chunks of its remaining bits (stored in a stack buffer `parts` with an early exit in
`exp_dyn_entry`, `OPT-TRANS-03`), combined as (1 + a)(1 + b) − 1 (`exp_combine`). Each chunk spans
[s, ~2s) of its own offset s (`chunk_width`), except that the first is at least
`exp.dyn_chunk_min_bits` (serial, `64` on M1), `exp.dyn_chunk_par_min_bits` (parallel on a pool
of two or more threads past `exp.dyn_chunk_par_work`, `16` on M1; split under `exp` v5 /
`OPT-TRANS-05`), or `exp.static_chunk_min_bits` (`64` on M1) wide: near x's top the factorial, not
the offset, sets the term count, so narrow chunks cost as much as wide ones serially, while
parallel chunks benefit from smaller first chunks (`16` bits) so more work overlaps on the pool.
`chunk_bits` extracts every chunk into one scratch buffer up front. `exp_series::<V>` sums each
series into its slot through `series_eval_dyn`/`series_eval_static` (the private `Eval` trait): an
`Engel::<Exp>` context when the bits are a single 1 (the top bit always is), otherwise
`Hyper::<Exp>`. The top bit's series runs on its own, straight into the result. Static
`exp_chunk_static` writes directly into a caller out-slice instead of returning `[u64; N]` by
value (`OPT-TRANS-04`).

**The term counts.** Each chunk's series finds its count by a search on `Exp::tail_bits`
(`series.md`: doubling, then bisection), whose bound for n terms is (n − 1) s plus a lower
bound on log2 (n − 1)!: Stirling's, less half a bit (`exp_log2_fact`). An exp of 2 limbs has 4
chunks and asks that bound 26 times past the first term, one of 30 limbs 8 chunks and 70
times, so what the bound costs is the call's: as a float logarithm each it is 4% of an exp of
2 limbs at `std`'s speed. Static code cannot call `std`'s, and both families share the bound
so that a build without `std` counts the same terms. Two things keep it cheap:

- The bound's logarithm is `fmath::log2`: the exponent's bits and a polynomial, good to 16
  bits and never over the true logarithm, so the bound is still one. It loses (m + 1/2)
  1.6e-5 of a bit to it at m terms, under a bit to 60,000 terms, where one more term is worth
  log2 m + s bits: a count is the fewest or, rarely, one more.
- Under 1,024 terms the bound is a table (`EXP_LOG2_FACT`, 2 KB) that `exp_log2_fact` itself
  makes at compile time: the same counts to the bit, and no logarithm at run time on a frame
  under about 300 limbs, in both families.

Raw, the i7, 2026-12-03, `exp_dyn` at 2, 8 and 30 limbs: 3,389, 6,593 and 21,616 ns; with
no table and the quick `log2` each step 3,545, 6,848, 22,111; with `std`'s `log2` each step
3,544, 6,845, 22,201; with `fmath::log2` as first written (a series to 2e-15) 3,922, 7,394,
23,117. Every output of the gate's items is the same under all four.

**Parallel chunks**, decided once per call: `chunks >= 2 && chunks * v >=
exp.dyn_chunk_par_work` (`2048` on M1) on a pool of two or more threads, v the result's working
limbs. Precision alone predicts badly, since leading zero limbs shrink per-chunk work. The static
twin (`exp_static_entry::<N>`, N ≥ out.len() + 3) sums the top bit's series, then each chunk in
turn, on the thread it is called on (until 2026-12-03 each chunk had a scoped thread:
`parallel.md`, "Without std"). Static matches dynamic exactly on almost every input and within 1 in
the last limb otherwise.

## ln

`ln_dyn(x, m, out) -> Result<(i64, bool), LnError>` writes o with |ln X| = o·2^(64k) and returns
(k, negative). X = 1 zeroes `out` and returns (0, false); X = 0 is `LnError::Zero`.
`ln_static::<N>` needs N ≥ out.len() + 4.

**Reduction** (`ln_reduced_norm`, sharing `LnNorm` with the AGM path; `ln` v9): X is normalized to
u = X·2^-e in [1, 2), except that X in [1/2, 1) stays u = X with e = 0, since −ln 2 + ln 2X would
cancel without bound just below 1. δ = |u − 1| comes straight from x's limbs (`Delta::extract_win`,
contiguous slice copy + shift/invert under `OPT-TRANS-16`). Two reduction modes apply:
- **Stronger `u' * exp(z)` reduction (`OPT-TRANS-09`)**: for `o >= 16`, `sqrt_a > 0`, and
  `lead < 20` (where `u'` is not already within `2^-20` of 1), replaces the square-root chain with
  a 1-limb 52-bit approximation `z ≈ -ln(u')` (`u' ∈ [1/2, 1)`) computed in pure `core` via
  `neg_ln_half_to_one` (two `fmath::sqrt` calls + an 8-term odd polynomial), one `exp_entry` call
  giving `E = e^z - 1`, and one `hi_mul` giving `u' · (1 + E) = 1 ± δ'` with `|δ'| < 2^-49` and
  zero division (static stages kept disjoint and `#[inline(never)]` so `min_n = o + 4` is
  preserved; −21.1% on `ln_series_dyn/512`, −5.7% to −11.5% on `ln_static`).
- **Square-root chain** (below `o = 16` or near 1): takes j = ⌊A·log2(64·out.len())⌋ square roots
  (`ln.<dyn|static>_sqrt_a`), less the bits by which u already sits near 1; each is one
  `sqrt_approx_*` of 4y·B shifted right 33 bits.
The core runs on δ', and `ln2_combine` computes |ln X| = |e·ln 2 ± 2^j·L| with ln 2 at o + 2
limbs (fast-pathing `c == 0` to skip `ln 2` fetch/multiply and `|c| == 1`, `OPT-TRANS-10`).

**The core** `ln_dyn_entry(x, m: u64, neg, out)` is |ln(1 ± δ)| = 2 atanh(z), z = δ/(2 ± δ), for
δ < 1 (δ ≤ 1/2 when neg). Chunks split z, not z², because atanh has an addition rule:
atanh(z) = atanh(a) + atanh((z − a)/(1 − za)). `ln_chain` keeps the residual as a fraction n/d
updated by n −= a·d, d −= a·n (two short × long high products by one chunk: the chain's `pair`
op), so nothing is ever divided out. The static chain makes the two through `hi_mul_static`.
The dynamic one (`pair_shr_dyn`, 2026-11-19) fast-paths `a == [1]` as a slice shift and bypasses
`batch_mul_dyn` on thin chunks (`OPT-TRANS-08`), asks the batch dispatcher's floor with the three
lengths, and past it runs one batch of the two on one transform of a (five transforms where two
products take six), each output a window from its shift's whole limbs up. A chunk's bits come from
one short division of n's and d's top limbs (`chunk_quotient`, with a 128-by-64 Knuth fast path
for `wd <= 64` and a direct `kq = k` shift under `OPT-TRANS-07`, −12.4% on `ln_dyn/generic/64`), d
rounded up so a ≤ z. The first chunk is the residual's top bit, a `Bbp::<ATanh>` at shift 2k;
later chunks span [s, ~2s) (`ln.<dyn|static>_chunk_min_bits`) as a Hyper `ATanh` over A² (BBP when
A = 1). Each chunk adds 2a exactly and 2a·ATanh(a²) (`ln_chunk`, `ln_chunk_sum`, `mul_shr`). The
chain stops once the residual's top bit passes ⌈64w/3⌉ + 2, where its cubic term is below the
frame, and the tail 2n/d is one `ratio_to_fraction_*`. The dynamic core runs the chain serially
(using inline serial scratch and tightened parallel slot sizing, `OPT-TRANS-03`), then every
series serially or on rayon (`ln.dyn_chunk_par_work`, `2048` on M1) beside the tail.
`ln_static_entry::<N>` needs N ≥ out.len() + 3 and runs the same serial chain, each
`ln_chunk_static` writing directly into caller out-slices (`OPT-TRANS-04`).

**Series or AGM** (`ln_dyn` through `ln_pick.net`; `ln_static` through `ln_agm_serial` →
`agm_wins`): for `ln_dyn`, exact powers of two (`lead == None`) and tail-only inputs
(`lead >= P / 3`) stay on Series so the AGM frame never widens unboundedly; for all other inputs,
`dyn_ln_pick_at` evaluates `ln_pick.net` (`(10, 24, 4)`, inputs `LN_NET_INPUTS`: `log2_o`,
`octave_o`, `log2_lead`, `lead_frac`, `cancels`, `series_rounds`, `log2_agm_g`, `series_par`,
`theta_par`, `log2_threads`, with `pool_width()` queried only past `ln_net_pool`). After
`OPT-TRANS-09` made `ln_series` substantially faster, `ln_series` and `ln_agm` sit in close
contention across `o = 17..4096` (in the 2026-12-21 thorough M1 retune, `ln_pick.net` read `0.54%`
unseen mean / `1.20%` time-weighted, passing its end-to-end gate and approved under Rule 4;
`docs/nn_dispatch.md`). **`ln_static` reads the one-thread rule alone** (`ln_agm_serial`, cutoff
`ln.static_agm_limbs`; `ln.static_agm_par_until` is gone): static code is one thread's, so above
the cutoff `agm_wins` still keeps X near 1, or near any power of 2, on the series longer.
`ln_static` takes the AGM only when N also has room for its frame.

Left unswept on purpose: `ln.*_chunk_min_bits` (2) and `ln.*_sqrt_a` (0.25). Their best values
differ by size, and another square-root scale also moves the series-against-AGM cutoff, so sweeping
it made the whole section flip from run to run.

## theta

`theta_dyn::<T>(x, shift, th2, th3) -> usize` and `theta_static::<N, T>` compute
θ2(q⁴) = 2Σ_{k≥0} q^((2k+1)²) and θ3(q⁴) = 1 + 2Σ_{k≥1} q^((2k)²) for q = x·2^-shift < 1/4 (x
trimmed and nonzero, l = shift − bits(x) ≥ 2, asserted). θ3 keeps k = 1..T and θ2 k = 0..T, T a
const generic up to `THETA_MAX_TERMS` = 16.

- th3 = θ3·2^(64(th3.len() − 1)), top limb the integer part 1. th2 = θ2·2^(64(th2.len() + z)), and
  z = ⌊(l − 2)/64⌋ is returned. Each output is at most 1 unit below the truncated sum.
- The powers follow a compile-time plan (below). Each mantissa is kept normalized with a bit
  exponent, and the powers of 2^-l only decide where a term lands (`ThetaSchedule::place`). One
  backward pass (`Theta::new`) gives each value the widest window among the terms it feeds; a value
  feeding only terms below the frame never runs.
- The dynamic gate (`theta` v4, `OPT-TRANS-14`): under `ThetaMode::Auto`, `theta_dyn` only queries
  `pool_width()` lazily once the frame reaches `theta.dyn_par_limbs` (`647` on M1; `BUG-TRANS-02`,
  `tests/theta_serial_no_pool.rs`). With two or more workers it runs `PARALLEL` threaded; on one
  thread (or below `theta.dyn_par_limbs`) it routes `Auto` straight to the lower-work `SERIAL`
  plan (−15.2% to −18.0% on 1-thread `T = 10` at 300–512 limbs), while preserving exact
  `ThetaMode::Parallel { threads: false }` parity. **The static entry runs `SERIAL`, in order, at
  every frame** (`theta.static_par_limbs` is gone).
- **A level a batch** (dynamic only; `Theta::levels`, gated by `theta.dyn_levels_limbs` = `480`
  on M1 under `theta` v4 / `OPT-TRANS-14`). Where the dynamic entry runs its plan in order (one
  worker) and the frame reaches `theta.dyn_levels_limbs` (eliminating the 150–420 limb regression
  where Karatsuba groups paid batch setup only to run term-by-term, −7.7% to −10.2% at 160 limbs),
  it runs the plan by levels (below, "Plans"): a level's ops that share an operand form one batch
  of windowed products no wider than the group, and an op alone or under the batch floor runs via
  `value`. **Its bits are the batch's**: a window is within a unit under its product where a high
  product is a few units under, so on such a frame an output can differ from the op-by-op one in
  its last limb. Both are held to the same bound.
- Threaded `PARALLEL` is a dataflow with one join (`Flow`): ops dispatch in plan order once their
  operands are done and a slot is free, from a pool of `slots + workers − 1` slots (`SlotPool<'a>`,
  holding `base: *mut u64` + `PhantomData<&'a mut [u64]>` with exclusive `get -> &mut [u64]` for
  each job's output slot and shared `get_ref -> &[u64]` for read-only operands so concurrent
  readers and squares `o.a == o.b` never alias `&mut`, `BUG-TRANS-01`, verified under Miri Stacked
  & Tree Borrows), under one mutex, on `rayon::scope`. Dynamic only (`theta_flow_dyn`): the static
  dataflow on `thread::scope` went on 2026-12-03.
- `theta_static` needs N ≥ max(th2.len() + 2, th3.len() + 1) and T's `SERIAL` plan to fit
  `THETA_STATIC_SLOTS` = 8 (to T = 9; a compile-time assert). Dynamic and static agree within a
  unit.
- `theta_dyn_at`/`theta_static_at` take a `ThetaMode` (`Auto`, `Serial`, `Parallel { threads }`,
  `Levels { parallel }`: either plan a level a batch whatever the frame). The static entry has
  no batch and no threads: `Auto` and `Serial` are its `SERIAL` plan, and a forced `Parallel`
  or parallel `Levels` is the `PARALLEL` plan op by op, in order, where it fits the slots (to
  T = 6; asserted), whatever `threads` says.

### Plans (`trans::theta_plan`)

`ThetaPlans::<T>::SERIAL` and `PARALLEL`, built by integer-only `const fn`s (`MAX_VALUES` = 64).
Value 0 is q; op v makes value v = a·b from two earlier values, a square when a == b; `term` marks
q^(n²). `parallel_plan` is an earliest-finish DP (squares cost 2, products 3). `serial_plan` is a
greedy for least work, each op weighted by the window of the first term it feeds; `SERIAL` takes
whichever of the two does less work. `color` assigns in-order slots, `slots` is their live peak,
`width` the most ops sharing a DP start time. At T = 3 `SERIAL` is 2 4 8 9 16 25 18 36 13 49, about
0.59× the old recurrence's work. Evaluating a plan costs about 0.1 s of compile time at T = 3 and
6 s for all of T = 0..16.

A plan also reads by levels (`levels`): `level[v]` is 0 for q and one past the later of its
operands' otherwise, and `by_level` is the values in level order, a level's ops by their
operands. The planners don't know of levels: they cost a square 2 and a product 3, where a level
as one batch takes a transform for each value it reads and one for each op. Counted so (and
unweighted by the values' windows), op by op against by levels:

| T | `SERIAL`: ops, levels, transforms | `PARALLEL`: ops, levels, transforms |
|---|---|---|
| 3 | 10, 7, 24 → 21 | 10, 6, 25 → 21 |
| 5 | 15, 8, 39 → 32 | the same plan |
| 6 | 18, 9, 44 → 36 | 19, 8, 50 → 40 |
| 8 | 24, 10, 58 → 47 | 26, 9, 70 → 54 |
| 10 | 29, 11, 72 → 59 | 33, 9, 91 → 68 |
| 12 | 36, 11, 89 → 73 | 40, 10, 111 → 83 |
| 16 | 46, 13, 116 → 95 | 59, 11, 167 → 122 |

So the plans as they are share about 18% of their transforms by levels (27% for `PARALLEL` at
T = 16). A planner costed in transforms, which would choose ops for what a level can share, is
not built.

ln's theta term count is a const generic, so `ln_dyn`/`ln_static` call `ln_agm_*_at::<T>` through
`knob_generic!`: a const argument in a normal build, a `match` over the knob's valid values in a
tune build (0..=16 dynamic, 0..=9 static). `ln_dyn` has two counts and selects
`ln.dyn_agm_par_terms` when `theta_dyn` actually runs its parallel plan (`ln_agm_uses_par_terms`:
`threads > 1` and `agm_g + 1 >= theta.dyn_par_limbs`), else `ln.dyn_agm_terms` (`ln_agm.md`).

## The AGM

`agm_dyn(a, b, out)` and `agm_static::<N>` run on integers at one scale (AGM(λa, λb) = λ·AGM(a, b)):
a, b and out share the caller's frame, shorter inputs zero-extended. They write the limit within a
few units and stop on their own. A zero input gives 0; a = b gives a.

- `agm_core` keeps the running a in `out`, with b and scratch buffers at out.len() + 2 limbs.
  Wave 3B (`OPT-TRANS-12`, `OPT-TRANS-17`) carries squares via `hi_sqr`, narrows the working frame
  as `a_k / b_k` shrinks, and computes arithmetic means in place with `avg_asm` (−9.0% to −13.3%
  on 128–512 limbs). Each step takes only the top h = min(t, ⌈t/2⌉ + 2) limbs of the trimmed
  pair's product through `hi_mul_*` / carried `hi_sqr`, larger operand first so swapped inputs
  make the same products; the geometric mean is one `sqrt_approx_*` of that window, read as
  padded. A perfect-square product can come out a unit low. An odd t is read as padded by one more
  limb and the root shifted back 32 bits, exactly.
- A unit in b_k < a_k costs up to about a_k/b_k units of the result, so the frame must give the
  smaller input its full precision. Its zero limbs cost little: trimming skips them.
- Before each step `agm_tail_ready` bounds the term count of the closed-form tail from the bit
  lengths of a, b and a − b; once it is at most `agm.<dyn|static>_tail_terms` (`16` and `4` on
  M1), `agm_tail` finishes: AGM(m + D, m − D) = m·(1 − Σ g_i u^i), u = (D/m)², with `AGM_TAIL`'s
  19 falling dyadics g_i (the inverse of K's series, so the next term bounds the rest). The
  correction C = D·ε·H(u) needs no product by m; ε = D/m is one `ratio_to_fraction_*`, u = ε² by
  `sqr_shr`, evaluated via Paterson–Stockmeyer (`B = 3`) for `terms >= 6` on dynamic AGM
  (`OPT-TRANS-13`, −11.6% to −14.0% on tail evaluation, shifting M1 `agm.dyn_tail_terms` to `16`)
  and Horner through `mul_shr` otherwise, with frames shrinking 2t bits a level. Out is within 2
  units of the limit of the pair the tail starts from.
- The gap doubles each step, so ending j steps early takes about 2^(j−1)…2^j − 1 terms.
- `agm_static` needs N ≥ out.len() + 2. `agm_dyn_at`/`agm_static_at` take the cap (clamped to 19)
  and return (roots, tail terms).

## The theta–AGM logarithm

`ln_agm_dyn_at::<T>(x, m, out)` and `ln_agm_static_at::<N, T>` (doc-hidden) have `ln_dyn`'s
contract. q = X·2^-shift, so no reciprocal of X: ln X = c·ln 2 − π/(4·AGM(θ2², θ3²)),
c = e + 1 + l in i128. `agm_frame` sets the frames (`ln_agm.md` derives them): f = o + 1 fraction
limbs, more when X in [1/2, 2) makes the two terms cancel; l = max(2, ⌈(p + 3)/(4(T + 1)²)⌉);
g = f + 2 + ⌈l/64⌉ limbs for the AGM. The first AGM step takes no root: b1 = θ2θ3 and
a1 = (θ2² + θ3²)/2 (the core's `first` op). The static entry, and the dynamic one below swept
`ln.dyn_agm_first_batch` (`224` limbs on M1; `ln` v9, `OPT-TRANS-11`), make them via
`agm_first_by` using one `hi_mul` (`θ2θ3`) and one `hi_sqr` (`(θ2 + θ3)²/2` via `sqr_shr`, −13.0%
to −19.4% at 128–160 limbs). From `ln.dyn_agm_first_batch` upward, `agm_first_dyn` runs both as
one batch of the two inputs (four transforms where two products take six, each output a window
from limb g up, θ2² + θ3² fused in one and halved), eliminating the old 92–220 limb band loss.
X = 2^e skips the AGM. The static entry needs N ≥ g + 2, which depends on X, so it is checked
after reading X but before touching `out`. Theta terms (2026-12-21 M1 thorough tune):
`ln.dyn_agm_terms` = 6 (serial / below `theta.dyn_par_limbs`), `ln.dyn_agm_par_terms` = 12
(parallel `theta_dyn`), `ln.static_agm_terms` = 6.

## Constant caches (`src/utils/consts/mod.rs`, `consts` v3)

`ln2_dyn` and `pi_dyn` copy requests of up to 1024 limbs from compile-time tables (`ln2.bin`,
`pi.bin`: the same as the static caches', no lock). Past that they share one growable cache each, a
`DynCache<T>` (the series nodes plus the constant with one guard limb) behind an `RwLock` and a
`Mutex`/`Condvar` build gate (`BUG-CONSTS-01`, `BUG-CONSTS-07`). One thread extends the cache at a
time. A plain thread that misses meanwhile waits for it. A pool worker never waits: the build could
be suspended lower on its own stack, at a `join` that stole this request, or need this worker for
its tasks. It builds a private copy instead. A build that starts on a worker already inside one
runs on a pool of one thread (`run_build`), which has nothing to steal, so builds never pile up on
a stack. The unwind-safe `BuildGuard` preserves prior valid nodes on panic. On a cache miss,
`cached` grows the cached precision geometrically by **`1.25×`** (capped at `PI_MAX_CACHE_LEN` =
`7_102_912` for π, `OPT-CONSTS-02`), eliminating `O(N^2)` rebuilds under monotonic precision
growth.

- **ln 2 (`consts` v3, `OPT-CONSTS-01`)** uses a 3-Hyper Machin-like formula:
  `ln 2 = 18 atanh(1/26) - 2 atanh(1/4801) + 8 atanh(1/8749)`, split into the exact $n=0$ rational
  `29_100_567 / 42_003_949` (`ln2_c0`, zero hardware `udiv` in asm via 32-bit constant-divisor
  multiplies) plus three Hyper series (`Ln2A1`, `Ln2A2`, `Ln2A3`: `3.59×` fewer terms than the old
  4-BBP base-64 formula, **1.90×–2.15× faster `ln2_build`** and 37%–51% faster `ln2_static`).
  `ln2_share` scales a copy of the top limbs of Q in a single pass via `mul_set` (`OPT-CONSTS-06`),
  and the three shares are extended and finalized in parallel via nested `join2`.
- **π** from one Chudnovsky Hyper series (`Pi`; fits u128 below about 9.6M terms, with tightened
  `Pi::tail_bits` `1104/10000` under `OPT-CONSTS-07` and `u128` overflow bounds under
  `BUG-CONSTS-05`). `pi_denominator` truncates Q·2^(15t) and P to one limb past the output and
  forms T = 13591409·Q′ − P′ via single-pass `mul_set` (`OPT-CONSTS-06`); then one
  `sqrt_approx_dyn` (`pi_root`), one product and one `div_dyn`. `pi_static_sum` goes through the
  same denominator, then V = Q′/T′ by `ratio_to_fraction_static` and π = 426880·√10005·V as one
  `hi_mul_static`. It matches `pi_dyn` exactly.
- Static: `ln2_static::<N>` and `pi_static::<N>` copy the tables up to 1024 limbs and sum from
  scratch past them, needing N ≥ out.len() + 3 (`ln2_static_sum` and `pi_static_sum` write into
  `StaticScratch` out-slices instead of returning `[0; N]` by value, `OPT-CONSTS-04`, halving
  `pi_root_static` stack). `ln2_static_unguarded` skips the guard limb (out.len() + 2, possibly a
  few ulps low) for `exp_static`.
- Term counts come from the series' tail bounds through `range`, a limb past the output
  (`ln2_ends`, `pi_end`). Below the tables the series paths match them exactly
  (`test_const_series_match_tables`). `utils::shifted` uses a fused single-pass copy+shift
  (`OPT-CONSTS-08`).
- **Parallel builds.** Dynamic: when new·(cached² + HALF²) ≥ CUTOFF·HALF² in output limbs
  (`cache_par`, saturating; `consts.dyn_ln2_par`/`_half`, `consts.dyn_pi_par`/`_half`). Serial
  dynamic `pi_dyn` never starts rayon (`tests/pi_serial_no_pool.rs`). ln 2 runs its three shares
  with nested `join2`. π spawns its series into the pool with `rayon::in_place_scope` (on two or
  more threads) while **the caller builds the root, so the root's FFT plans stay in the caller's
  thread-local cache** (on a worker they cost small warm extensions 4–20%). Static: none.
  `ln2_static_sum` adds its three shares in turn and `pi_static_sum` runs its series, then its
  root (their scoped threads and `consts.static_ln2_par`/`consts.static_pi_par` went on
  2026-12-03).
- Regenerate the tables with `cargo run --release --example gen_ln2 [-- <limbs>]` and `gen_pi`.
  They write the dynamic series' output one limb past the table, less that limb.

## Facts to know when measuring

- **Every exp workload takes `check_items::EXP_FRACTION`** (m = −1). m = −(n) computes e^X = 1
  exactly in a microsecond: until 2026-11-11 every exp item, sweep and gate in the tuner timed that,
  so any `exp_dyn`/`exp_static` figure taken through them before that date is of a no-op. When a
  whole-call workload is suspiciously fast, or every candidate of a sweep ties, check that the call
  computes something.
- On one thread `ln_dyn` takes 1.2–2.2× `exp_dyn`'s time (about 0.96× at 256 limbs).
- Parallel chunks lose to one thread below about 128 limbs even with the squares on both sides.

## Findings not acted on

From profiles below 1024 limbs (i7, 2026-10-24) and of `agm_dyn` (M1, 2026-11-02). Items since
done (ADX rows, Knuth rewrite, Karatsuba square tier, no rayon entry on one thread, wrapped
remainder, reciprocal carry, closed-form tail, `u' * exp(z)` ln reduction `OPT-TRANS-09`, small-`o`
exp Taylor loop `OPT-TRANS-02`, 128-by-64 `chunk_quotient` `OPT-TRANS-07`, carried `hi_sqr` +
narrowed frame in `agm_core` `OPT-TRANS-12`, Paterson–Stockmeyer `B = 3` in `agm_tail`
`OPT-TRANS-13`) are left out.

- **Multi-prime reduction** (Johansson 2022): cache ln p for a few small primes to replace exp's
  squares and ln's `u' * exp(z)` reduction with one division.
- **Fewer allocations at tiny sizes** for dynamic `ln`: nodes from pooled scratch, or a node-free
  single-leaf path.
- **Folding the AGM tail into the logarithm's own last step** (about 2%).

## Known issues

- **A static entry's stack is its caller's.** `exp_static` and `ln_static` take about 80 N to
  120 N limbs of it in a release build (0.7 MB at N = 1100, 15.7 MB at N = 16600) and two to
  three times that in a debug build (`scratch.md`, "Stack depth"). `ln_static_at::<16600>` and
  `ln_agm_static_at::<16600, 6>` at 16384 output limbs, and `exp_static::<16600>` at 16592,
  which overflowed a forked worker's stack until 2026-12-03 whatever the caller's, run on a
  stack that holds 16 MB: there are no workers.
- *(Fixed in `BUG-SERIES-02`)* `ln_dyn_at` (the series path) no longer trips
  `ratio_to_fraction_dyn`'s `"finalize expects S < 1"` assertion for `X = 1 + δ` with a multi-bit
  `δ` far below 1 (`fixed_bugs.md`).

The reports these came from (`trans_profile.md`, `agm_profile.md`, the exp and constant-cache
sections of `bin_split_cutoff_tuning.md`) are in git history at `fee4f90`.
