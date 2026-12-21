# Series evaluation (`src/utils/series.rs`)

General evaluators for BBP, Engel and Hyper series: reverse Horner, rectangular splitting (rect)
and binary splitting, with a dispatcher over them. They are for users' series and for more of this
library later, not helpers of exp and ln. How the knobs are measured is in `tuning_system.md`; the
record of how the equations were found is in `tuning_implementation.md`. Numbers are the M1's.

## Series kinds and contexts

Each kind has a narrow trait (`BBPSeries`, `EngelSeries`, `HyperSeries`: u64 coefficients) and a
wide one (`WideBBPSeries`, …: `p`/`q`/`r` return u128 and take a u128 index). Every narrow series is
a wide one through a blanket impl, and the nodes are bounded on the wide traits. A type implements
one of the two; with both in scope, call `<T as BBPSeries>::q`. Each kind trait requires:

- `const START`, the first term's index. Term n is weighted 2^(−k(n − START + 1)), with
  x^(n − START + 1) for Hyper.
- `tail_bits(n, s)`, a lower bound on −log2|R_n| for the tail from term n at decay s. 0 is always
  valid; any valid bound is correct, a monotone one gives the fewest terms.

A typed context picks the kind: `Bbp::<S>::new(shift)`, `Engel::<S>::new(shift)`,
`Hyper::<S>::new(x, shift)?`. A context of the wrong kind for its series is a compile error.
`Hyper::new` returns `HyperCtxError` unless x is trimmed and nonzero with x·2^-shift ≤ 1/2. A series
with two kinds (`Exp`: Engel and Hyper; `ATanh`: BBP and Hyper) is picked by the context. The
sealed `Series` trait maps a context to its dynamic and static nodes, derives the decay s (the
shift, or shift − ⌈log2 x⌉ for Hyper) and gives `zeros()` (= `tail_bits(START) / 64`) and
`range(bits)` (the fewest terms whose bound reaches `bits`, by doubling then bisection; panics past
2^40 terms). That search asks the bound about 2 log2 n + 2 times for n terms, so **a bound must
be cheap**: a float logarithm in it is felt on a short series (4% of an exp of 2 limbs at
`std`'s speed). `ATanh`'s is integer arithmetic; `Exp`'s reads its bound on log2 m! from a
table made at compile time by the bound's own function, whose logarithm is the quick
`fmath::log2`, which errs under, as a bound's must (`trans.md`, "exp").

## Entries

- `series_eval_dyn(ctx, out) -> (bool, usize)` and
  `series_eval_static::<N, C>(ctx, out) -> Result<(bool, usize), CapacityError>` sum to
  64·(out.len() + zeros) bits, write out = S·2^(64(out.len() + zeros)) within 2 units, and return
  (S < 0, zeros). Callers keep their own guard limbs and size `out` with `zeros()` first. The static
  entry returns `CapacityError` before touching `out` unless out.len() + 2 ≤ N and a Hyper x fits N.
- `series_eval_dyn_at`/`series_eval_static_at` (doc-hidden) force an algorithm.
- `series_eval_range::<N>(ctx, a, b, zeros, out) -> bool` (doc-hidden, node level) sums an explicit
  range, for tests. `series_eval_at` forces an algorithm there and panics on an ineligible one;
  `rect_dyn_m`/`rect_static_m` force rect's block length.
- `bin_split`/`bin_split_tree` build a node; `bin_split_tree_at` takes explicit `SplitCutoffs`. The
  constant caches call these directly, as π needs its node's P and Q.

Horner and rect agree with the exact sum within one unit of out's last limb, not bit for bit with
binary splitting.

## Binary splitting

Six nodes: `DynNode{BBP,Engel,Hyper}` (exact `Vec`) and `StaticNode{BBP,Engel,Hyper}<N>`
(`StaticPQ<N>`, `StaticR<N>`, and `StaticHyperCtx<N>` backed by `[MaybeUninit<u64>; N]` with
prefix-only initialization under `OPT-SERIES-05`, avoiding full `[0; N]` zero-fills on every tree
level; low bits dropped). A leaf whose values all fit u64 runs the narrow kernel through the
`Narrow<S>` view; any other leaf runs a wide kernel, one term a step (`mul_prim2`, two-limb
carries). Hyper leaves skip computing `R` when `last` is true (`need_r = !last`, `OPT-SERIES-06`).

**The tree rule.** A tree splits `[a, b)` while it has more than `Node::leaf_terms()` terms and
`Node::limbs` (an O(1) estimate of the node's largest part, capped at N for static nodes) is at
least `Node::leaf_limbs()`. Those return the node kind's knobs (section `bin_split`:
`<dyn|static>_<bbp|engel|hyper>_leaf_limbs`, `<dyn|static>_hyper_leaf_terms`); `SplitCutoffs::of`
reads them once per tree. Any cutoff is correct.

- *Why limbs.* A leaf step costs O(current length) and a merge its products: both follow the node's
  size, and bits per term vary by orders of magnitude between series. A term cutoff tuned on ln 2
  lost up to 5× elsewhere.
- *Why Hyper also keeps a term floor.* With a wide x each leaf step is a full multiplication, so a
  leaf of t steps costs about t²·M(s)/2 against a merge's M(t·s/2): the crossover sits at a few terms
  whatever the width.
- Sparse BBP and Engel (shift ≥ 64) prefer smaller leaves in limbs than dense ones, as their merges
  are cheap unbalanced products. Static leaves don't grow with N.

**Parallel splits.** The same estimate against `bin_split.dyn_par`, on a pool of two or more
threads. A split started at a caller's top level (`utils::in_section` false; from outside the
pool it has to wake it) also needs `bin_split.dyn_par_work` of limbs × terms
(`SplitCutoffs::splits`): a 2-term tree at 1024 limbs took 15.8 µs split against 2.1 serial.
Nested in a section the limb gate alone decides. A `set_threads` member pays no wake at its top
level and is held to the same rule (`parallel.md`). Inside a merge the pool is the batch
engine's: its transforms run side by side behind its own gates (`mul.md`, "What runs side by
side"), and a merge it sends term by term makes its products in turn. (Until 2026-11-19 a
merge's two products ran side by side from a knob of the merge's own, `bin_split.dyn_merge_par`,
which went with `bin_split` version 4 in the retune of 2026-11-20.)

**A dynamic merge is one batch** (2026-11-19, the user's say: "Fuse always"; the batch
engine: `mul.md`, "Batched products"). Past the batch dispatcher's floor a merge is one call of
`batch_mul_dyn` (`merge_batch`), P's two products fused in one output beside Q and Hyper's R:

| Family | Inputs | Outputs | Transforms (each product alone) |
|---|---|---|---|
| BBP (`bbp_forms`) | lp, lq, rp, rq | P = ±lp·rq·2^sh ± lq·rp, Q = lq·rq | 6 (9) |
| Hyper (`hyper_forms`) | lp, lq, lr, rp, rq, rr | P = ±lp·rq·2^sh ± rp·lr, Q = lq·rq, R = lr·rr | 9 (12) |
| Hyper, a right child with no R (`hyper_last_forms`) | lp, lq, lr, rp, rq | P, Q | 7 (9) |
| Engel (`engel_forms`) | lp, lq, rq | lp·rq·2^sh, Q = lq·rq; the merge adds rp | 5 (6) |

- *The engine decides.* The dispatcher (`batch_pick.net`, replacing `BatchEq` since 2026-12-01)
  takes the fused batch on shared transforms, the merge's products apart on the transforms they
  share, or term by term, and its engines run on the pool behind their own gates (`mul.md`, "The
  pick", "Products apart"). The merge has no choice of its own past the floor and no sum of its
  own for BBP and Hyper: P comes back whole with its sign. Engel's rp is no product, so its merge
  still adds it (`p_sum`).
- *One transform size a fused merge.* A fused component's transforms are all sized for its
  longest shifted term, which is P. So fusing trades an inverse transform for size: by
  transform points it gains where the shift is small beside Q's bits a term and loses where
  it is wide (a bit-burst chunk, π's series), and on a pool it loses at any shift, as the
  inverse it saves would have run beside another. There the dispatcher takes the products
  apart, each on an inverse of its own at the longest product's length ("Measured", below).
- *Under the floor* (`merge_floored`: `batch_floored` on the parts' longest, the forms' terms
  and transforms, which reads two knobs and no limb) a merge multiplies each product on its own
  and sums P itself (`dyn_merge_own`, `dyn_p`, using `DynScratch` for `u` and an empty-operand
  fast path under `OPT-SERIES-06`). The dispatcher's entry costs 0.13 µs, which is a third of a
  merge of 16-limb parts. A merge's forms all have at most half as many terms as transforms, so
  the floor is `batch.sparse_to` (132 limbs in the 2026-12-21 M1 preset).
- *A node's bits are what they were:* each part is exact on every route.

**Measured** (M1, 2026-11-19, against master `3ddf9bb`, whose merges shared their plain
products; a fresh process a reading, six to ten paired rounds, the machine in use: one
thread's ranges are within ±1%, the pool's ±10%). No output of the 251 `tuning_bias` items
changed, in any thread mode. New ÷ master, at three or four sizes (limbs of the output for the
entries, of P for the trees), with the dispatcher's three ways and its pick priced as the pool
will run it (`mul.md`, "Products apart"):

| | Sizes | One thread | Eight threads |
|---|---|---|---|
| `ln2_dyn` | 1,500, 6,000, 25,000, 100,000 | 0.98, 0.92, 0.97, 0.97 | 0.98, 0.97, 0.99, 0.96 |
| `pi_dyn` | the same | 1.07, 1.00, 0.98, 1.00 | 0.96, 0.91, 0.92, 0.98 |
| `exp_dyn` | 2,000, 8,000, 30,000 | 1.01, 0.99, 0.96 | 0.99, 1.08, 1.15 |
| `ln_dyn` | the same | 1.00, 1.00, 1.00 (the AGM: no merge) | 1.00, 1.05, 1.12 |
| BBP tree, q of 40 bits, shift 4 | 2,000, 8,000, 30,000 | 0.91, 0.90, 0.88 | 0.94, 0.93, 0.95 |
| BBP tree, q = 4n + 3, shift 6 | the same | 0.97, 0.90, 0.91 | 1.00, 0.94, 0.95 |
| BBP tree, q = 4n + 3, shift 64 | the same | 0.96, 0.95, 0.96 | 0.97, 0.96, 1.04 |
| Engel tree, q = n, shift 8 | the same | 1.00, 1.00, 0.99 | 1.00, 1.01, 1.00 |
| Hyper tree, q and r of 32 bits, x = 1 | the same | 0.95, 0.93, 0.92 | 0.87, 0.78, 0.84 |
| Hyper tree, q = n, r = 1, a 4-limb x at shift 512 | the same | 1.01, 1.00, 0.91 | 1.02, 1.14, 0.95 |

What is over master's time:

- *`exp_dyn` and pooled `ln_dyn` from 8,000 limbs on a pool*, 5 to 15%. Not broken down. Their
  chunks' trees merge inside a pool the chunks already fill, where the pick prices a pool with
  threads to spare; that is a guess, and untested.
- *π at 1,500 limbs on one thread* (1.07, where the fused batch alone read 0.94): the pick's
  equations, read on forms no fit takes.
- *The gate's series* (frames to 1,000 limbs) read 1.006 on the geometric mean, three of them
  3.5 to 5% slower, each timed as dispatched and with every algorithm forced. The series'
  decision is dearer where it reads the equations: `den32 w120 t100 x2000` takes rect, whose
  time is the same, and decides in 4.7 µs where it took 1.9 (5% of the call), as the walk
  prices a merge at each tree level through the batch's three ways. And a merge just past the
  floor is slower: `geo56 w700 t100 x300` takes binary splitting at 140.1 µs for 137.0, and
  decides in 4.9 µs for 1.5. `exp_dyn` reads 1.04 at 300 limbs and `ln_dyn` 1.03 to 1.04 from
  300 to 1,040. Nothing under 64 limbs moves (the floor).

**The fused batch alone**, before the dispatcher had its third way, read worse than the plain
products it replaced wherever a merge was shifted or large: `ln2_dyn` 1.32 at 25,000 limbs on
one thread and 1.11 on eight, `pi_dyn` 1.10 and 1.09 at 100,000, `exp_dyn` 1.22 and 1.21 at
30,000, pooled `ln_dyn` 1.22, the BBP tree at shift 64 1.23 and 1.33, the bit-burst-shaped
Hyper tree 1.31 on one thread. The root merge of each kind, every route timed on its own
parts (ms; "apart" was then the plain products as a batch of their own, less the merge's sum):

| Root merge | Thread(s) | Fused, as picked | Fused, term by term | Apart |
|---|---|---|---|---|
| BBP shift 6, P of 30,000 limbs | 1 | 2.73 (FFT) | 3.60 | 3.13 |
| | 8 | 1.31 (FFT) | 3.85 | 1.18 |
| BBP shift 64, P of 30,000 | 1 | 2.67 (FFT) | 1.85 | 1.95 |
| | 8 | 1.23 (FFT) | 1.85 | 0.76 |
| Hyper, a 4-limb x at shift 512, P of 30,000 | 1 | 3.97 (FFT) | 2.14 | 2.69 |
| | 8 | 1.62 (FFT) | 2.16 | 1.30 |
| BBP shift 6, P of 112,000 | 1 | 51.4 (NTT) | 16.3 | 14.3 |
| | 8 | 13.0 (NTT) | 16.7 | 9.2 |

Three causes, and what answered each:

- *On a pool the time follows a transform's size, not the transforms' number.* A merge's input
  transforms run side by side and then its outputs, so the inverse transform fusing saves
  would have run beside another, and what fusing adds is P's length on every transform. Apart
  beat fused on every root merge above, by 11 to 62%. **The dispatcher's third way**
  (`BatchPick::Apart`, the user's say on seeing these: "add an unfused route to the
  dispatcher") runs a component's products apart on the transforms they share.
- *A fused P halves the FFT's reach.* Its coefficient sums two terms' digit products, so it
  passes the FFT's bound (`fft_batch_sound`) at about half the operand length a product alone
  does. Apart, each product meets the bound alone, as it did before the merges were fused.
- *The pick was read as a pool would run it, on one thread too.* On one thread it took the
  fused FFT on the two wide-shift merges where term by term is 1.4 and 1.9 times as fast, and
  the NTT batch on the last at three times term by term's time. It now prices each engine as
  the pool it is on will run it (`parallel.md`, "One thread"), and on one thread takes term by
  term on the two (1.88 and 2.19 ms) and the products apart on the last (14.8). What is left
  of this cause was the fits, none of which took a form as sparse as a merge's or with a
  far-shifted term: since the retune of 2026-11-20 each takes a BBP and a Hyper merge's own
  forms, where a merge hands them over (`tuning_implementation.md`, "The retune").

Before this (2026-11-17, `c6f73aa`) a merge put only its plain products to the dispatcher,
through a plan (`batch_products`) that answered where sharing a transform was priced lower,
and summed P itself. That took `ln2_dyn` to 0.75-0.88 of its time from 1,500 to 100,000 limbs
and `pi_dyn` to 0.82-0.91 from 6,000, against each product on its own.

The series' equation for binary splitting prices a merge the same two ways
(`Shape::merge_parts`): under the floor each product's own price and the merge's sum; past it
the dispatcher's price of the merge's forms (`SeriesEnv::fused` over `batch_forms_ns`, the
pick and its price from the parts' lengths alone, each part full to its top limb). The merge
and its price read one predicate and one set of forms. **The decision is dearer** for it: a
merge past the floor is priced through the batch's pick at each tree level the walk reaches,
which works out the fused shape (the pre-shift solver, about 0.5 µs on the FFT's digits,
where a merge's shift disagrees with zero mod a digit) and the products apart. `cargo tune
dispatch` reads it at 3.7% of a call on average (3.6% with the plain products), past 5% at 16
of the 78 indices that read the equations (13), worst 22% on 16 terms of a 600-limb BBP
frame. (4.0% and 21 since rect's powers are priced through the batch's pick too, 2026-11-20:
a round's price at each of rect's three candidate block lengths.) **Since 2026-11-23 no
merge is priced in a decision**: the pick is a network's, and what was left of this cost, a
round of rect's powers at its three candidate block lengths where the pick is rect, went on
2026-12-01, when rect's length became a network's too ("Dynamic dispatch"). The `series` retune's table is where an index whose decision is dear gets a pick of
its own.

**Merges and finalize.** `Family::products` lists a merge's products (Hyper: P = lp·rq·2^(…) +
rp·lr, with Q and R). The Hyper x-leaf multiplies by x before each term, so a node sums
x^(n−a+1); a node built with `last = true` drops the R a later merge needs, so `bin_split_extend`
grows cached nodes with `last = false`. `Node::finalize(ctx, zeros, out)` writes
S·2^(64(out.len() + zeros)), skipping `zeros` known-zero leading limbs. Dynamic:
`ratio_to_fraction_dyn`, one `div_dyn` sized by the output. Static: `ratio_to_fraction_static`, a
(len + 2)-limb reciprocal and a high product, requiring out.len() + 2 ≤ N. Each static node's
`ratio(ctx)` gives (P, Q, shift).

**Static parts** are m·2^e with m in N limbs and e a bit exponent: exact while they fit, then their
top 64N bits. BBP keeps separate P and Q exponents. A merge takes P's exponent from its operands'
bit lengths before any product (`p_exponent`) and computes each product only down to it
(`product_at`/`hi_mul_from`); Q and R are normalized to their top bit (`hi_mul_norm`). A node loses
at most about 11 bits below 64N (`test_static_nodes_keep_bits`), so static and dynamic finalize
agree within 1 ulp up to finalize's N − 2 bound. A static leaf whose exact products wouldn't fit N
(a conservative bit-length bound, `prod_fits`) splits at its midpoint, so leaves stay exact and only
merges drop limbs.

**A static tree is built in turn, on the thread it is called on** (`Node::fork`'s default: the
left half, then the right). A dynamic node overrides `fork` with `pool_fork`, the pool's join
behind the tree's cutoffs; a static node names no pool and no thread (`parallel.md`, "Without
std"). Until 2026-12-03 the static callers put whole trees on scoped threads (exp's and ln's
chunks, the constants' shares), each with a stack of its own; a tree's depth is now on its
caller's stack, with the nodes above it (`scratch.md`, "Stack depth": a Hyper series to N − 8
limbs takes 12 N limbs of stack at N = 4200 and 95 N at N = 16600).

## Horner and rect

Both run in the factored-shift frame F = S·2^(64w), w = len + zeros + 1 guard limb. The per-term
2^-k is never applied: term n's p(n) lands at bit 64w − k(n − a + 1), an O(1) add at an offset, so
the accumulator (len + 3 limbs narrow, len + 4 wide) is F from the first step, deep terms only
touch the limbs they reach, and there is no final shift.

**Horner** steps from n = b − 1 down:

| Kind | Step |
|---|---|
| BBP | `acc += p·2^d / q` |
| Engel | `acc = (acc + p·2^d) / q` |
| Hyper, x = 1 | `acc = (r·acc + p·2^d) / q` |
| Hyper, x ≠ 1 | `acc = x'(r·acc + p·2^d) / q`, x' = x·2^-bits(x) ∈ [1/2, 1) |

Consecutive terms whose ∏q fits the group budget share one division (`group`, `fold_group`:
`div_prim` to 64 bits, `div_prim2` to 128): a group of m terms is one multiplication by R = ∏r and
one division by Q = ∏q. The budget is 64 bits per accumulator limb past the single-term layout,
capped at 128 (`group_budget`); a group takes at least one term and at most `GROUP_MAX` = 32, and
stops early if p·Q would pass u128. Dynamic Horner always allocates the wide accumulator for the
128-bit budget; static does when N has room (`horner_room`). `horner_bbp` caches `(p, q)` pairs
across each group (`OPT-SERIES-09`). For x ≠ 1, x is normalized once (`normalize`) and its
products are `hi_mul` windows (`mul_frac`, with in-place 1- and 2-limb fast paths and a fused
`r * x0` step in `horner_hyper`, `OPT-SERIES-03`, speeding 2-limb `x` by up to 46.4%), with
k − bits(x) as the frame's shift. Grouping made Horner 3× faster at 16 limbs and 6–12× from 64 to
1024.

**Rect** (Hyper with x of two or more limbs, narrow coefficients only) precomputes x'^1..x'^m at
len + 3 limbs and records each power's zero low limbs (`low_zeros`), which its products and term
adds skip. Per block of m terms: one high product by a power, then Horner's scalar steps adding
p(n)·x'^(i+1). Static rect keeps at most `RECT_MAX_M` = 16 powers on its stack, dispatching
`rect_static_m` to `#[inline(never)] rect_static_k<N, K, S>` (`K ∈ {4, 8, 16}`, `OPT-SERIES-08`,
cutting stack frames by 63% for `K = 4` and 42% for `K = 8`).

### Rect's powers

A power of j x-lengths short of the frame of p = len + 3 limbs has the rest of the frame as zero
low limbs, and every product that makes a power is on its operands' limbs past them (since
2026-11-20, the user's say: "skip zeros and fully use the batch multiplier"; before, each power
was a copy of the last and a high product of all p of its limbs by x'). Both `rect_step` and
`rect_round` pass `prev_z` and skip `p - full` trailing zero limbs directly (`OPT-SERIES-09`,
cutting short-`x` step cost roughly in half).

- **A step of the chain** (`rect_step`): x'^(j+1) from x'^j by x'. While the product fits the
  frame it is whole and exact, written above the limbs it leaves zero; past that it is a high
  product a limb lower in `tmp`, that limb dropped. Every power of the static kernel
  (`rect_powers`), of the dynamic one under the batch dispatcher's floor, and of short-`x` dynamic
  frames (`OPT-SERIES-07p2`, below).
- **A round on the batch** (`rect_powers_dyn`, `rect_round`; dynamic only): from x'^1..x'^j the
  next n = min(j, `RECT_ROUND` = 16, what is left) powers are x'^j by each of x'^1..x'^n using
  doubling stages `O ∈ {2, 3, 4, 8, 16}` (`rect_round::<9, 8>` and `rect_round::<17, 16>` added in
  `OPT-SERIES-07p1`), n products with x'^j in common. That is one `batch_mul_dyn` of n + 1 inputs
  and n outputs (`rect_forms`; x'^j's own square where n = j): 2n + 1 transforms where n steps
  take 3n, and on a pool side by side. An output longer than the frame is a window of the frame's
  limbs and one under them, in pooled scratch, its low limb dropped as a step drops its own; a
  shorter one is exact, in the power's row.
- **Short-`x` gate (`OPT-SERIES-07p2`)**: when `p <= RECT_SHORT_X_MAX_FRAME` (`1003`, i.e. output
  frames `<= 1000` limbs) and `p - z0 < p / 3` (`x1.len() < p / 3`), `rect_powers_dyn` bypasses
  `rect_round` and stays on `rect_powers_chain`/`rect_step`, resolving the 3–16% short-`x`
  regression recorded below (12.1%–78.4%, up to 4.63× faster on short-`x` shapes with zero
  regressions on wide-`x` or large-frame controls). Elsewhere, a round of one or a round whose
  x'^j has no more limbs than the floor (`batch_floored(limbs, n, 2n + 1)`) falls back to
  `rect_step`.

**The bound.** A step loses under a unit of the frame, so the chain's power k is at most k − 1
units under x'^k. A round's power j + i is under by its operands' losses, a unit for the cut, and
a unit of the window's guard limb: at most k units, and never above. A power short of the frame
is exact either way (`test_rect_powers_match_exact_powers`). The frame has two limbs under the
output's last, so rect's promise (within a unit of out's last limb) is where it was.

**Bits.** A window is within a unit, and its low bits are the engine's the dispatcher picks,
which follows the thread count. So on a frame past the floor rect's last bits can differ
between one thread and a pool, as theta's have since it went by levels (`trans.md`). Every
`tuning_bias` hash (251) is the tree's before in each thread mode.

**Measured** (M1, 2026-11-20; fresh processes in turn, six rounds; time over the tree's before;
"chain" is the same tree built with `RECT_ROUND` = 1, the steps alone). `rect_dyn_m` on a narrow
Hyper series (q = 2n + 3), 64 bits a term past x's:

| Out limbs, x limbs, m | Chain, 1 thread | Rounds, 1 thread | Chain, pool | Rounds, pool |
|---|---:|---:|---:|---:|
| 150, 38, 16 | 0.95 | 1.35 | 0.95 | 1.35 |
| 300, 18, 16 | 0.91 | 0.98 | 0.91 | 0.97 |
| 300, 75, 16 | 0.96 | 1.18 | 0.98 | 1.20 |
| 300, 150, 16 | 0.97 | 1.16 | 0.98 | 1.16 |
| 300, 300, 8 | 1.00 | 0.96 | 1.00 | 0.95 |
| 600, 150, 16 | 0.97 | 1.13 | 0.97 | 1.09 |
| 600, 600, 8 | 1.00 | 0.89 | 1.00 | 0.88 |
| 1,000, 62, 16 | 0.93 | 0.96 | 0.93 | 0.95 |
| 1,000, 250, 16 | 0.95 | 0.97 | 0.95 | 0.90 |
| 1,000, 1,000, 8 | 0.99 | 0.90 | 1.00 | 0.84 |
| 3,000, 187, 16 | 0.88 | 0.87 | 0.88 | 0.85 |
| 3,000, 750, 16 | 0.97 | 1.03 | 0.97 | 0.86 |
| 3,000, 3,000, 8 | 1.00 | 0.90 | 1.00 | 0.76 |
| 10,000, 625, 16 | 0.86 | 0.84 | 0.85 | 0.77 |
| 10,000, 2,500, 16 | 0.97 | 1.02 | 0.96 | 0.79 |
| 10,000, 10,000, 8 | 1.00 | 0.87 | 1.00 | 0.71 |

The same series as `series_eval_dyn` takes it (rect at each, the block length its own):

| Out limbs, x limbs | Chain, 1 thread | Rounds, 1 thread | Chain, pool | Rounds, pool |
|---|---:|---:|---:|---:|
| 150, 38 | 0.96 | 1.16 | 0.95 | 1.14 |
| 300, 18 | 0.89 | 1.07 | 0.90 | 1.09 |
| 300, 75 | 0.96 | 1.13 | 0.96 | 1.12 |
| 300, 300 | 1.00 | 0.98 | 1.00 | 0.98 |
| 600, 150 | 0.98 | 1.11 | 0.98 | 1.08 |
| 1,000, 62 | 0.93 | 1.04 | 0.93 | 1.03 |
| 1,000, 250 | 0.97 | 0.98 | 0.97 | 0.95 |
| 1,000, 1,000 | 1.00 | 0.98 | 1.00 | 0.97 |
| 3,000, 187 | 0.94 | 0.91 | 0.94 | 0.87 |
| 3,000, 750 | 0.99 | 1.02 | 0.99 | 0.96 |
| 3,000, 3,000 | 1.00 | 0.99 | 1.00 | 0.98 |
| 10,000, 625 | 0.98 | 0.98 | 0.98 | 0.92 |
| 10,000, 2,500 | 1.00 | 1.01 | 1.00 | 0.97 |

- *Skipping the zero limbs never loses*: 0.85 to 1.00, most where x is short and the block long
  (the powers were then mostly zeros).
- *The rounds win where x is long* (a third of the frame or more: x'^2..x'^4 are then no longer
  than x') and, on a pool, from about 1,000 limbs whatever x is.
- *The rounds lose where x is short on a frame up to about 1,000 limbs*, 3 to 16% of the series
  as dispatched and up to 35% at a forced block length, on one thread and on a pool; and 1 to 3%
  on one thread at an x of a quarter of a larger frame. A round multiplies x'^j by x'^1..x'^4
  where the chain multiplies by x' four times: term by term that is 2.5 times the limbs, and a
  shared transform makes it up only where x' itself is long. The floor asked is the batch's, a
  transform against the batch's own term by term; it does not know the caller's chain is
  cheaper than either. The same shape of loss as the AGM's first step (`trans.md`), larger.
- *The gate* (`tuning_bias --compare` against the tree before): the series' 26 items read 0.986
  on the geometric mean from outside the pool and 0.990 on one thread, seven of them 3 to 15%
  faster; two are slower in both, `geo56 w256 t256 x4096` (1.10, 1.11) and `fact w500 t2000
  x512` (1.05, 1.06). exp's and ln's 48 read 0.998, none 2% slower.

*(Resolved 2026-12-21 by `OPT-SERIES-07p2`: `rect_powers_dyn` now gates `p <= 1003 && p - z0 < p / 3`
back to `rect_powers_chain`/`rect_step`, eliminating the short-`x` losses above.)*

**Eligibility** (`SeriesNode::eligible`, one O(t) pass → `Eligible { horner, rect }`; binary
splitting always can): both need Hyper's r(n) ≤ q(n) and k ≥ bits(x). Static nodes need
out.len() + 3 ≤ N for narrow kernels and out.len() + 4 ≤ N for wide Horner; `OPT-SERIES-01`
eliminated dead `fits_u64` scans, added O(1) `StaticNode::eligible` fast paths, and skips
`eligible` when `series.small` already picks `BinSplit`. `const RECT` is true only for the Hyper
nodes.

## Dynamic dispatch

`SeriesNode::dispatch` for a dynamic node, in order:

1. **The small-series table** `series.small` (`SeriesNode::small`). Row = kind × 16 + the frame's
   octave (`small_frame`, 16 buckets to 65535 limbs); change points run over the terms; a cell is
   Horner, rect, binary splitting or "the network" (`SMALL_PICKS`' last, which hands the call
   on). A kind (`small_class`, `SMALL_KINDS` = 8) is the family and x's width: BBP, Engel, and
   Hyper with no x, an x to a limb, of 2 limbs, 3–16, 17–32, more. Coefficients past 64 bits
   have no class. The pick is checked against the range's own eligibility and falls to the
   network otherwise, so any valid table is correct; rect's block length under a table pick is
   its network's ("Rect's block length", below). The default table hands everything on.
2. **The pick network** `series.pick_net` (`Shape::decide_at(ok, net, len_net, threads)`, since
   2026-11-23): `CoreShape`/`Shape` reuse midpoint `qb`/`rb`, skip Hyper `r` on BBP/Engel, and
   compute `u128` logarithms via IEEE-754 bit-packing (`OPT-SERIES-02`, −36% to −53% `Shape`
   overhead). The shape's 26 inputs (`Shape::inputs`, named by `Shape::INPUTS` in ten groups,
   `INPUT_GROUPS`) feed 32 ReLU units to a logit per algorithm (`utils::net::pick`), and the pick
   is the greatest logit among the algorithms that can sum the range. The mask is outside the
   network, so any finite weights are a valid value: a wrong network is slow, never wrong. The
   thread count is pool-gated by `SERIES_NET_POOL_FROM = 128` (`BUG-TUNING-04`: `pool_width()` is
   queried only when `max(len, p) >= 128` for `decide_net` or `len >= 128` for `rect_net_len`,
   keeping small dynamic series off rayon). When the pick is rect its block length is
   `rect_len.net`'s, from the same inputs (zero-copy `&x[3..]` dropping the three constant family
   flags, 23 inputs).
   The inputs: the kind as three flags; the terms, the frame's limbs and its zero limbs; the two
   shifts; x's bits and limbs; q's, r's and p's bits and the two mean logarithms; q's logarithm
   at the range's two Gauss points, the bits of its product, whether the first q is 1; the
   exact fraction's three widths; whether the kind is signed; the frame's and P's places in
   their octaves (`utils::net::octave`); the thread count. Sizes go in as `plog2(v + 1)`.

Until 2026-11-23 the second step was a guard on rho for rect and then the least of three
fitted predictions; binary splitting's equation and the guard went with that comparison
(`nn_dispatch.md`, "The build"; the code is in git history).

The two ratios of a shape: **rho** (`Shape::rho`) is x's bits over the bits a term fixes (the
frame's bits over the terms); **beta** (`Shape::beta`) is the exact fraction's width (the tree's P)
over the frame. Rect against Horner follows rho; binary splitting follows beta. A bit-burst chunk
has rho 0.5–1 and beta 1–2 by construction, the triple point where the runner-up is a median 1.21×
from the winner: exp's and ln's chunks are the hardest place to dispatch.

### Rect's block length

A dynamic rect's block length is a network's (`rect_len.net`, its own section, since 2026-12-01:
`nn_dispatch.md`, "Rect's block length"), read wherever rect runs without a length given: the
pick network's rect, a table cell's, `SeriesNode::rect` with none. Its ways are the rungs of a
ladder (`RECT_LADDER`: round(√2^i) for i from 0 to 20, 1, 2, 3, 4, 6, 8, 11, ..., 1,024). A range
of t terms allows the rungs under t and the first at or past it, which runs at t, every term in
one block with no block product (`rect_rungs`, `rect_rung_len`; past 1,024 terms the top rung
is 1,024). Its inputs are the pick network's (`Shape::inputs`, the thread count among them),
worked out once where both are read; 32 ReLU units; the length is the rung of the greatest logit
among those allowed (`Shape::rect_len_at`), so any finite weights are valid. Rect's time near its
best length is flat but for dips where a length fits its powers' rounds or the blocks: a ladder
√2 apart loses 0.5% to the best rung timed, powers of two 3%.

The default (the M1's, a thorough tune replayed on the test's timings of 2026-12-01) loses 1.46%
on unseen series (0.92% of their time), where the equations' length it replaces lost 5.7%
(`Shape::rect_len`: the fastest predicted of the a/m + b·m balance, 1, and the length whose power
fills the accumulator, priced by Horner's and rect's fitted equations and the batch's
`batch_forms_ns`). Short of rule 3's 1% on the mean, kept on the user's word. The equations went
with it (2026-12-01, `series` version 12): they were read for this alone since 2026-11-23. Their
forms, fits and tests are in git history (`316339c`); their last fit read Horner 3.2% and rect
6.3% held out (NOISY).

**What a decision costs.** The shape and the network: measured as the table's builder times it
(`decide_probe`), and where rect is picked its length's network besides (until 2026-12-01 the
three candidates of its block length, priced by the equations: a median 1.9% of rect's call,
20% on frames to 16 limbs). On
a quick tune of 2026-11-23 (functional, the machine busy) `cargo tune dispatch` read it at 2.7%
of a call on average over the indices the table hands on, past 5% at 10 of them, all frames of
2 limbs that no one algorithm serves (3.4% and 14 under the equations). The thorough tune of
2026-11-30, on a steady machine, read 2.6% on average, past 5% at 12 indices, the worst BBP
series of 64 to 128 terms in frames of 2 to 4 limbs (21.6%, 19.2%, 13.5%), each one the table
hands on itself because no one algorithm serves its kind (`nn_dispatch.md`, "The final tune").

## Static nodes

Approximate, like every static decision. `SeriesNode::TABLED` is false: no table, no guard.
`SeriesNode::decide`'s default is the static pick (`Shape::decide_model`, below); a dynamic node
overrides it with the networks' (`Shape::decide_net`), which a build without `std` does not
hold.

- `horner_first` takes Horner without the model at up to `series.horner_limbs` (28) output limbs,
  for a Hyper range with a one-limb x or a BBP/Engel range of at most `series.horner_terms` (12)
  terms. Those two knobs stay unswept: the decision depends on precision, terms and x together.
- Otherwise the old model: `Work`, each algorithm's primitive counts (division limbs, scalar-pass
  limbs × scalar limbs², product work, terms, kernel calls, N-array limbs zero-filled or moved),
  times the six shared `series.ns_*` prices (`SeriesModel`). The fill counts are as fitted: since
  2026-11-17 Horner's and rect's buffers and finalize's two are uninitialised stack scratch, and
  since `OPT-SERIES-05` `StaticPQ`/`StaticR`/`StaticHyperCtx` also store `[MaybeUninit<u64>; N]`
  with prefix-only initialization, so the static model still charges legacy fills. See
  `tuning_implementation.md`, "What is left". Product work is `mul::mul_work`,
  schoolbook limb products along `mul_static`'s tiers, each tier scaled at the crossover that
  selects it so it never jumps. Rect's block length is `rect_best`; the first candidate stands when
  no prediction is a number. The model's float functions are `utils::utils::fmath`'s (in `utils/utils.rs`), on `core`, so
  a build without `std` picks as one with it does. On held-out workloads (2026-10-30) its selections were 1.02× the best
  and 1.25× off in predicted time.

## How the series section is tuned

- **On a synthetic family, on no caller's series** (`tuner/synth.rs`): `Geo<LQ>` (q and r of LQ
  bits: size and no convergence), `Den<LQ>` (an LQ-bit q over r = 1), `Fact` (q(n) = n), and for BBP
  `Odd` and `Big<LQ>`. Never put `Exp` or `ATanh` back into the section's sweeps, tables or gate
  items.
- **Rect's block length is tuned first, in its own section** (`rect_len`, `tuner/sections/
  rect_len.rs`): the series' network's candidates that rect can sum, rect timed at the rungs
  near its best, a council over twenty ways that does not count neighbouring rungs as a split
  (`nn_dispatch.md`, "Rect's block length"). The series' table and network time rect at its
  lengths, so it goes before them.
- The table is measured on the kind's **members** (`member_cell`, 72 synthetic series), each summed
  by every algorithm that can, forced, with the decision timed beside them (`decide_probe`). A cell
  is the pick that costs its members least together, and **handing the call to the network is
  one of the picks**. A row ends where the decision is within the share of every member. What a
  decision costs does not follow the network's weights, so the table is measured before a tune
  trains them.
- **Then the network** (`series_net::tune`, the section's last step): candidates of the family
  over frames to 4,096 limbs (coefficients of 8 to 62 bits, members of alternating sign, members
  with a p of 8, 24 and 40 bits), 240 timed at random, a council of eight networks from fixed
  seeds, the next batch half where they pick differently and half at random, until they split on
  under 3%, 2% or 1% of the untimed shapes in range (quick, normal, thorough: frames to 1,024,
  2,048 or 4,096 limbs), and one network trained to copy their vote, which is what is written.
  It is accepted when it loses at most 1% of the time on shapes no round chose, at the thorough
  level (`nn_dispatch.md`, "Decided").
- **A layout change** to the table means raising the section's `derive` number in
  `tuning/schema.rs` (5 now) and `cargo tune tune series --tables`.
- `BIGBITS_TUNE_VERBOSE=1` with `--tables` writes `series_cells.tsv` under `target/tuning/`.
- `cargo tune series --net` is the network's step alone, with its report; `--collect FILE`
  times every shape of a level's range once (the step that wants the machine to itself) and
  `--timings FILE` replays a tune from it (`tuning_system.md`, "The command line"). `cargo tune
  rect --net` is the same for rect's block length.

Not covered by the tuner: coefficients past 64 bits (the wide kernels), and frames past 4,096
limbs (past their range the networks' picks degrade by distance, `nn_dispatch.md`, "Why a
council").

## Known issues and open items

- Both `rect_len.net` (`23-32-20`, `1.52%` unseen mean / `1.68%` time-weighted against `1.5% / 1%`)
  and `series.pick_net` (`26-32-3`, `0.36%` unseen mean / `1.53%` time-weighted against `1% / 1%`)
  are marked Rule-4 REJECTED in the 2026-12-21 thorough M1 retune (`presets/aarch64.toml` and
  `src/tuning/*_net.in`), passed their end-to-end gates, and were approved by the user
  (`tuning_implementation.md`, `nn_dispatch.md`).
- *(Fixed in `BUG-SERIES-03`)* Static Hyper binary splitting with zero `r(n)` leaves/merges no
  longer panics in `hi_mul_shifted` (`fixed_bugs.md`).
- A holonomic (matrix) node for joint sin/cos and other D-finite functions is sketched in
  `holonomic_series.md`.

The reports behind the tree rule and the static model (`bin_split_cutoff_tuning.md`,
`series_cutoff_tuning.md`) are in git history at `fee4f90`; their harnesses are at `faa9971`.
