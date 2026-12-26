# Neural networks for dispatch: an exploration

**Status:** explored 2026-11-20 on the M1, branch `nn_tuner`: the report below, on whether a
network should decide. The scripts are in `scripts/nn_tuner/`, the collectors in
`examples/nn_collect.rs` and `examples/nn_infer.rs`. **The build began 2026-11-22 with the
series' pick** ("The build", at the end), and since 2026-11-23 the dynamic series entry picks
by its network, on the clean thorough run's weights since 2026-11-30 (accepted, every input
kept), and its final thorough tune was accepted and A/B'd the same day (series 0.986 on the
pool, 0.989 on one thread) and written into the preset. The batch multiplier is built the same
day on the same tune, now shared (`tuner/council.rs`, "The council"), its network the equations'
copy until its timing runs ("The batch").

The idea (the user's): treat each stack of algorithms as a black box. Declare its inputs and its
decisions, measure, and train a small classifier that maps inputs to the fastest algorithm, in
place of fitted runtime equations compared per call.

## Verdict

**It works, and it is worth building, starting with the series dispatcher.** A network of one
hidden layer, 100 to 600 weights, picks as well as the fitted equations or better on every
dispatcher tried, costs 5 to 35 ns a decision against the equations' 47 to 350 ns, and needs no
model of any algorithm. None of the three concerns is a blocker. Two things are real costs:

- **A many-input dispatcher needs 2 to 4 times the measurements** the equations need for the same
  picks (the equations carry theory, a network must see it).
- **A network knows nothing past its data.** Its range must cover the sizes used; the equations
  extrapolate by their forms.

And one thing is not as black a box as hoped: **how sizes are encoded matters more than the
network's size.** One generic extra input took multiplication from worse than today to four
times better.

| Dispatcher | Inputs | Time lost by the live picks | By a network's | Network |
|---|---|---:|---:|---|
| `mul_dyn` | l, s | 0.08% (worst 7.8%) | **0.02%** (worst 5.0%) | 3-16-3, 115 weights |
| `div_dyn`, `div_rem_dyn` | q, d, remainder | 0.06% and 0.33% (`cargo tune division`, its own shapes) | 0.13% (worst 14%) | 3-16-3, 115 weights |
| series entry | 13 dials | 1.53% (worst 63%); its equations alone 0.46% | **0.47%** (worst 42%) | 15-32-3, 611 weights |

Mean time lost on shapes held out of training, charged at measurements the training never saw.
With the decision's own time counted, the series entry goes from **3.33% over the fastest
algorithm (1.64% of total time) to 1.4% (0.4% of total time)**.

## What was measured

- **Multiplication:** 4,735 shapes, s from 3 to 12,000 limbs, l / s from 1 to 32, l to 200,000:
  schoolbook, one Karatsuba level, the transform (the FFT to its soundness limit, the NTT past
  it), each forced, and `mul_dyn`; three times each. 355 s.
- **Division:** 4,838 shapes of (q, d) to 6,000 limbs, with and without the remainder, where the
  dispatch has a choice: Knuth, BZ and NR forced, and the entry. 53 s.
- **Series:** five disjoint sets of 960 workloads of the synthetic family at the thorough level
  (`cargo tune series`, `BIGBITS_SERIES_FROM`), Horner, rect and binary splitting forced. Set 0
  (the tuner's own unseen workloads) is the test set, measured twice; sets 1 to 4 train. 100 s a
  set.
- **Two other machines** for the same multiplication shapes: the M1's efficiency cores (4.1 times
  slower, the fastest algorithm differs at 9% of shapes, and noisy: 30% rms between two
  measurements under background QoS) and the x86-64 build under Rosetta (2.0 times slower,
  differs at 23%).
- **A decision's cost** in Rust, with NEON, features included, against `dyn_dispatch`.

A network trains on one measurement of each shape and is charged at the others, so every number
holds both errors: between shapes and between measurements. One measurement against the next
differs 1.6% rms for multiplication, 0.7% for division, 5.5% for series; picking the fastest by
one measurement of the shape itself then loses 0.01%, 0.01% and 0.20%, the floor of anything
trained on these timings. The machine was in light use throughout (a load of 2 to 5).

Two things the collection had to get right:

- **A forced Karatsuba must force.** `karatsuba_entry_dyn` asks `mul.kara` about its own shape
  first, so inside the table's schoolbook region it times schoolbook. The collector calls
  `karatsuba_core` at `karatsuba_split`'s split (`karatsuba_core` or `chunking_karatsuba` when
  these timings were taken): one level, its sub-products by the table.
- **A hopeless algorithm is charged, not hidden.** One the series tuner did not time (50 times
  the best) is charged 50 times the best, and stays a pick the network can make.

## The three concerns

### 1. Too slow to evaluate, so huge tables: no

ns a decision on a performance core, back to back (`stream`) and with each waiting on the pick
before (`chain`, the latency a call pays):

| Decision | stream | chain |
|---|---:|---:|
| `mul_dyn` today, in its table | 3.5 | 3.5 |
| `mul_dyn` today, reading its equations | 47 | 63 |
| The series' equations today (the tuner's `decide`) | median 352 | |
| The features alone, two inputs | 1.4 | 13 |
| Network 2-8-3 | 5.0 | 26 |
| Network 2-16-3 | 8.4 | 31 |
| Network 2-16-16-3 | 20 | 41 |
| Network 13-16-3 | 16 | 35 |
| Network 13-32-3 | 30 | 51 |
| Network 13-32-32-3 | 75 | 92 |

A network is 5 to 20 times cheaper than the equations it would replace and 1.5 to 9 times
dearer than a table lookup. So tables shrink; they do not grow. What is left under a network:

- **Multiplication: a plain floor for `mul_dyn`'s own decision.** A decision of 10 to 30 ns is
  past 5% of the call on 10 to 17% of the shapes (calls under 200 to 600 ns), and schoolbook is
  the fastest at every one of them. Karatsuba's recursion asks at every node and keeps a table;
  the network's decision written out as one, rows to s = 64 and l to 8 s, has 91 change points
  where `mul.kara` has 94.
- **Division: a small table or a floor with the cheap network.** At 10 ns the dear calls are 2%
  of shapes, all Knuth's. At 20 to 30 ns they are 9 to 15%, and Knuth is the fastest for only 71
  to 80%: a quotient of 8 to 21 limbs by a divisor of thousands, no remainder, is NR's by 90
  times (579 ns against 51,875). The live entry pays about 20 ns there too (3 to 6%).
- **Series: a small table stays.** 30% of the family's workloads take under a microsecond. Under
  700 ns Horner is the fastest for 79% and always taking it loses 17.6%.

Half of a network's latency is the features, not the network: the 13 ns of turning sizes into
floats. An integer first layer would remove it (not tried). Past 32 units a layer the benchmark's
times grow faster than its work (64-64 took 290 ns); nothing here needs that width.

### 2. Too much data, so tuning is slow: no for two inputs, partly for thirteen

From scratch, shapes drawn at random, the seconds being the timing itself (one measurement of
each shape's algorithms, an algorithm past four times the best dropped):

| Multiplication, network 16 | Shapes | Timing | Time lost |
|---|---:|---:|---:|
| | 100 | 5 s | 0.16% |
| | 200 | 9 s | 0.10% |
| | 400 | 20 s | 0.07% |
| | 800 | 43 s | 0.04% |
| | 3,200 | 169 s | 0.02% |

The live dispatcher's 0.08% is matched at about 300 shapes, 15 seconds. Division: 200 shapes
0.23%, 800 shapes 0.15%, 3,200 shapes 0.14%, all under 11 s. Training takes 0.4 to 2.3 s in
numpy (3,000 Adam steps).

| Series, network 32 | Workloads | Time lost |
|---|---:|---:|
| | 400 | 1.58% |
| | 800 | 0.98% |
| | 1,600 | 0.70% |
| | 3,200 | 0.49% |
| | 3,840 | 0.45% |
| the fitted equations, from 960 | | 0.46% |

Here the equations are ahead: they reach 0.46% from the 960 workloads of one thorough tune, and
a network needs about 3,500 at random. At the tuner's thorough timing that is 100 s a 960: about
six minutes against under two. Quick-level batches would cut it several times; that was not
measured.

**Choosing the shapes halves it.** Measure 200, train, then take the next batch half where the
two likeliest algorithms are closest and half at random:

| | Shapes | Chosen | At random |
|---|---:|---:|---:|
| Multiplication (16-16) | 200 | 0.13% | 0.26% |
| | 800 | 0.03% | 0.05% |
| Series (32) | 800 | 0.73% | 0.98% |
| | 1,600 | **0.47%** | 0.70% |

1,600 chosen workloads do what 3,840 at random do. For multiplication the chosen shapes also
cost less to time (24 s against 43 s for 800: boundaries sit at small sizes).

**A seed helps only when there is almost no data.** Multiplication on the performance cores,
started from another machine's network (pulled back toward it, less as the data grows):

| Shapes of the new machine | From scratch | Seed: efficiency cores | Seed: Rosetta |
|---:|---:|---:|---:|
| 0 | | 0.39% | 6.66% |
| 10 | 19.3% | 0.94% | 1.72% |
| 25 | 0.84% | 0.50% | 0.78% |
| 50 | 0.65% | 0.25% | 0.38% |
| 100 | 0.16% | 0.14% | 0.15% |
| 200 | 0.10% | 0.08% | 0.13% |
| 800 | 0.04% | 0.04% | 0.04% |

A close seed used as it is loses 0.39%; a far one is no use as it is but is still a better start
than nothing for the first 50 shapes. Past 100 shapes a seed is worth nothing, because 100
shapes cost five seconds. A seed's value is as a preset (what a target runs on untuned), not as
a way to tune faster.

### 3. Not accurate enough: no

The table under "Verdict". Three things made the difference, in this order:

- **The encoding of a size.** With log2 l and log2 (l / s) alone, every network from 4 units to
  64-64 lost 0.12% on multiplication with a worst case of 21%, all of it on the Karatsuba-FFT
  boundary: the FFT's time steps with its transform size and nothing in two logarithms shows a
  step. One more input, where the output's length sits inside its power of two (the mantissa
  `plog2` has already shifted out), brought 0.02% and a worst case of 5%. It names no algorithm.
  The same input did nothing for division (0.13% either way).
- **Soft labels.** Train toward q_k ∝ exp(−ln(t_k / t_best) / τ), τ from 0.05 to 0.15, not toward
  the fastest algorithm's name. A near-tie then costs nothing to get wrong and a 5x mistake
  costs a lot. Series, 3,840 workloads: 0.45% against 0.62% for the hard label, 0.83% for
  minimising the expected loss directly and 0.88 to 1.21% for a network that regresses every
  algorithm's ln t and takes the least. At 400 workloads: 1.3% against 2.3% and 2.7%.
- **A small network.** One hidden layer of 8 to 16 units for two or three inputs, 32 for
  thirteen. More units or a second layer changed nothing with all the data and lost with little
  (multiplication at 200 shapes: 16 units 0.10%, 16-16 0.26%). On series the width does bind
  below 32: 8 units lose 0.79%, 16 lose 0.58%, 24 lose 0.53%, 32 lose 0.46% and 64 lose 0.47%,
  and 16 units cannot fit even the workloads they trained on (0.30% there, 0.13% at 32). Past 32
  the training loss keeps falling and the test loss does not: what is left is data and noise. A
  network a family (the family is a type, so choosing one is free) is no substitute: 0.55% at
  16 units each and 0.51% at 32, the Hyper family alone needing the width.

Nearest neighbours, trees, forests and boosted trees on the same data were all behind the
network: 0.69% at best on series, 0.22% on multiplication without the extra input.

The worst case is better than today's on each dispatcher but is not small on series (42%): a
handful of workloads the network has no neighbour for.

## The four expected advantages

1. **It generalises across algorithms: yes, with one qualification.** One trainer did three
   dispatchers and one collector trait two of them (the series' timings came from the tuner's
   dump). Each declared its inputs, its algorithms and which can run (70 to 90 lines), against
   500 to 1,000 lines a section and the work counts kept beside each algorithm. The qualification is the encoding above: a generic recipe for
   sizes (the logarithm, and the place in the octave of each size that sets a transform) is
   still a choice someone makes.
2. **It survives internal changes: likely, not tested directly.** No real code change was put
   through it. What supports it: the network reached the equations' picks with no form at all,
   so there is no form to go stale, and a retune is seconds to minutes. On Rosetta, where the
   schema's defaults lose 3.52% (17% of shapes past 2%), a network from 200 shapes of that
   machine (23 s of timing) loses 0.11%. A retune is still needed after a change: the labels
   move.
3. **It is more accurate and sees the hardware: yes for multiplication, a tie elsewhere on
   picks, a clear gain on series as a whole call.** Most of what the present system loses is
   not in its equations: it is in the series table's picks (2.21%) and in the time the
   equations take to read (4.6% of the call where they are read).
4. **It handles complex landscapes: yes.** Thirteen inputs with one hidden layer of 32;
   division's 90-times cliff with 16.

## The series entry as a whole call

A pick's forced time plus its decision's, over the fastest forced algorithm, on the 960 test
workloads. The live table's lookup is taken as free.

| Layout | Mean | Total time | Past 2% | Past 10% |
|---|---:|---:|---:|---:|
| Today: the table, else the equations | 3.33% | +1.64% | 32.5% | 9.6% |
| The network for the equations, the table kept | 1.7 to 1.8% | +0.53% | 10 to 12% | 5.5% |
| The network past 20 decisions' time, the table's pick under | 1.4 to 1.5% | +0.4% | 20% | 2.6 to 3.0% |
| The network everywhere | 2.5 to 5.0% | +0.4% | 31 to 43% | 7 to 17% |

Ranges are the two costings of a decision (16 and 35 ns for the 16-unit network). "Past 20
decisions' time" is read off the measured time here; a real floor needs a rule on the inputs.

## Problems found

- **No data, no knowledge.** Trained under a cut and tested past it: multiplication trained on
  s < 256 is right everywhere beyond (0.00%), trained on s < 64 it has never seen the transform
  win and loses 197%. Division trained on d < 1,024 loses 1.1% beyond, on d < 256 4.4%. Series
  trained on outputs under 500 limbs lose 0.8% beyond, under 200 limbs 2.3%. Holding the inputs
  at the trained range is not a remedy (it helped division trained to 1,024 limbs and hurt
  everything else). The family
  ends at 1,000 limbs and exp and ln run far past it.
- **It gives no prices.** `MulEq::mul_ns` prices products inside division's, the series' and the
  batch's equations, and `dyn_div_best` prices a series' finalize. A classifier answers "which",
  never "how long". Converting a dispatcher leaves its equations in place for whoever still
  prices by them, until those are converted too. Top down is the order that works: series first.
- **A decision inside an algorithm is not a class.** Rect's block length, BZ's top block, the
  gains: a parameter needs an output of its own or stays a sweep. Not tried.
- **Timings depend on the dispatcher being tuned.** A Karatsuba level's time is its
  sub-products' picks. The measurement has to go bottom up, as `mul.kara`'s rows do today, or
  run under the picks of the tune before.
- **The hot inner decision stays a table.** `karatsuba_mul` asks at every node of its
  recursion: about 120 decisions in a product of 1,000 limbs, which at 10 to 30 ns each would be
  1 to 3% of it. The table can be written from the network (rule 2 says measured).
- **Noise goes straight into labels.** The efficiency cores' 30% rms is a seed that loses 0.39%
  where a clean one would lose less. The tune needs the same steady machine as now.
- **Not covered:** the batch dispatcher (its input is a form, not a few numbers), the static
  dispatchers, the thread count as an input, a real x86 machine, a network in the library's
  own entry.
- **Rules it would change.** Invariant 13 (every value in a tuning file is measured) and rule
  2's "never derived" for a table; rule 3's acceptance by a fit's rms, which becomes the time
  lost on held-out shapes; rule 1 itself.

## Benefits found

- **Correctness cannot depend on the weights.** Which algorithms may run is decided outside the
  network (the FFT's limit, `dyn_div_can`, the series' `can`), and it ranks only those.
  Invariant 1 holds by construction.
- **The acceptance test is the quantity wanted.** A fit is judged by its rms and a pick by the
  time it loses; they are not the same (rect's equation reads 12 to 17% rms here and its picks
  still lose 0.46%). A network is judged by the time lost and nothing else.
- **The measurements audit the present system.** Collected for training, they showed:
  - `mul.kara` loses up to 8% for s from 45 to 60 at l past 8 s (17 of 1,183 held-out shapes
    past 2%): its rows are measured to 4 s and the last cell stands for the rest.
  - `series.small` picks lose 2.21% on the 584 workloads it decides, 63% at worst. The
    equations it replaces there would lose 0.47%.
  - The series' equations cost 4.6% of the call where they are read; with their picks, 64% of
    those workloads lose more than 2%.
  - `div_rem_dyn` takes NR for quotients of 27 to 47 limbs by divisors of 1,300 to 3,900,
    where Knuth is 7 to 14% faster (`cargo tune division`).
- **Ties need no rule.** Soft labels do the tie band's work.

## If it is built

In the order the evidence supports:

1. **Series first.** The largest gain and the dispatcher whose fits are marked NOISY. Keep its
   table for calls under a microsecond, replace the equations.
2. Soft labels at τ near 0.1; one hidden layer of at most 32; sizes as `plog2` with the octave
   input where a transform is in play; shapes chosen by margin after a first random batch.
3. Tune over the whole range the library is used at, and decide what happens past it.
4. Sweeps stay for one-input decisions and for parameters inside an algorithm.
5. Keep the gate. A network has islands no form has.
6. Inference written by hand (a layer of compile-time widths, per-architecture SIMD: the
   compiler left the portable loop scalar); the trainer's matrix products from `nalgebra`,
   which tune builds already have. The same 3,000 Adam steps at the series' size (3,840 by 15,
   32 units) took 3.4 s on `gemm` and 5.6 s on plain loops over slices (8.9 s with indexed
   loops); at multiplication's 400 shapes, 0.10 s against 0.20 s.

Test before committing to it: a real internal change put through a retune (advantage 2), rect's
block length as an output, the batch dispatcher's inputs, the i7, and a network with constant
weights in the series entry against the tree before with `tuning_bias`.

## For whoever plans the build

What the report above leaves out: the recipe as it was run, what stands in the tree today, and
what is still to decide. Measured things say so; the rest is opinion or estimate and is marked.
Read with it `tuning_system.md` (the invariants, "Adding or changing a knob") and
`tuning_implementation.md`, "Lessons", each of which is from something that went wrong the first
time.

### The recipe that gave the numbers

All of it is `scripts/nn_tuner/nnlib.py` (`fit`, `train`, `Objective`), run by `explore.py` and
`series.py`.

- **Inputs.** `plog2(x)`: the exponent plus (mantissa − 1). `octave(x)`: 2 m − 1 for
  x = m 2^e, m in [0.5, 1). Products: `plog2(s)`, `plog2(l) − plog2(s)`, `octave(l + s)`.
  Division: `plog2(q)`, `plog2(d)`, the remainder as 0 or 1. Series: three flags for the family,
  `plog2(v + 1)` of terms, len, zeros, k, shift, x_bits, x_limbs, q_bits, r_bits and p_limbs, and
  lq and lr as they are: 15. Each input less its mean over its deviation on the training shapes
  (a port folds that into the first layer).
- **Network.** One hidden layer, ReLU, `f32`, a logit an algorithm. The pick is the greatest
  logit among the algorithms that can run; the same mask is in the softmax when training. Only
  ReLU was tried.
- **Target.** q_k ∝ exp(−ln(t_k / t_best) / τ) over the algorithms that can run. τ = 0.05 in
  every table above unless it says otherwise; 0.05 to 0.15 are alike.
- **Training.** Adam (0.9, 0.999), 3,000 steps, the step size a cosine from 1e-2 to 2e-4, a
  decoupled decay of 1e-5 on the weights, the whole set a step (4,096 at random past that),
  weights drawn normal at sqrt(2 / inputs). Two starts, the lower training loss kept.
- **From a seed.** 1,500 steps from 5e-3 to 1e-4 with a pull of 30 / n toward the seed's weights
  in place of the decay, the seed's input scaling kept.
- **Choosing shapes.** A first batch at random (50 for a product, 200 for series), then batches
  of that size, half the unmeasured shapes with the least margin between the two likeliest
  algorithms and half at random, the network trained anew each time. From a pool measured
  beforehand: a tuner would measure only what it chose.
- **Timing** (`examples/nn_collect.rs`). Shapes from `design::scatter`, even in the logarithm of
  each input. A probe runs once, is calibrated to a batch of 250 µs and timed a batch a round for
  three rounds in shuffled order, its value the median; a call of 5 ms or more gets two rounds
  and one of 100 ms or more is its own one sample. An algorithm past four times its shape's best
  is not timed again. The seconds quoted for a tune are this protocol's, worked out from the
  times (`probe_cost_s`), not a tune that was run.
- **The series' timings are the tuner's own** (`time_fit` at the thorough level, 2 ms batches,
  two passes): 100 s a 960 workloads, with four probes a workload a network would not need.
  How few and how short the batches can be before the labels suffer was not measured.

Not done, and a planner should know it:

- **The series' forced times still hold the entry's own work** (the term count, the eligibility
  pass), which the tuner takes off for its fits. The fastest algorithm is the same either way;
  the soft labels of the smallest calls are flatter than they would be. Division's numerator
  copy was taken off.
- **The whole-call numbers for series are a costing** (a pick's forced time plus a decision's
  benchmarked ns), not a replay in the entry. Rule 11 asks for the replay before they are quoted
  as a loss.
- **The Rosetta binary's first launch was its collection**, against the lesson on first
  launches. It is used only as another machine.

### What stands in the tree

Counted 2026-11-20 on this branch. The split inside the four sections with fits is an estimate
from their calls, not a reading of every line.

| Part | Lines | Under networks |
|---|---:|---|
| Schema, resolver, file format, `build.rs`, codegen | 2,625 | kept; a knob type for weights |
| `measure`, `sweep`, `check`, `check_items`, `design`, `synth`, `out` | 1,848 | kept |
| Sections with no fit: sqrt, bin_split, trans, agm, base | 554 | kept |
| The command line and tune loop, `tables`, `dispatch`, `sections/mod` | 1,240 | edited |
| `fit.rs` | 255 | goes |
| Sections with fits: mul, div, batch, series (28 calls of a fit between them, 10 of them batch's) | 2,907 | the fits go; sweeps, tables, probe builders and the family's walk stay |

- **Knobs:** 212. 111 are an equation's constants (mul 13, batch 52, div 18, bin_split 1, series
  27), 60 sweeps, 4 tables, 37 never measured. Of the 37, 26 are the static side's, which the
  user is reworking: leave it out.
- **In the library:** the equations, their work counts and the priced decisions are 1,250 lines
  or more (`mul.rs` 817, `div.rs` 244, `series.rs` 194 and its `Shape`'s methods, not counted).
  Tests name them about 180 times, in 5 of the 17 files (`test_mul.rs` 86, `test_batch.rs` 44).
- **Who reads whom.** `MulEq`: `mul_dyn`, division's equations, the batch's term-by-term
  prices, the series'. `HiEq`: the batch's windows, the series'. `DivEq`: the two division
  entries, the series' finalize. The batch's pick with its price: the series' merges and rect's
  rounds. `SeriesEq`: the series' entry alone. So the order that leaves nothing reading a
  deleted equation is **series, batch, division, multiplication**, and the tree runs between
  each.
- **A weights knob** (opinion): the file format already reads a flat array of numbers, and a
  table already has a live value a tune build swaps (`Value::Table`); a network can go the same
  two ways. Every finite weight is a valid value, since what may run is decided outside.
- **The two phases of a section** exist because a fit takes the shapes its table leaves. With a
  network a section is: measure, train, its table or floor, the gate.

### The batch dispatcher, read but not measured

Its choice is small: term by term, a shared transform, and where a component is in full with a
sum to split, its products apart (`batch_decide`). The FFT against the NTT is soundness, not a
choice. Its input is a set of forms, the inputs' lengths, the outputs' windows and the pool,
which a network of fixed width cannot take as it is. Opinion: the counts the dispatcher already
makes (the longest input, terms, inputs read, outputs, shifted terms, the transform's digits
with their octave, how much of each output is asked for, the pool) are 10 to 14 inputs, the
series' size, and 32 units the place to start. The wrong pick on record (three products in a
chain, unequal operands) says the lengths one by one matter, not the longest alone. A network
a form set, its inputs the lengths and the window, would need no encoding of a form: whether
the callers' forms are fixed where they are called was not checked.

### To decide (the user's)

1. Whether a table or floor under a network is measured, as rule 2 says, or written from the
   network. Karatsuba's recursion needs one either way.
2. What accepts a network in place of a fit's rms: a time lost on held-out shapes, at what
   number, and what a miss does (rule 4).
3. What a dispatcher does past the sizes it was trained at, and how far a tune goes. Rule 9
   keeps the series on the synthetic family, which ends at 1,000 limbs.
4. A parameter inside an algorithm (rect's block length, BZ's top block): an output of the
   network or a sweep as now.
5. The thread count: an input, or two networks as two knobs are a pair today.
6. What an untuned target runs on. A far machine's network as it is lost 6.7%; the schema's
   defaults lose 3.5% under Rosetta.
7. The levels: how many shapes quick, normal and thorough measure.
8. Invariant 13 and rules 1 to 3 as they will read.

### To measure before or while building

A real internal change put through a retune. Rect's block length as an output. The batch
dispatcher on a real encoding. The i7. A network of constant weights in the series entry
against the tree before (`tuning_bias`). How short the series' timing can be. An integer first
layer (13 ns of a decision's latency is turning sizes into floats). Inference on x86: `mul_add`
without the FMA feature is a call into libm, and the portable loop was scalar on AArch64. A rule
on the inputs for the series' floor (the costing above read it off the measured time).

### What went wrong while exploring

- A forced Karatsuba that did not force, and a hopeless algorithm that was hidden: "What was
  measured".
- **Anything else running reaches the labels.** Four Python jobs on the efficiency cores were
  enough to spoil the series' timings, whose pooled trees use every core; the sets were taken
  again. Timings taken on the efficiency cores under background QoS differ 30% rms from one
  measurement to the next.
- `dyn_div_alg` is `pub(crate)`: a collector outside the crate cannot read division's pick and
  timed the entry instead. One inside the tuner can.
- More units with little data is worse, a second layer is no better, and a network that
  regresses times is the worst of the targets: none of them is worth trying again without a
  new reason.

## The build

Series first, in three phases with a stop after each for the user: the tuner side (done
2026-11-22), the entry reading the network, the purge of what nothing then reads. The plan as
approved is `~/.claude/plans/valiant-hatching-book-of-79f9654c-092d-4197-858a-9cecdb824bb3.md`
on the M1; what it decided is here.

### Decided (the user's, 2026-11-22)

- **One hidden layer of 32, on every machine.** A more general and robust network is worth more
  than the smallest one; a network's cost at run time is met by widening the measured table.
- **The range is handled by a council.** Eight networks from eight fixed seeds ("a good starting
  amount"), a constant of the tuner. Where they pick differently the timings do not settle the
  pick: that is where the next shapes are timed, and what a tune prints of its reach. One
  network is trained to copy their vote and is the only one a tuning file will hold.
- **The range follows the level**, and since 2026-11-23 the stop below; nothing else does.
- **Inputs start large and redundant and are pruned by the developer after a first training**,
  with no system for it; an input that is not clearly redundant stays.
- **Three kinds of decision stay**: a cutoff, a one-input table, a network.
- **Rect's block length stays on its equation for now** ("a more intricate problem that needs
  more attention"), so Horner's and rect's fits stay for it (rect's equation takes four of
  Horner's prices) and only binary splitting's equation is to go.
- **The rect guard goes. The thread count is one input**, and a shape large enough for the pool
  to matter is timed on one thread as well.
- A tune starts every member from its seed, never from a preset's weights: a preset's value is
  what an untuned target runs on. (Mine, accepted: starts from a preset would agree wherever
  this machine has no timings, which is the one thing a council cannot see.)

Decided at the Phase 1 stop, 2026-11-23 (proposals of mine the user took: "I agree with all
your proposals here"):

- **The timed set is enough when the council splits on few enough of the untimed candidates in
  range, and how few follows the level.** First 2% at every level ("As for the 2% rule I think
  that is reasonable"; from the normal run below, where it would have stopped at 168 to 209 s
  of 362 with the vote's loss on unseen shapes at 0.31 to 0.26% against 0.25% at the end), then
  by level: "the 2% rule seems to be determining the runtime more then the thoughness so maybe
  tie the stop to the level of the tune". **2%, 1% and 0.5% for quick, normal and thorough**
  (theirs, the same day, in place of my 5%, 2% and 1%: "change the cutoffs to be 2%, 1%, and
  .5%"). A level's seconds of timing (120, 360, 1,200) stay as caps.
- **Moved to 3%, 2% and 1%** on 2026-12-01 ("Move too 3/2/1"), once clean runs existed: at the
  thorough level the cap ended both tunes rather than the stop (the series' 0.5% stop came at
  its cap's round, its vote on the unseen flat from round 12; the batch's second run reached its
  cap still splitting on 0.9%).
- **What accepts a network**: the copy's time lost on the unseen shapes is at most 1%
  (`net::ACCEPT`), as a mean and weighted by time, at the thorough level only. On the unseen
  and not the held-out quarter, which is harder the sooner a tune stops. The worst pick is
  reported, never judged.
- **A miss** is a rejected fit's: written and marked, the gate decides whether the section
  stays, and the developer stops and asks once, saying where the loss sits and whether the
  machine was steady (a network has no form to revise). Until Phase 2 nothing is written, so
  the mark is the report's line and the weights file's.
- **Pruning**: a group of inputs stays unless clearly redundant: a council without it loses no
  more than councils with every input from other seeds differ, and then one council without
  every group that passed must hold too. Done before Phase 2 (the input count is the knob's
  layout), from a thorough run's `--analyze`.
- **The family gets members with a p other than 1**, before that run.
- **The copy is what ships**, its gap to the vote in range accepted.
- **A thorough run on a steady machine, on mains**, for the weights Phase 2 ships, the pruning
  table and the acceptance reading.

### Why a council (measured 2026-11-22 on the saved timings, before the plan)

Networks trained under a cut and charged past it, 32 units:

- **Past its timings a network degrades by distance, not at once**: division trained to 2,048
  limbs loses 0.19% in the next octave against 0.10% measured there; the series trained to a
  frame of 500 limbs 0.66% against 0.44%, to 125 limbs 1.1%, 4.1% and 10.3% over three octaves.
- **Nothing simpler does better past the range**: holding the inputs at the edge lost 12% on
  products; one algorithm for everything past the edge 368 to 534% on division and 51 to 72%
  on the series (there is no consensus algorithm to find); a linear model, and a network with a
  linear part running on, no better than the network as it is.
- **Size is not what buys it**: 16, 32, 64 and 32-32 units are alike in range and within the
  seeds' spread past it.
- **The seeds' spread is the signal.** In range, networks from different seeds lose alike
  (0.02% apart on the series); past it 0.3 to 2.2% apart. Where five agreed past the range their
  pick lost 0.65% or less in eight cuts of nine, and most of the loss past the range sat on the
  shapes where they split (76 to 100% of it in five of eight).
- **A vote helps where the loss is the seeds' and not where it is shared**: on the series 3.7%
  to 2.2% (five voting) and 1.9% (fifteen); on division nothing (0.25% to 0.28% and 0.23%). On
  the series it never reaches what timing the shapes gives (0.3 to 0.6%), so moving the edge is
  the cure.
- **One network can be taught the vote** (trained toward it on every candidate's inputs, timed
  or not): past the range it loses what the vote loses to within 0.4%, and its own seed no
  longer matters (0.00 to 0.20% between seeds against 0.18 to 2.28%). In range it is one member.

### Phase 1, as built

`cargo tune series --net [--level L] [--analyze]` (`tuner/sections/series_net.rs`, the trainer
in `tuner/net.rs`). It writes no knob.

- **Inputs**: `Shape::inputs`, 26 in ten groups (`Shape::INPUT_GROUPS`): the family as three
  flags; terms, frame and zero limbs; the two shifts; x's bits and limbs; q's, r's and p's bits
  and the two mean logarithms; q's logarithm at the range's two Gauss points, the bits of its
  product and whether the first q is 1; P's, Q's and R's limbs; whether the kind is signed; the
  frame's and P's places in their octaves; the thread count. Sizes are `plog2(v + 1)`
  (`utils/net.rs`). rho and beta are left out: each is a sum of inputs already there.
- **Candidates**: the synthetic family over frames to 4,096 limbs at every level, about 14,000
  shapes with their inputs computed and nothing timed, 63 sets: the fits' members with q of 8,
  16, 24, 32, 40, 48, 56 and 62 bits; members of alternating sign (`series_net::Alt`), which
  nothing in the family was before; and, since 2026-11-23, members with a p of 8, 24 and 40
  bits (`series_net::Num`, on `Geo`, `Den` and `Big` of 32 and 56 bits: p under q, so a sum
  stays under 1, which leaves `Fact` and `Odd` out; with `Alt` they are held to the family's
  test, `test_synthetic_series_converge_and_agree`). A level's range is which of them may be
  timed: frames to 1,024, 2,048 or 4,096 limbs and a probe's work (limbs times terms) to 2^19,
  2^20 or 2^21, in at most 120, 360 or 1,200 s of timing (starting values).
- **Timing a shape**, with no equation to say what is hopeless: each algorithm that can sum it
  runs once, and those within four times the fastest go through `time_fit`; the others are
  read once more and charged the lesser reading. A frame or tree of 128 limbs or more is timed again on one thread. The
  entry's own work is taken off. Rect runs at the block length its equation picks.
- **The loop**: 240 shapes at random, then rounds: a council on three quarters of the timed
  shapes, and the next batch half where it splits (least margin first), half at random. It
  ends when the council splits on under 3%, 2% or 1% of the untimed candidates in range (by
  level, `council::stop`; 2%, 1% and 0.5% until 2026-12-01), when every one is timed, or at the
  level's cap. Then a copy
  toward the vote over every candidate, in range or past it.
- **What it prints**: each round's split rate and the vote's loss on unseen shapes (160, 320
  or 1,280 scattered over the range, timed first); the live dispatch's picks, one member, the
  vote and the copy, on the held-out quarter and the unseen, by thread mode; the verdict
  (accepted or REJECTED, the copy on the unseen against 1%, also the second line of the weights
  file); the peel (the outer octave withheld against the council that saw it); the split rate
  by octave of frame to 4,096 limbs; inputs that did not vary. Every timed row goes to
  `series_net_timed.tsv` (`held` 0 trained on, 1 held out, 2 unseen). Its heat check is a fixed
  series timed before every chunk, which it waits on (a minute at most) while that reads 5%
  over its first reading.
- **`--analyze`** (what the inputs are worth, from the run's own timings): four councils with
  every input from other seeds, a council without each of the ten groups, one without every
  group that passed, and a council without each single input of a group of several: 39
  councils, each by its vote's time lost on the unseen and on the held-out rows. A group
  passes when it loses no more than the most a council with every input does, on both sets.
  It is most of such a run: about 10 s a council, 417 s of a quick run's 605 and about 395 s
  of the first thorough run's 1,696. A run's last line says where its time went.
- **The trainer agrees with the Python** on the saved timings (`examples/nn_check.rs`):
  products 0.02% against 0.02%, the series on the old 15 inputs 0.51% (0.05 between members)
  against 0.50% (0.04). Eight members of the series' size train in 4.5 s on the pool.

### Where Phase 1 left the plan

- **The plan's second stopping rule was no rule.** "Until the untimed candidates split no more
  often than held-out timed shapes" compares two samples of one population, neither trained on:
  it held after 360 shapes. Removed; the first runs below stopped on their budgets. In its
  place since 2026-11-23, the user's: under 2% of the untimed split ("Decided").
- **Timing costs a tenth of the estimate, so the budgets are too large for the pool.** At
  quick, 120 s timed 7,900 of the 9,100 candidates in range; the vote's loss on unseen shapes
  was level from about 1,800 (22 s). They are caps since the 2% rule; the numbers are the
  user's to set.
- **`p_bits` never varied**: every member's p(n) was 1, as it is in every series the library
  itself sums (exp's, atanh's), and the guard held its weights at zero. It varies since the
  members with a p (2026-11-23, the user's).
- **A copy is one member in range**, as measured before the plan: on unseen shapes 0.37%
  against the vote's 0.27% in one run, 0.18% against 0.06% in another.
- **The heat check waited on itself.** Back from its own five-second sleep the thread read the
  reference on an idle core, several times slow (six times in one run), and slept again to its
  one-minute limit: 60 to 140 s a run. The reference now runs for 30 ms before it is read (26 s
  of waiting in the next run, and at most 1.4% over its first reading).
- **One reading could be an algorithm's time** (found by the first thorough run, below): an
  algorithm past four times the fastest in its one run was charged that run, so a single slow
  reading of the fastest algorithm became its time and every right pick of it was charged
  thirty times over. What reads hopeless is now read twice and the lesser kept.
- `Shape::DIALS` and `dials()` stay (the fits' dumps and the Python read them). The unseen
  shapes are timed before the loop and outside its budget. The wider family added 35 s to a tune
  build (1m00 to 1m35, and 1m42 with the p members). `Alt` is in `series_net.rs`, not `synth.rs`, which the bias bench takes whole.

### First runs (2026-11-22 and 23: functional checks, not tunes)

Three at the quick level (two on battery, the third on mains) and one at normal (on battery,
the machine busy as it began). The decision's own time is not counted. These four ran to
their budgets, before the 2% stop.

| Level, and on what | The live dispatch's picks | The vote's | The copy's |
|---|---:|---:|---:|
| quick, unseen shapes (320 rows) | 1.92%, 2.11%, 2.06% | 0.06%, 0.27%, 0.20% | 0.18%, 0.37%, 0.22% |
| quick, timed and held out (3,900 rows) | 2.01%, 2.31%, 2.18% | 0.37%, 0.53%, 0.30% | 0.42%, 0.65%, 0.37% |
| normal, unseen shapes (640 rows) | 2.31% | 0.25% | 0.32% |
| normal, timed and held out (3,580 rows) | 2.01% | 0.41% | 0.57% |

- The held-out shapes are harder than the unseen: half of what is timed was chosen where a
  council split. The live dispatch was not tuned on the wider family.
- **What the budgets bought.** Quick: 7,700 to 7,900 shapes in 120 s, the vote's loss on the
  unseen level from about 1,800 (22 s). Normal: 7,163 shapes in 362 s, the loss 0.35% at 2,285
  shapes (108 s) and 0.25% at the end. Training was 72 to 76 s a run, sixteen rounds.
- **The peel.** A council that timed nothing in the outer octave lost 0.73% and 0.86% there
  (quick, past 512 limbs) and 0.72% (normal, past 1,024), against 0.48%, 0.43% and 0.43% for the
  council that did. In one quick run the order was the other way (0.38% against 2.30%), on two
  2-term series among 400 rows.
- **Splits by octave of frame**: 5 to 14% in range, 14% in the first octave past a quick range
  and 13 to 21% in the last.
- **One thread against the pool**: of 4,271 shapes timed in both, the fastest algorithm differed
  at 115; binary splitting ran up to 3.2 times faster on the pool and, at its worst, 2.3 times
  slower.
- **What each group of inputs is worth** was read once, at quick: 0.60% with every input, 0.41
  to 0.73% without one group, three networks each. That is inside the members' spread, so it
  settles nothing; it wants a thorough run on a steady machine.

- **The 2% stop's first run** (quick, 2026-11-23, on mains; a noisier run, the fit probes'
  passes 3.1% rms apart against 1.6%). It ended at round 12: 3,570 shapes in 52 s of the 120,
  the council splitting on 1.6% of the untimed, 44 s of training. On the unseen the vote lost
  0.18% and the copy 0.20% (the live dispatch 2.11%); on the held out 0.69% and 0.85% (3.16%),
  the noise alone 0.41% there. The peel read 1.57% against 0.69%.
- **The held-out quarter is no measure to compare runs by.** Half of what is timed is chosen
  where a council split, so the sooner a run stops the harder its held-out set: 30% of it split
  in that run, 17% in the normal run that went to its budget. The unseen are scattered and
  choose nothing.
- **Where the copy's loss sits** (that run, its dump replayed): 4.6% of the held-out rows lose
  over 5% and carry 84% of the mean, 1% lose over 20% and carry 43%; the 15 worst are all Hyper.
  The two worst (135% and 109%) are bad readings, not picks: binary splitting on a call of 5 to
  7 us read 2.4 and 2.6 times on one thread what it read in pool mode, where no pool is reached
  (6 such among 2,800 under 30 us). By the fastest's time the copy and the live dispatch are
  level past 100 us (1.35% against 1.40% from 0.1 to 1 ms on 151 rows, 0.17% both past 1 ms on
  25) and the copy is ahead under it (0.4 to 1.4% against 3.1 to 3.5%), most of all on series
  of 1 and 2 terms (0.94% against 12.0%). The modes themselves differ only past 200 us, where
  binary splitting is a median 1.47 times slower on one thread.

- **With the stop by level (then 5% at quick), the p members and the new `--analyze`** (quick,
  2026-11-23, on mains, the passes 1.1% rms apart). 13,858 candidates, 10,530 in range. It ended at round 12:
  3,570 shapes in 46 s, the council's splits on the untimed having gone from 6.0% to 2.1% in
  one round (so 5% and 2% end a quick tune within a round of each other). Verdict: accepted,
  the copy 0.42% on the unseen and 0.27% of their time (the vote 0.30%, the live dispatch
  2.85%); on the held out the copy 0.93%, the vote 0.81%, the live dispatch 3.00%.
- **The analysis needs both sets of rows.** On the 320 unseen rows the four councils with every
  input read 0.29%, 0.29%, 0.30% and 0.51%, so every group and every input alone passed, while
  a council without all ten groups lost 24%. On the 1,784 held-out rows the four read 0.76 to
  0.84%, and without the call's inputs, x's, the coefficients' or the sign a council lost 1.08
  to 1.17%; `p_bits` alone 1.14%. The mark therefore asks both sets (my reading of the rule,
  the stricter one), and the thorough level times 1,280 unseen shapes where it timed 640. A
  quick level's table settles nothing: it is the thorough run's that is read.

### The first thorough run (2026-11-23): REJECTED, on a machine that was not steady

`series --net --level thorough --analyze`, at the user's cutoffs. On battery (100% to 80%), and
another session was compiling `bigbits-ntt` through its first seven minutes, which is when the
unseen shapes are timed, and twice later. The run's own line failed: the fit probes' passes
6.5% rms apart (1.1 to 3.1% in the quick runs). **Not a tune to keep; to be run again on mains
with nothing else running.** Its dumps are `target/tuning/series_*_thorough_1123.*`.

- 13,831 of the 13,858 candidates in range; 1,280 unseen shapes timed in 153 s. It ended at
  round 16 on the 0.5% stop: 8,713 shapes in 965 s of the 1,200, 107 s of waiting, 76 s of
  training, 28 minutes (1,696 s) in all, the other 395 s the analysis' 39 councils. The council's splits on the
  untimed went 7.4%, 3.4%, 1.6%, 0.7%, 0.5% over the last five rounds (360 to 965 s), so the 2%
  and 1% stops would have ended it at 590 and 754 s.
- **Verdict: REJECTED**, the copy 1.64% on the unseen against 1%, and 0.30% of their time.
  One row carries it: a pick charged 2,957% (the live dispatch's, the vote's and the copy's
  alike) is 1.16 points of a mean over 2,560 rows. Without that row the copy's mean is 0.49%
  and the vote's 0.30%; the live dispatch read 3.40%, and 1.17% of the time. The cause is the
  timer's, fixed since ("Where Phase 1 left the plan"). The noise alone cost a pick 0.81% on
  the unseen and 0.31% on the held out, against 0.01 to 0.05% in every earlier run.
- **Held out** (4,356 rows): the live dispatch 2.54%, a member 0.81%, the vote 0.65%, the copy
  0.80%. By time the live dispatch is ahead there (0.72% against 0.84% and 1.11%): these are
  the shapes the council split on, and one bad reading of 653% is among them. By the fastest's
  time the copy loses 0.45 to 0.78% under 100 us (the live dispatch 1.8 to 3.4%) and 0.85%
  past 1 ms on 211 rows (0.30%): picks of 30 to 40% off on calls of 1 to 5 ms, to be read again
  on steady timings before anything is made of them.
- **The outer octave is the weak one**: on the 456 held-out rows past 2,048 limbs the council
  loses 1.97% (2.50% for one that timed nothing there).
- **What the inputs are worth** (indicative, for the timings it stands on). Four councils with
  every input: 1.43 to 1.51% on the unseen (the bad row in all of them), 0.64 to 0.70% on the
  held out. No worse without: the kind's flags (1.45%, 0.69%), the shifts (1.47%, 0.68%), q's
  growth (1.46%, 0.66%); and without all three together, nine inputs of the 26 (1.45%, 0.66%).
  Worse without: x (1.61%, 0.99%), the coefficients (1.50%, 0.85%), the sign (1.71%, 0.78%),
  the call (1.48%, 0.77%), the exact fraction (1.49%, 0.75%), the pool (1.50%, 0.73%) and, by
  0.02 on the held out, the transform position (1.41%, 0.72%). Alone, `p_bits` (0.82% on the
  held out), `len` (0.83%) and `x_limbs` (0.82%) are the single inputs most missed.
- A quick run after the timer's fix (functional): ended at round 13 on the 2% stop, 4,462
  shapes in 75 s; accepted, the copy 0.43% on the unseen and 0.90% of their time.

### Phase 2, as built (2026-11-23, the user's go-ahead: "lets go ahead with plan and finish up")

The plan changed so that tunes are batched (the user: the machine "cant be used while these
tuning runs happen"): timings are collected once and replayed, Phases 2 and 3 are built on
provisional weights, pruning moves after Phase 2, and every remaining measurement is one
unattended batch at the end.

- **Collect and replay** (`series_net.rs`). `series --net --collect FILE` times every unseen
  shape and every candidate of the level's range into FILE, a shape a line (its two runs, each
  pass, the entry's work, the dispatch's pick, the seconds it took), in a random order;
  stopped, it resumes where it was; a shape whose passes are over 10% apart is timed again, three
  times at most. `series --net --timings FILE` runs the whole report from FILE and times
  nothing: the loop reads a shape's times and spends the seconds they took, so its rounds, its
  stop and its cap are a live tune's. A file is one build's on one pool. Checked at quick: a
  collection killed after 20 s resumed from its 56 shapes to 12,267, and a tune replayed from
  it (4,462 shapes, accepted) in 81 s of training alone.
- **The weights knob**: `Ty::Net { inputs, hidden, outputs }`, `Value::Net`, `DefaultValue::Net`,
  `Range::Net`, `Kind::Net` (`schema_types.rs`, `resolve.rs`, `hash.rs`, `build/codegen.rs`,
  `tuning/mod.rs`): a slice of `f32` beside the tables, swapped whole in a tune build. Valid at
  its type's length with every weight finite, and nothing else: the mask is outside the
  network. A file holds each weight as the shortest decimal that reads back to its bits. Its
  inputs and widths are the section's `derive` number, so a stale one drops it as it drops a
  table.
- **`series.pick_net`**, 26-32-4 (`schema::SERIES_NET`, asserted against `Shape::INPUTS`). Its
  default, `src/tuning/series_pick_net.in`, was provisional (the copy of the rejected
  thorough run above) until 2026-11-30, and is now the clean thorough run's copy ("The first
  clean thorough run").
- **The kernel** (`utils/net.rs`): `logits` and `pick`, the NEON layer of `nn_infer.rs` and a
  portable loop elsewhere (`nn_infer.rs` keeps its own copy, beside the two-layer networks it
  also times: the plan had it call the library's); the pick is the greatest logit among the algorithms allowed, and
  the first allowed where no logit compares (weights that overflow).
- **The entry**: a dynamic node's `Shape::decide` is `decide_at(ok, k::series::pick_net(),
  rayon::current_num_threads())`: the network's pick among what can sum the range, and rect's
  block length from its equation (`rect_m`). The table is read ahead of it as before. The rect
  guard is not read. Static nodes are as they were. (Since 2026-12-03 the two picks are two
  functions, `Shape::decide_net`, which only a build with `std` has, and a static node's
  `Shape::decide_model`; `SeriesNode::decide` is the node's choice between them.)
- **The tuner**: `series::tune_late` refits Horner's and rect's equations and then trains the
  network under them (`series_net::report`), which a tune writes as `series.pick_net` with its
  verdict as evidence (`REJECTED` where the copy misses 1%, counted with the fits'). The
  decision a table is measured against is the network's (`decide_probe`). The guard's sweep is
  gone. `series` is at version 11, so the preset's `[series]` falls through until a tune is
  written (one more build warning).
- **Checked**: the tune-feature suite, 691 passed, with the entry on the network. A quick tune
  of the section end to end into a scratch file (`cargo tune tune series --level quick --out
  FILE`, the machine busy): 212 change points in the table, the network accepted at 0.46% on
  the unseen and 0.91% of their time, the gate at 0.98 of the values before over 78 workloads,
  and `cargo tune dispatch`'s line for the series at 2.7% of a call on average, past 5% at 10
  indices of frames of 2 limbs (3.4% and 14 under the equations).

### Phase 3, as built: the purge (2026-11-23)

What nothing reads since the entry picks by its network, removed:

- **`utils/series.rs`**: binary splitting's equation (`bin_split_parts`, `leaf_parts`,
  `merge_parts`, with `SeriesEnv::mul`, `fused` and `div_ns`, `Shape::est` and `part`),
  `SeriesEq`'s `bin_split` and `wake` and `BIN_SPLIT`, `SeriesEnv`'s division and pool gates,
  `Parts::wake`, the guard (`SeriesGuards`, `Guarded`, `Shape::guards`, `SeriesNode::guards`)
  and the comparison of predictions (`decide_with`). A dynamic node's `Costs` has no
  prediction for binary splitting (`bin_split: None`), and `SeriesNode::parts` is Horner's and
  rect's. Static nodes are untouched: their model, `Work` and `horner_first` are as they were.
- **The schema**: the twelve `series.bin_split_ns_*`, `series.bin_split_par_gain`,
  `series.rect_rho`, `series.rect_x_limbs`.
- **The tuner** (`sections/series.rs`): binary splitting's fit, the parallel gains, the
  guard's sweep, and the report of the equations' picks. `fit_equations` is Horner's and
  rect's; `cargo tune series` reports those two fits and the decision's share of a call.
- **Tests**: the guard's assertions, `test_bin_split_parts_count_the_tree` and
  `test_bin_split_finalize_and_x_leaf_terms` (the tree's equation), and the dynamic nodes'
  third prediction; `test_shape_inputs_and_the_networks_pick` is the old guards test's rest.

Left, each for a reason:

- **`bin_split.dyn_wake_ns`**, measured and read by nothing now. Removed 2026-11-30 (the user:
  "clean up and conclude any other work"): `bin_split` went to version 5, and the preset's
  `[bin_split]` was carried to it by hand, its line gone and every other value as it was (the
  two put back by hand on 2026-11-20 among them).
- **`Parts`' `division` and `alloc` columns**, unused: the fitted columns keep their places and
  their knobs' names.
- **Rules 1 to 4 of `CLAUDE.md`** as written (for equations): their wording for networks is
  the user's.
- **The fits' rows changed as a side effect**, and nobody chose it: Horner and rect were timed
  where each was predicted within 50 times the best of three, and with no prediction for
  binary splitting it is the better of the two. In a quick tune after the purge the refit read
  Horner 4.5% held out over the 116 shapes the table hands on and rect 14.4% over 29 (4.2% and
  14.2% before it, at quick too, the machine busy both times). Their equations are read for
  rect's block length alone now, so which series they should be fitted on is a question of
  its own, with that piece (the user: "dealt with later").
- **Under the schema's defaults**, which every build runs the series on until a tune is
  written, Horner's and rect's prices are the M1's older ones: `cargo tune series` read them
  at 17% and 20% rms against 5% and 6 to 8% fitted now, and with no small table the decision
  is 10% of a call on average over that report's series (134% at the shortest).

Checked after it: the three suites (below), every example and the bias bench building, `cargo
tune series --level quick`, and a quick tune of the section end to end into a scratch file
(214 change points; Horner 4.5%, rect 14.4% NOISY; the network accepted at 0.64% on the unseen
and 0.85% of their time; the gate 0.91 of the values before, which were the schema's defaults;
`dispatch`'s series line 2.9% of a call on average, past 5% at 11 indices of frames of 2 and 4
limbs; the machine busy: the fit probes' passes 7.1% rms apart).

### The end batch (`scripts/net_batch.sh STACK STEP`)

Every measurement that wants the machine to itself, as three unattended steps for a stack
(`series`, `batch`, `div` or `rect`; until 2026-11-30 the series' own `scripts/series_net_batch.sh`):

- `collect`: every shape of the thorough range timed once into
  `target/tuning/STACK_net_thorough.tsv` (the series' about 40 minutes; resumable). On mains,
  with no other session building or benchmarking: the script refuses otherwise (`FORCE=1`).
- `analyze`: a thorough tune replayed from that file with what the inputs are worth. Nothing is
  timed, so any time, on a busy machine too.
- `final`: the network's section tuned at the thorough level into
  `target/tuning/STACK_final.toml` (no build reads it and the preset is not written), then
  `tuning_bias --compare` of this tree under that file against the tree before (a worktree of
  the commit the stack's network was built on, at its own preset: the series' `dc08965`, the
  batch's `74a5884`, division's `c147896`, rect's `316339c`), on the stack's items on the pool
  and on one thread, and on its callers'. Division's tables are measured first into the same
  file (`tables`: they hand on to the network), and rect's `final` tunes the series after its
  own section, into the same file (`also`: the series' table and network were timed at the
  lengths before).

### The first clean thorough run (2026-11-30): ACCEPTED

`collect` on mains, nothing else running (checked with `ps`): 16,122 shapes (2,308 unseen,
13,814 candidates) in 2,440 s of timing, 10 s of waiting; 115 timings taken again for passes
over 10% apart, 1 left so after 3; the reference read up to 2.5% over its first; **the fit
probes' passes 1.2% rms apart** (6.5% in the rejected run). Then `analyze`, a replay: 446 s,
85 of them training, 360 the inputs' councils. Logs: `target/tuning/series_net_collect.log`,
`series_net_analyze.log`; the copy's weights `target/tuning/series_pick_net.txt` (not yet the
default).

- **Stop**: round 16 on the 0.5% stop (the council split 0.4% of the 5,852 untimed), 7,979
  shapes (1,994 held out) in 1,206 s of the 1,200 cap: at thorough the stop and the cap land
  together. The splits went 6.0, 3.0, 1.3, 0.7, 0.4% over rounds 12 to 16 (542, 673, 840,
  1,048, 1,206 s). The looser set's thorough stop (1%) ends at round 15, 6,971 shapes, 1,048
  s; 2% and 3% both at round 14, 840 s (round 13 read 3.0%, not under). The vote on the
  unseen is flat at 0.29 to 0.30% from round 12 on; the held out keeps falling (0.87, 0.87,
  0.82, 0.64, 0.53%) but grows each round toward split shapes, so its rounds don't compare.
- **Verdict: ACCEPTED**, the copy 0.42% on the unseen against 1%, and 0.36% of their time.
  Worst picks (reported, not judged): the copy 49.3% on the unseen, 55.0% on the held out.
- **Unseen** (2,560 rows, noise 0.01%): live dispatch (the provisional weights) 0.44%, a
  member 0.39%, the vote 0.30%, the copy 0.42%; of the time 0.36, —, 0.32, 0.36%.
- **Held out** (3,988 rows, noise 0.01%): live 0.56%, a member 0.72%, the vote 0.53%, the copy
  0.72%; of the time 0.46, —, 0.32, **0.81%** (on one thread the copy 0.91%, the vote 0.30%).
  The copy is the weak step: it gives up 0.12 points of the vote's mean on the unseen and
  0.19 on the held out, and by time on the held out it is behind the provisional weights.
- **Outer octave**: past 2,048 limbs (398 held-out rows) this council 0.84%, one that timed
  nothing there 1.14% (1.97% and 2.50% in the rejected run).
- **Splits by frame**: 7.3 to 15.8% of candidates, most at 129 to 256 limbs.
- **What the inputs are worth** (vote, unseen / held out). Four full councils: 0.29 to
  0.31% / 0.53 to 0.61%. No worse alone: the shifts (0.26 / 0.60), the exact fraction (0.31 /
  0.60), the transform position (0.28 / 0.51). **All three out together: 0.32 / 0.65%, past
  the full councils on both**, so the user's confirmation step fails, narrowly. Worse without:
  sign (0.55 / 0.70), x (0.46 / 0.76), coefficients (0.41 / 0.75), pool (0.36 / 0.67), call
  (0.34 / 0.68), kind (0.33 / 0.57), q's growth (0.32 / 0.59). Single inputs most missed:
  `p_bits` (0.42 / 0.78), `x_limbs` (0.43 / 0.64), `len` (0.36 / 0.72), as in the rejected run.
  Of the rejected run's three candidates only the shifts are a candidate again; the kind's
  flags and q's growth are now just past the full councils.

### The final tune (2026-11-30): ACCEPTED, and the A/B

`scripts/series_net_batch.sh final` (now `scripts/net_batch.sh series final`) on the same steady machine, five idle minutes after the test
suites: `cargo tune tune series --level thorough` into `target/tuning/series_final.toml` (the
preset not written), then `tuning_bias` of this tree under it against `dc08965` at its own
preset. Logs: `target/tuning/series_final_tune.log`, `series_final_ab.log`; the tree before is
the worktree `target/tuning/tree_before`.

- **The tune**: fit probes' passes 0.7% rms apart; Horner's fit 3.2% rms, 3.5% held out;
  rect's NOISY, 6.9% rms, 7.7% held out (accepted as it is, the user's standing word);
  `series.small` 209 change points over 8 kinds. The network stopped at round 16 on the 0.5%
  stop, 8,459 shapes in 1,216 s (the cap 1,200 again), 6 s waiting, the reference up to 3.2%
  over its first. **ACCEPTED**: the copy 0.37% on the unseen and 0.19% of their time (the vote
  0.29%, 0.33%); on the held out the copy 0.81%, 0.85% of the time (the vote 0.70%, 0.47%).
  Peel: past 2,048 limbs this council 2.64%, one that timed nothing there 0.94% (0.84% and
  1.14% in `analyze`): the outer octave is the weak one again.
- **The live column is the entry, table and network**: it read 1.36% on the unseen and 1.80%
  on the held out. Replayed in Python on the same rows (the replay reproduces the tune's own
  copy to the hundredth), the network installed that day reads 0.42% / 0.33% of the time on
  the unseen (its own `analyze` figure) and 0.58% / 0.66% on the held out, so the network
  carried over to fresh timings. The live column parts from it only in frames of 4 to 512
  limbs, where the new `series.small` decides by kind: at 16 and 32 limbs the entry loses 3.6%
  and 3.4% on average where the network alone loses 0.4%; from 1,024 limbs the two agree. By
  time it is nothing (0.35% against 0.33% on the unseen), the calls being small. The two runs'
  timings agree: every algorithm read 2.7% faster in the tune, the ratio of binary splitting
  to Horner moved 0.1% (median), and the fastest changed at 167 of 19,464 rows.
- **The decision's cost** (`cargo tune dispatch`): 2.6% of a call on average past the table,
  past 5% at 12 indices, BBP of 64 to 128 terms in frames of 2 to 4 limbs (21.6%, 19.2%,
  13.5%), each one the table hands on itself.
- **The tuner's gate**: 0.983 over 78 workloads against the schema's defaults; slower, `series
  hyper geo56 w64 t64 x256` 1.121 (0.997 in the A/B against the tree before).
- **A/B against the tree before** (after / before; 0 hash mismatches in 100 items). The
  series on the pool: geometric mean **0.986** over 26; on one thread **0.989**. The best:
  `hyper den32 w120 t100 x2000` 0.92, `hyper fact w120 t600 x7680` 0.95, `hyper geo56 w700
  t100 x300` 0.95. Slower, the interval clear of 1: `hyper geo8 w64 t64 x4096` 1.046 (both
  modes), `hyper fact w30 t200 x1920` 1.034 (both), `hyper geo56 w256 t256 x4096` 1.010 and
  1.012, and on one thread `hyper geo8 w16 t16 x128` 1.028 and `hyper geo8 w256 t64 x1024`
  1.004. Exp, ln, theta and the AGM on the pool: **1.001** over 48; slower `ln_dyn` at 16
  limbs 1.017, at 2 limbs 1.012, at 4 limbs 1.005, `exp_dyn` at 16 limbs 1.007, `theta_dyn<5>`
  at 100 limbs 1.003. Their causes are not looked into.

### What is left for the series

1. ~~**`collect`, then `analyze`**~~: done 2026-11-30, above.
2. ~~**The pruning decision**~~: none (the user, 2026-11-30: "lets keep all parameters and
   proceed"; the confirmation had failed narrowly, and the two runs pointed at different
   groups). `Shape::INPUTS`, `SERIES_NET` and the `derive` number are unchanged; the
   default weights are the clean run's copy as it stands.
3. ~~**`final`**~~: done 2026-11-30 ("The final tune"), and on the user's word ("Settle both")
   its `[series]` is the preset's, written by hand from `target/tuning/series_final.toml`.
   The same word settled the batch's equations against rect: rect's block length prices its
   rounds by the batch's dispatcher (`batch_forms_ns`, every term of `BatchEq`), and the user
   has deferred rect's length, so whatever picks the batch, `BatchEq` stays fitted until
   rect's length has a decision of its own (it has, a network's, since 2026-12-01: "Rect's
   block length"; `BatchEq` is the tuner's baseline alone now).
4. **The user's words**: ~~`bin_split.dyn_wake_ns`~~ (removed 2026-11-30); ~~rules 1 to 4's
   text~~ and ~~the cutoffs~~ (2026-12-01, below); whether the two equations' rows should follow
   where rect is picked (not taken up on 2026-12-01: open).
5. Not in this plan: rect's block length as a network of its own (built 2026-12-01), the
   static side, the other stacks (multiplication, division, the batch), and the i7.

Found on the way: a series of 2 terms in a frame of 500 to 1,000 limbs is rect's by 2 to 3
times (rect 0.55 to 0.75 us against binary splitting's 1.1 to 2.4), and the live dispatch
takes binary splitting. Left as it is.

## Rules 1 to 4 for networks (the user's, 2026-12-01)

`CLAUDE.md`'s rules 1 to 4 are worded for equations. This wording, proposed on 2026-11-30 as a
restatement of the decisions above ("Decided"), the user took rule by rule on 2026-12-01 ("1.1 -
Yes", through "1.4 - Yes"), with the stop moved to 3%, 2% and 1% the same day; `CLAUDE.md`
carries it, and rules 1 to 4 as worded for equations hold for every fit still read.

1. **One input: a sweep. Several inputs: a pick network** (one hidden layer of 32, on every
   machine), trained on the stack's own measured times: a council of eight from fixed seeds,
   the timed set grown where it splits, one network copying its vote, which is what ships. An
   equation stays only where something needs a price (a cost model: BZ's top block reads
   Knuth's and BZ's; the example taken on 2026-12-01 was rect's block length reading the
   batch's, which went that day), fitted as rule 3 says.
2. **A dispatcher's table is measured at each index**, and exists only where the network's
   decision costs more than 5% of the call; the network decides past it. The floors under it
   are swept knobs.
3. **A network is accepted when its copy loses at most 1% of the time on unseen shapes**, as a
   mean and weighted by time, at the thorough level; the worst pick is reported, never judged.
   The level sets the range and the stop (the council split on under 3%, 2% or 1% of the
   untimed in range; 120, 360 or 1,200 s of timing as caps), nothing else. Which inputs a
   network needs is developer analysis (`--analyze`), and pruning is the user's word: a group
   stays unless a council without it is no worse than full councils from other seeds differ,
   and those that pass must hold out together.
4. **A rejected network**: written and marked, the gate decides whether the section stays, and
   the developer stops and asks once, saying where the loss sits and whether the machine was
   steady.

## The council: one tune for every stack (2026-11-30)

The series' tuner held a loop that knows nothing of series: candidates with their inputs and
nothing timed, a council trained on those timed, the timed set grown where it splits, the stop
by level, the unseen set and the verdict, the peel, the inputs' analysis, and the collection a
tune replays. It is `tuner/council.rs` now, behind a trait a stack implements (`Stack`: its
candidates, its timing where it is called, its reference probe, its range by level and how it
names things); every stack had three ways (series, batch, division, products) until rect's block
length, which has twenty (a stack's own count since 2026-12-01: "Rect's block length"). The
series is a thin `Stack` (`series_net.rs`). Checked by replaying the clean thorough collection through both:
the copy's weights the same to the bit (`60c49be3...`) and the report the same line for line but
for the seconds of training. The stop and the cap by level (3%, 2%, 1% since 2026-12-01, 2%, 1%,
0.5% before; 120, 360, 1200 s) are `council::stop`, the user's numbers for every stack until they
say otherwise. Its wait for the machine is `measure::rest`, which the batch section's fits share.

## The batch (2026-11-30): built, waiting on its timing

The user, given the batch or division as the next stack: "Settle both and then do batch mul";
and then "just go ahead and find the best way to impliment the tuner for the batch engine and go
ahead and clean up and conclude any other work that is needed from the previous".

**How it stands against the series' decisions** (which hold for later stacks unless the user
says otherwise): one hidden layer of 32; a council of 8; the range and the stop by level; a
large input set pruned after a tune's analysis; accepted at 1% on unseen shapes at thorough, a
miss a rejected fit's; the thread count an input; collect and replay from the start; three kinds
of decision (cutoffs, tables, networks): the floors `batch.terms_to` and `batch.sparse_to` stay
swept, and the network decides past them, as the series' does past its table.

**What is built.**

- *The pick* (`mul.rs`): `batch_decide` is `batch_ways` (what each way needs, worked out once:
  the counts the floors read, term by term's counts, the shared transform's shape and counts,
  products apart's shape) and then the network's pick among the ways that can run
  (`batch_pick.net`, `crate::utils::net::pick`). No mirror: the tuner's facts
  (`batch_facts_at`) read the same `batch_ways`.
- *The inputs* (`BATCH_NET_INPUTS`, 51 in ten groups as built; 21 in eight since the pruning of
  2026-12-01, below): size (the longest, shortest and mean
  input), counts (inputs, outputs, terms, distinct products), term by term's passes, the shared
  transform (can run, the NTT's, its digits and their octave, terms shifted by whole digits),
  products apart (can run, digits, octave), the window (one or not, its lowest floor), the
  largest shift, each input's limbs (six, the longest first), each term (eight, the largest
  first: its longer operand, the two's ratio, its shift in limbs), and the thread count. The
  wrong picks on record (a chain of three with unequal operands) are why each input and each
  term are there; `--analyze` and `scripts/nn_tuner/batch.py` say which groups to keep.
- *The thread count* is read only where a way can pass a pool gate (the FFT's handed points past
  `batch.fft_par`, the NTT's span or a product's coefficients past what no pool floor of the
  NTT's tuning could take, `utils::ntt_calm`: `batch_net_pool`; it was `mul.ntt_par` until
  2026-12-03, when the NTT crate's second API took the gates, so the network of 2026-12-01
  was trained with that input read from another size), else it is
  one thread's: the dispatcher's rule that a small batch never starts the pool holds, and the
  tuner computes the input by the same rule.
- *The prices stayed* until 2026-12-01: `BatchEq` priced each way (`batch_way_ns`) for
  `batch_forms_ns` (rect's block length) and for the tuner's live line, the equations' picks.
  Both went that day ("Rect's block length", below): the live line is the live network's.
- *Its own section*, `batch_pick` (version 1, after `batch`), with the one knob `net` (51-32-4 as
  built, 21-32-4 since the pruning, the section's `derive` 2).
  Not in `batch`: a new knob there bumps `batch`'s version, which drops the preset's `[batch]`
  (the M1's 52 prices and floors of 2026-11-20), and a thorough `batch` tune heats this fanless
  machine (`tuning_implementation.md`, "What is left", 16). A network's tune is the network's
  alone; `tune batch_pick` times under `batch`'s values.
- *The default weights* (`src/tuning/batch_pick_net.in`) were **the equations' copy** until the
  thorough collection (since 2026-12-01 its copy, below): `cargo tune
  batch --net --teach` trains the council on the equations' prices for every candidate in range,
  on the pool and on one thread, with nothing timed. On the held-out quarter (3,480 rows) the copy
  picks as the equations do on 92.7% and loses 0.51% of their price (worst 36%, 0.67% of the
  total). So a build behaves as the dispatcher did until a tune's network replaces it.
- *The tuner* (`sections/batch_net.rs`, a `council::Stack`): the batch section's form sets but
  the one product (`batch::case`: its family 0-10, the family's windows, and its six callers'
  batches as they hand them: both merges, ln's chain pair, the AGM's first step, a round of rect's
  powers, a theta group), 8,000 points over longest inputs of 64 to 32,768 limbs (2,000 more for
  the unseen), kept where the dispatcher has a choice: one component, past the floors, with a
  transform that can run (6,963 at the preset's floors). The level's range is 8,192, 16,384 or
  32,768 limbs. Each way is forced (term by term; the FFT or NTT batch alone; products apart
  through `fft_batch_apart_mul_at`, a fourth engine of the section's probes) and the dispatcher
  beside them. `cargo tune batch --net [--analyze] [--timings FILE] | --collect FILE` (and
  `--teach` until the equations went).
- *The tests*: the forced networks of `test_batch.rs` (`forced_net`, set by `knobs(free)`) keep
  every test of what each way runs; `test_batch_facts_are_the_pick` holds the facts' network
  pick to the dispatcher's. (The tests of the prices, `eq_way`, went with the equations.)

**A functional run** (2026-11-30, `batch --net --level quick` on battery after the test suites: the
reference up to 145% over its first, 124 s of waiting, the fit probes' passes 4.7% rms apart; it
says the loop works and decides nothing). 6,963 candidates, 5,361 in the quick range; stopped at
round 12 on the 2% stop, 3,570 shapes in 83 s of timing (so a thorough collection is likely tens
of minutes, not hours); accepted at quick, the copy 0.52% on the unseen. Two things to look for
in the thorough run, read with `batch.py` on its rows:

- **The equations are good here**, unlike the series': 0.39% held out and 0.44% unseen. The
  networks on each encoding read 0.34 to 0.84%: no better yet. Whether a network beats them at
  all is the thorough run's question.
- **A form set never seen is the network's weakness.** With a caller's form set held out whole,
  the equations lose 0.03 to 1.7% on it and a network 0.4 to 18%: the summary groups alone
  generalise best (0.5 to 7%), the per-input and per-term slots worst (up to 18%, the merges), as
  if they learn which set a batch is. The tuner's unseen shapes are drawn from the same sets, so
  its verdict does not see this. `batch_mul_dyn` is public and takes any forms: whether a
  network may pick for forms no tune has timed, and whether the slots stay, is the user's word
  (with the pruning).

**The thorough collection and analysis (2026-12-01): ACCEPTED, and two questions for the user.**
`scripts/net_batch.sh batch collect` on mains with nothing else running (checked): 8,703 shapes in
1,126 s of timing, 6 s of waiting, the reference never over its first, 732 timed again and 80
left over 10% apart after 3; **the fit probes' passes 2.1% rms apart**. Then `analyze` (948 s,
835 of them the inputs' councils) and `batch.py` on its rows.

- *The loop timed every candidate* (round 15, 6,963 shapes in 830 s): at round 14 the council
  still split on 0.9% of the untimed, over the 0.5% stop, and the cap was not reached. The
  candidate set, not the stop, ended it: more points drawn would let the stop decide.
- *Verdict: ACCEPTED*, the copy 0.45% on the unseen and 0.34% of their time.
- *Against the equations.* Unseen (2,560 rows): the equations 0.22% mean, 0.28% of the time; the
  vote 0.38%, 0.26%; the copy 0.45%, 0.34%. Held out (3,480 rows, half chosen where a council
  split): the equations 0.34%, **1.46%** of the time (worst 144%); the copy 0.39%, 0.33%. By
  mean the equations are as good or better; by time they lose where the network does not.
- *Where the equations lose*: 14 picks of 16,486 over 30% off, all on one thread at 18,000 to
  31,000 limbs, all dense sums (four squares, a^2 + ab + b^2, six products in two outputs): the
  shared transform (the NTT batch past the FFT's reach) at 12 to 25 ms where term by term or
  products apart take 5 to 10 ms. Those sets lose 6.4% (four squares) and 8.5% (six in two) of
  their time under the equations, every other set under 1.9%. The NTT batch's one-thread price
  is short there; rect's pricing reads the same equation.
- *The inputs* (vote, unseen / held out): full councils 0.35 to 0.39% / 0.32 to 0.36%. No worse
  alone: counts (0.38 / 0.30), the largest shift (0.36 / 0.30), each term (0.33 / 0.30). All
  three out together 0.43 / 0.43%: past the full councils, so the confirmation fails. Each input
  0.40 / 0.33% (past by 0.01 on the unseen). Clearly needed: the pool (1.79%), the shared
  transform (0.66%), then size, window and apart (0.40 to 0.42%). Inputs that never varied: the
  shared flag (it can always run), the sixth to eighth terms' slots.
- *Encodings* (`batch.py`, two seeds, held out / unseen): the summary groups alone (A, 21
  inputs) 0.34% / 0.39%; with each input 0.36 / 0.41%; with each term 0.35 / 0.39%; all 51
  0.37 / 0.41%; with the form set 0.34 / 0.43%. The slots add nothing in range.
- *A form set never seen* (a caller's held out whole): the equations lose 0.00 to 1.01% on it;
  the summary-only network 0.23 to 8.7% (the Hyper merge worst); all 51 inputs 0.8 to 19%; with
  each input up to 45%. A network picks well only for forms it has been timed on, and the
  slots make that worse.

The user's word, before `final`, asked with these numbers: the pruning, answered **"Summary only
(Recommended)"** (each input's and each term's lengths gone, 51 inputs to 21, past the rule on the
generalisation evidence); and what a network does for forms no tune has timed, answered **"Accept
as is"** (the library's own callers are all in the training; other forms take the risk; offered
beside widening the training with random form sets, and keeping the equations).

**The pruned network** (`batch --net --timings` on the same collection, nothing timed): accepted,
the copy 0.40% on the unseen and 0.32% of their time (51 inputs: 0.45%, 0.34%); held out (another
1,740 shapes, as the loop chose differently) the copy 0.37% and 0.26% of the time, the equations
0.46% and 2.30% (worst 148%); on the pool the copy 0.25%, 0.12% and the equations 0.20%, 0.12%;
on one thread 0.49%, 0.33% against 0.72%, 3.35%. Peel: past 16,384 limbs a council that timed
nothing there loses 3.86%, this one 0.20%. It is the default (`src/tuning/batch_pick_net.in`).

**The final tune and the A/B (2026-12-01): ACCEPTED, and neutral end to end.** `scripts/net_batch.sh
batch final` on mains after the suites and five idle minutes: `tune batch_pick` at thorough into
`target/tuning/batch_final.toml` (the preset not written; 308 s of waiting, the reference up to
43% over its first, the fit probes' passes 1.9% rms apart), then `tuning_bias` of this tree under
it against `74a5884` (the equations picking) at its own preset.

- *The tune*: every candidate timed again; ACCEPTED, the copy 0.38% on the unseen and 0.32% of
  their time (the equations 0.22%, 0.28%); held out the copy 0.34%, 0.41% of the time, the
  equations 0.40%, 1.35% (worst 126%, on one thread). Peel: past 16,384 limbs a council that
  timed nothing there 8.42%, this one 0.43%.
- *The A/B* (after / before; 0 hash mismatches in 158 items): the batch's items on the pool
  **1.003** over 42, on one thread **1.002**; the series' 0.999; exp, ln, theta and the AGM
  1.003. The static items, which the network never touches, read up to 0.6% off: this A/B's
  floor. Past it: slower, `batch_mul_dyn merge of four 6000` on the pool **1.057**, `ln_dyn` at
  1040 limbs **1.077** and at 500 **1.044**, `theta_dyn<5> 300` 1.018, `apart 300` 1.018 (pool)
  and 1.026 (one thread), and 0.3 to 1.3% on batches of 60 to 1,000 limbs on one thread;
  faster, `pair 2500` on one thread **0.917**.
- *Causes found*: the merge of four at 6,000 limbs on the pool is the network's pick, products
  apart where the equations take the shared transform; their prices for the two are 2.5% apart
  (a near tie) and the shared transform is 5.7% faster. The pair at 2,500 limbs is the same pick
  on the pool by both; on one thread the equations' one-thread prices are the ones found short
  above. `ln_dyn` at 500 and 1,040 limbs: not found; ln's own batch items (chain pair, AGM step,
  theta group at 160 to 6,000 limbs) are not slower, so it is in what ln hands the batch at those
  sizes.
- *What would fix them* (proposed, not built): the loop timed every candidate before its stop
  could decide, so the candidates are too few where it matters: more points drawn (twice the
  8,000), and the merges' and ln's batches at 500 to 8,000 limbs on the pool among them; then a
  collection again. And a trace of the batches `ln_dyn` hands over at 500 and 1,040 limbs, each
  picked by both.

The network is in every build now (the schema's default; the preset has no `[batch_pick]`).
Asked whether it stays, the equations come back, or the fixes come first, the user chose **"Fix,
then re-A/B (Recommended)"**.

**The fix (2026-12-01).** A trace of what `ln_dyn` hands the dispatcher (a test build under
`batch_final.toml`'s network, every priced component printed with both picks): of 151 priced
batches at 500 and 1,040 limbs, the network and the equations differ on 21. Most are **ln's chain
pair with a short multiplier**: `pair_shr_dyn` multiplies a chunk of 1 to 140 limbs, doubling,
by two operands of 500 to 1,000, each output a window above the multiplier's limbs. There the
network took the shared transform (71 us by the equations' prices) where term by term costs
12.5 us. The tuner's chain pair (`CHAIN_PAIR`) always makes the multiplier the longest input,
so no candidate had that shape: the risk of forms no tune has timed, inside a caller's own set.
The rest are ln's series merges of three terms, within a few percent. So:

- A candidate set for it, `CHAIN_SHORT` (`sections/batch.rs`, 17): the multiplier a 128th to a
  half of the longer operand, the other operand 9/10 of it, windows above the multiplier's limbs.
  The network's candidates only; the section's fits keep their sets (they never took this shape
  either: worth a look at `batch`'s next tune).
- Twice the points drawn (16,000 and 4,000 unseen): 13,878 candidates in the thorough range.
- Then `final` again: the tune and the A/B against `74a5884`.

**The re-A/B (2026-12-01).** The tune: the loop now ended on its cap (1,200 s, the council still
splitting on 0.9%), 10,153 shapes timed, 542 s of waiting (the reference up to 49% over its
first: a long tune heats this machine), the fit probes' passes 1.8% rms apart; ACCEPTED, the copy
0.43% on the unseen and 0.43% of their time (the equations 0.24%, 0.26%); held out the copy
0.46%, 0.43%, the equations 0.31%, 1.06% (worst 131%, one thread). Its network is now the default
(`src/tuning/batch_pick_net.in`). The A/B (0 hash mismatches in 158 items): the batch's items
**1.008** on the pool and **1.003** on one thread, the series' **0.999**, exp, ln, theta and the
AGM **1.001**.

- *Fixed*: `ln_dyn` at 1,040 limbs 1.077 to **0.985**, at 500 1.044 to **1.004**;
  `theta_dyn<5> 300` 1.018 to 1.002.
- *Kept*: `pair 2500` on one thread 0.916.
- *Left*: `merge of four 6000` on the pool 1.050, and new, `batch window complex 150 top [150,
  150]` 1.090 on the pool and 1.093 on one thread; small batches of 160 limbs 1 to 2% slower.
  Both are the network's pick in a near tie of the equations' prices: the complex window's term
  by term 10% under its shared transform, which the network takes; the merge of four's shared
  transform and products apart within 1 to 2.5% of each other from 4,000 to 8,000 limbs, the
  network on the other side at 6,000 and the equations at 8,000. A learned boundary's own error,
  inside the training's range.

So the batch's network matches its equations end to end and does not beat them: they lose
0.24% on unseen shapes against its 0.43%, and their one weakness is one equation (the NTT
batch's one-thread price past 18,000 limbs). Asked whether it stays, the equations come back, or
another round first, the user chose **"Keep the network (Recommended)"**: at parity, in every
build, right where the equations misprice, and the way to retiring `BatchEq`'s 52 constants and
their tune once rect's block length has a decision of its own. The two near-tie losses are known
issues (`CLAUDE.md`). No preset section: the schema's default is this tune's network, which a
`[batch_pick]` would only repeat. The A/B's worktree is removed. **The batch is done.**

**Owed, in order** (`scripts/net_batch.sh batch STEP`, on mains with nothing else running; 1 to
3 done 2026-12-01):

1. ~~`collect`, then `analyze`~~: done 2026-12-01, above (19 minutes of timing).
2. ~~The pruning decision, then the default weights from the same file~~: done, above.
3. ~~`final`~~: done, above, twice: the second after the fix, at parity end to end. The network
   stays (the user's word); no preset section, as the default is the tune's.

## The user's word of 2026-12-01

Shown every item waiting on them, the user answered each:

- **Rules 1 to 4 for networks**: taken as proposed, above, into `CLAUDE.md`.
- **The stop**: 3%, 2% and 1% ("Move too 3/2/1"), in `council::stop`. The networks already
  tuned stay: the stop sets how long a tune times, not what a network is.
- **The branch**: "We can merge in master now. We were doing this on a branch to test the
  feasablity of using NN. We have proved they are feasable so we can continue the further
  integration of NN into the code on master." `nn_tuner` is merged into `master`, the NTT
  crate's move resolved against it.
- **The next stack: division**, on `master` ("Let's merge into master, and then integrate NN
  into division"). Multiplication last, as its prices are read by the others.
- **exp and ln**: no retune of their sections on the series' network; they get networks of their
  own "once we have all the other algorithms integrated with the NN method". Their build
  warnings stay until then.
- **The NTT batch's one-thread price** (2.3 to 2.5 times high past 18,000 limbs): the batch's
  pick no longer reads it (the network's), only rect's block length (`batch_forms_ns`) and the
  tuner's baseline do, and a new NTT system is coming: "kinda a non issue right now". Left.
- **ln's short chain in the batch's fits**: as recommended, `CHAIN_SHORT` is one of
  `batch::CALLERS` and of the sparse floor's sets, so the section's fits and sweeps take it from
  its next tune (the network's candidates are drawn as before, in the same order).
- **x86**: after the system is done on aarch64.
- **Past a network's trained range** (frames past 4,096 limbs for the series, inputs past
  32,768 for the batch): accepted for now, probably widened later; **unresolved**.
- **Rect's block length**: undecided. The user asked whether a network could pick it, or for
  other proposals (below).

**Rect's block length, proposed (for the user's word).** Today it is the fastest predicted of
three candidates (`Shape::rect_len`: the a/m + b·m balance, 1, and the length whose power fills
the accumulator), priced by rect's equation, which reads four of Horner's prices and the batch's
(`batch_forms_ns`); the best length timed is 8% faster on average. Whatever replaces it retires
`SeriesEq` and `batch_forms_ns`, and with them every reason `BatchEq` is fitted but the batch
tuner's baseline column.

1. **A network of its own, read only where the series' pick is rect** (my recommendation). Its
   ways are rungs of a ladder that needs no price: block lengths a factor of about √2 apart
   (1, 2, 3, 4, 6, 8, 11, 16, ...), each allowed up to the lesser of the term count and the
   length whose power fills the accumulator. Rect's time near its best length is flat (a/m +
   b·m), so a rung √2 off costs about 1.5% at worst. Inputs: the series' own (`Shape::inputs`)
   and the thread count; each shape timed at every allowed rung; accepted as rule 3 for networks
   says. The series' network and its preset are untouched. It needs two things decided: the
   council's three ways (`council::K`) become a stack's own count, and the stop counts a split
   only where the members' picks differ by more than a tie band, or neighbouring rungs, which
   are near ties by nature, keep it from ever deciding.
2. **The length folded into the series' network**: rect at each rung a way of its own beside
   Horner and binary splitting. One decision and one evaluation a call, and the acceptance
   measures the algorithm and its length together; but the series is retuned and its preset
   rewritten, every shape is timed at every rung, and the same two changes are needed.
3. **A regression network** for the length (its log), trained on the minimum of each shape's
   timed curve. One output, no ladder; but the council, its stop and the acceptance are all built
   on picks, so each would need a counterpart for a length.
4. **A swept scale** (m = k·√(terms), k one knob a rule-1 sweep sets). Cheapest; one number
   cannot follow the frame, the coefficients' and x's bits and the pool at once, which is where
   the 8% is.

**Tested (2026-12-01)**: the first option's classifier, at several widths, against the
equations, the swept scale and the ladder's own floor: "Rect's block length: the test", below.
**Built** the same day on the user's word: "Rect's block length", below.

## Division (2026-12-01): built; timed 2026-12-02, ACCEPTED

The user: "Let's go ahead and integrate NN into the divsion stack". Shown the plan (below, as
built), with six points for their word, they answered "ok go ahead and execute": each point as
recommended, the three phases built in turn and the timing left for their go. On branch `nn_div`
off `master` `c147896`, in the `nn_tuner_branch` worktree.

**What a network replaces.** `div_dyn`, `div_rem_dyn`, `hi_div_dyn` and the carry entries (the
square root's) compared Knuth's, BZ's and NR's fitted equations past their tables
(`dyn_div_alg_at`). Past the tables they now read `div_pick.net` (`dyn_div_pick_at`). Three
ways, so the council takes division as it is. One network for both entries, the remainder an
input; the two tables stay (rule 2 for networks), their last cell now handing on to the network.

**Decided (as recommended, the user's go).**

- *The range by level*, on the larger of the quotient and the divisor: 4,096, 8,192 and 16,384
  limbs (q and d each from 2). The equations' fits stopped at 4,096 at every level; a series'
  finalize and the root's divisions at exp's and ln's 16,384-limb precisions go past it. A Knuth
  division at 16,384² is about 0.1 s; timed once and charged that run where it is past
  `HOPELESS` times the fastest, as every stack's hopeless ways are.
- *No thread count*: a division's products are the FFT's to 131,066 output limbs (divisions to
  about 65,000 limbs) and nothing under them reads the pool, so the input would be 0 throughout
  the training and untrained past it. `Stack::THREADS` is an `Option` now (the series' and the
  batch's are `Some`); a stack without one is timed and trained on the pool alone, one row a
  shape (`council::modes`).
- *BZ's top block keeps its equations*: a choice inside the algorithm, like rect's block length.
  Knuth's and BZ's fits stay, on every shape, as the top block reads them wherever BZ runs.
- *NR's equations are purged* (rule 6): 12 knobs (`div.nr_ns_*`, `div.nr_rem_ns_*`),
  `DivEq::nr_parts`, `nr_ns`, `nr_base_ns`, `bz_plan`, `dyn_div_best`, `dyn_div_alg_at`, the
  section's second fit after its tables (`tune_late`, `Rows`, `read_for`) and NR's forced
  timings in its fits (`cargo tune division` still times NR, for its report). The series had
  stopped pricing its finalize by `dyn_div_best` when it went on its network: the import was
  dead. `div` is version 10; the preset's `[div]` was moved to 10 by hand with its 12 NR lines
  removed (its other values kept, as `[bin_split]`'s were on 2026-11-30), and the six sections
  that record `div`'s hash (`sqrt`, `agm`, `exp`, `ln`, `bin_split`, `series`) had it moved from
  `3bf30250dfa04fdd` to `be74c94d2f005ff6`: the values they were tuned on are unchanged but for
  the knobs that went.

**The inputs** (`DIV_NET_INPUTS`, 12 in six groups; large on purpose, pruned after the thorough
analysis on the user's word): size (q, d, the numerator, as `plog2`), ratio (log q − log d), the
remainder, BZ's shape (whole 2/1 blocks as `plog2(b + 1)`, the top block's share of d, the levels
from d to the leaf), NR's shape (its reciprocal's precision h + 2 against `mul.fft_mid` and
`mul.dyn_partial_mul`, where its middle and high products leave schoolbook), and where q and d
sit in their octaves. The exploration's three inputs (q, d, the remainder) picked to 0.13%; the
octave did nothing there, kept here to be judged by `--analyze`.

**The tuner** (`tuner/sections/div_net.rs`, section `div_pick` after `div`; `cargo tune division
--net [--analyze] [--timings FILE] | --collect FILE`; `scripts/net_batch.sh div collect |
analyze | final`).

- *Candidates*: 6,000 points of the R2 sequence over [2, 16,384]² (2,000 from `UNSEEN` for the
  unseen, less any shape the candidates hold: a name is a shape's timings in a collection),
  every other one with the remainder, kept where the dispatch has a choice: 5,389 within the
  thorough range.
- *Timing*: each way the prepared driver forced (the dispatch in none of them), Knuth's order of
  allocation kept (`numerator`, `placed_divisor`); a remainder's numerator copy timed beside them
  as the run's `entry` and taken off each way (`own`). `live` is the live dispatch's pick
  (`dyn_div_live`).
- *The reference* is the batch section's product. A Knuth division at 256² was tried first and
  read 154% over its first in a quick tune: a reference's probe is built anew each reading, and
  Knuth's time follows where its buffers fall (up to 2.45×, `div.md`), so it measured the
  allocation, not the machine. With the product: 0.0%.

**The default** (`src/tuning/div_pick_net.in`) is the equations' copy, trained to their prices
with nothing timed (`--teach`, thorough, before the purge took NR's price and `--teach` with
it): on the 1,347 held-out candidates it picks as the equations do on 97.6% and loses 0.09% of
their price (worst 20%, 0.23% of the total); 9 s. The preset had no `[div_pick]` until the thorough tune's (2026-12-02).

**Functional checks** (quick level, a machine in light use: not tunes, nothing written):

- *The loop*: 1,171 shapes timed in 8 s, the council splitting on under 3% after seven rounds;
  the copy 0.14% on the 160 unseen and 0.28% of their time, the equations' picks 0.25% (in the
  run before, with the Knuth reference, 0.16% against 0.25%; the peel: a council that timed
  nothing past 2,048 limbs loses 0.51% there, this one 0.06%). Where the council still splits:
  10 to 18% of the candidates past 128 limbs at quick, none under 32.
- *`tune div div_pick`* (to a scratch file, `--no-gate`): the fits as before (Knuth 2.2% held
  out, BZ 2.3%), and **the tables grow under the network**: `div.dyn_small` to divisors of 558
  limbs (93 change points) and `div.dyn_rem_small` to 664 (75), against 38 and 108 under the
  equations. The equations' decision cost next to nothing where only a cheap test ran (a
  quotient under NR's 8 limbs, BZ's leaves alone settling a short top); the network's costs the
  same at every shape, so more short calls go to the table, as rule 2 says. The dispatch check
  after it: `div_dyn` past 5% at 12 indices (q 8 and 9 over divisors of 200 and 400, NR's fast
  short quotients; 9.5% at worst), `div_rem_dyn` within at all. Pruning inputs would cheapen the
  decision.
- *`cargo tune division`*: on its held-out shapes the network's picks lose 0.11% (`div_dyn`) and
  0.13% (`div_rem_dyn`), worst 4.1% and 4.9%; BZ's top block by its equations 0.00%, by the
  static rule 2.69%.

**The thorough runs (2026-12-02, 00:00 to 01:40)**, unattended after rect's collection and
analysis (`scripts/net_batch.sh div collect`, `analyze`, `final`), on mains with nothing else
running (checked before each step). The machine read steady by the reference (0.0% over its
first, 2 to 5 s of waiting), but division's timings are noisier than the series': the fit
probes' passes differ 4.3% rms in the collection, 2.7 to 3.9% in `final` (the series' 0.7%), and
73 of the 204 timings taken again for passes over 10% apart stayed so after three (the
buffers' placement, `div.md`).

- *Collect*: 7,171 shapes (5,389 candidates and 1,782 unseen) in 367 s of timing.
- *Analyze* (the collection replayed): stopped on the 0.5% split at round 10, 2,285 shapes
  timed. **The copy 0.12% on the 1,280 unseen rows, 0.17% of their time** (the noise alone
  0.06%); the default (the equations' copy) 0.14% and 0.16%; held out 0.35% (0.54%) against
  0.40% (0.50%). ACCEPTED. The inputs: without the remainder flag 190% (it says which entry),
  every other group no worse alone (size, ratio, BZ's shape, the octaves: within the seeds'
  spread of 0.11 to 0.12%), and those four left out together 154%. No single input stands
  out as dead weight; nothing was pruned (the user's word).
- *Final*: `div`'s tables against the network's decision first: `div.dyn_small` 91 change
  points to divisors of 558 limbs, `div.dyn_rem_small` 81 to 664 (the quick check's extents),
  its check 0.9963 over 182 workloads. Then `div_pick`, stopped on the 0.5% split at round 10:
  **the copy 0.21% on the unseen and 0.15% of their time**, the default 0.26% and 0.16%; held
  out 0.27% (0.50%) against 0.46% (0.38%); worst 80% on both, a shape the default misses too.
  ACCEPTED. Peel: past 8,192 limbs a council that timed nothing there loses 1.57%, this one
  0.34%. The dispatch check after it: `div_dyn` past 5% at 12 indices (q 8 and 9 over divisors
  of 400 to 1,000, 9.4%), `div_rem_dyn` within at every one: the table hands on rows the
  check reads past 5%, as in the quick run.
- *The A/B* (`tuning_bias`, this tree under `div_final.toml` against `c147896` at its preset;
  every output hash the same):

| Items | after / before |
|---|---|
| `div` on the pool (22) | **0.9916**: `div_rem_dyn` 200/100 0.958, the rest 0.98 to 1.00 |
| `div` on one thread (22) | **0.9955**: `div_rem_dyn` 200/100 0.958; `div_dyn` 120/60 1.009 [1.007, 1.010] |
| `sqrt` (42) | 1.0009 |
| `series` (26) | 0.9657 (rect's network in B: its default, under the preset's series) |
| `trans` (48) | 0.9969 |

Parity for division, as expected (the equations lost 0.07% and 0.30% under the 2026-11-11
preset): the gain is NR's equation and its 12 knobs gone, one way of dispatching, and nothing
to refit when NR's internals change. The series' items move because B holds rect's network
(`c147896` is before it): the A/B of rect's `final` is the one for them.

**In the preset** (the user, 2026-12-02: "set those as the preset, but don't retune all of the
other neural network tunings. That's okay. We'll save that all for the end"): `[div]`'s two
tables and `[div_pick]`, every input kept. `[sqrt]`, `[agm]`, `[bin_split]` and `[series]` warn
that they were tuned on the division before, as `[exp]` and `[ln]` do: retuned at the end.

## Rect's block length: the test (2026-12-01)

The user, before the commit of division's build: "one other thing to add before the commit on
this is test out using an NN for the block length in rect. The standard classifier at different
sizes." Read as the proposal's first option put to a test: the standard classifier (one hidden
layer of ReLU units, the greatest logit among the ways a shape allows) with a way for each rung
of a ladder of block lengths, at several hidden widths. Nothing in the library changed then:
rect's length was still `Shape::rect_len`'s. (Built the same day: "Rect's block length", below.)

**What was timed** (`cargo tune series --rect-lengths FILE`, the test's collector, at `316339c`;
`rect --net --collect` replaced it).
The ladder is round(√2^i), 1 to 1,024 (20 rungs). A range of t terms allows the rungs under t
and the first at or past it, which runs at t: every term in one block, which needs no block
product (the equations take m = t on 14.5% of the shapes, and a ladder that skipped it lost up
to 27% on short ranges in the first trial). The shapes are every one of the series' family
(`series_net`'s candidates) that rect can sum in the thorough range, frames to 4,096 limbs and
a probe's work to 2^21: 4,827 of the training stretch and 814 unseen (`design::UNSEEN`'s), the
series' network picking rect on 62%. At each, rect forced (`SeriesNode::rect` at an explicit m)
at the rung nearest the equations' length, then down and up the ladder until two rungs in a row
read past 1.3 times the fastest (`once`), then `time_fit`'s two passes on the rungs within 1.3
and on the equations' own length: 9.2 rungs a shape on average, a pass's noise 0.9% at the
fastest. Once on the pool (8 threads, 830 s) and once on one thread (839 s), on mains with
nothing else running. The files are `scripts/nn_tuner/data/rect_pool.tsv` and `rect_one.tsv`.

**How it was judged** (`scripts/nn_tuner/rect.py`). A network trains on the first pass (soft
labels, τ = 0.05, as the tuner's) of three quarters of the training stretch, both modes together
with the thread count an input (the series' 26, `Shape::inputs`), and is charged at the second
pass on the unseen and on the quarter held out. A pick's loss is over the fastest of everything
timed at the shape, the equations' length among them, so the ladder's own coarseness counts
against the networks. Five seeds a width.

| Unseen: mean / by time | the pool | one thread |
|---|---|---|
| The fastest rung by the first pass (the noise and the ladder) | 0.56% / 0.61% | 0.46% / 0.52% |
| The same on a ladder of powers of two | 3.09 / 2.52 | 3.06 / 2.51 |
| **The equations' length (today)** | **5.83 / 7.15** | **5.56 / 5.43** |
| The equations' length to the nearest rung | 6.19 / 7.35 | 6.07 / 5.66 |
| A swept scale, the rung nearest k·√terms (k = 0.78, the best on the training rows) | 8.69 / 7.65 | 8.47 / 5.63 |
| A linear classifier | 4.69 / 2.31 | 4.86 / 2.34 |
| 8 hidden | 2.31 / 1.94 | 2.19 / 1.38 |
| 16 hidden | 1.94 / 1.35 | 1.81 / 1.23 |
| **32 hidden (the standard)** | **1.71 / 1.28** | **1.58 / 1.17** |
| 64 hidden | 1.54 / 1.13 | 1.44 / 1.05 |
| 32-32 | 1.64 / 1.03 | 1.50 / 1.05 |

The seeds' spread is 0.02 to 0.2 points; under 1% of the networks' picks fell on a rung past a
walk's end (charged there at the last rung read, a lower bound).

- **The standard network loses under a third of what the equations do**: 1.6 to 1.7% against
  5.6 to 5.8% on the unseen (by time 1.2 to 1.3% against 5.4 to 7.2%); where the series picks
  rect, 1.7 to 1.8% against 4.5 to 4.8%; and the quarter held out reads the same. On every frame
  band, the unseen and held out together: frames to 64 limbs 1.1% against 3.5% (by time 0.8
  against 8.2), 64 to 256 1.3 against 7.6 (0.8 against 12.2), 256 to 1,024 1.9 against 6.9 (0.9
  against 8.0), past 1,024 2.5 against 5.2 (1.4 against 4.4).
- **Width.** Past 16 units it hardly matters: 64 and 32-32 gain 0.1 to 0.3 points over 32; 8
  loses 0.6 more, and a linear classifier 3. The standard's 32 is enough.
- **It misses rule 3's line** (1% as a mean and by time) at about 1.6% and 1.2%, and more timed
  shapes won't close it. Against the shapes trained on (both modes, three seeds): 500 lose 4.2%
  (2.9% by time), 1,000 2.9 (1.8), 2,000 2.0 (1.3), 4,000 1.7 (1.1), 7,241 1.6 (1.2). The floor is
  0.5. What is left is the curve's fine structure, which a classifier of the shape alone can't
  see by rung: lengths that fit the powers' rounds of four on the batch, or a block count, where
  one rung reads 1.94 times the fastest and the next 1.00 (`hyper geo40 w103`, 2,243 terms).
- **The ladder.** √2 apart is needed: powers of two lose 3.1% at their best. The one-block rung
  is the fastest on 5.7% of the shapes. No shape's fastest was past 362, so 17 rungs would do.
- **The thread count.** The pool and one thread have the same fastest rung on 80% of the shapes
  (95% within a rung). One mode's fastest run in the other loses about 0.5% to 1,024-limb frames
  and 1.2 to 1.5% past them (2.1 to 2.6% by time): an input, as the series' network has.
- **The decision is cheaper.** The equations' length (`rect_len`, which the probe timed with one
  pricing more: an upper bound) costs a median 0.9 µs and up to 19 µs: where the series picks
  rect, a median 1.9% of rect's call, 20% on frames to 16 limbs, and past 5% on 29% of rect's
  calls (the small table's rect cells read it too). A network of 20 outputs is about 55 ns (the
  series' 26-input network and 32 × 17 more multiply-adds, estimated, not timed).

**What building it would take** (the user's word; given, and built: "Rect's block length",
below). The proposal's option 1 as tested: a
network of its own (its own section, the thread count an input), read wherever rect runs,
the table's rect cells included; the council's three ways (`council::K`) made a stack's own
count; the stop's splits counted past a tie band, or neighbouring rungs, near ties by nature,
keep it from ever stopping. Then `SeriesEq`, `batch_forms_ns` and every reason `BatchEq` is
fitted but the batch tuner's baseline column go. As tested it is 4 points better than the
equations and 0.6 and 0.2 points past rule 3's line, so it needs either the user's word to
accept it short of the line or a richer design: a score for each pair of shape and rung, the
rung's own numbers (m, its block count, its last block's length, m against the length whose
power fills the accumulator) as inputs beside the shape's. That is not the standard classifier,
and it was not tried.

## Rect's block length (2026-12-01): built on its network; timed 2026-12-02, REJECTED and kept

The user, shown the test: "I think the performance of the block length NN is ok. Use the
standard 32 single hidden layer, and integrate it with the other NN tuner by allowing larger
output classifications then 3 as you said. More will be needed anyway later." The proposal's
option 1, as tested, accepted short of rule 3's line on the user's word.

**The council takes a stack's own number of ways.** `Stack::WAYS` is a slice; a candidate's
`can`, a run's times and a collection's lines go by its length (a run is its live pick, its
entry, then each way's ns, its first pass and its second: 2 + 3k fields, the lines of before
for three). Checked by replaying the series' clean thorough collection through the tuner
before (`316339c`) and after, at quick: the report the same line for line but for seconds.

**Neighbours are one pick to the stop** (`Stack::NEAR`). A council splits on a shape where its
members' picks lie further apart than `NEAR` ways (`net::split_by`), and the next batch's least
margins are the vote's between its likeliest way and the likeliest past `NEAR` of it. 0 for
the three-way stacks (as before), 1 for rect: neighbouring rungs are near ties by nature, and
counted they keep a council splitting on most shapes.

**The network** (`rect_len.net`, section `rect_len`: version 1, derive 1, upstream `base`,
`mul`, `batch`; like the other networks upstream of no section). 26-32-20: the series' inputs
(`Shape::inputs`, the thread count among them) and a logit a rung of `utils::series::RECT_LADDER`,
round(√2^i) for i from 0 to 20 (1, 2, 3, 4, 6, 8, 11, ..., 1,024; √2 rounds to 1 again, so 20
rungs). A range of t terms allows the rungs under t and the first at or past t, which runs at
t, one block (`rect_rungs`, `rect_rung_len`); past 1,024 terms the top rung is 1,024. The
length is the rung of the greatest logit among those allowed (`Shape::rect_len_at`,
`rect_rung_at`), so any finite weights are valid. It is read wherever a dynamic rect runs
without a length given: the series' network's pick (`decide_at` takes both networks and works
the inputs out once), the small table's rect cells, `SeriesNode::rect` with none. Static rect
keeps `rect_best`.

**The stack** (`tuner/sections/rect_len.rs`, `RectStack`): the series' network's candidates
that rect can sum, under the same names. A shape is timed at the rungs near its best: each once
from the live network's rung down, then up, until two in a row read past 1.3 times the fastest
(`BAND`), then `time_fit`'s two passes on those within it. A rung the walk did not reach is
charged the last it read that way, a lower bound (past a walk's end the time rises). From
128-limb frames a shape is timed on one thread too. `cargo tune rect --net [--analyze]
[--timings FILE] | --collect FILE`, `cargo tune tune rect_len`, `scripts/net_batch.sh rect
collect | analyze | final` (`final` A/Bs against `316339c` on the series' items and their
callers).

**The default is a replay of the test's timings**: nothing was timed for it. `rect.py council`
writes the test's two files as a collection of this stack (a run's live pick the equations'
length to the nearest rung; a shape under 128 limbs given the pool's run for one thread too, as
a collection takes it), and `cargo tune rect --net --timings FILE --level thorough` trained on
it. The timings are the M1's of 2026-12-01 (8 threads, mains, nothing else running), walked
from the equations' rung where a collection walks from the network's: the same rungs near the
best.

| Rows | the copy: mean / by time / worst | the equations' length, to the nearest rung |
|---|---|---|
| Unseen (814 shapes, 1,628 rows) | **1.46% / 0.92% / 104%** | 5.70% / 6.19% / 104% |
| Held out (1,206 shapes, 2,412 rows) | 1.23 / 0.96 / 61 | 5.65 / 7.39 / 77 |
| Held out on the pool / on one thread | 1.28 / 1.18, 1.18 / 0.75 | 5.78 / 8.35, 5.51 / 6.47 |

The noise alone costs a pick 0.20%; a member of the council loses 1.46% on the unseen (the
members differ 0.11%), the vote 1.47%. **Rule 3: REJECTED** (1.46% on the mean; by time it is
under the line), kept on the user's word. Every candidate in range was timed by round 14, the
timings' seconds (1,127 s) under the cap: the council still split on 2.8 to 3.0% of the untimed
at rounds 12 and 13, with neighbouring rungs not counted. Peel: on the held-out rows past 2,048
limbs, a council that timed nothing there loses 3.12%, this one 2.54%. The three kind flags
never vary (rect sums Hyper series alone): their weights are zero. The decision's own cost is
not timed (estimated at about 55 ns; the inputs are the series' network's, worked out once).

**What went with it** (rule 6: nothing reads them once the length is a network's): Horner's and
rect's equations (`SeriesEq`, `Parts`, `SeriesEnv`, `Shape::horner_parts`, `rect_parts`,
`rect_powers_parts`, `rect_cands`, `rect_len`, `SeriesNode::parts`, a dynamic node's `costs`),
their 14 knobs (`series.horner_ns_*`, `horner_pass2`, `rect_ns_*`), the series section's two
fits and `cargo tune series` without `--net` (its report), and `batch_forms_ns` with the
batch's priced pick (`batch_decide`'s `priced`). `series` is version 12: the preset's `[series]`
was moved to 12 by hand, its table, network and static prices kept.

**Then the batch's equations** (the same day; asked whether `BatchEq` should go once the batch
tuner's baseline, `--teach` and its live line, was all that read it, the user: "remove the
equation"). Its 52 constants, the section's fits, the priced helpers and `--teach` went, and
`hi_mul_buf`'s equation (`HiEq`, `mul.hi_*`), which only the two sets of prices read. The
network reads counts, which stay as they were (`BatchKnobs::terms_counts_of`: term by term's
passes and products); the stack's live line is the live network's picks. `batch` is version 10,
its sweeps alone, and `mul` 19; the preset's sections and every recorded `mul:` and `batch:`
hash were moved by hand (`tuning_implementation.md`, "The batch's equations purged").

**The thorough runs (2026-12-01, 23:18, to 2026-12-02, 01:10)**, unattended
(`scripts/net_batch.sh rect collect`, `analyze`, `final`; division's after them), on mains with
nothing else running (checked before each step). Steady: the fit probes' passes differ 0.7 to
0.8% rms, the reference read 0.0% over its first, 4 s of waiting for the machine in each run, and
of 9 timings taken again for passes over 10% apart none stayed so.

- *Collect*: 5,641 shapes (4,827 candidates, every one in range, and 814 unseen) in 1,215 s of
  timing, 22 minutes.
- *Analyze* (the collection replayed): every candidate in range timed by round 14, as in the
  test's replay. The copy 1.98% on the 1,628 unseen rows and 0.96% of their time; the default
  (the test's replay) 2.07% and 0.90%; held out 1.39% (0.86%) against 1.29% (0.72%). One unseen
  shape costs every pick 851%, the default's too: one rung from the best where a rung is a
  large step. **The inputs**: no group and no single input is worth more than the seeds' spread
  (1.90 to 1.98% on the unseen), but five groups left out together cost 2.74%; the kind flags
  are zero already (they never vary). Nothing was pruned (the user's word).
- *Final, rect_len*: every candidate timed by round 14. **The copy 1.57% on the unseen and 0.97%
  of their time** (worst 87%; the noise alone 0.12%), the vote 1.29% and 0.85%, the default
  1.51% and 0.89%; held out 1.64% (0.98%) against the default's 1.51% (0.86%). **REJECTED by
  rule 3 on the mean**, as the default was, and no better than it: on the two runs' unseen rows
  the two networks are within 0.1% of each other either way. The copy loses 1.34% on its own
  training rows (a replay of its picks through `net::pick`'s rule from the timed rows, which
  gives the tune's figures to the hundredth): what keeps it over 1% is what a 32-unit network
  can hold of a 20-way choice, not too few timed shapes.
- *Final, series* (the table and the pick network under the network's lengths, into the same
  file): `series.small` 208 change points over 8 kinds; the pick network stopped on the 0.5%
  split at round 15, 6,971 shapes timed: **the copy 0.48% on the unseen and 0.62% of their
  time**, the preset's network (timed at the equations' lengths) 1.44% and 0.17%; held out
  0.72% (1.01%) against 1.59% (0.87%). ACCEPTED. By time the preset's network still reads lower
  on both sets of rows: its losses fall on short calls. The section's check 0.9982 over 78
  workloads; the reference read up to 3.8% over its first.

**Where rect's loss sits** (the final's copy, mean loss by frame):

| Frame (limbs) | unseen: rows / mean / by time | held out: mean / by time |
|---|---|---|
| 4–8 | 100 / 2.25% / 1.07% | 0.30% / 0.33% |
| 9–32 | 256 / 0.76 / 0.51 | 0.98 / 1.26 |
| 33–128 | 306 / 1.46 / 1.39 | 1.23 / 0.53 |
| 129–512 | 364 / 1.41 / 1.08 | 1.32 / 0.85 |
| 513–2,048 | 390 / 1.46 / 0.61 | 1.75 / 0.62 |
| 2,049–4,096 | 212 / **2.84 / 1.26** | **4.28 / 1.47** |

Spread over every size, heaviest in the top octave (a quarter of the unseen loss on an eighth
of the rows, a third of the held-out). The worst picks are one or two rungs from the best on
short ranges, where a rung is a large step: m3 for m4 at 4 terms (+87%), m6 for m4 at 27 terms
(+83%), m64 for m32 at 1,610 (+68%); the default picks the same rung at each.

**The A/B** (`tuning_bias`, this tree under `rect_final.toml`, rect's network and the series'
tune together, against `316339c` at its preset, the equations' lengths; every output hash the
same):

| Items | after / before |
|---|---|
| `series` on the pool (26) | **0.9550**: 0.80 to 0.91 on 7 items (`fact w120 t600 x7680` 0.804), the slowest `geo8 w64 t256 x64` 1.004 |
| `series` on one thread (26) | **0.9607**: the same items; the slowest `geo8 w1000 t256 x128` 1.006 [1.002, 1.010] |
| `trans` (48, on the pool) | 0.9970; `exp_dyn` 16 **1.019** [1.017, 1.021], `exp_dyn` 4 1.010, the rest within 1% |

Against division's A/B, where B held rect's default network under the preset's series, the
series' retune is worth `geo8 w16 t16 x128` 0.866 against 0.999, `geo56 w64 t64 x256` 0.897
against 0.979 and `geo8 w1000 t400 x4000` 0.973 against 1.027. `exp` and `ln` were tuned on the
series before (their preset sections warn so) and get networks of their own later (the user,
2026-12-01).

**In the preset** (the user, 2026-12-02, with division's): `[rect_len]`, the tune's copy with
its REJECTED note, and `[series]`, the table and network retuned under its lengths; every input
kept. The schema's default `rect_len.net` stays the replay of the test's timings.

## Rerunning it

```bash
cargo build --release --features tune --example tune --example nn_collect
cargo build --release --example nn_infer            # a normal build: the decision as it ships
D=scripts/nn_tuner/data
target/release/examples/nn_collect mul --out $D/mul_p.tsv --n 5000
target/release/examples/nn_collect div --out $D/div_p.tsv --n 6000
target/release/examples/nn_collect mul --cores slow --reps 2 --n 2600 --out $D/mul_e.tsv
# Rosetta: build nn_collect with --target x86_64-apple-darwin, then --reps 2 --n 2600 into mul_r.tsv
for s in 0a 0b 1a 2a 3a 4a; do                      # set k starts at 1000000 (k + 1)
  BIGBITS_SERIES_FROM=$((1000000 * (${s%?} + 1))) BIGBITS_TUNE_VERBOSE=1 \
    target/release/examples/tune series --level thorough > /dev/null 2>&1
  cp target/tuning/series_workloads.tsv $D/series_$s.tsv
done
target/release/examples/nn_infer
# rect_pool.tsv and rect_one.tsv: `series --rect-lengths FILE --level thorough --shapes 100000`
# (and --one-thread), the test's collector, in a worktree at 316339c

cd scripts/nn_tuner && uv sync                      # numpy, scikit-learn, matplotlib
NN_FEATS=out uv run explore.py capacity mul         # also landscape, losses, data, active, floor,
uv run series.py capacity                           #   extrapolate, machines, transfer; series.py
NN_FEATS=out uv run plots.py map mul                #   baseline, data, losses, entry, hybrid, active
uv run rect.py data/rect_pool.tsv data/rect_one.tsv # rect's block length; also `modes`, `curve`,
                                                    #   `council` (the two as rect_len's collection)
```

`NN_FEATS=out` adds the octave input. Collect with nothing else running: the series tuner's
pooled trees use every core, and the Python uses four. **The series sets can no longer be
collected from this tree**: `series_workloads.tsv` held the three forced times and the
equations' pick, and went with binary splitting's equation on 2026-11-23 (the saved sets and
`examples/nn_check.rs` still stand; a tree at `dc08965` collects them).

The build's side: `cargo run --release --features tune --example nn_check` (the trainer against
the Python, on that data) and `cargo tune series --net --level quick` (the series' network).

## Multiplication stack, static `no_std`, and `bz_top_pick` (2026-12-15)

Alongside integrating `bigbits-fft` (`043f171`) and upgraded `bigbits-ntt` (`e9df366`), neural
network dispatch was expanded across every multi-input / thread-dependent multiplication-stack
dispatcher (both dynamic and static `#![no_std]`) and dynamic BZ's top block, completely purging
`MulEq` and `DivEq`:

- **Runtime engine (`utils::net` in `src/utils/mod.rs`)**: unfenced from `#[cfg(feature = "std")]` onto pure
  `core` so static `no_std` builds evaluate identical pick networks, and accelerated `layer` with
  x86-64 SSE2 4-wide SIMD (measuring 2.7% mean decision share for `mul_dyn` past `mul.kara`).
- **Variable hidden width**: `tuner/net.rs` (`Mlp::train_hidden`, `net::council_hidden`,
  `net::copy_hidden`) and `tuner/council.rs` (`Stack::HIDDEN`, defaulting to 32) now train and
  serialize both 32-unit and 24-unit hidden layers cleanly.
- **Eight new/upgraded NN sections** (all registered in `tuner/sections/mod.rs`, covered by
  `check::ITEM_SECTIONS`, exposed via `cargo tune <cmd> --net`, and wired into `scripts/net_batch.sh`):

| Section | Shape `(I, H, O)` | Ways | Scope | CLI command |
|---|---|---|---|---|
| `mul_pick` | `(11, 32, 5)` | School, Kara, Toom3, FFT, NTT | `mul_dyn` + `sqr_dyn` | `cargo tune mul --net` |
| `mul_static_pick` | `(8, 32, 5)` | School, Kara, Toom3, FFT, NTT | `mul_static` + `sqr_static` (`no_std`) | `cargo tune mul-static --net` |
| `mid_pick` | `(6, 24, 3)` | School, FFT, NTT | `mid_mul_dyn` | `cargo tune mid --net` |
| `mid_static_pick` | `(4, 24, 3)` | School, FFT, NTT | `mid_mul_static` (`no_std`) | `cargo tune mid-static --net` |
| `bnm1_pick` | `(5, 24, 3)` | SqrFold, CyclicFft, CyclicNtt | `sqr_mod_bnm1_dyn` | `cargo tune bnm1 --net` |
| `batch_pick` (derive 3) | `(24, 32, 4)` | Terms, FftShared, NttShared, Apart | `batch_mul_dyn` | `cargo tune batch --net` |
| `batch_static_pick` | `(16, 32, 3)` | Terms, FftShared, NttShared | `batch_mul_static` (`no_std`) | `cargo tune batch-static --net` |
| `bz_top_pick` | `(8, 24, 2)` | Knuth, Padded | dynamic BZ top block | `cargo tune bz-top --net` |

Default weights are clean baseline seeds (in `src/tuning/*_net.in`, watched by `build.rs`) ready
for per-machine council tuning (`--features tune` or `cargo tune-gpu` for GPU builds).

## Tuner fix pass, input pruning, multi-seed KL distillation, and `rect_len` threshold (2026-12-18)

Following the first full `--level thorough` audit over the new multiplication stack on M1
(`aarch64-macos`, `--features tune,gpu`), the following neural-network and council changes landed:

- **Multi-seed parallel KL distillation (`tuner/net.rs`)**: `net::copy_hidden` now trains `COUNCIL`
  (= 8) student copies in parallel via `rayon` from fixed seeds `seed..seed + COUNCIL` over the
  full candidate pool and selects the student minimizing `KL(vote || copy)` (zero held-out/unseen
  leakage), eliminating 2x–5x distillation blowups (`series` copy `0.45%/0.69%` beat council
  `0.36%/0.87%` on time-weighted loss; `bnm1_pick` dropped from `0.50%/0.75%` to `0.24%/0.22%`).
- **1-thread `gpu_can` alignment (`tuner/council.rs`, `utils/mul.rs`)**: added `Stack::adjust_inputs`
  (overridden in `MulStack`/`MidStack`/`Bnm1Stack` and called by `Rows::push` and `inputs_of`) to
  zero `gpu_can` whenever `!c.pool || threads != NttKnobs::read().threads`, and aligned the 1-limb
  GPU threshold checks in `mul_net_inputs` (`sum - 1 >= from`) and `mid_net_inputs` (`mid_ntt_len(s) >= from`).
- **Acceptance threshold for `rect_len` (`Stack::ACCEPT_MEAN`)**: added `const ACCEPT_MEAN: f64 = net::ACCEPT`
  on `Stack` and overrode `RectStack::ACCEPT_MEAN = 0.015` (keeping time-weighted at `0.01`), honoring
  the 2026-12-01 ruling; thorough `rect_len` (23-32-20) accepted at `1.33%` unseen mean / `0.56%` time.
- **Feature updates & approved dead-input pruning (14 pruned across 9 networks; `gpu_can` kept in
  `mul_pick`/`mid_pick`/`bnm1_pick`)**:
  - `mul_pick` (`derive: 2`, `15-32-5`): dropped `fft_verify`, aligned `mul_net_pool` (`4*sum -> 2*sum`),
    and added 4 pool-gated O(1) smooth-radix inputs (`fft_pad`, `fft_odd`, `ntt_pad`, `ntt_has5`),
    cutting held pool loss `1.85% -> 0.50%`, unseen `0.35% -> 0.08%`, and worst `71.8% -> 15.2%`.
  - `div_pick` (`derive: 2`, `13-32-3`): fenced `DivKnobs` with `#[cfg(feature = "std")]`, added
    `div_net_pool` + pool-gated `log2_threads` (`DivStack::THREADS = Some(12)`), accepted at `0.11%/0.11%`.
  - Pruned constant/always-1 inputs across `mul_static_pick` (`8-32-5`, `derive: 2`), `mid_static_pick`
    (`4-24-3`, `derive: 2`), `bnm1_pick` (`7-24-3`, `derive: 2`), `batch_pick` (`23-32-4`, `derive: 4`),
    `batch_static_pick` (`14-32-3`, `derive: 2`), `bz_top_pick` (`6-24-2`, `derive: 2`), and `rect_len`
    (`23-32-20`, `derive: 2`, via zero-copy `&x[3..]`).
  - `src/tuning/div_pick_net.in` and `src/tuning/rect_len_net.in` updated with the thorough M1 weights;
    the 8 bootstrap `.in` files projected to match their updated input widths.
  - `BatchStack::time_here` dropped its unused `dispatch_probe("entry")` timing; `Clock::settle`
    added a cumulative wait cap (`10%` of budget or `120 s`) and `<= 1.25x` stabilized re-anchor.
  - Network rejections are now reported separately under `networks:` rather than under `fits:`.

## Dynamic logarithm pick network (`ln_pick`, 2026-12-19)

The 1D cutoffs `ln.dyn_agm_limbs` and `ln.dyn_agm_par_until` (`ln` v7) could not represent the
multi-dimensional crossover between the argument-reduced series (`ln_dyn_at`) and the theta–AGM
logarithm (`ln_agm_dyn_at::<T>`) across output size `o`, distance from a power of two (`lead`),
cancellation (`X in [1/2, 2)`), and pool width (where on M1 AGM wins across most of 1–4,096 limbs
on 1 thread, yet only in an interior `o ~ 41–143` limb island on 8 threads before parallel series
chunks take over).

- **Section & architecture**: new section `ln_pick` (`version: 1`, `derive: 1`, `after: &["ln"]`,
  CLI `cargo tune ln --net`, trainer `tuner/sections/ln_net.rs`), with `LN_NET = (10, 24, 4)`
  (2-way `[Series, Agm]` over `LN_NET_INPUTS`: `log2_o`, `octave_o`, `log2_lead`, `lead_frac`,
  `cancels`, `series_rounds`, `log2_agm_g`, `series_par`, `theta_par`, `log2_threads`).
- **Eligibility & guards**: exact powers of two (`lead == None`) and tail-only inputs
  (`lead >= P / 3`) keep hard `can = [true, false]` on Series so the AGM frame never widens
  unboundedly. `ln_net_pool` gates `pool_width()` below `chunk_par_work`, `theta_par_limbs`,
  `fft_calm`, and `ntt_calm`. `LnStack::adjust_inputs` recomputes `ln_net_inputs` verbatim on each
  thread count so thread-dependent features (`log2_agm_g`, `series_par`, `theta_par`,
  `log2_threads`) match runtime dispatch bit-for-bit. `ln_static` (`#![no_std]`) keeps
  `ln_agm_serial` (`ln.static_agm_limbs`).
- **Decoupled parallel theta terms (`ln` v8)**: `ln.dyn_agm_par_terms` now activates whenever
  `theta_dyn` runs its parallel plan (`threads > 1 && agm_g + 1 >= theta.dyn_par_limbs`),
  removing the old circular dependency with `dyn_agm_par_until`; `tune_ln` sweeps it cleanly at
  parallel theta frames (`12` on M1, `dyn_agm_terms = 5`, `dyn_chunk_par_work = 768`).
- **Thorough M1 run (2026-12-19, `presets/local.toml`, promoted to `src/tuning/ln_pick_net.in`)**:
  converged in 5 council rounds (`0.4%` untimed splits on 1,499 candidates, `2m38s` total for
  `ln` + `ln_pick`); **0.07% mean / 0.04% time-weighted loss** on 962 unseen shapes (vs. 6.47% /
  8.90% for the baseline; noise floor 0.16%), **0.00% peel loss** on the 42 held-out shapes past
  2,048 limbs, and **`check ln_pick`: 0.9468 `[0.9446, 0.9490]`** over the 48 `trans` workloads
  (`check trans`: 0.8384, zero slower `ln_dyn` workloads).

## Inference/trainer speedups, pool-proxy alignment, and 2026-12-21 thorough M1 retune

Waves 3–4 (2026-12-20 to 2026-12-21) improved runtime inference, council training speed, and
trainer/runtime alignment across all 12 dispatch networks:

- **Fused-ReLU SIMD `utils::net::logits` (`OPT-MOD-01`, `OPT-MOD-07`)**: fuses ReLU into the dense
  layer, keeps the hidden layer register-resident on AArch64 (`vfmaq_laneq_f32`, 2× unrolled named
  registers, zero stack spills), and adds 8-wide x86-64 AVX2+FMA `logits`, cutting runtime
  inference latency by **−12.3% geomean across all 12 networks** (−19.5% on 11/12; up to −41.2% on
  `batch_static`).
- **L1-tiled flat NN trainer (`OPT-TUNING-06`)**: replaced `DMatrix` allocations in `tuner/net.rs`
  with L1-tiled flat row-major kernels, shared `PreparedSamples`, and 3-stage conservative restart
  pruning, cutting council + copy training time by **−34.2% (1.52×)**.
- **Unified `Stack::threads_input` & aligned pool proxies (`CLN-TUNING-03`, `BUG-TUNING-04`,
  `BUG-MUL-03`, `BUG-DIV-01/02`)**: unified `Stack::threads_input` in `tuner/council.rs`, aligned
  `Shape::{decide_net, rect_net_len}` calm-pool gating (`SERIES_NET_POOL_FROM = 128`), and aligned
  all six `*_net_pool` proxies (`mul`, `mid`, `bnm1`, `batch`, `div`, `bz_top`) with the live
  engines' exact argument helpers so training and runtime pool-width features match bit-for-bit.
- **2026-12-21 thorough M1 `cpu,exact` retune (`893a8af`)**: all 12 networks retrained and promoted
  to `presets/aarch64.toml` and `src/tuning/*_net.in` (`0/26` sections dropped, `cargo tune check`:
  `0.8613 [0.8581, 0.8644]`):
  - **9/12 ACCEPTED**: `mul_pick` (`0.78% / 0.11%`), `mul_static_pick` (`0.04% / 0.04%`), `mid_pick`
    (`0.03% / 0.01%`), `mid_static_pick` (`0.00% / 0.00%`), `bnm1_pick` (`0.31% / 0.34%`),
    `batch_pick` (`0.68% / 0.55%`), `batch_static_pick` (`0.12% / 0.10%`), `bz_top_pick`
    (`0.03% / 0.00%`), `div_pick` (`0.44% / 0.44%`).
  - **3/12 Rule-4 REJECTED (passed end-to-end gates and approved by the user)**: `rect_len.net`
    (`1.52%` unseen mean / `1.68%` time-weighted vs `1.5% / 1%`), `series.pick_net`
    (`0.36% / 1.53%` vs `1% / 1%`), and `ln_pick.net` (`0.54% / 1.20%` vs `1% / 1%`, after
    `OPT-TRANS-09`'s `u' * exp(z)` reduction brought `ln_series` and `ln_agm` into close contention
    across `o = 17..4096`; cool `3m 51s` rerun verified stability).

## The i7's networks (2026-12-22)

All 12 were trained in `presets/x86_64.toml`'s tune; each one's loss is in
`docs/tuning_implementation.md`, "The x86 preset". 11 were accepted. `rect_len` was rejected at
1.78% / 1.45% against `1.5% / 1%` and kept on the user's word (Rule 4): over half of the loss is on
series of 4 to 31 terms, and the M1's network loses 2.23% / 1.61% on the same rows.

## Past the timed sizes: open (the user, 2026-12-22)

A network asked past the sizes it was timed at extrapolates, and may name any engine it is allowed.
The user's word: this "has been the main sticking point" with the networks, and wants more thought.
**Nothing here is decided but the stopgap:** from `mul::STATIC_TRANSFORMS_FROM` (2048 limbs) up the
static products and middle products choose among the transforms alone. It says nothing of FFT
against NTT (`docs/tuning_implementation.md`, "The x86 preset", for the faults behind it).

A proposal from 2026-12-23, out for review and not decided: `docs/nn_outside_range.md`.

**The idea on the table:** past some size one algorithm is always best (its "zenith"); find that size
from the timed rows and allow nothing else after it. Read from the i7's rows of 2026-12-22 (Exact, no
GPU; "last won" is by over 5%):

| Stack | At the top | Measured by | A lower one last won |
|---|---|---|---|
| `mul_pick` / `mul_static_pick` | FFT or NTT | short side | never past the tables / 301 |
| `mid_pick` / `mid_static_pick` | FFT or NTT | n | 114 / 130 |
| `div_pick` | NR | min(q, d) | 603 |
| `bz_top_pick` | padded | top block | 64 |
| `ln_pick` | AGM on the pool, series on one thread | output | about 500, and an x near 1 keeps the series |
| `batch_pick` / `batch_static_pick` | shared FFT or NTT | shortest input | 19,221 / 1,302, and the terms matter |
| `bnm1_pick` | FFT or NTT | the operand's fill, not a size | none |
| `series.pick_net`, `rect_len` | none | terms and x's limbs | none |

**Why it is not a simple rule:**
- The size that counts is the smaller dimension: a tiny quotient by a huge divisor stays Knuth's.
- The top is often the pair FFT and NTT, and where they cross follows the verification tier. Under
  `Exact` the FFT stops at 15,810 limbs balanced and the NTT is alone after it. Under any
  `fft-verify-*` tier `fft_product_allowed` takes it to 262,143, over a range where the NTT starts to
  win. The FFT crate's M1 timings (`docs/fft-vs-ntt-threading.md` there, mostly `Bits120`) put that
  crossing for balanced products at 12,000 to 24,000 limbs on 8 threads, at 49,152 on 4, and nowhere
  on one; lopsided products cross elsewhere, and the GPU moves it again.
- Both presets were tuned under `Exact`. A build with another tier warns and takes them anyway
  (`resolve::layer_features_ok`), so its networks are asked about an FFT past 15,810 limbs that no
  row ever timed. What they pick there has not been measured.
