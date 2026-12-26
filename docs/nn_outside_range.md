# Dispatch networks outside their training range: a proposal (2026-12-23, nothing built)

BigBits uses small neural networks to pick the fastest algorithm for each operation. They work well
on shapes like those they were trained on, and can pick badly on much larger or more lopsided ones.
The worst case measured so far is 4.2 times slower than the best available algorithm.

Four changes are proposed, for review:

1. Train the networks on how much slower each algorithm is, not only on which one wins.
2. Choose training shapes by how long they take to run, not by a fixed size and ratio.
3. Have the tuner score and scan each network's picks outside the training range.
4. Let the small-size multiplication table hand a decision to the network.

The aim is a system that adapts to code changes by retuning, with no hand-written rules on top of
the networks. Changes 1 and 2 have a small offline test behind them; changes 3 and 4 have not been
tested. The open question this answers is in `nn_dispatch.md`, "Past the timed sizes".

## How dispatch works today

BigBits is a Rust big-integer library. Numbers are arrays of 64-bit limbs, and a product's shape is
its two lengths, long side l by short side s. Multiplication can use schoolbook, Karatsuba, Toom-3,
an FFT or an NTT, and the fastest one depends on the shape and the machine.

- **At runtime**, a small table settles the smallest products. Past it, a network with one hidden
  layer of at most 32 ReLU units gives each algorithm a score, and the highest score among those able
  to run wins. Any weights give a correct result, so a bad pick costs only time.
- **Inputs** are mostly piecewise-linear logarithms of the lengths (`net::plog2`), plus where each
  length falls within its power of two (`net::octave`).
- **At tuning time**, the tuner times each algorithm on sampled shapes and trains eight networks (the
  council) from different seeds. It times more shapes where the eight disagree, then trains one final
  network to copy their combined vote. That copy ships.
- **Acceptance** requires the copy to lose at most 1% on shapes it never trained on. Those shapes are
  drawn from the same range as the training shapes.

Twelve dispatchers work this way, covering multiplication, division, series and logarithms. They
replaced fitted runtime equations, which needed new formulas whenever an algorithm changed.

## The problem

On very lopsided products the dispatcher picks algorithms that are 1.3 to 4.2 times slower than the
best one available. Timed on an i7-8750H on one thread, under `presets/x86_64.toml`:

| Shape (limbs) | Decided by | Pick | Time (ms) | Best available | Time (ms) | Slowdown |
|---|---|---|---:|---|---:|---:|
| 4194304 x 4096 | network | Toom-3 | 1569 | NTT | 371 | 4.2x |
| 1048576 x 1024 | network | Toom-3 | 208 | NTT | 82 | 2.5x |
| 1048576 x 512 | network | Toom-3 | 142 | NTT | 70 | 2.0x |
| 1048576 x 192 | network | Toom-3 | 93 | NTT | 69 | 1.3x |
| 65536 x 112 | table | schoolbook | 3.74 | FFT | 1.63 | 2.3x |
| 4096 x 112 | table | schoolbook | 0.233 | FFT | 0.115 | 2.0x |

Each time is the fastest of a few runs, and only two for the slowest shapes, so treat the ratios as
approximate. A scan of the network's picks shows the Toom-3 region covering most products with a very
long side and a much shorter one. The other networks and the M1's tuning were not timed this way.

The usual workaround is to hard-code a size past which only the asymptotically best algorithm is
allowed (its "zenith"). One such rule exists today, for static products and middle products from 2048
limbs (`mul::STATIC_TRANSFORMS_FROM`). It does not generalise: the FFT and NTT cross at a point that
moves with thread count, shape, FFT verification level and GPU use, and some operations have no
single best algorithm at the top.

## Why it happens

The networks are never taught how algorithms behave outside the training range, and nothing checks
what they do there. There are three separate causes.

**Training discards how badly an algorithm loses.** Each measured time becomes a label
(`Samples::push_times`, with `TAU` = 0.05) that shrinks very quickly as the algorithm gets slower:

| Time, best = 100 µs | ln(time / best) | Label, relative to the best |
|---:|---:|---:|
| 100 µs | 0 | 1 |
| 105 µs | 0.05 | 0.38 |
| 200 µs | 0.69 | 0.000001 |
| 1000 µs | 2.30 | effectively 0 |

An algorithm that is 2 times slower and one that is 10 times slower give the same lesson. The network
learns where the crossover is, but not how fast each algorithm falls behind. Far from its data a ReLU
network becomes a straight line in its inputs. With logarithmic inputs that is a good form for
runtimes, but nothing trained the slope of that line.

**Very lopsided shapes are never sampled.** The multiplication tuner draws products with l/s between
1 and 32 and lengths up to 131,072 limbs (`points` in `tuner/sections/mul_net.rs`). The acceptance
test draws from the same range, so it cannot see a failure outside it.

**The small-size table answers first.** `mul.kara` was measured between schoolbook and Karatsuba
only. Where it says schoolbook, the network is never asked, so the FFT is never considered. This
causes the last two rows of the table above (`tuning_implementation.md`, "What is left", item 21).

## Proposed changes

Changes 1 to 3 touch only the tuner. The shipped networks keep their size, speed and runtime code.
Change 4 alters the dispatcher.

### 1. Train on how much slower each algorithm is

Add a second term to the training loss that compares predicted and measured gaps between algorithms.
The network's structure stays the same.

For each algorithm k that can run a shape, let z be its score, t its measured time, q today's label,
p the softmax of the scores, and tau = 0.05 the label temperature. The first term is today's loss. The
second is new:

    L = -sum_k q_k ln(p_k)  +  lambda * sum_k (tau * z'_k + (ln t_k)')^2

A prime means the average over the algorithms that can run that shape has been subtracted, so only
differences between algorithms matter. The first term keeps precision near a crossover, and the
second teaches the trend away from it. The offline test used lambda = 20 in this form, and that value
has not been tuned.

Two details need care:

- **The copy step.** `net::copy_hidden` turns the council's vote into probabilities before the final
  network learns from it, which would erase the gaps again. It must be given the vote's gaps as a
  target too.
- **Placeholder times.** Schoolbook is not timed on large products and gets an estimate instead
  (`school_floor`). These should count as "at least this slow", so the network is penalised only for
  predicting something faster.

### 2. Choose training shapes by running time

Replace the fixed size and ratio limits with a time limit: any shape may be sampled if its fastest
algorithm runs in under about 50 ms. The range then follows the machine and the algorithms without
hand-set numbers. This brings in many lopsided shapes that the current limits exclude.

The 50 ms figure is a starting guess. The four network failures above take 69 to 371 ms even with the
best algorithm, so at that limit they would still depend on the trend learned through change 1.

### 3. Check picks outside the training range

1. Time a separate set of far shapes and score the network on them, reported apart from today's 1%
   test.
2. Scan the final network's picks out to the largest possible sizes. This needs no timing.
3. Where the pick changes past the last timed shape, time that shape if it is practical, add it and
   retrain.
4. Stop when no unexplained change is left or the timing budget runs out, and report what remains.

A hard-coded "always use this algorithm past size X" rule would then be unnecessary, because each
tune would find that point itself.

### 4. Let the multiplication table hand over to the network

Add a value to `mul.kara` meaning "ask the network", and use it for everything past the table's last
measured entry. `mul.sqr_small` and the division tables already have such a value. Karatsuba's own
recursion reads the same table and must still get a direct schoolbook or Karatsuba answer, so the new
value has to carry both.

## Evidence so far

In an offline test, the new loss fixed most of the error on larger sizes, and a few far shapes fixed
most of the error on lopsided ones. Each network was trained only on shapes under a cut-off and
tested on shapes past it. The numbers are the mean time lost against the fastest algorithm:

| Trained only on | Today's loss | New loss | Today's loss + 30 far shapes | New loss + 30 far shapes |
|---|---:|---:|---:|---:|
| multiplication, s < 64 | 196.9% | 0.81% | 1.35% | 0.29% |
| multiplication, s < 128 | 34.1% | 0.18% | 0.47% | 0.17% |
| multiplication, l/s < 4 | 16.3% | 10.5% | 0.68% | 0.72% |
| division, divisor < 256 | 8.66% | 1.64% | 2.12% | 1.08% |
| division, divisor < 1024 | 1.14% | 1.19% | 0.49% | 0.68% |
| division, length ratio < 8 | 0.68% | 0.89% | 0.49% | 0.62% |

Inside the training range, all four versions lost between 0.02% and 0.11%.

**What the results do not show:**

- The new loss did not help in the last two rows. With far shapes included, it was slightly worse
  than today's loss in three rows of six. Those differences are small and may be noise.
- Single bad picks remain. With both changes, the worst pick was 25% to 93% slower depending on the
  row, averaged over seeds.
- The data is old: November timings from an M1 (`scripts/nn_tuner/data/mul_p.tsv`, `div_p.tsv`), with
  three algorithms per operation where multiplication now has five. No product had a short side above
  12,000 limbs.
- Each result averages three seeds of a single network, trained by a separate throwaway script that
  is not in the tree. The full council-and-copy process was not tested.
- Change 3 was not tested, and change 2 only through the 30 added shapes.

## Risks and alternatives

The main risk is that a pick can be wrong and never change, so the scan in change 3 would not flag
it. Only the timed far shapes would catch that.

- **Crossovers past anything timed** are still extrapolated. If two algorithms are close there, a
  wrong pick should cost little, but nothing guarantees it.
- **Memory effects** bend the trend. Runtimes shift when data outgrows a cache, so a straight line
  learned below that point can be off above it.
- **Accuracy near crossovers** could fall if the second loss term is weighted too heavily.
- **Networks with many inputs**, such as the series one with 26, have no simple plane of shapes to
  cover. Their far range needs its own definition.
- **Other build settings** still need their own timings. A build with a different FFT verification
  level (`fft-verify-*`) allows FFT sizes that the current tuning never timed.
- **Change 4** means retuning `mul`, `mul_pick` and `mul_static_pick` on every supported machine.

Some slow cases are not dispatch problems. For 1048576 x 112 the best available algorithm takes about
60 ms, while sixteen 65536 x 112 FFT products would take about 26 ms by arithmetic. That needs a
chunked transform, not a better pick.

| Alternative | Why it is not the first choice |
|---|---|
| Hard-code a size past which one algorithm is used | Must be revisited after every change, and some operations have no single best algorithm |
| Clamp inputs to the trained range | Tried earlier (`nn_dispatch.md`, "Problems found"): it helped one division case and hurt every other case |
| Add a direct linear path from inputs to scores | Tried in the offline test: little gain once the new loss was in |
| Train only on time ratios | Would spend effort on clear losers at the expense of close calls; not tested here |
| Time algorithms at runtime and adapt | Static code has no clock, and picks would vary from run to run |

## Questions for reviewers

1. Is a squared error on log time ratios the right second target, or should very large gaps be
   capped?
2. Should lambda be one fixed value for all twelve networks, or tuned for each?
3. Is running time the right limit for training shapes, and is 50 ms a sensible value?
4. What loss is acceptable outside the training range? The suggestion is to keep 1% inside and start
   with 3% to 5% outside, reported separately.
5. How should the tuner catch a far pick that is wrong but never changes?
6. Is changing the multiplication table worth a retune on each machine, or should it wait?
7. Is there a simpler approach that still adapts by retuning alone?

## First experiment

Test change 1 alone, before any dispatcher or tuning file changes:

1. Collect fresh multiplication timings on the i7 with all five algorithms, including far and
   lopsided shapes.
2. Run the full council-and-copy training twice on the same timings, once with each loss. Keep the
   far shapes out of training.
3. Compare the two final networks on unseen shapes, inside and outside the training range.

The new loss is worth keeping if it clearly cuts the loss outside and still passes the 1% test inside.
If it does not, the far shapes from change 2 become the main fix.
